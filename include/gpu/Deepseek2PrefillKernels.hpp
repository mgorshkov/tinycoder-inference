/*
 ⚡ TinyCoder AI

 Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
*/

// Deepseek2PrefillKernels.hpp -- device glue for the batched (m-token) GigaChat
// prefill.
//
// The decode graph processes one token at a time, so the 1.34 GB of weights a
// token touches is re-read for every prompt token: pp512 measures 190 tok/s
// against llama.cpp's 2,491.  The prompt is therefore processed in chunks of m
// tokens: the projections become batched GEMMs (int8Gemm for the quantised dense
// matrices, inklingGemvBatchedGroupedOffsetsAsync for the per-head MLA absorption
// and the routed experts) so each weight byte is read once per chunk instead of
// once per token.
//
// Everything here is the m-token form of a kernel that already exists in
// Deepseek2Kernels.hpp for one token; the arithmetic is deliberately identical so
// a chunked prompt and a token-at-a-time prompt agree.  Where "identical" is not
// possible (the grouped expert GEMM sums k in the same order as the per-token
// GEMV, and int8Gemm quantises the activation to the same Q8_1 blocks) the
// difference is the same class as the decode path's, which is checked against
// llama.cpp's logits.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace tinycoder::gpu {

    constexpr float kDs2eLog2E = 1.4426950408889634f;

    __device__ __forceinline__ float kDs2eWarpSum(float v) {
#pragma unroll
        for (uint32_t o = 16u; o > 0u; o >>= 1u)
            v += __shfl_down_sync(0xffffffffu, v, o);
        return __shfl_sync(0xffffffffu, v, 0);
    }

    // ---- latent-KV rows for a whole chunk ---------------------------------
    // One block per token: the m-token twin of kDs2KvRow.  The row index is
    // *pos0 + blockIdx.x so the graph-free prefill path needs no host constant.
    __global__ void kDs2eKvRows(const float *__restrict__ kvA, uint32_t srcStride,
                                const float *__restrict__ kvNorm,
                                float *__restrict__ cache, uint32_t rowStride,
                                uint32_t lora, uint32_t ropeDim,
                                const float *__restrict__ cosT,
                                const float *__restrict__ sinT,
                                const uint32_t *__restrict__ pos0, float eps) {
        extern __shared__ float ssum[];
        const uint32_t p = *pos0 + blockIdx.x;
        const float *src = kvA + static_cast<size_t>(blockIdx.x) * srcStride;
        float *row = cache + static_cast<size_t>(p) * rowStride;
        const uint32_t pairs = ropeDim / 2u;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < lora; i += blockDim.x) {
            const float v = src[i];
            acc = fmaf(v, v, acc);
        }
        ssum[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1) {
            if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(ssum[0] / static_cast<float>(lora) + eps);
        for (uint32_t i = threadIdx.x; i < lora; i += blockDim.x)
            row[i] = __half2float(__float2half(src[i] * rms * kvNorm[i]));
        for (uint32_t i = threadIdx.x; i < ropeDim; i += blockDim.x)
            row[lora + i] = __half2float(__float2half(src[lora + i]));
        __syncthreads();
        const float *c = cosT + static_cast<size_t>(p) * pairs;
        const float *sn = sinT + static_cast<size_t>(p) * pairs;
        for (uint32_t d = threadIdx.x; d < pairs; d += blockDim.x) {
            float *a = row + lora + 2u * d;
            float *b = a + 1u;
            const float a0 = *a, b0 = *b;
            *a = fmaf(a0, c[d], -b0 * sn[d]);
            *b = fmaf(a0, sn[d], b0 * c[d]);
        }
    }

    // ---- [m][heads][cols] <-> [heads][m][cols] ----------------------------
    // The per-head MLA absorption is per-head weights against that head's
    // activation, which the grouped GEMV expresses as group h reading rows
    // [h*m, (h+1)*m).  That needs head-major activations, while the attention
    // kernel wants token-major, so a chunk pays two transposes per direction.
    __global__ void kDs2eToHeads(const float *__restrict__ src, float *__restrict__ dst,
                                 uint32_t m, uint32_t heads, uint32_t cols) {
        const uint32_t h = blockIdx.x, s = blockIdx.y;
        const float *srow = src + (static_cast<size_t>(s) * heads + h) * cols;
        float *drow = dst + (static_cast<size_t>(h) * m + s) * cols;
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) drow[i] = srow[i];
    }

    // `srcCols` is the padded per-head width a projection wrote (256 for the
    // padded attn_v_b output) and `cols` the live part (192): dropping the pad
    // here keeps attn_output's k dimension at 6144 instead of 8192, which is a
    // third of that GEMM for nothing.
    __global__ void kDs2eFromHeads(const float *__restrict__ src,
                                   float *__restrict__ dst, uint32_t m, uint32_t heads,
                                   uint32_t cols, uint32_t srcCols) {
        const uint32_t h = blockIdx.x, s = blockIdx.y;
        const float *srow = src + (static_cast<size_t>(h) * m + s) * srcCols;
        float *drow = dst + (static_cast<size_t>(s) * heads + h) * cols;
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) drow[i] = srow[i];
    }

    // q_nope (128 of each head's 192) into a head-major [heads][m][nope] block,
    // which is the gathered activation the k_b grouped GEMV consumes.
    __global__ void kDs2eQNopeToHeads(const float *__restrict__ q, uint32_t tokStride,
                                      uint32_t headStride, float *__restrict__ dst,
                                      uint32_t m, uint32_t heads, uint32_t nope) {
        const uint32_t h = blockIdx.x, s = blockIdx.y;
        const float *srow = q + static_cast<size_t>(s) * tokStride +
                            static_cast<size_t>(h) * headStride;
        float *drow = dst + (static_cast<size_t>(h) * m + s) * nope;
        for (uint32_t i = threadIdx.x; i < nope; i += blockDim.x) drow[i] = srow[i];
    }

    // qAbs is produced head-major (by the k_b grouped GEMV); this builds the
    // token-major [m][heads][lora+rope] attention query, rope applied to the
    // head's own q_pe lanes.
    __global__ void kDs2ePrepQBatch(const float *__restrict__ qAbsT,
                                    const float *__restrict__ q, uint32_t tokStride,
                                    uint32_t headStride,
                                    float *__restrict__ qVec, uint32_t m, uint32_t heads,
                                    uint32_t lora, uint32_t nope, uint32_t ropeDim,
                                    const float *__restrict__ cosT,
                                    const float *__restrict__ sinT,
                                    const uint32_t *__restrict__ pos0) {
        const uint32_t h = blockIdx.x, s = blockIdx.y;
        const float *src = qAbsT + (static_cast<size_t>(h) * m + s) * lora;
        float *dst = qVec + (static_cast<size_t>(s) * heads + h) * (lora + ropeDim);
        for (uint32_t i = threadIdx.x; i < lora; i += blockDim.x) dst[i] = src[i];
        const float *qe = q + static_cast<size_t>(s) * tokStride +
                          static_cast<size_t>(h) * headStride + nope;
        const uint32_t p = *pos0 + s;
        const uint32_t pairs = ropeDim / 2u;
        const float *c = cosT + static_cast<size_t>(p) * pairs;
        const float *sn = sinT + static_cast<size_t>(p) * pairs;
        for (uint32_t d = threadIdx.x; d < pairs; d += blockDim.x) {
            const float a0 = qe[2u * d], b0 = qe[2u * d + 1u];
            dst[lora + 2u * d] = fmaf(a0, c[d], -b0 * sn[d]);
            dst[lora + 2u * d + 1u] = fmaf(a0, sn[d], b0 * c[d]);
        }
    }

    // ---- router, selection, and the expert gather -------------------------
    // logits[t][e] = dot(routerRow(e), x[t]); one warp per (expert, token).
    __global__ void kDs2eRouterBatch(const float *__restrict__ router,
                                     const float *__restrict__ x,
                                     float *__restrict__ logits, uint32_t hidden,
                                     uint32_t nExp, uint32_t m) {
        const uint32_t e = blockIdx.x;
        const uint32_t t = blockIdx.y * blockDim.y + threadIdx.y;
        if (t >= m || e >= nExp) return;
        const float *row = router + static_cast<size_t>(e) * hidden;
        const float *xr = x + static_cast<size_t>(t) * hidden;
        const uint32_t lane = threadIdx.x;
        float acc = 0.0f;
        for (uint32_t i = lane; i < hidden; i += 32u) acc = fmaf(row[i], xr[i], acc);
        acc = kDs2eWarpSum(acc);
        if (lane == 0u) logits[static_cast<size_t>(t) * nExp + e] = acc;
    }

    // Per token: sigmoid(logit), + bias, top-k, renormalised weights, and one
    // atomicAdd per selected expert into counts.  Same arithmetic as
    // kDs2RouterTopK, which the decode path uses.
    __global__ void kDs2eTopKBatch(const float *__restrict__ logits,
                                   const float *__restrict__ bias, int32_t *__restrict__ idx,
                                   float *__restrict__ w, int32_t *__restrict__ counts,
                                   uint32_t nExp, uint32_t topK) {
        extern __shared__ float smem[];
        float *sProb = smem;
        float *sKey = smem + nExp;
        const uint32_t t = blockIdx.x;
        for (uint32_t r = threadIdx.x; r < nExp; r += blockDim.x) {
            const float lg = logits[static_cast<size_t>(t) * nExp + r];
            const float pr = 1.0f / (1.0f + __expf(-lg));
            sProb[r] = pr;
            sKey[r] = pr + (bias != nullptr ? bias[r] : 0.0f);
        }
        __syncthreads();
        if (threadIdx.x != 0u) return;
        float sum = 0.0f;
        for (uint32_t k = 0; k < topK; ++k) {
            uint32_t best = 0u;
            float bestKey = -3.4e38f;
            for (uint32_t r = 0; r < nExp; ++r) {
                if (sKey[r] > bestKey) {
                    bestKey = sKey[r];
                    best = r;
                }
            }
            idx[static_cast<size_t>(t) * topK + k] = static_cast<int32_t>(best);
            sum += sProb[best];
            sKey[best] = -3.4e38f;
        }
        const float inv = sum != 0.0f ? 1.0f / sum : 0.0f;
        for (uint32_t k = 0; k < topK; ++k) {
            const int32_t e = idx[static_cast<size_t>(t) * topK + k];
            w[static_cast<size_t>(t) * topK + k] = sProb[e] * inv;
            atomicAdd(&counts[e], 1);
        }
    }

    // Prefix sum of the per-expert counts into the group offsets the grouped
    // GEMV indexes with, and reset the scatter cursor.
    __global__ void kDs2ePrefix(const int32_t *__restrict__ counts,
                                int32_t *__restrict__ off, int32_t *__restrict__ cur,
                                int32_t *__restrict__ total, uint32_t nExp) {
        if (threadIdx.x != 0u) return;
        int32_t acc = 0;
        for (uint32_t g = 0; g < nExp; ++g) {
            off[g] = acc;
            // The scatter cursor starts AT the group's offset, not at zero: the
            // pair index and the grouped GEMV must agree on where each expert's
            // rows live, and a zeroed cursor makes every expert's first token
            // land on row 0.
            cur[g] = acc;
            acc += counts[g];
        }
        *total = acc;
    }

    // Turn each (token, slot) into a row of the gathered expert batch: the row is
    // the expert's cursor position, and pairRow maps it back to its token so the
    // gather and the weighted scatter can both be row-parallel.
    __global__ void kDs2ePairIndex(const int32_t *__restrict__ idx,
                                   int32_t *__restrict__ cur,
                                   int32_t *__restrict__ pairPos,
                                   int32_t *__restrict__ pairRow, uint32_t m,
                                   uint32_t topK, const int32_t *__restrict__ total) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= m * topK) return;
        if (static_cast<int32_t>(i) >= *total * static_cast<int32_t>(topK)) return;
        const int32_t e = idx[i];
        const int32_t pos = atomicAdd(&cur[e], 1);
        pairPos[i] = pos;
        pairRow[pos] = static_cast<int32_t>(i / topK);
    }

    // xg[p][:] = x[pairRow[p]][:]
    __global__ void kDs2eGather(const float *__restrict__ x,
                                const int32_t *__restrict__ pairRow,
                                float *__restrict__ xg, uint32_t cols,
                                uint32_t maxRows) {
        const uint32_t p = blockIdx.y;
        if (p >= maxRows) return;
        const uint32_t row = static_cast<uint32_t>(pairRow[p]);
        const float *src = x + static_cast<size_t>(row) * cols;
        float *dst = xg + static_cast<size_t>(p) * cols;
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cols;
             i += blockDim.x * gridDim.x)
            dst[i] = src[i];
    }

    // Batched per-head fp16 mat-vec: out[h][s][row] = dot(w[h][row][:], x[s][h][:]).
    // `x` is token-major (the attention output), the output is head-major, which
    // is what the token-major attn_output GEMM needs after a transpose -- this
    // kernel does both in one pass.  grid = (heads, rowsPer/4, m).
    __global__ void kDs2eHeadMatVecF16Batch(const __half *__restrict__ w,
                                            const float *__restrict__ x,
                                            float *__restrict__ out, uint32_t heads,
                                            uint32_t rowsPer, uint32_t cols,
                                            uint32_t xStride) {
        const uint32_t h = blockIdx.x;
        const uint32_t s = blockIdx.z;
        const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
        if (h >= heads || row >= rowsPer) return;
        const __half *wr = w + (static_cast<size_t>(h) * rowsPer + row) * cols;
        const float *xv = x + static_cast<size_t>(s) * xStride +
                          static_cast<size_t>(h) * cols;
        const uint32_t lane = threadIdx.x;
        const uint32_t full = (cols / 256u) * 256u;
        float acc = 0.0f;
        for (uint32_t base = lane * 8u; base < full; base += 256u) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + base);
            const float4 x0 = *reinterpret_cast<const float4 *>(xv + base);
            const float4 x1 = *reinterpret_cast<const float4 *>(xv + base + 4u);
            const __half2 h0 = *reinterpret_cast<const __half2 *>(&wv.x);
            const __half2 h1 = *reinterpret_cast<const __half2 *>(&wv.y);
            const __half2 h2 = *reinterpret_cast<const __half2 *>(&wv.z);
            const __half2 h3 = *reinterpret_cast<const __half2 *>(&wv.w);
            acc = fmaf(__low2float(h0), x0.x, acc);
            acc = fmaf(__high2float(h0), x0.y, acc);
            acc = fmaf(__low2float(h1), x0.z, acc);
            acc = fmaf(__high2float(h1), x0.w, acc);
            acc = fmaf(__low2float(h2), x1.x, acc);
            acc = fmaf(__high2float(h2), x1.y, acc);
            acc = fmaf(__low2float(h3), x1.z, acc);
            acc = fmaf(__high2float(h3), x1.w, acc);
        }
        for (uint32_t i = full + lane; i < cols; i += 32u)
            acc = fmaf(__half2float(wr[i]), xv[i], acc);
        acc = kDs2eWarpSum(acc);
        if (lane == 0u) out[(static_cast<size_t>(h) * gridDim.z + s) * rowsPer + row] = acc;
    }

    // MLA attention for the prefill: two heads and two positions per warp.
    //
    // The engine's warp-per-(token,head) form re-reads the same K/V row once per
    // head and walks positions one at a time; at m=512 that is ~9.7 GB of L2
    // traffic per layer AND a serial dot -> warp-reduce -> softmax chain per
    // position, measured at 49 ms per 512-token pass (23% of the prefill).  Two
    // heads share each K/V row's loads, and two positions in flight give the four
    // score dots independent latency chains.  The arithmetic is the decode
    // kernel's (fp32 scores, online softmax, fp32 accumulation), so a chunked and
    // a token-at-a-time prompt agree.
    // q lives in registers for the whole scan: it was being re-read from global
    // once per position per head, i.e. 18 of the 34 loads in the inner loop were
    // the same query vector over and over.
    __device__ __forceinline__ float kDs2eDot576Reg(const float q[18],
                                                    const float *__restrict__ b,
                                                    uint32_t lane) {
        float s = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 18u; ++i) s = fmaf(q[i], b[lane + i * 32u], s);
        return kDs2eWarpSum(s);
    }

    __global__ void kDs2eMlaAttn2H(const float *__restrict__ q,
                                   const float *__restrict__ kv, float *__restrict__ out,
                                   uint32_t seqLen, uint32_t nHeads,
                                   const uint32_t *__restrict__ cachePos, float scale,
                                   uint32_t vStride) {
        constexpr uint32_t HD = 576, HDV = 512;
        constexpr uint32_t NVV = HDV / 32u;
        const uint32_t s = blockIdx.x;
        const uint32_t warpId = blockIdx.y * blockDim.y + threadIdx.y;
        const uint32_t lane = threadIdx.x;
        const uint32_t h0 = warpId * 2u;
        if (s >= seqLen || h0 >= nHeads) return;
        const bool two = (h0 + 1u) < nHeads;
        const uint32_t csEnd = *cachePos + s;
        const float *q0p = q + (static_cast<size_t>(s) * nHeads + h0) * HD;
        const float *q1p = two ? q + (static_cast<size_t>(s) * nHeads + h0 + 1u) * HD : q0p;
        float q0[18], q1[18];
#pragma unroll
        for (uint32_t i = 0; i < 18u; ++i) {
            q0[i] = q0p[lane + i * 32u];
            q1[i] = two ? q1p[lane + i * 32u] : 0.0f;
        }
        float a0[NVV], a1[NVV];
#pragma unroll
        for (uint32_t i = 0; i < NVV; ++i) {
            a0[i] = 0.0f;
            a1[i] = 0.0f;
        }
        float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
        uint32_t cs = 0;
        // Two positions in flight: four independent score chains (2 heads x 2)
        // keep the dot -> reduce -> rescale latency covered.  Four positions and
        // an indexed pointer array both measured slower (2281 / 2405 against 2465):
        // they spill.
        for (; cs + 1u <= csEnd; cs += 2u) {
            const float *kA = kv + static_cast<size_t>(cs) * vStride;
            const float *kB = kv + static_cast<size_t>(cs + 1u) * vStride;
            const float s0a = kDs2eDot576Reg(q0, kA, lane) * scale;
            const float s0b = kDs2eDot576Reg(q0, kB, lane) * scale;
            const float s1a = two ? kDs2eDot576Reg(q1, kA, lane) * scale : 0.0f;
            const float s1b = two ? kDs2eDot576Reg(q1, kB, lane) * scale : 0.0f;
            const float mn0 = fmaxf(m0, fmaxf(s0a, s0b));
            const float al0 = exp2f((m0 - mn0) * kDs2eLog2E);
            if (al0 != 1.0f) {
#pragma unroll
                for (uint32_t i = 0; i < NVV; ++i) a0[i] *= al0;
            }
            const float pa = exp2f((s0a - mn0) * kDs2eLog2E);
            const float pb = exp2f((s0b - mn0) * kDs2eLog2E);
            l0 = l0 * al0 + pa + pb;
            m0 = mn0;
            if (two) {
                const float mn1 = fmaxf(m1, fmaxf(s1a, s1b));
                const float al1 = exp2f((m1 - mn1) * kDs2eLog2E);
                if (al1 != 1.0f) {
#pragma unroll
                    for (uint32_t i = 0; i < NVV; ++i) a1[i] *= al1;
                }
                const float qa = exp2f((s1a - mn1) * kDs2eLog2E);
                const float qb = exp2f((s1b - mn1) * kDs2eLog2E);
                l1 = l1 * al1 + qa + qb;
                m1 = mn1;
#pragma unroll
                for (uint32_t i = 0; i < NVV; ++i) {
                    const float va = kA[lane + i * 32u];
                    const float vb = kB[lane + i * 32u];
                    a0[i] = fmaf(pa, va, a0[i]);
                    a0[i] = fmaf(pb, vb, a0[i]);
                    a1[i] = fmaf(qa, va, a1[i]);
                    a1[i] = fmaf(qb, vb, a1[i]);
                }
            } else {
#pragma unroll
                for (uint32_t i = 0; i < NVV; ++i) {
                    a0[i] = fmaf(pa, kA[lane + i * 32u], a0[i]);
                    a0[i] = fmaf(pb, kB[lane + i * 32u], a0[i]);
                }
            }
        }
        for (; cs <= csEnd; ++cs) {
            const float *kA = kv + static_cast<size_t>(cs) * vStride;
            const float s0a = kDs2eDot576Reg(q0, kA, lane) * scale;
            const float s1a = two ? kDs2eDot576Reg(q1, kA, lane) * scale : 0.0f;
            if (s0a > m0) {
                const float al = exp2f((m0 - s0a) * kDs2eLog2E);
                if (al != 1.0f) {
#pragma unroll
                    for (uint32_t i = 0; i < NVV; ++i) a0[i] *= al;
                }
                l0 *= al;
                m0 = s0a;
            }
            const float pa = exp2f((s0a - m0) * kDs2eLog2E);
            l0 += pa;
            if (two) {
                if (s1a > m1) {
                    const float al = exp2f((m1 - s1a) * kDs2eLog2E);
                    if (al != 1.0f) {
#pragma unroll
                        for (uint32_t i = 0; i < NVV; ++i) a1[i] *= al;
                    }
                    l1 *= al;
                    m1 = s1a;
                }
                const float qa = exp2f((s1a - m1) * kDs2eLog2E);
                l1 += qa;
#pragma unroll
                for (uint32_t i = 0; i < NVV; ++i) {
                    const float v = kA[lane + i * 32u];
                    a0[i] = fmaf(pa, v, a0[i]);
                    a1[i] = fmaf(qa, v, a1[i]);
                }
            } else {
#pragma unroll
                for (uint32_t i = 0; i < NVV; ++i)
                    a0[i] = fmaf(pa, kA[lane + i * 32u], a0[i]);
            }
        }
        const float inv0 = 1.0f / l0;
        // Head-major: out[h][s][HDV], which is exactly the layout the per-head
        // attn_v_b GEMM consumes, so the token-major transpose is not needed.
        float *o0 = out + (static_cast<size_t>(h0) * seqLen + s) * HDV;
#pragma unroll
        for (uint32_t i = 0; i < NVV; ++i) o0[lane + i * 32u] = a0[i] * inv0;
        if (two) {
            const float inv1 = 1.0f / l1;
            float *o1 = out + (static_cast<size_t>(h0 + 1u) * seqLen + s) * HDV;
#pragma unroll
            for (uint32_t i = 0; i < NVV; ++i) o1[lane + i * 32u] = a1[i] * inv1;
        }
    }

    // Batched per-head fp16 mat-vec: one block per head, walking all m tokens and
    // the head's whole row range.  Both coarser grids are slow for measurable
    // reasons: one block per (head, row, token) is 393k blocks of pure scheduling
    // (~150 ms per 256-token chunk), and one block per (head, 4 rows) re-reads the
    // head's activation once per row group, i.e. 786 MB/layer of L2 traffic.  With
    // one block per head the activation row for a token is read once and the
    // head's 192 weight rows (193 KB) stay in L1.
    __global__ void kDs2eHeadMatVecF16All(const __half *__restrict__ w,
                                          const float *__restrict__ x,
                                          float *__restrict__ out, uint32_t heads,
                                          uint32_t rowsPer, uint32_t cols, uint32_t m,
                                          uint32_t xStride) {
        const uint32_t h = blockIdx.x;
        if (h >= heads) return;
        const uint32_t lane = threadIdx.x;
        const uint32_t warp = threadIdx.y;
        const uint32_t nwarps = blockDim.y;
        const uint32_t full = (cols / 256u) * 256u;
        for (uint32_t s = 0; s < m; ++s) {
            const float *xv = x + static_cast<size_t>(s) * xStride +
                              static_cast<size_t>(h) * cols;
            for (uint32_t row = warp; row < rowsPer; row += nwarps) {
                const __half *wr = w + (static_cast<size_t>(h) * rowsPer + row) * cols;
                float acc = 0.0f;
                for (uint32_t base = lane * 8u; base < full; base += 256u) {
                    const uint4 wv = *reinterpret_cast<const uint4 *>(wr + base);
                    const float4 x0 = *reinterpret_cast<const float4 *>(xv + base);
                    const float4 x1 = *reinterpret_cast<const float4 *>(xv + base + 4u);
                    const __half2 h0 = *reinterpret_cast<const __half2 *>(&wv.x);
                    const __half2 h1 = *reinterpret_cast<const __half2 *>(&wv.y);
                    const __half2 h2 = *reinterpret_cast<const __half2 *>(&wv.z);
                    const __half2 h3 = *reinterpret_cast<const __half2 *>(&wv.w);
                    acc = fmaf(__low2float(h0), x0.x, acc);
                    acc = fmaf(__high2float(h0), x0.y, acc);
                    acc = fmaf(__low2float(h1), x0.z, acc);
                    acc = fmaf(__high2float(h1), x0.w, acc);
                    acc = fmaf(__low2float(h2), x1.x, acc);
                    acc = fmaf(__high2float(h2), x1.y, acc);
                    acc = fmaf(__low2float(h3), x1.z, acc);
                    acc = fmaf(__high2float(h3), x1.w, acc);
                }
                for (uint32_t i = full + lane; i < cols; i += 32u)
                    acc = fmaf(__half2float(wr[i]), xv[i], acc);
                acc = kDs2eWarpSum(acc);
                if (lane == 0u)
                    out[(static_cast<size_t>(h) * m + s) * rowsPer + row] = acc;
            }
        }
    }

    // silu(g)*u over [rows][cols], written into a [rows][colsOut] matrix whose
    // tail (cols..colsOut) is zeroed, so a projection whose k is wider than this
    // one sees zeros there instead of stale data.
    // `g`/`u` are read with `gStride` floats per row: the shared expert's and the
    // dense block's gate and up come from ONE concatenated GEMM, so the up half
    // sits at +cols inside a 2*cols-wide row, while the routed experts' gate and up
    // are two separate [pairs][cols] matrices (gStride == cols).  Reading the
    // concatenated case with a cols stride silently pairs token t's gate with
    // token t-1's up.
    __global__ void kDs2eSiluBatch(const float *__restrict__ g,
                                   const float *__restrict__ u, float *__restrict__ out,
                                   uint32_t cols, uint32_t colsOut, uint32_t gStride) {
        const uint32_t r = blockIdx.y;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        float *o = out + static_cast<size_t>(r) * colsOut;
        if (i >= colsOut) return;
        if (i < cols) {
            const float v = g[static_cast<size_t>(r) * gStride + i];
            o[i] = (v / (1.0f + __expf(-v))) * u[static_cast<size_t>(r) * gStride + i];
        } else {
            o[i] = 0.0f;
        }
    }

    // hidden[t][i] += sd[t][i] + sum_k w[t][k] * down[pairPos[t][k]][i]
    __global__ void kDs2eMoeFinish(float *__restrict__ hidden,
                                   const float *__restrict__ sd,
                                   const float *__restrict__ dOut,
                                   const float *__restrict__ w,
                                   const int32_t *__restrict__ pairPos, uint32_t topK,
                                   uint32_t h) {
        const uint32_t t = blockIdx.y;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= h) return;
        float acc = sd != nullptr ? sd[static_cast<size_t>(t) * h + i] : 0.0f;
        for (uint32_t k = 0; k < topK; ++k) {
            const int32_t p = pairPos[static_cast<size_t>(t) * topK + k];
            acc = fmaf(w[static_cast<size_t>(t) * topK + k],
                       dOut[static_cast<size_t>(p) * h + i], acc);
        }
        hidden[static_cast<size_t>(t) * h + i] += acc;
    }

}// namespace tinycoder::gpu
