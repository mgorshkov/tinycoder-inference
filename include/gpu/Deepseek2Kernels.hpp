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

// Deepseek2Kernels.hpp -- device glue for the resident GigaChat3.1 decode graph.
//
// These are the small kernels the CPU reference does inline in
// ModelForwardDeepseek2.cpp (latent-KV store with the fp16 rounding llama.cpp
// performs, the per-head absorbed-Q assembly with interleaved RoPE, the router
// sigmoid/top-k, and the weighted MoE accumulation).  Everything else in that
// graph reuses an existing kernel: kRMSNormRow / kSiluMul / kAddResidual /
// kWarpAttentionPos from GPUComputeInternal.hpp and int8Gemv / int8GemvExpert
// from Int8Gemm.hpp.
//
// Every kernel reads the current position from a DEVICE scalar (`const uint32_t
// *pos`) rather than a host constant.  That is what lets one captured CUDA
// graph replay for every token: the host copies the position into the scalar
// before the launch and nothing inside the graph depends on it.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace tinycoder::gpu {

    // One latent-KV row for one position: [lora latent | 64 rope].
    //
    //   latent  = fp16(rmsNorm(kvA[0..lora)) * kvNorm)
    //   rope    = fp16(kvA[lora+i]), then the interleaved (2d, 2d+1) rotation
    //             applied in place with the position's cos/sin
    //
    // The fp16 rounding is not cosmetic: llama.cpp keeps its KV cache in f16,
    // so the reference attention reads rounded latents at every position, and
    // the CPU reference mirrors it.  Dropping it changes every logit.
    // One block, `lora + rope` threads' worth of work; blockDim must be 256+.
    __global__ void kDs2KvRow(const float *__restrict__ kvA,
                              const float *__restrict__ kvNorm,
                              float *__restrict__ cache, uint32_t rowStride,
                              uint32_t lora, uint32_t ropeDim,
                              const float *__restrict__ cosT,
                              const float *__restrict__ sinT,
                              const uint32_t *__restrict__ pos, float eps) {
        extern __shared__ float ssum[];
        const uint32_t p = *pos;
        // The destination row comes from the device position: this is what makes
        // one captured graph work for every token.
        float *row = cache + static_cast<size_t>(p) * rowStride;
        const uint32_t pairs = ropeDim / 2u;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < lora; i += blockDim.x) {
            const float v = kvA[i];
            acc = fmaf(v, v, acc);
        }
        ssum[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1) {
            if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(ssum[0] / static_cast<float>(lora) + eps);
        // The cache IS f16 (llama.cpp keeps its KV in f16, and this is what the
        // reference attention reads), so the rounding is the store, not a step
        // before it.
        for (uint32_t i = threadIdx.x; i < lora; i += blockDim.x)
            row[i] = __half2float(__float2half(kvA[i] * rms * kvNorm[i]));
        for (uint32_t i = threadIdx.x; i < ropeDim; i += blockDim.x)
            row[lora + i] = __half2float(__float2half(kvA[lora + i]));
        __syncthreads();
        // Interleaved (NORM) pairs -- deepseek2 uses (2d, 2d+1), not NEOX.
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

    // Per-head absorbed Q: qVec[head] = [qAbs[head] (512) | rope(q_pe) (64)].
    // One block per head.
    __global__ void kDs2PrepQ(const float *__restrict__ qAbs,
                              const float *__restrict__ q, uint32_t qStride,
                              float *__restrict__ qVec, uint32_t lora,
                              uint32_t nope, uint32_t ropeDim,
                              const float *__restrict__ cosT,
                              const float *__restrict__ sinT,
                              const uint32_t *__restrict__ pos) {
        const uint32_t h = blockIdx.x;
        const uint32_t pairs = ropeDim / 2u;
        const float *src = qAbs + static_cast<size_t>(h) * lora;
        float *dst = qVec + static_cast<size_t>(h) * (lora + ropeDim);
        for (uint32_t i = threadIdx.x; i < lora; i += blockDim.x) dst[i] = src[i];
        const float *qe = q + static_cast<size_t>(h) * qStride + nope;
        const uint32_t p = *pos;
        const float *c = cosT + static_cast<size_t>(p) * pairs;
        const float *sn = sinT + static_cast<size_t>(p) * pairs;
        for (uint32_t d = threadIdx.x; d < pairs; d += blockDim.x) {
            const float a0 = qe[2u * d], b0 = qe[2u * d + 1u];
            dst[lora + 2u * d] = fmaf(a0, c[d], -b0 * sn[d]);
            dst[lora + 2u * d + 1u] = fmaf(a0, sn[d], b0 * c[d]);
        }
    }

    // Zero-extend each head's `cols`-wide row into `padCols`.  attn_k_b is 128
    // wide and the int8 GEMV wants a 256-wide activation row; a zero block
    // contributes exactly nothing to the dot, so the result is unchanged.
    // `src` is one row per head with stride `srcStride` floats (the q layout is
    // [head][nope + rope] = 192, of which only the first `cols` = 128 are the
    // nope part), `dst` is [head][padCols].  Getting srcStride wrong here reads
    // the nope slice of the wrong offset for every head past the first, which is
    // invisible at position 0 -- attention over a single position returns V
    // regardless of Q -- and destroys the model from position 1 on.
    __global__ void kDs2PadHeads(const float *__restrict__ src,
                                 float *__restrict__ dst, uint32_t heads,
                                 uint32_t srcStride, uint32_t cols,
                                 uint32_t padCols) {
        const uint32_t h = blockIdx.x;
        const float *s = src + static_cast<size_t>(h) * srcStride;
        float *d = dst + static_cast<size_t>(h) * padCols;
        for (uint32_t i = threadIdx.x; i < padCols; i += blockDim.x)
            d[i] = i < cols ? s[i] : 0.0f;
    }

    // Router + selection in one launch.
    //
    //   logits[r] = dot(routerRow(r), x)
    //   prob[r]   = sigmoid(logits[r])          (deepseek2 gating func 2)
    //   key[r]    = prob[r] + bias[r]           (selection is on probs + bias,
    //                                            not logits + bias)
    //   idx[0..topK) = the topK keys, descending
    //   w[k]      = prob[idx[k]] / sum_k prob[idx[k]]
    //
    // This is exactly the CPU reference's arithmetic, moved to the device so
    // the routing decision never reaches the host: the expert GEMV reads idx
    // from device memory.
    __global__ void kDs2RouterTopK(const float *__restrict__ router,
                                   const float *__restrict__ x,
                                   const float *__restrict__ bias,
                                   float *__restrict__ logitsOut,
                                   int32_t *__restrict__ idx,
                                   float *__restrict__ w, uint32_t hidden,
                                   uint32_t nExperts, uint32_t topK) {
        extern __shared__ float smem[];
        float *sProb = smem;          // nExperts
        float *sKey = smem + nExperts;// nExperts
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t nWarps = blockDim.x >> 5u;
        for (uint32_t r = warp; r < nExperts; r += nWarps) {
            const float *row = router + static_cast<size_t>(r) * hidden;
            float acc = 0.0f;
            for (uint32_t i = lane; i < hidden; i += 32u) acc = fmaf(row[i], x[i], acc);
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0u) {
                logitsOut[r] = acc;
                const float pr = 1.0f / (1.0f + __expf(-acc));
                sProb[r] = pr;
                sKey[r] = pr + (bias != nullptr ? bias[r] : 0.0f);
            }
        }
        __syncthreads();
        if (threadIdx.x != 0u) return;
        // Serial top-k over at most 64 keys: the selection is a total order on
        // (prob + bias) and this runs once per token.
        float sum = 0.0f;
        for (uint32_t k = 0; k < topK; ++k) {
            uint32_t best = 0u;
            float bestKey = -3.4e38f;
            for (uint32_t r = 0; r < nExperts; ++r) {
                if (sKey[r] > bestKey) {
                    bestKey = sKey[r];
                    best = r;
                }
            }
            idx[k] = static_cast<int32_t>(best);
            sum += sProb[best];
            sKey[best] = -3.4e38f;// consumed
        }
        const float inv = sum != 0.0f ? 1.0f / sum : 0.0f;
        for (uint32_t k = 0; k < topK; ++k) w[k] = sProb[idx[k]] * inv;
    }

    // ---- fused RMSNorm + Q8_1 emission -------------------------------------
    //
    // The decode graph normalizes the hidden row and immediately quantizes it for
    // five projections (q, kv_a, the routed gate/up, the shared expert's
    // gate/up).  Two launches become one, and the Q8_1 blocks are built from the
    // values still in registers.  The quantize math is the one
    // gemvQuantizeQ8F32 performs (d = amax/127, q = round(x/d), ds = {d, sum of
    // the floats}), so the bytes are identical to the two-kernel sequence.
    //
    // Requires blockDim == 1024 and n == 2 * blockDim / 3 * 2, i.e. n such that
    // every thread owns at most two elements and each warp owns whole 32-element
    // blocks: n = 1536 (the GigaChat hidden size).  The lane-to-block mapping is
    // the same one kRMSNormRowQ81 uses.
    __device__ __forceinline__ void kDs2EmitQ81(float v, uint8_t *blk, uint32_t lane) {
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = amax / 127.0f;
        reinterpret_cast<int8_t *>(blk + 4)[lane] =
                (amax == 0.0f) ? static_cast<int8_t>(0)
                               : static_cast<int8_t>(roundf(v / d));
        if (lane == 0u) {
            __half *ds = reinterpret_cast<__half *>(blk);
            ds[0] = __float2half(d);
            ds[1] = __float2half(sum);
        }
    }

    // y = rmsNorm(x, w) and q81 = Q8_1(y) in one launch.  blockDim 1024, n 1536.
    __global__ void kDs2NormQ81(const float *x, float *y, const float *w,
                                uint8_t *__restrict__ q81, uint32_t n, float eps) {
        extern __shared__ float ssum[];
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = x[i];
            acc = fmaf(v, v, acc);
        }
        ssum[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t st = blockDim.x / 2u; st > 0u; st >>= 1u) {
            if (threadIdx.x < st) ssum[threadIdx.x] += ssum[threadIdx.x + st];
            __syncthreads();
        }
        const float rms = rsqrtf(ssum[0] / static_cast<float>(n) + eps);
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t blocks = n / 32u;
        const uint32_t i0 = threadIdx.x;
        const float v0 = x[i0] * rms * w[i0];
        y[i0] = v0;
        kDs2EmitQ81(v0, q81 + (static_cast<size_t>(warp) % blocks) * 36u, lane);
        const uint32_t i1 = threadIdx.x + blockDim.x;
        if (i1 < n) {
            const float v1 = x[i1] * rms * w[i1];
            y[i1] = v1;
            // element i1 = threadIdx.x + blockDim.x lives in block
            // blockDim.x/32 + warp (warps 0..15, since i1 < n only for those).
            kDs2EmitQ81(v1,
                        q81 + static_cast<size_t>(blockDim.x / 32u + warp) * 36u,
                        lane);
        }
    }

    // a[i] = silu(a[i]) * b[i] and the Q8_1 blocks of the result, one launch.
    // One 32-thread block per 32-element block of the [rows][cols] matrix.  The
    // Q8_1 row stride is the PADDED block count (colsPadded/32), which is wider
    // than cols/32 for cols=1280 (48 against 40), so the destination block has to
    // be computed from the row, not from the linear block index.
    __global__ void kDs2SiluMulQ81(float *__restrict__ a, const float *__restrict__ b,
                                   uint8_t *__restrict__ q81, uint32_t cols,
                                   uint32_t colsPadded, uint32_t total) {
        const uint32_t i = blockIdx.x * 32u + threadIdx.x;
        if (i >= total) return;
        const float v = a[i];
        const float silu = (v / (1.0f + __expf(-v))) * b[i];
        a[i] = silu;
        const uint32_t row = i / cols;
        const uint32_t colBlk = (i - row * cols) / 32u;
        kDs2EmitQ81(silu,
                    q81 + (static_cast<size_t>(row) * (colsPadded / 32u) + colBlk) * 36u,
                    threadIdx.x);
    }

    // Per-head mat-vec with the weights held as fp16.
    //
    // attn_k_b (32 x 512 x 128) and attn_v_b (32 x 192 x 512) are the two MLA
    // absorption matrices: per-head, short rows, and only ~10 MB per layer.  The
    // int8 expert GEMV that served them read a single 210-byte block per block of
    // 128 threads, which measured ~116 GB/s (1.08 ms/token); at fp16 with 16-byte
    // loads the same bytes move at several hundred GB/s.  Both matrices are
    // dequantized once at upload, so the decode path pays no decode arithmetic.
    //
    // One warp per output row, 4 rows per block.  `xStride` is the per-head
    // activation stride in floats (cols for a packed per-head activation).
    __global__ void kDs2HeadMatVecF16(const __half *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ out, uint32_t nHeads,
                                      uint32_t rowsPer, uint32_t cols,
                                      uint32_t xStride) {
        const uint32_t h = blockIdx.x;
        const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
        if (h >= nHeads || row >= rowsPer) return;
        const __half *wr = w + (static_cast<size_t>(h) * rowsPer + row) * cols;
        const float *xv = x + static_cast<size_t>(h) * xStride;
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
#pragma unroll
        for (uint32_t o = 16u; o > 0u; o >>= 1u)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0u) out[static_cast<size_t>(h) * rowsPer + row] = acc;
    }

    // -----------------------------------------------------------------------
    // Split-KV MLA decode attention (see below for why).
    // -----------------------------------------------------------------------
    constexpr float kDs2Log2E = 1.4426950408889634f;

    // Full-warp sum, broadcast to every lane.  The broadcast is the whole point:
    // a down-shuffle alone leaves the total in lane 0 and a partial sum in every
    // other lane, and every lane then feeds its own `sc` into the online-softmax
    // rescale.  That error is invisible while a warp owns a single position (the
    // softmax of one element is 1 whatever the score), which is why it survived
    // the short-prompt checks and destroyed the model past `nChunks` positions.
    __device__ __forceinline__ float kDs2WarpSum(float v) {
#pragma unroll
        for (uint32_t o = 16u; o > 0u; o >>= 1u)
            v += __shfl_down_sync(0xffffffffu, v, o);
        return __shfl_sync(0xffffffffu, v, 0);
    }

    // One warp per (head, window).  HD = 576 (512 latent + 64 rope), HDV = 512.
    __global__ void kDs2MlaAttnSplit(const float *__restrict__ q,
                                     const float *__restrict__ kv,
                                     float *__restrict__ partAcc,
                                     float *__restrict__ partL,
                                     float *__restrict__ partM, uint32_t nHeads,
                                     const uint32_t *__restrict__ cachePos,
                                     float scale, uint32_t nChunks,
                                     uint32_t vStride) {
        constexpr uint32_t HD = 576;
        constexpr uint32_t HDV = 512;
        constexpr uint32_t NV = HD / 32u;
        constexpr uint32_t NVV = HDV / 32u;
        const uint32_t head = blockIdx.y * blockDim.y + threadIdx.y;
        const uint32_t chunk = blockIdx.x;
        const uint32_t lane = threadIdx.x;
        if (head >= nHeads || chunk >= nChunks) return;
        const uint32_t end = *cachePos;// last valid position
        const uint32_t len = end + 1u;
        const uint32_t per = (len + nChunks - 1u) / nChunks;
        const uint32_t lo = chunk * per;
        const uint32_t hi = min(len, lo + per);
        const float *qPtr = q + static_cast<size_t>(head) * HD;
        float acc[NVV];
#pragma unroll
        for (uint32_t i = 0; i < NVV; ++i) acc[i] = 0.0f;
        float m = -1e30f, l = 0.0f;
        for (uint32_t cs = lo; cs < hi; ++cs) {
            const float *kPtr = kv + static_cast<size_t>(cs) * HD;
            float sc = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i)
                sc = fmaf(qPtr[lane + i * 32u], kPtr[lane + i * 32u], sc);
            sc = kDs2WarpSum(sc) * scale;
            if (sc > m) {
                const float alpha = exp2f((m - sc) * kDs2Log2E);
                if (alpha != 1.0f) {
#pragma unroll
                    for (uint32_t i = 0; i < NVV; ++i) acc[i] *= alpha;
                }
                l *= alpha;
                m = sc;
            }
            const float pp = exp2f((sc - m) * kDs2Log2E);
            l += pp;
#pragma unroll
            for (uint32_t i = 0; i < NVV; ++i)
                acc[i] = fmaf(pp, kPtr[lane + i * 32u], acc[i]);
        }
        const size_t base = (static_cast<size_t>(head) * nChunks + chunk) * HDV;
#pragma unroll
        for (uint32_t i = 0; i < NVV; ++i) partAcc[base + lane + i * 32u] = acc[i];
        if (lane == 0u) {
            partL[static_cast<size_t>(head) * nChunks + chunk] = l;
            partM[static_cast<size_t>(head) * nChunks + chunk] =
                    l > 0.0f ? m : -1e30f;
        }
    }

    // Merge the per-window partials: one warp per head, lane-owned columns.
    __global__ void kDs2MlaAttnCombine(const float *__restrict__ partAcc,
                                       const float *__restrict__ partL,
                                       const float *__restrict__ partM,
                                       float *__restrict__ out, uint32_t nHeads,
                                       uint32_t nChunks) {
        constexpr uint32_t HDV = 512;
        constexpr uint32_t NVV = HDV / 32u;
        const uint32_t head = blockIdx.x * blockDim.y + threadIdx.y;
        const uint32_t lane = threadIdx.x;
        if (head >= nHeads) return;
        float m = -1e30f;
        for (uint32_t c = 0; c < nChunks; ++c)
            m = fmaxf(m, partM[static_cast<size_t>(head) * nChunks + c]);
        float acc[NVV];
#pragma unroll
        for (uint32_t i = 0; i < NVV; ++i) acc[i] = 0.0f;
        float l = 0.0f;
        for (uint32_t c = 0; c < nChunks; ++c) {
            const size_t idx = static_cast<size_t>(head) * nChunks + c;
            const float lc = partL[idx];
            if (lc <= 0.0f) continue;
            const float w = exp2f((partM[idx] - m) * kDs2Log2E);
            l += lc * w;
            const float *src = partAcc + (idx) *HDV;
#pragma unroll
            for (uint32_t i = 0; i < NVV; ++i)
                acc[i] = fmaf(w, src[lane + i * 32u], acc[i]);
        }
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float *dst = out + static_cast<size_t>(head) * HDV;
#pragma unroll
        for (uint32_t i = 0; i < NVV; ++i) dst[lane + i * 32u] = acc[i] * inv;
    }

    // hidden[i] += sd[i] + sum_k w[k] * ed[k][i]
    // The routed experts' down projections and the shared expert are summed
    // into the residual stream in one pass, matching the CPU reference's order
    // (per-expert `ffnOut += w*down`, then `h += ffnOut + shexp`).
    __global__ void kDs2FfnFinish(float *__restrict__ hidden,
                                  const float *__restrict__ ed,
                                  const float *__restrict__ w, uint32_t nUsed,
                                  const float *__restrict__ sd, uint32_t h) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= h) return;
        float acc = sd != nullptr ? sd[i] : 0.0f;
        for (uint32_t k = 0; k < nUsed; ++k)
            acc = fmaf(w[k], ed[static_cast<size_t>(k) * h + i], acc);
        hidden[i] += acc;
    }

}// namespace tinycoder::gpu
