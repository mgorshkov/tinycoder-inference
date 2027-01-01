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

// Muse attention device kernels and host launchers: the FMA warp path, the
// first-chunk materialised cuBLAS path, and the split-KV decode path.  The
// resident forward, prefill/token orchestration and the remaining host
// launchers stay in MuseGpu.cu.

#include "gpu/MuseGpu.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tinycoder::musegpu {

    // ---- attention device kernels, kept with their host launchers ----

    /// Emit one 32-value Q8_1 block (36 bytes: half d, half s, 32 int8), the
    /// layout every GEMV in this engine reads.
    __device__ __forceinline__ void kMuseEmitQ81(float v, uint8_t *blk, uint32_t lane) {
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

    /// Split-KV attention for a short batch: each (row, head) is scanned by
    /// `kMuseSplitChunks` warps over disjoint position ranges, and the partials are
    /// merged afterwards.  One warp per (row, head) leaves 8 warps working in the
    /// whole grid for a decode step, so a 512-position scan costs ~20 ms/token; the
    /// split is what makes the scan parallel.

    template<uint32_t HD>
    __global__ void kMuseAttentionSplit(const float *__restrict__ q,
                                        const __half *__restrict__ kCache,
                                        const __half *__restrict__ vCache,
                                        float *__restrict__ part,// [rows][nHeads][chunks][HD+2]
                                        uint32_t nHeads, uint32_t nKVHeads, uint32_t rowStride,
                                        uint32_t pos0, const uint32_t *posDev,
                                        uint32_t rows, float scale, bool swa,
                                        uint32_t window, uint32_t ring) {
        constexpr uint32_t NV = HD / 32u;
        const uint32_t s = blockIdx.x;
        const uint32_t warps = blockDim.y;
        const uint32_t wid = blockIdx.y * warps + threadIdx.y;
        const uint32_t chunk = wid % kMuseSplitChunks;
        const uint32_t head = wid / kMuseSplitChunks;
        const uint32_t lane = threadIdx.x;
        if (s >= rows || head >= nHeads) return;
        const uint32_t pos = (posDev != nullptr ? *posDev : pos0) + s;
        const uint32_t nPos = pos + 1u;
        const uint32_t loBase = (swa && nPos > window) ? nPos - window : 0u;
        const uint32_t per = (nPos - loBase + kMuseSplitChunks - 1u) / kMuseSplitChunks;
        const uint32_t lo = loBase + chunk * per;
        const uint32_t hi = min(lo + per, nPos);
        const uint32_t kvHead = head / (nHeads / nKVHeads);
        const float *qPtr = q + (static_cast<size_t>(s) * nHeads + head) * HD;
        float *out = part + ((static_cast<size_t>(s) * nHeads + head) * kMuseSplitChunks +
                             chunk) *
                                    (HD + 2u);
        if (lo >= hi) {
            if (lane == 0u) {
                out[HD] = -1e30f;
                out[HD + 1u] = 0.0f;
            }
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i)
                if (lane < 32u) out[lane + i * 32u] = 0.0f;
            return;
        }
        float acc[NV];
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) acc[i] = 0.0f;
        float m = -1e30f, l = 0.0f;
        for (uint32_t cs = lo; cs < hi; ++cs) {
            const size_t slot = swa ? static_cast<size_t>(cs % ring) : static_cast<size_t>(cs);
            const __half *kRow = kCache + slot * rowStride +
                                 static_cast<size_t>(kvHead) * HD;
            float sc = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i)
                sc = fmaf(qPtr[lane + i * 32u], __half2float(kRow[lane + i * 32u]), sc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
            sc *= scale;
            const __half *vRow = vCache + slot * rowStride +
                                 static_cast<size_t>(kvHead) * HD;
            if (sc > m) {
                const float al = exp2f((m - sc) * 1.4426950408889634f);
#pragma unroll
                for (uint32_t i = 0; i < NV; ++i) acc[i] *= al;
                l = l * al + 1.0f;
                m = sc;
#pragma unroll
                for (uint32_t i = 0; i < NV; ++i)
                    acc[i] = fmaf(1.0f, __half2float(vRow[lane + i * 32u]), acc[i]);
            } else {
                const float p = exp2f((sc - m) * 1.4426950408889634f);
                l += p;
#pragma unroll
                for (uint32_t i = 0; i < NV; ++i)
                    acc[i] = fmaf(p, __half2float(vRow[lane + i * 32u]), acc[i]);
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) out[lane + i * 32u] = acc[i];
        if (lane == 0u) {
            out[HD] = m;
            out[HD + 1u] = l;
        }
    }

    /// Merge the split partials: out = sum_j exp(m_j - M) * acc_j / sum_j exp(m_j - M) * l_j.
    template<uint32_t HD>
    __global__ void kMuseAttentionCombine(const float *__restrict__ part,
                                          float *__restrict__ out, uint32_t nHeads,
                                          uint32_t rows, uint8_t *__restrict__ q81) {
        constexpr uint32_t NV = HD / 32u;
        constexpr uint32_t NW = 4u;
        constexpr uint32_t K = NV / NW;
        __shared__ float sM[NW];
        __shared__ float sL;
        const uint32_t s = blockIdx.x;
        const uint32_t head = blockIdx.y;
        const uint32_t warp = threadIdx.y;
        const uint32_t lane = threadIdx.x;
        if (s >= rows || head >= nHeads) return;
        const float *base = part + (static_cast<size_t>(s) * nHeads + head) *
                                           kMuseSplitChunks * (HD + 2u);
        // Phase 1: max over the chunk maxima; max is exact and order-free.
        float M = -1e30f;
        for (uint32_t c = warp; c < kMuseSplitChunks; c += NW) {
            const float *p = base + static_cast<size_t>(c) * (HD + 2u);
            M = fmaxf(M, p[HD]);
        }
        if (lane == 0u) sM[warp] = M;
        __syncthreads();
        M = sM[0];
#pragma unroll
        for (uint32_t w = 1; w < NW; ++w) M = fmaxf(M, sM[w]);
        // Phase 2: each warp owns a subset of the 32-wide output strips and runs
        // the chunk accumulation in the original c = 0..47 order, so the result
        // is bit-identical while four warps share one head's work.
        float acc[K];
#pragma unroll
        for (uint32_t k = 0; k < K; ++k) acc[k] = 0.0f;
        float lSum = 0.0f;
        for (uint32_t c = 0; c < kMuseSplitChunks; ++c) {
            const float *p = base + static_cast<size_t>(c) * (HD + 2u);
            const float w = exp2f((p[HD] - M) * 1.4426950408889634f);
            if (warp == 0u) lSum += w * p[HD + 1u];
#pragma unroll
            for (uint32_t k = 0; k < K; ++k)
                acc[k] += w * p[lane + (warp + k * NW) * 32u];
        }
        if (warp == 0u && lane == 0u) sL = lSum;
        __syncthreads();
        const float inv = 1.0f / sL;
        float *o = out + (static_cast<size_t>(s) * nHeads + head) * HD;
#pragma unroll
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t i = warp + k * NW;
            const float val = acc[k] * inv;
            o[lane + i * 32u] = val;
            if (q81 != nullptr)
                kMuseEmitQ81(val, q81 + static_cast<size_t>(head * NV + i) * 36u, lane);
        }
    }

    /// One query per head over the block's own causal range, f16 cache, GQA.
    template<uint32_t HD>
    __global__ void kMuseAttention(const float *__restrict__ q,
                                   const __half *__restrict__ kCache,
                                   const __half *__restrict__ vCache, float *__restrict__ out,
                                   uint32_t nHeads, uint32_t nKVHeads, uint32_t rowStride,
                                   uint32_t pos0, uint32_t rows, float scale, bool swa,
                                   uint32_t window, uint32_t ring) {
        constexpr uint32_t NV = HD / 32u;
        const uint32_t s = blockIdx.x;
        const uint32_t warpId = blockIdx.y * blockDim.y + threadIdx.y;
        const uint32_t lane = threadIdx.x;
        if (s >= rows || warpId >= nHeads) return;
        // Causal bound: row s may attend up to its own absolute position.
        const uint32_t pos = pos0 + s;
        const uint32_t kvHead = warpId / (nHeads / nKVHeads);
        const float *qPtr = q + (static_cast<size_t>(s) * nHeads + warpId) * HD;
        float acc[NV];
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) acc[i] = 0.0f;
        float m = -1e30f, l = 0.0f;
        const uint32_t lo = (swa && pos + 1u > window) ? pos + 1u - window : 0u;
        for (uint32_t cs = lo; cs <= pos; ++cs) {
            const size_t slot = swa ? static_cast<size_t>(cs % ring) : static_cast<size_t>(cs);
            const __half *kRow = kCache + slot * rowStride +
                                 static_cast<size_t>(kvHead) * HD;
            float sc = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i)
                sc = fmaf(qPtr[lane + i * 32u], __half2float(kRow[lane + i * 32u]), sc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
            sc *= scale;
            const float mn = fmaxf(m, sc);
            const float al = exp2f((m - mn) * 1.4426950408889634f);
            if (al != 1.0f) {
#pragma unroll
                for (uint32_t i = 0; i < NV; ++i) acc[i] *= al;
            }
            l = l * al + exp2f((sc - mn) * 1.4426950408889634f);
            m = mn;
            const float p = exp2f((sc - m) * 1.4426950408889634f);
            const __half *vRow = vCache + slot * rowStride +
                                 static_cast<size_t>(kvHead) * HD;
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i)
                acc[i] = fmaf(p, __half2float(vRow[lane + i * 32u]), acc[i]);
        }
        const float inv = 1.0f / l;
        float *o = out + (static_cast<size_t>(s) * nHeads + warpId) * HD;
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) o[lane + i * 32u] = acc[i] * inv;
    }

    // -----------------------------------------------------------------------
    // Materialised prefill attention helpers (cuBLAS QK^T / PV).
    // -----------------------------------------------------------------------
    __global__ void kMuseF32ToF16(const float *__restrict__ x,
                                  __half *__restrict__ y, uint32_t rows,
                                  uint32_t cols, uint32_t xStride) {
        const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
        const uint64_t total = static_cast<uint64_t>(rows) * cols;
        if (idx >= total) return;
        const uint32_t row = static_cast<uint32_t>(idx / cols);
        const uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * cols);
        y[idx] = __float2half(x[static_cast<size_t>(row) * xStride + col]);
    }

    constexpr float kMuseLog2E = 1.4426950408889634f;

    // Warp-per-row causal softmax: one warp handles one (head, query) row,
    // four rows per 128-thread block.  This needs no shared-memory reduction
    // and avoids launching 16,384 blocks per layer at 512 tokens.
    __global__ void kMuseAttnSoftmaxCausalWarp(const float *__restrict__ scores,
                                               __half *__restrict__ pOut,
                                               uint32_t seqLen, uint32_t headStride,
                                               uint32_t cachePos, float scale,
                                               uint32_t nHeads, bool swa,
                                               uint32_t window) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t warpsPerBlock = blockDim.x >> 5u;
        const uint32_t idx = blockIdx.x * warpsPerBlock + warp;
        const uint32_t total = seqLen * nHeads;
        if (idx >= total) return;
        const uint32_t head = idx / seqLen;
        const uint32_t row = idx - head * seqLen;
        const size_t base = static_cast<size_t>(head) * headStride +
                            static_cast<size_t>(row) * seqLen;
        const float *s = scores + base;
        __half *p = pOut + base;
        uint32_t lim = cachePos + row;
        if (lim >= seqLen) lim = seqLen - 1u;
        const uint32_t lo = (swa && cachePos + row + 1u > window)
                                    ? cachePos + row + 1u - window
                                    : 0u;
        float mx = -1e30f;
        for (uint32_t c = lo + lane; c <= lim; c += 32u) mx = fmaxf(mx, s[c]);
#pragma unroll
        for (int o = 16; o; o >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        mx *= scale;
        float sum = 0.0f;
        for (uint32_t c = lo + lane; c <= lim; c += 32u)
            sum += exp2f((s[c] * scale - mx) * kMuseLog2E);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv = 1.0f / sum;
        for (uint32_t c = lo + lane; c <= lim; c += 32u)
            p[c] = __float2half(exp2f((s[c] * scale - mx) * kMuseLog2E) * inv);
        for (uint32_t c = lane; c < lo; c += 32u)
            p[c] = __float2half(0.0f);
        for (uint32_t c = lim + 1u + lane; c < seqLen; c += 32u)
            p[c] = __float2half(0.0f);
    }


    // -----------------------------------------------------------------------
    // Block-wise tensor-core attention for prompt chunks with prior context.
    // The first-chunk path above materialises one 512x512 score matrix; this
    // path walks the key range in 512-key blocks and keeps a running fp32
    // output plus (max, denominator) per (head, row), so the score scratch
    // stays 512x512 even at 10k or 1M context.
    // -----------------------------------------------------------------------
    __global__ void kMuseAttnOnlineInit(float *__restrict__ oAcc,
                                        float *__restrict__ mRow,
                                        float *__restrict__ lRow, uint32_t rows,
                                        uint32_t nHeads, uint32_t headDim) {
        const size_t oTotal = static_cast<size_t>(rows) * nHeads * headDim;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < oTotal; i += stride)
            oAcc[i] = 0.0f;
        const size_t mlTotal = static_cast<size_t>(nHeads) * rows;
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < mlTotal; i += stride) {
            mRow[i] = -1e30f;
            lRow[i] = 0.0f;
        }
    }

    __global__ void kMuseAttnGatherKVBlock(const __half *__restrict__ kCache,
                                           const __half *__restrict__ vCache,
                                           __half *__restrict__ kBlock,
                                           __half *__restrict__ vBlock,
                                           uint32_t rowStride, uint32_t kb,
                                           uint32_t blockRows, uint32_t ring) {
        const uint32_t i = blockIdx.y;
        if (i >= blockRows) return;
        const uint32_t slot = (kb + i) % ring;
        const uint32_t dst = i * rowStride;
        const uint32_t src = slot * rowStride;
        for (uint32_t e = blockIdx.x * blockDim.x + threadIdx.x; e < rowStride;
             e += gridDim.x * blockDim.x) {
            kBlock[dst + e] = kCache[src + e];
            vBlock[dst + e] = vCache[src + e];
        }
    }

    // One warp per (head, row): mask the causal/sliding-window bounds, update
    // the running row maximum and denominator, scale the running output by the
    // row's alpha, and write the unnormalised fp16 probabilities for PV.
    __global__ void kMuseAttnOnlineUpdate(const float *__restrict__ scores,
                                          __half *__restrict__ pOut,
                                          float *__restrict__ oAcc,
                                          float *__restrict__ mRow,
                                          float *__restrict__ lRow, uint32_t rows,
                                          uint32_t blockRows, uint32_t nHeads,
                                          uint32_t headDim, uint32_t pos, uint32_t kb,
                                          float scale, bool swa, uint32_t window) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t warpsPerBlock = blockDim.x >> 5u;
        const uint32_t idx = blockIdx.x * warpsPerBlock + warp;
        const uint32_t total = nHeads * rows;
        if (idx >= total) return;
        const uint32_t head = idx / rows;
        const uint32_t row = idx - head * rows;
        const size_t sBase = (static_cast<size_t>(head) * rows + row) * blockRows;
        const float *s = scores + sBase;
        __half *p = pOut + sBase;
        const uint32_t qLen = nHeads * headDim;
        float *o = oAcc + static_cast<size_t>(row) * qLen +
                   static_cast<size_t>(head) * headDim;
        const uint32_t qpos = pos + row;
        const uint32_t lo = (swa && qpos + 1u > window) ? qpos + 1u - window : 0u;
        const uint32_t blockHi = kb + blockRows - 1u;
        const uint32_t validLo = lo > kb ? lo : kb;
        const uint32_t validHi = qpos < blockHi ? qpos : blockHi;
        const bool hasValid = validLo <= validHi;
        const uint32_t mIdx = head * rows + row;
        const float oldM = mRow[mIdx];
        const float oldL = lRow[mIdx];
        float alpha = 1.0f;
        for (uint32_t c = lane; c < blockRows; c += 32u) p[c] = __float2half(0.0f);
        if (hasValid) {
            float bmax = -1e30f;
            for (uint32_t c = validLo + lane; c <= validHi; c += 32u)
                bmax = fmaxf(bmax, s[c - kb]);
#pragma unroll
            for (int off = 16; off; off >>= 1)
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, off));
            bmax *= scale;
            const float newM = fmaxf(oldM, bmax);
            alpha = (oldM <= -1e30f) ? 0.0f : exp2f((oldM - newM) * kMuseLog2E);
            float sum = 0.0f;
            for (uint32_t c = validLo + lane; c <= validHi; c += 32u) {
                const float pv =
                        exp2f((s[c - kb] * scale - newM) * kMuseLog2E);
                p[c - kb] = __float2half(pv);
                sum += pv;
            }
#pragma unroll
            for (int off = 16; off; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            // All 32 lanes have the same reduced values; only lane 0 owns the
            // row state so there is one writer per mRow/lRow element.
            if (lane == 0u) {
                mRow[mIdx] = newM;
                lRow[mIdx] = alpha * oldL + sum;
            }
        }
        if (alpha != 1.0f) {
            for (uint32_t d = lane; d < headDim; d += 32u) o[d] *= alpha;
        }
    }

    // oAcc and out may be the same buffer (the Muse prefill passes R.bAttnOut
    // for both), so neither pointer may be __restrict__.  Each thread reads
    // and writes its own element, making the in-place finalisation safe.
    __global__ void kMuseAttnOnlineFinalize(const float *oAcc,
                                            const float *__restrict__ lRow,
                                            float *out, uint32_t rows,
                                            uint32_t nHeads, uint32_t headDim) {
        const uint32_t qLen = nHeads * headDim;
        const size_t total = static_cast<size_t>(rows) * qLen;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += stride) {
            const uint32_t row = static_cast<uint32_t>(idx / qLen);
            const uint32_t col =
                    static_cast<uint32_t>(idx - static_cast<size_t>(row) * qLen);
            const uint32_t head = col / headDim;
            const float l = lRow[head * rows + row];
            out[idx] = l > 0.0f ? oAcc[idx] / l : 0.0f;
        }
    }

    bool launchAttention(const float *q, const void *kCache, const void *vCache, float *out,
                         uint32_t nHeads, uint32_t nKVHeads, uint32_t headDim,
                         uint32_t rowStride, uint32_t pos, uint32_t rows, float scale,
                         cudaStream_t st, bool swa, uint32_t window, uint32_t ring) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            rows == 0)
            return false;
        const dim3 grid(rows, (nHeads + 3u) / 4u);
        const dim3 block(32, 4);
        const __half *k = static_cast<const __half *>(kCache);
        const __half *v = static_cast<const __half *>(vCache);
        if (headDim == 128u) {
            kMuseAttention<128><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                        rowStride, pos, rows, scale, swa,
                                                        window, ring);
        } else if (headDim == 256u) {
            kMuseAttention<256><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                        rowStride, pos, rows, scale, swa,
                                                        window, ring);
        } else if (headDim == 512u) {
            kMuseAttention<512><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                        rowStride, pos, rows, scale, swa,
                                                        window, ring);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Materialised prefill attention: QK^T and PV run on the tensor cores via
    // cuBLAS fp16, with a causal softmax between them.  The warp-per-token
    // kernel does the same two GEMMs on the FMA pipe at ~1.9 TFLOPS; this is
    // the prefill-only replacement for rows >= 64 at pos 0 (the benchmark's
    // single 512-token chunk).  Shared with the generic GPU path, but K/V are
    // already fp16 here, so only Q is converted and the cache rows are read
    // directly.
    bool launchAttentionGemm(const float *q, const void *kCache, const void *vCache,
                             float *out, void *q16, void *scores, void *p16,
                             void *cublasHandle, uint32_t nHeads, uint32_t nKVHeads,
                             uint32_t headDim, uint32_t rowStride, uint32_t rows,
                             float scale, cudaStream_t st, uint32_t qStride,
                             bool swa, uint32_t window) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            q16 == nullptr || scores == nullptr || p16 == nullptr ||
            cublasHandle == nullptr || rows < 2u || rows > Resident::mMax ||
            nHeads == 0u || nKVHeads == 0u || (nHeads % nKVHeads) != 0u ||
            headDim != 128u || rowStride < nKVHeads * headDim)
            return false;
        const uint32_t qLen = nHeads * headDim;
        const uint32_t gw = nHeads / nKVHeads;
        const uint32_t s2 = rows * rows;
        if (qStride == 0) qStride = qLen;
        if (qStride < qLen) return false;
        const uint64_t qElems = static_cast<uint64_t>(rows) * qLen;
        kMuseF32ToF16<<<(qElems + 255u) / 256u, 256, 0, st>>>(
                q, static_cast<__half *>(q16), rows, qLen, qStride);
        cublasHandle_t h = static_cast<cublasHandle_t>(cublasHandle);
        if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return false;
        const float alpha = 1.0f, beta = 0.0f;
        const __half *k16 = static_cast<const __half *>(kCache);
        const __half *v16 = static_cast<const __half *>(vCache);
        __half *q16h = static_cast<__half *>(q16);
        __half *p16h = static_cast<__half *>(p16);
        float *sc = static_cast<float *>(scores);
        // One batched GEMM per KV head: the query heads that share a KV head
        // are interleaved in Q (stride headDim) and contiguous in the scores.
        // This replaces 32 single-head launches per GEMM with 2.
        for (uint32_t g = 0; g < nKVHeads; ++g) {
            if (cublasGemmStridedBatchedEx(
                        h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows),
                        static_cast<int>(rows), static_cast<int>(headDim), &alpha,
                        k16 + static_cast<size_t>(g) * headDim, CUDA_R_16F,
                        static_cast<int>(rowStride), 0LL,
                        q16h + static_cast<size_t>(g) * gw * headDim, CUDA_R_16F,
                        static_cast<int>(qLen), static_cast<long long>(headDim),
                        &beta,
                        sc + static_cast<size_t>(g) * gw * s2, CUDA_R_32F,
                        static_cast<int>(rows), static_cast<long long>(s2),
                        static_cast<int>(gw), CUDA_R_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        {
            const uint32_t warpsPerBlock = 4u;
            const uint32_t total = rows * nHeads;
            const uint32_t blocks = (total + warpsPerBlock - 1u) / warpsPerBlock;
            kMuseAttnSoftmaxCausalWarp<<<blocks, 32u * warpsPerBlock, 0, st>>>(
                    sc, p16h, rows, s2, 0u, scale, nHeads, swa, window);
        }
        for (uint32_t g = 0; g < nKVHeads; ++g) {
            if (cublasGemmStridedBatchedEx(
                        h, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(headDim),
                        static_cast<int>(rows), static_cast<int>(rows), &alpha,
                        v16 + static_cast<size_t>(g) * headDim, CUDA_R_16F,
                        static_cast<int>(rowStride), 0LL,
                        p16h + static_cast<size_t>(g) * gw * s2, CUDA_R_16F,
                        static_cast<int>(rows), static_cast<long long>(s2), &beta,
                        out + static_cast<size_t>(g) * gw * headDim, CUDA_R_32F,
                        static_cast<int>(qLen), static_cast<long long>(headDim),
                        static_cast<int>(gw), CUDA_R_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }


    // Block-wise tensor-core attention for p0 > 0 prompt chunks.  The score/P
    // scratch is one 512-key block, so memory is independent of context length;
    // the running output (oAcc) and the per-row (mRow, lRow) state carry the
    // online softmax across blocks.  The first-chunk path above is unchanged.
    bool launchAttentionGemmOnline(
            const float *q, const void *kCache, const void *vCache, float *out,
            float *oAcc, float *mRow, float *lRow, void *q16, void *scores, void *p16,
            void *kBlock, void *vBlock, void *cublasHandle, uint32_t nHeads,
            uint32_t nKVHeads, uint32_t headDim, uint32_t rowStride, uint32_t pos,
            uint32_t rows, float scale, cudaStream_t st, uint32_t qStride, bool swa,
            uint32_t window, uint32_t ring, uint32_t keyBlock) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            oAcc == nullptr || mRow == nullptr || lRow == nullptr || q16 == nullptr ||
            scores == nullptr || p16 == nullptr || kBlock == nullptr ||
            vBlock == nullptr || cublasHandle == nullptr || rows == 0 || nHeads == 0 ||
            nKVHeads == 0 || (nHeads % nKVHeads) != 0u || headDim != 128u ||
            rowStride < nKVHeads * headDim || keyBlock == 0)
            return false;
        const uint32_t qLen = nHeads * headDim;
        const uint32_t gw = nHeads / nKVHeads;
        if (qStride == 0) qStride = qLen;
        if (qStride < qLen) return false;
        const uint64_t qElems = static_cast<uint64_t>(rows) * qLen;
        kMuseF32ToF16<<<(qElems + 255u) / 256u, 256, 0, st>>>(
                q, static_cast<__half *>(q16), rows, qLen, qStride);
        const size_t oTotal = static_cast<size_t>(rows) * qLen;
        const size_t mlTotal = static_cast<size_t>(nHeads) * rows;
        const size_t initTotal = oTotal > mlTotal ? oTotal : mlTotal;
        const uint32_t initBlocks =
                static_cast<uint32_t>((initTotal + 255u) / 256u);
        kMuseAttnOnlineInit<<<initBlocks, 256, 0, st>>>(oAcc, mRow, lRow, rows, nHeads,
                                                        headDim);
        cublasHandle_t h = static_cast<cublasHandle_t>(cublasHandle);
        if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return false;
        const float alpha = 1.0f, betaZero = 0.0f, betaOne = 1.0f;
        const __half *k16 = static_cast<const __half *>(kCache);
        const __half *v16 = static_cast<const __half *>(vCache);
        __half *q16h = static_cast<__half *>(q16);
        __half *p16h = static_cast<__half *>(p16);
        float *sc = static_cast<float *>(scores);
        const uint32_t keyEnd = pos + rows - 1u;
        uint32_t loStart = 0u;
        if (swa && pos + 1u > window) loStart = pos + 1u - window;
        uint32_t firstKb = (loStart / keyBlock) * keyBlock;
        if (firstKb + keyBlock <= loStart) firstKb += keyBlock;
        for (uint32_t kb = firstKb; kb <= keyEnd; kb += keyBlock) {
            const uint32_t blockRows =
                    std::min<uint32_t>(keyBlock, keyEnd - kb + 1u);
            const __half *kBlk = nullptr;
            const __half *vBlk = nullptr;
            if (swa) {
                const dim3 grid((rowStride + 255u) / 256u, blockRows);
                kMuseAttnGatherKVBlock<<<grid, 256, 0, st>>>(
                        k16, v16, static_cast<__half *>(kBlock),
                        static_cast<__half *>(vBlock), rowStride, kb, blockRows, ring);
                kBlk = static_cast<const __half *>(kBlock);
                vBlk = static_cast<const __half *>(vBlock);
            } else {
                kBlk = k16 + static_cast<size_t>(kb) * rowStride;
                vBlk = v16 + static_cast<size_t>(kb) * rowStride;
            }
            for (uint32_t g = 0; g < nKVHeads; ++g) {
                if (cublasGemmStridedBatchedEx(
                            h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(blockRows),
                            static_cast<int>(rows), static_cast<int>(headDim), &alpha,
                            kBlk + static_cast<size_t>(g) * headDim, CUDA_R_16F,
                            static_cast<int>(rowStride), 0LL,
                            q16h + static_cast<size_t>(g) * gw * headDim, CUDA_R_16F,
                            static_cast<int>(qLen), static_cast<long long>(headDim),
                            &betaZero,
                            sc + static_cast<size_t>(g) * gw * rows * blockRows,
                            CUDA_R_32F, static_cast<int>(blockRows),
                            static_cast<long long>(rows) * blockRows,
                            static_cast<int>(gw), CUDA_R_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                    return false;
            }
            {
                const uint32_t warpsPerBlock = 4u;
                const uint32_t total = rows * nHeads;
                const uint32_t blocks = (total + warpsPerBlock - 1u) / warpsPerBlock;
                kMuseAttnOnlineUpdate<<<blocks, 32u * warpsPerBlock, 0, st>>>(
                        sc, p16h, oAcc, mRow, lRow, rows, blockRows, nHeads, headDim,
                        pos, kb, scale, swa, window);
            }
            for (uint32_t g = 0; g < nKVHeads; ++g) {
                if (cublasGemmStridedBatchedEx(
                            h, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(headDim),
                            static_cast<int>(rows), static_cast<int>(blockRows), &alpha,
                            vBlk + static_cast<size_t>(g) * headDim, CUDA_R_16F,
                            static_cast<int>(rowStride), 0LL,
                            p16h + static_cast<size_t>(g) * gw * rows * blockRows,
                            CUDA_R_16F, static_cast<int>(blockRows),
                            static_cast<long long>(rows) * blockRows, &betaOne,
                            oAcc + static_cast<size_t>(g) * gw * headDim, CUDA_R_32F,
                            static_cast<int>(qLen), static_cast<long long>(headDim),
                            static_cast<int>(gw), CUDA_R_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                    return false;
            }
        }
        const uint32_t outBlocks = static_cast<uint32_t>((oTotal + 255u) / 256u);
        kMuseAttnOnlineFinalize<<<outBlocks, 256, 0, st>>>(oAcc, lRow, out, rows, nHeads,
                                                           headDim);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchAttentionSplit(const float *q, const void *kCache, const void *vCache,
                              float *out, float *part, uint32_t nHeads, uint32_t nKVHeads,
                              uint32_t headDim, uint32_t rowStride, uint32_t pos,
                              uint32_t rows, float scale, cudaStream_t st,
                              const uint32_t *posDev, uint8_t *q81, bool swa,
                              uint32_t window, uint32_t ring) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            part == nullptr || rows == 0 || nHeads == 0)
            return false;
        const uint32_t warpsPerBlock = 4u;
        const uint32_t totalWarps = nHeads * kMuseSplitChunks;
        const dim3 gridS(rows, (totalWarps + warpsPerBlock - 1u) / warpsPerBlock);
        const dim3 blockS(32, warpsPerBlock);
        const dim3 gridC(rows, nHeads);
        const dim3 blockC(32, 4);
        const __half *k = static_cast<const __half *>(kCache);
        const __half *v = static_cast<const __half *>(vCache);
        if (headDim == 128u) {
            kMuseAttentionSplit<128><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads,
                                                               nKVHeads, rowStride, pos,
                                                               posDev, rows, scale, swa,
                                                               window, ring);
            kMuseAttentionCombine<128><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else if (headDim == 256u) {
            kMuseAttentionSplit<256><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads,
                                                               nKVHeads, rowStride, pos,
                                                               posDev, rows, scale, swa,
                                                               window, ring);
            kMuseAttentionCombine<256><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else if (headDim == 512u) {
            kMuseAttentionSplit<512><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads,
                                                               nKVHeads, rowStride, pos,
                                                               posDev, rows, scale, swa,
                                                               window, ring);
            kMuseAttentionCombine<512><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

}// namespace tinycoder::musegpu
