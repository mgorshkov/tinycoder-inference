/*
 ⚡ TinyCoder AI

 Copyright (c) 2026 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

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

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace tinycoder::musegpu {

#if defined(__CUDACC__)

    // -----------------------------------------------------------------------
    // Device kernels for the gemma4 token path.
    //
    // The forward normalises each branch's OUTPUT and then adds it to the
    // residual, and its two block classes have different head widths (256 for the
    // sliding-window blocks, 512 for the full-attention ones).  Everything below
    // is sized for both, with the width as a template parameter where it matters.
    // -----------------------------------------------------------------------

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

    /// y = rmsNorm(x, w) and q81 = Q8_1(y), one launch.  Shared staging, so any n
    /// that fits shared memory works (hidden is 2560 here).
    __global__ void kMuseNormQ81(const float *__restrict__ x, const float *__restrict__ w,
                                 float *__restrict__ y, uint8_t *__restrict__ q81, uint32_t n,
                                 uint32_t rows, uint8_t *__restrict__ q81All, float eps) {
        extern __shared__ float sh[];
        const uint32_t row = blockIdx.x;
        if (row >= rows) return;
        const float *xr = x + static_cast<size_t>(row) * n;
        float *yr = y + static_cast<size_t>(row) * n;
        uint8_t *q = q81All != nullptr ? q81All + static_cast<size_t>(row) * (n / 32u) * 36u
                                       : q81;
        float acc = 0.0f;
        if (n == 2560u && blockDim.x == 256u) {
            // Unroll the fixed hidden width so the loads issue in parallel
            // instead of serialising behind the loop's accumulator dependency.
#pragma unroll
            for (uint32_t k = 0; k < 10u; ++k) {
                const float v = xr[threadIdx.x + k * 256u];
                acc = fmaf(v, v, acc);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                const float v = xr[i];
                acc = fmaf(v, v, acc);
            }
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(n) + eps);
        __syncthreads();
        if (n == 2560u && blockDim.x == 256u) {
#pragma unroll
            for (uint32_t k = 0; k < 10u; ++k) {
                const uint32_t i = threadIdx.x + k * 256u;
                const float v = xr[i] * rms * w[i];
                yr[i] = v;
                sh[i] = v;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                const float v = xr[i] * rms * w[i];
                yr[i] = v;
                sh[i] = v;
            }
        }
        __syncthreads();
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t warps = blockDim.x >> 5u;
        const uint32_t blocks = n / 32u;
        if (q == nullptr) return;// the batched-GEMM path never reads Q8_1
        if (n == 2560u && warps == 8u) {
#pragma unroll
            for (uint32_t k = 0; k < 10u; ++k) {
                const uint32_t b = warp + k * 8u;
                kMuseEmitQ81(sh[b * 32u + lane], q + static_cast<size_t>(b) * 36u, lane);
            }
        } else {
            for (uint32_t b = warp; b < blocks; b += warps)
                kMuseEmitQ81(sh[b * 32u + lane], q + static_cast<size_t>(b) * 36u, lane);
        }
    }

    /// residual += rmsNorm(branch, w).
    __global__ void kMusePostNormAdd(float *__restrict__ residual,
                                     const float *__restrict__ branch,
                                     const float *__restrict__ w, uint32_t n, uint32_t rows,
                                     float eps, float scale, uint8_t *__restrict__ q81) {
        extern __shared__ float sh[];
        const uint32_t row = blockIdx.x;
        if (row >= rows) return;
        float *res = residual + static_cast<size_t>(row) * n;
        const float *br = branch + static_cast<size_t>(row) * n;
        float vals[26];
        float acc = 0.0f;
        if (n == 6656u && blockDim.x == 256u) {
#pragma unroll
            for (uint32_t k = 0; k < 26u; ++k) {
                const float v = br[threadIdx.x + k * 256u];
                vals[k] = v;
                acc = fmaf(v, v, acc);
            }
        } else if (n == 2560u && blockDim.x == 256u) {
#pragma unroll
            for (uint32_t k = 0; k < 10u; ++k) {
                const float v = br[threadIdx.x + k * 256u];
                acc = fmaf(v, v, acc);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                const float v = br[i];
                acc = fmaf(v, v, acc);
            }
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(n) + eps);
        if (n == 6656u && blockDim.x == 256u) {
#pragma unroll
            for (uint32_t k = 0; k < 26u; ++k) {
                const uint32_t i = threadIdx.x + k * 256u;
                res[i] = (res[i] + vals[k] * rms * w[i]) * scale;
            }
        } else if (n == 2560u && blockDim.x == 256u) {
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
#pragma unroll
            for (uint32_t k = 0; k < 10u; ++k) {
                const uint32_t i = threadIdx.x + k * 256u;
                const float out = (res[i] + br[i] * rms * w[i]) * scale;
                res[i] = out;
                if (q81 != nullptr)
                    kMuseEmitQ81(out, q81 + static_cast<size_t>(warp + k * 8u) * 36u, lane);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
                res[i] = (res[i] + br[i] * rms * w[i]) * scale;
        }
    }

    /// gate = gelu(gate) * up, tanh form.  Also used for the per-layer input gate
    /// with `up` pointing at that layer's slice of the per-layer vector.
    __global__ void kMuseGeluMul(float *__restrict__ gate, const float *__restrict__ up,
                                 uint32_t n) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float v = gate[i];
        const float g =
                0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        gate[i] = g * up[i];
    }

    /// kMuseGeluMul plus the Q8_1 quantization row the following int8 GEMV reads.
    /// One warp per 32-value block; lanes past n emit a zero block (the padded
    /// tail int8Gemv expects).
    __global__ void kMuseGeluMulQ81(float *__restrict__ gate, const float *__restrict__ up,
                                    uint8_t *__restrict__ q81, uint32_t n, uint32_t nPadded) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t b = blockIdx.x * (blockDim.x >> 5u) + warp;
        const uint32_t base = b * 32u;
        if (base >= nPadded) return;
        if (base < n) {
            const uint32_t i = base + lane;
            const float v = gate[i];
            const float g =
                    0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            const float out = g * up[i];
            gate[i] = out;
            kMuseEmitQ81(out, q81 + static_cast<size_t>(b) * 36u, lane);
        } else {
            kMuseEmitQ81(0.0f, q81 + static_cast<size_t>(b) * 36u, lane);
        }
    }

    /// Per-layer input gate, batched and zero-padded in one pass:
    ///   dst[row][c] = gelu(gate[row][c]) * pe[row][layerBase + c]   for c < nEmbd
    ///   dst[row][c] = 0                                             beyond nEmbd
    /// The padding is what lets the 256-column projection back to hidden run as an
    /// int8Gemm (which requires 512 columns).
    __global__ void kMusePleGateMul(const float *__restrict__ gate, const float *__restrict__ pe,
                                    float *__restrict__ dst, uint32_t nEmbd, uint32_t pleStride,
                                    uint32_t layerBase, uint32_t padCols, uint32_t rows) {
        const uint32_t total = rows * padCols;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total) return;
        const uint32_t row = i / padCols;
        const uint32_t c = i - row * padCols;
        if (c >= nEmbd) {
            dst[i] = 0.0f;
            return;
        }
        const float v = gate[static_cast<size_t>(row) * nEmbd + c];
        const float g =
                0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        dst[i] = g * pe[static_cast<size_t>(row) * pleStride + layerBase + c];
    }

    /// Per-layer inputs: for each layer slice,
    ///   pe = rms(modelProj_slice) * projNorm / sqrt(2) + tokenRow * sqrt(nEmbd)/sqrt(2)
    __global__ void kMusePleCombine(float *__restrict__ dstPe, const float *__restrict__ modelProj,
                                    const float *__restrict__ tokenRow,
                                    const float *__restrict__ projNorm, uint32_t nEmbd,
                                    uint32_t layers, uint32_t rows, float eps) {
        extern __shared__ float sh[];
        // One block per (row, layer slice): the whole chunk is one launch.
        const uint32_t idx = blockIdx.x;
        if (idx >= layers * rows) return;
        const uint32_t row = idx / layers;
        const uint32_t l = idx - row * layers;
        const size_t ple = static_cast<size_t>(layers) * nEmbd;
        const float *src = modelProj + static_cast<size_t>(row) * ple +
                           static_cast<size_t>(l) * nEmbd;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < nEmbd; i += blockDim.x) {
            const float v = src[i];
            acc = fmaf(v, v, acc);
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(nEmbd) + eps);
        const float projScale = 0.70710678f;
        const float tokScale = sqrtf(static_cast<float>(nEmbd)) * projScale;
        float *dst = dstPe + static_cast<size_t>(row) * ple + static_cast<size_t>(l) * nEmbd;
        const float *tok = tokenRow + static_cast<size_t>(row) * ple +
                           static_cast<size_t>(l) * nEmbd;
        for (uint32_t i = threadIdx.x; i < nEmbd; i += blockDim.x)
            dst[i] = src[i] * rms * projNorm[i] * projScale + tok[i] * tokScale;
    }

    /// Split-KV attention for a short batch: each (row, head) is scanned by
    /// `kMuseSplitChunks` warps over disjoint position ranges, and the partials are
    /// merged afterwards.  One warp per (row, head) leaves 8 warps working in the
    /// whole grid for a decode step, so a 512-position scan costs ~20 ms/token; the
    /// split is what makes the scan parallel.
    constexpr uint32_t kMuseSplitChunks = 48u;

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

    /// Decode-step attention preparation in one launch: per-head RMS norm for Q
    /// (with qNorm) and RoPE on Q, the same norm+RoPE+store for the owning K/V
    /// block (kNorm, weightless V).  One block per head, 128 threads, the exact
    /// reduction tree of kMuseHeadNorm, so the arithmetic is unchanged; shared
    /// blocks launch only the Q heads until they own their K/V cache.
    template<uint32_t HD>
    __global__ void kMuseDecodeAttnPrep(
            float *__restrict__ q, const float *__restrict__ qNorm,
            float *__restrict__ k, const float *__restrict__ kNorm,
            float *__restrict__ v, __half *__restrict__ kDst,
            __half *__restrict__ vDst, const float *__restrict__ cosT,
            const float *__restrict__ sinT, uint32_t posArg,
            const uint32_t *posDev, uint32_t nHeads, uint32_t nKVHeads,
            uint32_t rowStride, uint32_t ownsKv, float eps) {
        __shared__ float sh[HD];
        const uint32_t tid = threadIdx.x;
        const uint32_t blk = blockIdx.x;
        const uint32_t pairs = HD / 2u;
        const uint32_t pos = posDev != nullptr ? *posDev : posArg;
        const float *c = cosT + static_cast<size_t>(pos) * pairs;
        const float *sn = sinT + static_cast<size_t>(pos) * pairs;
        if (blk < nHeads) {
            float *x = q + static_cast<size_t>(blk) * HD;
            float acc = 0.0f;
            for (uint32_t i = tid; i < HD; i += 128u) {
                const float t = x[i];
                acc = fmaf(t, t, acc);
            }
            sh[tid] = acc;
            __syncthreads();
            for (uint32_t s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) sh[tid] += sh[tid + s];
                __syncthreads();
            }
            const float rms = rsqrtf(sh[0] / static_cast<float>(HD) + eps);
            __syncthreads();
            for (uint32_t i = tid; i < HD; i += 128u)
                sh[i] = x[i] * rms * qNorm[i];
            __syncthreads();
            for (uint32_t j = tid; j < pairs; j += 128u) {
                const float x0 = sh[j], x1 = sh[j + pairs];
                x[j] = fmaf(x0, c[j], -x1 * sn[j]);
                x[j + pairs] = fmaf(x0, sn[j], x1 * c[j]);
            }
        } else if (blk < nHeads + nKVHeads) {
            const uint32_t h = blk - nHeads;
            float *x = k + static_cast<size_t>(h) * HD;
            float acc = 0.0f;
            for (uint32_t i = tid; i < HD; i += 128u) {
                const float t = x[i];
                acc = fmaf(t, t, acc);
            }
            sh[tid] = acc;
            __syncthreads();
            for (uint32_t s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) sh[tid] += sh[tid + s];
                __syncthreads();
            }
            const float rms = rsqrtf(sh[0] / static_cast<float>(HD) + eps);
            __syncthreads();
            for (uint32_t i = tid; i < HD; i += 128u)
                sh[i] = x[i] * rms * kNorm[i];
            __syncthreads();
            __half *dst = kDst + static_cast<size_t>(pos) * rowStride +
                          static_cast<size_t>(h) * HD;
            for (uint32_t j = tid; j < pairs; j += 128u) {
                const float x0 = sh[j], x1 = sh[j + pairs];
                dst[j] = __float2half(fmaf(x0, c[j], -x1 * sn[j]));
                dst[j + pairs] = __float2half(fmaf(x0, sn[j], x1 * c[j]));
            }
        } else {
            const uint32_t h = blk - nHeads - nKVHeads;
            float *x = v + static_cast<size_t>(h) * HD;
            float acc = 0.0f;
            for (uint32_t i = tid; i < HD; i += 128u) {
                const float t = x[i];
                acc = fmaf(t, t, acc);
            }
            sh[tid] = acc;
            __syncthreads();
            for (uint32_t s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) sh[tid] += sh[tid + s];
                __syncthreads();
            }
            const float rms = rsqrtf(sh[0] / static_cast<float>(HD) + eps);
            __half *dst = vDst + static_cast<size_t>(pos) * rowStride +
                          static_cast<size_t>(h) * HD;
            for (uint32_t i = tid; i < HD; i += 128u)
                dst[i] = __float2half(x[i] * rms);
        }
        (void) ownsKv;
    }

    /// Per-head RMS norm in place.  `w` null means weightless (the value path).
    __global__ void kMuseHeadNorm(float *__restrict__ x, const float *__restrict__ w,
                                  uint32_t heads, uint32_t headDim, uint32_t rows, float eps,
                                  uint32_t rowStride) {
        extern __shared__ float sh[];
        const uint32_t idx = blockIdx.x;
        if (idx >= heads * rows) return;
        const uint32_t row = idx / heads;
        const uint32_t h = idx - row * heads;
        float *v = x + static_cast<size_t>(row) * rowStride +
                   static_cast<size_t>(h) * headDim;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < headDim; i += blockDim.x) {
            const float t = v[i];
            acc = fmaf(t, t, acc);
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s2 = blockDim.x / 2u; s2 > 0u; s2 >>= 1u) {
            if (threadIdx.x < s2) sh[threadIdx.x] += sh[threadIdx.x + s2];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(headDim) + eps);
        for (uint32_t i = threadIdx.x; i < headDim; i += blockDim.x)
            v[i] = w != nullptr ? v[i] * rms * w[i] : v[i] * rms;
    }

    /// out[i] = tanh(x[i] / cap) * cap, the final logit softcap.
    __global__ void kMuseSoftcap(float *__restrict__ logits, uint32_t n, float cap) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float inv = 1.0f / cap;
        logits[i] = tanhf(logits[i] * inv) * cap;
    }

    /// x[i] *= s over a whole row (the per-layer output scale).
    __global__ void kMuseScale(float *__restrict__ x, uint32_t n, float s) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        x[i] *= s;
    }

    /// NEOX RoPE for one token's query heads: dim j rotates against j + headDim/2.
    __global__ void kMuseRoPEQ(float *__restrict__ q, const float *__restrict__ cosT,
                               const float *__restrict__ sinT, uint32_t heads,
                               uint32_t headDim, uint32_t pos0, const uint32_t *posDev,
                               uint32_t rows, uint32_t rowStride) {
        const uint32_t pairs = headDim / 2u;
        const uint32_t row = blockIdx.y;
        if (row >= rows) return;
        const uint32_t pos = (posDev != nullptr ? *posDev : pos0) + row;
        const float *c = cosT + static_cast<size_t>(pos) * pairs;
        const float *sn = sinT + static_cast<size_t>(pos) * pairs;
        const uint32_t total = heads * pairs;
        float *qRow = q + static_cast<size_t>(row) * rowStride;
        for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
             idx += blockDim.x * gridDim.x) {
            const uint32_t h = idx / pairs;
            const uint32_t j = idx - h * pairs;
            float *head = qRow + static_cast<size_t>(h) * headDim;
            const float x0 = head[2u * j], x1 = head[2u * j + 1u];
            head[2u * j] = fmaf(x0, c[j], -x1 * sn[j]);
            head[2u * j + 1u] = fmaf(x0, sn[j], x1 * c[j]);
        }
    }

    /// Store one token's K (rotated) and V (as-is) at cache row `pos`, f16.
    __global__ void kMuseStoreKV(const float *__restrict__ kSrc, const float *__restrict__ vSrc,
                                 __half *__restrict__ kDst, __half *__restrict__ vDst,
                                 uint32_t nKVHeads, uint32_t headDim, uint32_t rowStride,
                                 uint32_t pos0, const float *__restrict__ cosT,
                                 const float *__restrict__ sinT, const uint32_t *posDev,
                                 uint32_t rows, uint32_t ring) {
        const uint32_t row = blockIdx.y;
        if (row >= rows) return;
        const uint32_t pos = (posDev != nullptr ? *posDev : pos0) + row;
        const uint32_t dstRow = ring != 0 ? pos % ring : pos;
        const uint32_t pairs = headDim / 2u;
        const float *c = cosT + static_cast<size_t>(pos) * pairs;
        const float *sn = sinT + static_cast<size_t>(pos) * pairs;
        const uint32_t total = nKVHeads * headDim;
        const float *kRowIn = kSrc + static_cast<size_t>(row) * total;
        const float *vRowIn = vSrc + static_cast<size_t>(row) * total;
        for (uint32_t e = blockIdx.x * blockDim.x + threadIdx.x; e < total;
             e += blockDim.x * gridDim.x) {
            const uint32_t h = e / headDim;
            const uint32_t d = e - h * headDim;
            kDst[static_cast<size_t>(dstRow) * rowStride + e] = __float2half(kRowIn[e]);
            vDst[static_cast<size_t>(dstRow) * rowStride + e] = __float2half(vRowIn[e]);
            (void) h;
            (void) d;
        }
        // K's rotation needs both halves of each pair, so it runs in a second pass
        // over pairs (reading kSrc, writing kDst) rather than per element.
        const uint32_t totalPairs = nKVHeads * pairs;
        for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < totalPairs;
             idx += blockDim.x * gridDim.x) {
            const uint32_t h = idx / pairs;
            const uint32_t j = idx - h * pairs;
            const uint32_t base = h * headDim + 2u * j;
            const float k0 = kRowIn[base], k1 = kRowIn[base + 1u];
            kDst[static_cast<size_t>(dstRow) * rowStride + base] =
                    __float2half(fmaf(k0, c[j], -k1 * sn[j]));
            kDst[static_cast<size_t>(dstRow) * rowStride + base + 1u] =
                    __float2half(fmaf(k0, sn[j], k1 * c[j]));
        }
    }

    /// out[row] = dot(w + row*cols, x), for weights kept as f32.  The per-layer
    /// model projection arrives from the checkpoint as BF16 and the loader widens
    /// it to f32, so it is the one matrix in this model the int8 GEMV cannot read.
    __global__ void kMuseF32MatVec(const float *__restrict__ w, const float *__restrict__ x,
                                   float *__restrict__ out, uint32_t rows, uint32_t cols) {
        const uint32_t row = blockIdx.x;
        if (row >= rows) return;
        const float *wr = w + static_cast<size_t>(row) * cols;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x)
            acc = fmaf(wr[i], x[i], acc);
        __shared__ float sh[128];
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s2 = blockDim.x / 2u; s2 > 0u; s2 >>= 1u) {
            if (threadIdx.x < s2) sh[threadIdx.x] += sh[threadIdx.x + s2];
            __syncthreads();
        }
        if (threadIdx.x == 0u) out[row] = sh[0];
    }

    /// Same fp32 math for weights kept as raw BF16 (the per-layer model
    /// projection arrives BF16): expanding each 16-bit value to its exact f32
    /// bit pattern halves the bytes streamed from the device.
    __global__ void kMuseBf16MatVec(const uint16_t *__restrict__ w, const float *__restrict__ x,
                                    float *__restrict__ out, uint32_t rows, uint32_t cols) {
        const uint32_t row = blockIdx.x;
        if (row >= rows) return;
        const uint16_t *wr = w + static_cast<size_t>(row) * cols;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x)
            acc = fmaf(__uint_as_float(static_cast<uint32_t>(wr[i]) << 16), x[i], acc);
        __shared__ float sh[128];
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s2 = blockDim.x / 2u; s2 > 0u; s2 >>= 1u) {
            if (threadIdx.x < s2) sh[threadIdx.x] += sh[threadIdx.x + s2];
            __syncthreads();
        }
        if (threadIdx.x == 0u) out[row] = sh[0];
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

    /// SwiGLU activation (silu(gate) * up), Muse-Glimmer's FFN.
    __global__ void kMuseSiluMul(float *__restrict__ gate, const float *__restrict__ up,
                                 uint32_t n) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float v = gate[i];
        gate[i] = (v / (1.0f + expf(-v))) * up[i];
    }

    /// Silu(gate) * up plus the Q8_1 row the following int8 GEMV reads.
    __global__ void kMuseSiluMulQ81(float *__restrict__ gate, const float *__restrict__ up,
                                    uint8_t *__restrict__ q81, uint32_t n, uint32_t nPadded) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t b = blockIdx.x * (blockDim.x >> 5u) + warp;
        const uint32_t base = b * 32u;
        if (base >= nPadded) return;
        if (base < n) {
            const uint32_t i = base + lane;
            const float v = gate[i];
            const float out = (v / (1.0f + expf(-v))) * up[i];
            gate[i] = out;
            kMuseEmitQ81(out, q81 + static_cast<size_t>(b) * 36u, lane);
        } else {
            kMuseEmitQ81(0.0f, q81 + static_cast<size_t>(b) * 36u, lane);
        }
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

    /// RMSNorm + Q8_1 DS4 quantization in one pass (prefill projections).
    /// One block per row, 128 threads.  The transposed DS4 block layout is
    /// [kBlock][row][144 B]; each 128-thread iteration covers 512 columns.
    __global__ void kMuseNormQ8Ds4(const float *__restrict__ x,
                                   const float *__restrict__ w,
                                   uint8_t *__restrict__ yq, uint32_t rows,
                                   uint32_t cols, float eps,
                                   __half *__restrict__ f16Out = nullptr) {
        const uint32_t row = blockIdx.x;
        const uint32_t tid = threadIdx.x;
        const float *xr = x + static_cast<size_t>(row) * cols;
        float acc = 0.0f;
        for (uint32_t i = tid; i < cols; i += blockDim.x) {
            const float v = xr[i];
            acc = fmaf(v, v, acc);
        }
        __shared__ float sh[4];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if ((tid & 31u) == 0u) sh[tid >> 5u] = acc;
        __syncthreads();
        const float total = sh[0] + sh[1] + sh[2] + sh[3];
        const float rms = rsqrtf(total / static_cast<float>(cols) + eps);
        for (uint32_t base = 0; base < cols; base += 512u) {
            const uint32_t i00 = base + tid * 4u;
            const float v0 = xr[i00] * rms * w[i00];
            const float v1 = xr[i00 + 1u] * rms * w[i00 + 1u];
            const float v2 = xr[i00 + 2u] * rms * w[i00 + 2u];
            const float v3 = xr[i00 + 3u] * rms * w[i00 + 3u];
            if (f16Out != nullptr) {
                __half *dst = f16Out + static_cast<size_t>(row) * cols + i00;
                dst[0] = __float2half(v0);
                dst[1] = __float2half(v1);
                dst[2] = __float2half(v2);
                dst[3] = __float2half(v3);
            }
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                               fmaxf(fabsf(v2), fabsf(v3)));
            float sum = v0 + v1 + v2 + v3;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d_inv = 127.0f / amax;
            char4 q;
            q.x = static_cast<char>(roundf(v0 * d_inv));
            q.y = static_cast<char>(roundf(v1 * d_inv));
            q.z = static_cast<char>(roundf(v2 * d_inv));
            q.w = static_cast<char>(roundf(v3 * d_inv));
            const uint32_t kBlock = 4u * (base / 512u) + (tid >> 5u);
            const uint32_t qs = (tid * 4u) & 127u;
            const uint32_t ib = kBlock * rows + row;
            uint8_t *blk = yq + static_cast<size_t>(ib) * 144u;
            *reinterpret_cast<char4 *>(blk + 16u + qs) = q;
            if ((qs & 31u) == 0u) {
                const float d = 1.0f / d_inv;
                *reinterpret_cast<__half2 *>(blk + (qs / 32u) * 4u) =
                        __floats2half2_rn(d, sum);
            }
        }
    }

    /// Token-embedding dequant + scaleless RMSNorm (Muse's embed_norm).
    /// One block per token row; the row is dequantized into shared memory so
    /// the RMS pass does not re-read the Q4_K table.
    __global__ void kMuseEmbedQ4K(const uint8_t *__restrict__ embed,
                                  const int32_t *__restrict__ tokens,
                                  float *__restrict__ out, uint32_t seqLen,
                                  uint32_t hiddenSize, uint32_t blocksPerRow,
                                  uint32_t rowBytes, uint32_t vocabSize,
                                  float eps) {
        extern __shared__ float sh[];
        const uint32_t row = blockIdx.x;
        if (row >= seqLen) return;
        const int32_t t = tokens[row];
        if (t < 0 || static_cast<uint32_t>(t) >= vocabSize) return;
        const uint8_t *rp = embed + static_cast<size_t>(t) * rowBytes;
        float *o = out + static_cast<size_t>(row) * hiddenSize;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < hiddenSize; i += blockDim.x) {
            const uint32_t b = i / 256u;
            const uint32_t l = i & 255u;
            const uint32_t g = l >> 6u;
            const uint32_t sub = (l >> 5u) & 1u;
            const uint32_t byteInGroup = l & 31u;
            const uint8_t *blk = rp + static_cast<size_t>(b) * 144u;
            const float d = __half2float(*reinterpret_cast<const __half *>(blk));
            const float dmin =
                    __half2float(*reinterpret_cast<const __half *>(blk + 2));
            const uint8_t *q = blk + 4;
            uint8_t sc, mn;
            const int j = static_cast<int>(2u * g + sub);
            if (j < 4) {
                sc = q[j] & 63;
                mn = q[j + 4] & 63;
            } else {
                sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
                mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
            }
            const uint8_t byte = blk[16u + g * 32u + byteInGroup];
            const uint32_t code = (sub == 0u) ? (byte & 0x0Fu) : (byte >> 4);
            const float v = fmaf(d * static_cast<float>(sc),
                                 static_cast<float>(code),
                                 -dmin * static_cast<float>(mn));
            sh[i] = v;
            acc = fmaf(v, v, acc);
        }
        float *red = sh + hiddenSize;
        red[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(red[0] / static_cast<float>(hiddenSize) + eps);
        for (uint32_t i = threadIdx.x; i < hiddenSize; i += blockDim.x)
            o[i] = sh[i] * rms;
        (void) blocksPerRow;
    }

    /// Dequantize a Q4_K matrix into row-major fp16 (one 256-weight block per
    /// 256-thread block).  Used to build optional resident fp16 Q+gate twins.
    __global__ void kMuseDequantQ4KF16(const uint8_t *__restrict__ wq,
                                       __half *__restrict__ out, uint32_t rows,
                                       uint32_t cols) {
        const uint32_t blkIdx = blockIdx.x;
        const uint32_t row = blockIdx.y;
        const uint32_t l = threadIdx.x;
        const uint32_t col = blkIdx * 256u + l;
        if (row >= rows || col >= cols) return;
        const uint32_t blocksPerRow = cols / 256u;
        const uint8_t *blk = wq + static_cast<size_t>(row) * blocksPerRow * 144u +
                             static_cast<size_t>(blkIdx) * 144u;
        const float d = __half2float(*reinterpret_cast<const __half *>(blk));
        const float dmin =
                __half2float(*reinterpret_cast<const __half *>(blk + 2));
        const uint8_t *q = blk + 4;
        const uint32_t g = l >> 6u;
        const uint32_t sub = (l >> 5u) & 1u;
        const uint32_t byteInGroup = l & 31u;
        const int j = static_cast<int>(2u * g + sub);
        uint8_t sc, mn;
        if (j < 4) {
            sc = q[j] & 63;
            mn = q[j + 4] & 63;
        } else {
            sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
        const uint8_t byte = blk[16u + g * 32u + byteInGroup];
        const uint32_t code = (sub == 0u) ? (byte & 0x0Fu) : (byte >> 4);
        const float v = fmaf(d * static_cast<float>(sc),
                             static_cast<float>(code),
                             -dmin * static_cast<float>(mn));
        out[static_cast<size_t>(row) * cols + col] = __float2half(v);
    }

    /// out[i] *= sigmoid(gate[i]), Muse-Glimmer's attention output gate.
    __global__ void kMuseSigmoidMul(float *__restrict__ out, const float *__restrict__ gate,
                                    uint32_t n) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        out[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }

    /// out[i] *= sigmoid(gate[i]) plus the Q8_1 row the following o_proj GEMV reads.
    __global__ void kMuseSigmoidMulQ81(float *__restrict__ out, const float *__restrict__ gate,
                                       uint8_t *__restrict__ q81, uint32_t n,
                                       uint32_t nPadded) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t b = blockIdx.x * (blockDim.x >> 5u) + warp;
        const uint32_t base = b * 32u;
        if (base >= nPadded) return;
        if (base < n) {
            const uint32_t i = base + lane;
            const float v = out[i] / (1.0f + expf(-gate[i]));
            out[i] = v;
            kMuseEmitQ81(v, q81 + static_cast<size_t>(b) * 36u, lane);
        } else {
            kMuseEmitQ81(0.0f, q81 + static_cast<size_t>(b) * 36u, lane);
        }
    }

#endif// __CUDACC__

    // ---- host launchers (defined in cuda/muse/MuseGpu.cu) ----
    bool launchNormQ81(const float *x, const float *w, float *y, uint8_t *q81, uint32_t n,
                       uint32_t rows, float eps, cudaStream_t st);
    bool launchPostNormAdd(float *residual, const float *branch, const float *w, uint32_t n,
                           uint32_t rows, float eps, cudaStream_t st, float scale = 1.0f,
                           uint8_t *q81 = nullptr);
    bool launchGeluMul(float *gate, const float *up, uint32_t n, cudaStream_t st);
    bool launchGeluMulQ81(float *gate, const float *up, uint8_t *q81, uint32_t n,
                          uint32_t nPadded, cudaStream_t st);
    bool launchPleGateMul(const float *gate, const float *pe, float *dst, uint32_t nEmbd,
                          uint32_t pleStride, uint32_t layerBase, uint32_t padCols,
                          uint32_t rows, cudaStream_t st);
    bool launchPleCombine(float *dstPe, const float *modelProj, const float *tokenRow,
                          const float *projNorm, uint32_t nLayers, uint32_t nEmbd,
                          uint32_t rows, float eps, cudaStream_t st);
    bool launchHeadNorm(float *x, const float *w, uint32_t heads, uint32_t headDim,
                        uint32_t rows, float eps, cudaStream_t st,
                        uint32_t rowStride = 0);
    bool launchSiluMul(float *gate, const float *up, uint32_t n, cudaStream_t st);
    bool launchSiluMulQ81(float *gate, const float *up, uint8_t *q81, uint32_t n,
                          uint32_t nPadded, cudaStream_t st);
    bool launchSigmoidMul(float *out, const float *gate, uint32_t n, cudaStream_t st);
    bool launchSigmoidMulQ81(float *out, const float *gate, uint8_t *q81, uint32_t n,
                             uint32_t nPadded, cudaStream_t st);
    bool launchNormQ8Ds4(const float *x, const float *w, void *yq, uint32_t rows,
                         uint32_t cols, float eps, cudaStream_t st,
                         void *f16Out = nullptr);
    bool launchDequantQ4KF16(const void *wq, void *out, uint32_t rows, uint32_t cols,
                             cudaStream_t st);
    bool launchEmbedQ4K(const void *embed, const int32_t *tokens, float *out,
                        uint32_t rows, uint32_t hidden, uint32_t vocabSize,
                        float eps, cudaStream_t st);
    bool launchSoftcap(float *logits, uint32_t n, float cap, cudaStream_t st);
    bool launchScale(float *x, uint32_t n, float s, cudaStream_t st);
    bool launchRoPEQ(float *q, const float *cosT, const float *sinT, uint32_t heads,
                     uint32_t headDim, uint32_t pos, uint32_t rows, cudaStream_t st,
                     const uint32_t *posDev = nullptr, uint32_t rowStride = 0);
    bool launchStoreKV(const float *kSrc, const float *vSrc, void *kDst, void *vDst,
                       uint32_t nKVHeads, uint32_t headDim, uint32_t rowStride, uint32_t pos,
                       uint32_t rows, const float *cosT, const float *sinT,
                       cudaStream_t st, const uint32_t *posDev = nullptr,
                       uint32_t ring = 0);
    bool launchAttention(const float *q, const void *kCache, const void *vCache, float *out,
                         uint32_t nHeads, uint32_t nKVHeads, uint32_t headDim,
                         uint32_t rowStride, uint32_t pos, uint32_t rows, float scale,
                         cudaStream_t st, bool swa = false, uint32_t window = 0,
                         uint32_t ring = 0);
    bool launchAttentionGemm(const float *q, const void *kCache, const void *vCache,
                             float *out, void *q16, void *scores, void *p16,
                             void *cublasHandle, uint32_t nHeads, uint32_t nKVHeads,
                             uint32_t headDim, uint32_t rowStride, uint32_t rows,
                             float scale, cudaStream_t st, uint32_t qStride = 0,
                             bool swa = false, uint32_t window = 0);
    bool launchAttentionSplit(const float *q, const void *kCache, const void *vCache,
                              float *out, float *part, uint32_t nHeads, uint32_t nKVHeads,
                              uint32_t headDim, uint32_t rowStride, uint32_t pos,
                              uint32_t rows, float scale, cudaStream_t st,
                              const uint32_t *posDev = nullptr, uint8_t *q81 = nullptr,
                              bool swa = false, uint32_t window = 0, uint32_t ring = 0);
    bool launchDecodeAttnPrep(float *q, const float *qNorm, float *k,
                              const float *kNorm, float *v, void *kDst, void *vDst,
                              const float *cosT, const float *sinT, uint32_t pos,
                              const uint32_t *posDev, uint32_t nHeads, uint32_t nKVHeads,
                              uint32_t headDim, uint32_t rowStride, bool ownsKv, float eps,
                              cudaStream_t st);
    bool launchF32MatVec(const float *w, const float *x, float *out, uint32_t rows,
                         uint32_t cols, cudaStream_t st);
    bool launchBf16MatVec(const void *w, const float *x, float *out, uint32_t rows,
                          uint32_t cols, cudaStream_t st);

}// namespace tinycoder::musegpu
