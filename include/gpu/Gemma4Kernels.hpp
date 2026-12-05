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

namespace tinycoder::gemma4gpu {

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
    __device__ __forceinline__ void kG4EmitQ81(float v, uint8_t *blk, uint32_t lane) {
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
    __global__ void kG4NormQ81(const float *__restrict__ x, const float *__restrict__ w,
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
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = xr[i];
            acc = fmaf(v, v, acc);
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(n) + eps);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = xr[i] * rms * w[i];
            yr[i] = v;
            sh[i] = v;
        }
        __syncthreads();
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t warps = blockDim.x >> 5u;
        const uint32_t blocks = n / 32u;
        if (q == nullptr) return;// the batched-GEMM path never reads Q8_1
        for (uint32_t b = warp; b < blocks; b += warps)
            kG4EmitQ81(sh[b * 32u + lane], q + static_cast<size_t>(b) * 36u, lane);
    }

    /// residual += rmsNorm(branch, w).
    __global__ void kG4PostNormAdd(float *__restrict__ residual,
                                   const float *__restrict__ branch,
                                   const float *__restrict__ w, uint32_t n, uint32_t rows,
                                   float eps) {
        extern __shared__ float sh[];
        const uint32_t row = blockIdx.x;
        if (row >= rows) return;
        float *res = residual + static_cast<size_t>(row) * n;
        const float *br = branch + static_cast<size_t>(row) * n;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = br[i];
            acc = fmaf(v, v, acc);
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(n) + eps);
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
            res[i] += br[i] * rms * w[i];
    }

    /// gate = gelu(gate) * up, tanh form.  Also used for the per-layer input gate
    /// with `up` pointing at that layer's slice of the per-layer vector.
    __global__ void kG4GeluMul(float *__restrict__ gate, const float *__restrict__ up,
                               uint32_t n) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float v = gate[i];
        const float g =
                0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        gate[i] = g * up[i];
    }

    /// Per-layer input gate, batched and zero-padded in one pass:
    ///   dst[row][c] = gelu(gate[row][c]) * pe[row][layerBase + c]   for c < nEmbd
    ///   dst[row][c] = 0                                             beyond nEmbd
    /// The padding is what lets the 256-column projection back to hidden run as an
    /// int8Gemm (which requires 512 columns).
    __global__ void kG4PleGateMul(const float *__restrict__ gate, const float *__restrict__ pe,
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
    __global__ void kG4PleCombine(float *__restrict__ dstPe, const float *__restrict__ modelProj,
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
    /// `kG4SplitChunks` warps over disjoint position ranges, and the partials are
    /// merged afterwards.  One warp per (row, head) leaves 8 warps working in the
    /// whole grid for a decode step, so a 512-position scan costs ~20 ms/token; the
    /// split is what makes the scan parallel.
    constexpr uint32_t kG4SplitChunks = 48u;

    template<uint32_t HD>
    __global__ void kG4AttentionSplit(const float *__restrict__ q,
                                      const __half *__restrict__ kCache,
                                      const __half *__restrict__ vCache,
                                      float *__restrict__ part,// [rows][nHeads][chunks][HD+2]
                                      uint32_t nHeads, uint32_t nKVHeads, uint32_t rowStride,
                                      uint32_t pos0, uint32_t rows, float scale) {
        constexpr uint32_t NV = HD / 32u;
        const uint32_t s = blockIdx.x;
        const uint32_t warps = blockDim.y;
        const uint32_t wid = blockIdx.y * warps + threadIdx.y;
        const uint32_t chunk = wid % kG4SplitChunks;
        const uint32_t head = wid / kG4SplitChunks;
        const uint32_t lane = threadIdx.x;
        if (s >= rows || head >= nHeads) return;
        const uint32_t pos = pos0 + s;
        const uint32_t nPos = pos + 1u;
        const uint32_t per = (nPos + kG4SplitChunks - 1u) / kG4SplitChunks;
        const uint32_t lo = chunk * per;
        const uint32_t hi = min(lo + per, nPos);
        const uint32_t kvHead = head / (nHeads / nKVHeads);
        const float *qPtr = q + (static_cast<size_t>(s) * nHeads + head) * HD;
        float *out = part + ((static_cast<size_t>(s) * nHeads + head) * kG4SplitChunks +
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
            const __half *kRow = kCache + static_cast<size_t>(cs) * rowStride +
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
            const __half *vRow = vCache + static_cast<size_t>(cs) * rowStride +
                                 static_cast<size_t>(kvHead) * HD;
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i)
                acc[i] = fmaf(p, __half2float(vRow[lane + i * 32u]), acc[i]);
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
    __global__ void kG4AttentionCombine(const float *__restrict__ part,
                                        float *__restrict__ out, uint32_t nHeads,
                                        uint32_t rows) {
        constexpr uint32_t NV = HD / 32u;
        const uint32_t s = blockIdx.x;
        const uint32_t head = blockIdx.y * blockDim.y + threadIdx.y;
        const uint32_t lane = threadIdx.x;
        if (s >= rows || head >= nHeads) return;
        float M = -1e30f;
        for (uint32_t c = 0; c < kG4SplitChunks; ++c) {
            const float *p = part + ((static_cast<size_t>(s) * nHeads + head) *
                                             kG4SplitChunks +
                                     c) * (HD + 2u);
            // m is broadcast from lane 0 of the chunk's writer; read it redundantly.
            M = fmaxf(M, p[HD]);
        }
        float acc[NV];
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) acc[i] = 0.0f;
        float lSum = 0.0f;
        for (uint32_t c = 0; c < kG4SplitChunks; ++c) {
            const float *p = part + ((static_cast<size_t>(s) * nHeads + head) *
                                             kG4SplitChunks +
                                     c) * (HD + 2u);
            const float w = exp2f((p[HD] - M) * 1.4426950408889634f);
            lSum += w * p[HD + 1u];
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i) acc[i] += w * p[lane + i * 32u];
        }
        const float inv = 1.0f / lSum;
        float *o = out + (static_cast<size_t>(s) * nHeads + head) * HD;
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) o[lane + i * 32u] = acc[i] * inv;
    }

    /// Per-head RMS norm in place.  `w` null means weightless (the value path).
    __global__ void kG4HeadNorm(float *__restrict__ x, const float *__restrict__ w,
                                uint32_t heads, uint32_t headDim, uint32_t rows, float eps) {
        extern __shared__ float sh[];
        const uint32_t idx = blockIdx.x;
        if (idx >= heads * rows) return;
        const uint32_t row = idx / heads;
        const uint32_t h = idx - row * heads;
        float *v = x + (static_cast<size_t>(row) * heads + h) * headDim;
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
    __global__ void kG4Softcap(float *__restrict__ logits, uint32_t n, float cap) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float inv = 1.0f / cap;
        logits[i] = tanhf(logits[i] * inv) * cap;
    }

    /// x[i] *= s over a whole row (the per-layer output scale).
    __global__ void kG4Scale(float *__restrict__ x, uint32_t n, float s) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        x[i] *= s;
    }

    /// NEOX RoPE for one token's query heads: dim j rotates against j + headDim/2.
    __global__ void kG4RoPEQ(float *__restrict__ q, const float *__restrict__ cosT,
                             const float *__restrict__ sinT, uint32_t heads,
                             uint32_t headDim, uint32_t pos0, uint32_t rows) {
        const uint32_t pairs = headDim / 2u;
        const uint32_t row = blockIdx.y;
        if (row >= rows) return;
        const uint32_t pos = pos0 + row;
        const float *c = cosT + static_cast<size_t>(pos) * pairs;
        const float *sn = sinT + static_cast<size_t>(pos) * pairs;
        const uint32_t total = heads * pairs;
        float *qRow = q + static_cast<size_t>(row) * heads * headDim;
        for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
             idx += blockDim.x * gridDim.x) {
            const uint32_t h = idx / pairs;
            const uint32_t j = idx - h * pairs;
            float *head = qRow + static_cast<size_t>(h) * headDim;
            const float x0 = head[j], x1 = head[j + pairs];
            head[j] = fmaf(x0, c[j], -x1 * sn[j]);
            head[j + pairs] = fmaf(x0, sn[j], x1 * c[j]);
        }
    }

    /// Store one token's K (rotated) and V (as-is) at cache row `pos`, f16.
    __global__ void kG4StoreKV(const float *__restrict__ kSrc, const float *__restrict__ vSrc,
                               __half *__restrict__ kDst, __half *__restrict__ vDst,
                               uint32_t nKVHeads, uint32_t headDim, uint32_t rowStride,
                               uint32_t pos0, const float *__restrict__ cosT,
                               const float *__restrict__ sinT, uint32_t rows) {
        const uint32_t row = blockIdx.y;
        if (row >= rows) return;
        const uint32_t pos = pos0 + row;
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
            kDst[static_cast<size_t>(pos) * rowStride + e] = __float2half(kRowIn[e]);
            vDst[static_cast<size_t>(pos) * rowStride + e] = __float2half(vRowIn[e]);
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
            const uint32_t base = h * headDim + j;
            const float k0 = kRowIn[base], k1 = kRowIn[base + pairs];
            kDst[static_cast<size_t>(pos) * rowStride + base] =
                    __float2half(fmaf(k0, c[j], -k1 * sn[j]));
            kDst[static_cast<size_t>(pos) * rowStride + base + pairs] =
                    __float2half(fmaf(k0, sn[j], k1 * c[j]));
        }
    }

    /// out[row] = dot(w + row*cols, x), for weights kept as f32.  The per-layer
    /// model projection arrives from the checkpoint as BF16 and the loader widens
    /// it to f32, so it is the one matrix in this model the int8 GEMV cannot read.
    __global__ void kG4F32MatVec(const float *__restrict__ w, const float *__restrict__ x,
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

    /// One query per head over the block's own causal range, f16 cache, GQA.
    template<uint32_t HD>
    __global__ void kG4Attention(const float *__restrict__ q,
                                 const __half *__restrict__ kCache,
                                 const __half *__restrict__ vCache, float *__restrict__ out,
                                 uint32_t nHeads, uint32_t nKVHeads, uint32_t rowStride,
                                 uint32_t pos0, uint32_t rows, float scale) {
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
        for (uint32_t cs = 0; cs <= pos; ++cs) {
            const __half *kRow = kCache + static_cast<size_t>(cs) * rowStride +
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
            const __half *vRow = vCache + static_cast<size_t>(cs) * rowStride +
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

#endif// __CUDACC__

    // ---- host launchers (defined in cuda/gemma4/Gemma4Gpu.cu) ----
    bool launchNormQ81(const float *x, const float *w, float *y, uint8_t *q81, uint32_t n,
                       uint32_t rows, float eps, cudaStream_t st);
    bool launchPostNormAdd(float *residual, const float *branch, const float *w, uint32_t n,
                           uint32_t rows, float eps, cudaStream_t st);
    bool launchGeluMul(float *gate, const float *up, uint32_t n, cudaStream_t st);
    bool launchPleGateMul(const float *gate, const float *pe, float *dst, uint32_t nEmbd,
                          uint32_t pleStride, uint32_t layerBase, uint32_t padCols,
                          uint32_t rows, cudaStream_t st);
    bool launchPleCombine(float *dstPe, const float *modelProj, const float *tokenRow,
                          const float *projNorm, uint32_t nLayers, uint32_t nEmbd,
                          uint32_t rows, float eps, cudaStream_t st);
    bool launchHeadNorm(float *x, const float *w, uint32_t heads, uint32_t headDim,
                        uint32_t rows, float eps, cudaStream_t st);
    bool launchSoftcap(float *logits, uint32_t n, float cap, cudaStream_t st);
    bool launchScale(float *x, uint32_t n, float s, cudaStream_t st);
    bool launchRoPEQ(float *q, const float *cosT, const float *sinT, uint32_t heads,
                     uint32_t headDim, uint32_t pos, uint32_t rows, cudaStream_t st);
    bool launchStoreKV(const float *kSrc, const float *vSrc, void *kDst, void *vDst,
                       uint32_t nKVHeads, uint32_t headDim, uint32_t rowStride, uint32_t pos,
                       uint32_t rows, const float *cosT, const float *sinT,
                       cudaStream_t st);
    bool launchAttention(const float *q, const void *kCache, const void *vCache, float *out,
                         uint32_t nHeads, uint32_t nKVHeads, uint32_t headDim,
                         uint32_t rowStride, uint32_t pos, uint32_t rows, float scale,
                         cudaStream_t st);
    bool launchAttentionSplit(const float *q, const void *kCache, const void *vCache,
                              float *out, float *part, uint32_t nHeads, uint32_t nKVHeads,
                              uint32_t headDim, uint32_t rowStride, uint32_t pos,
                              uint32_t rows, float scale, cudaStream_t st);
    bool launchF32MatVec(const float *w, const float *x, float *out, uint32_t rows,
                         uint32_t cols, cudaStream_t st);

}// namespace tinycoder::gemma4gpu
