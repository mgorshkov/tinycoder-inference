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

// ============================================================================
// NVIDIA-Nemotron-Labs Dory2.0-4B resident CUDA engine.
//
// Host-orchestrated, device-resident: every weight, K/V slot and recurrent
// state lives on the device, and one call enqueues one batch of tokens.  The
// layout mirrors ModelDory2.cpp (the CPU reference), which is what the logits
// probe compares against.
//
// Batch strategy: a prompt is processed in 128-token chunks.
//   * projections go through int8Gemm (rows padded to the 128-row tile;
//     ssm_alpha/beta and the adapter up-projection have device copies padded
//     to the tile/column contract) or int8Gemv for the 1..7 token decode case;
//   * the gated delta product recurrence is one kernel per virtual GDP layer,
//     one block per value head, the per-head [sv, sk] state kept in registers;
//   * full attention is one warp per (token, query head) over the f32 K/V
//     cache, causal, no RoPE (the architecture is NoPE);
//   * the loop seam is token-wise, so it is applied to the whole chunk at once.
// ============================================================================

#include "gpu/DoryGpu.hpp"

#include "Int8Gemm.hpp"
#include "IModelLoader.hpp"
#include "Model.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace tinycoder::dorygpu {

    constexpr uint32_t kChunk = 512u;
    constexpr uint32_t kMaxConvK = 8u;

    struct DevBlock {
        char kind = '-';
        float *norm = nullptr;
        // Per-loop conditioning vectors already include the +1 scale for
        // gamma and gate (the reference uses scale_bias(x, 1, 1)).
        float *gamma = nullptr;      // [nLoops][hidden]
        float *beta = nullptr;       // [nLoops][hidden]
        float *gate = nullptr;       // [nLoops][hidden]
        float *adapterGate = nullptr;// [nLoops][rank]
        uint32_t typeQ = 0, typeK = 0, typeV = 0, typeO = 0, typeGate = 0;
        uint32_t typeFfnUp = 0, typeFfnDown = 0;
        uint32_t typeSsmAlpha = 0, typeSsmBeta = 0, typeSsmOut = 0;
        uint32_t typeAdapterUp = 0, typeAdapterDown = 0;
        const void *wq = nullptr;
        const void *wk = nullptr;
        const void *wv = nullptr;
        const void *wo = nullptr;
        const void *wgate = nullptr;
        const void *ffnUp = nullptr;
        const void *ffnDown = nullptr;
        const void *ssmAlpha = nullptr;// padded to 128 rows
        const void *ssmBeta = nullptr; // padded to 384 rows
        const void *ssmOut = nullptr;
        const void *adapterUp = nullptr;// columns padded to 512
        const void *adapterDown = nullptr;
        float *ssmConv = nullptr;// [convChannels][convKernel]
        float *ssmA = nullptr;   // [hv]
        float *ssmDt = nullptr;  // [hv]
        float *ssmNorm = nullptr;// [valueDim]
    };

    struct Resident {
        bool built = false;
        const void *owner = nullptr;
        cudaStream_t stream = nullptr;

        // Geometry
        uint32_t hidden = 0, nHeads = 0, nKVHeads = 0, headDim = 0;
        uint32_t vocab = 0, inter = 0, nLayers = 0;
        uint32_t hk = 0, hv = 0, sk = 0, sv = 0, m = 0;
        uint32_t valueDim = 0, keyDim = 0, kDim = 0, vDim = 0;
        uint32_t convChannels = 0, convKernel = 0;
        uint32_t nInput = 0, nRecurrent = 0, nOutput = 0;
        uint32_t nLoops = 0, maxLoops = 0, nCond = 0, rank = 0;
        uint32_t maxSeqLen = 0, nKvSlots = 0, nGdpSlots = 0, nVirtual = 0;
        bool lastLoopKv = false;
        bool mixing = false;
        float eps = 1e-5f;
        std::string pattern;

        // Global weights
        const void *stateUpdate = nullptr;
        float *stateUpdateBias = nullptr;
        float *alpha = nullptr;
        float *entryNorm = nullptr; // [hidden]
        float *entryGamma = nullptr;// [nLoops][hidden]
        float *entryBeta = nullptr; // [nLoops][hidden]
        float *entryMix = nullptr;  // [nLoops][hidden] (null when !mixing)
        float *exitGate = nullptr;  // [nLoops][hidden]
        const void *lmHead = nullptr;
        uint32_t lmHeadType = 0;
        bool lmHeadTied = false;
        float *finalNorm = nullptr;

        std::vector<DevBlock> blocks;

        // Runtime state
        float *kvK = nullptr;
        float *kvV = nullptr;
        float *gdnState = nullptr;
        float *convState = nullptr;

        // Scratch (sized for kChunk tokens)
        float *dX = nullptr;
        float *dInputH = nullptr;
        float *dState = nullptr;
        float *dLoopInput = nullptr;
        float *dNorm = nullptr;
        float *dBranch = nullptr;
        float *dBlend = nullptr;
        float *dAdapterA = nullptr;
        float *dAdapterApad = nullptr;
        float *dAdapterOut = nullptr;
        float *dPQ = nullptr;
        float *dPK = nullptr;
        float *dPV = nullptr;
        float *dPZ = nullptr;
        float *dAttnOut = nullptr;
        float *dConvOut = nullptr;
        float *dQN = nullptr;
        float *dKN = nullptr;
        float *dAlphaRaw = nullptr;
        float *dBetaRaw = nullptr;
        float *dFfnAct = nullptr;
        float *dGdpOut = nullptr;
        float *dLogits = nullptr;
        void *dQ81 = nullptr;// activation-quantization scratch (Q8_1/DS4 layout)
        std::vector<float> hEmb;

        std::string why;
    };

    namespace {

        Resident *gResident = nullptr;

        // ------------------------------------------------------------------
        // Device kernels
        // ------------------------------------------------------------------
        __global__ void kDoryRmsCond(const float *__restrict__ x,
                                     const float *__restrict__ w,
                                     const float *__restrict__ gamma,
                                     const float *__restrict__ beta,
                                     float *__restrict__ y, uint32_t n,
                                     uint32_t rows, float eps) {
            const uint32_t row = blockIdx.x;
            if (row >= rows) return;
            const float *xr = x + static_cast<size_t>(row) * n;
            float *yr = y + static_cast<size_t>(row) * n;
            float sum = 0.0f;
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) sum += xr[i] * xr[i];
            __shared__ float sh[256];
            sh[threadIdx.x] = sum;
            __syncthreads();
            for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
                __syncthreads();
            }
            const float inv = 1.0f / sqrtf(sh[0] / static_cast<float>(n) + eps);
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                float v = xr[i] * inv * w[i];
                if (gamma != nullptr) v *= gamma[i];
                if (beta != nullptr) v += beta[i];
                yr[i] = v;
            }
        }

        __global__ void kDoryEntryMix(const float *__restrict__ loopIn,
                                      const float *__restrict__ w,
                                      const float *__restrict__ gamma,
                                      const float *__restrict__ beta,
                                      const float *__restrict__ mix,
                                      const float *__restrict__ inputH,
                                      float *__restrict__ y, uint32_t n,
                                      uint32_t rows, float eps) {
            const uint32_t row = blockIdx.x;
            if (row >= rows) return;
            const float *xr = loopIn + static_cast<size_t>(row) * n;
            float *yr = y + static_cast<size_t>(row) * n;
            float sum = 0.0f;
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) sum += xr[i] * xr[i];
            __shared__ float sh[256];
            sh[threadIdx.x] = sum;
            __syncthreads();
            for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
                __syncthreads();
            }
            const float inv = 1.0f / sqrtf(sh[0] / static_cast<float>(n) + eps);
            const float *ih = inputH + static_cast<size_t>(row) * n;
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                float v = xr[i] * inv * w[i] * gamma[i] + beta[i];
                if (mix != nullptr) v += ih[i] * mix[i];
                yr[i] = v;
            }
        }

        __global__ void kDoryAdd(float *__restrict__ x, const float *__restrict__ y,
                                 size_t n) {
            for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += static_cast<size_t>(gridDim.x) * blockDim.x)
                x[i] += y[i];
        }

        __global__ void kDoryGateAdd(float *__restrict__ x,
                                     const float *__restrict__ branch,
                                     const float *__restrict__ gate, uint32_t n,
                                     uint32_t rows) {
            const size_t total = static_cast<size_t>(rows) * n;
            for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
                 idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
                const uint32_t i = static_cast<uint32_t>(idx % n);
                const float g = gate != nullptr ? gate[i] : 1.0f;
                x[idx] += branch[idx] * g;
            }
        }

        __global__ void kDoryStateBlend(float *__restrict__ state,
                                        const float *__restrict__ cur,
                                        const float *__restrict__ proj,
                                        const float *__restrict__ projBias,
                                        const float *__restrict__ alpha,
                                        const float *__restrict__ exitGate,
                                        uint32_t n, uint32_t rows) {
            const size_t total = static_cast<size_t>(rows) * n;
            for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
                 idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
                const uint32_t i = static_cast<uint32_t>(idx % n);
                const float b = (1.0f / (1.0f + expf(-(proj[idx] + projBias[i])))) *
                                alpha[i];
                state[idx] += b * (cur[idx] - state[idx]) * exitGate[i];
            }
        }

        __global__ void kDoryAdapterPad(const float *__restrict__ a,
                                        const float *__restrict__ gate,
                                        float *__restrict__ out, uint32_t rank,
                                        uint32_t pad, uint32_t rows) {
            const uint32_t row = blockIdx.x;
            if (row >= rows) return;
            for (uint32_t i = threadIdx.x; i < pad; i += blockDim.x) {
                out[static_cast<size_t>(row) * pad + i] =
                        i < rank ? a[static_cast<size_t>(row) * rank + i] * gate[i] : 0.0f;
            }
        }

        __global__ void kDoryRelu2(float *__restrict__ v, size_t n) {
            for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += static_cast<size_t>(gridDim.x) * blockDim.x) {
                const float x = v[i] > 0.0f ? v[i] : 0.0f;
                v[i] = x * x;
            }
        }

        __global__ void kDoryStoreKV(const float *__restrict__ kSrc,
                                     const float *__restrict__ vSrc,
                                     float *__restrict__ kDst,
                                     float *__restrict__ vDst, uint32_t rows,
                                     uint32_t pos0, uint32_t nKV, uint32_t headDim) {
            const uint32_t idx = blockIdx.x;
            const uint32_t row = idx / nKV;
            const uint32_t h = idx % nKV;
            if (row >= rows) return;
            const size_t src = (static_cast<size_t>(row) * nKV + h) * headDim;
            const size_t dst =
                    (static_cast<size_t>(pos0 + row) * nKV + h) * headDim;
            for (uint32_t d = threadIdx.x; d < headDim; d += blockDim.x) {
                kDst[dst + d] = kSrc[src + d];
                vDst[dst + d] = vSrc[src + d];
            }
        }

        __global__ void kDoryAttention(const float *__restrict__ q,
                                       const float *__restrict__ kCache,
                                       const float *__restrict__ vCache,
                                       float *__restrict__ out, uint32_t rows,
                                       uint32_t nHeads, uint32_t nKVHeads,
                                       uint32_t headDim, uint32_t pos0,
                                       float scale) {
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
            const uint32_t warps = blockDim.x >> 5u;
            const uint32_t widx = blockIdx.x * warps + warp;
            if (widx >= rows * nHeads) return;
            const uint32_t row = widx / nHeads;
            const uint32_t qh = widx % nHeads;
            const uint32_t qPerKV = nHeads / nKVHeads;
            const uint32_t kvh = qh / qPerKV;
            const float *qRow =
                    q + (static_cast<size_t>(row) * nHeads + qh) * headDim;
            const uint32_t last = pos0 + row;
            float m = -1.0e30f, l = 0.0f;
            // headDim is 128 here: each lane holds four elements.
            float qv[4];
            for (uint32_t i = 0; i < 4; ++i) qv[i] = qRow[lane + 32u * i];
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t p = 0; p <= last; ++p) {
                const float *kr =
                        kCache + (static_cast<size_t>(p) * nKVHeads + kvh) * headDim;
                const float *vr =
                        vCache + (static_cast<size_t>(p) * nKVHeads + kvh) * headDim;
                float dot = 0.0f;
                for (uint32_t i = 0; i < 4; ++i) dot += qv[i] * kr[lane + 32u * i];
                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float score = dot * scale;
                const float mn = fmaxf(m, score);
                const float al = expf(m - mn);
                const float be = expf(score - mn);
                l = l * al + be;
                for (uint32_t i = 0; i < 4; ++i) {
                    acc[i] = acc[i] * al + be * vr[lane + 32u * i];
                }
                m = mn;
            }
            float *o = out + (static_cast<size_t>(row) * nHeads + qh) * headDim;
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            for (uint32_t i = 0; i < 4; ++i) o[lane + 32u * i] = acc[i] * inv;
        }

        // Decode attention (T == 1).  The prefill kernel below gives one warp
        // per (row, head), which for a single token launches only 24 warps on
        // 3 blocks and leaves most of the GPU idle.  This variant gives one
        // block per query head and splits the key range over eight warps; each
        // warp runs the same online softmax over its slice and the block then
        // merges the eight partial (m, l, acc) tuples.  The K/V layout and the
        // arithmetic per key are unchanged.
        __global__ void kDoryAttentionDecode(const float *__restrict__ q,
                                             const float *__restrict__ kCache,
                                             const float *__restrict__ vCache,
                                             float *__restrict__ out,
                                             uint32_t nHeads, uint32_t nKVHeads,
                                             uint32_t headDim, uint32_t last,
                                             float scale) {
            constexpr uint32_t kWarps = 8;
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
            const uint32_t qh = blockIdx.x;
            if (qh >= nHeads || warp >= kWarps) return;
            const uint32_t qPerKV = nHeads / nKVHeads;
            const uint32_t kvh = qh / qPerKV;
            const float *qRow = q + static_cast<size_t>(qh) * headDim;
            float qv[4];
            for (uint32_t i = 0; i < 4; ++i) qv[i] = qRow[lane + 32u * i];
            float m = -1.0e30f, l = 0.0f;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t p = warp; p <= last; p += kWarps) {
                const float *kr =
                        kCache + (static_cast<size_t>(p) * nKVHeads + kvh) * headDim;
                const float *vr =
                        vCache + (static_cast<size_t>(p) * nKVHeads + kvh) * headDim;
                float dot = 0.0f;
                for (uint32_t i = 0; i < 4; ++i) dot += qv[i] * kr[lane + 32u * i];
                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float score = dot * scale;
                const float mn = fmaxf(m, score);
                const float al = expf(m - mn);
                const float be = expf(score - mn);
                l = l * al + be;
                for (uint32_t i = 0; i < 4; ++i)
                    acc[i] = acc[i] * al + be * vr[lane + 32u * i];
                m = mn;
            }
            __shared__ float sm[kWarps], sl[kWarps];
            __shared__ float sacc[kWarps][32][4];
            sm[warp] = m;
            sl[warp] = l;
            for (uint32_t i = 0; i < 4; ++i) sacc[warp][lane][i] = acc[i];
            __syncthreads();
            if (warp == 0) {
                float gm = -1.0e30f, gl = 0.0f;
                float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t w = 0; w < kWarps; ++w) {
                    if (sm[w] <= -1.0e29f) continue;
                    const float mn = fmaxf(gm, sm[w]);
                    const float al = expf(gm - mn);
                    const float be = expf(sm[w] - mn);
                    gl = gl * al + sl[w] * be;
                    for (uint32_t i = 0; i < 4; ++i)
                        gacc[i] = gacc[i] * al + sacc[w][lane][i] * be;
                    gm = mn;
                }
                float *o = out + static_cast<size_t>(qh) * headDim;
                const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
                for (uint32_t i = 0; i < 4; ++i) o[lane + 32u * i] = gacc[i] * inv;
            }
        }

        __global__ void kDoryConv(const float *__restrict__ pV,
                                  const float *__restrict__ pK,
                                  const float *__restrict__ pQ,
                                  const float *__restrict__ w,
                                  float *__restrict__ convState,
                                  float *__restrict__ out, uint32_t rows,
                                  uint32_t vDim, uint32_t kDim, uint32_t keyDim,
                                  uint32_t channels, uint32_t kernel) {
            const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= channels) return;
            const uint32_t hist = kernel - 1u;
            float h[kMaxConvK];
            for (uint32_t i = 0; i < hist; ++i)
                h[i] = convState[static_cast<size_t>(i) * channels + c];
            float wt[kMaxConvK];
            for (uint32_t i = 0; i < kernel; ++i) wt[i] = w[c * kernel + i];
            for (uint32_t t = 0; t < rows; ++t) {
                float src;
                if (c < vDim) {
                    src = pV[static_cast<size_t>(t) * vDim + c];
                } else if (c < vDim + kDim) {
                    src = pK[static_cast<size_t>(t) * kDim + (c - vDim)];
                } else {
                    src = pQ[static_cast<size_t>(t) * keyDim +
                             (c - vDim - kDim)];
                }
                float sum = wt[hist] * src;
                for (uint32_t i = 0; i < hist; ++i) sum += wt[i] * h[i];
                out[static_cast<size_t>(t) * channels + c] =
                        sum / (1.0f + expf(-sum));
                for (uint32_t i = 0; i + 1u < hist; ++i) h[i] = h[i + 1u];
                if (hist > 0) h[hist - 1] = src;
            }
            for (uint32_t i = 0; i < hist; ++i)
                convState[static_cast<size_t>(i) * channels + c] = h[i];
        }

        __global__ void kDoryL2Q(const float *__restrict__ convOut,
                                 float *__restrict__ qN, uint32_t rows,
                                 uint32_t hk, uint32_t sk, uint32_t valueDim,
                                 uint32_t keyDim, uint32_t kDim, uint32_t channels,
                                 float l2Eps) {
            const uint32_t block = blockIdx.x;
            const uint32_t t = block / hk;
            const uint32_t h = block % hk;
            if (t >= rows) return;
            const uint32_t d = threadIdx.x;
            const float *src = convOut + static_cast<size_t>(t) * channels +
                               valueDim + kDim + h * sk;
            float sum = 0.0f;
            if (d < sk) sum = src[d] * src[d];
            __shared__ float sh[64];
            sh[d] = sum;
            __syncthreads();
            for (uint32_t s = 32u; s > 0u; s >>= 1u) {
                if (d < s) sh[d] += sh[d + s];
                __syncthreads();
            }
            const float inv =
                    1.0f / fmaxf(sqrtf(sh[0]), l2Eps);
            if (d < sk) qN[static_cast<size_t>(t) * keyDim + h * sk + d] = src[d] * inv;
        }

        __global__ void kDoryL2K(const float *__restrict__ convOut,
                                 float *__restrict__ kN, uint32_t rows,
                                 uint32_t hk, uint32_t m, uint32_t sk,
                                 uint32_t valueDim, uint32_t keyDim,
                                 uint32_t kDim, uint32_t channels, float l2Eps) {
            const uint32_t block = blockIdx.x;
            const uint32_t perToken = hk * m;
            const uint32_t t = block / perToken;
            const uint32_t rem = block % perToken;
            const uint32_t hh = rem / hk;
            const uint32_t h = rem % hk;
            if (t >= rows) return;
            const uint32_t d = threadIdx.x;
            const float *src = convOut + static_cast<size_t>(t) * channels +
                               valueDim + hh * keyDim + h * sk;
            float sum = 0.0f;
            if (d < sk) sum = src[d] * src[d];
            __shared__ float sh[64];
            sh[d] = sum;
            __syncthreads();
            for (uint32_t s = 32u; s > 0u; s >>= 1u) {
                if (d < s) sh[d] += sh[d + s];
                __syncthreads();
            }
            const float inv = 1.0f / fmaxf(sqrtf(sh[0]), l2Eps);
            if (d < sk)
                kN[static_cast<size_t>(t) * kDim + hh * keyDim + h * sk + d] =
                        src[d] * inv;
        }

        __global__ void kDoryGdp(const float *__restrict__ convOut,
                                 const float *__restrict__ qN,
                                 const float *__restrict__ kN,
                                 const float *__restrict__ alphaRaw,
                                 uint32_t alphaStride,
                                 const float *__restrict__ betaRaw,
                                 uint32_t betaStride,
                                 const float *__restrict__ z,
                                 const float *__restrict__ dtBias,
                                 const float *__restrict__ ssmA,
                                 float *__restrict__ state,
                                 float *__restrict__ out, uint32_t rows,
                                 uint32_t hv, uint32_t hk, uint32_t sk,
                                 uint32_t sv, uint32_t m, uint32_t valueDim,
                                 uint32_t keyDim, uint32_t kDim,
                                 uint32_t channels, float scale) {
            const uint32_t h = blockIdx.x;
            if (h >= hv) return;
            const uint32_t lane = threadIdx.x & 7u;
            const uint32_t j = threadIdx.x >> 3u;
            if (j >= sv) return;
            const uint32_t keyGroup = hv / hk;
            const uint32_t hkr = h / keyGroup;
            float *S = state + static_cast<size_t>(h) * sv * sk;
            float s[8];
            for (uint32_t r = 0; r < 8; ++r) {
                const uint32_t i = lane + 8u * r;
                s[r] = S[static_cast<size_t>(j) * sk + i];
            }
            for (uint32_t t = 0; t < rows; ++t) {
                for (uint32_t hh = 0; hh < m; ++hh) {
                    if (hh == 0) {
                        const float a = alphaRaw[static_cast<size_t>(t) * alphaStride + h] +
                                        dtBias[h];
                        const float sp = a > 20.0f ? a : log1pf(expf(a));
                        const float dec = expf(sp * ssmA[h]);
                        for (uint32_t r = 0; r < 8; ++r) s[r] *= dec;
                    }
                    const float *kbase = kN + static_cast<size_t>(t) * kDim +
                                         static_cast<size_t>(hh) * keyDim + hkr * sk;
                    float k[8];
                    float dot = 0.0f;
                    for (uint32_t r = 0; r < 8; ++r) {
                        const uint32_t i = lane + 8u * r;
                        k[r] = kbase[i];
                        dot += s[r] * k[r];
                    }
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1, 8);
                    const float v = convOut[static_cast<size_t>(t) * channels +
                                            static_cast<size_t>(hh) * valueDim +
                                            static_cast<size_t>(h) * sv + j];
                    const float beta =
                            1.0f / (1.0f + expf(-betaRaw[static_cast<size_t>(t) * betaStride +
                                                         static_cast<size_t>(hh) * hv + h]));
                    const float delta = (v - dot) * beta;
                    if (hh == m - 1u) {
                        const float *qbase = qN + static_cast<size_t>(t) * keyDim +
                                             hkr * sk;
                        float o = 0.0f;
                        for (uint32_t r = 0; r < 8; ++r) {
                            const uint32_t i = lane + 8u * r;
                            s[r] += delta * k[r];
                            o += s[r] * qbase[i];
                        }
                        o += __shfl_xor_sync(0xffffffffu, o, 4, 8);
                        o += __shfl_xor_sync(0xffffffffu, o, 2, 8);
                        o += __shfl_xor_sync(0xffffffffu, o, 1, 8);
                        if (lane == 0) {
                            const float zv =
                                    z[static_cast<size_t>(t) * valueDim +
                                      static_cast<size_t>(h) * sv + j];
                            out[static_cast<size_t>(t) * valueDim +
                                static_cast<size_t>(h) * sv + j] =
                                    o * scale * (zv / (1.0f + expf(-zv)));
                        }
                    } else {
                        for (uint32_t r = 0; r < 8; ++r) s[r] += delta * k[r];
                    }
                }
            }
            for (uint32_t r = 0; r < 8; ++r) {
                const uint32_t i = lane + 8u * r;
                S[static_cast<size_t>(j) * sk + i] = s[r];
            }
        }

        __global__ void kDoryGroupRms(float *__restrict__ v,
                                      const float *__restrict__ w, uint32_t rows,
                                      uint32_t hk, uint32_t valueDim,
                                      uint32_t groupLen, float eps) {
            const uint32_t block = blockIdx.x;
            const uint32_t t = block / hk;
            const uint32_t g = block % hk;
            if (t >= rows) return;
            float *row = v + static_cast<size_t>(t) * valueDim +
                         static_cast<size_t>(g) * groupLen;
            const float *wn = w + static_cast<size_t>(g) * groupLen;
            float sum = 0.0f;
            for (uint32_t i = threadIdx.x; i < groupLen; i += blockDim.x)
                sum += row[i] * row[i];
            __shared__ float sh[256];
            sh[threadIdx.x] = sum;
            __syncthreads();
            for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
                __syncthreads();
            }
            const float inv = 1.0f / sqrtf(sh[0] / static_cast<float>(groupLen) + eps);
            for (uint32_t i = threadIdx.x; i < groupLen; i += blockDim.x)
                row[i] = row[i] * inv * wn[i];
        }

        // ------------------------------------------------------------------
        // Host helpers
        // ------------------------------------------------------------------
        bool up(Resident &R, const void *src, size_t bytes, void **dst, const char *what) {
            (void) R;
            if (bytes == 0) {
                *dst = nullptr;
                return true;
            }
            void *d = nullptr;
            if (cudaMalloc(&d, bytes) != cudaSuccess) {
                cudaGetLastError();
                std::fprintf(stderr, "[dory] upload of %s (%zu MiB) failed\n", what,
                             bytes >> 20);
                return false;
            }
            if (cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                cudaFree(d);
                std::fprintf(stderr, "[dory] copy of %s failed\n", what);
                return false;
            }
            *dst = d;
            return true;
        }

        bool upF32(Resident &R, const std::vector<float> &v, float **dst, const char *what) {
            void *p = nullptr;
            if (!up(R, v.data(), v.size() * sizeof(float), &p, what)) return false;
            *dst = static_cast<float *>(p);
            return true;
        }

        bool upMatrix(Resident &R, const QuantizedMatrix &q, void **dst, uint32_t *type,
                      const char *what) {
            if (q.empty()) {
                std::fprintf(stderr, "[dory] missing tensor: %s\n", what);
                return false;
            }
            if (!up(R, q.data.data(), q.data.size(), dst, what)) return false;
            if (type) *type = q.type;
            return true;
        }

        bool upPaddedRows(Resident &R, const QuantizedMatrix &q, uint32_t newRows, void **dst,
                          uint32_t *type, const char *what) {
            if (q.empty()) {
                std::fprintf(stderr, "[dory] missing tensor: %s\n", what);
                return false;
            }
            const uint32_t bs = ggmlBlockSize(q.type);
            const uint32_t ts = ggmlTypeSize(q.type);
            if (bs == 0 || ts == 0) return false;
            const uint64_t oldRow = (static_cast<uint64_t>(q.cols) + bs - 1u) / bs * ts;
            const uint64_t orgBytes = static_cast<uint64_t>(q.rows) * oldRow;
            std::vector<uint8_t> buf(static_cast<size_t>(newRows) * oldRow, 0);
            const uint64_t copy = std::min<uint64_t>(orgBytes, q.data.size());
            std::memcpy(buf.data(), q.data.data(), static_cast<size_t>(copy));
            if (!up(R, buf.data(), buf.size(), dst, what)) return false;
            if (type) *type = q.type;
            return true;
        }

        bool upPaddedCols(Resident &R, const QuantizedMatrix &q, uint32_t newCols, void **dst,
                          uint32_t *type, const char *what) {
            if (q.empty()) {
                std::fprintf(stderr, "[dory] missing tensor: %s\n", what);
                return false;
            }
            const uint32_t bs = ggmlBlockSize(q.type);
            const uint32_t ts = ggmlTypeSize(q.type);
            if (bs == 0 || ts == 0) return false;
            const uint64_t oldRow = (static_cast<uint64_t>(q.cols) + bs - 1u) / bs * ts;
            const uint64_t newRow = (static_cast<uint64_t>(newCols) + bs - 1u) / bs * ts;
            std::vector<uint8_t> buf(static_cast<size_t>(q.rows) * newRow, 0);
            for (uint32_t r = 0; r < q.rows; ++r) {
                const uint8_t *src = q.data.data() + static_cast<size_t>(r) * oldRow;
                uint8_t *dstRow = buf.data() + static_cast<size_t>(r) * newRow;
                std::memcpy(dstRow, src, static_cast<size_t>(std::min<uint64_t>(oldRow, newRow)));
            }
            if (!up(R, buf.data(), buf.size(), dst, what)) return false;
            if (type) *type = q.type;
            return true;
        }

        void hostMatVec(const QuantizedMatrix &w, const std::vector<float> &x,
                        std::vector<float> &out) {
            out.assign(w.rows, 0.0f);
            w.matMulVec(x.data(), out.data());
        }

        std::vector<float> buildCondition(const Model::DoryGlobals &g, uint32_t nCond,
                                          uint32_t loop, uint32_t nLoops,
                                          uint32_t maxLoops) {
            const uint32_t half = nCond / 2u;
            const float progress = static_cast<float>(loop + 1u) /
                                   static_cast<float>(nLoops);
            const float budget =
                    static_cast<float>(std::min(nLoops, maxLoops)) /
                    static_cast<float>(std::max(maxLoops, 1u));
            std::vector<float> in(2 * static_cast<size_t>(nCond), 0.0f);
            for (uint32_t i = 0; i < half; ++i) {
                const float freq = std::exp(-std::log(100.0f) *
                                            static_cast<float>(i) /
                                            static_cast<float>(half));
                in[i] = std::cos(freq * 100.0f * progress);
                in[half + i] = std::sin(freq * 100.0f * progress);
                in[nCond + i] = std::cos(freq * 100.0f * budget);
                in[nCond + half + i] = std::sin(freq * 100.0f * budget);
            }
            std::vector<float> upv;
            hostMatVec(*g.condUp, in, upv);
            for (uint32_t i = 0; i < nCond; ++i)
                upv[i] += g.condUpBias->data()[i];
            for (float &v: upv) v = v / (1.0f + std::exp(-v));
            std::vector<float> c;
            hostMatVec(*g.condDown, upv, c);
            for (uint32_t i = 0; i < nCond; ++i)
                c[i] += g.condDownBias->data()[i];
            return c;
        }

        // y = w @ c + bias (+ addOne)
        void hostBiasLinear(const QuantizedMatrix &w, const std::vector<float> &c,
                            const tinycoder::Array<float> &bias, std::vector<float> &y,
                            float addOne) {
            hostMatVec(w, c, y);
            for (uint32_t i = 0; i < y.size(); ++i)
                y[i] += bias.data()[i] + addOne;
        }

        template<typename T>
        void freeAny(T *&p) {
            if (p != nullptr) {
                cudaFree(const_cast<void *>(static_cast<const void *>(p)));
                p = nullptr;
            }
        }

        void releaseDevice(Resident &R) {
            for (auto &b: R.blocks) {
                freeAny(b.norm);
                freeAny(b.gamma);
                freeAny(b.beta);
                freeAny(b.gate);
                freeAny(b.adapterGate);
                freeAny(b.wq);
                freeAny(b.wk);
                freeAny(b.wv);
                freeAny(b.wo);
                freeAny(b.wgate);
                freeAny(b.ffnUp);
                freeAny(b.ffnDown);
                freeAny(b.ssmAlpha);
                freeAny(b.ssmBeta);
                freeAny(b.ssmOut);
                freeAny(b.adapterUp);
                freeAny(b.adapterDown);
                freeAny(b.ssmConv);
                freeAny(b.ssmA);
                freeAny(b.ssmDt);
                freeAny(b.ssmNorm);
            }
            R.blocks.clear();
            freeAny(R.stateUpdate);
            freeAny(R.stateUpdateBias);
            freeAny(R.alpha);
            freeAny(R.entryNorm);
            freeAny(R.entryGamma);
            freeAny(R.entryBeta);
            freeAny(R.entryMix);
            freeAny(R.exitGate);
            freeAny(R.lmHead);
            freeAny(R.finalNorm);
            freeAny(R.kvK);
            freeAny(R.kvV);
            freeAny(R.gdnState);
            freeAny(R.convState);
            freeAny(R.dX);
            freeAny(R.dInputH);
            freeAny(R.dState);
            freeAny(R.dLoopInput);
            freeAny(R.dNorm);
            freeAny(R.dBranch);
            freeAny(R.dBlend);
            freeAny(R.dAdapterA);
            freeAny(R.dAdapterApad);
            freeAny(R.dAdapterOut);
            freeAny(R.dPQ);
            freeAny(R.dPK);
            freeAny(R.dPV);
            freeAny(R.dPZ);
            freeAny(R.dAttnOut);
            freeAny(R.dConvOut);
            freeAny(R.dQN);
            freeAny(R.dKN);
            freeAny(R.dAlphaRaw);
            freeAny(R.dBetaRaw);
            freeAny(R.dFfnAct);
            freeAny(R.dGdpOut);
            freeAny(R.dLogits);
            freeAny(R.dQ81);
            if (R.stream != nullptr) {
                cudaStreamDestroy(R.stream);
                R.stream = nullptr;
            }
        }

        bool alloc(Resident &R, size_t floats, float **dst, const char *what) {
            (void) R;
            if (cudaMalloc(dst, floats * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                std::fprintf(stderr, "[dory] scratch allocation of %s (%zu MiB) failed\n",
                             what, floats * sizeof(float) >> 20);
                return false;
            }
            return true;
        }

        bool build(Resident &R, const Model &m, std::string &err) {
            const ModelConfig &cfg = m.config();
            if (cfg.architecture != ARCH_DORY2) {
                err = "not a dory2 model";
                return false;
            }
            R.hidden = cfg.hiddenSize;
            R.nHeads = cfg.numAttentionHeads;
            R.nKVHeads = cfg.numKVHeads;
            R.headDim = cfg.headDim;
            R.vocab = cfg.vocabSize;
            R.inter = cfg.intermediateSize;
            R.nLayers = cfg.numLayers;
            R.hk = cfg.ssmGroupCount;
            R.hv = cfg.ssmTimeStepRank;
            R.sk = cfg.ssmStateSize;
            R.m = cfg.ssmHouseholderCount;
            R.sv = R.hv ? cfg.ssmInnerSize / R.hv : 0;
            R.valueDim = cfg.ssmInnerSize;
            R.keyDim = R.hk * R.sk;
            R.kDim = R.m * R.keyDim;
            R.vDim = R.m * R.valueDim;
            R.convChannels = R.vDim + R.kDim + R.keyDim;
            R.convKernel = cfg.ssmConvKernel;
            R.nInput = cfg.nInputLayers;
            R.nRecurrent = cfg.nRecurrentLayers;
            R.nOutput = cfg.nOutputLayers;
            R.nLoops = cfg.loopCount;
            R.maxLoops = cfg.loopCondMaxLoops;
            R.nCond = cfg.loopCondHiddenSize;
            R.rank = cfg.loopAdapterRank;
            R.maxSeqLen = cfg.maxSeqLen;
            R.nKvSlots = cfg.numKvSlots;
            R.nGdpSlots = cfg.doryGdpSlotCount();
            R.nVirtual = cfg.doryVirtualLayerCount();
            R.lastLoopKv = cfg.doryLastLoopKv;
            R.mixing = cfg.loopInputMixing;
            R.eps = cfg.layerNormEpsilon > 0.0f ? cfg.layerNormEpsilon : 1e-5f;
            R.pattern = cfg.layerPattern;
            if (R.convKernel < 2 || R.convKernel > kMaxConvK) {
                err = "conv kernel out of range";
                return false;
            }
            if (R.headDim != 128u || R.sk != 64u || R.sv != 32u ||
                R.hk == 0 || R.hv % R.hk != 0 || R.nHeads % R.nKVHeads != 0) {
                err = "Dory2 GPU kernels require headDim 128, sk 64, sv 32";
                return false;
            }
            if (cudaStreamCreate(&R.stream) != cudaSuccess) {
                err = "cudaStreamCreate failed";
                return false;
            }
            const auto &layers = m.debugGetLayers();
            const Model::DoryGlobals g = m.doryGlobals();

            // ---- Loop conditions and seam vectors (once per loop) ----
            std::vector<std::vector<float>> conds(R.nLoops);
            for (uint32_t k = 0; k < R.nLoops; ++k)
                conds[k] = buildCondition(g, R.nCond, k, R.nLoops, R.maxLoops);
            std::vector<float> eg(R.nLoops * R.hidden), eb(R.nLoops * R.hidden),
                    ex(R.nLoops * R.hidden);
            std::vector<float> emix;
            if (R.mixing) emix.resize(R.nLoops * R.hidden);
            for (uint32_t k = 0; k < R.nLoops; ++k) {
                std::vector<float> y;
                hostBiasLinear(*g.entryGamma, conds[k], *g.entryGammaBias, y, 1.0f);
                std::memcpy(eg.data() + k * R.hidden, y.data(), R.hidden * sizeof(float));
                hostBiasLinear(*g.entryBeta, conds[k], *g.entryBetaBias, y, 0.0f);
                std::memcpy(eb.data() + k * R.hidden, y.data(), R.hidden * sizeof(float));
                hostBiasLinear(*g.exitGate, conds[k], *g.exitGateBias, y,
                               k == 0 ? 1.0f : 0.0f);
                std::memcpy(ex.data() + k * R.hidden, y.data(), R.hidden * sizeof(float));
                if (R.mixing) {
                    hostBiasLinear(*g.inputMix, conds[k], *g.inputMixBias, y, 0.0f);
                    std::memcpy(emix.data() + k * R.hidden, y.data(),
                                R.hidden * sizeof(float));
                }
            }
            if (!upF32(R, eg, &R.entryGamma, "entry_gamma_vec") ||
                !upF32(R, eb, &R.entryBeta, "entry_beta_vec") ||
                !upF32(R, ex, &R.exitGate, "exit_gate_vec") ||
                (R.mixing && !upF32(R, emix, &R.entryMix, "entry_mix_vec"))) {
                err = "loop seam upload failed";
                return false;
            }
            std::vector<float> alphaVec(R.hidden);
            for (uint32_t i = 0; i < R.hidden; ++i) {
                const float a = g.stateAlpha->data()[i];
                alphaVec[i] = a > 20.0f ? a : std::log1p(std::exp(a));
            }
            std::vector<float> entryNorm(R.hidden);
            std::memcpy(entryNorm.data(), g.entryNorm->data(), R.hidden * sizeof(float));
            if (!upF32(R, alphaVec, &R.alpha, "state_alpha") ||
                !upF32(R, entryNorm, &R.entryNorm, "entry_norm") ||
                !upMatrix(R, *g.stateUpdate, const_cast<void **>(&R.stateUpdate),
                          nullptr, "state_update") ||
                !upF32(R, [&] {
                    std::vector<float> b(R.hidden);
                    std::memcpy(b.data(), g.stateUpdateBias->data(), R.hidden * 4);
                    return b; }(), &R.stateUpdateBias, "state_update_bias") || !upF32(R, [&] {
                    std::vector<float> b(R.hidden);
                    std::memcpy(b.data(), m.debugFinalNorm(), R.hidden * 4);
                    return b; }(), &R.finalNorm, "final_norm")) {
                err = "global weight upload failed";
                return false;
            }
            const QuantizedMatrix &lm = m.debugGetLMHead();
            R.lmHeadTied = g.lmHeadTied || lm.empty();
            if (R.lmHeadTied) {
                // The resident path keeps only the quantized output matrix; a
                // tied head would have to dot the embedding table here.  The
                // shipped Dory2 checkpoint is untied, so refuse instead of
                // silently running the wrong head.
                err = "tied LM head is not supported by the Dory2 GPU path";
                return false;
            }
            if (!upMatrix(R, lm, const_cast<void **>(&R.lmHead), &R.lmHeadType,
                          "lm_head")) {
                err = "lm head upload failed";
                return false;
            }

            // ---- Per-block weights and conditioning vectors ----
            R.blocks.resize(R.nLayers);
            for (uint32_t p = 0; p < R.nLayers; ++p) {
                DevBlock &b = R.blocks[p];
                const Model::LayerWeights &w = layers[p];
                b.kind = R.pattern.size() > p ? R.pattern[p] : '-';
                std::vector<float> norm(R.hidden);
                std::memcpy(norm.data(), w.rmsNormAttn.data(), R.hidden * 4);
                if (!upF32(R, norm, &b.norm, "attn_norm")) {
                    err = "block norm upload failed";
                    return false;
                }
                if (p >= R.nInput) {
                    if (w.doryLoopGamma.empty() || w.doryLoopBeta.empty() ||
                        w.doryLoopGate.empty()) {
                        err = "missing loop conditioning";
                        return false;
                    }
                    std::vector<float> gam(R.nLoops * R.hidden),
                            bet(R.nLoops * R.hidden), gat(R.nLoops * R.hidden);
                    std::vector<float> aga(R.nLoops * R.rank);
                    for (uint32_t k = 0; k < R.nLoops; ++k) {
                        std::vector<float> y;
                        hostBiasLinear(w.doryLoopGamma, conds[k],
                                       w.doryLoopGammaBias, y, 1.0f);
                        std::memcpy(gam.data() + k * R.hidden, y.data(),
                                    R.hidden * sizeof(float));
                        hostBiasLinear(w.doryLoopBeta, conds[k], w.doryLoopBetaBias, y,
                                       0.0f);
                        std::memcpy(bet.data() + k * R.hidden, y.data(),
                                    R.hidden * sizeof(float));
                        hostBiasLinear(w.doryLoopGate, conds[k], w.doryLoopGateBias, y,
                                       1.0f);
                        std::memcpy(gat.data() + k * R.hidden, y.data(),
                                    R.hidden * sizeof(float));
                        if (R.rank) {
                            hostBiasLinear(w.doryAdapterGate, conds[k],
                                           w.doryAdapterGateBias, y, 0.0f);
                            std::memcpy(aga.data() + k * R.rank, y.data(),
                                        R.rank * sizeof(float));
                        }
                    }
                    if (!upF32(R, gam, &b.gamma, "loop_gamma") ||
                        !upF32(R, bet, &b.beta, "loop_beta") ||
                        !upF32(R, gat, &b.gate, "loop_gate") ||
                        (R.rank && !upF32(R, aga, &b.adapterGate, "adapter_gate"))) {
                        err = "block conditioning upload failed";
                        return false;
                    }
                }
                if (b.kind == 'M') {
                    if (!upMatrix(R, w.attnQ, const_cast<void **>(&b.wq), &b.typeQ,
                                  "attn_q") ||
                        !upMatrix(R, w.attnK, const_cast<void **>(&b.wk), &b.typeK,
                                  "attn_k") ||
                        !upMatrix(R, w.attnV, const_cast<void **>(&b.wv), &b.typeV,
                                  "attn_v") ||
                        !upMatrix(R, w.attnGate, const_cast<void **>(&b.wgate),
                                  &b.typeGate, "attn_gate") ||
                        !upMatrix(R, w.ssmOut, const_cast<void **>(&b.ssmOut),
                                  &b.typeSsmOut, "ssm_out") ||
                        !upPaddedRows(R, w.ssmAlphaQ, 128, const_cast<void **>(&b.ssmAlpha),
                                      &b.typeSsmAlpha, "ssm_alpha") ||
                        !upPaddedRows(R, w.ssmBetaQ, 384, const_cast<void **>(&b.ssmBeta),
                                      &b.typeSsmBeta, "ssm_beta")) {
                        err = "GDP weight upload failed";
                        return false;
                    }
                    std::vector<float> conv(w.ssmConv1d.rows * w.ssmConv1d.cols);
                    std::memcpy(conv.data(), w.ssmConv1d.data.data(),
                                conv.size() * sizeof(float));
                    std::vector<float> sa(R.hv), sdt(R.hv), sn(R.valueDim);
                    std::memcpy(sa.data(), w.ssmA.data(), R.hv * 4);
                    std::memcpy(sdt.data(), w.ssmDtBiasFull.data(), R.hv * 4);
                    std::memcpy(sn.data(), w.ssmNorm.data(), R.valueDim * 4);
                    if (!upF32(R, conv, &b.ssmConv, "ssm_conv1d") ||
                        !upF32(R, sa, &b.ssmA, "ssm_a") ||
                        !upF32(R, sdt, &b.ssmDt, "ssm_dt") ||
                        !upF32(R, sn, &b.ssmNorm, "ssm_norm")) {
                        err = "GDP float weight upload failed";
                        return false;
                    }
                } else if (b.kind == '*') {
                    if (!upMatrix(R, w.attnQ, const_cast<void **>(&b.wq), &b.typeQ,
                                  "attn_q") ||
                        !upMatrix(R, w.attnK, const_cast<void **>(&b.wk), &b.typeK,
                                  "attn_k") ||
                        !upMatrix(R, w.attnV, const_cast<void **>(&b.wv), &b.typeV,
                                  "attn_v") ||
                        !upMatrix(R, w.attnO, const_cast<void **>(&b.wo), &b.typeO,
                                  "attn_output")) {
                        err = "attention weight upload failed";
                        return false;
                    }
                } else if (b.kind == '-') {
                    if (!upMatrix(R, w.ffnUp, const_cast<void **>(&b.ffnUp),
                                  &b.typeFfnUp, "ffn_up") ||
                        !upMatrix(R, w.ffnDown, const_cast<void **>(&b.ffnDown),
                                  &b.typeFfnDown, "ffn_down")) {
                        err = "FFN weight upload failed";
                        return false;
                    }
                } else {
                    err = "unknown layer pattern character";
                    return false;
                }
                if (p >= R.nInput && R.rank > 0) {
                    if (!upPaddedCols(R, w.doryAdapterUp, 512,
                                      const_cast<void **>(&b.adapterUp),
                                      &b.typeAdapterUp, "adapter_up") ||
                        !upMatrix(R, w.doryAdapterDown,
                                  const_cast<void **>(&b.adapterDown),
                                  &b.typeAdapterDown, "adapter_down")) {
                        err = "adapter weight upload failed";
                        return false;
                    }
                }
            }

            // ---- KV cache, GDP/conv states, scratch ----
            const size_t kvElems = static_cast<size_t>(R.nKvSlots) * R.maxSeqLen *
                                   R.nKVHeads * R.headDim;
            const size_t gdnElems = static_cast<size_t>(R.nGdpSlots) * R.hv * R.sv * R.sk;
            const size_t convElems = static_cast<size_t>(R.nGdpSlots) *
                                     (R.convKernel - 1u) * R.convChannels;
            if (!alloc(R, kvElems, &R.kvK, "kvK") || !alloc(R, kvElems, &R.kvV, "kvV") ||
                !alloc(R, gdnElems, &R.gdnState, "gdnState") ||
                !alloc(R, convElems, &R.convState, "convState")) {
                err = "state allocation failed";
                return false;
            }
            cudaMemsetAsync(R.kvK, 0, kvElems * 4, R.stream);
            cudaMemsetAsync(R.kvV, 0, kvElems * 4, R.stream);
            cudaMemsetAsync(R.gdnState, 0, gdnElems * 4, R.stream);
            cudaMemsetAsync(R.convState, 0, convElems * 4, R.stream);

            const size_t M = kChunk;
            const size_t pq = M * std::max(R.nHeads * R.headDim,
                                           std::max(R.keyDim, R.kDim));
            if (!alloc(R, M * R.hidden, &R.dX, "x") ||
                !alloc(R, M * R.hidden, &R.dInputH, "inputH") ||
                !alloc(R, M * R.hidden, &R.dState, "state") ||
                !alloc(R, M * R.hidden, &R.dLoopInput, "loopInput") ||
                !alloc(R, M * R.hidden, &R.dNorm, "norm") ||
                !alloc(R, M * R.hidden, &R.dBranch, "branch") ||
                !alloc(R, M * R.hidden, &R.dBlend, "blend") ||
                !alloc(R, M * (R.rank ? R.rank : 1), &R.dAdapterA, "adapterA") ||
                !alloc(R, M * 512, &R.dAdapterApad, "adapterApad") ||
                !alloc(R, M * R.hidden, &R.dAdapterOut, "adapterOut") ||
                !alloc(R, pq, &R.dPQ, "pq") ||
                !alloc(R, M * std::max(R.kDim, R.nKVHeads * R.headDim), &R.dPK, "pk") ||
                !alloc(R, M * std::max(R.vDim, R.nKVHeads * R.headDim), &R.dPV, "pv") ||
                !alloc(R, M * std::max(R.valueDim, R.nHeads * R.headDim), &R.dPZ, "pz") ||
                !alloc(R, M * R.nHeads * R.headDim, &R.dAttnOut, "attnOut") ||
                !alloc(R, M * R.convChannels, &R.dConvOut, "convOut") ||
                !alloc(R, M * R.keyDim, &R.dQN, "qN") ||
                !alloc(R, M * R.kDim, &R.dKN, "kN") ||
                !alloc(R, M * 128, &R.dAlphaRaw, "alphaRaw") ||
                !alloc(R, M * 384, &R.dBetaRaw, "betaRaw") ||
                !alloc(R, M * R.inter, &R.dFfnAct, "ffnAct") ||
                !alloc(R, M * R.valueDim, &R.dGdpOut, "gdpOut") ||
                !alloc(R, M * R.vocab, &R.dLogits, "logits")) {
                err = "scratch allocation failed";
                return false;
            }
            // One Q8_1 activation row per chunk position.  Decode reuses one
            // quantization across the six GDP or three attention projections
            // of the mixer; the prefill GEMM path still quantizes internally.
            if (R.hidden % 128u == 0u) {
                const size_t q81Bytes =
                        M * static_cast<size_t>(gpu::int8GemvQuantRowBytes(R.hidden));
                if (cudaMalloc(&R.dQ81, q81Bytes) != cudaSuccess) {
                    R.dQ81 = nullptr;
                    cudaGetLastError();
                    std::fprintf(stderr,
                                 "[dory] scratch allocation of q81 (%zu MiB) failed\n",
                                 q81Bytes >> 20);
                    err = "q81 scratch allocation failed";
                    return false;
                }
            }
            R.hEmb.assign(M * R.hidden, 0.0f);
            if (cudaStreamSynchronize(R.stream) != cudaSuccess) {
                err = "context init failed";
                return false;
            }
            return true;
        }

        bool runLin(const void *w, uint32_t type, const float *x, float *out,
                    uint32_t T, uint32_t rows, uint32_t cols, cudaStream_t st) {
            if (T == 0) return true;
            if (T < 8u) {
                return gpu::int8Gemv(static_cast<int>(type), w, x, out, T, rows, cols,
                                     static_cast<void *>(st));
            }
            const uint32_t bs = ggmlBlockSize(type);
            if (bs == 0 || cols % bs != 0) return false;
            const uint32_t bpr = cols / bs;
            if (gpu::int8Gemm(static_cast<int>(type), w, x, out, T, rows, cols, bpr,
                              static_cast<void *>(st)))
                return true;
            // Shape outside the GEMM contract (or a device gate): fall back to
            // the batched DP4A GEMV token by token.
            for (uint32_t t = 0; t < T; ++t) {
                if (!gpu::int8Gemv(static_cast<int>(type), w,
                                   x + static_cast<size_t>(t) * cols,
                                   out + static_cast<size_t>(t) * rows, 1, rows, cols,
                                   static_cast<void *>(st)))
                    return false;
            }
            return true;
        }

        bool launchRms(Resident &R, const float *x, const float *w, const float *gamma,
                       const float *beta, float *y, uint32_t T, uint32_t n,
                       float eps, cudaStream_t st) {
            (void) R;
            kDoryRmsCond<<<T, 256, 0, st>>>(x, w, gamma, beta, y, n, T, eps);
            return cudaGetLastError() == cudaSuccess;
        }

        bool runLayer(Resident &R, const Model &m, uint32_t il, uint32_t T,
                      uint32_t pos0, std::string &err) {
            const ModelConfig &cfg = m.config();
            const uint32_t p = cfg.doryPhysicalLayer(il);
            if (p >= R.blocks.size()) {
                err = "virtual layer out of range";
                return false;
            }
            DevBlock &b = R.blocks[p];
            const int32_t ci = cfg.doryLoopCondition(il);
            cudaStream_t st = R.stream;
            const float *gam = ci >= 0 ? b.gamma + ci * R.hidden : nullptr;
            const float *bet = ci >= 0 ? b.beta + ci * R.hidden : nullptr;
            const float *gat = ci >= 0 ? b.gate + ci * R.hidden : nullptr;
            if (!launchRms(R, R.dX, b.norm, gam, bet, R.dNorm, T, R.hidden, R.eps, st)) {
                err = "rms norm launch failed";
                return false;
            }
            if (ci >= 0 && R.rank > 0) {
                if (!runLin(b.adapterDown, b.typeAdapterDown, R.dNorm, R.dAdapterA, T,
                            R.rank, R.hidden, st)) {
                    err = "adapter down failed";
                    return false;
                }
                kDoryAdapterPad<<<T, 128, 0, st>>>(
                        R.dAdapterA, b.adapterGate + ci * R.rank, R.dAdapterApad,
                        R.rank, 512, T);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "adapter gate launch failed";
                    return false;
                }
                if (!runLin(b.adapterUp, b.typeAdapterUp, R.dAdapterApad, R.dAdapterOut, T,
                            R.hidden, 512, st)) {
                    err = "adapter up failed";
                    return false;
                }
                kDoryAdd<<<(T * R.hidden + 255) / 256, 256, 0, st>>>(
                        R.dNorm, R.dAdapterOut, static_cast<size_t>(T) * R.hidden);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "adapter add launch failed";
                    return false;
                }
            }
            // Decode (T == 1) shares R.dNorm across the GDP/attention
            // projections.  int8Gemv would quantize that row independently for
            // every projection; hoist the quantization once and feed the
            // projector with int8GemvQ8.  For other T the GEMM path quantizes
            // internally, so only the T = 1 case takes this route.
            const void *q81 = nullptr;
            if (T == 1u && R.dQ81 != nullptr &&
                (b.kind == 'M' || b.kind == '*') && (R.hidden % 128u) == 0u) {
                gpu::int8GemvQuantize(R.dNorm, R.dQ81, R.hidden, 1u,
                                      static_cast<void *>(st));
                q81 = R.dQ81;
            }
            auto runShared = [&](const void *w, uint32_t type, float *out,
                                 uint32_t rows, uint32_t cols) -> bool {
                if (q81 != nullptr &&
                    gpu::int8GemvQ8(static_cast<int>(type), w, q81, out, rows, cols,
                                    static_cast<void *>(st))) {
                    return true;
                }
                return runLin(w, type, R.dNorm, out, T, rows, cols, st);
            };
            if (b.kind == '-') {
                if (!runLin(b.ffnUp, b.typeFfnUp, R.dNorm, R.dFfnAct, T, R.inter,
                            R.hidden, st)) {
                    err = "ffn up failed";
                    return false;
                }
                kDoryRelu2<<<(T * R.inter + 255) / 256, 256, 0, st>>>(
                        R.dFfnAct, static_cast<size_t>(T) * R.inter);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "relu2 launch failed";
                    return false;
                }
                if (!runLin(b.ffnDown, b.typeFfnDown, R.dFfnAct, R.dBranch, T, R.hidden,
                            R.inter, st)) {
                    err = "ffn down failed";
                    return false;
                }
            } else if (b.kind == '*') {
                const uint32_t kvRows = R.nKVHeads * R.headDim;
                if (!runShared(b.wq, b.typeQ, R.dPQ, R.nHeads * R.headDim,
                               R.hidden) ||
                    !runShared(b.wk, b.typeK, R.dPK, kvRows, R.hidden) ||
                    !runShared(b.wv, b.typeV, R.dPV, kvRows, R.hidden)) {
                    err = "attention projections failed";
                    return false;
                }
                const uint32_t slot = cfg.doryAttentionSlot(il);
                float *kK = R.kvK + static_cast<size_t>(slot) * R.maxSeqLen * kvRows;
                float *kV = R.kvV + static_cast<size_t>(slot) * R.maxSeqLen * kvRows;
                kDoryStoreKV<<<T * R.nKVHeads, 128, 0, st>>>(
                        R.dPK, R.dPV, kK, kV, T, pos0, R.nKVHeads, R.headDim);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "kv store launch failed";
                    return false;
                }
                const float attnScale =
                        1.0f / std::sqrt(static_cast<float>(R.headDim));
                if (T == 1u) {
                    kDoryAttentionDecode<<<R.nHeads, 256, 0, st>>>(
                            R.dPQ, kK, kV, R.dAttnOut, R.nHeads, R.nKVHeads,
                            R.headDim, pos0, attnScale);
                } else {
                    const uint32_t warps = 8u;
                    const uint32_t blocks = (T * R.nHeads + warps - 1u) / warps;
                    kDoryAttention<<<blocks, warps * 32u, 0, st>>>(
                            R.dPQ, kK, kV, R.dAttnOut, T, R.nHeads, R.nKVHeads,
                            R.headDim, pos0, attnScale);
                }
                if (cudaGetLastError() != cudaSuccess) {
                    err = "attention launch failed";
                    return false;
                }
                if (!runLin(b.wo, b.typeO, R.dAttnOut, R.dBranch, T, R.hidden,
                            R.nHeads * R.headDim, st)) {
                    err = "attention output projection failed";
                    return false;
                }
            } else if (b.kind == 'M') {
                if (!runShared(b.wq, b.typeQ, R.dPQ, R.keyDim, R.hidden) ||
                    !runShared(b.wk, b.typeK, R.dPK, R.kDim, R.hidden) ||
                    !runShared(b.wv, b.typeV, R.dPV, R.vDim, R.hidden) ||
                    !runShared(b.wgate, b.typeGate, R.dPZ, R.valueDim, R.hidden) ||
                    !runShared(b.ssmAlpha, b.typeSsmAlpha, R.dAlphaRaw, 128,
                               R.hidden) ||
                    !runShared(b.ssmBeta, b.typeSsmBeta, R.dBetaRaw, 384,
                               R.hidden)) {
                    err = "GDP projections failed";
                    return false;
                }
                const uint32_t slot = cfg.doryGdpSlot(il);
                float *convSt = R.convState +
                                static_cast<size_t>(slot) * (R.convKernel - 1u) *
                                        R.convChannels;
                kDoryConv<<<(R.convChannels + 255) / 256, 256, 0, st>>>(
                        R.dPV, R.dPK, R.dPQ, b.ssmConv, convSt, R.dConvOut, T, R.vDim,
                        R.kDim, R.keyDim, R.convChannels, R.convKernel);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "conv launch failed";
                    return false;
                }
                kDoryL2Q<<<T * R.hk, 64, 0, st>>>(
                        R.dConvOut, R.dQN, T, R.hk, R.sk, R.vDim, R.keyDim,
                        R.kDim, R.convChannels, 1e-6f);
                kDoryL2K<<<T * R.hk * R.m, 64, 0, st>>>(
                        R.dConvOut, R.dKN, T, R.hk, R.m, R.sk, R.vDim, R.keyDim,
                        R.kDim, R.convChannels, 1e-6f);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "l2 norm launch failed";
                    return false;
                }
                float *gdn = R.gdnState +
                             static_cast<size_t>(slot) * R.hv * R.sv * R.sk;
                kDoryGdp<<<R.hv, 256, 0, st>>>(
                        R.dConvOut, R.dQN, R.dKN, R.dAlphaRaw, 128, R.dBetaRaw, 384,
                        R.dPZ, b.ssmDt, b.ssmA, gdn, R.dGdpOut, T, R.hv, R.hk, R.sk,
                        R.sv, R.m, R.valueDim, R.keyDim, R.kDim, R.convChannels,
                        1.0f / std::sqrt(static_cast<float>(R.sk)));
                if (cudaGetLastError() != cudaSuccess) {
                    err = "gdp launch failed";
                    return false;
                }
                kDoryGroupRms<<<T * R.hk, 256, 0, st>>>(
                        R.dGdpOut, b.ssmNorm, T, R.hk, R.valueDim,
                        R.valueDim / R.hk, R.eps);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "group rms launch failed";
                    return false;
                }
                if (!runLin(b.ssmOut, b.typeSsmOut, R.dGdpOut, R.dBranch, T, R.hidden,
                            R.valueDim, st)) {
                    err = "ssm out failed";
                    return false;
                }
            } else {
                err = "unknown layer kind";
                return false;
            }
            kDoryGateAdd<<<(T * R.hidden + 255) / 256, 256, 0, st>>>(
                    R.dX, R.dBranch, gat, R.hidden, T);
            if (cudaGetLastError() != cudaSuccess) {
                err = "gate+residual launch failed";
                return false;
            }
            (void) pos0;
            return true;
        }

    }// namespace

    bool available() {
        int n = 0;
        return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
    }

    Resident &residentFor(const Model &m, bool &ok, std::string &err) {
        static Resident R;
        if (gResident != nullptr && gResident != &R) {
            // single resident per process, owned by this function
        }
        if (!R.built || R.owner != &m) {
            if (R.built) releaseDevice(R);
            R = Resident{};
            if (!build(R, m, err)) {
                releaseDevice(R);
                R = Resident{};
                ok = false;
                return R;
            }
            R.owner = &m;
            R.built = true;
            gResident = &R;
        }
        ok = true;
        return R;
    }

    int enqueue(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                uint32_t pos, bool computeAllLogits, float *logitsOut,
                uint32_t logitsRows, std::string &err) {
        if (!R.built) {
            err = "resident not built";
            return -1;
        }
        if (n == 0) return 1;
        const ModelConfig &cfg = m.config();
        cudaStream_t st = R.stream;
        uint32_t done = 0;
        while (done < n) {
            const uint32_t T = std::min(kChunk, n - done);
            // Host embedding rows for this chunk (Q4_K dequant on the CPU).
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> row = m.debugGetEmbedding(tokens[done + t]);
                if (row.size() != R.hidden) {
                    err = "embedding row missing";
                    return -1;
                }
                std::memcpy(R.hEmb.data() + static_cast<size_t>(t) * R.hidden,
                            row.data(), R.hidden * sizeof(float));
            }
            if (cudaMemcpy(R.dX, R.hEmb.data(),
                           static_cast<size_t>(T) * R.hidden * sizeof(float),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "embedding upload failed";
                return -1;
            }
            const uint32_t posC = pos + done;
            uint32_t il = 0;
            for (uint32_t p = 0; p < R.nInput; ++p) {
                if (!runLayer(R, m, il++, T, posC, err)) return -1;
            }
            if (cudaMemcpyAsync(R.dInputH, R.dX,
                                static_cast<size_t>(T) * R.hidden * sizeof(float),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(R.dState, R.dX,
                                static_cast<size_t>(T) * R.hidden * sizeof(float),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                err = "state copy failed";
                return -1;
            }
            for (uint32_t k = 0; k < R.nLoops; ++k) {
                // loopInput = state + inputH (out of place: state must survive).
                if (cudaMemcpyAsync(R.dLoopInput, R.dState,
                                    static_cast<size_t>(T) * R.hidden * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    err = "loop input copy failed";
                    return -1;
                }
                kDoryAdd<<<(T * R.hidden + 255) / 256, 256, 0, st>>>(
                        R.dLoopInput, R.dInputH, static_cast<size_t>(T) * R.hidden);
                if (k > 0) {
                    kDoryEntryMix<<<T, 256, 0, st>>>(
                            R.dLoopInput, R.entryNorm,
                            R.entryGamma + k * R.hidden, R.entryBeta + k * R.hidden,
                            R.mixing ? R.entryMix + k * R.hidden : nullptr, R.dInputH,
                            R.dX, R.hidden, T, R.eps);
                } else {
                    if (cudaMemcpyAsync(R.dX, R.dLoopInput,
                                        static_cast<size_t>(T) * R.hidden * sizeof(float),
                                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                        err = "loop input copy failed";
                        return -1;
                    }
                }
                if (cudaGetLastError() != cudaSuccess) {
                    err = "entry launch failed";
                    return -1;
                }
                for (uint32_t r = 0; r < R.nRecurrent; ++r) {
                    if (!runLayer(R, m, il++, T, posC, err)) return -1;
                }
                // state_update(loopInput) goes to dAttnOut (idle here, and
                // M*hidden floats wide); dX holds the shared band's output.
                if (!runLin(R.stateUpdate, GGML_TYPE_Q8_0, R.dLoopInput, R.dAttnOut, T,
                            R.hidden, R.hidden, R.stream)) {
                    err = "state update projection failed";
                    return -1;
                }
                kDoryStateBlend<<<(T * R.hidden + 255) / 256, 256, 0, st>>>(
                        R.dState, R.dX, R.dAttnOut, R.stateUpdateBias, R.alpha,
                        R.exitGate + k * R.hidden, R.hidden, T);
                if (cudaGetLastError() != cudaSuccess) {
                    err = "state blend launch failed";
                    return -1;
                }
                (void) cfg;
            }
            if (cudaMemcpyAsync(R.dX, R.dState,
                                static_cast<size_t>(T) * R.hidden * sizeof(float),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                err = "output band copy failed";
                return -1;
            }
            for (uint32_t r = 0; r < R.nOutput; ++r) {
                if (!runLayer(R, m, il++, T, posC, err)) return -1;
            }
            if (!launchRms(R, R.dX, R.finalNorm, nullptr, nullptr, R.dNorm, T,
                           R.hidden, R.eps, st)) {
                err = "final norm failed";
                return -1;
            }
            const bool wantLogits = computeAllLogits || done + T == n;
            if (wantLogits) {
                if (computeAllLogits) {
                    if (!runLin(R.lmHead, R.lmHeadType, R.dNorm, R.dLogits, T, R.vocab,
                                R.hidden, st)) {
                        err = "lm head failed";
                        return -1;
                    }
                    if (cudaMemcpyAsync(logitsOut + static_cast<size_t>(done) * R.vocab,
                                        R.dLogits,
                                        static_cast<size_t>(T) * R.vocab * sizeof(float),
                                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                        err = "logits copy failed";
                        return -1;
                    }
                } else {
                    if (!runLin(R.lmHead, R.lmHeadType,
                                R.dNorm + static_cast<size_t>(T - 1) * R.hidden,
                                R.dLogits, 1, R.vocab, R.hidden, st)) {
                        err = "lm head failed";
                        return -1;
                    }
                    if (cudaMemcpyAsync(logitsOut, R.dLogits,
                                        static_cast<size_t>(R.vocab) * sizeof(float),
                                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                        err = "logits copy failed";
                        return -1;
                    }
                }
            }
            done += T;
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            err = "device synchronize failed";
            return -1;
        }
        (void) logitsRows;
        return 1;
    }

    void reset() {
        if (gResident == nullptr || !gResident->built) return;
        Resident &R = *gResident;
        const size_t kv =
                static_cast<size_t>(R.nKvSlots) * R.maxSeqLen * R.nKVHeads * R.headDim;
        const size_t gdn =
                static_cast<size_t>(R.nGdpSlots) * R.hv * R.sv * R.sk;
        const size_t conv = static_cast<size_t>(R.nGdpSlots) *
                            (R.convKernel - 1u) * R.convChannels;
        cudaMemsetAsync(R.kvK, 0, kv * 4, R.stream);
        cudaMemsetAsync(R.kvV, 0, kv * 4, R.stream);
        cudaMemsetAsync(R.gdnState, 0, gdn * 4, R.stream);
        cudaMemsetAsync(R.convState, 0, conv * 4, R.stream);
        cudaStreamSynchronize(R.stream);
    }

    void release() {
        if (gResident != nullptr) {
            if (gResident->built) releaseDevice(*gResident);
            *gResident = Resident{};
            gResident = nullptr;
        }
    }

}// namespace tinycoder::dorygpu
