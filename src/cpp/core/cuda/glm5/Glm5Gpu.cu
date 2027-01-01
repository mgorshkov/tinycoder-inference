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

// Glm5Gpu.cu -- CUDA backend for the GLM-5.3-Flash (`glm5-next`) text decoder.
//
// Every kernel here is a per-token transliteration of a function in
// src/cpp/core/ModelGlm5.cpp, in the same order and with the same arithmetic
// shape, so the two paths can be compared on a checkpoint that fits in VRAM:
//
//   CPU (ModelGlm5.cpp)                 GPU (this file)
//   rmsnorm / l2norm / layerNorm   ->   kRmsNorm / kKdaL2 / kLayerNorm
//   hcPreFromMixes + Sinkhorn      ->   kHcPre
//   hcPost                         ->   kHcPost
//   kdaToken conv                  ->   kKdaConv
//   kdaToken recurrence            ->   kKdaState
//   kdaToken out-norm + gate       ->   kKdaOutNorm
//   poolKey                        ->   kPoolKey
//   build_kpool_select + top-k     ->   kKpoolSelect
//   mlaToken per-head k_b/v_b dots ->   kHeadGemvF32
//   mlaToken scores/softmax/av     ->   kMlaScores
//   moeFfn router                  ->   kMoeRouter
//   moeFfn grouped expert GEMV     ->   kExpertGemvF32 / gpu::int8GemvExpert
//
// Design constraints, all deliberate:
//   * The graph runs one token at a time (decode order), so the KDA conv /
//     recurrent state, the MLA latent cache and the k-pool advance exactly as
//     the CPU per-token path does and persist across forward() calls.
//   * Everything runs on the legacy default stream and forward() synchronises
//     once, before the logits are copied to the host.  There is no hidden
//     host round-trip inside a token.
//   * F32 weights are uploaded as F32 and read by kGemvF32.  GGUF block types
//     the engine's existing device GEMV already reads (Q4_K/Q5_K/Q6_K/Q8_0/
//     Q2_K/Q3_K/IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS, plus IQ2_XXS/IQ1_S for expert
//     tensors) stay quantised and go through tinycoder::gpu::int8Gemv /
//     int8GemvExpert.  Every other type is dequantised to F32 once at upload --
//     correct, but it grows VRAM, which is one more reason the 101.8 GB
//     UD-IQ2_XXS checkpoint is NOT runnable on this card.
//   * With TINYCODER_GLM_STREAM=1 the three routed-expert matrices per MoE
//     layer are NOT uploaded: they stay in the host GGUF mmap and only the
//     top-k the router selects is staged through a pinned buffer into a
//     per-layer device cache, then fed to the same expert GEMV with the cache
//     slot as the expert index.  That is the path the full 101.8 GB checkpoint
//     needs; it is validated here on small checkpoints only.
//   * The accumulator order inside the KDA recurrence, the Sinkhorn and the
//     attention softmax is the CPU's order (one thread per row / per head), so
//     those stages agree bit-for-bit; the GEMVs are the only place where the
//     reduction order differs, and that is a few ulp.

#include "Glm5Gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "GGMLDequantize.hpp"
#include "GGUFLoader.hpp"
#include "Int8Gemm.hpp"

namespace tinycoder::glm5gpu {
    namespace {

        bool cudaOk(cudaError_t e, const char *what, std::string *err) {
            if (e == cudaSuccess) return true;
            if (err) *err = std::string("glm5 CUDA: ") + what + ": " + cudaGetErrorString(e);
            return false;
        }

#define GLM5_CUDA_TRY(expr, what)                                      \
    do {                                                               \
        cudaError_t _e = (expr);                                       \
        if (_e != cudaSuccess) {                                       \
            std::fprintf(stderr, "[glm5-gpu] %s failed: %s\n", (what), \
                         cudaGetErrorString(_e));                      \
            return false;                                              \
        }                                                              \
    } while (0)

        // A device matrix.  `rows` is the total row count (experts and MLA
        // per-head tensors are flattened into it), `cols` the row width.
        struct DMat {
            void *p = nullptr;
            uint32_t type = GGML_TYPE_F32;
            int rows = 0;
            int cols = 0;
            bool f32 = false;
        };

        struct DVec {
            float *p = nullptr;
        };

        // One host-resident (streamed) routed-expert matrix.  Kept in the GGUF
        // mmap at its stored type; only the rows of the experts the router
        // selects are copied into the device cache each token.
        struct StreamedMat {
            const uint8_t *host = nullptr;// mmap base of the whole tensor
            uint32_t type = GGML_TYPE_F32;
            int rowsPer = 0;     // weight rows per expert
            int cols = 0;        // row width in values
            size_t rowBytes = 0; // bytes per stored row
            size_t slotBytes = 0;// rowsPer * rowBytes, one expert
            bool f32 = false;
        };

        struct GpuLayer {
            bool kda = false;
            bool dense = false;

            DVec attn_norm, ffn_norm;
            DVec hc_attn_base, hc_attn_scale, hc_ffn_base, hc_ffn_scale;
            DMat hc_attn_fn, hc_ffn_fn;

            // KDA
            DMat wq, wk, wv, wo, f_a, f_b, g_a, g_b, beta;
            DVec conv_q, conv_k, conv_v;
            DVec ssm_a, dt_bias, o_norm;
            float *conv_state[3] = {nullptr, nullptr, nullptr};
            float *rec_state = nullptr;

            // MLA (noPE)
            DMat q_a, q_b, kv_a, k_b, v_b;
            DVec q_a_norm, kv_a_norm;
            DMat idx_q_b, idx_k, idx_gate, idx_proj;
            DVec idx_k_norm, idx_k_norm_b, idx_ape;

            // Dense FFN
            DMat ffn_gate, ffn_up, ffn_down;

            // MoE
            DMat gate_inp;
            DVec exp_bias;
            DMat shexp_gate, shexp_up, shexp_down;
            DMat exps_gate, exps_up, exps_down;

            // Streamed routed experts (TINYCODER_GLM_STREAM=1).  The host
            // tensors are the mmap copy; the DMat cache_* hold the device
            // slots used by the existing expert GEMV (idx = slot).  Empty when
            // streaming is off, and then exps_* above is the resident store.
            StreamedMat sgate, sup, sdown;
            DMat cache_gate, cache_up, cache_down;
            std::vector<int32_t> expSlot;// n_exp -> cache slot, -1 = absent
            std::vector<int32_t> slotExp;// cache slot -> expert, -1 = empty
            int nextSlot = 0;            // round-robin eviction cursor

            // Per-sequence MLA state (device).  The position counter is
            // host-side because every token appends exactly one row.
            float *kv_cache = nullptr; // max_pos * kv_lora
            float *idx_keys = nullptr; // max_pos * idx_dim
            float *idx_gates = nullptr;// max_pos * idx_dim
            float *pool_k = nullptr;   // max_pools * idx_dim
            int pos = 0;

            float limit_exp = 10.0f;
            float limit_shexp = 10.0f;
        };

        // ------------------------------------------------------------------
        // Device kernels
        // ------------------------------------------------------------------
        __device__ __forceinline__ float sigmoid1(float x) {
            return 1.0f / (1.0f + expf(-x));
        }

        __device__ __forceinline__ float warpReduceSum(float v) {
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            return v;
        }

        __device__ __forceinline__ double blockReduceSumDouble(double v, double *sh) {
            const int tid = threadIdx.x;
            sh[tid] = v;
            __syncthreads();
            for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
                if (tid < s) sh[tid] += sh[tid + s];
                __syncthreads();
            }
            return sh[0];
        }

        // y[r] = dot(W row r, x) for an F32 matrix; one warp per row.
        __global__ void kGemvF32(const float *__restrict__ w, int rows, int cols,
                                 const float *__restrict__ x,
                                 float *__restrict__ y) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int nwarp = blockDim.x >> 5;
            const int r = blockIdx.x * nwarp + warp;
            if (r >= rows) return;
            const float *row = w + static_cast<size_t>(r) * cols;
            float acc = 0.0f;
            for (int c = lane; c < cols; c += 32) acc += row[c] * x[c];
            acc = warpReduceSum(acc);
            if (lane == 0) y[r] = acc;
        }

        // Per-head GEMV: `nh` independent [rowsPer][cols] matrices, one warp
        // per output row.  Used for the absorbed MLA k_b / v_b projections,
        // where each head owns its own weight slab (GGUF layout [cols, rows,
        // nh] flattened head-major).
        __global__ void kHeadGemvF32(const float *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int nh, int rowsPer,
                                     int cols) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int nwarp = blockDim.x >> 5;
            const int idx = blockIdx.x * nwarp + warp;
            const int h = idx / rowsPer;
            if (h >= nh) return;
            const int r = idx - h * rowsPer;
            const float *row = w + (static_cast<size_t>(h) * rowsPer + r) * cols;
            const float *xh = x + static_cast<size_t>(h) * cols;
            float acc = 0.0f;
            for (int c = lane; c < cols; c += 32) acc += row[c] * xh[c];
            acc = warpReduceSum(acc);
            if (lane == 0) y[static_cast<size_t>(h) * rowsPer + r] = acc;
        }

        // Expert-indexed F32 GEMV: out[e][r] = dot(W[idx[e]] row r, x_e).
        // xStride == 0: every expert reads the same row (gate/up);
        // xStride == cols: per-expert rows are contiguous (down).
        __global__ void kExpertGemvF32(const float *__restrict__ w, int rowsPer,
                                       int cols, const int *__restrict__ idx,
                                       int xStride, const float *__restrict__ x,
                                       float *__restrict__ out) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int nwarp = blockDim.x >> 5;
            const int e = blockIdx.x;
            const int r = blockIdx.y * nwarp + warp;
            if (r >= rowsPer) return;
            const int row = idx[e] * rowsPer + r;
            const float *wr = w + static_cast<size_t>(row) * cols;
            const float *xe = x + (xStride == 0 ? 0 : static_cast<size_t>(e) * cols);
            float acc = 0.0f;
            for (int c = lane; c < cols; c += 32) acc += wr[c] * xe[c];
            acc = warpReduceSum(acc);
            if (lane == 0) out[static_cast<size_t>(e) * rowsPer + r] = acc;
        }

        // y = x / sqrt(mean(x^2) + eps) * w   (w may be null).
        // The sum of squares is accumulated in double, like the CPU reference.
        __global__ void kRmsNorm(const float *__restrict__ x,
                                 const float *__restrict__ w, int n, float eps,
                                 float *__restrict__ y) {
            __shared__ double sh[256];
            __shared__ float invS;
            const int tid = threadIdx.x;
            double ss = 0.0;
            for (int i = tid; i < n; i += blockDim.x)
                ss += static_cast<double>(x[i]) * x[i];
            ss = blockReduceSumDouble(ss, sh);
            if (tid == 0)
                invS = 1.0f / sqrtf(static_cast<float>(ss) / static_cast<float>(n) + eps);
            __syncthreads();
            const float inv = invS;
            for (int i = tid; i < n; i += blockDim.x)
                y[i] = x[i] * inv * (w ? w[i] : 1.0f);
        }

        // ggml_norm: (x - mean) / sqrt(var + eps) * w + b, mean/var over n.
        __global__ void kLayerNorm(const float *__restrict__ x,
                                   const float *__restrict__ w,
                                   const float *__restrict__ b, int n, float eps,
                                   float *__restrict__ y) {
            __shared__ double sh[256];
            __shared__ float meanS;
            __shared__ float scaleS;
            const int tid = threadIdx.x;
            double sum = 0.0;
            for (int i = tid; i < n; i += blockDim.x) sum += x[i];
            sum = blockReduceSumDouble(sum, sh);
            if (tid == 0) meanS = static_cast<float>(sum / static_cast<double>(n));
            __syncthreads();
            const float mean = meanS;
            double var = 0.0;
            for (int i = tid; i < n; i += blockDim.x) {
                const double d = static_cast<double>(x[i]) - mean;
                var += d * d;
            }
            var = blockReduceSumDouble(var, sh);
            if (tid == 0)
                scaleS = 1.0f / sqrtf(static_cast<float>(var) / static_cast<float>(n) + eps);
            __syncthreads();
            const float scale = scaleS;
            for (int i = tid; i < n; i += blockDim.x)
                y[i] = (x[i] - mean) * scale * w[i] + b[i];
        }

        // llama.cpp build_gdn_l2_norm: x / sqrt(sum(x^2) + eps), one thread per
        // head so the reduction order matches the CPU path exactly.
        __global__ void kKdaL2(const float *__restrict__ qc,
                               const float *__restrict__ kc, int nh, int hd,
                               float eps, float *__restrict__ qn,
                               float *__restrict__ kn) {
            const int h = blockIdx.x * blockDim.x + threadIdx.x;
            if (h >= nh) return;
            const float *q = qc + static_cast<size_t>(h) * hd;
            const float *k = kc + static_cast<size_t>(h) * hd;
            double ssq = 0.0, ssk = 0.0;
            for (int i = 0; i < hd; ++i) {
                ssq += static_cast<double>(q[i]) * q[i];
                ssk += static_cast<double>(k[i]) * k[i];
            }
            const float invq = 1.0f / sqrtf(static_cast<float>(ssq) + eps);
            const float invk = 1.0f / sqrtf(static_cast<float>(ssk) + eps);
            float *qo = qn + static_cast<size_t>(h) * hd;
            float *ko = kn + static_cast<size_t>(h) * hd;
            for (int i = 0; i < hd; ++i) {
                qo[i] = q[i] * invq;
                ko[i] = k[i] * invk;
            }
        }

        __global__ void kSiluMul(const float *__restrict__ g,
                                 const float *__restrict__ u, int n,
                                 float *__restrict__ y) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float gv = g[i];
            y[i] = (gv * sigmoid1(gv)) * u[i];
        }

        __global__ void kSwigluClamp(const float *__restrict__ g,
                                     const float *__restrict__ u, int n,
                                     float limit, float *__restrict__ y) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float gv = fminf(g[i], limit);
            const float uv = fmaxf(-limit, fminf(u[i], limit));
            y[i] = (gv * sigmoid1(gv)) * uv;
        }

        __global__ void kAddInto(float *__restrict__ out,
                                 const float *__restrict__ add, int n) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            out[i] += add[i];
        }

        // mHC pre scalar half: the 24-wide hc_mix -> pre/post/comb, the
        // Sinkhorn normalisation, and cur = sum_h pre[h] * x[h].  Thread 0 runs
        // the 24-element math (exactly the CPU statement order); the block
        // then writes cur in parallel.
        __global__ void kHcPre(const float *__restrict__ mixes,
                               const float *__restrict__ scale,
                               const float *__restrict__ base,
                               const float *__restrict__ x, int n, int hc,
                               float hcEps, int iters, float *__restrict__ pre,
                               float *__restrict__ post, float *__restrict__ comb,
                               float *__restrict__ cur) {
            __shared__ float sPre[16];
            __shared__ float sPost[16];
            __shared__ float sComb[256];// hc*hc, hc <= 16
            const int tid = threadIdx.x;
            if (tid == 0) {
                for (int h = 0; h < hc; ++h)
                    sPre[h] = sigmoid1(mixes[h] * scale[0] + base[h]) + 1e-6f;
                for (int h = 0; h < hc; ++h)
                    sPost[h] = 2.0f * sigmoid1(mixes[hc + h] * scale[1] + base[hc + h]);
                for (int dst = 0; dst < hc; ++dst)
                    for (int src = 0; src < hc; ++src)
                        sComb[dst + hc * src] =
                                mixes[2 * hc + dst + hc * src] * scale[2] +
                                base[2 * hc + dst + hc * src];
                // softmax over dst, per src
                for (int src = 0; src < hc; ++src) {
                    float m = -INFINITY;
                    for (int dst = 0; dst < hc; ++dst)
                        m = fmaxf(m, sComb[dst + hc * src]);
                    float s = 0.0f;
                    for (int dst = 0; dst < hc; ++dst) {
                        sComb[dst + hc * src] = expf(sComb[dst + hc * src] - m);
                        s += sComb[dst + hc * src];
                    }
                    for (int dst = 0; dst < hc; ++dst)
                        sComb[dst + hc * src] = sComb[dst + hc * src] / s + hcEps;
                }
                for (int dst = 0; dst < hc; ++dst) {
                    float s = 0.0f;
                    for (int src = 0; src < hc; ++src) s += sComb[dst + hc * src];
                    s += hcEps;
                    for (int src = 0; src < hc; ++src) sComb[dst + hc * src] /= s;
                }
                for (int it = 1; it < iters; ++it) {
                    for (int src = 0; src < hc; ++src) {
                        float s = 0.0f;
                        for (int dst = 0; dst < hc; ++dst) s += sComb[dst + hc * src];
                        s += hcEps;
                        for (int dst = 0; dst < hc; ++dst) sComb[dst + hc * src] /= s;
                    }
                    for (int dst = 0; dst < hc; ++dst) {
                        float s = 0.0f;
                        for (int src = 0; src < hc; ++src) s += sComb[dst + hc * src];
                        s += hcEps;
                        for (int src = 0; src < hc; ++src) sComb[dst + hc * src] /= s;
                    }
                }
                for (int h = 0; h < hc; ++h) {
                    pre[h] = sPre[h];
                    post[h] = sPost[h];
                }
                for (int i = 0; i < hc * hc; ++i) comb[i] = sComb[i];
            }
            __syncthreads();
            for (int i = tid; i < n; i += blockDim.x) {
                float acc = 0.0f;
                for (int h = 0; h < hc; ++h) acc += sPre[h] * x[h * n + i];
                cur[i] = acc;
            }
        }

        // mHC post: out[dst][i] = cur[i]*post[dst] + sum_src comb[dst][src]*residual[src][i].
        __global__ void kHcPost(const float *__restrict__ cur,
                                const float *__restrict__ residual,
                                const float *__restrict__ post,
                                const float *__restrict__ comb, int n, int hc,
                                float *__restrict__ out) {
            const int dst = blockIdx.y;
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            float o = cur[i] * post[dst];
            for (int src = 0; src < hc; ++src)
                o += comb[dst + hc * src] * residual[static_cast<size_t>(src) * n + i];
            out[static_cast<size_t>(dst) * n + i] = o;
        }

        __global__ void kHcMean(const float *__restrict__ inp, int n, int hc,
                                float *__restrict__ mean) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            float m = 0.0f;
            for (int h = 0; h < hc; ++h)
                m += inp[static_cast<size_t>(h) * n + i] / static_cast<float>(hc);
            mean[i] = m;
        }

        // Depthwise causal conv (kernel 4, no activation bias), all three
        // streams in one launch.  State is [3][d_inner] per stream and holds
        // the last three inputs, channel-major, exactly like the CPU path.
        __global__ void kKdaConv(const float *__restrict__ q,
                                 const float *__restrict__ k,
                                 const float *__restrict__ v,
                                 float *__restrict__ stq, float *__restrict__ stk,
                                 float *__restrict__ stv,
                                 const float *__restrict__ wq,
                                 const float *__restrict__ wk,
                                 const float *__restrict__ wv, int di,
                                 float *__restrict__ qc, float *__restrict__ kc,
                                 float *__restrict__ vc) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= di) return;
            float bq[4], bk[4], bv[4];
            bq[0] = stq[c];
            bq[1] = stq[di + c];
            bq[2] = stq[2 * di + c];
            bq[3] = q[c];
            bk[0] = stk[c];
            bk[1] = stk[di + c];
            bk[2] = stk[2 * di + c];
            bk[3] = k[c];
            bv[0] = stv[c];
            bv[1] = stv[di + c];
            bv[2] = stv[2 * di + c];
            bv[3] = v[c];
            stq[c] = bq[1];
            stq[di + c] = bq[2];
            stq[2 * di + c] = bq[3];
            stk[c] = bk[1];
            stk[di + c] = bk[2];
            stk[2 * di + c] = bk[3];
            stv[c] = bv[1];
            stv[di + c] = bv[2];
            stv[2 * di + c] = bv[3];
            // Conv weights are [4,1,d_inner]: index = tap + 4*channel.
            float sq = 0.0f, sk = 0.0f, sv = 0.0f;
            for (int t = 0; t < 4; ++t) {
                sq += wq[c * 4 + t] * bq[t];
                sk += wk[c * 4 + t] * bk[t];
                sv += wv[c * 4 + t] * bv[t];
            }
            qc[c] = sq * sigmoid1(sq);
            kc[c] = sk * sigmoid1(sk);
            vc[c] = sv * sigmoid1(sv);
        }

        // g1 = kda_lower * sigmoid(-(fb + dt_bias) * A[head]); beta = sigmoid(raw).
        __global__ void kKdaGate(const float *__restrict__ fb,
                                 const float *__restrict__ dtBias,
                                 const float *__restrict__ ssmA,
                                 const float *__restrict__ betaRaw, int nh,
                                 int hd, float lower, int di,
                                 float *__restrict__ g1,
                                 float *__restrict__ beta) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < di) {
                const int h = i / hd;
                const float gv = (fb[i] + dtBias[i]) * ssmA[h];
                g1[i] = lower * sigmoid1(-gv);
            }
            if (i < nh) beta[i] = sigmoid1(betaRaw[i]);
        }

        // One block per head; one thread per state row so every dot runs in the
        // CPU's order.  S[j][i] is the hd x hd delta-rule state.
        __global__ void kKdaState(float *__restrict__ S,
                                  const float *__restrict__ g1,
                                  const float *__restrict__ q,
                                  const float *__restrict__ k,
                                  const float *__restrict__ v,
                                  const float *__restrict__ beta, int hd,
                                  float scale, float *__restrict__ outv) {
            extern __shared__ float sh[];
            float *decay = sh;
            float *delta = sh + hd;
            const int h = blockIdx.x;
            const int tid = threadIdx.x;
            float *Sh = S + static_cast<size_t>(h) * hd * hd;
            const float *gh = g1 + static_cast<size_t>(h) * hd;
            const float *qh = q + static_cast<size_t>(h) * hd;
            const float *kh = k + static_cast<size_t>(h) * hd;
            const float *vh = v + static_cast<size_t>(h) * hd;
            float *oh = outv + static_cast<size_t>(h) * hd;
            for (int i = tid; i < hd; i += blockDim.x) decay[i] = expf(gh[i]);
            __syncthreads();
            for (int j = tid; j < hd; j += blockDim.x) {
                float *row = Sh + static_cast<size_t>(j) * hd;
                for (int i = 0; i < hd; ++i) row[i] *= decay[i];
            }
            __syncthreads();
            const float b = beta[h];
            for (int j = tid; j < hd; j += blockDim.x) {
                const float *row = Sh + static_cast<size_t>(j) * hd;
                float s = 0.0f;
                for (int i = 0; i < hd; ++i) s += row[i] * kh[i];
                delta[j] = (vh[j] - s) * b;
            }
            __syncthreads();
            for (int j = tid; j < hd; j += blockDim.x) {
                float *row = Sh + static_cast<size_t>(j) * hd;
                const float dj = delta[j];
                for (int i = 0; i < hd; ++i) row[i] += kh[i] * dj;
            }
            __syncthreads();
            for (int j = tid; j < hd; j += blockDim.x) {
                const float *row = Sh + static_cast<size_t>(j) * hd;
                float s = 0.0f;
                for (int i = 0; i < hd; ++i) s += row[i] * qh[i];
                oh[j] = s * scale;
            }
        }

        // Per-head output RMS norm (float accumulation, like the CPU), then the
        // g2 sigmoid gate.  One thread per head.
        __global__ void kKdaOutNorm(const float *__restrict__ outv,
                                    const float *__restrict__ oNorm,
                                    const float *__restrict__ g2, int nh, int hd,
                                    float eps, float *__restrict__ gated) {
            const int h = blockIdx.x * blockDim.x + threadIdx.x;
            if (h >= nh) return;
            const float *o = outv + static_cast<size_t>(h) * hd;
            float ss = 0.0f;
            for (int i = 0; i < hd; ++i) ss += o[i] * o[i];
            const float inv = 1.0f / sqrtf(ss / static_cast<float>(hd) + eps);
            float *dst = gated + static_cast<size_t>(h) * hd;
            const float *g = g2 + static_cast<size_t>(h) * hd;
            for (int i = 0; i < hd; ++i)
                dst[i] = (o[i] * inv * oNorm[i]) * sigmoid1(g[i]);
        }

        // Pool the kpool keys ending at `pos`: softmax over the pool axis of
        // (gate + ape), per indexer dimension, then the weighted key sum.
        __global__ void kPoolKey(const float *__restrict__ gates,
                                 const float *__restrict__ keys,
                                 const float *__restrict__ ape, int pos,
                                 int kpool, int dim, float *__restrict__ pooled) {
            const int d = blockIdx.x * blockDim.x + threadIdx.x;
            if (d >= dim) return;
            float probs[32];
            float m = -INFINITY;
            for (int j = 0; j < kpool; ++j) {
                const int t = pos - kpool + 1 + j;
                probs[j] = gates[static_cast<size_t>(t) * dim + d] + ape[d + dim * j];
                m = fmaxf(m, probs[j]);
            }
            float z = 0.0f;
            for (int j = 0; j < kpool; ++j) {
                probs[j] = expf(probs[j] - m);
                z += probs[j];
            }
            float acc = 0.0f;
            for (int j = 0; j < kpool; ++j) {
                const int t = pos - kpool + 1 + j;
                acc += (probs[j] / z) * keys[static_cast<size_t>(t) * dim + d];
            }
            pooled[d] = acc;
        }

        // Lightning-indexer scores, top-k pool selection and the visible mask.
        // One thread per pool for the scores; thread 0 then does the (tiny)
        // selection and writes the mask, exactly as build_kpool_select does.
        __global__ void kKpoolSelect(const float *__restrict__ iq,
                                     const float *__restrict__ poolK,
                                     const float *__restrict__ w, int nv,
                                     int nTopPool, int idxHeads, int idxDim,
                                     int kpool, int pos, int T,
                                     float *__restrict__ scores,
                                     unsigned char *__restrict__ used,
                                     unsigned char *__restrict__ visible) {
            const float wscale = 1.0f / sqrtf(static_cast<float>(idxDim * idxHeads));
            const int tid = threadIdx.x;
            for (int j = tid; j < nv; j += blockDim.x) {
                float s = 0.0f;
                const float *pk = poolK + static_cast<size_t>(j) * idxDim;
                for (int h = 0; h < idxHeads; ++h) {
                    const float *qh = iq + static_cast<size_t>(h) * idxDim;
                    float dot = 0.0f;
                    for (int d = 0; d < idxDim; ++d) dot += qh[d] * pk[d];
                    s += fmaxf(dot, 0.0f) * (w[h] * wscale);
                }
                scores[j] = s;
            }
            __syncthreads();
            if (tid != 0) return;
            for (int j = 0; j < nv; ++j) used[j] = 0;
            for (int t = 0; t < T; ++t) visible[t] = 0;
            const int nSel = nTopPool < nv ? nTopPool : nv;
            for (int k = 0; k < nSel; ++k) {
                int best = -1;
                float bs = -INFINITY;
                for (int j = 0; j < nv; ++j) {
                    if (used[j]) continue;
                    if (scores[j] > bs) {
                        bs = scores[j];
                        best = j;
                    }
                }
                if (best < 0) break;
                used[best] = 1;
                for (int m = 0; m < kpool; ++m) {
                    const int t = best * kpool + m;
                    if (t < T) visible[t] = 1;
                }
            }
            const int nTail = (pos + 1) % kpool;
            for (int k = 0; k < nTail; ++k) visible[pos - k] = 1;
        }

        // Sparse MLA attention: scores[t] = dot(qa_h, kv[t]) * scale over the
        // visible tokens, softmax, then attn[h][k] = sum_t p_t * kv[t][k] / z.
        // One block per head; the dot and the k-sum run in token order so the
        // result matches the CPU path term by term.
        __global__ void kMlaScores(const float *__restrict__ qa,
                                   const float *__restrict__ kv, int T,
                                   const unsigned char *__restrict__ visible,
                                   int vl, float scale, float *__restrict__ attn) {
            extern __shared__ float sh[];
            float *scores = sh;// T entries
            __shared__ float zs;
            const int h = blockIdx.x;
            const int tid = threadIdx.x;
            const float *qah = qa + static_cast<size_t>(h) * vl;
            for (int t = tid; t < T; t += blockDim.x) {
                if (!visible[t]) {
                    scores[t] = 0.0f;
                    continue;
                }
                const float *row = kv + static_cast<size_t>(t) * vl;
                float s = 0.0f;
                for (int k = 0; k < vl; ++k) s += qah[k] * row[k];
                scores[t] = s * scale;
            }
            __syncthreads();
            if (tid == 0) {
                float m = -INFINITY;
                for (int t = 0; t < T; ++t)
                    if (visible[t]) m = fmaxf(m, scores[t]);
                float z = 0.0f;
                for (int t = 0; t < T; ++t) {
                    if (!visible[t]) continue;
                    scores[t] = expf(scores[t] - m);
                    z += scores[t];
                }
                zs = z;
            }
            __syncthreads();
            const float zval = zs;
            float *out = attn + static_cast<size_t>(h) * vl;
            for (int k = tid; k < vl; k += blockDim.x) {
                float a = 0.0f;
                for (int t = 0; t < T; ++t) {
                    if (!visible[t]) continue;
                    a += scores[t] * kv[static_cast<size_t>(t) * vl + k];
                }
                out[k] = a / zval;
            }
        }

        // MoE router: sigmoid + bias, top-k by (p + bias), renormalised by the
        // sum of the selected p's (floored at 2^-14), scaled by exp_scale.
        __global__ void kMoeRouter(const float *__restrict__ logits,
                                   const float *__restrict__ bias, int nExp,
                                   int nUsed, float expScale,
                                   int *__restrict__ idxOut,
                                   float *__restrict__ wOut,
                                   unsigned char *__restrict__ used) {
            if (threadIdx.x != 0 || blockIdx.x != 0) return;
            for (int e = 0; e < nExp; ++e) used[e] = 0;
            for (int k = 0; k < nUsed; ++k) {
                int best = -1;
                float bs = -INFINITY;
                for (int e = 0; e < nExp; ++e) {
                    if (used[e]) continue;
                    const float s = sigmoid1(logits[e]) + bias[e];
                    if (s > bs) {
                        bs = s;
                        best = e;
                    }
                }
                if (best < 0) break;
                used[best] = 1;
                idxOut[k] = best;
            }
            float wsum = 0.0f;
            for (int k = 0; k < nUsed; ++k) wsum += sigmoid1(logits[idxOut[k]]);
            if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
            for (int k = 0; k < nUsed; ++k)
                wOut[k] = sigmoid1(logits[idxOut[k]]) / wsum * expScale;
        }

        // out[i] = sum_k w[k] * y[k][i]  (ranked expert order, like the CPU).
        __global__ void kMoeSum(const float *__restrict__ y,
                                const float *__restrict__ w, int nUsed, int n,
                                float *__restrict__ out) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            float acc = 0.0f;
            for (int k = 0; k < nUsed; ++k)
                acc += w[k] * y[static_cast<size_t>(k) * n + i];
            out[i] = acc;
        }

        // ==================================================================
        // Engine state
        // ==================================================================
        struct Ctx {
            GGUFLoader *loader = nullptr;
            // Cooperative cancellation, polled between tokens/layers/blocks.
            std::function<bool()> abort;

            uint32_t n_embd = 0, n_layer = 0, n_head = 0, head_dim = 0, d_inner = 0;
            uint32_t hc = 0, hc_mix = 0;
            uint32_t q_lora = 0, kv_lora = 0, qk_nope = 0, v_head = 0;
            uint32_t n_ff = 0, n_exp = 0, n_exp_used = 0, ff_exp = 0;
            uint32_t vocab = 0, dense_lead = 0;
            uint32_t idx_heads = 0, idx_dim = 0, idx_kpool = 0, idx_top_k = 0;
            uint32_t max_pos = 0, max_pools = 0;
            float rms_eps = 1e-5f, norm_eps = 1e-5f, hc_eps = 1e-6f;
            uint32_t hc_iters = 20;
            float kda_lower = -5.0f, exp_scale = 1.0f;
            std::vector<float> clamp_exp, clamp_shexp;

            // Expert streaming (TINYCODER_GLM_STREAM=1).  cache_slots is the
            // configured per-layer capacity; stage_slots is what is allocated
            // (at least the top-k, so one token fits one batch unless the
            // configured cache is smaller than the selection).
            bool stream = false;
            bool streamActive = false;
            int cacheSlots = 0;
            int stageSlots = 0;
            uint8_t *pinnedStage = nullptr; // stage_slots * (gate+up+down)
            int32_t *pinnedIdx = nullptr;   // top-k cache slot ids
            int32_t *pinnedRouter = nullptr;// top-k expert ids copied D2H
            int32_t *dSlotIdx = nullptr;    // top-k cache slot ids (device)
            std::vector<uint8_t> slotUsed;  // stage_slots scratch
            size_t pinnedGateOffset = 0, pinnedUpOffset = 0;
            size_t pinnedDownOffset = 0;
            size_t stageGateBytes = 0, stageUpBytes = 0, stageDownBytes = 0;
            size_t cache_bytes = 0;
            size_t stream_bytes = 0;
            uint64_t stream_copies = 0;
            cudaEvent_t copyStart = nullptr, copyEnd = nullptr;
            double stage_ms = 0.0, dma_ms = 0.0;

            // Host-side embedding row: the table is dequantised one row at a
            // time, so the 154,880 x 4096 embedding never needs VRAM.
            const uint8_t *emb_host = nullptr;
            uint32_t emb_type = GGML_TYPE_F32;
            int emb_rows = 0, emb_cols = 0;
            size_t emb_row_bytes = 0;
            std::vector<float> emb_row_host;

            DVec out_norm;
            DMat out;
            std::vector<GpuLayer> layers;

            // token-level scratch
            float *dX = nullptr;       // n_embd
            float *dInpL = nullptr;    // hc*n_embd
            float *dResidual = nullptr;// hc*n_embd
            float *dFv = nullptr;      // hc*n_embd (hc pre norm)
            float *dMixes = nullptr;   // hc_mix
            float *dPre = nullptr;     // hc
            float *dPost = nullptr;    // hc
            float *dComb = nullptr;    // hc*hc
            float *dCur = nullptr;     // n_embd
            float *dNormed = nullptr;  // n_embd
            float *dBlkOut = nullptr;  // n_embd
            float *dMean = nullptr;    // n_embd
            float *dHn = nullptr;      // n_embd
            float *dLogits = nullptr;  // vocab

            // KDA scratch
            float *dQ = nullptr, *dK = nullptr, *dV = nullptr;   // d_inner
            float *dFa = nullptr;                                // head_dim
            float *dFb = nullptr, *dG2 = nullptr;                // d_inner
            float *dBetaRaw = nullptr, *dBeta = nullptr;         // n_head
            float *dQc = nullptr, *dKc = nullptr, *dVc = nullptr;// d_inner
            float *dQn = nullptr, *dKn = nullptr;                // d_inner
            float *dG1 = nullptr;                                // d_inner
            float *dOutv = nullptr, *dGated = nullptr;           // d_inner

            // MLA scratch
            float *dQr = nullptr, *dQrn = nullptr;                  // q_lora
            float *dQFull = nullptr;                                // n_head*qk_nope
            float *dIq = nullptr;                                   // ih*id
            float *dIkRaw = nullptr, *dIk = nullptr, *dIg = nullptr;// idx_dim
            float *dKvl = nullptr, *dKvn = nullptr;                 // kv_lora
            float *dIdxW = nullptr;                                 // idx_heads
            float *dQa = nullptr;                                   // n_head*kv_lora
            float *dAttn = nullptr;                                 // n_head*kv_lora
            float *dVv = nullptr;                                   // n_head*v_head
            float *dIdxScores = nullptr;                            // max_pools
            unsigned char *dIdxUsed = nullptr;                      // max_pools
            unsigned char *dVisible = nullptr;                      // max_pos

            // MoE / FFN scratch
            float *dRouterLogits = nullptr;      // n_exp
            int *dRouterIdx = nullptr;           // n_exp_used
            float *dRouterW = nullptr;           // n_exp_used
            unsigned char *dRouterUsed = nullptr;// n_exp
            float *dGateA = nullptr, *dUpA = nullptr, *dActA = nullptr;
            float *dEY = nullptr;                                  // n_exp_used*n
            float *dSG = nullptr, *dSU = nullptr, *dSAct = nullptr;// ff_exp
            float *dSY = nullptr;                                  // n_embd

            std::vector<void *> owned;
            std::vector<void *> ownedHost;// cudaHostAlloc'd staging
            size_t weight_bytes = 0;
            size_t state_bytes = 0;
            bool int8 = false;
            bool built = false;

            ~Ctx() {
                if (copyStart) cudaEventDestroy(copyStart);
                if (copyEnd) cudaEventDestroy(copyEnd);
                for (void *p: owned) cudaFree(p);
                for (void *p: ownedHost) cudaFreeHost(p);
            }

            bool allocHost(size_t bytes, void *&p, const char *what,
                           std::string *err) {
                p = nullptr;
                if (!cudaOk(cudaHostAlloc(&p, bytes ? bytes : 1,
                                          cudaHostAllocDefault),
                            what, err))
                    return false;
                ownedHost.push_back(p);
                return true;
            }

            bool allocF(size_t n, float *&p, const char *what, std::string *err) {
                void *raw = nullptr;
                const size_t bytes = (n ? n : 1) * sizeof(float);
                if (!cudaOk(cudaMalloc(&raw, bytes), what, err)) return false;
                owned.push_back(raw);
                p = static_cast<float *>(raw);
                state_bytes += bytes;
                return true;
            }
            bool allocU8(size_t n, unsigned char *&p, const char *what,
                         std::string *err) {
                void *raw = nullptr;
                const size_t bytes = n ? n : 1;
                if (!cudaOk(cudaMalloc(&raw, bytes), what, err)) return false;
                owned.push_back(raw);
                p = static_cast<unsigned char *>(raw);
                state_bytes += bytes;
                return true;
            }
            bool allocI32(size_t n, int *&p, const char *what, std::string *err) {
                void *raw = nullptr;
                const size_t bytes = (n ? n : 1) * sizeof(int);
                if (!cudaOk(cudaMalloc(&raw, bytes), what, err)) return false;
                owned.push_back(raw);
                p = static_cast<int *>(raw);
                state_bytes += bytes;
                return true;
            }
        };

        struct HostTensor {
            const uint8_t *p = nullptr;
            uint32_t type = GGML_TYPE_F32;
            int rows = 0;
            int cols = 0;
            size_t row_bytes = 0;
        };

        HostTensor hostTensor(GGUFLoader &loader, const std::string &name, int rows,
                              int cols, bool *ok, std::string *err) {
            HostTensor t;
            const TensorInfo *ti = loader.getTensorInfo(name);
            if (!ti) {
                if (err) *err = "missing tensor " + name;
                *ok = false;
                return t;
            }
            t.cols = static_cast<int>(ti->shape[0]);
            size_t total = 1;
            for (size_t d: ti->shape) total *= d;
            t.rows = t.cols ? static_cast<int>(total / static_cast<size_t>(t.cols)) : 1;
            if ((rows && t.rows != rows) || (cols && t.cols != cols)) {
                if (err) {
                    *err = "shape mismatch " + name + ": [" + std::to_string(t.rows) +
                           "," + std::to_string(t.cols) + "] vs [" +
                           std::to_string(rows) + "," + std::to_string(cols) + "]";
                }
                *ok = false;
                return t;
            }
            t.type = ti->type;
            t.p = reinterpret_cast<const uint8_t *>(loader.getTensor(name));
            if (!t.p) {
                if (err) *err = "unreadable tensor " + name;
                *ok = false;
                return t;
            }
            const uint32_t bs = ggmlBlockSize(t.type);
            if (bs == 0 || static_cast<uint32_t>(t.cols) % bs != 0) {
                if (err) {
                    *err = "tensor " + name + " has " + std::to_string(t.cols) +
                           " columns, not a multiple of the " + std::to_string(bs) +
                           "-value block";
                }
                *ok = false;
                return t;
            }
            t.row_bytes = static_cast<size_t>(t.cols / bs) * ggmlTypeSize(t.type);
            *ok = true;
            return t;
        }

        bool typeReadableByDeviceGemv(uint32_t type) {
            switch (type) {
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ3_XXS:
                    return true;
                default:
                    return false;
            }
        }

        // IQ2_XXS / IQ1_S have an expert-indexed kernel but no dense one in
        // this tree, so they stay quantised only for the expert tensors.
        bool typeReadableByExpertGemv(uint32_t type) {
            return typeReadableByDeviceGemv(type) || type == GGML_TYPE_IQ2_XXS ||
                   type == GGML_TYPE_IQ1_S;
        }

        // Upload one matrix, quantised when the device GEMV can read it,
        // otherwise dequantised to F32 once.
        bool uploadMat(Ctx &g, GGUFLoader &loader, const std::string &name, int rows,
                       int cols, bool forceF32, bool expertTensor, DMat &out,
                       std::string *err) {
            bool ok = false;
            HostTensor t = hostTensor(loader, name, rows, cols, &ok, err);
            if (!ok) return false;
            const uint64_t n = static_cast<uint64_t>(t.rows) * t.cols;
            const bool keep = !forceF32 && t.type != GGML_TYPE_F32 && g.int8 &&
                              (expertTensor ? typeReadableByExpertGemv(t.type)
                                            : typeReadableByDeviceGemv(t.type));
            out.rows = t.rows;
            out.cols = t.cols;
            out.type = t.type;
            out.f32 = false;
            if (keep) {
                void *raw = nullptr;
                const size_t bytes = static_cast<size_t>(t.rows) * t.row_bytes;
                if (!cudaOk(cudaMalloc(&raw, bytes ? bytes : 1), name.c_str(), err))
                    return false;
                g.owned.push_back(raw);
                if (!cudaOk(cudaMemcpy(raw, t.p, bytes, cudaMemcpyHostToDevice),
                            ("upload " + name).c_str(), err))
                    return false;
                out.p = raw;
                g.weight_bytes += bytes;
                return true;
            }
            // Dequantise on the host into F32 (or copy F32 straight through).
            if (t.type == GGML_TYPE_F32) {
                void *raw = nullptr;
                const size_t bytes = static_cast<size_t>(n) * sizeof(float);
                if (!cudaOk(cudaMalloc(&raw, bytes ? bytes : 1), name.c_str(), err))
                    return false;
                g.owned.push_back(raw);
                if (!cudaOk(cudaMemcpy(raw, t.p, bytes, cudaMemcpyHostToDevice),
                            ("upload " + name).c_str(), err))
                    return false;
                out.p = raw;
                out.type = GGML_TYPE_F32;
                out.f32 = true;
                g.weight_bytes += bytes;
                return true;
            }
            std::vector<float> host(static_cast<size_t>(n));
            {
                const uint32_t bs = ggmlBlockSize(t.type);
                const uint32_t ts = ggmlTypeSize(t.type);
                std::vector<float> block(bs);
                for (int r = 0; r < t.rows; ++r) {
                    const uint8_t *rowp = t.p + static_cast<size_t>(r) * t.row_bytes;
                    float *dst = host.data() + static_cast<size_t>(r) * t.cols;
                    for (int c = 0; c < t.cols; c += static_cast<int>(bs)) {
                        GGMLDequantize::dequantizeBlock(
                                t.type,
                                rowp + static_cast<size_t>(c / static_cast<int>(bs)) * ts,
                                block.data(), bs);
                        std::memcpy(dst + c, block.data(), sizeof(float) * bs);
                    }
                }
                std::fprintf(stderr,
                             "[glm5-gpu] tensor %s type %u is not readable by the "
                             "device GEMV; dequantised to F32 (%.1f MB)\n",
                             name.c_str(), t.type,
                             static_cast<double>(n) * sizeof(float) / (1024.0 * 1024.0));
            }
            void *raw = nullptr;
            const size_t bytes = static_cast<size_t>(n) * sizeof(float);
            if (!cudaOk(cudaMalloc(&raw, bytes ? bytes : 1), name.c_str(), err))
                return false;
            g.owned.push_back(raw);
            if (!cudaOk(cudaMemcpy(raw, host.data(), bytes, cudaMemcpyHostToDevice),
                        ("upload " + name).c_str(), err))
                return false;
            out.p = raw;
            out.type = GGML_TYPE_F32;
            out.f32 = true;
            g.weight_bytes += bytes;
            return true;
        }

        // Resolve a routed-expert tensor that will stay in the host mmap.
        // F32 is copied raw; a quantised type is accepted only when the device
        // expert GEMV can read its GGUF blocks in place, because the cache
        // stores the blocks verbatim.
        bool resolveStreamedMat(Ctx &g, GGUFLoader &loader, const std::string &name,
                                int rows, int cols, int rowsPer, StreamedMat &out,
                                std::string *err) {
            bool ok = false;
            HostTensor t = hostTensor(loader, name, rows, cols, &ok, err);
            if (!ok) return false;
            if (rowsPer <= 0 || t.rows % rowsPer != 0) {
                if (err) {
                    *err = "streamed tensor " + name + ": " +
                           std::to_string(t.rows) + " rows is not a multiple of " +
                           std::to_string(rowsPer);
                }
                return false;
            }
            const int nExp = t.rows / rowsPer;
            if (nExp != static_cast<int>(g.n_exp)) {
                if (err) {
                    *err = "streamed tensor " + name + ": " +
                           std::to_string(nExp) + " experts, config says " +
                           std::to_string(g.n_exp);
                }
                return false;
            }
            out.host = t.p;
            out.type = t.type;
            out.rowsPer = rowsPer;
            out.cols = t.cols;
            out.rowBytes = t.row_bytes;
            out.slotBytes = static_cast<size_t>(rowsPer) * t.row_bytes;
            out.f32 = t.type == GGML_TYPE_F32;
            if (out.f32) return true;
            if (!g.int8 || !typeReadableByExpertGemv(t.type)) {
                if (err) {
                    *err = "streamed tensor " + name + " has GGUF type " +
                           std::to_string(t.type) +
                           ", which this device expert GEMV cannot read in "
                           "place; run without TINYCODER_GLM_STREAM (F32 "
                           "upload) or use a type the GEMV supports";
                }
                return false;
            }
            return true;
        }

        bool allocCacheMat(Ctx &g, const StreamedMat &src, size_t slots, DMat &m,
                           const std::string &what, std::string *err) {
            void *raw = nullptr;
            const size_t bytes = slots * src.slotBytes;
            if (!cudaOk(cudaMalloc(&raw, bytes ? bytes : 1), what.c_str(), err))
                return false;
            g.owned.push_back(raw);
            g.cache_bytes += bytes;
            m.p = raw;
            m.type = src.type;
            m.cols = src.cols;
            m.rows = static_cast<int>(slots) * src.rowsPer;
            m.f32 = src.f32;
            return true;
        }

        bool uploadVec(Ctx &g, GGUFLoader &loader, const std::string &name, size_t n,
                       DVec &out, std::string *err) {
            const TensorInfo *ti = loader.getTensorInfo(name);
            if (!ti || ti->type != GGML_TYPE_F32) {
                if (err) *err = "missing/unsupported F32 tensor " + name;
                return false;
            }
            size_t elems = 1;
            for (auto d: ti->shape) elems *= d;
            if (elems != n) {
                if (err) {
                    *err = "shape mismatch " + name + ": " + std::to_string(elems) +
                           " vs " + std::to_string(n);
                }
                return false;
            }
            const float *p = reinterpret_cast<const float *>(loader.getTensor(name));
            void *raw = nullptr;
            const size_t bytes = n * sizeof(float);
            if (!cudaOk(cudaMalloc(&raw, bytes ? bytes : 1), name.c_str(), err))
                return false;
            g.owned.push_back(raw);
            if (!cudaOk(cudaMemcpy(raw, p, bytes, cudaMemcpyHostToDevice),
                        ("upload " + name).c_str(), err))
                return false;
            out.p = static_cast<float *>(raw);
            g.weight_bytes += bytes;
            return true;
        }

        // ------------------------------------------------------------------
        // Launch wrappers.  Each checks the launch error, so a bad shape or a
        // missing type cannot hide as a zero result.
        // ------------------------------------------------------------------
        bool launchGemv(const DMat &w, const float *x, float *y) {
            if (w.p == nullptr || w.rows == 0 || w.cols == 0) return false;
            if (w.f32) {
                const int blocks = (w.rows + 7) / 8;
                kGemvF32<<<blocks, 256>>>(static_cast<const float *>(w.p), w.rows,
                                          w.cols, x, y);
                GLM5_CUDA_TRY(cudaGetLastError(), "gemv F32");
                return true;
            }
            if (!tinycoder::gpu::int8Gemv(w.type, w.p, x, y, 1,
                                          static_cast<uint32_t>(w.rows),
                                          static_cast<uint32_t>(w.cols), nullptr)) {
                std::fprintf(stderr,
                             "[glm5-gpu] device GEMV refused type %u (%dx%d)\n",
                             w.type, w.rows, w.cols);
                return false;
            }
            return true;
        }

        bool launchHeadGemv(const DMat &w, const float *x, float *y, int nh,
                            int rowsPer) {
            const int blocks = (nh * rowsPer + 7) / 8;
            kHeadGemvF32<<<blocks, 256>>>(static_cast<const float *>(w.p), x, y, nh,
                                          rowsPer, w.cols);
            GLM5_CUDA_TRY(cudaGetLastError(), "head gemv F32");
            return true;
        }

        bool launchExpertGemv(const DMat &w, int rowsPer, int nUsed, const int *idx,
                              int xStride, const float *x, float *y) {
            if (w.f32) {
                const dim3 grid(static_cast<unsigned>(nUsed),
                                static_cast<unsigned>((rowsPer + 7) / 8));
                kExpertGemvF32<<<grid, 256>>>(static_cast<const float *>(w.p),
                                              rowsPer, w.cols, idx, xStride, x, y);
                GLM5_CUDA_TRY(cudaGetLastError(), "expert gemv F32");
                return true;
            }
            if (!tinycoder::gpu::int8GemvExpert(
                        w.type, w.p, x, y, static_cast<uint32_t>(rowsPer),
                        static_cast<uint32_t>(w.cols), idx,
                        static_cast<uint32_t>(nUsed), static_cast<uint32_t>(xStride),
                        nullptr)) {
                std::fprintf(stderr,
                             "[glm5-gpu] device expert GEMV refused type %u\n", w.type);
                return false;
            }
            return true;
        }

        bool launchRmsNorm(const float *x, const float *w, int n, float eps, float *y) {
            kRmsNorm<<<1, 256>>>(x, w, n, eps, y);
            GLM5_CUDA_TRY(cudaGetLastError(), "rmsnorm");
            return true;
        }

        bool launchLayerNorm(const float *x, const float *w, const float *b, int n,
                             float eps, float *y) {
            kLayerNorm<<<1, 256>>>(x, w, b, n, eps, y);
            GLM5_CUDA_TRY(cudaGetLastError(), "layernorm");
            return true;
        }

        bool launchSiluMul(const float *g, const float *u, int n, float *y) {
            kSiluMul<<<(n + 255) / 256, 256>>>(g, u, n, y);
            GLM5_CUDA_TRY(cudaGetLastError(), "silu");
            return true;
        }

        bool launchSwigluClamp(const float *g, const float *u, int n, float limit,
                               float *y) {
            kSwigluClamp<<<(n + 255) / 256, 256>>>(g, u, n, limit, y);
            GLM5_CUDA_TRY(cudaGetLastError(), "swiglu clamp");
            return true;
        }

        bool launchAddInto(float *out, const float *add, int n) {
            kAddInto<<<(n + 255) / 256, 256>>>(out, add, n);
            GLM5_CUDA_TRY(cudaGetLastError(), "add");
            return true;
        }

        bool launchHcPre(const Ctx &g, const float *mixes, const float *scale,
                         const float *base, const float *x, float *pre, float *post,
                         float *comb, float *cur) {
            kHcPre<<<1, 256>>>(mixes, scale, base, x, static_cast<int>(g.n_embd),
                               static_cast<int>(g.hc), g.hc_eps,
                               static_cast<int>(g.hc_iters), pre, post, comb, cur);
            GLM5_CUDA_TRY(cudaGetLastError(), "hc pre");
            return true;
        }

        bool launchHcPost(const Ctx &g, const float *cur, const float *residual,
                          const float *post, const float *comb, float *out) {
            const dim3 grid((g.n_embd + 255) / 256, g.hc);
            kHcPost<<<grid, 256>>>(cur, residual, post, comb,
                                   static_cast<int>(g.n_embd),
                                   static_cast<int>(g.hc), out);
            GLM5_CUDA_TRY(cudaGetLastError(), "hc post");
            return true;
        }

        bool launchKdaConv(const Ctx &g, GpuLayer &L) {
            const int di = static_cast<int>(g.d_inner);
            kKdaConv<<<(di + 255) / 256, 256>>>(g.dQ, g.dK, g.dV, L.conv_state[0],
                                                L.conv_state[1], L.conv_state[2],
                                                L.conv_q.p, L.conv_k.p, L.conv_v.p,
                                                di, g.dQc, g.dKc, g.dVc);
            GLM5_CUDA_TRY(cudaGetLastError(), "kda conv");
            return true;
        }

        // ------------------------------------------------------------------
        // Layer cores
        // ------------------------------------------------------------------
        bool kdaBlock(Ctx &g, GpuLayer &L, const float *x, float *out) {
            if (!launchGemv(L.wq, x, g.dQ) || !launchGemv(L.wk, x, g.dK) ||
                !launchGemv(L.wv, x, g.dV))
                return false;
            if (!launchGemv(L.f_a, x, g.dFa) || !launchGemv(L.f_b, g.dFa, g.dFb) ||
                !launchGemv(L.g_a, x, g.dFa) || !launchGemv(L.g_b, g.dFa, g.dG2) ||
                !launchGemv(L.beta, x, g.dBetaRaw))
                return false;
            if (!launchKdaConv(g, L)) return false;
            const int nh = static_cast<int>(g.n_head);
            const int hd = static_cast<int>(g.head_dim);
            const int di = static_cast<int>(g.d_inner);
            const int nHeadBlocks = (nh + 255) / 256;
            kKdaL2<<<nHeadBlocks, 256>>>(g.dQc, g.dKc, nh, hd, 1e-6f, g.dQn, g.dKn);
            GLM5_CUDA_TRY(cudaGetLastError(), "kda l2");
            kKdaGate<<<(di + 255) / 256, 256>>>(g.dFb, L.dt_bias.p, L.ssm_a.p,
                                                g.dBetaRaw, nh, hd, g.kda_lower, di,
                                                g.dG1, g.dBeta);
            GLM5_CUDA_TRY(cudaGetLastError(), "kda gate");
            {
                const size_t shBytes = static_cast<size_t>(hd) * 2 * sizeof(float);
                const float scale = 1.0f / sqrtf(static_cast<float>(hd));
                kKdaState<<<nh, 128, shBytes>>>(L.rec_state, g.dG1, g.dQn, g.dKn,
                                                g.dVc, g.dBeta, hd, scale, g.dOutv);
                GLM5_CUDA_TRY(cudaGetLastError(), "kda state");
            }
            kKdaOutNorm<<<nHeadBlocks, 256>>>(g.dOutv, L.o_norm.p, g.dG2, nh, hd,
                                              g.rms_eps, g.dGated);
            GLM5_CUDA_TRY(cudaGetLastError(), "kda out norm");
            return launchGemv(L.wo, g.dGated, out);
        }

        bool mlaBlock(Ctx &g, GpuLayer &L, const float *x, float *out) {
            const int nh = static_cast<int>(g.n_head);
            const int vl = static_cast<int>(g.kv_lora);
            const int vh = static_cast<int>(g.v_head);
            const int qk = static_cast<int>(g.qk_nope);
            const int idxHeads = static_cast<int>(g.idx_heads);
            const int idxDim = static_cast<int>(g.idx_dim);
            const int kpool = static_cast<int>(g.idx_kpool);
            const int pos = L.pos;
            const int T = pos + 1;

            if (!launchGemv(L.q_a, x, g.dQr) ||
                !launchRmsNorm(g.dQr, L.q_a_norm.p, static_cast<int>(g.q_lora),
                               g.rms_eps, g.dQrn) ||
                !launchGemv(L.q_b, g.dQrn, g.dQFull) ||
                !launchGemv(L.idx_q_b, g.dQrn, g.dIq) ||
                !launchGemv(L.idx_k, x, g.dIkRaw) ||
                !launchLayerNorm(g.dIkRaw, L.idx_k_norm.p, L.idx_k_norm_b.p, idxDim,
                                 g.norm_eps, g.dIk) ||
                !launchGemv(L.idx_gate, x, g.dIg) ||
                !launchGemv(L.kv_a, x, g.dKvl) ||
                !launchRmsNorm(g.dKvl, L.kv_a_norm.p, vl, g.rms_eps, g.dKvn) ||
                !launchGemv(L.idx_proj, x, g.dIdxW))
                return false;

            // Append this token's latent KV and indexer rows, then complete a
            // pool when this token is its last member.
            if (!cudaOk(cudaMemcpy(L.kv_cache + static_cast<size_t>(pos) * vl, g.dKvn,
                                   static_cast<size_t>(vl) * sizeof(float),
                                   cudaMemcpyDeviceToDevice),
                        "mla kv append", nullptr) ||
                !cudaOk(cudaMemcpy(L.idx_keys + static_cast<size_t>(pos) * idxDim,
                                   g.dIk, static_cast<size_t>(idxDim) * sizeof(float),
                                   cudaMemcpyDeviceToDevice),
                        "mla idx key append", nullptr) ||
                !cudaOk(cudaMemcpy(L.idx_gates + static_cast<size_t>(pos) * idxDim,
                                   g.dIg, static_cast<size_t>(idxDim) * sizeof(float),
                                   cudaMemcpyDeviceToDevice),
                        "mla idx gate append", nullptr))
                return false;
            if ((pos + 1) % kpool == 0) {
                const int nv = (pos + 1) / kpool;
                kPoolKey<<<1, 256>>>(L.idx_gates, L.idx_keys, L.idx_ape.p, pos,
                                     kpool, idxDim,
                                     L.pool_k + static_cast<size_t>(nv - 1) * idxDim);
                GLM5_CUDA_TRY(cudaGetLastError(), "pool key");
            }

            const int nv = (pos + 1) / kpool;
            const uint32_t nPoolPad = std::max<uint32_t>(
                    64u, (static_cast<uint32_t>(nv) + 1u + 63u) / 64u * 64u);
            const int nTopPool = static_cast<int>(
                    std::min<uint32_t>(nPoolPad, g.idx_top_k / g.idx_kpool));
            kKpoolSelect<<<1, 256>>>(g.dIq, L.pool_k, g.dIdxW, nv, nTopPool, idxHeads,
                                     idxDim, kpool, pos, T, g.dIdxScores, g.dIdxUsed,
                                     g.dVisible);
            GLM5_CUDA_TRY(cudaGetLastError(), "kpool select");

            if (!launchHeadGemv(L.k_b, g.dQFull, g.dQa, nh, vl)) return false;
            const float scale = 1.0f / sqrtf(static_cast<float>(qk));
            {
                const size_t shBytes = static_cast<size_t>(T) * sizeof(float);
                kMlaScores<<<nh, 256, shBytes>>>(g.dQa, L.kv_cache, T, g.dVisible, vl,
                                                 scale, g.dAttn);
                GLM5_CUDA_TRY(cudaGetLastError(), "mla scores");
            }
            if (!launchHeadGemv(L.v_b, g.dAttn, g.dVv, nh, vh)) return false;
            return launchGemv(L.wo, g.dVv, out);
        }

        bool denseFfn(Ctx &g, GpuLayer &L, const float *x, float *out) {
            const int ff = static_cast<int>(g.n_ff);
            if (!launchGemv(L.ffn_gate, x, g.dGateA) ||
                !launchGemv(L.ffn_up, x, g.dUpA))
                return false;
            if (!launchSiluMul(g.dGateA, g.dUpA, ff, g.dActA)) return false;
            return launchGemv(L.ffn_down, g.dActA, out);
        }

        // Host-resident routed experts: copy the experts the router picked into
        // the per-layer device cache, then run the SAME expert GEMV the
        // resident path uses, with the cache slot id as the expert index.
        //
        // Copies: one pinned host staging buffer shared by every layer, three
        // contiguous cudaMemcpyAsync per missed expert (gate, up, down).  The
        // copies are awaited once per batch before the GEMV; the pinned buffer
        // is then safe to restage for the next layer.  Everything is on the
        // legacy default stream, so a slot overwritten for the next token is
        // ordered after the previous token's GEMV that read it.
        bool streamExperts(Ctx &g, GpuLayer &L, const float *x, int ff, int nUsed,
                           int n, float *gateY, float *upY, float *actY,
                           float *ey) {
            // The router decision lives on the device; this host copy is the
            // one synchronisation the streamed path needs per MoE layer.
            if (!cudaOk(cudaMemcpy(g.pinnedRouter, g.dRouterIdx,
                                   static_cast<size_t>(nUsed) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost),
                        "router idx D2H", nullptr))
                return false;
            const size_t gateB = L.sgate.slotBytes;
            const size_t upB = L.sup.slotBytes;
            const size_t downB = L.sdown.slotBytes;
            // A cache at least as large as the selection persists across
            // tokens.  A smaller cache (including 0 = no reuse) is processed
            // in batches of exactly that capacity, which is the same set of
            // copies a round-robin over fewer slots would produce.
            const bool persist = g.cacheSlots >= nUsed && g.cacheSlots > 0;
            const int chunk = persist ? nUsed
                                      : (g.cacheSlots > 0 ? g.cacheSlots : nUsed);
            for (int base = 0; base < nUsed; base += chunk) {
                const int m = std::min(chunk, nUsed - base);
                std::fill(g.slotUsed.begin(), g.slotUsed.end(),
                          static_cast<uint8_t>(0));
                for (int j = 0; j < m; ++j) g.pinnedIdx[j] = -1;
                bool copied = false;
                bool firstCopy = true;
                // Hits first, so a slot holding an expert this token needs is
                // never chosen for eviction.
                if (persist) {
                    for (int j = 0; j < m; ++j) {
                        const int e = g.pinnedRouter[base + j];
                        const int s = L.expSlot[static_cast<size_t>(e)];
                        if (s >= 0) {
                            g.pinnedIdx[j] = s;
                            g.slotUsed[static_cast<size_t>(s)] = 1;
                        }
                    }
                }
                for (int j = 0; j < m; ++j) {
                    if (g.pinnedIdx[j] >= 0) continue;
                    int s = -1;
                    if (persist) {
                        for (int t = 0; t < g.stageSlots; ++t) {
                            const int cand = (L.nextSlot + t) % g.stageSlots;
                            if (!g.slotUsed[static_cast<size_t>(cand)]) {
                                s = cand;
                                break;
                            }
                        }
                        if (s < 0) return false;
                        L.nextSlot = (s + 1) % g.stageSlots;
                        const int old = L.slotExp[static_cast<size_t>(s)];
                        if (old >= 0) L.expSlot[static_cast<size_t>(old)] = -1;
                    } else {
                        s = j;
                        const int old = L.slotExp[static_cast<size_t>(s)];
                        if (old >= 0) L.expSlot[static_cast<size_t>(old)] = -1;
                    }
                    const int e = g.pinnedRouter[base + j];
                    L.expSlot[static_cast<size_t>(e)] = s;
                    L.slotExp[static_cast<size_t>(s)] = e;
                    g.pinnedIdx[j] = s;
                    g.slotUsed[static_cast<size_t>(s)] = 1;
                    const size_t src = static_cast<size_t>(e);
                    const size_t dst = static_cast<size_t>(s);
                    const auto stage0 = std::chrono::steady_clock::now();
                    std::memcpy(g.pinnedStage + g.pinnedGateOffset + dst * gateB,
                                L.sgate.host + src * gateB, gateB);
                    std::memcpy(g.pinnedStage + g.pinnedUpOffset + dst * upB,
                                L.sup.host + src * upB, upB);
                    std::memcpy(g.pinnedStage + g.pinnedDownOffset + dst * downB,
                                L.sdown.host + src * downB, downB);
                    g.stage_ms += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - stage0)
                                          .count();
                    if (firstCopy) {
                        firstCopy = false;
                        if (!cudaOk(cudaEventRecord(g.copyStart, nullptr),
                                    "expert copy event", nullptr))
                            return false;
                    }
                    if (!cudaOk(cudaMemcpyAsync(
                                        static_cast<uint8_t *>(L.cache_gate.p) +
                                                dst * gateB,
                                        g.pinnedStage + g.pinnedGateOffset +
                                                dst * gateB,
                                        gateB, cudaMemcpyHostToDevice, nullptr),
                                "gate expert copy", nullptr) ||
                        !cudaOk(cudaMemcpyAsync(
                                        static_cast<uint8_t *>(L.cache_up.p) +
                                                dst * upB,
                                        g.pinnedStage + g.pinnedUpOffset +
                                                dst * upB,
                                        upB, cudaMemcpyHostToDevice, nullptr),
                                "up expert copy", nullptr) ||
                        !cudaOk(cudaMemcpyAsync(
                                        static_cast<uint8_t *>(L.cache_down.p) +
                                                dst * downB,
                                        g.pinnedStage + g.pinnedDownOffset +
                                                dst * downB,
                                        downB, cudaMemcpyHostToDevice, nullptr),
                                "down expert copy", nullptr))
                        return false;
                    copied = true;
                    ++g.stream_copies;
                    g.stream_bytes += gateB + upB + downB;
                }
                // The DMA must finish before the pinned staging is restaged
                // (next layer or next batch) and before the GEMV reads slots.
                if (copied) {
                    if (!cudaOk(cudaEventRecord(g.copyEnd, nullptr),
                                "expert copy event", nullptr))
                        return false;
                    if (!cudaOk(cudaStreamSynchronize(nullptr),
                                "expert copy sync", nullptr))
                        return false;
                    float ms = 0.0f;
                    if (!cudaOk(cudaEventElapsedTime(&ms, g.copyStart, g.copyEnd),
                                "expert copy timing", nullptr))
                        return false;
                    g.dma_ms += static_cast<double>(ms);
                }
                if (!cudaOk(cudaMemcpyAsync(g.dSlotIdx, g.pinnedIdx,
                                            static_cast<size_t>(m) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, nullptr),
                            "expert slot ids", nullptr))
                    return false;
                float *gy = gateY + static_cast<size_t>(base) * ff;
                float *uy = upY + static_cast<size_t>(base) * ff;
                float *ay = actY + static_cast<size_t>(base) * ff;
                float *eyy = ey + static_cast<size_t>(base) * n;
                if (!launchExpertGemv(L.cache_gate, ff, m, g.dSlotIdx, 0, x, gy) ||
                    !launchExpertGemv(L.cache_up, ff, m, g.dSlotIdx, 0, x, uy) ||
                    !launchSwigluClamp(gy, uy, m * ff, L.limit_exp, ay) ||
                    !launchExpertGemv(L.cache_down, n, m, g.dSlotIdx, ff, ay,
                                      eyy))
                    return false;
            }
            return true;
        }

        bool moeFfn(Ctx &g, GpuLayer &L, const float *x, float *out) {
            const int nExp = static_cast<int>(g.n_exp);
            const int nUsed = static_cast<int>(g.n_exp_used);
            const int ff = static_cast<int>(g.ff_exp);
            const int n = static_cast<int>(g.n_embd);

            if (!launchGemv(L.gate_inp, x, g.dRouterLogits)) return false;
            kMoeRouter<<<1, 1>>>(g.dRouterLogits, L.exp_bias.p, nExp, nUsed,
                                 g.exp_scale, g.dRouterIdx, g.dRouterW,
                                 g.dRouterUsed);
            GLM5_CUDA_TRY(cudaGetLastError(), "moe router");

            if (L.sgate.host) {
                // Host-resident experts: stage the selected top-k, then run
                // the same expert GEMV against the cache slots.
                if (!streamExperts(g, L, x, ff, static_cast<int>(g.n_exp_used),
                                   n, g.dGateA, g.dUpA, g.dActA, g.dEY))
                    return false;
            } else {
                if (!launchExpertGemv(L.exps_gate, ff, nUsed, g.dRouterIdx, 0, x,
                                      g.dGateA) ||
                    !launchExpertGemv(L.exps_up, ff, nUsed, g.dRouterIdx, 0, x,
                                      g.dUpA))
                    return false;
                if (!launchSwigluClamp(g.dGateA, g.dUpA, nUsed * ff,
                                       L.limit_exp, g.dActA))
                    return false;
                // Down projection: each selected expert reads its own
                // activation row.
                if (!launchExpertGemv(L.exps_down, n, nUsed, g.dRouterIdx, ff,
                                      g.dActA, g.dEY))
                    return false;
            }

            // Shared expert (every token), then the combine.
            if (!launchGemv(L.shexp_gate, x, g.dSG) ||
                !launchGemv(L.shexp_up, x, g.dSU))
                return false;
            if (!launchSwigluClamp(g.dSG, g.dSU, ff, L.limit_shexp, g.dSAct))
                return false;
            if (!launchGemv(L.shexp_down, g.dSAct, g.dSY)) return false;

            kMoeSum<<<(n + 255) / 256, 256>>>(g.dEY, g.dRouterW, nUsed, n, out);
            GLM5_CUDA_TRY(cudaGetLastError(), "moe sum");
            return launchAddInto(out, g.dSY, n);
        }

        bool blockForward(Ctx &g, GpuLayer &L, bool attn, const float *x,
                          float *out) {
            if (attn) return L.kda ? kdaBlock(g, L, x, out) : mlaBlock(g, L, x, out);
            return L.dense ? denseFfn(g, L, x, out) : moeFfn(g, L, x, out);
        }

        // One token through the whole decoder, in the CPU's order.
        bool forwardToken(Ctx &g, int32_t tok, float *dLogits) {
            if (g.abort && g.abort()) return false;
            const uint8_t *rowp =
                    g.emb_host + static_cast<size_t>(tok) * g.emb_row_bytes;
            if (g.emb_type == GGML_TYPE_F32) {
                if (!cudaOk(cudaMemcpy(g.dX, rowp,
                                       static_cast<size_t>(g.n_embd) * sizeof(float),
                                       cudaMemcpyHostToDevice),
                            "embedding row", nullptr))
                    return false;
            } else {
                const uint32_t bs = ggmlBlockSize(g.emb_type);
                const uint32_t ts = ggmlTypeSize(g.emb_type);
                std::vector<float> block(bs);
                for (int c = 0; c < static_cast<int>(g.n_embd);
                     c += static_cast<int>(bs)) {
                    GGMLDequantize::dequantizeBlock(
                            g.emb_type,
                            rowp + static_cast<size_t>(c / static_cast<int>(bs)) * ts,
                            block.data(), bs);
                    std::memcpy(g.emb_row_host.data() + c, block.data(),
                                sizeof(float) * bs);
                }
                if (!cudaOk(cudaMemcpy(g.dX, g.emb_row_host.data(),
                                       static_cast<size_t>(g.n_embd) * sizeof(float),
                                       cudaMemcpyHostToDevice),
                            "embedding row", nullptr))
                    return false;
            }

            const size_t hn = static_cast<size_t>(g.hc) * g.n_embd;
            for (uint32_t h = 0; h < g.hc; ++h) {
                if (!cudaOk(cudaMemcpy(g.dInpL + static_cast<size_t>(h) * g.n_embd,
                                       g.dX,
                                       static_cast<size_t>(g.n_embd) * sizeof(float),
                                       cudaMemcpyDeviceToDevice),
                            "embedding broadcast", nullptr))
                    return false;
            }

            for (uint32_t il = 0; il < g.n_layer; ++il) {
                if (g.abort && g.abort()) return false;
                GpuLayer &L = g.layers[il];
                for (int block = 0; block < 2; ++block) {
                    if (g.abort && g.abort()) return false;
                    const bool attn = block == 0;
                    const DMat &fn = attn ? L.hc_attn_fn : L.hc_ffn_fn;
                    const float *scale = (attn ? L.hc_attn_scale : L.hc_ffn_scale).p;
                    const float *base = (attn ? L.hc_attn_base : L.hc_ffn_base).p;
                    const float *normW = (attn ? L.attn_norm : L.ffn_norm).p;
                    if (!cudaOk(cudaMemcpy(g.dResidual, g.dInpL, hn * sizeof(float),
                                           cudaMemcpyDeviceToDevice),
                                "residual copy", nullptr))
                        return false;
                    // hc pre: flatten-RMS over hc*n, the 24-wide projection,
                    // then the Sinkhorn and cur.
                    if (!launchRmsNorm(g.dInpL, nullptr, static_cast<int>(hn),
                                       g.rms_eps, g.dFv))
                        return false;
                    if (!launchGemv(fn, g.dFv, g.dMixes)) return false;
                    if (!launchHcPre(g, g.dMixes, scale, base, g.dInpL, g.dPre,
                                     g.dPost, g.dComb, g.dCur))
                        return false;
                    if (!launchRmsNorm(g.dCur, normW, static_cast<int>(g.n_embd),
                                       g.rms_eps, g.dNormed))
                        return false;
                    if (!blockForward(g, L, attn, g.dNormed, g.dBlkOut)) return false;
                    if (!launchHcPost(g, g.dBlkOut, g.dResidual, g.dPost, g.dComb,
                                      g.dInpL))
                        return false;
                }
            }

            const int n = static_cast<int>(g.n_embd);
            kHcMean<<<(n + 255) / 256, 256>>>(g.dInpL, n, static_cast<int>(g.hc),
                                              g.dMean);
            GLM5_CUDA_TRY(cudaGetLastError(), "hc mean");
            if (!launchRmsNorm(g.dMean, g.out_norm.p, n, g.rms_eps, g.dHn))
                return false;
            return launchGemv(g.out, g.dHn, dLogits);
        }

    }// namespace

    struct Engine::Impl {
        Ctx c;
    };

    // ======================================================================
    // Public API
    // ======================================================================
    bool available() {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
        return count > 0;
    }

    Engine::Engine() = default;
    Engine::~Engine() = default;

    bool Engine::load(GGUFLoader &loader, const ModelConfig &c, std::string *error) {
        if (!available()) {
            if (error) *error = "no CUDA device";
            return false;
        }
        impl_ = std::make_unique<Impl>();
        Ctx &g = impl_->c;
        g.loader = &loader;

        g.n_embd = c.hiddenSize;
        g.n_layer = c.numLayers - c.nextnPredictLayers;
        g.n_head = c.numAttentionHeads;
        g.head_dim = c.kdaHeadDim;
        g.d_inner = g.n_head * g.head_dim;
        g.hc = c.hcCount;
        g.hc_mix = (2 + g.hc) * g.hc;
        g.q_lora = c.qLoraRank;
        g.kv_lora = c.kvLoraRank;
        g.qk_nope = c.attentionKeyLengthMla;
        g.v_head = c.attentionValueLengthMla;
        g.n_ff = c.intermediateSize;
        g.n_exp = c.expertCount;
        g.n_exp_used = c.expertUsedCount;
        g.ff_exp = c.expertFeedForwardLength;
        g.vocab = c.vocabSize;
        g.dense_lead = c.leadingDenseBlocks;
        g.rms_eps = 1e-5f;
        g.norm_eps = c.layerNormEpsilon;
        g.idx_heads = c.indexerHeadCount;
        g.idx_dim = c.indexerKeyLength;
        g.idx_kpool = c.indexerKpool;
        g.idx_top_k = c.indexerTopK;
        g.hc_eps = c.hcEpsilon;
        g.hc_iters = c.hcSinkhornIters;
        g.kda_lower = c.kdaGateLowerBound;
        g.exp_scale = c.expertWeightsScale;
        g.clamp_exp = c.swigluClampExp;
        g.clamp_shexp = c.swigluClampShexp;
        // The model layer raises maxSeqLen to 2048 after Glm5Engine::load (it
        // cannot know the GPU backend allocated state), so reserve that much
        // here or a long generation would run past the device caches.
        g.max_pos = std::max<uint32_t>(c.maxSeqLen, 2048u);
        if (g.idx_kpool == 0 || g.idx_kpool > 32 || g.hc == 0 || g.hc > 16) {
            if (error) *error = "glm5: unsupported indexer kpool / hc geometry";
            return false;
        }
        if (g.n_exp != 0 &&
            (g.n_exp_used == 0 || g.n_exp_used > g.n_exp)) {
            if (error) {
                *error = "glm5: MoE selects " + std::to_string(g.n_exp_used) +
                         " of " + std::to_string(g.n_exp) + " experts";
            }
            return false;
        }
        g.max_pools = g.max_pos / g.idx_kpool + 2;
        g.int8 = tinycoder::gpu::int8GemmAvailable();

        // Routed-expert streaming: opt-in, host-resident expert matrices with
        // a device cache of the selected top-k.  TINYCODER_GLM_STREAM=1 turns
        // it on; TINYCODER_GLM_EXPERT_CACHE=<N> sets the per-layer cache
        // capacity in experts (0 = no reuse, default = the top-k itself).
        {
            const char *streamEnv = std::getenv("TINYCODER_GLM_STREAM");
            g.stream = streamEnv && streamEnv[0] != '\0' && streamEnv[0] != '0';
            if (g.stream) {
                const char *cacheEnv = std::getenv("TINYCODER_GLM_EXPERT_CACHE");
                long slots = cacheEnv && cacheEnv[0] != '\0'
                                     ? std::strtol(cacheEnv, nullptr, 10)
                                     : static_cast<long>(g.n_exp_used);
                if (slots < 0) slots = 0;
                if (slots > 4096) slots = 4096;
                g.cacheSlots = static_cast<int>(slots);
                g.stageSlots = std::max<int>(
                        g.cacheSlots, static_cast<int>(g.n_exp_used ? g.n_exp_used : 1));
                if (g.stageSlots < 1) g.stageSlots = 1;
                std::fprintf(stderr,
                             "[glm5-gpu] expert streaming on: %d cache slot(s) per "
                             "layer, top-%u selected\n",
                             g.cacheSlots, g.n_exp_used);
            }
        }

        // Embedding: keep the host row source; the table is dequantised one row
        // at a time into a host staging buffer, so it never needs VRAM.
        {
            bool ok = false;
            HostTensor t = hostTensor(loader, "token_embd.weight", 0,
                                      static_cast<int>(g.n_embd), &ok, error);
            if (!ok) return false;
            g.emb_host = t.p;
            g.emb_type = t.type;
            g.emb_rows = t.rows;
            g.emb_cols = t.cols;
            g.emb_row_bytes = t.row_bytes;
            if (static_cast<uint32_t>(g.emb_rows) < g.vocab) {
                if (error) *error = "glm5: token_embd has fewer rows than the vocab";
                return false;
            }
            g.emb_row_host.assign(g.n_embd, 0.0f);
        }

        if (!uploadVec(g, loader, "output_norm.weight", g.n_embd, g.out_norm, error))
            return false;
        if (!uploadMat(g, loader, "output.weight", 0, static_cast<int>(g.n_embd),
                       false, false, g.out, error))
            return false;

        g.layers.resize(g.n_layer);
        for (uint32_t il = 0; il < g.n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            GpuLayer &L = g.layers[il];
            L.kda = c.glmKvHeads[il] == 0;
            L.dense = il < g.dense_lead;
            if (!uploadVec(g, loader, p + "attn_norm.weight", g.n_embd, L.attn_norm,
                           error) ||
                !uploadVec(g, loader, p + "ffn_norm.weight", g.n_embd, L.ffn_norm,
                           error) ||
                !uploadMat(g, loader, p + "hc_attn_fn.weight",
                           static_cast<int>(g.hc_mix),
                           static_cast<int>(g.hc * g.n_embd), false, false,
                           L.hc_attn_fn, error) ||
                !uploadVec(g, loader, p + "hc_attn_base.weight", g.hc_mix,
                           L.hc_attn_base, error) ||
                !uploadVec(g, loader, p + "hc_attn_scale.weight", 3, L.hc_attn_scale,
                           error) ||
                !uploadMat(g, loader, p + "hc_ffn_fn.weight",
                           static_cast<int>(g.hc_mix),
                           static_cast<int>(g.hc * g.n_embd), false, false,
                           L.hc_ffn_fn, error) ||
                !uploadVec(g, loader, p + "hc_ffn_base.weight", g.hc_mix,
                           L.hc_ffn_base, error) ||
                !uploadVec(g, loader, p + "hc_ffn_scale.weight", 3, L.hc_ffn_scale,
                           error))
                return false;

            if (L.kda) {
                const int di = static_cast<int>(g.d_inner);
                const int hd = static_cast<int>(g.head_dim);
                if (!uploadMat(g, loader, p + "attn_q.weight", di,
                               static_cast<int>(g.n_embd), false, false, L.wq,
                               error) ||
                    !uploadMat(g, loader, p + "attn_k.weight", di,
                               static_cast<int>(g.n_embd), false, false, L.wk,
                               error) ||
                    !uploadMat(g, loader, p + "attn_v.weight", di,
                               static_cast<int>(g.n_embd), false, false, L.wv,
                               error) ||
                    !uploadMat(g, loader, p + "attn_output.weight",
                               static_cast<int>(g.n_embd), di, false, false, L.wo,
                               error) ||
                    !uploadVec(g, loader, p + "ssm_conv1d_q.weight",
                               static_cast<size_t>(4) * di, L.conv_q, error) ||
                    !uploadVec(g, loader, p + "ssm_conv1d_k.weight",
                               static_cast<size_t>(4) * di, L.conv_k, error) ||
                    !uploadVec(g, loader, p + "ssm_conv1d_v.weight",
                               static_cast<size_t>(4) * di, L.conv_v, error) ||
                    !uploadMat(g, loader, p + "ssm_f_a.weight", hd,
                               static_cast<int>(g.n_embd), false, false, L.f_a,
                               error) ||
                    !uploadMat(g, loader, p + "ssm_f_b.weight", di, hd, false, false,
                               L.f_b, error) ||
                    !uploadMat(g, loader, p + "ssm_g_a.weight", hd,
                               static_cast<int>(g.n_embd), false, false, L.g_a,
                               error) ||
                    !uploadMat(g, loader, p + "ssm_g_b.weight", di, hd, false, false,
                               L.g_b, error) ||
                    !uploadMat(g, loader, p + "ssm_beta.weight",
                               static_cast<int>(g.n_head),
                               static_cast<int>(g.n_embd), false, false, L.beta,
                               error) ||
                    !uploadVec(g, loader, p + "ssm_a", g.n_head, L.ssm_a, error) ||
                    !uploadVec(g, loader, p + "ssm_dt.bias", g.d_inner, L.dt_bias,
                               error) ||
                    !uploadVec(g, loader, p + "ssm_norm.weight", g.head_dim, L.o_norm,
                               error))
                    return false;
                for (int i = 0; i < 3; ++i) {
                    if (!g.allocF(static_cast<size_t>(3) * g.d_inner, L.conv_state[i],
                                  "conv state", error))
                        return false;
                    if (!cudaOk(cudaMemset(L.conv_state[i], 0,
                                           static_cast<size_t>(3) * g.d_inner *
                                                   sizeof(float)),
                                "conv state clear", error))
                        return false;
                }
                if (!g.allocF(static_cast<size_t>(g.n_head) * g.head_dim * g.head_dim,
                              L.rec_state, "rec state", error))
                    return false;
                if (!cudaOk(cudaMemset(L.rec_state, 0,
                                       static_cast<size_t>(g.n_head) * g.head_dim *
                                               g.head_dim * sizeof(float)),
                            "rec state clear", error))
                    return false;
            } else {
                const int nh = static_cast<int>(g.n_head);
                const int qk = static_cast<int>(g.qk_nope);
                const int vl = static_cast<int>(g.kv_lora);
                const int vh = static_cast<int>(g.v_head);
                const int ih = static_cast<int>(g.idx_heads);
                const int id = static_cast<int>(g.idx_dim);
                if (!uploadMat(g, loader, p + "attn_q_a.weight",
                               static_cast<int>(g.q_lora),
                               static_cast<int>(g.n_embd), false, false, L.q_a,
                               error) ||
                    !uploadVec(g, loader, p + "attn_q_a_norm.weight", g.q_lora,
                               L.q_a_norm, error) ||
                    !uploadMat(g, loader, p + "attn_q_b.weight", nh * qk,
                               static_cast<int>(g.q_lora), false, false, L.q_b,
                               error) ||
                    !uploadMat(g, loader, p + "attn_kv_a_mqa.weight", vl,
                               static_cast<int>(g.n_embd), false, false, L.kv_a,
                               error) ||
                    !uploadVec(g, loader, p + "attn_kv_a_norm.weight", g.kv_lora,
                               L.kv_a_norm, error) ||
                    // The absorbed per-head k_b/v_b dots are F32 kernels here
                    // (two small tensors; 33 MB each at the real geometry).
                    !uploadMat(g, loader, p + "attn_k_b.weight", nh * vl, qk, true,
                               false, L.k_b, error) ||
                    !uploadMat(g, loader, p + "attn_v_b.weight", nh * vh, vl, true,
                               false, L.v_b, error) ||
                    !uploadMat(g, loader, p + "attn_output.weight",
                               static_cast<int>(g.n_embd), nh * vh, false, false,
                               L.wo, error) ||
                    !uploadMat(g, loader, p + "indexer.attn_q_b.weight", ih * id,
                               static_cast<int>(g.q_lora), false, false, L.idx_q_b,
                               error) ||
                    !uploadMat(g, loader, p + "indexer.attn_k.weight", id,
                               static_cast<int>(g.n_embd), false, false, L.idx_k,
                               error) ||
                    !uploadMat(g, loader, p + "indexer_compressor_gate.weight", id,
                               static_cast<int>(g.n_embd), false, false, L.idx_gate,
                               error) ||
                    !uploadMat(g, loader, p + "indexer.proj.weight", ih,
                               static_cast<int>(g.n_embd), false, false, L.idx_proj,
                               error) ||
                    !uploadVec(g, loader, p + "indexer.k_norm.weight", g.idx_dim,
                               L.idx_k_norm, error) ||
                    !uploadVec(g, loader, p + "indexer.k_norm.bias", g.idx_dim,
                               L.idx_k_norm_b, error) ||
                    !uploadVec(g, loader, p + "indexer_compressor_ape.weight",
                               static_cast<size_t>(g.idx_dim) * g.idx_kpool,
                               L.idx_ape, error))
                    return false;
                if (!g.allocF(static_cast<size_t>(g.max_pos) * vl, L.kv_cache,
                              "mla kv cache", error) ||
                    !g.allocF(static_cast<size_t>(g.max_pos) * g.idx_dim, L.idx_keys,
                              "indexer keys", error) ||
                    !g.allocF(static_cast<size_t>(g.max_pos) * g.idx_dim, L.idx_gates,
                              "indexer gates", error) ||
                    !g.allocF(static_cast<size_t>(g.max_pools) * g.idx_dim, L.pool_k,
                              "indexer pools", error))
                    return false;
            }

            if (L.dense) {
                if (!uploadMat(g, loader, p + "ffn_gate.weight",
                               static_cast<int>(g.n_ff),
                               static_cast<int>(g.n_embd), false, false, L.ffn_gate,
                               error) ||
                    !uploadMat(g, loader, p + "ffn_up.weight",
                               static_cast<int>(g.n_ff),
                               static_cast<int>(g.n_embd), false, false, L.ffn_up,
                               error) ||
                    !uploadMat(g, loader, p + "ffn_down.weight",
                               static_cast<int>(g.n_embd),
                               static_cast<int>(g.n_ff), false, false, L.ffn_down,
                               error))
                    return false;
            } else {
                const int ff = static_cast<int>(g.ff_exp);
                const int n = static_cast<int>(g.n_embd);
                if (!uploadMat(g, loader, p + "ffn_gate_inp.weight",
                               static_cast<int>(g.n_exp), n, false, false, L.gate_inp,
                               error) ||
                    !uploadVec(g, loader, p + "exp_probs_b.bias", g.n_exp,
                               L.exp_bias, error))
                    return false;
                if (g.stream) {
                    // Routed experts stay in the mmap; only the top-k the
                    // router selects is copied into the device cache.
                    if (!resolveStreamedMat(g, loader, p + "ffn_gate_exps.weight",
                                            ff * static_cast<int>(g.n_exp), n, ff,
                                            L.sgate, error) ||
                        !resolveStreamedMat(g, loader, p + "ffn_up_exps.weight",
                                            ff * static_cast<int>(g.n_exp), n, ff,
                                            L.sup, error) ||
                        !resolveStreamedMat(g, loader, p + "ffn_down_exps.weight",
                                            n * static_cast<int>(g.n_exp), ff, n,
                                            L.sdown, error))
                        return false;
                    if (!allocCacheMat(g, L.sgate, g.stageSlots, L.cache_gate,
                                       "expert cache gate", error) ||
                        !allocCacheMat(g, L.sup, g.stageSlots, L.cache_up,
                                       "expert cache up", error) ||
                        !allocCacheMat(g, L.sdown, g.stageSlots, L.cache_down,
                                       "expert cache down", error))
                        return false;
                    L.expSlot.assign(g.n_exp, -1);
                    L.slotExp.assign(static_cast<size_t>(g.stageSlots), -1);
                    L.nextSlot = 0;
                    g.stageGateBytes =
                            std::max(g.stageGateBytes,
                                     static_cast<size_t>(g.stageSlots) *
                                             L.sgate.slotBytes);
                    g.stageUpBytes =
                            std::max(g.stageUpBytes,
                                     static_cast<size_t>(g.stageSlots) *
                                             L.sup.slotBytes);
                    g.stageDownBytes =
                            std::max(g.stageDownBytes,
                                     static_cast<size_t>(g.stageSlots) *
                                             L.sdown.slotBytes);
                    g.streamActive = true;
                } else {
                    if (!uploadMat(g, loader, p + "ffn_gate_exps.weight",
                                   ff * static_cast<int>(g.n_exp), n, false, true,
                                   L.exps_gate, error) ||
                        !uploadMat(g, loader, p + "ffn_up_exps.weight",
                                   ff * static_cast<int>(g.n_exp), n, false, true,
                                   L.exps_up, error) ||
                        !uploadMat(g, loader, p + "ffn_down_exps.weight",
                                   n * static_cast<int>(g.n_exp), ff, false, true,
                                   L.exps_down, error))
                        return false;
                }
                if (!uploadMat(g, loader, p + "ffn_gate_shexp.weight", ff, n, false,
                               false, L.shexp_gate, error) ||
                    !uploadMat(g, loader, p + "ffn_up_shexp.weight", ff, n, false,
                               false, L.shexp_up, error) ||
                    !uploadMat(g, loader, p + "ffn_down_shexp.weight", n, ff, false,
                               false, L.shexp_down, error))
                    return false;
            }
            L.limit_exp = il < g.clamp_exp.size() ? g.clamp_exp[il] : 10.0f;
            L.limit_shexp = il < g.clamp_shexp.size() ? g.clamp_shexp[il] : 10.0f;
        }

        // One pinned staging buffer serves every streamed layer: the copy is
        // awaited before it is restaged, so it never needs a second one.
        if (g.streamActive) {
            g.pinnedGateOffset = 0;
            g.pinnedUpOffset = g.stageGateBytes;
            g.pinnedDownOffset = g.stageGateBytes + g.stageUpBytes;
            const size_t stageBytes = g.pinnedDownOffset + g.stageDownBytes;
            void *hostPtr = nullptr;
            if (!g.allocHost(stageBytes, hostPtr, "expert staging", error))
                return false;
            g.pinnedStage = static_cast<uint8_t *>(hostPtr);
            const size_t idxBytes =
                    static_cast<size_t>(g.n_exp_used) * sizeof(int32_t);
            if (!g.allocHost(idxBytes, hostPtr, "expert slot ids host", error))
                return false;
            g.pinnedIdx = static_cast<int32_t *>(hostPtr);
            if (!g.allocHost(idxBytes, hostPtr, "router ids host", error))
                return false;
            g.pinnedRouter = static_cast<int32_t *>(hostPtr);
            if (!g.allocI32(g.n_exp_used, g.dSlotIdx, "expert slot ids", error))
                return false;
            if (!cudaOk(cudaEventCreateWithFlags(&g.copyStart, cudaEventDefault),
                        "expert copy event", error) ||
                !cudaOk(cudaEventCreateWithFlags(&g.copyEnd, cudaEventDefault),
                        "expert copy event", error))
                return false;
            g.slotUsed.assign(static_cast<size_t>(g.stageSlots), 0);
            std::fprintf(stderr,
                         "[glm5-gpu] expert streaming: %.1f MB pinned staging, "
                         "%.1f MB device cache\n",
                         static_cast<double>(stageBytes) / (1024.0 * 1024.0),
                         static_cast<double>(g.cache_bytes) / (1024.0 * 1024.0));
        }

        // Token-level scratch.
        const size_t n = g.n_embd, hn = static_cast<size_t>(g.hc) * g.n_embd;
        const size_t di = g.d_inner, hd = g.head_dim;
        if (!g.allocF(n, g.dX, "x", error) ||
            !g.allocF(hn, g.dInpL, "inpL", error) ||
            !g.allocF(hn, g.dResidual, "residual", error) ||
            !g.allocF(hn, g.dFv, "fv", error) ||
            !g.allocF(g.hc_mix, g.dMixes, "mixes", error) ||
            !g.allocF(g.hc, g.dPre, "pre", error) ||
            !g.allocF(g.hc, g.dPost, "post", error) ||
            !g.allocF(g.hc * g.hc, g.dComb, "comb", error) ||
            !g.allocF(n, g.dCur, "cur", error) ||
            !g.allocF(n, g.dNormed, "normed", error) ||
            !g.allocF(n, g.dBlkOut, "blkOut", error) ||
            !g.allocF(n, g.dMean, "mean", error) ||
            !g.allocF(n, g.dHn, "hn", error) ||
            !g.allocF(g.vocab, g.dLogits, "logits", error) ||
            !g.allocF(di, g.dQ, "q", error) || !g.allocF(di, g.dK, "k", error) ||
            !g.allocF(di, g.dV, "v", error) || !g.allocF(hd, g.dFa, "fa", error) ||
            !g.allocF(di, g.dFb, "fb", error) ||
            !g.allocF(di, g.dG2, "g2", error) ||
            !g.allocF(g.n_head, g.dBetaRaw, "beta raw", error) ||
            !g.allocF(g.n_head, g.dBeta, "beta", error) ||
            !g.allocF(di, g.dQc, "qc", error) || !g.allocF(di, g.dKc, "kc", error) ||
            !g.allocF(di, g.dVc, "vc", error) || !g.allocF(di, g.dQn, "qn", error) ||
            !g.allocF(di, g.dKn, "kn", error) || !g.allocF(di, g.dG1, "g1", error) ||
            !g.allocF(di, g.dOutv, "outv", error) ||
            !g.allocF(di, g.dGated, "gated", error))
            return false;

        // MLA scratch exists for every model (the tiny oracle has both layer
        // kinds); size it from the config even when this model has no MLA block.
        const size_t ql = g.q_lora ? g.q_lora : 1;
        const size_t vl = g.kv_lora ? g.kv_lora : 1;
        const size_t vh = g.v_head ? g.v_head : 1;
        const size_t qk = g.qk_nope ? g.qk_nope : 1;
        const size_t ih = g.idx_heads ? g.idx_heads : 1;
        const size_t id = g.idx_dim ? g.idx_dim : 1;
        if (!g.allocF(ql, g.dQr, "qr", error) ||
            !g.allocF(ql, g.dQrn, "qrn", error) ||
            !g.allocF(static_cast<size_t>(g.n_head) * qk, g.dQFull, "q", error) ||
            !g.allocF(ih * id, g.dIq, "iq", error) ||
            !g.allocF(id, g.dIkRaw, "ik raw", error) ||
            !g.allocF(id, g.dIk, "ik", error) || !g.allocF(id, g.dIg, "ig", error) ||
            !g.allocF(vl, g.dKvl, "kvl", error) ||
            !g.allocF(vl, g.dKvn, "kvn", error) ||
            !g.allocF(ih, g.dIdxW, "idx w", error) ||
            !g.allocF(static_cast<size_t>(g.n_head) * vl, g.dQa, "qa", error) ||
            !g.allocF(static_cast<size_t>(g.n_head) * vl, g.dAttn, "attn", error) ||
            !g.allocF(static_cast<size_t>(g.n_head) * vh, g.dVv, "vv", error) ||
            !g.allocF(g.max_pools, g.dIdxScores, "idx scores", error) ||
            !g.allocU8(g.max_pools, g.dIdxUsed, "idx used", error) ||
            !g.allocU8(g.max_pos, g.dVisible, "visible", error))
            return false;

        // The routed-expert gate/up buffers hold n_exp_used rows; the dense FFN
        // reuses them, so size for the larger of the two.
        const size_t ff = g.ff_exp ? g.ff_exp : 1;
        const size_t ne = g.n_exp ? g.n_exp : 1;
        const size_t routedFF =
                std::max<size_t>(g.n_ff, static_cast<size_t>(g.n_exp_used) * ff);
        const size_t used = g.n_exp_used ? g.n_exp_used : 1;
        if (!g.allocF(ne, g.dRouterLogits, "router logits", error) ||
            !g.allocI32(used, g.dRouterIdx, "router idx", error) ||
            !g.allocF(used, g.dRouterW, "router w", error) ||
            !g.allocU8(ne, g.dRouterUsed, "router used", error) ||
            !g.allocF(routedFF, g.dGateA, "gate a", error) ||
            !g.allocF(routedFF, g.dUpA, "up a", error) ||
            !g.allocF(routedFF, g.dActA, "act a", error) ||
            !g.allocF(used * n, g.dEY, "expert y", error) ||
            !g.allocF(ff, g.dSG, "shared gate", error) ||
            !g.allocF(ff, g.dSU, "shared up", error) ||
            !g.allocF(ff, g.dSAct, "shared act", error) ||
            !g.allocF(n, g.dSY, "shared y", error))
            return false;

        g.built = true;
        return true;
    }

    void Engine::armAbortPredicate(std::function<bool()> pred) {
        if (impl_) impl_->c.abort = std::move(pred);
    }

    bool Engine::forward(const std::vector<int32_t> &tokens,
                         std::vector<float> *lastLogits) {
        return forward(tokens, lastLogits, nullptr);
    }

    bool Engine::forward(const std::vector<int32_t> &tokens,
                         std::vector<float> *lastLogits,
                         std::string *error) {
        auto fail = [&](const std::string &message) {
            if (error) *error = message;
            return false;
        };
        if (!impl_ || !impl_->c.built)
            return fail("glm5 CUDA: engine is not loaded");
        if (tokens.empty()) return fail("glm5 CUDA: empty token batch");
        Ctx &g = impl_->c;
        for (int32_t tok: tokens) {
            if (tok < 0 || tok >= static_cast<int32_t>(g.vocab)) {
                return fail("glm5 CUDA: token id " + std::to_string(tok) +
                            " is outside the vocabulary [0, " +
                            std::to_string(g.vocab) + ")");
            }
        }
        auto aborted = [&] {
            return static_cast<bool>(g.abort) && g.abort();
        };
        if (aborted()) return fail("cancelled");
        for (int32_t tok: tokens) {
            if (aborted()) return fail("cancelled");
            if (!forwardToken(g, tok, g.dLogits)) {
                if (aborted()) return fail("cancelled");
                return fail("glm5 CUDA: forward failed");
            }
            for (GpuLayer &L: g.layers)
                if (!L.kda) ++L.pos;
        }
        GLM5_CUDA_TRY(cudaDeviceSynchronize(), "forward sync");
        if (lastLogits) {
            lastLogits->resize(g.vocab);
            if (!cudaOk(cudaMemcpy(lastLogits->data(), g.dLogits,
                                   static_cast<size_t>(g.vocab) * sizeof(float),
                                   cudaMemcpyDeviceToHost),
                        "logits download", nullptr)) {
                if (error && error->empty())
                    *error = "glm5 CUDA: logits download failed";
                return false;
            }
        }
        return true;
    }

    void Engine::reset() {
        if (!impl_) return;
        Ctx &g = impl_->c;
        for (GpuLayer &L: g.layers) {
            for (int i = 0; i < 3; ++i) {
                if (L.conv_state[i])
                    cudaMemset(L.conv_state[i], 0,
                               static_cast<size_t>(3) * g.d_inner * sizeof(float));
            }
            if (L.rec_state)
                cudaMemset(L.rec_state, 0,
                           static_cast<size_t>(g.n_head) * g.head_dim * g.head_dim *
                                   sizeof(float));
            if (!L.expSlot.empty()) std::fill(L.expSlot.begin(), L.expSlot.end(), -1);
            if (!L.slotExp.empty()) std::fill(L.slotExp.begin(), L.slotExp.end(), -1);
            L.nextSlot = 0;
            L.pos = 0;
        }
        cudaDeviceSynchronize();
    }

    uint32_t Engine::vocabSize() const {
        return impl_ ? impl_->c.vocab : 0;
    }

    size_t Engine::weightBytes() const {
        return impl_ ? impl_->c.weight_bytes : 0;
    }

    size_t Engine::stateBytes() const {
        return impl_ ? impl_->c.state_bytes : 0;
    }

    bool Engine::streamingExperts() const {
        return impl_ && impl_->c.streamActive;
    }

    size_t Engine::cacheBytes() const {
        return impl_ ? impl_->c.cache_bytes : 0;
    }

    size_t Engine::bytesCopied() const {
        return impl_ ? impl_->c.stream_bytes : 0;
    }

    uint64_t Engine::expertCopies() const {
        return impl_ ? impl_->c.stream_copies : 0;
    }

    double Engine::stageMillis() const {
        return impl_ ? impl_->c.stage_ms : 0.0;
    }

    double Engine::copyMillis() const {
        return impl_ ? impl_->c.dma_ms : 0.0;
    }

}// namespace tinycoder::glm5gpu
