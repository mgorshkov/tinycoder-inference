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


/*
 * TinyCoder CUDA GPU offload engine -- qwen4exp batched-prefill device front
 *
 * qwen4FrontResInit / qwen4FrontResDownload / qwen4FrontResUpload /
 * qwen4HcMixBatchDev / qwen4ShexpDownDev / qwen4FrontCombine /
 * qwen4GdnQkvDev / qwen4GdnFrontDev / qwen4GdnRecurrenceDev: the
 * device-resident residual streams of the qwen4exp layer-major prefill, so
 * hc_mix, hc_combine, the shared-expert down projection and the
 * gated-delta-net recurrence run without downloading the per-token
 * intermediates between projections.
 *
 * Part of the CUDA offload engine split out of the former GPUCompute.cu, and
 * a section of the split of GPUComputeStream.cu along that boundary.  The
 * shared kernels/device helpers live in GPUComputeInternal.hpp (anonymous
 * namespace, so each translation unit gets its own internal-linkage copy).
 */

#ifdef USE_CUDA

#include "EXL3Kernels.hpp"
#include "GPUComputeInternal.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tinycoder::gpu {
    namespace {
        // Shared-expert contribution: acc[ti][j] += sg[ti] * down[ti][j].
        __global__ void kQwen4ShexpAccum(float *__restrict__ acc,
                                         const float *__restrict__ down,
                                         const float *__restrict__ sg,
                                         uint32_t hidden) {
            const uint32_t ti = blockIdx.y;
            const float w = sg[ti];
            const size_t base = static_cast<size_t>(ti) * hidden;
            for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < hidden;
                 j += blockDim.x * gridDim.x) {
                acc[base + j] =
                        __fmaf_rn(w, down[base + j], acc[base + j]);
            }
        }

        // Shared-expert contribution with the gate input still on the device:
        // acc[ti][j] += sigmoid(gateInp[ti]) * down[ti][j].  The sigmoid is
        // computed here so the token device front never downloads gateInp.
        __global__ void kQwen4ShexpGateAccum(float *__restrict__ acc,
                                             const float *__restrict__ down,
                                             const float *__restrict__ gateInp,
                                             uint32_t hidden) {
            const uint32_t ti = blockIdx.y;
            const float w = 1.0f / (1.0f + expf(-gateInp[ti]));
            const size_t base = static_cast<size_t>(ti) * hidden;
            for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < hidden;
                 j += blockDim.x * gridDim.x) {
                acc[base + j] =
                        __fmaf_rn(w, down[base + j], acc[base + j]);
            }
        }

        // beta = sigmoid(betaAlpha[hv]), logDecay = softplus(alpha + dtBias) * A.
        __global__ void kQwen4GdnBetaDecay(
                const float *__restrict__ betaAlpha,
                const float *__restrict__ dtBias,
                const float *__restrict__ ssmA,
                float *__restrict__ beta, float *__restrict__ logDecay,
                uint32_t nTok, uint32_t nVHeads, uint32_t rowStride) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            const uint32_t total = nTok * nVHeads;
            const uint32_t stride = gridDim.x * blockDim.x;
            for (uint32_t idx = i; idx < total; idx += stride) {
                const uint32_t t = idx / nVHeads;
                const uint32_t hv = idx % nVHeads;
                const uint32_t base = t * (rowStride == 0u ? 2u * nVHeads
                                                           : rowStride);
                const float baBeta = betaAlpha[base + hv];
                const float baAlpha = betaAlpha[base + nVHeads + hv];
                beta[idx] = 1.0f / (1.0f + expf(-baBeta));
                const float x = baAlpha + dtBias[hv];
                const float a = x > 20.0f ? x : log1pf(expf(x));
                logDecay[idx] = a * ssmA[hv];
            }
        }

        // qwen4exp device front kernels: the hc_mix chain and hc_combine run
        // entirely on device so the residual streams and the hc_mix
        // intermediates never cross the PCIe bus between projections.

        // Per-stream RMSNorm, one block per (token, stream).
        __global__ void kQwen4HcStreamNorm(const float *__restrict__ res,
                                           const float *__restrict__ gamma,
                                           float *__restrict__ xn, uint32_t hc,
                                           uint32_t H) {
            const uint32_t idx = blockIdx.x;
            const uint32_t s = idx % hc;
            const float *x = res + static_cast<size_t>(idx) * H;
            const float *g = gamma + static_cast<size_t>(s) * H;
            float *o = xn + static_cast<size_t>(idx) * H;
            double sum = 0.0;
            for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                const double v = static_cast<double>(x[i]);
                sum += v * v;
            }
            __shared__ double sh[256];
            const uint32_t tid = threadIdx.x;
            sh[tid] = sum;
            __syncthreads();
            for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
                if (tid < off) sh[tid] += sh[tid + off];
                __syncthreads();
            }
            __shared__ float invRms;
            if (tid == 0) {
                const float mean =
                        static_cast<float>(sh[0] / static_cast<double>(H));
                invRms = 1.0f / sqrtf(mean + 1e-6f);
            }
            __syncthreads();
            const float inv = invRms;
            for (uint32_t i = tid; i < H; i += blockDim.x) {
                o[i] = x[i] * inv * g[i];
            }
        }

        // Scale down-projection rows by 1/hc: the first hcLR values become
        // silu(lo), the trailing hc values become the combine inject weights.
        __global__ void kQwen4HcScaleSplit(const float *__restrict__ loInj,
                                           uint32_t loInjStride,
                                           float *__restrict__ lo,
                                           float *__restrict__ inject,
                                           uint32_t hcLR, uint32_t hc,
                                           uint32_t injectRows, float invHc) {
            const uint32_t ti = blockIdx.x;
            const float *src = loInj + static_cast<size_t>(ti) * loInjStride;
            float *loRow = lo + static_cast<size_t>(ti) * hcLR;
            for (uint32_t i = threadIdx.x; i < hcLR; i += blockDim.x) {
                const float v = src[i] * invHc;
                loRow[i] = v / (1.0f + expf(-v));
            }
            float *injRow = inject + static_cast<size_t>(ti) * hc;
            for (uint32_t s = threadIdx.x; s < hc; s += blockDim.x) {
                injRow[s] = s < injectRows ? src[hcLR + s] * invHc : 0.0f;
            }
        }

        // Gated per-stream mean: mix[ti][i] = mean_s(xn[s][i]*sigmoid(gate[s][i])).
        __global__ void kQwen4HcGatedMean(const float *__restrict__ xn,
                                          const float *__restrict__ gate,
                                          float *__restrict__ mix,
                                          uint32_t hc, uint32_t H, uint32_t total,
                                          float invHc) {
            for (uint32_t p = blockIdx.x * blockDim.x + threadIdx.x; p < total;
                 p += blockDim.x * gridDim.x) {
                const uint32_t ti = p / H;
                const uint32_t i = p % H;
                const float *x = xn + static_cast<size_t>(ti) * hc * H + i;
                const float *g = gate + static_cast<size_t>(ti) * hc * H + i;
                float acc = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) {
                    const size_t off = static_cast<size_t>(s) * H;
                    acc += x[off] * (1.0f / (1.0f + expf(-g[off])));
                }
                mix[p] = acc * invHc;
            }
        }

        // hc_combine: res[ti][s][i] += block[ti][i] * 2*sigmoid(inject[ti][s]).
        __global__ void kQwen4HcCombine(float *__restrict__ res,
                                        const float *__restrict__ block,
                                        const float *__restrict__ inject,
                                        uint32_t hc, uint32_t H, uint32_t total) {
            for (uint32_t p = blockIdx.x * blockDim.x + threadIdx.x; p < total;
                 p += blockDim.x * gridDim.x) {
                const uint32_t vox = p / H;// ti*hc + s
                const uint32_t i = p % H;
                const uint32_t ti = vox / hc;
                const uint32_t s = vox % hc;
                const float w =
                        2.0f * (1.0f / (1.0f + expf(
                                                       -inject[static_cast<size_t>(ti) * hc + s])));
                res[p] += block[static_cast<size_t>(ti) * H + i] * w;
            }
        }

        // qwen4exp batched-prefill GDN recurrence on device.  The CPU
        // gdnHeadStep runs per value head over the prompt sequentially; here
        // one warp owns one state row (headV columns split 4 per lane, kept in
        // registers for the whole prompt) and walks the tokens in order.  Heads
        // and rows are independent, so the grid is nVHeads * ceil(headV/4)
        // blocks.  gdnHeadStep accumulates the 128-long state dot in double;
        // a plain fp32 dot was fast (~1 ms/layer) but its rounding drifted
        // enough to flip Qwen4's expert routing (the Q4 gate failed), while a
        // native FP64 dot is 1/64 rate on the 3090 (~13 ms/layer).  A
        // double-double (two-float) accumulator built from FP32 FMAs gives
        // ~double accuracy at FP32 throughput, so the dot matches the CPU
        // reference to well below float rounding.
        struct Q4DD {
            float hi;
            float lo;
        };

        __device__ __forceinline__ Q4DD q4ddTwoSum(float a, float b) {
            const float s = a + b;
            const float bb = s - a;
            const float err = (a - (s - bb)) + (b - bb);
            return {s, err};
        }

        __device__ __forceinline__ Q4DD q4ddAdd(Q4DD a, Q4DD b) {
            // TwoSum the high parts, fold in both low parts, renormalize.
            const Q4DD s = q4ddTwoSum(a.hi, b.hi);
            const float err = s.lo + (a.lo + b.lo);
            return q4ddTwoSum(s.hi, err);
        }

        __device__ __forceinline__ Q4DD q4ddAddProd(Q4DD a, float x, float y) {
            const float p = x * y;
            const float pe = fmaf(x, y, -p);
            return q4ddAdd(a, {p, pe});
        }

        __device__ __forceinline__ Q4DD q4ddWarpSum(Q4DD v) {
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1) {
                Q4DD o;
                o.hi = __shfl_xor_sync(0xffffffffu, v.hi, off);
                o.lo = __shfl_xor_sync(0xffffffffu, v.lo, off);
                v = q4ddAdd(v, o);
            }
            return v;
        }

        __device__ __forceinline__ float q4ddToFloat(Q4DD v) {
            return v.hi + v.lo;
        }

        __global__ void kQwen4GdnDecay(const float *__restrict__ logDecay,
                                       float *__restrict__ decay,
                                       uint32_t n) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) decay[i] = expf(logDecay[i]);
        }

        __global__ void kQwen4GdnRecurrence(
                const float *__restrict__ qN, const float *__restrict__ kN,
                const float *__restrict__ vN, const float *__restrict__ beta,
                const float *__restrict__ decay, float *__restrict__ state,
                float *__restrict__ out, uint32_t nVHeads, uint32_t headV,
                uint32_t seqLen, float scale) {
            constexpr uint32_t kRowsPerBlock = 4u;
            const uint32_t nBlkPerHead =
                    (headV + kRowsPerBlock - 1u) / kRowsPerBlock;
            const uint32_t hv = blockIdx.x / nBlkPerHead;
            if (hv >= nVHeads) return;
            const uint32_t warp = threadIdx.x >> 5;
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t row =
                    (blockIdx.x % nBlkPerHead) * kRowsPerBlock + warp;
            if (row >= headV) return;
            const uint32_t col = lane * 4u;
            const bool active = col < headV;
            const size_t valueDim = static_cast<size_t>(nVHeads) * headV;
            const size_t rowBase =
                    (static_cast<size_t>(hv) * headV + row) * headV;
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active)
                s = *reinterpret_cast<const float4 *>(state + rowBase + col);
            for (uint32_t t = 0; t < seqLen; ++t) {
                const float dec =
                        decay[static_cast<size_t>(t) * nVHeads + hv];
                s.x *= dec;
                s.y *= dec;
                s.z *= dec;
                s.w *= dec;
                float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (active) {
                    const size_t tokBase = static_cast<size_t>(t) * valueDim +
                                           static_cast<size_t>(hv) * headV + col;
                    k4 = *reinterpret_cast<const float4 *>(kN + tokBase);
                    q4 = *reinterpret_cast<const float4 *>(qN + tokBase);
                }
                Q4DD acc = {0.0f, 0.0f};
                acc = q4ddAddProd(acc, s.x, k4.x);
                acc = q4ddAddProd(acc, s.y, k4.y);
                acc = q4ddAddProd(acc, s.z, k4.z);
                acc = q4ddAddProd(acc, s.w, k4.w);
                const float sum = q4ddToFloat(q4ddWarpSum(acc));
                const float betaH =
                        beta[static_cast<size_t>(t) * nVHeads + hv];
                const float vVal =
                        vN[static_cast<size_t>(t) * valueDim +
                           static_cast<size_t>(hv) * headV + row];
                const float del = (vVal - sum) * betaH;
                s.x = fmaf(del, k4.x, s.x);
                s.y = fmaf(del, k4.y, s.y);
                s.z = fmaf(del, k4.z, s.z);
                s.w = fmaf(del, k4.w, s.w);
                Q4DD qacc = {0.0f, 0.0f};
                qacc = q4ddAddProd(qacc, s.x, q4.x);
                qacc = q4ddAddProd(qacc, s.y, q4.y);
                qacc = q4ddAddProd(qacc, s.z, q4.z);
                qacc = q4ddAddProd(qacc, s.w, q4.w);
                const float outRow = q4ddToFloat(q4ddWarpSum(qacc)) * scale;
                if (lane == 0u)
                    out[static_cast<size_t>(t) * valueDim +
                        static_cast<size_t>(hv) * headV + row] = outRow;
            }
            if (active)
                *reinterpret_cast<float4 *>(state + rowBase + col) = s;
        }

        // Gated RMSNorm + sigmoid(z) gate of one (token, value head) output
        // row, matching rmsNormSIMD(normHead, gHead, normW, headV) followed by
        // gated[j] = gHead[j] * sigmoid(zHead[j]).
        __global__ void kQwen4GdnNormGate(
                const float *__restrict__ gdnOut,
                const float *__restrict__ qkvz,
                const float *__restrict__ normW,
                float *__restrict__ gated, uint32_t nTok, uint32_t nVHeads,
                uint32_t headV, uint32_t zStride, uint32_t zOffset, float eps) {
            const uint32_t idx = blockIdx.x;
            if (idx >= nTok * nVHeads) return;
            const uint32_t t = idx / nVHeads;
            const uint32_t hv = idx % nVHeads;
            const size_t valueDim = static_cast<size_t>(nVHeads) * headV;
            const size_t base =
                    static_cast<size_t>(t) * valueDim +
                    static_cast<size_t>(hv) * headV;
            const float *x = gdnOut + base;
            const float *z = qkvz + static_cast<size_t>(t) * zStride + zOffset +
                             static_cast<size_t>(hv) * headV;
            float *o = gated + base;
            double ss = 0.0;
            for (uint32_t j = threadIdx.x; j < headV; j += blockDim.x) {
                const double v = static_cast<double>(x[j]);
                ss += v * v;
            }
            __shared__ double sh[128];
            const uint32_t tid = threadIdx.x;
            sh[tid] = ss;
            __syncthreads();
            for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
                if (tid < off) sh[tid] += sh[tid + off];
                __syncthreads();
            }
            __shared__ float invRms;
            if (tid == 0u) {
                const float mean =
                        static_cast<float>(sh[0] / static_cast<double>(headV));
                invRms = 1.0f / sqrtf(mean + eps);
            }
            __syncthreads();
            const float inv = invRms;
            for (uint32_t j = tid; j < headV; j += blockDim.x) {
                const float v = x[j] * inv * normW[j];
                const float zj = z[j];
                o[j] = v * (1.0f / (1.0f + expf(-zj)));
            }
        }

        // qwen4exp device GDN front: replicate the host conv + silu_AVX2 and
        // L2-norm arithmetic bit-exactly so the device front produces the same
        // state/gated output as the host-staged path.
        __device__ __forceinline__ float q4Exp256Poly(float x) {
            x = fminf(fmaxf(x, -87.0f), 88.0f);
            const float log2e = 1.44269504088896341f;
            const float n = rintf(__fmul_rn(x, log2e));
            const float r = __fmaf_rn(-n, 0.6931471805599453f, x);
            float p = 1.0f / 720.0f;
            p = __fmaf_rn(p, r, 1.0f / 120.0f);
            p = __fmaf_rn(p, r, 1.0f / 24.0f);
            p = __fmaf_rn(p, r, 1.0f / 6.0f);
            p = __fmaf_rn(p, r, 0.5f);
            p = __fmaf_rn(p, r, 1.0f);
            p = __fmaf_rn(p, r, 1.0f);
            const int ni = __float2int_rn(n);
            const float e = __int_as_float((ni + 127) << 23);
            return __fmul_rn(p, e);
        }

        __device__ __forceinline__ float q4SiluAvx2(float v) {
            const float ev = q4Exp256Poly(__fsub_rn(0.0f, v));
            const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, ev));
            return __fmul_rn(v, s);
        }

        __global__ void kQwen4GdnConvSilu(
                const float *__restrict__ qkvz, uint32_t qkvzStride,
                const float *__restrict__ hist,
                const float *__restrict__ convW, float *__restrict__ out,
                uint32_t nTok, uint32_t channels, uint32_t kernel,
                uint32_t histRows) {
            const uint64_t total = static_cast<uint64_t>(nTok) * channels;
            for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * blockDim.x +
                              threadIdx.x;
                 p < total;
                 p += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
                const uint32_t ti = static_cast<uint32_t>(p / channels);
                const uint32_t ch = static_cast<uint32_t>(p % channels);
                float acc = 0.0f;
                for (uint32_t k = 0; k < kernel; ++k) {
                    const uint32_t j = ti + k;
                    float v;
                    if (j < histRows) {
                        v = hist[static_cast<size_t>(j) * channels + ch];
                    } else {
                        const uint32_t tok = j - histRows;
                        v = qkvz[static_cast<size_t>(tok) * qkvzStride + ch];
                    }
                    const float w =
                            convW[static_cast<size_t>(ch) * kernel + k];
                    acc = __fadd_rn(acc, __fmul_rn(w, v));
                }
                out[p] = q4SiluAvx2(acc);
            }
        }

        // Single-token decode: one block per value head keeps 32 blocks on the
        // SMs, which is faster than one block with 32 lazy norm threads.
        __global__ void kQwen4GdnNormL2Heads(const float *__restrict__ convOut,
                                             float *__restrict__ qN,
                                             float *__restrict__ kN,
                                             float *__restrict__ vN,
                                             uint32_t nTok, uint32_t nVHeads,
                                             uint32_t nKHeads, uint32_t headV,
                                             uint32_t channels, float eps) {
            const uint32_t idx = blockIdx.x;
            if (idx >= nTok * nVHeads) return;
            const uint32_t ti = idx / nVHeads;
            const uint32_t hv = idx % nVHeads;
            const uint32_t hk = hv % nKHeads;
            const uint32_t keyDim = nKHeads * headV;
            const float *row =
                    convOut + static_cast<size_t>(ti) * channels;
            const float *qSrc = row + static_cast<size_t>(hk) * headV;
            const float *kSrc =
                    row + static_cast<size_t>(keyDim) + hk * headV;
            const float *vSrc =
                    row + static_cast<size_t>(2u * keyDim) + hv * headV;
            const size_t vbase = static_cast<size_t>(idx) * headV;
            float *qDst = qN + vbase;
            float *kDst = kN + vbase;
            float *vDst = vN + vbase;
            __shared__ float shIQ, shIK;
            if (threadIdx.x == 0u) {
                double sq = 0.0, sk = 0.0;
                for (uint32_t d = 0; d < headV; ++d) {
                    const double qv = static_cast<double>(qSrc[d]);
                    const double kv = static_cast<double>(kSrc[d]);
                    sq = fma(qv, qv, sq);
                    sk = fma(kv, kv, sk);
                }
                const double epsd = static_cast<double>(eps);
                shIQ = static_cast<float>(1.0 / sqrt(sq > epsd ? sq : epsd));
                shIK = static_cast<float>(1.0 / sqrt(sk > epsd ? sk : epsd));
            }
            __syncthreads();
            for (uint32_t d = threadIdx.x; d < headV; d += blockDim.x) {
                qDst[d] = __fmul_rn(qSrc[d], shIQ);
                kDst[d] = __fmul_rn(kSrc[d], shIK);
                vDst[d] = vSrc[d];
            }
        }

        // One block per token, one thread per value head for the q/k L2 norms
        // (the same j=0..headV-1 double-add order as the old thread-0 loop,
        // so the result is bit-identical), then all threads copy/scale the
        // q/k/v rows.  The old one-block-per-head shape launched 32x more
        // blocks and left 127 of 128 threads waiting for the norm.
        __global__ void kQwen4GdnNormL2(const float *__restrict__ convOut,
                                        float *__restrict__ qN,
                                        float *__restrict__ kN,
                                        float *__restrict__ vN, uint32_t nTok,
                                        uint32_t nVHeads, uint32_t nKHeads,
                                        uint32_t headV, uint32_t channels,
                                        float eps) {
            extern __shared__ float smem[];
            const uint32_t ti = blockIdx.x;
            if (ti >= nTok) return;
            const uint32_t keyDim = nKHeads * headV;
            const float *row =
                    convOut + static_cast<size_t>(ti) * channels;
            float *siq = smem;
            float *sik = smem + nVHeads;
            for (uint32_t hv = threadIdx.x; hv < nVHeads; hv += blockDim.x) {
                const uint32_t hk = hv % nKHeads;
                const float *qSrc = row + static_cast<size_t>(hk) * headV;
                const float *kSrc =
                        row + static_cast<size_t>(keyDim) + hk * headV;
                double sq = 0.0, sk = 0.0;
                for (uint32_t d = 0; d < headV; ++d) {
                    const double qv = static_cast<double>(qSrc[d]);
                    const double kv = static_cast<double>(kSrc[d]);
                    sq = fma(qv, qv, sq);
                    sk = fma(kv, kv, sk);
                }
                const double epsd = static_cast<double>(eps);
                siq[hv] = static_cast<float>(1.0 / sqrt(sq > epsd ? sq : epsd));
                sik[hv] = static_cast<float>(1.0 / sqrt(sk > epsd ? sk : epsd));
            }
            __syncthreads();
            const uint32_t total = nVHeads * headV;
            const size_t vbase = static_cast<size_t>(ti) * total;
            for (uint32_t p = threadIdx.x; p < total; p += blockDim.x) {
                const uint32_t hv = p / headV;
                const uint32_t d = p - hv * headV;
                const uint32_t hk = hv % nKHeads;
                const float *qSrc = row + static_cast<size_t>(hk) * headV;
                const float *kSrc =
                        row + static_cast<size_t>(keyDim) + hk * headV;
                const float *vSrc =
                        row + static_cast<size_t>(2u * keyDim) + hv * headV;
                qN[vbase + p] = __fmul_rn(qSrc[d], siq[hv]);
                kN[vbase + p] = __fmul_rn(kSrc[d], sik[hv]);
                vN[vbase + p] = vSrc[d];
            }
        }
    }// namespace

    bool GPUModel::qwen4FrontResInit(uint32_t nTok, uint32_t hc,
                                     uint32_t hidden, uint32_t hcLR,
                                     const float *hostRes, std::string &errMsg) {
        if (nTok == 0 || hc == 0 || hidden == 0 || hcLR == 0) {
            errMsg = "qwen4FrontResInit: invalid shape";
            return false;
        }
        if (g_stream == nullptr) {
            cudaError_t e = cudaStreamCreate(&g_stream);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4FrontResInit: stream: ") +
                         cudaGetErrorString(e);
                return false;
            }
        }
        cudaError_t e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4FrontResInit: sync: ") +
                     cudaGetErrorString(e);
            return false;
        }
        auto allocDev = [&](float *&p, uint64_t floats) -> bool {
            if (p != nullptr) {
                cudaFree(p);
                p = nullptr;
            }
            cudaError_t ce = cudaMalloc(&p, floats * sizeof(float));
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4FrontResInit: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            return true;
        };
        auto allocPin = [&](float *&p, uint64_t &cap, uint64_t bytes) -> bool {
            if (p != nullptr && cap >= bytes) return true;
            if (p != nullptr) {
                cudaStreamSynchronize(g_stream);
                cudaFreeHost(p);
                p = nullptr;
                cap = 0;
            }
            cudaError_t ce = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4FrontResInit: cudaHostAlloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            cap = bytes;
            return true;
        };
        struct Q4GpuProfScope {
            bool on = false;
            cudaStream_t s = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            double *acc = nullptr;
            Q4GpuProfScope(bool enable, cudaStream_t stream, double *a)
                : on(enable), s(stream), acc(a) {
                if (on) {
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, s);
                }
            }
            ~Q4GpuProfScope() {
                if (!on) return;
                if (cudaEventRecord(e1, s) == cudaSuccess &&
                    cudaEventSynchronize(e1) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess)
                        *acc += static_cast<double>(ms);
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
        };
        Q4GpuProfScope hcProf(
                std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr,
                g_stream, &qwen4HcMixGpuMs_);
        const uint64_t hcDim = static_cast<uint64_t>(hc) * hidden;
        // Grow-only: the token decode reuses the prompt's larger buffers, so
        // the device pointers frozen into its CUDA graph survive a later
        // smaller prompt/draft batch.  q4LoInjDev_ is a lazily grown hcMix
        // scratch and is deliberately kept here; hcMix grows it on demand.
        const bool shapeSame = q4ResDev_ != nullptr && q4FrontHc_ == hc &&
                               q4FrontH_ == hidden && q4FrontHcLR_ == hcLR;
        const bool needAlloc = !shapeSame || nTok > q4FrontCapTok_;
        if (needAlloc) {
            auto freeDev = [&](float *&p) {
                if (p) cudaFree(p);
                p = nullptr;
            };
            freeDev(q4ResDev_);
            freeDev(q4XnDev_);
            freeDev(q4LoDev_);
            freeDev(q4GateDev_);
            freeDev(q4MixDev_);
            freeDev(q4InjectDev_);
            freeDev(q4BlockDev_);
            freeDev(q4NormDev_);
            q4FrontCapTok_ = nTok;
            ++q4FrontEpoch_;
            const uint64_t resF = static_cast<uint64_t>(nTok) * hcDim;
            if (!allocDev(q4ResDev_, resF) ||
                !allocDev(q4XnDev_, resF) ||
                !allocDev(q4LoDev_, static_cast<uint64_t>(nTok) * hcLR) ||
                !allocDev(q4GateDev_, resF) ||
                !allocDev(q4MixDev_, static_cast<uint64_t>(nTok) * hidden) ||
                !allocDev(q4InjectDev_, static_cast<uint64_t>(nTok) * hc) ||
                !allocDev(q4BlockDev_, static_cast<uint64_t>(nTok) * hidden) ||
                !allocDev(q4NormDev_, hcDim)) {
                return false;
            }
        }
        if (!allocPin(q4PinRes_, q4PinResCap_,
                      static_cast<uint64_t>(nTok) * hcDim * sizeof(float)) ||
            !allocPin(q4PinMix_, q4PinMixCap_,
                      static_cast<uint64_t>(nTok) * hidden * sizeof(float)) ||
            !allocPin(q4PinInj_, q4PinInjCap_,
                      static_cast<uint64_t>(nTok) * hc * sizeof(float)) ||
            !allocPin(q4PinBlock_, q4PinBlockCap_,
                      static_cast<uint64_t>(nTok) * hidden * sizeof(float)) ||
            !allocPin(q4PinNorm_, q4PinNormCap_, hcDim * sizeof(float))) {
            return false;
        }
        q4FrontTok_ = nTok;
        q4FrontHc_ = hc;
        q4FrontH_ = hidden;
        q4FrontHcLR_ = hcLR;
        if (hostRes != nullptr) {
            const uint64_t resBytes =
                    static_cast<uint64_t>(nTok) * hcDim * sizeof(float);
            std::memcpy(q4PinRes_, hostRes, resBytes);
            e = cudaMemcpyAsync(q4ResDev_, q4PinRes_, resBytes,
                                cudaMemcpyHostToDevice, g_stream);
            if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4FrontResInit: upload: ") +
                         cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    bool GPUModel::qwen4FrontResDownload(float *hostRes, std::string &errMsg) {
        if (q4ResDev_ == nullptr || hostRes == nullptr || g_stream == nullptr ||
            q4FrontTok_ == 0) {
            errMsg = "qwen4FrontResDownload: front not initialized";
            return false;
        }
        const uint64_t bytes = static_cast<uint64_t>(q4FrontTok_) *
                               q4FrontHc_ * q4FrontH_ * sizeof(float);
        if (q4PinRes_ == nullptr || q4PinResCap_ < bytes) {
            errMsg = "qwen4FrontResDownload: pinned mirror too small";
            return false;
        }
        cudaError_t e = cudaMemcpyAsync(q4PinRes_, q4ResDev_, bytes,
                                        cudaMemcpyDeviceToHost, g_stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4FrontResDownload: copy: ") +
                     cudaGetErrorString(e);
            return false;
        }
        std::memcpy(hostRes, q4PinRes_, bytes);
        return true;
    }

    bool GPUModel::qwen4FrontResUpload(const float *hostRes,
                                       std::string &errMsg) {
        if (q4ResDev_ == nullptr || hostRes == nullptr || g_stream == nullptr ||
            q4FrontTok_ == 0) {
            errMsg = "qwen4FrontResUpload: front not initialized";
            return false;
        }
        const uint64_t bytes = static_cast<uint64_t>(q4FrontTok_) *
                               q4FrontHc_ * q4FrontH_ * sizeof(float);
        if (q4PinRes_ == nullptr || q4PinResCap_ < bytes) {
            errMsg = "qwen4FrontResUpload: pinned mirror too small";
            return false;
        }
        cudaError_t e = cudaStreamSynchronize(g_stream);
        if (e == cudaSuccess) {
            std::memcpy(q4PinRes_, hostRes, bytes);
            e = cudaMemcpyAsync(q4ResDev_, q4PinRes_, bytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4FrontResUpload: upload: ") +
                     cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool GPUModel::qwen4HcMixBatchDev(
            uint32_t nTok, uint32_t hc, uint32_t hidden, uint32_t hcLR,
            const float *hostNormW, uint32_t downType, const uint8_t *downW,
            uint32_t downRowBytes, uint32_t downRows, uint32_t downCols,
            uint32_t upType, const uint8_t *upW, uint32_t upRowBytes,
            uint32_t upRows, uint32_t upCols, float *hostMix,
            float *hostInject, float *hostXnDump, float *hostLoInjDump,
            float *hostGateDump, std::string &errMsg) {
        if (q4FrontTok_ != nTok || q4FrontHc_ != hc || q4FrontH_ != hidden ||
            q4FrontHcLR_ != hcLR || q4ResDev_ == nullptr ||
            hostNormW == nullptr || g_stream == nullptr) {
            errMsg = "qwen4HcMixBatchDev: front not initialized for shape";
            return false;
        }
        const uint64_t hcDim = static_cast<uint64_t>(hc) * hidden;
        const bool withInject = downRows == hcLR + hc;
        const bool noInject = downRows == hcLR;
        if (downCols != hcDim || upCols != hcLR || upRows != hcDim ||
            !(withInject || noInject)) {
            errMsg = "qwen4HcMixBatchDev: projection shape mismatch";
            return false;
        }
        auto ensurePin = [&](float *&p, uint64_t &cap, uint64_t bytes) -> bool {
            if (p != nullptr && cap >= bytes) return true;
            if (p != nullptr) {
                cudaStreamSynchronize(g_stream);
                cudaFreeHost(p);
                p = nullptr;
                cap = 0;
            }
            cudaError_t ce = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: cudaHostAlloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            cap = bytes;
            return true;
        };
        auto ensureLoInj = [&](uint64_t needFloats) -> bool {
            if (q4LoInjDev_ != nullptr && q4LoInjCapF_ >= needFloats) return true;
            cudaError_t ce = cudaStreamSynchronize(g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: sync: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            if (q4LoInjDev_) cudaFree(q4LoInjDev_);
            q4LoInjDev_ = nullptr;
            q4LoInjCapF_ = 0;
            ce = cudaMalloc(&q4LoInjDev_, needFloats * sizeof(float));
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: cudaMalloc(loInj): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4LoInjCapF_ = needFloats;
            return true;
        };
        auto ensureQ8k = [&](uint64_t need) -> bool {
            if (q8kBatch_ != nullptr && q8kBatchBytes_ >= need) return true;
            cudaError_t ce = cudaStreamSynchronize(g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: sync: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            if (q8kBatch_) cudaFree(q8kBatch_);
            q8kBatch_ = nullptr;
            q8kBatchBytes_ = 0;
            ce = cudaMalloc(&q8kBatch_, need);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: cudaMalloc(q8k): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q8kBatchBytes_ = need;
            return true;
        };
        auto resolveWeight = [&](uint32_t type, const uint8_t *hostW,
                                 uint32_t rowBytes, uint32_t rows, uint32_t cols,
                                 void **wDevOut) -> bool {
            if (hostW == nullptr || rows == 0 || cols == 0 || rowBytes == 0) {
                errMsg = "qwen4HcMixBatchDev: empty weight";
                return false;
            }
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            if (bs == 0 || ts == 0) {
                errMsg = "qwen4HcMixBatchDev: unmapped GGML type";
                return false;
            }
            const uint64_t wBytes = static_cast<uint64_t>(rows) * rowBytes;
            const uint64_t key =
                    streamCacheKey(hostW, type, 0u, rows, cols);
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= wBytes) {
                *wDevOut = it->second.dev;
                it->second.lastUse = ++streamClock_;
                return true;
            }
            ensureStreamCacheBudget();
            if (streamCacheBytes_ + wBytes <= streamCacheBudget_) {
                void *dev = nullptr;
                cudaError_t ce = cudaMalloc(&dev, wBytes);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(dev, hostW, wBytes,
                                         cudaMemcpyHostToDevice, g_stream);
                    if (ce == cudaSuccess) {
                        streamCache_[key] = {dev, wBytes, ++streamClock_, {}};
                        streamCacheBytes_ += wBytes;
                        *wDevOut = dev;
                        return true;
                    }
                    cudaFree(dev);
                }
            }
            // Out of the resident budget: one synchronous upload into a
            // dedicated scratch buffer (correct, just slower).
            if (q4StreamWCap_ < wBytes) {
                cudaStreamSynchronize(g_stream);
                if (q4StreamW_) cudaFree(q4StreamW_);
                q4StreamW_ = nullptr;
                q4StreamWCap_ = 0;
                cudaError_t ce = cudaMalloc(&q4StreamW_, wBytes);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4HcMixBatchDev: cudaMalloc(w): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                q4StreamWCap_ = wBytes;
            }
            cudaError_t ce = cudaStreamSynchronize(g_stream);
            if (ce == cudaSuccess) {
                ce = cudaMemcpy(q4StreamW_, hostW, wBytes,
                                cudaMemcpyHostToDevice);
            }
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: upload w: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            *wDevOut = q4StreamW_;
            return true;
        };
        auto resolvePaddedWeight = [&](uint32_t type, const uint8_t *hostW,
                                       uint32_t rowBytes, uint32_t rows,
                                       uint32_t padRows, uint32_t cols,
                                       void **wDevOut) -> bool {
            const uint64_t key = (reinterpret_cast<uint64_t>(hostW) ^
                                  (static_cast<uint64_t>(type) << 56) ^
                                  (static_cast<uint64_t>(rows) << 24) ^
                                  static_cast<uint64_t>(cols) ^
                                  0x9E3779B97F4A7C15ull);
            auto it = q4PadW_.find(key);
            if (it != q4PadW_.end()) {
                *wDevOut = it->second;
                return true;
            }
            const uint64_t bytes = static_cast<uint64_t>(padRows) * rowBytes;
            void *dev = nullptr;
            cudaError_t ce = cudaMalloc(&dev, bytes);
            if (ce != cudaSuccess) return false;
            ce = cudaMemcpyAsync(dev, hostW,
                                 static_cast<size_t>(rows) * rowBytes,
                                 cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess) {
                ce = cudaMemsetAsync(
                        static_cast<uint8_t *>(dev) +
                                static_cast<size_t>(rows) * rowBytes,
                        0, static_cast<size_t>(padRows - rows) * rowBytes,
                        g_stream);
            }
            if (ce != cudaSuccess) {
                cudaFree(dev);
                return false;
            }
            q4PadW_[key] = dev;
            *wDevOut = dev;
            return true;
        };

        auto resolvePaddedCols = [&](uint32_t type, const uint8_t *hostW,
                                     uint32_t rowBytes, uint32_t rows,
                                     uint32_t cols, uint32_t padCols,
                                     void **wDevOut) -> bool {
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            if (hostW == nullptr || rows == 0 || cols == 0 || rowBytes == 0 ||
                bs == 0 || ts == 0 || padCols == 0 || (padCols % bs) != 0) {
                return false;
            }
            const uint32_t padRowBytes = (padCols / bs) * ts;
            const uint64_t key = (reinterpret_cast<uint64_t>(hostW) ^
                                  (static_cast<uint64_t>(type) << 56) ^
                                  (static_cast<uint64_t>(rows) << 24) ^
                                  (static_cast<uint64_t>(cols) << 8) ^
                                  (static_cast<uint64_t>(padCols) << 32) ^
                                  0x9E3779B97F4A7C15ull);
            auto it = q4PadWCols_.find(key);
            if (it != q4PadWCols_.end()) {
                *wDevOut = it->second;
                return true;
            }
            const uint64_t bytes = static_cast<uint64_t>(rows) * padRowBytes;
            void *dev = nullptr;
            cudaError_t ce = cudaMalloc(&dev, bytes);
            if (ce != cudaSuccess) return false;
            ce = cudaMemsetAsync(dev, 0, bytes, g_stream);
            if (ce == cudaSuccess) {
                ce = cudaMemcpy2DAsync(dev, padRowBytes, hostW, rowBytes,
                                       rowBytes, rows,
                                       cudaMemcpyHostToDevice, g_stream);
            }
            if (ce != cudaSuccess) {
                cudaFree(dev);
                return false;
            }
            q4PadWCols_[key] = dev;
            *wDevOut = dev;
            return true;
        };
        static const bool hcStageProf =
                std::getenv("TINYCODER_QWEN4_HCMIX_STAGE") != nullptr;
        auto stageTick = [&]() {
            if (hcStageProf) (void) cudaStreamSynchronize(g_stream);
            return std::chrono::steady_clock::now();
        };
        const auto hcStage0 = stageTick();
        // Norm gamma: keep each layer's gamma resident on device, keyed by the
        // host weight pointer and byte size, instead of copying it through
        // pinned memory on every hc_mix call.
        const uint64_t normBytes = hcDim * sizeof(float);
        const uint64_t normKey = reinterpret_cast<uint64_t>(hostNormW) ^
                                 (normBytes << 1) ^ 0x51ED270B3A5C9E17ull;
        void *normDevPtr = nullptr;
        auto normIt = q4NormW_.find(normKey);
        if (normIt != q4NormW_.end()) {
            normDevPtr = normIt->second;
        } else {
            cudaError_t ne = cudaMalloc(&normDevPtr, normBytes);
            if (ne == cudaSuccess) {
                ne = cudaMemcpyAsync(normDevPtr, hostNormW, normBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            }
            if (ne != cudaSuccess) {
                if (normDevPtr) cudaFree(normDevPtr);
                errMsg = std::string("qwen4HcMixBatchDev: norm upload: ") +
                         cudaGetErrorString(ne);
                return false;
            }
            q4NormW_[normKey] = normDevPtr;
        }
        cudaError_t e = cudaSuccess;
        kQwen4HcStreamNorm<<<nTok * hc, 256, 0, g_stream>>>(
                q4ResDev_, static_cast<const float *>(normDevPtr), q4XnDev_, hc,
                hidden);
        cudaError_t ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            errMsg = std::string("qwen4HcMixBatchDev: norm kernel: ") +
                     cudaGetErrorString(ke);
            return false;
        }
        const auto hcNormEnd = stageTick();

        // Down projection: the Q8_0 [260 x 8192] shape is not a multiple of
        // the 128-row int8 tile and has no launchQGemm path, so the old host
        // path fell back to one launchQGemv per token (512 launches per call).
        // Pad the resident copy to the next 128-row tile and run the tensor
        // core GEMM once; the padded output rows are ignored by the split
        // kernel (which takes the row stride explicitly).
        const uint32_t dbs = ggmlBlockSize(downType);
        const uint32_t dBlocks =
                static_cast<uint32_t>((static_cast<uint64_t>(downCols) + dbs - 1) /
                                      dbs);
        uint32_t loStride = downRows;
        bool downDone = false;
        if (downType == 8u && nTok >= 8u && (downCols & 127u) == 0u &&
            int8GemmTypeUsable(downType)) {
            const uint32_t padRows = (downRows + 127u) & ~127u;
            void *padW = nullptr;
            if (resolvePaddedWeight(downType, downW, downRowBytes, downRows,
                                    padRows, downCols, &padW) &&
                ensureLoInj(static_cast<uint64_t>(nTok) * padRows)) {
                if (int8Gemm(downType, padW, q4XnDev_, q4LoInjDev_, nTok,
                             padRows, downCols, dBlocks, g_stream)) {
                    loStride = padRows;
                    downDone = true;
                }
            }
        }
        if (!downDone) {
            void *wDev = nullptr;
            if (!resolveWeight(downType, downW, downRowBytes, downRows,
                               downCols, &wDev)) {
                return false;
            }
            if (!ensureLoInj(static_cast<uint64_t>(nTok) * downRows)) return false;
            const uint64_t q8kNeed =
                    static_cast<uint64_t>(nTok) * dBlocks * kQ8K_STRIDE;
            if (!ensureQ8k(q8kNeed)) return false;
            if (!launchQGemm(static_cast<int>(downType), wDev, q4XnDev_,
                             q4LoInjDev_, nTok, downRows, downCols, downRowBytes,
                             dBlocks, q8kBatch_, q8kBatchBytes_)) {
                for (uint32_t i = 0; i < nTok; ++i) {
                    launchQGemv(static_cast<int>(downType), wDev,
                                q4XnDev_ + static_cast<size_t>(i) * downCols,
                                q4LoInjDev_ + static_cast<size_t>(i) * downRows,
                                downRows, downCols, downRowBytes, dBlocks,
                                q8k_, q8kBytes_);
                }
            }
            loStride = downRows;
        }
        ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            errMsg = std::string("qwen4HcMixBatchDev: down GEMM: ") +
                     cudaGetErrorString(ke);
            return false;
        }
        const auto hcDownEnd = stageTick();

        const float invHc = 1.0f / static_cast<float>(hc);
        kQwen4HcScaleSplit<<<nTok, 256, 0, g_stream>>>(
                q4LoInjDev_, loStride, q4LoDev_, q4InjectDev_, hcLR, hc,
                withInject ? hc : 0u, invHc);
        ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            errMsg = std::string("qwen4HcMixBatchDev: split kernel: ") +
                     cudaGetErrorString(ke);
            return false;
        }
        const auto hcSplitEnd = stageTick();

        auto ensureLoPad = [&](uint64_t needFloats) -> bool {
            if (q4LoPadDev_ != nullptr && q4LoPadCapF_ >= needFloats) return true;
            cudaError_t ce = cudaStreamSynchronize(g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: sync(pad): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            if (q4LoPadDev_) cudaFree(q4LoPadDev_);
            q4LoPadDev_ = nullptr;
            q4LoPadCapF_ = 0;
            ce = cudaMalloc(&q4LoPadDev_, needFloats * sizeof(float));
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: cudaMalloc(pad): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4LoPadCapF_ = needFloats;
            return true;
        };
        void *upDev = nullptr;
        const float *upX = q4LoDev_;
        uint32_t upColsRun = upCols;
        uint32_t upRowBytesRun = upRowBytes;
        const uint32_t ubs = ggmlBlockSize(upType);
        // The hcMix up projection is [8192 x hcLR] (hcLR=256) and is not a
        // multiple of the 512-column int8 tile, so launchQGemm falls back to
        // per-token GEMV (512 launches per call).  Pad both the weights and the
        // activation to 512 columns with zero columns and run the one tensor
        // core GEMM; the zero columns do not change the 8192 outputs.
        // int8Gemm already accepts k multiples of 128, so the native 256-column
        // up (the llama.cpp route) needs no padding now that launchQGemm's old
        // 512-column gate is relaxed.
        const uint32_t padCols = upCols;
        if (nTok >= 8u && padCols != upCols && int8GemmTypeUsable(upType)) {
            const uint32_t padRowBytes = static_cast<uint32_t>(
                    (static_cast<uint64_t>(padCols) / ubs) * ggmlTypeSize(upType));
            void *padW = nullptr;
            if (resolvePaddedCols(upType, upW, upRowBytes, upRows, upCols,
                                  padCols, &padW) &&
                ensureLoPad(static_cast<uint64_t>(nTok) * padCols)) {
                cudaError_t ce = cudaMemsetAsync(
                        q4LoPadDev_, 0,
                        static_cast<size_t>(nTok) * padCols * sizeof(float),
                        g_stream);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpy2DAsync(
                            q4LoPadDev_,
                            static_cast<size_t>(padCols) * sizeof(float),
                            q4LoDev_,
                            static_cast<size_t>(upCols) * sizeof(float),
                            static_cast<size_t>(upCols) * sizeof(float), nTok,
                            cudaMemcpyDeviceToDevice, g_stream);
                }
                if (ce == cudaSuccess) {
                    upDev = padW;
                    upX = q4LoPadDev_;
                    upColsRun = padCols;
                    upRowBytesRun = padRowBytes;
                }
            }
        }
        if (upDev == nullptr &&
            !resolveWeight(upType, upW, upRowBytes, upRows, upCols, &upDev)) {
            return false;
        }
        const uint32_t uBlocks =
                static_cast<uint32_t>((static_cast<uint64_t>(upColsRun) + ubs - 1) /
                                      ubs);
        const uint64_t upQ8kNeed =
                static_cast<uint64_t>(nTok) * uBlocks * kQ8K_STRIDE;
        if (!ensureQ8k(upQ8kNeed)) return false;
        if (!launchQGemm(static_cast<int>(upType), upDev, upX, q4GateDev_,
                         nTok, upRows, upColsRun, upRowBytesRun, uBlocks,
                         q8kBatch_, q8kBatchBytes_)) {
            for (uint32_t i = 0; i < nTok; ++i) {
                launchQGemv(static_cast<int>(upType), upDev,
                            upX + static_cast<size_t>(i) * upColsRun,
                            q4GateDev_ + static_cast<size_t>(i) * upRows,
                            upRows, upColsRun, upRowBytesRun, uBlocks, q8k_,
                            q8kBytes_);
            }
        }
        ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            errMsg = std::string("qwen4HcMixBatchDev: up GEMM: ") +
                     cudaGetErrorString(ke);
            return false;
        }
        const auto hcUpEnd = stageTick();

        const uint32_t mixTotal = nTok * hidden;
        const uint32_t gblocks = (mixTotal + 255u) / 256u;
        kQwen4HcGatedMean<<<gblocks, 256, 0, g_stream>>>(
                q4XnDev_, q4GateDev_, q4MixDev_, hc, hidden, mixTotal, invHc);
        ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            errMsg = std::string("qwen4HcMixBatchDev: mean kernel: ") +
                     cudaGetErrorString(ke);
            return false;
        }
        const auto hcMeanEnd = stageTick();

        const uint64_t mixBytes = static_cast<uint64_t>(mixTotal) * sizeof(float);
        const uint64_t injBytes =
                static_cast<uint64_t>(nTok) * hc * sizeof(float);
        if (hostMix != nullptr || hostInject != nullptr) {
            if (hostMix != nullptr &&
                !ensurePin(q4PinMix_, q4PinMixCap_, mixBytes)) {
                return false;
            }
            if (hostInject != nullptr &&
                !ensurePin(q4PinInj_, q4PinInjCap_, injBytes)) {
                return false;
            }
            e = cudaSuccess;
            if (hostMix != nullptr) {
                e = cudaMemcpyAsync(q4PinMix_, q4MixDev_, mixBytes,
                                    cudaMemcpyDeviceToHost, g_stream);
            }
            if (e == cudaSuccess && hostInject != nullptr) {
                e = cudaMemcpyAsync(q4PinInj_, q4InjectDev_, injBytes,
                                    cudaMemcpyDeviceToHost, g_stream);
            }
            if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: download: ") +
                         cudaGetErrorString(e);
                return false;
            }
            if (hostMix != nullptr) {
                std::memcpy(hostMix, q4PinMix_, mixBytes);
            }
            if (hostInject != nullptr) {
                std::memcpy(hostInject, q4PinInj_, injBytes);
            }
        }

        if (hostXnDump != nullptr) {
            e = cudaMemcpy(hostXnDump, q4XnDev_, hcDim * sizeof(float),
                           cudaMemcpyDeviceToHost);
            if (e == cudaSuccess) {
                e = cudaMemcpy(hostGateDump, q4GateDev_, hcDim * sizeof(float),
                               cudaMemcpyDeviceToHost);
            }
            if (e == cudaSuccess) {
                e = cudaMemcpy(hostLoInjDump, q4LoInjDev_,
                               static_cast<size_t>(hcLR + hc) * sizeof(float),
                               cudaMemcpyDeviceToHost);
            }
            if (e == cudaSuccess && withInject) {
                // The host dump captured loInj after the 1/hc scaling; match it.
                for (uint32_t i = 0; i < hcLR + hc; ++i) {
                    hostLoInjDump[i] *= invHc;
                }
            }
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4HcMixBatchDev: dump copy: ") +
                         cudaGetErrorString(e);
                return false;
            }
        }
        if (hcStageProf) {
            const auto hcEnd = std::chrono::steady_clock::now();
            const auto ms = [](const auto &a, const auto &b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "[qwen4] hcMix stage: norm=%.3f down=%.3f "
                         "split=%.3f up=%.3f mean=%.3f copy=%.3f ms\n",
                         ms(hcStage0, hcNormEnd), ms(hcNormEnd, hcDownEnd),
                         ms(hcDownEnd, hcSplitEnd), ms(hcSplitEnd, hcUpEnd),
                         ms(hcUpEnd, hcMeanEnd), ms(hcMeanEnd, hcEnd));
        }
        return true;
    }

    bool GPUModel::qwen4ShexpDownDev(uint32_t nTok, uint32_t hidden,
                                     uint32_t downType, const uint8_t *downW,
                                     uint32_t downRowBytes, uint32_t downRows,
                                     uint32_t downCols, const float *hostX,
                                     const float *hostSg, std::string &errMsg,
                                     const float *devX,
                                     const float *devGateInp) {
        if (nTok == 0 || hidden == 0 || downW == nullptr ||
            (hostX == nullptr && devX == nullptr) ||
            (hostSg == nullptr && devGateInp == nullptr) ||
            g_stream == nullptr) {
            errMsg = "qwen4ShexpDownDev: null buffer or empty shape";
            return false;
        }
        if (moeAccDev_ == nullptr || moeAccTok_ != nTok ||
            moeAccH_ != hidden) {
            errMsg = "qwen4ShexpDownDev: accumulator not reset";
            return false;
        }
        const uint64_t need =
                static_cast<uint64_t>(nTok) * hidden * sizeof(float);
        if (q4ShexpDev_ == nullptr || q4ShexpDevCap_ < need) {
            cudaStreamSynchronize(g_stream);
            if (q4ShexpDev_) cudaFree(q4ShexpDev_);
            q4ShexpDev_ = nullptr;
            q4ShexpDevCap_ = 0;
            cudaError_t ce = cudaMalloc(&q4ShexpDev_, need);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4ShexpDownDev: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4ShexpDevCap_ = need;
        }
        const uint64_t sgBytes =
                static_cast<uint64_t>(nTok) * sizeof(float);
        if (devGateInp == nullptr) {
            if (q4ShexpSgDev_ == nullptr || q4ShexpSgCap_ < sgBytes) {
                cudaStreamSynchronize(g_stream);
                if (q4ShexpSgDev_) cudaFree(q4ShexpSgDev_);
                q4ShexpSgDev_ = nullptr;
                q4ShexpSgCap_ = 0;
                cudaError_t ce = cudaMalloc(&q4ShexpSgDev_, sgBytes);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4ShexpDownDev: cudaMalloc(sg): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                q4ShexpSgCap_ = sgBytes;
            }
            if (q4ShexpPin_ == nullptr || q4ShexpPinCap_ < sgBytes) {
                cudaStreamSynchronize(g_stream);
                if (q4ShexpPin_) cudaFreeHost(q4ShexpPin_);
                q4ShexpPin_ = nullptr;
                q4ShexpPinCap_ = 0;
                cudaError_t ce = cudaHostAlloc(&q4ShexpPin_, sgBytes,
                                               cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4ShexpDownDev: cudaHostAlloc: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                q4ShexpPinCap_ = sgBytes;
            }
            std::memcpy(q4ShexpPin_, hostSg, sgBytes);
            cudaError_t ce = cudaMemcpyAsync(
                    q4ShexpSgDev_, q4ShexpPin_, sgBytes,
                    cudaMemcpyHostToDevice, g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4ShexpDownDev: sg upload: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        if (!gemmGrouped(downType, downW, downRowBytes, 0, downRows, downCols,
                         nTok, hostX, nullptr, errMsg, devX, q4ShexpDev_)) {
            return false;
        }
        const dim3 grid((hidden + 255u) / 256u, nTok);
        if (devGateInp != nullptr) {
            kQwen4ShexpGateAccum<<<grid, 256, 0, g_stream>>>(
                    static_cast<float *>(moeAccDev_), q4ShexpDev_, devGateInp,
                    hidden);
        } else {
            kQwen4ShexpAccum<<<grid, 256, 0, g_stream>>>(
                    static_cast<float *>(moeAccDev_), q4ShexpDev_,
                    q4ShexpSgDev_, hidden);
        }
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4ShexpDownDev: accum kernel: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    float *GPUModel::qwen4ShexpGateInpDev(uint32_t nTok, std::string &errMsg) {
        if (nTok == 0u) {
            errMsg = "qwen4ShexpGateInpDev: empty shape";
            return nullptr;
        }
        const uint64_t bytes = static_cast<uint64_t>(nTok) * sizeof(float);
        if (q4ShexpSgDev_ == nullptr || q4ShexpSgCap_ < bytes) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (q4ShexpSgDev_) cudaFree(q4ShexpSgDev_);
            q4ShexpSgDev_ = nullptr;
            q4ShexpSgCap_ = 0;
            cudaError_t ce = cudaMalloc(reinterpret_cast<void **>(&q4ShexpSgDev_),
                                        bytes);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4ShexpGateInpDev: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return nullptr;
            }
            q4ShexpSgCap_ = bytes;
        }
        return q4ShexpSgDev_;
    }

    bool GPUModel::qwen4FrontCombine(uint32_t nTok, uint32_t hc, uint32_t hidden,
                                     const float *hostBlock,
                                     std::string &errMsg,
                                     const float *devBlock) {
        if (q4FrontTok_ != nTok || q4FrontHc_ != hc || q4FrontH_ != hidden ||
            q4ResDev_ == nullptr || q4InjectDev_ == nullptr ||
            q4BlockDev_ == nullptr || g_stream == nullptr) {
            errMsg = "qwen4FrontCombine: front not initialized for shape";
            return false;
        }
        cudaError_t e = cudaSuccess;
        if (hostBlock != nullptr) {
            const uint64_t blockBytes =
                    static_cast<uint64_t>(nTok) * hidden * sizeof(float);
            if (q4PinBlock_ == nullptr || q4PinBlockCap_ < blockBytes) {
                errMsg = "qwen4FrontCombine: pinned staging too small";
                return false;
            }
            e = cudaStreamSynchronize(g_stream);
            if (e == cudaSuccess) {
                std::memcpy(q4PinBlock_, hostBlock, blockBytes);
                e = cudaMemcpyAsync(q4BlockDev_, q4PinBlock_, blockBytes,
                                    cudaMemcpyHostToDevice, g_stream);
            }
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4FrontCombine: upload: ") +
                         cudaGetErrorString(e);
                return false;
            }
        }
        const float *blockDev =
                devBlock != nullptr ? devBlock
                                    : static_cast<const float *>(q4BlockDev_);
        const uint32_t total = nTok * hc * hidden;
        const uint32_t blocks = (total + 255u) / 256u;
        kQwen4HcCombine<<<blocks, 256, 0, g_stream>>>(
                q4ResDev_, blockDev, q4InjectDev_, hc, hidden, total);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4FrontCombine: kernel: ") +
                     cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    float *GPUModel::qwen4GdnQkvDev(uint32_t nTok, uint32_t rows,
                                    std::string &errMsg) {
        if (nTok == 0 || rows == 0) {
            errMsg = "qwen4GdnQkvDev: empty shape";
            return nullptr;
        }
        const uint64_t bytes =
                static_cast<uint64_t>(nTok) * rows * sizeof(float);
        if (q4QkvDev_ == nullptr || q4QkvDevCap_ < bytes) {
            if (g_stream) cudaStreamSynchronize(g_stream);
            if (q4QkvDev_) cudaFree(q4QkvDev_);
            q4QkvDev_ = nullptr;
            q4QkvDevCap_ = 0;
            cudaError_t ce = cudaMalloc(&q4QkvDev_, bytes);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnQkvDev: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return nullptr;
            }
            q4QkvDevCap_ = bytes;
        }
        return static_cast<float *>(q4QkvDev_);
    }

    float *GPUModel::qwen4GdnBetaAlphaDev(uint32_t nTok, uint32_t rows,
                                          std::string &errMsg) {
        if (nTok == 0u || rows == 0u) {
            errMsg = "qwen4GdnBetaAlphaDev: empty shape";
            return nullptr;
        }
        const uint64_t bytes =
                static_cast<uint64_t>(nTok) * rows * sizeof(float);
        if (q4GdnBetaAlphaDev_ == nullptr || q4GdnBetaAlphaCap_ < bytes) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (q4GdnBetaAlphaDev_) cudaFree(q4GdnBetaAlphaDev_);
            q4GdnBetaAlphaDev_ = nullptr;
            q4GdnBetaAlphaCap_ = 0;
            cudaError_t ce = cudaMalloc(&q4GdnBetaAlphaDev_, bytes);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnBetaAlphaDev: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return nullptr;
            }
            q4GdnBetaAlphaCap_ = bytes;
        }
        return q4GdnBetaAlphaDev_;
    }

    bool GPUModel::qwen4GdnBetaDecayDev(
            uint32_t nTok, uint32_t nVHeads, const float *betaAlphaDev,
            const float *hostDtBias, const float *hostSsmA,
            std::string &errMsg, const float *&betaDev,
            const float *&decayDev, uint32_t betaAlphaStride) {
        if (nTok == 0u || nVHeads == 0u || betaAlphaDev == nullptr ||
            hostDtBias == nullptr || hostSsmA == nullptr ||
            g_stream == nullptr) {
            errMsg = "qwen4GdnBetaDecayDev: null buffer or empty shape";
            return false;
        }
        struct Q4BetaGpuScope {
            bool on = false;
            cudaStream_t s = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            double *acc = nullptr;
            Q4BetaGpuScope(bool enable, cudaStream_t stream, double *a)
                : on(enable), s(stream), acc(a) {
                if (on) {
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, s);
                }
            }
            ~Q4BetaGpuScope() {
                if (!on) return;
                if (cudaEventRecord(e1, s) == cudaSuccess &&
                    cudaEventSynchronize(e1) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess)
                        *acc += static_cast<double>(ms);
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
        } betaProf(std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr,
                   g_stream, &qwen4GdnBetaGpuMs_);
        const uint64_t bytes =
                static_cast<uint64_t>(nTok) * nVHeads * sizeof(float);
        auto ensureOut = [&](float *&p, uint64_t &cap) -> bool {
            if (p != nullptr && cap >= bytes) return true;
            cudaStreamSynchronize(g_stream);
            if (p != nullptr) cudaFree(p);
            p = nullptr;
            cap = 0;
            cudaError_t ce = cudaMalloc(&p, bytes);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnBetaDecayDev: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            cap = bytes;
            return true;
        };
        if (!ensureOut(q4GdnBetaDev_, q4GdnBetaCap_) ||
            !ensureOut(q4GdnDecayDev_, q4GdnDecayCap_)) {
            return false;
        }
        auto resolveSmall = [&](std::unordered_map<uint64_t, void *> &cache,
                                const float *host, uint64_t n) -> void * {
            const uint64_t key = reinterpret_cast<uint64_t>(host) ^
                                 (n << 1) ^ 0x243F6A8885A308D3ull;
            auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            void *dev = nullptr;
            cudaError_t ce = cudaMalloc(&dev, n * sizeof(float));
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(dev, host, n * sizeof(float),
                                     cudaMemcpyHostToDevice, g_stream);
            }
            if (ce != cudaSuccess) {
                if (dev != nullptr) cudaFree(dev);
                errMsg = std::string("qwen4GdnBetaDecayDev: small upload: ") +
                         cudaGetErrorString(ce);
                return nullptr;
            }
            cache[key] = dev;
            return dev;
        };
        void *dtBiasDev =
                resolveSmall(q4GdnDtBiasW_, hostDtBias, nVHeads);
        void *ssmADev = resolveSmall(q4GdnSsmAW_, hostSsmA, nVHeads);
        if (dtBiasDev == nullptr || ssmADev == nullptr) return false;
        const uint32_t total = nTok * nVHeads;
        const uint32_t blocks = (total + 255u) / 256u;
        kQwen4GdnBetaDecay<<<blocks, 256, 0, g_stream>>>(
                betaAlphaDev, static_cast<const float *>(dtBiasDev),
                static_cast<const float *>(ssmADev), q4GdnBetaDev_,
                q4GdnDecayDev_, nTok, nVHeads, betaAlphaStride);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4GdnBetaDecayDev: kernel: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        betaDev = q4GdnBetaDev_;
        decayDev = q4GdnDecayDev_;
        return true;
    }

    bool GPUModel::qwen4GdnFrontDev(
            uint32_t nTok, uint32_t nVHeads, uint32_t nKHeads, uint32_t headV,
            uint32_t convChannels, uint32_t convKernel, const float *qkvzDev,
            uint32_t qkvzStride, const float *hostConvW,
            const float *hostConvState, float *hostConvStateOut,
            const float *hostBeta, const float *hostDecay, float *hostState,
            const float *hostNormW, float eps, float *devState,
            const float *devConvState, float *devConvStateOut, float *hostPin,
            float *&gatedDevOut, std::string &errMsg, const float *devBeta,
            const float *devDecayLog) {
        const uint64_t valueDim = static_cast<uint64_t>(nVHeads) * headV;
        const bool devAcc = devState != nullptr &&
                            devConvState != nullptr &&
                            devConvStateOut != nullptr && hostPin != nullptr;
        const bool hostAcc = hostConvState != nullptr &&
                             hostConvStateOut != nullptr &&
                             hostState != nullptr;
        const bool haveDevBeta = devBeta != nullptr && devDecayLog != nullptr;
        const bool haveHostBeta = hostBeta != nullptr && hostDecay != nullptr;
        if (nTok == 0 || nVHeads == 0 || nKHeads == 0 || headV == 0 ||
            headV > 128u || (headV & 3u) != 0u || convChannels == 0 ||
            convKernel == 0 || qkvzDev == nullptr || hostConvW == nullptr ||
            (!haveDevBeta && !haveHostBeta) ||
            (hostAcc && !haveHostBeta) ||
            (devBeta != nullptr) != (devDecayLog != nullptr) ||
            hostNormW == nullptr || g_stream == nullptr ||
            qkvzStride < convChannels ||
            convChannels != 2u * nKHeads * headV + nVHeads * headV ||
            devAcc == hostAcc) {
            errMsg = "qwen4GdnFrontDev: null buffer or unsupported shape";
            return false;
        }
        struct Q4GdnProfScope {
            bool on = false;
            cudaStream_t s = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            double *acc = nullptr;
            Q4GdnProfScope(bool enable, cudaStream_t stream, double *a)
                : on(enable), s(stream), acc(a) {
                if (on) {
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, s);
                }
            }
            ~Q4GdnProfScope() {
                if (!on) return;
                if (cudaEventRecord(e1, s) == cudaSuccess &&
                    cudaEventSynchronize(e1) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess)
                        *acc += static_cast<double>(ms);
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
        } gdnProf(std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr &&
                          nTok == 1u,
                  g_stream, &qwen4GdnFrontGpuMs_);
        const uint32_t convHist = convKernel - 1u;
        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        const uint64_t betaBytes =
                static_cast<uint64_t>(nTok) * nVHeads * sizeof(float);
        const uint64_t histBytes =
                static_cast<uint64_t>(convHist) * convChannels * sizeof(float);
        const uint64_t normBytes =
                static_cast<uint64_t>(headV) * sizeof(float);
        const uint64_t stateBytes = valueDim * headV * sizeof(float);
        const uint64_t convOutBytes =
                static_cast<uint64_t>(nTok) * convChannels * sizeof(float);
        const uint64_t qBytes =
                static_cast<uint64_t>(nTok) * valueDim * sizeof(float);
        // Small inputs packed contiguously and uploaded in ONE async copy.
        const uint64_t offBeta = 0;
        const uint64_t offDecay = align256(offBeta + betaBytes);
        const uint64_t offHist = align256(offDecay + betaBytes);
        const uint64_t offNorm = align256(offHist + histBytes);
        const uint64_t offState = align256(offNorm + normBytes);
        const uint64_t pinInTotal = align256(offState + stateBytes);
        // Arena layout: small inputs first (same offsets), then the big
        // device-only intermediates.
        const uint64_t offConvOut = pinInTotal;
        const uint64_t offQ = align256(offConvOut + convOutBytes);
        const uint64_t offK = align256(offQ + qBytes);
        const uint64_t offV = align256(offK + qBytes);
        const uint64_t offRecOut = align256(offV + qBytes);
        const uint64_t offGated = align256(offRecOut + qBytes);
        const uint64_t offDecayExp = align256(offGated + qBytes);
        const uint64_t offHistOut = align256(offDecayExp + betaBytes);
        const uint64_t devTotal = align256(offHistOut + histBytes);
        if (q4GdnFrontDev_ == nullptr || q4GdnFrontCap_ < devTotal) {
            cudaStreamSynchronize(g_stream);
            if (q4GdnFrontDev_) cudaFree(q4GdnFrontDev_);
            q4GdnFrontDev_ = nullptr;
            q4GdnFrontCap_ = 0;
            cudaError_t ce = cudaMalloc(&q4GdnFrontDev_, devTotal);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnFrontDev: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4GdnFrontCap_ = devTotal;
        }
        auto ensurePin = [&](void *&p, uint64_t &cap, uint64_t bytes) -> bool {
            if (p != nullptr && cap >= bytes) return true;
            if (p != nullptr) {
                cudaStreamSynchronize(g_stream);
                cudaFreeHost(p);
                p = nullptr;
                cap = 0;
            }
            cudaError_t ce = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnFrontDev: cudaHostAlloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            cap = bytes;
            return true;
        };
        const uint64_t offPinOutState = align256(histBytes);
        const uint64_t pinOutTotal = align256(offPinOutState + stateBytes);
        if (!devAcc &&
            (!ensurePin(q4GdnFrontPinIn_, q4GdnFrontPinInCap_, pinInTotal) ||
             !ensurePin(q4GdnFrontPinOut_, q4GdnFrontPinOutCap_,
                        pinOutTotal))) {
            return false;
        }
        // Conv weight: resident on device, keyed by host pointer + shape.
        const uint64_t convWBytes =
                static_cast<uint64_t>(convChannels) * convKernel * sizeof(float);
        const uint64_t convKey =
                reinterpret_cast<uint64_t>(hostConvW) ^
                (convWBytes << 1) ^
                (static_cast<uint64_t>(convChannels) << 32) ^ convKernel ^
                0x6A09E667F3BCC909ull;
        void *convWDev = nullptr;
        auto cwIt = q4ConvW_.find(convKey);
        if (cwIt != q4ConvW_.end()) {
            convWDev = cwIt->second;
        } else {
            cudaError_t ce = cudaMalloc(&convWDev, convWBytes);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(convWDev, hostConvW, convWBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            }
            if (ce != cudaSuccess) {
                if (convWDev) cudaFree(convWDev);
                errMsg = std::string("qwen4GdnFrontDev: conv weight upload: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4ConvW_[convKey] = convWDev;
        }
        // Norm gamma: keep each layer's copy resident, keyed by host pointer
        // and byte size, instead of packing it into the per-layer pin and
        // uploading it on every token.
        const uint64_t normKey =
                reinterpret_cast<uint64_t>(hostNormW) ^
                (normBytes << 1) ^ 0x6A09E667F3BCC90Bull;
        void *normDev = nullptr;
        auto nwIt = q4GdnNormW_.find(normKey);
        if (nwIt != q4GdnNormW_.end()) {
            normDev = nwIt->second;
        } else {
            cudaError_t ce = cudaMalloc(&normDev, normBytes);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(normDev, hostNormW, normBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            }
            if (ce != cudaSuccess) {
                if (normDev) cudaFree(normDev);
                errMsg = std::string("qwen4GdnFrontDev: norm upload: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4GdnNormW_[normKey] = normDev;
        }
        uint8_t *dev = reinterpret_cast<uint8_t *>(q4GdnFrontDev_);
        cudaError_t ce = cudaSuccess;
        if (devAcc) {
            float *hp = hostPin;
            const uint32_t betaFloats = nTok * nVHeads;
            if (!haveDevBeta) {
                std::memcpy(hp, hostBeta, betaBytes);
                std::memcpy(hp + betaFloats, hostDecay, betaBytes);
                ce = cudaMemcpyAsync(dev + offBeta, hp, betaBytes,
                                     cudaMemcpyHostToDevice, g_stream);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(dev + offDecay, hp + betaFloats,
                                         betaBytes, cudaMemcpyHostToDevice,
                                         g_stream);
                }
            }
        } else {
            uint8_t *pinIn =
                    reinterpret_cast<uint8_t *>(q4GdnFrontPinIn_);
            std::memcpy(pinIn + offBeta, hostBeta, betaBytes);
            std::memcpy(pinIn + offDecay, hostDecay, betaBytes);
            std::memcpy(pinIn + offHist, hostConvState, histBytes);
            std::memcpy(pinIn + offNorm, hostNormW, normBytes);
            std::memcpy(pinIn + offState, hostState, stateBytes);
            ce = cudaMemcpyAsync(dev + offBeta, pinIn, pinInTotal,
                                 cudaMemcpyHostToDevice, g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4GdnFrontDev: input upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        const float *dBeta = haveDevBeta
                                     ? devBeta
                                     : reinterpret_cast<const float *>(dev + offBeta);
        const float *dDecayLog = haveDevBeta
                                         ? devDecayLog
                                         : reinterpret_cast<const float *>(dev + offDecay);
        const float *dHist =
                devAcc ? devConvState
                       : reinterpret_cast<const float *>(dev + offHist);
        const float *dNorm =
                devAcc ? static_cast<const float *>(normDev)
                       : reinterpret_cast<const float *>(dev + offNorm);
        float *dState = devAcc ? devState
                               : reinterpret_cast<float *>(dev + offState);
        float *dConvOut = reinterpret_cast<float *>(dev + offConvOut);
        float *dQ = reinterpret_cast<float *>(dev + offQ);
        float *dK = reinterpret_cast<float *>(dev + offK);
        float *dV = reinterpret_cast<float *>(dev + offV);
        float *dRecOut = reinterpret_cast<float *>(dev + offRecOut);
        float *dGated = reinterpret_cast<float *>(dev + offGated);
        float *dDecayExp = reinterpret_cast<float *>(dev + offDecayExp);
        const uint64_t convThreads =
                static_cast<uint64_t>(nTok) * convChannels;
        const uint32_t convBlocks =
                static_cast<uint32_t>((convThreads + 255u) / 256u);
        kQwen4GdnConvSilu<<<convBlocks, 256, 0, g_stream>>>(
                qkvzDev, qkvzStride, dHist,
                static_cast<const float *>(convWDev), dConvOut, nTok,
                convChannels, convKernel, convHist);
        if (nTok > 1u) {
            kQwen4GdnNormL2<<<nTok, 256, 2u * nVHeads * sizeof(float),
                              g_stream>>>(
                    dConvOut, dQ, dK, dV, nTok, nVHeads, nKHeads, headV,
                    convChannels, eps);
        } else {
            kQwen4GdnNormL2Heads<<<nTok * nVHeads, headV, 0, g_stream>>>(
                    dConvOut, dQ, dK, dV, nTok, nVHeads, nKHeads, headV,
                    convChannels, eps);
        }
        const uint32_t decN = nTok * nVHeads;
        kQwen4GdnDecay<<<(decN + 255u) / 256u, 256, 0, g_stream>>>(
                dDecayLog, dDecayExp, decN);
        const float gdnScale = 1.0f / std::sqrt(static_cast<float>(headV));
        // qwen35 shared-memory row scan: fp32 reference-order dot, 32 rows
        // per block, state resident in shared memory.  It needs the same
        // headV/headK=128 geometry as the qwen35 GDN; other shapes keep the
        // exact double-double qwen4 recurrence.
        if (headV == 128u) {
            static const bool q4GdnWarp = [] {
                const char *e = std::getenv("TINYCODER_QWEN4_GDN_WARP");
                return e == nullptr || e[0] != '0';
            }();
            if (q4GdnWarp) {
                // Batch prefill uses the 8-lane-per-row scan: 4 rows per warp,
                // 16 rows per block, and 3 shuffles per dot instead of 5.  The
                // token decode (nTok=1) keeps the 32-lane row-per-warp scan
                // with the larger grid; both are deterministic fp32
                // reassociations of the same recurrence and are covered by the
                // qwen4 short gate and the two-card parity gate.
                if (nTok > 1u) {
                    kQ35GdnWarpScan8<128, 4u>
                            <<<nVHeads * 8u, 128, 0, g_stream>>>(
                                    dQ, dK, dV, dBeta, dDecayLog, dState,
                                    dRecOut, nVHeads, nVHeads * headV, nTok,
                                    gdnScale);
                } else {
                    kQ35GdnWarpScan<128, 4u, 1u, true, false, 8u>
                            <<<nVHeads * 32u, 128, 0, g_stream>>>(
                                    dQ, dK, dV, dBeta, dDecayLog, dState,
                                    dRecOut, nVHeads, nVHeads * headV, nTok,
                                    gdnScale);
                }
            } else {
                static const bool q4GdnSmemOk = [] {
                    cudaError_t e = cudaFuncSetAttribute(
                            kQ35GdnScanSmem<128, 32>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(128u * 32u * sizeof(float)));
                    if (e != cudaSuccess) (void) cudaGetLastError();
                    return e == cudaSuccess;
                }();
                if (q4GdnSmemOk) {
                    kQ35GdnScanSmem<128, 32>
                            <<<nVHeads * 4u, 32,
                               128u * 32u * sizeof(float), g_stream>>>(
                                    dQ, dK, dV, dBeta, dDecayLog, dState,
                                    dRecOut, nVHeads, nVHeads * headV, nTok,
                                    gdnScale);
                } else {
                    kQ35GdnScanExact<128><<<nVHeads * 32u, 128, 0, g_stream>>>(
                            dQ, dK, dV, dBeta, dDecayLog, dState, dRecOut,
                            nVHeads, nVHeads * headV, nTok, gdnScale);
                }
            }
        } else {
            const uint32_t nBlkPerHead = (headV + 3u) / 4u;
            const uint32_t recGrid = nVHeads * nBlkPerHead;
            kQwen4GdnRecurrence<<<recGrid, 128, 0, g_stream>>>(
                    dQ, dK, dV, dBeta, dDecayExp, dState, dRecOut, nVHeads,
                    headV, nTok, gdnScale);
        }
        kQwen4GdnNormGate<<<decN, 128, 0, g_stream>>>(
                dRecOut, qkvzDev, dNorm, dGated, nTok, nVHeads, headV,
                qkvzStride, convChannels, 1e-6f);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4GdnFrontDev: kernel launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        if (devAcc) {
            for (uint32_t r = 0; r < convHist; ++r) {
                const uint32_t idx = nTok + r;
                const float *srcDev =
                        idx < convHist
                                ? dHist + static_cast<size_t>(idx) *
                                                  convChannels
                                : qkvzDev +
                                          static_cast<size_t>(idx - convHist) *
                                                  qkvzStride;
                ce = cudaMemcpyAsync(devConvStateOut +
                                             static_cast<size_t>(r) *
                                                     convChannels,
                                     srcDev,
                                     static_cast<size_t>(convChannels) *
                                             sizeof(float),
                                     cudaMemcpyDeviceToDevice, g_stream);
                if (ce != cudaSuccess) break;
            }
            if (ce != cudaSuccess) {
                errMsg = std::string(
                                 "qwen4GdnFrontDev: conv history device copy: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        } else {
            uint8_t *pinOut =
                    reinterpret_cast<uint8_t *>(q4GdnFrontPinOut_);
            ce = cudaMemcpyAsync(pinOut + offPinOutState, dState, stateBytes,
                                 cudaMemcpyDeviceToHost, g_stream);
            if (ce == cudaSuccess) {
                for (uint32_t r = 0; r < convHist; ++r) {
                    const uint32_t idx = nTok + r;
                    const float *srcDev =
                            idx < convHist
                                    ? dHist + static_cast<size_t>(idx) *
                                                      convChannels
                                    : qkvzDev +
                                              static_cast<size_t>(idx - convHist) *
                                                      qkvzStride;
                    ce = cudaMemcpyAsync(pinOut +
                                                 static_cast<size_t>(r) *
                                                         convChannels *
                                                         sizeof(float),
                                         srcDev,
                                         static_cast<size_t>(convChannels) *
                                                 sizeof(float),
                                         cudaMemcpyDeviceToHost, g_stream);
                    if (ce != cudaSuccess) break;
                }
            }
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnFrontDev: state download: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            std::memcpy(hostState, pinOut + offPinOutState, stateBytes);
            std::memcpy(hostConvStateOut, pinOut, histBytes);
        }
        gatedDevOut = dGated;
        return true;
    }

    bool GPUModel::qwen4GdnRecurrenceDev(
            uint32_t nTok, uint32_t nVHeads, uint32_t headV,
            const float *hostQ, const float *hostK, const float *hostV,
            const float *hostQkvz, uint32_t zStride, uint32_t zOffset,
            const float *hostBeta, const float *hostDecay, float *hostState,
            const float *hostNormW, float *hostGated, std::string &errMsg) {
        const uint64_t valueDim64 = static_cast<uint64_t>(nVHeads) * headV;
        if (nTok == 0 || nVHeads == 0 || headV == 0 || headV > 128u ||
            (headV & 3u) != 0u || hostQ == nullptr || hostK == nullptr ||
            hostV == nullptr || hostQkvz == nullptr || hostBeta == nullptr ||
            hostDecay == nullptr || hostState == nullptr ||
            hostNormW == nullptr || hostGated == nullptr ||
            static_cast<uint64_t>(zStride) <
                    static_cast<uint64_t>(zOffset) + valueDim64) {
            errMsg = "qwen4GdnRecurrenceDev: null buffer or unsupported shape";
            return false;
        }
        if (g_stream == nullptr) {
            cudaError_t ce = cudaStreamCreate(&g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnRecurrenceDev: stream: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        const uint64_t qBytes =
                static_cast<uint64_t>(nTok) * valueDim64 * sizeof(float);
        const uint64_t zBytes = qBytes;
        const uint64_t betaBytes =
                static_cast<uint64_t>(nTok) * nVHeads * sizeof(float);
        const uint64_t stateBytes = valueDim64 * headV * sizeof(float);
        const uint64_t normBytes =
                static_cast<uint64_t>(headV) * sizeof(float);
        // The q/k/v and gated output buffers are page-locked in the caller, so
        // they go straight to/from the device (no host staging memcpy); only
        // the strided z slices, beta/decay, state and norm weight are packed
        // into the pinned staging buffer.
        const uint64_t offQ = 0;
        const uint64_t offK = align256(offQ + qBytes);
        const uint64_t offV = align256(offK + qBytes);
        const uint64_t offPinZ = 0;
        const uint64_t offPinBeta = align256(offPinZ + zBytes);
        const uint64_t offPinDecay = align256(offPinBeta + betaBytes);
        const uint64_t offPinState = align256(offPinDecay + betaBytes);
        const uint64_t offPinNorm = align256(offPinState + stateBytes);
        const uint64_t pinInTotal = align256(offPinNorm + normBytes);
        const uint64_t offDSmall = align256(offV + qBytes);
        const uint64_t offQkvz = offDSmall + offPinZ;
        const uint64_t offBeta = offDSmall + offPinBeta;
        const uint64_t offDecay = offDSmall + offPinDecay;
        const uint64_t offState = offDSmall + offPinState;
        const uint64_t offNorm = offDSmall + offPinNorm;
        const uint64_t offDDecayExp = align256(offDSmall + pinInTotal);
        const uint64_t offDRecOut = align256(offDDecayExp + betaBytes);
        const uint64_t offDGated = align256(offDRecOut + qBytes);
        const uint64_t devTotal = align256(offDGated + qBytes);
        const uint64_t outTotal = align256(stateBytes);

        if (q4GdnDevCap_ < devTotal) {
            cudaStreamSynchronize(g_stream);
            if (q4GdnDev_) cudaFree(q4GdnDev_);
            q4GdnDev_ = nullptr;
            q4GdnDevCap_ = 0;
            cudaError_t ce = cudaMalloc(&q4GdnDev_, devTotal);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnRecurrenceDev: cudaMalloc: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4GdnDevCap_ = devTotal;
        }
        if (q4GdnPinInCap_ < pinInTotal) {
            cudaStreamSynchronize(g_stream);
            if (q4GdnPinIn_) cudaFreeHost(q4GdnPinIn_);
            q4GdnPinIn_ = nullptr;
            q4GdnPinInCap_ = 0;
            cudaError_t ce =
                    cudaHostAlloc(&q4GdnPinIn_, pinInTotal, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnRecurrenceDev: cudaHostAlloc(in): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4GdnPinInCap_ = pinInTotal;
        }
        if (q4GdnPinOutCap_ < outTotal) {
            cudaStreamSynchronize(g_stream);
            if (q4GdnPinOut_) cudaFreeHost(q4GdnPinOut_);
            q4GdnPinOut_ = nullptr;
            q4GdnPinOutCap_ = 0;
            cudaError_t ce =
                    cudaHostAlloc(&q4GdnPinOut_, outTotal, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg =
                        std::string("qwen4GdnRecurrenceDev: cudaHostAlloc(out): ") +
                        cudaGetErrorString(ce);
                return false;
            }
            q4GdnPinOutCap_ = outTotal;
        }

        uint8_t *pinIn = reinterpret_cast<uint8_t *>(q4GdnPinIn_);
        // qkvzAll is [nTok][zStride] with the z gate at zOffset; pack only the
        // z slices instead of shipping the whole [q|k|v|z] projection buffer.
        for (uint32_t t = 0; t < nTok; ++t) {
            std::memcpy(pinIn + offPinZ +
                                static_cast<size_t>(t) * valueDim64 * sizeof(float),
                        hostQkvz + static_cast<size_t>(t) * zStride + zOffset,
                        valueDim64 * sizeof(float));
        }
        std::memcpy(pinIn + offPinBeta, hostBeta, betaBytes);
        std::memcpy(pinIn + offPinDecay, hostDecay, betaBytes);
        std::memcpy(pinIn + offPinState, hostState, stateBytes);
        std::memcpy(pinIn + offPinNorm, hostNormW, normBytes);

        uint8_t *dev = reinterpret_cast<uint8_t *>(q4GdnDev_);
        cudaError_t e = cudaMemcpyAsync(dev + offQ, hostQ, qBytes,
                                        cudaMemcpyHostToDevice, g_stream);
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(dev + offK, hostK, qBytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(dev + offV, hostV, qBytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(dev + offDSmall, pinIn, pinInTotal,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4GdnRecurrenceDev: upload: ") +
                     cudaGetErrorString(e);
            return false;
        }
        const float *dQ = reinterpret_cast<const float *>(dev + offQ);
        const float *dK = reinterpret_cast<const float *>(dev + offK);
        const float *dV = reinterpret_cast<const float *>(dev + offV);
        const float *dQkvz = reinterpret_cast<const float *>(dev + offQkvz);
        const float *dBeta = reinterpret_cast<const float *>(dev + offBeta);
        const float *dDecayLog = reinterpret_cast<const float *>(dev + offDecay);
        float *dState = reinterpret_cast<float *>(dev + offState);
        const float *dNorm = reinterpret_cast<const float *>(dev + offNorm);
        float *dDecayExp = reinterpret_cast<float *>(dev + offDDecayExp);
        float *dRecOut = reinterpret_cast<float *>(dev + offDRecOut);
        float *dGated = reinterpret_cast<float *>(dev + offDGated);

        const uint32_t decN = nTok * nVHeads;
        kQwen4GdnDecay<<<(decN + 255u) / 256u, 256, 0, g_stream>>>(
                dDecayLog, dDecayExp, decN);
        const uint32_t nBlkPerHead = (headV + 3u) / 4u;
        const uint32_t recGrid = nVHeads * nBlkPerHead;
        const float gdnScale =
                1.0f / std::sqrt(static_cast<float>(headV));
        kQwen4GdnRecurrence<<<recGrid, 128, 0, g_stream>>>(
                dQ, dK, dV, dBeta, dDecayExp, dState, dRecOut, nVHeads,
                headV, nTok, gdnScale);
        kQwen4GdnNormGate<<<decN, 128, 0, g_stream>>>(
                dRecOut, dQkvz, dNorm, dGated, nTok, nVHeads, headV,
                static_cast<uint32_t>(valueDim64), 0u, 1e-6f);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4GdnRecurrenceDev: kernel launch: ") +
                     cudaGetErrorString(e);
            return false;
        }
        uint8_t *pinOut = reinterpret_cast<uint8_t *>(q4GdnPinOut_);
        e = cudaMemcpyAsync(hostGated, dGated, qBytes, cudaMemcpyDeviceToHost,
                            g_stream);
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(pinOut, dState, stateBytes,
                                cudaMemcpyDeviceToHost, g_stream);
        }
        if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4GdnRecurrenceDev: download: ") +
                     cudaGetErrorString(e);
            return false;
        }
        std::memcpy(hostState, pinOut, stateBytes);
        return true;
    }
}// namespace tinycoder::gpu

#endif// USE_CUDA
