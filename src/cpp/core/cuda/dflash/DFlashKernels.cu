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

#include "gpu/DFlashKernels.hpp"

#include <cuda_fp16.h>
#include <climits>
#include <cmath>
#include <cuda_runtime.h>

#include "IModelLoader.hpp"

namespace tinycoder::dflash {

    namespace {

        __global__ void kEmbedRawQ4K(const uint8_t *__restrict__ embed,
                                     const int32_t *__restrict__ ids,
                                     float *__restrict__ out, uint32_t n,
                                     uint32_t hidden, uint32_t vocab,
                                     uint32_t blocksPerRow) {
            const uint32_t row = blockIdx.x;
            if (row >= n) return;
            const int32_t token = ids[row];
            if (token < 0 || static_cast<uint32_t>(token) >= vocab) return;
            const uint8_t *rp = embed + static_cast<size_t>(token) * blocksPerRow * 144u;
            float *o = out + static_cast<size_t>(row) * hidden;
            for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
                const uint32_t b = i / 256u;
                const uint32_t l = i & 255u;
                const uint32_t g = l >> 6u;
                const uint32_t sub = (l >> 5u) & 1u;
                const uint32_t byteInGroup = l & 31u;
                const uint8_t *blk = rp + static_cast<size_t>(b) * 144u;
                const float d =
                        __half2float(*reinterpret_cast<const __half *>(blk));
                const float dmin =
                        __half2float(*reinterpret_cast<const __half *>(blk + 2));
                const uint8_t *q = blk + 4;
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
                o[i] = fmaf(d * static_cast<float>(sc), static_cast<float>(code),
                            -dmin * static_cast<float>(mn));
            }
        }

    }// namespace

    namespace {

        __global__ void kRmsNormRows(const float *__restrict__ x,
                                     const float *__restrict__ weight,
                                     float *__restrict__ out, uint32_t rows,
                                     uint32_t cols, float eps) {
            const uint32_t row = blockIdx.x;
            if (row >= rows) return;
            const float *xr = x + static_cast<size_t>(row) * cols;
            float *o = out + static_cast<size_t>(row) * cols;
            __shared__ float red[256];
            float sum = 0.0f;
            for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
                const float v = xr[i];
                sum += v * v;
            }
            red[threadIdx.x] = sum;
            __syncthreads();
            for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
                __syncthreads();
            }
            const float rms = rsqrtf(red[0] / static_cast<float>(cols) + eps);
            for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
                o[i] = xr[i] * rms * weight[i];
            }
        }

        __global__ void kRmsNormHeads(const float *__restrict__ x,
                                      const float *__restrict__ weight,
                                      float *__restrict__ out, uint32_t rows,
                                      uint32_t heads, uint32_t headDim, float eps) {
            const uint32_t row = blockIdx.x / heads;
            const uint32_t head = blockIdx.x % heads;
            if (row >= rows) return;
            const size_t base =
                    (static_cast<size_t>(row) * heads + head) * headDim;
            const float *xr = x + base;
            float *o = out + base;
            __shared__ float red[128];
            float sum = 0.0f;
            for (uint32_t d = threadIdx.x; d < headDim; d += blockDim.x) {
                const float v = xr[d];
                sum += v * v;
            }
            red[threadIdx.x] = sum;
            __syncthreads();
            for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
                __syncthreads();
            }
            const float rms = rsqrtf(red[0] / static_cast<float>(headDim) + eps);
            for (uint32_t d = threadIdx.x; d < headDim; d += blockDim.x) {
                o[d] = xr[d] * rms * weight[d];
            }
        }

        __global__ void kRopeHeads(const float *__restrict__ x,
                                   float *__restrict__ out, uint32_t rows,
                                   uint32_t heads, uint32_t headDim,
                                   uint32_t posBase, float ropeTheta) {
            const uint32_t row = blockIdx.x / heads;
            const uint32_t head = blockIdx.x % heads;
            if (row >= rows) return;
            const uint32_t pos = posBase + row;
            const uint32_t pairs = headDim / 2u;
            const size_t base =
                    (static_cast<size_t>(row) * heads + head) * headDim;
            const float *in = x + base;
            float *o = out + base;
            for (uint32_t j = threadIdx.x; j < pairs; j += blockDim.x) {
                const float theta = powf(ropeTheta,
                                         -2.0f * static_cast<float>(j) /
                                                 static_cast<float>(headDim));
                const float angle = static_cast<float>(pos) * theta;
                float sn = 0.0f, cs = 0.0f;
                sincosf(angle, &sn, &cs);
                const float x0 = in[2u * j];
                const float x1 = in[2u * j + 1u];
                o[2u * j] = x0 * cs - x1 * sn;
                o[2u * j + 1u] = x0 * sn + x1 * cs;
            }
        }

        __global__ void kRingStore(const float *__restrict__ k,
                                   const float *__restrict__ v,
                                   __half *__restrict__ ringK,
                                   __half *__restrict__ ringV,
                                   uint32_t layer, uint32_t rows,
                                   uint32_t posBase, uint32_t heads,
                                   uint32_t headDim, uint32_t ringPositions) {
            const uint32_t row = blockIdx.x / heads;
            const uint32_t head = blockIdx.x % heads;
            if (row >= rows) return;
            const uint32_t pos = (posBase + row) % ringPositions;
            const size_t dst =
                    ((static_cast<size_t>(layer) * heads + head) * ringPositions +
                     pos) *
                    headDim;
            const size_t src =
                    (static_cast<size_t>(row) * heads + head) * headDim;
            for (uint32_t d = threadIdx.x; d < headDim; d += blockDim.x) {
                ringK[dst + d] = __float2half(k[src + d]);
                ringV[dst + d] = __float2half(v[src + d]);
            }
        }

        __global__ void kDraftAttention(const float *__restrict__ q,
                                        const float *__restrict__ kBlock,
                                        const float *__restrict__ vBlock,
                                        const __half *__restrict__ ringK,
                                        const __half *__restrict__ ringV,
                                        float *__restrict__ out, uint32_t rows,
                                        uint32_t nQ, uint32_t nKV,
                                        uint32_t contextEnd, uint32_t window,
                                        uint32_t ringPositions, float scale) {
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
            const uint32_t warps = blockDim.x >> 5u;
            const uint32_t widx = blockIdx.x * warps + warp;
            if (widx >= rows * nQ) return;
            const uint32_t row = widx / nQ;
            const uint32_t qh = widx % nQ;
            const uint32_t qHeadsPerKV = nQ / nKV;
            const uint32_t kvh = qh / qHeadsPerKV;
            const float *qRow = q + (static_cast<size_t>(row) * nQ + qh) * 128u;
            float qv[4];
            for (uint32_t k = 0; k < 4u; ++k) qv[k] = qRow[lane + 32u * k];
            float m = -1.0e30f;
            float l = 0.0f;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            auto attend = [&](const __half *kh, const __half *vh, const float *kf,
                              const float *vf) {
                float dot = 0.0f;
                float vv[4];
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t d = lane + 32u * k;
                    const float kv = kh != nullptr ? __half2float(kh[d]) : kf[d];
                    vv[k] = vh != nullptr ? __half2float(vh[d]) : vf[d];
                    dot += qv[k] * kv;
                }
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                const float score = dot * scale;
                const float newM = fmaxf(m, score);
                const float alpha = expf(m - newM);
                const float beta = expf(score - newM);
                l = l * alpha + beta;
                for (uint32_t k = 0; k < 4u; ++k) {
                    acc[k] = acc[k] * alpha + beta * vv[k];
                }
                m = newM;
            };
            const uint32_t p1 = contextEnd + row;
            const uint32_t start = (p1 >= window) ? (p1 - window + 1u) : 0u;
            for (uint32_t p0 = start; p0 < contextEnd; ++p0) {
                const uint32_t slot = p0 % ringPositions;
                const __half *kh =
                        ringK + (static_cast<size_t>(kvh) * ringPositions + slot) * 128u;
                const __half *vh =
                        ringV + (static_cast<size_t>(kvh) * ringPositions + slot) * 128u;
                attend(kh, vh, nullptr, nullptr);
            }
            for (uint32_t b = 0; b < rows; ++b) {
                const float *kf = kBlock +
                                  (static_cast<size_t>(b) * nKV + kvh) * 128u;
                const float *vf = vBlock +
                                  (static_cast<size_t>(b) * nKV + kvh) * 128u;
                attend(nullptr, nullptr, kf, vf);
            }
            float *o = out + (static_cast<size_t>(row) * nQ + qh) * 128u;
            const float inv = 1.0f / l;
            for (uint32_t k = 0; k < 4u; ++k) o[lane + 32u * k] = acc[k] * inv;
        }

        __global__ void kDflashConv(const float *__restrict__ x,
                                    const float *__restrict__ dynamic,
                                    const float *__restrict__ base,
                                    float *__restrict__ out, uint32_t rows,
                                    uint32_t hidden, uint32_t group,
                                    uint32_t kernel, uint32_t side) {
            const uint32_t row = blockIdx.x;
            if (row >= rows) return;
            const uint32_t groups = hidden / group;
            const uint32_t projected = 2u * kernel * groups;
            for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
                const uint32_t g = c / group;
                float sum = 0.0f;
                for (uint32_t tap = 0; tap < kernel; ++tap) {
                    if (row < tap) continue;
                    const float w = dynamic[static_cast<size_t>(row) * projected + g +
                                            groups * (tap + kernel * side)] +
                                    base[c + hidden * (tap + kernel * side)];
                    sum += w * x[static_cast<size_t>(row - tap) * hidden + c];
                }
                out[static_cast<size_t>(row) * hidden + c] = sum;
            }
        }

        __global__ void kTopK16(float *__restrict__ logits,
                                int32_t *__restrict__ outIds,
                                float *__restrict__ outUnary, uint32_t rows,
                                uint32_t vocab, float logitScale, float softcap) {
            const uint32_t row = blockIdx.x;
            if (row >= rows) return;
            float *rowLogits = logits + static_cast<size_t>(row) * vocab;
            __shared__ float shVal[256];
            __shared__ int32_t shIdx[256];
            for (uint32_t k = 0; k < 16u; ++k) {
                float bestVal = -INFINITY;
                int32_t bestIdx = INT_MAX;
                for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
                    const float v = rowLogits[i];
                    if (v > bestVal || (v == bestVal && static_cast<int32_t>(i) < bestIdx)) {
                        bestVal = v;
                        bestIdx = static_cast<int32_t>(i);
                    }
                }
                shVal[threadIdx.x] = bestVal;
                shIdx[threadIdx.x] = bestIdx;
                __syncthreads();
                for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                    if (threadIdx.x < s) {
                        const uint32_t o = threadIdx.x + s;
                        if (shVal[o] > shVal[threadIdx.x] ||
                            (shVal[o] == shVal[threadIdx.x] &&
                             shIdx[o] < shIdx[threadIdx.x])) {
                            shVal[threadIdx.x] = shVal[o];
                            shIdx[threadIdx.x] = shIdx[o];
                        }
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    const int32_t idx = shIdx[0];
                    const float raw = rowLogits[idx];
                    float value = raw;
                    if (logitScale != 0.0f) value *= logitScale;
                    if (softcap > 0.0f) value = softcap * tanhf(value / softcap);
                    outIds[static_cast<size_t>(row) * 16u + k] = idx;
                    outUnary[static_cast<size_t>(row) * 16u + k] = value;
                    rowLogits[idx] = -INFINITY;
                }
                __syncthreads();
            }
        }

        __global__ void kAddInPlace(float *__restrict__ dst,
                                    const float *__restrict__ src, uint32_t n) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) dst[i] += src[i];
        }

    }// namespace

    bool launchEmbedRaw(const void *tokenEmbd, uint32_t type, uint32_t rows,
                        const int32_t *ids, float *out, uint32_t n, uint32_t hidden,
                        void *stream) {
        if (tokenEmbd == nullptr || ids == nullptr || out == nullptr || n == 0 ||
            rows == 0 || hidden == 0 || (hidden % 256u) != 0 ||
            type != static_cast<uint32_t>(GGML_TYPE_Q4_K)) {
            return false;
        }
        const uint32_t blocksPerRow = hidden / 256u;
        kEmbedRawQ4K<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(
                static_cast<const uint8_t *>(tokenEmbd), ids, out, n, hidden, rows,
                blocksPerRow);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchRmsNormRows(const float *x, const float *weight, float *out,
                           uint32_t rows, uint32_t cols, float eps, void *stream) {
        if (x == nullptr || weight == nullptr || out == nullptr || rows == 0 ||
            cols == 0) {
            return false;
        }
        kRmsNormRows<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
                x, weight, out, rows, cols, eps);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchRmsNormHeads(const float *x, const float *weight, float *out,
                            uint32_t rows, uint32_t heads, uint32_t headDim,
                            float eps, void *stream) {
        if (x == nullptr || weight == nullptr || out == nullptr || rows == 0 ||
            heads == 0 || headDim == 0 || headDim > 128u) {
            return false;
        }
        const uint32_t grid = rows * heads;
        kRmsNormHeads<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
                x, weight, out, rows, heads, headDim, eps);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchRopeHeads(const float *x, float *out, uint32_t rows,
                         uint32_t heads, uint32_t headDim, uint32_t posBase,
                         float ropeTheta, void *stream) {
        if (x == nullptr || out == nullptr || rows == 0 || heads == 0 ||
            headDim == 0 || (headDim % 2u) != 0 || ropeTheta <= 0.0f) {
            return false;
        }
        const uint32_t pairs = headDim / 2u;
        const uint32_t grid = rows * heads;
        kRopeHeads<<<grid, pairs, 0, static_cast<cudaStream_t>(stream)>>>(
                x, out, rows, heads, headDim, posBase, ropeTheta);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchRingStore(const float *k, const float *v, void *ringK, void *ringV,
                         uint32_t layer, uint32_t rows, uint32_t posBase,
                         uint32_t heads, uint32_t headDim,
                         uint32_t ringPositions, void *stream) {
        if (k == nullptr || v == nullptr || ringK == nullptr || ringV == nullptr ||
            rows == 0 || heads == 0 || headDim == 0 || ringPositions == 0) {
            return false;
        }
        const uint32_t grid = rows * heads;
        kRingStore<<<grid, headDim, 0, static_cast<cudaStream_t>(stream)>>>(
                k, v, static_cast<__half *>(ringK), static_cast<__half *>(ringV),
                layer, rows, posBase, heads, headDim, ringPositions);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchDraftAttention(const float *q, const float *kBlock,
                              const float *vBlock, const void *ringK,
                              const void *ringV, float *out, uint32_t rows,
                              uint32_t nQ, uint32_t nKV, uint32_t headDim,
                              uint32_t contextEnd, uint32_t window,
                              uint32_t ringPositions, float scale, void *stream) {
        if (q == nullptr || kBlock == nullptr || vBlock == nullptr ||
            ringK == nullptr || ringV == nullptr || out == nullptr || rows == 0 ||
            nQ == 0 || nKV == 0 || headDim != 128u || nQ % nKV != 0 ||
            window == 0 || ringPositions == 0) {
            return false;
        }
        const uint32_t warpsPerBlock = 8u;
        const uint32_t total = rows * nQ;
        const uint32_t blocks = (total + warpsPerBlock - 1u) / warpsPerBlock;
        kDraftAttention<<<blocks, warpsPerBlock * 32u, 0,
                          static_cast<cudaStream_t>(stream)>>>(
                q, kBlock, vBlock, static_cast<const __half *>(ringK),
                static_cast<const __half *>(ringV), out, rows, nQ, nKV, contextEnd,
                window, ringPositions, scale);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchAddInPlace(float *dst, const float *src, uint32_t n, void *stream) {
        if (dst == nullptr || src == nullptr || n == 0) return false;
        const uint32_t threads = 256;
        kAddInPlace<<<(n + threads - 1u) / threads, threads, 0,
                      static_cast<cudaStream_t>(stream)>>>(dst, src, n);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchDflashConv(const float *x, const float *dynamic, const float *base,
                          float *out, uint32_t rows, uint32_t hidden,
                          uint32_t group, uint32_t kernel, uint32_t side,
                          void *stream) {
        if (x == nullptr || dynamic == nullptr || base == nullptr || out == nullptr ||
            rows == 0 || hidden == 0 || group == 0 || kernel == 0 || side > 1u ||
            hidden % group != 0) {
            return false;
        }
        kDflashConv<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
                x, dynamic, base, out, rows, hidden, group, kernel, side);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchTopK16(float *logits, uint32_t rows, uint32_t vocab,
                      float logitScale, float softcap, int32_t *outIds,
                      float *outUnary, void *stream) {
        if (logits == nullptr || outIds == nullptr || outUnary == nullptr ||
            rows == 0 || vocab < 16u) {
            return false;
        }
        kTopK16<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
                logits, outIds, outUnary, rows, vocab, logitScale, softcap);
        return cudaGetLastError() == cudaSuccess;
    }

}// namespace tinycoder::dflash
