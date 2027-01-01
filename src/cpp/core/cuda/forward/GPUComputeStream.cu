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
 * TinyCoder CUDA GPU offload engine -- streamed GEMV path
 *
 * gemvStream / gemvHostParity / clearGpuStreamCache: the host-staged GEMV
 * used by the qwen4exp CPU-orchestrated GPU path (resident matrix cache
 * plus per-call expert row slices) and the device-GEMV parity harness.
 *
 * Part of the CUDA offload engine split out of the former GPUCompute.cu.
 * The shared kernels/device helpers live in GPUComputeInternal.hpp
 * (anonymous namespace, so each translation unit gets its own
 * internal-linkage copy).  This file is one section of that split:
 * helpers (cuBLAS GEMMs), the qwen35moe prefix, the dense forward,
 * the CUDA-graph lifecycle, and the streamed GEMV path.
 */

#ifdef USE_CUDA

#include "EXL3Kernels.hpp"
#include "GPUComputeInternal.hpp"
#include "gpu/Qwen4Attn.hpp"
#include "gpu/Qwen4GdnState.hpp"
#include "gpu/Qwen4Shexp.hpp"
#include "gpu/Qwen4Router.hpp"
#include "gpu/Qwen4Budget.hpp"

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

    cudaStream_t currentStream() { return g_stream; }
    void setCurrentStream(cudaStream_t s) { g_stream = s; }
    namespace {
        // qwen4exp batched-MoE device path: reduce the fused [gate|up] grouped
        // GEMM output [m][2*ff] to the SwiGLU activation [m][ff] on device.
        __global__ void kQwen4SiluMulGateUp(const float *__restrict__ gu,
                                            float *__restrict__ out, uint32_t ff) {
            const uint32_t row = blockIdx.y;
            const float *gRow = gu + static_cast<size_t>(row) * (2u * ff);
            const float *uRow = gRow + ff;
            float *oRow = out + static_cast<size_t>(row) * ff;
            for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < ff;
                 j += blockDim.x * gridDim.x) {
                const float g = gRow[j];
                oRow[j] = (g / (1.0f + expf(-g))) * uRow[j];
            }
        }

        // The same SwiGLU reduction when the gate and up results came from
        // two separate resident weight matrices instead of one contiguous
        // [gate|up] slice; elementwise over m*ff so no stride assumption.
        __global__ void kQwen4SiluMulGateUp2(const float *__restrict__ g,
                                             const float *__restrict__ u,
                                             float *__restrict__ out,
                                             uint32_t n) {
            for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += blockDim.x * gridDim.x) {
                const float gv = g[i];
                out[i] = (gv / (1.0f + expf(-gv))) * u[i];
            }
        }

        // Gather the activation rows routed to one expert from the
        // device-resident hc_mix output into the expert's contiguous x buffer,
        // so the expert path does not copy m x hidden floats to the host and
        // re-upload them over PCIe for every expert.
        __global__ void kQwen4MoeGatherX(const float *__restrict__ mix,
                                         const uint32_t *__restrict__ tok,
                                         float *__restrict__ out, uint32_t m,
                                         uint32_t hidden) {
            const uint32_t i = blockIdx.y;
            const float *src = mix + static_cast<size_t>(tok[i]) * hidden;
            float *dst = out + static_cast<size_t>(i) * hidden;
            for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < hidden;
                 j += blockDim.x * gridDim.x) {
                dst[j] = src[j];
            }
        }

        // Weighted scatter-add of one expert's down rows [m][hidden] into the
        // per-token device accumulator.  A token appears at most once for one
        // expert (top-k picks distinct experts) and experts are serialised on
        // g_stream, so no atomics are needed.
        __global__ void kQwen4MoeScatterAdd(const float *__restrict__ d,
                                            const uint32_t *__restrict__ tok,
                                            const float *__restrict__ rw,
                                            float *__restrict__ acc,
                                            uint32_t hidden) {
            const uint32_t i = blockIdx.x;
            const float w = rw[i];
            const float *src = d + static_cast<size_t>(i) * hidden;
            float *dst = acc + static_cast<size_t>(tok[i]) * hidden;
            for (uint32_t j = threadIdx.x; j < hidden; j += blockDim.x) {
                dst[j] += w * src[j];
            }
        }

        // The grouped MoE writes the down result for (token, rank) at row
        // token*K + rank; fold the K ranks into the token accumulator in rank
        // order.  Rows not written by this card were zeroed, so the same
        // kernel works for either half of the expert split.
        __global__ void kQwen4MoeWeightedSum(const float *__restrict__ down,
                                             const float *__restrict__ wgt,
                                             float *__restrict__ acc,
                                             uint32_t nTok, uint32_t K,
                                             uint32_t hidden) {
            const uint32_t ti = blockIdx.x;
            if (ti >= nTok) return;
            for (uint32_t j = threadIdx.x; j < hidden; j += blockDim.x) {
                float s = 0.0f;
                for (uint32_t r = 0; r < K; ++r) {
                    s += wgt[static_cast<size_t>(ti) * K + r] *
                         down[static_cast<size_t>(ti * K + r) * hidden + j];
                }
                acc[static_cast<size_t>(ti) * hidden + j] += s;
            }
        }

    }// namespace

    uint64_t GPUModel::streamCacheKey(const uint8_t *hostW, uint32_t ggmlType,
                                      uint32_t rowStart, uint32_t rows,
                                      uint32_t cols) {
        auto mix = [](uint64_t x) {
            x += 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            return x ^ (x >> 31);
        };
        const uint64_t a = reinterpret_cast<uint64_t>(hostW);
        const uint64_t b = (static_cast<uint64_t>(rowStart) << 32) |
                           static_cast<uint64_t>(rows);
        const uint64_t c = (static_cast<uint64_t>(ggmlType) << 56) |
                           (static_cast<uint64_t>(cols) & 0x00ffffffffffffffull);
        return mix(a) ^ (mix(b) * 0x9e3779b97f4a7c15ull) ^ mix(c);
    }

    void GPUModel::ensureStreamCacheBudget() {
        if (streamCacheBudgetSet_) return;
        streamCacheBudgetSet_ = true;
        const char *be = std::getenv("TINYCODER_QWEN4_GPU_CACHE_MB");
        size_t freeB = 0, totalB = 0;
        const bool memInfo =
                cudaMemGetInfo(&freeB, &totalB) == cudaSuccess && totalB != 0;
        if (be != nullptr) {
            const long long mb = std::atoll(be);
            streamCacheBudget_ = static_cast<uint64_t>(mb > 0 ? mb : 0) << 20;
            std::fprintf(stderr,
                         "[qwen4] Cache budget: %llu MiB (env %s)\n",
                         static_cast<unsigned long long>(streamCacheBudget_ >> 20),
                         be);
            if (memInfo && streamCacheBudget_ + (1ull << 30) > totalB) {
                std::fprintf(stderr,
                             "[qwen4] warning: leaves under 1 GiB for "
                             "activations; expect OOM (default %llu MiB)\n",
                             static_cast<unsigned long long>(
                                     qwen4ResidentCacheBudget(totalB, freeB) >>
                                     20));
            }
            return;
        }
        if (!memInfo) {
            streamCacheBudget_ = 4096ull << 20;
            std::fprintf(stderr,
                         "[qwen4] Cache budget: %llu MiB (CUDA query failed)\n",
                         static_cast<unsigned long long>(streamCacheBudget_ >> 20));
            return;
        }
        streamCacheBudget_ = qwen4ResidentCacheBudget(totalB, freeB);
        std::fprintf(stderr,
                     "[qwen4] Cache budget: %llu MiB (adaptive; total %llu "
                     "MiB, free %llu MiB)\n",
                     static_cast<unsigned long long>(streamCacheBudget_ >> 20),
                     static_cast<unsigned long long>(totalB >> 20),
                     static_cast<unsigned long long>(freeB >> 20));
    }


    // Batched grouped GEMM for the layer-major prefill MoE: one weight slice
    // (rows x cols, taken at rowStart) is uploaded once and dotted against m
    // activation rows.  The slice is streamed through the same scratch the
    // per-token gemvStream uses -- each expert slice is consumed by exactly one
    // grouped GEMM per layer, so a resident cache would only churn the budget.
    bool GPUModel::gemmGrouped(uint32_t ggmlType, const uint8_t *hostW,
                               uint32_t rowBytes, uint32_t rowStart,
                               uint32_t rows, uint32_t cols, uint32_t m,
                               const float *hostX, float *hostOut,
                               std::string &errMsg, const float *devX,
                               float *devOut) {
        if (hostW == nullptr || (hostX == nullptr && devX == nullptr) ||
            (hostOut == nullptr && devOut == nullptr) || rows == 0 ||
            cols == 0 || m == 0 || rowBytes == 0) {
            errMsg = "gemmGrouped: null buffer or empty shape";
            return false;
        }
        const uint32_t blockSize = ggmlBlockSize(ggmlType);
        const uint32_t typeSize = ggmlTypeSize(ggmlType);
        if (blockSize == 0 || typeSize == 0) {
            errMsg = "gemmGrouped: unmapped GGML type";
            return false;
        }
        const uint64_t blocksPerRow =
                (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
        const uint64_t wBytes = static_cast<uint64_t>(rows) * rowBytes;
        const uint64_t xBytes = static_cast<uint64_t>(m) * cols * sizeof(float);
        const uint64_t oBytes = static_cast<uint64_t>(m) * rows * sizeof(float);
        cudaError_t e = cudaSuccess;
        const bool ggProf = std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr;
        struct Q4GemmGpuScope {
            bool on = false;
            cudaStream_t s = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            double *acc = nullptr;
            Q4GemmGpuScope(bool enable, cudaStream_t stream, double *a)
                : on(enable), s(stream), acc(a) {
                if (on) {
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, s);
                }
            }
            ~Q4GemmGpuScope() {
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
        } gemmProf(std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr,
                   g_stream, &qwen4GemmGroupedGpuMs_);
        static double ggStageMs = 0.0, ggGemmMs = 0.0, ggDownMs = 0.0;
        static uint64_t ggCalls = 0;
        const auto ggT0 = std::chrono::steady_clock::now();
        auto syncFree = [&](auto *&p) {
            if (p != nullptr) {
                if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
                cudaFree(p);
                p = nullptr;
            }
        };

        // A whole-matrix request (rowStart == 0) is served from the resident
        // cache under the same key and byte budget gemvStream uses: the
        // layer-major front applies each of its matrices once per layer, so
        // without this the front would be re-staged once per layer per pass.
        // A row slice (an expert) is consumed once per layer and stays streamed.
        if (g_stream == nullptr) cudaStreamCreate(&g_stream);
        void *wDev = nullptr;
        bool resident = false;
        if (rowStart == 0) {
            const uint64_t key =
                    streamCacheKey(hostW, ggmlType, rowStart, rows, cols);
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= wBytes) {
                wDev = it->second.dev;
                it->second.lastUse = ++streamClock_;
                resident = true;
            } else {
                ensureStreamCacheBudget();
                if (streamCacheBytes_ + wBytes <= streamCacheBudget_) {
                    void *dev = nullptr;
                    e = cudaMalloc(&dev, wBytes);
                    if (e == cudaSuccess) {
                        e = cudaMemcpyAsync(dev, hostW, wBytes,
                                            cudaMemcpyHostToDevice, g_stream);
                        if (e == cudaSuccess) {
                            streamCache_[key] = {dev, wBytes, ++streamClock_, {}};
                            streamCacheBytes_ += wBytes;
                            wDev = dev;
                            resident = true;
                        } else {
                            cudaFree(dev);
                        }
                    }
                    // Outside the budget or out of device memory: stream it.
                    e = cudaSuccess;
                }
            }
        }
        const bool needPinW = !resident;
        const bool needPinX = devX == nullptr;
        if (streamPinBusy_ && (needPinW || needPinX)) {
            const cudaError_t we = cudaEventSynchronize(streamPinEvt_);
            if (we != cudaSuccess) {
                errMsg = std::string("gemmGrouped: pin fence: ") +
                         cudaGetErrorString(we);
                return false;
            }
            streamPinBusy_ = false;
        }
        if (!resident) {
            // Weight slice: device scratch + pinned staging.
            if (streamWCap_ < wBytes) {
                syncFree(streamW_);
                streamWCap_ = 0;
                e = cudaMalloc(&streamW_, wBytes);
                if (e != cudaSuccess) {
                    errMsg = std::string("gemmGrouped: cudaMalloc(w): ") +
                             cudaGetErrorString(e);
                    return false;
                }
                streamWCap_ = wBytes;
            }
            if (streamPinWCap_ < wBytes) {
                if (streamPinW_) cudaFreeHost(streamPinW_);
                streamPinW_ = nullptr;
                streamPinWCap_ = 0;
                e = cudaHostAlloc(&streamPinW_, wBytes, cudaHostAllocDefault);
                if (e != cudaSuccess) {
                    errMsg = std::string("gemmGrouped: cudaHostAlloc(w): ") +
                             cudaGetErrorString(e);
                    return false;
                }
                streamPinWCap_ = wBytes;
            }
            std::memcpy(streamPinW_,
                        hostW + static_cast<size_t>(rowStart) * rowBytes, wBytes);
            wDev = streamW_;
        }

        // Activation: device scratch + pinned staging, skipped when the
        // caller already has the rows resident on the device (devX).
        if (devX == nullptr) {
            if (streamXCap_ < xBytes) {
                syncFree(streamX_);
                streamXCap_ = 0;
                e = cudaMalloc(&streamX_, xBytes);
                if (e != cudaSuccess) {
                    errMsg = std::string("gemmGrouped: cudaMalloc(x): ") +
                             cudaGetErrorString(e);
                    return false;
                }
                streamXCap_ = xBytes;
            }
            if (streamPinXCap_ < xBytes) {
                if (streamPinX_) cudaFreeHost(streamPinX_);
                streamPinX_ = nullptr;
                streamPinXCap_ = 0;
                e = cudaHostAlloc(&streamPinX_, xBytes, cudaHostAllocDefault);
                if (e != cudaSuccess) {
                    errMsg = std::string("gemmGrouped: cudaHostAlloc(x): ") +
                             cudaGetErrorString(e);
                    return false;
                }
                streamPinXCap_ = xBytes;
            }
            std::memcpy(streamPinX_, hostX, xBytes);
        }

        // Result: device scratch + pinned staging unless the caller supplied
        // a device output buffer (devOut): then the GEMM writes straight to
        // it and stays asynchronous on g_stream.
        if (devOut == nullptr) {
            if (streamOCap_ < oBytes) {
                syncFree(streamO_);
                streamOCap_ = 0;
                e = cudaMalloc(&streamO_, oBytes);
                if (e != cudaSuccess) {
                    errMsg = std::string("gemmGrouped: cudaMalloc(out): ") +
                             cudaGetErrorString(e);
                    return false;
                }
                streamOCap_ = oBytes;
            }
            if (streamPinOCap_ < oBytes) {
                if (streamPinO_) cudaFreeHost(streamPinO_);
                streamPinO_ = nullptr;
                streamPinOCap_ = 0;
                e = cudaHostAlloc(&streamPinO_, oBytes, cudaHostAllocDefault);
                if (e != cudaSuccess) {
                    errMsg = std::string("gemmGrouped: cudaHostAlloc(out): ") +
                             cudaGetErrorString(e);
                    return false;
                }
                streamPinOCap_ = oBytes;
            }
        }
        float *outDev = devOut != nullptr ? devOut
                                          : static_cast<float *>(streamO_);

        // Q8_K activation scratch for launchQGemm, one block-row per token.
        // F32 uses kQ35F32GemmBatch and never touches this buffer; allocating
        // it for F32 would size it by cols (blockSize 1) and, more importantly,
        // could free an earlier Q8_K buffer while a stream kernel still reads
        // it.
        const uint64_t q8kNeed =
                static_cast<uint64_t>(m) * blocksPerRow * kQ8K_STRIDE;
        if (ggmlType != 0u &&
            (q8kBatch_ == nullptr || q8kBatchBytes_ < q8kNeed)) {
            syncFree(q8kBatch_);
            q8kBatchBytes_ = 0;
            e = cudaMalloc(&q8kBatch_, q8kNeed);
            if (e != cudaSuccess) {
                errMsg = std::string("gemmGrouped: cudaMalloc(q8k): ") +
                         cudaGetErrorString(e);
                return false;
            }
            q8kBatchBytes_ = q8kNeed;
        }

        if (!resident) {
            e = cudaMemcpyAsync(streamW_, streamPinW_, wBytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e == cudaSuccess && devX == nullptr) {
            e = cudaMemcpyAsync(streamX_, streamPinX_, xBytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e != cudaSuccess) {
            errMsg = std::string("gemmGrouped: upload: ") + cudaGetErrorString(e);
            return false;
        }
        if (needPinW || needPinX) {
            if (streamPinEvt_ == nullptr) {
                const cudaError_t ee = cudaEventCreateWithFlags(
                        &streamPinEvt_, cudaEventDisableTiming);
                if (ee != cudaSuccess) {
                    errMsg = std::string("gemmGrouped: pin event create: ") +
                             cudaGetErrorString(ee);
                    return false;
                }
            }
            const cudaError_t ee = cudaEventRecord(streamPinEvt_, g_stream);
            if (ee != cudaSuccess) {
                errMsg = std::string("gemmGrouped: pin event record: ") +
                         cudaGetErrorString(ee);
                return false;
            }
            streamPinBusy_ = true;
        }
        const auto ggT1 = std::chrono::steady_clock::now();
        // TINYCODER_QWEN4_GEMM_GEMV skips the batched kernel and runs the
        // decode GEMV once per token (same kernel gemvStream uses, on the
        // same resident weights).  It is the control arm for a batched-GEMM
        // numeric bisect: with it set, a mismatch against the token-major
        // path cannot come from launchQGemm.  1 = every call, 2 = whole-matrix
        // calls only (the front's projections), 3 = row slices only (the
        // experts).
        static const int ggGemvMode = [] {
            const char *e = std::getenv("TINYCODER_QWEN4_GEMM_GEMV");
            return e != nullptr ? std::atoi(e) : 0;
        }();
        const bool ggRowGemv =
                ggGemvMode == 1 || (ggGemvMode == 2 && rowStart == 0) ||
                (ggGemvMode == 3 && rowStart != 0);
        const float *xDev = devX != nullptr
                                    ? devX
                                    : static_cast<const float *>(streamX_);
        bool ok = false;
        if (!ggRowGemv && ggmlType == 0u) {
            const dim3 fgrid(
                    (rows + kQ35F32GemmBatchRows - 1u) /
                            kQ35F32GemmBatchRows,
                    (m + kQ35F32GemmBatchTokens - 1u) /
                            kQ35F32GemmBatchTokens);
            kQ35F32GemmBatch<<<fgrid, 256, 0, g_stream>>>(
                    xDev,
                    static_cast<const float *>(wDev),
                    outDev, rows, cols, m);
            const cudaError_t fe = cudaGetLastError();
            if (fe != cudaSuccess) {
                errMsg = std::string("gemmGrouped: F32 GEMM launch: ") +
                         cudaGetErrorString(fe);
                return false;
            }
            ok = true;
        } else if (!ggRowGemv) {
            ok = launchQGemm(
                    static_cast<int>(ggmlType), wDev,
                    xDev,
                    outDev, m, rows, cols, rowBytes,
                    static_cast<uint32_t>(blocksPerRow), q8kBatch_,
                    q8kBatchBytes_);
        }
        if (!ok) {
            // launchQGemm covers the K/IQ quants, plus the int8 tensor-core path
            // for Q4_K/Q5_K/Q6_K/Q8_0 when seqLen >= 8.  Q8_0 below that (and any
            // type it does not cover) has no batched kernel, so fall back to the
            // per-token GEMV.  int8Gemv itself takes up to 8 activation rows in
            // one launch; chunks of 4 keep the 4-warp reduction geometry of the
            // decode path, so every (row, token) result is bit-identical to the
            // per-token loop while cutting the launch count 4x.
            const float *xg = xDev;
            float *og = outDev;
            bool batchedGemv = false;
            if (!ggRowGemv && m > 1 && (cols & 255u) == 0u) {
                batchedGemv = true;
                for (uint32_t off = 0; off < m;) {
                    const uint32_t chunk = std::min<uint32_t>(4u, m - off);
                    if (!int8Gemv(static_cast<int>(ggmlType), wDev,
                                  xg + static_cast<size_t>(off) * cols,
                                  og + static_cast<size_t>(off) * rows, chunk,
                                  rows, cols,
                                  reinterpret_cast<void *>(g_stream))) {
                        batchedGemv = false;
                        break;
                    }
                    off += chunk;
                }
            }
            if (!batchedGemv) {
                for (uint32_t i = 0; i < m; ++i) {
                    launchQGemv(static_cast<int>(ggmlType), wDev,
                                xg + static_cast<size_t>(i) * cols,
                                og + static_cast<size_t>(i) * rows, rows, cols, rowBytes,
                                static_cast<uint32_t>(blocksPerRow), q8k_, q8kBytes_);
                }
            }
            ok = true;
        }
        if (devOut != nullptr) {
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                errMsg = std::string("gemmGrouped: kernel launch: ") +
                         cudaGetErrorString(le);
                return false;
            }
            return true;
        }
        const auto ggT2 = std::chrono::steady_clock::now();
        e = cudaMemcpyAsync(streamPinO_, streamO_, oBytes, cudaMemcpyDeviceToHost,
                            g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemmGrouped: copy result: ") +
                     cudaGetErrorString(e);
            return false;
        }
        e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemmGrouped: sync: ") + cudaGetErrorString(e);
            return false;
        }
        if (ggProf) {
            const auto ggT3 = std::chrono::steady_clock::now();
            ggStageMs +=
                    std::chrono::duration<double, std::milli>(ggT1 - ggT0).count();
            ggGemmMs +=
                    std::chrono::duration<double, std::milli>(ggT2 - ggT1).count();
            ggDownMs +=
                    std::chrono::duration<double, std::milli>(ggT3 - ggT2).count();
            ++ggCalls;
            if ((ggCalls & 0x1FFFu) == 0u) {
                std::fprintf(stderr,
                             "[qwen4] gemmGrouped prof: %llu calls; stage %.0f us, "
                             "gemm %.0f us, download+sync %.0f us (per call)\n",
                             static_cast<unsigned long long>(ggCalls),
                             ggStageMs * 1000.0 / static_cast<double>(ggCalls),
                             ggGemmMs * 1000.0 / static_cast<double>(ggCalls),
                             ggDownMs * 1000.0 / static_cast<double>(ggCalls));
            }
        }
        std::memcpy(hostOut, streamPinO_, oBytes);
        return true;
    }

    bool GPUModel::qwen4MoeAccReset(uint32_t nTok, uint32_t hidden,
                                    std::string &errMsg) {
        if (nTok == 0 || hidden == 0) {
            errMsg = "qwen4MoeAccReset: empty shape";
            return false;
        }
        const uint64_t accBytes =
                static_cast<uint64_t>(nTok) * hidden * sizeof(float);
        if (g_stream == nullptr) {
            cudaError_t ce = cudaStreamCreate(&g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeAccReset: stream: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        if (moeCopyStream_ == nullptr) {
            cudaError_t ce = cudaStreamCreate(&moeCopyStream_);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeAccReset: copy stream: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        if (moeAccDevCap_ < accBytes) {
            cudaStreamSynchronize(g_stream);
            void *dev = nullptr;
            cudaError_t e = cudaMalloc(&dev, accBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4MoeAccReset: cudaMalloc(acc): ") +
                         cudaGetErrorString(e);
                return false;
            }
            if (moeAccDev_) cudaFree(moeAccDev_);
            moeAccDev_ = dev;
            moeAccDevCap_ = accBytes;
        }
        if (moeAccPinCap_ < accBytes) {
            cudaStreamSynchronize(g_stream);
            float *pin = nullptr;
            cudaError_t e = cudaHostAlloc(&pin, accBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4MoeAccReset: cudaHostAlloc(acc): ") +
                         cudaGetErrorString(e);
                return false;
            }
            if (moeAccPin_) cudaFreeHost(moeAccPin_);
            moeAccPin_ = pin;
            moeAccPinCap_ = accBytes;
        }
        cudaError_t e = cudaMemsetAsync(moeAccDev_, 0, accBytes, g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4MoeAccReset: memset: ") +
                     cudaGetErrorString(e);
            return false;
        }
        for (uint32_t s = 0; s < kQwen4MoeSlots; ++s) {
            moeCopyDoneRec_[s] = false;
            moeKernelDoneRec_[s] = false;
        }
        moeSlot_ = 0;
        moeAccTok_ = nTok;
        moeAccH_ = hidden;
        return true;
    }

    bool GPUModel::qwen4MoeExpert(uint32_t gateType, const uint8_t *gateW,
                                  const uint8_t *upW, uint32_t gateRowBytes,
                                  uint32_t gateCols, uint32_t expertIdx,
                                  uint32_t ff, uint32_t downType,
                                  const uint8_t *downW, uint32_t downRowBytes,
                                  uint32_t downCols, uint32_t hidden, uint32_t m,
                                  const float *hostX, const float *devMix,
                                  const uint32_t *tokIdx,
                                  const float *tokWeight, uint32_t gateRows,
                                  uint32_t upRows, uint32_t downRows,
                                  bool allowResident, std::string &errMsg) {
        if (gateW == nullptr || upW == nullptr || downW == nullptr ||
            (hostX == nullptr && devMix == nullptr) || tokIdx == nullptr ||
            tokWeight == nullptr ||
            ff == 0 || hidden == 0 || gateCols == 0 || downCols == 0 || m == 0 ||
            gateRowBytes == 0 || downRowBytes == 0) {
            errMsg = "qwen4MoeExpert: null buffer or empty shape";
            return false;
        }
        if (moeAccDev_ == nullptr || moeAccTok_ == 0 || moeAccH_ != hidden) {
            errMsg = "qwen4MoeExpert: accumulator not reset";
            return false;
        }
        if (gateCols != hidden || downCols != ff) {
            errMsg = "qwen4MoeExpert: shape mismatch";
            return false;
        }
        const uint32_t gbs = ggmlBlockSize(gateType);
        const uint32_t gts = ggmlTypeSize(gateType);
        const uint32_t dbs = ggmlBlockSize(downType);
        const uint32_t dts = ggmlTypeSize(downType);
        if (gbs == 0 || gts == 0 || dbs == 0 || dts == 0) {
            errMsg = "qwen4MoeExpert: unmapped GGML type";
            return false;
        }
        const uint64_t gBpr = (static_cast<uint64_t>(gateCols) + gbs - 1) / gbs;
        const uint64_t dBpr = (static_cast<uint64_t>(downCols) + dbs - 1) / dbs;

        // Resident expert weights: the token-major decode path
        // (qwen4MoeDecode) caches each card's full gate/up/down matrices in
        // streamCache_ and fills expert slices on demand.  Reuse the same
        // entries (identical keys) here instead of re-staging every expert
        // slice from the host on each call -- that upload is 8.3 GB of PCIe
        // traffic for a 512-token prefill.  Cards whose cache budget cannot
        // hold the matrices fall back to the staging path below.
        ensureStreamCacheBudget();
        auto resolveFull = [&](const uint8_t *hostW, uint32_t type,
                               uint32_t totalRows, uint32_t rowBytes,
                               uint32_t sliceRows,
                               uint32_t colsIn) -> StreamCacheEntry * {
            if (!qwen4CacheWholeExpertMatrices(streamCacheBudget_)) {
                return nullptr;
            }
            if (totalRows == 0 || sliceRows == 0 || rowBytes == 0 ||
                colsIn == 0 || (totalRows % sliceRows) != 0) {
                return nullptr;
            }
            const uint64_t fullBytes =
                    static_cast<uint64_t>(totalRows) * rowBytes;
            const uint64_t key =
                    streamCacheKey(hostW, type, 0, totalRows, colsIn);
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= fullBytes) {
                const uint32_t totalSlices = totalRows / sliceRows;
                const uint32_t words = (totalSlices + 63u) / 64u;
                if (it->second.valid.size() < words) {
                    it->second.valid.assign(words, 0ull);
                }
                it->second.lastUse = ++streamClock_;
                return &it->second;
            }
            if (streamCacheBytes_ + fullBytes > streamCacheBudget_) {
                return nullptr;
            }
            void *dev = nullptr;
            if (cudaMalloc(&dev, fullBytes) != cudaSuccess) return nullptr;
            StreamCacheEntry ent;
            ent.dev = dev;
            ent.bytes = fullBytes;
            ent.lastUse = ++streamClock_;
            const uint32_t totalSlices = totalRows / sliceRows;
            ent.valid.assign((totalSlices + 63u) / 64u, 0ull);
            ent.wholeExpert = true;
            auto ins = streamCache_.emplace(key, std::move(ent));
            streamCacheBytes_ += fullBytes;
            return &ins.first->second;
        };
        StreamCacheEntry *gEnt = nullptr;
        StreamCacheEntry *uEnt = nullptr;
        StreamCacheEntry *dEnt = nullptr;
        if (allowResident) {
            gEnt = resolveFull(gateW, gateType, gateRows, gateRowBytes, ff,
                               gateCols);
            uEnt = resolveFull(upW, gateType, upRows, gateRowBytes, ff,
                               gateCols);
            dEnt = resolveFull(downW, downType, downRows, downRowBytes, hidden,
                               downCols);
        }
        const bool resident = gEnt != nullptr && uEnt != nullptr &&
                              dEnt != nullptr;

        const bool prof = std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr;
        // thread_local: TINYCODER_GPUS=2 runs the peer's experts on a second
        // thread, and two threads accumulating into one counter would report
        // a mixture of both cards (and race on the plain reads/writes).
        static thread_local double mdStageMs = 0.0, mdEnqMs = 0.0,
                                   mdWaitMs = 0.0;
        static thread_local uint64_t mdCalls = 0;

        const uint32_t slot = moeSlot_;
        moeSlot_ = (moeSlot_ + 1u) % kQwen4MoeSlots;
        if (moeCopyDoneEvt_[slot] == nullptr) {
            cudaError_t ce = cudaEventCreateWithFlags(
                    &moeCopyDoneEvt_[slot], cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: event create: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        if (moeKernelDoneEvt_[slot] == nullptr) {
            cudaError_t ce = cudaEventCreateWithFlags(
                    &moeKernelDoneEvt_[slot], cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: event create: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        // Wait until the copy FROM this pinned slot (two experts ago) finished;
        // then the host may overwrite the pinned buffer.
        if (moeCopyDoneRec_[slot]) {
            const auto w0 = std::chrono::steady_clock::now();
            cudaError_t we = cudaEventSynchronize(moeCopyDoneEvt_[slot]);
            if (prof) {
                mdWaitMs += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - w0)
                                    .count();
            }
            if (we != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: event sync: ") +
                         cudaGetErrorString(we);
                return false;
            }
            moeCopyDoneRec_[slot] = false;
        }
        const auto mdStageStart = std::chrono::steady_clock::now();

        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        const uint64_t gateSliceBytes =
                static_cast<uint64_t>(ff) * gateRowBytes;
        const uint64_t guBytes = 2ull * gateSliceBytes;
        const uint64_t downBytes = static_cast<uint64_t>(hidden) * downRowBytes;
        const bool useDevMix = devMix != nullptr;
        const uint64_t xBytes =
                useDevMix ? 0ull
                          : static_cast<uint64_t>(m) * hidden * sizeof(float);
        const uint64_t idxBytes = static_cast<uint64_t>(m) * sizeof(uint32_t);
        const uint64_t wgtBytes = static_cast<uint64_t>(m) * sizeof(float);
        const uint64_t offGate = 0;
        const uint64_t offUp = gateSliceBytes;
        const uint64_t offDown = align256(guBytes);
        const uint64_t offX = align256(offDown + downBytes);
        const uint64_t offTok = align256(offX + xBytes);
        const uint64_t offWgt = align256(offTok + idxBytes);
        const uint64_t stageBytes = align256(offWgt + wgtBytes);

        const uint64_t guOutBytes =
                static_cast<uint64_t>(m) * 2ull * ff * sizeof(float);
        const uint64_t actOutBytes =
                static_cast<uint64_t>(m) * ff * sizeof(float);
        const uint64_t dOutBytes =
                static_cast<uint64_t>(m) * hidden * sizeof(float);
        const uint64_t xOutBytes =
                useDevMix ? static_cast<uint64_t>(m) * hidden * sizeof(float)
                          : 0ull;
        const uint64_t offGuOut = 0;
        const uint64_t offActOut = align256(guOutBytes);
        const uint64_t offDOut = align256(offActOut + actOutBytes);
        const uint64_t offXOut = align256(offDOut + dOutBytes);
        const uint64_t actBytes = align256(offXOut + xOutBytes);

        // Q8_K activation scratch for launchQGemm (grown rarely; sync g_stream
        // first so the previous expert's kernels cannot still read the freed
        // buffer).
        const uint64_t q8kNeed =
                std::max(static_cast<uint64_t>(m) * gBpr * kQ8K_STRIDE,
                         static_cast<uint64_t>(m) * dBpr * kQ8K_STRIDE);
        if (q8kBatch_ == nullptr || q8kBatchBytes_ < q8kNeed) {
            cudaStreamSynchronize(g_stream);
            if (q8kBatch_) cudaFree(q8kBatch_);
            q8kBatch_ = nullptr;
            q8kBatchBytes_ = 0;
            cudaError_t e = cudaMalloc(&q8kBatch_, q8kNeed);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: cudaMalloc(q8k): ") +
                         cudaGetErrorString(e);
                return false;
            }
            q8kBatchBytes_ = q8kNeed;
        }
        if (moeStageDevCap_[slot] < stageBytes) {
            // Freeing/replacing this slot's device staging buffer requires both
            // its previous copy (event-synced above) and its kernels done.
            cudaStreamSynchronize(g_stream);
            void *dev = nullptr;
            cudaError_t e = cudaMalloc(&dev, stageBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: cudaMalloc(stage): ") +
                         cudaGetErrorString(e);
                return false;
            }
            if (moeStageDev_[slot]) cudaFree(moeStageDev_[slot]);
            moeStageDev_[slot] = dev;
            moeStageDevCap_[slot] = stageBytes;
        }
        if (moeActDevCap_ < actBytes) {
            cudaStreamSynchronize(g_stream);
            void *dev = nullptr;
            cudaError_t e = cudaMalloc(&dev, actBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: cudaMalloc(act): ") +
                         cudaGetErrorString(e);
                return false;
            }
            if (moeActDev_) cudaFree(moeActDev_);
            moeActDev_ = dev;
            moeActDevCap_ = actBytes;
        }
        if (moePinCap_[slot] < stageBytes) {
            if (moePin_[slot]) cudaFreeHost(moePin_[slot]);
            moePin_[slot] = nullptr;
            moePinCap_[slot] = 0;
            cudaError_t e = cudaHostAlloc(&moePin_[slot], stageBytes,
                                          cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: cudaHostAlloc(stage): ") +
                         cudaGetErrorString(e);
                return false;
            }
            moePinCap_[slot] = stageBytes;
        }

        // Host staging: gate slice, up slice (contiguous -> one [gate|up]
        // weight matrix), down slice, gathered activations, token ids/weights.
        uint8_t *pin = static_cast<uint8_t *>(moePin_[slot]);
        const size_t eGateOff =
                static_cast<size_t>(expertIdx) * static_cast<size_t>(ff) *
                gateRowBytes;
        const size_t eDownOff =
                static_cast<size_t>(expertIdx) * static_cast<size_t>(hidden) *
                downRowBytes;
        // A resident miss reuses the same pinned weight regions as the
        // staging path and queues its H2D on the copy stream before the copy
        // event, so the kernels (and the next reuse of this slot) stay
        // correctly ordered without a host synchronize.
        auto residentSlice = [&](StreamCacheEntry *ent, const uint8_t *hostW,
                                 uint32_t sliceRows, uint32_t rowBytes,
                                 uint64_t pinOff) -> bool {
            if (ent == nullptr) return false;
            const uint64_t sliceBytes =
                    static_cast<uint64_t>(sliceRows) * rowBytes;
            if (ent->valid[expertIdx >> 6u] &
                (1ull << (expertIdx & 63u))) {
                return true;
            }
            const uint64_t off = static_cast<uint64_t>(expertIdx) * sliceBytes;
            std::memcpy(pin + pinOff, hostW + off, sliceBytes);
            cudaError_t ce = cudaMemcpyAsync(
                    static_cast<uint8_t *>(ent->dev) + off, pin + pinOff,
                    sliceBytes, cudaMemcpyHostToDevice, moeCopyStream_);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: resident slice: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            ent->valid[expertIdx >> 6u] |= (1ull << (expertIdx & 63u));
            return true;
        };
        if (resident) {
            if (!residentSlice(gEnt, gateW, ff, gateRowBytes, offGate) ||
                !residentSlice(uEnt, upW, ff, gateRowBytes, offUp) ||
                !residentSlice(dEnt, downW, hidden, downRowBytes, offDown)) {
                return false;
            }
        } else {
            std::memcpy(pin + offGate, gateW + eGateOff, gateSliceBytes);
            std::memcpy(pin + offUp, upW + eGateOff, gateSliceBytes);
            std::memcpy(pin + offDown, downW + eDownOff, downBytes);
        }
        if (!useDevMix) std::memcpy(pin + offX, hostX, xBytes);
        std::memcpy(pin + offTok, tokIdx, idxBytes);
        std::memcpy(pin + offWgt, tokWeight, wgtBytes);
        const auto mdT1 = std::chrono::steady_clock::now();

        // Copy stream: wait until the kernels two experts ago finished reading
        // this device staging slot, upload the new contents, signal g_stream.
        cudaError_t ce = cudaSuccess;
        if (moeKernelDoneRec_[slot]) {
            ce = cudaStreamWaitEvent(moeCopyStream_, moeKernelDoneEvt_[slot], 0);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: wait kernel event: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            moeKernelDoneRec_[slot] = false;
        }
        const uint64_t uploadOff =
                resident ? (useDevMix ? offTok : offX) : 0ull;
        ce = cudaMemcpyAsync(
                static_cast<uint8_t *>(moeStageDev_[slot]) + uploadOff,
                pin + uploadOff, stageBytes - uploadOff,
                cudaMemcpyHostToDevice, moeCopyStream_);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeExpert: upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        ce = cudaEventRecord(moeCopyDoneEvt_[slot], moeCopyStream_);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeExpert: copy event record: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        moeCopyDoneRec_[slot] = true;
        ce = cudaStreamWaitEvent(g_stream, moeCopyDoneEvt_[slot], 0);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeExpert: wait copy event: ") +
                     cudaGetErrorString(ce);
            return false;
        }

        uint8_t *stDev = static_cast<uint8_t *>(moeStageDev_[slot]);
        uint8_t *actDev = static_cast<uint8_t *>(moeActDev_);
        float *xOutDev = reinterpret_cast<float *>(actDev + offXOut);
        float *guOutDev = reinterpret_cast<float *>(actDev + offGuOut);
        float *gateUpActDev = reinterpret_cast<float *>(actDev + offActOut);
        float *dOutDev = reinterpret_cast<float *>(actDev + offDOut);
        const uint32_t *tokDev =
                reinterpret_cast<const uint32_t *>(stDev + offTok);
        const float *wgtDev = reinterpret_cast<const float *>(stDev + offWgt);

        static const int ggGemvMode = [] {
            const char *env = std::getenv("TINYCODER_QWEN4_GEMM_GEMV");
            return env != nullptr ? std::atoi(env) : 0;
        }();
        const bool forceGemv = ggGemvMode == 1 || ggGemvMode == 3;
        auto runGemm = [&](uint32_t type, const void *wqDev,
                           const float *x, float *out, uint32_t rows,
                           uint32_t cols, uint32_t rowBytes,
                           uint64_t bpr) -> bool {
            bool ok = !forceGemv &&
                      launchQGemm(static_cast<int>(type), wqDev, x, out, m,
                                  rows, cols, rowBytes,
                                  static_cast<uint32_t>(bpr), q8kBatch_,
                                  q8kBatchBytes_);
            if (!ok) {
                for (uint32_t i = 0; i < m; ++i) {
                    launchQGemv(static_cast<int>(type), wqDev,
                                x + static_cast<size_t>(i) * cols,
                                out + static_cast<size_t>(i) * rows, rows, cols,
                                rowBytes, static_cast<uint32_t>(bpr), q8k_,
                                q8kBytes_);
                }
                ok = true;
            }
            return ok;
        };

        // Gather the routed activation rows on device from the resident
        // hc_mix buffer when available; tokDev arrived through the copy event
        // above, so it is visible on g_stream.
        const float *xDev = nullptr;
        if (useDevMix) {
            dim3 gatherGrid((hidden + 255u) / 256u, m);
            kQwen4MoeGatherX<<<gatherGrid, 256, 0, g_stream>>>(
                    devMix, tokDev, xOutDev, m, hidden);
            cudaError_t ge = cudaGetLastError();
            if (ge != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: gather kernel: ") +
                         cudaGetErrorString(ge);
                return false;
            }
            xDev = xOutDev;
        } else {
            xDev = reinterpret_cast<const float *>(stDev + offX);
        }

        if (resident) {
            const uint8_t *gSliceDev =
                    static_cast<const uint8_t *>(gEnt->dev) +
                    static_cast<uint64_t>(expertIdx) * gateSliceBytes;
            const uint8_t *uSliceDev =
                    static_cast<const uint8_t *>(uEnt->dev) +
                    static_cast<uint64_t>(expertIdx) * gateSliceBytes;
            const uint8_t *dSliceDev =
                    static_cast<const uint8_t *>(dEnt->dev) +
                    static_cast<uint64_t>(expertIdx) * downBytes;
            float *upOutDev = guOutDev + static_cast<size_t>(m) * ff;
            if (!runGemm(gateType, gSliceDev, xDev, guOutDev, ff, hidden,
                         gateRowBytes, gBpr) ||
                !runGemm(gateType, uSliceDev, xDev, upOutDev, ff, hidden,
                         gateRowBytes, gBpr)) {
                errMsg = "qwen4MoeExpert: gate/up GEMM launch failed";
                return false;
            }
            const uint32_t actN = m * ff;
            dim3 siluGrid((actN + 255u) / 256u);
            kQwen4SiluMulGateUp2<<<siluGrid, 256, 0, g_stream>>>(
                    guOutDev, upOutDev, gateUpActDev, actN);
            cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: silu kernel: ") +
                         cudaGetErrorString(ke);
                return false;
            }
            if (!runGemm(downType, dSliceDev, gateUpActDev, dOutDev, hidden,
                         ff, downRowBytes, dBpr)) {
                errMsg = "qwen4MoeExpert: down GEMM launch failed";
                return false;
            }
        } else {
            // Gate+up as ONE grouped GEMM over the contiguous [gate|up] slice.
            if (!runGemm(gateType, stDev + offGate, xDev, guOutDev, 2u * ff,
                         hidden, gateRowBytes, gBpr)) {
                errMsg = "qwen4MoeExpert: gate+up GEMM launch failed";
                return false;
            }
            dim3 siluGrid((ff + 255u) / 256u, m);
            kQwen4SiluMulGateUp<<<siluGrid, 256, 0, g_stream>>>(
                    guOutDev, gateUpActDev, ff);
            cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) {
                errMsg = std::string("qwen4MoeExpert: silu kernel: ") +
                         cudaGetErrorString(ke);
                return false;
            }
            if (!runGemm(downType, stDev + offDown, gateUpActDev, dOutDev,
                         hidden, ff, downRowBytes, dBpr)) {
                errMsg = "qwen4MoeExpert: down GEMM launch failed";
                return false;
            }
        }
        kQwen4MoeScatterAdd<<<m, 256, 0, g_stream>>>(
                dOutDev, tokDev, wgtDev, static_cast<float *>(moeAccDev_),
                hidden);
        cudaError_t ke2 = cudaGetLastError();
        if (ke2 != cudaSuccess) {
            errMsg = std::string("qwen4MoeExpert: scatter kernel: ") +
                     cudaGetErrorString(ke2);
            return false;
        }
        ce = cudaEventRecord(moeKernelDoneEvt_[slot], g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeExpert: kernel event record: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        moeKernelDoneRec_[slot] = true;
        if (prof) {
            const auto mdT2 = std::chrono::steady_clock::now();
            mdStageMs += std::chrono::duration<double, std::milli>(
                                 mdT1 - mdStageStart)
                                 .count();
            mdEnqMs += std::chrono::duration<double, std::milli>(mdT2 - mdT1)
                               .count();
            ++mdCalls;
            if ((mdCalls & 0xFFFu) == 0u) {
                std::fprintf(stderr,
                             "[qwen4] moe-dev prof: %llu experts; stage %.0f us, "
                             "enqueue %.0f us, host-wait %.0f us (per expert)\n",
                             static_cast<unsigned long long>(mdCalls),
                             mdStageMs * 1000.0 / static_cast<double>(mdCalls),
                             mdEnqMs * 1000.0 / static_cast<double>(mdCalls),
                             mdWaitMs * 1000.0 / static_cast<double>(mdCalls));
            }
        }
        return true;
    }


    int GPUModel::qwen4MoeGrouped(
            uint32_t gateType, const uint8_t *gateW, uint32_t gateRowBytes,
            uint32_t upType, const uint8_t *upW, uint32_t upRowBytes,
            uint32_t downType, const uint8_t *downW, uint32_t downRowBytes,
            uint32_t nExperts, uint32_t ff, uint32_t hidden,
            const int32_t *hostTok, const int32_t *hostDst,
            const int32_t *hostBounds, const float *hostWgt, uint32_t mTotal,
            uint32_t maxRows, uint32_t nTok, uint32_t K, const float *mixDev,
            std::string &errMsg, const int32_t *devTok, const int32_t *devDst,
            const int32_t *devBounds, const float *devWgt) {
        const bool devRoute = devTok != nullptr || devDst != nullptr ||
                              devBounds != nullptr || devWgt != nullptr;
        if (devRoute && (devTok == nullptr || devDst == nullptr ||
                         devBounds == nullptr || devWgt == nullptr)) {
            errMsg = "qwen4MoeGrouped: incomplete device route";
            return -1;
        }
        if (gateW == nullptr || upW == nullptr || downW == nullptr ||
            (!devRoute && (hostTok == nullptr || hostDst == nullptr ||
                           hostBounds == nullptr || hostWgt == nullptr)) ||
            mixDev == nullptr || nExperts == 0 ||
            ff == 0 || hidden == 0 || mTotal == 0 || maxRows == 0 ||
            nTok == 0 || K == 0 || gateRowBytes == 0 || upRowBytes == 0 ||
            downRowBytes == 0) {
            errMsg = "qwen4MoeGrouped: null buffer or empty shape";
            return -1;
        }
        if (moeAccDev_ == nullptr || moeAccTok_ != nTok || moeAccH_ != hidden) {
            errMsg = "qwen4MoeGrouped: accumulator not reset";
            return -1;
        }
        if (g_stream == nullptr) {
            errMsg = "qwen4MoeGrouped: stream not created";
            return -1;
        }
        if (gateType != kTypeIQ4XS || upType != kTypeIQ4XS ||
            downType != kTypeQ4K || (ff % 256u) != 0u ||
            (hidden % 256u) != 0u) {
            // Not this grouped kernel's shape/type set: let the caller keep
            // the per-expert path.
            return 1;
        }

        // The resident cache entries use the same (base, type, rows, cols)
        // keys as qwen4MoeDecode, so the token path and this prefill path
        // share one device copy of every expert matrix.
        ensureStreamCacheBudget();
        auto resolveFull = [&](const uint8_t *hostW, uint32_t type,
                               uint32_t totalRows, uint32_t rowBytes,
                               uint32_t sliceRows,
                               uint32_t colsIn) -> StreamCacheEntry * {
            if (totalRows == 0 || sliceRows == 0 || rowBytes == 0 ||
                colsIn == 0 || (totalRows % sliceRows) != 0) {
                return nullptr;
            }
            const uint64_t fullBytes =
                    static_cast<uint64_t>(totalRows) * rowBytes;
            const uint64_t key =
                    streamCacheKey(hostW, type, 0, totalRows, colsIn);
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= fullBytes) {
                it->second.lastUse = ++streamClock_;
                return &it->second;
            }
            if (streamCacheBytes_ + fullBytes > streamCacheBudget_) {
                return nullptr;
            }
            void *dev = nullptr;
            if (cudaMalloc(&dev, fullBytes) != cudaSuccess) return nullptr;
            StreamCacheEntry ent;
            ent.dev = dev;
            ent.bytes = fullBytes;
            ent.lastUse = ++streamClock_;
            const uint32_t totalSlices = totalRows / sliceRows;
            ent.valid.assign((totalSlices + 63u) / 64u, 0ull);
            ent.wholeExpert = true;
            auto ins = streamCache_.emplace(key, std::move(ent));
            streamCacheBytes_ += fullBytes;
            return &ins.first->second;
        };
        const uint32_t gateRows = nExperts * ff;
        const uint32_t upRows = nExperts * ff;
        const uint32_t downRows = nExperts * hidden;
        StreamCacheEntry *gEnt = resolveFull(gateW, gateType, gateRows,
                                             gateRowBytes, ff, hidden);
        StreamCacheEntry *uEnt = resolveFull(upW, upType, upRows, upRowBytes,
                                             ff, hidden);
        StreamCacheEntry *dEnt = resolveFull(downW, downType, downRows,
                                             downRowBytes, hidden, ff);
        if (gEnt == nullptr || uEnt == nullptr || dEnt == nullptr) {
            return 1;
        }
        auto ensureFull = [&](StreamCacheEntry *ent, const uint8_t *hostW,
                              uint32_t totalRows, uint32_t sliceRows,
                              uint32_t rowBytes) -> bool {
            const uint32_t totalSlices = totalRows / sliceRows;
            bool allValid = true;
            for (uint32_t s = 0; s < totalSlices; ++s) {
                if (!(ent->valid[s >> 6u] & (1ull << (s & 63u)))) {
                    allValid = false;
                    break;
                }
            }
            if (allValid) return true;
            const uint64_t fullBytes =
                    static_cast<uint64_t>(totalRows) * rowBytes;
            cudaError_t ce = cudaMemcpy(ent->dev, hostW, fullBytes,
                                        cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGrouped: resident upload: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t s = 0; s < totalSlices; ++s) {
                ent->valid[s >> 6u] |= (1ull << (s & 63u));
            }
            return true;
        };
        if (!ensureFull(gEnt, gateW, gateRows, ff, gateRowBytes) ||
            !ensureFull(uEnt, upW, upRows, ff, upRowBytes) ||
            !ensureFull(dEnt, downW, downRows, hidden, downRowBytes)) {
            return -1;
        }

        auto ensureDev = [&](auto *&p, uint64_t &cap, uint64_t need) -> bool {
            if (p != nullptr && cap >= need) return true;
            if (cudaStreamSynchronize(g_stream) != cudaSuccess) return false;
            if (p != nullptr) cudaFree(p);
            p = nullptr;
            cap = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&p), need) !=
                cudaSuccess) {
                return false;
            }
            cap = need;
            return true;
        };
        const uint64_t idxBytes = static_cast<uint64_t>(mTotal) * sizeof(int32_t);
        const uint64_t boundsBytes =
                static_cast<uint64_t>(nExperts + 1u) * sizeof(int32_t);
        const uint64_t wgtBytes =
                static_cast<uint64_t>(nTok) * K * sizeof(float);
        const uint64_t guBytes =
                static_cast<uint64_t>(mTotal) * ff * sizeof(float);
        const uint64_t downBytes =
                static_cast<uint64_t>(nTok) * K * hidden * sizeof(float);
        if (!ensureDev(q4gTokDev_, q4gTokCap_, idxBytes) ||
            !ensureDev(q4gDstDev_, q4gDstCap_, idxBytes) ||
            !ensureDev(q4gBoundsDev_, q4gBoundsCap_, boundsBytes) ||
            !ensureDev(q4gWgtDev_, q4gWgtCap_, wgtBytes) ||
            !ensureDev(q4gIdDev_, q4gIdCap_, idxBytes) ||
            !ensureDev(q4gGuA_, q4gGuACap_, guBytes) ||
            !ensureDev(q4gGuB_, q4gGuBCap_, guBytes) ||
            !ensureDev(q4gAct_, q4gActCap_, guBytes) ||
            !ensureDev(q4gDown_, q4gDownCap_, downBytes)) {
            errMsg = "qwen4MoeGrouped: scratch allocation failed";
            return -1;
        }
        if (q4gIdCap_ > q4gIdInitialized_) {
            const uint32_t n = static_cast<uint32_t>(q4gIdCap_ / sizeof(int32_t));
            std::vector<int32_t> ids(n);
            for (uint32_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>(i);
            cudaError_t ce = cudaMemcpy(q4gIdDev_, ids.data(),
                                        q4gIdCap_, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGrouped: identity init: ") +
                         cudaGetErrorString(ce);
                return -1;
            }
            q4gIdInitialized_ = q4gIdCap_;
        }

        // Fenced pinned staging for the four small routing arrays.
        auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
        const uint64_t offTok = 0;
        const uint64_t offDst = align16(offTok + idxBytes);
        const uint64_t offBounds = align16(offDst + idxBytes);
        const uint64_t offWgt = align16(offBounds + boundsBytes);
        const uint64_t routeBytes = align16(offWgt + wgtBytes);
        if (q4gRoutePinCap_ < routeBytes) {
            if (q4gRouteEvt_ != nullptr && q4gRouteBusy_) {
                cudaEventSynchronize(q4gRouteEvt_);
                q4gRouteBusy_ = false;
            }
            if (q4gRoutePin_ != nullptr) cudaFreeHost(q4gRoutePin_);
            q4gRoutePin_ = nullptr;
            q4gRoutePinCap_ = 0;
            cudaError_t ce = cudaHostAlloc(&q4gRoutePin_, routeBytes,
                                           cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGrouped: cudaHostAlloc: ") +
                         cudaGetErrorString(ce);
                return -1;
            }
            q4gRoutePinCap_ = routeBytes;
        }
        if (q4gRouteEvt_ == nullptr) {
            cudaError_t ce = cudaEventCreateWithFlags(&q4gRouteEvt_,
                                                      cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGrouped: cudaEventCreate: ") +
                         cudaGetErrorString(ce);
                return -1;
            }
        }
        cudaError_t ce = cudaSuccess;
        if (!devRoute) {
            if (q4gRouteBusy_) {
                ce = cudaEventSynchronize(q4gRouteEvt_);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeGrouped: route fence: ") +
                             cudaGetErrorString(ce);
                    return -1;
                }
                q4gRouteBusy_ = false;
            }
            uint8_t *pin = static_cast<uint8_t *>(q4gRoutePin_);
            std::memcpy(pin + offTok, hostTok, idxBytes);
            std::memcpy(pin + offDst, hostDst, idxBytes);
            std::memcpy(pin + offBounds, hostBounds, boundsBytes);
            std::memcpy(pin + offWgt, hostWgt, wgtBytes);
            ce = cudaMemcpyAsync(q4gTokDev_, pin + offTok, idxBytes,
                                 cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gDstDev_, pin + offDst, idxBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gBoundsDev_, pin + offBounds, boundsBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gWgtDev_, pin + offWgt, wgtBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess) ce = cudaEventRecord(q4gRouteEvt_, g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGrouped: route upload: ") +
                         cudaGetErrorString(ce);
                return -1;
            }
            q4gRouteBusy_ = true;
        }
        const int32_t *pTok = devRoute ? devTok : q4gTokDev_;
        const int32_t *pDst = devRoute ? devDst : q4gDstDev_;
        const int32_t *pBounds = devRoute ? devBounds : q4gBoundsDev_;
        const float *pWgt = devRoute ? devWgt : q4gWgtDev_;
        const uint32_t gateTiles =
                devRoute ? 0u : int8GemmMoECompactTiles(hostBounds, nExperts, 32u, nTok);
        const uint32_t downTiles =
                devRoute ? 0u : int8GemmMoECompactTiles(hostBounds, nExperts, 64u, nTok);
        if (!int8GemmMoE(gateType, gEnt->dev, mixDev, pTok, q4gIdDev_,
                         pBounds, q4gGuA_, nExperts, ff, hidden, mTotal,
                         maxRows, g_stream, gateTiles)) {
            errMsg = "qwen4MoeGrouped: gate grouped GEMM failed";
            return -1;
        }
        if (!int8GemmMoE(upType, uEnt->dev, mixDev, pTok, q4gIdDev_,
                         pBounds, q4gGuB_, nExperts, ff, hidden, mTotal,
                         maxRows, g_stream, gateTiles)) {
            errMsg = "qwen4MoeGrouped: up grouped GEMM failed";
            return -1;
        }
        const uint32_t n = mTotal * ff;
        kQwen4SiluMulGateUp2<<<(n + 255u) / 256u, 256, 0, g_stream>>>(
                q4gGuA_, q4gGuB_, q4gAct_, n);
        cudaError_t ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            errMsg = std::string("qwen4MoeGrouped: silu: ") +
                     cudaGetErrorString(ke);
            return -1;
        }
        ce = cudaMemsetAsync(q4gDown_, 0, downBytes, g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGrouped: down zero: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        if (!int8GemmMoE(downType, dEnt->dev, q4gAct_, nullptr, pDst,
                         pBounds, q4gDown_, nExperts, hidden, ff, mTotal,
                         maxRows, g_stream, downTiles)) {
            errMsg = "qwen4MoeGrouped: down grouped GEMM failed";
            return -1;
        }
        kQwen4MoeWeightedSum<<<nTok, 256, 0, g_stream>>>(
                q4gDown_, pWgt, static_cast<float *>(moeAccDev_), nTok, K,
                hidden);
        ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            errMsg = std::string("qwen4MoeGrouped: weighted sum: ") +
                     cudaGetErrorString(ke);
            return -1;
        }
        return 0;
    }

    bool GPUModel::qwen4MoeAccDownload(float *hostAcc, uint32_t nTok,
                                       uint32_t hidden, std::string &errMsg) {
        if (hostAcc == nullptr || moeAccDev_ == nullptr || nTok == 0 ||
            hidden == 0 || nTok != moeAccTok_ || hidden != moeAccH_) {
            errMsg = "qwen4MoeAccDownload: invalid accumulator/shape";
            return false;
        }
        const uint64_t accBytes =
                static_cast<uint64_t>(nTok) * hidden * sizeof(float);
        if (moeAccPin_ == nullptr || moeAccPinCap_ < accBytes) {
            errMsg = "qwen4MoeAccDownload: pinned mirror too small";
            return false;
        }
        cudaError_t e = cudaMemcpyAsync(moeAccPin_, moeAccDev_, accBytes,
                                        cudaMemcpyDeviceToHost, g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4MoeAccDownload: copy: ") +
                     cudaGetErrorString(e);
            return false;
        }
        e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4MoeAccDownload: sync: ") +
                     cudaGetErrorString(e);
            return false;
        }
        std::memcpy(hostAcc, moeAccPin_, accBytes);
        for (uint32_t s = 0; s < kQwen4MoeSlots; ++s) {
            moeCopyDoneRec_[s] = false;
            moeKernelDoneRec_[s] = false;
        }
        return true;
    }

    void GPUModel::clearGpuStreamCache() {
        // The qwen4 full-attention prefill device mirror is a thread-local
        // buffer in the attention TU; release this thread's copy with the model.
        qwen4AttnRelease();
        qwen4ShexpRelease();
        qwen4RouterRelease();
        qwen4GdnStateRelease();
        qwen4HeadRelease();
        for (auto &kv: streamCache_) {
            if (kv.second.dev) cudaFree(kv.second.dev);
        }
        streamCache_.clear();
        streamCacheBytes_ = 0;
        streamCacheBudget_ = 0;
        if (streamW_) cudaFree(streamW_);
        if (streamX_) cudaFree(streamX_);
        if (streamO_) cudaFree(streamO_);
        streamW_ = streamX_ = streamO_ = nullptr;
        streamWCap_ = streamXCap_ = streamOCap_ = 0;
        if (q8kBatch_) cudaFree(q8kBatch_);
        q8kBatch_ = nullptr;
        q8kBatchBytes_ = 0;
        if (streamPinW_) cudaFreeHost(streamPinW_);
        if (streamPinX_) cudaFreeHost(streamPinX_);
        if (streamPinO_) cudaFreeHost(streamPinO_);
        streamPinW_ = streamPinX_ = streamPinO_ = nullptr;
        streamPinWCap_ = streamPinXCap_ = streamPinOCap_ = 0;
        if (streamRowIdxDev_) cudaFree(streamRowIdxDev_);
        if (streamRowIdxPin_) cudaFreeHost(streamRowIdxPin_);
        streamRowIdxDev_ = nullptr;
        streamRowIdxPin_ = nullptr;
        streamRowIdxCap_ = 0;
        streamRowIdxPinCap_ = 0;
        if (streamQ81_) cudaFree(streamQ81_);
        streamQ81_ = nullptr;
        streamQ81Cap_ = 0;
        if (streamMoeWgtDev_) cudaFree(streamMoeWgtDev_);
        if (streamMoeWgtPin_) cudaFreeHost(streamMoeWgtPin_);
        streamMoeWgtDev_ = nullptr;
        streamMoeWgtPin_ = nullptr;
        streamMoeWgtCap_ = 0;
        streamMoeWgtPinCap_ = 0;
        if (q4DecGate_) cudaFree(q4DecGate_);
        if (q4DecUp_) cudaFree(q4DecUp_);
        if (q4DecAct_) cudaFree(q4DecAct_);
        if (q4DecDown_) cudaFree(q4DecDown_);
        if (q4DecAcc_) cudaFree(q4DecAcc_);
        if (q4DecAccPin_) cudaFreeHost(q4DecAccPin_);
        q4DecGate_ = nullptr;
        q4DecUp_ = nullptr;
        q4DecAct_ = nullptr;
        q4DecDown_ = nullptr;
        q4DecAcc_ = nullptr;
        q4DecAccPin_ = nullptr;
        q4DecGateCap_ = 0;
        q4DecUpCap_ = 0;
        q4DecActCap_ = 0;
        q4DecDownCap_ = 0;
        q4DecAccCap_ = 0;
        q4DecAccPinCap_ = 0;
        for (uint32_t s = 0; s < kQwen4MoeSlots; ++s) {
            if (moePin_[s]) cudaFreeHost(moePin_[s]);
            moePin_[s] = nullptr;
            moePinCap_[s] = 0;
            if (moeStageDev_[s]) cudaFree(moeStageDev_[s]);
            moeStageDev_[s] = nullptr;
            moeStageDevCap_[s] = 0;
            if (moeCopyDoneEvt_[s]) cudaEventDestroy(moeCopyDoneEvt_[s]);
            moeCopyDoneEvt_[s] = nullptr;
            if (moeKernelDoneEvt_[s]) cudaEventDestroy(moeKernelDoneEvt_[s]);
            moeKernelDoneEvt_[s] = nullptr;
            moeCopyDoneRec_[s] = false;
            moeKernelDoneRec_[s] = false;
        }
        if (moeCopyStream_) cudaStreamDestroy(moeCopyStream_);
        moeCopyStream_ = nullptr;
        // qwen4exp grouped-MoE buffers and the fenced routing pin.
        if (q4gRouteEvt_ != nullptr) {
            if (q4gRouteBusy_) cudaEventSynchronize(q4gRouteEvt_);
            cudaEventDestroy(q4gRouteEvt_);
            q4gRouteEvt_ = nullptr;
            q4gRouteBusy_ = false;
        }
        auto freeQ4g = [](auto *&p) {
            if (p != nullptr) cudaFree(p);
            p = nullptr;
        };
        freeQ4g(q4gTokDev_);
        freeQ4g(q4gDstDev_);
        freeQ4g(q4gBoundsDev_);
        freeQ4g(q4gWgtDev_);
        freeQ4g(q4gIdDev_);
        freeQ4g(q4gExpertDev_);
        freeQ4g(q4gGuA_);
        freeQ4g(q4gGuB_);
        freeQ4g(q4gAct_);
        freeQ4g(q4gDown_);
        freeQ4g(q4gTailOffDev_);
        freeQ4g(q4gTailListDev_);
        if (q4gRoutePin_ != nullptr) cudaFreeHost(q4gRoutePin_);
        q4gRoutePin_ = nullptr;
        q4gTokCap_ = 0;
        q4gDstCap_ = 0;
        q4gBoundsCap_ = 0;
        q4gWgtCap_ = 0;
        q4gIdCap_ = 0;
        q4gIdInitialized_ = 0;
        q4gExpertCap_ = 0;
        q4gRoutePinCap_ = 0;
        q4gGuACap_ = 0;
        q4gGuBCap_ = 0;
        q4gActCap_ = 0;
        q4gDownCap_ = 0;
        q4gTailOffCap_ = 0;
        q4gTailListCap_ = 0;
        if (moeActDev_) cudaFree(moeActDev_);
        if (moeAccDev_) cudaFree(moeAccDev_);
        if (moeAccPin_) cudaFreeHost(moeAccPin_);
        moeActDev_ = nullptr;
        moeActDevCap_ = 0;
        moeAccDev_ = nullptr;
        moeAccDevCap_ = 0;
        moeAccPin_ = nullptr;
        moeAccPinCap_ = 0;
        moeSlot_ = 0;
        moeAccTok_ = 0;
        moeAccH_ = 0;
        if (g_stream) cudaStreamSynchronize(g_stream);
        auto freeFrontDev = [&](float *&p) {
            if (p) cudaFree(p);
            p = nullptr;
        };
        freeFrontDev(q4ResDev_);
        freeFrontDev(q4XnDev_);
        freeFrontDev(q4LoInjDev_);
        freeFrontDev(q4LoDev_);
        freeFrontDev(q4GateDev_);
        freeFrontDev(q4MixDev_);
        freeFrontDev(q4InjectDev_);
        freeFrontDev(q4BlockDev_);
        freeFrontDev(q4NormDev_);
        q4LoInjCapF_ = 0;
        if (q4StreamW_) cudaFree(q4StreamW_);
        q4StreamW_ = nullptr;
        q4StreamWCap_ = 0;
        for (auto &kv: q4PadW_) {
            if (kv.second) cudaFree(kv.second);
        }
        q4PadW_.clear();
        for (auto &kv: q4NormW_) {
            if (kv.second) cudaFree(kv.second);
        }
        q4NormW_.clear();
        auto freeFrontPin = [&](float *&p, uint64_t &cap) {
            if (p) cudaFreeHost(p);
            p = nullptr;
            cap = 0;
        };
        freeFrontPin(q4PinRes_, q4PinResCap_);
        freeFrontPin(q4PinMix_, q4PinMixCap_);
        freeFrontPin(q4PinInj_, q4PinInjCap_);
        freeFrontPin(q4PinBlock_, q4PinBlockCap_);
        freeFrontPin(q4PinNorm_, q4PinNormCap_);
        q4FrontTok_ = q4FrontCapTok_ = q4FrontHc_ = q4FrontH_ = q4FrontHcLR_ = 0;
        ++q4FrontEpoch_;
        if (q4GdnDev_) cudaFree(q4GdnDev_);
        if (q4GdnPinIn_) cudaFreeHost(q4GdnPinIn_);
        if (q4GdnPinOut_) cudaFreeHost(q4GdnPinOut_);
        q4GdnDev_ = nullptr;
        q4GdnPinIn_ = nullptr;
        q4GdnPinOut_ = nullptr;
        q4GdnDevCap_ = 0;
        q4GdnPinInCap_ = 0;
        q4GdnPinOutCap_ = 0;
        if (q4QkvDev_) cudaFree(q4QkvDev_);
        if (q4GdnBetaAlphaDev_) cudaFree(q4GdnBetaAlphaDev_);
        if (q4GdnBetaDev_) cudaFree(q4GdnBetaDev_);
        if (q4GdnDecayDev_) cudaFree(q4GdnDecayDev_);
        if (q4GdnFrontDev_) cudaFree(q4GdnFrontDev_);
        if (q4GdnFrontPinIn_) cudaFreeHost(q4GdnFrontPinIn_);
        if (q4GdnFrontPinOut_) cudaFreeHost(q4GdnFrontPinOut_);
        q4QkvDev_ = nullptr;
        q4GdnBetaAlphaDev_ = nullptr;
        q4GdnBetaDev_ = nullptr;
        q4GdnDecayDev_ = nullptr;
        q4GdnFrontDev_ = nullptr;
        q4GdnFrontPinIn_ = nullptr;
        q4GdnFrontPinOut_ = nullptr;
        q4QkvDevCap_ = 0;
        q4GdnBetaAlphaCap_ = 0;
        q4GdnBetaCap_ = 0;
        q4GdnDecayCap_ = 0;
        q4GdnFrontCap_ = 0;
        q4GdnFrontPinInCap_ = 0;
        q4GdnFrontPinOutCap_ = 0;
        for (auto &kv: q4ConvW_) {
            if (kv.second) cudaFree(kv.second);
        }
        q4ConvW_.clear();
        for (auto &kv: q4GdnNormW_) {
            if (kv.second) cudaFree(kv.second);
        }
        q4GdnNormW_.clear();
        for (auto &kv: q4GdnDtBiasW_) {
            if (kv.second) cudaFree(kv.second);
        }
        q4GdnDtBiasW_.clear();
        for (auto &kv: q4GdnSsmAW_) {
            if (kv.second) cudaFree(kv.second);
        }
        q4GdnSsmAW_.clear();
        if (q4ShexpDev_) cudaFree(q4ShexpDev_);
        if (q4ShexpSgDev_) cudaFree(q4ShexpSgDev_);
        if (q4ShexpPin_) cudaFreeHost(q4ShexpPin_);
        q4ShexpDev_ = nullptr;
        q4ShexpSgDev_ = nullptr;
        q4ShexpPin_ = nullptr;
        q4ShexpDevCap_ = 0;
        q4ShexpSgCap_ = 0;
        q4ShexpPinCap_ = 0;
    }

    extern "C" void gemvLaunchQuantizeQ8F32(const void *x, void *vy, int kx,
                                            int kx_padded, int num_rows,
                                            void *stream);

    bool GPUModel::gemvDevice(uint32_t ggmlType, const uint8_t *hostW,
                              uint32_t rowBytes, uint32_t rows, uint32_t cols,
                              const float *devX, float *devOut,
                              std::string &errMsg) {
        if (hostW == nullptr || devX == nullptr || devOut == nullptr ||
            rows == 0 || cols == 0 || rowBytes == 0) {
            errMsg = "gemvDevice: null buffer or empty shape";
            return false;
        }
        if (ggmlBlockSize(ggmlType) == 0 || ggmlTypeSize(ggmlType) == 0) {
            errMsg = "gemvDevice: unmapped GGML type";
            return false;
        }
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
        Q4GpuProfScope gemvProf(
                std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr,
                g_stream, &qwen4GemvGpuMs_);
        const uint64_t wBytes =
                static_cast<uint64_t>(rows) * static_cast<uint64_t>(rowBytes);
        const uint64_t key = streamCacheKey(hostW, ggmlType, 0, rows, cols);
        void *wDev = nullptr;
        auto it = streamCache_.find(key);
        if (it != streamCache_.end() && it->second.bytes >= wBytes) {
            wDev = it->second.dev;
            it->second.lastUse = ++streamClock_;
        } else {
            ensureStreamCacheBudget();
            if (streamCacheBytes_ + wBytes > streamCacheBudget_) {
                errMsg = "gemvDevice: stream cache budget";
                return false;
            }
            cudaError_t e = cudaMalloc(&wDev, wBytes);
            if (e == cudaSuccess) {
                e = cudaMemcpy(wDev, hostW, wBytes, cudaMemcpyHostToDevice);
            }
            if (e != cudaSuccess) {
                errMsg = std::string("gemvDevice: weight upload: ") +
                         cudaGetErrorString(e);
                if (wDev != nullptr) {
                    cudaFree(wDev);
                }
                return false;
            }
            streamCache_[key] = {wDev, wBytes, ++streamClock_, {}};
            streamCacheBytes_ += wBytes;
        }
        // Mirror gemvMulti's int8 route (the host GDN mmMulti's path):
        // quantize the activation with the padded Q8_1 layout, then the plain
        // Q8_0/Q4_K/Q5_K F32 GEMV.  Q6_K and other types fall back to the
        // launchQGemv (the gemvStream path).
        const bool int8Type = ggmlType == kTypeQ8_0 || ggmlType == kTypeQ4K ||
                              ggmlType == kTypeQ5K;
        if (int8Type) {
            const uint32_t colsPadded = (cols + 511u) & ~511u;
            const uint64_t qNeed =
                    static_cast<uint64_t>(colsPadded / 32u) * 36ull;
            if (streamQ81Cap_ < qNeed) {
                if (streamQ81_) cudaFree(streamQ81_);
                streamQ81_ = nullptr;
                streamQ81Cap_ = 0;
                cudaError_t ce = cudaMalloc(&streamQ81_, qNeed);
                if (ce != cudaSuccess) {
                    errMsg = std::string("gemvDevice: cudaMalloc(q81): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamQ81Cap_ = qNeed;
            }
            gemvLaunchQuantizeQ8F32(devX, streamQ81_,
                                    static_cast<int>(cols),
                                    static_cast<int>(colsPadded), 1,
                                    reinterpret_cast<void *>(g_stream));
            const int strideY = static_cast<int>(colsPadded / 32u);
            if (ggmlType == kTypeQ8_0) {
                gemvLaunchQ80F32Plain(
                        wDev, streamQ81_, devOut, static_cast<int>(cols),
                        static_cast<int>(rows), strideY,
                        static_cast<int>(rows), 1,
                        reinterpret_cast<void *>(g_stream));
            } else if (ggmlType == kTypeQ4K) {
                gemvLaunchQ4KF32Plain(
                        wDev, streamQ81_, devOut, static_cast<int>(cols),
                        static_cast<int>(rows), strideY,
                        static_cast<int>(rows), 1,
                        reinterpret_cast<void *>(g_stream));
            } else {
                gemvLaunchQ5KF32Plain(
                        wDev, streamQ81_, devOut, static_cast<int>(cols),
                        static_cast<int>(rows), strideY,
                        static_cast<int>(rows), 1,
                        reinterpret_cast<void *>(g_stream));
            }
            return true;
        }
        if (!int8Gemv(static_cast<int>(ggmlType), wDev, devX, devOut, 1u,
                      rows, cols, reinterpret_cast<void *>(g_stream))) {
            errMsg = "gemvDevice: int8Gemv refused the shape or type";
            return false;
        }
        return true;
    }

    bool GPUModel::gemvStream(uint32_t ggmlType, const uint8_t *hostW,
                              uint32_t rowBytes, uint32_t rowStart, uint32_t rows,
                              uint32_t cols, const float *hostX, float *hostOut,
                              std::string &errMsg) {
        if (hostW == nullptr || hostX == nullptr || hostOut == nullptr ||
            rows == 0 || cols == 0 || rowBytes == 0) {
            errMsg = "gemvStream: null buffer or empty shape";
            return false;
        }
        const uint32_t blockSize = ggmlBlockSize(ggmlType);
        const uint32_t typeSize = ggmlTypeSize(ggmlType);
        if (blockSize == 0 || typeSize == 0) {
            errMsg = "gemvStream: unmapped GGML type";
            return false;
        }
        const uint64_t blocksPerRow =
                (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
        const uint64_t wBytes =
                static_cast<uint64_t>(rows) * static_cast<uint64_t>(rowBytes);

        // Whole-matrix requests are cached; row slices (experts) stream through
        // the scratch buffer.  The key is the host pointer plus enough shape to
        // distinguish views of the same allocation.
        const bool cacheable = true;
        const uint64_t key =
                streamCacheKey(hostW, ggmlType, rowStart, rows, cols);
        void *wDev = nullptr;
        bool fromCache = false;
        if (cacheable) {
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= wBytes) {
                wDev = it->second.dev;
                it->second.lastUse = ++streamClock_;
                fromCache = true;
            }
        }

        cudaError_t e = cudaSuccess;
        if (!fromCache) {
            if (cacheable) {
                ensureStreamCacheBudget();
                if (streamCacheBytes_ + wBytes <= streamCacheBudget_) {
                    e = cudaMalloc(&wDev, wBytes);
                    if (e == cudaSuccess) {
                        e = cudaMemcpy(wDev, hostW + static_cast<size_t>(rowStart) * rowBytes,
                                       wBytes, cudaMemcpyHostToDevice);
                        if (e == cudaSuccess) {
                            streamCache_[key] = {wDev, wBytes, ++streamClock_, {}};
                            streamCacheBytes_ += wBytes;
                            fromCache = true;
                        } else {
                            cudaFree(wDev);
                            wDev = nullptr;
                        }
                    }
                }
            }
            if (!fromCache && wDev == nullptr) {
                {
                    if (streamWCap_ < wBytes) {
                        if (streamW_) cudaFree(streamW_);
                        streamW_ = nullptr;
                        streamWCap_ = 0;
                        e = cudaMalloc(&streamW_, wBytes);
                        if (e != cudaSuccess) {
                            errMsg = std::string("gemvStream: cudaMalloc(w): ") +
                                     cudaGetErrorString(e);
                            return false;
                        }
                        streamWCap_ = wBytes;
                    }
                    wDev = streamW_;
                    // TINYCODER_QWEN4_GPU_PINNED=0 skips the staging copy.
                    const char *pin_env = std::getenv("TINYCODER_QWEN4_GPU_PINNED");
                    const bool usePinned =
                            !(pin_env != nullptr && pin_env[0] == '0');
                    if (!usePinned) {
                        if (g_stream == nullptr) cudaStreamCreate(&g_stream);
                        e = cudaMemcpyAsync(
                                wDev,
                                hostW + static_cast<size_t>(rowStart) * rowBytes,
                                wBytes, cudaMemcpyHostToDevice, g_stream);
                    } else {
                        if (streamPinWCap_ < wBytes) {
                            if (streamPinW_) cudaFreeHost(streamPinW_);
                            streamPinW_ = nullptr;
                            streamPinWCap_ = 0;
                            e = cudaHostAlloc(&streamPinW_, wBytes,
                                              cudaHostAllocDefault);
                            if (e != cudaSuccess) {
                                errMsg = std::string(
                                                 "gemvStream: cudaHostAlloc(w): ") +
                                         cudaGetErrorString(e);
                                return false;
                            }
                            streamPinWCap_ = wBytes;
                        }
                        std::memcpy(streamPinW_,
                                    hostW + static_cast<size_t>(rowStart) * rowBytes,
                                    wBytes);
                        if (g_stream == nullptr) cudaStreamCreate(&g_stream);
                        e = cudaMemcpyAsync(wDev, streamPinW_, wBytes,
                                            cudaMemcpyHostToDevice, g_stream);
                    }
                }
            }
            if (e != cudaSuccess) {
                errMsg = std::string("gemvStream: upload: ") + cudaGetErrorString(e);
                return false;
            }
        }

        if (streamXCap_ < static_cast<uint64_t>(cols) * sizeof(float)) {
            if (streamX_) cudaFree(streamX_);
            streamX_ = nullptr;
            const uint64_t need = static_cast<uint64_t>(cols) * sizeof(float);
            e = cudaMalloc(&streamX_, need);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvStream: cudaMalloc(x): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamXCap_ = need;
        }
        if (streamOCap_ < static_cast<uint64_t>(rows) * sizeof(float)) {
            if (streamO_) cudaFree(streamO_);
            streamO_ = nullptr;
            const uint64_t need = static_cast<uint64_t>(rows) * sizeof(float);
            e = cudaMalloc(&streamO_, need);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvStream: cudaMalloc(out): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamOCap_ = need;
        }
        const uint64_t xBytes = static_cast<uint64_t>(cols) * sizeof(float);
        if (streamPinXCap_ < xBytes) {
            if (streamPinX_) cudaFreeHost(streamPinX_);
            streamPinX_ = nullptr;
            streamPinXCap_ = 0;
            e = cudaHostAlloc(&streamPinX_, xBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvStream: cudaHostAlloc(x): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamPinXCap_ = xBytes;
        }
        std::memcpy(streamPinX_, hostX, xBytes);
        if (g_stream == nullptr) {
            cudaStreamCreate(&g_stream);
        }
        e = cudaMemcpyAsync(streamX_, streamPinX_, xBytes,
                            cudaMemcpyHostToDevice, g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvStream: copy activation: ") +
                     cudaGetErrorString(e);
            return false;
        }

        launchQGemv(static_cast<int>(ggmlType), wDev,
                    static_cast<const float *>(streamX_),
                    static_cast<float *>(streamO_), rows, cols, rowBytes,
                    static_cast<uint32_t>(blocksPerRow), q8k_, q8kBytes_);
        // One stream for copies and kernel: the stream sync after the D2H
        // covers the kernel, so no device-wide sync is needed here (it was
        // ~100 us per call, ~100 ms/token over ~960 expert GEMVs).

        const uint64_t oBytes = static_cast<uint64_t>(rows) * sizeof(float);
        if (streamPinOCap_ < oBytes) {
            if (streamPinO_) cudaFreeHost(streamPinO_);
            streamPinO_ = nullptr;
            streamPinOCap_ = 0;
            e = cudaHostAlloc(&streamPinO_, oBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvStream: cudaHostAlloc(out): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamPinOCap_ = oBytes;
        }
        e = cudaMemcpyAsync(streamPinO_, streamO_, oBytes,
                            cudaMemcpyDeviceToHost, g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvStream: copy result: ") + cudaGetErrorString(e);
            return false;
        }
        e = cudaStreamSynchronize(g_stream);
        std::memcpy(hostOut, streamPinO_, oBytes);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvStream: copy result: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    GPUModel::~GPUModel() { destroy(); }

    bool GPUModel::gemvHostParity(uint32_t ggmlType, const uint8_t *wHost,
                                  uint32_t rows, uint32_t cols,
                                  const float *xHost, float *outHost,
                                  std::string &errMsg) {
        if (wHost == nullptr || xHost == nullptr || outHost == nullptr ||
            rows == 0 || cols == 0) {
            errMsg = "gemvHostParity: null buffer or empty shape";
            return false;
        }
        const uint32_t blockSize = ggmlBlockSize(ggmlType);
        const uint32_t typeSize = ggmlTypeSize(ggmlType);
        if (blockSize == 0 || typeSize == 0) {
            errMsg = "gemvHostParity: unmapped GGML type";
            return false;
        }
        const uint64_t blocksPerRow =
                (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
        const uint64_t rowBytes = blocksPerRow * typeSize;
        const uint64_t wBytes = rowBytes * rows;

        void *wDev = nullptr;
        void *xDev = nullptr;
        void *oDev = nullptr;
        auto cleanup = [&](const char *what, cudaError_t e) {
            if (wDev) cudaFree(wDev);
            if (xDev) cudaFree(xDev);
            if (oDev) cudaFree(oDev);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvHostParity: ") + what + ": " +
                         cudaGetErrorString(e);
                return false;
            }
            return true;
        };
        cudaError_t e = cudaMalloc(&wDev, wBytes);
        if (e != cudaSuccess) return cleanup("cudaMalloc(w)", e);
        e = cudaMalloc(&xDev, static_cast<size_t>(cols) * sizeof(float));
        if (e != cudaSuccess) return cleanup("cudaMalloc(x)", e);
        e = cudaMalloc(&oDev, static_cast<size_t>(rows) * sizeof(float));
        if (e != cudaSuccess) return cleanup("cudaMalloc(out)", e);
        e = cudaMemcpy(wDev, wHost, wBytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return cleanup("copy weights", e);
        e = cudaMemcpy(xDev, xHost, static_cast<size_t>(cols) * sizeof(float),
                       cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return cleanup("copy activation", e);
        e = cudaMemset(oDev, 0, static_cast<size_t>(rows) * sizeof(float));
        if (e != cudaSuccess) return cleanup("zero output", e);

        launchQGemv(static_cast<int>(ggmlType), wDev, static_cast<const float *>(xDev),
                    static_cast<float *>(oDev), rows, cols,
                    static_cast<uint32_t>(rowBytes),
                    static_cast<uint32_t>(blocksPerRow), q8k_, q8kBytes_);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return cleanup("kernel", e);
        e = cudaMemcpy(outHost, oDev, static_cast<size_t>(rows) * sizeof(float),
                       cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return cleanup("copy result", e);
        return cleanup("ok", cudaSuccess);
    }
}// namespace tinycoder::gpu

#endif// USE_CUDA
