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
    bool GPUModel::gemvGathered(uint32_t ggmlType, const uint8_t *const *slices,
                                uint32_t sliceRows, uint32_t nSlices,
                                uint32_t rowBytes, uint32_t cols,
                                const float *hostX, float *hostOut,
                                std::string &errMsg) {
        if (slices == nullptr || hostX == nullptr || hostOut == nullptr ||
            sliceRows == 0 || nSlices == 0 || cols == 0 || rowBytes == 0) {
            errMsg = "gemvGathered: null buffer or empty shape";
            return false;
        }
        const uint32_t blockSize = ggmlBlockSize(ggmlType);
        const uint32_t typeSize = ggmlTypeSize(ggmlType);
        if (blockSize == 0 || typeSize == 0) {
            errMsg = "gemvGathered: unmapped GGML type";
            return false;
        }
        const uint64_t blocksPerRow =
                (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
        const uint32_t rows = sliceRows * nSlices;
        const uint64_t sliceBytes = static_cast<uint64_t>(sliceRows) * rowBytes;
        const uint64_t wBytes = sliceBytes * nSlices;

        if (streamPinWCap_ < wBytes) {
            if (streamPinW_) cudaFreeHost(streamPinW_);
            streamPinW_ = nullptr;
            streamPinWCap_ = 0;
            cudaError_t e = cudaHostAlloc(&streamPinW_, wBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaHostAlloc: ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamPinWCap_ = wBytes;
        }
        for (uint32_t s = 0; s < nSlices; ++s) {
            std::memcpy(static_cast<uint8_t *>(streamPinW_) + s * sliceBytes,
                        slices[s], sliceBytes);
        }

        if (streamWCap_ < wBytes) {
            if (streamW_) cudaFree(streamW_);
            streamW_ = nullptr;
            streamWCap_ = 0;
            cudaError_t e = cudaMalloc(&streamW_, wBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaMalloc(w): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamWCap_ = wBytes;
        }
        const uint64_t xBytes = static_cast<uint64_t>(cols) * sizeof(float);
        if (streamPinXCap_ < xBytes) {
            if (streamPinX_) cudaFreeHost(streamPinX_);
            streamPinX_ = nullptr;
            streamPinXCap_ = 0;
            cudaError_t e = cudaHostAlloc(&streamPinX_, xBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaHostAlloc(x): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamPinXCap_ = xBytes;
        }
        std::memcpy(streamPinX_, hostX, xBytes);
        const uint64_t oBytes = static_cast<uint64_t>(rows) * sizeof(float);
        if (streamOCap_ < oBytes) {
            if (streamO_) cudaFree(streamO_);
            streamO_ = nullptr;
            streamOCap_ = 0;
            cudaError_t e = cudaMalloc(&streamO_, oBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaMalloc(out): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamOCap_ = oBytes;
        }
        if (streamXCap_ < xBytes) {
            if (streamX_) cudaFree(streamX_);
            streamX_ = nullptr;
            cudaError_t e = cudaMalloc(&streamX_, xBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaMalloc(x): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamXCap_ = xBytes;
        }
        if (streamPinOCap_ < oBytes) {
            if (streamPinO_) cudaFreeHost(streamPinO_);
            streamPinO_ = nullptr;
            streamPinOCap_ = 0;
            cudaError_t e = cudaHostAlloc(&streamPinO_, oBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaHostAlloc(out): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamPinOCap_ = oBytes;
        }
        if (g_stream == nullptr) cudaStreamCreate(&g_stream);
        cudaError_t e = cudaMemcpyAsync(streamW_, streamPinW_, wBytes,
                                        cudaMemcpyHostToDevice, g_stream);
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(streamX_, streamPinX_, xBytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e != cudaSuccess) {
            errMsg = std::string("gemvGathered: upload: ") + cudaGetErrorString(e);
            return false;
        }
        launchQGemv(static_cast<int>(ggmlType), streamW_,
                    static_cast<const float *>(streamX_),
                    static_cast<float *>(streamO_), rows, cols, rowBytes,
                    static_cast<uint32_t>(blocksPerRow), q8k_, q8kBytes_);
        e = cudaMemcpyAsync(streamPinO_, streamO_, oBytes, cudaMemcpyDeviceToHost,
                            g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvGathered: copy result: ") +
                     cudaGetErrorString(e);
            return false;
        }
        e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvGathered: sync: ") + cudaGetErrorString(e);
            return false;
        }
        std::memcpy(hostOut, streamPinO_, oBytes);
        return true;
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
                               std::string &errMsg) {
        if (hostW == nullptr || hostX == nullptr || hostOut == nullptr || rows == 0 ||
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
        static double ggStageMs = 0.0, ggGemmMs = 0.0, ggDownMs = 0.0;
        static uint64_t ggCalls = 0;
        const auto ggT0 = std::chrono::steady_clock::now();

        // A whole-matrix request (rowStart == 0) is served from the resident
        // cache under the same key and byte budget gemvStream uses: the
        // layer-major front applies each of its matrices once per layer, so
        // without this the front would be re-staged once per layer per pass.
        // A row slice (an expert) is consumed once per layer and stays streamed.
        void *wDev = nullptr;
        bool resident = false;
        if (rowStart == 0) {
            const uint64_t key = reinterpret_cast<uint64_t>(hostW) ^
                                 (static_cast<uint64_t>(ggmlType) << 56) ^
                                 (static_cast<uint64_t>(rows) << 24) ^
                                 static_cast<uint64_t>(cols);
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= wBytes) {
                wDev = it->second.dev;
                it->second.lastUse = ++streamClock_;
                resident = true;
            } else {
                if (streamCacheBudget_ == 0) {
                    const char *be = std::getenv("TINYCODER_QWEN4_GPU_CACHE_MB");
                    streamCacheBudget_ =
                            (be != nullptr ? static_cast<uint64_t>(std::atoll(be))
                                           : 7168ull) *
                            1024ull * 1024ull;
                }
                if (streamCacheBytes_ + wBytes <= streamCacheBudget_) {
                    void *dev = nullptr;
                    e = cudaMalloc(&dev, wBytes);
                    if (e == cudaSuccess) {
                        e = cudaMemcpy(dev, hostW, wBytes, cudaMemcpyHostToDevice);
                        if (e == cudaSuccess) {
                            streamCache_[key] = {dev, wBytes, ++streamClock_};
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
        if (!resident) {
            // Weight slice: device scratch + pinned staging.
            if (streamWCap_ < wBytes) {
                if (streamW_) cudaFree(streamW_);
                streamW_ = nullptr;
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

        // Activation: device scratch + pinned staging.
        if (streamXCap_ < xBytes) {
            if (streamX_) cudaFree(streamX_);
            streamX_ = nullptr;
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

        // Result: device scratch + pinned staging.
        if (streamOCap_ < oBytes) {
            if (streamO_) cudaFree(streamO_);
            streamO_ = nullptr;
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

        // Q8_K activation scratch for launchQGemm, one block-row per token.
        const uint64_t q8kNeed =
                static_cast<uint64_t>(m) * blocksPerRow * kQ8K_STRIDE;
        if (q8kBatch_ == nullptr || q8kBatchBytes_ < q8kNeed) {
            if (q8kBatch_) cudaFree(q8kBatch_);
            q8kBatch_ = nullptr;
            q8kBatchBytes_ = 0;
            e = cudaMalloc(&q8kBatch_, q8kNeed);
            if (e != cudaSuccess) {
                errMsg = std::string("gemmGrouped: cudaMalloc(q8k): ") +
                         cudaGetErrorString(e);
                return false;
            }
            q8kBatchBytes_ = q8kNeed;
        }

        if (g_stream == nullptr) cudaStreamCreate(&g_stream);
        if (!resident) {
            e = cudaMemcpyAsync(streamW_, streamPinW_, wBytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(streamX_, streamPinX_, xBytes,
                                cudaMemcpyHostToDevice, g_stream);
        }
        if (e != cudaSuccess) {
            errMsg = std::string("gemmGrouped: upload: ") + cudaGetErrorString(e);
            return false;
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
        bool ok = ggRowGemv ? false
                            : launchQGemm(
                                      static_cast<int>(ggmlType), wDev,
                                      static_cast<const float *>(streamX_),
                                      static_cast<float *>(streamO_), m, rows,
                                      cols, rowBytes,
                                      static_cast<uint32_t>(blocksPerRow),
                                      q8kBatch_, q8kBatchBytes_);
        if (!ok) {
            // launchQGemm covers the K/IQ quants, plus the int8 tensor-core path
            // for Q4_K/Q5_K/Q6_K/Q8_0 when seqLen >= 8.  Q8_0 below that (and any
            // type it does not cover) has no batched kernel, so fall back to one
            // GEMV per activation row -- correct, just slower.  A fault inside a
            // GEMV surfaces at the sync below.
            const float *xg = static_cast<const float *>(streamX_);
            float *og = static_cast<float *>(streamO_);
            for (uint32_t i = 0; i < m; ++i) {
                launchQGemv(static_cast<int>(ggmlType), wDev,
                            xg + static_cast<size_t>(i) * cols,
                            og + static_cast<size_t>(i) * rows, rows, cols, rowBytes,
                            static_cast<uint32_t>(blocksPerRow), q8k_, q8kBytes_);
            }
            ok = true;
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

    void GPUModel::clearGpuStreamCache() {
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
        const bool cacheable = (rowStart == 0);
        const uint64_t key = reinterpret_cast<uint64_t>(hostW) ^
                             (static_cast<uint64_t>(ggmlType) << 56) ^
                             (static_cast<uint64_t>(rows) << 24) ^
                             static_cast<uint64_t>(cols);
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
                // Default budget: leave ~3 GB of the 11 GB card for activations,
                // KV and the driver; the env var can shrink or disable it.
                if (streamCacheBudget_ == 0) {
                    const char *be = std::getenv("TINYCODER_QWEN4_GPU_CACHE_MB");
                    streamCacheBudget_ =
                            (be != nullptr ? static_cast<uint64_t>(std::atoll(be))
                                           : 7168ull) *
                            1024ull * 1024ull;
                }
                if (streamCacheBytes_ + wBytes <= streamCacheBudget_) {
                    e = cudaMalloc(&wDev, wBytes);
                    if (e == cudaSuccess) {
                        e = cudaMemcpy(wDev, hostW + static_cast<size_t>(rowStart) * rowBytes,
                                       wBytes, cudaMemcpyHostToDevice);
                        if (e == cudaSuccess) {
                            streamCache_[key] = {wDev, wBytes, ++streamClock_};
                            streamCacheBytes_ += wBytes;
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
