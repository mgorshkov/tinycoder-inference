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
 * TinyCoder CUDA GPU offload engine -- qwen4 shared Q6_K LM head.
 *
 * The target token head, the target verification-batch head and the native
 * MTP draft head share one device-in/out LM head.  The head resolves the
 * whole matrix into the GPUModel stream cache first and refuses when it does
 * not fit; gemmGrouped/gemvDevice then use the resident entry instead of the
 * implicit whole-matrix streaming path.  A CUDA failure after that preflight
 * is Error, not a budget refusal.
 */

#ifdef USE_CUDA

#include "GPUComputeInternal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace tinycoder::gpu {
    namespace {
        bool qwen4LmHeadTypeSupported(uint32_t type) {
            // Stage 1 is the qwen4 Q6_K output.weight head.  Other LM-head
            // types keep the existing target/MTP fallback rather than entering
            // an unmeasured shared-head path.
            return type == kTypeQ6K;
        }

        Qwen4LmHeadStatus qwen4LmHeadPreflight(
                uint32_t nRows, uint32_t type, const uint8_t *hostW,
                uint32_t rowBytes, uint32_t rows, uint32_t cols,
                std::string &errMsg, bool requireInt8Gemv) {
            if (hostW == nullptr || rows == 0 || cols == 0 || rowBytes == 0) {
                errMsg = "qwen4LmHead: null buffer or empty shape";
                return Qwen4LmHeadStatus::Refused;
            }
            const uint32_t blockSize = ggmlBlockSize(type);
            const uint32_t typeSize = ggmlTypeSize(type);
            if (blockSize == 0 || typeSize == 0 ||
                !qwen4LmHeadTypeSupported(type)) {
                errMsg = "qwen4LmHead: unsupported LM head type";
                return Qwen4LmHeadStatus::Refused;
            }
            const uint64_t blocksPerRow =
                    (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
            const uint64_t expectedRowBytes = blocksPerRow * typeSize;
            if (expectedRowBytes != rowBytes) {
                errMsg = "qwen4LmHead: rowBytes does not match shape";
                return Qwen4LmHeadStatus::Refused;
            }
            // The nRows==1 gemvDevice path uses int8Gemv directly and has no
            // Q8_K fallback.  int8Gemv refuses before launching when the Q6_K
            // int8 path or the int8 engine is disabled; that is a capability
            // refusal, not a device failure, so the caller may use its
            // existing head.  The nRows>1 gemmGrouped path keeps its own
            // per-token Q8_K fallback.
            if (requireInt8Gemv && nRows == 1 && !int8GemvQ6KUsable()) {
                errMsg = "qwen4LmHead: Q6_K int8 GEMV unavailable";
                return Qwen4LmHeadStatus::Refused;
            }
            return Qwen4LmHeadStatus::Ok;
        }
    }// namespace

    Qwen4LmHeadStatus GPUModel::qwen4LmHeadDev(
            uint32_t nRows, const float *devHidden, uint32_t type,
            const uint8_t *hostW, uint32_t rowBytes, uint32_t rows,
            uint32_t cols, float *hostLogits, std::string &errMsg,
            bool q8kPath) {
        if (nRows == 0 || devHidden == nullptr || hostLogits == nullptr) {
            errMsg = "qwen4LmHeadDev: null buffer or empty shape";
            return Qwen4LmHeadStatus::Refused;
        }
        const auto preflight = qwen4LmHeadPreflight(
                nRows, type, hostW, rowBytes, rows, cols, errMsg, !q8kPath);
        if (preflight != Qwen4LmHeadStatus::Ok) return preflight;

        const uint64_t wBytes =
                static_cast<uint64_t>(rows) * static_cast<uint64_t>(rowBytes);
        const uint64_t key = streamCacheKey(hostW, type, 0, rows, cols);
        auto it = streamCache_.find(key);
        if (it != streamCache_.end() && it->second.bytes >= wBytes) {
            it->second.lastUse = ++streamClock_;
        } else {
            ensureStreamCacheBudget();
            if (streamCacheBytes_ + wBytes > streamCacheBudget_) {
                errMsg = "qwen4LmHeadDev: stream cache budget";
                return Qwen4LmHeadStatus::Refused;
            }
            if (it != streamCache_.end()) {
                if (it->second.dev != nullptr) cudaFree(it->second.dev);
                streamCacheBytes_ -= it->second.bytes;
                streamCache_.erase(it);
            }
            void *wDev = nullptr;
            cudaError_t e = cudaMalloc(&wDev, wBytes);
            if (e == cudaSuccess) {
                e = cudaMemcpy(wDev, hostW, wBytes, cudaMemcpyHostToDevice);
            }
            if (e != cudaSuccess) {
                if (wDev != nullptr) cudaFree(wDev);
                errMsg = std::string("qwen4LmHeadDev: weight upload: ") +
                         cudaGetErrorString(e);
                return Qwen4LmHeadStatus::Error;
            }
            streamCache_[key] = {wDev, wBytes, ++streamClock_, {}};
            streamCacheBytes_ += wBytes;
        }
        void *wDev = nullptr;
        {
            const auto resident = streamCache_.find(key);
            if (resident != streamCache_.end()) wDev = resident->second.dev;
        }
        if (wDev == nullptr) {
            errMsg = "qwen4LmHeadDev: resident weight missing";
            return Qwen4LmHeadStatus::Error;
        }

        const uint64_t logitRows =
                static_cast<uint64_t>(nRows) * static_cast<uint64_t>(rows);
        if (q4LmHeadLogitsCap_ < logitRows) {
            if (q4LmHeadLogits_ != nullptr) cudaFree(q4LmHeadLogits_);
            q4LmHeadLogits_ = nullptr;
            q4LmHeadLogitsCap_ = 0;
            cudaError_t e = cudaMalloc(
                    &q4LmHeadLogits_,
                    static_cast<size_t>(logitRows) * sizeof(float));
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4LmHeadDev: cudaMalloc(logits): ") +
                         cudaGetErrorString(e);
                return Qwen4LmHeadStatus::Error;
            }
            q4LmHeadLogitsCap_ = logitRows;
        }

        if (nRows == 1 && !q8kPath) {
            std::string gerr;
            if (!gemvDevice(type, hostW, rowBytes, rows, cols, devHidden,
                            q4LmHeadLogits_, gerr)) {
                errMsg = "qwen4LmHeadDev: " + gerr;
                return Qwen4LmHeadStatus::Error;
            }
        } else {
            // The target batch path must reproduce gemvStream's per-token
            // arithmetic (int8 Q8_1 GEMV when available).  Chunks of at most
            // four activation rows keep the four-warp reduction geometry of
            // the single-token launch, so each (token, row) logit is
            // bit-identical.  The MTP/Q8_K path and the no-int8 fallback use
            // the grouped Q8_K GEMM, which matches the Q8_K reference.
            bool done = false;
            if (!q8kPath && int8GemvQ6KUsable()) {
                done = true;
                for (uint32_t off = 0; off < nRows; off += 4u) {
                    const uint32_t chunk = std::min<uint32_t>(4u, nRows - off);
                    if (!int8Gemv(type, wDev,
                                  devHidden + static_cast<size_t>(off) * cols,
                                  q4LmHeadLogits_ +
                                          static_cast<size_t>(off) * rows,
                                  chunk, rows, cols,
                                  reinterpret_cast<void *>(g_stream))) {
                        done = false;
                        break;
                    }
                }
            }
            if (!done) {
                std::string gerr;
                if (!gemmGrouped(type, hostW, rowBytes, 0, rows, cols, nRows,
                                 nullptr, nullptr, gerr, devHidden,
                                 q4LmHeadLogits_)) {
                    errMsg = "qwen4LmHeadDev: " + gerr;
                    return Qwen4LmHeadStatus::Error;
                }
            }
        }

        cudaError_t e = cudaStreamSynchronize(g_stream);
        if (e == cudaSuccess) {
            e = cudaMemcpy(hostLogits, q4LmHeadLogits_,
                           static_cast<size_t>(logitRows) * sizeof(float),
                           cudaMemcpyDeviceToHost);
        }
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4LmHeadDev: download: ") +
                     cudaGetErrorString(e);
            return Qwen4LmHeadStatus::Error;
        }
        return Qwen4LmHeadStatus::Ok;
    }

    Qwen4LmHeadStatus GPUModel::qwen4LmHeadHost(
            uint32_t nRows, const float *hostHidden, uint32_t type,
            const uint8_t *hostW, uint32_t rowBytes, uint32_t rows,
            uint32_t cols, float *hostLogits, std::string &errMsg) {
        if (nRows == 0 || hostHidden == nullptr || hostLogits == nullptr) {
            errMsg = "qwen4LmHeadHost: null buffer or empty shape";
            return Qwen4LmHeadStatus::Refused;
        }
        const auto preflight = qwen4LmHeadPreflight(
                nRows, type, hostW, rowBytes, rows, cols, errMsg, false);
        if (preflight != Qwen4LmHeadStatus::Ok) return preflight;
        // Budget-refuse before allocating the input scratch as well, so a
        // cache-tight Refused performs no device allocation.  This is the same
        // entry/budget test qwen4LmHeadDev applies before it inserts the
        // resident LM-head matrix.
        {
            const uint64_t wBytes = static_cast<uint64_t>(rows) *
                                    static_cast<uint64_t>(rowBytes);
            const uint64_t key =
                    streamCacheKey(hostW, type, 0, rows, cols);
            auto it = streamCache_.find(key);
            if (!(it != streamCache_.end() && it->second.bytes >= wBytes)) {
                ensureStreamCacheBudget();
                if (streamCacheBytes_ + wBytes > streamCacheBudget_) {
                    errMsg = "qwen4LmHeadHost: stream cache budget";
                    return Qwen4LmHeadStatus::Refused;
                }
            }
        }
        const uint64_t needX = static_cast<uint64_t>(nRows) *
                               static_cast<uint64_t>(cols);
        if (q4LmHeadXCap_ < needX) {
            if (q4LmHeadX_ != nullptr) cudaFree(q4LmHeadX_);
            q4LmHeadX_ = nullptr;
            q4LmHeadXCap_ = 0;
            cudaError_t e = cudaMalloc(
                    &q4LmHeadX_, static_cast<size_t>(needX) * sizeof(float));
            if (e != cudaSuccess) {
                errMsg = std::string("qwen4LmHeadHost: cudaMalloc(input): ") +
                         cudaGetErrorString(e);
                return Qwen4LmHeadStatus::Error;
            }
            q4LmHeadXCap_ = needX;
        }
        cudaError_t e = cudaMemcpy(
                q4LmHeadX_, hostHidden,
                static_cast<size_t>(needX) * sizeof(float),
                cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            errMsg = std::string("qwen4LmHeadHost: input upload: ") +
                     cudaGetErrorString(e);
            return Qwen4LmHeadStatus::Error;
        }
        return qwen4LmHeadDev(nRows, q4LmHeadX_, type, hostW, rowBytes, rows,
                              cols, hostLogits, errMsg, /*q8kPath=*/true);
    }

    uint64_t GPUModel::qwen4GraphScratchSignature() const {
        // Shared streamed-GEMV/GEMM and qwen4 front scratch that token-graph
        // nodes can freeze.  q8kBatch_ is included because gemmGrouped uses
        // it for the resident batched path.
        return qwen4ScratchSignatureMix(
                {streamW_, streamX_, streamO_, streamPinW_, streamPinX_,
                 streamPinO_, streamRowIdxDev_, streamQ81_, streamMoeWgtDev_,
                 moeAccDev_, q4LoInjDev_, q4QkvDev_, q4GdnBetaAlphaDev_,
                 q4GdnBetaDev_, q4GdnDecayDev_, q4GdnFrontDev_, q4ShexpDev_,
                 q4ShexpSgDev_, q4ShexpPin_, q8k_, q8kBatch_});
    }

    void GPUModel::qwen4HeadRelease() {
        if (q4LmHeadX_ != nullptr) cudaFree(q4LmHeadX_);
        if (q4LmHeadLogits_ != nullptr) cudaFree(q4LmHeadLogits_);
        q4LmHeadX_ = nullptr;
        q4LmHeadLogits_ = nullptr;
        q4LmHeadXCap_ = 0;
        q4LmHeadLogitsCap_ = 0;
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
