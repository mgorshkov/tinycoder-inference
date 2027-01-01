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

// GPUComputeQwen4GdnState.cu -- device-resident qwen4 GDN state for a batch
// prefill.  The batch front uploads each recurrent layer's host state and conv
// history once, the qwen4GdnFrontDev device-state mode keeps them on device,
// and the batch end downloads once.  This removes the per-layer state/conv
// round trips and the per-layer stream sync while keeping the qwen35 scan's
// arithmetic order (the gate-approved one).

#include "gpu/Qwen4GdnState.hpp"

#ifdef USE_CUDA

#include "GPUComputeInternal.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstring>
#include <string>
#include <unordered_map>

namespace tinycoder::gpu {
    namespace {
        constexpr uint32_t kQ4GdnLayerCap = 256u;

        std::array<std::atomic<uint64_t>, kQ4GdnLayerCap> &hostGenerations() {
            static std::array<std::atomic<uint64_t>, kQ4GdnLayerCap> gen{};
            return gen;
        }

        uint64_t hostGenerationFor(uint32_t layer) {
            if (layer >= kQ4GdnLayerCap) return 0u;
            return hostGenerations()[layer].load(std::memory_order_acquire);
        }

        struct GdnLayerState {
            float *stateDev = nullptr;
            float *convDev[2] = {nullptr, nullptr};
            float *statePin = nullptr;
            float *convPin[2] = {nullptr, nullptr};
            float *betaPin = nullptr;
            uint32_t convIn = 0;
            uint32_t nTok = 0;
            uint32_t nVHeads = 0;
            uint32_t headV = 0;
            uint32_t convChannels = 0;
            uint32_t convKernel = 0;
            uint64_t stateBytes = 0;
            uint64_t convBytes = 0;
            uint64_t betaBytes = 0;
            float *hostState = nullptr;
            float *hostConv = nullptr;
            bool pendingDownload = false;
            bool deviceCurrent = false;
            uint64_t hostGeneration = 0;
        };

        std::unordered_map<uint32_t, GdnLayerState> &gdnStateCache() {
            thread_local std::unordered_map<uint32_t, GdnLayerState> cache;
            return cache;
        }

        void freeGdnLayer(GdnLayerState &l) {
            if (l.stateDev) cudaFree(l.stateDev);
            if (l.convDev[0]) cudaFree(l.convDev[0]);
            if (l.convDev[1]) cudaFree(l.convDev[1]);
            if (l.statePin) cudaFreeHost(l.statePin);
            if (l.convPin[0]) cudaFreeHost(l.convPin[0]);
            if (l.convPin[1]) cudaFreeHost(l.convPin[1]);
            if (l.betaPin) cudaFreeHost(l.betaPin);
            l = GdnLayerState{};
        }

        bool allocGdnLayer(GdnLayerState &l, uint32_t layer,
                           uint32_t nVHeads, uint32_t headV,
                           uint32_t convChannels, uint32_t convKernel,
                           std::string &errMsg) {
            const uint32_t convHist = convKernel - 1u;
            const uint64_t stateBytes =
                    static_cast<uint64_t>(nVHeads) * headV * headV *
                    sizeof(float);
            const uint64_t convBytes = static_cast<uint64_t>(convHist) *
                                       convChannels * sizeof(float);
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            freeGdnLayer(l);
            cudaError_t ce = cudaMalloc(&l.stateDev, stateBytes);
            if (ce == cudaSuccess) ce = cudaMalloc(&l.convDev[0], convBytes);
            if (ce == cudaSuccess) ce = cudaMalloc(&l.convDev[1], convBytes);
            if (ce == cudaSuccess) {
                ce = cudaHostAlloc(&l.statePin, stateBytes,
                                   cudaHostAllocDefault);
            }
            if (ce == cudaSuccess) {
                ce = cudaHostAlloc(&l.convPin[0], convBytes,
                                   cudaHostAllocDefault);
            }
            if (ce == cudaSuccess) {
                ce = cudaHostAlloc(&l.convPin[1], convBytes,
                                   cudaHostAllocDefault);
            }
            if (ce != cudaSuccess) {
                freeGdnLayer(l);
                errMsg = std::string("qwen4GdnState: allocation for layer ") +
                         std::to_string(layer) + ": " +
                         cudaGetErrorString(ce);
                return false;
            }
            l.nTok = 0;
            l.nVHeads = nVHeads;
            l.headV = headV;
            l.convChannels = convChannels;
            l.convKernel = convKernel;
            l.stateBytes = stateBytes;
            l.convBytes = convBytes;
            l.betaBytes = 0;
            l.convIn = 0;
            l.pendingDownload = false;
            return true;
        }

    }// namespace

    bool qwen4GdnStateUpload(uint32_t layer, const float *hostState,
                             const float *hostConv, uint32_t nTok,
                             uint32_t nVHeads, uint32_t headV,
                             uint32_t convChannels, uint32_t convKernel,
                             bool skipIfCurrent, std::string &errMsg) {
        if (hostState == nullptr || hostConv == nullptr || nTok == 0u ||
            nVHeads == 0u || headV == 0u || convChannels == 0u ||
            convKernel < 2u || g_stream == nullptr) {
            errMsg = "qwen4GdnStateUpload: null buffer or empty shape";
            return false;
        }
        auto &cache = gdnStateCache();
        GdnLayerState &l = cache[layer];
        const bool sameShape = l.nVHeads == nVHeads && l.headV == headV &&
                               l.convChannels == convChannels &&
                               l.convKernel == convKernel;
        const uint64_t betaBytes =
                (static_cast<uint64_t>(2u) * nTok * nVHeads + headV) *
                sizeof(float);
        auto ensureBetaPin = [&]() -> bool {
            if (l.betaPin != nullptr && l.betaBytes >= betaBytes) return true;
            if (l.betaPin != nullptr) {
                if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
                cudaFreeHost(l.betaPin);
                l.betaPin = nullptr;
                l.betaBytes = 0;
            }
            cudaError_t ce = cudaHostAlloc(&l.betaPin, betaBytes,
                                           cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnStateUpload: beta pin: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            l.betaBytes = betaBytes;
            return true;
        };
        // The token decode can make the device state current without updating
        // the host mirror; a later batch (which may have a different nTok)
        // must keep using that device state instead of overwriting it with the
        // stale host copy.  Do not reset convIn or the state/conv buffers.
        const uint64_t generation = hostGenerationFor(layer);
        if (skipIfCurrent && l.deviceCurrent && l.stateDev != nullptr &&
            sameShape && l.hostGeneration == generation) {
            if (!ensureBetaPin()) return false;
            l.nTok = nTok;
            return true;
        }
        if (!sameShape || l.stateDev == nullptr) {
            if (!allocGdnLayer(l, layer, nVHeads, headV, convChannels,
                               convKernel, errMsg)) {
                return false;
            }
        }
        if (!ensureBetaPin()) return false;
        l.nTok = nTok;
        l.pendingDownload = false;
        l.deviceCurrent = true;
        l.hostGeneration = generation;
        l.hostState = nullptr;
        l.hostConv = nullptr;
        l.convIn = 0;
        std::memcpy(l.statePin, hostState, l.stateBytes);
        std::memcpy(l.convPin[0], hostConv, l.convBytes);
        cudaError_t ce = cudaMemcpyAsync(l.stateDev, l.statePin, l.stateBytes,
                                         cudaMemcpyHostToDevice, g_stream);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(l.convDev[0], l.convPin[0], l.convBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4GdnStateUpload: upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    bool qwen4GdnStatePointers(uint32_t layer, float *&stateDev,
                               const float *&convInDev, float *&convOutDev,
                               std::string &errMsg) {
        auto &cache = gdnStateCache();
        auto it = cache.find(layer);
        if (it == cache.end() || it->second.stateDev == nullptr) {
            errMsg = "qwen4GdnStatePointers: layer not uploaded";
            return false;
        }
        GdnLayerState &l = it->second;
        stateDev = l.stateDev;
        convInDev = l.convDev[l.convIn];
        convOutDev = l.convDev[1u - l.convIn];
        return true;
    }

    bool qwen4GdnStatePin(uint32_t layer, float *&hostPin,
                          std::string &errMsg) {
        auto &cache = gdnStateCache();
        auto it = cache.find(layer);
        if (it == cache.end() || it->second.betaPin == nullptr) {
            errMsg = "qwen4GdnStatePin: layer not uploaded";
            return false;
        }
        hostPin = it->second.betaPin;
        return true;
    }

    void qwen4GdnStateCommit(uint32_t layer) {
        auto &cache = gdnStateCache();
        auto it = cache.find(layer);
        if (it != cache.end()) {
            it->second.convIn = 1u - it->second.convIn;
        }
    }

    bool qwen4GdnStateConvIn(uint32_t layer, uint32_t &convIn,
                             std::string &errMsg) {
        auto &cache = gdnStateCache();
        auto it = cache.find(layer);
        if (it == cache.end() || it->second.stateDev == nullptr) {
            errMsg = "qwen4GdnStateConvIn: layer not uploaded";
            return false;
        }
        convIn = it->second.convIn & 1u;
        return true;
    }

    bool qwen4GdnStateSetConvIn(uint32_t layer, uint32_t convIn,
                                std::string &errMsg) {
        auto &cache = gdnStateCache();
        auto it = cache.find(layer);
        if (it == cache.end() || it->second.stateDev == nullptr) {
            errMsg = "qwen4GdnStateSetConvIn: layer not uploaded";
            return false;
        }
        it->second.convIn = convIn & 1u;
        return true;
    }

    bool qwen4GdnStateCurrent(uint32_t layer, bool &current,
                              std::string &errMsg) {
        auto &cache = gdnStateCache();
        auto it = cache.find(layer);
        if (it == cache.end() || it->second.stateDev == nullptr) {
            errMsg = "qwen4GdnStateCurrent: layer not uploaded";
            return false;
        }
        current = it->second.deviceCurrent &&
                  it->second.hostGeneration == hostGenerationFor(layer);
        return true;
    }

    void qwen4GdnInvalidateHostLayer(uint32_t layer) {
        if (layer < kQ4GdnLayerCap) {
            hostGenerations()[layer].fetch_add(1, std::memory_order_acq_rel);
        }
    }

    void qwen4GdnInvalidateHostState() {
        for (auto &g: hostGenerations()) {
            g.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    bool qwen4GdnStateDownload(uint32_t layer, float *hostState,
                               float *hostConv, std::string &errMsg) {
        if (hostState == nullptr || hostConv == nullptr ||
            g_stream == nullptr) {
            errMsg = "qwen4GdnStateDownload: null buffer";
            return false;
        }
        auto &cache = gdnStateCache();
        auto it = cache.find(layer);
        if (it == cache.end() || it->second.stateDev == nullptr) {
            errMsg = "qwen4GdnStateDownload: layer not uploaded";
            return false;
        }
        GdnLayerState &l = it->second;
        cudaError_t ce = cudaMemcpyAsync(l.statePin, l.stateDev, l.stateBytes,
                                         cudaMemcpyDeviceToHost, g_stream);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(l.convPin[l.convIn], l.convDev[l.convIn],
                                 l.convBytes, cudaMemcpyDeviceToHost,
                                 g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4GdnStateDownload: download: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        l.hostState = hostState;
        l.hostConv = hostConv;
        l.pendingDownload = true;
        return true;
    }

    bool qwen4GdnStateFinish(std::string &errMsg) {
        auto &cache = gdnStateCache();
        if (g_stream != nullptr) {
            cudaError_t ce = cudaStreamSynchronize(g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4GdnStateFinish: sync: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        for (auto &kv: cache) {
            GdnLayerState &l = kv.second;
            if (!l.pendingDownload) continue;
            std::memcpy(l.hostState, l.statePin, l.stateBytes);
            std::memcpy(l.hostConv, l.convPin[l.convIn], l.convBytes);
            l.pendingDownload = false;
            l.hostState = nullptr;
            l.hostConv = nullptr;
        }
        return true;
    }

    void qwen4GdnStateRelease() {
        if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
        auto &cache = gdnStateCache();
        for (auto &kv: cache) {
            freeGdnLayer(kv.second);
        }
        cache.clear();
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
