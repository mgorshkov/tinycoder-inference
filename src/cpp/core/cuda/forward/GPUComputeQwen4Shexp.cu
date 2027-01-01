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

// GPUComputeQwen4Shexp.cu -- qwen4exp shared expert, fused on the device.
//
// The batched prefill's shared expert used to round-trip gate and up to the
// host for a std::exp SiLU (10.5M exp calls on a 512-token prompt), download the
// down result, and add it to the host MoE accumulator.  Here gate/up are
// written straight to device scratch, kSiluMul runs in-place, and the down
// projection reads that device product; only the final down result is
// downloaded for the host add.

#include "gpu/Qwen4Shexp.hpp"

#ifdef USE_CUDA

#include "GPUComputeInternal.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <string>

namespace tinycoder::gpu {
    namespace {
        struct Q4ShexpState {
            float *g = nullptr;
            float *u = nullptr;
            uint64_t bytes = 0;
        };

        Q4ShexpState &q4ShexpState() {
            thread_local Q4ShexpState s;
            return s;
        }

        bool ensureShexpScratch(uint64_t need) {
            Q4ShexpState &st = q4ShexpState();
            if (st.g != nullptr && st.u != nullptr && st.bytes >= need) {
                return true;
            }
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (st.g != nullptr) cudaFree(st.g);
            if (st.u != nullptr) cudaFree(st.u);
            st.g = nullptr;
            st.u = nullptr;
            st.bytes = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&st.g), need) !=
                cudaSuccess) {
                return false;
            }
            if (cudaMalloc(reinterpret_cast<void **>(&st.u), need) !=
                cudaSuccess) {
                cudaFree(st.g);
                st.g = nullptr;
                return false;
            }
            st.bytes = need;
            return true;
        }

    }// namespace

    bool qwen4ShexpBatch(GPUModel *gpu, uint32_t nTok, uint32_t hidden,
                         uint32_t sff, uint32_t gateType, const uint8_t *gateW,
                         uint32_t gateRowBytes, uint32_t upType,
                         const uint8_t *upW, uint32_t upRowBytes,
                         uint32_t downType, const uint8_t *downW,
                         uint32_t downRowBytes, const float *mixDev,
                         const float *hostGateInp, float *hostDown,
                         float *hostAcc, std::string &errMsg,
                         const float *devGateInp, bool deviceAccum) {
        if (gpu == nullptr || nTok == 0u || hidden == 0u || sff == 0u ||
            gateW == nullptr || upW == nullptr || downW == nullptr ||
            mixDev == nullptr ||
            (hostGateInp == nullptr && devGateInp == nullptr) ||
            (!deviceAccum && (hostDown == nullptr || hostAcc == nullptr)) ||
            gateRowBytes == 0u || upRowBytes == 0u || downRowBytes == 0u) {
            errMsg = "qwen4ShexpBatch: null buffer or empty shape";
            return false;
        }
        const uint64_t bytes =
                static_cast<uint64_t>(nTok) * sff * sizeof(float);
        if (!ensureShexpScratch(bytes)) {
            errMsg = "qwen4ShexpBatch: scratch allocation failed";
            return false;
        }
        Q4ShexpState &st = q4ShexpState();
        if (!gpu->gemmGrouped(gateType, gateW, gateRowBytes, 0u, sff, hidden,
                              nTok, nullptr, nullptr, errMsg, mixDev, st.g)) {
            return false;
        }
        if (!gpu->gemmGrouped(upType, upW, upRowBytes, 0u, sff, hidden, nTok,
                              nullptr, nullptr, errMsg, mixDev, st.u)) {
            return false;
        }
        const uint32_t n = nTok * sff;
        kSiluMul<<<(n + 255u) / 256u, 256, 0, g_stream>>>(st.g, st.u, n);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4ShexpBatch: silu: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        if (deviceAccum) {
            return gpu->qwen4ShexpDownDev(
                    nTok, hidden, downType, downW, downRowBytes, hidden, sff,
                    nullptr, hostGateInp, errMsg, st.g, devGateInp);
        }
        if (!gpu->gemmGrouped(downType, downW, downRowBytes, 0u, hidden, sff,
                              nTok, nullptr, hostDown, errMsg, st.g, nullptr)) {
            return false;
        }
        ThreadPool::current().parallelFor(
                0u, nTok, [&](uint32_t ti) {
                    const float sg =
                            1.0f / (1.0f + std::exp(-hostGateInp[ti]));
                    const float *d =
                            hostDown + static_cast<size_t>(ti) * hidden;
                    float *a = hostAcc + static_cast<size_t>(ti) * hidden;
                    for (uint32_t j = 0; j < hidden; ++j) a[j] += sg * d[j];
                });
        return true;
    }

    void qwen4ShexpRelease() {
        Q4ShexpState &st = q4ShexpState();
        if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
        if (st.g != nullptr) cudaFree(st.g);
        if (st.u != nullptr) cudaFree(st.u);
        st = Q4ShexpState{};
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
