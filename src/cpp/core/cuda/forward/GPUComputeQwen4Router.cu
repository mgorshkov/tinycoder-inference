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

// GPUComputeQwen4Router.cu -- qwen4exp batched-prefill router on the device.
//
// The batch path used to run the F32 router GEMM on the GPU, download every
// logit row, and do softmax/top-k/renormalisation on the CPU.  The qwen35
// router kernels already do the same selection on the device; this wrapper
// caches the per-layer F32 router weight and downloads only the top-k ids and
// weights (and the logits when the route-gap diagnostic asks for them) for the
// host CSR build.

#include "gpu/Qwen4Router.hpp"

#ifdef USE_CUDA

#include "GPUComputeInternal.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace tinycoder::gpu {
    namespace {
        // Qwen4 uses F32 router weights; the double-precision exp/sum of the
        // shared Qwen35 select kernel dominates the 512-token batch route.
        // This variant keeps the same index-order top-k selection and the same
        // renormalisation, in float.
        __global__ void kQwen4MoeRouterSelect(const float *__restrict__ logits,
                                              int32_t *__restrict__ idx,
                                              float *__restrict__ wgt,
                                              uint32_t E, uint32_t K) {
            extern __shared__ float sh[];
            const uint32_t s = blockIdx.x;
            if (threadIdx.x != 0) return;
            const float *lg = logits + static_cast<size_t>(s) * E;
            float maxL = -3.4e38f;
            for (uint32_t i = 0; i < E; ++i) maxL = fmaxf(maxL, lg[i]);
            float sumExp = 0.0f;
            for (uint32_t i = 0; i < E; ++i) {
                const float v = expf(lg[i] - maxL);
                sh[i] = v;
                sumExp += v;
            }
            const float invSum = 1.0f / sumExp;
            for (uint32_t i = 0; i < E; ++i) sh[i] *= invSum;
            int32_t *io = idx + static_cast<size_t>(s) * K;
            float *wo = wgt + static_cast<size_t>(s) * K;
            float wsum = 0.0f;
            for (uint32_t r = 0; r < K; ++r) {
                float best = -1.0f;
                uint32_t bi = 0;
                for (uint32_t i = 0; i < E; ++i) {
                    if (sh[i] > best) {
                        best = sh[i];
                        bi = i;
                    }
                }
                io[r] = static_cast<int32_t>(bi);
                wo[r] = best;
                wsum += best;
                sh[bi] = -1.0f;
            }
            const float wsumClamped =
                    fmaxf(wsum, 6.103515625e-5f);
            for (uint32_t r = 0; r < K; ++r) wo[r] /= wsumClamped;
        }

        struct RouterWeight {
            const float *host = nullptr;
            float *dev = nullptr;
            uint64_t bytes = 0;
        };

        struct Q4RouterState {
            float *logits = nullptr;
            uint64_t logitsBytes = 0;
            int32_t *idx = nullptr;
            uint64_t idxBytes = 0;
            float *wgt = nullptr;
            uint64_t wgtBytes = 0;
            std::vector<RouterWeight> weights;
        };

        Q4RouterState &q4RouterState() {
            thread_local Q4RouterState s;
            return s;
        }

        template<typename T>
        bool ensureRouterBuffer(T *&p, uint64_t &cap, uint64_t need) {
            if (p != nullptr && cap >= need) return true;
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (p != nullptr) cudaFree(p);
            p = nullptr;
            cap = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&p), need) !=
                cudaSuccess) {
                return false;
            }
            cap = need;
            return true;
        }

    }// namespace

    bool qwen4MoeRouter(uint32_t nTok, uint32_t hidden, uint32_t nExp,
                        uint32_t k, const float *mixDev,
                        const float *routerW, uint32_t *hostIdx,
                        float *hostWgt, float *hostLogits,
                        std::string &errMsg, const int32_t **devIdx,
                        const float **devWgt) {
        const bool keepDevice = devIdx != nullptr || devWgt != nullptr;
        const bool wantIds = hostIdx != nullptr || hostWgt != nullptr;
        const bool wantLogits = hostLogits != nullptr;
        const bool wantHost = wantIds || wantLogits;
        if (nTok == 0u || hidden == 0u || nExp == 0u || k == 0u ||
            k > nExp || nExp > 256u || mixDev == nullptr ||
            routerW == nullptr || (!keepDevice && !wantHost) ||
            (wantIds && (hostIdx == nullptr || hostWgt == nullptr))) {
            errMsg = "qwen4MoeRouter: unsupported geometry or null buffer";
            return false;
        }
        const uint64_t nLog = static_cast<uint64_t>(nTok) * nExp;
        if (nLog > 0xffffffffull) {
            errMsg = "qwen4MoeRouter: logit count overflow";
            return false;
        }
        const uint64_t logitsNeed = nLog * sizeof(float);
        const uint64_t idxNeed =
                static_cast<uint64_t>(nTok) * k * sizeof(int32_t);
        const uint64_t wgtNeed =
                static_cast<uint64_t>(nTok) * k * sizeof(float);
        Q4RouterState &st = q4RouterState();
        if (!ensureRouterBuffer(st.logits, st.logitsBytes, logitsNeed) ||
            !ensureRouterBuffer(st.idx, st.idxBytes, idxNeed) ||
            !ensureRouterBuffer(st.wgt, st.wgtBytes, wgtNeed)) {
            errMsg = "qwen4MoeRouter: scratch allocation failed";
            return false;
        }
        RouterWeight *rw = nullptr;
        for (auto &e: st.weights) {
            if (e.host == routerW) {
                rw = &e;
                break;
            }
        }
        const uint64_t wBytes =
                static_cast<uint64_t>(nExp) * hidden * sizeof(float);
        if (rw != nullptr && rw->bytes != wBytes) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (rw->dev != nullptr) cudaFree(rw->dev);
            rw->dev = nullptr;
            rw->bytes = 0;
        }
        if (rw == nullptr) {
            st.weights.push_back(RouterWeight{routerW, nullptr, 0});
            rw = &st.weights.back();
        }
        if (rw->dev == nullptr) {
            if (cudaMalloc(reinterpret_cast<void **>(&rw->dev), wBytes) !=
                cudaSuccess) {
                errMsg = "qwen4MoeRouter: router weight allocation failed";
                return false;
            }
            cudaError_t ce = cudaMemcpyAsync(rw->dev, routerW, wBytes,
                                             cudaMemcpyHostToDevice, g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeRouter: weight upload: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            rw->bytes = wBytes;
        }
        const uint32_t nLogU = static_cast<uint32_t>(nLog);
        cudaError_t ce = cudaSuccess;
        bool logitsReady = false;
        // Batch prefill: the router is a 512x256x2048 F32 GEMM.  The warp-dot
        // kernel rereads the 2 MiB F32 router weights once per token; cuBLAS
        // SGEMM reuses them across the batch.  The token decode (nTok < 8)
        // keeps the warp kernel, and it remains the fallback.
        if (nTok >= 8u && g_cublas != nullptr &&
            cublasSetStream(g_cublas, g_stream) == CUBLAS_STATUS_SUCCESS) {
            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t bs = cublasSgemm(
                    g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(nExp), static_cast<int>(nTok),
                    static_cast<int>(hidden), &alpha, rw->dev,
                    static_cast<int>(hidden), mixDev, static_cast<int>(hidden),
                    &beta, st.logits, static_cast<int>(nExp));
            if (bs == CUBLAS_STATUS_SUCCESS) {
                ce = cudaGetLastError();
                logitsReady = ce == cudaSuccess;
            }
        }
        if (!logitsReady) {
            kQ35MoeRouterLogits<<<(nLogU + 7u) / 8u, 256, 0, g_stream>>>(
                    mixDev, rw->dev, st.logits, hidden, nExp, nLogU);
            ce = cudaGetLastError();
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeRouter: logits launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQwen4MoeRouterSelect<<<nTok, 32u, nExp * sizeof(float), g_stream>>>(
                st.logits, st.idx, st.wgt, nExp, k);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeRouter: select launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        if (keepDevice) {
            if (devIdx != nullptr) *devIdx = st.idx;
            if (devWgt != nullptr) *devWgt = st.wgt;
        }
        if (!wantHost) return true;
        ce = cudaSuccess;
        if (wantIds) {
            ce = cudaMemcpyAsync(hostIdx, st.idx, idxNeed,
                                 cudaMemcpyDeviceToHost, g_stream);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(hostWgt, st.wgt, wgtNeed,
                                     cudaMemcpyDeviceToHost, g_stream);
            }
        }
        if (ce == cudaSuccess && wantLogits) {
            ce = cudaMemcpyAsync(hostLogits, st.logits, logitsNeed,
                                 cudaMemcpyDeviceToHost, g_stream);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeRouter: download: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    void qwen4RouterRelease() {
        Q4RouterState &st = q4RouterState();
        if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
        if (st.logits != nullptr) cudaFree(st.logits);
        if (st.idx != nullptr) cudaFree(st.idx);
        if (st.wgt != nullptr) cudaFree(st.wgt);
        for (auto &e: st.weights) {
            if (e.dev != nullptr) cudaFree(e.dev);
        }
        st = Q4RouterState{};
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
