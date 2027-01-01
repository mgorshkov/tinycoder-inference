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

#pragma once

/*
 * TinyCoder -- qwen4exp token decode, layer-split handoff
 *
 * The token layer-split residual handoff split out of ModelForwardQwen4.cpp at
 * the layer-boundary section for the 2,000-line rule.  It is included inside
 * forwardQwen4 after the main layer range, so the token loop locals and
 * runFront/moeFfn lambdas remain in scope.
 */
const bool tokenP2P =
        tokenLayerSplit && tokenDevFront &&
        Qwen4Peer::instance().p2pAvailable() &&
        c.pleLayer < tokenLayerSplitAt;
if (tokenLayerSplit) {
    if (!tokenP2P && !gpuFailed && tokenDevFront) {
        std::string derr;
        if (!qwen4GpuModel()->qwen4FrontResDownload(
                    res.data(), derr)) {
            std::fprintf(stderr,
                         "[qwen4] token main-range residual "
                         "download failed: %s\n",
                         derr.c_str());
            gpuFailed = true;
        }
    }
    gpu::GPUModel *peerSourceModel = qwen4GpuModel();
    uint32_t peerSourceCard = 0u;
    cudaEvent_t peerSourceEvent = nullptr;
    if (tokenP2P && !gpuFailed) {
        peerSourceEvent = Qwen4Peer::instance().event(0u);
        if (peerSourceEvent == nullptr ||
            cudaEventRecord(peerSourceEvent,
                            gpu::currentStream()) !=
                    cudaSuccess) {
            std::fprintf(stderr,
                         "[qwen4] token main residual event "
                         "failed\n");
            gpuFailed = true;
        }
    }
    for (uint32_t card = 1u;
         card < tokenSplitCards && !gpuFailed; ++card) {
        const auto range =
                qwen4LayerRange(card, tokenSplitCards, nLayer);
        if (range.first >= range.second) continue;
        const bool useP2P = tokenP2P;
        gpu::GPUModel *srcModel = peerSourceModel;
        const uint32_t srcCard = peerSourceCard;
        const cudaEvent_t srcEvent = peerSourceEvent;
        const bool savedTokenDevFront = tokenDevFront;
        Q4CombinedCard0Service svc;
        Q4CombinedCard0Service *svcForJob = nullptr;
        if (combinedTokenSplit) {
            svcForJob = &svc;
            combinedTokenService = svcForJob;
        }
        Qwen4Peer::instance().post(
                card, [&, range, savedTokenDevFront, useP2P,
                       srcModel, srcCard, srcEvent, svcForJob] {
                    Q4CombinedServiceFinish finishGuard{svcForJob};
                    tokenDevFront = savedTokenDevFront;
                    if (tokenDevFront) {
                        std::string ferr;
                        const float *hostRes =
                                useP2P ? nullptr : res.data();
                        if (!qwen4GpuModel()->qwen4FrontResInit(
                                    1, hc, H, hcLR, hostRes,
                                    ferr)) {
                            std::fprintf(stderr,
                                         "[qwen4] token "
                                         "layer-split peer front "
                                         "init failed: %s\n",
                                         ferr.c_str());
                            if (useP2P) {
                                gpuFailed = true;
                                tokenDevFront =
                                        savedTokenDevFront;
                                return;
                            }
                            tokenDevFront = false;
                        } else if (useP2P) {
                            const size_t bytes =
                                    static_cast<size_t>(hcDim) *
                                    sizeof(float);
                            cudaStream_t st =
                                    gpu::currentStream();
                            const float *src =
                                    srcModel != nullptr
                                            ? srcModel
                                                      ->qwen4FrontResDevPtr()
                                            : nullptr;
                            float *dst = qwen4GpuModel()
                                                 ->qwen4FrontResDevPtr();
                            cudaError_t ce = cudaSuccess;
                            if (srcEvent == nullptr ||
                                src == nullptr ||
                                dst == nullptr) {
                                ce = cudaErrorInvalidValue;
                            } else {
                                ce = cudaStreamWaitEvent(
                                        st, srcEvent, 0);
                            }
                            if (ce == cudaSuccess) {
                                ce = cudaMemcpyPeerAsync(
                                        dst,
                                        static_cast<int>(card),
                                        src,
                                        static_cast<int>(srcCard),
                                        bytes, st);
                            }
                            if (ce != cudaSuccess) {
                                std::fprintf(
                                        stderr,
                                        "[qwen4] token peer "
                                        "residual copy failed: "
                                        "%s\n",
                                        cudaGetErrorString(ce));
                                gpuFailed = true;
                                tokenDevFront =
                                        savedTokenDevFront;
                                return;
                            }
                        }
                    }
                    if (!runCardRange(range.first, range.second,
                                      tokenGraphAllowed)) {
                        gpuFailed = true;
                    }
                    if (!gpuFailed && tokenDevFront) {
                        if (useP2P) {
                            cudaEvent_t ev =
                                    Qwen4Peer::instance()
                                            .event(card);
                            if (ev == nullptr ||
                                cudaEventRecord(
                                        ev, gpu::currentStream()) !=
                                        cudaSuccess) {
                                std::fprintf(
                                        stderr,
                                        "[qwen4] token peer "
                                        "residual event failed\n");
                                gpuFailed = true;
                            }
                        } else {
                            std::string derr;
                            if (!qwen4GpuModel()
                                         ->qwen4FrontResDownload(
                                                 res.data(), derr)) {
                                std::fprintf(
                                        stderr,
                                        "[qwen4] token peer "
                                        "residual download failed: "
                                        "%s\n",
                                        derr.c_str());
                                gpuFailed = true;
                            }
                        }
                    }
                    tokenDevFront = savedTokenDevFront;
                });
        if (svcForJob != nullptr) {
            q4ServeCombinedCard0(svc);
            combinedTokenService = nullptr;
        }
        try {
            Qwen4Peer::instance().join(card);
        } catch (const std::exception &ex) {
            std::fprintf(stderr,
                         "[qwen4] token peer card %u threw: %s\n",
                         card, ex.what());
            gpuFailed = true;
        } catch (...) {
            std::fprintf(stderr,
                         "[qwen4] token peer card %u threw a "
                         "non-standard exception\n",
                         card);
            gpuFailed = true;
        }
        if (useP2P && !gpuFailed) {
            peerSourceModel =
                    Qwen4Peer::instance().model(card);
            peerSourceCard = card;
            peerSourceEvent =
                    Qwen4Peer::instance().event(card);
        }
    }
    if (tokenP2P && !gpuFailed && peerSourceCard != 0u) {
        cudaStream_t st = gpu::currentStream();
        const float *src =
                peerSourceModel != nullptr
                        ? peerSourceModel->qwen4FrontResDevPtr()
                        : nullptr;
        float *dst = qwen4GpuModel()->qwen4FrontResDevPtr();
        cudaError_t ce = cudaSuccess;
        if (peerSourceEvent == nullptr || src == nullptr ||
            dst == nullptr) {
            ce = cudaErrorInvalidValue;
        } else {
            ce = cudaStreamWaitEvent(st, peerSourceEvent, 0);
        }
        if (ce == cudaSuccess) {
            ce = cudaMemcpyPeerAsync(
                    dst, 0, src,
                    static_cast<int>(peerSourceCard),
                    static_cast<size_t>(hcDim) * sizeof(float),
                    st);
        }
        if (ce != cudaSuccess) {
            std::fprintf(
                    stderr,
                    "[qwen4] token final residual copy failed: "
                    "%s\n",
                    cudaGetErrorString(ce));
            gpuFailed = true;
        }
    }
}
// In the host-mirror fallback the last peer card downloaded
// the residual; restore card 0's device front from it.  The
// P2P path already copied the final residual to card 0.
if (tokenLayerSplit && !tokenP2P && !gpuFailed &&
    tokenDevFront) {
    std::string uerr;
    if (!qwen4GpuModel()->qwen4FrontResUpload(
                res.data(), uerr)) {
        std::fprintf(stderr,
                     "[qwen4] token head residual upload failed: "
                     "%s\n",
                     uerr.c_str());
        gpuFailed = true;
    }
}
