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
 * TinyCoder -- qwen4exp layer-major batch prefill, N-card layer handoff
 *
 * The layer-split residual handoff and per-peer layer ranges split out of
 * ModelForwardQwen4BatchLayers.hpp at the layer-boundary section for the
 * 2,000-line rule.  It is included inside qwen4BatchPrefill, so the batch
 * locals and runLayer lambda remain in scope.
 */
if (layerSplit) {
    // Record card 0's model/stream so the peer workers can run the combined
    // split's reciprocal expert half on card 0.
    Qwen4Peer::instance().setMain(qwen4GpuModel(), gpu::currentStream());
    // llama.cpp-style layer split: the default for every multi-card run.
    // Card 0 owns the first range and each peer owns the next contiguous
    // range.  With peer access the residual moves directly from card to card
    // with one cudaMemcpyPeerAsync per boundary; if peer access is not
    // available, the old host-mirror handoff is used unchanged.
    const bool useP2P = devFront && Qwen4Peer::instance().p2pAvailable() &&
                        c.pleLayer < layerSplitAt;
    layerP2P = useP2P;
    if (!useP2P && devFront) {
        std::string herr;
        if (!qwen4GpuModel()->qwen4FrontResDownload(resAll.data(), herr)) {
            std::fprintf(stderr,
                         "[qwen4] layer-split res download failed: %s\n",
                         herr.c_str());
            gpuFailed = true;
        }
    }
    gpu::GPUModel *peerSourceModel = qwen4GpuModel();
    uint32_t peerSourceCard = 0u;
    cudaEvent_t peerSourceEvent = nullptr;
    if (useP2P) {
        peerSourceEvent = Qwen4Peer::instance().event(0u);
        if (peerSourceEvent == nullptr ||
            cudaEventRecord(peerSourceEvent, gpu::currentStream()) !=
                    cudaSuccess) {
            std::fprintf(stderr,
                         "[qwen4] layer-split main residual event failed\n");
            gpuFailed = true;
        }
    }
    if (!gpuFailed) {
        for (uint32_t card = 1u; card < splitCards && !gpuFailed; ++card) {
            const auto range = qwen4LayerRange(card, splitCards, nLayer);
            if (range.first >= range.second) continue;
            gpu::GPUModel *srcModel = peerSourceModel;
            const uint32_t srcCard = peerSourceCard;
            const cudaEvent_t srcEvent = peerSourceEvent;
            Q4CombinedCard0Service svc;
            Q4CombinedCard0Service *svcForJob = nullptr;
            if (batchSplitPolicy.layerSplit && batchSplitPolicy.expertSplit &&
                kQwen4CombinedSplitEnabled) {
                svc.idsBytes =
                        static_cast<uint64_t>(N) * c.expertUsedCount * sizeof(int32_t);
                svc.wgtBytes =
                        static_cast<uint64_t>(N) * c.expertUsedCount * sizeof(float);
                svc.mixBytes =
                        static_cast<uint64_t>(N) * H * sizeof(float);
                if (cudaMalloc(reinterpret_cast<void **>(&svc.idsDev),
                               svc.idsBytes) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void **>(&svc.wgtDev),
                               svc.wgtBytes) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void **>(&svc.mixDev),
                               svc.mixBytes) != cudaSuccess) {
                    std::fprintf(stderr,
                                 "[qwen4] combined split: card-0 service "
                                 "allocation failed\n");
                    gpuFailed = true;
                    break;
                }
                svc.lowAcc.assign(static_cast<size_t>(N) * H, 0.0f);
                svcForJob = &svc;
                combinedCard0Service = svcForJob;
            }
            Qwen4Peer::instance().post(
                    card, [&, range, useP2P, srcModel, srcCard, srcEvent,
                           svcForJob] {
                        Q4CombinedServiceFinish finishGuard{svcForJob};
                        if (devFront) {
                            std::string ferr;
                            const float *hostRes =
                                    useP2P ? nullptr : resAll.data();
                            if (!qwen4GpuModel()->qwen4FrontResInit(
                                        nTok, hc, H, hcLR, hostRes, ferr)) {
                                std::fprintf(
                                        stderr,
                                        "[qwen4] layer-split peer front init "
                                        "failed: %s\n",
                                        ferr.c_str());
                                gpuFailed = true;
                                return;
                            }
                            if (useP2P) {
                                const size_t bytes =
                                        static_cast<size_t>(nTok) * hcDim *
                                        sizeof(float);
                                cudaStream_t st = gpu::currentStream();
                                const float *src =
                                        srcModel != nullptr
                                                ? srcModel->qwen4FrontResDevPtr()
                                                : nullptr;
                                float *dst =
                                        qwen4GpuModel()->qwen4FrontResDevPtr();
                                cudaError_t ce = cudaSuccess;
                                if (srcEvent == nullptr || src == nullptr ||
                                    dst == nullptr) {
                                    ce = cudaErrorInvalidValue;
                                } else {
                                    ce = cudaStreamWaitEvent(st, srcEvent, 0);
                                }
                                if (ce == cudaSuccess) {
                                    ce = cudaMemcpyPeerAsync(
                                            dst, static_cast<int>(card), src,
                                            static_cast<int>(srcCard), bytes,
                                            st);
                                }
                                if (ce != cudaSuccess) {
                                    std::fprintf(
                                            stderr,
                                            "[qwen4] layer-split peer residual "
                                            "copy failed: %s\n",
                                            cudaGetErrorString(ce));
                                    gpuFailed = true;
                                    return;
                                }
                            }
                            mixDevPtr = qwen4GpuModel()->qwen4HcMixDevPtr();
                        }
                        if (gdnDev) {
                            std::string qerr;
                            qkvDevPtr = qwen4GpuModel()->qwen4GdnQkvDev(
                                    nTok,
                                    static_cast<uint32_t>(qkvDim + valueDim),
                                    qerr);
                            if (qkvDevPtr == nullptr) {
                                std::fprintf(stderr,
                                             "[qwen4] layer-split peer GDN qkv "
                                             "failed: %s\n",
                                             qerr.c_str());
                                gpuFailed = true;
                                return;
                            }
                        }
                        if (gdnShortBatch) {
                            for (uint32_t l = range.first; l < range.second;
                                 ++l) {
                                if (!c.qwen4Recurrent(l)) continue;
                                std::string sErr;
                                if (!gpu::qwen4GdnStateUpload(
                                            l, kvCache_.q35GdnState[l].data(),
                                            kvCache_.q35ConvState[l].data(),
                                            nTok, nVHeads, headV,
                                            convChannels, convKernel, true,
                                            sErr)) {
                                    std::fprintf(stderr,
                                                 "[qwen4] layer-split peer GDN "
                                                 "state upload failed: %s\n",
                                                 sErr.c_str());
                                    gpuFailed = true;
                                    return;
                                }
                            }
                        }
                        for (uint32_t l = range.first;
                             l < range.second && !gpuFailed; ++l) {
                            if (!runLayer(l)) {
                                gpuFailed = true;
                                break;
                            }
                        }
                        if (gdnStateResident) {
                            for (uint32_t l = range.first; l < range.second;
                                 ++l) {
                                if (!c.qwen4Recurrent(l)) continue;
                                std::string dErr;
                                if (!gpu::qwen4GdnStateDownload(
                                            l, kvCache_.q35GdnState[l].data(),
                                            kvCache_.q35ConvState[l].data(),
                                            dErr)) {
                                    std::fprintf(stderr,
                                                 "[qwen4] layer-split peer GDN "
                                                 "state download failed: %s\n",
                                                 dErr.c_str());
                                    gpuFailed = true;
                                    return;
                                }
                            }
                            std::string fErr;
                            if (!gpu::qwen4GdnStateFinish(fErr)) {
                                std::fprintf(stderr,
                                             "[qwen4] layer-split peer GDN "
                                             "state finish failed: %s\n",
                                             fErr.c_str());
                                gpuFailed = true;
                                return;
                            }
                        }
                        q4TokenGraphReset();
                        if (devFront) {
                            if (useP2P) {
                                cudaEvent_t ev =
                                        Qwen4Peer::instance().event(card);
                                if (ev == nullptr ||
                                    cudaEventRecord(
                                            ev, gpu::currentStream()) !=
                                            cudaSuccess) {
                                    std::fprintf(
                                            stderr,
                                            "[qwen4] layer-split peer residual "
                                            "event failed\n");
                                    gpuFailed = true;
                                }
                            } else {
                                std::string derr;
                                if (!qwen4GpuModel()->qwen4FrontResDownload(
                                            resAll.data(), derr)) {
                                    std::fprintf(
                                            stderr,
                                            "[qwen4] layer-split peer res "
                                            "download failed: %s\n",
                                            derr.c_str());
                                    gpuFailed = true;
                                }
                            }
                        }
                    });
            if (svcForJob != nullptr) {
                q4ServeCombinedCard0(svc);
                combinedCard0Service = nullptr;
            }
            try {
                Qwen4Peer::instance().join(card);
            } catch (const std::exception &ex) {
                std::fprintf(stderr,
                             "[qwen4] layer-split peer card %u threw: %s\n",
                             card, ex.what());
                gpuFailed = true;
            } catch (...) {
                std::fprintf(stderr,
                             "[qwen4] layer-split peer card %u threw a "
                             "non-standard exception\n",
                             card);
                gpuFailed = true;
            }
            if (useP2P && !gpuFailed) {
                peerSourceModel = Qwen4Peer::instance().model(card);
                peerSourceCard = card;
                peerSourceEvent = Qwen4Peer::instance().event(card);
            }
        }
        combinedCard0Service = nullptr;
    }
    if (useP2P && !gpuFailed && peerSourceCard != 0u) {
        cudaStream_t st = gpu::currentStream();
        const float *src =
                peerSourceModel != nullptr
                        ? peerSourceModel->qwen4FrontResDevPtr()
                        : nullptr;
        float *dst = qwen4GpuModel()->qwen4FrontResDevPtr();
        cudaError_t ce = cudaSuccess;
        if (peerSourceEvent == nullptr || src == nullptr || dst == nullptr) {
            ce = cudaErrorInvalidValue;
        } else {
            ce = cudaStreamWaitEvent(st, peerSourceEvent, 0);
        }
        if (ce == cudaSuccess) {
            ce = cudaMemcpyPeerAsync(
                    dst, 0, src, static_cast<int>(peerSourceCard),
                    static_cast<size_t>(nTok) * hcDim * sizeof(float), st);
        }
        if (ce != cudaSuccess) {
            std::fprintf(stderr,
                         "[qwen4] layer-split final residual copy failed: %s\n",
                         cudaGetErrorString(ce));
            gpuFailed = true;
        }
    }
    if (gpuFailed) return false;
}

if (gdnStateResident) {
