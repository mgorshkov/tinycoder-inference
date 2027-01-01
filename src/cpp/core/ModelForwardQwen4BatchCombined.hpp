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
 * TinyCoder -- qwen4exp combined layer+expert split, batch device expert path
 *
 * Included inside ModelForwardQwen4BatchLayers.hpp's splitExperts branch.
 * The route block has already run the device router and grouped this card's
 * owned half (low on card 0, high on card 1).  The other half is grouped on
 * the peer from the same device router ids/weights: card 0's layers post the
 * high half to the card-1 worker, and card 1's layers post the low half to
 * the card-0 service in Qwen4CombinedService.hpp.
 */
const uint32_t nUpper = static_cast<uint32_t>(N) * K;
const uint8_t *gateBase = w.ffnGateExps.data.data();
const uint8_t *upBase = w.ffnUpExps.data.data();
const uint8_t *downBase = w.ffnDownExpsMoe.data.data();
const uint64_t gateOff = static_cast<uint64_t>(epHalf) * FF * gateRowBytes;
const uint64_t upOff = static_cast<uint64_t>(epHalf) * FF * upRowBytes;
const uint64_t downOff = static_cast<uint64_t>(epHalf) * H * downRowBytes;
const uint8_t *lowGate = gateBase;
const uint8_t *lowUp = upBase;
const uint8_t *lowDown = downBase;
const uint8_t *highGate = gateBase + gateOff;
const uint8_t *highUp = upBase + upOff;
const uint8_t *highDown = downBase + downOff;
std::vector<float> accLo(static_cast<size_t>(N) * H, 0.0f);
std::vector<float> accHi(static_cast<size_t>(N) * H, 0.0f);
std::string loErr, hiErr;
bool loOk = true, hiOk = true;

auto runDeviceHalf = [&](gpu::GPUModel *model, const uint8_t *gate,
                         const uint8_t *up, const uint8_t *down,
                         uint32_t nExp,
                         const gpu::Qwen4MoeGroupDev &group,
                         const float *wgtDev, const float *mixDev,
                         float *hostAcc, bool reset, std::string &err) -> bool {
    if (model == nullptr || gate == nullptr || up == nullptr ||
        down == nullptr || mixDev == nullptr || hostAcc == nullptr) {
        err = "combined split: null device half buffer";
        return false;
    }
    if (reset && !model->qwen4MoeAccReset(static_cast<uint32_t>(N), H, err)) {
        return false;
    }
    const int gl = model->qwen4MoeGrouped(
            w.ffnGateExps.type, gate, gateRowBytes, w.ffnUpExps.type, up,
            upRowBytes, w.ffnDownExpsMoe.type, down, downRowBytes, nExp, FF, H,
            nullptr, nullptr, nullptr, nullptr, nUpper,
            static_cast<uint32_t>(N), static_cast<uint32_t>(N), K, mixDev, err,
            group.largeTok, group.largeDst, group.largeBounds, wgtDev);
    if (gl != 0) {
        if (gl > 0) err = "combined split: device grouped path unsupported";
        return false;
    }
    const int ge = model->qwen4MoeGroupedExact(
            w.ffnGateExps.type, gate, gateRowBytes, w.ffnUpExps.type, up,
            upRowBytes, w.ffnDownExpsMoe.type, down, downRowBytes, nExp, FF, H,
            nullptr, nullptr, nullptr, nullptr, nUpper, 7u,
            static_cast<uint32_t>(N), K, mixDev, err, group.tailTok,
            group.tailDst, group.tailBounds, group.tailOff, group.tailList,
            wgtDev);
    if (ge != 0) {
        if (ge > 0) err = "combined split: device exact path unsupported";
        return false;
    }
    if (!model->qwen4MoeAccDownload(hostAcc, static_cast<uint32_t>(N), H, err)) {
        return false;
    }
    return true;
};

auto runCombinedBatchCheck = [&]() {
    if (!routeEpCheck || (layer % 8u) != 0u) return;
    std::vector<float> accRef(static_cast<size_t>(N) * H, 0.0f);
    std::vector<uint32_t> refTok(N, 0);
    std::vector<float> refWgt(N, 0.0f);
    std::string refErr;
    bool refOk = qwen4GpuModel()->qwen4MoeAccReset(
            static_cast<uint32_t>(N), H, refErr);
    for (uint32_t e = 0; e < E && refOk; ++e) {
        const uint32_t b = start[e], en = start[e + 1];
        const uint32_t m = en - b;
        if (m == 0) continue;
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t ti = items[b + i].first;
            const uint32_t r = items[b + i].second;
            refTok[i] = ti;
            refWgt[i] = tokWeight[ti * K + r];
            if (devMix == nullptr) {
                std::memcpy(groupX.data() + static_cast<size_t>(i) * H,
                            mixAll.data() + static_cast<size_t>(ti) * H,
                            H * sizeof(float));
            }
        }
        if (!qwen4GpuModel()->qwen4MoeExpert(
                    w.ffnGateExps.type, w.ffnGateExps.data.data(),
                    w.ffnUpExps.data.data(), gateRowBytes,
                    w.ffnGateExps.cols, e, FF, w.ffnDownExpsMoe.type,
                    w.ffnDownExpsMoe.data.data(), downRowBytes,
                    w.ffnDownExpsMoe.cols, H, m,
                    devMix != nullptr ? nullptr : groupX.data(), devMix,
                    refTok.data(), refWgt.data(), w.ffnGateExps.rows,
                    w.ffnUpExps.rows, w.ffnDownExpsMoe.rows, false, refErr)) {
            refOk = false;
            break;
        }
    }
    if (refOk && !qwen4GpuModel()->qwen4MoeAccDownload(
                         accRef.data(), static_cast<uint32_t>(N), H, refErr)) {
        refOk = false;
    }
    if (!refOk) {
        std::fprintf(stderr, "[qwen4] ep: combined reference failed: %s\n",
                     refErr.c_str());
        return;
    }
    float maxAbs = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(N) * H; ++i) {
        const float d = std::fabs(moeAccAll[i] - accRef[i]);
        if (d > maxAbs) maxAbs = d;
    }
    std::fprintf(stderr,
                 "[qwen4] ep: combined batch full-result check layer=%u "
                 "maxAbsDiff=%.3e\n",
                 static_cast<unsigned>(layer),
                 static_cast<double>(maxAbs));
};

if (!deviceBatchRoute || routeIdxDev == nullptr || routeWgtDev == nullptr) {
    std::fprintf(stderr,
                 "[qwen4] combined split: device route unavailable\n");
    gpuFailed = true;
} else if (!onPeerCard) {
    // Card 0's layers: card 0 runs the low half here while the card-1 worker
    // groups and runs the high half from the same router ids/weights.
    gpu::GPUModel *peer = selectPeerModel();
    static thread_local cudaEvent_t routeEv = nullptr;
    if (routeEv == nullptr &&
        cudaEventCreateWithFlags(&routeEv, cudaEventDisableTiming) !=
                cudaSuccess) {
        routeEv = nullptr;
    }
    const uint64_t idsBytes =
            static_cast<uint64_t>(N) * K * sizeof(int32_t);
    const uint64_t wgtBytes =
            static_cast<uint64_t>(N) * K * sizeof(float);
    const uint64_t mixBytes =
            static_cast<uint64_t>(N) * H * sizeof(float);
    cudaEvent_t routeEvForJob = routeEv;
    if (peer == nullptr || routeEv == nullptr ||
        cudaEventRecord(routeEv, gpu::currentStream()) != cudaSuccess) {
        std::fprintf(stderr,
                     "[qwen4] combined split: card-0 route event failed\n");
        gpuFailed = true;
    } else {
        auto peerJob = [&] {
            static thread_local float *pMix = nullptr;
            static thread_local int32_t *pIdx = nullptr;
            static thread_local float *pWgt = nullptr;
            static thread_local uint64_t pMixBytes = 0, pIdxBytes = 0,
                                         pWgtBytes = 0;
            auto ensureF = [](float *&p, uint64_t &cap, uint64_t need) -> bool {
                if (p != nullptr && cap >= need) return true;
                if (gpu::currentStream() != nullptr) {
                    cudaStreamSynchronize(gpu::currentStream());
                }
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
            auto ensureI = [](int32_t *&p, uint64_t &cap, uint64_t need) -> bool {
                if (p != nullptr && cap >= need) return true;
                if (gpu::currentStream() != nullptr) {
                    cudaStreamSynchronize(gpu::currentStream());
                }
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
            if (!ensureF(pMix, pMixBytes, mixBytes) ||
                !ensureI(pIdx, pIdxBytes, idsBytes) ||
                !ensureF(pWgt, pWgtBytes, wgtBytes)) {
                hiOk = false;
                hiErr = "combined split: card-1 peer buffer allocation failed";
                return;
            }
            cudaStream_t pst = gpu::currentStream();
            if (cudaStreamWaitEvent(pst, routeEvForJob, 0) != cudaSuccess ||
                cudaMemcpyPeerAsync(pMix, 1, devMix, 0, mixBytes, pst) !=
                        cudaSuccess ||
                cudaMemcpyPeerAsync(pIdx, 1, routeIdxDev, 0, idsBytes, pst) !=
                        cudaSuccess ||
                cudaMemcpyPeerAsync(pWgt, 1, routeWgtDev, 0, wgtBytes, pst) !=
                        cudaSuccess) {
                hiOk = false;
                hiErr = "combined split: card-1 peer copy failed";
                return;
            }
            gpu::Qwen4MoeGroupDev peerGroup;
            std::string peerErr;
            if (!gpu::qwen4MoeRouteGroupDev(pIdx, static_cast<uint32_t>(N), K,
                                            E - epHalf, epHalf, 8u, peerGroup,
                                            peerErr)) {
                hiOk = false;
                hiErr = peerErr.empty()
                                ? "combined split: card-1 high grouping failed"
                                : peerErr;
                return;
            }
            if (!runDeviceHalf(peer, highGate, highUp, highDown, epHalf,
                               peerGroup, pWgt, pMix, accHi.data(), true,
                               hiErr)) {
                hiOk = false;
            }
        };
        Qwen4Peer::instance().post(peerJob);
        if (!runDeviceHalf(qwen4GpuModel(), lowGate, lowUp, lowDown, epHalf,
                           routeGroup, routeWgtDev, devMix, accLo.data(),
                           false, loErr)) {
            loOk = false;
        }
        try {
            Qwen4Peer::instance().join();
        } catch (const std::exception &ex) {
            hiOk = false;
            hiErr = std::string("card 1 threw: ") + ex.what();
        } catch (...) {
            hiOk = false;
            hiErr = "card 1 threw a non-standard exception";
        }
        if (loOk && hiOk) {
            for (size_t i = 0; i < static_cast<size_t>(N) * H; ++i) {
                moeAccAll[i] = accLo[i] + accHi[i];
            }
            static bool reported = false;
            if (!reported) {
                reported = true;
                std::fprintf(stderr,
                             "[qwen4] ep: batch combined split active on 2 "
                             "devices\n");
            }
            runCombinedBatchCheck();
        } else {
            std::fprintf(stderr,
                         "[qwen4] combined split failed: %s\n",
                         (!loOk ? loErr : hiErr).c_str());
            gpuFailed = true;
        }
    }
} else {
    // Card 1's layers: the card-1 worker runs the high half while card 0's
    // main thread serves the low half through the shared service.
    Q4CombinedCard0Service *svc = combinedCard0Service;
    const uint64_t idsBytes =
            static_cast<uint64_t>(N) * K * sizeof(int32_t);
    const uint64_t wgtBytes =
            static_cast<uint64_t>(N) * K * sizeof(float);
    const uint64_t mixBytes =
            static_cast<uint64_t>(N) * H * sizeof(float);
    if (svc == nullptr || svc->idsDev == nullptr || svc->wgtDev == nullptr ||
        svc->mixDev == nullptr || svc->idsBytes < idsBytes ||
        svc->wgtBytes < wgtBytes || svc->mixBytes < mixBytes ||
        svc->lowAcc.size() < static_cast<size_t>(N) * H) {
        std::fprintf(stderr,
                     "[qwen4] combined split: card-0 service unavailable\n");
        gpuFailed = true;
    } else {
        cudaStream_t wst = gpu::currentStream();
        if (cudaMemcpyPeerAsync(svc->mixDev, 0, devMix, 1, mixBytes, wst) !=
                    cudaSuccess ||
            cudaMemcpyPeerAsync(svc->idsDev, 0, routeIdxDev, 1, idsBytes,
                                wst) != cudaSuccess ||
            cudaMemcpyPeerAsync(svc->wgtDev, 0, routeWgtDev, 1, wgtBytes,
                                wst) != cudaSuccess) {
            std::fprintf(stderr,
                         "[qwen4] combined split: card-0 service copy failed\n");
            gpuFailed = true;
        } else {
            static thread_local cudaEvent_t copyEv = nullptr;
            if (copyEv == nullptr &&
                cudaEventCreateWithFlags(&copyEv, cudaEventDisableTiming) !=
                        cudaSuccess) {
                copyEv = nullptr;
            }
            cudaEvent_t copyEvForJob = copyEv;
            if (copyEv == nullptr ||
                cudaEventRecord(copyEv, wst) != cudaSuccess) {
                std::fprintf(stderr,
                             "[qwen4] combined split: service event failed\n");
                gpuFailed = true;
            } else {
                auto lowJob = [&, copyEvForJob]() {
                    if (cudaStreamWaitEvent(gpu::currentStream(), copyEvForJob,
                                            0) != cudaSuccess) {
                        throw std::runtime_error(
                                "combined split: service copy event wait failed");
                    }
                    gpu::Qwen4MoeGroupDev lowGroup;
                    std::string err;
                    if (!gpu::qwen4MoeRouteGroupDev(svc->idsDev,
                                                    static_cast<uint32_t>(N), K,
                                                    epHalf, 0u, 8u, lowGroup,
                                                    err)) {
                        throw std::runtime_error(
                                err.empty() ? "combined split: card-0 low "
                                              "grouping failed"
                                            : err);
                    }
                    if (!runDeviceHalf(qwen4GpuModel(), lowGate, lowUp,
                                       lowDown, epHalf, lowGroup, svc->wgtDev,
                                       svc->mixDev, svc->lowAcc.data(), true,
                                       err)) {
                        throw std::runtime_error(
                                err.empty() ? "combined split: card-0 low "
                                              "experts failed"
                                            : err);
                    }
                };
                {
                    std::lock_guard<std::mutex> lk(svc->m);
                    if (svc->hasJob) {
                        hiOk = false;
                        hiErr = "combined split: service request already pending";
                    } else {
                        svc->errorText.clear();
                        svc->job = std::move(lowJob);
                        svc->hasJob = true;
                        svc->done = false;
                    }
                }
                svc->cv.notify_all();
                if (hiOk &&
                    !runDeviceHalf(qwen4GpuModel(), highGate, highUp, highDown,
                                   epHalf, routeGroup, routeWgtDev, devMix,
                                   accHi.data(), false, hiErr)) {
                    hiOk = false;
                }
                if (hiOk) {
                    std::unique_lock<std::mutex> lk(svc->m);
                    svc->cv.wait(lk, [&] { return svc->done; });
                    if (!svc->errorText.empty()) {
                        hiOk = false;
                        hiErr = svc->errorText;
                    }
                    if (hiOk &&
                        svc->lowAcc.size() < static_cast<size_t>(N) * H) {
                        hiOk = false;
                        hiErr = "combined split: card-0 low accumulator missing";
                    }
                    if (hiOk) {
                        std::memcpy(accLo.data(), svc->lowAcc.data(),
                                    static_cast<size_t>(N) * H * sizeof(float));
                    }
                    svc->done = false;
                }
                if (hiOk) {
                    for (size_t i = 0; i < static_cast<size_t>(N) * H; ++i) {
                        moeAccAll[i] = accLo[i] + accHi[i];
                    }
                    static bool reported = false;
                    if (!reported) {
                        reported = true;
                        std::fprintf(stderr,
                                     "[qwen4] ep: batch combined split active on "
                                     "2 devices\n");
                    }
                    runCombinedBatchCheck();
                } else {
                    std::fprintf(stderr, "[qwen4] combined split failed: %s\n",
                                 hiErr.c_str());
                    gpuFailed = true;
                }
            }
        }
    }
}
