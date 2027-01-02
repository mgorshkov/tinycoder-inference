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
 * TinyCoder -- qwen4exp token-path MoE FFN
 *
 * The token-major MoE lambda split out of ModelForwardQwen4.cpp at the section
 * boundary for the 2,000-line rule.  It is included inside forwardQwen4, after
 * the router/device-front setup, so the surrounding local lambdas and buffers
 * remain in scope.
 */
auto moeFfn = [&](const LayerWeights &lw, const float *x, float *out,
                  uint32_t layer, size_t pos,
                  [[maybe_unused]] bool device) -> bool {
    const auto profT0 = std::chrono::steady_clock::now();
    const double profG0 =
            gpuMsTotal + gpuMsGathered + gpuMsMoeDecode;
    const uint32_t E = c.expertCount;
    const uint32_t K = c.expertUsedCount;
    const uint32_t FF = c.expertFeedForwardLength;
    static const bool qw4RouteHash =
            std::getenv("TINYCODER_QWEN4_ROUTE_HASH") != nullptr;
    static const bool qw4RouteGap =
            std::getenv("TINYCODER_QWEN4_ROUTE_GAP") != nullptr;

    const bool haveShexp = !lw.ffnGateShexp.empty() &&
                           !lw.ffnUpShexp.empty() &&
                           !lw.ffnDownShexp.empty();
#ifdef USE_CUDA
    if (device) {
        if (!useGpu || lw.ffnGateExps.empty() ||
            lw.ffnUpExps.empty() || lw.ffnDownExpsMoe.empty() ||
            lw.ffnGateInpMoe.type != 0u || lw.ffnGateInpMoe.rows != E ||
            lw.ffnGateInpMoe.cols != H) {
            return false;
        }
        const float *mixDev =
                qwen4GpuModel()->qwen4HcMixDevPtr();
        if (mixDev == nullptr) return false;
        const bool wantRouteHost = qw4RouteHash || qw4RouteGap;
        const int32_t *devIds = nullptr;
        const float *devWgt = nullptr;
        std::string rerr;
        if (!gpu::qwen4MoeRouter(
                    1u, H, E, K, mixDev,
                    reinterpret_cast<const float *>(
                            lw.ffnGateInpMoe.data.data()),
                    wantRouteHost ? moeExpertIds.data() : nullptr,
                    wantRouteHost ? moeExpertW.data() : nullptr,
                    qw4RouteGap ? moeLogits.data() : nullptr, rerr,
                    &devIds, &devWgt)) {
            std::fprintf(stderr,
                         "[qwen4] token device route failed: %s\n",
                         rerr.c_str());
            return false;
        }
        if (qw4RouteHash) {
            uint64_t h = 0;
            for (uint32_t r = 0; r < K; ++r) {
                uint64_t v =
                        static_cast<uint64_t>(moeExpertIds[r]) +
                        0x9E3779B97F4A7C15ull;
                v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
                v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
                v ^= v >> 31;
                h += v;
            }
            std::fprintf(stderr,
                         "[qwen4] route hash layer=%u pos=%zu "
                         "h=%016llx\n",
                         static_cast<unsigned>(layer), pos,
                         static_cast<unsigned long long>(h));
        }
        if (qw4RouteGap) {
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < E; ++e)
                mx = std::max(mx, moeLogits[e]);
            double sum = 0.0;
            for (uint32_t e = 0; e < E; ++e) {
                moeProbs[e] = std::exp(moeLogits[e] - mx);
                sum += moeProbs[e];
            }
            const float invSum = static_cast<float>(1.0 / sum);
            for (uint32_t e = 0; e < E; ++e)
                moeProbs[e] *= invSum;
            for (uint32_t e = 0; e < E; ++e)
                moeScored[e] = {moeProbs[e], e};
            std::partial_sort(moeScored.begin(),
                              moeScored.begin() + K, moeScored.end(),
                              [](const auto &a, const auto &b) {
                                  return a.first > b.first;
                              });
            float next = 0.0f;
            for (uint32_t e = K; e < E; ++e)
                next = std::max(next, moeScored[e].first);
            const double gap =
                    static_cast<double>(moeScored[K - 1u].first) -
                    static_cast<double>(next);
            std::fprintf(stderr,
                         "[qwen4] route gap layer=%u pos=%zu "
                         "min=%.3e\n",
                         static_cast<unsigned>(layer), pos, gap);
        }
        const auto devT0 = std::chrono::steady_clock::now();
        const bool devOk = qwen4GpuModel()->qwen4MoeDecodeDev(
                lw.ffnGateExps.type,
                lw.ffnGateExps.data.data(),
                qw4RowBytes(lw.ffnGateExps), lw.ffnGateExps.rows,
                lw.ffnUpExps.type, lw.ffnUpExps.data.data(),
                qw4RowBytes(lw.ffnUpExps), lw.ffnUpExps.rows,
                lw.ffnDownExpsMoe.type,
                lw.ffnDownExpsMoe.data.data(),
                qw4RowBytes(lw.ffnDownExpsMoe),
                lw.ffnDownExpsMoe.rows, H, FF, H, devIds, K,
                devWgt, mixDev, rerr);
        if (gpuProf) {
            gpuMsMoeDecode +=
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - devT0)
                            .count();
            ++gpuMoeDecodeCalls;
        }
        if (!devOk) {
            std::fprintf(stderr,
                         "[qwen4] token device MoE failed: %s\n",
                         rerr.c_str());
            return false;
        }
        if (haveShexp) {
            float *gateInpDev =
                    qwen4GpuModel()->qwen4ShexpGateInpDev(1u, rerr);
            if (gateInpDev == nullptr) {
                std::fprintf(stderr,
                             "[qwen4] token shexp gate buffer failed: "
                             "%s\n",
                             rerr.c_str());
                return false;
            }
            if (!lw.ffnGateInpShexp.empty()) {
                if (!qwen4GpuModel()->gemmGrouped(
                            lw.ffnGateInpShexp.type,
                            lw.ffnGateInpShexp.data.data(),
                            qw4RowBytes(lw.ffnGateInpShexp), 0u,
                            lw.ffnGateInpShexp.rows,
                            lw.ffnGateInpShexp.cols, 1u, nullptr,
                            nullptr, rerr, mixDev, gateInpDev)) {
                    std::fprintf(stderr,
                                 "[qwen4] token shexp gate projection "
                                 "failed: %s\n",
                                 rerr.c_str());
                    return false;
                }
            } else if (cudaMemsetAsync(
                               gateInpDev, 0, sizeof(float),
                               gpu::currentStream()) != cudaSuccess) {
                return false;
            }
            const uint32_t SFF =
                    c.expertSharedFeedForwardLength;
            if (!gpu::qwen4ShexpBatch(
                        qwen4GpuModel(), 1u, H, SFF,
                        lw.ffnGateShexp.type,
                        lw.ffnGateShexp.data.data(),
                        qw4RowBytes(lw.ffnGateShexp),
                        lw.ffnUpShexp.type,
                        lw.ffnUpShexp.data.data(),
                        qw4RowBytes(lw.ffnUpShexp),
                        lw.ffnDownShexp.type,
                        lw.ffnDownShexp.data.data(),
                        qw4RowBytes(lw.ffnDownShexp), mixDev, nullptr,
                        nullptr, nullptr, rerr, gateInpDev, true)) {
                std::fprintf(stderr,
                             "[qwen4] token shexp failed: %s\n",
                             rerr.c_str());
                return false;
            }
        }
        return true;
    }
#endif
    float shexpGateInp = 0.0f;
    if (haveShexp) {
        std::vector<std::pair<const QuantizedMatrix *, float *>> ms;
        ms.reserve(4);
        ms.push_back({&lw.ffnGateInpMoe, moeLogits.data()});
        if (!lw.ffnGateInpShexp.empty()) {
            ms.push_back({&lw.ffnGateInpShexp, &shexpGateInp});
        }
        ms.push_back({&lw.ffnGateShexp, moeShexpGate.data()});
        ms.push_back({&lw.ffnUpShexp, moeShexpUp.data()});
        // Default to the CPU fallback; with CUDA the device attempt flips
        // allOk to true only when the batched device GEMV succeeded. A
        // CPU-only build has no device attempt and takes the fallback
        // unconditionally.
#ifdef USE_CUDA
        bool allOk = false;
        if (!useGpu) allOk = false;
        if (useGpu) {
            std::vector<gpu::GPUModel::GemvMultiDesc> descs;
            bool okAll = true;
            for (const auto &p: ms) {
                const QuantizedMatrix &m = *p.first;
                if (m.empty()) {
                    okAll = false;
                    break;
                }
                const uint32_t bs = ggmlBlockSize(m.type);
                const uint32_t ts = ggmlTypeSize(m.type);
                if (bs == 0 || ts == 0) {
                    okAll = false;
                    break;
                }
                const uint64_t bpr =
                        (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                gpu::GPUModel::GemvMultiDesc d;
                d.ggmlType = m.type;
                d.hostW = m.data.data();
                d.rowBytes = static_cast<uint32_t>(bpr * ts);
                d.rows = m.rows;
                d.cols = m.cols;
                d.hostOut = p.second;
                descs.push_back(d);
            }
            if (okAll && !descs.empty()) {
                std::string gerr;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = qwen4GpuModel()->gemvMulti(
                        descs.data(),
                        static_cast<uint32_t>(descs.size()), x, gerr);
                if (gpuProf) {
                    gpuMsTotal +=
                            std::chrono::duration<double,
                                                  std::milli>(
                                    std::chrono::steady_clock::now() -
                                    t0)
                                    .count();
                    ++gpuCalls;
                }
                if (ok) {
                    allOk = true;
                } else {
                    allOk = false;
                }
            }
        }
        if (!allOk)
#endif
        {
            mm(lw.ffnGateInpMoe, x, moeLogits.data());
            if (!lw.ffnGateInpShexp.empty()) {
                mm(lw.ffnGateInpShexp, x, &shexpGateInp);
            }
            mm(lw.ffnGateShexp, x, moeShexpGate.data());
            mm(lw.ffnUpShexp, x, moeShexpUp.data());
        }
    } else {
        mm(lw.ffnGateInpMoe, x, moeLogits.data());
    }
    float mx = -std::numeric_limits<float>::infinity();
    for (uint32_t e = 0; e < E; ++e) mx = std::max(mx, moeLogits[e]);
    double sum = 0.0;
    for (uint32_t e = 0; e < E; ++e) {
        moeProbs[e] = std::exp(moeLogits[e] - mx);
        sum += moeProbs[e];
    }
    const float invSum = static_cast<float>(1.0 / sum);
    for (uint32_t e = 0; e < E; ++e) moeProbs[e] *= invSum;
    for (uint32_t e = 0; e < E; ++e) moeScored[e] = {moeProbs[e], e};
    std::partial_sort(moeScored.begin(), moeScored.begin() + K,
                      moeScored.end(),
                      [](const auto &a, const auto &b) {
                          return a.first > b.first;
                      });
    if (qw4RouteHash) {
        // Order-insensitive over the selected set: the split adds the
        // card partials in a different order, so a rank swap inside
        // the top-k is not a routing change.  Summing a splitmix64 of
        // each id makes a set change (the one that matters at the
        // K-th/K+1-th boundary) and ignores a reorder.
        uint64_t h = 0;
        for (uint32_t r = 0; r < K; ++r) {
            uint64_t v =
                    static_cast<uint64_t>(moeScored[r].second) +
                    0x9E3779B97F4A7C15ull;
            v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
            v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
            v ^= v >> 31;
            h += v;
        }
        std::fprintf(stderr,
                     "[qwen4] route hash layer=%u pos=%zu h=%016llx\n",
                     static_cast<unsigned>(layer), pos,
                     static_cast<unsigned long long>(h));
    }
    if (qw4RouteGap) {
        // The K-th probability (`moeScored[K-1]`) minus the largest
        // of the remaining ones, i.e. the K-th vs (K+1)-th gap.
        float next = 0.0f;
        for (uint32_t e = K; e < E; ++e)
            next = std::max(next, moeScored[e].first);
        const double gap =
                static_cast<double>(moeScored[K - 1u].first) -
                static_cast<double>(next);
        std::fprintf(stderr,
                     "[qwen4] route gap layer=%u pos=%zu min=%.3e\n",
                     static_cast<unsigned>(layer), pos, gap);
    }
    double wsum = 0.0;
    for (uint32_t r = 0; r < K; ++r) wsum += moeScored[r].first;
    const float invW = static_cast<float>(
            1.0 / std::max(wsum, 6.103515625e-05));

    std::fill(moeAcc.begin(), moeAcc.end(), 0.0f);
#ifdef USE_CUDA
    bool expertsFused = false;
    if (useGpu && !lw.ffnGateExps.empty() &&
        !lw.ffnUpExps.empty() && !lw.ffnDownExpsMoe.empty()) {
        for (uint32_t r = 0; r < K; ++r) {
            moeExpertIds[r] = moeScored[r].second;
            moeExpertW[r] = moeScored[r].first * invW;
        }
        const uint32_t gateRowBytes = qw4RowBytes(lw.ffnGateExps);
        const uint32_t upRowBytes = qw4RowBytes(lw.ffnUpExps);
        const uint32_t downRowBytes = qw4RowBytes(lw.ffnDownExpsMoe);
        // Expert parallel (TINYCODER_GPUS=2): card 0 owns experts
        // [0,E/2), card 1 owns [E/2,E).  Each card caches only its
        // half, so the set fits twice over, and the two host partial
        // sums add to the single-card result up to accumulation order.
        const uint32_t half = E / 2u;
        // A failed split disables it for the process: retrying a shape
        // that does not fit on every layer would only re-pay the cost.
        static bool epFellBack = false;
        const bool combinedTokenLayers =
                combinedTokenSplit && tokenLayerSplit;
        const bool splittable =
                !epFellBack && (E % 2u) == 0u && half > 0u &&
                qwen4PeerEnabled() &&
                (!tokenLayerSplit || combinedTokenLayers) &&
                lw.ffnGateExps.rows == E * FF &&
                lw.ffnUpExps.rows == E * FF &&
                lw.ffnDownExpsMoe.rows == E * H;
        if (tokenPeerReady && tokenSplitPolicy.expertSplit && !splittable) {
            static bool expertSplitSkipLogged = false;
            if (!expertSplitSkipLogged) {
                expertSplitSkipLogged = true;
                std::fprintf(stderr,
                             "[qwen4] ep: token expert split skipped "
                             "(E=%u FF=%u H=%u rows=%u/%u/%u); "
                             "single-card fallback\n",
                             E, FF, H, lw.ffnGateExps.rows,
                             lw.ffnUpExps.rows, lw.ffnDownExpsMoe.rows);
            }
        }
        const auto fT0 = std::chrono::steady_clock::now();
        if (splittable) {
            // Reused across layers and tokens: the split runs once per
            // layer per token, and six fresh vectors (two of H floats)
            // per call would allocate inside the decode loop.
            static thread_local std::vector<uint32_t> idsLo, idsHi;
            static thread_local std::vector<float> wLo, wHi, accLo,
                    accHi;
            if (idsLo.capacity() < K) {
                idsLo.reserve(K);
                idsHi.reserve(K);
                wLo.reserve(K);
                wHi.reserve(K);
            }
            idsLo.clear();
            idsHi.clear();
            wLo.clear();
            wHi.clear();
            accLo.assign(H, 0.0f);
            accHi.assign(H, 0.0f);
            for (uint32_t r = 0; r < K; ++r) {
                if (moeExpertIds[r] < half) {
                    idsLo.push_back(moeExpertIds[r]);
                    wLo.push_back(moeExpertW[r]);
                } else {
                    idsHi.push_back(moeExpertIds[r] - half);
                    wHi.push_back(moeExpertW[r]);
                }
            }
            std::string loErr, hiErr;
            const uint8_t *gateBase = lw.ffnGateExps.data.data();
            const uint8_t *upBase = lw.ffnUpExps.data.data();
            const uint8_t *downBase = lw.ffnDownExpsMoe.data.data();
            const uint64_t gateOff =
                    static_cast<uint64_t>(half) * FF * gateRowBytes;
            const uint64_t upOff =
                    static_cast<uint64_t>(half) * FF * upRowBytes;
            const uint64_t downOff =
                    static_cast<uint64_t>(half) * H * downRowBytes;
            const bool ownHigh =
                    combinedTokenLayers &&
                    layer >= tokenLayerSplitAt;
            if (!ownHigh) {
                // Post card 1's half, run card 0's half, then join: the
                // two cards must overlap, so join is not part of post.
                static const bool epTiming =
                        std::getenv("TINYCODER_QWEN4_EP_TIMING") != nullptr;
                const auto tPost = std::chrono::steady_clock::now();
                bool hiOk = true;
                bool hiPosted = !idsHi.empty();
                // The scratch is thread_local and a lambda does not capture
                // statics (it reads the executing thread's own instance),
                // so hand the worker plain pointers into card 0's vectors.
                const uint32_t nHi = static_cast<uint32_t>(idsHi.size());
                const uint32_t *idsHiPtr = idsHi.data();
                const float *wHiPtr = wHi.data();
                float *accHiPtr = accHi.data();
                // Declared outside the if: the job runs asynchronously and
                // must not reference a variable whose scope has ended.
                gpu::GPUModel *peer = Qwen4Peer::instance().model();
                if (hiPosted) {
                    Qwen4Peer::instance().post([&] {
                        hiOk = peer->qwen4MoeDecode(
                                lw.ffnGateExps.type, gateBase + gateOff,
                                gateRowBytes, (E - half) * FF,
                                lw.ffnUpExps.type, upBase + upOff, upRowBytes,
                                (E - half) * FF, lw.ffnDownExpsMoe.type,
                                downBase + downOff, downRowBytes,
                                (E - half) * H, H, FF, H, idsHiPtr, nHi,
                                wHiPtr, x, accHiPtr, hiErr);
                    });
                }
                const auto tLo0 = std::chrono::steady_clock::now();
                bool loOk = true;
                if (!idsLo.empty()) {
                    loOk = qwen4GpuModel()->qwen4MoeDecode(
                            lw.ffnGateExps.type, lw.ffnGateExps.data.data(),
                            gateRowBytes, half * FF, lw.ffnUpExps.type,
                            lw.ffnUpExps.data.data(), upRowBytes, half * FF,
                            lw.ffnDownExpsMoe.type,
                            lw.ffnDownExpsMoe.data.data(), downRowBytes,
                            half * H, H, FF, H, idsLo.data(),
                            static_cast<uint32_t>(idsLo.size()), wLo.data(), x,
                            accLo.data(), loErr);
                }
                const auto tLo1 = std::chrono::steady_clock::now();
                if (hiPosted) {
                    try {
                        Qwen4Peer::instance().join();
                    } catch (const std::exception &ex) {
                        hiOk = false;
                        hiErr = std::string("card 1 threw: ") + ex.what();
                    } catch (...) {
                        hiOk = false;
                        hiErr = "card 1 threw a non-standard exception";
                    }
                }
                const auto tJoin = std::chrono::steady_clock::now();
                if (epTiming) {
                    static int shown = 0;
                    ++shown;
                    // Skip the first token's layers: their first-use staging
                    // is not the steady state the split is measured on.
                    if (shown > 40 && shown < 45) {
                        const auto ms = [](const auto &a, const auto &b) {
                            return std::chrono::duration<double, std::milli>(
                                           b - a)
                                    .count();
                        };
                        std::fprintf(stderr,
                                     "[qwen4] ep: timing post_to_lo=%.3f "
                                     "lo=%.3f join_wait=%.3f total=%.3f ms\n",
                                     ms(tPost, tLo0), ms(tLo0, tLo1),
                                     ms(tLo1, tJoin), ms(tPost, tJoin));
                    }
                }
                expertsFused = loOk && hiOk;
                // Full-result check (TINYCODER_QWEN4_EP_CHECK=1): the split
                // sum must match the single-card call over the full
                // pointers, full rows and the original ids.  The cross-card
                // recompute this replaces used the same offsets and ids as
                // the peer call, so it could not catch a wrong offset or
                // rebase; this can.  Once per process, on the first split
                // layer.  The reference allocates one layer of full expert
                // matrices in card 0's cache (the log line says so).
                static const bool epCheck =
                        std::getenv("TINYCODER_QWEN4_EP_CHECK") != nullptr;
                if (epCheck && expertsFused) {
                    static bool checked = false;
                    if (!checked) {
                        checked = true;
                        std::vector<float> accFull(H, 0.0f);
                        std::string refErr;
                        const bool refOk = qwen4GpuModel()->qwen4MoeDecode(
                                lw.ffnGateExps.type, lw.ffnGateExps.data.data(),
                                gateRowBytes, lw.ffnGateExps.rows,
                                lw.ffnUpExps.type, lw.ffnUpExps.data.data(),
                                upRowBytes, lw.ffnUpExps.rows,
                                lw.ffnDownExpsMoe.type,
                                lw.ffnDownExpsMoe.data.data(), downRowBytes,
                                lw.ffnDownExpsMoe.rows, H, FF, H,
                                moeExpertIds.data(), K, moeExpertW.data(), x,
                                accFull.data(), refErr);
                        if (refOk) {
                            float maxAbs = 0.0f;
                            double sq = 0.0;
                            for (uint32_t i = 0; i < H; ++i) {
                                const float split = accLo[i] + accHi[i];
                                const float d = std::fabs(split - accFull[i]);
                                if (d > maxAbs) maxAbs = d;
                                sq += static_cast<double>(d) * d;
                            }
                            std::fprintf(stderr,
                                         "[qwen4] ep: full-result check "
                                         "maxAbsDiff=%.3e rms=%.3e "
                                         "(reference adds one layer of full "
                                         "experts to card 0's cache)\n",
                                         static_cast<double>(maxAbs),
                                         std::sqrt(sq / static_cast<double>(H)));
                        } else {
                            std::fprintf(stderr,
                                         "[qwen4] ep: full-result check "
                                         "reference failed: %s\n",
                                         refErr.c_str());
                        }
                    }
                }
                if (expertsFused) {
                    for (uint32_t i = 0; i < H; ++i)
                        moeAcc[i] = accLo[i] + accHi[i];
                    static uint64_t epCalls = 0;
                    if (++epCalls == 1 || (epCalls % 4096u) == 0u) {
                        std::fprintf(stderr,
                                     "[qwen4] ep: split k0=%u k1=%u\n",
                                     static_cast<unsigned>(idsLo.size()),
                                     static_cast<unsigned>(idsHi.size()));
                    }
                } else {
                    epFellBack = true;
                    std::fprintf(stderr,
                                 "[qwen4] ep: split unavailable "
                                 "(lo=%d hi=%d E=%u FF=%u H=%u loErr=%s "
                                 "hiErr=%s); single-card fallback\n",
                                 static_cast<int>(loOk),
                                 static_cast<int>(hiOk), E, FF, H,
                                 loErr.c_str(), hiErr.c_str());
                }
            } else {
                // Card 1's layer: the current card owns the high half and
                // card 0's main thread serves the low half while the high
                // half runs here.
                Q4CombinedCard0Service *svc = combinedTokenService;
                if (svc == nullptr) {
                    expertsFused = false;
                    epFellBack = true;
                    std::fprintf(stderr,
                                 "[qwen4] ep: combined token service "
                                 "unavailable; single-card fallback\n");
                } else {
                    svc->tokenX.assign(x, x + H);
                    svc->tokenIds = idsLo;
                    svc->tokenWgt = wLo;
                    svc->lowAcc.assign(H, 0.0f);
                    bool loQueued = false;
                    bool loOk = true;
                    bool hiOk = true;
                    if (!idsLo.empty()) {
                        auto lowJob = [&, svc]() {
                            std::string err;
                            if (!qwen4GpuModel()->qwen4MoeDecode(
                                        lw.ffnGateExps.type,
                                        lw.ffnGateExps.data.data(),
                                        gateRowBytes, half * FF,
                                        lw.ffnUpExps.type,
                                        lw.ffnUpExps.data.data(),
                                        upRowBytes, half * FF,
                                        lw.ffnDownExpsMoe.type,
                                        lw.ffnDownExpsMoe.data.data(),
                                        downRowBytes, half * H, H, FF, H,
                                        svc->tokenIds.data(),
                                        static_cast<uint32_t>(
                                                svc->tokenIds.size()),
                                        svc->tokenWgt.data(),
                                        svc->tokenX.data(),
                                        svc->lowAcc.data(), err)) {
                                throw std::runtime_error(
                                        err.empty()
                                                ? "combined token low expert "
                                                  "failed"
                                                : err);
                            }
                        };
                        {
                            std::lock_guard<std::mutex> lk(svc->m);
                            if (svc->hasJob) {
                                loOk = false;
                                loErr = "combined token: service request "
                                        "already pending";
                            } else {
                                svc->errorText.clear();
                                svc->job = std::move(lowJob);
                                svc->hasJob = true;
                                svc->done = false;
                                loQueued = true;
                            }
                        }
                        if (loQueued) svc->cv.notify_all();
                    }
                    if (!idsHi.empty()) {
                        hiOk = qwen4GpuModel()->qwen4MoeDecode(
                                lw.ffnGateExps.type, gateBase + gateOff,
                                gateRowBytes, (E - half) * FF,
                                lw.ffnUpExps.type, upBase + upOff, upRowBytes,
                                (E - half) * FF, lw.ffnDownExpsMoe.type,
                                downBase + downOff, downRowBytes,
                                (E - half) * H, H, FF, H, idsHi.data(),
                                static_cast<uint32_t>(idsHi.size()),
                                wHi.data(), x, accHi.data(), hiErr);
                    }
                    if (loQueued) {
                        std::unique_lock<std::mutex> lk(svc->m);
                        svc->cv.wait(lk, [&] { return svc->done; });
                        if (!svc->errorText.empty()) {
                            loOk = false;
                            loErr = svc->errorText;
                        }
                        if (loOk) {
                            if (svc->lowAcc.size() < H) {
                                loOk = false;
                                loErr = "combined token: low accumulator "
                                        "missing";
                            } else {
                                std::memcpy(accLo.data(), svc->lowAcc.data(),
                                            H * sizeof(float));
                            }
                        }
                        svc->done = false;
                    }
                    expertsFused = loOk && hiOk;
                    if (expertsFused) {
                        for (uint32_t i = 0; i < H; ++i) {
                            moeAcc[i] = accLo[i] + accHi[i];
                        }
                        // The swapped direction's full-expert reference: the
                        // low half ran on card 0, so the reference runs on
                        // card 1 and streams the other half's slices in.
                        static const bool combinedCheck =
                                std::getenv("TINYCODER_QWEN4_EP_CHECK") !=
                                nullptr;
                        if (combinedCheck) {
                            static bool checked = false;
                            if (!checked) {
                                checked = true;
                                std::vector<float> accFull(H, 0.0f);
                                std::string refErr;
                                const bool refOk =
                                        qwen4GpuModel()->qwen4MoeDecode(
                                                lw.ffnGateExps.type,
                                                lw.ffnGateExps.data.data(),
                                                gateRowBytes,
                                                lw.ffnGateExps.rows,
                                                lw.ffnUpExps.type,
                                                lw.ffnUpExps.data.data(),
                                                upRowBytes,
                                                lw.ffnUpExps.rows,
                                                lw.ffnDownExpsMoe.type,
                                                lw.ffnDownExpsMoe.data.data(),
                                                downRowBytes,
                                                lw.ffnDownExpsMoe.rows, H, FF,
                                                H, moeExpertIds.data(), K,
                                                moeExpertW.data(), x,
                                                accFull.data(), refErr);
                                if (refOk) {
                                    float maxAbs = 0.0f;
                                    double sq = 0.0;
                                    for (uint32_t i = 0; i < H; ++i) {
                                        const float split =
                                                accLo[i] + accHi[i];
                                        const float d =
                                                std::fabs(split - accFull[i]);
                                        if (d > maxAbs) maxAbs = d;
                                        sq += static_cast<double>(d) * d;
                                    }
                                    std::fprintf(
                                            stderr,
                                            "[qwen4] ep: combined token "
                                            "full-result check maxAbsDiff=%.3e "
                                            "rms=%.3e\n",
                                            static_cast<double>(maxAbs),
                                            std::sqrt(sq /
                                                      static_cast<double>(H)));
                                } else {
                                    std::fprintf(
                                            stderr,
                                            "[qwen4] ep: combined token "
                                            "full-result check reference "
                                            "failed: %s\n",
                                            refErr.c_str());
                                }
                            }
                        }
                        static uint64_t epCalls = 0;
                        if (++epCalls == 1 || (epCalls % 4096u) == 0u) {
                            std::fprintf(stderr,
                                         "[qwen4] ep: combined split "
                                         "k0=%u k1=%u\n",
                                         static_cast<unsigned>(idsLo.size()),
                                         static_cast<unsigned>(idsHi.size()));
                        }
                    } else {
                        epFellBack = true;
                        std::fprintf(stderr,
                                     "[qwen4] ep: combined token split "
                                     "unavailable (lo=%d hi=%d loErr=%s "
                                     "hiErr=%s); single-card fallback\n",
                                     static_cast<int>(loOk),
                                     static_cast<int>(hiOk),
                                     loErr.c_str(), hiErr.c_str());
                    }
                }
            }
        }
        if (!expertsFused && !splittable) {
            std::string ferr;
            expertsFused = qwen4GpuModel()->qwen4MoeDecode(
                    lw.ffnGateExps.type, lw.ffnGateExps.data.data(),
                    gateRowBytes, lw.ffnGateExps.rows,
                    lw.ffnUpExps.type, lw.ffnUpExps.data.data(),
                    upRowBytes, lw.ffnUpExps.rows,
                    lw.ffnDownExpsMoe.type,
                    lw.ffnDownExpsMoe.data.data(), downRowBytes,
                    lw.ffnDownExpsMoe.rows, H, FF, H,
                    moeExpertIds.data(), K, moeExpertW.data(), x,
                    moeAcc.data(), ferr);
            if (!expertsFused &&
                ferr.find("do not fit") == std::string::npos) {
                static bool reportedF = false;
                if (!reportedF) {
                    reportedF = true;
                    std::fprintf(stderr,
                                 "[qwen4] fused moe decode unavailable: "
                                 "%s\n",
                                 ferr.c_str());
                }
            }
        }
        if (gpuProf) {
            gpuMsMoeDecode +=
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - fT0)
                            .count();
            ++gpuMoeDecodeCalls;
        }
    }
    if (!expertsFused) {
#else
    // CPU-only build: no device decode, always the per-expert fallback.
    {
#endif
#ifdef USE_CUDA
        bool gathered = false;
        if (useGpu && lw.ffnGateExps.type == lw.ffnUpExps.type) {
            const uint32_t gbs = ggmlBlockSize(lw.ffnGateExps.type);
            const uint64_t gbpr =
                    (static_cast<uint64_t>(lw.ffnGateExps.cols) + gbs - 1) / gbs;
            const uint32_t rowBytes =
                    static_cast<uint32_t>(gbpr * ggmlTypeSize(lw.ffnGateExps.type));
            for (uint32_t r = 0; r < K; ++r) {
                const uint32_t e = moeScored[r].second;
                moeGateSlices[r] = lw.ffnGateExps.data.data() +
                                   static_cast<size_t>(e) * FF * rowBytes;
                moeUpSlices[r] = lw.ffnUpExps.data.data() +
                                 static_cast<size_t>(e) * FF * rowBytes;
            }
            std::string gerr;
            const auto gT0 = std::chrono::steady_clock::now();
            const bool gateOk = qwen4GpuModel()->gemvGathered(
                    lw.ffnGateExps.type, moeGateSlices.data(), FF, K,
                    rowBytes, lw.ffnGateExps.cols, x, moeGateAll.data(),
                    gerr, 0, lw.ffnGateExps.data.data(),
                    lw.ffnGateExps.rows);
            if (gpuProf) {
                gpuMsGathered += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() -
                                         gT0)
                                         .count();
                ++gpuGatheredCalls;
            }
            const auto gT1 = std::chrono::steady_clock::now();
            const bool upOk = gateOk &&
                              qwen4GpuModel()->gemvGathered(
                                      lw.ffnUpExps.type,
                                      moeUpSlices.data(), FF, K, rowBytes,
                                      lw.ffnUpExps.cols, x,
                                      moeUpAll.data(), gerr, 0,
                                      lw.ffnUpExps.data.data(),
                                      lw.ffnUpExps.rows);
            if (gpuProf && gateOk) {
                gpuMsGathered += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() -
                                         gT1)
                                         .count();
                ++gpuGatheredCalls;
            }
            gathered = gateOk && upOk;
            if (!gathered) {
                std::fprintf(stderr,
                             "[qwen4] gathered expert GEMV failed, per-expert "
                             "fallback: %s\n",
                             gerr.c_str());
            }
        }
        bool downGathered = false;
        if (gathered) {
            const uint32_t dbs = ggmlBlockSize(lw.ffnDownExpsMoe.type);
            const uint64_t dbpr =
                    (static_cast<uint64_t>(lw.ffnDownExpsMoe.cols) + dbs - 1) /
                    dbs;
            const uint32_t downRowBytes = static_cast<uint32_t>(
                    dbpr * ggmlTypeSize(lw.ffnDownExpsMoe.type));
            for (uint32_t r = 0; r < K; ++r) {
                const uint32_t e = moeScored[r].second;
                moeDownSlices[r] = lw.ffnDownExpsMoe.data.data() +
                                   static_cast<size_t>(e) * H * downRowBytes;
                float *gRow = moeGateAll.data() + static_cast<size_t>(r) * FF;
                const float *uRow =
                        moeUpAll.data() + static_cast<size_t>(r) * FF;
                for (uint32_t i = 0; i < FF; ++i) {
                    const float g = gRow[i];
                    gRow[i] = (g / (1.0f + std::exp(-g))) * uRow[i];
                }
            }
            std::string dgerr;
            const auto dT0 = std::chrono::steady_clock::now();
            downGathered = qwen4GpuModel()->gemvGathered(
                    lw.ffnDownExpsMoe.type, moeDownSlices.data(), H, K,
                    downRowBytes, lw.ffnDownExpsMoe.cols,
                    moeGateAll.data(), moeDownAll.data(), dgerr, FF,
                    lw.ffnDownExpsMoe.data.data(),
                    lw.ffnDownExpsMoe.rows);
            if (gpuProf) {
                gpuMsGathered += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() -
                                         dT0)
                                         .count();
                ++gpuGatheredCalls;
            }
            if (!downGathered) {
                std::fprintf(stderr,
                             "[qwen4] gathered expert down GEMV failed, "
                             "per-expert fallback: %s\n",
                             dgerr.c_str());
            }
        }
#endif
        for (uint32_t r = 0; r < K; ++r) {
            const uint32_t e = moeScored[r].second;
            const float rw = moeScored[r].first * invW;
#ifdef USE_CUDA
            if (downGathered) {
                const float *d =
                        moeDownAll.data() + static_cast<size_t>(r) * H;
                for (uint32_t i = 0; i < H; ++i) moeAcc[i] += rw * d[i];
                continue;
            }
            if (gathered) {
                std::memcpy(moeGate.data(),
                            moeGateAll.data() + static_cast<size_t>(r) * FF,
                            FF * sizeof(float));
                std::memcpy(moeUp.data(),
                            moeUpAll.data() + static_cast<size_t>(r) * FF,
                            FF * sizeof(float));
            } else
#endif
            {
                mmRows(lw.ffnGateExps, x, e * FF, FF, moeGate.data());
                mmRows(lw.ffnUpExps, x, e * FF, FF, moeUp.data());
            }
            for (uint32_t i = 0; i < FF; ++i) {
                const float g = moeGate[i];
                moeGate[i] = (g / (1.0f + std::exp(-g))) * moeUp[i];
            }
            mmRows(lw.ffnDownExpsMoe, moeGate.data(), e * H, H,
                   moeDown.data());
            for (uint32_t i = 0; i < H; ++i) moeAcc[i] += rw * moeDown[i];
        }
    }// !expertsFused

    if (haveShexp) {
        for (uint32_t i = 0; i < c.expertSharedFeedForwardLength; ++i) {
            const float v = moeShexpGate[i];
            moeShexpGate[i] = (v / (1.0f + std::exp(-v))) * moeShexpUp[i];
        }
        mm(lw.ffnDownShexp, moeShexpGate.data(), moeDown.data());
        const float sg = 1.0f / (1.0f + std::exp(-shexpGateInp));
        for (uint32_t i = 0; i < H; ++i) moeAcc[i] += sg * moeDown[i];
    }
    std::memcpy(out, moeAcc.data(), H * sizeof(float));
    if (gpuProf) {
        dMoeWallMs += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - profT0)
                              .count();
        dMoeGpuMs +=
                (gpuMsTotal + gpuMsGathered + gpuMsMoeDecode) - profG0;
    }
    return true;
};
