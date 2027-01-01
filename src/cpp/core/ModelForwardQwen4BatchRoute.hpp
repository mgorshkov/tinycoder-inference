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

// ModelForwardQwen4BatchRoute.hpp -- the Qwen4 batch router and host CSR.
// Included inside the layer loop where E/K/FF, the router buffers and the bmmDev
// binding are visible.  TINYCODER_QWEN4_ROUTE_SPLIT=1 prints the router call
// (including the device-router sync) and the host CSR separately.
#pragma once

const bool routeSplit =
        std::getenv("TINYCODER_QWEN4_ROUTE_SPLIT") != nullptr;

const auto bgT1 = std::chrono::steady_clock::now();
// Device router: logits, softmax, top-k and renormalisation run on the
// device; only the selected ids/weights (and the logits when the route-gap
// diagnostic is enabled) cross to the host for the CSR build.
const bool routeGapDebug =
        std::getenv("TINYCODER_QWEN4_ROUTE_GAP") != nullptr;
const bool routeEpCheck =
        std::getenv("TINYCODER_QWEN4_EP_CHECK") != nullptr;
const bool routeCombined =
        layerSplit && batchSplitPolicy.layerSplit &&
        batchSplitPolicy.expertSplit && kQwen4CombinedSplitEnabled;
const bool deviceCandidate =
        layerSplit && devFront && mixDevPtr != nullptr &&
        routeGapDebug == false &&
        std::getenv("TINYCODER_QWEN4_ROUTE_HASH") == nullptr &&
        w.ffnGateInpMoe.type == 0u && w.ffnGateInpMoe.rows == E &&
        w.ffnGateInpMoe.cols == H && E <= 256u &&
        qwen4PeerEnabled() && N <= batchSplitMax &&
        (E % 2u) == 0u && w.ffnGateExps.rows == E * FF &&
        w.ffnUpExps.rows == E * FF &&
        w.ffnDownExpsMoe.rows == E * H &&
        w.ffnGateExps.type == GGML_TYPE_IQ4_XS &&
        w.ffnUpExps.type == GGML_TYPE_IQ4_XS &&
        w.ffnDownExpsMoe.type == GGML_TYPE_Q4_K;
bool routeGpu = false;
const int32_t *routeIdxDev = nullptr;
const float *routeWgtDev = nullptr;
if (devFront && mixDevPtr != nullptr && w.ffnGateInpMoe.type == 0u &&
    w.ffnGateInpMoe.rows == E && w.ffnGateInpMoe.cols == H &&
    E <= 256u) {
    std::string rerr;
    routeGpu = gpu::qwen4MoeRouter(
            nTok, H, E, K, mixDevPtr,
            reinterpret_cast<const float *>(
                    w.ffnGateInpMoe.data.data()),
            (deviceCandidate && !routeEpCheck) ? nullptr
                                               : tokExpert.data(),
            (deviceCandidate && !routeEpCheck) ? nullptr
                                               : tokWeight.data(),
            routeGapDebug ? routerLogitsAll.data() : nullptr, rerr,
            &routeIdxDev, &routeWgtDev);
    if (!routeGpu) {
        static bool reportedRouter = false;
        if (!reportedRouter) {
            reportedRouter = true;
            std::fprintf(stderr,
                         "[qwen4] GPU router unavailable, using CPU "
                         "route: %s\n",
                         rerr.c_str());
        }
    }
}
if (!routeGpu) {
    // Router logits for the whole prompt in one call; the
    // softmax / top-k / renormalise below is the token-major code
    // on the same per-token row.
    if (!bmmDev(w.ffnGateInpMoe, mixAll.data(), mixDevPtr,
                routerLogitsAll.data(), nTok, gerr)) {
        std::fprintf(stderr, "[qwen4] batched router failed: %s\n",
                     gerr.c_str());
        gpuFailed = true;
        return true;
    }
    ThreadPool::current().parallelFor(
            0, static_cast<uint32_t>(N), [&](uint32_t ti) {
                thread_local std::vector<float> probs;
                thread_local std::vector<
                        std::pair<float, uint32_t>>
                        scored;
                if (probs.size() < E) {
                    probs.resize(E);
                    scored.resize(E);
                }
                const float *routerRow =
                        routerLogitsAll.data() +
                        static_cast<size_t>(ti) * E;
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t e = 0; e < E; ++e)
                    mx = std::max(mx, routerRow[e]);
                double sum = 0.0;
                for (uint32_t e = 0; e < E; ++e) {
                    probs[e] = std::exp(routerRow[e] - mx);
                    sum += probs[e];
                }
                const float invSum =
                        static_cast<float>(1.0 / sum);
                for (uint32_t e = 0; e < E; ++e)
                    probs[e] *= invSum;
                for (uint32_t e = 0; e < E; ++e)
                    scored[e] = {probs[e], e};
                std::partial_sort(scored.begin(),
                                  scored.begin() + K, scored.end(),
                                  [](const auto &a, const auto &b) {
                                      return a.first > b.first;
                                  });
                double wsum = 0.0;
                for (uint32_t r = 0; r < K; ++r)
                    wsum += scored[r].first;
                const float invW = static_cast<float>(
                        1.0 / std::max(wsum, 6.103515625e-05));
                for (uint32_t r = 0; r < K; ++r) {
                    tokExpert[ti * K + r] = scored[r].second;
                    tokWeight[ti * K + r] =
                            scored[r].first * invW;
                }
            });
}
const auto routeT1 = std::chrono::steady_clock::now();
// A/B device route for the shipped layer split: group the router's
// device ids/weights and run the grouped/exact MoE from those device
// arrays.  The host CSR below is still built until the fallback and
// the other split modes are switched over; the canonical path reads
// only the device arrays.
gpu::Qwen4MoeGroupDev routeGroup;
bool deviceBatchRoute =
        deviceCandidate && routeGpu && routeIdxDev != nullptr &&
        routeWgtDev != nullptr;
if (deviceBatchRoute) {
    // The combined split groups only the half owned by this card; every
    // layer's remaining half is grouped on the peer from the same ids.
    const uint32_t routeFirst =
            routeCombined && Qwen4Peer::currentCard() != 0u ? (E / 2u) : 0u;
    const uint32_t routeNExp =
            routeCombined ? (E / 2u) : E;
    std::string grerr;
    if (!gpu::qwen4MoeRouteGroupDev(routeIdxDev, nTok, K, routeNExp,
                                    routeFirst, 8u, routeGroup, grerr)) {
        std::fprintf(stderr,
                     "[qwen4] device batch grouping failed: %s\n",
                     grerr.c_str());
        gpuFailed = true;
        return true;
    }
}
std::fill(moeAccAll.begin(), moeAccAll.end(), 0.0f);

// CSR: expert -> the (token, rank) items routed to it.  The shipped
// layer split runs the device route and never builds this host CSR.
std::vector<uint32_t> start(E + 1, 0);
std::vector<std::pair<uint32_t, uint32_t>> items(N *K);
auto routeT2 = routeT1;
if (!deviceBatchRoute || routeEpCheck) {
    for (size_t ti = 0; ti < N; ++ti) {
        for (uint32_t r = 0; r < K; ++r)
            ++start[tokExpert[ti * K + r] + 1];
    }
    for (uint32_t e = 0; e < E; ++e) start[e + 1] += start[e];
    std::vector<uint32_t> cursor(start.begin(), start.end());
    for (size_t ti = 0; ti < N; ++ti) {
        for (uint32_t r = 0; r < K; ++r) {
            const uint32_t e = tokExpert[ti * K + r];
            items[cursor[e]++] = {static_cast<uint32_t>(ti), r};
        }
    }
    routeT2 = std::chrono::steady_clock::now();
}
if (gpuProf) {
    stageSyncNow();
    bgMsRoute += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - bgT1)
                         .count();
}
if (!deviceBatchRoute &&
    std::getenv("TINYCODER_QWEN4_ROUTE_HASH") != nullptr) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < tokExpert.size(); ++i) {
        h ^= tokExpert[i];
        h *= 1099511628211ull;
    }
    std::fprintf(stderr, "[qwen4] route hash layer=%u h=%016llx\n",
                 static_cast<unsigned>(layer),
                 static_cast<unsigned long long>(h));
}
if (!deviceBatchRoute &&
    std::getenv("TINYCODER_QWEN4_ROUTE_GAP") != nullptr) {
    // How close was the K-th/K+1-th router decision anywhere in
    // the prompt: a tiny gap at a layer that then diverges between
    // two arms says the divergence is a near-tie flip, not a
    // wrong expert.
    double minGap = 1e30;
    uint32_t minTok = 0;
    for (size_t ti = 0; ti < N; ++ti) {
        const float *row =
                routerLogitsAll.data() + ti * static_cast<size_t>(E);
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t e = 0; e < E; ++e)
            mx = std::max(mx, row[e]);
        double sum = 0.0;
        std::vector<float> p(static_cast<size_t>(E));
        for (uint32_t e = 0; e < E; ++e) {
            p[e] = std::exp(row[e] - mx);
            sum += p[e];
        }
        for (uint32_t e = 0; e < E; ++e)
            p[e] = static_cast<float>(p[e] / sum);
        // K-th and (K+1)-th via partial sort (K is small).
        std::partial_sort(p.begin(),
                          p.begin() + static_cast<long>(K + 1),
                          p.end(), std::greater<float>());
        const double gap = static_cast<double>(p[K - 1]) -
                           static_cast<double>(p[K]);
        if (gap < minGap) {
            minGap = gap;
            minTok = static_cast<uint32_t>(ti);
        }
    }
    std::fprintf(stderr,
                 "[qwen4] route gap layer=%u min=%.3e tok=%u\n",
                 static_cast<unsigned>(layer), minGap, minTok);
}


if (routeSplit) {
    const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (deviceBatchRoute) {
        std::fprintf(stderr,
                     "[qwen4] route split layer=%u router=%.1f\n",
                     static_cast<unsigned>(layer), ms(bgT1, routeT1));
    } else {
        std::fprintf(stderr,
                     "[qwen4] route split layer=%u router=%.1f "
                     "csr=%.1f\n",
                     static_cast<unsigned>(layer), ms(bgT1, routeT1),
                     ms(routeT1, routeT2));
    }
}
