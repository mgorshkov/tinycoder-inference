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
 * TinyCoder -- qwen4exp layer-major batched prefill (per-layer section)
 *
 * The body of Model::qwen4BatchPrefill from its per-layer loop to the end.
 * Split out of ModelForwardQwen4Batch.hpp at the layer-loop section boundary
 * for the 2,000-line rule; it is included from that file inside the function,
 * so the Ctx/Fns bindings and helper lambdas remain in scope.
 */

// llama.cpp's default multi-GPU split is by layer: with more than one card,
// each card owns a contiguous trunk-layer range and its own front model.  The
// legacy two-card expert split remains behind TINYCODER_QWEN4_EXPERT_SPLIT=1
// (or TINYCODER_QWEN4_LAYER_SPLIT=0) for A/B; three or more cards always use
// the layer split because the expert split is only defined for two cards.
// The combined layer+expert split is enabled explicitly by both env knobs.
// Card 0's layers split their experts on both cards, and card 1's layers use
// the card-0 low-expert service below.  The shipped layer split stays default.
constexpr bool kQwen4CombinedSplitEnabled = true;
const bool peerReady = qwen4PeerEnabled();
const uint32_t peerCards = Qwen4Peer::instance().cardCount();
const Qwen4SplitPolicy batchSplitPolicy = qwen4ResolveSplitPolicy(
        peerReady, peerCards, std::getenv("TINYCODER_QWEN4_LAYER_SPLIT"),
        std::getenv("TINYCODER_QWEN4_EXPERT_SPLIT"));
const bool layerSplit = peerReady && batchSplitPolicy.layerSplit &&
                        (peerCards > 2u || nLayer > 23u);
if (peerReady && batchSplitPolicy.layerSplit && batchSplitPolicy.expertSplit &&
    !kQwen4CombinedSplitEnabled) {
    static bool reportedCombinedPending = false;
    if (!reportedCombinedPending) {
        reportedCombinedPending = true;
        std::fprintf(stderr,
                     "[qwen4] combined layer+expert split is not enabled yet; "
                     "using the layer split\n");
    }
}
const uint32_t splitCards = layerSplit ? peerCards : 1u;
const auto mainRange = qwen4LayerRange(0u, splitCards, nLayer);
const uint32_t layerSplitAt = mainRange.second;
if (layerSplit) {
    static bool reportedLayerSplit = false;
    if (!reportedLayerSplit) {
        reportedLayerSplit = true;
        std::fprintf(stderr,
                     "[qwen4] layer split active: %u cards, card 0 layers "
                     "[0,%u)\n",
                     splitCards, layerSplitAt);
    }
}
const bool gdnStateResident = gdnDev;
const bool gdnShortBatch = gdnStateResident && nTok <= 64u;
if (gdnShortBatch) {
    for (uint32_t l = 0; l + 1 < nLayer; ++l) {
        if (!c.qwen4Recurrent(l)) continue;
        if (layerSplit && l >= layerSplitAt) continue;
        std::string sErr;
        if (!gpu::qwen4GdnStateUpload(
                    l, kvCache_.q35GdnState[l].data(),
                    kvCache_.q35ConvState[l].data(), nTok, nVHeads, headV,
                    convChannels, convKernel, true, sErr)) {
            std::fprintf(stderr, "[qwen4] GDN state upload failed: %s\n",
                         sErr.c_str());
            return false;
        }
    }
}

// Set while the card-1 layer range runs in the combined split: card 0's main
// thread serves the worker's low-expert requests through it.
Q4CombinedCard0Service *combinedCard0Service = nullptr;

// Diagnostic only: with TINYCODER_QWEN4_STAGE_SYNC=1 the GPU stream is drained
// at each prefill stage boundary, so the stage timers measure GPU work instead
// of host launch time amplified by queued work from the previous stage.
const bool stageSync =
        gpuProf && std::getenv("TINYCODER_QWEN4_STAGE_SYNC") != nullptr;
auto stageSyncNow = [&]() {
#ifdef USE_CUDA
    if (stageSync) cudaStreamSynchronize(gpu::currentStream());
#endif
};

auto runLayer = [&](uint32_t layer) -> bool {
    const LayerWeights &w = layers_[layer];
    bool blockOnDevice = false;
    bool deviceAccum = false;
    stageSyncNow();
    const auto bgT0 = std::chrono::steady_clock::now();
    // Layer-major front: each dense projection sees every prompt
    // token in one batched call, and only the stateful parts (the
    // PLE conv window, the GDN recurrence, the KV append and the
    // softmax) walk the tokens in order.  Same arithmetic as
    // runFront, phase by phase.
    std::string gerr;
    const bool frontOk = [&]() -> bool {
        if (layer == c.pleLayer) {
            const auto fPleT = std::chrono::steady_clock::now();
            const QuantizedMatrix &pleKeyM =
                    !w.qwen4PleKeyQ8.empty() ? w.qwen4PleKeyQ8 : w.qwen4PleKey;
            const QuantizedMatrix &pleValueM =
                    !w.qwen4PleValueQ8.empty() ? w.qwen4PleValueQ8
                                               : w.qwen4PleValue;
            const uint32_t pleKeyRows = pleKeyM.rows;
            const uint32_t pleValueRows = pleValueM.rows;
            std::vector<float> pleEmbAll(
                    N * static_cast<size_t>(pleWidth), 0.0f);
            ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                pleEmbeddingInto(
                        static_cast<int64_t>(kvCache_.pos + ti), tokens[ti],
                        pleEmbAll.data() +
                                static_cast<size_t>(ti) * pleWidth);
            });
            // Fully device PLE first: bmmDevOut keeps key/value on the device,
            // the residual is the device-front buffer, and only the norm/conv
            // weights and the small history cross the host.
            bool pleDevOk = false;
            if (devFront) {
                std::string pleErr;
                float *keyDev = nullptr;
                float *valueDev = nullptr;
                float *resDev = qwen4GpuModel()->qwen4FrontResDevPtr();
                if (resDev != nullptr &&
                    gpu::qwen4PleKeyValueDev(static_cast<uint32_t>(N),
                                             pleKeyRows, pleValueRows, &keyDev,
                                             &valueDev, pleErr) &&
                    bmmDevOut(pleKeyM, pleEmbAll.data(), nullptr, keyDev, nTok,
                              gerr) &&
                    bmmDevOut(pleValueM, pleEmbAll.data(), nullptr, valueDev,
                              nTok, gerr) &&
                    gpu::qwen4PleBatchDev(
                            static_cast<uint32_t>(N), H, hc, pleKeyRows,
                            pleValueRows, keyDev, valueDev, resDev,
                            w.qwen4PleNormKey.data(),
                            w.qwen4PleNormQuery.data(),
                            w.qwen4PleNormConv.data(),
                            w.qwen4PleConv1d.data.data(),
                            w.qwen4PleConv1d.type, pleKernel, pleDil, pleHist,
                            qwen4PleConvHist_.data(), qwen4PleConvHist_.data(),
                            pleErr)) {
                    pleDevOk = true;
                } else {
                    static bool reportedPleDev = false;
                    if (!reportedPleDev) {
                        reportedPleDev = true;
                        std::fprintf(stderr,
                                     "[qwen4] device PLE unavailable, using "
                                     "host path: %s\n",
                                     pleErr.c_str());
                    }
                }
            }
            if (!pleDevOk) {
                if (devFront &&
                    !qwen4GpuModel()->qwen4FrontResDownload(
                            resAll.data(), gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] device front res download "
                                 "failed: %s\n",
                                 gerr.c_str());
                    return false;
                }
                std::vector<float> pleKeyAll(
                        N * static_cast<size_t>(pleKeyRows), 0.0f);
                std::vector<float> pleValueAll(
                        N * static_cast<size_t>(pleValueRows), 0.0f);
                if (!bmm(pleKeyM, pleEmbAll.data(),
                         pleKeyAll.data(), nTok, gerr) ||
                    !bmm(pleValueM, pleEmbAll.data(),
                         pleValueAll.data(), nTok, gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] batched PLE projection "
                                 "failed: %s\n",
                                 gerr.c_str());
                    return false;
                }
                // Parallelize the PLE per-token tail: the key/query
                // norms, gate and gated-value conv-norm are independent
                // per token; the dilated conv taps only earlier tokens
                // (stride pleDil) and the previous history, so precompute
                // pleNormAll then run the conv + residual update in
                // parallel and finally rebuild qwen4PleConvHist_.
                bool pleDevice = false;
                if (devFront) {
                    std::string pleErr;
                    pleDevice = gpu::qwen4PleBatch(
                            static_cast<uint32_t>(N), H, hc, pleKeyRows,
                            pleValueRows, pleKeyAll.data(), pleValueAll.data(),
                            resAll.data(), w.qwen4PleNormKey.data(),
                            w.qwen4PleNormQuery.data(), w.qwen4PleNormConv.data(),
                            w.qwen4PleConv1d.data.data(), w.qwen4PleConv1d.type,
                            pleKernel, pleDil, pleHist, qwen4PleConvHist_.data(),
                            resAll.data(), qwen4PleConvHist_.data(), pleErr);
                    if (!pleDevice) {
                        static bool reportedPle = false;
                        if (!reportedPle) {
                            reportedPle = true;
                            std::fprintf(stderr,
                                         "[qwen4] device PLE unavailable, using "
                                         "host tail: %s\n",
                                         pleErr.c_str());
                        }
                    }
                }
                if (!pleDevice) {
                    std::vector<float> pleNormAll(
                            static_cast<size_t>(N) * hcDim, 0.0f);
                    std::vector<float> pleGateAll(
                            static_cast<size_t>(N) * hc, 0.0f);
                    const float pleInvSqrt =
                            1.0f / std::sqrt(static_cast<float>(H));
                    ThreadPool::current().parallelFor(
                            0, nTok, [&](uint32_t ti) {
                                thread_local std::vector<float> tKey,
                                        tQuery, tGated;
                                if (tKey.size() != hcDim) {
                                    tKey.resize(hcDim);
                                    tQuery.resize(hcDim);
                                    tGated.resize(hcDim);
                                }
                                const float *keyRaw =
                                        pleKeyAll.data() +
                                        static_cast<size_t>(ti) *
                                                pleKeyRows;
                                const float *valueRaw =
                                        pleValueAll.data() +
                                        static_cast<size_t>(ti) *
                                                pleValueRows;
                                const float *resRow =
                                        resAll.data() +
                                        static_cast<size_t>(ti) * hcDim;
                                float *gateRow =
                                        pleGateAll.data() +
                                        static_cast<size_t>(ti) * hc;
                                float *normOut =
                                        pleNormAll.data() +
                                        static_cast<size_t>(ti) * hcDim;
                                for (uint32_t s = 0; s < hc; ++s) {
                                    qw4StreamNorm(
                                            keyRaw +
                                                    static_cast<size_t>(s) * H,
                                            tKey.data() +
                                                    static_cast<size_t>(s) * H,
                                            w.qwen4PleNormKey.data() +
                                                    static_cast<size_t>(s) * H,
                                            H);
                                    qw4StreamNorm(
                                            resRow +
                                                    static_cast<size_t>(s) * H,
                                            tQuery.data() +
                                                    static_cast<size_t>(s) * H,
                                            w.qwen4PleNormQuery.data() +
                                                    static_cast<size_t>(s) * H,
                                            H);
                                }
                                for (uint32_t s = 0; s < hc; ++s) {
                                    double dot = 0.0;
                                    const float *kS =
                                            tKey.data() +
                                            static_cast<size_t>(s) * H;
                                    const float *qS =
                                            tQuery.data() +
                                            static_cast<size_t>(s) * H;
                                    for (uint32_t i = 0; i < H; ++i) {
                                        dot += static_cast<double>(kS[i]) *
                                               qS[i];
                                    }
                                    const float sv =
                                            static_cast<float>(dot) *
                                            pleInvSqrt;
                                    const float mag = std::sqrt(std::max(
                                            std::abs(sv), 1e-6f));
                                    const float gate = qw4Sigmoid(
                                            (sv < 0.0f ? -1.0f : 1.0f) *
                                            mag);
                                    gateRow[s] = gate;
                                    float *gS =
                                            tGated.data() +
                                            static_cast<size_t>(s) * H;
                                    for (uint32_t i = 0; i < H; ++i) {
                                        gS[i] = valueRaw[i] * gate;
                                    }
                                }
                                for (uint32_t s = 0; s < hc; ++s) {
                                    qw4StreamNorm(
                                            tGated.data() +
                                                    static_cast<size_t>(s) * H,
                                            normOut +
                                                    static_cast<size_t>(s) * H,
                                            w.qwen4PleNormConv.data() +
                                                    static_cast<size_t>(s) * H,
                                            H);
                                }
                            });
                    std::vector<float> pleHistOld = qwen4PleConvHist_;
                    const int64_t pleWindow =
                            static_cast<int64_t>(pleHist) + 1;
                    const bool pleConvF16 =
                            w.qwen4PleConv1d.type == GGML_TYPE_F16;
                    const float *pleConvW =
                            pleConvF16
                                    ? nullptr
                                    : reinterpret_cast<const float *>(
                                              w.qwen4PleConv1d.data.data());
                    const uint16_t *pleConvW16 =
                            pleConvF16 ? reinterpret_cast<const uint16_t *>(
                                                 w.qwen4PleConv1d.data.data())
                                       : nullptr;
                    ThreadPool::current().parallelFor(
                            0, nTok, [&](uint32_t ti) {
                                thread_local std::vector<float> tConv;
                                if (tConv.size() != hcDim)
                                    tConv.resize(hcDim);
                                const float *valueRaw =
                                        pleValueAll.data() +
                                        static_cast<size_t>(ti) *
                                                pleValueRows;
                                const float *gateRow =
                                        pleGateAll.data() +
                                        static_cast<size_t>(ti) * hc;
                                float *resRow =
                                        resAll.data() +
                                        static_cast<size_t>(ti) * hcDim;
                                for (uint32_t ch = 0; ch < hcDim; ++ch) {
                                    float acc = 0.0f;
                                    for (uint32_t k = 0; k < pleKernel;
                                         ++k) {
                                        const uint32_t back =
                                                (pleKernel - 1 - k) *
                                                pleDil;
                                        const int64_t t =
                                                static_cast<int64_t>(ti) -
                                                static_cast<int64_t>(back);
                                        float v;
                                        if (t >= 0) {
                                            v = pleNormAll
                                                    [static_cast<size_t>(
                                                             t) *
                                                             hcDim +
                                                     ch];
                                        } else {
                                            const size_t row =
                                                    static_cast<size_t>(
                                                            t + pleWindow);
                                            v = pleHistOld
                                                    [row * hcDim + ch];
                                        }
                                        const size_t wi =
                                                static_cast<size_t>(ch) *
                                                        pleKernel +
                                                k;
                                        const float wv =
                                                pleConvF16
                                                        ? GGMLDequantize::
                                                                  halfToFloat(
                                                                          pleConvW16
                                                                                  [wi])
                                                        : pleConvW[wi];
                                        acc += wv * v;
                                    }
                                    tConv[ch] = acc;
                                }
                                siluSIMD(tConv.data(), hcDim);
                                for (uint32_t s = 0; s < hc; ++s) {
                                    const float gate = gateRow[s];
                                    for (uint32_t i = 0; i < H; ++i) {
                                        const size_t idx =
                                                static_cast<size_t>(s) * H +
                                                i;
                                        volatile float prod =
                                                valueRaw[i] * gate;
                                        resRow[idx] += prod + tConv[idx];
                                    }
                                }
                            });
                    // Rebuild the rolling history (pleHist+1 rows) from the
                    // last normalized tokens / old history rows.
                    for (uint32_t r = 0; r <= pleHist; ++r) {
                        const int64_t t = static_cast<int64_t>(nTok) -
                                          pleWindow +
                                          static_cast<int64_t>(r);
                        float *dst = qwen4PleConvHist_.data() +
                                     static_cast<size_t>(r) * hcDim;
                        if (t >= 0) {
                            std::memcpy(dst,
                                        pleNormAll.data() +
                                                static_cast<size_t>(t) *
                                                        hcDim,
                                        static_cast<size_t>(hcDim) *
                                                sizeof(float));
                        } else {
                            const size_t row =
                                    static_cast<size_t>(t + pleWindow);
                            std::memcpy(dst,
                                        pleHistOld.data() +
                                                row * hcDim,
                                        static_cast<size_t>(hcDim) *
                                                sizeof(float));
                        }
                    }
                }
                if (devFront &&
                    !qwen4GpuModel()->qwen4FrontResUpload(
                            resAll.data(), gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] device front res upload "
                                 "failed: %s\n",
                                 gerr.c_str());
                    return false;
                }
            }
            if (gpuProf) {
                fPleMs += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - fPleT)
                                  .count();
            }
        }
        dumpMixTag = (layer == 0) ? "batch" : nullptr;
        if (!hcMixBatch(w.qwen4HcAttnNorm, w.qwen4HcAttnDown,
                        w.qwen4HcAttnUp, gerr, false)) {
            dumpMixTag = nullptr;
            std::fprintf(stderr,
                         "[qwen4] batched attention mixer failed: %s\n",
                         gerr.c_str());
            return false;
        }
        dumpMixTag = nullptr;

        if (c.qwen4Recurrent(layer)) {
            // ---- gated delta net ----
            auto &convState = kvCache_.q35ConvState[layer];
            auto &gdnState = kvCache_.q35GdnState[layer];
#include "ModelForwardQwen4BatchBetaAlpha.hpp"
            if (gdnDev) {
                if (!bmmDevOut(w.qwen4AttnQKVGate,
                               mixAll.data(), mixDevPtr, qkvDevPtr,
                               nTok, gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] batched GDN projection "
                                 "failed: %s\n",
                                 gerr.c_str());
                    return false;
                }
                const bool padBeta =
                        peerReady && peerCards == 2u && nTok > 64u;
                const uint32_t betaRows =
                        padBeta ? 4u * nVHeads : 2u * nVHeads;
                float *betaAlphaDev =
                        qwen4GpuModel()->qwen4GdnBetaAlphaDev(
                                nTok, betaRows, gerr);
                const float *devBeta = nullptr;
                const float *devDecayLog = nullptr;
                if (betaAlphaDev == nullptr ||
                    !bmmDevOut(padBeta ? w.qwen4SsmBetaAlphaPad
                                       : w.qwen4SsmBetaAlpha,
                               mixAll.data(), mixDevPtr, betaAlphaDev, nTok,
                               gerr) ||
                    !qwen4GpuModel()->qwen4GdnBetaDecayDev(
                            nTok, nVHeads, betaAlphaDev,
                            w.ssmDtBiasFull.data(),
                            w.ssmABroadcast.data(), gerr, devBeta,
                            devDecayLog, padBeta ? betaRows : 0u)) {
                    std::fprintf(stderr,
                                 "[qwen4] device GDN beta/decay failed: %s\n",
                                 gerr.c_str());
                    return false;
                }
                const auto fGdnT =
                        std::chrono::steady_clock::now();
                float *gatedDev = nullptr;
                if (!gdnShortBatch && !gQ4PromptGraphCapturing &&
                    !gpu::qwen4GdnStateUpload(
                            layer, gdnState.data(), convState.data(), nTok,
                            nVHeads, headV, convChannels, convKernel, true,
                            gerr)) {
                    std::fprintf(stderr, "[qwen4] GDN state upload failed: "
                                         "%s\n",
                                 gerr.c_str());
                    return false;
                }
                float *devGdnState = nullptr;
                const float *devGdnConvIn = nullptr;
                float *devGdnConvOut = nullptr;
                float *gdnPin = nullptr;
                if (!gpu::qwen4GdnStatePointers(layer, devGdnState,
                                                devGdnConvIn, devGdnConvOut,
                                                gerr) ||
                    !gpu::qwen4GdnStatePin(layer, gdnPin, gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] device GDN state lookup failed: "
                                 "%s\n",
                                 gerr.c_str());
                    return false;
                }
                if (!qwen4GpuModel()->qwen4GdnFrontDev(
                            nTok, nVHeads, nKHeads, headV,
                            convChannels, convKernel, qkvDevPtr,
                            static_cast<uint32_t>(qkvDim + valueDim),
                            reinterpret_cast<const float *>(
                                    w.ssmConv1d.data.data()),
                            nullptr, nullptr, nullptr, nullptr, nullptr,
                            w.ssmNorm.data(), eps, devGdnState, devGdnConvIn,
                            devGdnConvOut, gdnPin, gatedDev, gerr,
                            devBeta, devDecayLog)) {
                    std::fprintf(stderr,
                                 "[qwen4] device GDN front failed: "
                                 "%s\n",
                                 gerr.c_str());
                    return false;
                }
                gpu::qwen4GdnStateCommit(layer);
                if (gpuProf) {
                    stageSyncNow();
                    fGdnRecMs +=
                            std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() -
                                    fGdnT)
                                    .count();
                }
                if (!bmmDevOut(
                            w.ssmOut, nullptr, gatedDev,
                            qwen4GpuModel()
                                    ->qwen4FrontBlockDevPtr(),
                            nTok, gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] batched ssm_out failed: "
                                 "%s\n",
                                 gerr.c_str());
                    return false;
                }
                blockOnDevice = true;
            } else {
                if (!bmmDev(w.qwen4AttnQKVGate, mixAll.data(),
                            mixDevPtr, qkvzAll.data(), nTok, gerr) ||
                    !qwen4PrefillBetaAlpha()) {
                    std::fprintf(stderr,
                                 "[qwen4] batched GDN projection failed: "
                                 "%s\n",
                                 gerr.c_str());
                    return false;
                }

                // The conv window for token ti is [qkv(ti-3) .. qkv(ti)],
                // with the first rows taken from the stored state, so
                // every token's window is a slice of one padded array
                // and the tokens are independent.  The state after the
                // prompt is the last convKernel-1 rows of that array:
                // the same thing the shift-per-token loop leaves.
                const uint32_t convHist = convKernel - 1;
                std::memcpy(convPad.data(), convState.data(),
                            static_cast<size_t>(convHist) * convChannels *
                                    sizeof(float));
                // The fused rows are qkvDim + valueDim wide (z, the
                // sigmoid gate, follows q|k|v in each row), so the
                // conv input is gathered with that stride.
                for (uint32_t ti = 0; ti < nTok; ++ti) {
                    std::memcpy(
                            convPad.data() +
                                    (static_cast<size_t>(convHist) +
                                     ti) *
                                            convChannels,
                            qkvzAll.data() +
                                    static_cast<size_t>(ti) *
                                            (qkvDim + valueDim),
                            qkvDim * sizeof(float));
                }
                const float *gdnConvW = reinterpret_cast<const float *>(
                        w.ssmConv1d.data.data());
                ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                    const float *rows =
                            convPad.data() +
                            static_cast<size_t>(ti) * convChannels;
                    float *dst = convOutAll.data() +
                                 static_cast<size_t>(ti) * convChannels;
                    for (uint32_t ch = 0; ch < convChannels; ++ch) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < convKernel; ++k) {
                            acc += gdnConvW[static_cast<size_t>(ch) *
                                                    convKernel +
                                            k] *
                                   rows[static_cast<size_t>(k) *
                                                convChannels +
                                        ch];
                        }
                        dst[ch] = acc;
                    }
                    siluSIMD(dst, convChannels);
                });
                std::memcpy(convState.data(),
                            convPad.data() +
                                    static_cast<size_t>(nTok) *
                                            convChannels,
                            static_cast<size_t>(convHist) *
                                    convChannels * sizeof(float));

                // Per-token scalars first, then the head-parallel part.
                const float *dtBias = w.ssmDtBiasFull.data();
                const float *ssmA = w.ssmABroadcast.data();
                for (uint32_t ti = 0; ti < nTok; ++ti) {
                    const float *ba = qwen4BetaAlphaRow(ti);
                    float *betaRow = betaAll.data() +
                                     static_cast<size_t>(ti) * nVHeads;
                    float *gateRow = gateVAll.data() +
                                     static_cast<size_t>(ti) * nVHeads;
                    for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                        betaRow[hv] = qw4Sigmoid(ba[hv]);
                        const float a =
                                qw4Softplus(ba[nVHeads + hv] + dtBias[hv]);
                        gateRow[hv] = a * ssmA[hv];
                    }
                }

                // L2-norm per k-head and pair value heads (grouped
                // order, see runFront): tokens are independent here.
                const auto fGdnT = std::chrono::steady_clock::now();
                ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                    const float *convRow =
                            convOutAll.data() +
                            static_cast<size_t>(ti) * convChannels;
                    const float *convQ = convRow;
                    const float *convK = convRow + keyDim;
                    const float *convV = convRow + 2 * keyDim;
                    const size_t row = static_cast<size_t>(ti) * nVHeads;
                    for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                        const uint32_t hk = hv % nKHeads;
                        const float *qSrc =
                                convQ + static_cast<size_t>(hk) * headK;
                        const float *kSrc =
                                convK + static_cast<size_t>(hk) * headK;
                        double sq = 0.0, sk = 0.0;
                        for (uint32_t d = 0; d < headK; ++d) {
                            sq += static_cast<double>(qSrc[d]) * qSrc[d];
                            sk += static_cast<double>(kSrc[d]) * kSrc[d];
                        }
                        const float iq = static_cast<float>(
                                1.0 / std::sqrt(std::max(
                                              sq, static_cast<double>(eps))));
                        const float ik = static_cast<float>(
                                1.0 / std::sqrt(std::max(
                                              sk, static_cast<double>(eps))));
                        float *qDst = qNAll.data() + (row + hv) * headK;
                        float *kDst = kNAll.data() + (row + hv) * headK;
                        for (uint32_t d = 0; d < headK; ++d) {
                            qDst[d] = qSrc[d] * iq;
                            kDst[d] = kSrc[d] * ik;
                        }
                        std::memcpy(vNAll.data() + (row + hv) * headV,
                                    convV + static_cast<size_t>(hv) *
                                                    headV,
                                    headV * sizeof(float));
                    }
                });
                if (layer == 0) {
                    dumpF32("conv_output_silu-0", convOutAll.data(),
                            convChannels);
                    dumpF32("beta_sigmoid-0", betaAll.data(), nVHeads);
                    dumpF32("q_conv_predelta-0", qNAll.data(),
                            nVHeads * headK);
                    dumpF32("k_conv_predelta-0", kNAll.data(),
                            nVHeads * headK);
                    dumpF32("v_conv_predelta-0", vNAll.data(),
                            nVHeads * headV);
                }

                // gated delta net recurrence (state stored transposed:
                // M[j*headV + i] = S[i][j]).  The whole prompt runs on
                // the device: one warp per state row, parallel over
                // value heads/rows, sequential over tokens, followed by
                // the gated RMSNorm + sigmoid(z) gate.  The arithmetic
                // and state layout match gdnHeadStep (float rounding
                // only).  TINYCODER_QWEN4_GDN_GPU=0 restores the CPU
                // recurrence for an A/B comparison.
                const float gdnScale =
                        1.0f / std::sqrt(static_cast<float>(headV));
                const char *gdnEnv =
                        std::getenv("TINYCODER_QWEN4_GDN_GPU");
                const bool tryGdnGpu =
                        (gdnEnv == nullptr || gdnEnv[0] != '0') &&
                        headK == headV && headV <= 128u &&
                        (headV & 3u) == 0u;
                bool gdnGpuOk = false;
                if (tryGdnGpu) {
                    if (!qwen4GpuModel()->qwen4GdnRecurrenceDev(
                                nTok, nVHeads, headV, qNAll.data(),
                                kNAll.data(), vNAll.data(),
                                qkvzAll.data(),
                                static_cast<uint32_t>(qkvDim + valueDim),
                                static_cast<uint32_t>(qkvDim),
                                betaAll.data(), gateVAll.data(),
                                gdnState.data(), w.ssmNorm.data(),
                                gdnGatedAll.data(), gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] batched GPU GDN recurrence "
                                     "failed: %s\n",
                                     gerr.c_str());
                        return false;
                    }
                    gdnGpuOk = true;
                }
                if (!gdnGpuOk) {
                    ThreadPool::current().parallelForChunks(
                            nVHeads, [&](uint32_t hv) {
                                // One value head per task, each walking
                                // the whole prompt: a head's state
                                // depends only on that head's earlier
                                // tokens.
                                for (uint32_t ti = 0; ti < nTok; ++ti) {
                                    const size_t row =
                                            static_cast<size_t>(ti) *
                                            nVHeads;
                                    gdnHeadStep(
                                            gdnState.data() +
                                                    static_cast<size_t>(
                                                            hv) *
                                                            headV * headV,
                                            qNAll.data() +
                                                    (row + hv) * headK,
                                            kNAll.data() +
                                                    (row + hv) * headK,
                                            vNAll.data() +
                                                    (row + hv) * headV,
                                            qkvzAll.data() +
                                                    static_cast<size_t>(
                                                            ti) *
                                                            (qkvDim +
                                                             valueDim) +
                                                    qkvDim +
                                                    static_cast<size_t>(
                                                            hv) *
                                                            headV,
                                            betaAll.data()[row + hv],
                                            std::exp(gateVAll
                                                             .data()
                                                                     [row +
                                                                      hv]),
                                            gdnScale,
                                            w.ssmNorm.data(),
                                            gdnOut.data() +
                                                    static_cast<size_t>(
                                                            hv) *
                                                            headV,
                                            gdnNorm.data() +
                                                    static_cast<size_t>(
                                                            hv) *
                                                            headV,
                                            gdnGatedAll.data() +
                                                    static_cast<size_t>(
                                                            ti) *
                                                            dInner +
                                                    static_cast<size_t>(
                                                            hv) *
                                                            headV);
                                }
                            });
                }
                if (gpuProf) {
                    fGdnRecMs +=
                            std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() -
                                    fGdnT)
                                    .count();
                }
                if (layer == 0) {
                    dumpF32("final_output-0", gdnGatedAll.data(),
                            dInner);
                }
                if (!bmm(w.ssmOut, gdnGatedAll.data(),
                         blockOutAll.data(), nTok, gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] batched ssm_out failed: %s\n",
                                 gerr.c_str());
                    return false;
                }
                if (layer == 0) {
                    dumpF32("linear_attn_out-0", blockOutAll.data(), H);
                }
#ifdef USE_CUDA
                gpu::qwen4GdnInvalidateHostLayer(layer);
#endif
            }
        } else {
#include "ModelForwardQwen4BatchAttn.hpp"

            if (devFront) {
                if (!qwen4GpuModel()->qwen4FrontCombine(
                            nTok, hc, H,
                            blockOnDevice ? nullptr : blockOutAll.data(),
                            gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] device front combine failed: "
                                 "%s\n",
                                 gerr.c_str());
                    return false;
                }
            } else {
                ThreadPool::current().parallelFor(
                        0, nTok, [&](uint32_t ti) {
                            hcCombineInto(resAll.data() + ti * hcDim,
                                          blockOutAll.data() + ti * H,
                                          injectAll.data() + ti * hc);
                        });
            }
            if (!hcMixBatch(w.qwen4HcFfnNorm, w.qwen4HcFfnDown,
                            w.qwen4HcFfnUp, gerr, false)) {
                std::fprintf(stderr,
                             "[qwen4] batched FFN mixer failed: %s\n",
                             gerr.c_str());
                return false;
            }
            return true;
        }
        ();
        if (!frontOk) gpuFailed = true;
        if (gpuProf) {
            stageSyncNow();
            bgMsFront += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - bgT0)
                                 .count();
        }
        if (gpuFailed) return true;

        const uint32_t E = c.expertCount;
        const uint32_t K = c.expertUsedCount;
        const uint32_t FF = c.expertFeedForwardLength;

        // Maximum batch size for the two-card expert split (0 disables it).
        static const uint32_t batchSplitMax = [] {
            const char *e =
                    std::getenv("TINYCODER_QWEN4_BATCH_SPLIT_MAX");
            if (e == nullptr || e[0] == '\0') return 1048576u;
            const int v = std::atoi(e);
            return v < 0 ? 0u : static_cast<uint32_t>(v);
        }();

#include "ModelForwardQwen4BatchRoute.hpp"

        const uint32_t gbs = ggmlBlockSize(w.ffnGateExps.type);
        const uint64_t gbpr =
                (static_cast<uint64_t>(w.ffnGateExps.cols) + gbs - 1) / gbs;
        const uint32_t gateRowBytes =
                static_cast<uint32_t>(gbpr * ggmlTypeSize(w.ffnGateExps.type));
        const uint32_t dbs = ggmlBlockSize(w.ffnDownExpsMoe.type);
        const uint64_t dbpr =
                (static_cast<uint64_t>(w.ffnDownExpsMoe.cols) + dbs - 1) / dbs;
        const uint32_t downRowBytes =
                static_cast<uint32_t>(dbpr * ggmlTypeSize(w.ffnDownExpsMoe.type));
        const uint32_t ubs = ggmlBlockSize(w.ffnUpExps.type);
        const uint64_t ubpr =
                (static_cast<uint64_t>(w.ffnUpExps.cols) + ubs - 1) / ubs;
        const uint32_t upRowBytes =
                static_cast<uint32_t>(ubpr * ggmlTypeSize(w.ffnUpExps.type));
        // Fused device expert path needs gate/up to be the same quant
        // layout (concatenated as one [gate|up] weight slice) and the
        // expert shapes to be the layer's [FF x H] / [H x FF] pair.
        const bool devExperts =
                w.ffnGateExps.type == w.ffnUpExps.type &&
                w.ffnGateExps.cols == w.ffnUpExps.cols &&
                w.ffnGateExps.cols == H && w.ffnDownExpsMoe.cols == FF &&
                gateRowBytes == upRowBytes;
        // Expert parallel (TINYCODER_GPUS=2): the batched expert loop is
        // split at E/2 as well, so prefill and speculative verification
        // batches run on both cards.  Card 0 owns experts [0, E/2), card 1
        // owns [E/2, E); the two device accumulators are summed on the
        // host, so the shared expert and the combine below take the
        // host-accumulator path.  The single-card path is unchanged.
        // Layer split: the layer's whole expert set runs on the layer's own
        // card through the grouped branch, so the high half is empty.
        const bool combinedSplit = batchSplitPolicy.layerSplit &&
                                   batchSplitPolicy.expertSplit &&
                                   kQwen4CombinedSplitEnabled;
        const uint32_t epHalf =
                combinedSplit ? (E / 2u) : (layerSplit ? E : (E / 2u));
        // The batched expert path reads expert weights from the same
        // resident device cache as the token path, so splitting a batch
        // across both cards now uses both caches and both sets of GEMMs
        // for every batch size.  TINYCODER_QWEN4_BATCH_SPLIT_MAX=0
        // disables the split.
        const bool splitExperts =
                qwen4PeerEnabled() && N <= batchSplitMax &&
                (E % 2u) == 0u && epHalf > 0u &&
                w.ffnGateExps.rows == E * FF &&
                w.ffnUpExps.rows == E * FF &&
                w.ffnDownExpsMoe.rows == E * H;
        if (batchSplitPolicy.expertSplit && !splitExperts) {
            static bool expertSplitSkipLogged = false;
            if (!expertSplitSkipLogged) {
                expertSplitSkipLogged = true;
                std::fprintf(stderr,
                             "[qwen4] ep: batch expert split skipped "
                             "(N=%zu max=%u E=%u epHalf=%u rows=%u/%u/%u); "
                             "single-card fallback\n",
                             N, batchSplitMax, E, epHalf,
                             w.ffnGateExps.rows, w.ffnUpExps.rows,
                             w.ffnDownExpsMoe.rows);
            }
        }
        // Keep the MoE accumulator on device through the shared expert
        // and the FFN hc_combine: no acc D2H, no shexp down D2H, no
        // combine block H2D.  A split accumulator is summed on the host,
        // so the device path is not available there.
        deviceAccum = devFront && qw4Dump.empty() && devExperts && !splitExperts;

        const auto bgT2 = std::chrono::steady_clock::now();
        const bool combinedRequested =
                batchSplitPolicy.layerSplit && batchSplitPolicy.expertSplit;
        const bool onPeerCard = Qwen4Peer::currentCard() != 0u;
        const auto selectPeerModel = [&]() -> gpu::GPUModel * {
            if (combinedRequested && onPeerCard) {
                return Qwen4Peer::instance().mainModel();
            }
            return Qwen4Peer::instance().model();
        };
        const bool swapped = combinedSplit && onPeerCard;
        if (devExperts) {
            if (!qwen4GpuModel()->qwen4MoeAccReset(
                        static_cast<uint32_t>(N), H, gerr)) {
                std::fprintf(stderr,
                             "[qwen4] batched expert acc reset failed: "
                             "%s\n",
                             gerr.c_str());
                gpuFailed = true;
            }
            std::vector<uint32_t> expertTok(N, 0);
            std::vector<float> expertWgt(N, 0.0f);
            const float *devMix =
                    devFront ? qwen4GpuModel()->qwen4HcMixDevPtr()
                             : nullptr;
            if (splitExperts) {
                if (combinedSplit) {
#include "ModelForwardQwen4BatchCombined.hpp"
                } else if (deviceBatchRoute) {
                    // Device-only layer split: the route block has already
                    // grouped the router's device ids/weights and skipped the
                    // host CSR.  Fail closed if the grouped/exact consumer
                    // cannot take this shape; do not silently rebuild the
                    // host route.
                    std::string loErr;
                    const uint32_t nUpper = static_cast<uint32_t>(N) * K;
                    bool loOk = true;
                    const int gl = qwen4GpuModel()->qwen4MoeGrouped(
                            w.ffnGateExps.type, w.ffnGateExps.data.data(), gateRowBytes,
                            w.ffnUpExps.type, w.ffnUpExps.data.data(), upRowBytes,
                            w.ffnDownExpsMoe.type, w.ffnDownExpsMoe.data.data(), downRowBytes,
                            epHalf, FF, H, nullptr, nullptr, nullptr, nullptr,
                            nUpper, static_cast<uint32_t>(N),
                            static_cast<uint32_t>(N), K, devMix, loErr,
                            routeGroup.largeTok, routeGroup.largeDst,
                            routeGroup.largeBounds, routeWgtDev);
                    if (gl != 0) {
                        loOk = false;
                        if (gl > 0) loErr = "device grouped path unsupported";
                    }
                    if (loOk) {
                        const int ge = qwen4GpuModel()->qwen4MoeGroupedExact(
                                w.ffnGateExps.type, w.ffnGateExps.data.data(), gateRowBytes,
                                w.ffnUpExps.type, w.ffnUpExps.data.data(), upRowBytes,
                                w.ffnDownExpsMoe.type, w.ffnDownExpsMoe.data.data(), downRowBytes,
                                epHalf, FF, H, nullptr, nullptr, nullptr,
                                nullptr, nUpper, 7u,
                                static_cast<uint32_t>(N), K, devMix, loErr,
                                routeGroup.tailTok, routeGroup.tailDst,
                                routeGroup.tailBounds, routeGroup.tailOff,
                                routeGroup.tailList, routeWgtDev);
                        if (ge != 0) {
                            loOk = false;
                            if (ge > 0) loErr = "device exact path unsupported";
                        }
                    }
                    if (!loOk) {
                        std::fprintf(stderr,
                                     "[qwen4] device batch expert path failed: "
                                     "%s\n",
                                     loErr.c_str());
                        gpuFailed = true;
                    } else {
                        // Keep the routed accumulator on device: the shared
                        // expert and the hc combine consume it directly.
                        deviceAccum = true;
                    }
                    if (gpuProf) bgGemmCalls += 6;
                } else {
                    // Card 1's half of the batched expert loop: experts
                    // [epHalf, E), ids rebased by -epHalf and the three weight
                    // pointers moved to the same row base the token-major split
                    // uses.  With the device front on, the peer receives the
                    // activation from card 0's hc_mix buffer with a peer copy
                    // (cudaMemcpyPeerAsync, so NVLink carries it) and gathers
                    // its rows on device; with the host front both cards read
                    // mixAll.
                    bool hasHi = false;
                    for (uint32_t e = swapped ? 0u : epHalf;
                         e < (swapped ? epHalf : E); ++e) {
                        if (start[e] != start[e + 1]) {
                            hasHi = true;
                            break;
                        }
                    }
                    std::vector<float> accLo(static_cast<size_t>(N) * H, 0.0f);
                    std::vector<float> accHi(static_cast<size_t>(N) * H, 0.0f);
                    std::string hiErr, loErr;
                    bool hiOk = true, loOk = true;
                    gpu::GPUModel *peer = selectPeerModel();
                    // The worker runs concurrently with card 0's loop, so it
                    // gets its own activation/token buffers.
                    std::vector<float> hiX(static_cast<size_t>(N) * H);
                    std::vector<uint32_t> hiTok(N, 0);
                    std::vector<float> hiWgt(N, 0.0f);
                    // Per-card CSR arrays for the grouped expert path.  The
                    // grouped kernel reads the resident full matrices and one
                    // launch covers every routed expert of the card.
                    // TINYCODER_QWEN4_GROUP: bit 0 = card 0 grouped, bit 1 =
                    // card 1 grouped (default both; 0 restores the per-expert
                    // loop, the control arm for bisects).
                    static const int q4GroupMode = [] {
                        const char *e =
                                std::getenv("TINYCODER_QWEN4_GROUP");
                        if (e == nullptr || e[0] == '\0') return 3;
                        return std::atoi(e);
                    }();
                    const bool canGroup = devMix != nullptr;
                    std::vector<int32_t> grpTokLo, grpDstLo, grpBoundsLo;
                    std::vector<int32_t> grpTokHi, grpDstHi, grpBoundsHi;
                    std::vector<int32_t> tailTokLo, tailDstLo, tailBoundsLo;
                    std::vector<int32_t> tailTokHi, tailDstHi, tailBoundsHi;
                    uint32_t grpTotalLo = 0, grpMaxLo = 0;
                    uint32_t grpTotalHi = 0, grpMaxHi = 0;
                    uint32_t tailTotalLo = 0, tailMaxLo = 0;
                    uint32_t tailTotalHi = 0, tailMaxHi = 0;
                    constexpr uint32_t kGroupMinRows = 8u;
                    auto buildCard = [&](uint32_t first, uint32_t nExp,
                                         std::vector<int32_t> &tok,
                                         std::vector<int32_t> &dst,
                                         std::vector<int32_t> &bounds,
                                         uint32_t &mTotal, uint32_t &maxRows,
                                         std::vector<int32_t> &tailTok,
                                         std::vector<int32_t> &tailDst,
                                         std::vector<int32_t> &tailBounds,
                                         uint32_t &tailTotal,
                                         uint32_t &tailMax) {
                        bounds.assign(nExp + 1u, 0);
                        tailBounds.assign(nExp + 1u, 0);
                        maxRows = 0;
                        tailMax = 0;
                        for (uint32_t e = 0; e < nExp; ++e) {
                            const uint32_t c = start[first + e + 1] -
                                               start[first + e];
                            // Groups at or above 8 tokens use the grouped int8
                            // kernel; smaller groups use the exact grouped Q8_K
                            // kernel so both stay on the same math as their
                            // per-expert references.
                            const uint32_t use = c >= kGroupMinRows ? c : 0u;
                            const uint32_t useTail =
                                    (c > 0u && c < kGroupMinRows) ? c : 0u;
                            bounds[e + 1] = bounds[e] +
                                            static_cast<int32_t>(use);
                            tailBounds[e + 1] =
                                    tailBounds[e] +
                                    static_cast<int32_t>(useTail);
                            if (use > maxRows) maxRows = use;
                            if (useTail > tailMax) tailMax = useTail;
                        }
                        mTotal = static_cast<uint32_t>(bounds[nExp]);
                        tailTotal = static_cast<uint32_t>(tailBounds[nExp]);
                        tok.resize(mTotal);
                        dst.resize(mTotal);
                        tailTok.resize(tailTotal);
                        tailDst.resize(tailTotal);
                        uint32_t out = 0, outTail = 0;
                        for (uint32_t e = 0; e < nExp; ++e) {
                            const uint32_t b = start[first + e];
                            const uint32_t en = start[first + e + 1];
                            if (en - b >= kGroupMinRows) {
                                for (uint32_t i = b; i < en; ++i) {
                                    const uint32_t ti = items[i].first;
                                    const uint32_t r = items[i].second;
                                    tok[out] = static_cast<int32_t>(ti);
                                    dst[out] =
                                            static_cast<int32_t>(ti * K + r);
                                    ++out;
                                }
                            } else if (en > b) {
                                for (uint32_t i = b; i < en; ++i) {
                                    const uint32_t ti = items[i].first;
                                    const uint32_t r = items[i].second;
                                    tailTok[outTail] = static_cast<int32_t>(ti);
                                    tailDst[outTail] =
                                            static_cast<int32_t>(ti * K + r);
                                    ++outTail;
                                }
                            }
                        }
                    };
                    if (canGroup) {
                        buildCard(0, epHalf, grpTokLo, grpDstLo, grpBoundsLo,
                                  grpTotalLo, grpMaxLo, tailTokLo, tailDstLo,
                                  tailBoundsLo, tailTotalLo, tailMaxLo);
                        buildCard(epHalf, E - epHalf, grpTokHi, grpDstHi,
                                  grpBoundsHi, grpTotalHi, grpMaxHi, tailTokHi,
                                  tailDstHi, tailBoundsHi, tailTotalHi,
                                  tailMaxHi);
                    }
                    if (swapped) {
                        grpTokLo.swap(grpTokHi);
                        grpDstLo.swap(grpDstHi);
                        grpBoundsLo.swap(grpBoundsHi);
                        tailTokLo.swap(tailTokHi);
                        tailDstLo.swap(tailDstHi);
                        tailBoundsLo.swap(tailBoundsHi);
                        std::swap(grpTotalLo, grpTotalHi);
                        std::swap(grpMaxLo, grpMaxHi);
                        std::swap(tailTotalLo, tailTotalHi);
                        std::swap(tailMaxLo, tailMaxHi);
                    }
                    const uint8_t *gateBase = w.ffnGateExps.data.data();
                    const uint8_t *upBase = w.ffnUpExps.data.data();
                    const uint8_t *downBase = w.ffnDownExpsMoe.data.data();
                    const uint64_t gateOff =
                            static_cast<uint64_t>(epHalf) * FF * gateRowBytes;
                    const uint64_t upOff =
                            static_cast<uint64_t>(epHalf) * FF * upRowBytes;
                    const uint64_t downOff =
                            static_cast<uint64_t>(epHalf) * H * downRowBytes;
                    const uint8_t *curGate = swapped ? gateBase + gateOff : gateBase;
                    const uint8_t *peerGate = swapped ? gateBase : gateBase + gateOff;
                    const uint8_t *curUp = swapped ? upBase + upOff : upBase;
                    const uint8_t *peerUp = swapped ? upBase : upBase + upOff;
                    const uint8_t *curDown = swapped ? downBase + downOff : downBase;
                    const uint8_t *peerDown = swapped ? downBase : downBase + downOff;
                    const uint32_t curN = swapped ? (E - epHalf) : epHalf;
                    const uint32_t peerN = swapped ? epHalf : (E - epHalf);
                    const uint32_t curFirst = swapped ? epHalf : 0u;
                    const uint32_t peerFirst = swapped ? 0u : epHalf;
                    const uint32_t curGroupBit = swapped ? 2u : 1u;
                    const uint32_t peerGroupBit = swapped ? 1u : 2u;

                    // Order the peer's copy after card 0's hc_mix kernel.
                    const float *mixDevSrc = devMix;
                    const uint64_t mixBytes =
                            static_cast<uint64_t>(N) * H * sizeof(float);
                    cudaEvent_t mixEv = nullptr;
                    if (mixDevSrc != nullptr) {
                        static thread_local cudaEvent_t ev = nullptr;
                        if (ev == nullptr) {
                            if (cudaEventCreateWithFlags(
                                        &ev, cudaEventDisableTiming) !=
                                cudaSuccess) {
                                ev = nullptr;
                                hiOk = false;
                                hiErr = "batch split: mix event create failed";
                            }
                        }
                        if (ev != nullptr) {
                            mixEv = ev;
                            if (cudaEventRecord(mixEv, gpu::currentStream()) !=
                                cudaSuccess) {
                                hiOk = false;
                                hiErr = "batch split: mix event record failed";
                            }
                        }
                    }
                    static const bool epTiming =
                            std::getenv("TINYCODER_QWEN4_EP_TIMING") != nullptr;
                    const auto tbPost = std::chrono::steady_clock::now();
                    bool hiPosted = false;
                    if (hasHi && hiOk) {
                        hiPosted = true;
                        auto peerJob = [&] {
                            if (!peer->qwen4MoeAccReset(
                                        static_cast<uint32_t>(N), H, hiErr)) {
                                hiOk = false;
                                return;
                            }
                            float *mixDevDst = nullptr;
                            if (mixDevSrc != nullptr) {
                                static thread_local float *mixBuf = nullptr;
                                static thread_local uint64_t mixBufBytes = 0;
                                if (mixBufBytes < mixBytes) {
                                    if (mixBuf) cudaFree(mixBuf);
                                    mixBuf = nullptr;
                                    mixBufBytes = 0;
                                    if (cudaMalloc(&mixBuf, mixBytes) !=
                                        cudaSuccess) {
                                        hiOk = false;
                                        return;
                                    }
                                    mixBufBytes = mixBytes;
                                }
                                if (cudaStreamWaitEvent(gpu::currentStream(), mixEv, 0) !=
                                            cudaSuccess ||
                                    cudaMemcpyPeerAsync(mixBuf, 1, mixDevSrc, 0,
                                                        mixBytes, gpu::currentStream()) !=
                                            cudaSuccess) {
                                    hiOk = false;
                                    return;
                                }
                                mixDevDst = mixBuf;
                            }
                            bool hiGroupLarge = false;
                            if (canGroup && (q4GroupMode & peerGroupBit) &&
                                grpTotalHi > 0) {
                                const int gs = peer->qwen4MoeGrouped(
                                        w.ffnGateExps.type,
                                        peerGate, gateRowBytes,
                                        w.ffnUpExps.type, peerUp,
                                        upRowBytes, w.ffnDownExpsMoe.type,
                                        peerDown, downRowBytes,
                                        peerN, FF, H,
                                        grpTokHi.data(), grpDstHi.data(),
                                        grpBoundsHi.data(), tokWeight.data(),
                                        grpTotalHi, grpMaxHi,
                                        static_cast<uint32_t>(N), K,
                                        mixDevDst, hiErr);
                                if (gs == 0) {
                                    hiGroupLarge = true;
                                } else if (gs < 0) {
                                    hiOk = false;
                                    return;
                                }
                            }
                            bool hiTailGrouped = false;
                            if (canGroup && (q4GroupMode & peerGroupBit)) {
                                if (tailTotalHi > 0) {
                                    const int gs = peer->qwen4MoeGroupedExact(
                                            w.ffnGateExps.type,
                                            peerGate, gateRowBytes,
                                            w.ffnUpExps.type, peerUp,
                                            upRowBytes, w.ffnDownExpsMoe.type,
                                            peerDown, downRowBytes,
                                            peerN, FF, H,
                                            tailTokHi.data(), tailDstHi.data(),
                                            tailBoundsHi.data(), tokWeight.data(),
                                            tailTotalHi, tailMaxHi,
                                            static_cast<uint32_t>(N), K,
                                            mixDevDst, hiErr);
                                    if (gs == 0) {
                                        hiTailGrouped = true;
                                    } else if (gs < 0) {
                                        hiOk = false;
                                        return;
                                    }
                                } else {
                                    hiTailGrouped = true;
                                }
                            }
                            for (uint32_t e = peerFirst;
                                 e < peerFirst + peerN; ++e) {
                                const uint32_t b = start[e], en = start[e + 1];
                                const uint32_t m = en - b;
                                if (m == 0) continue;
                                if (hiGroupLarge && m >= kGroupMinRows) {
                                    continue;
                                }
                                if (hiTailGrouped && m < kGroupMinRows) {
                                    continue;
                                }
                                for (uint32_t i = 0; i < m; ++i) {
                                    const uint32_t ti = items[b + i].first;
                                    const uint32_t r = items[b + i].second;
                                    hiTok[i] = ti;
                                    hiWgt[i] = tokWeight[ti * K + r];
                                    if (mixDevDst == nullptr) {
                                        std::memcpy(
                                                hiX.data() +
                                                        static_cast<size_t>(i) * H,
                                                mixAll.data() +
                                                        static_cast<size_t>(ti) * H,
                                                H * sizeof(float));
                                    }
                                }
                                if (!peer->qwen4MoeExpert(
                                            w.ffnGateExps.type,
                                            peerGate, peerUp,
                                            gateRowBytes, w.ffnGateExps.cols,
                                            e - peerFirst, FF,
                                            w.ffnDownExpsMoe.type,
                                            downBase + downOff, downRowBytes,
                                            w.ffnDownExpsMoe.cols, H, m,
                                            mixDevDst != nullptr ? nullptr
                                                                 : hiX.data(),
                                            mixDevDst, hiTok.data(),
                                            hiWgt.data(), peerN * FF,
                                            peerN * FF,
                                            peerN * H, true, hiErr)) {
                                    hiOk = false;
                                    break;
                                }
                            }
                            if (hiOk &&
                                !peer->qwen4MoeAccDownload(
                                        accHi.data(), static_cast<uint32_t>(N),
                                        H, hiErr)) {
                                hiOk = false;
                            }
                        };
                        if (combinedRequested && onPeerCard) {
                            int savedDev = 0;
                            const cudaStream_t savedStream =
                                    gpu::currentStream();
                            if (cudaGetDevice(&savedDev) != cudaSuccess ||
                                cudaSetDevice(0) != cudaSuccess ||
                                Qwen4Peer::instance().mainStream() == nullptr) {
                                hiOk = false;
                                hiErr = "combined split: card 0 unavailable";
                            } else {
                                gpu::setCurrentStream(
                                        Qwen4Peer::instance().mainStream());
                                peerJob();
                                gpu::setCurrentStream(savedStream);
                                cudaSetDevice(savedDev);
                            }
                        } else {
                            Qwen4Peer::instance().post(peerJob);
                        }
                    }
                    // Card 0's half runs while the peer works.
                    const auto tbLo0 = std::chrono::steady_clock::now();
                    bool loGroupLarge = false;
                    if (canGroup && (q4GroupMode & 1) && grpTotalLo > 0) {
                        const int gs = qwen4GpuModel()->qwen4MoeGrouped(
                                w.ffnGateExps.type, curGate, gateRowBytes,
                                w.ffnUpExps.type, curUp, upRowBytes,
                                w.ffnDownExpsMoe.type, curDown, downRowBytes,
                                curN, FF, H, grpTokLo.data(),
                                grpDstLo.data(), grpBoundsLo.data(),
                                tokWeight.data(),
                                deviceBatchRoute ? static_cast<uint32_t>(N) * K
                                                 : grpTotalLo,
                                deviceBatchRoute ? static_cast<uint32_t>(N)
                                                 : grpMaxLo,
                                static_cast<uint32_t>(N), K, devMix, loErr,
                                deviceBatchRoute ? routeGroup.largeTok : nullptr,
                                deviceBatchRoute ? routeGroup.largeDst : nullptr,
                                deviceBatchRoute ? routeGroup.largeBounds : nullptr,
                                deviceBatchRoute ? routeWgtDev : nullptr);
                        if (gs == 0) {
                            loGroupLarge = true;
                        } else if (gs < 0) {
                            loOk = false;
                        }
                    }
                    bool loTailGrouped = false;
                    if (loOk && canGroup && (q4GroupMode & curGroupBit)) {
                        if (tailTotalLo > 0) {
                            const int gs =
                                    qwen4GpuModel()->qwen4MoeGroupedExact(
                                            w.ffnGateExps.type, curGate,
                                            gateRowBytes, w.ffnUpExps.type, curUp,
                                            upRowBytes, w.ffnDownExpsMoe.type,
                                            curDown, downRowBytes, curN, FF, H,
                                            tailTokLo.data(), tailDstLo.data(),
                                            tailBoundsLo.data(), tokWeight.data(),
                                            deviceBatchRoute
                                                    ? static_cast<uint32_t>(N) * K
                                                    : tailTotalLo,
                                            deviceBatchRoute ? kGroupMinRows - 1u
                                                             : tailMaxLo,
                                            static_cast<uint32_t>(N), K, devMix,
                                            loErr,
                                            deviceBatchRoute ? routeGroup.tailTok
                                                             : nullptr,
                                            deviceBatchRoute ? routeGroup.tailDst
                                                             : nullptr,
                                            deviceBatchRoute ? routeGroup.tailBounds
                                                             : nullptr,
                                            deviceBatchRoute ? routeGroup.tailOff
                                                             : nullptr,
                                            deviceBatchRoute ? routeGroup.tailList
                                                             : nullptr,
                                            deviceBatchRoute ? routeWgtDev
                                                             : nullptr);
                            if (gs == 0) {
                                loTailGrouped = true;
                            } else if (gs < 0) {
                                loOk = false;
                            }
                        } else {
                            loTailGrouped = true;
                        }
                    }
                    for (uint32_t e = curFirst;
                         e < curFirst + curN && loOk; ++e) {
                        const uint32_t b = start[e], en = start[e + 1];
                        const uint32_t m = en - b;
                        if (m == 0) continue;
                        if (loGroupLarge && m >= kGroupMinRows) {
                            continue;
                        }
                        if (loTailGrouped && m < kGroupMinRows) {
                            continue;
                        }
                        for (uint32_t i = 0; i < m; ++i) {
                            const uint32_t ti = items[b + i].first;
                            const uint32_t r = items[b + i].second;
                            expertTok[i] = ti;
                            expertWgt[i] = tokWeight[ti * K + r];
                            if (devMix == nullptr) {
                                std::memcpy(
                                        groupX.data() +
                                                static_cast<size_t>(i) * H,
                                        mixAll.data() +
                                                static_cast<size_t>(ti) * H,
                                        H * sizeof(float));
                            }
                        }
                        if (!qwen4GpuModel()->qwen4MoeExpert(
                                    w.ffnGateExps.type,
                                    w.ffnGateExps.data.data(),
                                    w.ffnUpExps.data.data(), gateRowBytes,
                                    w.ffnGateExps.cols, e, FF,
                                    w.ffnDownExpsMoe.type,
                                    w.ffnDownExpsMoe.data.data(), downRowBytes,
                                    w.ffnDownExpsMoe.cols, H, m,
                                    devMix != nullptr ? nullptr : groupX.data(),
                                    devMix, expertTok.data(), expertWgt.data(),
                                    curN * FF, curN * FF, curN * H, true,
                                    loErr)) {
                            loOk = false;
                            break;
                        }
                        if (gpuProf) bgGemmCalls += 3;
                    }
                    const auto tbLo1 = std::chrono::steady_clock::now();
                    if (loOk && !qwen4GpuModel()->qwen4MoeAccDownload(
                                        accLo.data(), static_cast<uint32_t>(N), H,
                                        loErr)) {
                        loOk = false;
                    }
                    const auto tbDl0 = std::chrono::steady_clock::now();
                    if (hiPosted && !(combinedRequested && onPeerCard)) {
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
                    const auto tbJoin = std::chrono::steady_clock::now();
                    if (epTiming) {
                        static int shown = 0;
                        if (++shown <= 4) {
                            const auto ms = [](const auto &a, const auto &b) {
                                return std::chrono::duration<double, std::milli>(
                                               b - a)
                                        .count();
                            };
                            std::fprintf(stderr,
                                         "[qwen4] ep: batch timing layer=%u "
                                         "lo=%.3f dl=%.3f join_wait=%.3f "
                                         "total=%.3f ms\n",
                                         static_cast<unsigned>(layer),
                                         ms(tbLo0, tbLo1), ms(tbLo1, tbDl0),
                                         ms(tbDl0, tbJoin),
                                         ms(tbPost, tbJoin));
                        }
                    }
                    if (!loOk || !hiOk) {
                        std::fprintf(stderr,
                                     "[qwen4] batched expert split failed: %s\n",
                                     (!loOk ? loErr : hiErr).c_str());
                        gpuFailed = true;
                    } else {
                        for (size_t i = 0;
                             i < static_cast<size_t>(N) * H; ++i) {
                            moeAccAll[i] = accLo[i] + accHi[i];
                        }
                        static bool reported = false;
                        if (!reported) {
                            reported = true;
                            std::fprintf(stderr,
                                         "[qwen4] ep: batch split active on "
                                         "2 devices\n");
                        }
#include "ModelForwardQwen4BatchCheck.hpp"
                    }
                }
            } else {
                // Single-card batched expert loop (unchanged).
                for (uint32_t e = 0; e < E && !gpuFailed; ++e) {
                    const uint32_t b = start[e], en = start[e + 1];
                    const uint32_t m = en - b;
                    if (m == 0) continue;
                    for (uint32_t i = 0; i < m; ++i) {
                        const uint32_t ti = items[b + i].first;
                        const uint32_t r = items[b + i].second;
                        expertTok[i] = ti;
                        expertWgt[i] = tokWeight[ti * K + r];
                        if (devMix == nullptr) {
                            std::memcpy(
                                    groupX.data() + static_cast<size_t>(i) * H,
                                    mixAll.data() + static_cast<size_t>(ti) * H,
                                    H * sizeof(float));
                        }
                    }
                    if (!qwen4GpuModel()->qwen4MoeExpert(
                                w.ffnGateExps.type,
                                w.ffnGateExps.data.data(),
                                w.ffnUpExps.data.data(), gateRowBytes,
                                w.ffnGateExps.cols, e, FF,
                                w.ffnDownExpsMoe.type,
                                w.ffnDownExpsMoe.data.data(), downRowBytes,
                                w.ffnDownExpsMoe.cols, H, m,
                                devMix != nullptr ? nullptr : groupX.data(),
                                devMix, expertTok.data(), expertWgt.data(),
                                w.ffnGateExps.rows, w.ffnUpExps.rows,
                                w.ffnDownExpsMoe.rows, false, gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] batched expert GEMM failed: "
                                     "%s\n",
                                     gerr.c_str());
                        gpuFailed = true;
                        break;
                    }
                    if (gpuProf) bgGemmCalls += 3;
                }
                if (!deviceAccum && !gpuFailed &&
                    !qwen4GpuModel()->qwen4MoeAccDownload(
                            moeAccAll.data(), static_cast<uint32_t>(N), H,
                            gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] batched expert acc download "
                                 "failed: %s\n",
                                 gerr.c_str());
                    gpuFailed = true;
                }
            }
        } else {
            for (uint32_t e = 0; e < E && !gpuFailed; ++e) {
                const uint32_t b = start[e], en = start[e + 1];
                const uint32_t m = en - b;
                if (m == 0) continue;
                for (uint32_t i = 0; i < m; ++i) {
                    const uint32_t ti = items[b + i].first;
                    std::memcpy(groupX.data() + static_cast<size_t>(i) * H,
                                mixAll.data() + static_cast<size_t>(ti) * H,
                                H * sizeof(float));
                }
                bool ok = qwen4GpuModel()->gemmGrouped(
                        w.ffnGateExps.type, w.ffnGateExps.data.data(),
                        gateRowBytes, e * FF, FF, w.ffnGateExps.cols, m,
                        groupX.data(), groupG.data(), gerr);
                ok = ok && qwen4GpuModel()->gemmGrouped(
                                   w.ffnUpExps.type, w.ffnUpExps.data.data(),
                                   gateRowBytes, e * FF, FF, w.ffnUpExps.cols, m,
                                   groupX.data(), groupU.data(), gerr);
                if (ok) {
                    for (uint32_t i = 0; i < m; ++i) {
                        for (uint32_t j = 0; j < FF; ++j) {
                            const float g = groupG[static_cast<size_t>(i) * FF + j];
                            groupG[static_cast<size_t>(i) * FF + j] =
                                    (g / (1.0f + std::exp(-g))) *
                                    groupU[static_cast<size_t>(i) * FF + j];
                        }
                    }
                    ok = qwen4GpuModel()->gemmGrouped(
                            w.ffnDownExpsMoe.type, w.ffnDownExpsMoe.data.data(),
                            downRowBytes, e * H, H, w.ffnDownExpsMoe.cols, m,
                            groupG.data(), groupD.data(), gerr);
                }
                if (!ok) {
                    std::fprintf(stderr,
                                 "[qwen4] batched expert GEMM failed: %s\n",
                                 gerr.c_str());
                    gpuFailed = true;
                    return true;
                }
                for (uint32_t i = 0; i < m; ++i) {
                    const uint32_t ti = items[b + i].first;
                    const uint32_t r = items[b + i].second;
                    const float rw = tokWeight[ti * K + r];
                    const float *d = groupD.data() + static_cast<size_t>(i) * H;
                    float *acc = moeAccAll.data() + static_cast<size_t>(ti) * H;
                    for (uint32_t j = 0; j < H; ++j) acc[j] += rw * d[j];
                }
                if (gpuProf) bgGemmCalls += 3;
            }
        }
        if (gpuProf) {
            stageSyncNow();
            bgMsGemm += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - bgT2)
                                .count();
        }

        // Shared expert: dense over all tokens, so no gather.
        const auto bgT3 = std::chrono::steady_clock::now();
        if (!gpuFailed && !w.ffnGateShexp.empty() &&
            !w.ffnUpShexp.empty() && !w.ffnDownShexp.empty()) {
            const uint32_t SFF = c.expertSharedFeedForwardLength;
            const uint32_t sbs = ggmlBlockSize(w.ffnGateShexp.type);
            const uint64_t sbpr =
                    (static_cast<uint64_t>(w.ffnGateShexp.cols) + sbs - 1) / sbs;
            const uint32_t sRowBytes = static_cast<uint32_t>(
                    sbpr * ggmlTypeSize(w.ffnGateShexp.type));
            float *shexpGateDev = nullptr;
            bool shexpGateDevice = false;
            if (!w.ffnGateInpShexp.empty()) {
                if (devFront && deviceAccum) {
                    std::string sgerr;
                    shexpGateDev = qwen4GpuModel()->qwen4ShexpGateInpDev(
                            nTok, sgerr);
                    if (shexpGateDev != nullptr) {
                        shexpGateDevice = bmmDevOut(
                                w.ffnGateInpShexp, mixAll.data(), mixDevPtr,
                                shexpGateDev, nTok, gerr);
                    }
                }
                if (!shexpGateDevice &&
                    !bmmDev(w.ffnGateInpShexp, mixAll.data(),
                            mixDevPtr, moeShexpG.data(), nTok, gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] batched shexp gate failed: %s\n",
                                 gerr.c_str());
                    gpuFailed = true;
                }
            }
            const uint32_t dsb = ggmlBlockSize(w.ffnDownShexp.type);
            const uint64_t dpr =
                    (static_cast<uint64_t>(w.ffnDownShexp.cols) + dsb - 1) / dsb;
            const uint32_t dRowBytes = static_cast<uint32_t>(
                    dpr * ggmlTypeSize(w.ffnDownShexp.type));
            bool ok = !gpuFailed;
            if (ok && devFront) {
                // Device-fused shared expert: gate/up to device scratch, device
                // SiLU, down from the device product.  With deviceAccum it adds
                // to the device accumulator; otherwise it downloads and adds to
                // the host accumulator.
                ok = gpu::qwen4ShexpBatch(
                        qwen4GpuModel(), nTok, H, SFF,
                        w.ffnGateShexp.type, w.ffnGateShexp.data.data(), sRowBytes,
                        w.ffnUpShexp.type, w.ffnUpShexp.data.data(), sRowBytes,
                        w.ffnDownShexp.type, w.ffnDownShexp.data.data(), dRowBytes,
                        mixDevPtr,
                        shexpGateDevice ? nullptr : moeShexpG.data(),
                        groupD.data(), moeAccAll.data(), gerr,
                        shexpGateDevice ? shexpGateDev : nullptr,
                        deviceAccum);
            } else if (ok) {
                ok = qwen4GpuModel()->gemmGrouped(
                        w.ffnGateShexp.type, w.ffnGateShexp.data.data(), sRowBytes,
                        0, SFF, w.ffnGateShexp.cols, static_cast<uint32_t>(N),
                        mixAll.data(), groupG.data(), gerr, mixDevPtr);
                ok = ok && qwen4GpuModel()->gemmGrouped(
                                   w.ffnUpShexp.type, w.ffnUpShexp.data.data(),
                                   sRowBytes, 0, SFF, w.ffnUpShexp.cols,
                                   static_cast<uint32_t>(N), mixAll.data(),
                                   groupU.data(), gerr, mixDevPtr);
                if (ok) {
                    ThreadPool::current().parallelFor(
                            0, static_cast<uint32_t>(N),
                            [&](uint32_t ti) {
                                float *gRow = groupG.data() +
                                              static_cast<size_t>(ti) * SFF;
                                const float *uRow =
                                        groupU.data() +
                                        static_cast<size_t>(ti) * SFF;
                                for (uint32_t j = 0; j < SFF; ++j) {
                                    const float g = gRow[j];
                                    gRow[j] = (g / (1.0f + std::exp(-g))) *
                                              uRow[j];
                                }
                            });
                    if (deviceAccum) {
                        std::vector<float> sgHost(static_cast<size_t>(N));
                        for (size_t ti = 0; ti < N; ++ti) {
                            sgHost[ti] =
                                    1.0f /
                                    (1.0f + std::exp(-moeShexpG[ti]));
                        }
                        ok = qwen4GpuModel()->qwen4ShexpDownDev(
                                static_cast<uint32_t>(N), H,
                                w.ffnDownShexp.type,
                                w.ffnDownShexp.data.data(), dRowBytes, H,
                                w.ffnDownShexp.cols, groupG.data(),
                                sgHost.data(), gerr);
                    } else {
                        ok = qwen4GpuModel()->gemmGrouped(
                                w.ffnDownShexp.type,
                                w.ffnDownShexp.data.data(), dRowBytes, 0,
                                H, w.ffnDownShexp.cols,
                                static_cast<uint32_t>(N), groupG.data(),
                                groupD.data(), gerr);
                        if (ok) {
                            ThreadPool::current().parallelFor(
                                    0, static_cast<uint32_t>(N),
                                    [&](uint32_t ti) {
                                        const float sg =
                                                1.0f /
                                                (1.0f +
                                                 std::exp(-moeShexpG[ti]));
                                        const float *d =
                                                groupD.data() +
                                                static_cast<size_t>(ti) * H;
                                        float *acc =
                                                moeAccAll.data() +
                                                static_cast<size_t>(ti) * H;
                                        for (uint32_t j = 0; j < H; ++j)
                                            acc[j] += sg * d[j];
                                    });
                        }
                    }
                }
            }
            if (!ok) {
                std::fprintf(stderr,
                             "[qwen4] batched shared expert failed: %s\n",
                             gerr.c_str());
                gpuFailed = true;
            }
            if (gpuProf) bgGemmCalls += 3;
        }
        if (gpuProf) {
            stageSyncNow();
            bgMsShexp += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - bgT3)
                                 .count();
        }
        if (gpuFailed) return true;

        const auto bgT4 = std::chrono::steady_clock::now();
        if (devFront) {
            if (!qwen4GpuModel()->qwen4FrontCombine(
                        nTok, hc, H,
                        deviceAccum ? nullptr : moeAccAll.data(), gerr,
                        deviceAccum
                                ? qwen4GpuModel()->qwen4MoeAccDevPtr()
                                : nullptr)) {
                std::fprintf(stderr,
                             "[qwen4] device front FFN combine failed: "
                             "%s\n",
                             gerr.c_str());
                gpuFailed = true;
            } else if (!qw4Dump.empty()) {
                if (!qwen4GpuModel()->qwen4FrontResDownload(
                            resAll.data(), gerr)) {
                    std::fprintf(stderr,
                                 "[qwen4] device front res dump "
                                 "download failed: %s\n",
                                 gerr.c_str());
                    gpuFailed = true;
                } else {
                    for (size_t ti = 0; ti < N; ++ti) {
                        std::memcpy(qw4Dump[layer].data() + ti * hcDim,
                                    resAll.data() + ti * hcDim,
                                    hcDim * sizeof(float));
                    }
                }
            }
        } else {
            for (size_t ti = 0; ti < N; ++ti) {
                std::memcpy(ffnOutAll.data() + ti * H,
                            moeAccAll.data() + ti * H, H * sizeof(float));
                hcCombineInto(resAll.data() + ti * hcDim,
                              ffnOutAll.data() + ti * H,
                              injectAll.data() + ti * hc);
                if (!qw4Dump.empty()) {
                    std::memcpy(qw4Dump[layer].data() + ti * hcDim,
                                resAll.data() + ti * hcDim,
                                hcDim * sizeof(float));
                }
            }
        }
        if (gpuProf) {
            stageSyncNow();
            bgMsCombine += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - bgT4)
                                   .count();
        }
        if (gpuFailed) return true;
        return true;
    };// runLayer
#ifdef USE_CUDA
    const bool promptGraphWanted = [] {
        const char *e = std::getenv("TINYCODER_QWEN4_PROMPT_GRAPH");
        return e == nullptr || e[0] != '0';
    }();
    const uint32_t promptGraphEnd = layerSplit ? layerSplitAt : (nLayer - 1u);
    const uint32_t promptGraphBegin = c.pleLayer + 1u;
    const bool promptGraphAllowed =
            promptGraphWanted && layerSplit && !batchSplitPolicy.expertSplit && devFront && gdnDev &&
            qwen4GpuModel()->qwen4WholeExpertCacheEnabled() &&
            qw4Dump.empty() &&
            !gpuProf && promptGraphBegin < promptGraphEnd &&
            std::getenv("TINYCODER_QWEN4_ROUTE_HASH") == nullptr &&
            std::getenv("TINYCODER_QWEN4_ROUTE_GAP") == nullptr;
    if (promptGraphAllowed) {
        for (uint32_t layer = 0; layer < promptGraphBegin; ++layer) {
            if (!runLayer(layer)) return false;
        }
        bool graphOk = q4PromptGraphRun(this, static_cast<uint32_t>(N),
                                        promptGraphBegin, promptGraphEnd,
                                        runLayer);
        if (!graphOk) {
            for (uint32_t layer = promptGraphBegin; layer < promptGraphEnd;
                 ++layer) {
                if (!runLayer(layer)) return false;
            }
        }
    } else {
        for (uint32_t layer = 0; layer + 1 < nLayer; ++layer) {
            if (gpuFailed) break;
            if (layerSplit && layer >= layerSplitAt) break;
            if (!runLayer(layer)) return false;
        }
    }
#else
    for (uint32_t layer = 0; layer + 1 < nLayer; ++layer) {
        if (gpuFailed) break;
        if (layerSplit && layer >= layerSplitAt) break;
        if (!runLayer(layer)) return false;
    }
#endif

    // The layer-split handoff is a section fragment so the batch layer file
    // stays within the 2,000-line rule.
    bool layerP2P = false;
#include "ModelForwardQwen4BatchSplit.hpp"

    for (uint32_t l = 0; l + 1 < nLayer; ++l) {
        if (!c.qwen4Recurrent(l)) continue;
        if (layerSplit && l >= layerSplitAt) continue;
        std::string dErr;
        if (!gpu::qwen4GdnStateDownload(
                    l, kvCache_.q35GdnState[l].data(),
                    kvCache_.q35ConvState[l].data(), dErr)) {
            std::fprintf(stderr,
                         "[qwen4] GDN state download failed: %s\n",
                         dErr.c_str());
            return false;
        }
    }
    std::string fErr;
    if (!gpu::qwen4GdnStateFinish(fErr)) {
        std::fprintf(stderr, "[qwen4] GDN state finish failed: %s\n",
                     fErr.c_str());
        return false;
    }
}

if (layerSplit) {
    const bool keepGdnState = q4TokenGraphActive();
    // Every batch may reallocate scratch that the captured graph froze.  Drop
    // the graph unconditionally; the next decode warms and recaptures it.
    q4TokenGraphReset();
    if (!keepGdnState) gpu::qwen4GdnStateRelease();
    if (!gpuFailed && devFront && !layerP2P) {
        std::string uerr;
        if (!qwen4GpuModel()->qwen4FrontResUpload(
                    resAll.data(), uerr)) {
            std::fprintf(stderr,
                         "[qwen4] layer-split res upload failed: %s\n",
                         uerr.c_str());
            gpuFailed = true;
        }
    }
}

if (!layerSplit) {
    // Single-card batches keep the device GDN state; drop the graph because
    // batch scratch may have moved under its frozen pointers.
    q4TokenGraphReset();
}

if (!gpuFailed) {
    if (mtpCaptureRequested_ && mtpHeadCandidate()) {
        bool ok = true;
        if (devFront) {
            std::string derr;
            if (!qwen4GpuModel()->qwen4FrontResDownload(resAll.data(), derr)) {
                std::fprintf(stderr,
                             "[qwen4] MTP hidden download failed: %s\n",
                             derr.c_str());
                ok = false;
            }
        }
        if (ok) {
            lastFwdHiddenWidth_ = hcDim;
            lastFwdHidden_.assign(resAll.begin(),
                                  resAll.begin() +
                                          static_cast<std::ptrdiff_t>(N * hcDim));
            lastFwdHiddenValid_ = true;
        }
    }
    // Batch the output head mixer over the prompt too: the
    // per-token hcMix ran two resident GEMVs per token.
    const bool gpuHeadTrace =
            std::getenv("TINYCODER_QWEN4_TRACE") != nullptr;
    const bool gpuHead = gpu::qwen4GpuHeadUsable(
            qwen4GpuHeadRequested(), devFront, !qw4Dump.empty(),
            gpuHeadTrace, !lmHead_.empty());
    std::string headErr;
    if (!hcMixBatch(qwen4OutputHcNorm, qwen4OutputHcDown,
                    qwen4OutputHcUp, headErr, !gpuHead)) {
        std::fprintf(stderr,
                     "[qwen4] batched output mixer failed: %s\n",
                     headErr.c_str());
        gpuFailed = true;
    }
    if (!gpuFailed) {
        bool useGpuRows = gpuHead;
        if (gpuHead) {
            const auto headRows = gpu::qwen4GpuHeadRows(
                    computeAllLogits, static_cast<uint32_t>(N));
            const uint32_t rows = headRows.count;
            const float *devHeadMix =
                    mixDevPtr + static_cast<size_t>(headRows.firstRow) * H;
            std::string herr;
            const auto hst =
                    qwen4GpuLmHeadDev(devHeadMix, rows, logits.data(), herr);
            if (hst == gpu::Qwen4LmHeadStatus::Ok) {
                static bool loggedRows1 = false;
                static bool loggedRowsN = false;
                if (rows == 1u) {
                    if (!loggedRows1) {
                        loggedRows1 = true;
                        std::fprintf(stderr,
                                     "[qwen4] gpu head: target batch rows=1\n");
                    }
                } else if (!loggedRowsN) {
                    loggedRowsN = true;
                    std::fprintf(
                            stderr,
                            "[qwen4] gpu head: target batch rows=%u\n", rows);
                }
                gpu::qwen4GpuHeadMarkPrepared();
            } else if (hst == gpu::Qwen4LmHeadStatus::Refused) {
                static bool loggedBatchRefused = false;
                if (!loggedBatchRefused) {
                    loggedBatchRefused = true;
                    std::fprintf(stderr,
                                 "[qwen4] gpu head: target batch refused: %s\n",
                                 herr.c_str());
                }
                gpu::qwen4GpuHeadMarkPrepared();
                useGpuRows = false;
                if (!hcMixBatch(qwen4OutputHcNorm, qwen4OutputHcDown,
                                qwen4OutputHcUp, headErr, true)) {
                    std::fprintf(stderr,
                                 "[qwen4] batched output mixer fallback "
                                 "failed: %s\n",
                                 headErr.c_str());
                    gpuFailed = true;
                }
            } else {
                std::fprintf(stderr, "[qwen4] gpu head: target batch error: %s\n",
                             herr.c_str());
                gpuFailed = true;
                gpu::qwen4TokenRuntimePoison();
            }
        }
        if (!gpuFailed && !useGpuRows) {
            for (size_t ti = 0; ti < N; ++ti) {
                const float *headMix = mixAll.data() + ti * H;
                if (!qw4Dump.empty()) {
                    std::memcpy(qw4DumpHead.data() + ti * H, headMix,
                                H * sizeof(float));
                }
                const bool wantRow = computeAllLogits || ti + 1 == N;
                if (wantRow) {
                    float *row =
                            logits.data() +
                            (computeAllLogits ? ti * vocab : size_t(0));
                    if (!lmHead_.empty()) {
                        mm(lmHead_, headMix, row);
                    } else {
                        for (uint32_t id = 0; id < vocab; ++id) {
                            row[id] = quantizedEmbeddings_.dotRow(headMix, id);
                        }
                    }
                }
            }
        }
    }
}
if (hcMixProf && hcMixCalls > 0) {
    std::fprintf(stderr,
                 "[qwen4] hcMix prof: %llu calls, %.1f ms total (%.3f "
                 "ms/call)\n",
                 static_cast<unsigned long long>(hcMixCalls), hcMixMs,
                 hcMixMs / static_cast<double>(hcMixCalls));
}
return true;
}
