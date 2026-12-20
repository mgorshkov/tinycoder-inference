/*
 ⚡ TinyCoder AI

 Copyright (c) 2026 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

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
 * TinyCoder -- qwen4exp layer-major batched prefill
 *
 * Model::qwen4BatchPrefill is the body of the useBatch branch of
 * Model::forwardQwen4.  It runs a whole layer for every prompt token
 * before the next layer (the GDN recurrence, the KV append and the PLE
 * conv window stay in token order), then gathers the tokens routed to each
 * expert and runs them as grouped GEMMs.  The caller's locals it shares
 * and the helper lambdas it calls arrive as two tuples of references and
 * are bound back to their original names, so the body reads as it did
 * inside forwardQwen4.  It returns false where forwardQwen4 returned an
 * empty result early; a device failure is reported through gpuFailed.
 *
 * Included from ModelForwardQwen4.cpp after that file's anonymous-namespace
 * helpers (which the body calls) and before forwardQwen4 (which calls it).
 */

#pragma once

#include "GGMLDequantize.hpp"
#include "IModelLoader.hpp"
#include "Model.hpp"
#include "ModelInternal.hpp"
#include "SIMDMatMulVec.hpp"
#include "ThreadPool.hpp"

#ifdef USE_CUDA
#include "GPUCompute.hpp"
#include "Qwen4Peer.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include <tuple>
#include <utility>

namespace tinycoder {

#ifdef USE_CUDA

    template<class Ctx, class Fns>
    bool Model::qwen4BatchPrefill(Ctx &&ctx, Fns &&fns) {
        auto &[tokens, computeAllLogits, H, bgGemmCalls, bgMsCombine, bgMsFront, bgMsGemm,
               bgMsRoute, bgMsShexp, bmmDevOut, c, convChannels, convKernel, dInner,
               dumpMixTag, eps, fAttnLoopMs, fGdnRecMs, fPleMs, gdnNorm, gdnOut, gpuFailed,
               gpuFallback, gpuProf, hc, hcDim, hcLR, headDim, headK, headV, k, keyDim,
               kqScale, logits, nGroups, nHeads, nKHeads, nKVHeads, nLayer, nVHeads, pleDil,
               pleEmb, pleHist, pleKernel, pleWidth, qkvDim, qw4Dump, qw4DumpHead,
               qw4DumpInit, res, v, valueDim, vocab] = ctx;
        auto &[dumpF32, dumpMix, hcCombineInto, mm, bmmDev, bmm, pleEmbedding, gdnHeadStep] = fns;

        const size_t N = tokens.size();
        for (size_t ti = 0; ti < N; ++ti) {
            const int32_t tok = tokens[ti];
            if (tok < 0 ||
                tok >= static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                std::cerr << "[TinyCoder] qwen4exp: token " << tok
                          << " outside the embedding table" << std::endl;
                return false;
            }
        }
        // Pre-append the prompt so pleEmbedding sees its predecessors; the
        // lookup only ever reads indices < pos, so this is identical to
        // appending after each token's pass.
        for (size_t ti = 0; ti < N; ++ti) qwen4Tokens_.push_back(tokens[ti]);

        std::vector<float> resAll(N * hcDim, 0.0f);
        std::vector<float> mixAll(N * H, 0.0f);
        std::vector<float> injectAll(N * hc, 0.0f);
        std::vector<float> blockOutAll(N * H, 0.0f);
        std::vector<float> ffnOutAll(N * H, 0.0f);
        std::vector<float> moeAccAll(N * H, 0.0f);
        std::vector<float> groupX(N * H, 0.0f);
        std::vector<float> groupG(N * c.expertFeedForwardLength, 0.0f);
        std::vector<float> groupU(N * c.expertFeedForwardLength, 0.0f);
        std::vector<float> groupD(N * H, 0.0f);
        std::vector<float> moeShexpG(N, 0.0f);
        std::vector<float> routerLogitsAll(N * c.expertCount, 0.0f);
        std::vector<uint32_t> tokExpert(N * c.expertUsedCount, 0);
        std::vector<float> tokWeight(N * c.expertUsedCount, 0.0f);

        // Layer-major front scratch: per-token copies of the vectors the
        // batched projections produce/consume.
        std::vector<float> xnAll(N * hcDim, 0.0f);
        std::vector<float> loInjAll(N * (hcLR + hc), 0.0f);
        std::vector<float> loAll(N * hcLR, 0.0f);
        std::vector<float> hcGateAll(N * hcDim, 0.0f);
        std::vector<float> qkvzAll(N * (qkvDim + valueDim), 0.0f);
        std::vector<float> betaAlphaAll(N * 2 * nVHeads, 0.0f);
        Q4PinnedF32 gdnGatedAll;
        std::vector<float> qgAll(
                N * static_cast<size_t>(nHeads) * 2 * headDim, 0.0f);
        std::vector<float> kAll(
                N * static_cast<size_t>(nKVHeads) * headDim, 0.0f);
        std::vector<float> vAll(
                N * static_cast<size_t>(nKVHeads) * headDim, 0.0f);
        std::vector<float> attnOutAll(
                N * static_cast<size_t>(nHeads) * headDim, 0.0f);
        const uint32_t nTok = static_cast<uint32_t>(N);
        // Device-resident front: the residual streams, the hc_mix chain
        // and hc_combine stay on the GPU across layers.  Enabled by default;
        // TINYCODER_QWEN4_FRONT_DEV=0 restores the host-staged front for an
        // A/B comparison.
        bool devFront = false;
        // GDN: the conv window as one padded array ([state | qkv rows]),
        // per-token conv output and normalised q/k/v, per-token beta and
        // decay.  Attention: compacted Q (one RoPE call for the prompt)
        // and one softmax accumulator per (token, query head).
        std::vector<float> convPad((static_cast<size_t>(convKernel - 1) + N) *
                                           convChannels,
                                   0.0f);
        std::vector<float> convOutAll(N * convChannels, 0.0f);
        Q4PinnedF32 qNAll;
        Q4PinnedF32 kNAll;
        Q4PinnedF32 vNAll;
        std::vector<float> betaAll(N * nVHeads, 0.0f);
        std::vector<float> gateVAll(N * nVHeads, 0.0f);
        std::vector<float> qAll(N * static_cast<size_t>(nHeads) * headDim, 0.0f);
        std::vector<float> attnAccAll(
                N * static_cast<size_t>(nHeads) * headDim, 0.0f);

        // The hyper-connection mixer for all N tokens: per-stream RMSNorm,
        // batched down projection, silu, batched up projection, then the
        // gated per-stream mean.  Identical arithmetic to hcMix, hoisted so
        // its two GEMMs batch across the prompt.
        auto hcMixBatch = [&](const tinycoder::Array<float> &normW,
                              const QuantizedMatrix &down,
                              const QuantizedMatrix &up, std::string &gerr,
                              bool needHost) {
            if (devFront) {
                auto rowBytesOf = [](const QuantizedMatrix &m) {
                    const uint32_t bs = ggmlBlockSize(m.type);
                    const uint32_t ts = ggmlTypeSize(m.type);
                    const uint64_t bpr =
                            (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                    return static_cast<uint32_t>(bpr * ts);
                };
                const bool dumpThis = dumpMixTag != nullptr;
                // The device front consumes mix from q4MixDev_ (the
                // projections run with devX), and hc_combine uses the
                // device inject, so the attn/ffn mixers need no D2H copy
                // and no per-call sync.  The output head still reads
                // mixAll on the host, and the GPU fallback / dump paths
                // require the host mirror.
                const bool keepHost = needHost || dumpThis || gpuFallback;
                if (!qwen4GpuModel()->qwen4HcMixBatchDev(
                            nTok, hc, H, hcLR, normW.data(), down.type,
                            down.data.data(), rowBytesOf(down), down.rows,
                            down.cols, up.type, up.data.data(),
                            rowBytesOf(up), up.rows, up.cols,
                            keepHost ? mixAll.data() : nullptr,
                            keepHost ? injectAll.data() : nullptr,
                            dumpThis ? xnAll.data() : nullptr,
                            dumpThis ? loInjAll.data() : nullptr,
                            dumpThis ? hcGateAll.data() : nullptr, gerr)) {
                    return false;
                }
                if (dumpThis) {
                    dumpMix(dumpMixTag, xnAll.data(), loInjAll.data(),
                            hcGateAll.data(), mixAll.data());
                }
                return true;
            }
            // Token loops go to the pool: the per-stream RMSNorm and the
            // gated mean are 2 x 8192 floats per token per layer, which is
            // seconds per pass when run on one thread.
            ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                for (uint32_t s = 0; s < hc; ++s) {
                    qw4StreamNorm(resAll.data() + ti * hcDim +
                                          static_cast<size_t>(s) * H,
                                  xnAll.data() + ti * hcDim +
                                          static_cast<size_t>(s) * H,
                                  normW.data() + static_cast<size_t>(s) * H,
                                  H);
                }
            });
            if (!bmm(down, xnAll.data(), loInjAll.data(), nTok, gerr)) {
                return false;
            }
            const float invHc = 1.0f / static_cast<float>(hc);
            ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                float *li = loInjAll.data() + ti * (hcLR + hc);
                for (uint32_t i = 0; i < hcLR + hc; ++i) li[i] *= invHc;
                std::memcpy(loAll.data() + ti * hcLR, li,
                            hcLR * sizeof(float));
                std::memcpy(injectAll.data() + ti * hc, li + hcLR,
                            hc * sizeof(float));
                siluSIMD(loAll.data() + ti * hcLR, hcLR);
            });
            if (!bmm(up, loAll.data(), hcGateAll.data(), nTok, gerr)) {
                return false;
            }
            ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                const float *x = xnAll.data() + ti * hcDim;
                const float *g = hcGateAll.data() + ti * hcDim;
                float *om = mixAll.data() + ti * H;
                for (uint32_t i = 0; i < H; ++i) {
                    float acc = 0.0f;
                    for (uint32_t s = 0; s < hc; ++s) {
                        const size_t idx = static_cast<size_t>(s) * H + i;
                        acc += x[idx] * qw4Sigmoid(g[idx]);
                    }
                    om[i] = acc * invHc;
                }
            });
            if (dumpMixTag != nullptr) {
                dumpMix(dumpMixTag, xnAll.data(), loInjAll.data(),
                        hcGateAll.data(), mixAll.data());
            }
            return true;
        };
        for (size_t ti = 0; ti < N; ++ti) {
            const auto embRow = quantizedEmbeddings_.getRow(tokens[ti]);
            for (uint32_t s = 0; s < hc; ++s) {
                std::memcpy(resAll.data() + ti * hcDim +
                                    static_cast<size_t>(s) * H,
                            embRow.data(), H * sizeof(float));
            }
            if (!qw4Dump.empty()) {
                std::memcpy(qw4DumpInit.data() + ti * hcDim,
                            resAll.data() + ti * hcDim, hcDim * sizeof(float));
            }
        }
        {
            const char *fdEnv =
                    std::getenv("TINYCODER_QWEN4_FRONT_DEV");
            const bool wantDevFront =
                    !(fdEnv != nullptr && fdEnv[0] == '0');
            if (wantDevFront) {
                std::string ferr;
                if (qwen4GpuModel()->qwen4FrontResInit(
                            nTok, hc, H, hcLR, resAll.data(), ferr)) {
                    devFront = true;
                } else {
                    std::fprintf(stderr,
                                 "[qwen4] device front init failed, using "
                                 "host path: %s\n",
                                 ferr.c_str());
                }
            }
        }
        // Device-resident hc_mix output for the front projections when
        // the device front is active; null otherwise.
        const float *mixDevPtr =
                devFront ? qwen4GpuModel()->qwen4HcMixDevPtr() : nullptr;

        // Device-resident GDN front: keep the qkv projection on the device
        // and run conv+silu, L2 norm, recurrence and the gated norm on
        // g_stream, so none of the 25 MB/layer front activations cross the
        // PCIe bus.  TINYCODER_QWEN4_GDN_DEV=0 restores the host-staged GDN
        // path for an A/B comparison.
        bool gdnDev = false;
        float *qkvDevPtr = nullptr;
        {
            const char *gdEnv =
                    std::getenv("TINYCODER_QWEN4_GDN_DEV");
            const bool wantGdnDev =
                    (gdEnv == nullptr || gdEnv[0] != '0') && devFront &&
                    qw4Dump.empty() && headK == headV && headV <= 128u &&
                    (headV & 3u) == 0u;
            if (wantGdnDev) {
                std::string qerr;
                qkvDevPtr = qwen4GpuModel()->qwen4GdnQkvDev(
                        nTok, static_cast<uint32_t>(qkvDim + valueDim),
                        qerr);
                if (qkvDevPtr != nullptr) {
                    gdnDev = true;
                } else {
                    std::fprintf(stderr,
                                 "[qwen4] device GDN qkv buffer failed, "
                                 "using host path: %s\n",
                                 qerr.c_str());
                }
            }
        }

        if (!gdnDev &&
            (!qNAll.alloc(N * static_cast<size_t>(nVHeads) * headK) ||
             !kNAll.alloc(N * static_cast<size_t>(nVHeads) * headK) ||
             !vNAll.alloc(N * static_cast<size_t>(nVHeads) * headV) ||
             !gdnGatedAll.alloc(N * dInner))) {
            std::fprintf(stderr,
                         "[qwen4] pinned GDN buffer allocation failed\n");
            return false;
        }

        for (uint32_t layer = 0; layer + 1 < nLayer; ++layer) {
            const LayerWeights &w = layers_[layer];
            bool blockOnDevice = false;
            bool deviceAccum = false;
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
                    if (devFront &&
                        !qwen4GpuModel()->qwen4FrontResDownload(
                                resAll.data(), gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] device front res download "
                                     "failed: %s\n",
                                     gerr.c_str());
                        return false;
                    }
                    // Batch the PLE key/value projections over the prompt:
                    // the n-gram gather is independent per token (the
                    // history is pre-appended), so gather all N rows, run
                    // one GEMM per matrix, then finish the per-token gate
                    // and sequential conv window.
                    const uint32_t pleKeyRows = w.qwen4PleKey.rows;
                    const uint32_t pleValueRows = w.qwen4PleValue.rows;
                    std::vector<float> pleEmbAll(
                            N * static_cast<size_t>(pleWidth), 0.0f);
                    for (size_t ti = 0; ti < N; ++ti) {
                        pleEmbedding(static_cast<int64_t>(kvCache_.pos + ti),
                                     tokens[ti]);
                        std::memcpy(
                                pleEmbAll.data() +
                                        ti * static_cast<size_t>(pleWidth),
                                pleEmb.data(),
                                static_cast<size_t>(pleWidth) * sizeof(float));
                    }
                    std::vector<float> pleKeyAll(
                            N * static_cast<size_t>(pleKeyRows), 0.0f);
                    std::vector<float> pleValueAll(
                            N * static_cast<size_t>(pleValueRows), 0.0f);
                    if (!bmm(w.qwen4PleKey, pleEmbAll.data(),
                             pleKeyAll.data(), nTok, gerr) ||
                        !bmm(w.qwen4PleValue, pleEmbAll.data(),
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
                    if (devFront &&
                        !qwen4GpuModel()->qwen4FrontResUpload(
                                resAll.data(), gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] device front res upload "
                                     "failed: %s\n",
                                     gerr.c_str());
                        return false;
                    }
                    if (gpuProf) {
                        fPleMs += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() -
                                          fPleT)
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
                    if (gdnDev) {
                        if (!bmmDevOut(w.qwen4AttnQKVGate,
                                       mixAll.data(), mixDevPtr, qkvDevPtr,
                                       nTok, gerr) ||
                            !bmmDev(w.qwen4SsmBetaAlpha, mixAll.data(),
                                    mixDevPtr, betaAlphaAll.data(), nTok,
                                    gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] batched GDN projection "
                                         "failed: %s\n",
                                         gerr.c_str());
                            return false;
                        }
                        const float *dtBias = w.ssmDtBiasFull.data();
                        const float *ssmA = w.ssmABroadcast.data();
                        for (uint32_t ti = 0; ti < nTok; ++ti) {
                            const float *ba =
                                    betaAlphaAll.data() +
                                    static_cast<size_t>(ti) * 2 * nVHeads;
                            float *betaRow =
                                    betaAll.data() +
                                    static_cast<size_t>(ti) * nVHeads;
                            float *gateRow =
                                    gateVAll.data() +
                                    static_cast<size_t>(ti) * nVHeads;
                            for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                                betaRow[hv] = qw4Sigmoid(ba[hv]);
                                const float a = qw4Softplus(
                                        ba[nVHeads + hv] + dtBias[hv]);
                                gateRow[hv] = a * ssmA[hv];
                            }
                        }
                        const auto fGdnT =
                                std::chrono::steady_clock::now();
                        float *gatedDev = nullptr;
                        if (!qwen4GpuModel()->qwen4GdnFrontDev(
                                    nTok, nVHeads, nKHeads, headV,
                                    convChannels, convKernel, qkvDevPtr,
                                    static_cast<uint32_t>(qkvDim + valueDim),
                                    reinterpret_cast<const float *>(
                                            w.ssmConv1d.data.data()),
                                    convState.data(), convState.data(),
                                    betaAll.data(), gateVAll.data(),
                                    gdnState.data(), w.ssmNorm.data(), eps,
                                    gatedDev, gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] device GDN front failed: "
                                         "%s\n",
                                         gerr.c_str());
                            return false;
                        }
                        if (gpuProf) {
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
                            !bmmDev(w.qwen4SsmBetaAlpha, mixAll.data(),
                                    mixDevPtr, betaAlphaAll.data(), nTok, gerr)) {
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
                            const float *ba = betaAlphaAll.data() +
                                              static_cast<size_t>(ti) * 2 *
                                                      nVHeads;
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
                    }
                } else {
                    // ---- full attention with the Q+gated projection ----
                    const size_t qgStride =
                            static_cast<size_t>(nHeads) * 2 * headDim;
                    if (!bmmDev(w.attnQ, mixAll.data(), mixDevPtr,
                                qgAll.data(), nTok, gerr) ||
                        !bmmDev(w.attnK, mixAll.data(), mixDevPtr,
                                kAll.data(), nTok, gerr) ||
                        !bmmDev(w.attnV, mixAll.data(), mixDevPtr,
                                vAll.data(), nTok, gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] batched attention projection "
                                     "failed: %s\n",
                                     gerr.c_str());
                        return false;
                    }
                    // Q is compacted out of the interleaved [q | gate]
                    // rows so the whole prompt's RoPE is one call.
                    ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                        const float *qgRow =
                                qgAll.data() +
                                static_cast<size_t>(ti) * qgStride;
                        float *qDst = qAll.data() +
                                      static_cast<size_t>(ti) * nHeads *
                                              headDim;
                        for (uint32_t h = 0; h < nHeads; ++h) {
                            rmsNormSIMD(
                                    qgRow + static_cast<size_t>(h) * 2 *
                                                    headDim,
                                    qDst + static_cast<size_t>(h) *
                                                    headDim,
                                    w.attnQNorm.data(), headDim);
                        }
                        float *kDst = kAll.data() +
                                      static_cast<size_t>(ti) * nKVHeads *
                                              headDim;
                        for (uint32_t h = 0; h < nKVHeads; ++h) {
                            rmsNormSIMD(kDst + static_cast<size_t>(h) *
                                                        headDim,
                                        kDst + static_cast<size_t>(h) *
                                                        headDim,
                                        w.attnKNorm.data(), headDim);
                        }
                    });
                    const uint32_t pos0 = static_cast<uint32_t>(kvCache_.pos);
                    if (config_.headDim == headDim) {
                        applyMRoPE(qAll.data(), kAll.data(), nTok, nTok,
                                   nHeads, nKVHeads, pos0);
                    } else {
                        for (uint32_t ti = 0; ti < nTok; ++ti) {
                            applyMRoPE(qAll.data() +
                                               static_cast<size_t>(ti) *
                                                       nHeads * headDim,
                                       kAll.data() +
                                               static_cast<size_t>(ti) *
                                                       nKVHeads * headDim,
                                       1, 1, nHeads, nKVHeads,
                                       pos0 + ti);
                        }
                    }
                    const uint32_t maxSeq = c.maxSeqLen;
                    float *kCache = kvCache_.k.data() +
                                    static_cast<size_t>(hostKvSlot(layer)) *
                                            maxSeq * nKVHeads * headDim;
                    float *vCache = kvCache_.v.data() +
                                    static_cast<size_t>(hostKvSlot(layer)) *
                                            maxSeq * nKVHeads * headDim;
                    std::memcpy(kCache + static_cast<size_t>(pos0) *
                                                 nKVHeads * headDim,
                                kAll.data(),
                                static_cast<size_t>(nTok) * nKVHeads *
                                        headDim * sizeof(float));
                    std::memcpy(vCache + static_cast<size_t>(pos0) *
                                                 nKVHeads * headDim,
                                vAll.data(),
                                static_cast<size_t>(nTok) * nKVHeads *
                                        headDim * sizeof(float));

                    const auto fAttnT = std::chrono::steady_clock::now();
                    // Group the query heads that share a KV head: the K/V
                    // row is read once per token per KV group and reused
                    // across the nGroups query heads (8 on qwen4exp),
                    // cutting the KV-cache read traffic 8x while keeping
                    // each head's score/softmax/accumulate order identical
                    // to attnHeadStep.
                    const float attnLog2E = 1.4426950408889634f;
                    ThreadPool::current().parallelFor(
                            0, nTok * nKVHeads, [&](uint32_t task) {
                                const uint32_t ti = task / nKVHeads;
                                const uint32_t g = task % nKVHeads;
                                const uint32_t cacheLen = pos0 + ti + 1;
                                float mArr[32], lArr[32], pArr[32],
                                        scoreArr[32];
                                for (uint32_t h = 0; h < nGroups; ++h) {
                                    const uint32_t qHead =
                                            g * nGroups + h;
                                    float *acc =
                                            attnAccAll.data() +
                                            (static_cast<size_t>(ti) *
                                                     nHeads +
                                             qHead) *
                                                    headDim;
                                    for (uint32_t d = 0; d < headDim; ++d)
                                        acc[d] = 0.0f;
                                    mArr[h] =
                                            -std::numeric_limits<float>::
                                                    infinity();
                                    lArr[h] = 0.0f;
                                }
                                for (uint32_t cs = 0; cs < cacheLen;
                                     ++cs) {
                                    const float *kPtr =
                                            kCache +
                                            (static_cast<size_t>(cs) *
                                                     nKVHeads +
                                             g) *
                                                    headDim;
                                    for (uint32_t h = 0; h < nGroups;
                                         ++h) {
                                        const uint32_t qHead =
                                                g * nGroups + h;
                                        const float *qPtr =
                                                qAll.data() +
                                                (static_cast<size_t>(ti) *
                                                         nHeads +
                                                 qHead) *
                                                        headDim;
                                        scoreArr[h] =
                                                dotProductFMA(
                                                        qPtr, kPtr,
                                                        headDim) *
                                                kqScale;
                                    }
                                    for (uint32_t h = 0; h < nGroups;
                                         ++h) {
                                        const uint32_t qHead =
                                                g * nGroups + h;
                                        float *acc =
                                                attnAccAll.data() +
                                                (static_cast<size_t>(ti) *
                                                         nHeads +
                                                 qHead) *
                                                        headDim;
                                        const float score = scoreArr[h];
                                        float m = mArr[h];
                                        if (score > m) {
                                            const float mNew = score;
                                            const float a = std::exp2f(
                                                    (m - mNew) *
                                                    attnLog2E);
                                            for (uint32_t d = 0;
                                                 d < headDim; ++d)
                                                acc[d] *= a;
                                            lArr[h] *= a;
                                            m = mNew;
                                            mArr[h] = mNew;
                                        }
                                        const float p = std::exp2f(
                                                (score - m) * attnLog2E);
                                        lArr[h] += p;
                                        pArr[h] = p;
                                    }
                                    const float *vPtr =
                                            vCache +
                                            (static_cast<size_t>(cs) *
                                                     nKVHeads +
                                             g) *
                                                    headDim;
                                    for (uint32_t h = 0; h < nGroups;
                                         ++h) {
                                        const uint32_t qHead =
                                                g * nGroups + h;
                                        float *acc =
                                                attnAccAll.data() +
                                                (static_cast<size_t>(ti) *
                                                         nHeads +
                                                 qHead) *
                                                        headDim;
                                        accumulateFMA(acc, vPtr, pArr[h],
                                                      headDim);
                                    }
                                }
                                for (uint32_t h = 0; h < nGroups; ++h) {
                                    const uint32_t qHead = g * nGroups + h;
                                    const float *acc =
                                            attnAccAll.data() +
                                            (static_cast<size_t>(ti) *
                                                     nHeads +
                                             qHead) *
                                                    headDim;
                                    float *out =
                                            attnOutAll.data() +
                                            (static_cast<size_t>(ti) *
                                                     nHeads +
                                             qHead) *
                                                    headDim;
                                    const float inv = 1.0f / lArr[h];
                                    for (uint32_t d = 0; d < headDim; ++d)
                                        out[d] = acc[d] * inv;
                                    const float *gate =
                                            qgAll.data() +
                                            static_cast<size_t>(ti) *
                                                    qgStride +
                                            static_cast<size_t>(qHead) * 2 *
                                                    headDim +
                                            headDim;
                                    for (uint32_t d = 0; d < headDim; ++d)
                                        out[d] *= qw4Sigmoid(gate[d]);
                                }
                            });
                    if (gpuProf) {
                        fAttnLoopMs +=
                                std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() -
                                        fAttnT)
                                        .count();
                    }
                    if (devFront && qw4Dump.empty()) {
                        if (!bmmDevOut(w.attnO, attnOutAll.data(), nullptr,
                                       qwen4GpuModel()
                                               ->qwen4FrontBlockDevPtr(),
                                       nTok, gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] batched attn_output failed: "
                                         "%s\n",
                                         gerr.c_str());
                            return false;
                        }
                        blockOnDevice = true;
                    } else if (!bmm(w.attnO, attnOutAll.data(),
                                    blockOutAll.data(), nTok, gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] batched attn_output failed: "
                                     "%s\n",
                                     gerr.c_str());
                        return false;
                    }
                }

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
            }();
            if (!frontOk) gpuFailed = true;
            if (gpuProf) {
                bgMsFront += std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - bgT0)
                                     .count();
            }
            if (gpuFailed) break;

            const uint32_t E = c.expertCount;
            const uint32_t K = c.expertUsedCount;
            const uint32_t FF = c.expertFeedForwardLength;

            const auto bgT1 = std::chrono::steady_clock::now();
            // Router logits for the whole prompt in one call; the
            // softmax / top-k / renormalise below is the token-major code
            // on the same per-token row.
            if (!bmmDev(w.ffnGateInpMoe, mixAll.data(), mixDevPtr,
                        routerLogitsAll.data(), nTok, gerr)) {
                std::fprintf(stderr, "[qwen4] batched router failed: %s\n",
                             gerr.c_str());
                gpuFailed = true;
                break;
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
            std::fill(moeAccAll.begin(), moeAccAll.end(), 0.0f);

            // CSR: expert -> the (token, rank) items routed to it.
            std::vector<uint32_t> start(E + 1, 0);
            for (size_t ti = 0; ti < N; ++ti) {
                for (uint32_t r = 0; r < K; ++r) ++start[tokExpert[ti * K + r] + 1];
            }
            for (uint32_t e = 0; e < E; ++e) start[e + 1] += start[e];
            std::vector<uint32_t> cursor(start.begin(), start.end());
            std::vector<std::pair<uint32_t, uint32_t>> items(N * K);
            for (size_t ti = 0; ti < N; ++ti) {
                for (uint32_t r = 0; r < K; ++r) {
                    const uint32_t e = tokExpert[ti * K + r];
                    items[cursor[e]++] = {static_cast<uint32_t>(ti), r};
                }
            }
            if (gpuProf) {
                bgMsRoute += std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - bgT1)
                                     .count();
            }
            if (std::getenv("TINYCODER_QWEN4_ROUTE_HASH") != nullptr) {
                uint64_t h = 1469598103934665603ull;
                for (size_t i = 0; i < tokExpert.size(); ++i) {
                    h ^= tokExpert[i];
                    h *= 1099511628211ull;
                }
                std::fprintf(stderr, "[qwen4] route hash layer=%u h=%016llx\n",
                             static_cast<unsigned>(layer),
                             static_cast<unsigned long long>(h));
            }
            if (std::getenv("TINYCODER_QWEN4_ROUTE_GAP") != nullptr) {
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
            const uint32_t epHalf = E / 2u;
            // The batched expert path re-stages every expert's weights from
            // the host on each call; that transfer dominates, so splitting it
            // across two cards does not speed prefill (measured pp512 -17%).
            // The split is therefore limited to small verification batches
            // (speculative decoding, <= 8 rows by default); prefill stays on
            // one card.  TINYCODER_QWEN4_BATCH_SPLIT_MAX=0 disables it.
            static const uint32_t batchSplitMax = [] {
                const char *e =
                        std::getenv("TINYCODER_QWEN4_BATCH_SPLIT_MAX");
                if (e == nullptr || e[0] == '\0') return 8u;
                const int v = std::atoi(e);
                return v < 0 ? 0u : static_cast<uint32_t>(v);
            }();
            const bool splitExperts =
                    qwen4PeerEnabled() && N <= batchSplitMax &&
                    (E % 2u) == 0u && epHalf > 0u &&
                    w.ffnGateExps.rows == E * FF &&
                    w.ffnUpExps.rows == E * FF &&
                    w.ffnDownExpsMoe.rows == E * H;
            // Keep the MoE accumulator on device through the shared expert
            // and the FFN hc_combine: no acc D2H, no shexp down D2H, no
            // combine block H2D.  A split accumulator is summed on the host,
            // so the device path is not available there.
            deviceAccum = devFront && qw4Dump.empty() && devExperts && !splitExperts;

            const auto bgT2 = std::chrono::steady_clock::now();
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
                    // Card 1's half of the batched expert loop: experts
                    // [epHalf, E), ids rebased by -epHalf and the three weight
                    // pointers moved to the same row base the token-major split
                    // uses.  With the device front on, the peer receives the
                    // activation from card 0's hc_mix buffer with a peer copy
                    // (cudaMemcpyPeerAsync, so NVLink carries it) and gathers
                    // its rows on device; with the host front both cards read
                    // mixAll.
                    bool hasHi = false;
                    for (uint32_t e = epHalf; e < E; ++e) {
                        if (start[e] != start[e + 1]) {
                            hasHi = true;
                            break;
                        }
                    }
                    std::vector<float> accLo(static_cast<size_t>(N) * H, 0.0f);
                    std::vector<float> accHi(static_cast<size_t>(N) * H, 0.0f);
                    std::string hiErr, loErr;
                    bool hiOk = true, loOk = true;
                    gpu::GPUModel *peer = Qwen4Peer::instance().model();
                    // The worker runs concurrently with card 0's loop, so it
                    // gets its own activation/token buffers.
                    std::vector<float> hiX(static_cast<size_t>(N) * H);
                    std::vector<uint32_t> hiTok(N, 0);
                    std::vector<float> hiWgt(N, 0.0f);
                    const uint8_t *gateBase = w.ffnGateExps.data.data();
                    const uint8_t *upBase = w.ffnUpExps.data.data();
                    const uint8_t *downBase = w.ffnDownExpsMoe.data.data();
                    const uint64_t gateOff =
                            static_cast<uint64_t>(epHalf) * FF * gateRowBytes;
                    const uint64_t upOff =
                            static_cast<uint64_t>(epHalf) * FF * upRowBytes;
                    const uint64_t downOff =
                            static_cast<uint64_t>(epHalf) * H * downRowBytes;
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
                        Qwen4Peer::instance().post([&] {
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
                            for (uint32_t e = epHalf; e < E; ++e) {
                                const uint32_t b = start[e], en = start[e + 1];
                                const uint32_t m = en - b;
                                if (m == 0) continue;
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
                                            gateBase + gateOff, upBase + upOff,
                                            gateRowBytes, w.ffnGateExps.cols,
                                            e - epHalf, FF,
                                            w.ffnDownExpsMoe.type,
                                            downBase + downOff, downRowBytes,
                                            w.ffnDownExpsMoe.cols, H, m,
                                            mixDevDst != nullptr ? nullptr
                                                                 : hiX.data(),
                                            mixDevDst, hiTok.data(),
                                            hiWgt.data(), hiErr)) {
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
                        });
                    }
                    // Card 0's half runs while the peer works.
                    const auto tbLo0 = std::chrono::steady_clock::now();
                    for (uint32_t e = 0; e < epHalf && loOk; ++e) {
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
                        // Debug check (TINYCODER_QWEN4_EP_CHECK=1): the split
                        // sum must equal the single-card loop over the full
                        // matrices with the original ids.  Once per process.
                        static const bool epCheck =
                                std::getenv("TINYCODER_QWEN4_EP_CHECK") != nullptr;
                        if (epCheck && (layer % 8u) == 0u) {
                            {
                                std::vector<float> accRef(
                                        static_cast<size_t>(N) * H, 0.0f);
                                std::vector<uint32_t> refTok(N, 0);
                                std::vector<float> refWgt(N, 0.0f);
                                std::string refErr;
                                bool refOk = qwen4GpuModel()->qwen4MoeAccReset(
                                        static_cast<uint32_t>(N), H, refErr);
                                for (uint32_t e = 0; e < E && refOk; ++e) {
                                    const uint32_t b = start[e],
                                                   en = start[e + 1];
                                    const uint32_t m = en - b;
                                    if (m == 0) continue;
                                    for (uint32_t i = 0; i < m; ++i) {
                                        const uint32_t ti =
                                                items[b + i].first;
                                        const uint32_t r =
                                                items[b + i].second;
                                        refTok[i] = ti;
                                        refWgt[i] = tokWeight[ti * K + r];
                                        if (devMix == nullptr) {
                                            std::memcpy(
                                                    groupX.data() +
                                                            static_cast<size_t>(i) *
                                                                    H,
                                                    mixAll.data() +
                                                            static_cast<size_t>(ti) *
                                                                    H,
                                                    H * sizeof(float));
                                        }
                                    }
                                    if (!qwen4GpuModel()->qwen4MoeExpert(
                                                w.ffnGateExps.type,
                                                w.ffnGateExps.data.data(),
                                                w.ffnUpExps.data.data(),
                                                gateRowBytes,
                                                w.ffnGateExps.cols, e, FF,
                                                w.ffnDownExpsMoe.type,
                                                w.ffnDownExpsMoe.data.data(),
                                                downRowBytes,
                                                w.ffnDownExpsMoe.cols, H, m,
                                                devMix != nullptr ? nullptr
                                                                  : groupX.data(),
                                                devMix, refTok.data(),
                                                refWgt.data(), refErr)) {
                                        refOk = false;
                                        break;
                                    }
                                }
                                if (refOk &&
                                    !qwen4GpuModel()->qwen4MoeAccDownload(
                                            accRef.data(),
                                            static_cast<uint32_t>(N), H,
                                            refErr)) {
                                    refOk = false;
                                }
                                if (refOk) {
                                    float maxAbs = 0.0f;
                                    for (size_t i = 0;
                                         i < static_cast<size_t>(N) * H; ++i) {
                                        const float d =
                                                std::fabs(moeAccAll[i] -
                                                          accRef[i]);
                                        if (d > maxAbs) maxAbs = d;
                                    }
                                    std::fprintf(
                                            stderr,
                                            "[qwen4] ep: batch full-result "
                                            "check layer=%u maxAbsDiff=%.3e\n",
                                            static_cast<unsigned>(layer),
                                            static_cast<double>(maxAbs));
                                } else {
                                    std::fprintf(stderr,
                                                 "[qwen4] ep: batch reference "
                                                 "failed: %s\n",
                                                 refErr.c_str());
                                }
                            }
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
                                    gerr)) {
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
                        break;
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
                if (!w.ffnGateInpShexp.empty()) {
                    if (!bmmDev(w.ffnGateInpShexp, mixAll.data(),
                                mixDevPtr, moeShexpG.data(), nTok, gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] batched shexp gate failed: %s\n",
                                     gerr.c_str());
                        gpuFailed = true;
                    }
                }
                bool ok = !gpuFailed &&
                          qwen4GpuModel()->gemmGrouped(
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
                    const uint32_t dsb = ggmlBlockSize(w.ffnDownShexp.type);
                    const uint64_t dpr =
                            (static_cast<uint64_t>(w.ffnDownShexp.cols) + dsb - 1) /
                            dsb;
                    const uint32_t dRowBytes = static_cast<uint32_t>(
                            dpr * ggmlTypeSize(w.ffnDownShexp.type));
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
                if (!ok) {
                    std::fprintf(stderr,
                                 "[qwen4] batched shared expert failed: %s\n",
                                 gerr.c_str());
                    gpuFailed = true;
                }
                if (gpuProf) bgGemmCalls += 3;
            }
            if (gpuProf) {
                bgMsShexp += std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - bgT3)
                                     .count();
            }
            if (gpuFailed) break;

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
                bgMsCombine += std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - bgT4)
                                       .count();
            }
            if (gpuFailed) break;
        }// layer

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
            std::string headErr;
            if (!hcMixBatch(qwen4OutputHcNorm, qwen4OutputHcDown,
                            qwen4OutputHcUp, headErr, true)) {
                std::fprintf(stderr,
                             "[qwen4] batched output mixer failed: %s\n",
                             headErr.c_str());
                gpuFailed = true;
            }
            if (!gpuFailed) {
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
        return true;
    }

#endif// USE_CUDA

}// namespace tinycoder
