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
 * The per-layer loop and the rest of the function live in
 * ModelForwardQwen4BatchLayers.hpp, included below at the loop section
 * boundary for the 2,000-line rule.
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
#include "Qwen4CombinedService.hpp"
#include "Qwen4Peer.hpp"
#include "gpu/Qwen4Attn.hpp"
#include "gpu/Qwen4Shexp.hpp"
#include "gpu/Qwen4Ple.hpp"
#include "gpu/Qwen4Router.hpp"
#include "ModelForwardQwen4PromptGraph.hpp"
#include "gpu/Qwen4GdnState.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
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
        auto &[dumpF32, dumpMix, hcCombineInto, mm, bmmDev, bmm, pleEmbedding,
               pleEmbeddingInto, gdnHeadStep] = fns;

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
        std::vector<float> betaAlphaPadAll(N * 4 * nVHeads, 0.0f);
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
        // Full-attention layers map to host K/V slots by layer/interval; the
        // device attention mirror is sized to cover every slot.
        uint32_t q4AttnSlots = 0u;
        for (uint32_t l = 0; l + 1 < nLayer; ++l) {
            if (!c.qwen4Recurrent(l)) {
                const uint32_t s = hostKvSlot(l);
                if (s + 1u > q4AttnSlots) q4AttnSlots = s + 1u;
            }
        }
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
        const bool hcMixProf =
                std::getenv("TINYCODER_QWEN4_HCMIX_PROF") != nullptr;
        double hcMixMs = 0.0;
        uint64_t hcMixCalls = 0;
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
                if (hcMixProf) cudaStreamSynchronize(gpu::currentStream());
                const auto hcMixT0 = std::chrono::steady_clock::now();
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
                if (hcMixProf) {
                    cudaStreamSynchronize(gpu::currentStream());
                    hcMixMs += std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() -
                                       hcMixT0)
                                       .count();
                    ++hcMixCalls;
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


        // The per-layer loop and the rest of this function are a separate
        // fragment so this file stays inside the 2,000-line rule.
#include "ModelForwardQwen4BatchLayers.hpp"

#endif// USE_CUDA

    }// namespace tinycoder
