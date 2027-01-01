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
 * TinyCoder -- qwen4exp token decode, CUDA-graph layer range
 *
 * The per-card token graph helper split out of ModelForwardQwen4.cpp for the
 * 2,000-line rule.  It is included inside forwardQwen4 after runFront/moeFfn,
 * so the token-loop locals and the layer helpers remain in scope.
 */
#ifdef USE_CUDA
// After the float Qwen4 router select, the card-1 token graph's per-replay
// overhead exceeds the host-launch time it saves (55.82 vs 55.59 tok/s off vs
// on in an A/B).  The two-card layer split therefore defaults off; the
// single-card path keeps its graph.  TINYCODER_QWEN4_GRAPH=1 re-enables it and
// =0 disables it on all paths.
const bool tokenGraphModeUnset = [] {
    return std::getenv("TINYCODER_QWEN4_GRAPH") == nullptr;
}();
const bool tokenGraphExplicitOn = [] {
    const char *e = std::getenv("TINYCODER_QWEN4_GRAPH");
    return e != nullptr && e[0] != '0';
}();
// A/B switch: the PLE-in-graph path currently fails its host-synchronizing PLE
// tail capture on card 0.  Set to 0 to capture only the post-PLE range and run
// the PLE layer eagerly, as the previous graph did.
const bool pleTokenGraphEnabled = [] {
    const char *e = std::getenv("TINYCODER_QWEN4_PLE_TOKEN_GRAPH");
    return e == nullptr || e[0] != '0';
}();
// The graph is verified only without speculation (the host GDN snapshot for
// speculative rollback is not graph-safe).  Qwen4 speculation is currently
// disabled entirely; the env guard is kept so a re-enabled spec path cannot
// capture the graph until that snapshot is fixed.
const bool specRequested = [] {
    const char *s = std::getenv("TINYCODER_SPEC");
    if (s != nullptr && s[0] != '\0' && s[0] != '0') return true;
    const char *d = std::getenv("TINYCODER_SPEC_DRAFTER");
    if (d == nullptr) return false;
    const std::string drafter(d);
    return drafter == "mtp" || drafter == "2";
}();
const bool tokenGraphAllowed =
        (tokenGraphExplicitOn ||
         (tokenGraphModeUnset &&
          !(tokenPeerReady && tokenLayerSplit))) &&
        tokenDevFront && !qw4Trace &&
        qw4Dump.empty() && !gpuProf &&
        !(tokenPeerReady && !tokenLayerSplit) &&
        !combinedTokenSplit &&
        !specRequested &&
        std::getenv("TINYCODER_QWEN4_ROUTE_HASH") == nullptr &&
        std::getenv("TINYCODER_QWEN4_ROUTE_GAP") == nullptr;
auto setGraphPos = [&](uint32_t curPos) -> bool {
    if (gQ4TokenGraph.posDev == nullptr) {
        if (cudaMalloc(
                    reinterpret_cast<void **>(
                            &gQ4TokenGraph.posDev),
                    sizeof(uint32_t)) != cudaSuccess) {
            return false;
        }
    }
    return cudaMemcpyAsync(
                   gQ4TokenGraph.posDev, &curPos,
                   sizeof(uint32_t), cudaMemcpyHostToDevice,
                   gpu::currentStream()) == cudaSuccess;
};
auto syncGraphHostKv = [&](uint32_t begin,
                           uint32_t end) -> bool {
    const uint32_t maxSeq = c.maxSeqLen;
    const uint32_t rowFloats = nKVHeads * headDim;
    for (uint32_t l = begin; l < end; ++l) {
        if (c.qwen4Recurrent(l)) continue;
        const uint32_t slot = hostKvSlot(l);
        float *kc = kvCache_.k.data() +
                    static_cast<size_t>(slot) * maxSeq *
                            rowFloats;
        float *vc = kvCache_.v.data() +
                    static_cast<size_t>(slot) * maxSeq *
                            rowFloats;
        std::string kerr;
        if (!gpu::qwen4AttnSyncHostKv(
                    slot, static_cast<uint32_t>(pos), 1u, kc,
                    vc, kerr)) {
            std::fprintf(stderr,
                         "[qwen4] token graph KV sync failed: "
                         "%s\n",
                         kerr.c_str());
            gpuFailed = true;
            return false;
        }
    }
    return true;
};
#endif
#ifndef USE_CUDA
// runTokenLayers below reads the PLE graph switch in its graphMode branch.  A
// CPU-only build can never enter graph mode, but the name must still exist for
// the lambda to compile; without this ENABLE_CUDA=OFF fails on this line.
const bool pleTokenGraphEnabled = false;
#endif

auto runTokenLayers = [&](uint32_t begin, uint32_t end,
                          bool graphMode) -> bool {
#ifdef USE_CUDA
    struct Q4TokenGpuScope {
        bool on;
        explicit Q4TokenGpuScope(bool enable) : on(enable) {
            if (on) qwen4GpuModel()->qwen4TokenGpuBegin();
        }
        ~Q4TokenGpuScope() {
            if (on) qwen4GpuModel()->qwen4TokenGpuEnd();
        }
    };
    Q4TokenGpuScope tokenProf(gpuProf);
#endif
    for (uint32_t layer = begin; layer < end; ++layer) {
        const LayerWeights &w = layers_[layer];
        if (graphMode) {
            if (!tokenDevFront ||
                (layer == c.pleLayer && !pleTokenGraphEnabled) ||
                !qw4Dump.empty() || qw4Trace || gpuProf ||
                !canUseDeviceFfn(layer, w)) {
                return false;
            }
            if (!c.qwen4Recurrent(layer) &&
                !(headDim == 256u && tokenAttnSlots > 0u)) {
                return false;
            }
        }
        TokenCtx tc{res.data(), mix.data(), inject.data(),
                    blockOut.data(), pos, tok, ti};
        runFront(layer, tc, graphMode);
        if (gpuFailed) return false;
        if (graphMode && layer == c.pleLayer && !tokenPleDev) return false;
        const bool ffnDev = tc.ffnDev;
        if (!moeFfn(w, mix.data(), ffnOut.data(), layer, pos,
                    ffnDev)) {
            gpuFailed = true;
            return false;
        }
        if (gpuFailed) return false;
#ifdef USE_CUDA
        if (ffnDev) {
            std::string cerr;
            if (!qwen4GpuModel()->qwen4FrontCombine(
                        1, hc, H, nullptr, cerr,
                        qwen4GpuModel()->qwen4MoeAccDevPtr())) {
                std::fprintf(stderr,
                             "[qwen4] token device FFN combine "
                             "failed: %s\n",
                             cerr.c_str());
                gpuFailed = true;
                return false;
            }
        } else if (tokenDevFront) {
            std::string cerr;
            if (!qwen4GpuModel()->qwen4FrontCombine(
                        1, hc, H, ffnOut.data(), cerr)) {
                std::fprintf(stderr,
                             "[qwen4] token host FFN combine "
                             "failed: %s\n",
                             cerr.c_str());
                gpuFailed = true;
                return false;
            }
        } else
#endif
        {
            hcCombine(ffnOut.data(), inject.data());
        }
        if (!graphMode) {
            if (qw4Trace &&
                (layer < 3 || layer == nLayer - 2)) {
                std::fprintf(stderr,
                             "[qw4] L%u moe rms=%.6f\n", layer,
                             l2(ffnOut.data(), ffnOut.size()));
            }
            if (layer == 0 && ti == 0) {
                dumpF32("ffn_out-0", ffnOut.data(), H);
                dumpF32("hc_combine-0", res.data(), hcDim);
            }
            if (!qw4Dump.empty()) {
                std::memcpy(qw4Dump[layer].data() + ti * hcDim,
                            res.data(),
                            hcDim * sizeof(float));
            }
        }
    }
    return true;
};
#ifdef USE_CUDA
auto gdnRangeMasks = [&](uint32_t graphBegin,
                         uint32_t graphEnd, uint64_t &gdnMaskOut,
                         uint64_t &convMaskOut) -> bool {
    gdnMaskOut = 0;
    convMaskOut = 0;
    if (graphEnd - graphBegin > 64u) return false;
    for (uint32_t l = graphBegin; l < graphEnd; ++l) {
        if (!c.qwen4Recurrent(l)) continue;
        uint32_t convIn = 0;
        bool current = false;
        std::string gerr;
        if (!gpu::qwen4GdnStateConvIn(l, convIn, gerr) ||
            !gpu::qwen4GdnStateCurrent(l, current, gerr) ||
            !current) {
            std::fprintf(
                    stderr,
                    "[qwen4] token graph GDN state not current "
                    "for layer %u: %s\n",
                    l, gerr.c_str());
            return false;
        }
        const uint64_t bit = 1ull << (l - graphBegin);
        gdnMaskOut |= bit;
        if (convIn != 0u) convMaskOut |= bit;
    }
    return true;
};
auto setGdnRangeMask = [&](uint32_t graphBegin,
                           uint32_t graphEnd,
                           uint64_t mask) -> bool {
    bool ok = true;
    for (uint32_t l = graphBegin; l < graphEnd; ++l) {
        if (!c.qwen4Recurrent(l)) continue;
        const uint32_t want = static_cast<uint32_t>(
                (mask >> (l - graphBegin)) & 1u);
        std::string gerr;
        if (!gpu::qwen4GdnStateSetConvIn(l, want, gerr)) {
            std::fprintf(
                    stderr,
                    "[qwen4] token graph GDN parity set "
                    "failed: %s\n",
                    gerr.c_str());
            ok = false;
        }
    }
    return ok;
};
// Capture assumes the warm token made every graph-range weight and scratch
// buffer resident.  An allocation or blocking copy attempted inside capture
// makes CUDA end capture with an error; the caller falls back to eager layers
// and retries only a limited number of times.  There is no separate preflight.
auto captureGraphVariant = [&](uint32_t graphBegin,
                               uint32_t graphEnd,
                               cudaGraphExec_t &execOut)
        -> bool {
    if (!setGraphPos(static_cast<uint32_t>(pos))) {
        return false;
    }
    const bool savedFailed = gpuFailed;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(
                gpu::currentStream(),
                cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        return false;
    }
    const bool layersOk =
            runTokenLayers(graphBegin, graphEnd, true);
    const cudaError_t captureError = cudaStreamEndCapture(
            gpu::currentStream(), &graph);
    if (!layersOk || captureError != cudaSuccess ||
        graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        gpuFailed = savedFailed;
        return false;
    }
    size_t nNodes = 0;
    cudaGraphGetNodes(graph, nullptr, &nNodes);
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr,
                             0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        gpuFailed = savedFailed;
        return false;
    }
    cudaGraphDestroy(graph);
    execOut = exec;
    std::fprintf(
            stderr,
            "[qwen4] token CUDA graph captured %zu nodes for "
            "layers [%u,%u)\n",
            nNodes, graphBegin, graphEnd);
    return true;
};
auto captureGraphPair = [&](uint32_t graphBegin,
                            uint32_t graphEnd,
                            uint64_t &baselineMaskOut,
                            uint64_t &gdnMaskOut,
                            cudaGraphExec_t &execA,
                            cudaGraphExec_t &execB) -> bool {
    if (!gdnRangeMasks(graphBegin, graphEnd, gdnMaskOut,
                       baselineMaskOut)) {
        return false;
    }
    if (!captureGraphVariant(graphBegin, graphEnd, execA)) {
        return false;
    }
    const uint64_t complement =
            baselineMaskOut ^ gdnMaskOut;
    if (!setGdnRangeMask(graphBegin, graphEnd, complement)) {
        if (!setGdnRangeMask(graphBegin, graphEnd,
                             baselineMaskOut)) {
            gpuFailed = true;
        }
        if (execA != nullptr) {
            cudaGraphExecDestroy(execA);
            execA = nullptr;
        }
        return false;
    }
    const bool secondOk =
            captureGraphVariant(graphBegin, graphEnd, execB);
    const bool restored = setGdnRangeMask(
            graphBegin, graphEnd, baselineMaskOut);
    if (!secondOk) {
        if (execB != nullptr) {
            cudaGraphExecDestroy(execB);
            execB = nullptr;
        }
        if (execA != nullptr) {
            cudaGraphExecDestroy(execA);
            execA = nullptr;
        }
        return false;
    }
    if (!restored) {
        if (execB != nullptr) {
            cudaGraphExecDestroy(execB);
            execB = nullptr;
        }
        if (execA != nullptr) {
            cudaGraphExecDestroy(execA);
            execA = nullptr;
        }
        gpuFailed = true;
        return false;
    }
    return true;
};
auto launchGraphVariant = [&](uint32_t variant,
                              uint32_t graphBegin,
                              uint32_t graphEnd) -> bool {
    const uint64_t usedMask =
            variant == 0u
                    ? gQ4TokenGraph.baselineConvMask
                    : (gQ4TokenGraph.baselineConvMask ^
                       gQ4TokenGraph.gdnMask);
    if (!setGraphPos(static_cast<uint32_t>(pos))) {
        gQ4TokenGraph.failed = true;
        q4TokenGraphDropExec();
        return runTokenLayers(graphBegin, graphEnd, false);
    }
    if (cudaGraphLaunch(gQ4TokenGraph.exec[variant],
                        gpu::currentStream()) !=
        cudaSuccess) {
        std::fprintf(
                stderr,
                "[qwen4] token CUDA graph launch failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        gQ4TokenGraph.failed = true;
        q4TokenGraphDropExec();
        gpu::qwen4TokenRuntimePoison();
        // A failed launch may have advanced part of the device
        // state, so this failure is fail-closed.
        return false;
    }
    const uint64_t nextMask =
            usedMask ^ gQ4TokenGraph.gdnMask;
    if (!setGdnRangeMask(graphBegin, graphEnd, nextMask)) {
        gQ4TokenGraph.failed = true;
        q4TokenGraphDropExec();
        gpu::qwen4TokenRuntimePoison();
        gpuFailed = true;
        return false;
    }
    if (!syncGraphHostKv(graphBegin, graphEnd)) {
        gpu::qwen4TokenRuntimePoison();
        return false;
    }
    return true;
};
auto runCardRange = [&](uint32_t begin, uint32_t end,
                        bool allowGraph) -> bool {
    if (begin >= end) return true;
#ifdef USE_CUDA
    if (pleTokenGraphEnabled && allowGraph && tokenDevFront &&
        c.pleLayer >= begin && c.pleLayer < end) {
        pleEmbedding(static_cast<int64_t>(pos), tok);
        float *embDev = nullptr;
        std::string perr;
        if (!gpu::qwen4PleEmbDev(pleWidth, &embDev, perr) ||
            cudaMemcpyAsync(embDev, pleEmb.data(),
                            static_cast<size_t>(pleWidth) * sizeof(float),
                            cudaMemcpyHostToDevice,
                            gpu::currentStream()) != cudaSuccess) {
            std::fprintf(stderr, "[qwen4] token PLE embedding upload failed\n");
            gpuFailed = true;
            return false;
        }
    }
#endif
    if (!tokenDevFront) {
        // The host fallback advances the host GDN state and the
        // host K/V cache.  Drop the device graph and its frozen
        // GDN buffers so a later device pass must re-upload the
        // current host state before it captures again.
        q4TokenGraphReset();
        gpu::qwen4GdnStateRelease();
        return runTokenLayers(begin, end, false);
    }
    if (!allowGraph) return runTokenLayers(begin, end, false);
    uint32_t graphBegin = begin;
    if (!pleTokenGraphEnabled && c.pleLayer >= begin &&
        c.pleLayer < end) {
        graphBegin = c.pleLayer + 1u;
    }
    if (graphBegin >= end) {
        return runTokenLayers(begin, end, false);
    }
    gpu::GPUModel *model = qwen4GpuModel();
    const void *owner = this;
    const uint64_t modelGeneration =
            gQ4TokenModelGeneration.load(std::memory_order_acquire);
    const uint64_t epoch = model->qwen4FrontEpoch();
    const uint64_t scratchSig = model->qwen4GraphScratchSignature();
    if (gQ4TokenGraph.model != model ||
        gQ4TokenGraph.owner != owner ||
        gQ4TokenGraph.modelGeneration != modelGeneration ||
        gQ4TokenGraph.begin != graphBegin ||
        gQ4TokenGraph.end != end ||
        gQ4TokenGraph.frontEpoch != epoch ||
        gQ4TokenGraph.q4GraphScratchSignature != scratchSig) {
        q4TokenGraphReset();
        gQ4TokenGraph.model = model;
        gQ4TokenGraph.owner = owner;
        gQ4TokenGraph.modelGeneration = modelGeneration;
        gQ4TokenGraph.begin = graphBegin;
        gQ4TokenGraph.end = end;
        gQ4TokenGraph.frontEpoch = epoch;
        gQ4TokenGraph.q4GraphScratchSignature = scratchSig;
    }
    if (gQ4TokenGraph.failed) {
        return runTokenLayers(begin, end, false);
    }
    if (graphBegin > begin) {
        if (!runTokenLayers(begin, graphBegin, false)) {
            return false;
        }
    }
    const bool graphBuilt =
            gQ4TokenGraph.exec[0] != nullptr ||
            gQ4TokenGraph.exec[1] != nullptr;
    if (graphBuilt) {
        uint64_t gdnMaskNow = 0;
        uint64_t convMaskNow = 0;
        if (!gdnRangeMasks(graphBegin, end, gdnMaskNow,
                           convMaskNow) ||
            gdnMaskNow != gQ4TokenGraph.gdnMask) {
            q4TokenGraphReset();
            return runTokenLayers(graphBegin, end, false);
        }
        uint32_t variant = 3u;
        if (convMaskNow ==
            gQ4TokenGraph.baselineConvMask) {
            variant = 0u;
        } else if (convMaskNow ==
                   (gQ4TokenGraph.baselineConvMask ^
                    gQ4TokenGraph.gdnMask)) {
            variant = 1u;
        }
        if (variant == 3u) {
            // A batch or state reload moved the host GDN
            // parity outside the captured pair.  Re-warm and
            // capture again rather than replay a wrong buffer.
            q4TokenGraphReset();
            return runTokenLayers(graphBegin, end, false);
        }
        return launchGraphVariant(variant, graphBegin, end);
    }
    if (!gQ4TokenGraph.warm) {
        gQ4TokenGraph.warm = true;
        return runTokenLayers(graphBegin, end, false);
    }
    // Capture assumes the warm token made every graph-range weight and scratch
    // buffer resident.  When the resident-cache budget cannot hold all of a
    // layer's expert slices (the 8 GB and 11 GB cards), the graph-mode run
    // refuses on that layer and the old path printed a generic "capture
    // failed" every run.  Check first and say what actually happened.
    for (uint32_t l = graphBegin; l < end; ++l) {
        if (!canUseDeviceFfn(l, layers_[l])) {
            gQ4TokenGraph.failed = true;
            static std::atomic<bool> reportedGraphNotReady{false};
            if (!reportedGraphNotReady.exchange(true)) {
                std::fprintf(
                        stderr,
                        "[qwen4] token CUDA graph disabled: layer %u expert "
                        "slices are not all resident under the cache budget; "
                        "using eager layers\n",
                        l);
            }
            return runTokenLayers(graphBegin, end, false);
        }
    }
    if (qwen4GpuHeadRequested() && !gpu::qwen4GpuHeadPrepared()) {
        // The head is enabled but has not completed a read on this model yet;
        // keep warming eagerly instead of capturing over a head that may still
        // allocate its stream-cache/scratch entries on the next token.
        return runTokenLayers(graphBegin, end, false);
    }
    uint64_t baselineMask = 0;
    uint64_t gdnMask = 0;
    cudaGraphExec_t execA = nullptr;
    cudaGraphExec_t execB = nullptr;
    if (!captureGraphPair(graphBegin, end, baselineMask,
                          gdnMask, execA, execB)) {
        if (gpuFailed) return false;
        ++gQ4TokenGraph.captureFailures;
        gQ4TokenGraph.warm = false;
        gQ4TokenGraph.failed =
                gQ4TokenGraph.captureFailures >= 3u;
        static std::atomic<bool> reportedGraphCaptureFailure{false};
        if (!reportedGraphCaptureFailure.exchange(true)) {
            std::fprintf(
                    stderr,
                    "[qwen4] token CUDA graph capture failed; "
                    "using eager layers\n");
        }
        return runTokenLayers(graphBegin, end, false);
    }
    gQ4TokenGraph.captureFailures = 0;
    gQ4TokenGraph.exec[0] = execA;
    gQ4TokenGraph.exec[1] = execB;
    gQ4TokenGraph.baselineConvMask = baselineMask;
    gQ4TokenGraph.gdnMask = gdnMask;
    return launchGraphVariant(0u, graphBegin, end);
};
if (!runCardRange(
            0u,
            tokenLayerSplit ? tokenLayerSplitAt
                            : nLayer - 1u,
            tokenGraphAllowed)) {
    gpuFailed = true;
}
#else
// CPU-only build: no CUDA graph and no layer split, run every layer eagerly.
if (!runTokenLayers(0u, nLayer - 1u, false)) {
    gpuFailed = true;
}
#endif
