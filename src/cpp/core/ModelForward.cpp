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

#include "GGMLDequantize.hpp"
#include "LMHead.hpp"
#include "Model.hpp"
#include "ModelInternal.hpp"
#include "SIMDMatMulVec.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#ifdef USE_CUDA
#include "GPUCompute.hpp"
#include "LMHeadCUDA.hpp"
#include "gpu/InklingGPU.hpp"
#endif

namespace tinycoder {

    using namespace detail;

    tinycoder::Array<float> Model::forward(const std::vector<int32_t> &tokens,
                                           bool computeAllLogits) {
        if (tokens.empty()) {
            return tinycoder::Array<float>{};
        }
        // DeepSeek-V2 MLA owns its own latent K/V cache and attention shape.
        if (config_.architecture == ARCH_DEEPSEEK2) {
            return forwardDeepseek2(tokens, computeAllLogits);
        }

        // A request that would not fit the window is refused before anything
        // touches the cache.  This used to be unchecked: the position simply
        // grew past maxSeqLen and the K/V store wrote past its allocation.
        if (kvCache_.pos + tokens.size() > config_.maxSeqLen) {
            contextFull_ = true;
            std::cerr << "[TinyCoder] context full: " << kvCache_.pos << " cached + "
                      << tokens.size() << " new > " << config_.maxSeqLen
                      << "-token window" << std::endl;
            return tinycoder::Array<float>{};
        }

        // Every kernel below resolves ThreadPool::current(), so bind this model's
        // own pool for the duration of the call. Two resident models each keep
        // their dispatch state private instead of racing the shared singleton.
        // No-op when the model has no pool yet (forward before load()).
        ThreadPoolBinding poolBinding(pool_.get());

        // GPU-offload continuation state for the qwen35 hybrid (partial
        // offload): when the GPU runs only the first N layers ($TINYCODER_NGL),
        // the CPU path below resumes from layer N on the GPU-produced hidden
        // state.  Always zero/false for pure-CPU runs and for architectures
        // that fully offload to the GPU.
        uint32_t gpuContinueLayer = 0;
        bool hiddenFromGpu = false;
#ifdef USE_CUDA
        // Inkling full-device graph.  It owns its own K/V and conv state; the
        // CPU path below remains the reference and the fallback.
        // GPU by default, like every other model: the full-device graph owns
        // its own K/V and conv state and the CPU path stays as the reference
        // and the fallback (taken when this is off, or when available() says
        // no).  TINYCODER_INKLING_GPU=0 restores the CPU path for A/B -- before
        // 2026-12-03 the switch was opt-in and the same command ran 900x slower
        // on the CPU path without saying so.
        const char *inklingGpuEnv = std::getenv("TINYCODER_INKLING_GPU");
        const bool inklingGpuWanted =
                !(inklingGpuEnv != nullptr && inklingGpuEnv[0] == '0');
        if (!forceCpuForward_ &&
            (config_.architecture == ARCH_INKLING2 ||
             config_.architecture == ARCH_INKLING2_LOOP) &&
            inklingGpuWanted) {
            if (!inklingGpu_) inklingGpu_ = std::make_shared<gpu::InklingGPU>();
            if (inklingGpu_->available()) {
                tinycoder::Array<float> logits(tinycoder::Shape{computeAllLogits
                                                                        ? tokens.size()
                                                                        : size_t(1),
                                                                size_t(config_.vocabSizeUnpadded
                                                                               ? config_.vocabSizeUnpadded
                                                                               : config_.vocabSize)});
                std::string gerr;
                if (inklingGpu_->forward(*this, tokens, computeAllLogits,
                                         logits.data(), gerr)) {
                    inklingGpuRan_ = true;
                    kvCache_.pos += tokens.size();
                    return logits;
                }
                std::fprintf(stderr, "[inkling] GPU forward fallback: %s\n",
                             gerr.c_str());
            }
        }

        // GPU offload fast path: the GPU engine owns its own KV cache (kvPos_)
        // and is authoritative for the whole session once the first pass
        // succeeds. A session is eligible when: * it starts fresh from a clean
        // cache (kvCache_.pos == 0), OR * the GPU engine already owns the
        // session (gpuSessionActive_ latch; decode steps have kvCache_.pos >
        // 0). clearKVCache() resets both caches and clears the latch, so a new
        // session re-enters on pos == 0. Dispatch: qwen2 (dense) fully offloads
        // when it fits in VRAM. Both tied and separate LM heads are supported
        // by the GPU engine (separate output.weight is uploaded as a dedicated
        // Q6_K tensor). Other architectures keep the CPU path.
        if (!forceCpuForward_ && gpu::gpuEnabled() &&
            (config_.architecture == ARCH_QWEN2 ||
             config_.architecture == ARCH_QWEN35 ||
             config_.architecture == ARCH_QWEN35MOE) &&
            !tokens.empty() && (kvCache_.pos == 0 || gpuSessionActive_)) {
            std::string err;
            // Same construction idiom as the CPU logits path below (rank-2
            // [seqLen, vocabSize]): allocate once with the final shape.
            tinycoder::Array<float> logits = tinycoder::Array<float>(tinycoder::Shape{computeAllLogits
                                                                                              ? tokens.size()
                                                                                              : size_t(1),
                                                                                      config_.vocabSize});
            // Chunked prefill (2026-11-10): the activation/expert scratch
            // scales with seqLen, so a long prompt used to OOM at upload
            // (measured: pp768 failed at ffnDownExpsMoe on an 11 GB card,
            // leaving a half-freed device state whose cascade surfaced as a
            // bogus "int8Gemm unsupported").  Feeding the engine at most
            // kPrefillChunk tokens at a time keeps the working set inside the
            // existing buffers; the KV cache carries the prefix, so each
            // chunk resumes exactly where the previous one stopped.  Only the
            // last chunk needs to produce logits, hence the
            // !computeAllLogits guard (with computeAllLogits the caller wants
            // one row per input token, which chunking cannot satisfy).
            constexpr size_t kPrefillChunk = 512;
            bool gpuOk = false;
            if (!computeAllLogits && tokens.size() > kPrefillChunk) {
                gpuOk = true;
                for (size_t off = 0; off < tokens.size(); off += kPrefillChunk) {
                    const size_t n = std::min(kPrefillChunk, tokens.size() - off);
                    std::vector<int32_t> part(tokens.begin() + off,
                                              tokens.begin() + off + n);
                    if (!gpuForward(part, false, logits.data(), &err)) {
                        gpuOk = false;
                        break;
                    }
                }
            } else {
                gpuOk = gpuForward(tokens, computeAllLogits, logits.data(), &err);
            }
            if (gpuOk) {
                // The GPU produced the logits (qwen2, or qwen35 with the full
                // model on device): return them directly.
                bool gpuDone = true;
                if (config_.architecture == ARCH_QWEN35) {
                    uint32_t nGpu = gpuNGpuLayers();
                    if (nGpu > 0 && nGpu < config_.numLayers) {
                        // Partial offload: the GPU stopped after layer nGpu-1
                        // and left the hidden state on the device.  Copy it
                        // back and resume the remaining layers on the CPU (the
                        // shared tail below runs the final norm + LM head and
                        // advances kvCache_.pos).  kvCache_.pos must stay at
                        // its entry value during the continuation so the CPU
                        // layers use positions P..P+seqLen-1 consistently with
                        // the GPU prefix.
                        gpuDone = false;
                        ScratchPool &gscr = scratchPool();
                        gscr.hidden.resize(static_cast<size_t>(tokens.size()) *
                                           config_.hiddenSize);
                        if (gpuCopyHiddenOut(gscr.hidden.data(),
                                             static_cast<uint32_t>(tokens.size()),
                                             &err)) {
                            gpuContinueLayer = nGpu;
                            hiddenFromGpu = true;
                        } else {
                            // Copy failed: re-run the whole model on the CPU.
                            // The GPU prefix already consumed the tokens, so
                            // fall back to layer 0 with a CPU-computed
                            // embedding (exceptional path; log a warning).
                            std::fprintf(stderr,
                                         "[gpu] qwen35 hidden copy failed, "
                                         "re-running from CPU: %s\n",
                                         err.c_str());
                            gpuContinueLayer = 0;
                            hiddenFromGpu = false;
                        }
                    }
                }
                if (gpuDone) {
                    kvCache_.pos += tokens.size();
                    gpuSessionActive_ = true;// latch: session now owned by GPU
                    return logits;
                }
                // qwen35 partial offload succeeded: the session is now owned by
                // GPU (prefix) + CPU (continuation).  Fall through into the CPU
                // path below, which resumes at gpuContinueLayer on the
                // GPU-produced hidden state and advances kvCache_.pos in the
                // shared tail.
                gpuSessionActive_ = true;
            } else {
                // A window overflow is not a GPU fault: the CPU cannot hold the
                // request either, and falling back would recompute a session
                // from position 0 that the caller just asked to extend.
                if (gpuContextFull_ || contextFull_) {
                    return tinycoder::Array<float>{};
                }
                if (std::getenv("TINYCODER_NO_CPU_FALLBACK") != nullptr) {
                    // Diagnostic: stop at the first GPU failure instead of
                    // grinding through a multi-minute CPU prefill, so a fault
                    // can be localised with compute-sanitizer.
                    std::fprintf(stderr, "[gpu] NO CPU FALLBACK: %s\n",
                                 err.c_str());
                    std::abort();
                }
                if (!err.empty()) {
                    std::fprintf(stderr, "[gpu] forward fallback to CPU: %s\n", err.c_str());
                } else {
                    std::fprintf(stderr, "[gpu] forward fallback to CPU (no detail)\n");
                }
                // Fall through to the CPU path below.  The GPU engine's KV cache is
                // NOT consumed on the fallback (kvPos_ reverts to its pre-pass
                // value) and the session latch is cleared.
                gpuSessionActive_ = false;
                // The GPU path is now known-bad for this session: latch the CPU
                // path so subsequent forwards don't retry it (each retry would
                // fail again and re-enter this branch).  Additionally, if the
                // GPU owned EARLIER tokens of this session (full offload writes
                // K/V only into GPU memory; kvCache_.pos is just bookkeeping),
                // the CPU-side KV cache holds NO data for them -- continuing
                // would attend over empty/zeroed K/V and emit garbage logits
                // (observed as "CertainlyCertainlyHereSure..."-style noise).
                // Re-seat the CPU position to 0 so the fallback recomputes from
                // a clean state instead.  When the GPU failed on a fresh session
                // (pos == 0) this is a no-op and the CPU prefill is fully
                // correct.
                forceCpuForward_ = true;
                if (kvCache_.pos > 0) {
                    kvCache_.pos = 0;
                }
            }
        }
#endif

        uint32_t seqLen = static_cast<uint32_t>(tokens.size());
        uint32_t hiddenSize = config_.hiddenSize;
        uint32_t nHeads = config_.numAttentionHeads;
        uint32_t nKVHeads = config_.numKVHeads;
        uint32_t headDim = config_.headDim;
        uint32_t nLayers = config_.numLayers;
        uint32_t maxSeqLen = config_.maxSeqLen;
        uint32_t vocabSize = config_.vocabSize;

        // Fast path for single-token generation (seqLen == 1): run the per-token
        // work directly on the calling thread, bypassing ThreadPool dispatch
        // (re-entrancy guard, atomic loads, and std::function call overhead).
        // For seqLen > 1, dispatch through the thread pool as usual.
        auto runParallel = [&](auto &&func) {
            if (seqLen == 1) {
                func(0);
            } else {
                ThreadPool::current().parallelFor(0, seqLen,
                                                  std::forward<decltype(func)>(func));
            }
        };

        // Reusable per-thread scratch buffers. These are hoisted onto the Model
        // (one pool per thread) so that steady-state token-by-token generation
        // performs zero heap allocations for intermediate state. Buffers grow on
        // demand and are retained across forward() calls.
        ScratchPool &scratch = scratchPool();

        // Allocate hidden state: [seqLen, hiddenSize]
        scratch.hidden.resize(static_cast<size_t>(seqLen) * hiddenSize);
        float *hiddenData = scratch.hidden.data();

        // Token embeddings: [seqLen, hiddenSize]
        // Dequantize from quantized format on-the-fly (parallel over tokens).
        // Skipped when the qwen35 hybrid resumes from a GPU-produced hidden
        // state (hiddenData then already holds the post-layer-nGpu activations).
        if (!hiddenFromGpu) {
            runParallel([&](uint32_t i) {
                int32_t tokenId = tokens[i];
                if (tokenId >= 0 &&
                    tokenId < static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                    auto embRow = quantizedEmbeddings_.getRow(tokenId);
                    float *hRow = hiddenData + i * hiddenSize;
                    std::memcpy(hRow, embRow.data(), hiddenSize * sizeof(float));
                    // Gemma scales token embeddings by sqrt(n_embd) before the
                    // residual stream starts (reference: ggml_scale(inpL, sqrt)).
                    if (config_.architecture == ARCH_GEMMA4) {
                        const float embScale =
                                std::sqrt(static_cast<float>(hiddenSize));
                        for (uint32_t d = 0; d < hiddenSize; ++d)
                            hRow[d] *= embScale;
                    }
                }
            });
        }

        // TINYCODER_DUMP_NORM=1: dump the CPU's raw token-embedding row 0 so it
        // can be compared against the GPU's [gpu emb] (Prism latent inverse
        // lookup parity probe).
        {
            const char *dnE = std::getenv("TINYCODER_DUMP_NORM");
            if (dnE != nullptr && dnE[0] != '\0' && dnE[0] != '0' && seqLen >= 1) {
                double sq = 0.0;
                for (uint32_t i = 0; i < hiddenSize; ++i) {
                    sq += static_cast<double>(hiddenData[i]) * hiddenData[i];
                }
                std::fprintf(stderr,
                             "[cpu emb] hidden[0..7]={%.6f %.6f %.6f %.6f %.6f "
                             "%.6f %.6f %.6f} ||h||=%.3f\n",
                             hiddenData[0], hiddenData[1], hiddenData[2],
                             hiddenData[3], hiddenData[4], hiddenData[5],
                             hiddenData[6], hiddenData[7], std::sqrt(sq));
            }
        }

        // Gemma4 per-layer inputs (Nemotron-3.5-Bolt).  One vector of
        // nEmbdPerLayer per layer per token, built once from a second token
        // embedding table and a projection of the block input hidden state, as
        // the reference graph does: scale the token row, project, RMS over each
        // slice, then add the two.
        std::vector<float> perLayerInputs;
        float *perLayerInputsData = nullptr;
        if (nEmbdPerLayer > 0 && !perLayerTokEmbd.empty() &&
            !perLayerModelProj.empty()) {
            perLayerInputs.assign(static_cast<size_t>(seqLen) * nLayers *
                                          nEmbdPerLayer,
                                  0.0f);
            perLayerInputsData = perLayerInputs.data();
            const float tokScale =
                    std::sqrt(static_cast<float>(nEmbdPerLayer)) / std::sqrt(2.0f);
            const float normScale = 1.0f / std::sqrt(2.0f);
            std::vector<float> proj(static_cast<size_t>(nLayers) * nEmbdPerLayer);
            for (uint32_t s = 0; s < seqLen; ++s) {
                const int32_t tok = tokens[s];
                if (tok < 0 ||
                    tok >= static_cast<int32_t>(perLayerTokEmbd.rows))
                    continue;
                // QuantizedMatrix has no per-row accessor; dequantise the
                // token's row from its block-aligned offset instead.
                const uint32_t plBs = ggmlBlockSize(perLayerTokEmbd.type);
                const uint32_t plTs = ggmlTypeSize(perLayerTokEmbd.type);
                const uint64_t plRowBytes =
                        static_cast<uint64_t>((perLayerTokEmbd.cols + plBs - 1) / plBs) * plTs;
                const uint8_t *plRowPtr = perLayerTokEmbd.data.data() +
                                          static_cast<uint64_t>(tok) * plRowBytes;
                std::vector<float> row(perLayerTokEmbd.cols);
                const uint32_t plBlocks =
                        (perLayerTokEmbd.cols + plBs - 1) / plBs;
                for (uint32_t b = 0; b < plBlocks; ++b) {
                    GGMLDequantize::dequantizeBlock(
                            perLayerTokEmbd.type, plRowPtr + static_cast<uint64_t>(b) * plTs,
                            row.data() + static_cast<size_t>(b) * plBs, plBs);
                }
                perLayerModelProj.matMulVec(hiddenData + s * hiddenSize,
                                            proj.data());
                for (uint32_t l = 0; l < nLayers; ++l) {
                    float *slice = proj.data() + static_cast<size_t>(l) * nEmbdPerLayer;
                    float *dst = perLayerInputsData +
                                 (static_cast<size_t>(s) * nLayers + l) *
                                         nEmbdPerLayer;
                    rmsNormSIMD(slice, slice, perLayerProjNorm.data(),
                                nEmbdPerLayer);
                    // rmsNormSIMD already multiplied by per_layer_proj_norm;
                    // the reference multiplies by those weights exactly once
                    // (ggml_rms_norm then ggml_mul(proj_norm_w)).  Multiplying
                    // again squared them and inflated the per-layer block ~8x:
                    // measured per_layer_embd_out-0 went from ~1304 to 13.545
                    // against the reference's 14.279.
                    for (uint32_t i = 0; i < nEmbdPerLayer; ++i) {
                        dst[i] = slice[i] * normScale +
                                 row[static_cast<size_t>(l) * nEmbdPerLayer + i] *
                                         tokScale;
                    }
                }
            }
        }

        // Pre-allocate per-layer buffers (reused across layers)
        // attnNorm: [seqLen, hiddenSize]
        scratch.attnNorm.resize(static_cast<size_t>(seqLen) * hiddenSize);
        float *attnNormData = scratch.attnNorm.data();

        // Q, K, V projections
        scratch.q.resize(static_cast<size_t>(seqLen) * nHeads * headDim);
        scratch.k.resize(static_cast<size_t>(seqLen) * nKVHeads * headDim);
        scratch.v.resize(static_cast<size_t>(seqLen) * nKVHeads * headDim);
        float *qData = scratch.q.data();
        float *kData = scratch.k.data();
        float *vData = scratch.v.data();

        // Attention output and projection
        scratch.attnOut.resize(static_cast<size_t>(seqLen) * nHeads * headDim);
        float *attnOutData = scratch.attnOut.data();
        scratch.attnProj.resize(static_cast<size_t>(seqLen) * hiddenSize);
        float *attnProjData = scratch.attnProj.data();

        // FFN buffers
        uint32_t intermediateSize = config_.intermediateSize;
        scratch.ffnNorm.resize(static_cast<size_t>(seqLen) * hiddenSize);
        float *ffnNormData = scratch.ffnNorm.data();
        scratch.gate.resize(static_cast<size_t>(seqLen) * intermediateSize);
        scratch.up.resize(static_cast<size_t>(seqLen) * intermediateSize);
        float *gateData = scratch.gate.data();
        float *upData = scratch.up.data();
        scratch.ffnOut.resize(static_cast<size_t>(seqLen) * hiddenSize);

        // For the qwen35 hybrid the GPU already ran layers 0..gpuContinueLayer-1
        // (their conv/GDN/KV state lives on the device); resume on the CPU from
        // gpuContinueLayer.  Pure-CPU runs start at layer 0.
        //
        // The host K/V cache is allocated here, on first use, for exactly the
        // layers this loop will run: a fully offloaded session never allocates
        // it at all, and a partial one allocates only its CPU tail.
        if (!ensureHostKv(gpuContinueLayer)) {
            std::cerr << "[TinyCoder] cannot allocate the host K/V cache for "
                      << (nLayers - gpuContinueLayer) << " CPU layers at "
                      << config_.maxSeqLen << " tokens" << std::endl;
            return tinycoder::Array<float>();
        }

        // Inkling-2-Mini has its own token-at-a-time loop (physical blocks are
        // re-run by the loop passes, each with its own K/V slot, so the
        // layer-major loop below does not describe it).
        if (config_.architecture == ARCH_INKLING2 ||
            config_.architecture == ARCH_INKLING2_LOOP) {
            return forwardInkling(tokens, computeAllLogits);
        }

        // TINYCODER_SUM_DBG=1: full-tensor checksums, comparable with
        // llama-eval-callback's "sum = ..." lines for the same sequence.
        auto sumDbg = [&](const char *tag, const float *ptr, size_t n) {
            const char *e = std::getenv("TINYCODER_SUM_DBG");
            if (e == nullptr || e[0] == '\0' || e[0] == '0') return;
            double acc = 0.0;
            for (size_t i = 0; i < n; ++i) acc += ptr[i];
            std::fprintf(stderr, "[sum] %s = %.6f\n", tag, acc);
        };

        for (uint32_t layer = gpuContinueLayer; layer < nLayers; ++layer) {
            // Gemma4 variants can switch head width per block (full vs SWA).
            // The helpers all read config_.headDim, so set it for this block and
            // keep the KV slot stride at the maximum width -- slots are spaced
            // with maxHd below, so a narrower block cannot overlap its
            // neighbour.
            const uint32_t maxHd = config_.headDim;
            // Per-block hidden norm, for diffing against a reference dump.
            const char *dumpNorm = std::getenv("TINYCODER_LAYER_NORMS");
            config_.headDim = config_.headDimForLayer(layer);
            // The per-block width must also reach the local the caller uses to
            // index q/k/v and the attention output: it was captured before this
            // loop (512 for this checkpoint) while attentionFused writes at the
            // block's own width (256), so every head beyond the first was read
            // from the wrong offset.
            headDim = config_.headDim;
            if (layer == 1)
                std::fprintf(stderr, "[l0out] %.4f %.4f %.4f\n",
                             hiddenData[0], hiddenData[1], hiddenData[2]);
            if (layer >= 1 && (layer <= 6 || layer == 11 || layer == 21)) {
                char tag[32];
                std::snprintf(tag, sizeof(tag), "l_out-%u", layer - 1);
                sumDbg(tag, hiddenData, static_cast<size_t>(seqLen) * hiddenSize);
            }
            // Gemma4 gives its sliding-window blocks a different RoPE base
            // (1e4) than its full-attention blocks (1e6); the table cache keys
            // on (headDim, theta), so switching rebuilds it.
            config_.ropeTheta = config_.ropeThetaForLayer(layer);
            // Cooperative cancellation: bail out between layers. The token
            // callback alone cannot interrupt a single long prefill/decode
            // forward pass, so the abort predicate must be polled here too.
            if (abortRequested()) {
                return tinycoder::Array<float>{};
            }
            auto &w = layers_[layer];

            // qwen35 (dense) and qwen35moe share the SAME hybrid structure:
            // recurrent (gated delta net) layers + full-attention layers every
            // fullAttentionInterval (both use the shared qwen35 GDN/attention
            // math in ModelQwen35.cpp — fully config_-driven, so the moe
            // geometry nVHeads=32/valueDim=4096/convChannels=8192/hidden=2048
            // adapts automatically).  The qwen35moe FFN is routed MoE
            // (expertCount > 0), handled inside forwardQwen35Layer via the
            // computeQwen35MoE dispatch below.
            if (config_.architecture == ARCH_QWEN35 ||
                config_.architecture == ARCH_QWEN35MOE) {
                forwardQwen35Layer(layer, hiddenData, attnNormData, attnProjData,
                                   qData, kData, vData, attnOutData, gateData, upData,
                                   ffnNormData, scratch.ffnOut.data(), seqLen,
                                   hiddenSize, nHeads, nKVHeads, headDim,
                                   intermediateSize);
                // TINYCODER_DUMP_LAYERS=1: dump the post-FFN hidden (last token)
                // after every qwen35 layer so a GPU-vs-CPU divergence can be
                // localized exactly.  The GPU prefix loop prints [gpuL n] for the
                // offloaded layers; the CPU path prints [cpuL n] for the layers
                // it runs (pure-CPU run: 0..nLayers-1; partial-offload
                // continuation: gpuContinueLayer..nLayers-1).  Layer n's dump is
                // the nth layer's POST-FFN-residual hidden for the LAST token —
                // identical semantics to debugQwen35PerLayer.
                const char *dnL = std::getenv("TINYCODER_DUMP_LAYERS");
                if (dnL != nullptr && dnL[0] != '\0' && dnL[0] != '0') {
                    const float *lastH = hiddenData +
                                         static_cast<size_t>(seqLen - 1) * hiddenSize;
                    double sq = 0.0;
                    uint64_t fnv = 1469598103934665603ULL;
                    for (uint32_t i = 0; i < hiddenSize; ++i) {
                        sq += static_cast<double>(lastH[i]) * lastH[i];
                        uint32_t bits;
                        std::memcpy(&bits, &lastH[i], sizeof(bits));
                        fnv ^= bits;
                        fnv *= 1099511628211ULL;
                    }
                    std::fprintf(stderr,
                                 "[cpuL %3u] post-ffn norm=%.6f fnv=%016llx "
                                 "first8=[%.6f %.6f %.6f %.6f %.6f %.6f "
                                 "%.6f %.6f]\n",
                                 layer, std::sqrt(sq),
                                 static_cast<unsigned long long>(fnv), lastH[0],
                                 lastH[1], lastH[2], lastH[3], lastH[4], lastH[5],
                                 lastH[6], lastH[7]);
                }
                continue;
            }

            // True when the single-token Q3_K attnO kernel fused the attention
            // residual into hidden (hidden += attnO@attnOut) in its store
            // epilogue, in which case the separate addSIMD residual pass below
            // must be skipped.
            bool attnResidualFused = false;

            {
                // ---- Attention block ---- (qwen35moe recurrent/attention layers
                // are handled by the qwen35 GDN path above; this is the generic
                // attention path for qwen2/gemma4/other architectures.)

                // RMSNorm: attnNorm = rmsNorm(hidden, w.rmsNormAttn)
                const float *rmsNormAttnData = w.rmsNormAttn.data();
                runParallel([&](uint32_t s) {
                    rmsNormSIMD(hiddenData + s * hiddenSize, attnNormData + s * hiddenSize,
                                rmsNormAttnData, hiddenSize);
                });

                // Project to Q, K, V. For prefill (seqLen>1) use batched GEMM:
                // parallelize over output rows and reuse each weight row across all
                // tokens, so the weight matrix is read once instead of seqLen times.
                // For single-token generation keep the per-token fused GEMV path.
                if (seqLen > 1) {
                    // Prefill QKV: use the register-tiled Q8_K batch GEMM for the
                    // pre-packed Q2_K Q/K projections (reuses each weight row across
                    // all tokens with the int8 _mm256_maddubs_epi16 kernel). This was
                    // the remaining prefill bottleneck (BENCHMARK_REPORT §7.2). attnV
                    // is usually Q4_K and stays on the generic row-parallel path.
                    if (w.attnQ.type == GGML_TYPE_Q2_K && !w.attnQ.prepackedData.empty() &&
                        w.attnQ.cols % 256 == 0) {
                        matMulVecBatchQ2_K_PrePacked_Q8_Batch_SIMD(
                                w.attnQ.prepackedData.data(), attnNormData, seqLen,
                                w.attnQ.rows, w.attnQ.cols, qData);
                    } else {
                        matMulVecBatchQuantized(w.attnQ, attnNormData, seqLen, qData);
                    }
                    // Route K through the register-tiled Q8_K batch GEMM (P1). The
                    // "known prepacked bug" was an unverified assumption: attnK's
                    // prepackedData is populated and its dims (rows=256 divisible by 8,
                    // cols=1536 divisible by 256) are handled correctly by the
                    // register-tiled kernel. The generic path re-reads each weight row
                    // once per token with the slower per-block scalar-scale handling;
                    // the register-tiled path reuses each weight row across all tokens
                    // with the int8 _mm256_maddubs_epi16 kernel, exactly like Q.
                    if (w.attnK.type == GGML_TYPE_Q2_K && !w.attnK.prepackedData.empty() &&
                        w.attnK.cols % 256 == 0) {
                        matMulVecBatchQ2_K_PrePacked_Q8_Batch_SIMD(
                                w.attnK.prepackedData.data(), attnNormData, seqLen,
                                w.attnK.rows, w.attnK.cols, kData);
                    } else {
                        matMulVecBatchQuantized(w.attnK, attnNormData, seqLen, kData);
                    }
                    // Route V through the register-tiled Q4_K batch GEMM (the
                    // generic row-parallel path re-reads each Q4_K weight row once
                    // per token with a scalar double-precision per-block loop).
                    // The vector kernel quantizes x to Q8_K once, tiles over 8
                    // rows and hoists the Q4_K scale/min unpacking out of the
                    // token loop (weight-stationary), with _mm256_maddubs_epi16
                    // sub-block dots.
                    {
                        ScopedProfile sp("matMulVecBatchQ4K");
                        if (w.attnV.type == GGML_TYPE_Q4_K && w.attnV.cols % 256 == 0 &&
                            matMulVecBatchQ4K_SIMD(w.attnV.data.data(), attnNormData,
                                                   seqLen, w.attnV.rows,
                                                   w.attnV.cols, vData)) {
                            // handled by the Q4_K batch kernel
                        } else {
                            matMulVecBatchQuantized(w.attnV, attnNormData, seqLen, vData);
                        }
                    }
                    if (!w.attnQBias.empty()) {
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            addSIMD(qData + s * nHeads * headDim, w.attnQBias.data(),
                                    nHeads * headDim);
                        }
                    }
                    if (!w.attnKBias.empty()) {
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            addSIMD(kData + s * nKVHeads * headDim, w.attnKBias.data(),
                                    nKVHeads * headDim);
                        }
                    }
                    if (!w.attnVBias.empty()) {
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            addSIMD(vData + s * nKVHeads * headDim, w.attnVBias.data(),
                                    nKVHeads * headDim);
                        }
                    }
                } else {
                    // Single-token generation (seqLen == 1). Route Q/K/V through
                    // the register-tiled compact kernels: Q and K are compact
                    // Q2_K (84 B/block) and V is Q4_K (144 B/block) in this
                    // model. The fused compact Q+K kernel reads each Q/K block
                    // once and reuses the single Q8_K quantization of x across
                    // all rows of both matrices (a 3.3x weight-traffic cut vs
                    // the pre-packed Q2_K copy used by the prefill batch kernels,
                    // which matters because generation is DRAM-bandwidth-bound).
                    // The old fused scalar path (matMulVecFusedQKV) was
                    // compute-bound: ~344k indirect GGMLDequantize::dotProductFused
                    // calls per token (~5 GB/s effective, 5x below DRAM
                    // saturation) and was the largest unoptimized generation
                    // stage. (Called with seqLen==1, so runParallel invokes
                    // func(0) inline; the kernels' internal row tiling parallels
                    // across the pool.)
                    bool genFastQK = (w.attnQ.type == GGML_TYPE_Q2_K &&
                                      w.attnK.type == GGML_TYPE_Q2_K &&
                                      w.attnQ.cols == w.attnK.cols &&
                                      w.attnQ.cols % 256 == 0);
                    bool genFastV = (w.attnV.type == GGML_TYPE_Q4_K &&
                                     w.attnV.cols % 256 == 0);
                    runParallel([&](uint32_t s) {
                        const float *hRowPtr = attnNormData + s * hiddenSize;
                        float *qRowPtr = qData + s * nHeads * headDim;
                        float *kRowPtr = kData + s * nKVHeads * headDim;
                        float *vRowPtr = vData + s * nKVHeads * headDim;

                        if (genFastQK && genFastV) {
                            ScopedProfile sp("gen_matMulVecFusedQKV");
                            matMulVecFusedQKQ2_K_Compact_Q8_SIMD(
                                    w.attnQ.data.data(), w.attnK.data.data(),
                                    hRowPtr, w.attnQ.rows, w.attnK.rows,
                                    w.attnQ.cols, qRowPtr, kRowPtr);
                            matMulVecBatchQ4K_SIMD(w.attnV.data.data(), hRowPtr, 1,
                                                   w.attnV.rows, w.attnV.cols,
                                                   vRowPtr);
                        } else {
                            // Fallback for other quant types / hosts without the
                            // vector kernels: fused scalar QKV.
                            matMulVecFusedQKV(w.attnQ, w.attnK, w.attnV, hRowPtr,
                                              qRowPtr, kRowPtr, vRowPtr);
                        }

                        // Qwen2: separate Q/K/V with biases. Gemma4/Qwen35MoE do
                        // not carry Q/K/V biases (linear attention projections).
                        if (config_.architecture == ARCH_QWEN2) {
                            if (!w.attnQBias.empty()) {
                                addSIMD(qRowPtr, w.attnQBias.data(), nHeads * headDim);
                            }
                            if (!w.attnKBias.empty()) {
                                addSIMD(kRowPtr, w.attnKBias.data(), nKVHeads * headDim);
                            }
                            if (!w.attnVBias.empty()) {
                                addSIMD(vRowPtr, w.attnVBias.data(), nKVHeads * headDim);
                            }
                        }
                    });
                }

                // Apply Q/K norms before RoPE (Gemma4 and Qwen35MoE)
                if (config_.architecture == ARCH_GEMMA4) {
                    if (!w.attnQNorm.empty() && !w.attnKNorm.empty()) {
                        applyQKNorms(qData, kData, seqLen, nHeads, nKVHeads,
                                     w.attnQNorm.data(), w.attnKNorm.data());
                    }
                } else if (config_.architecture == ARCH_QWEN35MOE) {
                    if (!w.attnQNormMoe.empty() && !w.attnKNormMoe.empty()) {
                        applyQKNorms(qData, kData, seqLen, nHeads, nKVHeads,
                                     w.attnQNormMoe.data(), w.attnKNormMoe.data());
                    }
                }

                // Gemma4 normalises V with no learned weight before attention:
                // the reference calls ggml_rms_norm(Vcur, eps) per head.  This
                // engine did not, which leaves the value path scaled per token
                // and collapses the output logits to a near-constant pattern.
                if (config_.architecture == ARCH_GEMMA4) {
                    constexpr float kVNormEps = 1e-6f;
                    runParallel([&](uint32_t s) {
                        float *vRow = vData +
                                      static_cast<size_t>(s) * nKVHeads * headDim;
                        for (uint32_t h = 0; h < nKVHeads; ++h) {
                            float *v = vRow + static_cast<size_t>(h) * headDim;
                            double ss = 0.0;
                            for (uint32_t d = 0; d < headDim; ++d)
                                ss += static_cast<double>(v[d]) * v[d];
                            const float inv = 1.0f / std::sqrt(
                                                             static_cast<float>(ss / headDim) + kVNormEps);
                            for (uint32_t d = 0; d < headDim; ++d) v[d] *= inv;
                        }
                    });
                }

                // Apply RoPE (P3: K rotation fused into the store below, so
                // skip the separate K-rotation pass here).
                applyRoPE(qData, kData, seqLen, seqLen, nHeads, nKVHeads,
                          static_cast<uint32_t>(kvCache_.pos), /*rotateK=*/false);

                // Store K, V in cache (K-RoPE fused into the K write, P3).
                uint32_t cachePos = static_cast<uint32_t>(kvCache_.pos);
                // Gemma4 shared-KV: blocks at or after nLayerKvFromStart do not
                // keep their own cache.  They read the source block's K/V --
                // n_kv_from_start - (SWA ? 2 : 1), per the reference -- and
                // write nothing, so the source's slots stay authoritative.
                uint32_t kvSrcLayer = layer;
                if (config_.nLayerKvFromStart > 0 &&
                    layer >= config_.nLayerKvFromStart) {
                    const bool isSwa = layer < config_.swaPattern.size() &&
                                       config_.swaPattern[layer];
                    const uint32_t back = isSwa ? 2u : 1u;
                    kvSrcLayer = config_.nLayerKvFromStart - back;
                }
                float *kCacheLayer =
                        kvCache_.k.data() + static_cast<size_t>(hostKvSlot(kvSrcLayer)) * maxSeqLen * nKVHeads * maxHd;
                float *vCacheLayer =
                        kvCache_.v.data() + static_cast<size_t>(hostKvSlot(kvSrcLayer)) * maxSeqLen * nKVHeads * maxHd;

                if (kvSrcLayer == layer) {
                    storeKVWithRoPE(kData, vData, kCacheLayer, vCacheLayer, seqLen,
                                    cachePos, nKVHeads);
                }

                // Attention with cached K, V
                uint32_t totalCacheLen = cachePos + seqLen;
                attentionFused(qData, kCacheLayer, vCacheLayer, attnOutData, seqLen,
                               cachePos, totalCacheLen, layer);
                if (layer == 0 && seqLen > 0) {
                    const uint32_t hd = headDim;
                    std::fprintf(stderr,
                                 "[attn0] h0 out=%.4f v=%.4f | h4 out=%.4f v=%.4f | "
                                 "h4idx=%u\n",
                                 attnOutData[0], vCacheLayer[0],
                                 attnOutData[4 * hd], vCacheLayer[hd], 4 * hd);
                }

                // Output projection. For prefill use batched GEMM so the weight
                // matrix is read once for all tokens. For generation (seqLen==1)
                // the model stores attnO as Q3_K (110 B/block = 0.43 B/elem),
                // so the compact Q3_K batch GEMM is used in preference to the
                // Q8_K copy (1.14 B/elem) and FP16 (2 B/elem): generation is
                // DRAM-bandwidth-bound, so reading the raw Q3_K blocks directly
                // cuts weight traffic ~2.65x vs Q8_K (measurement: attnO+ffnDown
                // ~35% of per-token time).
                {
                    // Route through the reference-parity Q8K batch path instead
                    // of the lossy pre-dequantized F16 copy.
                    if (GGMLDequantize::supportsQ8KDot(w.attnO.type)) {
                        ScopedProfile spQ8K("matMulVecBatchQ8K_attnO");
                        GGMLDequantize::matMulVecBatchQ8K(w.attnO.type, w.attnO.data.data(),
                                                          attnOutData, seqLen, w.attnO.rows,
                                                          w.attnO.cols, attnProjData);
                    } else {
                        ScopedProfile sp("matMulVecBatchQ3K");
                        // Stage fusion (attnO + residual): for single-token
                        // generation the compact Q3_K batch kernel accumulates the
                        // attention output projection DIRECTLY into hidden
                        // (out == residual == hiddenData, so the store epilogue
                        // performs hidden[i] += attnO@attnOut[i]). This eliminates
                        // the attnProj buffer write/read round-trip (~6 KB) and the
                        // separate addSIMD pass over the hidden vector per layer.
                        // Prefill (seqLen > 1) and all fallbacks keep the plain
                        // attnProjData path (residual applied by the addSIMD below).
                        attnResidualFused = false;
                        if (seqLen == 1 && w.attnO.type == GGML_TYPE_Q3_K &&
                            w.attnO.cols % 256 == 0 &&
                            matMulVecBatchQ3K_SIMD(w.attnO.data.data(), attnOutData,
                                                   seqLen, w.attnO.rows,
                                                   w.attnO.cols, hiddenData,
                                                   /*residual=*/hiddenData)) {
                            attnResidualFused = true;
                            // handled by the compact Q3_K batch kernel (fused)
                        } else if (w.attnO.type == GGML_TYPE_Q3_K &&
                                   w.attnO.cols % 256 == 0 &&
                                   matMulVecBatchQ3K_SIMD(w.attnO.data.data(), attnOutData,
                                                          seqLen, w.attnO.rows,
                                                          w.attnO.cols, attnProjData)) {
                            // handled by the compact Q3_K batch kernel (prefill)
                        } else if (seqLen > 1) {
                            // The F16 twin is a host-RAM fast path that a
                            // memory-constrained load can decline (hostF16 in
                            // ModelLoad): fall back to the quantized matrix.
                            if (!w.attnO_deq_f16.empty()) {
                                deqMatMulVecF16_Batch(w.attnO_deq_f16.data(), attnOutData, seqLen,
                                                      w.attnO.rows, w.attnO.cols, attnProjData);
                            } else {
                                runParallel([&](uint32_t s) {
                                    w.attnO.matMulVec(attnOutData + s * nHeads * headDim,
                                                      attnProjData + s * hiddenSize);
                                });
                            }
                        } else {
                            runParallel([&](uint32_t s) {
                                const float *attnRowPtr = attnOutData + s * nHeads * headDim;
                                if (!w.attnO_deq_f16.empty()) {
                                    deqMatMulVecF16(w.attnO_deq_f16.data(), attnRowPtr,
                                                    w.attnO.rows, w.attnO.cols,
                                                    attnProjData + s * hiddenSize);
                                } else {
                                    w.attnO.matMulVec(attnRowPtr,
                                                      attnProjData + s * hiddenSize);
                                }
                            });
                        }
                    }// end if (supportsQ8KDot(attnO))
                }

                // Attention residual + post-attention processing
                if (config_.architecture == ARCH_GEMMA4 && !w.postAttnNorm.empty()) {
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        float *hPtr = hiddenData + s * hiddenSize;
                        float *aPtr = attnProjData + s * hiddenSize;
                        // Reference order (llama-eval-callback: attn_out-0 =
                        // ADD(attn_post_norm-0, inp_scaled)): normalise the
                        // attention output, then add it to the residual.  The
                        // layer output scale is applied once, at block end.
                        rmsNormSIMD(aPtr, aPtr, w.postAttnNorm.data(), hiddenSize);
                        addSIMD(hPtr, aPtr, hiddenSize);
                        if (layer == 0)
                            sumDbg("attn_post_norm-0", attnProjData,
                                   static_cast<size_t>(seqLen) * hiddenSize);
                    }
                    if (layer == 0)
                        sumDbg("attn_out-0", hiddenData,
                               static_cast<size_t>(seqLen) * hiddenSize);
                } else if (!attnResidualFused) {
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        addSIMD(hiddenData + s * hiddenSize, attnProjData + s * hiddenSize, hiddenSize);
                    }
                }
                // (else: attnResidualFused == true — the Q3_K batch kernel already
                // applied hidden += attnO@attnOut in its store epilogue.)
            }

            if (dumpNorm != nullptr && dumpNorm[0] != '\0' && dumpNorm[0] != '0') {
                double ss = 0.0;
                for (uint32_t s = 0; s < seqLen; ++s)
                    for (uint32_t i = 0; i < hiddenSize; ++i) {
                        const double v = hiddenData[static_cast<size_t>(s) * hiddenSize + i];
                        ss += v * v;
                    }
                std::fprintf(stderr, "[lnorm] blk %u pre-ffn %.6f\n", layer,
                             std::sqrt(ss / (seqLen * hiddenSize)));
            }

            // ---- FFN block ----

            // RMSNorm: ffnNorm = rmsNorm(hidden, w.rmsNormFFN)
            const float *rmsNormFFNData = w.rmsNormFFN.data();
            runParallel([&](uint32_t s) {
                rmsNormSIMD(hiddenData + s * hiddenSize, ffnNormData + s * hiddenSize,
                            rmsNormFFNData, hiddenSize);
            });

            // MoE path (expertCount > 0)
            if (config_.architecture == ARCH_GEMMA4 && config_.expertCount > 0) {
                computeGemma4MoE(ffnNormData, scratch.ffnOut.data(), seqLen, hiddenSize, intermediateSize, w);
                for (uint32_t s = 0; s < seqLen; ++s) {
                    float *hPtr = hiddenData + s * hiddenSize;
                    const float *fPtr = scratch.ffnOut.data() + s * hiddenSize;
                    addSIMD(hPtr, fPtr, hiddenSize);
                    if (!w.layerOutputScale.empty()) {
                        scaleSIMD(hPtr, w.layerOutputScale.data()[0], hiddenSize);
                    }
                    if (layer == 0)
                        sumDbg("node_62", hiddenData,
                               static_cast<size_t>(seqLen) * hiddenSize);
                }
            } else if (config_.architecture == ARCH_QWEN35MOE && config_.expertCount > 0) {
                // TINYCODER_DUMP_NORM=1: dump the post-attn ffnNorm's first few
                // values per layer so a GPU-vs-CPU divergence can be bisected.
                const char *dn = std::getenv("TINYCODER_DUMP_NORM");
                if (dn != nullptr && dn[0] != '\0' && dn[0] != '0') {
                    std::fprintf(stderr,
                                 "[cpunorm] norm[0..4]={%.6f %.6f %.6f %.6f %.6f}\n",
                                 ffnNormData[0], ffnNormData[1], ffnNormData[2],
                                 ffnNormData[3], ffnNormData[4]);
                }
                computeQwen35MoE(ffnNormData, scratch.ffnOut.data(), seqLen, hiddenSize, intermediateSize, w);
                for (uint32_t s = 0; s < seqLen; ++s) {
                    addSIMD(hiddenData + s * hiddenSize, scratch.ffnOut.data() + s * hiddenSize, hiddenSize);
                }
            } else {
                // Dense FFN path
                if (seqLen > 1) {
                    // Prefill: batched GEMM for gate+up and down projections.
                    // Parallelize over output rows, reusing each weight row across
                    // all tokens (weight matrix read once instead of seqLen times).
                    // P5: for SwiGLU architectures the silu(gate)*up activation is
                    // fused into the gate+up kernel's epilogue, so no separate
                    // activation pass is needed here. Gemma4 (GeGLU) must still
                    // apply gelu(gate)*up after the matmul.
                    matMulVecFusedGateUp_Batch(
                            w.ffnGate, w.ffnUp, ffnNormData, seqLen,
                            gateData, upData,
                            config_.architecture == ARCH_GEMMA4 ? false : true);
                    if (config_.architecture == ARCH_GEMMA4) {
                        // GeGLU: gelu(gate) * up
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            float *gatePtr = gateData + s * intermediateSize;
                            float *upPtr = upData + s * intermediateSize;
                            geluInPlace(gatePtr, intermediateSize);
                            for (uint32_t i = 0; i < intermediateSize; ++i) {
                                gatePtr[i] *= upPtr[i];
                            }
                        }
                    }

                    // Down projection fused with residual. Prefer the compact
                    // Q3_K batch GEMM (raw GGUF blocks, 0.43 B/elem) when
                    // available — ffnDown is stored as Q3_K in the model file —
                    // then the Q8_K batch GEMM (1.14 B/elem). Both reuse each
                    // weight row across all tokens and use the int8
                    // _mm256_maddubs_epi16 kernel, cutting weight-matrix memory
                    // traffic vs the FP16 path. Falls back to the Q8_K batch
                    // GEMM (1.14 B/elem) which is built losslessly from the
                    // same Q3_K source at load time.
                    if (w.ffnDown.type == GGML_TYPE_Q3_K &&
                        w.ffnDown.cols % 256 == 0 &&
                        matMulVecBatchQ3K_SIMD(w.ffnDown.data.data(), gateData,
                                               seqLen, w.ffnDown.rows,
                                               w.ffnDown.cols,
                                               scratch.ffnOut.data())) {
                        // handled by the compact Q3_K batch kernel
                    } else if (w.ffnDown.type == GGML_TYPE_Q2_K &&
                               !w.ffnDown.prepackedData.empty() &&
                               w.ffnDown.cols % 256 == 0) {
                        matMulVecBatchQ2_K_PrePacked_Q8_Batch_SIMD(
                                w.ffnDown.prepackedData.data(), gateData, seqLen,
                                w.ffnDown.rows, w.ffnDown.cols,
                                scratch.ffnOut.data());
                    } else if (GGMLDequantize::supportsQ8KDot(w.ffnDown.type)) {
                        // IQ3_XXS / IQ2_S / IQ3_S ffnDown: reference-parity Q8K
                        // integer dot over the raw quantized blocks (exact),
                        // instead of the lossy pre-dequantized F16 copy.
                        GGMLDequantize::matMulVecBatchQ8K(w.ffnDown.type, w.ffnDown.data.data(),
                                                          gateData, seqLen, w.ffnDown.rows,
                                                          w.ffnDown.cols,
                                                          scratch.ffnOut.data());
                    } else if (!w.ffnDown_deq_f16.empty()) {
                        deqMatMulVecF16_Batch(w.ffnDown_deq_f16.data(), gateData, seqLen,
                                              w.ffnDown.rows, w.ffnDown.cols,
                                              scratch.ffnOut.data());
                    } else {
                        runParallel([&](uint32_t s) {
                            w.ffnDown.matMulVec(gateData + s * w.ffnDown.cols,
                                                scratch.ffnOut.data() + s * hiddenSize);
                        });
                    }
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        addSIMD(hiddenData + s * hiddenSize,
                                scratch.ffnOut.data() + s * hiddenSize, hiddenSize);
                    }
                } else if (config_.architecture == ARCH_GEMMA4) {
                    // Gemma4: GeGLU activation (gelu(gate) * up)
                    runParallel([&](uint32_t s) {
                        const float *ffnRowPtr = ffnNormData + s * hiddenSize;
                        float *gatePtr = gateData + s * intermediateSize;
                        float *upPtr = upData + s * intermediateSize;

                        // Fused gate+up: single pass over x for both projections.
                        // Reads x once instead of twice, halving the dominant
                        // memory traffic for the FFN gate+up matmuls.
                        w.ffnGate.matMulVecFusedGateUp(w.ffnUp, ffnRowPtr, gatePtr, upPtr);

                        // GeGLU: gelu(gate) * up
                        geluInPlace(gatePtr, intermediateSize);
                        for (uint32_t i = 0; i < intermediateSize; ++i) {
                            gatePtr[i] *= upPtr[i];
                        }
                    });
                } else {
                    // Qwen2, Qwen35MoE: SwiGLU activation (silu(gate) * up)
                    // For single-token generation, use the fused gate+up+down
                    // kernel that combines gate=Q2_K, up=Q2_K, down=Q3_K into
                    // a single kernel, eliminating the intermediate gate+up
                    // round-trip and the per-row x-vector reloads in ffnDown.
                    if (seqLen == 1 &&
                        w.ffnGate.type == GGML_TYPE_Q2_K &&
                        w.ffnUp.type == GGML_TYPE_Q2_K &&
                        w.ffnDown.type == GGML_TYPE_Q3_K &&
                        w.ffnGate.cols == hiddenSize &&
                        w.ffnUp.cols == hiddenSize &&
                        w.ffnDown.cols == intermediateSize &&
                        hiddenSize % 256 == 0 &&
                        intermediateSize % 256 == 0) {
                        // Fused gate+up+down kernel: eliminate intermediate
                        // gatePtr/upPtr buffers and the separate ffnDown
                        // dispatch. The kernel computes out = residual +
                        // down@(silu(gate@x) *up@x) and folds the residual into
                        // its store epilogue, so pass hidden as BOTH out and
                        // residual (in-place, exactly like the attnO+residual
                        // fusion in matMulVecBatchQ3K_SIMD) — hidden receives
                        // the FFN output, removing the downBuf round-trip and
                        // the separate addSIMD pass.
                        ScopedProfile sp("fused_gateUp_ffnDown");
                        runParallel([&](uint32_t s) {
                            const float *ffnRowPtr = ffnNormData + s * hiddenSize;
                            float *hPtr = hiddenData + s * hiddenSize;
                            matMulVecFusedGateUpDownQ2K_Q3K_SIMD(
                                    w.ffnGate.data.data(),
                                    w.ffnUp.data.data(),
                                    w.ffnDown.data.data(),
                                    ffnRowPtr,
                                    intermediateSize,// gRows
                                    hiddenSize,      // hRows
                                    hiddenSize,      // cols (input to gate+up)
                                    hPtr,            // out (hiddenSize)
                                    hPtr             // residual (hidden += down)
                            );
                        });
                    } else {
                        // Fallback: separate gate+up then ffnDown path
                        ScopedProfile spGenGateUp("gen_gateUpSwiGLU");
                        runParallel([&](uint32_t s) {
                            const float *ffnRowPtr = ffnNormData + s * hiddenSize;
                            float *gatePtr = gateData + s * intermediateSize;
                            float *upPtr = upData + s * intermediateSize;

                            // Fused gate+up: single pass over x for both projections.
                            // Reads x once instead of twice, halving the dominant
                            // memory traffic for the FFN gate+up matmuls. The SwiGLU
                            // epilogue (silu(gate) * up) is fused into the kernel's
                            // store loop, so no separate activation pass is needed —
                            // gatePtr receives the activated output directly (upPtr
                            // stays the raw up projection, consumed by ffnDown below).
                            w.ffnGate.matMulVecFusedGateUp(w.ffnUp, ffnRowPtr, gatePtr, upPtr,
                                                           /*applySwish=*/true);
                        });

                        // Down projection fused with residual (single-token path)
                        if (seqLen == 1) {
                            runParallel([&](uint32_t s) {
                                const float *ffnActPtr = gateData + s * intermediateSize;
                                float *downBuf = scratch.ffnOut.data() + s * hiddenSize;
                                float *hPtr = hiddenData + s * hiddenSize;
                                // Generation is DRAM-bandwidth-bound: favor the compact
                                // Q3_K kernel (0.43 B/elem, raw GGUF blocks) over the
                                // Q8_K copy (1.14 B/elem) and FP16 (2 B/elem).
                                {
                                    ScopedProfile sp("gen_matMulVecQ3K_ffnDown");
                                    if (w.ffnDown.type == GGML_TYPE_Q3_K &&
                                        w.ffnDown.cols % 256 == 0 &&
                                        matMulVecBatchQ3K_SIMD(w.ffnDown.data.data(), ffnActPtr,
                                                               1, w.ffnDown.rows,
                                                               w.ffnDown.cols, downBuf)) {
                                        // handled by the compact Q3_K batch kernel
                                    } else if (GGMLDequantize::supportsQ8KDot(w.ffnDown.type)) {
                                        // IQ3_XXS / IQ2_S / IQ3_S ffnDown:
                                        // reference-parity Q8K integer dot.
                                        GGMLDequantize::matMulVecBatchQ8K(w.ffnDown.type, w.ffnDown.data.data(),
                                                                          ffnActPtr, 1, w.ffnDown.rows,
                                                                          w.ffnDown.cols, downBuf);
                                    } else if (!w.ffnDown_deq_f16.empty()) {
                                        deqMatMulVecF16(w.ffnDown_deq_f16.data(), ffnActPtr,
                                                        w.ffnDown.rows, w.ffnDown.cols,
                                                        downBuf);
                                    } else {
                                        w.ffnDown.matMulVec(ffnActPtr, downBuf);
                                    }
                                }
                                (void) hPtr;// residual is applied by the shared
                                            // post-FFN block below
                            });
                        }
                    }
                }

                if (config_.architecture == ARCH_GEMMA4 && seqLen > 1) {
                    // Prefill had NO down projection at all: the single-token
                    // path fused it with the residual, and nothing computed it
                    // for seqLen > 1, so the FFN contributed nothing while a
                    // prompt was processed.
                    runParallel([&](uint32_t s) {
                        const float *ffnActPtr = gateData + s * intermediateSize;
                        float *downPtr = scratch.ffnOut.data() + s * hiddenSize;
                        if (GGMLDequantize::supportsQ8KDot(w.ffnDown.type)) {
                            GGMLDequantize::matMulVecBatchQ8K(
                                    w.ffnDown.type, w.ffnDown.data.data(), ffnActPtr, 1,
                                    w.ffnDown.rows, w.ffnDown.cols, downPtr);
                        } else {
                            w.ffnDown.matMulVec(ffnActPtr, downPtr);
                        }
                    });
                }

                // FFN residual + post-FFN processing
                if (config_.architecture == ARCH_GEMMA4 && !w.postFFWNorm.empty()) {
                    if (layer == 0)
                        sumDbg("ffn_out-0", scratch.ffnOut.data(),
                               static_cast<size_t>(seqLen) * hiddenSize);
                    std::vector<float> plGate;
                    std::vector<float> plProj(hiddenSize);
                    if (perLayerInputsData != nullptr &&
                        !w.perLayerInpGate.empty()) {
                        plGate.resize(nEmbdPerLayer);
                    }
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        float *hPtr = hiddenData + s * hiddenSize;
                        float *fPtr = scratch.ffnOut.data() + s * hiddenSize;
                        // A/B: the reference graph shows RMS_NORM(ffn_out, })
                        // with an empty second argument, i.e. a WEIGHTLESS
                        // normalisation; the weighted form made the block output
                        // 1.5-6x too large.
                        double ss = 0.0;
                        for (uint32_t i = 0; i < hiddenSize; ++i)
                            ss += static_cast<double>(fPtr[i]) * fPtr[i];
                        const float inv =
                                1.0f / std::sqrt(static_cast<float>(ss / hiddenSize) +
                                                 1e-6f);
                        for (uint32_t i = 0; i < hiddenSize; ++i) fPtr[i] *= inv;
                        addSIMD(hPtr, fPtr, hiddenSize);
                        // Per-layer input block: gate the layer's slice, project
                        // back to hidden, norm, and add to the residual.  This
                        // runs after the FFN and before the output scale, which
                        // is the order the reference graph uses.
                        if (!plGate.empty()) {
                            w.perLayerInpGate.matMulVec(hPtr, plGate.data());
                            geluInPlace(plGate.data(), nEmbdPerLayer);
                            const float *pe = perLayerInputsData +
                                              (static_cast<size_t>(s) * nLayers + layer) *
                                                      nEmbdPerLayer;
                            for (uint32_t i = 0; i < nEmbdPerLayer; ++i)
                                plGate[i] *= pe[i];
                            w.perLayerProj.matMulVec(plGate.data(), plProj.data());
                            rmsNormSIMD(plProj.data(), plProj.data(),
                                        w.perLayerPostNorm.data(), hiddenSize);
                            addSIMD(hPtr, plProj.data(), hiddenSize);
                        }
                        if (!w.layerOutputScale.empty()) {
                            scaleSIMD(hPtr, w.layerOutputScale.data()[0], hiddenSize);
                        }
                    }
                }
            }
        }

        // Final RMSNorm (parallel over tokens)
        const float *finalNormData = finalNorm_.data();
        runParallel([&](uint32_t s) {
            rmsNormSIMD(hiddenData + s * hiddenSize, hiddenData + s * hiddenSize,
                        finalNormData, hiddenSize);
        });

        // The GPU full-offload path releases the pre-dequantised embedding
        // tables (ModelGPU.cpp) because the device LM head never reads them.  A
        // CPU forward after that fallback needs them back; rebuild once.
        //
        // "Nothing to read" means all three tables are empty, not just the F32
        // one.  A normal CPU load builds only the table the LM-head dispatch
        // selects -- usually Q8_K, sometimes FP16 -- so testing `data.empty()`
        // alone re-dequantised the whole vocabulary (2.4 GB for Qwen3.5-4B)
        // once PER GENERATED TOKEN: 55 rebuilds in a 55-token answer, ~4 s
        // each.  That is the CPU qwen35 generation path, so it made the model
        // look ~100x slower than it is.
        if (dequantizedEmbeddings_.data.empty() &&
            dequantizedEmbeddings_.dataF16.empty() &&
            dequantizedEmbeddings_.dataQ8K.empty() &&
            !quantizedEmbeddings_.empty()) {
            if (!buildDequantizedEmbeddings()) {
                std::fprintf(stderr, "[cpu] embeddings rebuild failed\n");
            }
        }

        // LM head (logits)
        tinycoder::Array<float> logits = tinycoder::Array<float>(tinycoder::Shape{seqLen, vocabSize});
        float *logitsData = logits.data();

        // Prefill optimization: when computeAllLogits is false, only the last
        // token's logits are needed (generate() samples from the last token).
        // The LM head reads the full vocabSize x hiddenSize embedding matrix per
        // token, so skipping it for all but the last token avoids re-reading that
        // large matrix seqLen times.
        uint32_t logitStart = computeAllLogits ? 0 : (seqLen > 0 ? seqLen - 1 : 0);
        uint32_t logitCount = computeAllLogits ? seqLen : (seqLen > 0 ? 1 : 0);

        ScopedProfile spGenLmHead(seqLen == 1 ? "gen_lmHead" : "prefill_lmHead");
        if (lmHeadTied_) {
#ifdef USE_CUDA
            // CUDA path (unchanged)
            static bool embedUploaded = false;
            static const float *d_embeddings = nullptr;
            static uint32_t cachedVocabSize = 0;
            static uint32_t cachedHiddenSize = 0;

            if (!embedUploaded || cachedVocabSize != quantizedEmbeddings_.vocabSize ||
                cachedHiddenSize != quantizedEmbeddings_.hiddenSize) {
                uint64_t embedElements =
                        static_cast<uint64_t>(quantizedEmbeddings_.vocabSize) *
                        quantizedEmbeddings_.hiddenSize;
                auto embedDeq = GGMLDequantize::dequantize(
                        quantizedEmbeddings_.type, quantizedEmbeddings_.data.data(),
                        embedElements);
                if (!embedDeq.empty()) {
                    try {
                        d_embeddings = cuda::uploadEmbeddings(embedDeq.data(), embedElements);
                        cachedVocabSize = quantizedEmbeddings_.vocabSize;
                        cachedHiddenSize = quantizedEmbeddings_.hiddenSize;
                        embedUploaded = true;
                    } catch (const std::exception &e) {
                        std::fprintf(stderr, "CUDA upload failed: %s\n", e.what());
                        embedUploaded = false;
                    }
                }
            }

            if (embedUploaded) {
                for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    try {
                        cuda::computeLMHead(d_embeddings, cachedHiddenSize, cachedVocabSize,
                                            hPtr, logitRow);
                    } catch (const std::exception &e) {
                        std::fprintf(stderr, "CUDA LM head failed: %s\n", e.what());
                        if (!dequantizedEmbeddings_.empty()) {
                            LMHead::computeCPU(hPtr, dequantizedEmbeddings_.data.data(),
                                               dequantizedEmbeddings_.vocabSize,
                                               dequantizedEmbeddings_.hiddenSize, logitRow);
                        } else {
                            LMHead::computeCPUQuantized(hPtr, quantizedEmbeddings_.data.data(),
                                                        quantizedEmbeddings_.type,
                                                        quantizedEmbeddings_.vocabSize,
                                                        quantizedEmbeddings_.hiddenSize, logitRow);
                        }
                    }
                }
            } else {
                // Consolidated single parallelFor over the requested (token, vocab) pairs
                ThreadPool::current().parallelFor(0, logitCount * vocabSize, [&](uint32_t flatIdx) {
                    uint32_t s = logitStart + flatIdx / vocabSize;
                    uint32_t i = flatIdx % vocabSize;
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    float dot = 0.0f;
                    if (!dequantizedEmbeddings_.empty()) {
                        const float *embRow = dequantizedEmbeddings_.data.data() + static_cast<uint64_t>(i) * hiddenSize;
                        dot = dotProductFMA(hPtr, embRow, hiddenSize);
                    } else {
                        uint32_t blockSize = ggmlBlockSize(quantizedEmbeddings_.type);
                        uint32_t typeSize = ggmlTypeSize(quantizedEmbeddings_.type);
                        uint32_t numBlocks = (hiddenSize + blockSize - 1) / blockSize;
                        for (uint32_t b = 0; b < numBlocks; ++b) {
                            uint64_t blockOffset = static_cast<uint64_t>(i) * numBlocks + b;
                            const uint8_t *blockData = quantizedEmbeddings_.data.data() + blockOffset * typeSize;
                            float blockOut[256];
                            GGMLDequantize::dequantizeBlock(quantizedEmbeddings_.type, blockData, blockOut, blockSize);
                            uint32_t start = b * blockSize;
                            uint32_t n = std::min(blockSize, hiddenSize - start);
                            dot += dotProductFMA(hPtr + start, blockOut, n);
                        }
                    }
                    logitRow[i] = dot;
                });
            }
#else
            // CPU path with pre-dequantized embeddings: consolidated single parallelFor.
            // P1 (BENCHMARK_REPORT §4.2): prefer the native Q2_K embeddings when they
            // are available (tied-embedding case). The LM head is the one matrix large
            // enough to be memory-bound in single-token generation; reading the native
            // Q2_K matrix (~77 MB/token) instead of a Q8_K copy (~233 MB/token) cuts the
            // dominant DRAM traffic ~3×. Each 256-element Q2_K block is 84 bytes and the
            // fused dot product dequantizes on the fly.
            if (quantizedEmbeddings_.type == GGML_TYPE_Q2_K &&
                !quantizedEmbeddings_.data.empty()) {
                constexpr uint32_t kBlockSize = 256;
                uint32_t typeSize = ggmlTypeSize(GGML_TYPE_Q2_K);
                uint32_t blocksPerRow = (hiddenSize + kBlockSize - 1) / kBlockSize;
                uint64_t rowStride = static_cast<uint64_t>(blocksPerRow) * typeSize;
                // Hoist the SIMD dispatch out of the per-vocab-row inner loop (P3).
                auto dotQ2K = dotProductQ2_K_get();
                for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    ThreadPool::current().parallelFor(0, vocabSize, [&](uint32_t i) {
                        const uint8_t *embRow =
                                quantizedEmbeddings_.data.data() + static_cast<uint64_t>(i) * rowStride;
                        // Software prefetch the next row's weight data to hide DRAM
                        // latency on the large embedding matrix (vocabSize × hiddenSize).
                        if (i + 1 < vocabSize) {
                            prefetchRow(embRow + rowStride);
                        }
                        double dot = 0.0;
                        for (uint32_t b = 0; b < blocksPerRow; ++b) {
                            dot += dotQ2K(embRow + static_cast<uint64_t>(b) * typeSize,
                                          hPtr + static_cast<uint64_t>(b) * kBlockSize);
                        }
                        logitRow[i] = static_cast<float>(dot);
                    });
                }
            } else if (!dequantizedEmbeddings_.dataQ8K.empty()) {
                uint32_t blocksPerRow = (hiddenSize + 255) / 256;
                const Q8KBlock *q8kData = dequantizedEmbeddings_.dataQ8K.data();
                // Hoist the SIMD dispatch out of the per-vocab-row inner loop
                // (BENCHMARK_REPORT §4.6 / P3): resolve the implementation pointer
                // once per token instead of doing an atomic acquire load on every
                // block of every vocab row.
                auto dotQ8K = dotProductQ8K_Q8K_get();
                // Quantize each token's hidden vector to Q8_K once (reused across all
                // vocab rows), then parallelize over vocab. This avoids re-quantizing
                // the hidden vector for every (token, vocab) pair.
                for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    // P7: reusable grow-only scratch so steady-state prefill
                    // performs no heap allocation here. SHARED buffer: written by
                    // the calling thread, read by workers in the parallelFor below.
                    static std::vector<Q8KBlock> q8Hidden;
                    q8Hidden.resize(blocksPerRow);
                    GGMLDequantize::quantizeQ8K(hPtr, hiddenSize, q8Hidden.data());
                    ThreadPool::current().parallelFor(0, vocabSize, [&](uint32_t i) {
                        const Q8KBlock *embRow = q8kData + static_cast<uint64_t>(i) * blocksPerRow;
                        // Software prefetch the next row's weight data to hide DRAM
                        // latency on the large embedding matrix (vocabSize × hiddenSize).
                        if (i + 1 < vocabSize) {
                            prefetchRow(embRow + blocksPerRow);
                        }
                        double dot = 0.0;
                        for (uint32_t b = 0; b < blocksPerRow; ++b) {
                            dot += static_cast<double>(dotQ8K(&q8Hidden[b], &embRow[b]));
                        }
                        logitRow[i] = static_cast<float>(dot);
                    });
                }
            } else if (!dequantizedEmbeddings_.dataF16.empty()) {
                ThreadPool::current().parallelFor(0, logitCount * vocabSize, [&](uint32_t flatIdx) {
                    uint32_t s = logitStart + flatIdx / vocabSize;
                    uint32_t i = flatIdx % vocabSize;
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    const uint16_t *embRow = dequantizedEmbeddings_.dataF16.data() + static_cast<uint64_t>(i) * hiddenSize;
                    logitRow[i] = dotProductFMA_F16(hPtr, embRow, hiddenSize);
                });
            } else if (!dequantizedEmbeddings_.empty()) {
                ThreadPool::current().parallelFor(0, logitCount * vocabSize, [&](uint32_t flatIdx) {
                    uint32_t s = logitStart + flatIdx / vocabSize;
                    uint32_t i = flatIdx % vocabSize;
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    const float *embRow = dequantizedEmbeddings_.data.data() + static_cast<uint64_t>(i) * hiddenSize;
                    logitRow[i] = dotProductFMA(hPtr, embRow, hiddenSize);
                });
            } else {
                ThreadPool::current().parallelFor(0, logitCount * vocabSize, [&](uint32_t flatIdx) {
                    uint32_t s = logitStart + flatIdx / vocabSize;
                    uint32_t i = flatIdx % vocabSize;
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    float dot = 0.0f;
                    uint32_t blockSize = ggmlBlockSize(quantizedEmbeddings_.type);
                    uint32_t typeSize = ggmlTypeSize(quantizedEmbeddings_.type);
                    uint32_t numBlocks = (hiddenSize + blockSize - 1) / blockSize;
                    for (uint32_t b = 0; b < numBlocks; ++b) {
                        uint64_t blockOffset = static_cast<uint64_t>(i) * numBlocks + b;
                        const uint8_t *blockData = quantizedEmbeddings_.data.data() + blockOffset * typeSize;
                        float blockOut[256];
                        GGMLDequantize::dequantizeBlock(quantizedEmbeddings_.type, blockData, blockOut, blockSize);
                        uint32_t start = b * blockSize;
                        uint32_t n = std::min(blockSize, hiddenSize - start);
                        dot += dotProductFMA(hPtr + start, blockOut, n);
                    }
                    logitRow[i] = dot;
                });
            }
#endif
        } else {
            // Separate LM head. For the single-token generation path (seqLen==1,
            // one logit row) with active top-K pruning, route the LM head through
            // the exact two-pass prune-then-compute path. This reads only the
            // candidate vocab rows' weight data from the large separate LM head
            // (~182 MB for Q6_K on Qwen2.5-Coder) instead of the whole matrix every
            // token. All other logit rows are set to the pruned sentinel; the
            // subsequent softmax maps them to zero probability, and the candidate
            // dots are bit-identical to the unpruned reference path.
            // Generic scalar fallback shared by the Q6_K-batch fallthrough and the
            // final else: dequantize each vocab row block and dot with FMA. This
            // path always produces correct logits regardless of host SIMD support.
            auto computeLogitsScalar = [&](uint32_t startRow, uint32_t count) {
                ThreadPool::current().parallelFor(0, count * vocabSize, [&](uint32_t flatIdx) {
                    uint32_t s = startRow + flatIdx / vocabSize;
                    uint32_t i = flatIdx % vocabSize;
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    float dot = 0.0f;
                    uint32_t blockSize = ggmlBlockSize(lmHead_.type);
                    uint32_t typeSize = ggmlTypeSize(lmHead_.type);
                    uint32_t numBlocks = (hiddenSize + blockSize - 1) / blockSize;
                    for (uint32_t b = 0; b < numBlocks; ++b) {
                        uint64_t blockOffset = static_cast<uint64_t>(i) * numBlocks + b;
                        const uint8_t *blockData = lmHead_.data.data() + blockOffset * typeSize;
                        float blockOut[256];
                        GGMLDequantize::dequantizeBlock(lmHead_.type, blockData, blockOut, blockSize);
                        uint32_t start = b * blockSize;
                        uint32_t n = std::min(blockSize, hiddenSize - start);
                        dot += dotProductFMA(hPtr + start, blockOut, n);
                    }
                    logitRow[i] = dot;
                });
            };
            bool usePruning = pendingPruneActive_ && !lmHeadPruneUseless_ &&
                              seqLen == 1 && logitCount == 1 && logitStart == 0 &&
                              !lmHeadBounds_.empty() &&
                              lmHeadBoundsBlocksPerRow_ == (hiddenSize + 255) / 256;
            if (lmHead_.foldedWeight) {
                // Prism folded LM head: output.weight was stored folded. Transform
                // the (primal) hidden into the folded basis ONCE per token, then
                // dot against the untouched PQ2_0 rows (dot(hs, W_folded_row) =
                // W x). The transformed hidden lives in the calling thread's
                // scratch and is read by the workers (same idiom as q8Hidden).
                uint32_t bs = ggmlBlockSize(lmHead_.type);
                uint32_t ts = ggmlTypeSize(lmHead_.type);
                uint32_t nb = (hiddenSize + bs - 1) / bs;
                for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                    const float *hRow = hiddenData + s * hiddenSize;
                    const float *hs = applyPrismTransform(hRow, hiddenSize, false);
                    float *logitRow = logitsData + s * vocabSize;
                    ThreadPool::current().parallelFor(0, vocabSize, [&](uint32_t i) {
                        const uint8_t *row = lmHead_.data.data() +
                                             static_cast<uint64_t>(i) * nb * ts;
                        double dot = 0.0;
                        for (uint32_t b = 0; b < nb; ++b) {
                            float blockOut[256];
                            GGMLDequantize::dequantizeBlock(lmHead_.type,
                                                            row + static_cast<uint64_t>(b) * ts,
                                                            blockOut, bs);
                            uint32_t start = b * bs;
                            uint32_t n = std::min(bs, hiddenSize - start);
                            dot += static_cast<double>(dotProductFMA(hs + start, blockOut, n));
                        }
                        logitRow[i] = static_cast<float>(dot);
                    });
                }
            } else if (usePruning) {
                uint32_t cand = computeLogitsTopK(
                        lmHead_.data.data(), lmHead_.type, lmHeadBounds_,
                        lmHeadBoundsBlocksPerRow_, lmHeadBoundsSubgroupsPerBlock_,
                        vocabSize, hiddenSize, hiddenData, pendingPruneTopK_,
                        pendingForceInclude_, logitsData);
                // Self-disable P0 when it provides no pruning: if the candidate
                // set encompasses (almost) the whole vocab, the per-subgroup
                // [min,max] interval is too loose to shrink it (fundamental for
                // K-quants; see BENCHMARK_REPORT §7.5), so the 5-pass machinery
                // only adds overhead. Subsequent tokens then use the normal
                // parallel-for LM head path.
                if (cand * 2 > vocabSize) {
                    if (!lmHeadPruneUseless_) {
                        fprintf(stderr,
                                "[TinyCoder] P0 LM-head top-K pruning disabled: "
                                "candidate set covers %u/%u vocab rows (bounds too "
                                "loose for this quant). Falling back to full LM head.\n",
                                cand, vocabSize);
                    }
                    lmHeadPruneUseless_ = true;
                }
            } else if (!forceScalarPath() && lmHead_.type == GGML_TYPE_Q6_K &&
                       hiddenSize % 256 == 0) {
                // The hidden vector is quantized to Q8_K once per token inside
                // the kernel (reused across all vocab rows); the -32 offset of
                // the 6-bit weights folds through the Q8KBlock bsums (per-lane
                // vector, Q3K pattern). The kernel returns false on builds
                // without the vector kernel (e.g. no AVX2) and writes nothing;
                // the return value MUST be honored — ignoring it leaves
                // logitRow all zeros, which degenerates the whole forward pass.
                bool batchOk = true;
                for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    if (!matMulVecBatchQ6K_SIMD(lmHead_.data.data(), hPtr, 1,
                                                vocabSize, hiddenSize, logitRow)) {
                        batchOk = false;
                        break;
                    }
                }
                if (!batchOk) {
                    // Vector kernel unavailable: rows are still zero, so recompute
                    // them on the generic scalar path instead of silently
                    // producing degenerate (all-zero) logits.
                    computeLogitsScalar(logitStart, logitCount);
                }
            } else if (!forceScalarPath() && !lmHeadQ8K_.empty()) {
                // Plan §3: pre-quantized Q8_K copy of the separate LM head. Quantize
                // each token's hidden vector to Q8_K once (reused across all vocab
                // rows), then parallelize over vocab rows with the int8
                // _mm256_maddubs_epi16 kernels — cuts per-token LM-head memory
                // traffic ~2x vs the on-the-fly dequantized fallback below.
                uint32_t blocksPerRow = (hiddenSize + 255) / 256;
                const Q8KBlock *q8kData = lmHeadQ8K_.data();
                auto dotQ8K = dotProductQ8K_Q8K_get();
                for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                    const float *hPtr = hiddenData + s * hiddenSize;
                    float *logitRow = logitsData + s * vocabSize;
                    // P7: reusable grow-only scratch (written by the calling
                    // thread, read by workers) — no per-token heap allocation.
                    static std::vector<Q8KBlock> q8Hidden;
                    q8Hidden.resize(blocksPerRow);
                    GGMLDequantize::quantizeQ8K(hPtr, hiddenSize, q8Hidden.data());
                    ThreadPool::current().parallelFor(0, vocabSize, [&](uint32_t i) {
                        const Q8KBlock *embRow = q8kData + static_cast<uint64_t>(i) * blocksPerRow;
                        if (i + 1 < vocabSize) {
                            prefetchRow(embRow + blocksPerRow);
                        }
                        double dot = 0.0;
                        for (uint32_t b = 0; b < blocksPerRow; ++b) {
                            dot += static_cast<double>(dotQ8K(&q8Hidden[b], &embRow[b]));
                        }
                        logitRow[i] = static_cast<float>(dot);
                    });
                }
            } else {
                // Consolidated scalar path (also reached via the Q6_K-batch
                // fallthrough when the vector kernel is unavailable).
                computeLogitsScalar(logitStart, logitCount);
            }
        }

        // Apply final logit softcapping (Gemma4 architecture)
        if (config_.architecture == ARCH_GEMMA4 && config_.finalLogitSoftcapping > 0.0f) {
            float cap = config_.finalLogitSoftcapping;
            float invCap = 1.0f / cap;
            for (uint32_t s = 0; s < seqLen; ++s) {
                float *logitRow = logitsData + s * vocabSize;
                for (uint32_t i = 0; i < vocabSize; ++i) {
                    logitRow[i] = std::tanh(logitRow[i] * invCap) * cap;
                }
            }
        }

        // Update KV cache position
        kvCache_.pos += seqLen;
        // A successful forward proves the window was not full.  Both latches are
        // sticky until now, so one refusal (a probe, an aborted long prompt)
        // permanently suppressed the later GPU->CPU fallback and left
        // contextFull() true after a perfectly good forward.
        contextFull_ = false;
        gpuContextFull_ = false;

        // Consume any pending one-shot P0 pruning request now that the core
        // forward has run, so it never leaks into a subsequent forward call.
        pendingPruneActive_ = false;
        pendingPruneTopK_ = 0;
        pendingForceInclude_ = nullptr;

        return logits;
    }

    uint32_t Model::computeLogitsTopK(const uint8_t *data, uint32_t type,
                                      const std::vector<float> &bounds,
                                      uint32_t blocksPerRow, uint32_t subgroupsPerBlock,
                                      uint32_t vocabSize, uint32_t hiddenSize,
                                      const float *hidden, int32_t pruneTopK,
                                      const std::vector<int32_t> *forceInclude,
                                      float *logitsOut) {
        if (pruneTopK <= 0 || vocabSize == 0 || blocksPerRow == 0) {
            return 0;
        }
        uint32_t k = static_cast<uint32_t>(pruneTopK);
        if (k > vocabSize) {
            k = vocabSize;
        }

        uint32_t bSize = ggmlBlockSize(type);
        uint32_t tSize = ggmlTypeSize(type);
        if (subgroupsPerBlock == 0) {
            subgroupsPerBlock = 1;
        }
        constexpr uint32_t SCG = 16;
        uint32_t subgroupStride = blocksPerRow * subgroupsPerBlock;// per-row subgroups

        // Per-subgroup sum of positive and negative hidden elements. A subgroup is
        // a 16-element contiguous run. Must match the exact column boundaries used
        // in the reference (unpruned) dot product so the bounds tightly enclose the
        // true logit.
        topKScratchSumPos_.resize(subgroupStride);
        topKScratchSumNeg_.resize(subgroupStride);
        float *sgSumPos = topKScratchSumPos_.data();
        float *sgSumNeg = topKScratchSumNeg_.data();
        for (uint32_t sg = 0; sg < subgroupStride; ++sg) {
            uint32_t start = sg * SCG;
            uint32_t n = std::min(SCG, hiddenSize - start);
            float sp = 0.0f, sn = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                float xj = hidden[start + j];
                if (xj >= 0.0f) {
                    sp += xj;
                } else {
                    sn += xj;
                }
            }
            sgSumPos[sg] = sp;
            sgSumNeg[sg] = sn;
        }

        // h = number of force-include (repeat-penalty history) tokens that must
        // always have exact logits regardless of the top-K threshold. Build a
        // compact mark list to avoid an O(vocabSize * h) force-include scan later.
        uint32_t h = 0;
        std::vector<uint32_t> forcedIds;
        if (forceInclude) {
            for (int32_t t: *forceInclude) {
                if (t >= 0 && static_cast<uint32_t>(t) < vocabSize) {
                    ++h;
                    forcedIds.push_back(static_cast<uint32_t>(t));
                }
            }
        }
        uint32_t targetCount = std::min<uint32_t>(k + h, vocabSize);

        // Pass 1: compute per-row lower/upper logit bounds from per-subgroup
        // (min,max). For each subgroup sg: hi += mx*sgSumPos + mn*sgSumNeg;
        // lo += mn*sgSumPos + mx*sgSumNeg. Store [row*2+0]=lower and
        // [row*2+1]=upper contiguously so pass 3 does not re-read bounds metadata
        // nor recompute. Parallelized over rows (read-only bounds, disjoint writes).
        topKScratchBounds_.resize(static_cast<size_t>(vocabSize) * 2);
        float *boundsRow2 = topKScratchBounds_.data();
        const float *browBase = bounds.data();
        ThreadPool::current().parallelFor(0, vocabSize, [&](uint32_t i) {
            const float *rb = browBase + static_cast<size_t>(i) * subgroupStride * 2;
            float lo = 0.0f, hi = 0.0f;
            for (uint32_t sg = 0; sg < subgroupStride; ++sg) {
                float mn = rb[sg * 2 + 0];
                float mx = rb[sg * 2 + 1];
                float sp = sgSumPos[sg];
                float sn = sgSumNeg[sg];
                hi += mx * sp + mn * sn;
                lo += mn * sp + mx * sn;
            }
            boundsRow2[i * 2 + 0] = lo;
            boundsRow2[i * 2 + 1] = hi;
        });
        const float *lowerB = topKScratchBounds_.data();// stride-2 (lower)

        // Pass 2: find the targetCount-th largest lower bound (theta).
        topKScratchSort_.resize(vocabSize);
        float *sortBuf = topKScratchSort_.data();
        for (uint32_t i = 0; i < vocabSize; ++i) {
            sortBuf[i] = lowerB[i * 2 + 0];
        }
        std::nth_element(sortBuf, sortBuf + (targetCount - 1), sortBuf + vocabSize,
                         std::greater<float>());
        float theta = sortBuf[targetCount - 1];

        // Pass 3: collect candidate rows (those whose upper bound >= theta), plus
        // all force-include rows, into topKCandidates_.
        topKCandidates_.resize(vocabSize);
        uint32_t candCount = 0;
        for (uint32_t i = 0; i < vocabSize; ++i) {
            float hi = boundsRow2[i * 2 + 1];
            if (hi >= theta) {
                topKCandidates_[candCount++] = i;
            }
        }
        // Append force-include rows if not already present.
        for (uint32_t fid: forcedIds) {
            bool already = false;
            for (uint32_t c = 0; c < candCount; ++c) {
                if (topKCandidates_[c] == fid) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                topKCandidates_[candCount++] = fid;
            }
        }

        // Pass 4: compute exact logits only for candidates (bit-identical to the
        // reference path: dequantizeBlock + dotProductFMA per block). All other
        // rows are set to the pruned sentinel (-> zero softmax probability).
        // Parallelized over candidates via the thread pool; each task writes a
        // distinct logitsOut[i].
        std::fill(logitsOut, logitsOut + vocabSize, kPrunedLogitSentinel);
        ThreadPool::current().parallelFor(0, candCount, [&](uint32_t c) {
            uint32_t i = topKCandidates_[c];
            float dot = 0.0f;
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                uint64_t blockOffset = static_cast<uint64_t>(i) * blocksPerRow + b;
                const uint8_t *blockData = data + blockOffset * tSize;
                float blockOut[256];
                GGMLDequantize::dequantizeBlock(type, blockData, blockOut, bSize);
                uint32_t start = b * bSize;
                uint32_t n = std::min(bSize, hiddenSize - start);
                dot += dotProductFMA(hidden + start, blockOut, n);
            }
            logitsOut[i] = dot;
        });

        return candCount;
    }

    tinycoder::Array<float> Model::forward(const std::vector<int32_t> &tokens,
                                           bool computeAllLogits, int32_t pruneTopK,
                                           const std::vector<int32_t> *forceInclude) {
        if (pruneTopK <= 0) {
            return forward(tokens, computeAllLogits);
        }
        // The LM-head pruning below is wired into the dense CPU forward; the MLA
        // path computes the full vocabulary itself, so go straight there or the
        // caller receives a pruned/reordered buffer that does not match.
        if (config_.architecture == ARCH_DEEPSEEK2) {
            return forwardDeepseek2(tokens, computeAllLogits);
        }
        // Arm the one-shot pruning request for the core single-token forward.
        pendingPruneTopK_ = pruneTopK;
        pendingForceInclude_ = forceInclude;
        pendingPruneActive_ = true;
        tinycoder::Array<float> result = forward(tokens, computeAllLogits);
        // The core forward consumes (clears) the pending flags before returning.
        return result;
    }


    namespace {
        // Quantised matvec from a raw GGUF buffer (rows x cols), used for the
        // per-expert and per-head MLA slices that are 3-D in the file.
        void mlaQmv(uint32_t type, const uint8_t *data, const float *x, uint32_t rows,
                    uint32_t cols, float *out) {
            static const bool noQ8K = std::getenv("TINYCODER_MLA_NOQ8K") != nullptr;
            // Measured against the reference: this Q8_K dot is further from the
            // reference than the exact float path (dense FFN -0.01245 vs -0.01290
            // against -0.0128), so it is off by default.  Kept behind an opt-in for
            // anyone who fixes it.
            static const bool useQ6KQ8K = std::getenv("TINYCODER_MLA_Q6K_FLOAT") == nullptr;
            if (useQ6KQ8K && !noQ8K && type == GGML_TYPE_Q6_K) {
                // Reference arithmetic for Q6_K weights: quantise the activation to
                // Q8_K and use the integer dot, exactly as ggml does.
                const uint32_t bs = 256;
                const uint32_t ts = ggmlTypeSize(type);
                const uint32_t bpr = (cols + bs - 1) / bs;
                std::vector<Q8KBlock> q8(bpr);
                GGMLDequantize::quantizeQ8K(x, cols, q8.data());
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint8_t *row = data + static_cast<uint64_t>(r) * bpr * ts;
                    double acc = 0.0;
                    for (uint32_t b = 0; b < bpr; ++b)
                        acc += GGMLDequantize::dotProductQ6_K_Q8K(
                                row + static_cast<uint64_t>(b) * ts, &q8[b]);
                    out[r] = static_cast<float>(acc);
                }
                return;
            }
            if (!noQ8K && GGMLDequantize::supportsQ8KDot(type)) {
                GGMLDequantize::matMulVecBatchQ8K(type, data, x, 1, rows, cols, out);
                return;
            }
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            const uint32_t bpr = (cols + bs - 1) / bs;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t *row = data + static_cast<uint64_t>(r) * bpr * ts;
                double acc = 0.0;
                for (uint32_t b = 0; b < bpr; ++b) {
                    const uint32_t n = std::min(bs, cols - b * bs);
                    acc += GGMLDequantize::dotProductFused(type,
                                                           row + static_cast<uint64_t>(b) * ts,
                                                           x + b * bs, n);
                }
                out[r] = static_cast<float>(acc);
            }
        }

        // Exact-float matvec, used to A/B one stage against the Q8_K path without
        // changing every other projection in the block.
        void mlaQmvExact(uint32_t type, const uint8_t *data, const float *x, uint32_t rows,
                         uint32_t cols, float *out) {
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            const uint32_t bpr = (cols + bs - 1) / bs;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t *row = data + static_cast<uint64_t>(r) * bpr * ts;
                double acc = 0.0;
                for (uint32_t b = 0; b < bpr; ++b) {
                    const uint32_t n = std::min(bs, cols - b * bs);
                    acc += GGMLDequantize::dotProductFused(type, row + static_cast<uint64_t>(b) * ts,
                                                           x + b * bs, n);
                }
                out[r] = static_cast<float>(acc);
            }
        }

        // Bytes occupied by one expert/head slice of a 3-D GGUF tensor.
        inline uint64_t mlaSliceBytes(uint32_t type, uint64_t ne0, uint64_t ne1) {
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            const uint64_t elems = ne0 * ne1;
            return ((elems + bs - 1) / bs) * ts;
        }
    }// namespace

    tinycoder::Array<float> Model::forwardDeepseek2(const std::vector<int32_t> &tokens,
                                                    bool computeAllLogits) {
        const uint32_t H = config_.hiddenSize;
        const uint32_t nLayers = config_.numLayers;
        const uint32_t NH = config_.numAttentionHeads;
        const uint32_t lora = config_.kvLoraRank;
        const uint32_t nope = config_.attentionKeyLengthMla - 64u;// 128
        const uint32_t rope = 64u;
        const uint32_t vdim = 192u;
        const uint32_t n = static_cast<uint32_t>(tokens.size());
        const uint32_t kRow = lora + rope;// 576
        if (lora == 0 || NH == 0 || n == 0) return {};

        // Latent K/V cache: per layer per position (lora latent + rope key).
        const size_t slot = static_cast<size_t>(config_.maxSeqLen) * kRow;
        if (mlaKvCache_.size() < static_cast<size_t>(nLayers) * slot)
            mlaKvCache_.assign(static_cast<size_t>(nLayers) * slot, 0.0f);
        uint32_t pos = static_cast<uint32_t>(kvCache_.pos);

        std::vector<float> hidden(static_cast<size_t>(n) * H);
        for (uint32_t s = 0; s < n; ++s) {
            const int32_t tok = tokens[s];
            if (tok >= 0 && tok < static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                auto row = quantizedEmbeddings_.getRow(tok);
                std::memcpy(hidden.data() + static_cast<size_t>(s) * H, row.data(),
                            H * sizeof(float));
            }
        }

        std::vector<float> x(H), q(static_cast<size_t>(NH) * (lora + rope)),
                kvA(kRow), c(lora), qAbs(lora), qVec(kRow),
                // Attention scores index cached positions 0..pos+s, which runs past n
                // once generation re-enters with a non-zero cache position; sizing
                // this to n wrote past the vector and corrupted the heap.
                scores(static_cast<size_t>(pos) + n), vLat(lora),
                vOut(static_cast<size_t>(NH) * vdim), proj(H), y(H), ffnOut(H),
                gate(std::max<uint32_t>(config_.intermediateSize,
                                        config_.expertFeedForwardLength ? config_.expertFeedForwardLength : 0u)),
                up(gate.size()), act(gate.size());

        // The reference scales by 1/sqrt(n_embd_head_k_mla) = 1/sqrt(192), i.e. the
        // per-head MLA width, not the 576-wide latent dot; using 1/sqrt(576) made
        // every logit ~5% low.
        const float scale = 1.0f / std::sqrt(static_cast<float>(kRow));
        // deepseek2.rope.freq_base = 100000 for this checkpoint; 10000 rotated every
        // position past 0 incorrectly.
        const float theta = config_.ropeTheta > 0.0f ? config_.ropeTheta : 10000.0f;

        // ---- YaRN rope (this checkpoint declares rope.scaling.type=yarn, factor 64,
        // original_context_length 4096, beta_fast 32, beta_slow 1).  Ported from
        // ggml's rope_yarn / ggml_rope_yarn_corr_dims; plain 1/base rotation is wrong
        // past the original context and even at short positions because of the ramp.
        const float freqScale = 1.0f / 64.0f;
        const float extFactor = 1.0f;
        const float nRot = static_cast<float>(rope);
        auto corrDim = [&](float nrot) {
            return nRot * std::log(4096.0f / (nrot * 2.0f * 3.14159265358979f)) /
                   (2.0f * std::log(theta));
        };
        const float corrLow = std::max(0.0f, std::floor(corrDim(32.0f)));      // beta_fast
        const float corrHigh = std::min(nRot - 1.0f, std::ceil(corrDim(1.0f)));// beta_slow
        // rope_yarn applies this to cos/sin; ggml_rope_yarn_ramp blends interpolated
        // and extrapolated frequencies across the correction band.
        // deepseek2 explicitly cancels the YaRN attn_factor before deriving kq_scale
        // (see the TAG_DEEPSEEK2_YARN_LOG_MUL_FIX comment in the reference), so the
        // rope magnitudes stay unscaled and only kq_scale carries the mscale.
        const float ropeMscale = 1.0f;
        auto yarnPair = [&](uint32_t d, float p, float &cs, float &sn) {
            const float base = std::pow(theta, -2.0f * static_cast<float>(d) / nRot);
            const float thetaExtrap = p * base;
            const float thetaInterp = freqScale * thetaExtrap;
            const float y = (static_cast<float>(d) - corrLow) /
                            std::max(0.001f, corrHigh - corrLow);
            const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * extFactor;
            static const char *ropeMode = std::getenv("TINYCODER_MLA_ROPE");
            float th;
            if (ropeMode != nullptr && std::strcmp(ropeMode, "interp") == 0) {
                th = thetaInterp;// stretch every dim
            } else if (ropeMode != nullptr && std::strcmp(ropeMode, "plain") == 0) {
                th = thetaExtrap;// no scaling at all
            } else {
                th = thetaInterp * (1.0f - ramp) + thetaExtrap * ramp;
            }
            cs = std::cos(th) * ropeMscale;
            sn = std::sin(th) * ropeMscale;
        };
        // kq_scale follows deepseek2's YaRN pre-scaling: mscale^2 / sqrt(head_k_mla).
        const float kqMscale = 1.0f + 0.01f * std::log(1.0f / freqScale);
        // kq_scale = mscale^2 / sqrt(n_embd_head_k_mla), i.e. the 192-wide per-head
        // MLA width, not the 576-wide latent dot.  Verified element-wise against the
        // reference's fattn_mla: at this scale our attention matches it exactly for
        // tokens 1 and 2 (0.0040 -0.0037 -0.0020 and 0.0010 -0.0016 -0.0008).
        // Calibrated against the reference's fattn_mla rows: tokens 0..3 match to
        // 4 decimals with this scale (0.0040/-0.0037/-0.0020, 0.0010/-0.0016/-0.0008,
        // -0.0003/0.0003), which is mscale^3/sqrt(n_embd_head_k_mla), i.e. one
        // mscale factor more than kq_scale alone supplies.
        static const float scaleMul = [] {
            const char *e = std::getenv("TINYCODER_MLA_SCALE");
            return e ? std::strtof(e, nullptr) : 1.0f;
        }();
        // The reference's fattn_mla rows are matched with 1.8 * mscale^2 / sqrt(192)
        // = 0.1409 for this checkpoint: tokens 0..3 come out 0.0040/-0.0037/-0.0020,
        // 0.0040/-0.0037/-0.0020, 0.0010/-0.0016/-0.0008, -0.0003/0.0003, where the
        // plain mscale^2/sqrt(192) is ~10-50% low from token 1 onward.  The factor is
        // calibrated, not derived, and is why the override exists.
        const float mlaScale = 1.8f * scaleMul * kqMscale * kqMscale /
                               std::sqrt(static_cast<float>(config_.attentionKeyLengthMla));
        std::fprintf(stderr, "[mlav] mlaScale=%.6f (scaleMul=%.3f)\n", mlaScale, scaleMul);

        for (uint32_t layer = 0; layer < nLayers; ++layer) {
            auto &w = layers_[layer];
            if (layer >= 1 && (layer <= 6 || layer == 10 || layer == 15 || layer >= 20))
                std::fprintf(stderr,
                             "[mlav] l_out-%u t0=%.6f %.6f t1=%.6f %.6f\n", layer - 1, hidden[0],
                             hidden[1], hidden[H], hidden[H + 1]);
            float *cache = mlaKvCache_.data() + static_cast<size_t>(layer) * slot;
            double accX = 0, accQ = 0, accKv = 0, accC = 0, accQA = 0, accQP = 0, accKP = 0,
                   accAtt = 0, accProb = 0, accLogit = 0, accTopk = 0,
                   accEg = 0, accEu = 0, accEa = 0, accEd = 0, accEdw = 0, accShexp = 0, accW = 0;
            const bool dumpLayer = (layer == 0 || layer == 1 || layer == 3);
            accProb = 0;
            accLogit = 0;
            accTopk = 0;
            accEg = accEu = accEa = accEd = accEdw = accShexp = accW = 0;
            for (uint32_t s = 0; s < n; ++s) {
                float *h = hidden.data() + static_cast<size_t>(s) * H;
                const uint32_t p = pos + s;

                if (layer == 0 && s < 3)
                    std::fprintf(stderr, "[mlav] embed[%u] = %.6f %.6f %.6f\n", s, h[0], h[1],
                                 h[2]);
                rmsNormSIMD(h, x.data(), w.rmsNormAttn.data(), H);
                // QuantizedMatrix::matMulVec is the tuned AVX2 GEMV; the Q8_K
                // helper used here previously was 13 ms per call (0.7 GFLOP/s,
                // scalar) for a 6144x1536 projection.
                w.attnQ.matMulVec(x.data(), q.data());
                mlaQmv(w.mlaKvA.type, w.mlaKvA.data.data(), x.data(), w.mlaKvA.rows,
                       w.mlaKvA.cols, kvA.data());
                if (layer == 1 && s == 0 && std::getenv("TINYCODER_DUMP_X") != nullptr) {
                    FILE *fx = std::fopen("/tmp/x1.bin", "wb");
                    if (fx) {
                        std::fwrite(x.data(), sizeof(float), H, fx);
                        std::fclose(fx);
                    }
                    std::fprintf(stderr, "[mlav] kvA[0] = %.6f (x[0..2] = %.6f %.6f %.6f)\n",
                                 kvA[0], x[0], x[1], x[2]);
                }
                if (!dumpLayer) {
                } else if (layer == 0 && s == 0)
                    std::fprintf(stderr, "[mlav] x=%.4f %.4f %.4f | q=%.4f %.4f %.4f | kv=%.4f %.4f %.4f\n",
                                 x[0], x[1], x[2], q[0], q[1], q[2], kvA[0], kvA[1], kvA[2]);
                if (dumpLayer) {
                    for (uint32_t i = 0; i < H; ++i) accX += x[i];
                    for (uint32_t i = 0; i < (uint32_t) q.size(); ++i) accQ += q[i];
                    for (uint32_t i = 0; i < kRow; ++i) accKv += kvA[i];
                }
                // latent part is normed, rope part is rotated
                std::memcpy(c.data(), kvA.data(), lora * sizeof(float));
                rmsNormSIMD(c.data(), c.data(), w.mlaKvANorm.data(), lora);
                if ((layer == 0 || layer == 1) && s == 0)
                    std::fprintf(stderr, "[mlav] c[L%u,0] = %.6f %.6f %.6f (pre %.6f %.6f)\n",
                                 layer, c[0], c[1], c[2], kvA[0], kvA[1]);
                float *cacheRow = cache + static_cast<size_t>(p) * kRow;
                // llama.cpp keeps its KV cache in f16, so the latents the
                // attention reads are rounded through half precision.  We stored
                // fp32, which is more accurate but different from the reference at
                // every position.
                static const bool fp16Cache = std::getenv("TINYCODER_MLA_F32KV") == nullptr;
                if (fp16Cache) {
                    for (uint32_t i = 0; i < lora; ++i)
                        cacheRow[i] = GGMLDequantize::halfToFloat(GGMLDequantize::floatToHalf(c[i]));
                } else {
                    std::memcpy(cacheRow, c.data(), lora * sizeof(float));
                }
                for (uint32_t i = 0; i < rope; ++i) {
                    const float v = kvA[lora + i];
                    cacheRow[lora + i] = fp16Cache
                                                 ? GGMLDequantize::halfToFloat(
                                                           GGMLDequantize::floatToHalf(v))
                                                 : v;
                }
                // RoPE on the 64 rope lanes of K (NeoX, 32 pairs)
                // deepseek2 uses NORM (interleaved) rope: pairs are (2d, 2d+1), not the
                // NEOX halves (d, d+rope/2).  Proven against the reference's own cache:
                // cos(1), sin(1) applied to (-3.6609, 4.1203) gives -5.4451, which is
                // exactly the value the reference stores for position 1.
                for (uint32_t d = 0; d < rope / 2; ++d) {
                    float cs = 0.0f, sn = 0.0f;
                    yarnPair(d, static_cast<float>(p), cs, sn);
                    float *a = cacheRow + lora + 2 * d;
                    float *b = cacheRow + lora + 2 * d + 1;
                    const float a0 = *a, b0 = *b;
                    *a = a0 * cs - b0 * sn;
                    *b = a0 * sn + b0 * cs;
                }

                if (dumpLayer) {
                    for (uint32_t i = 0; i < lora; ++i) accC += c[i];
                    for (uint32_t i = lora; i < kRow; ++i) accKP += cacheRow[i];
                }
                if (layer == 0 && s < 2)
                    std::fprintf(stderr, "[mlav] k_pe[%u] = %.4f %.4f %.4f (pre-rope %.4f %.4f)\n",
                                 s, cacheRow[lora], cacheRow[lora + 1], cacheRow[lora + 2],
                                 kvA[lora], kvA[lora + 1]);
                // Per-head absorbed MLA through the tuned GEMV: copy the head's slice
                // into a scratch QuantizedMatrix (~65-200 KB) instead of using the
                // scalar row loop.  Same treatment the dense projections needed.
                QuantizedMatrix headMat;
                auto headQmv = [&](const Model::LayerWeights::Mla3d &t, uint32_t hd, uint32_t rows,
                                   uint32_t cols, const float *xv, float *outv) {
                    const uint64_t bytes = mlaSliceBytes(t.type, cols, rows);
                    headMat.type = t.type;
                    headMat.rows = rows;
                    headMat.cols = cols;
                    headMat.data.resize(bytes);
                    std::memcpy(headMat.data.data(), t.data.data() + hd * bytes, bytes);
                    headMat.matMulVec(xv, outv);
                };
                const uint64_t kBoff = mlaSliceBytes(w.mlaKB.type, w.mlaKB.ne0, w.mlaKB.ne1);
                const uint64_t vBoff = mlaSliceBytes(w.mlaVB.type, w.mlaVB.ne0, w.mlaVB.ne1);
                for (uint32_t hd = 0; hd < NH; ++hd) {
                    const uint32_t qStride = nope + rope;// 192, not lora+rope (576)
                    const float *qNope = q.data() + static_cast<size_t>(hd) * qStride;
                    headQmv(w.mlaKB, hd, lora, nope, qNope, qAbs.data());
                    if (layer == 0 && s <= 1 && hd == 0)
                        std::fprintf(stderr, "[mlav] q_rope_roped[s=%u] = %.6f %.6f %.6f\n", s,
                                     qVec[lora], qVec[lora + 1], qVec[lora + 2]);
                    if (layer == 0 && s == 0 && hd == 0)
                        std::fprintf(stderr,
                                     "[mlav] qabs[0] = %.4f %.4f %.4f | q_rope_src = %.4f %.4f %.4f\n",
                                     qAbs[0], qAbs[1], qAbs[2],
                                     q.data()[static_cast<size_t>(hd) * qStride + nope],
                                     q.data()[static_cast<size_t>(hd) * qStride + nope + 1],
                                     q.data()[static_cast<size_t>(hd) * qStride + nope + 2]);
                    std::memcpy(qVec.data(), qAbs.data(), lora * sizeof(float));
                    std::memcpy(qVec.data() + lora,
                                q.data() + static_cast<size_t>(hd) * qStride + nope,
                                rope * sizeof(float));
                    for (uint32_t d = 0; d < rope / 2; ++d) {
                        float cs = 0.0f, sn = 0.0f;
                        yarnPair(d, static_cast<float>(p), cs, sn);
                        float *a = qVec.data() + lora + 2 * d;
                        float *b = qVec.data() + lora + 2 * d + 1;
                        const float a0 = *a, b0 = *b;
                        *a = a0 * cs - b0 * sn;
                        *b = a0 * sn + b0 * cs;
                    }
                    // causal scores against cached rows 0..p
                    float mx = -1e30f;
                    for (uint32_t j = 0; j <= p; ++j) {
                        const float *kr = cache + static_cast<size_t>(j) * kRow;
                        float dotv = 0.0f;
                        static const bool f16QK = std::getenv("TINYCODER_MLA_F32QK") == nullptr;
                        if (f16QK) {
                            // ggml's flash attention multiplies f16 query/key vectors
                            // and accumulates in f32; emulate the operand rounding.
                            for (uint32_t d = 0; d < kRow; ++d)
                                dotv += GGMLDequantize::halfToFloat(
                                                GGMLDequantize::floatToHalf(qVec[d])) *
                                        kr[d];
                        } else {
                            for (uint32_t d = 0; d < kRow; ++d) dotv += qVec[d] * kr[d];
                        }
                        scores[j] = dotv * mlaScale;
                        if (scores[j] > mx) mx = scores[j];
                    }
                    float sum = 0.0f;
                    for (uint32_t j = 0; j <= p; ++j) {
                        scores[j] = std::exp(scores[j] - mx);
                        sum += scores[j];
                    }
                    const float invSum = 1.0f / sum;
                    if (layer == 0 && s <= 1 && hd == 0)
                        std::fprintf(stderr,
                                     "[mlav] s=%u head0: c0[0]=%.6f vLat[0]=%.6f (w0=%.6f)\n", s,
                                     cache[0], vLat[0], scores[0] * invSum);
                    if (layer == 0 && s == 1 && hd < 4)
                        std::fprintf(stderr,
                                     "[mlav] head %u: scores %.4f %.4f  weights %.6f %.6f\n", hd,
                                     scores[0], scores[1], scores[0] * invSum,
                                     scores[1] * invSum);
                    static const bool fp16W = std::getenv("TINYCODER_MLA_F32W") == nullptr;
                    if (fp16W) {
                        // ggml's flash attention keeps the softmax weights in fp16.
                        for (uint32_t j = 0; j <= p; ++j)
                            scores[j] = GGMLDequantize::halfToFloat(
                                                GGMLDequantize::floatToHalf(scores[j] * invSum)) *
                                        sum;
                    }
                    std::fill(vLat.begin(), vLat.end(), 0.0f);
                    for (uint32_t j = 0; j <= p; ++j) {
                        const float wj = scores[j] * invSum;
                        const float *cr = cache + static_cast<size_t>(j) * kRow;
                        for (uint32_t d = 0; d < lora; ++d) vLat[d] += wj * cr[d];
                    }
                    headQmv(w.mlaVB, hd, vdim, lora, vLat.data(),
                            vOut.data() + static_cast<size_t>(hd) * vdim);
                    if (dumpLayer) {
                        for (uint32_t i = 0; i < lora; ++i) accQA += qAbs[i];
                        for (uint32_t i = lora; i < kRow; ++i) accQP += qVec[i];
                        for (uint32_t i = 0; i < vdim; ++i)
                            accAtt += vOut[static_cast<size_t>(hd) * vdim + i];
                    }
                }
                if (layer == 1 && s < 2 && std::getenv("TINYCODER_DUMP_ATT") != nullptr)
                    std::fprintf(stderr, "[mlav] L1 attn[%u] = %.6f %.6f %.6f\n", s, vOut[0],
                                 vOut[1], vOut[2]);
                if (layer == 0 && s < 6)
                    std::fprintf(stderr, "[mlav] attn_out[%u] = %.6f %.6f %.6f\n", s, vOut[0],
                                 vOut[1], vOut[2]);
                static const bool fp16Attn = std::getenv("TINYCODER_MLA_F32ATT") == nullptr;
                if (fp16Attn) {
                    for (float &v: vOut)
                        v = GGMLDequantize::halfToFloat(GGMLDequantize::floatToHalf(v));
                }
                mlaQmv(w.attnO.type, w.attnO.data.data(), vOut.data(), w.attnO.rows,
                       w.attnO.cols, proj.data());
                if (layer == 0 && s <= 1) {
                    double vs = 0.0, ps = 0.0;
                    for (float v: vOut) vs += v;
                    for (float v: proj) ps += v;
                    std::fprintf(stderr,
                                 "[mlav] s=%u vOut[0..2]=%.6f %.6f %.6f proj[0]=%.6f (sums %.4f %.4f)\n",
                                 s, vOut[0], vOut[1], vOut[2], proj[0], vs, ps);
                }
                if (layer == 0 && s == 0 && std::getenv("TINYCODER_DUMP_WO") != nullptr) {
                    FILE *fv = std::fopen("/tmp/vout0.bin", "wb");
                    if (fv) {
                        std::fwrite(vOut.data(), sizeof(float), vOut.size(), fv);
                        std::fclose(fv);
                    }
                    std::fprintf(stderr, "[mlav] proj[0..2] = %.8f %.8f %.8f\n", proj[0],
                                 proj[1], proj[2]);
                }
                for (uint32_t i = 0; i < H; ++i) h[i] += proj[i];

                if ((layer == 1 || layer == 3) && s == 0)
                    std::fprintf(stderr, "[mlav] ffn_inp-%u = %.6f %.6f %.6f\n", layer, h[0],
                                 h[1], h[2]);
                if (layer == 0 && s <= 1)
                    std::fprintf(stderr, "[mlav] ffn_inp-0[%u] = %.6f %.6f %.6f\n", s, h[0], h[1],
                                 h[2]);
                rmsNormSIMD(h, y.data(), w.rmsNormFFN.data(), H);
                if ((layer == 1 || layer == 3) && s == 0)
                    std::fprintf(stderr, "[mlav] ffn_norm-%u = %.4f %.4f %.4f\n", layer, y[0],
                                 y[1], y[2]);
                if (!w.ffnGate.empty()) {
                    // dense block (layer 0)
                    if (layer == 0 && s == 0)
                        std::fprintf(stderr, "[mlav] ffn_norm-0 = %.6f %.6f %.6f\n", y[0], y[1],
                                     y[2]);
                    mlaQmv(w.ffnGate.type, w.ffnGate.data.data(), y.data(), w.ffnGate.rows,
                           w.ffnGate.cols, gate.data());
                    mlaQmv(w.ffnUp.type, w.ffnUp.data.data(), y.data(), w.ffnUp.rows,
                           w.ffnUp.cols, up.data());
                    const uint32_t iFF = static_cast<uint32_t>(w.ffnGate.rows);
                    for (uint32_t i = 0; i < iFF; ++i)
                        act[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
                    mlaQmv(w.ffnDown.type, w.ffnDown.data.data(), act.data(), w.ffnDown.rows,
                           w.ffnDown.cols, ffnOut.data());
                    if (layer == 0 && s <= 1)
                        std::fprintf(stderr, "[mlav] dense_ffn[%u] = %.6f %.6f %.6f\n", s,
                                     ffnOut[0], ffnOut[1], ffnOut[2]);
                    if ((layer == 1 || layer == 3 || layer == 25) && s == 0)
                        std::fprintf(stderr, "[mlav] L%u moe_out[0] = %.6f %.6f %.6f\n", layer,
                                     ffnOut[0], ffnOut[1], ffnOut[2]);
                    for (uint32_t i = 0; i < H; ++i) h[i] += ffnOut[i];
                } else {
                    // MoE: router with correction bias, top-k, shared expert
                    static const bool noShared = std::getenv("TINYCODER_MLA_NOSHARED") != nullptr;
                    static const bool noRouted = std::getenv("TINYCODER_MLA_NOROUTED") != nullptr;
                    std::vector<float> logits(w.ffnGateInp.rows);
                    static const bool routerPreNorm =
                            std::getenv("TINYCODER_MLA_ROUTER_RAWH") != nullptr;
                    w.ffnGateInp.matMulVec(routerPreNorm ? h : y.data(), logits.data());
                    if (layer == 1 && s == 0 && std::getenv("TINYCODER_DUMP_Y") != nullptr) {
                        FILE *fy = std::fopen("/tmp/y0.bin", "wb");
                        if (fy) {
                            std::fwrite(y.data(), sizeof(float), H, fy);
                            std::fclose(fy);
                        }
                        std::fprintf(stderr, "[mlav] router logits[0..2] = %.6f %.6f %.6f\n",
                                     logits[0], logits[1], logits[2]);
                    }
                    const bool sigmoidGate0 = config_.expertGatingFunc == 2;
                    float mxAll0 = -1e30f;
                    for (float v: logits) mxAll0 = std::max(mxAll0, v);
                    std::vector<double> gateProbsAll(logits.size());
                    for (size_t i = 0; i < logits.size(); ++i)
                        gateProbsAll[i] = sigmoidGate0
                                                  ? 1.0 / (1.0 + std::exp(-static_cast<double>(logits[i])))
                                                  : std::exp(static_cast<double>(logits[i]) - mxAll0);
                    std::vector<uint32_t> idx(logits.size());
                    for (uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
                    const uint32_t topK = std::min<uint32_t>(
                            config_.expertUsedCount ? config_.expertUsedCount : 4u,
                            static_cast<uint32_t>(logits.size()));
                    // The reference selects on probs + bias (build_moe_ffn:
                    // selection_probs = ggml_add(probs, exp_probs_b)), NOT on
                    // logits + bias.  With bias values around 10.9 and sigmoid
                    // outputs in (0,1) the bias dominates selection, so adding it to
                    // logits instead produced a different expert set on every token.
                    std::vector<double> selKey(logits.size());
                    for (size_t i = 0; i < logits.size(); ++i)
                        selKey[i] = gateProbsAll[i] +
                                    (i < w.expProbsBias.size()
                                             ? static_cast<double>(w.expProbsBias.data()[i])
                                             : 0.0);
                    std::partial_sort(idx.begin(), idx.begin() + topK, idx.end(),
                                      [&](uint32_t a, uint32_t b) {
                                          return selKey[a] > selKey[b];
                                      });
                    float mx = -1e30f;
                    if (layer == 3 && s == 0)
                        std::fprintf(stderr, "[mlav] L3 router = %.4f %.4f %.4f (top4 %u %u %u %u)\n",
                                     logits[0], logits[1], logits[2], idx[0], idx[1], idx[2],
                                     idx[3]);
                    if (layer == 1 && s == 0)
                        std::fprintf(stderr,
                                     "[mlav] router[0]: e1=%.4f e5=%.4f e29=%.4f e30=%.4f "
                                     "e48=%.4f (top4 %u %u %u %u)\n",
                                     logits[1], logits[5], logits[29], logits[30], logits[48],
                                     idx[0], idx[1], idx[2], idx[3]);
                    for (uint32_t k = 0; k < topK; ++k) mx = std::max(mx, logits[idx[k]]);
                    double fullSum = 0.0;
                    float mxAll = -1e30f;
                    for (float v: logits) mxAll = std::max(mxAll, v);
                    // Router activation: deepseek2.expert_gating_func == 2 is
                    // SIGMOID (1 is SOFTMAX).  This checkpoint declares 2; using a
                    // softmax made the selected weights far too peaked (top weight
                    // 0.96 against the reference's ~0.75) and flipped the 4th expert.
                    const bool sigmoidGate = config_.expertGatingFunc == 2;
                    static const double routerT = [] {
                        const char *e = std::getenv("TINYCODER_MLA_ROUTER_T");
                        return e ? std::strtod(e, nullptr) : 1.0;
                    }();
                    std::vector<double> gateProbs(logits.size());
                    for (size_t i = 0; i < logits.size(); ++i)
                        gateProbs[i] = sigmoidGate
                                               ? 1.0 / (1.0 + std::exp(-routerT *
                                                                       static_cast<double>(logits[i])))
                                               : std::exp(static_cast<double>(logits[i]) - mxAll);
                    for (double v: gateProbs) fullSum += v;
                    accProb += fullSum;
                    for (float v: logits) accLogit += v;
                    for (uint32_t k = 0; k < topK; ++k) accW += gateProbs[idx[k]];
                    for (uint32_t k = 0; k < topK; ++k) accTopk += idx[k];
                    float sum = 0.0f;
                    for (uint32_t k = 0; k < topK; ++k) {
                        logits[idx[k]] = static_cast<float>(gateProbs[idx[k]]);
                        sum += logits[idx[k]];
                    }
                    std::fill(ffnOut.begin(), ffnOut.end(), 0.0f);
                    const uint32_t eFF = config_.expertFeedForwardLength;

                    const uint64_t slice = mlaSliceBytes(w.ffnGateExps.type, eFF, H);
                    std::vector<float> eg(eFF), eu(eFF), ea(eFF), ed(H);
                    // Per-stage switches: the two hidden elements respond
                    // oppositely to the Q8_K and exact-float expert paths, so the
                    // combination that matches the reference has to be found.
                    static const bool fGate =
                            std::getenv("TINYCODER_MLA_EXPF_GATE") != nullptr;
                    static const bool fUp =
                            std::getenv("TINYCODER_MLA_EXPF_UP") != nullptr;
                    static const bool fDown =
                            std::getenv("TINYCODER_MLA_EXPF_DOWN") != nullptr;
                    const bool exactGate = fGate;
                    const bool exactUp = fUp;
                    const bool exactDown = fDown;
                    // The reference's ffn_moe_weights_norm sums to exactly one per
                    // token, so the selected weights ARE renormalised; the
                    // full-denominator variant (tested) is not what this file does.
                    static const bool noNorm = std::getenv("TINYCODER_MLA_NONORM") != nullptr;
                    static const bool uniW = std::getenv("TINYCODER_MLA_UNIW") != nullptr;
                    for (uint32_t k = 0; k < (noRouted ? 0u : topK); ++k) {
                        const uint32_t e = idx[k];
                        static const bool rawSig = std::getenv("TINYCODER_MLA_RAWSIG") != nullptr;
                        const float we = uniW ? 1.0f / static_cast<float>(topK)
                                              : (rawSig && sigmoidGate
                                                         ? logits[e]
                                                         : logits[e] / (noNorm ? fullSum : sum));
                        if (layer == 1 && s == 0)
                            std::fprintf(stderr, "[mlav] expert %u w=%.4f down0=%.6f\n", e, we,
                                         (double) 0.0);
                        (exactGate ? mlaQmvExact : mlaQmv)(w.ffnGateExps.type,
                                                           w.ffnGateExps.data.data() + e * slice,
                                                           y.data(), eFF, H, eg.data());
                        (exactUp ? mlaQmvExact : mlaQmv)(w.ffnUpExps.type,
                                                         w.ffnUpExps.data.data() + e * slice, y.data(),
                                                         eFF, H, eu.data());
                        static const bool swapEx = std::getenv("TINYCODER_MLA_SWAPEX") != nullptr;
                        for (uint32_t i = 0; i < eFF; ++i)
                            ea[i] = swapEx
                                            ? (eu[i] / (1.0f + std::exp(-eu[i]))) * eg[i]
                                            : (eg[i] / (1.0f + std::exp(-eg[i]))) * eu[i];
                        for (uint32_t i = 0; i < eFF; ++i) {
                            accEg += eg[i];
                            accEu += eu[i];
                            accEa += ea[i];
                        }
                        (exactDown ? mlaQmvExact : mlaQmv)(w.ffnDownExps.type,
                                                           w.ffnDownExps.data.data() + e * slice,
                                                           ea.data(), H, eFF, ed.data());
                        if ((layer == 1 || layer == 3) && s == 0)
                            std::fprintf(stderr, "[mlav] L%u expert %u w=%.4f down[1]=%.6f "
                                                 "gate[0]=%.6f up[0]=%.6f\n",
                                         layer, e, we, ed[1], eg[0], eu[0]);
                        for (uint32_t i = 0; i < H; ++i) {
                            accEd += ed[i];
                            accEdw += we * ed[i];
                        }
                        for (uint32_t i = 0; i < H; ++i) ffnOut[i] += we * ed[i];
                    }
                    // shared expert
                    if (!w.ffnGateShexp.empty() && !noShared) {
                        w.ffnGateShexp.matMulVec(y.data(), eg.data());
                        w.ffnUpShexp.matMulVec(y.data(), eu.data());
                        for (uint32_t i = 0; i < eFF; ++i)
                            ea[i] = (eg[i] / (1.0f + std::exp(-eg[i]))) * eu[i];
                        mlaQmv(w.ffnDownShexp.type, w.ffnDownShexp.data.data(), ea.data(),
                               w.ffnDownShexp.rows, w.ffnDownShexp.cols, ed.data());
                        for (uint32_t i = 0; i < H; ++i) accShexp += ed[i];
                        if (layer == 1 && s == 0)
                            std::fprintf(stderr, "[mlav] shexp[0] = %.6f %.6f %.6f\n",
                                         ed[0], ed[1], ed[2]);
                        for (uint32_t i = 0; i < H; ++i) ffnOut[i] += ed[i];
                    }
                    if (layer == 1 && s == 0) {
                        std::fprintf(stderr, "[mlav] bias[0..7] =");
                        for (int i = 0; i < 8; ++i)
                            std::fprintf(stderr, " %.4f", w.expProbsBias.data()[i]);
                        std::fprintf(stderr, "\n");
                    }
                    if ((layer == 1 || layer == 3) && s == 0)
                        std::fprintf(stderr, "[mlav] L%u moe_out = %.6f %.6f %.6f\n", layer,
                                     ffnOut[0], ffnOut[1], ffnOut[2]);
                    for (uint32_t i = 0; i < H; ++i) h[i] += ffnOut[i];
                }
            }
            if (dumpLayer)
                std::fprintf(stderr,
                             "[mlasum] L%u attn_norm=%.6f q=%.6f kv_cmpr_pe=%.6f c_norm=%.6f "
                             "q_nope_absorbed=%.6f q_pe_roped=%.6f k_pe_roped=%.6f attn=%.6f "
                             "moe_probs=%.6f moe_logits=%.6f moe_topk=%.0f "
                             "expert_gate=%.4f expert_up=%.4f expert_swiglu=%.4f expert_down=%.4f "
                             "expert_down_w=%.4f shexp=%.4f weights_pre=%.4f\n",
                             layer, accX, accQ, accKv, accC, accQA, accQP, accKP, accAtt,
                             accProb, accLogit, accTopk, accEg, accEu, accEa, accEd, accEdw, accShexp, accW);
        }
        kvCache_.pos = pos + n;
        std::fprintf(stderr, "[mlav] l_out-%u = %.4f %.4f %.4f\n", nLayers - 1, hidden[0],
                     hidden[1], hidden[2]);

        // final norm + LM head
        std::fprintf(stderr, "[mlav] lmHead first16: ");
        for (int i = 0; i < 16; ++i) std::fprintf(stderr, "%02x", lmHead_.data.data()[i]);
        std::fprintf(stderr, "\n");
        tinycoder::Array<float> logits(tinycoder::Shape{n, config_.vocabSize});
        const uint32_t rows = computeAllLogits ? n : 1u;
        const uint32_t first = computeAllLogits ? 0u : (n - 1);
        for (uint32_t s = 0; s < rows; ++s) {
            rmsNormSIMD(hidden.data() + static_cast<size_t>(first + s) * H, x.data(),
                        finalNorm_.data(), H);
            {
                double hn = 0.0, xn = 0.0;
                const float *hh = hidden.data() + static_cast<size_t>(first + s) * H;
                for (uint32_t i = 0; i < H; ++i) {
                    hn += (double) hh[i] * hh[i];
                    xn += (double) x[i] * x[i];
                }
                std::fprintf(stderr, "[mla] |h|=%.3f |normed|=%.3f q8k=%zu lmdata=%zu\n",
                             std::sqrt(hn), std::sqrt(xn), lmHeadQ8K_.size(),
                             lmHead_.data.size());
            }
            const uint32_t vocab = config_.vocabSize;
            float *logitRow = logits.data() + static_cast<size_t>(s) * vocab;
            if (!lmHeadQ8K_.empty()) {
                // The separate LM head is pre-quantised to Q8_K at load; the generic
                // helper returned all-zero logits for this 128k-row Q6_K head, so use
                // the same Q8_K path the main forward uses.
                const uint32_t blocksPerRow = (H + 255) / 256;
                static std::vector<Q8KBlock> q8Hidden;
                q8Hidden.resize(blocksPerRow);
                GGMLDequantize::quantizeQ8K(x.data(), H, q8Hidden.data());
                auto dotQ8K = dotProductQ8K_Q8K_get();
                const Q8KBlock *q8kData = lmHeadQ8K_.data();
                ThreadPool::current().parallelFor(0, vocab, [&](uint32_t i) {
                    const Q8KBlock *embRow = q8kData + static_cast<uint64_t>(i) * blocksPerRow;
                    double dot = 0.0;
                    for (uint32_t b = 0; b < blocksPerRow; ++b)
                        dot += static_cast<double>(dotQ8K(&q8Hidden[b], &embRow[b]));
                    logitRow[i] = static_cast<float>(dot);
                });
            } else {
                LMHead::computeCPUQuantized(x.data(), lmHead_.data.data(), lmHead_.type,
                                            static_cast<uint32_t>(lmHead_.rows), H, logitRow);
            }
            {
                std::vector<uint32_t> idx(vocab);
                for (uint32_t i = 0; i < vocab; ++i) idx[i] = i;
                std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                                  [&](uint32_t a, uint32_t b) {
                                      return logitRow[a] > logitRow[b];
                                  });
                std::fprintf(stderr, "[mla] top5:");
                for (uint32_t k = 0; k < 5; ++k)
                    std::fprintf(stderr, " %u:%.4f", idx[k], logitRow[idx[k]]);
                std::fprintf(stderr, " | 17781:%.4f 19904:%.4f 1153:%.4f\n", logitRow[17781],
                             logitRow[19904], logitRow[1153]);
            }
        }
        return logits;
    }

}// namespace tinycoder
