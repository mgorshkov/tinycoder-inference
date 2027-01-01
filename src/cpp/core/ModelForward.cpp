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

#include "GGMLDequantize.hpp"
#include "LMHead.hpp"
#include "Model.hpp"
#include "ModelInternal.hpp"
#include "SIMDMatMulVecInternal.hpp"
#include "SIMDMatMulVec.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <vector>

#ifdef USE_CUDA
#include "GPUCompute.hpp"
#include "LMHeadCUDA.hpp"
#include "gpu/InklingGPU.hpp"
#endif

namespace tinycoder {

    using namespace detail;

    void Model::setForwardError(std::string message) {
        lastForwardError_ = std::move(message);
    }

    tinycoder::Array<float> Model::forward(const std::vector<int32_t> &tokens,
                                           bool computeAllLogits) {
        lastForwardError_.clear();
        if (forwardFaultForTest_ == 1) {
            setForwardError("injected forward failure (test seam)");
            return tinycoder::Array<float>{};
        }
        if (forwardFaultForTest_ == 2) {
            setForwardError("injected incomplete logits (test seam)");
            return tinycoder::Array<float>(config_.vocabSize / 2);
        }
        const size_t posBefore = kvCache_.pos;
        const bool mtpWanted = mtpCaptureRequested_ && mtpHeadCandidate();
        if (mtpWanted) lastFwdHiddenValid_ = false;
        tinycoder::Array<float> logits = forwardImpl(tokens, computeAllLogits);
        recordHybridHistory(tokens, posBefore);
        if (mtpWanted) {
            if (lastFwdHiddenValid_ &&
                kvCache_.pos == posBefore + tokens.size()) {
                lastFwdTokens_ = tokens;
            } else {
                lastFwdHiddenValid_ = false;
            }
        }
        // A refusal with no cooperative-abort or context-full latch is an
        // engine failure, even when some prefix of the logits was produced.
        // Callers (generate()) must not mistake that for a clean stop.
        if (!tokens.empty() && !abortRequested() && !contextFull_) {
            const size_t vocab = config_.vocabSize;
            const size_t expectedRows =
                    computeAllLogits ? tokens.size() : static_cast<size_t>(1);
            const size_t expected = expectedRows * vocab;
            if (logits.size() < expected && lastForwardError_.empty()) {
                lastForwardError_ =
                        "forward for architecture '" + config_.architecture +
                        "' returned " + std::to_string(logits.size()) +
                        " logits for " + std::to_string(tokens.size()) +
                        " token(s); expected at least " +
                        std::to_string(expected);
            }
        }
        return logits;
    }

    tinycoder::Array<float> Model::forwardImpl(const std::vector<int32_t> &tokens,
                                               bool computeAllLogits) {
        if (tokens.empty()) {
            return tinycoder::Array<float>{};
        }
        // GLM-5.3-Flash owns its KDA conv/recurrent state and MLA latent cache.
        if (config_.architecture == ARCH_GLM5_NEXT) {
            return forwardGlm5(tokens, computeAllLogits);
        }

        // DeepSeek-V2 MLA owns its own latent K/V cache and attention shape.
        if (config_.architecture == ARCH_DEEPSEEK2) {
            return forwardDeepseek2(tokens, computeAllLogits);
        }

        // Qwen4-35B-A3B keeps an hc-wide residual stream, so its per-block
        // structure (hyper-connection mixers replace every RMSNorm) does not
        // fit the dense loop below; see ModelForwardQwen4.cpp.
        if (config_.architecture == ARCH_QWEN4EXP) {
            return forwardQwen4(tokens, computeAllLogits);
        }

        // gemma4 (NVIDIA-Nemotron-3.5-Bolt) keeps its whole network on the device;
        // an empty result means the path is unavailable and the CPU loop below
        // runs instead.
        if (config_.architecture == ARCH_GEMMA4) {
            auto gpuLogits = forwardGemma4Gpu(tokens, computeAllLogits);
            if (!gpuLogits.empty()) return gpuLogits;
        }
        // Muse-Glimmer: same contract as gemma4 -- the resident engine returns
        // an empty array when it is unavailable and the CPU loop below runs.
        if (!forceCpuForward_ && config_.architecture == ARCH_MUSE_GLIMMER) {
            auto gpuLogits = forwardMuseGpu(tokens, computeAllLogits);
            if (!gpuLogits.empty()) return gpuLogits;
            // The Muse GPU prefill polls the armed abort predicate; an empty
            // result after a cancellation is a cooperative stop, not a GPU
            // fault. Do not fall back to the CPU path (which would allocate a
            // host K/V cache the size of the requested window).
            if (abortRequested()) return {};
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

        // Decode runs on fewer threads than the pool holds on the reference
        // 2-socket host (see ThreadPool::decodeThreadCount). Prefill keeps
        // every thread. Measured for gemma4 only, so no other architecture
        // gets the cap until it is swept.
        std::optional<ThreadPool::ActiveThreadCap> decodeCap;
        if (tokens.size() == 1 && config_.architecture == ARCH_GEMMA4) {
            decodeCap.emplace(ThreadPool::current(),
                              ThreadPool::decodeThreadCount(
                                      ThreadPool::current().numThreads()));
        }

        // GPU-offload continuation state for the qwen35 hybrid (partial
        // offload): when the GPU runs only the first N layers ($TINYCODER_NGL),
        // the CPU path below resumes from layer N on the GPU-produced hidden
        // state.  Always zero/false for pure-CPU runs and for architectures
        // that fully offload to the GPU.
        uint32_t gpuContinueLayer = 0;
#ifdef USE_CUDA
        bool hiddenFromGpu = false;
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
             config_.architecture == ARCH_QWEN3 ||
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

        // Dory2.0 (dory2): looped hybrid GDP/attention/MLP.  The shared-block
        // loop and per-loop recurrent state do not fit the layer-major loop
        // below (nor its physical-block indexing), so it owns its forward.
        if (config_.architecture == ARCH_DORY2) {
#ifdef USE_CUDA
            if (!forceCpuForward_) {
                auto gpuLogits = forwardDory2Gpu(tokens, computeAllLogits);
                if (!gpuLogits.empty()) return gpuLogits;
            }
#endif
            return forwardDory2(tokens, computeAllLogits);
        }

        uint32_t seqLen = static_cast<uint32_t>(tokens.size());
        uint32_t hiddenSize = config_.hiddenSize;
        uint32_t nHeads = config_.numAttentionHeads;
        uint32_t nKVHeads = config_.numKVHeads;
        uint32_t headDim = config_.headDim;
        uint32_t nLayers = config_.numLayers;
        uint32_t maxSeqLen = config_.maxSeqLen;
        uint32_t vocabSize = config_.vocabSize;
        // Muse-Glimmer uses rms_norm_eps 1e-5 for the pre norms and the QK
        // norms, and post_norm_eps 1e-8 for the sandwich post norms.  Every
        // other architecture keeps the historical 1e-6 default.
        const bool museArch = config_.architecture == ARCH_MUSE_GLIMMER;
        const float preNormEps =
                (museArch && config_.layerNormEpsilon > 0.0f)
                        ? config_.layerNormEpsilon
                        : 1e-6f;
        const float postNormEps =
                (museArch && config_.postNormEpsilon > 0.0f)
                        ? config_.postNormEpsilon
                        : 1e-6f;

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

        // TINYCODER_SUM_DBG=1: full-tensor checksums, comparable with
        // llama-eval-callback's "sum = ..." lines for the same sequence.
        auto sumDbg = [&](const char *tag, const float *ptr, size_t n) {
            const char *e = std::getenv("TINYCODER_SUM_DBG");
            if (e == nullptr || e[0] == '\0' || e[0] == '0') return;
            double acc = 0.0;
            for (size_t i = 0; i < n; ++i) acc += ptr[i];
            std::fprintf(stderr, "[sum] %s = %.6f\n", tag, acc);
        };

        // Token embeddings: [seqLen, hiddenSize]
        // Dequantize from quantized format on-the-fly (parallel over tokens).
        auto runEmbedding = [&]() {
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
                    // Muse-Glimmer has a scaleless RMSNorm right after the
                    // embedding lookup (reference embed_norm, eps 1e-5).
                    if (museArch) {
                        double ss = 0.0;
                        for (uint32_t d = 0; d < hiddenSize; ++d)
                            ss += static_cast<double>(hRow[d]) * hRow[d];
                        const float inv = 1.0f / std::sqrt(
                                                         static_cast<float>(ss / hiddenSize) + preNormEps);
                        for (uint32_t d = 0; d < hiddenSize; ++d)
                            hRow[d] *= inv;
                    }
                }
            });
        };
#ifdef USE_CUDA
        // Skipped when the qwen35 hybrid resumes from a GPU-produced hidden
        // state (hiddenData then already holds the post-layer-nGpu activations).
        if (!hiddenFromGpu) runEmbedding();
#else
        // No GPU continuation in a CPU-only build.
        runEmbedding();
#endif
        sumDbg("inp_scaled", hiddenData, static_cast<size_t>(seqLen) * hiddenSize);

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
            // Project all prompt tokens in one batch: this matrix is
            // [nLayers*nEmbdPerLayer x hidden], 110 MB in F32, and the per-token
            // loop read it once per token (1.7 GB per 16-token prefill).  The
            // batch GEMM reads it once for the whole prompt.
            const uint32_t projRow = nLayers * nEmbdPerLayer;
            std::vector<float> projAll(static_cast<size_t>(seqLen) * projRow);
            matMulVecBatchQuantized(perLayerModelProj, hiddenData, seqLen,
                                    projAll.data());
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
                const float *proj = projAll.data() +
                                    static_cast<size_t>(s) * projRow;
                for (uint32_t l = 0; l < nLayers; ++l) {
                    float *slice = const_cast<float *>(
                            proj + static_cast<size_t>(l) * nEmbdPerLayer);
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

        // Q, K, V projections: structurally symmetric by design (Q has
        // nHeads, K and V share nKVHeads).
        scratch.q.resize(static_cast<size_t>(seqLen) * nHeads * headDim);//-V525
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

        // The K/V cache was allocated with the WIDEST head (config_.headDim
        // before this loop starts mutating it per block), so every slot address
        // must use that same stride.  Capturing it inside the loop picked up the
        // PREVIOUS block's width: on Nemotron a 256-wide block following a
        // 512-wide one addressed slot 22 at the wrong offset and read an empty
        // row, so the first shared-KV block produced an all-zero attention.
        const uint32_t maxHd = config_.headDim;
        for (uint32_t layer = gpuContinueLayer;
             layer < nLayers && layer < layers_.size(); ++layer) {
            ScopedProfile spLayer("layer_total");
            if (debugMuseTapOut_ != nullptr) {
                for (size_t ti = 0; ti < debugMuseTapLayers_.size(); ++ti) {
                    if (debugMuseTapLayers_[ti] != layer) continue;
                    auto &dst = (*debugMuseTapOut_)[ti];
                    dst.resize(static_cast<size_t>(seqLen) * hiddenSize);
                    std::memcpy(dst.data(), hiddenData, dst.size() * sizeof(float));
                }
            }
            // Gemma4 variants can switch head width per block (full vs SWA).
            // The helpers all read config_.headDim, so set it for this block and
            // keep the KV slot stride at the maximum width -- slots are spaced
            // with maxHd below, so a narrower block cannot overlap its
            // neighbour.
            // (maxHd is captured once, before this loop: see below.)
            // Per-block hidden norm, for diffing against a reference dump.
            const char *dumpNorm = std::getenv("TINYCODER_LAYER_NORMS");
            config_.headDim = config_.headDimForLayer(layer);
            // The per-block width must also reach the local the caller uses to
            // index q/k/v and the attention output: it was captured before this
            // loop (512 for this checkpoint) while attentionFused writes at the
            // block's own width (256), so every head beyond the first was read
            // from the wrong offset.
            headDim = config_.headDim;
            if (layer == 1) sumDbg("l0out", hiddenData, 3);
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
                ScopedProfile spAttnBlock("layer_attn");
                // ---- Attention block ---- (qwen35moe recurrent/attention layers
                // are handled by the qwen35 GDN path above; this is the generic
                // attention path for qwen2/gemma4/other architectures.)

                // RMSNorm: attnNorm = rmsNorm(hidden, w.rmsNormAttn)
                const float *rmsNormAttnData = w.rmsNormAttn.data();
                runParallel([&](uint32_t s) {
                    rmsNormSIMD(hiddenData + s * hiddenSize,
                                attnNormData + s * hiddenSize, rmsNormAttnData,
                                hiddenSize, preNormEps);
                });
                {
                    char tag[48];
                    std::snprintf(tag, sizeof(tag), "attn_norm-%u", layer);
                    sumDbg(tag, attnNormData, static_cast<size_t>(seqLen) * hiddenSize);
                }

                // Project to Q, K, V. For prefill (seqLen>1) use batched GEMM:
                // parallelize over output rows and reuse each weight row across all
                // tokens, so the weight matrix is read once instead of seqLen times.
                // For single-token generation keep the per-token fused GEMV path.
                if (seqLen > 1) {
                    ScopedProfile spQkv("layer_qkv");
                    // Prefill QKV: use the register-tiled Q8_K batch GEMM for the
                    // pre-packed Q2_K Q/K projections (reuses each weight row across
                    // all tokens with the int8 _mm256_maddubs_epi16 kernel). This was
                    // the remaining prefill bottleneck (BENCHMARK_REPORT §7.2). attnV
                    // is usually Q4_K and stays on the generic row-parallel path.
                    // QKV reads ONE activation: quantise it to Q8_K once and let
                    // all three projections share it (measured 0.308 ms/call of
                    // duplicate work in the gate/up pair).
                    const bool qkvShared = w.attnQ.type == GGML_TYPE_Q4_K &&
                                           w.attnK.type == GGML_TYPE_Q4_K &&
                                           w.attnV.type == GGML_TYPE_Q4_K &&
                                           w.attnQ.cols % 256 == 0 &&
                                           w.attnQ.cols == w.attnK.cols &&
                                           w.attnQ.cols == w.attnV.cols;
                    static thread_local std::vector<Q8KBlock> qkvQ8;
                    if (qkvShared) {
                        const uint32_t blocks = w.attnQ.cols / 256;
                        qkvQ8.resize(static_cast<size_t>(seqLen) * blocks);
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            tinycoder::GGMLDequantize::quantizeQ8K(
                                    attnNormData + static_cast<size_t>(s) * w.attnQ.cols,
                                    w.attnQ.cols,
                                    qkvQ8.data() + static_cast<size_t>(s) * blocks);
                        }
                        tinycoder::simd::matMulVecBatchQ4K_Q8KPre_AVX2(
                                w.attnQ.data.data(), qkvQ8.data(), seqLen,
                                w.attnQ.rows, w.attnQ.cols, qData);
                        tinycoder::simd::matMulVecBatchQ4K_Q8KPre_AVX2(
                                w.attnK.data.data(), qkvQ8.data(), seqLen,
                                w.attnK.rows, w.attnK.cols, kData);
                        tinycoder::simd::matMulVecBatchQ4K_Q8KPre_AVX2(
                                w.attnV.data.data(), qkvQ8.data(), seqLen,
                                w.attnV.rows, w.attnV.cols, vData);
                    } else if (w.attnQ.type == GGML_TYPE_Q2_K && !w.attnQ.prepackedData.empty() &&
                               w.attnQ.cols % 256 == 0) {
                        matMulVecBatchQ2_K_PrePacked_Q8_Batch_SIMD(
                                w.attnQ.prepackedData.data(), attnNormData, seqLen,
                                w.attnQ.rows, w.attnQ.cols, qData);
                    } else {
                        matMulVecBatchQuantized(w.attnQ, attnNormData, seqLen, qData);
                    }
                    if (std::getenv("TINYCODER_GEMM_DBG") != nullptr) {
                        // Same matrix, same activation, single-token GEMV: this is
                        // the reference the batch path has to match.
                        std::vector<float> one(w.attnQ.rows);
                        w.attnQ.matMulVec(attnNormData, one.data());
                        std::fprintf(stderr,
                                     "[qdbg] batch=%.5f single=%.5f (rows=%u cols=%u "
                                     "seqLen=%u)\n",
                                     qData[0], one[0], w.attnQ.rows, w.attnQ.cols, seqLen);
                    }
                    // Route K through the register-tiled Q8_K batch GEMM (P1). The
                    // "known prepacked bug" was an unverified assumption: attnK's
                    // prepackedData is populated and its dims (rows=256 divisible by 8,
                    // cols=1536 divisible by 256) are handled correctly by the
                    // register-tiled kernel. The generic path re-reads each weight row
                    // once per token with the slower per-block scalar-scale handling;
                    // the register-tiled path reuses each weight row across all tokens
                    // with the int8 _mm256_maddubs_epi16 kernel, exactly like Q.
                    if (qkvShared) {
                        // already produced above with the shared activation
                    } else if (w.attnK.type == GGML_TYPE_Q2_K && !w.attnK.prepackedData.empty() &&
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
                        if (qkvShared) {
                            // already produced above with the shared activation
                        } else if (w.attnV.type == GGML_TYPE_Q4_K && w.attnV.cols % 256 == 0 &&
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
                        // Q/K/V row pointers: symmetric by design.
                        float *qRowPtr = qData + s * nHeads * headDim;//-V525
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
                            // Other quant types: per-matrix GEMVs.  The old
                            // fallback was the fused SCALAR matMulVecFusedQKV
                            // (~344k indirect dequant-dot calls/token measured
                            // 5 GB/s, ~26 ms of Nemotron's 156 ms decode).  Each
                            // matMulVec dispatches to the register-tiled int8
                            // kernel for Q4_K/Q6_K/Q8_0 and keeps the scalar
                            // reference only for a type no kernel covers.
                            w.attnQ.matMulVec(hRowPtr, qRowPtr);
                            w.attnK.matMulVec(hRowPtr, kRowPtr);
                            w.attnV.matMulVec(hRowPtr, vRowPtr);
                        }

                        // Qwen2: separate Q/K/V with biases. Gemma4/Qwen35MoE do
                        // not carry Q/K/V biases (linear attention projections).
                        if (config_.architecture == ARCH_QWEN2) {
                            // Q/K/V bias add: symmetric by design.
                            if (!w.attnQBias.empty()) {
                                addSIMD(qRowPtr, w.attnQBias.data(), nHeads * headDim);//-V525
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

                // Muse-Glimmer's attention output gate is projected from the
                // same pre-attention normalised input as Q/K/V.  gateData is
                // reused by the FFN later, which is safe: the gate is consumed
                // before the FFN overwrites it.
                if (museArch) {
                    if (seqLen > 1) {
                        matMulVecBatchQuantized(w.attnGate, attnNormData, seqLen,
                                                gateData);
                    } else {
                        runParallel([&](uint32_t s) {
                            (void) s;
                            w.attnGate.matMulVec(attnNormData, gateData);
                        });
                    }
                }

                // Apply Q/K norms before RoPE (Gemma4, Qwen35MoE and Muse)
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
                } else if (museArch) {
                    if (!w.attnQNorm.empty() && !w.attnKNorm.empty()) {
                        applyQKNorms(qData, kData, seqLen, nHeads, nKVHeads,
                                     w.attnQNorm.data(), w.attnKNorm.data(),
                                     preNormEps);
                    }
                } else if (config_.architecture == ARCH_QWEN3) {
                    if (!w.attnQNorm.empty() && !w.attnKNorm.empty()) {
                        applyQKNorms(qData, kData, seqLen, nHeads, nKVHeads,
                                     w.attnQNorm.data(), w.attnKNorm.data(),
                                     preNormEps);
                    }
                }

                {
                    char tag[48];
                    std::snprintf(tag, sizeof(tag), "q-%u", layer);
                    sumDbg(tag, qData,
                           static_cast<size_t>(seqLen) * nHeads * headDim);
                    std::snprintf(tag, sizeof(tag), "k-%u", layer);
                    sumDbg(tag, kData,
                           static_cast<size_t>(seqLen) * nKVHeads * headDim);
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
                {
                    char tag[48];
                    std::snprintf(tag, sizeof(tag), "v-%u", layer);
                    sumDbg(tag, vData, static_cast<size_t>(seqLen) * nKVHeads * headDim);
                }

                // Muse-Glimmer: local (sliding-window) blocks carry RoPE, the
                // global blocks are NoPE.  Every other architecture rotates all
                // blocks.  P3 still fuses the K rotation into the store.
                const bool museRope = !museArch || config_.museRopeForLayer(layer);
                if (museArch) {
                    // Muse GGUF Q/K rows are in llama.cpp's NORM (interleaved)
                    // layout; rotate both Q and K here and store K raw below.
                    if (museRope) {
                        applyRoPE(qData, kData, seqLen, seqLen, nHeads, nKVHeads,
                                  static_cast<uint32_t>(kvCache_.pos),
                                  /*rotateK=*/true, /*interleaved=*/true);
                    }
                } else {
                    applyRoPE(qData, kData, seqLen, seqLen, nHeads, nKVHeads,
                              static_cast<uint32_t>(kvCache_.pos), /*rotateK=*/false);
                }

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
                    ScopedProfile spKv("layer_kvrope");
                    if (museArch) {
                        // Both the local (already rotated above) and the global
                        // (NoPE) layers store K/V verbatim here.
                        const size_t kvSize =
                                static_cast<size_t>(nKVHeads) * headDim;
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            const size_t off =
                                    (static_cast<size_t>(cachePos) + s) * kvSize;
                            std::memcpy(kCacheLayer + off, kData + s * kvSize,
                                        kvSize * sizeof(float));
                            std::memcpy(vCacheLayer + off, vData + s * kvSize,
                                        kvSize * sizeof(float));
                        }
                    } else {
                        storeKVWithRoPE(kData, vData, kCacheLayer, vCacheLayer, seqLen,
                                        cachePos, nKVHeads);
                    }
                }

                // Attention with cached K, V
                uint32_t totalCacheLen = cachePos + seqLen;
                attentionFused(qData, kCacheLayer, vCacheLayer, attnOutData, seqLen,
                               cachePos, totalCacheLen, layer);
                if (museArch) {
                    // sigmoid(attn_gate) applied elementwise to the attention
                    // output before o_proj.  The gate was projected from the
                    // same pre-attention normalised input as Q/K/V.
                    const uint32_t gateN = nHeads * headDim;
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        float *ao = attnOutData + static_cast<size_t>(s) * gateN;
                        const float *g =
                                gateData + static_cast<size_t>(s) * gateN;
                        for (uint32_t i = 0; i < gateN; ++i) {
                            ao[i] *= 1.0f / (1.0f + std::exp(-g[i]));
                        }
                    }
                }
                if (const char *kvd = std::getenv("TINYCODER_KV_DBG")) {
                    if (kvd[0] != '0' && layer + 1 >= config_.nLayerKvFromStart) {
                        double acc = 0.0;
                        size_t nz = 0;
                        const size_t n = static_cast<size_t>(seqLen) * nHeads * headDim;
                        for (size_t i = 0; i < n; ++i) {
                            acc += attnOutData[i];
                            // Nonzero test on the magnitude bits (exact, and
                            // no float equality comparison).
                            uint32_t bits;
                            std::memcpy(&bits, &attnOutData[i], sizeof(bits));
                            if ((bits & 0x7fffffffu) != 0u) ++nz;
                        }
                        double qs = 0.0, ks = 0.0, vs = 0.0;
                        for (uint32_t i = 0; i < hiddenSize && i < static_cast<uint32_t>(n); ++i)
                            qs += qData[i];
                        for (uint32_t i = 0; i < headDim; ++i) {
                            ks += kCacheLayer[i];
                            vs += vCacheLayer[i];
                        }
                        const size_t slotFloats =
                                static_cast<size_t>(maxSeqLen) * nKVHeads * maxHd;
                        const long offRead =
                                static_cast<long>(kCacheLayer - kvCache_.k.data()) /
                                static_cast<long>(slotFloats);
                        const long offOwn =
                                static_cast<long>(hostKvSlot(layer));
                        std::fprintf(stderr,
                                     "[kvdbg] L%u src=%u slot(own)=%ld slot(read)=%ld hd=%u "
                                     "cachePos=%u nz=%zu/%zu attnOut=%.4f k0=%.4f v0=%.4f\n",
                                     layer, kvSrcLayer, offOwn, offRead, headDim, cachePos,
                                     nz, n, acc, ks, vs);
                    }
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
                    ScopedProfile spO("layer_attno");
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
                        } else if (seqLen > 1 &&
                                   quantizedMatMulVecBatchSIMD(
                                           w.attnO.type, w.attnO.data.data(), attnOutData,
                                           seqLen, w.attnO.rows, w.attnO.cols,
                                           attnProjData)) {
                            // Int8 batch GEMM over the native quantized rows: 0.56-0.82
                            // B/weight instead of the F16 twin's 2 B, and the weight
                            // block is decoded once per (row, block) and reused over the
                            // batch.  The F16 twin remains the fallback for a type with
                            // no vector kernel.
                        } else if (seqLen > 1) {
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
                            // Decode: the native quantized GEMV is 2-3.5x fewer bytes
                            // than the F16 twin and the int8 dot is not slower, so the
                            // twin is no longer used; matMulVec keeps its own scalar
                            // fallback for a type no kernel covers.
                            runParallel([&](uint32_t s) {
                                const float *attnRowPtr = attnOutData + s * nHeads * headDim;
                                w.attnO.matMulVec(attnRowPtr,
                                                  attnProjData + s * hiddenSize);
                            });
                        }
                    }// end if (supportsQ8KDot(attnO))
                }

                {
                    char tag[48];
                    std::snprintf(tag, sizeof(tag), "attn_out-%u", layer);
                    sumDbg(tag, attnProjData, static_cast<size_t>(seqLen) * hiddenSize);
                }
                // Attention residual + post-attention processing
                if ((config_.architecture == ARCH_GEMMA4 || museArch) &&
                    !w.postAttnNorm.empty()) {
                    ScopedProfile spPost("layer_postattn");
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        float *hPtr = hiddenData + s * hiddenSize;
                        float *aPtr = attnProjData + s * hiddenSize;
                        // Reference order (llama-eval-callback: attn_out-0 =
                        // ADD(attn_post_norm-0, inp_scaled)): normalise the
                        // attention output, then add it to the residual.  The
                        // layer output scale is applied once, at block end.
                        rmsNormSIMD(aPtr, aPtr, w.postAttnNorm.data(), hiddenSize,
                                    postNormEps);
                        addSIMD(hPtr, aPtr, hiddenSize);
                    }
                    {
                        // attnProjData was normalised in place, so this is the
                        // reference's attn_post_norm-<layer> tensor.
                        char ptag[48];
                        std::snprintf(ptag, sizeof(ptag), "attn_post_norm-%u", layer);
                        sumDbg(ptag, attnProjData,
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
            ScopedProfile spFfnBlock("layer_ffn");

            // RMSNorm: ffnNorm = rmsNorm(hidden, w.rmsNormFFN)
            const float *rmsNormFFNData = w.rmsNormFFN.data();
            {
                ScopedProfile spNorm("layer_ffnNormPre");
                runParallel([&](uint32_t s) {
                    rmsNormSIMD(hiddenData + s * hiddenSize,
                                ffnNormData + s * hiddenSize, rmsNormFFNData,
                                hiddenSize, preNormEps);
                });
            }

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
                        ScopedProfile spGelu("layer_gelu");
                        // GeGLU: gelu(gate) * up.  6.9M elements per prefill
                        // (seq x intermediate x layers), which cost 27 ms of a
                        // 250 ms forward while running on ONE thread.  It must be
                        // parallelForChunks, not parallelForSlab: slab takes its
                        // serial fast path whenever tasks <= threads, and seqLen
                        // is 16 on a 36-thread pool, so an earlier attempt to
                        // parallelise this loop was silently still serial.
                        // Parallelise over ELEMENTS, not tokens: 16 token-tasks
                        // on a 36-thread pool uses 44% of the machine, and this
                        // pass is 12.3 ms/forward.  Elements are independent and
                        // contiguous, so a flat chunking fills the pool without
                        // changing a single arithmetic operation.
                        const uint32_t elemChunk = 2048;
                        const uint32_t totalElems = seqLen * intermediateSize;
                        ThreadPool::current().parallelForChunks(
                                (totalElems + elemChunk - 1) / elemChunk,
                                [&](uint32_t c) {
                                    const uint32_t b = c * elemChunk;
                                    const uint32_t e =
                                            std::min(totalElems, b + elemChunk);
                                    geluInPlace(gateData + b, e - b);
                                    for (uint32_t i = b; i < e; ++i) {
                                        gateData[i] *= upData[i];
                                    }
                                });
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
                    ScopedProfile spDown("layer_ffnDown");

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
                    } else if (quantizedMatMulVecBatchSIMD(
                                       w.ffnDown.type, w.ffnDown.data.data(), gateData,
                                       seqLen, w.ffnDown.rows, w.ffnDown.cols,
                                       scratch.ffnOut.data())) {
                        // Native int8 batch GEMM: see the attnO note above.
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
                    // Gemma4 does NOT add the raw FFN output here: its residual
                    // is `norm(ffn_out) + hidden`, and the post-FFN block below
                    // performs that add.  Doing it here as well added the FFN
                    // output twice for every prefill and once for every decode
                    // (the gain is `ffn_out` raw plus `ffn_post_norm`), which is
                    // what made the batched and token-at-a-time paths disagree
                    // from position 6 on Nemotron-3.5-Bolt.
                    if (config_.architecture != ARCH_GEMMA4 && !museArch) {
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            addSIMD(hiddenData + s * hiddenSize,
                                    scratch.ffnOut.data() + s * hiddenSize, hiddenSize);
                        }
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
                                // The shared post-FFN block adds the FFN output
                                // only for gemma4 and muse (their sandwich
                                // norms).  The dense qwen2/qwen3 path has no
                                // post-FFN norm, so the residual is added here;
                                // the fused Q2_K path above adds it inside its
                                // kernel.  Commit 7678e82 dropped this add for
                                // the non-fused decode path, which skipped the
                                // whole FFN for every decode token on those
                                // models.
                                if (!museArch) addSIMD(hPtr, downBuf, hiddenSize);
                            });
                        }
                    }
                }

                if (config_.architecture == ARCH_GEMMA4 && seqLen == 1) {
                    // Single-token gemma4 only: the batched branch above already
                    // ran this projection for seqLen > 1, and running it twice
                    // would just overwrite the same buffer.
                    //
                    // The down projection is part of the GeGLU FFN for EVERY
                    // sequence length.  It used to live under `seqLen > 1` on the
                    // theory that the single-token path fused it, which the
                    // qwen2/SwiGLU branch does -- the gemma4 branch above only
                    // produces gelu(gate)*up and fuses nothing, so a single-token
                    // forward ran the FFN with NO down projection at all.
                    // Measured: `[sum] ffn_out-0 = 0.000000` for seqLen=1 while
                    // the same layer at seqLen=6 was non-zero, i.e. every decode
                    // token skipped its FFN (Nemotron-3.5-Bolt).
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
                    const char *sdbgE = std::getenv("TINYCODER_SUM_DBG");
                    const bool sdbg = sdbgE != nullptr && sdbgE[0] != '\0' && sdbgE[0] != '0';
                    // Full-tensor sums, comparable with llama-eval-callback's
                    // "sum = ..." lines (which are over every token, not one row).
                    double sumFfnNorm = 0.0, sumPe = 0.0, sumGate = 0.0, sumGated = 0.0,
                           sumProj = 0.0, sumPeIn = 0.0;
                    std::vector<float> plGate;
                    std::vector<float> plProj(hiddenSize);
                    if (perLayerInputsData != nullptr &&
                        !w.perLayerInpGate.empty()) {
                        plGate.resize(nEmbdPerLayer);
                    }
                    ScopedProfile spPle("layer_ple");
                    // Per-token and fully independent: the post-FFN norm, the two
                    // per-layer projections and the output scale all read and
                    // write only this token's row.  Running it as a serial loop
                    // cost 31 ms of a 205 ms forward (16 tokens x 2 GEMVs on one
                    // thread).  parallelForChunks, because parallelForSlab would
                    // take its serial path for 16 tasks on a 36-thread pool.
                    auto pleToken = [&](uint32_t s, float *gateBuf, float *projBuf) {
                        float *hPtr = hiddenData + s * hiddenSize;
                        float *fPtr = scratch.ffnOut.data() + s * hiddenSize;
                        // ffn_post_norm is WEIGHTED: llama.cpp's gemma4 graph is
                        // `build_norm(cur, ffn_post_norm, nullptr, LLM_NORM_RMS)`,
                        // i.e. ggml_rms_norm then ggml_mul with that weight
                        // vector, exactly like attn_post_norm above.
                        if (sdbg)
                            for (uint32_t i = 0; i < hiddenSize; ++i) sumPeIn += hPtr[i];
                        // sumPeIn is the hidden state AFTER the attention residual
                        // and BEFORE the FFN one.
                        rmsNormSIMD(fPtr, fPtr, w.postFFWNorm.data(), hiddenSize);
                        if (sdbg)
                            for (uint32_t i = 0; i < hiddenSize; ++i) sumFfnNorm += fPtr[i];
                        addSIMD(hPtr, fPtr, hiddenSize);
                        // Per-layer input block: gate the layer's slice, project
                        // back to hidden, norm, and add to the residual.  This
                        // runs after the FFN and before the output scale, which
                        // is the order the reference graph uses.
                        if (gateBuf != nullptr) {
                            w.perLayerInpGate.matMulVec(hPtr, gateBuf);
                            geluInPlace(gateBuf, nEmbdPerLayer);
                            const float *pe = perLayerInputsData +
                                              (static_cast<size_t>(s) * nLayers + layer) *
                                                      nEmbdPerLayer;
                            if (sdbg)
                                for (uint32_t i = 0; i < nEmbdPerLayer; ++i) {
                                    sumPe += pe[i];
                                    sumGate += gateBuf[i];
                                }
                            for (uint32_t i = 0; i < nEmbdPerLayer; ++i)
                                gateBuf[i] *= pe[i];
                            if (sdbg)
                                for (uint32_t i = 0; i < nEmbdPerLayer; ++i)
                                    sumGated += gateBuf[i];
                            w.perLayerProj.matMulVec(gateBuf, projBuf);
                            rmsNormSIMD(projBuf, projBuf,
                                        w.perLayerPostNorm.data(), hiddenSize);
                            if (sdbg)
                                for (uint32_t i = 0; i < hiddenSize; ++i)
                                    sumProj += projBuf[i];
                            addSIMD(hPtr, projBuf, hiddenSize);
                        }
                        if (!w.layerOutputScale.empty()) {
                            scaleSIMD(hPtr, w.layerOutputScale.data()[0], hiddenSize);
                        }
                    };
                    const bool pleOn = perLayerInputsData != nullptr &&
                                       !w.perLayerInpGate.empty();
                    if (sdbg) {
                        // The [sum] witnesses accumulate across tokens, so they
                        // need the serial order.
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            pleToken(s, pleOn ? plGate.data() : nullptr,
                                     plProj.data());
                        }
                    } else if (seqLen > 1) {
                        // SERIAL: parallelising this made the text gate
                        // non-deterministic (Nemotron passed 4/4 on one run and
                        // failed 3/4 on the next).  The per-layer GEMV path it
                        // calls keeps scratch in shared statics, so 16 threads
                        // entering it concurrently race.  Restored until that is
                        // proven thread-safe.
                        // Serial per token, but the SECOND projection is batched:
                        // it is 2560 rows (320 eight-row tiles) so it fills the
                        // pool, and the batch call is made from the calling
                        // thread, which keeps it race-free.  The first projection
                        // (256 rows, 32 tiles) stays per token -- batching it was
                        // measured slower.  Parallelising the whole token loop is
                        // NOT an option: it races inside the GEMV path (and
                        // thread_local on the shared scratch segfaults, because
                        // the parallel regions read those buffers by name).
                        if (pleOn) {
                            std::vector<float> gateAll(
                                    static_cast<size_t>(seqLen) * nEmbdPerLayer);
                            std::vector<float> projAll(
                                    static_cast<size_t>(seqLen) * hiddenSize);
                            // Parallel over tokens: the per-layer GEMV is now
                            // reentrant (its activation scratch snapshots a
                            // per-thread pointer), which the 16-token concurrency
                            // probe proves with maxAbsDiff 0.0.
                            ThreadPool::current().parallelForChunks(
                                    seqLen, [&](uint32_t s) {
                                        float *hPtr = hiddenData + s * hiddenSize;
                                        float *fPtr =
                                                scratch.ffnOut.data() + s * hiddenSize;
                                        rmsNormSIMD(fPtr, fPtr,
                                                    w.postFFWNorm.data(), hiddenSize);
                                        addSIMD(hPtr, fPtr, hiddenSize);
                                        float *g =
                                                gateAll.data() +
                                                static_cast<size_t>(s) * nEmbdPerLayer;
                                        w.perLayerInpGate.matMulVec(hPtr, g);
                                        geluInPlace(g, nEmbdPerLayer);
                                        const float *pe =
                                                perLayerInputsData +
                                                (static_cast<size_t>(s) * nLayers +
                                                 layer) *
                                                        nEmbdPerLayer;
                                        for (uint32_t i = 0; i < nEmbdPerLayer; ++i)
                                            g[i] *= pe[i];
                                    });
                            matMulVecBatchQuantized(w.perLayerProj, gateAll.data(),
                                                    seqLen, projAll.data());
                            for (uint32_t s = 0; s < seqLen; ++s) {
                                float *hPtr = hiddenData + s * hiddenSize;
                                float *pr = projAll.data() +
                                            static_cast<size_t>(s) * hiddenSize;
                                rmsNormSIMD(pr, pr, w.perLayerPostNorm.data(),
                                            hiddenSize);
                                addSIMD(hPtr, pr, hiddenSize);
                                if (!w.layerOutputScale.empty()) {
                                    scaleSIMD(hPtr, w.layerOutputScale.data()[0],
                                              hiddenSize);
                                }
                            }
                        } else {
                            std::vector<float> projBuf(hiddenSize);
                            for (uint32_t s = 0; s < seqLen; ++s) {
                                pleToken(s, nullptr, projBuf.data());
                            }
                        }
                    } else {
                        pleToken(0, pleOn ? plGate.data() : nullptr, plProj.data());
                    }
                    if (sdbg) {
                        char t[48];
#define DS2SUM(name, val)                           \
    std::snprintf(t, sizeof(t), name "-%u", layer); \
    std::fprintf(stderr, "[sum] %s = %.6f\n", t, static_cast<double>(val))
                        DS2SUM("pe_in", sumPeIn);
                        DS2SUM("ffn_post_norm", sumFfnNorm);
                        DS2SUM("pe", sumPe);
                        DS2SUM("plGate", sumGate);
                        DS2SUM("plGated", sumGated);
                        DS2SUM("plProj", sumProj);
                        DS2SUM("l_out", [&] {
                            double a = 0.0;
                            for (uint32_t s2 = 0; s2 < seqLen; ++s2)
                                for (uint32_t i = 0; i < hiddenSize; ++i)
                                    a += hiddenData[static_cast<size_t>(s2) * hiddenSize + i];
                            return a;
                        }());
#undef DS2SUM
                    }
                }
                // Muse-Glimmer: the FFN output is post-normed (eps 1e-8)
                // before it is added to the residual, the same sandwich shape
                // as the attention block above.
                if (museArch && !w.postFFWNorm.empty()) {
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        float *hPtr = hiddenData + s * hiddenSize;
                        float *fPtr = scratch.ffnOut.data() + s * hiddenSize;
                        rmsNormSIMD(fPtr, fPtr, w.postFFWNorm.data(), hiddenSize,
                                    postNormEps);
                        addSIMD(hPtr, fPtr, hiddenSize);
                    }
                }
            }
        }

        // Final RMSNorm (parallel over tokens)
        const float *finalNormData = finalNorm_.data();
        runParallel([&](uint32_t s) {
            rmsNormSIMD(hiddenData + s * hiddenSize, hiddenData + s * hiddenSize,
                        finalNormData, hiddenSize, preNormEps);
        });
        // Native MTP drafter: capture the post-final-norm hidden rows for the
        // qwen35/qwen35moe nextn head (the MTP block pairs each committed token
        // with the target hidden of the previous position).
        if (mtpCaptureRequested_ && mtpHeadCandidate() &&
            (config_.architecture == ARCH_QWEN35 ||
             config_.architecture == ARCH_QWEN35MOE)) {
            mtpCaptureRows(hiddenData, seqLen, hiddenSize);
        }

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
            } else if (std::getenv("TINYCODER_LMHEAD_Q8K") == nullptr &&
                       quantizedEmbeddings_.type == GGML_TYPE_Q8_0 &&
                       hiddenSize % 32 == 0 && !quantizedEmbeddings_.data.empty() &&
                       matMulVecQ8_0Row_SIMD(quantizedEmbeddings_.data.data(),
                                             hiddenData + logitStart * hiddenSize,
                                             vocabSize, hiddenSize,
                                             logitsData + logitStart * vocabSize)) {
                // Native Q8_0 tied table, one row per task.  The Q8_K copy
                // below is 8% larger and its two-phase batch scheduler is
                // pathological at seqLen==1; this path is what the decode
                // profile actually needs (LM head = 32% of the token).
                for (uint32_t s = logitStart + 1; s < logitStart + logitCount; ++s) {
                    matMulVecQ8_0Row_SIMD(quantizedEmbeddings_.data.data(),
                                          hiddenData + s * hiddenSize, vocabSize,
                                          hiddenSize, logitsData + s * vocabSize);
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
                    // Register-tiled AVX2 Q8_K x Q8_K GEMM first: the code below
                    // calls the per-block dot function pointer once per (row,
                    // block) -- 2.6M indirect calls per token for this 262k-row
                    // table.  The tiled kernel reuses the quantised hidden row and
                    // hsums once; the scalar loop stays as the non-AVX2 fallback.
                    if (matMulVecBatchQ8K_SIMD(q8kData, hPtr, 1, vocabSize,
                                               hiddenSize, logitRow)) {
                        continue;
                    }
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
                    // usePruning implies !lmHeadPruneUseless_, so this branch
                    // runs at most once before the latch disables it.
                    fprintf(stderr,
                            "[TinyCoder] P0 LM-head top-K pruning disabled: "
                            "candidate set covers %u/%u vocab rows (bounds too "
                            "loose for this quant). Falling back to full LM head.\n",
                            cand, vocabSize);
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

        {
            // llama-eval-callback's "result_norm" is the post-final-norm hidden
            // state and "result_output" the logits before the softcap.
            char tag[48];
            std::snprintf(tag, sizeof(tag), "result_norm");
            sumDbg(tag, hiddenData, static_cast<size_t>(seqLen) * hiddenSize);
            std::snprintf(tag, sizeof(tag), "result_output");
            sumDbg(tag, logitsData, static_cast<size_t>(seqLen) * vocabSize);
        }
        // Apply the final logit transform.  Muse-Glimmer scales by the
        // checkpoint's output_multiplier before a tanh softcap:
        //   logits = cap * tanh(output_multiplier * raw / cap)
        if (museArch) {
            const float cap = config_.finalLogitSoftcapping;
            const float mult = config_.outputMultiplier;
            for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                float *logitRow = logitsData + s * vocabSize;
                ThreadPool::current().parallelForSlab(0, vocabSize, [&](uint32_t i) {
                    float v = logitRow[i] * mult;
                    logitRow[i] = cap > 0.0f ? std::tanh(v / cap) * cap : v;
                });
            }
        }
        // Apply final logit softcapping (Gemma4 architecture)
        if (config_.architecture == ARCH_GEMMA4 && config_.finalLogitSoftcapping > 0.0f) {
            const float cap = config_.finalLogitSoftcapping;
            const float invCap = 1.0f / cap;
            // This was a serial loop over the whole vocabulary: 262k tanh calls
            // per token on ONE thread (~5-10 ms of Nemotron's decode).  Rows are
            // independent, so spread them over the pool; the arithmetic (and
            // therefore the logits) is unchanged.
            // Only the rows the LM head wrote carry logits (every row when
            // computeAllLogits, else the last one).  The loop ran over all
            // seqLen rows, so a 512-token prompt paid 511 extra tanh passes
            // over 262k uninitialised values: 1.9 s per prefill on
            // Nemotron-3.5-Bolt, growing linearly with the prompt, for output
            // nobody computes.
            for (uint32_t s = logitStart; s < logitStart + logitCount; ++s) {
                float *logitRow = logitsData + s * vocabSize;
                ThreadPool::current().parallelForSlab(0, vocabSize, [&](uint32_t i) {
                    logitRow[i] = std::tanh(logitRow[i] * invCap) * cap;
                });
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


    std::vector<std::vector<float>>
    Model::debugMuseLayerInputs(const std::vector<int32_t> &tokens,
                                const std::vector<uint32_t> &layers) {
        std::vector<std::vector<float>> out(layers.size());
        if (config_.architecture != ARCH_MUSE_GLIMMER || tokens.empty()) return out;
        const bool oldForce = forceCpuForward_;
        forceCpuForward_ = true;
        debugMuseTapLayers_ = layers;
        debugMuseTapOut_ = &out;
        clearKVCache();
        auto logits = forward(tokens, false);
        debugMuseTapOut_ = nullptr;
        debugMuseTapLayers_.clear();
        forceCpuForward_ = oldForce;
        if (logits.size() < static_cast<size_t>(config_.vocabSize)) return {};
        return out;
    }

}// namespace tinycoder
