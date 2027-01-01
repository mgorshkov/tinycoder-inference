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
 * TinyCoder CUDA GPU offload engine -- qwen35moe hybrid prefix forward
 * 
 * forwardQwen35MoePrefix runs the offloaded layer prefix for the
 * qwen35moe hybrid (attention/GDN on the device, expert FFNs on the CPU).
 * It is ONE function of ~2700 lines and stays in one translation unit:
 * splitting it further means extracting the layer body into a
 * context-carrying helper, which is a behaviour refactor, not a move.
 *
 * Part of the CUDA offload engine split out of the former GPUCompute.cu.
 * The shared kernels/device helpers live in GPUComputeInternal.hpp
 * (anonymous namespace, so each translation unit gets its own
 * internal-linkage copy).  This file is one section of that split:
 * helpers (cuBLAS GEMMs), the qwen35moe prefix, the dense forward,
 * the CUDA-graph lifecycle, and the streamed GEMV path.
 */

#ifdef USE_CUDA

#include "EXL3Kernels.hpp"
#include "GPUComputeInternal.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tinycoder::gpu {
    namespace {
        // ---- Trunk phase timing (TINYCODER_TRUNK_PROF) ----------------------
        // layerGpuMs conflates attention, the GDN/SSM recurrent block and the
        // projection GEMMs, so nothing can be attributed to any of them.  These
        // events bracket the GDN block; synced once per layer, no-op unless the
        // env var is set.
        cudaEvent_t gGdnEv0 = nullptr;
        cudaEvent_t gGdnEv1 = nullptr;
        double gGdnMsTotal = 0.0;
    }// namespace
    bool GPUModel::forwardQwen35MoePrefix(const std::vector<int32_t> &tokens,
                                          bool computeAllLogits, float *logitsOut,
                                          std::string &errMsg) {
        if (!allocated_) {
            errMsg = "GPU model not uploaded";
            return false;
        }
        if (tokens.empty()) return true;
        if (geom_.architecture != 2 || geom_.expertCount == 0 ||
            geom_.expertUsedCount == 0) {
            errMsg = "forwardQwen35MoePrefix called for non-qwen35moe geometry";
            return false;
        }
        uint32_t seqLen = static_cast<uint32_t>(tokens.size());
        uint32_t nGpu = geom_.numGpuLayers;
        if (nGpu == 0) nGpu = geom_.numLayers;
        // qwen35moe is FULL-OFFLOAD ONLY (the CPU has no partial-offload
        // continuation for it; TINYCODER_NGL is ignored in the adapter).
        const bool fullOffload = (nGpu == geom_.numLayers);
        if (!fullOffload) {
            errMsg = "qwen35moe requires full offload (no partial)";
            return false;
        }
        const uint32_t H = geom_.hiddenSize;
        // (I = intermediateSize is unused here: the MoE FFN replaces the dense
        // FFN, so no dense ffnGate/ffnUp GEMVs run in this function.)
        const uint32_t nHeads = geom_.numAttentionHeads;
        const uint32_t nKV = geom_.numKVHeads;
        const uint32_t hd = geom_.headDim;
        const uint32_t qLen = nHeads * hd, kvLen = nKV * hd;
        const uint32_t pos = static_cast<uint32_t>(kvPos_);

        // Qwen35MoE dense-hybrid geometry (shared with qwen35).
        const uint32_t dInner = geom_.ssmInnerSize;           // 4096
        const uint32_t headK = geom_.ssmStateSize;            // 128
        const uint32_t nKHeads = geom_.ssmGroupCount;         // 16
        const uint32_t nVHeads = geom_.ssmTimeStepRank;       // 32
        const uint32_t headV = dInner / std::max(nVHeads, 1u);// 128
        const uint32_t keyDim = headK * nKHeads;              // 2048
        const uint32_t valueDim = headV * nVHeads;            // 4096
        const uint32_t convK = geom_.ssmConvKernel;           // 4
        const uint32_t convChannels = 2 * keyDim + valueDim;  // 8192
        const uint32_t qkvDim = convChannels;
        const uint32_t qgDims = nHeads * 2 * hd;

        // MoE geometry.
        const uint32_t expertCount = geom_.expertCount;   // 256
        const uint32_t expertUsed = geom_.expertUsedCount;// 8
        const uint32_t expertFF = geom_.expertFF;         // 512
        const uint32_t sharedFF = geom_.expertSharedFF;   // 512

        if (!ensureScratch(seqLen, errMsg)) return false;
        DeviceScratch &s = scratch_;
        cudaMemcpyAsync(s.tokens, tokens.data(), seqLen * sizeof(int32_t),
                        cudaMemcpyHostToDevice, g_stream);
        cudaStreamSynchronize(g_stream);

        // ---- MoE stats instrumentation.  Cheap steady_clock hooks only (no
        // per-layer stream syncs, no prints in the hot loop): enabled by
        // TINYCODER_MOE_STATS=1 OR the legacy TINYCODER_GPU_VERBOSE=1 (which
        // ALSO adds slower per-stage debug elsewhere -- never use it for
        // timing).  The [moe fwd] line is the ONLY print (once per forward).
        const bool moeTr = g_verbose ||
                           (std::getenv("TINYCODER_MOE_STATS") != nullptr);
        auto tF0 = std::chrono::steady_clock::now();
        if (moeTr) {
            if (!moeEvStart_) cudaEventCreate(&moeEvStart_);
            if (!moeEvEnd_) cudaEventCreate(&moeEvEnd_);
            cudaEventRecord(moeEvStart_, g_stream);
        }
        uint64_t cacheHits = 0, cacheMisses = 0, cacheMissBytes = 0;
        double cpuRouterMs = 0.0, layerGpuMs = 0.0, moeBlockMs = 0.0;
        double syncWaitMs = 0.0;
        double rankLoopMs = 0.0;// rank GEMV loop: fills + enqueues (host-side)
        double fillMs = 0.0;    // batched-path parallel fill (PHASE 1b/1c)
        double stRouterMs = 0.0, stSchedMs = 0.0, stH2dMs = 0.0;
        bool moeFallbackWarned = false;

        // ---- Device-side phase profile (TINYCODER_PHASE_PROFILE=1) ----
        //
        // The [moe fwd] host timers (syncWaitMs / rankLoopMs / fillMs /
        // cpuRouterMs) measure HOST wall between enqueues, so a host-stall
        // (the pinned D2H handoff, the blocking sync) gets attributed to
        // "sync" even though the DEVICE may have already finished -- and the
        // device may still be draining the trunk while the host runs the
        // router.  To separate DEVICE time from HOST time inside the per-layer
        // wall, TINYCODER_PHASE_PROFILE=1 records stream-ordered CUDA events
        // at three boundaries per layer (layer start, post-trunk+shexp+D2H
        // enqueue, post-rank+addScaled enqueue), then accumulates the DEVICE
        // deltas:
        //   trunkDev  = ev1 - ev0  (true SM/engine time the trunk+D2H+shexp
        //                            consumed on the stream -- INCLUDES any
        //                            queue-wait on the previous layer's tail)
        //   gapDev    = ev2 - ev1  (device-idle stretch while the host ran the
        //                            CPU router + fills + enqueues -- if this
        //                            dominates, the WALL is host-side and the
        //                            fix is CPU/GPU overlap, not more kernels)
        // Events are local (created lazily, destroyed before return); nothing
        // is recorded unless the env flag is set.
        // TINYCODER_PROFILE is the documented switch and used to print an EMPTY
        // "FORWARD PROFILE" block on the GPU path, because only the host
        // ScopedProfile stages were collected and this path records none of
        // them.  It now also enables the event-based phase timings, which are
        // the numbers that actually describe the GPU path.
        static thread_local const bool phaseProf = [] {
            const char *a = std::getenv("TINYCODER_PHASE_PROFILE");
            const char *b = std::getenv("TINYCODER_PROFILE");
            return (a != nullptr && a[0] != '\0' && a[0] != '0') ||
                   (b != nullptr && b[0] != '\0' && b[0] != '0');
        }();
        struct PhaseAcc {
            double trunkMs = 0.0;     // ev1-ev0 per layer (trunk+D2H+shexp dev)
            double gapMs = 0.0;       // ev2-ev1 per layer (router+fill host gap)
            double tailMs = 0.0;      // next-ev0 - ev2 (residual + addScaled dev)
            double lmHeadMs = 0.0;    // final norm + LM-head GEMV + D2H (dev)
            double hostRouterMs = 0.0;// cpuRouterMs (reported for the diff)
        };
        // Per-layer event ring [L][slot]: 3 stream-ordered events per layer.
        // Recorded with NO host syncs; all deltas are computed ONCE after the
        // final cudaStreamSynchronize(g_stream) (the true completion point),
        // so this probe adds zero extra syncs to the critical path.
        // 4 slots: 0 layer start, 3 end of attention, 1 post-trunk+D2H+shexp,
        // 2 post-rank.  Slot 3 splits attention from the trunk tail so the
        // trunk's 42 ms/layer can be attributed.
        std::vector<std::array<cudaEvent_t, 4>> phaseEv;
        if (phaseProf) {
            // Sizing by nGpu (the loop caps at nGpu && nRealLayers, so the
            // worst case is nGpu entries; MTP layers are never executed).
            phaseEv.resize(nGpu);
            for (auto &row: phaseEv) {
                for (auto &ev: row) {
                    cudaEventCreate(&ev);
                }
            }
        }
        std::vector<uint8_t> phaseMarked;
        if (phaseProf) phaseMarked.assign(nGpu, 0);
        auto phaseMark = [&](uint32_t layerIdx, uint32_t slot) {
            if (!phaseProf) return;
            if (layerIdx < phaseMarked.size()) {
                phaseMarked[layerIdx] |= static_cast<uint8_t>(1u << slot);
            }
            cudaEventRecord(phaseEv[layerIdx][slot], g_stream);
        };
        if (moeTr) {
            std::fprintf(stderr,
                         "[moe tr] entry seqLen=%u expertCacheBuilt_=%d "
                         "moeCpuFn_=%d nGpu=%u\n",
                         seqLen, expertCacheBuilt_ ? 1 : 0, moeCpuFn_ ? 1 : 0,
                         nGpu);
        }
        // Per-layer wall-clock hooks: layerGpuMs accumulates the enqueue-to-D2H
        // interval (GPU work + launch overhead); moeBlockMs accumulates the
        // hybrid-handoff interval (D2H sync .. residual) minus the CPU router.
        auto tLayer0 = std::chrono::steady_clock::now();
        auto startLayer = [&]() {
            tLayer0 = std::chrono::steady_clock::now();
        };
        auto endLayerGpu = [&]() {
            layerGpuMs += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - tLayer0)
                                  .count();
        };
        auto tMoe0 = std::chrono::steady_clock::now();
        auto startMoeBlock = [&]() {
            tMoe0 = std::chrono::steady_clock::now();
        };
        auto endMoeBlock = [&]() {
            moeBlockMs += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - tMoe0)
                                  .count();
        };
        // ---- PER-LAYER expert geometry accessors (2026-09-17) ----
        // The Ornith Q4_K_M mix changes the DOWN expert quant type between
        // layers (most layers down=Q6_K 210 B/block, layers 5-6 down=Q4_K
        // 144 B/block).  The member globals (expertType_/expertRowBytesGate_/
        // expertDownType_/expertRowBytesDown_) are overwritten every upload
        // step and hold only the LAST layer's values, so the cache decode must
        // derive gate/down geometry from THIS layer's ExpertSlot record
        // (falling back to the globals when the record is missing).
        auto layGateType = [&](uint32_t L) -> uint32_t {
            const uint32_t t = expertCache_[L].gateType;
            return t ? t : expertType_;
        };
        auto layGateRowBytes = [&](uint32_t L) -> uint32_t {
            const uint32_t rb = expertCache_[L].gateRowBytes;
            return rb ? rb : expertRowBytesGate_;
        };
        auto layDownType = [&](uint32_t L) -> uint32_t {
            const uint32_t t = expertCache_[L].downType;
            return t ? t : (expertDownType_ ? expertDownType_ : expertType_);
        };
        auto layDownRowBytes = [&](uint32_t L) -> uint32_t {
            const uint32_t rb = expertCache_[L].downRowBytes;
            return rb ? rb : expertRowBytesDown_;
        };
        auto layGateSliceB = [&](uint32_t L) -> uint64_t {
            return static_cast<uint64_t>(expertFF_) * layGateRowBytes(L);
        };
        auto layDownSliceB = [&](uint32_t L) -> uint64_t {
            return static_cast<uint64_t>(expertHM_) * layDownRowBytes(L);
        };

        // ---- Embedding (K-quant / legacy) — same dispatch as qwen35. ----
        {
            const uint32_t blocksPerRow = hostBlocksPerRow(embedType_, H);
            const uint8_t *eQ = reinterpret_cast<const uint8_t *>(embedQ_);
            if (embedType_ == kTypeF16) {
                kEmbedF16<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, embedRowBytes_,
                        geom_.vocabSize);
            } else if (embedType_ == kTypeQ5K || embedType_ == kTypeQ5_0) {
                kEmbedDequantQ5K<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            } else if (embedType_ == kTypeQ4K) {
                kEmbedDequantQ4K<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            } else if (embedType_ == kTypeQ6K) {
                kEmbedDequantQ6K<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            } else if (embedType_ == kTypeQ8_0) {
                kEmbedDequantSmall32<kTypeQ8_0><<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            } else if (embedType_ == kTypeIQ4NL) {
                kEmbedDequantSmall32<kTypeIQ4NL><<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            } else {
                kEmbedDequant<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            }
        }
        // TINYCODER_DUMP_NORM=1: dump the GPU's embedding output (s.hidden)
        // before any layer, so a GPU-vs-CPU divergence can be localized to the
        // embedding vs the L0 recurrent/attention block.
        {
            const char *dn4 = std::getenv("TINYCODER_DUMP_NORM");
            if (dn4 != nullptr && dn4[0] != '\0' && dn4[0] != '0' && seqLen >= 1) {
                cudaStreamSynchronize(g_stream);
                float e0[8];
                cudaMemcpy(e0, s.hidden, 8 * sizeof(float), cudaMemcpyDeviceToHost);
                double esum = 0.0;
                for (uint32_t i = 0; i < H; ++i) {
                    float t;
                    cudaMemcpy(&t, s.hidden + i, sizeof(float),
                               cudaMemcpyDeviceToHost);
                    esum += static_cast<double>(t) * t;
                }
                std::fprintf(stderr,
                             "[gpu emb] hidden[0..7]={%.6f %.6f %.6f %.6f %.6f "
                             "%.6f %.6f %.6f} ||h||=%.3f\n",
                             e0[0], e0[1], e0[2], e0[3], e0[4], e0[5], e0[6], e0[7],
                             std::sqrt(esum));
            }
        }

        // Dense projection helper.  qwen35moe runs the SAME math for prefill
        // (seqLen>1) and decode (seqLen==1): a per-token loop of the exact
        // quantized GEMV (launchQGemv), NEVER an fp16 cuBLAS GEMM.
        //
        // Exact per-token GEMVs are what make batch == sequential (and
        // GPU == CPU) here.  The hybrid CPU router (moeCpuFn_) consumes a D2H
        // mirror of the post-attn norm, and the prefill changed it: the old
        // fp16 cuBLAS GEMM rounded every projection differently from the
        // fp32 decode GEMV (visible as ~1e-3 router-logit deltas at layer 0),
        // and the MoE top-8 set is knife-edge (probabilities clustered within
        // ~1e-3), so a borderline expert flipped by layer 2 and diverged
        // chaotically over the 40 layers (maxDiff ~19, different top-1).  With
        // identical activations the CPU router selects bit-identical experts
        // and batch collapses to the (already verified) decode path.
        //
        // launchQGemv covers every type these projections use (K-quants via
        // kQGemv*, Q8_0 via kQGemvSmall32, F32 via kQ35F32Gemv), so no fp16
        // conversion path is needed at all.
        // ---- Dense-trunk prefill: batched int8 GEMM for the WIDE projections
        // ------------------------------------------------------------------
        // The per-token GEMV loop below streams each layer's weight matrix once
        // PER TOKEN.  For the wide Q4_K/Q6_K projections (attnQKV, attnGate,
        // ssmOut, shared-expert gate/up/down — nRows >= 1024) one int8 GEMM for
        // the whole batch reads them once per layer instead.  Narrow projections
        // (ssmBetaQ / ssmAlphaQ, tens of rows) stay on the exact per-token
        // GEMV: they were the pathological case when every shape was routed
        // through int8Gemm (0.6 tok/s), because the GEMM tile grid degenerates
        // for a handful of rows.  TINYCODER_TRUNK_GEMM=0 restores the exact
        // path for batch == sequential == CPU parity.
        static const bool trunkGemm = [] {
            const char *e = std::getenv("TINYCODER_TRUNK_GEMM");
            return e == nullptr || e[0] != '0';
        }();
        static const uint32_t trunkGemmMin = [] {
            const char *e = std::getenv("TINYCODER_TRUNK_GEMM_MIN");
            const long v = e ? std::strtol(e, nullptr, 10) : 0;
            return static_cast<uint32_t>(v > 0 ? v : 256);
        }();
        auto gemv = [&](const DeviceMatrix &m, const float *x, float *y,
                        uint32_t nRows, uint32_t nCols,
                        const char *what) -> bool {
            (void) what;
            if (m.q == nullptr || nRows == 0) return true;
            // IQ quants (the 7B iq3_xxs checkpoint) also go through the
            // batched int8 tensor-core GEMM: without them the dense path
            // launches one GEMV per token per projection (512 x 7 x 28 =
            // ~100k launches per prefill), which is why the IQ models trailed
            // llama.cpp on prefill while the K-quants did not.
            // nCols == H was too strict: it excluded exactly the projections
            // whose INPUT width differs from the hidden size (ffnDown: cols =
            // intermediate; attnO: cols = qLen), which then fell back to one
            // GEMV launch per token.  int8Gemm only needs cols % 512 == 0.
            if (trunkGemm && seqLen > 1 && nRows >= trunkGemmMin &&
                (nCols & 511) == 0 &&
                (m.type == kTypeQ4K || m.type == kTypeQ6K ||
                 m.type == kTypeQ8_0 || m.type == kTypeIQ2S ||
                 m.type == kTypeIQ3_XXS || m.type == kTypeIQ2XS)) {
                if (int8Gemm(static_cast<int>(m.type), m.q, x, y, seqLen,
                             nRows, nCols, m.blocksPerRow,
                             reinterpret_cast<void *>(g_stream))) {
                    return true;
                }
            }
            // EXL3 prefill: one trellis decode per matrix + an fp16 GEMM,
            // instead of re-reading the trellis once per token.
            if (seqLen > 1 && m.type == kTypeEXL3) {
                std::string exl3BErr;
                if (gemmExl3Batch(m, x, y, seqLen, exl3BErr)) return true;
            }
            for (uint32_t st = 0; st < seqLen; ++st) {
                launchQGemv(m.type, m.q, x + static_cast<size_t>(st) * nCols,
                            y + static_cast<size_t>(st) * nRows, nRows, nCols,
                            m.rowBytes, m.blocksPerRow, q8k_, q8kBytes_);
            }
            return true;
        };

        const float invSqrtV = 1.0f / std::sqrt(static_cast<float>(headV));
        const uint32_t nDims = geom_.ropeDimensionCount > 0
                                       ? geom_.ropeDimensionCount
                                       : 64;

        // ---- Offloaded layer prefix (all layers; qwen35moe is full offload).
        // The MTP (NextN) block is never executed on the main decode path.
        const uint32_t nRealLayers =
                geom_.numLayers - geom_.nextnPredictLayers;
        // Overlapped staged-prefill priming: enqueue the first two layer
        // copies BEFORE the layer loop so layer 0/1 staging overlaps the
        // embedding + layer-0 trunk instead of starting at the MoE block.
        const uint32_t nGpuLayersAll =
                geom_.numGpuLayers ? geom_.numGpuLayers : geom_.numLayers;
        if (stageActive() && seqLen > 1 && moeStageFn_ && residentEnabled_ &&
            residentActive_ && nGpuLayersAll > 0) {
            stageResidentExperts(0);
            if (nGpuLayersAll > 1) stageResidentExperts(1);
        }
        for (uint32_t L = 0; L < nGpu && L < nRealLayers; ++L) {
            const DeviceLayer &w = layers_[L];
            if (moeTr) startLayer();
            phaseMark(L, 0);// ev0: layer start (trunk boundary)

            // ---- Attention / recurrent block (identical to qwen35) ----
            kRMSNormRow<<<seqLen, 1024, 1024 * sizeof(float), g_stream>>>(
                    s.hidden, s.norm, w.rmsNormAttn, H, seqLen, 1e-6f);

            // TINYCODER_DUMP_NORM=1: dump the GPU's L0 attention norm (the
            // recurrent block's input, BEFORE any conv/GDN math) so it can be
            // compared against the CPU's `[cpuattnnorm]` -- both are
            // rmsNormAttn(embedding), so any difference isolates
            // kRMSNormRow / the rmsNormAttn upload (embedding is already
            // verified byte-identical).
            {
                const char *dnA = std::getenv("TINYCODER_DUMP_NORM");
                if (L == 0 && dnA != nullptr && dnA[0] != '\0' &&
                    dnA[0] != '0') {
                    cudaStreamSynchronize(g_stream);
                    float a0[8];
                    cudaMemcpy(a0, s.norm, 8 * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    std::fprintf(stderr,
                                 "[gpuattnnorm] L0 attnNorm[0..4]={%.6f %.6f "
                                 "%.6f %.6f %.6f} (8th=%.6f)\n",
                                 a0[0], a0[1], a0[2], a0[3], a0[4], a0[7]);
                }
            }

            if ((L + 1) % geom_.fullAttentionInterval != 0) {
                // =================== Recurrent (gated delta net) ===========
                if (!gemv(w.attnQKV, s.norm, s.qkv, qkvDim, H, "attnQKV") ||
                    !gemv(w.attnGate, s.norm, s.q35z, dInner, H, "attnGate") ||
                    !gemv(w.ssmBetaQ, s.norm, s.q35Beta, nVHeads, H,
                          "ssmBetaQ") ||
                    !gemv(w.ssmAlphaQ, s.norm, s.q35GateV, nVHeads, H,
                          "ssmAlphaQ")) {
                    return false;
                }
                // beta=sigmoid(beta); gateV=softplus(alpha+dt.bias)*ssm_a
                kQ35BetaGate<<<seqLen, 64, 0, g_stream>>>(
                        s.q35Beta, s.q35GateV, w.ssmDtBiasFull, w.ssmABroadcast,
                        s.q35Beta, s.q35GateV, seqLen, nVHeads);

                // Sequential recurrence over tokens (per-layer persistent state).
                float *q35ConvState =
                        q35ConvState_ + static_cast<size_t>(L) * (convK - 1) * convChannels;
                float *q35GdnState =
                        q35GdnState_ + static_cast<size_t>(L) * nVHeads * headV * headV;
                const float *convW = static_cast<const float *>(w.ssmConv1d.q);
                const uint32_t convBlocks = (convChannels + 255) / 256;
                {
                    static const bool tprof =
                            std::getenv("TINYCODER_TRUNK_PROF") != nullptr;
                    if (tprof) {
                        if (gGdnEv0 == nullptr) {
                            cudaEventCreateWithFlags(&gGdnEv0,
                                                     cudaEventDisableTiming);
                            cudaEventCreateWithFlags(&gGdnEv1,
                                                     cudaEventDisableTiming);
                        }
                        cudaEventRecord(gGdnEv0, g_stream);
                    }
                }
                // Chunk-scan recurrence (default).  The earlier warp-tree GDN
                // reduction drifted ~1e-6/token from the per-token kernel,
                // which flipped the knife-edge qwen35moe expert router (GPU
                // top-1 "2" vs CPU "<think>").  kQ35GdnScanExact reproduces
                // the per-token fma order bit-for-bit, so prefill and decode
                // now agree and the fast path is correct.
                // TINYCODER_MOE_LEGACY_RECUR=1 restores the per-token loop.
                const char *legacyEnv =
                        std::getenv("TINYCODER_MOE_LEGACY_RECUR");
                const bool legacyRecur =
                        legacyEnv != nullptr && legacyEnv[0] != '\0' &&
                        legacyEnv[0] != '0';
                if (seqLen > 1 && !legacyRecur) {
                    // Chunk scans (2026-11-04): three launches per layer for
                    // the whole prompt instead of one conv + one L2-norm + one
                    // GDN launch per token.  Same math/state order, bit-exact
                    // with the per-token path up to fp32 reassociation in the
                    // warp-reduced GDN dot.
                    const char *convStepEnv =
                            std::getenv("TINYCODER_MOE_CONV_STEP");
                    const bool convStep = convStepEnv != nullptr &&
                                          convStepEnv[0] != '\0' &&
                                          convStepEnv[0] != '0';
                    if (convStep) {
                        for (uint32_t st = 0; st < seqLen; ++st) {
                            kQ35ConvStep<<<convBlocks, 256, 0, g_stream>>>(
                                    convW,
                                    s.qkv + static_cast<size_t>(st) * convChannels,
                                    s.convIn,
                                    s.convOut + static_cast<size_t>(st) * convChannels,
                                    q35ConvState, convChannels, convK);
                        }
                    } else {
                        kQ35ConvScan<<<convBlocks, 256, 0, g_stream>>>(
                                convW, s.qkv, s.convOut, q35ConvState,
                                convChannels, convK, seqLen);
                    }
                    kQ35L2NormHeads<<<dim3(seqLen, nVHeads), 128, 0, g_stream>>>(
                            s.convOut, s.qN, s.kN, s.vN, headK, headV, nKHeads,
                            nVHeads, keyDim, valueDim, seqLen,
                            geom_.gdnVHeadsTiled);
                    const char *gdnStepEnv =
                            std::getenv("TINYCODER_MOE_GDN_STEP");
                    const bool gdnStep = gdnStepEnv != nullptr &&
                                         gdnStepEnv[0] != '\0' &&
                                         gdnStepEnv[0] != '0';
                    if (gdnStep) {
                        for (uint32_t st = 0; st < seqLen; ++st) {
                            kQ35GdnStepBatch<128>
                                    <<<nVHeads, 128, 0, g_stream>>>(
                                            s.qN + static_cast<size_t>(st) * nVHeads * headK,
                                            s.kN + static_cast<size_t>(st) * nVHeads * headK,
                                            s.vN + static_cast<size_t>(st) * nVHeads * headV,
                                            s.q35Beta + static_cast<size_t>(st) * nVHeads,
                                            s.q35GateV + static_cast<size_t>(st) * nVHeads,
                                            q35GdnState,
                                            s.gdnOut + static_cast<size_t>(st) * valueDim,
                                            nVHeads, invSqrtV);
                        }
                    } else {
                        // Shared-memory, row-per-thread scan: its per-row dot
                        // uses the SAME 4-accumulator order as the per-token
                        // kernel (q35ColDot4), so prefill and decode are
                        // bit-identical and the MoE router does not flip.
                        constexpr uint32_t kGdnSmem =
                                128u * 32u * sizeof(float);
                        static const bool gdnSmemOk = [] {
                            cudaError_t e = cudaFuncSetAttribute(
                                    kQ35GdnScanSmem<128, 32>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(128u * 32u * sizeof(float)));
                            if (e != cudaSuccess) (void) cudaGetLastError();
                            return e == cudaSuccess;
                        }();
                        if (gdnSmemOk) {
                            kQ35GdnScanSmem<128, 32><<<nVHeads * 4u, 32,
                                                       kGdnSmem, g_stream>>>(
                                    s.qN, s.kN, s.vN, s.q35Beta, s.q35GateV,
                                    q35GdnState, s.gdnOut, nVHeads, valueDim,
                                    seqLen, invSqrtV);
                        } else {
                            kQ35GdnScanExact<128>
                                    <<<nVHeads * 32u, 128, 0, g_stream>>>(
                                            s.qN, s.kN, s.vN, s.q35Beta,
                                            s.q35GateV, q35GdnState, s.gdnOut,
                                            nVHeads, valueDim, seqLen, invSqrtV);
                        }
                    }
                } else {
                    for (uint32_t st = 0; st < seqLen; ++st) {
                        const float *qkv = s.qkv + static_cast<size_t>(st) * qkvDim;
                        kQ35ConvStep<<<convBlocks, 256, 0, g_stream>>>(
                                convW, qkv, s.convIn, s.convOut, q35ConvState,
                                convChannels, convK);
                        // TINYCODER_DUMP_NORM=1: dump GPU L0 token-0 recurrent
                        // intermediates (qkv, convOut post-silu) to bisect against
                        // the CPU's [cpuqkv]/[cpuconv] (zero recurrent state at
                        // st==0, so convOut = silu(conv(qkv)) is a pure function).
                        const char *dnR = std::getenv("TINYCODER_DUMP_NORM");
                        if (L == 0 && st == 0 && dnR != nullptr && dnR[0] != '\0' &&
                            dnR[0] != '0') {
                            cudaStreamSynchronize(g_stream);
                            float q0[5], c0[5];
                            cudaMemcpy(q0, s.qkv, 5 * sizeof(float),
                                       cudaMemcpyDeviceToHost);
                            cudaMemcpy(c0, s.convOut, 5 * sizeof(float),
                                       cudaMemcpyDeviceToHost);
                            std::fprintf(stderr,
                                         "[gpuqkv] L0T0 qkv[0..4]={%.6f %.6f %.6f "
                                         "%.6f %.6f}\n",
                                         q0[0], q0[1], q0[2], q0[3], q0[4]);
                            std::fprintf(stderr,
                                         "[gpuconv] L0T0 convOut[0..4]={%.6f %.6f "
                                         "%.6f %.6f %.6f}\n",
                                         c0[0], c0[1], c0[2], c0[3], c0[4]);
                        }
                        kQ35L2NormHeads<<<dim3(1, nVHeads), 128, 0, g_stream>>>(
                                s.convOut, s.qN, s.kN, s.vN, headK, headV, nKHeads,
                                nVHeads, keyDim, valueDim, 1,
                                geom_.gdnVHeadsTiled);
                        const float *betaRow = s.q35Beta + static_cast<size_t>(st) * nVHeads;
                        const float *gateRow = s.q35GateV + static_cast<size_t>(st) * nVHeads;
                        float *gdnRow = s.gdnOut + static_cast<size_t>(st) * valueDim;
                        // Same warp-per-row kernel as the chunk prefill (one
                        // token), so batch and sequential are identical.
                        if (legacyRecur) {
                            kQ35GdnStepBatch<128><<<nVHeads, 128, 0, g_stream>>>(
                                    s.qN, s.kN, s.vN, betaRow, gateRow, q35GdnState,
                                    gdnRow, nVHeads, invSqrtV);
                        } else {
                            kQ35GdnStepBatch<128><<<nVHeads, 128, 0, g_stream>>>(
                                    s.qN, s.kN, s.vN, betaRow, gateRow, q35GdnState,
                                    gdnRow, nVHeads, invSqrtV);
                        }
                    }
                }
                // TINYCODER_DUMP_RECUR=1: row-by-row recurrent intermediates at
                {
                    static const bool tprof =
                            std::getenv("TINYCODER_TRUNK_PROF") != nullptr;
                    if (tprof) {
                        cudaEventRecord(gGdnEv1, g_stream);
                        cudaEventSynchronize(gGdnEv1);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, gGdnEv0, gGdnEv1);
                        gGdnMsTotal += ms;
                        std::fprintf(stderr,
                                     "[trunk] L=%u gdn=%.2fms seqLen=%u\n",
                                     L, ms, seqLen);
                    }
                }
                // L0 (convOut / qN / gdnOut) for chunk-scan vs per-token A/B.
                if (L == 0 && std::getenv("TINYCODER_DUMP_RECUR") != nullptr) {
                    static int dbg = 0;
                    if (dbg < 1) {
                        ++dbg;
                        cudaStreamSynchronize(g_stream);
                        const uint32_t rows = std::min(seqLen, 4u);
                        for (uint32_t r = 0; r < rows; ++r) {
                            float c0[3], q0[3], g0[3];
                            cudaMemcpy(c0, s.convOut + static_cast<size_t>(r) * convChannels,
                                       3 * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaMemcpy(q0, s.qN + static_cast<size_t>(r) * nVHeads * headK,
                                       3 * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaMemcpy(g0, s.gdnOut + static_cast<size_t>(r) * valueDim,
                                       3 * sizeof(float), cudaMemcpyDeviceToHost);
                            std::fprintf(stderr,
                                         "[recur] L0 row=%u conv={%.6f %.6f "
                                         "%.6f} qN={%.6f %.6f %.6f} gdn={%.6f "
                                         "%.6f %.6f}\n",
                                         r, c0[0], c0[1], c0[2], q0[0], q0[1],
                                         q0[2], g0[0], g0[1], g0[2]);
                        }
                    }
                }
                kQ35GatedRmsNormHeads<<<dim3(seqLen, nVHeads), 128, 0, g_stream>>>(
                        s.q35z, s.gdnOut, w.ssmNorm, headV, nVHeads, seqLen);
                if (!gemv(w.ssmOut, s.gdnOut, s.attnProj, H, valueDim,
                          "ssmOut")) {
                    return false;
                }
                if (L == 0 && std::getenv("TINYCODER_DUMP_RECUR") != nullptr) {
                    static int dbg2 = 0;
                    if (dbg2 < 1) {
                        ++dbg2;
                        cudaStreamSynchronize(g_stream);
                        const uint32_t rows = std::min(seqLen, 4u);
                        for (uint32_t r = 0; r < rows; ++r) {
                            float a0[3];
                            cudaMemcpy(a0, s.attnProj + static_cast<size_t>(r) * H,
                                       3 * sizeof(float), cudaMemcpyDeviceToHost);
                            std::fprintf(stderr,
                                         "[attnproj] L0 row=%u {%.6f %.6f %.6f}\n",
                                         r, a0[0], a0[1], a0[2]);
                        }
                    }
                }
                // TINYCODER_DUMP_NORM=1: dump GPU L0 token-0 gdnOut (post
                // gated-RMSNorm × silu(z)) and attnProj (post ssmOut) to bisect
                // against the CPU reference.  gdnOut[0..4] is token s's
                // [headV*nVHeads] slice; attnProj[0..4] is the ssmOut output.
                const char *dnO = std::getenv("TINYCODER_DUMP_NORM");
                if (L == 0 && dnO != nullptr && dnO[0] != '\0' &&
                    dnO[0] != '0') {
                    cudaStreamSynchronize(g_stream);
                    float g0[5], p0[5];
                    cudaMemcpy(g0, s.gdnOut, 5 * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    cudaMemcpy(p0, s.attnProj, 5 * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    if (seqLen > 1) {
                        const size_t last =
                                static_cast<size_t>(seqLen - 1) * valueDim;
                        float gl[5], pl[5];
                        cudaMemcpy(gl, s.gdnOut + last, 5 * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        cudaMemcpy(pl, s.attnProj + static_cast<size_t>(seqLen - 1) * H,
                                   5 * sizeof(float), cudaMemcpyDeviceToHost);
                        std::fprintf(stderr,
                                     "[gpulast] L0 gdnOut[last]={%.6f %.6f "
                                     "%.6f %.6f %.6f} attnProj[last]={%.6f "
                                     "%.6f %.6f %.6f %.6f}\n",
                                     gl[0], gl[1], gl[2], gl[3], gl[4], pl[0],
                                     pl[1], pl[2], pl[3], pl[4]);
                    }
                    std::fprintf(stderr,
                                 "[gpuout] L0 gdnOut[0..4]={%.6f %.6f %.6f "
                                 "%.6f %.6f} attnProj[0..4]={%.6f %.6f %.6f "
                                 "%.6f %.6f}\n",
                                 g0[0], g0[1], g0[2], g0[3], g0[4], p0[0], p0[1],
                                 p0[2], p0[3], p0[4]);
                }
            } else {
                // =================== Full attention =======================
                if (!gemv(w.attnQ, s.norm, s.q35QGate, qgDims, H, "attnQ") ||
                    !gemv(w.attnK, s.norm, s.k, kvLen, H, "attnK") ||
                    !gemv(w.attnV, s.norm, s.v, kvLen, H, "attnV")) {
                    return false;
                }
                // Per-head Q RMSNorm (Q slice) + K RMSNorm.
                // Fused q/k RMSNorm + partial MRoPE (one kernel each).
                kQ35QNormRoPE<<<dim3(seqLen, nHeads), 128,
                                128 * sizeof(float), g_stream>>>(
                        s.q35QGate, s.q, w.attnQNorm, hd, nDims, nHeads, seqLen,
                        pos, nullptr, mropeCos_, mropeSin_);
                kQ35KNormRoPE<<<dim3(seqLen, nKV), 128, 128 * sizeof(float),
                                g_stream>>>(s.k, w.attnKNorm, hd, nDims, nKV,
                                            seqLen, pos, nullptr, mropeCos_,
                                            mropeSin_);
                // Store K/V into the layer's KV cache.
                // Full-attention layer; the KV cache is slotted by
                // floor(L/interval) (recurrent layers get no slot) — see
                // kvLayerOffset().  qwen35 stores fp32 KV (kvHalf_ is dense-only).
                float *kvK = reinterpret_cast<float *>(
                        static_cast<uint8_t *>(kvK_) + kvLayerOffset(L));
                float *kvV = reinterpret_cast<float *>(
                        static_cast<uint8_t *>(kvV_) + kvLayerOffset(L));
                kQ35StoreKV<<<seqLen, 256, 0, g_stream>>>(s.k, s.v, kvK, kvV,
                                                          seqLen, nKV, hd, pos, nullptr);
                // Flash attention (warp per (token, q-head), HD=256).
                const float invSqrtA = 1.0f / std::sqrt(static_cast<float>(hd));
                dim3 blk(32, 4);
                const char *asEnv = std::getenv("TINYCODER_ATTN_SPLIT");
                const bool splitAttn =
                        seqLen == 1 && attnPartialAcc_ != nullptr &&
                        attnChunks_ > 1 &&
                        (asEnv == nullptr || asEnv[0] == '\0' || asEnv[0] != '0');
                if (splitAttn) {
                    kWarpAttentionSplit<256, float, 1>
                            <<<dim3(1, attnChunks_, nHeads), dim3(32, 1), 0,
                               g_stream>>>(s.q, kvK, kvV, attnPartialAcc_,
                                           attnPartialM_, attnPartialL_, 1,
                                           nHeads, nKV, pos, attnChunks_,
                                           attnChunk_, invSqrtA);
                    kAttnCombinePartial<256>
                            <<<dim3(1, nHeads), 32, 0, g_stream>>>(
                                    attnPartialAcc_, attnPartialM_,
                                    attnPartialL_, s.attnOut, 1, nHeads,
                                    attnChunks_);
                } else {
                    // TINYCODER_ATTN_MMA=1: block owns all heads of one
                    // token, K/V row staged once in shared memory.  Bit-
                    // identical math per head, 8x less global K/V traffic.
                    static const bool attnShared = [] {
                        const char *e = std::getenv("TINYCODER_ATTN_MMA");
                        return e != nullptr && e[0] != '0';
                    }();
                    if (attnShared && seqLen > 1) {
                        constexpr uint32_t kW = 8;
                        const uint32_t smem = 2 * 256 * sizeof(float);
                        kQ35PrefillAttnSharedKV<256, kW>
                                <<<dim3(seqLen, (nHeads + kW - 1) / kW),
                                   dim3(32, kW), smem, g_stream>>>(
                                        s.q, kvK, kvV, s.attnOut, seqLen, nHeads,
                                        nKV, pos, nullptr, invSqrtA);
                    } else {
                        kQ35WarpAttention<256><<<dim3(seqLen, (nHeads + 3) / 4), blk,
                                                 0, g_stream>>>(
                                s.q, kvK, kvV, s.attnOut, seqLen, nHeads, nKV, pos,
                                nullptr, invSqrtA);
                    }
                }
                // attnOut *= sigmoid(gate).
                kQ35SigmoidGate<<<seqLen, 256, 0, g_stream>>>(
                        s.attnOut, s.q35QGate, seqLen, nHeads, hd);
                if (!gemv(w.attnO, s.attnOut, s.attnProj, H, qLen, "attnO")) {
                    return false;
                }
            }
            kAddResidual<<<(seqLen * H + 255) / 256, 256, 0, g_stream>>>(
                    s.hidden, s.attnProj, seqLen * H);

            // ---- Post-attention RMSNorm + MoE FFN + residual ----
            // TINYCODER_DUMP_NORM=1: dump the GPU's pre-post-norm hidden and
            // the resulting post-attn norm at L0 (seqLen==1) so a GPU-vs-CPU
            // layer-0 divergence can be localized (hidden vs norm scale).
            {
                const char *dn3 = std::getenv("TINYCODER_DUMP_NORM");
                if (dn3 != nullptr && dn3[0] != '\0' && dn3[0] != '0' &&
                    L == 0) {
                    cudaStreamSynchronize(g_stream);
                    float h0[8];
                    cudaMemcpy(h0, s.hidden, 8 * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    double hsum = 0.0;
                    for (uint32_t i = 0; i < H; ++i) {
                        float t;
                        cudaMemcpy(&t, s.hidden + i, sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        hsum += static_cast<double>(t) * t;
                    }
                    std::fprintf(stderr,
                                 "[gpu l0] pre-post-norm hidden[0..7]={%.6f "
                                 "%.6f %.6f %.6f %.6f %.6f %.6f %.6f} "
                                 "||h||=%.3f\n",
                                 h0[0], h0[1], h0[2], h0[3], h0[4], h0[5], h0[6],
                                 h0[7], std::sqrt(hsum));
                }
            }
            phaseMark(L, 3);// ev3: end of attention (before the FFN norm)
            kRMSNormRow<<<seqLen, 1024, 1024 * sizeof(float), g_stream>>>(
                    s.hidden, s.norm, w.postAttnNorm, H, seqLen, 1e-6f);

            // ---------- MoE FFN: CPU-expert hybrid OR full-GPU ----------
            if (moeCpuFn_) {
                // When the per-layer expert cache was built (buildExpertCache
                // success), the 8-of-256 routed expert FFNs ALSO run on the GPU
                // from the cached slices (VRAM bandwidth): the CPU callback
                // only fills the router-selection tables, so NO routed-output
                // H2D crosses the PCIe bus and the ~32 MB/ layer of host-RAM
                // expert weights (the decode bottleneck on models bigger than
                // the page cache) is never streamed. The host does ~µs of
                // router work per layer (a 256x2048 fp32 mat-vec per token).
                // Without the cache (device-allocation failure fallback), the
                // CPU runs the full routed expert FFNs into moeFfnOutHost_ (the
                // old --cpu-moe path).
                //
                // SYNCHRONOUS handoff (no event ring).  Events proved racy (see
                // the historical note below); every layer hands the norm to the
                // host with a blocking in-order D2H and takes the routed output
                // back in-order on g_stream — no events, no cross-stream
                // ordering, no reuse hazard.  The CPU router is deterministic
                // on the exact device norm, so batch and single-token prefills
                // that produce bit-identical norms produce bit-identical MoE
                // outputs BY CONSTRUCTION, and the shared-expert kernels (step
                // 2) still run on-device while the CPU callback computes.
                const size_t normBytes =
                        static_cast<size_t>(seqLen) * H * sizeof(float);
                // Ensure the double-buffer mirrors exist (grow on demand).
                if (moeNormHost_.size() < 2) {
                    moeNormHost_.resize(2);
                    moeFfnOutHost_.resize(2);
                }
                if (moeNormHost_[0].size() < static_cast<size_t>(seqLen) * H) {
                    // Unpin the OLD ranges FIRST: the resize below may
                    // reallocate storage, which would leave the registration
                    // pointing at freed/repurposed memory (registering or
                    // freeing it later is UB).  moeNormPinned_[i] tracks each
                    // slot's current pinned range (nullptr = not pinned).
                    for (uint32_t pi = 0; pi < 2; ++pi) {
                        if (moeNormPinned_[pi] != nullptr) {
                            cudaHostUnregister(moeNormPinned_[pi]);
                            moeNormPinned_[pi] = nullptr;
                        }
                    }
                    for (auto &slot: moeNormHost_)
                        slot.resize(static_cast<size_t>(seqLen) * H);
                    for (auto &slot: moeFfnOutHost_)
                        slot.resize(static_cast<size_t>(seqLen) * H);
                    // PIN the D2H norm mirrors ONCE here (2026-09-14 root-cause
                    // fix): a pageable cudaMemcpyAsync D2H forces the driver to
                    // bounce 8 KB transfers through ITS internal pinned staging
                    // with a global lock, so the host-side enqueue BLOCKS until
                    // the copy completes — and the copy waits for the whole
                    // unflushed trunk burst, stranding the GPU at idle clocks.
                    // Per-layer profiling saw wall ~39 ms/layer with only ~4 ms
                    // of sync/router/rank/fill accounted — the unaccounted
                    // ~35 ms is exactly this hidden pageable-D2H serialization
                    // (invisible to the CUDA-event timeline: dev == total
                    // because the stream is EMPTY during the stall).
                    // cudaHostRegister pins the buffer, turning each per-layer
                    // transfer into a true async DMA.
                    // Opt-out for measurement: TINYCODER_NO_PIN_NORM=1.
                    const char *noPin = std::getenv("TINYCODER_NO_PIN_NORM");
                    const bool pinNorm =
                            (noPin == nullptr || noPin[0] == '\0' ||
                             noPin[0] == '0');
                    if (pinNorm) {
                        for (uint32_t pi = 0; pi < 2; ++pi) {
                            cudaError_t eP = cudaHostRegister(
                                    moeNormHost_[pi].data(),
                                    static_cast<size_t>(seqLen) * H *
                                            sizeof(float),
                                    cudaHostRegisterMapped |
                                            cudaHostRegisterPortable);
                            if (eP == cudaSuccess) {
                                moeNormPinned_[pi] =
                                        moeNormHost_[pi].data();
                            } else {
                                // Non-fatal: fall back to the pageable D2H (old
                                // behavior) rather than abort decode.
                                std::fprintf(stderr,
                                             "[gpu] cudaHostRegister(moeNormHost) "
                                             "failed: %s\n",
                                             cudaGetErrorString(eP));
                                moeNormPinned_[pi] = nullptr;
                            }
                        }
                    }
                }
                const uint32_t buf = moeBufFlip_ & 1u;
                if (moeTr) endLayerGpu();
                if (moeTr) startMoeBlock();
                // 1) D2H the post-attn norm on g_stream: the CPU router's exact
                //    input.  In-order AFTER this layer's RMSNorm (s.norm is
                //    still this layer's; L+1's RMSNorm is not enqueued until
                //    the next iteration), race-free by the sync in step 3.
                // Record the norm-ready event RIGHT AFTER the D2H copy, before
                // the shared-expert kernels are enqueued: the host only needs
                // the norm, so it can route while the GPU runs shexp instead
                // of waiting for the whole shared expert too.
                static cudaEvent_t normReadyEv = nullptr;
                if (normReadyEv == nullptr)
                    cudaEventCreateWithFlags(&normReadyEv,
                                             cudaEventDisableTiming);
                cudaMemcpyAsync(moeNormHost_[buf].data(), s.norm, normBytes,
                                cudaMemcpyDeviceToHost, g_stream);
                cudaEventRecord(normReadyEv, g_stream);
                phaseMark(L, 1);// ev1: after trunk+D2H+shexp enqueues
                // 2) Shared-expert compute on g_stream (runs CONCURRENTLY with
                //    the CPU callback below — this keeps the GPU busy): gate
                //    sigmoid + SwiGLU + down into s.moeShexpDown.  It only
                //    reads s.norm (g_stream-ordered after the RMSNorm) and
                //    nothing here depends on the routed experts.
                if (w.ffnGateShexp.q != nullptr && w.ffnUpShexp.q != nullptr &&
                    w.ffnDownShexp.q != nullptr && sharedFF > 0) {
                    kQ35MoeShexpGate<<<seqLen, 256, 0, g_stream>>>(
                            s.norm, static_cast<const float *>(w.ffnGateInpShexp.q),
                            s.moeShexpGate, seqLen, H, H);
                    if (!gemv(w.ffnGateShexp, s.norm, s.moeShexpGateUp, sharedFF, H,
                              "ffnGateShexp") ||
                        !gemv(w.ffnUpShexp, s.norm, s.moeShexpGateUp2, sharedFF, H,
                              "ffnUpShexp")) {
                        return false;
                    }
                    kSiluMul<<<(seqLen * sharedFF + 255) / 256, 256, 0, g_stream>>>(
                            s.moeShexpGateUp, s.moeShexpGateUp2, seqLen * sharedFF);
                    if (!gemv(w.ffnDownShexp, s.moeShexpGateUp, s.moeShexpDown, H,
                              sharedFF, "ffnDownShexp")) {
                        return false;
                    }
                }
                // 3) Wait ONLY for this layer's norm D2H, not for the
                //    shared-expert kernels queued behind it (2026-11-04): the
                //    callback just needs the norm, so an event on the copy
                //    lets the GPU run the shared expert while the CPU routes
                //    -- the two used to serialize, costing ~7 ms/token.
                if (moeTr) {
                    auto tSync0 = std::chrono::steady_clock::now();
                    cudaEventSynchronize(normReadyEv);
                    syncWaitMs += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() -
                                          tSync0)
                                          .count();
                } else {
                    // Wait ONLY for the norm D2H (an event on the copy), never
                    // for the whole stream: a full synchronise also waits for
                    // the shared-expert kernels queued above, which defeats the
                    // intended shexp/router overlap and idles the GPU for the
                    // entire ~7 ms/token CPU router.
                    cudaEventSynchronize(normReadyEv);
                }
                // TINYCODER_DUMP_NORM=1: verify the D2H mirror the CPU router
                // is about to read equals a FRESH device read of s.norm at the
                // SAME moment (post-sync).  A mismatch proves the mirror is
                // stale/raced (D2H ordering) vs an on-device s.norm clobber by
                // the MoE block (mirror matches but the post-block readback
                // differs from the pre-block value).
                {
                    const char *dnP = std::getenv("TINYCODER_DUMP_NORM");
                    if (dnP != nullptr && dnP[0] != '\0' && dnP[0] != '0' &&
                        seqLen >= 1) {
                        float dv[2];
                        cudaMemcpy(dv, s.norm, 2 * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        const float *mv = moeNormHost_[buf].data();
                        std::fprintf(stderr,
                                     "[normprobe] L%u mirror[0..1]={%.6f %.6f} "
                                     "dev[0..1]={%.6f %.6f} %s\n",
                                     L, mv[0], mv[1], dv[0], dv[1],
                                     (mv[0] == dv[0] && mv[1] == dv[1])
                                             ? "MATCH"
                                             : "MISMATCH");
                    }
                }
                // ---- Option D (static resident-expert split) activation for
                // THIS layer.  residentEnabled_ (adapter policy) + residentActive_
                // (arenas built) + a non-empty resident set for L.  When active,
                // the adapter's callback (invoked below) computes BOTH the router
                // tables (all ranks) AND the NON-resident expert FFNs into the
                // rank-major down table moeDownTableHost_[buf]; the driver then
                // H2Ds it, runs the resident ranks on the GPU into the SAME
                // combined table, and accumulates rank-order.
                //
                // DECODE-ONLY (seqLen == 1): scheduleResidentExpertsBatch issues
                // per-token serial kernel launches, which at prefill batch sizes
                // (32+ tokens x up to 38 resident experts) is SLOWER than the
                // CPU grouped-batch path (computeQwen35MoEFromLogits) that
                // Option B uses.  Measured 2026-09-16: resident-on prefill was
                // 8.8 vs 9.3 pp tok/s for Option B.  Restricting the static
                // resident dispatch to decode keeps prefill on the proven
                // grouped path and delivers the decode speedup (7.58 vs
                // 7.23 tg tok/s).  The resident arenas stay uploaded either way.
                // Prefill now dispatches too: scheduleResidentExpertsBatch is
                // one batched launch per kernel for the whole layer (per-job
                // activation + token tables), so the resident slice of the
                // expert bytes leaves the CPU stream instead of being re-done
                // on the host.  TINYCODER_MOE_RESIDENT_PREFILL=0 keeps the old
                // decode-only behaviour.
                // Default OFF: measured 2026-11-27, the resident kernels are
                // warp GEMVs (~5-10 GFLOPS) and moving even 10% of the expert
                // bytes onto them costs more than the CPU stream saves
                // (pp512 126.7 -> 64.4).  Opt in for A/B only; a tiled int8
                // GEMM on the GPU would be needed to make the split pay.
                static const bool residentPrefillEnv = [] {
                    const char *e = std::getenv("TINYCODER_MOE_RESIDENT_PREFILL");
                    return e != nullptr && e[0] != '\0' && e[0] != '0';
                }();
                // Staged mode always dispatches at prefill (that is its point).
                const bool residentPrefill = residentPrefillEnv || stageActive();
                // Staged mode is PREFILL-ONLY: the shared arena holds the
                // experts of the layer most recently staged, so using it at
                // decode would give every layer the last layer's weights.
                const bool stagingHere = stageActive() && seqLen > 1;
                // The static VRAM resident slice stays valid at decode even
                // when the per-layer staged arena is in use for prefill.
                const bool decodeStatic = staticExperts_ > 0 && seqLen == 1;
                const bool residentOn =
                        residentEnabled_ && residentActive_ &&
                        (stageActive() ? (stagingHere || decodeStatic)
                                       : (seqLen == 1 || residentPrefill)) &&
                        (std::getenv("TINYCODER_MOE_FALLBACK") == nullptr) &&
                        L < kResidentLayers &&
                        (moeResidentCount_[L] > 0 || staticExperts_ > 0);
                // Overlapped staged prefill: split the callback into router
                // and non-resident phases, enqueue the GPU resident experts
                // between them so GPU and CPU expert work run concurrently.
                const bool stagedOverlap =
                        stageActive() && seqLen > 1 && moeStageFn_ != nullptr &&
                        residentOn;
                if (residentOn) {
                    // Grow the double-buffered HOST down table + DEVICE mirror
                    // for the combined rank-major layout [eu][seqLen][H].
                    const size_t downHostN =
                            static_cast<size_t>(seqLen) * expertUsed * H;
                    if (moeDownTableHost_.size() < 2) moeDownTableHost_.resize(2);
                    if (moeDownPinned_.size() < 2) {
                        moeDownPinned_.resize(2, nullptr);
                        moeDownPinnedBytes_.resize(2, 0);
                    }
                    for (size_t si = 0; si < moeDownTableHost_.size(); ++si) {
                        auto &slot = moeDownTableHost_[si];
                        if (slot.size() < downHostN &&
                            si < moeDownPinned_.size() &&
                            moeDownPinned_[si] != nullptr) {
                            cudaHostUnregister(moeDownPinned_[si]);
                            moeDownPinned_[si] = nullptr;
                            moeDownPinnedBytes_[si] = 0;
                        }
                        if (slot.size() < downHostN) slot.resize(downHostN);
                        if (si < moeDownPinned_.size() &&
                            moeDownPinned_[si] == nullptr && !slot.empty()) {
                            const size_t bytes =
                                    slot.size() * sizeof(float);
                            if (cudaHostRegister(slot.data(), bytes,
                                                 cudaHostRegisterPortable) ==
                                cudaSuccess) {
                                moeDownPinned_[si] = slot.data();
                                moeDownPinnedBytes_[si] = bytes;
                            }
                        }
                    }
                    const uint64_t downBytes =
                            static_cast<uint64_t>(downHostN) * sizeof(float);
                    if (moeDownTableBytes_ < downBytes) {
                        if (moeDownTable_) cudaFree(moeDownTable_);
                        moeDownTable_ = nullptr;
                        moeDownTableBytes_ = 0;
                        cudaError_t eT = cudaMalloc(&moeDownTable_, downBytes);
                        if (eT != cudaSuccess) {
                            errMsg = std::string("cudaMalloc(moeDownTable): ") +
                                     cudaGetErrorString(eT);
                            return false;
                        }
                        moeDownTableBytes_ = downBytes;
                    }
                    if (moeDownTable2Bytes_ < downBytes) {
                        if (moeDownTable2_) cudaFree(moeDownTable2_);
                        moeDownTable2_ = nullptr;
                        moeDownTable2Bytes_ = 0;
                        cudaError_t eT3 =
                                cudaMalloc(&moeDownTable2_, downBytes);
                        if (eT3 != cudaSuccess) {
                            errMsg = std::string(
                                             "cudaMalloc(moeDownTable2): ") +
                                     cudaGetErrorString(eT3);
                            return false;
                        }
                        moeDownTable2Bytes_ = downBytes;
                    }
                }
                // The adapter callback checks this to know whether to fill the
                // non-resident down table slot (Option D) for this layer.
                residentHostSlot_ = residentOn ? static_cast<int32_t>(buf) : -1;
                // 4) CPU callback: ROUTER-ONLY (expert cache built) or FULL
                //    routed experts (fallback), dispatched inside the callback
                //    on expertCacheBuilt().  While it runs, the GPU is idle (no
                //    L+1 work is enqueued yet), so nothing races device state.
                // GPU router (TINYCODER_GPU_ROUTER=1): the same selection as
                // computeQwen35MoERouterOnly, executed on the device.  Removes
                // the 295 ms/512-token (7.2 ms/layer) CPU routing cost that the
                // shared expert cannot hide.
                // Default ON: measured on the 35B, pp512 180.0 -> 199.3
                // (+10.7%) and tg128 22.74 -> 23.25 (+2.2%).  Prefill and
                // decode run the SAME kernels, so batch and sequential
                // selection stay identical to each other; only the accumulation
                // order differs from the CPU reference (TINYCODER_GPU_ROUTER=0
                // restores the exact CPU router).
                static const bool gpuRouter = [] {
                    const char *e = std::getenv("TINYCODER_GPU_ROUTER");
                    return e == nullptr || e[0] != '0';
                }();
                bool routerDone = false;
                if (gpuRouter && moeCpuFn_ != nullptr && expertCacheBuilt_ &&
                    !residentOn && w.ffnGateInpMoe.q != nullptr &&
                    w.ffnGateInpMoe.type == kTypeF32 && expertCount_ > 0 &&
                    expertCount_ <= 256 && expertUsed_ > 0) {
                    const size_t nEl =
                            static_cast<size_t>(seqLen) * expertUsed_;
                    const uint64_t need =
                            static_cast<uint64_t>(nEl) *
                                    (sizeof(int32_t) + sizeof(float)) +
                            static_cast<uint64_t>(seqLen) * expertCount_ *
                                    sizeof(float);
                    if (moeRouterDev_ == nullptr ||
                        moeRouterDevBytes_ < need) {
                        if (moeRouterDev_) cudaFree(moeRouterDev_);
                        moeRouterDev_ = nullptr;
                        moeRouterDevBytes_ = 0;
                        if (cudaMalloc(&moeRouterDev_,
                                       static_cast<size_t>(need)) ==
                            cudaSuccess) {
                            moeRouterDevBytes_ = need;
                        }
                    }
                    if (moeRouterDev_ != nullptr) {
                        int32_t *idxD = static_cast<int32_t *>(moeRouterDev_);
                        float *wgtD = reinterpret_cast<float *>(idxD + nEl);
                        float *logitD = wgtD + nEl;
                        const uint32_t nLog =
                                seqLen * static_cast<uint32_t>(expertCount_);
                        kQ35MoeRouterLogits<<<(nLog + 7) / 8, 256, 0,
                                              g_stream>>>(
                                s.norm,
                                static_cast<const float *>(w.ffnGateInpMoe.q),
                                logitD, H, expertCount_, nLog);
                        kQ35MoeRouterSelect<<<seqLen, 32,
                                              expertCount_ * sizeof(float),
                                              g_stream>>>(
                                logitD, idxD, wgtD, expertCount_,
                                expertUsed_);
                        moeRouterIdxHost_.resize(nEl);
                        moeRouterWgtHost_.resize(nEl);
                        cudaMemcpyAsync(moeRouterIdxHost_.data(), idxD,
                                        nEl * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, g_stream);
                        cudaMemcpyAsync(moeRouterWgtHost_.data(), wgtD,
                                        nEl * sizeof(float),
                                        cudaMemcpyDeviceToHost, g_stream);
                        // Wait for the two table copies only -- a full stream
                        // synchronise also drains the shared-expert kernels and
                        // costs ~4 ms/token at decode.
                        static cudaEvent_t routerEv = nullptr;
                        if (routerEv == nullptr)
                            cudaEventCreateWithFlags(&routerEv,
                                                     cudaEventDisableTiming);
                        cudaEventRecord(routerEv, g_stream);
                        cudaEventSynchronize(routerEv);
                        routerDone = true;
                    }
                }
                // Staged split: enqueue this layer's expert staging BEFORE the
                // CPU callback so the PCIe copy overlaps the CPU's DRAM stream.
                if (stageActive() && seqLen > 1) {
                    if (stagedOverlap) {
                        // Copies for L (and the next buffer) were primed before
                        // the loop / prefetched two layers ahead.
                        stageWait(L);
                    } else {
                        // Prefetch the NEXT layer while this one computes; the
                        // next iteration waits for its own copy (stageWait).
                        const uint32_t nGpuL = geom_.numGpuLayers
                                                       ? geom_.numGpuLayers
                                                       : geom_.numLayers;
                        // Two-deep: layer 0 primes the pipeline, then each
                        // layer stages exactly the ONE layer one step ahead (a
                        // deeper pipeline that re-staged L+1 and L+2 on every
                        // layer collided on buffer indices and was 7x slower).
                        if (L == 0) stageResidentExperts(0);
                        if (L + 1 < nGpuL) stageResidentExperts(L + 1);
                        stageWait(L);
                    }
                }
                // TINYCODER_MOE_FALLBACK=1: force the old CPU-expert fallback
                // (adapter computes the FULL routed experts with
                // computeQwen35MoEFromLogits into moeFfnOutHost_, GPU only adds
                // the shared expert + residual) even when the device cache
                // exists.  Used to bisect the GPU-vs-CPU logits divergence:
                // if the fallback path AGREES with pure CPU but the
                // cache-driven GPU-expert path does NOT, the bug is in the
                // cache slices / expert GEMVs (not the trunk + router).
                const bool forceMoeFallback =
                        (std::getenv("TINYCODER_MOE_FALLBACK") != nullptr);
                if (stagedOverlap) {
                    const size_t downHostN =
                            static_cast<size_t>(seqLen) * expertUsed * H;
                    const uint64_t downBytes =
                            static_cast<uint64_t>(downHostN) * sizeof(float);
                    // 4a) Router tables (host fp32 reference math).
                    auto tSt0 = std::chrono::steady_clock::now();
                    if (!moeStageFn_(L, moeNormHost_[buf].data(), seqLen, 0)) {
                        errMsg = "CPU MoE router callback failed";
                        return false;
                    }
                    stRouterMs += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() -
                                          tSt0)
                                          .count();
                    // 4b) Zero the device table and enqueue the GPU resident
                    // experts BEFORE the CPU non-resident phase so the two run
                    // concurrently.  The resident experts scatter into their
                    // own rank-major slots and leave the non-resident slots 0.
                    auto tSt1 = std::chrono::steady_clock::now();
                    cudaMemsetAsync(moeDownTable_, 0, downBytes, g_stream);
                    scheduleResidentExpertsBatch(L, moeDownTable_, seqLen);
                    // The arena kernels are enqueued: free this buffer for the
                    // copy of layer L+2 and prefetch it now (it waits on the
                    // compute event, then overlaps the CPU callback below).
                    if (stageActive()) {
                        stageRelease(L);
                        const uint32_t nGpuL = geom_.numGpuLayers
                                                       ? geom_.numGpuLayers
                                                       : geom_.numLayers;
                        if (L + 2 < nGpuL) stageResidentExperts(L + 2);
                    }
                    stSchedMs += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() -
                                         tSt1)
                                         .count();
                    // 4c) CPU non-resident experts (grouped Q8_0 kernel into
                    // the rank-major host table with resident slots zero).
                    auto tCpu0 = std::chrono::steady_clock::now();
                    const bool cpuOk =
                            moeStageFn_(L, moeNormHost_[buf].data(), seqLen, 1);
                    cpuRouterMs += std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() -
                                           tCpu0)
                                           .count();
                    if (!cpuOk) {
                        errMsg = "CPU MoE non-resident callback failed";
                        return false;
                    }
                    // 4d) H2D the CPU table into the second device buffer and
                    // fold it into the resident table (slots are disjoint).
                    auto tSt2 = std::chrono::steady_clock::now();
                    cudaMemcpyAsync(moeDownTable2_,
                                    moeDownTableHost_[buf].data(), downBytes,
                                    cudaMemcpyHostToDevice, g_stream);
                    const uint32_t nDownEl =
                            static_cast<uint32_t>(downHostN);
                    kAddResidual<<<(nDownEl + 255) / 256, 256, 0, g_stream>>>(
                            moeDownTable_, moeDownTable2_, nDownEl);
                    // 4e) Zero the accumulator, H2D the weights, accumulate in
                    // exact rank order (same strict mul-then-add as before).
                    cudaMemsetAsync(s.moeExpertOut, 0,
                                    static_cast<uint64_t>(seqLen) * H *
                                            sizeof(float),
                                    g_stream);
                    cudaMemcpyAsync(s.moeWgt, moeRouterWgtHost_.data(),
                                    static_cast<size_t>(seqLen) * expertUsed *
                                            sizeof(float),
                                    cudaMemcpyHostToDevice, g_stream);
                    for (uint32_t r = 0; r < expertUsed; ++r) {
                        kQ35MoeAccumScaled<<<seqLen, 256, 0, g_stream>>>(
                                s.moeWgt + r, expertUsed,
                                moeDownTable_ +
                                        static_cast<uint64_t>(r) * seqLen * H,
                                s.moeExpertOut, seqLen, H);
                    }
                    stH2dMs += std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tSt2)
                                       .count();
                    goto moeAddShared;
                }
                if (routerDone) {
                    // routing tables already in the host mirrors
                } else if (moeTr) {
                    auto tRouter0 = std::chrono::steady_clock::now();
                    const bool rOk = moeCpuFn_(L, moeNormHost_[buf].data(),
                                               moeFfnOutHost_[buf].data(),
                                               seqLen);
                    cpuRouterMs += std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() -
                                           tRouter0)
                                           .count();
                    if (!rOk) {
                        errMsg = "CPU MoE expert callback failed";
                        return false;
                    }
                } else if (!moeCpuFn_(L, moeNormHost_[buf].data(),
                                      moeFfnOutHost_[buf].data(), seqLen)) {
                    errMsg = "CPU MoE expert callback failed";
                    return false;
                }
                // ---- Option D: static resident-expert split dispatch.  The
                // adapter callback (below) computed the router tables (all
                // ranks) AND the NON-resident expert FFNs into the combined
                // rank-major down table moeDownTableHost_[buf] (resident
                // slots zeroed).  H2D that table, then run the RESIDENT ranks
                // on the GPU (scheduleResidentExperts[/Batch]) into the SAME
                // combined table, then accumulate rank-order into
                // s.moeExpertOut (kQ35MoeAccumScaled over the combined table).
                if (residentOn) {
                    const size_t downBytes =
                            static_cast<size_t>(seqLen) * expertUsed * H *
                            sizeof(float);
                    if (moeDownTableBytes_ < downBytes) {
                        if (moeDownTable_) cudaFree(moeDownTable_);
                        moeDownTable_ = nullptr;
                        moeDownTableBytes_ = 0;
                        cudaError_t eT2 = cudaMalloc(&moeDownTable_, downBytes);
                        if (eT2 != cudaSuccess) {
                            errMsg = std::string("cudaMalloc(moeDownTable): ") +
                                     cudaGetErrorString(eT2);
                            return false;
                        }
                        moeDownTableBytes_ = downBytes;
                    }
                    // 5a) H2D the CPU-filled combined down table (rank-major).
                    cudaMemcpyAsync(moeDownTable_, moeDownTableHost_[buf].data(),
                                    downBytes, cudaMemcpyHostToDevice, g_stream);
                    // 5b) Zero the accumulator + H2D the weights (all ranks).
                    cudaMemsetAsync(s.moeExpertOut, 0,
                                    static_cast<uint64_t>(seqLen) * H *
                                            sizeof(float),
                                    g_stream);
                    cudaMemcpyAsync(s.moeWgt, moeRouterWgtHost_.data(),
                                    static_cast<size_t>(seqLen) * expertUsed *
                                            sizeof(float),
                                    cudaMemcpyHostToDevice, g_stream);
                    // 5c) GPU resident ranks write their down rows into the
                    // combined table's resident slots (rank-major offsets).
                    if (seqLen == 1) {
                        scheduleResidentExperts(L, moeDownTable_);
                    } else {
                        scheduleResidentExpertsBatch(L, moeDownTable_, seqLen);
                    }
                    // The arena's kernels are enqueued: mark the buffer free
                    // for the copy that will refill it two layers from now.
                    if (stageActive()) stageRelease(L);
                    // 5d) Accumulate in exact rank order over the COMBINED
                    // table: out[s] += wgt[s][r] * down[r][s] via the strict
                    // mul-then-add kernel (per-rank, rank-ascending — the CPU
                    // reference order).  The combined table is RANK-MAJOR
                    // [eu][seqLen][H], so rank r's token-slab base is
                    // moeDownTable_ + r*seqLen*H (kQ35MoeAccumScaled reads
                    // src[s*H]); grid = seqLen blocks, each rank adds its
                    // slice in ascending rank order.
                    for (uint32_t r = 0; r < expertUsed; ++r) {
                        kQ35MoeAccumScaled<<<seqLen, 256, 0, g_stream>>>(
                                s.moeWgt + r, expertUsed,
                                moeDownTable_ +
                                        static_cast<uint64_t>(r) * seqLen * H,
                                s.moeExpertOut, seqLen, H);
                    }
                    // The GPU path now produced the full routed-expert output
                    // (resident GPu + non-resident CPU ranks); the shared
                    // expert + residual are added below (shared steps 2/6).
                    goto moeAddShared;
                } else if (expertCacheBuilt_ && !forceMoeFallback) {
                    // PREFILL (2026-11-09): use the full-layer direct-mapped
                    // arena instead of the 2-way cache.  A 512-token prefill
                    // touches ~all experts of the layer, which the 64-slot
                    // 2-way cache cannot hold -> ~2.7x re-reads (51.2 GB for a
                    // 20.2 GB model).  The arena holds every expert of ONE
                    // layer and is invalidated per layer, so each expert is
                    // filled exactly once and the traffic equals the distinct
                    // expert bytes.
                    // TINYCODER_ARENA_OFF=1 forces the 2-way cache path even
                    // for prefill (A/B and parity bisection tool).
                    static const bool arenaEnabled =
                            std::getenv("TINYCODER_ARENA_OFF") == nullptr;
                    const bool useArena = seqLen > 1 && arenaEnabled;
                    if (useArena) beginExpertArenaEpoch();
                    auto cacheStat = [&](uint32_t ee) {
                        if (useArena) {
                            const bool aHit =
                                    useArena &&
                                    ee < expertArenaStamp_.size() &&
                                    expertArenaStamp_[ee] == expertArenaEpoch_;
                            if (aHit) {
                                ++cacheHits;
                            } else {
                                ++cacheMisses;
                                cacheMissBytes +=
                                        2 * layGateSliceB(L) + layDownSliceB(L);
                            }
                            return;
                        }
                        const uint32_t cset = expertCacheSet(ee);
                        const bool hit =
                                (expertCacheTag_[L][cset][0] == static_cast<int32_t>(ee)) ||
                                (expertCacheTag_[L][cset][1] == static_cast<int32_t>(ee));
                        if (hit) {
                            ++cacheHits;
                        } else {
                            ++cacheMisses;
                            cacheMissBytes +=
                                    2 * layGateSliceB(L) + layDownSliceB(L);
                        }
                    };
                    // ---- Router-only: run the 8 routed experts on the GPU
                    // from the per-layer cache.  The callback wrote the
                    // per-(token, rank) (expertId, weight) tables into
                    // moeRouterIdxHost_/moeRouterWgtHost_.  Zero the
                    // accumulator and H2D the weights (the accumulation kernel
                    // reads them on-device) — both in-order on g_stream.
                    auto tRank0 = std::chrono::steady_clock::now();
                    cudaMemsetAsync(s.moeExpertOut, 0,
                                    static_cast<uint64_t>(seqLen) * H *
                                            sizeof(float),
                                    g_stream);
                    cudaMemcpyAsync(s.moeWgt, moeRouterWgtHost_.data(),
                                    static_cast<size_t>(seqLen) * expertUsed *
                                            sizeof(float),
                                    cudaMemcpyHostToDevice, g_stream);
                    // Cache slice geometry (PER-LAYER, 2026-09-17): Ornith's
                    // Q4_K_M mix changes the DOWN expert quant type between
                    // layers, so the block count is rebuilt from THIS layer's
                    // recorded gate/down types (cols == H for gate/up,
                    // cols == expertFF for down).
                    const uint32_t gTypeL = layGateType(L);
                    const uint32_t dTypeL = layDownType(L);
                    const uint32_t gBlocks =
                            (gTypeL == kTypeQ5_0 || gTypeL == kTypeQ8_0)
                                    ? (H + 31) / 32
                                    : (H + 255) / 256;
                    const uint32_t dBlocks =
                            (dTypeL == kTypeQ5_0 || dTypeL == kTypeQ8_0)
                                    ? (expertFF + 31) / 32
                                    : (expertFF + 255) / 256;
                    // Decode fast path: all 8 ranks' gate/up GEMVs share the
                    // SAME activation (s.norm) and the down GEMVs share the
                    // silu output.  Quantize the norm ONCE per layer into the
                    // DEDICATED q8kN_ scratch (Q8_32 layout) instead of
                    // per-(rank, matrix) re-quantize kernels (added
                    // 2026-09-13; measured ~1920 wasteful quantize
                    // launches/token before this split).  q8kN_ must NOT be
                    // q8k_: the per-rank down path re-quantizes s.moeGateUp
                    // into q8k_, and sharing one buffer made ranks 1..7 read
                    // rank 0's silu as the norm (correctness regression,
                    // measured 2026-09-13: garbage MoE output + cache misses
                    // 180->236, missMB 529->752, moeBlockMs 236.7->264.1).
                    // TINYCODER_MOE_SLOW=1 forces the generic per-(rank, matrix)
                    // launchQGemv path (identical to prefill) so a parity
                    // failure can be bisected: fast path vs the shared Q8_0
                    // GEMV branch.  Defaults OFF (fast path on).
                    const bool moeFastPath =
                            (std::getenv("TINYCODER_MOE_SLOW") == nullptr);
                    // Q8_0-expert decode fast path (batched Q8_0xQ8K kernels):
                    // entered only when THIS layer's gate/up experts are Q8_0.
                    // ---- GROUPED PREFILL (2026-11-10) --------------------
                    // The generic prefill ran THREE GEMV launches per
                    // (token, rank): 512 tokens x 8 ranks x 41 layers ~= 500k
                    // launches per prompt, and with the layer arena now hiding
                    // PCIe that launch cost was the whole prefill (measured:
                    // DMA-free run 92.2 pp512 vs 91.2 with DMA).  Here the
                    // (token, rank) pairs of the entire layer are flattened into
                    // ONE batch axis: gate+up in a single launch, then SwiGLU,
                    // down-input quantize, down in a second launch, and one
                    // accumulation kernel over tokens.
                    // The grouped int8-MMA pipeline rounds the expert
                    // projections through the Q8_1 tensor-core path instead of
                    // the bit-exact fp32 GEMV, so TINYCODER_MOE_EXACT=1 keeps
                    // the exact per-pair path (CPU/batch parity) at ~2/3 the
                    // prefill speed.
                    static const bool moeExact =
                            std::getenv("TINYCODER_MOE_EXACT") != nullptr;
                    const bool groupedPrefill =
                            useArena && !moeExact &&
                            ((gTypeL == kTypeQ4K || gTypeL == kTypeQ6K) &&
                             (dTypeL == kTypeQ4K || dTypeL == kTypeQ6K));
                    if (groupedPrefill) {
                        const uint32_t pairs = seqLen * expertUsed;
                        const uint64_t needGU =
                                static_cast<uint64_t>(pairs) * expertFF_ *
                                sizeof(float);
                        const uint64_t needDownP =
                                static_cast<uint64_t>(pairs) * H * sizeof(float);
                        const uint64_t needDownQ =
                                static_cast<uint64_t>(pairs) * dBlocks *
                                kQ8K_STRIDE;
                        const uint64_t needX8 =
                                static_cast<uint64_t>(seqLen) * gBlocks *
                                kQ8K_STRIDE;
                        const uint64_t needWq = static_cast<uint64_t>(pairs) * 3 *
                                                sizeof(const uint8_t *);
                        auto grow = [&](void **buf, uint64_t &cap,
                                        uint64_t need, std::string &err) -> bool {
                            if (*buf != nullptr && cap >= need) return true;
                            if (*buf) cudaFree(*buf);
                            *buf = nullptr;
                            cap = 0;
                            cudaError_t eR = cudaMalloc(buf,
                                                        static_cast<size_t>(need));
                            if (eR != cudaSuccess) {
                                err = std::string("cudaMalloc(prefill moe): ") +
                                      cudaGetErrorString(eR);
                                return false;
                            }
                            cap = need;
                            return true;
                        };
                        std::string ge;
                        if (!grow(reinterpret_cast<void **>(&moePreGateUp_),
                                  moePreGateUpBytes_, needGU, ge) ||
                            !grow(reinterpret_cast<void **>(&moePreGateUp2_),
                                  moePreGateUp2Bytes_, needGU, ge) ||
                            !grow(reinterpret_cast<void **>(&moePreDown_),
                                  moePreDownBytes_, needDownP, ge) ||
                            !grow(reinterpret_cast<void **>(&moePreDownQ8_),
                                  moePreDownQ8Bytes_, needDownQ, ge) ||
                            !grow(reinterpret_cast<void **>(&moePreX8_),
                                  moePreX8Bytes_, needX8, ge) ||
                            !grow(reinterpret_cast<void **>(&moePreWq_),
                                  moePreWqBytes_, needWq, ge) ||
                            !grow(reinterpret_cast<void **>(&moePreGu_),
                                  moePreGuBytes_, needGU, ge) ||
                            !grow(reinterpret_cast<void **>(&moePreXg_),
                                  moePreXgBytes_,
                                  needDownP + static_cast<uint64_t>(16) * H *
                                                      sizeof(float),
                                  ge) ||
                            !grow(reinterpret_cast<void **>(&moePreTok_),
                                  moePreTokBytes_,
                                  static_cast<uint64_t>(pairs) * sizeof(int32_t),
                                  ge) ||
                            !grow(reinterpret_cast<void **>(&moePreRanked_),
                                  moePreRankedBytes_,
                                  static_cast<uint64_t>(pairs) * sizeof(int32_t),
                                  ge) ||
                            !grow(reinterpret_cast<void **>(&moePreStart_),
                                  moePreStartBytes_,
                                  static_cast<uint64_t>(expertCount_ + 1) *
                                          sizeof(int32_t),
                                  ge)) {
                            errMsg = "qwen35moe grouped prefill: " + ge;
                            return false;
                        }
                        if (moePreEv_ == nullptr)
                            cudaEventCreateWithFlags(&moePreEv_,
                                                     cudaEventDisableTiming);
                        // ---- Order the (token, rank) pairs by expert ------
                        // int8Gemm takes an M-slab, so an expert's pairs must
                        // be CONTIGUOUS.  Sorted order also makes the weight
                        // table per-expert monotone (the arena slot of expert e
                        // is reused for all of its tokens instead of being
                        // re-read per pair).
                        static thread_local std::vector<uint32_t> cnt;
                        static thread_local std::vector<uint32_t> start;
                        static thread_local std::vector<int32_t> order;
                        static thread_local std::vector<const uint8_t *> wqS;
                        cnt.assign(expertCount_, 0);
                        for (uint32_t q = 0; q < pairs; ++q) {
                            const int32_t eq = moeRouterIdxHost_.data()[q];
                            if (eq < 0 || eq >= static_cast<int32_t>(expertCount_)) {
                                errMsg = "qwen35moe grouped prefill: bad expert id";
                                return false;
                            }
                            ++cnt[static_cast<uint32_t>(eq)];
                        }
                        start.assign(expertCount_ + 1, 0);
                        for (uint32_t e = 0; e < expertCount_; ++e)
                            start[e + 1] = start[e] + cnt[e];
                        order.assign(pairs, 0);
                        {
                            std::vector<uint32_t> fill(expertCount_, 0);
                            for (uint32_t q = 0; q < pairs; ++q) {
                                const uint32_t eq = static_cast<uint32_t>(
                                        moeRouterIdxHost_.data()[q]);
                                order[start[eq] + fill[eq]++] =
                                        static_cast<int32_t>(q);
                            }
                        }
                        static thread_local std::vector<int32_t> tokIdx;
                        static thread_local std::vector<int32_t> rankedIdx;
                        tokIdx.assign(pairs, 0);
                        rankedIdx.assign(pairs, 0);
                        wqS.clear();
                        wqS.reserve(pairs * 3);
                        std::string cErrG;
                        for (uint32_t pp = 0; pp < pairs; ++pp) {
                            const int32_t q = order[pp];
                            const uint32_t sTok =
                                    static_cast<uint32_t>(q) / expertUsed;
                            const uint32_t rnk =
                                    static_cast<uint32_t>(q) % expertUsed;
                            tokIdx[pp] = static_cast<int32_t>(sTok);
                            rankedIdx[pp] = static_cast<int32_t>(sTok * expertUsed +
                                                                 rnk);
                            const uint32_t eq = static_cast<uint32_t>(
                                    moeRouterIdxHost_.data()[q]);
                            const uint8_t *downQ = nullptr;
                            const uint8_t *base = ensureExpertArenaCached(
                                    L, eq, cErrG, &downQ);
                            if (base == nullptr) {
                                errMsg = "qwen35moe grouped prefill: " + cErrG;
                                return false;
                            }
                            wqS.push_back(base);
                            wqS.push_back(
                                    base + static_cast<uint64_t>(expertFF_) *
                                                   layGateRowBytes(L));
                            wqS.push_back(downQ);
                        }
                        cudaMemcpyAsync(moePreWq_, wqS.data(), needWq,
                                        cudaMemcpyHostToDevice, g_stream);
                        cudaMemcpyAsync(moePreTok_, tokIdx.data(),
                                        static_cast<size_t>(pairs) *
                                                sizeof(int32_t),
                                        cudaMemcpyHostToDevice, g_stream);
                        cudaMemcpyAsync(moePreRanked_, rankedIdx.data(),
                                        static_cast<size_t>(pairs) *
                                                sizeof(int32_t),
                                        cudaMemcpyHostToDevice, g_stream);
                        // No global fill fence: each expert's gate/up GEMM
                        // waits only on ITS OWN fill event below, so the DMA
                        // of later experts overlaps the computation of
                        // earlier ones (the fills were enqueued in sorted
                        // order, i.e. the consumption order).
                        const uint8_t *const *wqTable =
                                reinterpret_cast<const uint8_t *const *>(
                                        moePreWq_);
                        // One gather launch covers the whole layer.
                        kMoeGatherRows<<<dim3((H + 255) / 256, pairs), 256, 0,
                                         g_stream>>>(s.norm, moePreTok_,
                                                     moePreXg_, H);
                        // ---- Per-expert int8 tensor-core GEMM -------------
                        // The expert's `cnt` activation rows are contiguous in
                        // moePreXg_, so gate+up is ONE int8Gemm over a
                        // 2*expertFF-row matrix (the arena slot stores gate and
                        // up back to back) instead of 2 GEMV launches per pair.
                        const uint32_t nPad = 16;
                        const uint32_t combinedRows = 2u * expertFF_;
                        for (uint32_t e = 0; e < expertCount_; ++e) {
                            const uint32_t n = cnt[e];
                            if (n == 0) continue;
                            const uint32_t n8 = n < nPad ? nPad : n;
                            const uint64_t eBase = start[e];
                            const uint8_t *gSlice =
                                    wqS[static_cast<size_t>(eBase) * 3];
                            waitExpertArenaFill(e);
                            if (!int8Gemm(
                                        static_cast<int>(gTypeL), gSlice,
                                        moePreXg_ + eBase * H, moePreGu_, n8,
                                        combinedRows, H, H / 256,
                                        reinterpret_cast<void *>(g_stream))) {
                                errMsg = "qwen35moe grouped prefill: gate/up "
                                         "int8Gemm unsupported";
                                return false;
                            }
                            kMoeSwiGLUToPacked<<<
                                    dim3((expertFF_ + 255) / 256, n8), 256, 0,
                                    g_stream>>>(moePreGu_,
                                                moePreGateUp_ + eBase * expertFF_,
                                                expertFF_);
                        }
                        const uint64_t downStrideB =
                                static_cast<uint64_t>(dBlocks) * kQ8K_STRIDE;
                        kQuantizeQ8K_Batch<<<dim3(dBlocks, pairs), 256, 0,
                                             g_stream>>>(moePreGateUp_,
                                                         moePreDownQ8_, expertFF_,
                                                         pairs, downStrideB);
                        // Token-reuse down GEMV: one block per (expert,
                        // row tile), looping the expert's whole token group so
                        // its down weights are decoded ONCE per layer instead
                        // of once per routed token.
                        cudaMemcpyAsync(moePreStart_, start.data(),
                                        static_cast<size_t>(expertCount_ + 1) *
                                                sizeof(int32_t),
                                        cudaMemcpyHostToDevice, g_stream);
                        const dim3 dnGrid((H + 7) / 8, expertCount_);
                        if (dTypeL == kTypeQ4K)
                            kQGemvKxQ8K_DownExpert<kTypeQ4K, 4><<<
                                    dnGrid, dim3(32, 8), 0, g_stream>>>(
                                    wqTable, moePreDownQ8_, moePreRanked_,
                                    moePreStart_, moePreDown_, H, dBlocks,
                                    layDownRowBytes(L),
                                    static_cast<uint32_t>(downStrideB), H);
                        else
                            kQGemvKxQ8K_DownExpert<kTypeQ6K, 4><<<
                                    dnGrid, dim3(32, 8), 0, g_stream>>>(
                                    wqTable, moePreDownQ8_, moePreRanked_,
                                    moePreStart_, moePreDown_, H, dBlocks,
                                    layDownRowBytes(L),
                                    static_cast<uint32_t>(downStrideB), H);
                        kQ35MoeAccumScaledBatchT<<<seqLen, 256, 0, g_stream>>>(
                                s.moeWgt, expertUsed, moePreDown_,
                                s.moeExpertOut, H);
                        for (uint32_t q = 0; q < pairs; ++q) {
                            const uint32_t cset =
                                    expertCacheSet(static_cast<uint32_t>(
                                            moeRouterIdxHost_.data()[q]));
                            (void) cset;
                            ++cacheHits;
                        }
                    } else if (seqLen == 1 && gTypeL == kTypeQ8_0 && moeFastPath) {
                        const uint64_t needN =
                                static_cast<uint64_t>(gBlocks) *
                                kQ8_0x32_STRIDE;
                        if (q8kN_ == nullptr || q8kNBytes_ < needN) {
                            if (q8kN_) cudaFree(q8kN_);
                            q8kN_ = nullptr;
                            q8kNBytes_ = 0;
                            cudaError_t eN = cudaMalloc(&q8kN_, needN);
                            if (eN != cudaSuccess) {
                                errMsg = std::string("cudaMalloc(q8kN): ") +
                                         cudaGetErrorString(eN);
                                return false;
                            }
                            q8kNBytes_ = needN;
                        }
                        launchQuantQ8_0x32(s.norm, q8kN_, H);
                        // ============ BATCHED decode fast path (2026-09-14) ====
                        // Replaces the per-rank serial 40-kernel chain with 4
                        // rank-indexed launches (grid.y = rank) so all expertUsed
                        // ranks' GEMVs co-schedule on the SMs.  The host gathers
                        // the per-rank cache bases (PHASE 1 — the miss fills
                        // already pipeline on g_stream2 via expertStageEv_) and
                        // publishes ONE tiny pointer-table H2D, then PHASE 2
                        // enqueues: GU GEMV (fused gate+up) -> silu -> per-rank
                        // down-input quantize -> down GEMV -> serialized weight
                        // accumulate (bit-exact CPU order, one thread per element
                        // looping ranks so there is no cross-rank race).
                        //
                        // SLOT-CONFLICT GUARD (2026-09-14): the batched path
                        // enqueues ALL 8 fills on g_stream2 BEFORE any GEMV, so
                        // a later rank's fill can EVICT an earlier rank's slot
                        // (same 2-way set, LRU way) and overwrite its bytes.  All
                        // batched GEMVs wait for all fills, so the earlier rank
                        // would read the WRONG expert (measured: norms diverge
                        // from L3 onward while L0-L2 matched — the ~23% of
                        // layers whose 8 routed experts collide in a set).  The
                        // interleaved per-rank loop below enqueues each GEMV
                        // right after its own fill (stream-ordered BEFORE any
                        // later eviction), so it is race-free: on a detected
                        // collision (two different experts mapping to the SAME
                        // slot base) we fall back to it — the old function
                        // refills each evicted slot right before its GEMV.
                        const uint32_t eu = expertUsed;
                        bool moeSlotConflict = false;
                        std::vector<const uint8_t *> moeSlotSeen;
                        moeSlotSeen.reserve(eu);
                        const uint64_t downStrideB =
                                static_cast<uint64_t>(dBlocks) * kQ8_0x32_STRIDE;
                        const uint64_t needDownP =
                                static_cast<uint64_t>(eu) * downStrideB;
                        if (moeQ8kDownP_ == nullptr ||
                            moeQ8kDownPBytes_ < needDownP) {
                            if (moeQ8kDownP_) cudaFree(moeQ8kDownP_);
                            moeQ8kDownP_ = nullptr;
                            moeQ8kDownPBytes_ = 0;
                            cudaError_t eD = cudaMalloc(&moeQ8kDownP_, needDownP);
                            if (eD != cudaSuccess) {
                                errMsg = std::string("cudaMalloc(moeQ8kDownP): ") +
                                         cudaGetErrorString(eD);
                                return false;
                            }
                            moeQ8kDownPBytes_ = needDownP;
                        }
                        const uint64_t needWq = static_cast<uint64_t>(eu) * 3 *
                                                sizeof(uint8_t *);
                        if (moeRankWq_ == nullptr || moeRankWqBytes_ < needWq) {
                            if (moeRankWq_) cudaFree(moeRankWq_);
                            moeRankWq_ = nullptr;
                            moeRankWqBytes_ = 0;
                            cudaError_t eW = cudaMalloc(&moeRankWq_, needWq);
                            if (eW != cudaSuccess) {
                                errMsg = std::string("cudaMalloc(moeRankWq): ") +
                                         cudaGetErrorString(eW);
                                return false;
                            }
                            moeRankWqBytes_ = needWq;
                        }
                        // PHASE 1 (LOCATE-ONLY): per-rank cache slot bases via
                        // the tag/LRU tables WITHOUT copying any bytes.  The
                        // (hit) bases + (miss) victim reservations are gathered
                        // here; the memcpy fills are dispatched to the
                        // ThreadPool in PARALLEL (PHASE 1b) so the g_stream2
                        // copy engine never idles behind the host's serial
                        // memcpy (measured 2026-09-15: 0.47 ms/miss single-
                        // threaded = ~61 ms/token of host fill on the critical
                        // path — the largest single item in moeBlockMs).
                        // SLOT-CONFLICT guard (unchanged): two DIFFERENT
                        // experts mapping to the SAME slot base means a later
                        // fill would evict an earlier rank's bytes before the
                        // batched GEMVs ran -> fall back to the interleaved
                        // per-rank loop, which refills each slot right before
                        // its own GEMVs and is therefore race-free.
                        struct MoeMissFill {
                            uint32_t expert;
                            const uint8_t *dest;// victim slot base (device)
                            uint32_t victim;    // way reserved in the set
                        };
                        // Slot geometry is derived from THIS layer's recorded
                        // gate/down row strides (per-layer down-expert types;
                        // see the accessors above the layer loop).
                        const uint64_t slotBytesB =
                                2 * layGateSliceB(L) + layDownSliceB(L);
                        // Grow the pinned stage ring to one slot if needed
                        // (mirrors ensureExpertCached's grow-on-demand).
                        if (expertStageBytes_ < slotBytesB) {
                            for (uint32_t b = 0; b < kExpertStageBufs; ++b) {
                                if (expertStage_[b]) {
                                    cudaHostUnregister(expertStage_[b]);
                                    std::free(expertStage_[b]);
                                }
                                expertStage_[b] = nullptr;
                                if (expertStageEv_[b]) {
                                    cudaEventDestroy(expertStageEv_[b]);
                                    expertStageEv_[b] = nullptr;
                                }
                            }
                            for (uint32_t b = 0; b < kExpertStageBufs; ++b) {
                                void *pp = nullptr;
                                if (posix_memalign(
                                            &pp, 4096,
                                            static_cast<size_t>(slotBytesB)) !=
                                    0) {
                                    errMsg = "posix_memalign(expertStage) failed";
                                    return false;
                                }
                                cudaError_t eP = cudaHostRegister(
                                        pp, static_cast<size_t>(slotBytesB),
                                        cudaHostRegisterPortable);
                                if (eP != cudaSuccess) {
                                    std::free(pp);
                                    errMsg = std::string(
                                                     "cudaHostRegister(expertStage): ") +
                                             cudaGetErrorString(eP);
                                    return false;
                                }
                                expertStage_[b] = static_cast<uint8_t *>(pp);
                                cudaEventCreateWithFlags(
                                        &expertStageEv_[b],
                                        cudaEventDisableTiming);
                            }
                            expertStageBytes_ = slotBytesB;
                        }
                        std::vector<const uint8_t *> moeRankWqHost;
                        moeRankWqHost.reserve(3u * eu);
                        std::vector<MoeMissFill> moeMisses;
                        moeMisses.reserve(eu);
                        std::vector<uint32_t> moeMissStage;// stage idx per miss
                        moeMissStage.reserve(eu);
                        for (uint32_t r = 0; r < eu; ++r) {
                            const int32_t e0 = moeRouterIdxHost_.data()[r];
                            cacheStat(static_cast<uint32_t>(e0));
                            if (e0 < 0) {
                                errMsg = "qwen35moe expert cache miss: negative "
                                         "expert id in decode fast path";
                                return false;
                            }
                            const uint32_t ue = static_cast<uint32_t>(e0);
                            const uint32_t cset = expertCacheSet(ue);
                            const uint8_t *g0 =
                                    static_cast<const uint8_t *>(
                                            expertCache_[L].gateQ) +
                                    static_cast<size_t>(cset *
                                                        kExpertCacheWays) *
                                            static_cast<size_t>(slotBytesB);
                            const uint8_t *g1 =
                                    g0 + static_cast<size_t>(slotBytesB);
                            const uint8_t *cacheBase = nullptr;
                            const uint8_t *downQ = nullptr;
                            if (expertCacheTag_[L][cset][0] ==
                                static_cast<int32_t>(ue)) {
                                expertCacheLru_[L][cset] = 1;
                                cacheBase = g0;
                                downQ = g0 + 2 * layGateSliceB(L);
                            } else if (expertCacheTag_[L][cset][1] ==
                                       static_cast<int32_t>(ue)) {
                                expertCacheLru_[L][cset] = 0;
                                cacheBase = g1;
                                downQ = g1 + 2 * layGateSliceB(L);
                            } else {
                                // Miss: reserve the LRU way (bytes filled in
                                // PHASE 1b; tag committed after the H2D).
                                uint32_t victim = expertCacheLru_[L][cset];
                                const uint8_t *gBase =
                                        (victim == 0) ? g0 : g1;
                                if (expertCacheTag_[L][cset][0] < 0 &&
                                    expertCacheTag_[L][cset][1] < 0) {
                                    victim = 0;
                                    gBase = g0;
                                }
                                expertCacheLru_[L][cset] =
                                        (victim == 0) ? 1u : 0u;
                                cacheBase = gBase;
                                downQ = gBase + 2 * layGateSliceB(L);
                                moeMisses.push_back(
                                        {ue, cacheBase, victim});
                                moeMissStage.push_back(
                                        (expertStageFlag_++) %
                                        kExpertStageBufs);
                            }
                            for (size_t q = 0; q < moeSlotSeen.size(); ++q) {
                                if (moeSlotSeen[q] == cacheBase &&
                                    moeRouterIdxHost_.data()[q] != e0) {
                                    moeSlotConflict = true;
                                    break;
                                }
                            }
                            moeSlotSeen.push_back(cacheBase);
                            moeRankWqHost.push_back(cacheBase);
                            // PER-LAYER up-slice pointer (2026-09-17): gate row
                            // stride comes from THIS layer's slot record.
                            moeRankWqHost.push_back(
                                    cacheBase + static_cast<uint64_t>(expertFF_) *
                                                        layGateRowBytes(L));
                            moeRankWqHost.push_back(downQ);
                            if (moeSlotConflict) break;
                        }
                        // Conflict detected: the batched plan would read
                        // corrupted bytes.  Fall back to the interleaved
                        // per-rank loop (its ensureExpertCached refills each
                        // expert right before its own GEMVs on g_stream).
                        if (moeSlotConflict) goto moePerRank;
                        // PHASE 1b (SERIAL FILL — REVERTED 2026-09-16): the
                        // ThreadPool parallel-fill experiment (pool parallelFor
                        // gathering 3*misses zones into the stage ring, then
                        // back-to-back H2Ds) caused a catastrophic regression —
                        // 0.32-0.40 tok/s vs the 5.61 tok/s baseline, fillMs
                        // 91-2773 ms/token vs ~58, syncWaitMs 3.4 -> 90 ms.
                        // Root causes: (1) with ~130-180 misses/token and only
                        // kExpertStageBufs=8 stage buffers, the round-robin
                        // stage claim WRAPS within one token, so two pool
                        // workers concurrently memcpy DIFFERENT experts into
                        // the same stage while the enqueue loop H2Ds that
                        // stage twice (torn, non-bit-identical bytes — the
                        // "immutable source" safety argument is void); (2) the
                        // parallel gather fully serializes in phase 1b BEFORE
                        // phase 1c's H2Ds, so the copy engine idles during the
                        // gather while 8 workers hammer the same pinned pages
                        // (DMA snoop contention ~0.3 GB/s vs 7-11 GB/s
                        // serial); (3) fine-grained fetch_add + std::function
                        // dispatch per 1.1 MB job is the wrong tool for
                        // near-uniform slab copies.  The serial fill below
                        // preserves the original ring semantics (each stage's
                        // H2D drains before the same stage refills) and
                        // reproduces the 5.61 tok/s baseline.
                        if (!moeMisses.empty()) {
                            auto tFill0 = std::chrono::steady_clock::now();
                            const uint8_t *srcGate =
                                    expertCache_[L].hostGate
                                            ? expertCache_[L].hostGate
                                            : expertHostGate_;
                            const uint8_t *srcUp =
                                    expertCache_[L].hostUp
                                            ? expertCache_[L].hostUp
                                            : expertHostUp_;
                            const uint8_t *srcDown =
                                    expertCache_[L].hostDown
                                            ? expertCache_[L].hostDown
                                            : expertHostDown_;
                            for (size_t mi = 0; mi < moeMisses.size(); ++mi) {
                                const MoeMissFill &mf = moeMisses[mi];
                                const uint32_t st = moeMissStage[mi];
                                uint8_t *stage = expertStage_[st];
                                const uint64_t gateSlL = layGateSliceB(L);
                                const uint64_t downSlL = layDownSliceB(L);
                                const uint64_t eoff =
                                        static_cast<uint64_t>(mf.expert) *
                                        gateSlL;
                                std::memcpy(stage, srcGate + eoff, gateSlL);
                                std::memcpy(stage + gateSlL, srcUp + eoff,
                                            gateSlL);
                                std::memcpy(stage + 2 * gateSlL,
                                            srcDown +
                                                    static_cast<uint64_t>(
                                                            mf.expert) *
                                                            downSlL,
                                            downSlL);
                                cudaMemcpyAsync(
                                        const_cast<uint8_t *>(mf.dest), stage,
                                        static_cast<size_t>(slotBytesB),
                                        cudaMemcpyHostToDevice, g_stream2);
                                cudaEventRecord(expertStageEv_[st], g_stream2);
                                cudaStreamWaitEvent(g_stream,
                                                    expertStageEv_[st], 0);
                                expertCacheTag_[L][expertCacheSet(mf.expert)]
                                               [mf.victim] =
                                                       static_cast<int32_t>(mf.expert);
                            }
                            if (moeTr) {
                                fillMs += std::chrono::duration<double,
                                                                std::milli>(
                                                  std::chrono::steady_clock::now() -
                                                  tFill0)
                                                  .count();
                            }
                        }
                        cudaMemcpyAsync(moeRankWq_, moeRankWqHost.data(), needWq,
                                        cudaMemcpyHostToDevice, g_stream);
                        // PHASE 2: batched launches.
                        const uint8_t *const *wqTable =
                                reinterpret_cast<const uint8_t *const *>(
                                        moeRankWq_);
                        const uint32_t combinedRows = 2u * expertFF;
                        kQGemvQ8_0xQ8K_BatchGU<<<
                                dim3((combinedRows + 7) / 8, eu), dim3(32, 8), 0,
                                g_stream>>>(wqTable, q8kN_, s.moeGateUpP,
                                            s.moeGateUp2P, expertFF, gBlocks,
                                            layGateRowBytes(L), combinedRows, nullptr);
                        kSiluMulBatch<<<dim3((expertFF + 255) / 256, eu), 256, 0,
                                        g_stream>>>(s.moeGateUpP, s.moeGateUp2P,
                                                    expertFF, eu);
                        kQuantizeQ8_0x32_Batch<<<dim3(dBlocks, eu), 32, 0,
                                                 g_stream>>>(
                                s.moeGateUpP, moeQ8kDownP_, expertFF, eu,
                                static_cast<uint32_t>(downStrideB));
                        kQGemvQ8_0xQ8K_BatchDown<<<dim3((H + 7) / 8, eu),
                                                   dim3(32, 8), 0, g_stream>>>(
                                wqTable, moeQ8kDownP_, s.moeDownP, H, dBlocks,
                                layDownRowBytes(L),
                                static_cast<uint32_t>(downStrideB));
                        kQ35MoeAccumScaledBatch<<<1, 256, 0, g_stream>>>(
                                s.moeWgt, expertUsed, s.moeDownP, s.moeExpertOut,
                                seqLen, H, eu);
                        // TINYCODER_DUMP_MOE=1 + L0: dump rank 0's batched
                        // gate/up + down products for bisection (replaces the
                        // old per-rank [gpu fast L0] dump).
                        {
                            const char *dnR = std::getenv("TINYCODER_DUMP_MOE");
                            if (L == 0 && dnR != nullptr && dnR[0] != '\0' &&
                                dnR[0] != '0') {
                                cudaStreamSynchronize(g_stream);
                                float gu[4], gd[4];
                                cudaMemcpy(gu, s.moeGateUpP, 4 * sizeof(float),
                                           cudaMemcpyDeviceToHost);
                                cudaMemcpy(gd, s.moeDownP, 4 * sizeof(float),
                                           cudaMemcpyDeviceToHost);
                                std::fprintf(stderr,
                                             "[gpu fast batch L0] rank0 e=%d "
                                             "gateUp[0..3]={%.6f %.6f %.6f %.6f} "
                                             "down[0..3]={%.6f %.6f %.6f %.6f}\n",
                                             moeRouterIdxHost_.data()[0], gu[0],
                                             gu[1], gu[2], gu[3], gd[0], gd[1],
                                             gd[2], gd[3]);
                            }
                        }
                    } else
                    moePerRank: {
                        // ---- Batched decode (2026-11-10) -------------------
                        // Decode is host-launch bound: ~2300 launches/token
                        // cost more than the 2.4 ms of GPU work they queue.
                        // For seqLen == 1 the per-rank down GEMVs and the
                        // per-rank accumulation are replaced by ONE batched
                        // down GEMV (all ranks, one per-rank weight table)
                        // plus ONE batched accumulation.  The gate/up GEMVs
                        // stay per rank (fused dual) but now write into
                        // per-rank slabs so the down stage can consume them
                        // as one 8-row activation matrix.
                        const bool decBatch =
                                seqLen == 1 && expertCacheBuilt_ &&
                                (gTypeL == kTypeQ4K || gTypeL == kTypeQ6K) &&
                                (dTypeL == kTypeQ4K || dTypeL == kTypeQ6K) &&
                                // OPT-IN ONLY: measured 11.45 tg128 vs 20.32
                                // for the per-rank path, so the batched
                                // variant is not a win as written (the
                                // per-rank kernel grid is already wide enough;
                                // the extra per-rank slabs cost more than the
                                // saved launches).  Kept for further work.
                                std::getenv("TINYCODER_DECODE_BATCH") != nullptr;
                        std::vector<const uint8_t *> decDown;
                        if (decBatch) decDown.reserve(expertUsed);
                        for (uint32_t r = 0; r < expertUsed; ++r) {
                            const int32_t *row = moeRouterIdxHost_.data() + r;
                            // Same-expert fast path: the whole batch selected the
                            // same expert at rank r (the common prefill case).
                            bool sameExpert = true;
                            const int32_t e0 = row[0];
                            for (uint32_t st = 1; st < seqLen; ++st) {
                                if (row[st * expertUsed] != e0) {
                                    sameExpert = false;
                                    break;
                                }
                            }
                            if (seqLen == 1 || (sameExpert && e0 >= 0)) {
                                const uint32_t e = static_cast<uint32_t>(e0);
                                cacheStat(e);
                                std::string cErr;
                                const uint8_t *downQ = nullptr;
                                const uint8_t *cacheBase =
                                        useArena ? ensureExpertArenaCached(
                                                           L, e, cErr, &downQ)
                                                 : ensureExpertCached(
                                                           L, e, cErr, &downQ);
                                if (useArena) waitExpertArenaFill(e);
                                if (cacheBase == nullptr) {
                                    errMsg = "qwen35moe expert cache miss: " + cErr;
                                    return false;
                                }
                                // Slice the cached arena: gate at cacheBase, up
                                // one gateSlice later (both [expertFF][H]), down
                                // in the slot's separate region ([H][expertFF]).
                                // PER-LAYER geometry (2026-09-17): this layer's
                                // gate/down types and row strides come from the
                                // slot record — the Ornith Q4_K_M mix changes the
                                // DOWN expert quant type between layers (most
                                // layers down=Q6_K 210 B/block, layers 5-6
                                // down=Q4_K 144 B/block), and feeding the global
                                // (last-layer) type made kQGemv decode Q6K bytes
                                // as Q4K at the wrong row stride -> NaN logits.
                                DeviceMatrix gExps;
                                gExps.q = const_cast<void *>(
                                        static_cast<const void *>(cacheBase));
                                gExps.rows = expertFF;
                                gExps.cols = H;
                                gExps.type = gTypeL;
                                gExps.blocksPerRow = gBlocks;
                                gExps.rowBytes = layGateRowBytes(L);
                                DeviceMatrix uExps = gExps;
                                uExps.q = const_cast<void *>(
                                        static_cast<const void *>(
                                                cacheBase +
                                                static_cast<uint64_t>(expertFF_) *
                                                        layGateRowBytes(L)));
                                DeviceMatrix dExps;
                                dExps.q = const_cast<void *>(
                                        static_cast<const void *>(downQ));
                                dExps.rows = H;
                                dExps.cols = expertFF;
                                dExps.type = dTypeL;
                                dExps.blocksPerRow = dBlocks;
                                dExps.rowBytes = layDownRowBytes(L);
                                if (L < 4) {
                                    const char *dnG = std::getenv(
                                            "TINYCODER_DUMP_MOE");
                                    if (dnG != nullptr && dnG[0] != '\0' &&
                                        dnG[0] != '0') {
                                        cudaStreamSynchronize(g_stream);
                                        float nrm[4];
                                        cudaMemcpy(nrm, s.norm, 4 * sizeof(float),
                                                   cudaMemcpyDeviceToHost);
                                        std::fprintf(
                                                stderr,
                                                "[gpu gatein L%u] r=%u e=%u "
                                                "snorm[0..3]={%.6f %.6f %.6f %.6f} "
                                                "cacheBase=%p\n",
                                                L, r, static_cast<uint32_t>(e0),
                                                nrm[0], nrm[1], nrm[2], nrm[3],
                                                cacheBase);
                                    }
                                }
                                if (seqLen == 1 && gTypeL == kTypeQ8_0 &&
                                    moeFastPath) {
                                    // Pre-quantized decode fast path: s.norm is
                                    // already Q8_32-quantized once into q8kN_
                                    // above; the down input (s.moeGateUp, the silu
                                    // output) is fp32 and needs its own 16-block
                                    // quantize into the transient q8k_.
                                    launchQGemvQ8_0Pre(gExps.q, q8kN_, s.moeGateUp,
                                                       expertFF, gBlocks,
                                                       layGateRowBytes(L));
                                    launchQGemvQ8_0Pre(uExps.q, q8kN_, s.moeGateUp2,
                                                       expertFF, gBlocks,
                                                       layGateRowBytes(L));
                                    kSiluMul<<<(seqLen * expertFF + 255) / 256, 256,
                                               0, g_stream>>>(
                                            s.moeGateUp, s.moeGateUp2,
                                            seqLen * expertFF);
                                    launchQuantQ8_0x32(s.moeGateUp, q8k_, expertFF);
                                    launchQGemvQ8_0Pre(dExps.q, q8k_, s.moeDown, H,
                                                       dBlocks,
                                                       layDownRowBytes(L));
                                    // TINYCODER_DUMP_MOE=1 + L0: dump the fast
                                    // path's per-rank output values so the routed
                                    // contribution can be compared against the
                                    // slow path / CPU reference.
                                    {
                                        const char *dnR = std::getenv(
                                                "TINYCODER_DUMP_MOE");
                                        if (L < 4 && dnR != nullptr &&
                                            dnR[0] != '\0' && dnR[0] != '0') {
                                            cudaStreamSynchronize(g_stream);
                                            float gu[4], gd[4], gwt = moeRouterWgtHost_[r];
                                            cudaMemcpy(gu, s.moeGateUp,
                                                       4 * sizeof(float),
                                                       cudaMemcpyDeviceToHost);
                                            cudaMemcpy(gd, s.moeDown,
                                                       4 * sizeof(float),
                                                       cudaMemcpyDeviceToHost);
                                            std::fprintf(
                                                    stderr,
                                                    "[gpu fast L%u] r=%u e=%u wgt=%.6f "
                                                    "gateUp[0..3]={%.6f %.6f %.6f "
                                                    "%.6f} down[0..3]={%.6f %.6f "
                                                    "%.6f %.6f}\n",
                                                    L, r, static_cast<uint32_t>(e0),
                                                    gwt, gu[0], gu[1], gu[2], gu[3],
                                                    gd[0], gd[1], gd[2], gd[3]);
                                        }
                                    }
                                } else {
                                    // Decode is HOST-LAUNCH bound (measured:
                                    // 22.4 ms of a 38.6 ms MoE block at
                                    // seqLen=1 is host enqueue for ~2300
                                    // launches per token, with only 2.4 ms of
                                    // GPU work).  Fuse gate+up into ONE
                                    // launch: a single Q8_1 activation
                                    // quantize feeds both dots and the SwiGLU
                                    // is applied in the same kernel, cutting
                                    // three launches per rank.
                                    float *guRow = s.moeGateUp;
                                    float *upRow2 = s.moeGateUp2;
                                    if (decBatch) {
                                        guRow = moePreGateUp_ +
                                                static_cast<size_t>(r) * expertFF;
                                        upRow2 = moePreGateUp2_ +
                                                 static_cast<size_t>(r) * expertFF;
                                    }
                                    bool guFused = false;
                                    if (seqLen == 1 && gTypeL == kTypeQ4K) {
                                        guFused = int8GemvDualQ4K(
                                                gExps.q, uExps.q, s.norm, guRow,
                                                upRow2, expertFF, H,
                                                reinterpret_cast<void *>(
                                                        g_stream));
                                    }
                                    if (!guFused) {
                                        if (!gemv(gExps, s.norm, guRow,
                                                  expertFF, H, "ffnGateExps") ||
                                            !gemv(uExps, s.norm, upRow2,
                                                  expertFF, H, "ffnUpExps")) {
                                            return false;
                                        }
                                        if (!decBatch) {
                                            kSiluMul<<<(seqLen * expertFF + 255) /
                                                               256,
                                                       256, 0, g_stream>>>(
                                                    guRow, upRow2,
                                                    seqLen * expertFF);
                                        }
                                    }
                                    if (!decBatch) {
                                        if (!gemv(dExps, s.moeGateUp, s.moeDown,
                                                  H, expertFF,
                                                  "ffnDownExpsMoe")) {
                                            return false;
                                        }
                                    } else {
                                        decDown.push_back(static_cast<const uint8_t *>(dExps.q));
                                    }
                                }
                                // wgt[s*expertUsed + r] via base+offset (kernel
                                // reads the fixed-rank slice at s.moeWgt + r).
                                kQ35MoeAccumScaled<<<seqLen, 256, 0, g_stream>>>(
                                        s.moeWgt + r, expertUsed, s.moeDown,
                                        s.moeExpertOut, seqLen, H);
                            } else {
                                // Per-token fallback: each token has its own expert
                                // at this rank; run per-token GEMVs with the token's
                                // own cached slice + weight.
                                for (uint32_t st = 0; st < seqLen; ++st) {
                                    const int32_t e = row[st * expertUsed];
                                    if (e < 0) continue;
                                    const uint32_t ue = static_cast<uint32_t>(e);
                                    cacheStat(ue);
                                    std::string cErr;
                                    const uint8_t *downQ = nullptr;
                                    const uint8_t *cacheBase =
                                            useArena ? ensureExpertArenaCached(
                                                               L, ue, cErr, &downQ)
                                                     : ensureExpertCached(
                                                               L, ue, cErr, &downQ);
                                    if (useArena) waitExpertArenaFill(ue);
                                    if (cacheBase == nullptr) {
                                        errMsg = "qwen35moe expert cache miss: " +
                                                 cErr;
                                        return false;
                                    }
                                    float *gateRow = s.moeGateUp +
                                                     static_cast<size_t>(st) * expertFF;
                                    float *upRow = s.moeGateUp2 +
                                                   static_cast<size_t>(st) * expertFF;
                                    const float *normRow =
                                            s.norm + static_cast<size_t>(st) * H;
                                    float *downRow =
                                            s.moeDown + static_cast<size_t>(st) * H;
                                    float *outRow = s.moeExpertOut +
                                                    static_cast<size_t>(st) * H;
                                    // PER-LAYER geometry (2026-09-17): the
                                    // gate/up GEMVs decode THIS layer's type
                                    // (gTypeL) at THIS layer's row stride; the
                                    // down GEMV decodes dTypeL (Q6_K for most
                                    // layers, Q4_K for layers 5-6 in the Ornith
                                    // Q4_K_M mix) using layDownRowBytes(L).
                                    launchQGemv(gTypeL, cacheBase, normRow,
                                                gateRow, expertFF, H,
                                                layGateRowBytes(L), gBlocks, q8k_,
                                                q8kBytes_);
                                    launchQGemv(gTypeL,
                                                cacheBase +
                                                        static_cast<uint64_t>(expertFF_) *
                                                                layGateRowBytes(L),
                                                normRow, upRow, expertFF, H,
                                                layGateRowBytes(L), gBlocks, q8k_,
                                                q8kBytes_);
                                    kSiluMul<<<(expertFF + 255) / 256, 256, 0,
                                               g_stream>>>(gateRow, upRow, expertFF);
                                    launchQGemv(dTypeL, downQ, gateRow, downRow,
                                                H, expertFF, layDownRowBytes(L),
                                                dBlocks, q8k_, q8kBytes_);
                                    const float g = moeRouterWgtHost_[static_cast<size_t>(st) * expertUsed + r];
                                    kAddScaled1<<<1, 256, 0, g_stream>>>(
                                            g, downRow, outRow, H);
                                }
                            }
                            if (decBatch && !decDown.empty()) {
                                std::string geS;
                                auto growD = [](void **buf, uint64_t &cap,
                                                uint64_t need,
                                                std::string &err) -> bool {
                                    if (*buf != nullptr && cap >= need)
                                        return true;
                                    if (*buf) cudaFree(*buf);
                                    *buf = nullptr;
                                    cap = 0;
                                    cudaError_t eR =
                                            cudaMalloc(buf, static_cast<size_t>(need));
                                    if (eR != cudaSuccess) {
                                        err = cudaGetErrorString(eR);
                                        return false;
                                    }
                                    cap = need;
                                    return true;
                                };
                                const uint64_t nRf =
                                        static_cast<uint64_t>(decDown.size()) *
                                        expertFF * sizeof(float);
                                if (!growD(reinterpret_cast<void **>(
                                                   &moePreGateUp_),
                                           moePreGateUpBytes_, nRf, geS) ||
                                    !growD(reinterpret_cast<void **>(
                                                   &moePreGateUp2_),
                                           moePreGateUp2Bytes_, nRf, geS)) {
                                    errMsg = "grow(decode gateUp): " + geS;
                                    return false;
                                }
                                // rank r's SwiGLU slab is [r*ff, (r+1)*ff)
                                if (!growD(reinterpret_cast<void **>(
                                                   &moePreDownQ8_),
                                           moePreDownQ8Bytes_,
                                           static_cast<uint64_t>(decDown.size()) *
                                                   dBlocks * kQ8K_STRIDE,
                                           geS)) {
                                    errMsg = "grow(moePreDownQ8): " + geS;
                                    return false;
                                }
                                if (!growD(reinterpret_cast<void **>(
                                                   &moePreDown_),
                                           moePreDownBytes_,
                                           static_cast<uint64_t>(decDown.size()) *
                                                   H * sizeof(float),
                                           geS)) {
                                    errMsg = "grow(moePreDown): " + geS;
                                    return false;
                                }
                                if (!growD(reinterpret_cast<void **>(&moePreWq_),
                                           moePreWqBytes_,
                                           static_cast<uint64_t>(decDown.size()) *
                                                   3 * sizeof(const uint8_t *),
                                           geS)) {
                                    errMsg = "grow(moePreWq): " + geS;
                                    return false;
                                }
                                // SwiGLU over all rank slabs: one launch.
                                const uint32_t nR =
                                        static_cast<uint32_t>(decDown.size());
                                kSiluMul<<<(nR * expertFF + 255) / 256, 256, 0,
                                           g_stream>>>(moePreGateUp_,
                                                       moePreGateUp2_,
                                                       nR * expertFF);
                                kQuantizeQ8K_Batch<<<dim3(dBlocks, nR), 256, 0,
                                                     g_stream>>>(
                                        moePreGateUp_, moePreDownQ8_, expertFF,
                                        nR,
                                        static_cast<uint64_t>(dBlocks) *
                                                kQ8K_STRIDE);
                                std::vector<const uint8_t *> wqT(3 * nR);
                                for (uint32_t r = 0; r < nR; ++r) {
                                    wqT[r * 3 + 2] = decDown[r];
                                    wqT[r * 3 + 0] = decDown[r];
                                    wqT[r * 3 + 1] = decDown[r];
                                }
                                cudaMemcpyAsync(moePreWq_, wqT.data(),
                                                static_cast<size_t>(3 * nR) *
                                                        sizeof(const uint8_t *),
                                                cudaMemcpyHostToDevice, g_stream);
                                const uint8_t *const *wqTable =
                                        reinterpret_cast<const uint8_t *const *>(
                                                moePreWq_);
                                if (dTypeL == kTypeQ4K)
                                    kQGemvKxQ8K_BatchDownR<kTypeQ4K><<<
                                            dim3((H + 7) / 8, nR), dim3(32, 8), 0,
                                            g_stream>>>(
                                            wqTable, moePreDownQ8_, moePreDown_,
                                            nullptr, H, dBlocks,
                                            layDownRowBytes(L),
                                            static_cast<uint32_t>(dBlocks) *
                                                    kQ8K_STRIDE,
                                            H);
                                else
                                    kQGemvKxQ8K_BatchDownR<kTypeQ6K><<<
                                            dim3((H + 7) / 8, nR), dim3(32, 8), 0,
                                            g_stream>>>(
                                            wqTable, moePreDownQ8_, moePreDown_,
                                            nullptr, H, dBlocks,
                                            layDownRowBytes(L),
                                            static_cast<uint32_t>(dBlocks) *
                                                    kQ8K_STRIDE,
                                            H);
                                // One batched weighted accumulation for all
                                // ranks (seqLen == 1: single token row).
                                kQ35MoeAccumScaledBatchT<<<seqLen, 256, 0,
                                                           g_stream>>>(
                                        s.moeWgt, nR, moePreDown_,
                                        s.moeExpertOut, H);
                            }
                        }// end per-rank loop (generic prefill / slow path)
                    }
                        if (moeTr) {
                            rankLoopMs += std::chrono::duration<double, std::milli>(
                                                  std::chrono::steady_clock::now() -
                                                  tRank0)
                                                  .count();
                        }
                    // TINYCODER_PER_LAYER=1: per-layer MoE block breakdown —
                    // wall time since startMoeBlock split into the instrumented
                    // sub-stages vs the (un-instrumented) gap.  This isolates
                    // the ~1s/token unexplained budget outside fill/router/rank.
                    {
                        const char *perL = std::getenv("TINYCODER_PER_LAYER");
                        if (perL != nullptr && perL[0] != '\0' && perL[0] != '0') {
                            double moeWallMs = std::chrono::duration<double,
                                                                     std::milli>(
                                                       std::chrono::steady_clock::now() - tMoe0)
                                                       .count();
                            // Accumulated so far this forward (per-token
                            // callback runs once per layer, so these are
                            // deltas by construction).
                            std::fprintf(
                                    stderr,
                                    "[moe L%u] wall=%.2f sync=%.2f router=%.2f "
                                    "rank=%.2f fill=%.2f hits=%llu misses=%llu\n",
                                    L, moeWallMs, syncWaitMs, cpuRouterMs,
                                    rankLoopMs, fillMs,
                                    static_cast<unsigned long long>(cacheHits),
                                    static_cast<unsigned long long>(cacheMisses));
                        }
                    }
                } else {
                    // ---- Option B (no expert cache): the callback ran the
                    // full routed experts into moeFfnOutHost_; H2D the output.
                    // Reached when the expert cache was NOT built: the hybrid
                    // DEFAULT since 2026-11-26 (native-quant CPU experts, like
                    // llama.cpp -ncmoe), or TINYCODER_MOE_CACHE=0, an unsupported
                    // Q8_0 slot, an OOM, or TINYCODER_MOE_FALLBACK=1.
                    // The line is printed once per process, not per forward.
                    static bool moeFallbackPrinted = false;
                    if (!moeFallbackPrinted) {
                        std::fprintf(stderr,
                                     "[gpu] L=%u: CPU-expert hybrid (GPU "
                                     "trunk + CPU experts; expert cache off — "
                                     "TINYCODER_MOE_CACHE=1 enables it)\n",
                                     L);
                        moeFallbackPrinted = true;
                    }
                    moeFallbackWarned = true;
                    // on g_stream and sync so kAddScaled sees the copy.
                    cudaMemcpyAsync(s.moeExpertOut, moeFfnOutHost_[buf].data(),
                                    normBytes, cudaMemcpyHostToDevice, g_stream);
                    cudaStreamSynchronize(g_stream);
                }
                // ---- Option D branch completes to here (goto target): the
                // routed output (resident GPU + non-resident CPU ranks) is in
                // s.moeExpertOut; the shared expert + residual are added below
                // exactly as in every other path.
            moeAddShared:
                // 6) Add the shared expert into the routed output
                //    (moeShexpDown was computed in step 2).
                if (w.ffnGateShexp.q != nullptr && w.ffnUpShexp.q != nullptr &&
                    w.ffnDownShexp.q != nullptr && sharedFF > 0) {
                    kAddScaled<<<seqLen, 256, 0, g_stream>>>(
                            s.moeShexpGate, s.moeShexpDown, s.moeExpertOut, seqLen,
                            H);
                    // TINYCODER_DUMP_MOE=1: dump the shared-expert contribution
                    // (sigmoid * sharedDown) so routed vs shared can be isolated.
                    {
                        const char *dnS = std::getenv("TINYCODER_DUMP_MOE");
                        if (moeCpuFn_ != nullptr && L == 0 && seqLen >= 1 &&
                            dnS != nullptr && dnS[0] != '\0' && dnS[0] != '0') {
                            cudaStreamSynchronize(g_stream);
                            float sd[4], sg = 0.0f;
                            cudaMemcpy(sd, s.moeShexpDown, 4 * sizeof(float),
                                       cudaMemcpyDeviceToHost);
                            cudaMemcpy(&sg, s.moeShexpGate, sizeof(float),
                                       cudaMemcpyDeviceToHost);
                            std::fprintf(stderr,
                                         "[gpu L0 shared] sig=%.6f shexpDown"
                                         "[0..3]={%.6f %.6f %.6f %.6f}\n",
                                         sg, sd[0], sd[1], sd[2], sd[3]);
                        }
                    }
                }
                // TINYCODER_DUMP_MOE=1: dump L0's completed MoE output (routed
                // experts + shared expert, BEFORE the residual add) so the
                // cache-driven decode fast path can be bisected against the
                // TINYCODER_MOE_SLOW generic path and the pure-CPU fallback
                // (both verified passing the SequentialDecode gate).
                // TOKEN-0 ONLY (the batch token order is deterministic):  dump
                // moeExpertOut[0..3] so it can be compared against the CPU
                // reference L0 ffnOut for the same token.
                {
                    const char *dnT = std::getenv("TINYCODER_DUMP_MOE");
                    if (moeCpuFn_ != nullptr && L == 0 && dnT != nullptr &&
                        dnT[0] != '\0' && dnT[0] != '0' && seqLen >= 1) {
                        cudaStreamSynchronize(g_stream);
                        float mo[4];
                        cudaMemcpy(mo, s.moeExpertOut, 4 * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        std::fprintf(stderr,
                                     "[gpu L0 moeOut] moeExpertOut[0..3]={%.6f "
                                     "%.6f %.6f %.6f}\n",
                                     mo[0], mo[1], mo[2], mo[3]);
                    }
                }
                {
                    const char *dnM = std::getenv("TINYCODER_DUMP_MOE");
                    if (dnM != nullptr && dnM[0] != '\0' && dnM[0] != '0' &&
                        moeCpuFn_ != nullptr) {
                        // Dump the norm for THIS layer (all layers, token 0)
                        // so the first divergence layer can be identified
                        // against the CPU `[cpunorm]` dumps.
                        cudaStreamSynchronize(g_stream);
                        float n0[4];
                        cudaMemcpy(n0, s.norm, 4 * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        std::fprintf(stderr,
                                     "[gpu norm] L%u norm[0..3]={%.6f %.6f "
                                     "%.6f %.6f}\n",
                                     L, n0[0], n0[1], n0[2], n0[3]);
                    }
                }
                {
                    const char *dnM = std::getenv("TINYCODER_DUMP_MOE");
                    if (L == 0 && dnM != nullptr && dnM[0] != '\0' &&
                        dnM[0] != '0' && moeCpuFn_ != nullptr) {
                        cudaStreamSynchronize(g_stream);
                        float mo[8], norm0[4];
                        cudaMemcpy(mo, s.moeExpertOut, 8 * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        cudaMemcpy(norm0, s.norm, 4 * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        std::fprintf(stderr,
                                     "[gpu moe] L0 moeExpertOut[0..7]={%.6f "
                                     "%.6f %.6f %.6f %.6f %.6f %.6f %.6f} "
                                     "norm[0..3]={%.6f %.6f %.6f %.6f}\n",
                                     mo[0], mo[1], mo[2], mo[3], mo[4], mo[5],
                                     mo[6], mo[7], norm0[0], norm0[1], norm0[2],
                                     norm0[3]);
                    }
                }
                // Flip for the next layer.
                moeBufFlip_ ^= 1u;
            } else {
                // ---------- Full-GPU routed MoE FFN (softmax top-k + shared expert) ----------
                // 1) Router logits = ffn_gate_inp (F32 [expertCount x H]) @ norm.
                if (!gemv(w.ffnGateInpMoe, s.norm, s.moeLogits, expertCount, H,
                          "ffnGateInpMoe")) {
                    return false;
                }
                // 2) softmax over ALL experts + top-k + renormalize (norm_w clamp).
                const uint32_t moeShmem =
                        sizeof(float) * (expertCount + 2 * expertUsed);
                kQ35MoeRouter<<<seqLen, 256, moeShmem, g_stream>>>(
                        s.moeLogits, s.moeIdx, s.moeWgt, s.moeWsum, seqLen,
                        expertCount, expertUsed);
                // Copy the tiny top-k selection back to the host: the per-expert
                // GEMVs slice rows from the packed expert matrices and need the
                // SELECTED expert ids (moeIdx) as a host-side row offset per token.
                // The renormalized weights (moeWgt) are copied too: the per-token
                // fallback scales by the token's OWN rank-r weight, and reading
                // that from the device buffer (s.moeWgt) on the host would be UB.
                if (moeIdxHost_.size() < static_cast<size_t>(seqLen) * expertUsed) {
                    moeIdxHost_.resize(static_cast<size_t>(seqLen) * expertUsed);
                    moeWgtHost_.resize(static_cast<size_t>(seqLen) * expertUsed);
                }
                cudaMemcpyAsync(moeIdxHost_.data(), s.moeIdx,
                                static_cast<size_t>(seqLen) * expertUsed *
                                        sizeof(int32_t),
                                cudaMemcpyDeviceToHost, g_stream);
                cudaMemcpyAsync(moeWgtHost_.data(), s.moeWgt,
                                static_cast<size_t>(seqLen) * expertUsed *
                                        sizeof(float),
                                cudaMemcpyDeviceToHost, g_stream);
                cudaStreamSynchronize(g_stream);

                // 3) Per-expert GEMVs.  Expert e of the packed ffnGateExps /
                //    ffnUpExps spans rows [e*expertFF, (e+1)*expertFF) (cols == H);
                //    ffnDownExpsMoe spans rows [e*H, (e+1)*H) (cols == expertFF).
                //    The routing weight array is laid out [seqLen][expertUsed]
                //    (fixed rank r).  We iterate ranks ASCENDING and accumulate
                //    each rank's weighted expert output into moeExpertOut.  The
                //    per-expert gate/up/down buffers are reused across ranks.
                cudaMemsetAsync(s.moeExpertOut, 0,
                                static_cast<uint64_t>(seqLen) * H * sizeof(float),
                                g_stream);
                // 3) Per-expert GEMVs + SwiGLU + down + weighted accumulation.
                //
                // The per-expert matrices are PACKED: expert e occupies rows
                // [e*expertFF, (e+1)*expertFF) of ffnGateExps / ffnUpExps
                // (cols == H) and rows [e*H, (e+1)*H) of ffnDownExpsMoe
                // (cols == expertFF).  The GPU kernels read a contiguous row
                // range (rowStart = e*rowsPerExpert), so the driver launches ONE
                // GEMV per selected expert with the sliced row base; the whole
                // token batch shares the expert at rank r (the router kernel's
                // top-k builds the SAME rank ordering for every token only when
                // the probs are strictly ordered — but rank r may differ across
                // tokens!).  Exact parity with the CPU (matMulVecRows per token)
                // requires per-(token, rank) GEMVs: the CPU accumulates
                // routingWeight[e] * down(e, token).  We batch over tokens ONLY
                // when the whole batch selected the SAME expert at rank r (the
                // overwhelmingly common prefill case); otherwise fall back to a
                // per-token GEMV with the token's own expert slice + weight.
                //
                // moeWgt is laid out [seqLen][expertUsed] (rank r fixed); the
                // kQ35MoeAccumScaled kernel takes wgt[token][r] with
                // wgtStride == expertUsed and accumulates out += w * src.
                for (uint32_t r = 0; r < expertUsed; ++r) {
                    const int32_t *row = moeIdxHost_.data() + r;
                    const float *wgtRow = moeWgtHost_.data() + r;
                    // Detect the same-expert fast path: all tokens choose the
                    // same expert at this rank.
                    bool sameExpert = true;
                    const int32_t e0 = row[0];
                    for (uint32_t st = 1; st < seqLen; ++st) {
                        if (row[st * expertUsed] != e0) {
                            sameExpert = false;
                            break;
                        }
                    }
                    if (seqLen == 1 || (sameExpert && e0 >= 0)) {
                        const uint32_t e = static_cast<uint32_t>(e0);
                        // Row-sliced copies of the expert's matrices: the `gemv`
                        // lambda handles decode (launchQGemv) AND prefill (fp16
                        // cuBLAS GEMM) uniformly.  `gemv` dequantizes the slice
                        // into wF16_ on demand (cached by q pointer).
                        DeviceMatrix gExps = w.ffnGateExps;
                        gExps.q = static_cast<void *>(
                                static_cast<uint8_t *>(w.ffnGateExps.q) +
                                static_cast<size_t>(e) * expertFF *
                                        w.ffnGateExps.rowBytes);
                        gExps.rows = expertFF;
                        DeviceMatrix uExps = w.ffnUpExps;
                        uExps.q = static_cast<void *>(
                                static_cast<uint8_t *>(w.ffnUpExps.q) +
                                static_cast<size_t>(e) * expertFF *
                                        w.ffnUpExps.rowBytes);
                        uExps.rows = expertFF;
                        DeviceMatrix dExps = w.ffnDownExpsMoe;
                        dExps.q = static_cast<void *>(
                                static_cast<uint8_t *>(w.ffnDownExpsMoe.q) +
                                static_cast<size_t>(e) * H *
                                        w.ffnDownExpsMoe.rowBytes);
                        dExps.rows = H;
                        if (!gemv(gExps, s.norm, s.moeGateUp, expertFF, H,
                                  "ffnGateExps") ||
                            !gemv(uExps, s.norm, s.moeGateUp2, expertFF, H,
                                  "ffnUpExps")) {
                            return false;
                        }
                        // SwiGLU: gate = silu(gate) * up (in-place, [seqLen][ff]).
                        kSiluMul<<<(seqLen * expertFF + 255) / 256, 256, 0,
                                   g_stream>>>(s.moeGateUp, s.moeGateUp2,
                                               seqLen * expertFF);
                        if (!gemv(dExps, s.moeGateUp, s.moeDown, H, expertFF,
                                  "ffnDownExpsMoe")) {
                            return false;
                        }
                        // Accumulate: moeExpertOut[s] += wgt[s][r] * moeDown[s].
                        // kQ35MoeAccumScaled reads `wgt[s*stride]` from the BASE
                        // pointer passed in, so pass s.moeWgt + r to reach the
                        // per-(token, rank) weight moeWgt[s*expertUsed + r].
                        kQ35MoeAccumScaled<<<seqLen, 256, 0, g_stream>>>(
                                s.moeWgt + r, expertUsed, s.moeDown, s.moeExpertOut,
                                seqLen, H);
                    } else {
                        // Per-token fallback: each token has its own expert.
                        for (uint32_t st = 0; st < seqLen; ++st) {
                            const int32_t e = row[st * expertUsed];
                            if (e < 0) continue;
                            const uint32_t ue = static_cast<uint32_t>(e);
                            const uint32_t gRow0 = ue * expertFF;
                            const uint32_t dRow0 = ue * H;
                            float *gateRow = s.moeGateUp + static_cast<size_t>(st) * expertFF;
                            float *upRow = s.moeGateUp2 + static_cast<size_t>(st) * expertFF;
                            float *normRow = s.norm + static_cast<size_t>(st) * H;
                            float *downRow = s.moeDown + static_cast<size_t>(st) * H;
                            float *outRow = s.moeExpertOut + static_cast<size_t>(st) * H;
                            DeviceMatrix gExps = w.ffnGateExps;
                            gExps.q = static_cast<void *>(
                                    static_cast<uint8_t *>(w.ffnGateExps.q) +
                                    static_cast<size_t>(gRow0) * w.ffnGateExps.rowBytes);
                            gExps.rows = expertFF;
                            DeviceMatrix uExps = w.ffnUpExps;
                            uExps.q = static_cast<void *>(
                                    static_cast<uint8_t *>(w.ffnUpExps.q) +
                                    static_cast<size_t>(gRow0) * w.ffnUpExps.rowBytes);
                            uExps.rows = expertFF;
                            DeviceMatrix dExps = w.ffnDownExpsMoe;
                            dExps.q = static_cast<void *>(
                                    static_cast<uint8_t *>(w.ffnDownExpsMoe.q) +
                                    static_cast<size_t>(dRow0) * w.ffnDownExpsMoe.rowBytes);
                            dExps.rows = H;
                            launchQGemv(gExps.type, gExps.q, normRow, gateRow,
                                        gExps.rows, gExps.cols, gExps.rowBytes,
                                        gExps.blocksPerRow, q8k_, q8kBytes_);
                            launchQGemv(uExps.type, uExps.q, normRow, upRow,
                                        uExps.rows, uExps.cols, uExps.rowBytes,
                                        uExps.blocksPerRow, q8k_, q8kBytes_);
                            kSiluMul<<<(expertFF + 255) / 256, 256, 0, g_stream>>>(
                                    gateRow, upRow, expertFF);
                            launchQGemv(dExps.type, dExps.q, gateRow, downRow,
                                        dExps.rows, dExps.cols, dExps.rowBytes,
                                        dExps.blocksPerRow, q8k_, q8kBytes_);
                            const float g = wgtRow[st * expertUsed];
                            kAddScaled1<<<1, 256, 0, g_stream>>>(g, downRow, outRow,
                                                                 H);
                        }
                    }
                }

                // ---------- Shared expert (sigmoid-gated SwiGLU) ----------
                if (w.ffnGateShexp.q != nullptr && w.ffnUpShexp.q != nullptr &&
                    w.ffnDownShexp.q != nullptr && sharedFF > 0) {
                    // Gate: g[s] = sigmoid(ffn_gate_inp_shexp @ norm[s]).
                    kQ35MoeShexpGate<<<seqLen, 256, 0, g_stream>>>(
                            s.norm, static_cast<const float *>(w.ffnGateInpShexp.q),
                            s.moeShexpGate, seqLen, H, H);
                    // gate + up (shared-expert matrices, full [sharedFF x H]).
                    if (!gemv(w.ffnGateShexp, s.norm, s.moeShexpGateUp, sharedFF, H,
                              "ffnGateShexp") ||
                        !gemv(w.ffnUpShexp, s.norm, s.moeShexpGateUp2, sharedFF, H,
                              "ffnUpShexp")) {
                        return false;
                    }
                    // SwiGLU: [seqLen][sharedFF].
                    kSiluMul<<<(seqLen * sharedFF + 255) / 256, 256, 0, g_stream>>>(
                            s.moeShexpGateUp, s.moeShexpGateUp2, seqLen * sharedFF);
                    // Down: full [H x sharedFF] matrix.
                    if (!gemv(w.ffnDownShexp, s.moeShexpGateUp, s.moeShexpDown, H,
                              sharedFF, "ffnDownShexp")) {
                        return false;
                    }
                    // Accumulate: moeExpertOut[s] += gate[s] * shexpDown[s].
                    kAddScaled<<<seqLen, 256, 0, g_stream>>>(
                            s.moeShexpGate, s.moeShexpDown, s.moeExpertOut, seqLen,
                            H);
                }
            }// end full-GPU MoE (else of moeCpuFn_)

            // ---- Residual: hidden += moeExpertOut ----
            kAddResidual<<<(seqLen * H + 255) / 256, 256, 0, g_stream>>>(
                    s.hidden, s.moeExpertOut, seqLen * H);
            phaseMark(L, 2);// ev2: after rank + addScaled + residual enqueues
            if (moeTr) endMoeBlock();
        }

        cudaError_t llErr = cudaStreamSynchronize(g_stream);
        if (llErr != cudaSuccess) {
            errMsg = std::string("qwen35moe prefix sync: ") +
                     cudaGetErrorString(llErr);
            return false;
        }
        kvPos_ += seqLen;

        // ---- Full offload: final RMSNorm + LM head ----
        if (finalNorm_) {
            kRMSNormRow<<<seqLen, 1024, 1024 * sizeof(float), g_stream>>>(
                    s.hidden, s.hidden, finalNorm_, H, seqLen, 1e-6f);
        }
        const void *lmQ = lmHeadQ_ != nullptr ? lmHeadQ_ : embedQ_;
        uint32_t lmType = lmHeadQ_ != nullptr ? lmHeadType_ : embedType_;
        uint32_t lmRowBytes =
                lmHeadQ_ != nullptr ? lmHeadRowBytes_ : embedRowBytes_;
        uint32_t lmBlocks = hostBlocksPerRow(lmType, H);
        // logitsCapOneRow_: ONE-row logits scratch -> last token only.
        if (computeAllLogits && !logitsCapOneRow_) {
            for (uint32_t si = 0; si < seqLen; ++si) {
                launchQGemv(lmType, lmQ, s.hidden + si * H,
                            s.logits + si * geom_.vocabSize, geom_.vocabSize, H,
                            lmRowBytes, lmBlocks, q8k_, q8kBytes_);
            }
            cudaMemcpyAsync(logitsOut, s.logits,
                            seqLen * geom_.vocabSize * sizeof(float),
                            cudaMemcpyDeviceToHost, g_stream);
        } else {
            uint32_t si = seqLen - 1;
            launchQGemv(lmType, lmQ, s.hidden + si * H, s.logits,
                        geom_.vocabSize, H, lmRowBytes, lmBlocks, q8k_, q8kBytes_);
            cudaMemcpyAsync(logitsOut, s.logits, geom_.vocabSize * sizeof(float),
                            cudaMemcpyDeviceToHost, g_stream);
        }
        cudaError_t fin = cudaStreamSynchronize(g_stream);
        if (fin != cudaSuccess) {
            errMsg = std::string("qwen35moe lmhead sync: ") +
                     cudaGetErrorString(fin);
            return false;
        }
        // ---- Phase profile accumulation (TINYCODER_PHASE_PROFILE=1) ----
        // All events are complete (we just synced the stream).  Per layer:
        //   trunkDev[i]  = ev1-ev0  device time: trunk + D2H (stream-ordered)
        //   rankDev[i]   = ev2-ev1  device time: rank GEMVs + addScaled +
        //                           residual (the host gap while the router/
        //                           fills ran is NOT on the stream, so it does
        //                           not inflate this span)
        // Summed over layers vs devMs (= device span moeEvStart..moeEvEnd,
        // which includes the LM head) gives:
        //   deviceTrunkMs / deviceRankMs: true GPU work per phase
        //   deviceOtherMs  = devMs - trunk - rank: LM head + tails
        //   hostBubbleMs   = totalMs - devMs: HOST-side time the GPU was idle
        //                    (router + fills + sync waits + enqueue) -- the
        //                    CPU/GPU overlap lever.
        if (phaseProf && !phaseEv.empty()) {
            double devTrunk = 0.0, devRank = 0.0, devAttn = 0.0;
            // Only deltas between slots that were actually recorded mean
            // anything: a dense model marks 0 (layer start) and 3 (end of
            // attention) but not 1/2 (those are the MoE hand-off), and reading
            // an unrecorded event reports a bogus span.
            for (size_t li = 0; li < phaseEv.size(); ++li) {
                const uint8_t mask = phaseMarked.empty()
                                             ? 0xFFu
                                             : phaseMarked[li];
                float t0 = 0.0f, t1 = 0.0f, ta = 0.0f;
                [[maybe_unused]] float tt = 0.0f;
                if ((mask & 0x1u) && (mask & 0x2u)) {// slots 0 and 1
                    cudaEventElapsedTime(&t0, phaseEv[li][0], phaseEv[li][1]);
                    devTrunk += t0;
                }
                if ((mask & 0x6u) == 0x6u) {// slots 1 and 2
                    cudaEventElapsedTime(&t1, phaseEv[li][1], phaseEv[li][2]);
                    devRank += t1;
                }
                if ((mask & 0x9u) == 0x9u) {// slots 0 and 3
                    cudaEventElapsedTime(&ta, phaseEv[li][0], phaseEv[li][3]);
                    devAttn += ta;
                }
                (void) tt;
            }
            float devMs2 = 0.0f;
            if (moeEvStart_ && moeEvEnd_) {
                cudaEventElapsedTime(&devMs2, moeEvStart_, moeEvEnd_);
            }
            double wallMs = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - tF0)
                                    .count();
            double devOther = static_cast<double>(devMs2) - devTrunk - devRank;
            if (devOther < 0.0) devOther = 0.0;
            std::fprintf(stderr,
                         "[phase] wall=%.1f dev=%.1f hostBubble=%.1f "
                         "devTrunk=%.1f(%u L) devRank=%.1f(%u L) devOther=%.1f "
                         "perLayerTrunk=%.2f perLayerRank=%.2f "
                         "perLayerBubble=%.2f\n"
                         "[phase] devAttn=%.1f(%.2f/L) "
                         "(attention span ev0->ev3, per layer)\n",
                         wallMs, static_cast<double>(devMs2),
                         wallMs - static_cast<double>(devMs2), devTrunk,
                         static_cast<unsigned>(phaseEv.size()), devRank,
                         static_cast<unsigned>(phaseEv.size()), devOther,
                         devTrunk / static_cast<double>(phaseEv.size()),
                         devRank / static_cast<double>(phaseEv.size()),
                         (wallMs - static_cast<double>(devMs2)) /
                                 static_cast<double>(phaseEv.size()),
                         devAttn,
                         devAttn / static_cast<double>(phaseEv.size()));
            // LM-head device span: devOther / (the final sync is not on the
            // timeline) approximates the finalNorm + LM-head GEMV + D2H.
        }
        if (moeTr) {
            double totalMs = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - tF0)
                                     .count();
            // Device elapsed (g_stream): everything the GPU actually ran from
            // the token H2D to the lmhead sync — the true GPU busy time.  The
            // difference (totalMs - devMs) is host-side enqueue/fill/CPU work
            // that the GPU was NOT busy with.
            float devMs = 0.0f;
            if (moeEvStart_ && moeEvEnd_) {
                cudaEventRecord(moeEvEnd_, g_stream);
                cudaEventSynchronize(moeEvEnd_);
                cudaEventElapsedTime(&devMs, moeEvStart_, moeEvEnd_);
            }
            std::fprintf(stderr,
                         "[moe fwd] seqLen=%u total=%.2f ms dev=%.1f "
                         "cacheHits=%llu cacheMisses=%llu missMB=%.0f "
                         "layerGpuMs=%.1f moeBlockMs=%.1f cpuRouterMs=%.1f "
                         "syncWaitMs=%.1f rankLoopMs=%.1f fillMs=%.1f "
                         "stRouterMs=%.1f stSchedMs=%.1f stH2dMs=%.1f%s\n",
                         seqLen, totalMs, devMs,
                         static_cast<unsigned long long>(cacheHits),
                         static_cast<unsigned long long>(cacheMisses),
                         cacheMissBytes / 1048576.0, layerGpuMs, moeBlockMs,
                         cpuRouterMs, syncWaitMs, rankLoopMs, fillMs,
                         stRouterMs, stSchedMs, stH2dMs,
                         moeFallbackWarned ? "  ** CPU-EXPERT FALLBACK ACTIVE **"
                                           : "");
        }
        // Destroy the phase-profile events (env-gated probe; no-op otherwise).
        for (auto &row: phaseEv) {
            for (auto &ev: row) {
                cudaEventDestroy(ev);
            }
        }
        return true;
    }
}// namespace tinycoder::gpu

#endif// USE_CUDA
