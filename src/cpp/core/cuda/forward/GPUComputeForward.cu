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
 * TinyCoder CUDA GPU offload engine -- dense forward
 *
 * GPUModel::forward: the qwen2/qwen35/qwen35moe dense decode+prefill
 * forward.  The CUDA-graph decode path is in GPUComputeGraph.cu, the
 * qwen35moe hybrid prefix in GPUComputeMoePrefix.cu and the streamed GEMV
 * path (qwen4exp) in GPUComputeStream.cu.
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
        // Prefill-only diagnostic (TINYCODER_INT8_DBG=1): one line per projection
        // saying which GEMM path it took.  A remote log ("which path did this
        // matrix use?") is worth more than inferring it from timings.
        void logGemmPathSel(const char *mat, uint32_t type, uint32_t rows,
                            uint32_t cols, bool useInt8, bool hasTwin,
                            uint32_t seqLen) {
            if (seqLen <= 1 || std::getenv("TINYCODER_INT8_DBG") == nullptr) {
                return;
            }
            std::fprintf(stderr, "[gemm] %-8s type=%u %ux%u -> %s\n", mat, type,
                         rows, cols,
                         useInt8 ? "int8"
                                 : (hasTwin ? "fp16 twin"
                                            : "fp16 streaming dequant"));
        }

        // ---- Small-batch (speculative verification) decode path ----
        // For 2 <= seqLen <= 8 the batched per-token int8 GEMV (int8Gemv in
        // GemmDispatch.cu) runs its DP4A kernels with the weight rows read ONCE
        // for the whole batch and the quantized bytes read directly (no fp16
        // twin, no streaming dequant).  That is what makes a verification
        // forward cheap next to per-token decode:
        //   * On a 7B iq3_xxs checkpoint the twin set does not fit (68 of 196
        //     matrices get one), so the prefill path streamed a dequant per
        //     matrix per call — measured a 7-token verification at ~63 ms
        //     against ~10.5 ms per decode token, i.e. speculation regressed 5%
        //     on that row.
        //   * The all-logits LM head loop re-read the whole LM head seqLen
        //     times (7 x 182 MB on the 1.5B); one batched GEMV reads it once.
        // Only used when the shape is exactly divisible by the type's block
        // size (int8Gemv's kernels index blocks_per_row = cols / qk) and the
        // type is one int8Gemv implements.  The 0.5B model (hidden 896) is
        // not a multiple of 256 and simply keeps the prefill path.
        constexpr uint32_t kSmallBatchSeqMax = 8u;

        bool int8GemvShapeOk(uint32_t type, uint32_t cols) {
            const bool q6kOff = [] {
                const char *e = std::getenv("TINYCODER_INT8_Q6K");
                return e != nullptr && e[0] == '0';
            }();
            switch (type) {
                case kTypeQ8_0:
                    return (cols & 31u) == 0u;
                case kTypeQ2K:
                case kTypeQ3K:
                case kTypeQ4K:
                case kTypeQ5K:
                case kTypeQ6K:
                    return !(type == kTypeQ6K && q6kOff) && (cols & 255u) == 0u;
                case kTypeIQ2S:
                case kTypeIQ2XS:
                case kTypeIQ3S:
                case kTypeIQ3_XXS:
                    return (cols & 255u) == 0u;
                default:
                    return false;
            }
        }
    }// namespace
    bool GPUModel::forwardStageImpl(const StageSpec &spec,
                                    const std::vector<int32_t> &tokens,
                                    const float *hiddenIn, uint32_t position,
                                    bool computeAllLogits, float *hiddenOut,
                                    float *logitsOut, std::string &errMsg) {
        // forwardStageImpl never initialises CUDA state (upload does), so a
        // null stream here means this thread skipped cudaSetDevice/ensureThreadCuda.
        // Refuse instead of launching on the legacy default stream, which is a
        // cross-device ordering race rather than a launch error.
        if (g_stream == nullptr) {
            errMsg = "GPU forward on a thread with no CUDA stream: call cudaSetDevice() then ensureThreadCuda()";
            return false;
        }
        if (g_cublas == nullptr) {
            errMsg = "GPU forward on a thread with no cuBLAS handle: call cudaSetDevice() then ensureThreadCuda()";
            return false;
        }
        if (!allocated_) {
            errMsg = "GPU model not uploaded";
            return false;
        }
        if (tokens.empty()) return true;
        // The staged API is implemented for the dense qwen2/qwen3 path only;
        // the qwen35 families have their own prefix forwards.
        if (geom_.architecture != 0) {
            errMsg = "GPU forwardStage supports only dense qwen2/qwen3 (architecture 0)";
            return false;
        }
        // A stage either gathers token embeddings or starts from host hidden
        // state; "no embedding and no hidden input" would run on stale scratch.
        if (!spec.runEmbedding && !spec.fromHidden) {
            errMsg = "GPU forwardStage: runEmbedding=false requires fromHidden=true";
            return false;
        }
        if (spec.fromHidden && hiddenIn == nullptr) {
            errMsg = "GPU forwardStage: fromHidden=true requires a hiddenIn buffer";
            return false;
        }
        // The device K/V is a fixed [kvSlots_][maxSeqLen] allocation: a request
        // that would grow the stage position past the window must be refused
        // here, before any kernel writes, instead of running off the end of
        // the cache.
        if (static_cast<uint64_t>(position) + tokens.size() > geom_.maxSeqLen) {
            contextFull_ = true;
            errMsg = "context full: " + std::to_string(position) + " cached + " +
                     std::to_string(tokens.size()) + " new > " +
                     std::to_string(geom_.maxSeqLen) + "-token window";
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();
#define TIMING_TAG(what)                                               \
    do {                                                               \
        if (g_verbose) {                                               \
            double ms = std::chrono::duration<double, std::milli>(     \
                                std::chrono::steady_clock::now() - t0) \
                                .count();                              \
            std::fprintf(stderr, "[gpu fwd %6.2f ms] %s\n", ms, what); \
        }                                                              \
    } while (0)

        uint32_t seqLen = static_cast<uint32_t>(tokens.size());
        uint32_t nGpu = geom_.numGpuLayers;
        if (nGpu == 0) nGpu = geom_.numLayers;
        // A stage must name its layer count; 0 is only the default full model.
        const bool staged = spec.fromHidden || !spec.runHead;
        if (spec.layerCount != nGpu && (staged || spec.layerCount != 0)) {
            errMsg = "GPU forwardStage: layerCount must equal the " +
                     std::to_string(nGpu) +
                     " uploaded layer(s); a stage needs an explicit count";
            return false;
        }
        uint32_t H = geom_.hiddenSize, I = geom_.intermediateSize;
        uint32_t nHeads = geom_.numAttentionHeads, nKV = geom_.numKVHeads;
        uint32_t hd = geom_.headDim;
        uint32_t qLen = nHeads * hd, kvLen = nKV * hd;
        bool fullOffload = (nGpu == geom_.numLayers);
        // The head runs when the stage owns it and the uploaded range is whole.
        bool stageRunsHead = spec.runHead && fullOffload;

        if (!ensureScratch(seqLen, errMsg)) return false;
        DeviceScratch &s = scratch_;
        cudaMemcpyAsync(s.tokens, tokens.data(), seqLen * sizeof(int32_t),
                        cudaMemcpyHostToDevice, g_stream);
        cudaStreamSynchronize(g_stream);

        uint32_t pos = position;
        // Speculative verification batch (2..8 rows) uses the batched DP4A
        // GEMV instead of the fp16/cuBLAS prefill path; see int8GemvShapeOk.
        static const bool smallBatchGemvEnv = [] {
            const char *e = std::getenv("TINYCODER_SMALLBATCH_GEMV");
            return e == nullptr || e[0] != '0';
        }();
        const bool smallBatchGemv = smallBatchGemvEnv && seqLen >= 2 &&
                                    seqLen <= kSmallBatchSeqMax &&
                                    int8GemmAvailable();

        // ---- CUDA-graph decode fast path ----
        // When the graph is compiled, seqLen==1 decode (greedy) replays it:
        // replayDecodeGraph updates the device pos scalar -> cudaGraphLaunch
        // -> sync -> copy logits to the caller's buffer.  The first eligible
        // decode BUILDS the graph: captureDecodeGraph begins recording, the
        // body below runs with graphCaptureActive_=true (device-pos kernel
        // variants, no host sync points) and records into graph_; the capture
        // run itself computes the first token's logits; then the end-of-forward
        // capture block calls cudaStreamEndCapture + instantiateGraph().  A
        // capture failure reroutes all subsequent decodes to the eager path.
        // The two-card stage API is eager-only whenever a stage starts from
        // host hidden state or stops before the head: the graph bakes the
        // full-model embedding/head sequence.  Replay also requires the
        // supplied position to equal the model's current KV position.
        const bool graphWanted = (seqLen == 1) && !computeAllLogits &&
                                 fullOffload && (geom_.architecture == 0) &&
                                 spec.runHead && !spec.fromHidden &&
                                 static_cast<size_t>(pos) == kvPos_ &&
                                 !graphCaptureFailed_;
        if (graphWanted && !graphBuilt_ && !graphCaptureActive_) {
            // The capture body may not call cudaMalloc: a lazy q8k_ growth in
            // launchQGemv (or the int8Gemv Q8_1 scratch) invalidates the
            // capture, which then surfaces much later as "GPU lmhead launch:
            // ... previous error during capture".  Reserve the largest
            // activation both paths can need (the FFN-down input is the widest
            // matrix in a Qwen2-style model) before capture starts.  K-quant
            // models already had the buffers sized; the IQ checkpoints reached
            // their first decode with the scratch still null.
            {
                const uint32_t maxCols = std::max(geom_.hiddenSize,
                                                  geom_.intermediateSize);
                const uint64_t needQ8K =
                        static_cast<uint64_t>((maxCols + 255u) / 256u) *
                        static_cast<uint64_t>(kQ8K_STRIDE);
                const uint64_t needQ81 =
                        static_cast<uint64_t>((geom_.hiddenSize + 31u) / 32u) *
                        static_cast<uint64_t>(kQ8_1_STRIDE);
                const uint64_t need = std::max(needQ8K, needQ81);
                // int8Gemv allocates its own Q8_1 scratch on first use; the
                // IQ path can reach the first decode with it still null, and
                // the capture would invalidate on that cudaMalloc exactly as
                // it did on q8k_.  Reserve it for the widest activation before
                // capture begins.
                ::tinycoder::gpu::int8GemvReserve(maxCols, 1u);
                if (q8k_ == nullptr || q8kBytes_ < need) {
                    if (q8k_ != nullptr) cudaFree(q8k_);
                    q8k_ = nullptr;
                    q8kBytes_ = 0;
                    if (cudaMalloc(&q8k_, need) == cudaSuccess) {
                        q8kBytes_ = need;
                    } else {
                        cudaGetLastError();
                        q8k_ = nullptr;
                    }
                }
            }
            // Build: begin the capture.  The body below runs with
            // graphCaptureActive_=true and records into graph_.
            const char *ge = std::getenv("TINYCODER_GPU_GRAPH");
            const bool gEnable = ge == nullptr || ge[0] == '\0' || ge[0] != '0';
            if (gEnable) {
                if (!captureDecodeGraph(pos)) {
                    graphCaptureFailed_ = true;
                    std::fprintf(stderr,
                                 "[gpu] CUDA-graph decode disabled "
                                 "(capture init failed)\n");
                } else {
                    std::fprintf(stderr,
                                 "[gpu] CUDA-graph decode: capturing "
                                 "(first decode token)\n");
                }
            } else {
                graphCaptureFailed_ = true;
            }
        }
        if (graphWanted && graphBuilt_ && !graphCaptureActive_) {
            // Steady-state replay.
            if (replayDecodeGraph(pos, logitsOut, errMsg)) {
                kvPos_ = static_cast<size_t>(position) + seqLen;
                return true;
            }
            // Replay failure: fall through to the eager path once.
            std::fprintf(stderr, "[gpu] CUDA-graph replay failed: %s\n",
                         errMsg.c_str());
            graphCaptureFailed_ = true;
        }

        // ---- Embedding / host hidden input ----
        if (spec.fromHidden) {
            // Stage 1 starts from the previous stage's hidden state: copy all
            // rows straight into the residual stream and skip the gather.
            cudaError_t he = cudaMemcpyAsync(
                    s.hidden, hiddenIn,
                    static_cast<size_t>(seqLen) * H * sizeof(float),
                    cudaMemcpyHostToDevice, g_stream);
            if (he != cudaSuccess) {
                errMsg = std::string("GPU stage hidden input: ") +
                         cudaGetErrorString(he);
                return false;
            }
        } else {
            uint32_t blocksPerRow = hostBlocksPerRow(embedType_, H);
            const uint8_t *eQ = reinterpret_cast<const uint8_t *>(embedQ_);
            if (embedType_ == kTypeF16) {
                kEmbedF16<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, embedRowBytes_,
                        geom_.vocabSize);
            } else if (embedType_ == kTypeQ5_0) {
                kEmbedDequantSmall32<kTypeQ5_0><<<seqLen, 32, 0, g_stream>>>(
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
            } else if (embedType_ == kTypeIQ3S) {
                kEmbedDequantIQ3S<<<seqLen, 32, 0, g_stream>>>(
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
            } else if (embedType_ == kTypeQ5K) {
                kEmbedDequantQ5K<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            } else {
                kEmbedDequant<<<seqLen, 32, 0, g_stream>>>(
                        eQ, s.tokens, s.hidden, seqLen, H, blocksPerRow,
                        embedRowBytes_, geom_.vocabSize);
            }
        }
        TIMING_TAG("embed queued");

        // ---- Layer loop (only the offloaded prefix) ----
        cudaEvent_t evL0 = nullptr, evL1 = nullptr;
        // LM-head stage events (final RMSNorm + LM-head GEMV + D2H); only used
        // by the per-stage trace.
        cudaEvent_t evLmHeadS = nullptr, evLmHeadE = nullptr,
                    evLmMid = nullptr;
        std::vector<cudaEvent_t> evQKV, evAttn, evFFN;
        // per-matrix decode breakdown: attnO, gate(+up, up to silu),
        // down.  Only meaningful for seqLen == 1 (decode).
        std::vector<cudaEvent_t> evMtxAttnO, evMtxGateUp, evMtxDown;
        // Per-stage device-event trace.  TINYCODER_STAGE_TRACE=1 enables it
        // WITHOUT the verbose path's three cudaStreamSynchronize() per layer
        // (the "[gpu loop] L=.. " prints), which would inflate every measured
        // stage.  With STAGE_TRACE alone the events are recorded back-to-back
        // on the stream and read once after the loop-completion sync, so the
        // reported ms are the true kernel times.
        const bool stageTrace = std::getenv("TINYCODER_STAGE_TRACE") != nullptr;
        // Measurement knob only (see kGraphPadNoop): empty chained nodes per
        // layer, to price a graph node in microseconds.
        const int nodePad = [] {
            const char *e = std::getenv("TINYCODER_NODE_PAD");
            return e != nullptr ? std::atoi(e) : 0;
        }();
        // ---- fused (residual +) RMSNorm + Q8_1 decode path ----------------
        // One launch replaces the residual add and/or RMSNorm PLUS the
        // per-GEMV activation quantize that every int8Gemv issues, and the
        // Q/K/V and gate/up GEMVs then read those Q8_1 blocks directly:
        // 21 -> 15 graph nodes per layer.  The bytes are identical (same
        // partition, same reduction tree, same Q8_1 math -- see
        // kResidualNormQ81), so the token stream is unchanged; what is
        // removed is launches.
        //
        // Gated to the shapes the kernel's thread mapping covers
        // (blockDim 1024, 1024 <= width <= 2048) and away from the Q2_K
        // fused-QKV path, which has its own 40-byte Q8_1 producer and would
        // lose that fold.  TINYCODER_FUSE_NORM_Q81=0 restores the separate
        // launches.
        static const bool fuseNormQ81 = [] {
            const char *e = std::getenv("TINYCODER_FUSE_NORM_Q81");
            return e == nullptr || e[0] == '\0' || e[0] != '0';
        }();
        const bool q2kQkvFold =
                (nGpu > 0) && (layers_[0].attnQ.type == kTypeQ2K) &&
                (layers_[0].attnK.type == kTypeQ2K) &&
                (layers_[0].attnV.type == kTypeQ4K);
        const bool normQ81Path =
                fuseNormQ81 && seqLen == 1 && (geom_.architecture == 0) &&
                H >= 1024u && H <= 2048u && (H & 31u) == 0u && !q2kQkvFold &&
                q8k_ != nullptr &&
                q8kBytes_ >= static_cast<uint64_t>(H / 32u) * 36u;
        // The down projection's residual is absorbed by the following layer's
        // norm; the last GPU layer keeps it inline (nothing follows it before
        // the final norm).
        const bool deferDownResid = normQ81Path;
        const bool traceStages = (g_verbose || stageTrace) && seqLen <= 512 && seqLen >= 1;
        // During graph capture the body must not call ANY host-side CUDA API
        // (cudaEventRecord/cudaStreamSynchronize would be captured or fail);
        // the capture run suppresses the g_verbose event timeline.
        const bool hostEventTrace =
                (g_verbose || stageTrace) && !graphCaptureActive_;
        if (hostEventTrace) {
            cudaEventCreate(&evL0);
            cudaEventCreate(&evL1);
            cudaEventRecord(evL0, g_stream);
        }
        if (traceStages && !graphCaptureActive_) {
            evQKV.resize(nGpu);
            evAttn.resize(nGpu);
            evFFN.resize(nGpu);
            evMtxAttnO.resize(nGpu);
            evMtxGateUp.resize(nGpu);
            evMtxDown.resize(nGpu);
            for (uint32_t i = 0; i < nGpu; ++i) {
                cudaEventCreate(&evQKV[i]);
                cudaEventCreate(&evAttn[i]);
                cudaEventCreate(&evFFN[i]);
                cudaEventCreate(&evMtxAttnO[i]);
                cudaEventCreate(&evMtxGateUp[i]);
                cudaEventCreate(&evMtxDown[i]);
            }
            cudaEventCreate(&evLmHeadS);
            cudaEventCreate(&evLmHeadE);
            cudaEventCreate(&evLmMid);
        }
        for (uint32_t L = 0; L < nGpu; ++L) {
            if (L == 0) TIMING_TAG("layer loop start");
            const DeviceLayer &w = layers_[L];
            // Byte-offset the cache base: kvLayerStride_ bakes in the element
            // size selected at upload (fp16 when kvHalf_); the store/attention
            // kernels are templated on the cache element type and reinterpret
            // this pointer.  kvLayerOffset() maps L to its slot (identity for
            // the dense arch, floor(L/interval) for qwen35/MoE, whose recurrent
            // layers store no K/V).
            void *kvK = static_cast<uint8_t *>(kvK_) + kvLayerOffset(L);
            void *kvV = static_cast<uint8_t *>(kvV_) + kvLayerOffset(L);
            // Set by the fused-QKV branch (bias adds live in the GEMV
            // epilogues there); the seqLen==1 vs prefill split below reads it.
            bool biasesFolded = false;

            // Attention RMSNorm -> s.norm (OUT-OF-PLACE: s.hidden is the
            // residual stream and must survive until the residual add below).
            // Grid = seqLen: the kernel uses ONE BLOCK PER ROW (row ==
            // blockIdx.x), so `(seqLen + 255) / 256` would only normalize the
            // first row for seqLen <= 256.
            // Q8_1 fold for the QKV dp4a path (2026-10-10, plan section 9.26
            // lever 2): the attention rms_norm also emits the Q8_1 activation
            // the fused Q/K dp4a bodies consume (the V float path keeps
            // reading the fp32 row, which the kernel writes as before).
            // TINYCODER_QKV_DP4A=0 / TINYCODER_FUSE_Q81_PROD=0 restore the
            // separate-float path; q8k_ is sized by the combine fold guard
            // below (1920 B for this model's 1536-wide rows).
            bool rms1Q81Fold = false;
            if (normQ81Path) {
                // Residual (the previous layer's ffn_down output, still
                // un-added by design) + RMSNorm + Q8_1 in ONE launch.  The
                // Q/K/V GEMVs below then read these Q8_1 blocks instead of
                // each quantizing the normed row for itself.
                const float *pendingResid =
                        (L > 0 && deferDownResid) ? s.ffnOut : nullptr;
                kResidualNormQ81<<<seqLen, 1024, 1024 * sizeof(float),
                                   g_stream>>>(
                        s.hidden, pendingResid, s.norm, w.rmsNormAttn, q8k_, H,
                        seqLen, 1e-6f);
            } else if (seqLen == 1 && qkvDp4a() && fuseQ81Prod() && H == 1536) {
                const uint64_t needQ =
                        static_cast<uint64_t>(H / 32u) * kQ8_1_STRIDE;
                if (q8k_ != nullptr && q8kBytes_ >= needQ) {
                    kRMSNormRowQ81<<<seqLen, 1024, 1024 * sizeof(float),
                                     g_stream>>>(
                            s.hidden, s.norm, w.rmsNormAttn, q8k_, H, seqLen,
                            1e-6f);
                    rms1Q81Fold = true;
                }
            }
            if (!rms1Q81Fold && !normQ81Path) {
                kRMSNormRow<<<seqLen, 1024, 1024 * sizeof(float), g_stream>>>(
                        s.hidden, s.norm, w.rmsNormAttn, H, seqLen, 1e-6f);
            }

            // Q/K/V projections read the NORMED hidden (s.norm), not the
            // residual stream (s.hidden).
            if (seqLen == 1) {
                // Fused Q+K for the common dense q2_k case: attn_q AND attn_k
                // are both Q2_K against the SAME activation (s.norm).  One
                // launch computes both matrices (4-way block batching, shared
                // x reads), replacing two serial kQGemv launches.  The per-matrix
                // math is byte-identical to the separate kernels.  Only when
                // both types match Q2_K (this model's attn_q/attn_k); the bias
                // adds (below) still apply to both outputs.
                const bool fuseQK = (w.attnQ.type == kTypeQ2K &&
                                     w.attnK.type == kTypeQ2K);
                const uint32_t qRows = w.attnQ.rows;
                const uint32_t kRows = w.attnK.rows;
                // Fused Q+K+V (2026-10-10): one launch for all three matrices
                // when q/k are Q2_K and v is Q4_K (this model).  Replaces
                // fused-QK + the Q8_K quantize + the v GEMV, and folds the
                // three bias adds into the epilogues (bit-exact -- same float
                // add kAddBias performed).  TINYCODER_FUSE_QKV=0 opts out.
                const char *fqkvE = std::getenv("TINYCODER_FUSE_QKV");
                const bool fuseQKV = fuseQK && w.attnV.type == kTypeQ4K &&
                                     (fqkvE == nullptr || fqkvE[0] != '0');
                bool vLaunched = fuseQKV;
                if (fuseQKV) {
                    const uint32_t nQBlocks =
                            (qRows + w.attnV.rows + 7) / 8;
                    kQGemvFusedQKV<<<nQBlocks, dim3(32, 8), 0, g_stream>>>(
                            static_cast<const uint8_t *>(w.attnQ.q),
                            static_cast<const uint8_t *>(w.attnK.q),
                            static_cast<const uint8_t *>(w.attnV.q), s.norm,
                            s.q, s.k, s.v, qRows, kRows, w.attnV.rows,
                            w.attnQ.cols, w.attnQ.rowBytes, w.attnK.rowBytes,
                            w.attnV.rowBytes, w.attnQ.blocksPerRow,
                            w.attnK.blocksPerRow, w.attnV.blocksPerRow,
                            w.attnQBias, w.attnKBias, w.attnVBias,
                            rms1Q81Fold ? q8k_ : nullptr);
                    biasesFolded = true;
                } else if (fuseQK) {
                    // Grid = ceil(qRows/8) warps; K rows are handled only by
                    // warps with row < kRows (kRows == 256 <= qRows == 1536).
                    const uint32_t nQBlocks = (qRows + 7) / 8;
                    kQGemvFusedQK_Q2K<<<nQBlocks, dim3(32, 8), 0, g_stream>>>(
                            static_cast<const uint8_t *>(w.attnQ.q),
                            static_cast<const uint8_t *>(w.attnK.q), s.norm, s.q,
                            s.k, qRows, kRows, w.attnQ.cols, w.attnQ.rowBytes,
                            w.attnK.rowBytes, w.attnQ.blocksPerRow,
                            w.attnK.blocksPerRow);
                } else {
                    // Q/K/V all read the SAME activation row, so when the norm
                    // already emitted its Q8_1 blocks (normQ81Path) each GEMV
                    // runs straight off them: three launches instead of six.
                    // Per-GEMV fallback keeps every other matrix/shape on
                    // launchQGemv.
                    bool qkvQ81 = false;
                    if (normQ81Path) {
                        const bool qo = launchQGemvQ81(
                                w.attnQ.type, w.attnQ.q, q8k_, s.q, w.attnQ.rows,
                                w.attnQ.cols);
                        const bool ko = launchQGemvQ81(
                                w.attnK.type, w.attnK.q, q8k_, s.k, w.attnK.rows,
                                w.attnK.cols);
                        const bool vo = launchQGemvQ81(
                                w.attnV.type, w.attnV.q, q8k_, s.v, w.attnV.rows,
                                w.attnV.cols);
                        qkvQ81 = qo && ko && vo;
                    }
                    if (!qkvQ81) {
                        launchQGemv(w.attnQ.type, w.attnQ.q, s.norm, s.q,
                                    w.attnQ.rows, w.attnQ.cols, w.attnQ.rowBytes,
                                    w.attnQ.blocksPerRow, q8k_, q8kBytes_);
                        launchQGemv(w.attnK.type, w.attnK.q, s.norm, s.k,
                                    w.attnK.rows, w.attnK.cols, w.attnK.rowBytes,
                                    w.attnK.blocksPerRow, q8k_, q8kBytes_);
                        launchQGemv(w.attnV.type, w.attnV.q, s.norm, s.v,
                                    w.attnV.rows, w.attnV.cols,
                                    w.attnV.rowBytes, w.attnV.blocksPerRow, q8k_,
                                    q8kBytes_);
                    }
                    vLaunched = true;
                }
                if (!biasesFolded && !vLaunched) {
                    launchQGemv(w.attnV.type, w.attnV.q, s.norm, s.v,
                                w.attnV.rows, w.attnV.cols, w.attnV.rowBytes,
                                w.attnV.blocksPerRow, q8k_, q8kBytes_);
                }
            } else if (smallBatchGemv &&
                       int8GemvShapeOk(w.attnQ.type, w.attnQ.cols) &&
                       int8GemvShapeOk(w.attnK.type, w.attnK.cols) &&
                       int8GemvShapeOk(w.attnV.type, w.attnV.cols)) {
                // Small verification batch: weight rows are read ONCE for all
                // seqLen rows, straight from the quantized blocks (no fp16
                // twin, no streaming dequant).  Rows are laid out [seqLen][rows].
                if (!int8Gemv(static_cast<int>(w.attnQ.type), w.attnQ.q, s.norm,
                              s.q, seqLen, w.attnQ.rows, w.attnQ.cols,
                              reinterpret_cast<void *>(g_stream)) ||
                    !int8Gemv(static_cast<int>(w.attnK.type), w.attnK.q, s.norm,
                              s.k, seqLen, w.attnK.rows, w.attnK.cols,
                              reinterpret_cast<void *>(g_stream)) ||
                    !int8Gemv(static_cast<int>(w.attnV.type), w.attnV.q, s.norm,
                              s.v, seqLen, w.attnV.rows, w.attnV.cols,
                              reinterpret_cast<void *>(g_stream))) {
                    errMsg = "small-batch QKV gemv failed";
                    return false;
                }
            } else {
                // int8 tensor-core Q/K/V: use it for the shapes the per-shape
                // preference table says int8 wins.  Qwen3's 5120x5120 and
                // 1024x5120 Q4_K projections are unlisted and prefer int8;
                // the fp16-faster table (Qwen2.5 7B/1.5B, Ornith) and the
                // types with no int8 kernel still take the cuBLAS branch below.
                static const bool iqGemmQkv = [] {
                    const char *e = std::getenv("TINYCODER_IQ_GEMM");
                    return e == nullptr || e[0] != '0';
                }();
                bool qkv8 = false;
                if (iqGemmQkv && seqLen >= 8 &&
                    int8GemmTypeUsable(w.attnQ.type) &&
                    int8GemmTypeUsable(w.attnK.type) &&
                    int8GemmTypeUsable(w.attnV.type) &&
                    int8GemmPreferred(w.attnQ.type, w.attnQ.rows, w.attnQ.cols) &&
                    int8GemmPreferred(w.attnK.type, w.attnK.rows, w.attnK.cols) &&
                    int8GemmPreferred(w.attnV.type, w.attnV.rows, w.attnV.cols)) {
                    qkv8 = int8Gemm(static_cast<int>(w.attnQ.type), w.attnQ.q,
                                    s.norm, s.q, seqLen, w.attnQ.rows,
                                    w.attnQ.cols, w.attnQ.blocksPerRow,
                                    reinterpret_cast<void *>(g_stream)) &&
                           int8Gemm(static_cast<int>(w.attnK.type), w.attnK.q,
                                    s.norm, s.k, seqLen, w.attnK.rows,
                                    w.attnK.cols, w.attnK.blocksPerRow,
                                    reinterpret_cast<void *>(g_stream)) &&
                           int8Gemm(static_cast<int>(w.attnV.type), w.attnV.q,
                                    s.norm, s.v, seqLen, w.attnV.rows,
                                    w.attnV.cols, w.attnV.blocksPerRow,
                                    reinterpret_cast<void *>(g_stream));
                }
                logGemmPathSel("attnQ", w.attnQ.type, w.attnQ.rows,
                               w.attnQ.cols, qkv8,
                               w.attnQ.f16Twin != nullptr, seqLen);
                logGemmPathSel("attnK", w.attnK.type, w.attnK.rows,
                               w.attnK.cols, qkv8,
                               w.attnK.f16Twin != nullptr, seqLen);
                logGemmPathSel("attnV", w.attnV.type, w.attnV.rows,
                               w.attnV.cols, qkv8,
                               w.attnV.f16Twin != nullptr, seqLen);
                if (!qkv8) {
                    // cuBLAS fp16 GEMM (batch): cublasGemmEx tensor-op requires BOTH
                    // A and B in fp16 (fp32 x fp16 returns CUBLAS_STATUS_NOT_SUPPORTED),
                    // so keep an fp16 twin of the RMSNorm'd hidden here.
                    kF32ToF16<<<(seqLen * H + 511) / 512, 256, 0, g_stream>>>(
                            s.norm, reinterpret_cast<__half2 *>(s.hiddenF16),
                            (seqLen * H) / 2);
                    // out[seqLen][rows] = x[seqLen][cols] @ W[rows][cols]^T
                    // CUBLAS is column-major: put W in the A slot (op=T gives
                    // W^T) and x in the B slot (op=N), with C sized [rows][seqLen]
                    // in column-major order == the row-major [seqLen][rows] output
                    // buffer.  (The old transposed parameterization -- m=seqLen,
                    // n=rows, ldc=seqLen -- wrote element (i,j) at flat[i+j*seqLen]
                    // instead of flat[i*rows+j], scrambling every matrix output
                    // whenever seqLen > 1.  Decode (seqLen==1) was unaffected,
                    // which is why single-token generation looked sane while the
                    // 40-token prefill produced NaN.)
                    auto gemmXWt = [&](float *out, const void *x, const void *wF16,
                                       uint32_t rows, uint32_t cols) -> bool {
                        // computeType CUDA_R_32F requires alpha/beta as float*.
                        // (Passing __half* made cuBLAS read the half 1.0/0.0 bits
                        // plus the adjacent half as one float -- effectively a
                        // tiny alpha that underflowed the prefill GEMM results.)
                        float alpha = 1.0f, beta = 0.0f;
                        cublasStatus_t st = cublasGemmEx(
                                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                static_cast<int>(rows), static_cast<int>(seqLen),
                                static_cast<int>(cols), &alpha, wF16, CUDA_R_16F,
                                static_cast<int>(cols), x, CUDA_R_16F,
                                static_cast<int>(cols), &beta, out, CUDA_R_32F,
                                static_cast<int>(rows), CUDA_R_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        return st == CUBLAS_STATUS_SUCCESS;
                    };
                    // Stream each weight matrix's fp16 form on-device (no persistent
                    // twins).  Q/K/V share the hiddenF16 X buffer; the three GEMMs
                    // each re-dequant its own matrix into wF16_.
                    void *wF = nullptr;
                    if (!dequantMatrixF16(w.attnQ, &wF, errMsg) ||
                        !gemmXWt(s.q, s.hiddenF16, wF, w.attnQ.rows, w.attnQ.cols) ||
                        !dequantMatrixF16(w.attnK, &wF, errMsg) ||
                        !gemmXWt(s.k, s.hiddenF16, wF, w.attnK.rows, w.attnK.cols) ||
                        !dequantMatrixF16(w.attnV, &wF, errMsg) ||
                        !gemmXWt(s.v, s.hiddenF16, wF, w.attnV.rows, w.attnV.cols)) {
                        errMsg = errMsg.empty() ? "cublasGemmEx Q/K/V failed" : errMsg;
                        return false;
                    }
                    if (g_verbose && !graphCaptureActive_) {
                        cudaError_t e = cudaStreamSynchronize(g_stream);
                        std::fprintf(stderr, "[gpu loop] L=%u QKV: %s\n", L,
                                     e == cudaSuccess ? "ok"
                                                      : cudaGetErrorString(e));
                    }
                }
            }

            // Biases (Qwen2): bias is ONE row (qLen/kvLen floats) broadcast
            // across every token — kAddBias, never kAddResidual (which would
            // index the bias array up to seqLen*biasLen and overread it).
            if (!biasesFolded &&
                (w.attnQBias || w.attnKBias || w.attnVBias)) {
                kAddBias3<<<seqLen, 256, 0, g_stream>>>(
                        s.q, w.attnQBias, s.k, w.attnKBias, s.v, w.attnVBias,
                        seqLen, qLen, kvLen);
            }
            // Qwen3 dense: per-head RMSNorm on Q and K before RoPE.  The
            // existing kRMSNormRow already implements exactly this (n =
            // headDim, rows = seqLen*heads, the shared head weight); qwen2 has
            // null pointers and skips it.
            if (w.attnQNorm != nullptr && w.attnKNorm != nullptr) {
                // One warp per head row: headDim=128 is 32 float4 loads, one
                // per lane.  A 32-thread block keeps all lanes busy; the
                // kernel's block-wide reduction handles nw=1.
                kRMSNormRow<<<seqLen * nHeads, 32, 32 * sizeof(float),
                              g_stream>>>(s.q, s.q, w.attnQNorm, hd,
                                          seqLen * nHeads, geom_.rmsEps);
                kRMSNormRow<<<seqLen * nKV, 32, 32 * sizeof(float),
                              g_stream>>>(s.k, s.k, w.attnKNorm, hd,
                                          seqLen * nKV, geom_.rmsEps);
            }
            if (traceStages && !graphCaptureActive_) {
                cudaEventRecord(evQKV[L], g_stream);
            }

            // RoPE(Q) + store K/V (K rotation fused).  During graph capture
            // the kernels read pos from the device scalar graphPos_ (frozen
            // pointer; value refreshed per replay); eagerly they take pos's
            // value as an argument (capture forbids freeze-framing host
            // values that change every token).  The store + attention kernels
            // are templated on the cache element type (fp16 via TINYCODER_KV16).
            // TINYCODER_FUSE_ROPE_KV=0 restores the separate RoPE(Q) and
            // store-K/V launches.  Fused: one kernel rotates Q AND stores
            // K(rotated)/V, deleting one graph node per layer (28 on this
            // model, ~0.83 us each).  Decode-only: gated to seqLen == 1 so
            // the prefill path is byte-for-byte the code it was.  Both halves
            // are the same per-element math on disjoint buffers, so the
            // result is bit-identical (no reduction is reordered).
            const char *rkE = std::getenv("TINYCODER_FUSE_ROPE_KV");
            const bool fuseRopeKV =
                    (seqLen == 1) && (rkE == nullptr || rkE[0] == '\0' || rkE[0] != '0');
            if (!fuseRopeKV && graphCaptureActive_) {
                kRoPEQPos<<<seqLen, 128, 0, g_stream>>>(
                        s.q, ropeCos_, ropeSin_, seqLen, nHeads, hd, graphPos_);
            } else if (!fuseRopeKV) {
                kRoPEQ<<<seqLen, 128, 0, g_stream>>>(s.q, ropeCos_, ropeSin_, seqLen,
                                                     nHeads, hd, pos);
            }

            // Flash attention (warp per token-head).  Compile-time headDim
            // so the accumulators live in registers; grid.y covers exactly
            // nHeads warps (no redundant warps).
            float invSqrt = 1.0f / std::sqrt(static_cast<float>(hd));
            dim3 blk(32, 4);
            // ---- Materialised prefill attention (cuBLAS fp16 QK^T / PV) ----
            // The warp-per-token kernel does the two attention GEMMs on the FMA
            // pipe at ~1.8 TFLOPS; the tensor cores do them at 35-54.  This
            // path converts Q/K/V to fp16, computes the scores with a cuBLAS
            // GEMM per q-head, softmaxes them with kAttnSoftmaxCausal, and
            // multiplies by V with a second GEMM.
            //
            // Guards, all of them necessary:
            //   architecture 0 / HD 128  -- the shape family this was measured
            //     on (7B and 1.5B qwen2); qwen35 keeps its own kernel
            //   seqLen in [2, attnGemmCap] -- the score matrix is seqLen^2 PER
            //     HEAD, so the buffers are only allocated up to the cap
            //   pos == 0 -- the fp16 K/V twin is built from the rows just
            //     stored ([0, seqLen)); a continued prefill would need the whole
            //     history converted, so it keeps the warp kernel
            //   !kvHalf_ -- this path's conversion assumes the fp32 cache
            // TINYCODER_PREFILL_ATTN_GEMM=0 restores the warp kernel.
            static const bool attnGemmEnv = [] {
                const char *e = std::getenv("TINYCODER_PREFILL_ATTN_GEMM");
                return e == nullptr || e[0] == '\0' || e[0] != '0';
            }();
            const bool attnGemmPath =
                    attnGemmEnv && (geom_.architecture == 0) && (hd == 128) &&
                    seqLen > 1 && pos == 0 && !kvHalf_ &&
                    !graphCaptureActive_ && scratch_.attnScores != nullptr &&
                    scratch_.attnP16 != nullptr && scratch_.attnQ16 != nullptr &&
                    scratch_.attnKV16 != nullptr &&
                    seqLen <= scratch_.attnGemmCap && (nKV > 0) &&
                    (nHeads % nKV == 0);
            // Split-KV attention: dense qwen2 decode AND small verification
            // batches.  The one-warp-per-head kernel leaves 56/68 SMs idle and
            // costs a hard O(cachePos) wall; the split kernel tiles the KV
            // range so every SM stays busy.  Up to kAttnSplitMaxSeq rows
            // (speculative decoding's verification forward) are covered by the
            // partials allocated in GPUComputeUpload.cu; a longer batch takes
            // the serial warp kernel (correct, just slower).  CUDA-graph
            // capture only ever records seqLen == 1.  TINYCODER_ATTN_SPLIT=0
            // restores the eager kernel.
            const char *asEnv = std::getenv("TINYCODER_ATTN_SPLIT");
            const bool splitAttn =
                    seqLen >= 1 && seqLen <= kAttnSplitMaxSeq &&
                    (geom_.architecture == 0) &&
                    (asEnv == nullptr || asEnv[0] == '\0' || asEnv[0] != '0') &&
                    attnPartialAcc_ != nullptr && attnChunks_ > 1;
            // Producer Q8_1 fold (2026-10-10, plan section 9.26 lever 1): the
            // combine W4 epilogue writes the attnO-input Q8_1 blocks straight
            // into q8k_ (shared with the GLU/down activations), deleting the
            // 48-block kQuantizeQ8_1 launch (2.5 us/layer).  TINYCODER_FUSE_Q81_PROD=0
            // or TINYCODER_ATTN_COMBINE4=0 restore the separate launch; the
            // allocation never happens during graph capture (the eager first
            // token sizes q8k_ and the guard then simply passes).
            uint8_t *combineQ81 = nullptr;
            if (seqLen == 1 && fuseQ81Prod() && attnCombine4()) {
                const uint64_t needA =
                        static_cast<uint64_t>(w.attnO.blocksPerRow) * 8u *
                        kQ8_1_STRIDE;
                if (q8k_ != nullptr && q8kBytes_ >= needA) {
                    combineQ81 = q8k_;
                } else if (!graphCaptureActive_) {
                    if (q8k_) cudaFree(q8k_);
                    q8k_ = nullptr;
                    q8kBytes_ = 0;
                    cudaError_t e = cudaMalloc(&q8k_, needA);
                    if (e == cudaSuccess) {
                        q8kBytes_ = needA;
                        combineQ81 = q8k_;
                    }
                } else if (q8k_ != nullptr) {
                    combineQ81 = q8k_;// stale-size buffer still >= attnO need
                }
            }
#define TC_KV_RUN(KVT)                                                        \
    do {                                                                      \
        KVT *kK = static_cast<KVT *>(kvK);                                    \
        KVT *kV = static_cast<KVT *>(kvV);                                    \
        if (graphCaptureActive_) {                                            \
            if (fuseRopeKV) {                                                 \
                kRoPEQStoreKVPos<KVT><<<seqLen, 256, 0, g_stream>>>(          \
                        s.q, s.k, s.v, kK, kV, seqLen, nHeads, nKV, hd,       \
                        graphPos_, ropeCos_, ropeSin_);                       \
            } else {                                                          \
                kStoreKVRopePos<KVT><<<seqLen, 256, 0, g_stream>>>(           \
                        s.k, s.v, kK, kV, seqLen, nKV, hd, graphPos_,         \
                        ropeCos_, ropeSin_);                                  \
            }                                                                 \
        } else {                                                              \
            if (fuseRopeKV) {                                                 \
                kRoPEQStoreKV<KVT><<<seqLen, 256, 0, g_stream>>>(             \
                        s.q, s.k, s.v, kK, kV, seqLen, nHeads, nKV, hd, pos,  \
                        pos, ropeCos_, ropeSin_);                             \
            } else {                                                          \
                kStoreKVRope<KVT><<<seqLen, 256, 0, g_stream>>>(              \
                        s.k, s.v, kK, kV, seqLen, nKV, hd, pos, pos,          \
                        ropeCos_, ropeSin_);                                  \
            }                                                                 \
        }                                                                     \
        if (splitAttn) {                                                      \
            launchDecodeAttentionSplit(                                       \
                    s.q, kvK, kvV, s.attnOut, attnPartialAcc_, attnPartialM_, \
                    attnPartialL_, seqLen, nHeads, nKV, hd, pos,              \
                    graphCaptureActive_, graphPos_, attnChunks_, attnChunk_,  \
                    invSqrt, kvHalf_, combineQ81);                            \
        } else if (graphCaptureActive_) {                                     \
            if (hd == 128)                                                    \
                kWarpAttention<128, KVT><<<dim3(seqLen, (nHeads + 3) / 4),    \
                                           blk, 0, g_stream>>>(               \
                        s.q, kK, kV, s.attnOut, seqLen, nHeads, nKV, pos,     \
                        invSqrt);                                             \
            else if (hd == 64)                                                \
                kWarpAttentionPos<64, KVT><<<dim3(seqLen, (nHeads + 3) / 4),  \
                                             blk, 0, g_stream>>>(             \
                        s.q, kK, kV, s.attnOut, seqLen, nHeads, nKV,          \
                        graphPos_, invSqrt);                                  \
            else                                                              \
                kWarpAttentionPos<32, KVT><<<dim3(seqLen, (nHeads + 3) / 4),  \
                                             blk, 0, g_stream>>>(             \
                        s.q, kK, kV, s.attnOut, seqLen, nHeads, nKV,          \
                        graphPos_, invSqrt);                                  \
        } else {                                                              \
            if (hd == 128)                                                    \
                kWarpAttention<128, KVT><<<dim3(seqLen, (nHeads + 3) / 4),    \
                                           blk, 0, g_stream>>>(               \
                        s.q, kK, kV, s.attnOut, seqLen, nHeads, nKV, pos,     \
                        invSqrt);                                             \
            else if (hd == 64)                                                \
                kWarpAttention<64, KVT><<<dim3(seqLen, (nHeads + 3) / 4),     \
                                          blk, 0, g_stream>>>(                \
                        s.q, kK, kV, s.attnOut, seqLen, nHeads, nKV, pos,     \
                        invSqrt);                                             \
            else                                                              \
                kWarpAttention<32, KVT><<<dim3(seqLen, (nHeads + 3) / 4),     \
                                          blk, 0, g_stream>>>(                \
                        s.q, kK, kV, s.attnOut, seqLen, nHeads, nKV, pos,     \
                        invSqrt);                                             \
        }                                                                     \
    } while (0)
            if (attnGemmPath) {
                // RoPE(Q) + store K/V into the fp32 cache -- the same kernels
                // TC_KV_RUN runs before its attention launch.
                {
                    float *kF = static_cast<float *>(kvK);
                    float *vF = static_cast<float *>(kvV);
                    if (fuseRopeKV) {
                        kRoPEQStoreKV<float><<<seqLen, 256, 0, g_stream>>>(
                                s.q, s.k, s.v, kF, vF, seqLen, nHeads, nKV, hd,
                                pos, pos, ropeCos_, ropeSin_);
                    } else {
                        kStoreKVRope<float><<<seqLen, 256, 0, g_stream>>>(
                                s.k, s.v, kF, vF, seqLen, nKV, hd, pos, pos,
                                ropeCos_, ropeSin_);
                    }
                    // fp16 twins of Q and of the KV rows just stored.
                    // Block count follows kF32ToF16's other callers: one
                    // 256-thread block per 512 ELEMENTS, i.e. one pair per
                    // thread (blocks = elements/512, not pairs/512).
                    const uint32_t qElems = seqLen * qLen;
                    kF32ToF16<<<(qElems + 511u) / 512u, 256, 0, g_stream>>>(
                            s.q,
                            reinterpret_cast<__half2 *>(scratch_.attnQ16),
                            qElems / 2u);
                    const uint32_t nRows = pos + seqLen;// pos==0: rows [0,seqLen)
                    const uint32_t kvElems = nRows * kvLen;
                    __half *k16 = reinterpret_cast<__half *>(scratch_.attnKV16);
                    __half *v16 = k16 + static_cast<uint64_t>(scratch_.attnGemmCap) * kvLen;
                    kF32ToF16<<<(kvElems + 511u) / 512u, 256, 0, g_stream>>>(
                            kF, reinterpret_cast<__half2 *>(k16), kvElems / 2u);
                    kF32ToF16<<<(kvElems + 511u) / 512u, 256, 0, g_stream>>>(
                            vF, reinterpret_cast<__half2 *>(v16), kvElems / 2u);
                }
                // scores[h][t][k] = scale * (K_h . Q_h^T), computed as a
                // strided-batched GEMM per KV-head group: A = K_h (same for
                // every head of the group -> stride 0), B = Q_h.
                const uint32_t gw = nHeads / nKV;
                const uint32_t s2 = seqLen * seqLen;
                __half *q16 = reinterpret_cast<__half *>(scratch_.attnQ16);
                __half *k16 = reinterpret_cast<__half *>(scratch_.attnKV16);
                __half *v16 = k16 + static_cast<uint64_t>(scratch_.attnGemmCap) * kvLen;
                cublasSetStream(g_cublas, g_stream);
                const float geAlpha = 1.0f, geBeta = 0.0f;
                // One batched GEMM per KV-head group (batch = gw Q heads,
                // A = the shared K_g with stride 0) instead of one GEMM per
                // Q head: 8 launches for 40 heads on qwen3.  The per-head
                // GEMMs are small (512x512x128), so the per-call cuBLAS
                // launch path was a large part of the 30 ms prefill attention
                // stage.  The math and the C layout (head-major scores) are
                // unchanged.  A pointer-batched single call for all 40 heads
                // was tried and fell back to a non-tensor-core algorithm
                // (pp512 1553 -> 22 tok/s); keep the strided groups.
                for (uint32_t g = 0; g < nKV; ++g) {
                    cublasStatus_t st = cublasGemmStridedBatchedEx(
                            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            static_cast<int>(seqLen), static_cast<int>(seqLen),
                            static_cast<int>(hd), &geAlpha,
                            k16 + static_cast<uint64_t>(g) * hd, CUDA_R_16F,
                            static_cast<int>(kvLen), 0LL,
                            q16 + static_cast<uint64_t>(g * gw) * hd, CUDA_R_16F,
                            static_cast<int>(qLen), static_cast<long long>(hd),
                            &geBeta,
                            scratch_.attnScores +
                                    static_cast<uint64_t>(g * gw) * s2,
                            CUDA_R_32F, static_cast<int>(seqLen),
                            static_cast<long long>(s2), static_cast<int>(gw),
                            CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        errMsg = "attn prefill QK^T gemm failed";
                        return false;
                    }
                }
                kAttnSoftmaxCausal<<<dim3(seqLen, nHeads), 128, 0, g_stream>>>(
                        scratch_.attnScores,
                        reinterpret_cast<__half *>(scratch_.attnP16), seqLen,
                        s2, pos, invSqrt);
                // out[h][t][d] = sum_k P[h][t][k] V_h[k][d]: A = V_h
                // (stride 0 again), B = P_h, C = attnOut with the head stride.
                for (uint32_t g = 0; g < nKV; ++g) {
                    cublasStatus_t st = cublasGemmStridedBatchedEx(
                            g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            static_cast<int>(hd), static_cast<int>(seqLen),
                            static_cast<int>(seqLen), &geAlpha,
                            v16 + static_cast<uint64_t>(g) * hd, CUDA_R_16F,
                            static_cast<int>(kvLen), 0LL,
                            reinterpret_cast<__half *>(scratch_.attnP16) +
                                    static_cast<uint64_t>(g * gw) * s2,
                            CUDA_R_16F, static_cast<int>(seqLen),
                            static_cast<long long>(s2), &geBeta,
                            s.attnOut + static_cast<uint64_t>(g * gw) * hd,
                            CUDA_R_32F, static_cast<int>(qLen),
                            static_cast<long long>(hd), static_cast<int>(gw),
                            CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        errMsg = "attn prefill PV gemm failed";
                        return false;
                    }
                }
            } else if (kvHalf_)
                TC_KV_RUN(__half);
            else
                TC_KV_RUN(float);
#undef TC_KV_RUN
            if (g_verbose && !graphCaptureActive_) {
                cudaError_t e = cudaStreamSynchronize(g_stream);
                std::fprintf(stderr, "[gpu loop] L=%u kv+attn: %s\n", L,
                             e == cudaSuccess ? "ok"
                                              : cudaGetErrorString(e));
            }
            if (traceStages && !graphCaptureActive_) {
                cudaEventRecord(evAttn[L], g_stream);
            }

            // attnO projection + residual
            if (traceStages && !graphCaptureActive_) {
                cudaEventRecord(evMtxAttnO[L], g_stream);
            }
            // Fused attnO+residual (2026-10-09, TINYCODER_FUSE_ATTNO_RESID,
            // DEFAULT ON): fold kAddResidual into the attnO GEMV epilogue and
            // delete the separate residual launch.  Decode-only, Q2_K
            // (w.attnO.type), fp32 activation.  Falls back cleanly.
            // MEASURED (interleaved, 8 reps, n-gen 16): eager 167.33 vs 166.22
            // (+0.67 %, 5/5 rounds), graph-on 166.11 vs 164.65 (+0.89 %,
            // 5/5 rounds); parity byte-identical (eager + graph).
            // TINYCODER_FUSE_ATTNO_RESID=0 opts out.
            bool attnOResidFused = false;
            if (seqLen == 1) {
                const char *ar = std::getenv("TINYCODER_FUSE_ATTNO_RESID");
                if ((ar == nullptr || std::atoi(ar) != 0) && !normQ81Path) {
                    attnOResidFused = launchQGemvResid(
                            w.attnO.type, w.attnO.q, s.attnOut, s.attnProj,
                            s.hidden, w.attnO.rows, w.attnO.cols,
                            w.attnO.rowBytes, w.attnO.blocksPerRow, true,
                            q8k_, q8kBytes_, combineQ81);
                }
                if (!attnOResidFused) {
                    launchQGemv(w.attnO.type, w.attnO.q, s.attnOut, s.attnProj,
                                w.attnO.rows, w.attnO.cols, w.attnO.rowBytes,
                                w.attnO.blocksPerRow, q8k_, q8kBytes_);
                }
            } else if (smallBatchGemv &&
                       int8GemvShapeOk(w.attnO.type, w.attnO.cols)) {
                if (!int8Gemv(static_cast<int>(w.attnO.type), w.attnO.q,
                              s.attnOut, s.attnProj, seqLen, w.attnO.rows,
                              w.attnO.cols,
                              reinterpret_cast<void *>(g_stream))) {
                    errMsg = "small-batch attnO gemv failed";
                    return false;
                }
            } else {
                // int8 tensor-core route for attnO (3,584 x 3,584).
                static const bool iqGemmO = [] {
                    const char *e = std::getenv("TINYCODER_IQ_GEMM");
                    return e == nullptr || e[0] != '0';
                }();
                // Per-shape path selection: int8GemmPreferred() answers false
                // for the shapes where int8_gemm_probe --compare measured the
                // cuBLAS fp16 route to be faster (see GemmDispatch.cu for the
                // table).  The fp16 route REQUIRES the twin: without one it
                // dequantizes 25 MB on every call, and on the Orin Nano that
                // cost more than the int8 GEMM it replaced -- measured there
                // 2026-12-02: 339.3 tok/s with streaming dequant against 345.2
                // with int8 (~0.9 ms per layer).  So an untwinned attnO stays on
                // int8; the twin keep-alive is what makes fp16 worth it.
                const bool oFp16Faster =
                        w.attnO.f16Twin != nullptr &&
                        !int8GemmPreferred(static_cast<uint32_t>(w.attnO.type),
                                           w.attnO.rows, w.attnO.cols);
                const bool oInt8 =
                        iqGemmO && (qLen & 511) == 0 && !oFp16Faster &&
                        int8Gemm(static_cast<int>(w.attnO.type), w.attnO.q,
                                 s.attnOut, s.attnProj, seqLen, w.attnO.rows,
                                 w.attnO.cols, w.attnO.blocksPerRow,
                                 reinterpret_cast<void *>(g_stream));
                logGemmPathSel("attnO", w.attnO.type, w.attnO.rows, w.attnO.cols,
                               oInt8, w.attnO.f16Twin != nullptr, seqLen);
                if (oInt8) {
                } else {
                    // attnOut is the fp32 attention result; make an fp16 twin for
                    // the fp16 tensor-core GEMM.
                    kF32ToF16<<<(seqLen * qLen + 511) / 512, 256, 0, g_stream>>>(
                            s.attnOut, reinterpret_cast<__half2 *>(s.attnOutF16),
                            (seqLen * qLen) / 2);
                    // CUDA_R_32F compute type -> alpha/beta must be float*.
                    float alpha = 1.0f, beta = 0.0f;
                    void *wF = nullptr;
                    if (!dequantMatrixF16(w.attnO, &wF, errMsg)) return false;
                    // attnProj[seqLen][rows] = attnOut[seqLen][cols] @ W[rows][cols]^T
                    // (see the Q/K/V gemmXWt comment: CUBLAS column-major requires
                    // W in the A slot, x in B, ldc=rows).
                    cublasStatus_t st = cublasGemmEx(
                            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            static_cast<int>(w.attnO.rows), static_cast<int>(seqLen),
                            static_cast<int>(w.attnO.cols), &alpha, wF, CUDA_R_16F,
                            static_cast<int>(w.attnO.cols), s.attnOutF16, CUDA_R_16F,
                            static_cast<int>(w.attnO.cols), &beta, s.attnProj, CUDA_R_32F,
                            static_cast<int>(w.attnO.rows), CUDA_R_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        errMsg = "cublasGemmEx attnO failed";
                        return false;
                    }
                }
            }
            if (!attnOResidFused && !normQ81Path) {
                // With normQ81Path the FFN norm below folds this residual
                // (kResidualNormQ81 takes s.attnProj as its `add` operand), so
                // adding it here as well would double it.
                kAddResidual<<<(seqLen * H + 255) / 256, 256, 0, g_stream>>>(
                        s.hidden, s.attnProj, seqLen * H);
            }

            // Persistent fused FFN mega-kernel (idea #21/A, DEFAULT OFF):
            // when enabled for a Q2_K gate/up + Q3_K down FFN, the whole FFN
            // sub-block (RMSNorm + gate + up + silu + down + residual) runs in
            // ONE grid-barrier-sequenced launch (see kFfnPersistentLayer).  The
            // default 6-launch body is wrapped in ffnDefault() and used
            // otherwise; both compute the same value class.
            const char *ffnPersE = std::getenv("TINYCODER_FUSE_FFN_PERSIST");
            const bool ffnPersist =
                    (ffnPersE != nullptr && std::atoi(ffnPersE) != 0) &&
                    (seqLen == 1) && (w.ffnGate.type == kTypeQ2K) &&
                    (w.ffnUp.type == kTypeQ2K) &&
                    (w.ffnDown.type == kTypeQ3K) &&
                    (w.ffnGate.cols == w.ffnGate.blocksPerRow * 256u) &&
                    (w.ffnDown.cols == w.ffnDown.blocksPerRow * 256u) &&
                    (w.ffnDown.rows == H);
            auto ffnDefault = [&]() -> bool {
                // FFN RMSNorm -> s.norm (OUT-OF-PLACE, one block per row).
                // Q8_1 fold (2026-10-10, plan section 9.26 lever 1): on the
                // dense decode (seqLen==1, H==1536) the block also emits the
                // Q8_1 activation blocks the GLU GEMV consumes, deleting the
                // 48-block kQuantizeQ8_1 launch (2.5 us/layer).  Bit-identical
                // bytes (same math over the same float values).
                bool rmsQ81Fold = false;
                if (normQ81Path) {
                    // residual (the attnO projection, still un-added) + RMSNorm
                    // + Q8_1 in one launch; the fused gate/up GEMV below reads
                    // those blocks instead of quantizing s.norm itself.
                    kResidualNormQ81<<<seqLen, 1024, 1024 * sizeof(float),
                                       g_stream>>>(
                            s.hidden, s.attnProj, s.norm, w.rmsNormFFN, q8k_, H,
                            seqLen, 1e-6f);
                } else if (seqLen == 1 && fuseQ81Prod() && H == 1536) {
                    const uint64_t needG =
                            static_cast<uint64_t>(H / 32u) * kQ8_1_STRIDE;
                    if (q8k_ != nullptr && q8kBytes_ >= needG) {
                        kRMSNormRowQ81<<<seqLen, 1024, 1024 * sizeof(float),
                                         g_stream>>>(
                                s.hidden, s.norm, w.rmsNormFFN, q8k_, H, seqLen,
                                1e-6f);
                        rmsQ81Fold = true;
                    }
                }
                if (!rmsQ81Fold && !normQ81Path) {
                    kRMSNormRow<<<seqLen, 1024, 1024 * sizeof(float),
                                  g_stream>>>(
                            s.hidden, s.norm, w.rmsNormFFN, H, seqLen, 1e-6f);
                }

                // gate / up + SwiGLU: inputs are the FFN RMSNorm'd vector (s.norm).
                if (traceStages && !graphCaptureActive_) {
                    cudaEventRecord(evMtxGateUp[L], g_stream);
                }
                // FUSED gate+up+silu (2026-09-28): when gate/up share the same
                // quant type (guaranteed for the dense Qwen2 FFN gate/up) and
                // it is one of the fused-supported types, ONE launch computes
                // both row dots (sharing the activation read / Q8_K quantize)
                // and writes silu(gate)*up into s.gate -- the same product the
                // three separate launches produced. The raw up values (s.up)
                // are then dead. A/B gate (2026-09-30,
                // TINYCODER_FUSE_GU_Q2K=n): the ORIGINAL float-dequant fused GU
                // path (=1) measured as a tg8 REGRESSION on both 2026-09-29
                // (see README GPU Comparison) and this session (fused ~149 vs
                // separate ~166 tg8 steady-state) -- it kept the ALU-heavy
                // float dequant per matrix. Interleaved A/B (5 rounds,
                // tg128@pp512): 193.2-194.0 -> 210.9-211.8 tok/s, +9.1..9.5 %,
                // 5/5 wins, 4/4 prompt parity. DEFAULT = 2 (dp4a fused GLU); =1
                // legacy float fused path; =0 separate per-matrix launches (the
                // old default).
                const char *fg = std::getenv("TINYCODER_FUSE_GU_Q2K");
                const int fuseGUQ2KMode = (fg != nullptr) ? std::atoi(fg) : 2;
                const bool fuseGUQ2K = fuseGUQ2KMode != 0;
                const bool fuseGU = (seqLen == 1) &&
                                    (w.ffnGate.type == w.ffnUp.type) &&
                                    ((w.ffnGate.type == kTypeQ2K && fuseGUQ2K) ||
                                     w.ffnGate.type == kTypeIQ2XS ||
                                     w.ffnGate.type == kTypeIQ2S ||
                                     w.ffnGate.type == kTypeIQ3_XXS ||
                                     w.ffnGate.type == kTypeIQ3S);
                // fp16/Tensor-Core decode FFN (2026-09-30, lever-2 A/B,
                // TINYCODER_TC_FFN=1, DEFAULT OFF): reuse the persistent prefill
                // fp16 twins for decode-time cublasGemmEx GEMVs (m=1).  The twin
                // reads ~6x the compact weight bytes (2 B/elem vs ~0.33 for Q2_K),
                // so this is EXPECTED to lose to the compact-stream 4xW path --
                // included as a measured A/B, see README campaign notes.
                // Decode-only (seqLen==1); prefill keeps the batched cuBLAS
                // path (n=seqLen) so the m=1 shape is never applied to batches.
                const char *tc = std::getenv("TINYCODER_TC_FFN");
                const bool tcFFN = (seqLen == 1) &&
                                   (tc != nullptr && std::atoi(tc) != 0) &&
                                   (w.ffnGate.f16Twin != nullptr) &&
                                   (w.ffnUp.f16Twin != nullptr);
                if (tcFFN) {
                    kF32ToF16<<<(H + 511) / 512, 256, 0, g_stream>>>(
                            s.norm, reinterpret_cast<__half2 *>(s.hiddenF16),
                            H / 2);
                    float alpha = 1.0f, beta = 0.0f;
                    void *wF = nullptr;
                    if (!dequantMatrixF16(w.ffnGate, &wF, errMsg)) return false;
                    // gate[1][rows] = norm[1][cols] @ W[rows][cols]^T (m=1:
                    // W in A slot op=T, x in B slot op=N -- see the gemmXWt
                    // comment for the column-major layout).
                    cublasStatus_t st = cublasGemmEx(
                            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            static_cast<int>(w.ffnGate.rows), 1,
                            static_cast<int>(w.ffnGate.cols), &alpha, wF,
                            CUDA_R_16F, static_cast<int>(w.ffnGate.cols),
                            s.hiddenF16, CUDA_R_16F,
                            static_cast<int>(w.ffnGate.cols), &beta, s.gate,
                            CUDA_R_32F, static_cast<int>(w.ffnGate.rows),
                            CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (!dequantMatrixF16(w.ffnUp, &wF, errMsg)) return false;
                    cublasStatus_t st2 = cublasGemmEx(
                            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            static_cast<int>(w.ffnUp.rows), 1,
                            static_cast<int>(w.ffnUp.cols), &alpha, wF, CUDA_R_16F,
                            static_cast<int>(w.ffnUp.cols), s.hiddenF16, CUDA_R_16F,
                            static_cast<int>(w.ffnUp.cols), &beta, s.up, CUDA_R_32F,
                            static_cast<int>(w.ffnUp.rows), CUDA_R_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS || st2 != CUBLAS_STATUS_SUCCESS) {
                        errMsg = "cublasGemmEx decode TC gate/up failed";
                        return false;
                    }
                } else if (fuseGU) {
                    bool dualDone = false;
                    if (normQ81Path) {
                        // gate+up straight off the norm's Q8_1 blocks: one
                        // launch for the pair, no activation quantize at all.
                        dualDone = launchQGemvFusedGUQ81(
                                w.ffnGate.type, w.ffnGate.q, w.ffnUp.q, q8k_,
                                s.gate, s.up, w.ffnGate.rows, w.ffnGate.cols);
                    }
                    if (!dualDone && w.ffnGate.type == kTypeIQ3_XXS) {
                        dualDone = int8GemvDualIQ3(
                                w.ffnGate.q, w.ffnUp.q, s.norm, s.gate, s.up,
                                w.ffnGate.rows, w.ffnGate.cols,
                                reinterpret_cast<void *>(g_stream));
                    } else if (!dualDone && w.ffnGate.type == kTypeIQ2XS) {
                        dualDone = int8GemvDualIQ2XS(
                                w.ffnGate.q, w.ffnUp.q, s.norm, s.gate, s.up,
                                w.ffnGate.rows, w.ffnGate.cols,
                                reinterpret_cast<void *>(g_stream));
                    }
                    if (!dualDone) {
                        launchQGemvFusedGU(w.ffnGate.type, w.ffnGate.q,
                                           w.ffnUp.q, s.norm, s.gate,
                                           w.ffnGate.rows, w.ffnGate.cols,
                                           w.ffnGate.rowBytes,
                                           w.ffnGate.blocksPerRow, q8k_,
                                           q8kBytes_,
                                           rmsQ81Fold ? q8k_ : nullptr);
                    }
                } else if (seqLen == 1) {
                    bool guQ81 = false;
                    if (normQ81Path) {
                        const bool go = launchQGemvQ81(
                                w.ffnGate.type, w.ffnGate.q, q8k_, s.gate,
                                w.ffnGate.rows, w.ffnGate.cols);
                        const bool uo = launchQGemvQ81(
                                w.ffnUp.type, w.ffnUp.q, q8k_, s.up,
                                w.ffnUp.rows, w.ffnUp.cols);
                        guQ81 = go && uo;
                    }
                    if (!guQ81) {
                        launchQGemv(w.ffnGate.type, w.ffnGate.q, s.norm, s.gate,
                                    w.ffnGate.rows, w.ffnGate.cols,
                                    w.ffnGate.rowBytes, w.ffnGate.blocksPerRow,
                                    q8k_, q8kBytes_);
                        launchQGemv(w.ffnUp.type, w.ffnUp.q, s.norm, s.up,
                                    w.ffnUp.rows, w.ffnUp.cols,
                                    w.ffnUp.rowBytes, w.ffnUp.blocksPerRow, q8k_,
                                    q8kBytes_);
                    }
                } else if (smallBatchGemv &&
                           int8GemvShapeOk(w.ffnGate.type, w.ffnGate.cols) &&
                           int8GemvShapeOk(w.ffnUp.type, w.ffnUp.cols)) {
                    // Small verification batch: one batched DP4A GEMV per
                    // matrix reads its quantized weight rows once for every
                    // token in the batch (the prefill path would read fp16
                    // twins or stream a dequant per matrix, and on a 7B
                    // checkpoint the twin budget runs out mid-model).
                    if (!int8Gemv(static_cast<int>(w.ffnGate.type),
                                  w.ffnGate.q, s.norm, s.gate, seqLen,
                                  w.ffnGate.rows, w.ffnGate.cols,
                                  reinterpret_cast<void *>(g_stream)) ||
                        !int8Gemv(static_cast<int>(w.ffnUp.type), w.ffnUp.q,
                                  s.norm, s.up, seqLen, w.ffnUp.rows,
                                  w.ffnUp.cols,
                                  reinterpret_cast<void *>(g_stream))) {
                        errMsg = "small-batch FFN gate/up gemv failed";
                        return false;
                    }
                } else {
                    // IQ/K-quant prefill through int8 tensor cores: the FFN
                    // gate/up matrices are the largest in the model (18,944 x
                    // 3584 here), i.e. ~148 full 128-row tiles, so unlike the
                    // thin Q/K/V case this both amortises the tiles AND skips
                    // the fp16 expansion of ~2/3 of the checkpoint's bytes.
                    // TINYCODER_IQ_GEMM=0 restores the fp16 path.
                    static const bool iqGemmF = [] {
                        const char *e = std::getenv("TINYCODER_IQ_GEMM");
                        return e == nullptr || e[0] != '0';
                    }();
                    // Size gate: int8 MMA only pays once the matrix has enough
                    // 128-row tiles to amortise its activation quantisation.
                    // Measured on this box: 1.5B (ffn rows 8,960) loses 6%,
                    // 7B (18,944) gains 4%; the threshold is set between them.
                    // Re-measured 2026-12-04 on sm_86: the 1.5B shape now wins
                    // (pp512 14,871 -> 16,901, +13.7%), so it gets a narrow
                    // exception.  Other arches and shapes keep the old threshold.
                    const bool guFp16Faster =
                            w.ffnGate.f16Twin != nullptr &&
                            (geom_.qwen3FfnFp16 ||
                             !int8GemmPreferred(static_cast<uint32_t>(w.ffnGate.type),
                                                w.ffnGate.rows, w.ffnGate.cols));
                    const bool iqFfnSm86 =
                            int8GemmIsSm86() && w.ffnGate.rows == 8960 &&
                            w.ffnGate.cols == 1536;
                    bool gu8 = false;
                    if (iqGemmF && (H & 511) == 0 &&
                        (w.ffnGate.rows >= 16384 || iqFfnSm86) &&
                        !guFp16Faster) {
                        const int guBlocks = geom_.qwen3FfnFp16 ? 8 : 0;
                        gu8 = int8Gemm(static_cast<int>(w.ffnGate.type),
                                       w.ffnGate.q, s.norm, s.gate, seqLen,
                                       w.ffnGate.rows, w.ffnGate.cols,
                                       w.ffnGate.blocksPerRow,
                                       reinterpret_cast<void *>(g_stream),
                                       guBlocks) &&
                              int8Gemm(static_cast<int>(w.ffnUp.type),
                                       w.ffnUp.q, s.norm, s.up, seqLen,
                                       w.ffnUp.rows, w.ffnUp.cols,
                                       w.ffnUp.blocksPerRow,
                                       reinterpret_cast<void *>(g_stream),
                                       guBlocks);
                    }
                    logGemmPathSel("ffnGate", w.ffnGate.type, w.ffnGate.rows,
                                   w.ffnGate.cols, gu8,
                                   w.ffnGate.f16Twin != nullptr, seqLen);
                    logGemmPathSel("ffnUp", w.ffnUp.type, w.ffnUp.rows,
                                   w.ffnUp.cols, gu8,
                                   w.ffnUp.f16Twin != nullptr, seqLen);
                    if (gu8) {
                    } else {
                        // hiddenF16 was converted before Q/K/V, but s.norm has since
                        // been refreshed by the FFN RMSNorm, so rebuild the fp16 twin
                        // from s.norm for the FFN GEMMs.
                        kF32ToF16<<<(seqLen * H + 511) / 512, 256, 0, g_stream>>>(
                                s.norm, reinterpret_cast<__half2 *>(s.hiddenF16),
                                (seqLen * H) / 2);
                        // CUDA_R_32F compute type -> alpha/beta must be float*.
                        float alpha = 1.0f, beta = 0.0f;
                        void *wF = nullptr;
                        // gate/up[seqLen][rows] = norm[seqLen][cols] @ W[rows][cols]^T
                        // (CUBLAS column-major: W in A, x in B, ldc=rows).
                        if (!dequantMatrixF16(w.ffnGate, &wF, errMsg)) return false;
                        cublasStatus_t st = cublasGemmEx(
                                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                static_cast<int>(w.ffnGate.rows), static_cast<int>(seqLen),
                                static_cast<int>(w.ffnGate.cols), &alpha, wF, CUDA_R_16F,
                                static_cast<int>(w.ffnGate.cols), s.hiddenF16,
                                CUDA_R_16F, static_cast<int>(w.ffnGate.cols), &beta,
                                s.gate, CUDA_R_32F, static_cast<int>(w.ffnGate.rows),
                                CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (!dequantMatrixF16(w.ffnUp, &wF, errMsg)) return false;
                        cublasStatus_t st2 = cublasGemmEx(
                                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                static_cast<int>(w.ffnUp.rows), static_cast<int>(seqLen),
                                static_cast<int>(w.ffnUp.cols), &alpha, wF, CUDA_R_16F,
                                static_cast<int>(w.ffnUp.cols), s.hiddenF16,
                                CUDA_R_16F, static_cast<int>(w.ffnUp.cols), &beta,
                                s.up, CUDA_R_32F, static_cast<int>(w.ffnUp.rows),
                                CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS || st2 != CUBLAS_STATUS_SUCCESS) {
                            errMsg = "cublasGemmEx gate/up failed";
                            return false;
                        }
                    }
                }
                // The fused gate+up+silu kernel already folded the product into
                // s.gate; only the separate-launch path needs the kSiluMul pass.
                if (!fuseGU) {
                    kSiluMul<<<(seqLen * I + 255) / 256, 256, 0, g_stream>>>(
                            s.gate, s.up, seqLen * I);
                }

                // down projection + residual
                if (traceStages && !graphCaptureActive_) {
                    cudaEventRecord(evMtxDown[L], g_stream);
                }
                // Fused ffnDown+residual (2026-10-09, TINYCODER_FUSE_DOWN_RESID=1,
                // DEFAULT OFF): fold kAddResidual into the ffnDown GEMV epilogue and
                // delete the separate residual launch.  Decode-only, Q3_K
                // (w.ffnDown.type), fp32 activation.  Falls back cleanly.
                bool downResidFused = false;
                bool downResidDeferred = false;
                if (seqLen == 1 && deferDownResid && (L + 1u) < nGpu) {
                    // Deferred residual: this GEMV only writes s.ffnOut, and the
                    // NEXT layer's kResidualNormQ81 adds it into the residual
                    // stream while it norms.  Same float add, one node fewer --
                    // and it is why the attn norm above takes s.ffnOut as its
                    // `add` operand.  The last layer cannot defer (nothing
                    // consumes its ffnOut before the final norm), so it keeps
                    // the fused-residual launch.
                    launchQGemv(w.ffnDown.type, w.ffnDown.q, s.gate, s.ffnOut,
                                w.ffnDown.rows, w.ffnDown.cols, w.ffnDown.rowBytes,
                                w.ffnDown.blocksPerRow, q8k_, q8kBytes_);
                    downResidDeferred = true;
                } else if (seqLen == 1) {
                    // 2026-10-10: fused residual is now DEFAULT ON for the down
                    // (GEMV epilogue fold, bit-exact); TINYCODER_FUSE_DOWN_RESID=0
                    // restores launchQGemv + kAddResidual.
                    const char *dr = std::getenv("TINYCODER_FUSE_DOWN_RESID");
                    if ((dr == nullptr || std::atoi(dr) != 0) &&
                        !(tcFFN && w.ffnDown.f16Twin != nullptr)) {
                        downResidFused = launchQGemvResid(
                                w.ffnDown.type, w.ffnDown.q, s.gate, s.ffnOut,
                                s.hidden, w.ffnDown.rows, w.ffnDown.cols,
                                w.ffnDown.rowBytes, w.ffnDown.blocksPerRow,
                                true, q8k_, q8kBytes_);
                    }
                    if (downResidFused) {
                        // already launched (GEMV + residual folded)
                    } else if (tcFFN && w.ffnDown.f16Twin != nullptr) {
                        kF32ToF16<<<(I + 511) / 512, 256, 0, g_stream>>>(
                                s.gate, reinterpret_cast<__half2 *>(s.gateF16),
                                I / 2);
                        float alpha = 1.0f, beta = 0.0f;
                        void *wF = nullptr;
                        if (!dequantMatrixF16(w.ffnDown, &wF, errMsg)) return false;
                        cublasStatus_t st = cublasGemmEx(
                                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                static_cast<int>(w.ffnDown.rows), 1,
                                static_cast<int>(w.ffnDown.cols), &alpha, wF,
                                CUDA_R_16F, static_cast<int>(w.ffnDown.cols),
                                s.gateF16, CUDA_R_16F,
                                static_cast<int>(w.ffnDown.cols), &beta, s.ffnOut,
                                CUDA_R_32F, static_cast<int>(w.ffnDown.rows),
                                CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            errMsg = "cublasGemmEx decode TC down failed";
                            return false;
                        }
                    } else {
                        launchQGemv(w.ffnDown.type, w.ffnDown.q, s.gate, s.ffnOut,
                                    w.ffnDown.rows, w.ffnDown.cols,
                                    w.ffnDown.rowBytes, w.ffnDown.blocksPerRow,
                                    q8k_, q8kBytes_);
                    }
                } else if (smallBatchGemv &&
                           int8GemvShapeOk(w.ffnDown.type, w.ffnDown.cols)) {
                    if (!int8Gemv(static_cast<int>(w.ffnDown.type),
                                  w.ffnDown.q, s.gate, s.ffnOut, seqLen,
                                  w.ffnDown.rows, w.ffnDown.cols,
                                  reinterpret_cast<void *>(g_stream))) {
                        errMsg = "small-batch FFN down gemv failed";
                        return false;
                    }
                } else {
                    // Same int8 tensor-core route for the down projection
                    // (3,584 x 18,944): consumes the raw quantised bytes and
                    // the fp32 silu product directly, so neither the fp16
                    // weight expansion nor the gate fp16 twin is needed.
                    static const bool iqGemmD = [] {
                        const char *e = std::getenv("TINYCODER_IQ_GEMM");
                        return e == nullptr || e[0] != '0';
                    }();
                    const bool dFp16Faster =
                            w.ffnDown.f16Twin != nullptr &&
                            (geom_.qwen3FfnFp16 ||
                             !int8GemmPreferred(static_cast<uint32_t>(w.ffnDown.type),
                                                w.ffnDown.rows, w.ffnDown.cols));
                    const bool dInt8 =
                            iqGemmD && (I & 511) == 0 &&
                            w.ffnDown.cols >= 16384 && !dFp16Faster &&
                            int8Gemm(static_cast<int>(w.ffnDown.type),
                                     w.ffnDown.q, s.gate, s.ffnOut, seqLen,
                                     w.ffnDown.rows, w.ffnDown.cols,
                                     w.ffnDown.blocksPerRow,
                                     reinterpret_cast<void *>(g_stream));
                    logGemmPathSel("ffnDown", w.ffnDown.type, w.ffnDown.rows,
                                   w.ffnDown.cols, dInt8,
                                   w.ffnDown.f16Twin != nullptr, seqLen);
                    if (dInt8) {
                        if (!downResidFused) {
                            kAddResidual<<<(seqLen * H + 255) / 256, 256, 0,
                                           g_stream>>>(s.hidden, s.ffnOut,
                                                       seqLen * H);
                        }
                        return true;
                    }
                    // gate holds silu(gate)*up in fp32; fp16 twin for the GEMM.
                    kF32ToF16<<<(seqLen * I + 511) / 512, 256, 0, g_stream>>>(
                            s.gate, reinterpret_cast<__half2 *>(s.gateF16),
                            (seqLen * I) / 2);
                    // CUDA_R_32F compute type -> alpha/beta must be float*.
                    float alpha = 1.0f, beta = 0.0f;
                    void *wF = nullptr;
                    if (!dequantMatrixF16(w.ffnDown, &wF, errMsg)) return false;
                    // ffnOut[seqLen][rows] = gate[seqLen][cols] @ W[rows][cols]^T
                    // (CUBLAS column-major: W in A, x in B, ldc=rows).
                    cublasStatus_t st = cublasGemmEx(
                            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            static_cast<int>(w.ffnDown.rows), static_cast<int>(seqLen),
                            static_cast<int>(w.ffnDown.cols), &alpha, wF, CUDA_R_16F,
                            static_cast<int>(w.ffnDown.cols), s.gateF16,
                            CUDA_R_16F, static_cast<int>(w.ffnDown.cols), &beta,
                            s.ffnOut, CUDA_R_32F, static_cast<int>(w.ffnDown.rows),
                            CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        errMsg = "cublasGemmEx ffnDown failed";
                        return false;
                    }
                }
                if (!downResidFused && !downResidDeferred) {
                    kAddResidual<<<(seqLen * H + 255) / 256, 256, 0, g_stream>>>(
                            s.hidden, s.ffnOut, seqLen * H);
                }
                return true;
            };// end ffnDefault
            if (ffnPersist) {
                // Persistent fused FFN mega-kernel (1 launch, device barriers).
                // productOut reuses s.gate (the default path's SwiGLU product
                // buffer), downOut reuses s.ffnOut (residual operand).  Falls
                // back to the default body if the device refuses the launch.
                FfnPersistentArgs pa;
                pa.hiddenRes = s.hidden;
                pa.hiddenOut = s.hidden;
                pa.ffnNormW = w.rmsNormFFN;
                pa.wg = static_cast<const uint8_t *>(w.ffnGate.q);
                pa.wu = static_cast<const uint8_t *>(w.ffnUp.q);
                pa.wd = static_cast<const uint8_t *>(w.ffnDown.q);
                pa.productOut = s.gate;
                pa.downOut = s.ffnOut;
                pa.H = H;
                pa.I = I;
                pa.ffnRows = w.ffnGate.rows;
                pa.downRows = w.ffnDown.rows;
                pa.gateRowBytes = w.ffnGate.rowBytes;
                pa.downRowBytes = w.ffnDown.rowBytes;
                pa.gateBlocksPerRow = w.ffnGate.blocksPerRow;
                pa.downBlocksPerRow = w.ffnDown.blocksPerRow;
                pa.eps = 1e-6f;
                // Q8_1 activation path (2026-10-08): opt-in with
                // TINYCODER_FFN_PERSIST_Q81=1.  Quantizes the block-local FFN
                // norm in-kernel (phase 1b) and runs gate/up as a Q2_K x Q8_1
                // dp4a dot; the launcher silently falls back to the fp32 path
                // when H is not a multiple of 32 or shared does not fit.
                const char *q81E = std::getenv("TINYCODER_FFN_PERSIST_Q81");
                pa.q81 = (q81E != nullptr && std::atoi(q81E) != 0);
                if (!launchFfnPersistentLayer(pa, g_stream)) {
                    if (!ffnDefault()) return false;
                }
            } else {
                if (!ffnDefault()) return false;
            }

            if (g_verbose && !graphCaptureActive_) {
                cudaError_t e = cudaStreamSynchronize(g_stream);
                std::fprintf(stderr, "[gpu loop] L=%u ffn: %s\n", L,
                             e == cudaSuccess ? "ok"
                                              : cudaGetErrorString(e));
            }
            if (traceStages && !graphCaptureActive_) {
                cudaEventRecord(evFFN[L], g_stream);
            }
            // TINYCODER_NODE_PAD=N: N empty nodes per layer, chained on the
            // same stream (stream capture makes every recorded node depend on
            // the previous one), so tg(N)-tg(0) is pure per-node replay cost.
            if (nodePad > 0) {
                for (int pad = 0; pad < nodePad; ++pad)
                    kGraphPadNoop<<<1, 32, 0, g_stream>>>();
            }
        }
        // Host layer-loop sync: during capture the stream is being recorded
        // (a host sync would abort capture), so only run the eager check.
        cudaError_t llErr = cudaSuccess;
        if (!graphCaptureActive_) {
            llErr = cudaStreamSynchronize(g_stream);
        }
        if (llErr != cudaSuccess) {
            if (evL0) cudaEventDestroy(evL0);
            if (evL1) cudaEventDestroy(evL1);
            errMsg = std::string("GPU layer loop sync: ") + cudaGetErrorString(llErr);
            return false;
        }
        if (g_verbose && !graphCaptureActive_) {
            cudaEventRecord(evL1, g_stream);
            cudaEventSynchronize(evL1);
            float gpuMs = 0.0f;
            cudaEventElapsedTime(&gpuMs, evL0, evL1);
            std::fprintf(stderr, "[gpu fwd   gpu-ms] layer loop GPU elapsed = %.2f ms (%u layers)\n",
                         gpuMs, nGpu);
            // NOTE: evL0 is NOT destroyed here: the traceStages block below
            // re-uses it as the loop-start anchor ElapsedTime pair.  Destroying
            // first made cudaEventElapsedTime(evL0, evQKV[0]) return
            // cudaErrorInvalidResourceHandle, which poisons the thread's sticky
            // last-error and made the post-LM-head cudaGetLastError() check
            // report "GPU lmhead launch: invalid resource handle" under
            // TINYCODER_GPU_VERBOSE=1 (decode-only; prefill has no traceStages).
            // Both events are destroyed after the traceStages block below.
        }
        if (traceStages && !graphCaptureActive_) {
            double accQKV = 0.0, accAttn = 0.0, accFFN = 0.0;
            for (uint32_t i = 0; i < nGpu; ++i) {
                float a = 0.0f, b = 0.0f, c = 0.0f;
                if (i == 0) {
                    cudaEventElapsedTime(&a, evL0, evQKV[0]);
                } else {
                    cudaEventElapsedTime(&a, evFFN[i - 1], evQKV[i]);
                }
                cudaEventElapsedTime(&b, evQKV[i], evAttn[i]);
                cudaEventElapsedTime(&c, evAttn[i], evFFN[i]);
                accQKV += a;
                accAttn += b;
                accFFN += c;
            }
            std::fprintf(stderr,
                         "[gpu fwd   gpu-ms] decode stage sums: QKV/rms=%.2f ms, kv/attn/rope=%.2f ms, attnO/ffn=%.2f ms\n",
                         accQKV, accAttn, accFFN);
            // per-matrix sums inside the FFN-heavy stage (event stream order per
            // layer: evMtxAttnO, evMtxGateUp, evMtxDown, evFFN).  attnO span =
            // attnO GEMV + attnO residual + FFN RMSNorm; gate+up span = gate
            // GEMV + up GEMV + kSiluMul; down span = down GEMV + residual.
            double accAO = 0.0, accGU = 0.0, accDn = 0.0;
            for (uint32_t i = 0; i < nGpu; ++i) {
                float aa = 0.0f, gu = 0.0f, dn = 0.0f;
                cudaEventElapsedTime(&aa, evMtxAttnO[i], evMtxGateUp[i]);
                cudaEventElapsedTime(&gu, evMtxGateUp[i], evMtxDown[i]);
                cudaEventElapsedTime(&dn, evMtxDown[i], evFFN[i]);
                accAO += aa;
                accGU += gu;
                accDn += dn;
            }
            std::fprintf(stderr,
                         "[gpu fwd   gpu-ms] decode matrix sums: attnO=%.2f ms, gate+up=%.2f ms, down=%.2f ms\n",
                         accAO, accGU, accDn);
            for (uint32_t i = 0; i < nGpu; ++i) {
                cudaEventDestroy(evQKV[i]);
                cudaEventDestroy(evAttn[i]);
                cudaEventDestroy(evFFN[i]);
                cudaEventDestroy(evMtxAttnO[i]);
                cudaEventDestroy(evMtxGateUp[i]);
                cudaEventDestroy(evMtxDown[i]);
            }
        }
        // Anchor the LM-head stage right after the layer loop (final RMSNorm +
        // LM-head GEMV + D2H).  Recorded now, read after the LM head below.
        if (traceStages && !graphCaptureActive_ && evLmHeadS != nullptr) {
            cudaEventRecord(evLmHeadS, g_stream);
        }
        if (hostEventTrace) {
            cudaEventDestroy(evL0);
            cudaEventDestroy(evL1);
            evL0 = evL1 = nullptr;
        }

        kvPos_ = static_cast<size_t>(position) + seqLen;

        if (!stageRunsHead) {
            // The stage does not own the head (stage 0) or its layer range is
            // not the whole device model (partial offload): stop before the
            // final norm/LM head and leave the hidden state for the caller.
            // A supplied hiddenOut gets the exact host copy now; a null
            // hiddenOut leaves the copy to copyHiddenOut().
            cudaStreamSynchronize(g_stream);
            if (hiddenOut != nullptr) {
                cudaError_t he = cudaMemcpy(
                        hiddenOut, s.hidden,
                        static_cast<size_t>(seqLen) * H * sizeof(float),
                        cudaMemcpyDeviceToHost);
                if (he != cudaSuccess) {
                    errMsg = std::string("GPU stage hidden output: ") +
                             cudaGetErrorString(he);
                    return false;
                }
            }
            return true;
        }

        // ---- Head stage: final RMSNorm + LM head ----
        TIMING_TAG("layer loop done");
        // TINYCODER_FUSE_HEAD_NORM_Q81=1 (default OFF -- measured below the
        // noise floor, see the ledger): the final RMSNorm also emits the
        // 36-byte block_q8_1 activation row the LM-head GEMV consumes, so ONE
        // launch replaces (kRMSNormRow + the Q8_1 quantize inside
        // launchQGemv/int8Gemv).  Decode-only, H in the kResidualNormQ81
        // window; s.hidden keeps its normed values (same in-place write as
        // before) so every other consumer is unaffected.
        const char *hnE = std::getenv("TINYCODER_FUSE_HEAD_NORM_Q81");
        bool headNormQ81 = (hnE != nullptr && std::atoi(hnE) != 0) &&
                           seqLen == 1 && (H & 31u) == 0u && H >= 1024u &&
                           H <= 2048u && q8k_ != nullptr &&
                           q8kBytes_ >= static_cast<uint64_t>(H / 32u) * 36u;
        // Final RMSNorm -> place the result INTO s.hidden (the residual stream
        // is no longer needed once the last layer's residual add has run).
        // One block per row.
        if (finalNorm_) {
            if (headNormQ81) {
                kResidualNormQ81<<<seqLen, 1024, 1024 * sizeof(float),
                                   g_stream>>>(s.hidden, nullptr, nullptr,
                                               finalNorm_, q8k_, H, seqLen,
                                               1e-6f);
            } else {
                kRMSNormRow<<<seqLen, 1024, 1024 * sizeof(float), g_stream>>>(
                        s.hidden, s.hidden, finalNorm_, H, seqLen, 1e-6f);
            }
        } else {
            headNormQ81 = false;
        }

        // LM head: quantized GEMV. Tied head -> token-embedding matrix
        // (embedQ_). Separate output.weight -> lmHeadQ_ (when uploaded).
        TIMING_TAG("lmhead start");
        const void *lmQ = lmHeadQ_ != nullptr ? lmHeadQ_ : embedQ_;
        uint32_t lmType = lmHeadQ_ != nullptr ? lmHeadType_ : embedType_;
        uint32_t lmRowBytes = lmHeadQ_ != nullptr ? lmHeadRowBytes_ : embedRowBytes_;
        uint32_t blocksPerRow = hostBlocksPerRow(lmType, H);
        // The graph's D2H target is frozen at capture: replayDecodeGraph does
        // its own D2H from scratch_.logits into the caller's buffer, so the
        // captured LM head must write its logits to the DEVICE scratch_.logits
        // and skip the host D2H during capture (replay copies them out).
        // logitsCapOneRow_: ONE-row logits scratch -> last token only.
        if (computeAllLogits && !logitsCapOneRow_) {
            // Verification batch: one batched GEMV reads the LM head once for
            // all rows; the row-by-row loop reads it seqLen times (7 x 182 MB
            // on the 1.5B, 7 x 357 MB on the 7B).
            bool lmBatchDone = false;
            if (smallBatchGemv && int8GemvShapeOk(lmType, H)) {
                lmBatchDone = int8Gemv(static_cast<int>(lmType), lmQ, s.hidden,
                                       s.logits, seqLen, geom_.vocabSize, H,
                                       reinterpret_cast<void *>(g_stream));
            }
            if (!lmBatchDone) {
                for (uint32_t si = 0; si < seqLen; ++si) {
                    launchQGemv(lmType, lmQ, s.hidden + si * H,
                                s.logits + si * geom_.vocabSize, geom_.vocabSize,
                                H, lmRowBytes, blocksPerRow, q8k_, q8kBytes_);
                }
            }
        } else {
            uint32_t si = seqLen - 1;
            // The norm above already wrote the Q8_1 blocks: run the SAME
            // gemv/Q6K kernel int8Gemv would run, skipping its activation
            // quantize.  Falls through to the normal launch when the type or
            // shape is not covered (q8k_ is then re-quantized there, from the
            // already-normed s.hidden).
            if (!(headNormQ81 &&
                  launchQGemvQ81(lmType, lmQ, q8k_, s.logits,
                                 geom_.vocabSize, H))) {
                launchQGemv(lmType, lmQ, s.hidden + si * H, s.logits,
                            geom_.vocabSize, H, lmRowBytes, blocksPerRow, q8k_,
                            q8kBytes_);
            }
        }
        // Stage-trace midpoint: GEMV vs D2H split of the lmhead stage.
        if (traceStages && !graphCaptureActive_ && evLmMid != nullptr) {
            cudaEventRecord(evLmMid, g_stream);
        }
        if (!graphCaptureActive_) {
            // Only a ONE-row s.logits scratch (logitsCapOneRow_) or a decode
            // (seqLen==1) writes a single row, so D2H just that row.  The CALLER
            // buffer shape follows the computeAllLogits request: 1 row when
            // !computeAllLogits (always dst row 0) and seqLen rows otherwise (the
            // one-row fallback then lands at the last row, leaving the rest of
            // the caller's array untouched — matching the CPU path, which also
            // populates only the last row when computeAllLogits==false).
            const bool writeAll = computeAllLogits && !logitsCapOneRow_;
            const uint32_t rows = writeAll ? seqLen : 1u;
            const uint32_t dstRow =
                    (computeAllLogits && logitsCapOneRow_ && seqLen > 0u)
                            ? seqLen - 1u
                            : 0u;
            const uint64_t nL =
                    static_cast<uint64_t>(rows) * geom_.vocabSize;
            float *dst = logitsOut +
                         static_cast<uint64_t>(dstRow) * geom_.vocabSize;
            const char *pdE = std::getenv("TINYCODER_PINNED_D2H");
            const bool usePinned = (pdE == nullptr || pdE[0] != '0');
            if (usePinned && (lmPinned_ == nullptr ||
                              lmPinnedFloats_ < nL)) {
                if (lmPinned_) cudaFreeHost(lmPinned_);
                // Decode needs 1 x vocab; prefill's all-logits path grows to
                // seqLen x vocab on demand.
                cudaError_t pe = cudaHostAlloc(
                        &lmPinned_,
                        static_cast<uint64_t>(geom_.vocabSize) * sizeof(float) *
                                rows,
                        cudaHostAllocDefault);
                if (pe == cudaSuccess) {
                    lmPinnedFloats_ =
                            static_cast<uint64_t>(geom_.vocabSize) * rows;
                } else {
                    lmPinned_ = nullptr;
                    lmPinnedFloats_ = 0;
                }
            }
            if (usePinned && lmPinned_ != nullptr) {
                // Pinned staging: the caller's logits buffer is pageable, and a
                // direct async D2H into it runs the driver's slow staged path
                // (~4 GB/s, 0.15 ms measured).  Device -> pinned + host memcpy
                // is ~2x faster for the 0.6 MB decode copy.
                cudaMemcpyAsync(lmPinned_, s.logits, nL * sizeof(float),
                                cudaMemcpyDeviceToHost, g_stream);
                cudaStreamSynchronize(g_stream);
                std::memcpy(dst, lmPinned_, nL * sizeof(float));
            } else {
                cudaMemcpyAsync(dst, s.logits, nL * sizeof(float),
                                cudaMemcpyDeviceToHost, g_stream);
            }
        }
        cudaError_t lerr = cudaGetLastError();
        if (lerr != cudaSuccess) {
            errMsg = std::string("GPU lmhead launch: ") + cudaGetErrorString(lerr);
            return false;
        }
        if (traceStages && !graphCaptureActive_ && evLmHeadE != nullptr) {
            cudaEventRecord(evLmHeadE, g_stream);
            cudaStreamSynchronize(g_stream);
            float lmMs = 0.0f;
            if (evLmHeadS != nullptr) {
                cudaEventElapsedTime(&lmMs, evLmHeadS, evLmHeadE);
            }
            float gemvMs = 0.0f, d2hMs = 0.0f;
            if (evLmMid != nullptr && evLmHeadS != nullptr) {
                cudaEventElapsedTime(&gemvMs, evLmHeadS, evLmMid);
                cudaEventElapsedTime(&d2hMs, evLmMid, evLmHeadE);
            }
            std::fprintf(stderr,
                         "[gpu fwd   gpu-ms] decode lmhead stage: "
                         "finalnorm+lmhead=%.3f ms, d2h=%.3f ms (sum %.2f)\n",
                         gemvMs, d2hMs, lmMs);
            cudaEventDestroy(evLmHeadS);
            cudaEventDestroy(evLmHeadE);
            cudaEventDestroy(evLmMid);
            evLmHeadS = evLmHeadE = evLmMid = nullptr;
        }

        // EXPERT-CACHE WAR BARRIER (2026-09-17): the MoE expert-cache miss
        // fills run on g_stream2 (the copy engine) while the GEMVs that read
        // those slots run on g_stream.  cudaStreamSynchronize(g_stream) above
        // only waits for the COMPUTE stream — a g_stream2 H2D enqueued at the
        // end of the MoE block may STILL be in flight when forward() returns,
        // and a LATER forward's cache HIT reads that slot WITHOUT waiting
        // (hits wait on nothing).  That lets forward N's fills race forward
        // N+1's hit-reads -> run-to-run varying routed-expert outputs
        // (measured: ModelTest.KVCacheClear maxDiff 1.92-2.04 across runs while
        // default/Option-B mode is bit-identical at maxDiff 0; same signature
        // inflates ModelTest.CompareBatchVsSequentialPrefill to 16.28).
        // Draining g_stream2 here costs ~0 when the fills already completed
        // (the common steady state), and makes cache-mode deterministic:
        // by the time forward() returns, every slot byte is final.
        if (expertCacheBuilt_ && !graphCaptureActive_) {
            cudaError_t eS2 = cudaStreamSynchronize(g_stream2);
            if (eS2 != cudaSuccess) {
                errMsg = std::string("GPU forward g_stream2 drain: ") +
                         cudaGetErrorString(eS2);
                return false;
            }
        }
        if (graphCaptureActive_) {
            // End the capture and instantiate the graph.  The captured
            // stream contains: all decode kernels (device-pos variants), the
            // LM-head kernels, and NO host syncs / NO D2H (replay copies the
            // logits out).  captureDecodeGraph() wrote the first token's pos
            // into graphPos_ BEFORE BeginCapture, so the recorded kernels
            // read the right position.
            cudaGraph_t rawGraph = nullptr;
            cudaError_t capE =
                    cudaStreamEndCapture(g_stream, &rawGraph);
            graph_ = static_cast<void *>(rawGraph);
            graphCaptureActive_ = false;
            if (capE != cudaSuccess) {
                std::fprintf(stderr, "[gpu] CUDA-graph EndCapture failed: %s\n",
                             cudaGetErrorString(capE));
            }
            if (capE == cudaSuccess && rawGraph == nullptr) {
                std::fprintf(stderr, "[gpu] CUDA-graph EndCapture: null graph\n");
            }
            bool instOk = (capE == cudaSuccess && rawGraph != nullptr);
            if (instOk) instOk = instantiateGraph();
            if (instOk) {
                // Kernels are RECORDED, not executed during capture: launch
                // the freshly-instantiated graph once to compute the first
                // token's logits (and fill the KV cache for token 0).
                cudaError_t le = cudaGraphLaunch(
                        static_cast<cudaGraphExec_t>(graphExec_), g_stream);
                cudaStreamSynchronize(g_stream);
                if (le == cudaSuccess) {
                    cudaMemcpy(logitsOut, scratch_.logits,
                               geom_.vocabSize * sizeof(float),
                               cudaMemcpyDeviceToHost);
                } else {
                    std::fprintf(stderr, "[gpu] CUDA-graph first launch failed: %s\n",
                                 cudaGetErrorString(le));
                    graphCaptureFailed_ = true;
                }
            } else {
                // Stream capture only RECORDED this token's kernels -- it does
                // not execute them -- and the graph was never instantiated, so
                // nothing has been computed: the KV row and the logits are
                // unwritten.  Undo the host-side position advance and re-run
                // the whole forward eagerly (graphCaptureFailed_ makes the
                // recursive call skip capture and take the eager path).
                std::fprintf(stderr,
                             "[gpu] CUDA-graph instantiate failed; running this "
                             "token eagerly\n");
                graphCaptureFailed_ = true;
                kvPos_ = position;
                return forwardStageImpl(spec, tokens, hiddenIn, position,
                                        computeAllLogits, hiddenOut, logitsOut,
                                        errMsg);
            }
            TIMING_TAG("forward complete (graph captured)");
            return true;
        }
        cudaError_t fin = cudaStreamSynchronize(g_stream);
        if (fin != cudaSuccess) {
            errMsg = std::string("GPU forward final sync: ") +
                     cudaGetErrorString(fin);
            return false;
        }
        TIMING_TAG("forward complete");
        return true;
    }

    bool GPUModel::upload(const std::vector<DeviceLayer> &layers,
                          const ModelGeometry &geom, const void *embedQ,
                          uint32_t embedType, uint32_t embedRowBytes,
                          const void *lmHeadQ, uint32_t lmHeadType,
                          uint32_t lmHeadRowBytes, std::string &errMsg,
                          const Exl3LinearInfo *lmHeadExl3,
                          const StageSpec &stage) {
        // Record the spec before upload so a retried upload keeps the stage mode.
        stage_ = stage;
        return upload(layers, geom, embedQ, embedType, embedRowBytes, lmHeadQ,
                      lmHeadType, lmHeadRowBytes, errMsg, lmHeadExl3);
    }

    bool GPUModel::uploadWithPrism(const std::vector<DeviceLayer> &layers,
                                   const ModelGeometry &geom, const void *embedQ,
                                   uint32_t embedType, uint32_t embedRowBytes,
                                   const void *lmHeadQ, uint32_t lmHeadType,
                                   uint32_t lmHeadRowBytes,
                                   const PrismGPUConfig &prism,
                                   std::string &errMsg,
                                   const Exl3LinearInfo *lmHeadExl3,
                                   const StageSpec &stage) {
        stage_ = stage;
        return uploadWithPrism(layers, geom, embedQ, embedType, embedRowBytes,
                               lmHeadQ, lmHeadType, lmHeadRowBytes, prism,
                               errMsg, lmHeadExl3);
    }

    bool GPUModel::forwardStage(const std::vector<int32_t> &tokens,
                                const float *hiddenIn, uint32_t position,
                                bool computeAllLogits, float *hiddenOut,
                                float *logitsOut, std::string &errMsg) {
        return forwardStageImpl(stage_, tokens, hiddenIn, position,
                                computeAllLogits, hiddenOut, logitsOut, errMsg);
    }

    bool GPUModel::forward(const std::vector<int32_t> &tokens,
                           bool computeAllLogits, float *logitsOut,
                           std::string &errMsg) {
        return forwardStage(tokens, nullptr, static_cast<uint32_t>(kvPos_),
                            computeAllLogits, nullptr, logitsOut, errMsg);
    }

    // CUDA-graph decode (TINYCODER_GPU_GRAPH=1). The dense decode path
    // dispatches ~15 kernels/layer x 28 layers + LM head every token; each
    // launch carries driver-side setup + inter-kernel dependency bubbles. The
    // capture records the SAME launch sequence the eager path issues (single
    // source of truth: forward() runs with graphCaptureActive_=true), then the
    // steady state replays it.
    //
    // Capture rules honored here:
    //  * cudaStreamBeginCapture(stream) must be called on an idle stream.
    //  * No host-side cudaStreamSynchronize / blocking cudaMemcpy may run
    //    during capture.  The decode forward's only host syncs are the
    //    g_verbose debug prints (skipped during capture) and the final sync
    //    (skipped during capture; the graph is instantiated from the captured
    //    stream, then the stream is synced once after).
    //  * All kernels must read position from DEVICE memory (graphPos_) --
    //    handled by the kRoPEQPos/kStoreKVRopePos/kWarpAttentionPos variants
    //    selected when graphCaptureActive_.
    //  * No cudaMalloc during capture: ensureGraphScratch() pre-allocates
    //    the decode scratch before the first capture.
}// namespace tinycoder::gpu

#endif// USE_CUDA
