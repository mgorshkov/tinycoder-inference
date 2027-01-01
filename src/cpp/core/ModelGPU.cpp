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

#include "Model.hpp"

#ifdef USE_CUDA

#include "GGUFLoader.hpp"
#include "GPUCompute.hpp"
#include "gpu/GpuCaps.hpp"
#include "gpu/GpuFault.hpp"
#include "gpu/MuseGpu.hpp"
#include "ModelInternal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tinycoder {

    using namespace gpu;

    namespace {

        uint32_t typeBlockBytes(uint32_t type) {
            switch (type) {
                case GGML_TYPE_F16:
                    return 2;
                case GGML_TYPE_Q5_0:
                    return 22;
                case GGML_TYPE_Q8_0:
                    return 34;
                case GGML_TYPE_Q2_K:
                    return 84;
                case GGML_TYPE_Q3_K:
                    return 110;
                case GGML_TYPE_Q4_K:
                    return 144;
                case GGML_TYPE_Q6_K:
                    return 210;
                case GGML_TYPE_Q8_K:
                    return 292;
                case GGML_TYPE_IQ2_XS:
                    return 74;// 256 weights in 74 bytes
                case GGML_TYPE_IQ3_XXS:
                    return 98;// 256 weights in 98 bytes
                case GGML_TYPE_IQ3_S:
                    return 110;// 256 weights in 110 bytes
                case GGML_TYPE_IQ2_S:
                    return 82;// 256 weights in 82 bytes
                case GGML_TYPE_IQ2_XXS:
                    return 66;// 256 weights in 66 bytes
                case GGML_TYPE_IQ4_NL:
                    return 18;// 32 weights in 18 bytes
                case GGML_TYPE_IQ4_XS:
                    return 136;// 256 weights in 136 bytes
                case GGML_TYPE_Q5_K:
                    return 176;// 256 weights in 176 bytes
                case GGML_TYPE_PQ2_0:
                    return 34;// 128 weights: d(fp16,2) + qs[32] (Prism ternary)
                case GGML_TYPE_PTQ1_0:
                    return 28;// 128 weights: qs(24) + qh(2) + d(fp16,2)
                default:
                    return 0;
            }
        }

        // TINYCODER_GPU_PRISM=0: launch the Prism-folded PQ2_0 weight GEMVs on
        // the RAW activation (no forward Hadamard transform / inverse embedding
        // restore).  Diagnostic A/B for the Bonsai path only; produces wrong but
        // deterministic numbers, so it is never on by default.
        bool prismGpuDisabled() {
            const char *e = std::getenv("TINYCODER_GPU_PRISM");
            return e != nullptr && e[0] == '0';
        }

        // Blocks per row for a quant type and row width (mirrors the layout the
        // GPU kernels expect).  Q5_0/Q8_0 use 32-wide legacy blocks; the K-quants
        // use 256-wide blocks.
        uint32_t blocksPerRowFor(uint32_t type, uint32_t cols) {
            const uint32_t bs = ggmlBlockSize(type);
            return bs ? (cols + bs - 1) / bs : 0;
        }

        // The GPU offload engine's kernels are specialized per quant type:
        //   * kQGemv (weight GEMV) supports Q5_0/Q8_0 + the K-quants
        //     Q2_K/Q3_K/Q4_K/Q6_K.
        //   * kEmbedDequant (token embedding) supports Q5_0/Q8_0 + Q2_K.
        // Both Q5_0 and Q8_0 are 32-wide legacy blocks (22 B / 34 B) handled by
        // the kQGemvSmall32 / kEmbedDequantSmall32 kernels.
        bool supportedWeightType(uint32_t type) {
            switch (type) {
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ2_S:
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ4_XS:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_PQ2_0:
                case GGML_TYPE_PTQ1_0:
                case GGML_TYPE_EXL3:
                    return true;
                default:
                    return false;
            }
        }

        bool supportedEmbeddingType(uint32_t type) {
            return type == GGML_TYPE_F16 ||
                   type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q5_0 ||
                   type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ3_S ||
                   type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                   // Q6_K embeddings are common in llama.cpp K/IQ quants
                   // (bartowski's Q2_K stores token_embd as Q6_K); without it
                   // the engine silently ran the whole model on the CPU.
                   type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_NL ||
                   type == GGML_TYPE_PQ2_0 || type == GGML_TYPE_PTQ1_0;
        }

        DeviceMatrix toDeviceMatrix(const QuantizedMatrix &m) {
            DeviceMatrix dm;
            if (m.empty()) return dm;
            dm.rows = m.rows;
            dm.cols = m.cols;
            dm.type = m.type;
            if (m.exl3 != nullptr) {
                // Native EXL3: upload the packed trellis via the fused path
                // instead of the materialized F16 bytes.
                dm.type = GGML_TYPE_EXL3;
                dm.exl3 = m.exl3;
                dm.blocksPerRow = 0;
                dm.rowBytes = 0;
                dm.q = const_cast<uint8_t *>(
                        reinterpret_cast<const uint8_t *>(m.exl3->trellis));
                return dm;
            }
            // F32 weights (qwen35 ssm_alpha [nVHeads][hidden] and ssm_beta,
            // ssm_conv1d [channels][kernel]) are plain row-major floats.  There
            // is no dense-block encoding: rowBytes = cols*4 and upload() copies
            // rows*rowBytes bytes verbatim.  The GEMV kernel for kTypeF32 reads
            // them directly (kQ35F32Gemv / launchQGemv F32 branch).
            if (m.type == GGML_TYPE_F32) {
                dm.blocksPerRow = 0;
                dm.rowBytes = m.cols * sizeof(float);
                dm.q = const_cast<uint8_t *>(m.data.data());
                return dm;
            }
            dm.blocksPerRow = blocksPerRowFor(m.type, m.cols);
            dm.rowBytes = dm.blocksPerRow * typeBlockBytes(m.type);
            if (dm.rowBytes == 0) {
                dm.empty_ = true;
                return dm;
            }
            // Host pointer captured here; upload() copies the quantized bytes
            // to the device.  NO FP16 twin: the prefill path dequantizes
            // per-layer on-device into a reusable scratch (dequantMatrixF16),
            // so neither host RAM nor VRAM holds a persistent fp16 copy.
            dm.q = const_cast<uint8_t *>(m.data.data());
            return dm;
        }

    }// namespace

    /// @brief GPU offload adapter: mirrors the Model weights to the device.
    /// Owns the FP16 twins and the tinycoder::gpu::GPUModel runtime.
    class ModelGPUAdapter {
    public:
        ModelGPUAdapter() = default;
        ~ModelGPUAdapter() { destroy(); }

        // Worker that assumes mtx_ is ALREADY held (no locking inside).
        bool ensureUploadedLocked(Model &m, std::string &err) {
            if (uploaded_) return true;
            if (gpuUnavailable_) {
                // Latched: a previous upload attempt already failed (e.g. the
                // model does not fit in VRAM).  Retrying would re-run the
                // doomed full ~10 GB upload on EVERY fresh session (kvCache_.pos
                // == 0) and, since the first attempt used to leak its partial
                // allocations, steadily starve even the CPU fallback's host
                // RAM.  Stay on CPU for the rest of the model's lifetime.
                err = "GPU upload previously failed; staying on CPU (latched)";
                return false;
            }
            if (!gpuEnabled()) {
                err = "GPU disabled (opt out with TINYCODER_GPU=0)";
                return false;
            }
            // upload()/forward() refuse a thread with no CUDA state, so create
            // this thread's stream and handle on the device it has selected
            // before touching the GPUModel.  A worker thread must call
            // cudaSetDevice() first; without it this initialises on device 0.
            if (!tinycoder::gpu::ensureThreadCuda()) {
                err = "GPU: CUDA runtime initialisation failed on this thread";
                return false;
            }
            const ModelConfig &cfg = m.config_;
            const auto &layers = m.layers_;
            const auto &emb = m.quantizedEmbeddings_;

            // ---- Quant-type support gate ----
            // Reject models whose tensors use quant types the GPU kernels do not
            // implement, so we never launch a kernel that misreads blocks or
            // writes out of bounds (which surfaces later as an
            // "illegal memory access" on an unrelated CUDA call).  Falling back
            // to CPU here is safe and correct.
            // Inkling's GPU path never gathers embeddings on the device: it
            // embeds on the host and uploads the rows through the pinned staging
            // ring (InklingForward/InklingBatched), so its IQ4_XS (type 23)
            // token table is not an offload blocker.  The fail-loudly rule below
            // exists for the architectures whose forward does read `embedQ_`
            // with kEmbedDequant; applying it to Inkling rejected a model whose
            // GPU path does not touch that kernel (last good 3090 cell:
            // 1 669 / 60.8 on `49e249c`).
            const bool hostEmbedded =
                    cfg.architecture == ARCH_INKLING2 ||
                    cfg.architecture == ARCH_INKLING2_LOOP;
            if (!hostEmbedded && !supportedEmbeddingType(emb.type)) {
                err = "GPU offload unsupported: token embedding quant type " +
                      std::to_string(emb.type) +
                      " not implemented by GPU kernels (need Q2_K/Q4_K/Q5_K/"
                      "Q6_K/Q5_0/Q8_0/IQ3_S)";
                // One machine-readable line: the rented 3090 report's defect 2
                // was that a Q6_K `token_embd` dropped the whole model to the
                // CPU and nothing outside the engine could see it.
                std::fprintf(stderr, "[gpu] offload=cpu reason=%s\n", err.c_str());
                return false;
            }
            // A QuantizedMatrix is GPU-representable either by its GGML type
            // or by the native EXL3 trellis (whose F16 materialization is a
            // CPU-only fallback, so `type` alone must not decide).
            auto supportedMatrix = [](const QuantizedMatrix &q) {
                if (q.empty() || q.type == 0) return true;// empty / F32
                if (q.exl3 != nullptr) return true;
                return supportedWeightType(q.type);
            };
            if (!m.lmHeadTied_ && !m.lmHead_.empty() &&
                !supportedMatrix(m.lmHead_)) {
                err = "GPU offload unsupported: LM head quant type " +
                      std::to_string(m.lmHead_.type) +
                      " not implemented by GPU kernels (need Q2_K/Q3_K/Q4_K/Q6_K)";
                return false;
            }
            for (uint32_t L = 0; L < cfg.numLayers; ++L) {
                const auto &w = layers[L];
                const QuantizedMatrix *mats[] = {
                        &w.attnQ, &w.attnK, &w.attnV, &w.attnO, &w.ffnGate,
                        &w.ffnUp, &w.ffnDown, &w.attnQKV, &w.attnGate,
                        &w.ssmAlphaQ, &w.ssmBetaQ, &w.ssmOut,
                        &w.ffnGateInpMoe, &w.ffnGateExps, &w.ffnUpExps,
                        &w.ffnDownExpsMoe, &w.ffnGateShexp, &w.ffnUpShexp,
                        &w.ffnDownShexp};
                for (const QuantizedMatrix *q: mats) {
                    if (!supportedMatrix(*q)) {
                        err = "GPU offload unsupported: layer " +
                              std::to_string(L) + " uses quant type " +
                              std::to_string(q->type) +
                              " not implemented by GPU kernels (need "
                              "Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ*)";
                        return false;
                    }
                }
            }

            // ---- Build device layer descriptors for the offloaded prefix ----
            // Default: offload ALL layers (full model on GPU).
            uint32_t nGpu = cfg.numLayers;
            if (cfg.architecture == ARCH_QWEN35MOE) {
                // qwen35moe: FULL offload ONLY — the user's requirement ("make
                // it work without offloading" = no CPU continuation).  The Host
                // dispatch (Model::forward) has no partial-offload continuation
                // for qwen35moe (the CPU converges via computeQwen35MoE only in
                // the fully-CPU path), so TINYCODER_NGL is IGNORED here and all
                // layers stay on the GPU.  (The Auto-NGL estimator below is
                // qwen35-only; a too-large qwen35moe must OOM or fall back to
                // CPU wholesale, never silently drop layers.)
                nGpu = cfg.numLayers;
            } else if (const char *e = std::getenv("TINYCODER_NGL")) {
                int ngl = std::atoi(e);
                if (ngl > 0 && static_cast<uint32_t>(ngl) < nGpu) nGpu = static_cast<uint32_t>(ngl);
            } else if (cfg.architecture == ARCH_QWEN35) {
                // qwen35 is the only architecture whose host-side dispatch
                // (Model::forward) supports the partial-offload continuation,
                // so auto-fit is gated to it. Estimate per-layer device
                // residency (quantized weights + KV slots + recurrent conv/GDN
                // state) and pack as many layers as fit next to the embedding.
                // Partial offload skips the separate LM-head upload (the CPU
                // tail computes it), so it is not charged to the budget.
                uint64_t layerBytes = 0;
                const auto addMat = [&](const QuantizedMatrix &m) {
                    if (m.empty()) return;
                    if (m.exl3 != nullptr) {
                        layerBytes += m.exl3->trellisBytes;
                        layerBytes += static_cast<uint64_t>(m.exl3->k + m.exl3->n) *
                                      sizeof(float);
                        return;
                    }
                    if (m.type == GGML_TYPE_F32) {
                        // F32 weights (ssm_alpha/beta/conv1d) upload as raw
                        // row-major floats (rows*cols*4); K-quants use
                        // width-256 block encoding.
                        layerBytes += static_cast<uint64_t>(m.rows) * m.cols *
                                      sizeof(float);
                        return;
                    }
                    // Blocks per row follows the ACTUAL block width of the
                    // quant type (32-wide legacy blocks for Q5_0/Q8_0/IQ4_NL,
                    // 256-wide for the K-quants) — the same math
                    // toDeviceMatrix/blocksPerRowFor uses for the real upload.
                    // A hard-coded 256-wide estimate under-counts Q8_0 rows
                    // ~7.6x, making auto-fit compute hit>=numLayers and attempt
                    // a doomed full offload that OOMs at upload (seen with
                    // Qwen3.6-27B-Q8_0: "cudaMalloc(attnQ): out of memory").
                    const uint32_t blocks = blocksPerRowFor(m.type, m.cols);
                    layerBytes += static_cast<uint64_t>(m.rows) * blocks *
                                  typeBlockBytes(m.type);
                };
                const uint32_t kvLen = cfg.numKVHeads * cfg.headDim;
                // Bytes of K/V this session really keeps per token, at the
                // precision the context plan granted.  A model without a plan
                // (a direct GPU upload outside Model::load) falls back to the
                // historical f32 store.
                const auto &plan = m.contextPlan();
                uint64_t kvBytesPerToken_ = static_cast<uint64_t>(kvLen) *
                                            sizeof(float) * 2;
                if (plan.seqLen > 0) {
                    detail::ContextRequest kvReq;
                    kvReq.numAttentionLayers = 1;
                    kvReq.numKVHeads = cfg.numKVHeads;
                    kvReq.headDim = cfg.headDim;
                    kvReq.ropeDims = 0;
                    kvBytesPerToken_ = detail::kvBytesPerToken(
                            kvReq, plan.kv, plan.kvMirror);
                }
                if (cfg.architecture == ARCH_QWEN35) {
                    const uint32_t keyDim = cfg.ssmStateSize * cfg.ssmGroupCount;
                    const uint32_t valueDim = cfg.ssmInnerSize;
                    const uint32_t headV = cfg.ssmInnerSize /
                                           std::max(cfg.ssmTimeStepRank, 1u);
                    const uint32_t convChannels = 2 * keyDim + valueDim;
                    for (uint32_t L = 0; L < cfg.numLayers; ++L) {
                        const auto &w = layers[L];
                        addMat(w.attnQKV);
                        addMat(w.attnGate);
                        addMat(w.ssmAlphaQ);
                        addMat(w.ssmBetaQ);
                        addMat(w.ssmConv1d);
                        addMat(w.ssmOut);
                        addMat(w.ffnGate);
                        addMat(w.ffnUp);
                        addMat(w.ffnDown);
                    }
                    layerBytes = (layerBytes + cfg.numLayers - 1) / cfg.numLayers;
                    // KV slots exist ONLY for the full-attention layers (the
                    // recurrent gated-delta-net layers store no K/V; mirrors
                    // GPUModel's kvLayerOffset slotting).  This is the PER-LAYER
                    // accumulator, so scale the single-layer KV bytes by the
                    // attention FRACTION (nAttnLayers / numLayers), NOT by the
                    // attention COUNT — charging the count multiplied the KV by
                    // numLayers (a 64x over-count on Bonsai-2-27B) and pushed
                    // the auto-fit from full offload down to 24/64.
                    uint32_t nAttnLayers = cfg.numLayers;
                    if (cfg.fullAttentionInterval > 1u) {
                        nAttnLayers = (cfg.numLayers + cfg.fullAttentionInterval - 1u) /
                                      cfg.fullAttentionInterval;
                    }
                    // Charge the K/V at the precision the context plan
                    // granted (f32 store, its int8 decode mirror, or the int8
                    // store) instead of assuming f32: at a long window the
                    // difference is what decides the layer split.
                    layerBytes += static_cast<uint64_t>(nAttnLayers) *
                                  cfg.maxSeqLen * kvBytesPerToken_ /
                                  static_cast<uint64_t>(cfg.numLayers);
                    layerBytes += static_cast<uint64_t>(cfg.ssmConvKernel - 1) *
                                  convChannels * sizeof(float);
                    // GDN persistent state: [nVHeads][headV][headV] floats.
                    layerBytes += static_cast<uint64_t>(cfg.ssmTimeStepRank) *
                                  headV * headV * sizeof(float);
                } else {
                    for (uint32_t L = 0; L < cfg.numLayers; ++L) {
                        const auto &w = layers[L];
                        addMat(w.attnQ);
                        addMat(w.attnK);
                        addMat(w.attnV);
                        addMat(w.attnO);
                        addMat(w.ffnGate);
                        addMat(w.ffnUp);
                        addMat(w.ffnDown);
                    }
                    layerBytes = (layerBytes + cfg.numLayers - 1) / cfg.numLayers;
                    layerBytes += static_cast<uint64_t>(cfg.maxSeqLen) *
                                  kvBytesPerToken_;
                }
                // Token embedding bytes (K-quants: width-256 blocks).
                const uint32_t embBlockBytes = typeBlockBytes(emb.type);
                const uint32_t embBlocksPerRow = blocksPerRowFor(emb.type, emb.hiddenSize);
                const uint64_t embedBytes =
                        static_cast<uint64_t>(cfg.vocabSize) * embBlockBytes * embBlocksPerRow;
                // Separate LM head (output.weight): mirrored to the device ONLY
                // on a full offload (upload()'s useGpuLmHead), and it is NOT
                // counted in layerBytes.  ~1.4 GB of Q8_K on Bonsai-2-27B —
                // omitting it made the auto-fit believe the whole model fit and
                // attempt a full offload that OOM'd.  Tied heads reuse the
                // (already-charged) embedding matrix, so the cost is 0.
                uint64_t lmHeadBytes = 0;
                if (!m.lmHeadTied_ && !m.lmHead_.empty()) {
                    if (m.lmHead_.exl3 != nullptr) {
                        // Native EXL3: the uploaded form is the packed trellis
                        // (~0.48 GB at 3 bpw), not the 2.5 GB F16 fallback.
                        lmHeadBytes = m.lmHead_.exl3->trellisBytes;
                    } else {
                        const uint32_t lmBlocks =
                                blocksPerRowFor(m.lmHead_.type, m.lmHead_.cols);
                        lmHeadBytes = static_cast<uint64_t>(cfg.vocabSize) *
                                      typeBlockBytes(m.lmHead_.type) * lmBlocks;
                    }
                }
                // Free VRAM: authoritative cudaMemGetInfo; conservative fallback.
                int64_t freeVram = 8ll << 30;
                size_t freeBytes = 0, totalBytes = 0;
                if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess) {
                    freeVram = static_cast<int64_t>(freeBytes);
                }
                // Persistent compute scratch (RoPE/MRoPE tables, batched
                // qkv/gdnOut/q35QGate for the max prefill length, fp16 GEMM
                // twin) is NOT charged per layer by the weight/residency
                // estimate.  Reserve a 900 MB fixed overhead and pad the
                // per-layer residency 10% (the manual NGL=25 run succeeded at
                // ~292 MiB/layer vs the ~301 MiB padded estimate here), which
                // lands the fit at ~31 layers on the 11 GB card.  For big
                // prefills the wF16 twin (largest dense matrix, e.g. ffnGate
                // 17408x5120 fp16 = 178 MB) reuses this fixed reservation.
                const int64_t fixedOverhead = 900ll << 20;
                // Budget WITHOUT the LM head: funds the quantized weight layers.
                const int64_t budget =
                        freeVram - static_cast<int64_t>(embedBytes) - fixedOverhead;
                if (layerBytes > 0 && budget > 0) {
                    // The 10% pad is a PARTIAL-fit safety margin.  Keep the
                    // unpadded per-layer estimate for the FULL-offload test:
                    // the estimate already over-counts the real residency (every
                    // layer is charged its own matrices plus the averaged
                    // scratch/state), so padding it again needlessly drops a
                    // model that fits fully onto a partial offload.
                    const uint64_t rawLayerBytes = layerBytes;
                    layerBytes = static_cast<uint64_t>(static_cast<double>(layerBytes) * 1.10);
                    // Layers that fit WITHOUT the LM head.  Keeping the head off
                    // the device lets the partial-offload CPU tail run it, so
                    // this is the correct layer count when a FULL offload is not
                    // affordable.
                    uint32_t fit = static_cast<uint32_t>(
                            budget / static_cast<int64_t>(layerBytes));
                    // Also test a TRUE full offload: every layer PLUS the
                    // separate LM head must fit in the budget.  Only then does
                    // the device run the final norm + LM head (upload()'s
                    // useGpuLmHead); a single LM-head fit.  Prefer
                    // it when affordable; otherwise the LM head stays on the CPU
                    // with the partial tail.
                    if (lmHeadBytes > 0) {
                        const int64_t fullBudget =
                                budget - static_cast<int64_t>(lmHeadBytes);
                        const uint32_t fitFull =
                                (fullBudget > 0)
                                        ? static_cast<uint32_t>(
                                                  fullBudget /
                                                  static_cast<int64_t>(rawLayerBytes))
                                        : 0u;
                        if (fitFull >= nGpu) {
                            fit = nGpu;// the whole model + head fits: full offload
                        } else if (fit >= cfg.numLayers) {
                            // All layers fit WITHOUT the head, but the head does
                            // not: cap one layer short so nGpu < numLayers and
                            // the CPU tail runs the final norm + LM head
                            // (upload() then leaves lmHeadQ_ null).  Attempting
                            // the full offload here would allocate lmHeadQ_ and
                            // OOM.
                            fit = (cfg.numLayers > 0u) ? cfg.numLayers - 1u : 0u;
                        }
                    }
                    if (fit > 0 && fit < nGpu) {
                        nGpu = fit;
                        std::fprintf(stderr,
                                     "[gpu] auto-ngl: offloading %u of %u layers "
                                     "(~%.1f GB free, %llu B/layer, LM head %s)\n",
                                     nGpu, cfg.numLayers,
                                     static_cast<double>(freeVram) / (1ll << 30),
                                     static_cast<unsigned long long>(layerBytes),
                                     (nGpu == cfg.numLayers) ? "on GPU"
                                                             : "on CPU");
                    }
                }
            }
            std::vector<DeviceLayer> deviceLayers;
            deviceLayers.reserve(nGpu);
            for (uint32_t L = 0; L < nGpu; ++L) {
                const auto &w = layers[L];
                DeviceLayer dl;
                dl.attnQ = toDeviceMatrix(w.attnQ);
                dl.attnK = toDeviceMatrix(w.attnK);
                dl.attnV = toDeviceMatrix(w.attnV);
                dl.attnO = toDeviceMatrix(w.attnO);
                dl.ffnGate = toDeviceMatrix(w.ffnGate);
                dl.ffnUp = toDeviceMatrix(w.ffnUp);
                dl.ffnDown = toDeviceMatrix(w.ffnDown);
                if (cfg.architecture == ARCH_QWEN2) {
                    dl.attnQBias = const_cast<float *>(
                            w.attnQBias.empty() ? nullptr : w.attnQBias.data());
                    dl.attnKBias = const_cast<float *>(
                            w.attnKBias.empty() ? nullptr : w.attnKBias.data());
                    dl.attnVBias = const_cast<float *>(
                            w.attnVBias.empty() ? nullptr : w.attnVBias.data());
                }
                // Qwen35 / Qwen35MoE recurrent/gated-delta-net extras (shared
                // GDN math; qwen35moe is a superset with the MoE FFN below).
                if (cfg.architecture == ARCH_QWEN35 ||
                    cfg.architecture == ARCH_QWEN35MOE) {
                    dl.attnQKV = toDeviceMatrix(w.attnQKV);
                    dl.attnGate = toDeviceMatrix(w.attnGate);
                    dl.ssmAlphaQ = toDeviceMatrix(w.ssmAlphaQ);
                    dl.ssmBetaQ = toDeviceMatrix(w.ssmBetaQ);
                    dl.ssmOut = toDeviceMatrix(w.ssmOut);
                    // ssm_conv1d is F32 [convKernel, convChannels].
                    dl.ssmConv1d = toDeviceMatrix(w.ssmConv1d);
                    dl.ssmABroadcast = const_cast<float *>(
                            w.ssmABroadcast.empty() ? nullptr
                                                    : w.ssmABroadcast.data());
                    dl.ssmDtBiasFull = const_cast<float *>(
                            w.ssmDtBiasFull.empty() ? nullptr
                                                    : w.ssmDtBiasFull.data());
                    dl.ssmNorm = const_cast<float *>(
                            w.ssmNorm.empty() ? nullptr : w.ssmNorm.data());
                    dl.attnQNorm = const_cast<float *>(
                            w.attnQNorm.empty() ? nullptr : w.attnQNorm.data());
                    dl.attnKNorm = const_cast<float *>(
                            w.attnKNorm.empty() ? nullptr : w.attnKNorm.data());
                    dl.postAttnNorm = const_cast<float *>(
                            w.postAttnNorm.empty() ? nullptr
                                                   : w.postAttnNorm.data());
                }
                if (cfg.architecture == ARCH_QWEN3) {
                    dl.attnQNorm = const_cast<float *>(
                            w.attnQNorm.empty() ? nullptr : w.attnQNorm.data());
                    dl.attnKNorm = const_cast<float *>(
                            w.attnKNorm.empty() ? nullptr : w.attnKNorm.data());
                }
                // Qwen35MoE FFN extras.  The router (ffnGateInpMoe) and the
                // shared-expert router (ffnGateInpShexp) are F32 raw blobs;
                // the per-expert + shared matrices are quantized.  The GPU
                // driver supports the SEPARATE ffn_gate_exps + ffn_up_exps
                // layout only (the fused ffn_gate_up_exps variant is rejected
                // by the type gate above and falls back to CPU).
                if (cfg.architecture == ARCH_QWEN35MOE) {
                    dl.ffnGateInpMoe = toDeviceMatrix(w.ffnGateInpMoe);
                    dl.ffnGateExps = toDeviceMatrix(w.ffnGateExps);
                    dl.ffnUpExps = toDeviceMatrix(w.ffnUpExps);
                    dl.ffnDownExpsMoe = toDeviceMatrix(w.ffnDownExpsMoe);
                    dl.ffnGateShexp = toDeviceMatrix(w.ffnGateShexp);
                    dl.ffnUpShexp = toDeviceMatrix(w.ffnUpShexp);
                    dl.ffnDownShexp = toDeviceMatrix(w.ffnDownShexp);
                    dl.ffnGateInpShexp = toDeviceMatrix(w.ffnGateInpShexp);
                }
                dl.rmsNormAttn = const_cast<float *>(
                        w.rmsNormAttn.empty() ? nullptr : w.rmsNormAttn.data());
                dl.rmsNormFFN = const_cast<float *>(
                        w.rmsNormFFN.empty() ? nullptr : w.rmsNormFFN.data());
                deviceLayers.push_back(dl);
            }

            // ---- Geometry + embedding ----
            gpu::ModelGeometry geom;
            geom.hiddenSize = cfg.hiddenSize;
            geom.intermediateSize = cfg.intermediateSize;
            geom.numLayers = cfg.numLayers;
            geom.numGpuLayers = nGpu;
            geom.numAttentionHeads = cfg.numAttentionHeads;
            geom.numKVHeads = cfg.numKVHeads;
            geom.headDim = cfg.headDim;
            geom.maxSeqLen = cfg.maxSeqLen;
            // int8 K/V as the store when the window was granted that way: the
            // f32 cache is 4x larger, and at 64k that is the difference between
            // fitting and being reduced by the planner.
            geom.kvStoreI8 =
                    (m.contextPlan().seqLen > 0 &&
                     m.contextPlan().kv == detail::KvPrecision::I8)
                            ? 1u
                            : 0u;
            // The mirror is only free if the grant paid for it.  Rung 2 exists
            // to shed it, and an unplanned mirror allocation is a window the
            // planner charged 25% too little for.
            geom.kvMirror = (m.contextPlan().kvMirror && geom.kvStoreI8 == 0) ? 1u : 0u;
            geom.vocabSize = cfg.vocabSize;
            geom.ropeTheta = cfg.ropeTheta;
            geom.rmsEps = (cfg.layerNormEpsilon > 0.0f) ? cfg.layerNormEpsilon
                                                        : 1e-6f;
            geom.qwen2Bias = (cfg.architecture == ARCH_QWEN2) ? 1u : 0u;
            geom.qwen3FfnFp16 = (cfg.architecture == ARCH_QWEN3) ? 1u : 0u;
            geom.finalNorm = m.finalNorm_.empty() ? nullptr : m.finalNorm_.data();
            if (cfg.architecture == ARCH_QWEN35 ||
                cfg.architecture == ARCH_QWEN35MOE) {
                geom.architecture = (cfg.architecture == ARCH_QWEN35MOE) ? 2u : 1u;
                geom.attentionKeyLength = cfg.attentionKeyLength;
                geom.attentionValueLength = cfg.attentionValueLength;
                geom.ropeDimensionCount = cfg.ropeDimensionCount;
                std::copy_n(cfg.ropeDimensionSections, 4,
                            geom.ropeDimensionSections);
                // Clamp to the CPU default (ModelInternal.hpp:isQwen35RecurrentLayer
                // uses `> 0 ? : 4`).  A qwen35 checkpoint without
                // qwen35.full_attention_interval leaves this 0, and the forward
                // kernels compute `(L+1) % fullAttentionInterval` -> division by
                // zero, i.e. undefined layer scheduling.
                geom.fullAttentionInterval =
                        cfg.fullAttentionInterval > 0 ? cfg.fullAttentionInterval : 4u;
                geom.ssmInnerSize = cfg.ssmInnerSize;
                geom.ssmStateSize = cfg.ssmStateSize;
                geom.ssmGroupCount = cfg.ssmGroupCount;
                geom.ssmTimeStepRank = cfg.ssmTimeStepRank;
                geom.ssmConvKernel = cfg.ssmConvKernel;
                geom.nextnPredictLayers = cfg.nextnPredictLayers;
                // Same flag drives the CUDA GDN q/k-repeat head mapping.
                geom.gdnVHeadsTiled = cfg.gdnVHeadsTiled ? 1u : 0u;
            }
            // Qwen35MoE expert geometry (ignored by qwen35/dense).
            geom.expertCount = cfg.expertCount;
            geom.expertUsedCount = cfg.expertUsedCount;
            geom.expertFF = cfg.expertFeedForwardLength;
            geom.expertSharedFF = cfg.expertSharedFeedForwardLength;

            // ---- Token embedding (always the embedding matrix) ----
            uint32_t embBlockBytes = typeBlockBytes(emb.type);
            uint32_t embBlocksPerRow = blocksPerRowFor(emb.type, emb.hiddenSize);
            uint32_t embRowBytes = embBlockBytes * embBlocksPerRow;

            // ---- Separate LM head (output.weight), if any ----
            // When the LM head is tied, geom.lmHeadTied == 1 and the engine's
            // logits GEMV uses the uploaded token-embedding matrix. When it is
            // separate, the adapter uploads the quantized output.weight matrix
            // (rows == vocabSize, cols == hiddenSize) into a distinct buffer.
            const void *lmHeadQ = nullptr;
            uint32_t lmHeadType = emb.type;
            uint32_t lmHeadRowBytes = embRowBytes;
            if (!m.lmHeadTied_ && !m.lmHead_.empty()) {
                if (m.lmHead_.exl3 != nullptr) {
                    lmHeadType = GGML_TYPE_EXL3;
                    lmHeadRowBytes = 0;
                    lmHeadQ = m.lmHead_.exl3->trellis;
                } else {
                    lmHeadQ = m.lmHead_.data.data();
                    lmHeadType = m.lmHead_.type;
                    lmHeadRowBytes = typeBlockBytes(m.lmHead_.type) *
                                     blocksPerRowFor(m.lmHead_.type, m.lmHead_.cols);
                }
            }
            geom.lmHeadTied = m.lmHeadTied_ ? 1u : 0u;

            // ---- Prism Hadamard fold (Ternary-Bonsai-2-27B PQ2_0) ----
            // The Bonsai weights are stored folded (W @ (H S P)) and the token
            // embedding is stored latent (rotated).  Hand the sign vectors +
            // geometry to the GPU engine so it applies the forward activation
            // transform before every folded projection (and the inverse
            // transform to the latent embedding rows).  Held for the model's
            // lifetime; upload() copies them to the device.
            gpu::PrismGPUConfig prism;
            prism.enabled = m.prismFold_ && !prismGpuDisabled();
            if (prism.enabled) {
                prism.blockSize = m.prismBlockSize_ ? m.prismBlockSize_ : 1024u;
                prism.gdnVGrouped = m.prismGdnVGrouped_;
                // signFor() is a private Model accessor (the adapter is a friend
                // class); the widths are the Bonsai hidden/ssm-inner/FFN widths.
                prism.signs5120 = m.signFor(5120);
                prism.n5120 = prism.signs5120 ? 5120u : 0u;
                prism.signs6144 = m.signFor(6144);
                prism.n6144 = prism.signs6144 ? 6144u : 0u;
                prism.signs17408 = m.signFor(17408);
                prism.n17408 = prism.signs17408 ? 17408u : 0u;
                std::fprintf(stderr,
                             "[gpu] Prism fold: block=%u gdnVGrouped=%d "
                             "signs[%u/%u/%u]\n",
                             prism.blockSize, prism.gdnVGrouped ? 1 : 0,
                             prism.n5120, prism.n6144, prism.n17408);
            }

            // Inkling embeds on the host (hostEmbedded above); uploading a
            // table no GPU kernel reads would spend 234 MB of VRAM on an
            // IQ4_XS matrix the generic gather cannot decode.  Upload it only
            // for the architectures whose forward actually reads embedQ_.
            const bool uploaded = gpu_.uploadWithPrism(
                    deviceLayers, geom,
                    hostEmbedded ? nullptr : emb.data.data(),
                    hostEmbedded ? 0u : emb.type,
                    hostEmbedded ? 0u : embRowBytes,
                    lmHeadQ, lmHeadType, lmHeadRowBytes, prism, err,
                    m.lmHead_.exl3);
            if (uploaded) {
                std::fprintf(stderr, "[gpu] offload=full layers=%u\n",
                             static_cast<unsigned>(deviceLayers.size()));
                // One line that says which card the dispatch thinks it is on and
                // what it may do differently there.  The receipt greps it, so a
                // run can never be certified against a policy it did not use --
                // and a TINYCODER_FAKE_CC arm is visible here too.
                {
                    const tinycoder::gpu::GpuCaps &caps = tinycoder::gpu::gpuCaps();
                    const tinycoder::gpu::ArchPolicy pol =
                            tinycoder::gpu::archPolicyForCc(caps.cc);
                    // Printed as the card's own cc (7.5, 10.0), not the
                    // internal 750/1000 encoding: this line is read by people.
                    std::fprintf(stderr,
                                 "[gpu] arch: sm_%d.%d (%d SMs%s, %s), policy "
                                 "iq-int8=%d iq2xs-int8=%d twin-skip=%d "
                                 "sm86-table=%d\n",
                                 caps.cc / 100, (caps.cc % 100) / 10, caps.smCount,
                                 caps.mig ? ", MIG instance" : "",
                                 caps.integrated ? "unified memory" : "discrete",
                                 pol.iqQuantInt8 ? 1 : 0, pol.iq2xsInt8 ? 1 : 0,
                                 pol.twinSkip ? 1 : 0, pol.sm86ShapeTable ? 1 : 0);
                }
                // Host copies the full-offload path will never read again: the
                // pre-dequantised embedding tables (F32/F16, up to 5 GB for a
                // 248320 x 5120 vocab) are only used by the CPU LM head.  The
                // quantised source stays, so a later CPU fallback can rebuild
                // them (Model::forward calls buildDequantizedEmbeddings() when
                // the table is empty).  The rented 3090 report measured 22.5 GiB
                // of host RSS on a 34 GB model for exactly these tables.
                const uint64_t freedB =
                        static_cast<uint64_t>(m.dequantizedEmbeddings_.data.size()) *
                        sizeof(float);
                m.dequantizedEmbeddings_.data.clear();
                m.dequantizedEmbeddings_.data.shrink_to_fit();
                // The Q8_K host copy of the LM head is the other table only the
                // CPU head reads (248320 rows x 8 blocks x 292 B = 553 MB on the
                // 9B, more on a wider vocab).  The device has its own upload.
                const uint64_t freedQ8K =
                        static_cast<uint64_t>(m.lmHeadQ8K_.size()) * sizeof(Q8KBlock);
                m.lmHeadQ8K_.clear();
                m.lmHeadQ8K_.shrink_to_fit();
                if (freedB + freedQ8K != 0) {
                    std::fprintf(stderr, "[gpu] host weights released: %.0f MB\n",
                                 static_cast<double>(freedB + freedQ8K) /
                                         (1024.0 * 1024.0));
                }
            }
            if (!uploaded) {
                // Failed to fit. IQ1_M fits the full-GPU upload on the first
                // try and never reaches this path.
                if (cfg.architecture == ARCH_QWEN35MOE && !moeCpuEnabled_) {
                    // TINYCODER_DUMP_MOE=1: dump the CPU reference L0 MoE
                    // output (routed + shared) so the GPU fast path's tiny
                    // moeExpertOut can be compared directly.
                    {
                        const char *dnM = std::getenv("TINYCODER_DUMP_MOE");
                        if (dnM != nullptr && dnM[0] != '\0' && dnM[0] != '0') {
                            std::fprintf(stderr,
                                         "[gpu] CPU-expert hybrid retry armed "
                                         "(DUMP_MOE=1)\n");
                        }
                    }
                    std::string hybridErr = err + " -> retrying with MoE "
                                                  "experts offloaded to CPU";
                    std::fprintf(stderr, "[gpu] %s\n", hybridErr.c_str());
                    // Register the CPU-ROUTER-ONLY callback: per GPU layer, the
                    // GPU driver hands us the post-attn norm mirror; we run the
                    // ROUTER on the CPU (fp32 ffnGateInpMoe @ norm — reference
                    // math) + softmax + top-k + renormalization (NO expert
                    // FFNs — those run on the GPU through the per-layer expert
                    // cache built by buildExpertCache).  The per-(token, rank)
                    // (expertIdx, weight) tables are written into the shared
                    // host mirrors the GPU driver reads back.
                    //
                    // The CPU router is what makes batch and single-token
                    // prefills select the SAME experts: the GPU's fp16 prefill
                    // GEMM and its fp32 decode GEMV round the router logits
                    // slightly differently, which can flip a borderline expert
                    // in the top-8, break batch-vs-sequential parity and
                    // diverge from the CPU reference.  The fp32 CPU router is
                    // bit-identical for both paths (and to the pure-CPU path,
                    // which also uses w.ffnGateInpMoe.matMulVec).
                    //
                    // The kernel switch is atomic w.r.t. the adapter mutex, and
                    // the callback is invoked from the GPU driver on the main
                    // thread only, so no locking is needed inside.
                    gpu_.setMoeCpuFn([this, &m](uint32_t layer,
                                                const float *ffnNorm,
                                                float *ffnOut,
                                                uint32_t seqLen) -> bool {
                        const auto &w = m.layers_[layer];
                        // TINYCODER_DUMP_ROUTER=1: dump the first 3 layers'
                        // router selection (norm head) so a parity failure can
                        // be bisected (router tables vs expert FFN).
                        const char *dumpRouter = std::getenv("TINYCODER_DUMP_ROUTER");
                        if (dumpRouter != nullptr && dumpRouter[0] != '\0' &&
                            dumpRouter[0] != '0' && layer < 3 && seqLen >= 1) {
                            std::fprintf(stderr,
                                         "[router] L%u norm[0..4]={%.6f %.6f %.6f "
                                         "%.6f %.6f}\n",
                                         layer, ffnNorm[0], ffnNorm[1], ffnNorm[2],
                                         ffnNorm[3], ffnNorm[4]);
                        }
                        // The GPU driver (GPUComputeForward.cu qwen35moe hybrid block)
                        // SELECTS the fallback independently: it runs the routed
                        // experts from the device cache ONLY when
                        // `expertCacheBuilt_ && !forceMoeFallback`.  Keep this
                        // callback's contract EXACTLY in sync: when
                        // TINYCODER_MOE_FALLBACK=1 forces the CPU path, the
                        // driver will H2D moeFfnOutHost_ (the fallback branch in
                        // GPUComputeForward.cu) and therefore needs the FULL routed
                        // experts written here.  In the normal (non-fallback)
                        // mode, the driver consumes the router-only tables.
                        const bool forceMoeFallback =
                                (std::getenv("TINYCODER_MOE_FALLBACK") != nullptr);
                        // ---- Static resident-expert profiling (Option D) ----
                        // TINYCODER_MOE_PROFILE=1: count the routed expert
                        // selections per layer so the adapter can build the
                        // top-K resident policy (only ACTIVE during the profile
                        // phase; the counter vector is empty otherwise).  The
                        // router tables are computed HERE (regardless of which
                        // dispatch branch follows) so recording works in the
                        // fallback branch too (computeQwen35MoEFromLogits uses
                        // LOCAL tables and leaves moeRouterIdxHost_ stale).
                        if (!m.moeUsageCounts_.empty()) {
                            const size_t pn = static_cast<size_t>(seqLen) *
                                              m.config_.expertUsedCount;
                            gpu_.moeRouterIdxHost_.resize(pn);
                            gpu_.moeRouterWgtHost_.resize(pn);
                            m.computeQwen35MoERouterOnly(
                                    ffnNorm, seqLen, m.config_.hiddenSize, w,
                                    gpu_.moeRouterIdxHost_.data(),
                                    gpu_.moeRouterWgtHost_.data());
                            m.recordMoEUsage(layer, gpu_.moeRouterIdxHost_.data(),
                                             seqLen);
                        }
                        // ---- Option D dispatch (static resident-expert split):
                        // the driver set residentHostSlot_ >= 0 when this layer
                        // has resident experts AND Option D is active.  The CPU
                        // computes BOTH the router tables (all ranks, reference
                        // math) AND the NON-resident expert FFNs into the
                        // combined rank-major down table; resident ranks are the
                        // GPU's job (scheduleResidentExperts fills their slots in
                        // the same table on-device).
                        if (gpu_.residentHostSlot_ >= 0) {
                            const size_t n = static_cast<size_t>(seqLen) *
                                             m.config_.expertUsedCount;
                            gpu_.moeRouterIdxHost_.resize(n);
                            gpu_.moeRouterWgtHost_.resize(n);
                            m.computeQwen35MoERouterOnly(
                                    ffnNorm, seqLen, m.config_.hiddenSize, w,
                                    gpu_.moeRouterIdxHost_.data(),
                                    gpu_.moeRouterWgtHost_.data());
                            // Zero the WHOLE combined down table then compute
                            // only the non-resident ranks' outputs.
                            const int32_t slot = gpu_.residentHostSlot_;
                            auto &downTab = gpu_.moeDownTableHost_[slot];
                            const size_t nDown =
                                    static_cast<size_t>(seqLen) *
                                    m.config_.expertUsedCount *
                                    m.config_.hiddenSize;
                            if (downTab.size() < nDown)
                                downTab.resize(nDown);
                            std::fill(downTab.begin(),
                                      downTab.begin() + nDown, 0.0f);
                            uint32_t maskWords = 0;
                            const uint64_t *mask = nullptr;
                            const std::vector<uint64_t> *maskVec = nullptr;
                            if (seqLen == 1 && !decodeMask_.empty() &&
                                layer < decodeMask_.size()) {
                                maskVec = &decodeMask_[layer];
                            } else if (!m.moeResidentMask_.empty() &&
                                       layer < m.moeResidentMask_.size()) {
                                maskVec = &m.moeResidentMask_[layer];
                            }
                            if (maskVec != nullptr) {
                                mask = maskVec->data();
                                maskWords =
                                        static_cast<uint32_t>(maskVec->size());
                            }
                            m.computeQwen35MoENonResident(
                                    ffnNorm, downTab.data(), seqLen,
                                    m.config_.hiddenSize, w,
                                    gpu_.moeRouterIdxHost_.data(),
                                    gpu_.moeRouterWgtHost_.data(), mask,
                                    maskWords);
                            return true;
                        }
                        if (gpu_.expertCacheBuilt() && !forceMoeFallback) {
                            // ---- Router-only (GPU expert cache) ----
                            // The expert FFNs run on the GPU through the cache;
                            // write only the fp32 reference selection tables
                            // into the driver's host mirrors the cache path
                            // reads.  (~µs: a 256x2048 fp32 mat-vec per token.)
                            const size_t n = static_cast<size_t>(seqLen) *
                                             m.config_.expertUsedCount;
                            gpu_.moeRouterIdxHost_.resize(n);
                            gpu_.moeRouterWgtHost_.resize(n);
                            m.computeQwen35MoERouterOnly(
                                    ffnNorm, seqLen, m.config_.hiddenSize, w,
                                    gpu_.moeRouterIdxHost_.data(),
                                    gpu_.moeRouterWgtHost_.data());
                            // TINYCODER_DUMP_MOE=1 + L0: dump the same tables
                            // the GPU fast path consumes (expert id + weight /
                            // rank) so we can compare gate/up/down magnitudes.
                            const char *dnR = std::getenv("TINYCODER_DUMP_MOE");
                            if (dnR != nullptr && dnR[0] != '\0' &&
                                dnR[0] != '0' && layer < 4) {
                                const uint32_t eu = m.config_.expertUsedCount;
                                std::fprintf(stderr,
                                             "[router L%u] norm=%.6f experts=",
                                             layer, ffnNorm[0]);
                                for (uint32_t rr = 0; rr < eu; ++rr) {
                                    const int32_t e = gpu_.moeRouterIdxHost_[rr];
                                    const float wgt = gpu_.moeRouterWgtHost_[rr];
                                    std::fprintf(stderr, "(%d:%.5f)%s", e, wgt,
                                                 rr + 1 < eu ? " " : "");
                                }
                                std::fprintf(stderr, "\n");
                                // CPU reference per-rank (s=0) expert FFN for
                                // DIRECT comparison against the GPU cache
                                // path's `[gpu fast L0]` dump.  moeRouterIdxHost_
                                // IS populated here (router-only/cache mode —
                                // unlike the fallback callback, where it is
                                // empty and this would read garbage).  Repeats
                                // the reference math of computeQwen35MoEFromLogits:
                                //   gate/up rows of expert e (separate layout:
                                //   rows [e*ff, (e+1)*ff) in ffnGateExps /
                                //   ffnUpExps; fused: rows [e*ff*2, ...)), then
                                //   SwiGLU silu(gate)*up, then
                                //   down rows [e*H, (e+1)*H) of ffnDownExpsMoe.
                                // The print format matches `[gpu fast L0]`
                                // (r, e, wgt, post-silu gateUp, post-down) so
                                // the two can be diffed token-by-token.
                                {
                                    const uint32_t ff =
                                            m.config_.expertFeedForwardLength;
                                    const uint32_t H = m.config_.hiddenSize;
                                    const bool fusedE =
                                            !w.ffnGateUpExpsMoe.empty() &&
                                            w.ffnUpExps.empty();
                                    std::vector<float> gv(ff), uv(ff), gg(ff),
                                            dv(H);
                                    const float *x = ffnNorm;// token s=0
                                    for (uint32_t rr = 0; rr < eu; ++rr) {
                                        const int32_t e =
                                                gpu_.moeRouterIdxHost_[rr];
                                        const float wgt =
                                                gpu_.moeRouterWgtHost_[rr];
                                        if (e < 0) continue;
                                        const uint32_t ue =
                                                static_cast<uint32_t>(e);
                                        if (fusedE) {
                                            w.ffnGateUpExpsMoe.matMulVecRows(
                                                    x, ue * ff * 2, ff,
                                                    gv.data());
                                            w.ffnGateUpExpsMoe.matMulVecRows(
                                                    x, ue * ff * 2 + ff, ff,
                                                    uv.data());
                                        } else {
                                            w.ffnGateExps.matMulVecRows(
                                                    x, ue * ff, ff, gv.data());
                                            w.ffnUpExps.matMulVecRows(
                                                    x, ue * ff, ff, uv.data());
                                        }
                                        for (uint32_t i = 0; i < ff; ++i) {
                                            gg[i] = (gv[i] /
                                                     (1.0f + std::exp(-gv[i]))) *
                                                    uv[i];
                                        }
                                        w.ffnDownExpsMoe.matMulVecRows(
                                                gg.data(), ue * H, H,
                                                dv.data());
                                        std::fprintf(
                                                stderr,
                                                "[cpu ref L%u] r=%u e=%d "
                                                "wgt=%.6f "
                                                "gateUp[0..3]={%.6f %.6f %.6f "
                                                "%.6f} down[0..3]={%.6f %.6f "
                                                "%.6f %.6f}\n",
                                                layer, rr, e, wgt, gg[0],
                                                gg[1], gg[2], gg[3], dv[0],
                                                dv[1], dv[2], dv[3]);
                                    }
                                }
                            }
                            return true;
                        }
                        // ---- Fallback: full routed expert FFNs on the CPU ----
                        // buildExpertCache failed (device allocation) OR
                        // TINYCODER_MOE_FALLBACK=1 forced the old --cpu-moe
                        // path: reference router + the 8 routed experts into
                        // ffnOut (the GPU then adds the shared expert +
                        // residual).
                        bool gpuBatchDone = false;
#ifdef USE_CUDA
                        const char *gbEnv = std::getenv("TINYCODER_MOE_GPU_BATCH");
                        // Opt-in until the grouped GPU expert path is proven
                        // faster on the 35B hybrid; the CPU grouped path is
                        // the default.
                        const bool tryGpuBatch =
                                seqLen > 1 && gbEnv != nullptr &&
                                gbEnv[0] != '\0' && gbEnv[0] != '0';
                        if (tryGpuBatch) {
                            const uint32_t eu = m.config_.expertUsedCount;
                            const uint32_t ff = m.config_.expertFeedForwardLength;
                            const uint32_t H = m.config_.hiddenSize;
                            const size_t n = static_cast<size_t>(seqLen) * eu;
                            std::vector<int32_t> idx(n);
                            std::vector<float> wgt(n);
                            m.computeQwen35MoERouterOnly(ffnNorm, seqLen, H, w,
                                                         idx.data(), wgt.data());
                            const bool fused = !w.ffnGateUpExpsMoe.empty() &&
                                               w.ffnUpExps.empty();
                            const QuantizedMatrix &gate =
                                    fused ? w.ffnGateUpExpsMoe : w.ffnGateExps;
                            const QuantizedMatrix &up = w.ffnUpExps;
                            std::fill(ffnOut, ffnOut + static_cast<size_t>(seqLen) * H,
                                      0.0f);
                            std::string batchErr;
                            gpuBatchDone = gpu_.moeBatchExperts(
                                    gate.data.data(), gate.type,
                                    fused ? 2u * ff : ff,
                                    fused ? nullptr : up.data.data(), up.type,
                                    fused ? 0u : ff,
                                    w.ffnDownExpsMoe.data.data(),
                                    w.ffnDownExpsMoe.type, H, ffnNorm, ffnOut,
                                    seqLen, H, ff, idx.data(), wgt.data(), eu,
                                    m.config_.expertCount, batchErr);
                            if (!gpuBatchDone) {
                                std::fill(ffnOut,
                                          ffnOut + static_cast<size_t>(seqLen) * H,
                                          0.0f);
                            }
                        }
#endif
                        if (!gpuBatchDone) {
                            m.computeQwen35MoEFromLogits(ffnNorm, ffnOut, seqLen,
                                                         m.config_.hiddenSize, w);
                        }
                        // TINYCODER_DUMP_MOE=1: dump the CPU reference
                        // per-rank (s=0) gate/up/down for expert 0 to compare
                        // against the GPU cache path dumps.
                        {
                            const char *dnP = std::getenv("TINYCODER_DUMP_MOE");
                            if (dnP != nullptr && dnP[0] != '\0' &&
                                dnP[0] != '0' && layer == 0 && seqLen >= 1) {
                                // NB: moeRouterIdxHost_ is NOT populated in
                                // fallback mode (computeQwen35MoEFromLogits uses
                                // local tables), so only the aggregated ffnOut
                                // dump below is available for comparison.
                            }
                        }
                        // TINYCODER_DUMP_MOE=1: dump the CPU reference L0
                        // routed-expert output (token 0) for direct comparison
                        // against the GPU cache path `[gpu L0 moeOut]`.
                        {
                            const char *dnF = std::getenv("TINYCODER_DUMP_MOE");
                            if (dnF != nullptr && dnF[0] != '\0' &&
                                dnF[0] != '0' && layer == 0 && seqLen >= 1) {
                                std::fprintf(stderr,
                                             "[cpu L0 routed] ffnOut[0..3]={%.6f "
                                             "%.6f %.6f %.6f} norm=%.6f\n",
                                             ffnOut[0], ffnOut[1], ffnOut[2],
                                             ffnOut[3], ffnNorm[0]);
                            }
                        }
                        return true;
                    });
                    moeCpuEnabled_ = true;
                    // Two-phase variant used by the overlapped staged/resident
                    // prefill path: phase 0 fills the router tables only, then
                    // the driver enqueues the GPU resident experts, then phase
                    // 1 computes the non-resident experts on the CPU while the
                    // GPU kernels run.
                    gpu_.setMoeStageFn([this, &m](uint32_t layer,
                                                  const float *ffnNorm,
                                                  uint32_t seqLen,
                                                  int phase) -> bool {
                        const auto &w = m.layers_[layer];
                        const uint32_t eu = m.config_.expertUsedCount;
                        const size_t nPairs =
                                static_cast<size_t>(seqLen) * eu;
                        if (phase == 0) {
                            gpu_.moeRouterIdxHost_.resize(nPairs);
                            gpu_.moeRouterWgtHost_.resize(nPairs);
                            m.computeQwen35MoERouterOnly(
                                    ffnNorm, seqLen, m.config_.hiddenSize, w,
                                    gpu_.moeRouterIdxHost_.data(),
                                    gpu_.moeRouterWgtHost_.data());
                            if (!m.moeUsageCounts_.empty())
                                m.recordMoEUsage(
                                        layer, gpu_.moeRouterIdxHost_.data(),
                                        seqLen);
                            return true;
                        }
                        if (phase == 1) {
                            const int32_t slot = gpu_.residentHostSlot_;
                            if (slot < 0 ||
                                slot >= static_cast<int32_t>(
                                                gpu_.moeDownTableHost_.size()))
                                return false;
                            auto &downTab = gpu_.moeDownTableHost_[slot];
                            const size_t n = nPairs * m.config_.hiddenSize;
                            if (downTab.size() < n) downTab.resize(n);
                            std::fill(downTab.begin(), downTab.begin() + n,
                                      0.0f);
                            uint32_t maskWords = 0;
                            const uint64_t *mask = nullptr;
                            if (!m.moeResidentMask_.empty() &&
                                layer < m.moeResidentMask_.size()) {
                                const auto &mv = m.moeResidentMask_[layer];
                                mask = mv.data();
                                maskWords = static_cast<uint32_t>(mv.size());
                            }
                            m.computeQwen35MoENonResident(
                                    ffnNorm, downTab.data(), seqLen,
                                    m.config_.hiddenSize, w,
                                    gpu_.moeRouterIdxHost_.data(),
                                    gpu_.moeRouterWgtHost_.data(), mask,
                                    maskWords);
                            return true;
                        }
                        return false;
                    });
                    // upload() releases every partially-allocated device buffer
                    // on failure (GPUComputeUpload.cu failCleanup), so this retry
                    // starts from a clean device.
                    if (gpu_.upload(deviceLayers, geom,
                                    hostEmbedded ? nullptr : emb.data.data(),
                                    hostEmbedded ? 0u : emb.type,
                                    hostEmbedded ? 0u : embRowBytes,
                                    lmHeadQ, lmHeadType,
                                    lmHeadRowBytes, err, m.lmHead_.exl3)) {
                        // ---- Expert placement policy (2026-09-15) ----
                        // DEFAULT-ON (2026-09-17): the per-layer expert LRU
                        // cache is BUILT BY DEFAULT now that the correctness
                        // defects are fixed (per-layer down-expert quant types,
                        // wrong down-slice type dispatch, and the device-slot
                        // WAR race — all 12 GPU-parity + keyword tests pass on
                        // Ornith-1.5-35B-Q4_K_M and Qwen3.6-35B-A3B-UD-Q4_K_M
                        // with the cache on).  Earlier the cache thrashed: at
                        // ~44-55% hit rate it streamed ~500-600 MB/token of
                        // expert weights over PCIe, strictly worse than pure
                        // CPU — that made Option B (GPU trunk + CPU experts)
                        // the default.  When the working set fits (hot expert
                        // set, Q4/Q6 experts at ~1.6-2x CPU throughput) the
                        // cache is faster; with the WAR fix it is deterministic.
                        // TINYCODER_MOE_CACHE=0 disables it (Option B);
                        // TINYCODER_MOE_CACHE=1 is a no-op that still enables
                        // it (for scripts/docs that already set it);
                        // TINYCODER_MOE_FALLBACK=1 forces the CPU expert path
                        // even with the cache built.
                        //
                        // DEFAULT (2026-11-26): the device cache for K-quant /
                        // I-quant experts, CPU experts for native Q8_0 blobs.
                        //   * Q8_0 experts are exactly the checkpoint llama.cpp
                        //     runs with `-ncmoe 99`: the FFNs belong on the CPU
                        //     in RAM in the checkpoint's own 8-bit weights.  The
                        //     old Q8_0 -> Q4_K requantiser (which made the
                        //     published row 4-bit against llama.cpp's 8-bit) is
                        //     removed, and the device cache cannot take a
                        //     3.34 MB Q8_0 slot (every staged fill faults inside
                        //     cuMemcpyHtoDAsync; buildExpertCache refuses it).
                        //   * K-quant / I-quant experts are already native and
                        //     the same quant on both sides; the LRU cache is
                        //     faster there (Q4_K_M 35B short decode 46.4 vs
                        //     24.5 tok/s) and stays the default.  Q8_0 slots are
                        //     skipped by type, not because CPU is the only mode
                        //     ever wanted.
                        // TINYCODER_MOE_CACHE=0 forces CPU experts for every
                        // type; =1 requests the cache (still refused for Q8_0).
                        //
                        // Full offload (the whole model, experts included, fit
                        // the card) is a different mode and still uploads every
                        // expert matrix to the device.
                        const char *moeCacheEnv =
                                std::getenv("TINYCODER_MOE_CACHE");
                        const bool q8Experts =
                                !m.layers_.empty() &&
                                m.layers_[0].ffnGateExps.type == GGML_TYPE_Q8_0;
                        const bool moeCache =
                                !q8Experts &&
                                (moeCacheEnv == nullptr ||
                                 moeCacheEnv[0] == '\0' ||
                                 moeCacheEnv[0] != '0');
                        if (q8Experts && (moeCacheEnv == nullptr ||
                                          moeCacheEnv[0] == '\0')) {
                            std::fprintf(stderr,
                                         "[gpu] qwen35moe hybrid: native Q8_0 "
                                         "experts run on the CPU (llama.cpp "
                                         "-ncmoe placement; the device cache "
                                         "does not support 3.34 MB slots)\n");
                        }
                        bool cacheOk = false;
                        if (moeCache) {
                            cacheOk = gpu_.buildExpertCache(err);
                            if (!cacheOk) {
                                std::fprintf(stderr,
                                             "[gpu] qwen35moe expert cache "
                                             "build failed: %s\n",
                                             err.c_str());
                            }
                        }
                        uploaded_ = true;
                        std::fprintf(stderr,
                                     "[gpu] qwen35moe hybrid upload OK (GPU "
                                     "trunk + CPU experts%s)\n",
                                     cacheOk ? ", experts cached on GPU"
                                             : "");
                        // ---- Option D (static resident-expert offload) ----
                        // TINYCODER_MOE_RESIDENT=1: after the hybrid upload
                        // succeeded, run the profiling pass + build the static
                        // top-K resident-expert arenas on the GPU.  Runs with
                        // the adapter mutex held; buildResidentExpertPolicy
                        // must not re-enter the adapter (it uses the CPU path
                        // via forceCpuForward_ + resetCpuKVState).  On any
                        // failure it just disables Option D (Option B stays).
                        buildResidentExpertPolicy(m, err);
                        return true;
                    }
                }
                // Latch the failure.  upload() now releases its partially
                // allocated device buffers (GPUComputeUpload.cu failCleanup), and this
                // latch stops any later fresh session (kvCache_.pos == 0) from
                // re-attempting the doomed upload.  Without both, every
                // re-attempt re-allocates ~10 GB of VRAM and, before the leak
                // fix, leaked it, eventually exhausting host RAM for the CPU
                // fallback.
                gpuUnavailable_ = true;
                return false;
            }
            uploaded_ = true;
            return true;
        }

        bool forward(Model &m, const std::vector<int32_t> &tokens,
                     bool computeAllLogits, float *logitsOut, std::string &err) {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!uploaded_) {
                if (!ensureUploadedLocked(m, err)) {
                    gpuSessionOk_.store(false, std::memory_order_relaxed);
                    return false;
                }
                clearCudaFault();
            }
            // Start from a clean last-error slot: handled CUDA errors (a
            // cudaMalloc that fell back, an allocation probe) are supposed to
            // stay in that slot, and they must not be mistaken for a fault of
            // this forward.
            (void) cudaGetLastError();
            bool ok;
            if (m.config_.architecture == ARCH_QWEN35MOE) {
                ok = gpu_.forwardQwen35MoePrefix(tokens, computeAllLogits,
                                                 logitsOut, err);
            } else if (m.config_.architecture == ARCH_QWEN35) {
                ok = gpu_.forwardQwen35Prefix(tokens, computeAllLogits,
                                              logitsOut, err);
            } else {
                ok = gpu_.forward(tokens, computeAllLogits, logitsOut, err);
            }
            // A launch that never ran (no kernel image / rejected PTX) leaves
            // the runtime's last-error slot set and the output buffer untouched.
            // Without this check the forward returns true, the decoder reads
            // stale logits, and the benchmark times launches that all failed --
            // the issue #16 report (2,184 tok/s on a 15.7 GB model).
            if (ok) {
                latchCudaFault("GPU forward", cudaGetLastError());
                if (cudaFaulted()) {
                    err = cudaFaultText();
                    ok = false;
                }
            } else if (err.empty() && cudaFaulted()) {
                err = cudaFaultText();
            }
            if (!ok && !gpu_.contextFull()) {
                // A refused window is a request problem, not a GPU fault; the
                // caller reports it separately.
                std::fprintf(stderr, "[gpu] forward failed: %s\n",
                             err.empty() ? "no detail" : err.c_str());
            }
            gpuSessionOk_.store(ok, std::memory_order_relaxed);
            return ok;
        }

        // True only after a forward actually completed on the GPU.  The bench
        // uses it to refuse to publish CPU numbers for a run that asked for
        // the GPU path.
        bool gpuPathActive() {
            std::lock_guard<std::mutex> lk(mtx_);
            return uploaded_ && !gpuUnavailable_ &&
                   gpuSessionOk_.load(std::memory_order_relaxed);
        }

        // ---- Option D: build the static resident-expert policy (all trunks
        // + top-K most-used experts per layer, GPU-resident).  Called ONCE
        // from ensureUploadedLocked AFTER the hybrid retry succeeded (the
        // expert host geometry + moeCpuFn_ callback are live).  Steps:
        //   1. profile: TINYCODER_MOE_PROFILE=1 -> enable m.moeUsageCounts_,
        //      run N CPU forwards over representative prompts, count the
        //      routed expert selections per layer;
        //   2. budget: measure free VRAM, subtract the trunk+shared+overhead,
        //      divide by the per-resident-expert arena bytes to get the max
        //      number of resident experts ACROSS all layers;
        //   3. pick the global top-K most-used experts per layer (the policy:
        //      every layer gets the SAME budget share; layers with highly
        //      concentrated routing keep their hottest experts);
        //   4. store the mask (m.moeResidentMask_) + the id lists, call
        //      gpu_.setResidentPolicy + gpu_.buildResidentArenas + enable
        //      gpu_.residentEnabled_.
        // The profile phase must run withOUT the GPU (the GPU is not yet
        // uploaded — this is right after the hybrid upload, and the callback
        // is armed), so it uses the pure-CPU forward path.
        void buildResidentExpertPolicy(Model &m, std::string &err) {
            if (m.config_.architecture != ARCH_QWEN35MOE) return;
            const uint32_t numLayers = m.config_.numLayers;
            const uint32_t expertCount = m.config_.expertCount;
            if (numLayers == 0 || expertCount == 0) return;
            // ---- Staged resident split (route 2, TINYCODER_MOE_STAGE=f) ----
            // Stage the first f*expertCount experts of every layer into ONE
            // shared VRAM arena (contiguous H2D per layer) and let the CPU
            // compute the rest from DRAM at the same time.  Balanced at
            // f ~ 0.48: 16.4 GB over PCIe at 8.8 GB/s against 17.8 GB from
            // DRAM at 9.5 GB/s, ~1.9 s prefill.
            {
                const char *st = std::getenv("TINYCODER_MOE_STAGE");
                // NOTE: compare the PARSED value, not st[0] — "0.5" starts
                // with '0' and a first-character test silently disabled every
                // fractional fraction (measured: all f fell through to the
                // resident profiling path).
                // DEFAULT ON at the measured optimum (0.68): +12% prefill over
                // the pure CPU path (126 -> 141 pp512) with decode unchanged.
                // TINYCODER_MOE_STAGE=0 turns it off; any other value sets the
                // fraction.  A host-RAM guard below declines it when the pinned
                // mirror would not fit comfortably.
                // ON by default at the measured optimum: 126.3 -> 141.2
                // pp512 with decode unchanged, text gate PASS and moe_parity
                // 13/13.  TINYCODER_MOE_STAGE=0 disables, any other value
                // sets the fraction; the host-RAM guard below can decline it.
                // Default tuned with the batched MoE GEMM and static VRAM
                // resident slice: staged fraction trades PCIe copy against CPU
                // non-resident work; ~0.16 balances them on the 3090 (the
                // static slice carries most of the GPU expert work).
                double stageFrac = 0.16;
                if (st != nullptr) {
                    const double parsed = std::atof(st);
                    stageFrac = (parsed > 0.0) ? parsed : 0.0;
                }
                if (stageFrac > 0.0) {
                    double f = stageFrac;
                    if (!(f > 0.0 && f <= 1.0)) f = 0.16;
                    const uint32_t S = std::max<uint32_t>(
                            1u, static_cast<uint32_t>(std::llround(f * expertCount)));
                    // Host-RAM guard: the pinned mirror is
                    // nGpu x S x (2*gateSlice + downSlice) bytes.  Decline the
                    // mode (instead of thrashing) when available RAM is not at
                    // least 1.5x that plus 8 GB.
                    {
                        // MemAvailable, not MemFree.  `_SC_AVPHYS_PAGES` is
                        // MemFree, and on a build box that keeps its source tree
                        // in page cache that is a few GB while 100+ GB is
                        // reclaimable: the guard then declined the staged split
                        // (needs ~24 GB) on a machine with 117 GB available,
                        // costing the 35B-A3B row 141.2 -> 127.6 pp512.  The
                        // kernel reclaims the cache for a pinned mirror.
                        const auto memAvailableGb = []() -> double {
                            std::FILE *f = std::fopen("/proc/meminfo", "r");
                            if (f != nullptr) {
                                char line[256];
                                while (std::fgets(line, sizeof(line), f) != nullptr) {
                                    unsigned long long kb = 0;
                                    if (std::sscanf(line, "MemAvailable: %llu kB",
                                                    &kb) == 1) {
                                        std::fclose(f);
                                        return static_cast<double>(kb) * 1024.0 /
                                               1e9;
                                    }
                                }
                                std::fclose(f);
                            }
                            const long pages = sysconf(_SC_AVPHYS_PAGES);
                            const long psize = sysconf(_SC_PAGESIZE);
                            return (pages > 0 && psize > 0)
                                           ? static_cast<double>(pages) * psize / 1e9
                                           : 0.0;
                        };
                        const double availGb = memAvailableGb();
                        const double needGb =
                                (static_cast<double>(numLayers) * S * 3.4e6) / 1e9;
                        if (availGb > 0.0 && availGb < needGb * 1.5 + 8.0) {
                            std::fprintf(stderr,
                                         "[stage] declined: needs ~%.0f GB pinned, "
                                         "%.0f GB available\n",
                                         needGb, availGb);
                            m.moeUsageCounts_.clear();
                            return;
                        }
                    }
                    std::string berr;
                    if (!gpu_.buildStagedArena(S, berr)) {
                        std::fprintf(stderr, "[stage] %s\n", berr.c_str());
                        m.moeUsageCounts_.clear();
                        return;
                    }
                    gpu_.residentEnabled_ = true;
                    // Static VRAM resident slice: fill the free VRAM above the
                    // staged buffers with the last R experts of every layer.
                    // They never cross PCIe in prefill and serve the decode
                    // resident split too.
                    uint32_t Rstatic = 0;
                    uint32_t staticStart = 0;
                    {
                        size_t freeBytes = 0, totalBytes = 0;
                        const cudaError_t ce =
                                cudaMemGetInfo(&freeBytes, &totalBytes);
                        const uint64_t perExpert =
                                gpu_.residentPerExpertBytes();
                        const uint64_t margin =
                                static_cast<uint64_t>(1536) * 1024 * 1024;
                        if (ce == cudaSuccess && perExpert > 0 &&
                            freeBytes > margin && numLayers > 0 &&
                            (m.config_.hiddenSize & 255u) == 0u &&
                            (m.config_.expertFeedForwardLength & 255u) == 0u) {
                            const uint64_t budget = freeBytes - margin;
                            uint64_t maxTotal = budget / perExpert;
                            uint32_t perLayer = static_cast<uint32_t>(
                                    maxTotal / numLayers);
                            if (perLayer > expertCount - S)
                                perLayer = expertCount - S;
                            if (perLayer > 0) {
                                const uint32_t start = expertCount - perLayer;
                                std::string sberr;
                                if (gpu_.buildStaticResidentArena(
                                            perLayer, start, sberr)) {
                                    Rstatic = perLayer;
                                    staticStart = start;
                                } else {
                                    std::fprintf(stderr, "[static] %s\n",
                                                 sberr.c_str());
                                }
                            }
                        }
                    }
                    const uint32_t maskWords = (expertCount + 63u) / 64u;
                    // The mask vector is only sized later in the profiling
                    // path; sizing it here is required (the unsized version
                    // wrote out of bounds and crashed).
                    m.moeResidentMask_.assign(
                            numLayers, std::vector<uint64_t>(maskWords, 0));
                    decodeMask_.assign(
                            numLayers, std::vector<uint64_t>(maskWords, 0));
                    for (uint32_t L = 0; L < numLayers; ++L) {
                        m.moeResidentMask_[L].assign(maskWords, 0);
                        for (uint32_t e = 0; e < S && e < expertCount; ++e) {
                            m.moeResidentMask_[L][e / 64u] |=
                                    (uint64_t(1) << (e % 64u));
                        }
                        for (uint32_t i = 0; i < Rstatic; ++i) {
                            const uint32_t e = staticStart + i;
                            m.moeResidentMask_[L][e / 64u] |=
                                    (uint64_t(1) << (e % 64u));
                            decodeMask_[L][e / 64u] |=
                                    (uint64_t(1) << (e % 64u));
                        }
                    }
                    std::fprintf(stderr,
                                 "[stage] %u/%u experts per layer staged "
                                 "(f=%.2f, %.0f MB arena); CPU streams the rest\n",
                                 S, expertCount, f,
                                 static_cast<double>(S) * 3342336.0 / (1024.0 * 1024.0));
                    if (Rstatic > 0) {
                        std::fprintf(stderr,
                                     "[resident] %u/%u experts/layer static on "
                                     "GPU (ids %u..%u, %.0f MB); prefill GPU "
                                     "slice %u/%u\n",
                                     Rstatic, expertCount, staticStart,
                                     staticStart + Rstatic - 1,
                                     static_cast<double>(Rstatic) * numLayers *
                                             3342336.0 /
                                             (1024.0 * 1024.0),
                                     S + Rstatic, expertCount);
                    }
                    m.moeUsageCounts_.clear();
                    return;
                }
            }
            // The resident-arena (Option D) path stays strictly opt-in; the
            // staged split above is independent of it and is on by default.
            const char *opt = std::getenv("TINYCODER_MOE_RESIDENT");
            if (opt == nullptr || opt[0] == '\0' || opt[0] == '0') return;
            // ---- Type gate (2026-09-17): Option D is Q8_0-expert-only.
            // The Q4_K/Q6_K resident kernels are bit-exact (verified by
            // GPUCpuCompareTest.Q4K_Q6KKernelParityWithCPU), but measured on
            // Ornith-1.5-35B-Q4_K_M the split resident path is a 4.5x
            // REGRESSION vs Option B (0.32 vs 1.45 tg tok/s): the ~6-8
            // non-resident experts per layer run on the CPU with the
            // per-member scalar path instead of the grouped-batch path.
            // Q4_K_M therefore ALWAYS stays on Option B (grouped-batch CPU
            // experts); bailing here (before the expensive profiling pass)
            // makes TINYCODER_MOE_RESIDENT=1 on a Q4 model a clean, fast
            // no-op that merely prints this notice.
            if (numLayers > 0) {
                const uint32_t gateType = m.layers_[0].ffnGateExps.type;
                if (gateType != GGML_TYPE_Q8_0) {
                    std::fprintf(stderr,
                                 "[resident] expert type %u is not Q8_0: "
                                 "Option D is Q8_0-only (Q4_K/Q6_K residents "
                                 "measured as a 4.5x decode regression vs the "
                                 "grouped-batch Option B); keeping Option B "
                                 "permanently\n",
                                 gateType);
                    return;
                }
            }
            // ---- 1. Profiling pass ----
            // Enable the per-(layer, expert) usage counters.
            m.moeUsageCounts_.assign(numLayers, std::vector<uint64_t>(expertCount, 0));
            // Representative prompts to exercise the router (code + text mix).
            const std::vector<std::string> profilePrompts = {
                    "def fibonacci(n):\n    if n <= 1:\n        return n\n"
                    "    return fibonacci(n-1) + fibonacci(n-2)",
                    "The quadratic formula gives the roots of"
                    " ax^2+bx+c=0 as x = (-b +/- sqrt(b^2-4ac))/(2a).",
                    "class Graph:\n    def __init__(self):\n        "
                    "self.adj = {}\n    def add_edge(self, u, v):",
                    "Quantum entanglement is a physical phenomenon where"
                    " particles interact in ways such that the quantum state",
                    "static void quicksort(int *a, int lo, int hi) {\n"
                    "    if (lo >= hi) return;\n    int p = partition(a, lo, hi);",
            };
            // Run each prompt's first ~32 tokens through the pure-CPU path.
            // The CPU MoE path (forwardQwen35Layer -> computeQwen35MoE) records
            // the routed selections into moeUsageCounts_ directly whenever the
            // counters are armed — no GPU routing, no adapter re-entry.  We are
            // INSIDE ensureUploadedLocked (mtx_ HELD), so:
            //   * we must NOT call Model::clearKVCache() (it would call
            //     gpuClearKV -> adapter->clearKVCache -> re-lock mtx_ -> deadlock);
            //     instead poke the CPU-side cache only (resetCpuKVState);
            //   * we must NOT let Model::forward route into the GPU (adapter
            //     re-entry -> deadlock); forceCpuForward_ latches the CPU path.
            m.forceCpuForward_ = true;
            for (const auto &prompt: profilePrompts) {
                if (prompt.empty()) continue;
                std::vector<int32_t> toks = m.tokenize(prompt);
                if (toks.size() > 32) toks.resize(32);
                if (toks.empty()) continue;
                m.resetCpuKVState();
                (void) m.forward(toks, false);
            }
            m.forceCpuForward_ = false;
            m.resetCpuKVState();
            // ---- 2. VRAM budget ----
            // Ask the driver what the hybrid upload + arenas leave free.  The
            // GPUModel exposes no free-memory query; use cudaMemGetInfo here
            // (same context as the driver).
            size_t freeBytes = 0, totalBytes = 0;
            cudaError_t ce = cudaMemGetInfo(&freeBytes, &totalBytes);
            if (ce != cudaSuccess) {
                std::fprintf(stderr,
                             "[resident] cudaMemGetInfo failed: %s — "
                             "disabling Option D\n",
                             cudaGetErrorString(ce));
                m.moeUsageCounts_.clear();
                return;
            }
            // Per-resident-expert arena bytes = 2*gateSlice + downSlice
            // (gate/up [expertFF][H], down [H][expertFF]).
            const uint32_t expertFF = m.config_.expertFeedForwardLength;
            (void) expertFF;
            // Per-resident-expert arena bytes from the driver's recorded hybrid
            // geometry (expertRowBytesGate_/expertRowBytesDown_).
            const uint64_t perExpert = gpu_.residentPerExpertBytes();
            if (perExpert == 0) {
                m.moeUsageCounts_.clear();
                std::fprintf(stderr,
                             "[resident] no resident geometry — disabling\n");
                return;
            }
            // Keep 900 MB + 25% headroom for the trunk + shared expert + the
            // combine tables; the remainder funds the arenas.
            const uint64_t budget =
                    (freeBytes > static_cast<uint64_t>(1024ull * 1024 * 900))
                            ? (freeBytes - static_cast<uint64_t>(1024ull * 1024 * 900)) *
                                      3u / 4u
                            : 0;
            if (budget == 0) {
                m.moeUsageCounts_.clear();
                std::fprintf(stderr,
                             "[resident] VRAM budget exhausted — disabling\n");
                return;
            }
            const uint64_t maxResidentTotal = std::max<uint64_t>(budget / perExpert, 1);
            // ---- 3. Policy: distribute the budget across layers.  Each
            // layer gets floor(maxResidentTotal/numLayers) resident experts;
            // the per-layer top-K are the most-used experts from the profile.
            const uint32_t perLayerBudget = static_cast<uint32_t>(std::max<uint64_t>(
                    maxResidentTotal / numLayers, 1));
            std::vector<std::vector<uint32_t>> ids(numLayers);
            m.moeResidentMask_.assign(numLayers,
                                      std::vector<uint64_t>(0));
            const uint32_t maskWords = (expertCount + 63u) / 64u;
            uint64_t totalResident = 0;
            for (uint32_t L = 0; L < numLayers; ++L) {
                const auto &counts = m.moeUsageCounts_[L];
                // Rank experts by usage desc (stable by id for ties).
                std::vector<std::pair<uint64_t, uint32_t>> scored;
                scored.reserve(expertCount);
                for (uint32_t e = 0; e < expertCount; ++e) {
                    scored.emplace_back(counts[e], e);
                }
                std::partial_sort(scored.begin(),
                                  scored.begin() +
                                          std::min<uint32_t>(perLayerBudget,
                                                             expertCount),
                                  scored.end(),
                                  [](const auto &a, const auto &b) {
                                      if (a.first != b.first)
                                          return a.first > b.first;
                                      return a.second < b.second;
                                  });
                const uint32_t take = std::min<uint32_t>(perLayerBudget,
                                                         expertCount);
                auto &layerIds = ids[L];
                layerIds.reserve(take);
                m.moeResidentMask_[L].assign(maskWords, 0);
                for (uint32_t i = 0; i < take; ++i) {
                    const uint32_t e = scored[i].second;
                    layerIds.push_back(e);
                    m.moeResidentMask_[L][e / 64u] |=
                            (uint64_t(1) << (e % 64u));
                }
                totalResident += take;
            }
            // ---- 4. Store + build on the driver ----
            gpu_.setResidentPolicy(ids);
            std::string berr;
            if (!gpu_.buildResidentArenas(berr)) {
                std::fprintf(stderr, "[resident] buildResidentArenas: %s\n",
                             berr.c_str());
                m.moeUsageCounts_.clear();
                return;
            }
            gpu_.residentEnabled_ = true;
            std::fprintf(stderr,
                         "[resident] Option D active: %llu resident experts "
                         "across %u layers (budget %.0f MB, %llu bytes/expert, "
                         "per-layer cap %u)\n",
                         static_cast<unsigned long long>(totalResident), numLayers,
                         static_cast<double>(budget) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(perExpert),
                         perLayerBudget);
            m.moeUsageCounts_.clear();
            (void) err;
        }

        // Copy the GPU hidden state (partial offload) back to the host so the
        // CPU can continue the remaining layers.
        bool copyHiddenOut(float *hiddenOut, uint32_t seqLen, std::string &err) {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!uploaded_) return false;
            return gpu_.copyHiddenOut(hiddenOut, seqLen, err);
        }

        void clearKVCache() {
            std::lock_guard<std::mutex> lk(mtx_);
            if (uploaded_) gpu_.clearKVCache();
        }

        // Speculative decoding rollback: the verification forward advanced the
        // device write position past the rejected drafts; rewind it.
        void truncateKV(size_t newPos) {
            std::lock_guard<std::mutex> lk(mtx_);
            if (uploaded_) gpu_.truncateKV(newPos);
        }

        bool snapshotRecurrent() {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!uploaded_) return true;
            return gpu_.snapshotRecurrent();
        }

        bool restoreRecurrent() {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!uploaded_) return true;
            return gpu_.restoreRecurrent();
        }

        // True when the logits scratch is one row only (VRAM pressure); a
        // multi-token computeAllLogits forward cannot then fill every row.
        bool logitsCapOneRow() {
            std::lock_guard<std::mutex> lk(mtx_);
            return uploaded_ && gpu_.logitsCapOneRow();
        }

        // Public entry for explicit pre-upload (Model::gpuUploadIfEnabled).
        bool uploadIfEnabled(Model &m, std::string &err) {
            std::lock_guard<std::mutex> lk(mtx_);
            const bool ok = ensureUploadedLocked(m, err);
            if (ok) {
                // The upload's optional probes (expert-cache build, format
                // experiments) are allowed to fail and fall back; only the
                // kernel self-test gates the device, and it already ran.  A
                // fatal code latched by a handled probe must not fail the first
                // forward of a healthy upload.
                clearCudaFault();
            }
            return ok;
        }

        void destroy() {
            std::lock_guard<std::mutex> lk(mtx_);
            if (uploaded_) {
                gpu_.~GPUModel();
                new (&gpu_) GPUModel();
                uploaded_ = false;
            }
        }

        std::mutex mtx_;
        bool uploaded_ = false;
        // Latched once an upload attempt fails (e.g. model exceeds VRAM).  The
        // adapter then stays on the CPU path for the model's lifetime instead of
        // re-attempting the doomed upload on every fresh session.
        bool gpuUnavailable_ = false;
        // Set once the qwen35moe CPU-expert hybrid (--cpu-moe style) retry is
        // armed: the callback is registered on gpu_ and the expert matrices are
        // NOT uploaded.  Guards the retry from firing more than once.
        bool moeCpuEnabled_ = false;
        // Per-layer resident mask used at decode: only the static VRAM-resident
        // experts (the staged prefill slice is not valid at decode).  The
        // prefill mask lives in Model::moeResidentMask_ and covers staged +
        // static experts.
        std::vector<std::vector<uint64_t>> decodeMask_;
        // Set true after a forward completed on the GPU, false on any failed
        // or faulted one.  Read by Model::gpuPathActive()/tinycoder_bench.
        std::atomic<bool> gpuSessionOk_{false};
        gpu::GPUModel gpu_;
    };

    // ---- Model::GPU integration hooks (implemented here) ----

    // Opaque ModelGPUState definition (declared in Model.hpp).
    struct Model::ModelGPUState {
        ModelGPUAdapter *adapter = nullptr;
        ~ModelGPUState() {
            delete adapter;
            adapter = nullptr;
        }
    };

    // (ModelGPUState's own destructor is defined in class above.)

    bool Model::gpuForward(const std::vector<int32_t> &tokens, bool computeAllLogits,
                           float *logitsOut, std::string *errMsg) {
        if (!gpuState_) gpuState_ = new ModelGPUState();
        if (!gpuState_->adapter) gpuState_->adapter = new ModelGPUAdapter();
        std::string err;
        bool ok = gpuState_->adapter->forward(*this, tokens, computeAllLogits,
                                              logitsOut, err);
        if (!ok && err.empty()) {
            // A bare `false` used to reach the caller as "forward fallback to
            // CPU (no detail)", which hides an out-of-memory or an unsupported
            // shape.  Ask CUDA what happened before the error state is cleared.
            cudaError_t last = cudaGetLastError();
            err = std::string("GPU forward failed: ") +
                  (last == cudaSuccess ? std::string("no CUDA error recorded")
                                       : std::string(cudaGetErrorString(last)));
        }
        // A refused window is reported to the caller as a distinct state: the
        // CPU path cannot hold the request either, so forward() must not treat
        // this like a GPU fault and fall back.
        if (gpuState_->adapter->gpu_.contextFull()) gpuContextFull_ = true;
        if (errMsg && !err.empty()) *errMsg = std::move(err);
        return ok;
    }

    bool Model::gpuUploadIfEnabled(std::string *errMsg) {
        if (!gpu::gpuEnabled()) return false;
        // Inkling never uploads through the dense engine: its whole GPU path is
        // the inkling2 full-device graph.  An eager dense upload here fails on
        // its tensors and leaves the session marked GPU-unavailable, which is
        // what made `--gpu` refuse a run the Inkling path had already computed
        // (it reported "compute path: CPU" over 1 657 tok/s).  Report success
        // and let the first forward take the Inkling branch.
        // Muse-Glimmer likewise uses its own resident engine (single-card or
        // the two-card split).  A dense upload would copy the whole 15.7 GB
        // checkpoint onto card 0 first; at the base window it succeeds and
        // then leaves too little VRAM for the resident engine, silently
        // forcing the model onto the CPU path.
        if (config_.architecture == ARCH_INKLING2 ||
            config_.architecture == ARCH_INKLING2_LOOP ||
            config_.architecture == ARCH_MUSE_GLIMMER)
            return true;
        if (!gpuState_) gpuState_ = new ModelGPUState();
        if (!gpuState_->adapter) gpuState_->adapter = new ModelGPUAdapter();
        std::string err;
        bool ok = gpuState_->adapter->uploadIfEnabled(*this, err);
        if (errMsg && !err.empty()) *errMsg = std::move(err);
        return ok;
    }

    void Model::gpuClearKV() {
        if (gpuState_ && gpuState_->adapter) {
            gpuState_->adapter->clearKVCache();
        }
    }

    void Model::gpuTruncateKV(size_t newPos) {
        if (gpuState_ && gpuState_->adapter) {
            gpuState_->adapter->truncateKV(newPos);
        }
    }

    bool Model::gpuSnapshotRecurrent() {
        if (!gpuState_ || !gpuState_->adapter) return true;
        return gpuState_->adapter->snapshotRecurrent();
    }

    bool Model::gpuRestoreRecurrent() {
        if (!gpuState_ || !gpuState_->adapter) return true;
        return gpuState_->adapter->restoreRecurrent();
    }

    bool Model::gpuLogitsCapOneRow() const {
        if (!gpuState_ || !gpuState_->adapter) return false;
        return gpuState_->adapter->logitsCapOneRow();
    }

    uint32_t Model::gpuNGpuLayers() const {
        if (!gpuState_ || !gpuState_->adapter) return 0;
        std::lock_guard<std::mutex> lk(gpuState_->adapter->mtx_);
        return gpuState_->adapter->gpu_.numGpuLayers();
    }

    bool Model::gpuPathActive() const {
        // Inkling runs its own full-device graph and never uploads through
        // GPUModel, so its activity is the only thing to report here.
        if (inklingGpuRan_) return true;
        if (deepseek2GpuRan_) return true;
        if (gemma4GpuRan_) return true;
        if (doryGpuRan_) return true;
        if (museGpuRan_) return true;
        if (qwen4GpuRan_) return true;
        if (!gpuState_ || !gpuState_->adapter) return false;
        return gpuState_->adapter->gpuPathActive();
    }

    bool Model::gpuCopyHiddenOut(float *hiddenOut, uint32_t seqLen,
                                 std::string *errMsg) {
        if (!gpuState_ || !gpuState_->adapter) return false;
        std::string err;
        bool ok = gpuState_->adapter->copyHiddenOut(hiddenOut, seqLen, err);
        if (errMsg && !err.empty()) *errMsg = std::move(err);
        return ok;
    }

    void Model::gpuShutdown() {
        // Muse-Glimmer's resident/split weights and DFlash drafter are
        // process-wide caches keyed by Model address. Drop them with the Model
        // so an unload frees the VRAM before another model is loaded.
        musegpu::release(*this);
        if (gpuState_) {
            delete gpuState_;
            gpuState_ = nullptr;
        }
    }

}// namespace tinycoder

#endif// USE_CUDA
