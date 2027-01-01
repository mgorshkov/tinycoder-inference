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
#include "SIMDMatMulVec.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

namespace tinycoder {

    void Model::computeGemma4MoE(const float *ffnNorm, float *ffnOut,
                                 uint32_t seqLen, uint32_t hiddenSize,
                                 uint32_t intermediateSize,
                                 const LayerWeights &w) const {
        (void) intermediateSize;
        // Gemma4 MoE FFN with top-k expert routing.
        //
        // Architecture:
        //   1. Second pre-FFN norm (preFFWNorm2) applied to input
        //   2. Router (ffnGateInp) computes expert scores
        //   3. Top-k experts selected (k = expertUsedCount)
        //   4. For each selected expert:
        //      a. Gate+Up projection from ffnGateUpExps (fused gate+up per expert)
        //      b. GeGLU activation: gelu(gate) * up
        //      c. Down projection from ffnDownExps
        //   5. Weighted sum of expert outputs by routing probabilities
        //   6. Post-FFN norm 1 (postFFWNorm1)
        //   7. Post-FFN norm 2 (postFFWNorm2)
        //
        // Tensor layouts (after loadQuantized handles 3D→2D flattening):
        //   ffnGateUpExps: [expertCount * expertFF * 2, hiddenSize]
        //     - Expert e: rows [e * expertFF * 2, (e+1) * expertFF * 2)
        //       - Gate: rows [e * expertFF * 2, e * expertFF * 2 + expertFF)
        //       - Up:   rows [e * expertFF * 2 + expertFF, (e+1) * expertFF * 2)
        //   ffnDownExps: [expertCount * hiddenSize, expertFF]
        //     - Expert e: rows [e * hiddenSize, (e+1) * hiddenSize)
        //   ffnGateInp: [hiddenSize, expertCount] (router)

        uint32_t expertCount = config_.expertCount;
        uint32_t expertUsedCount = config_.expertUsedCount;
        uint32_t expertFF = config_.expertFeedForwardLength;

        if (expertCount == 0 || expertUsedCount == 0) {
            std::cerr << "[TinyCoder] computeGemma4MoE: MoE not configured" << std::endl;
            return;
        }

        // Temporary buffers per token
        std::vector<float> routerScores(expertCount);
        std::vector<float> gateBuf(expertFF);
        std::vector<float> upBuf(expertFF);
        std::vector<float> expertOut(hiddenSize);

        for (uint32_t s = 0; s < seqLen; ++s) {
            const float *inputPtr = ffnNorm + s * hiddenSize;

            // Step 1: Apply second pre-FFN norm (preFFWNorm2)
            std::vector<float> normedInput(hiddenSize);
            if (!w.preFFWNorm2.empty()) {
                rmsNormInPlace(inputPtr, normedInput.data(), w.preFFWNorm2.data(), hiddenSize);
            } else {
                std::memcpy(normedInput.data(), inputPtr, hiddenSize * sizeof(float));
            }

            // Step 2: Router - compute expert scores
            tinycoder::Array<float> routerOut = w.ffnGateInp.matMulVec(normedInput.data());
            std::memcpy(routerScores.data(), routerOut.data(), expertCount * sizeof(float));

            // Step 3: Select top-k experts
            // Build list of (score, expert_idx) pairs
            std::vector<std::pair<float, uint32_t>> scoredExperts(expertCount);
            for (uint32_t e = 0; e < expertCount; ++e) {
                scoredExperts[e] = {routerScores[e], e};
            }
            // Partial sort to get top-k
            std::partial_sort(scoredExperts.begin(), scoredExperts.begin() + expertUsedCount,
                              scoredExperts.end(),
                              [](const auto &a, const auto &b) { return a.first > b.first; });

            // Step 4-5: Compute expert outputs and combine
            std::fill(expertOut.begin(), expertOut.end(), 0.0f);

            for (uint32_t r = 0; r < expertUsedCount; ++r) {
                uint32_t expertIdx = scoredExperts[r].second;
                float routingWeight = scoredExperts[r].first;

                // Step 4a: Gate+Up projection for this expert
                // Gate: rows [expertIdx * expertFF * 2, expertIdx * expertFF * 2 + expertFF)
                tinycoder::Array<float> gateRow = w.ffnGateUpExps.matMulVecRows(
                        normedInput.data(),
                        expertIdx * expertFF * 2,
                        expertFF);
                std::memcpy(gateBuf.data(), gateRow.data(), expertFF * sizeof(float));

                // Up: rows [expertIdx * expertFF * 2 + expertFF, (expertIdx+1) * expertFF * 2)
                tinycoder::Array<float> upRow = w.ffnGateUpExps.matMulVecRows(
                        normedInput.data(),
                        expertIdx * expertFF * 2 + expertFF,
                        expertFF);
                std::memcpy(upBuf.data(), upRow.data(), expertFF * sizeof(float));

                // Step 4b: GeGLU activation: gelu(gate) * up
                geluInPlace(gateBuf.data(), expertFF);
                for (uint32_t i = 0; i < expertFF; ++i) {
                    gateBuf[i] *= upBuf[i];
                }

                // Step 4c: Down projection for this expert
                // rows [expertIdx * hiddenSize, (expertIdx+1) * hiddenSize)
                tinycoder::Array<float> downRow = w.ffnDownExps.matMulVecRows(
                        gateBuf.data(),
                        expertIdx * hiddenSize,
                        hiddenSize);

                // Step 5: Weighted sum (routing weight * expert output)
                float weight = routingWeight;
                for (uint32_t i = 0; i < hiddenSize; ++i) {
                    expertOut[i] += weight * downRow.data()[i];
                }
            }

            // Step 6-7: Post-FFN norms
            float *outPtr = ffnOut + s * hiddenSize;
            if (!w.postFFWNorm1.empty()) {
                rmsNormInPlace(expertOut.data(), outPtr, w.postFFWNorm1.data(), hiddenSize);
            } else {
                std::memcpy(outPtr, expertOut.data(), hiddenSize * sizeof(float));
            }
            if (!w.postFFWNorm2.empty()) {
                rmsNormInPlace(outPtr, outPtr, w.postFFWNorm2.data(), hiddenSize);
            }
        }
    }

    void Model::computeQwen35MoE(const float *ffnNorm, float *ffnOut,
                                 uint32_t seqLen, uint32_t hiddenSize,
                                 uint32_t intermediateSize,
                                 const LayerWeights &w,
                                 uint32_t layer) const {
        (void) intermediateSize;
        // Qwen35MoE MoE FFN with softmax-gated top-k expert routing + shared
        // expert.
        //
        //   1. Router logits = ffn_gate_inp @ x         [expertCount]
        //   2. probs = softmax(logits)                   (over ALL experts)
        //   3. top-k (expertUsedCount) experts by probs
        //   4. weights = probs[selected] RE-NORMALIZED (sum to 1)
        //   5. per expert: gate/up = ffn_gate_exps/ffn_up_exps @ x, SwiGLU,
        //      down = ffn_down_exps @ silu(gate)*up; out += weight[e] * down
        //   6. shared expert: ffn_*_shexp @ x with sigmoid(ffn_gate_inp_shexp @ x)
        //
        // Tensor layouts (after loadQuantized flattens 3D→2D):
        //   ffnGateExps/ffnUpExps: [expertCount * expertFF, hiddenSize]
        //     - Expert e: rows [e * expertFF, (e+1) * expertFF)
        //   ffnDownExpsMoe: [expertCount * hiddenSize, expertFF]
        //     - Expert e: rows [e * hiddenSize, (e+1) * hiddenSize)
        //   ffnGateInpMoe: [hiddenSize, expertCount] (router)
        //

        uint32_t expertCount = config_.expertCount;
        uint32_t expertUsedCount = config_.expertUsedCount;
        uint32_t expertFF = config_.expertFeedForwardLength;
        uint32_t sharedExpertFF = config_.expertSharedFeedForwardLength;

        if (expertCount == 0 || expertUsedCount == 0) {
            std::cerr << "[TinyCoder] computeQwen35MoE: MoE not configured" << std::endl;
            return;
        }

        // Temporary buffers per token
        std::vector<float> routerLogits(expertCount);
        std::vector<float> gateBuf(expertFF);
        std::vector<float> upBuf(expertFF);
        std::vector<float> expertOut(hiddenSize);
        // Option D profile: when moeUsageCounts_ is armed, record the
        // per-(token, rank) routed selections for recordMoEUsage() after the
        // token loop (the counters are indexed by the caller's LAYER).
        std::vector<int32_t> routedIdx;
        if (!moeUsageCounts_.empty()) {
            routedIdx.resize(static_cast<size_t>(seqLen) * expertUsedCount);
        }

        for (uint32_t s = 0; s < seqLen; ++s) {
            const float *inputPtr = ffnNorm + s * hiddenSize;

            // Step 1: Router logits
            w.ffnGateInpMoe.matMulVec(inputPtr, routerLogits.data());

            float maxL = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < expertCount; ++e) {
                maxL = std::max(maxL, routerLogits[e]);
            }
            double sumExp = 0.0;
            std::vector<float> probs(expertCount);
            for (uint32_t e = 0; e < expertCount; ++e) {
                probs[e] = std::exp(static_cast<double>(routerLogits[e]) - maxL);
                sumExp += probs[e];
            }
            const float invSum = static_cast<float>(1.0 / sumExp);
            for (uint32_t e = 0; e < expertCount; ++e) {
                probs[e] *= invSum;
            }

            // Step 3: select top-k by probability (descending).
            std::vector<std::pair<float, uint32_t>> scoredExperts(expertCount);
            for (uint32_t e = 0; e < expertCount; ++e) {
                scoredExperts[e] = {probs[e], e};
            }
            std::partial_sort(scoredExperts.begin(),
                              scoredExperts.begin() + expertUsedCount,
                              scoredExperts.end(),
                              [](const auto &a, const auto &b) { return a.first > b.first; });
            // Static resident-expert profiling (Option D, TINYCODER_MOE_PROFILE):
            // collect this token's routed selections into the layer table.
            if (!moeUsageCounts_.empty()) {
                for (uint32_t r = 0; r < expertUsedCount; ++r) {
                    routedIdx[static_cast<size_t>(s) * expertUsedCount + r] =
                            static_cast<int32_t>(scoredExperts[r].second);
                }
            }

            double wsum = 0.0;
            for (uint32_t r = 0; r < expertUsedCount; ++r) {
                wsum += scoredExperts[r].first;
            }
            const float wsumClamped = static_cast<float>(std::max(wsum, 6.103515625e-5));

            // Step 5: compute expert outputs and combine.
            std::fill(expertOut.begin(), expertOut.end(), 0.0f);
            {
                // Per-expert down buffers hold hiddenSize floats (not expertFF).
                std::vector<float> downBuf(hiddenSize);
                const bool fused =
                        !w.ffnGateUpExpsMoe.empty() && w.ffnUpExps.empty();
                const QuantizedMatrix &gateM =
                        fused ? w.ffnGateUpExpsMoe : w.ffnGateExps;
                const QuantizedMatrix *upM =
                        fused ? nullptr : &w.ffnUpExps;
                for (uint32_t r = 0; r < expertUsedCount; ++r) {
                    uint32_t expertIdx = scoredExperts[r].second;
                    float routingWeight = scoredExperts[r].first / wsumClamped;

                    if (fused) {
                        // gate half: [e*ff*2, e*ff*2+ff); up half: [e*ff*2+ff, ...)
                        gateM.matMulVecRows(inputPtr, expertIdx * expertFF * 2,
                                            expertFF, gateBuf.data());
                        gateM.matMulVecRows(inputPtr,
                                            expertIdx * expertFF * 2 + expertFF,
                                            expertFF, upBuf.data());
                    } else {
                        // separate gate/up
                        if (upM == nullptr) {
                            continue;
                        }
                        gateM.matMulVecRows(inputPtr, expertIdx * expertFF,
                                            expertFF, gateBuf.data());
                        upM->matMulVecRows(inputPtr, expertIdx * expertFF,
                                           expertFF, upBuf.data());
                    }

                    // SwiGLU: silu(gate) * up
                    for (uint32_t i = 0; i < expertFF; ++i) {
                        gateBuf[i] =
                                (gateBuf[i] / (1.0f + std::exp(-gateBuf[i]))) *
                                upBuf[i];
                    }

                    // Down projection
                    w.ffnDownExpsMoe.matMulVecRows(gateBuf.data(),
                                                   expertIdx * hiddenSize,
                                                   hiddenSize, downBuf.data());
                    for (uint32_t i = 0; i < hiddenSize; ++i) {
                        expertOut[i] += routingWeight * downBuf[i];
                    }
                }
            }

            if (!w.ffnGateShexp.empty() && !w.ffnUpShexp.empty() &&
                !w.ffnDownShexp.empty()) {
                float sharedGateWeight = 1.0f;
                if (!w.ffnGateInpShexp.empty()) {
                    float g = 0.0f;
                    w.ffnGateInpShexp.matMulVec(inputPtr, &g);
                    sharedGateWeight = 1.0f / (1.0f + std::exp(-g));// sigmoid
                }

                std::vector<float> sharedGate(sharedExpertFF);
                std::vector<float> sharedUp(sharedExpertFF);
                w.ffnGateShexp.matMulVec(inputPtr, sharedGate.data());
                w.ffnUpShexp.matMulVec(inputPtr, sharedUp.data());
                for (uint32_t i = 0; i < sharedExpertFF; ++i) {
                    sharedGate[i] =
                            (sharedGate[i] / (1.0f + std::exp(-sharedGate[i]))) *
                            sharedUp[i];
                }
                std::vector<float> sharedDown(hiddenSize);
                w.ffnDownShexp.matMulVec(sharedGate.data(), sharedDown.data());
                for (uint32_t i = 0; i < hiddenSize; ++i) {
                    expertOut[i] += sharedGateWeight * sharedDown[i];
                }
            }

            // Write output
            std::memcpy(ffnOut + s * hiddenSize, expertOut.data(),
                        hiddenSize * sizeof(float));
        }
        // Option D profiling: record the routed selections for this layer
        // (only when the counters are armed AND a real layer index was given).
        if (!routedIdx.empty() && layer != 0xFFFFFFFFu) {
            recordMoEUsage(layer, routedIdx.data(), seqLen);
        }
    }

    void Model::computeQwen35MoERouterOnly(const float *ffnNorm, uint32_t seqLen,
                                           uint32_t hiddenSize,
                                           const LayerWeights &w,
                                           int32_t *expertIdxOut,
                                           float *expertWgtOut) const {
        // CPU-side ROUTER ONLY (hybrid GPU-expert mode): identical selection
        // math to computeQwen35MoEFromLogits' reference router (fp32
        // ffnGateInpMoe @ norm + double softmax + stable-by-index top-k +
        // renormalize with the norm_w clamp), writing the per-(token, rank)
        // tables WITHOUT running the expert FFNs — those run on the GPU via
        // the per-layer expert cache (GPUComputeMoE.cu ensureExpertCached).
        uint32_t expertCount = config_.expertCount;
        uint32_t expertUsedCount = config_.expertUsedCount;
        const uint32_t eu = expertUsedCount;
        if (expertCount == 0 || eu == 0) return;

        std::vector<float> probs(expertCount);
        std::vector<std::pair<float, uint32_t>> scored(expertCount);
        // Router logits for ALL tokens in one dispatch when the router matrix
        // is F32 (the qwen35moe case): matMulVecBatchF32_SIMD is the
        // weight-stationary register-tiled AVX2 kernel (the weight rows are
        // streamed once and reused across all seqLen tokens, and each 8-row
        // tile accumulates into four __m256 FMA chains, parallelized over
        // tiles across the pool).  This replaced the per-token scalar fp64
        // matMulVec loop (the dominant CPU cost of the hybrid GPU callback:
        // ~17.4 ms/token prefill).  The selection math below is unchanged and
        // runs per token on the same flat [seqLen][expertCount] logits layout
        // the per-token loop used, so every router path (batched prefill,
        // single-token decode, pure-CPU reference) produces bit-identical
        // selections.  Non-F32 routers (Q8_0 etc.) and forceScalar fall back
        // to the per-token matMulVec below.
        std::vector<float> routerLogits(static_cast<size_t>(seqLen) *
                                        expertCount);
        // Measured on Ornith-1.5-35B-A3B (512 tokens, 256x2048 F32 router):
        // the weight-stationary batch kernel took 12.8 ms/layer here while the
        // per-token matVec loop from computeQwen35MoEFromLogits takes 4.5
        // ms/layer (the 2 MB router stays in L3 across the 512 tokens), so the
        // batch path is opt-in now instead of the default.
        static const bool routerBatchEnv = [] {
            const char *e = std::getenv("TINYCODER_ROUTER_BATCH");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        const bool routerBatched =
                routerBatchEnv && w.ffnGateInpMoe.type == GGML_TYPE_F32 &&
                !forceScalarPath() &&
                matMulVecBatchF32_SIMD(
                        reinterpret_cast<const float *>(
                                w.ffnGateInpMoe.data.data()),
                        ffnNorm, seqLen, expertCount, hiddenSize,
                        routerLogits.data());
        if (!routerBatched) {
            for (uint32_t s = 0; s < seqLen; ++s) {
                const float *x = ffnNorm + static_cast<size_t>(s) * hiddenSize;
                w.ffnGateInpMoe.matMulVec(
                        x, routerLogits.data() + static_cast<size_t>(s) * expertCount);
            }
        }
        for (uint32_t s = 0; s < seqLen; ++s) {
            const float *routerLogitsS =
                    routerLogits.data() + static_cast<size_t>(s) * expertCount;
            float maxL = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < expertCount; ++e) {
                maxL = std::max(maxL, routerLogitsS[e]);
            }
            double sumExp = 0.0;
            for (uint32_t e = 0; e < expertCount; ++e) {
                probs[e] =
                        std::exp(static_cast<double>(routerLogitsS[e]) - maxL);
                sumExp += probs[e];
            }
            const float invSum = static_cast<float>(1.0 / sumExp);
            for (uint32_t e = 0; e < expertCount; ++e) {
                probs[e] *= invSum;
            }
            for (uint32_t e = 0; e < expertCount; ++e) {
                scored[e] = {probs[e], e};
            }
            std::partial_sort(scored.begin(), scored.begin() + eu, scored.end(),
                              [](const auto &a, const auto &b) {
                                  return a.first > b.first;
                              });
            double wsum = 0.0;
            for (uint32_t r = 0; r < eu; ++r) {
                wsum += scored[r].first;
            }
            const float wsumClamped =
                    static_cast<float>(std::max(wsum, 6.103515625e-5));
            for (uint32_t r = 0; r < eu; ++r) {
                expertIdxOut[static_cast<size_t>(s) * eu + r] =
                        static_cast<int32_t>(scored[r].second);
                expertWgtOut[static_cast<size_t>(s) * eu + r] =
                        scored[r].first / wsumClamped;
            }
        }
    }

    void Model::recordMoEUsage(uint32_t layer, const int32_t *expertIdx,
                               uint32_t seqLen) const {
        // Static resident-expert profiling (TINYCODER_MOE_PROFILE=1): count
        // routed expert selections per layer so the adapter can build the
        // top-K resident policy.  No-ops when profiling is off (the counters
        // vector is empty then).
        if (layer >= moeUsageCounts_.size()) return;
        auto &counts = moeUsageCounts_[layer];
        const uint32_t eu = config_.expertUsedCount;
        if (eu == 0 || counts.empty()) return;
        for (uint32_t s = 0; s < seqLen; ++s) {
            const int32_t *row = expertIdx + static_cast<size_t>(s) * eu;
            for (uint32_t r = 0; r < eu; ++r) {
                const int32_t e = row[r];
                if (e < 0 || e >= static_cast<int32_t>(counts.size())) continue;
                ++counts[static_cast<size_t>(e)];
            }
        }
    }

    void Model::computeQwen35MoENonResident(const float *ffnNorm, float *ffnOut,
                                            uint32_t seqLen, uint32_t hiddenSize,
                                            const LayerWeights &w,
                                            const int32_t *expertIdx,
                                            const float *expertWgt,
                                            const uint64_t *residentMask,
                                            uint32_t maskWords) const {
        // Static-resident-expert split (Option D): the CPU computes ONLY the
        // routed experts NOT resident on the GPU.  The router tables come from
        // the caller (computeQwen35MoERouterOnly); each non-resident expert's
        // FFN runs with the SAME bit-exact math as computeQwen35MoEFromLogits
        // (fused or separate gate/up, SwiGLU, down, weighted partial slabs,
        // rank-order reduction).  Resident experts are the GPU's job; the
        // shared expert is excluded (GPU adds it).  ffnOut must be pre-zeroed
        // by the caller; contributions accumulate in rank order.
        uint32_t expertCount = config_.expertCount;
        uint32_t expertUsedCount = config_.expertUsedCount;
        uint32_t expertFF = config_.expertFeedForwardLength;
        const uint32_t eu = expertUsedCount;
        if (expertCount == 0 || eu == 0) return;
        // expertWgt is the full per-token routing weight table; the per-expert
        // weight used here is looked up by (s, rank) below via the caller's
        // weight array (residentMask splits), so the direct parameter is unused.
        (void) expertWgt;

        const bool fused = !w.ffnGateUpExpsMoe.empty() && w.ffnUpExps.empty();
        const QuantizedMatrix &gateM = fused ? w.ffnGateUpExpsMoe : w.ffnGateExps;
        const QuantizedMatrix *upM = fused ? nullptr : &w.ffnUpExps;

        const auto isResident = [&](uint32_t e) -> bool {
            const size_t wordIdx = e / 64;
            const uint32_t bitIdx = e % 64;
            if (wordIdx >= maskWords) return false;
            return (residentMask[wordIdx] >> bitIdx) & 1u;
        };

        // Unweighted down table in RANK-MAJOR layout:
        //   downOut[(r * seqLen + s) * hiddenSize + i]
        // Rank r's whole [seqLen][hiddenSize] slab is contiguous, matching the
        // GPU accumulation pass (per-rank kQ35MoeAccumScaled in rank order
        // 0..eu-1 reads down[r*seqLen*H + s*H + i]), so mixed CPU+GPU ranks
        // compose to the exact reference accumulation order.
        auto typeBytes = [](uint32_t t) -> uint32_t { return ggmlTypeSize(t); };
        auto rowBytesFor = [&](const QuantizedMatrix &m) -> uint64_t {
            const uint32_t bs = ggmlBlockSize(m.type);
            const uint64_t bpr = (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
            return bpr * typeBytes(m.type);
        };
        auto batchMat = [&](const QuantizedMatrix &m, const uint8_t *w,
                            const float *x, uint32_t n, uint32_t rows,
                            uint32_t cols, float *out) -> bool {
            switch (m.type) {
                case GGML_TYPE_Q4_K:
                    return matMulVecBatchQ4K_SIMD(w, x, n, rows, cols, out);
                case GGML_TYPE_Q6_K:
                    return matMulVecBatchQ6K_SIMD(w, x, n, rows, cols, out);
                case GGML_TYPE_Q5_K:
                    return matMulVecBatchQ5K_SIMD(w, x, n, rows, cols, out);
                case GGML_TYPE_Q3_K:
                    return matMulVecBatchQ3K_SIMD(w, x, n, rows, cols, out);
                case GGML_TYPE_Q8_0:
                    return matMulVecBatchQ8_0_SIMD(w, x, n, rows, cols, out);
                default:
                    return false;
            }
        };

        // Q8_0 fast path (2026-12-16): mirror computeQwen35MoEFromLogits'
        // grouped kernel across ALL ranks at once.  The old loop below groups
        // tokens by expert WITHIN each rank, so an expert selected at several
        // ranks is read from DRAM once per rank (up to 8x the weight traffic)
        // and each group is tiny.  One matMulVecBatchQ8_0Groups_SIMD dispatch
        // per matrix reads every non-resident expert's weights once for all
        // its (token, rank) members; the down output writes straight into the
        // rank-major combined table via the member pair index, so the bits are
        // the same per-(token, row) Q8_0 math and no extra scatter is needed.
        bool groupedDone = false;
        if (!forceScalarPath() && !fused && upM != nullptr &&
            gateM.type == GGML_TYPE_Q8_0 &&
            upM->type == GGML_TYPE_Q8_0 &&
            w.ffnDownExpsMoe.type == GGML_TYPE_Q8_0 &&
            (hiddenSize % 32u) == 0 && (expertFF % 32u) == 0) {
            static thread_local std::vector<uint32_t> gExpert, gFirst,
                    gCount, memberSelf, memberXRow, memberOut;
            static thread_local std::vector<uint32_t> counts, cursor, bounds;
            gExpert.clear();
            gFirst.clear();
            gCount.clear();
            memberSelf.clear();
            memberXRow.clear();
            memberOut.clear();
            counts.assign(expertCount, 0);
            uint32_t nPairs = 0;
            for (uint32_t s = 0; s < seqLen; ++s) {
                for (uint32_t r = 0; r < eu; ++r) {
                    const int32_t e0 =
                            expertIdx[static_cast<size_t>(s) * eu + r];
                    if (e0 < 0 ||
                        isResident(static_cast<uint32_t>(e0)))
                        continue;
                    ++counts[static_cast<uint32_t>(e0)];
                    ++nPairs;
                }
            }
            if (nPairs > 0) {
                bounds.resize(expertCount + 1);
                bounds[0] = 0;
                for (uint32_t e = 0; e < expertCount; ++e)
                    bounds[e + 1] = bounds[e] + counts[e];
                gExpert.reserve(expertCount);
                gFirst.reserve(expertCount);
                gCount.reserve(expertCount);
                for (uint32_t e = 0; e < expertCount; ++e) {
                    if (counts[e] == 0) continue;
                    gExpert.push_back(e);
                    gFirst.push_back(bounds[e]);
                    gCount.push_back(counts[e]);
                }
                cursor.assign(expertCount, 0);
                memberSelf.resize(nPairs);
                memberXRow.resize(nPairs);
                memberOut.resize(nPairs);
                for (uint32_t s = 0; s < seqLen; ++s) {
                    for (uint32_t r = 0; r < eu; ++r) {
                        const int32_t e0 =
                                expertIdx[static_cast<size_t>(s) * eu + r];
                        if (e0 < 0 ||
                            isResident(static_cast<uint32_t>(e0)))
                            continue;
                        const uint32_t ue = static_cast<uint32_t>(e0);
                        const uint32_t g = bounds[ue] + cursor[ue]++;
                        memberSelf[g] = g;
                        memberXRow[g] = s;
                        memberOut[g] = r * seqLen + s;
                    }
                }
                const uint32_t nGroups =
                        static_cast<uint32_t>(gExpert.size());
                std::vector<float> gateBuf(
                        static_cast<size_t>(nPairs) * expertFF);
                std::vector<float> upBuf(
                        static_cast<size_t>(nPairs) * expertFF);
                const uint64_t gRB = rowBytesFor(gateM);
                const uint64_t uRB = rowBytesFor(*upM);
                const uint64_t dRB = rowBytesFor(w.ffnDownExpsMoe);
                bool ok = matMulVecBatchQ8_0Groups_SIMD(
                        gateM.data.data(), expertFF, gRB, gExpert.data(),
                        gFirst.data(), gCount.data(), nGroups,
                        memberSelf.data(), memberXRow.data(), nPairs, ffnNorm,
                        hiddenSize, gateBuf.data());
                if (ok)
                    ok = matMulVecBatchQ8_0Groups_SIMD(
                            upM->data.data(), expertFF, uRB, gExpert.data(),
                            gFirst.data(), gCount.data(), nGroups,
                            memberSelf.data(), memberXRow.data(), nPairs,
                            ffnNorm, hiddenSize, upBuf.data());
                if (ok) {
                    float *const gBase = gateBuf.data();
                    const float *const uBase = upBuf.data();
                    ThreadPool::current().parallelForSlab(
                            0, nPairs, [&, gBase, uBase](uint32_t p) {
                                float *g = gBase +
                                           static_cast<size_t>(p) * expertFF;
                                const float *u = uBase +
                                                 static_cast<size_t>(p) *
                                                         expertFF;
                                for (uint32_t i = 0; i < expertFF; ++i)
                                    g[i] = (g[i] /
                                            (1.0f + std::exp(-g[i]))) *
                                           u[i];
                            });
                    ok = matMulVecBatchQ8_0Groups_SIMD(
                            w.ffnDownExpsMoe.data.data(), hiddenSize, dRB,
                            gExpert.data(), gFirst.data(), gCount.data(),
                            nGroups, memberOut.data(), memberSelf.data(),
                            nPairs, gateBuf.data(), expertFF, ffnOut);
                }
                if (ok) groupedDone = true;
            } else {
                groupedDone = true;
            }
        }

        if (!groupedDone) {
            std::vector<float> xg, gg, ug, dg;
            for (uint32_t r = 0; r < eu; ++r) {
                float *outRank = ffnOut + static_cast<size_t>(r) * seqLen * hiddenSize;
                // Group this rank's tokens by expert.  The expert FFN is then a
                // weight-stationary batch GEMM over the group instead of one
                // mat-vec per token (the prefill bottleneck).
                std::vector<std::vector<uint32_t>> byExpert(expertCount);
                for (uint32_t s = 0; s < seqLen; ++s) {
                    const int32_t e0 = expertIdx[static_cast<size_t>(s) * eu + r];
                    if (e0 < 0 || isResident(static_cast<uint32_t>(e0))) continue;
                    byExpert[static_cast<uint32_t>(e0)].push_back(s);
                }
                for (uint32_t ue = 0; ue < expertCount; ++ue) {
                    const auto &toks = byExpert[ue];
                    if (toks.empty()) continue;
                    const uint32_t n = static_cast<uint32_t>(toks.size());
                    const uint32_t gRows0 = ue * expertFF;
                    const uint32_t dRows0 = ue * hiddenSize;
                    const uint64_t gRowBytes = rowBytesFor(gateM);
                    const uint64_t dRowBytes = rowBytesFor(w.ffnDownExpsMoe);
                    if (n == 1 || forceScalarPath()) {
                        std::vector<float> g(expertFF), u(expertFF), d(hiddenSize);
                        for (uint32_t ti = 0; ti < n; ++ti) {
                            const uint32_t s = toks[ti];
                            const float *x = ffnNorm + static_cast<size_t>(s) * hiddenSize;
                            if (fused) {
                                gateM.matMulVecRows(x, gRows0 * 2, expertFF, g.data());
                                gateM.matMulVecRows(x, gRows0 * 2 + expertFF, expertFF, u.data());
                            } else {
                                gateM.matMulVecRows(x, gRows0, expertFF, g.data());
                                upM->matMulVecRows(x, gRows0, expertFF, u.data());
                            }
                            for (uint32_t i = 0; i < expertFF; ++i)
                                g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                            w.ffnDownExpsMoe.matMulVecRows(g.data(), dRows0, hiddenSize, d.data());
                            std::memcpy(outRank + static_cast<size_t>(s) * hiddenSize,
                                        d.data(), hiddenSize * sizeof(float));
                        }
                        continue;
                    }
                    xg.resize(static_cast<size_t>(n) * hiddenSize);
                    for (uint32_t ti = 0; ti < n; ++ti) {
                        std::memcpy(xg.data() + static_cast<size_t>(ti) * hiddenSize,
                                    ffnNorm + static_cast<size_t>(toks[ti]) * hiddenSize,
                                    hiddenSize * sizeof(float));
                    }
                    bool ok = false;
                    if (fused) {
                        gg.resize(static_cast<size_t>(n) * 2 * expertFF);
                        ok = batchMat(gateM,
                                      gateM.data.data() + static_cast<uint64_t>(ue) * 2 * expertFF * gRowBytes,
                                      xg.data(), n, 2 * expertFF, hiddenSize, gg.data());
                    } else {
                        gg.resize(static_cast<size_t>(n) * expertFF);
                        ug.resize(static_cast<size_t>(n) * expertFF);
                        ok = batchMat(gateM,
                                      gateM.data.data() + static_cast<uint64_t>(ue) * expertFF * gRowBytes,
                                      xg.data(), n, expertFF, hiddenSize, gg.data());
                        if (ok)
                            ok = batchMat(*upM,
                                          upM->data.data() + static_cast<uint64_t>(ue) * expertFF * rowBytesFor(*upM),
                                          xg.data(), n, expertFF, hiddenSize, ug.data());
                    }
                    if (!ok) {
                        // Type/shape not covered by a batch kernel: per-token.
                        std::vector<float> g(expertFF), u(expertFF), d(hiddenSize);
                        for (uint32_t ti = 0; ti < n; ++ti) {
                            const uint32_t s = toks[ti];
                            const float *x = ffnNorm + static_cast<size_t>(s) * hiddenSize;
                            if (fused) {
                                gateM.matMulVecRows(x, gRows0 * 2, expertFF, g.data());
                                gateM.matMulVecRows(x, gRows0 * 2 + expertFF, expertFF, u.data());
                            } else {
                                gateM.matMulVecRows(x, gRows0, expertFF, g.data());
                                upM->matMulVecRows(x, gRows0, expertFF, u.data());
                            }
                            for (uint32_t i = 0; i < expertFF; ++i)
                                g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                            w.ffnDownExpsMoe.matMulVecRows(g.data(), dRows0, hiddenSize, d.data());
                            std::memcpy(outRank + static_cast<size_t>(s) * hiddenSize,
                                        d.data(), hiddenSize * sizeof(float));
                        }
                        continue;
                    }
                    // SwiGLU for the whole batch.
                    if (fused) {
                        for (uint32_t t = 0; t < n; ++t) {
                            float *gp = gg.data() + static_cast<size_t>(t) * 2 * expertFF;
                            for (uint32_t i = 0; i < expertFF; ++i) {
                                const float gv = gp[i];
                                const float uv = gp[expertFF + i];
                                gp[i] = (gv / (1.0f + std::exp(-gv))) * uv;
                            }
                        }
                        dg.resize(static_cast<size_t>(n) * hiddenSize);
                        if (!batchMat(w.ffnDownExpsMoe,
                                      w.ffnDownExpsMoe.data.data() + static_cast<uint64_t>(dRows0) * dRowBytes,
                                      gg.data(), n, hiddenSize, expertFF, dg.data())) {
                            continue;
                        }
                    } else {
                        for (uint32_t t = 0; t < n; ++t) {
                            float *gp = gg.data() + static_cast<size_t>(t) * expertFF;
                            const float *up = ug.data() + static_cast<size_t>(t) * expertFF;
                            for (uint32_t i = 0; i < expertFF; ++i)
                                gp[i] = (gp[i] / (1.0f + std::exp(-gp[i]))) * up[i];
                        }
                        dg.resize(static_cast<size_t>(n) * hiddenSize);
                        if (!batchMat(w.ffnDownExpsMoe,
                                      w.ffnDownExpsMoe.data.data() + static_cast<uint64_t>(dRows0) * dRowBytes,
                                      gg.data(), n, hiddenSize, expertFF, dg.data())) {
                            continue;
                        }
                    }
                    for (uint32_t t = 0; t < n; ++t) {
                        std::memcpy(outRank + static_cast<size_t>(toks[t]) * hiddenSize,
                                    dg.data() + static_cast<size_t>(t) * hiddenSize,
                                    hiddenSize * sizeof(float));
                    }
                }
            }
        }
    }

    void Model::computeQwen35MoEFromLogits(const float *ffnNorm, float *ffnOut,
                                           uint32_t seqLen, uint32_t hiddenSize,
                                           const LayerWeights &w) const {
        // Routed-expert half of computeQwen35MoE ONLY (no shared expert):
        // the GPU hybrid driver handed us the post-attn norm mirror, and THIS
        // function runs the ROUTER on the CPU (fp32 ffnGateInpMoe @ norm —
        // reference math) + softmax + top-k + renormalization + the 8 routed
        // expert FFNs — the exact math of computeQwen35MoE steps 1-5.
        //
        // Running the router here (instead of consuming GPU-computed logits)
        // is what makes the expert selection IDENTICAL for BATCH and
        // SINGLE-TOKEN prefills: the GPU's fp16 prefill GEMM and its fp32
        // decode GEMV round the router logits slightly differently, which can
        // flip a borderline expert in the top-8, break batch-vs-sequential
        // parity and even diverge from the CPU reference.  The fp32 CPU router
        // is bit-identical for both, and matches the pure-CPU path (which also
        // uses w.ffnGateInpMoe.matMulVec).  The GPU still runs attention, the
        // shared expert and the residual — the router is a 256x2048 mat-vec per
        // token (~1% of the layer FLOPs), so the CPU cost is negligible.
        //
        // The expert FFN part is parallelized over (token, rank) pairs: for a
        // single-token decode that is expertUsed (=8) independent tasks across
        // the pool — the routed experts are the ONLY CPU work left in the
        // hybrid, so they decide decode speed.
        //
        // Math (must stay bit-identical to the reference loop):
        //   per token s:
        //     logits = ffnGateInpMoe @ norm[s]     (fp32, host matrix)
        //     probs = softmax(logits)               (double accumulation)
        //     top-k by probs (descending, stable-by-index for ties)
        //     wsum = sum(probs[top-k]); wsumClamped = max(wsum, 6.1e-5)
        //     per rank r: e, wg = probs[selected]/wsumClamped
        //       gate = ffnGateExps @ x      [expertFF]  (or fused ffnGateUpExps)
        //       up   = ffnUpExps @ x        [expertFF]
        //       gate = silu(gate) * up
        //       down = ffnDownExpsMoe @ gate [hiddenSize]
        //       ffnOut[s] += wg * down
        uint32_t expertCount = config_.expertCount;
        uint32_t expertUsedCount = config_.expertUsedCount;
        uint32_t expertFF = config_.expertFeedForwardLength;

        if (expertCount == 0 || expertUsedCount == 0) {
            std::cerr << "[TinyCoder] computeQwen35MoEFromLogits: MoE not "
                         "configured"
                      << std::endl;
            return;
        }

        // Per-expert matrices: fused (ffnGateUpExpsMoe) vs separate
        // (ffnGateExps + ffnUpExps); same rule as computeQwen35MoE.
        const bool fused = !w.ffnGateUpExpsMoe.empty() && w.ffnUpExps.empty();
        const QuantizedMatrix &gateM = fused ? w.ffnGateUpExpsMoe : w.ffnGateExps;
        const QuantizedMatrix *upM = fused ? nullptr : &w.ffnUpExps;

        const uint32_t eu = expertUsedCount;

        // Optional CPU-phase attribution (TINYCODER_MOE_CPU_PROFILE=1).
        const bool cpuProf = std::getenv("TINYCODER_MOE_CPU_PROFILE") != nullptr;
        auto cpuNow = [] {
            return std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now().time_since_epoch())
                    .count();
        };
        const double tR0 = cpuProf ? cpuNow() : 0.0;
        double tGemm = 0.0, tScatter = 0.0, tRouter = 0.0;

        // ---- Reference router (CPU, fp32): softmax + top-k + renormalize ----
        // Build the per-token (rank -> expertId, weight) tables.
        std::vector<int32_t> expertIdx(static_cast<size_t>(seqLen) * eu);
        std::vector<float> expertWgt(static_cast<size_t>(seqLen) * eu);
        {
            std::vector<float> routerLogits(expertCount);
            std::vector<float> probs(expertCount);
            std::vector<std::pair<float, uint32_t>> scored(expertCount);
            for (uint32_t s = 0; s < seqLen; ++s) {
                const float *x = ffnNorm + static_cast<size_t>(s) * hiddenSize;
                // Router: logits[e] = sum_k ffnGateInpMoe[e][k] * norm[s][k].
                // ffnGateInpMoe is the F32 [expertCount x hiddenSize] router;
                // the same host matrix the CPU reference uses, so the logits
                // are bit-identical to the pure-CPU path AND to a seqLen=1
                // decode (which runs the identical fp32 matMulVec).
                w.ffnGateInpMoe.matMulVec(x, routerLogits.data());
                float maxL = -std::numeric_limits<float>::infinity();
                for (uint32_t e = 0; e < expertCount; ++e) {
                    maxL = std::max(maxL, routerLogits[e]);
                }
                double sumExp = 0.0;
                for (uint32_t e = 0; e < expertCount; ++e) {
                    probs[e] = std::exp(static_cast<double>(routerLogits[e]) - maxL);
                    sumExp += probs[e];
                }
                const float invSum = static_cast<float>(1.0 / sumExp);
                for (uint32_t e = 0; e < expertCount; ++e) {
                    probs[e] *= invSum;
                }
                for (uint32_t e = 0; e < expertCount; ++e) {
                    scored[e] = {probs[e], e};
                }
                std::partial_sort(scored.begin(), scored.begin() + eu, scored.end(),
                                  [](const auto &a, const auto &b) {
                                      return a.first > b.first;
                                  });
                double wsum = 0.0;
                for (uint32_t r = 0; r < eu; ++r) {
                    wsum += scored[r].first;
                }
                const float wsumClamped =
                        static_cast<float>(std::max(wsum, 6.103515625e-5));
                for (uint32_t r = 0; r < eu; ++r) {
                    expertIdx[static_cast<size_t>(s) * eu + r] =
                            static_cast<int32_t>(scored[r].second);
                    expertWgt[static_cast<size_t>(s) * eu + r] =
                            scored[r].first / wsumClamped;
                }
            }
        }

        if (cpuProf) tRouter = cpuNow() - tR0;

        // ---- Routed experts: BATCH over per-expert token groups ----
        // (2026-09-15 rewrite)  The old body dispatched parallelFor2D(seqLen,
        // eu) per-(s, r) tasks; each task called the SINGLE-token
        // matMulVecRows, which from a pool worker (reentrancy guard) ran its
        // internal slab tiles SERIALLY.  A 36-token prefill therefore executed
        // 288 expert GEMVs on ONE thread each (~2.1 s/token wall, the
        // cpuRouterMs in the [moe fwd] stats) — and each token re-read the
        // expert's weight bytes independently.
        //
        // New structure: group the (s, r) selections by expert id and run EACH
        // group as ONE batch GEMM through matMulVecBatchQ8_0_SIMD (Q8_0
        // expert matrices; the kernel takes an arbitrary CONTIGUOUS row slice
        // [expertFF rows offset ue*expertFF] and a seqLen token batch).  Since
        // this function runs on the MAIN thread (the GPU hybrid callback), the
        // kernel's internal parallelForSlab is a TOP-LEVEL pool dispatch (not
        // nested), so all 8 threads tile the expert rows — the row parallelism
        // that was previously dead under the reentrancy guard.  The group
        // weights are also read ONCE per expert instead of once per member
        // (weight-stationary; up to seqLen× less DRAM traffic per prefill).
        //
        // Bit-exactness: matMulVecBatchQ8_0_SIMD computes each (token, row)
        // dot with the identical per-block int8 math and per-token x
        // quantization bytes as the per-token matMulVecRows reference (same
        // algorithm, same op order).  The per-(s, r) partials are written into
        // the same disjoint slab rows and reduced in the exact rank order
        // below, so no accumulation order changes.
        const size_t slabRows = static_cast<size_t>(seqLen) * eu;
        // A thread_local buffer here would be captured by reference by the
        // parallel reduce below; a worker resolving the reference against its
        // OWN thread_local instance sees an empty vector (observed as a
        // segfault in the kernel phase 1 lambda).  Keep this one plain.
        std::vector<float> partial(static_cast<size_t>(slabRows) * hiddenSize);

        // Group the (s, r) selections by expert id.  O(eu * seqLen) per layer.
        // Decode (seqLen == 1) yields eu single-member groups; prefill yields
        // up to min(expertCount, seqLen*eu) non-empty groups.
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> expertGroups(
                expertCount);
        uint32_t maxGrp = 0;
        for (uint32_t s = 0; s < seqLen; ++s) {
            for (uint32_t r = 0; r < eu; ++r) {
                const int32_t e = expertIdx[static_cast<size_t>(s) * eu + r];
                if (e < 0) continue;
                expertGroups[static_cast<size_t>(e)].emplace_back(
                        std::make_pair(s, r));
                maxGrp = std::max(maxGrp,
                                  static_cast<uint32_t>(
                                          expertGroups[static_cast<size_t>(e)]
                                                  .size()));
            }
        }

        // One-time batch capability check: the grouped path needs the expert
        // matrices in a type the batch kernels cover — Q8_0 (32-wide blocks),
        // Q4_K or Q6_K (256-wide K-blocks) — with the cols % blocksize == 0
        // alignment contract QuantizedMatrix::matMulVecRows applies to its own
        // fast path, plus the SIMD kernels enabled.  Anything else falls back
        // to the bit-exact per-member loop below.  (The standard qwen35moe
        // Q4_K_M expert layout is Q4_K gate/up + Q6_K down: ffn_gate_exps /
        // ffn_up_exps type 12, ffn_down_exps type 14 — measured on
        // Ornith-1.5-35B-Q4_K_M.)
        auto batchable = [](uint32_t type, uint32_t cols) {
            if (type == GGML_TYPE_Q8_0) return cols != 0 && (cols & 31) == 0;
            return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) &&
                   cols != 0 && (cols & 255) == 0;
        };
        const uint32_t upType = fused ? gateM.type : (upM ? upM->type : GGML_TYPE_F32);
        const bool canBatch =
                !forceScalarPath() && (fused || upM != nullptr) &&
                batchable(gateM.type, hiddenSize) &&
                batchable(upType, hiddenSize) &&
                batchable(w.ffnDownExpsMoe.type, expertFF);

        // Reusable grow-on-demand scratch (batch of x rows + batched outputs).
        std::vector<float> grpX, grpG, grpU, grpD;
        std::vector<uint32_t> grpS(maxGrp), grpR(maxGrp);
        if (canBatch) {
            grpX.resize(static_cast<size_t>(maxGrp) * hiddenSize);
            grpG.resize(static_cast<size_t>(maxGrp) * expertFF);
            grpU.resize(static_cast<size_t>(maxGrp) * expertFF);
            grpD.resize(static_cast<size_t>(maxGrp) * hiddenSize);
        }

        // Row stride in bytes for a quantized matrix — mirrors the
        // blocksPerRow * typeSize math of QuantizedMatrix::matMulVecRows.
        auto rowBytes = [](const QuantizedMatrix &m) -> uint64_t {
            const uint32_t bs = ggmlBlockSize(m.type);
            const uint32_t blocks = bs ? (m.cols + bs - 1) / bs : 0;
            return static_cast<uint64_t>(blocks) * ggmlTypeSize(m.type);
        };

        // routeBatch: ONE expert's gate/up/down for a grpCount-token group as
        // three batch GEMMs (grpX must already hold the group's x rows).
        // Each (token, row) dot is computed by the identical per-block int8
        // math + per-token x quantization as the single-token reference, so
        // results are bit-exact per element.  Returns false -> caller falls
        // back to the exact per-member loop (e.g. no-AVX2 host).
        // batchGemm: dispatch ONE batch GEMM on the matrix type — Q8_0 (32-wide
        // blocks) or Q4_K/Q6_K (256-wide K-blocks) — over the SAME contiguous
        // row slice the single-token reference reads, so every (token, row)
        // dot uses the identical per-block math and per-token x quantization
        // (bit-exact; verified via the grouped-vs-sequential parity tests).
        auto batchGemm = [](uint32_t type, const uint8_t *rows, const float *X,
                            uint32_t seqLenN, uint32_t rowsN, uint32_t colsN,
                            float *out) -> bool {
            switch (type) {
                case GGML_TYPE_Q8_0:
                    return matMulVecBatchQ8_0_SIMD(rows, X, seqLenN, rowsN,
                                                   colsN, out);
                case GGML_TYPE_Q4_K:
                    return matMulVecBatchQ4K_SIMD(rows, X, seqLenN, rowsN,
                                                  colsN, out);
                case GGML_TYPE_Q6_K:
                    return matMulVecBatchQ6K_SIMD(rows, X, seqLenN, rowsN,
                                                  colsN, out);
                default:
                    return false;
            }
        };
        auto routeBatch = [&](uint32_t grpCount, const uint8_t *gateRows,
                              const uint8_t *upRows, const uint8_t *downRows) {
            if (!batchGemm(gateM.type, gateRows, grpX.data(), grpCount,
                           expertFF, hiddenSize, grpG.data())) {
                return false;
            }
            if (!batchGemm(upType, upRows, grpX.data(), grpCount, expertFF,
                           hiddenSize, grpU.data())) {
                return false;
            }
            // SwiGLU: g = silu(g) * u (per token, per element; same expression
            // as the reference loops, line for line).
            for (uint32_t m = 0; m < grpCount; ++m) {
                const float *uRow = grpU.data() + static_cast<size_t>(m) * expertFF;
                float *gRow = grpG.data() + static_cast<size_t>(m) * expertFF;
                for (uint32_t i = 0; i < expertFF; ++i) {
                    gRow[i] = (gRow[i] / (1.0f + std::exp(-gRow[i]))) * uRow[i];
                }
            }
            if (!batchGemm(w.ffnDownExpsMoe.type, downRows, grpG.data(),
                           grpCount, hiddenSize, expertFF, grpD.data())) {
                return false;
            }
            return true;
        };

        // ---- Fused per-layer dispatch (llama.cpp mul_mat_id shape) --------
        // ONE kernel dispatch for gate, one for up and one for down, over the
        // whole layer's (expert group, row tile) product, instead of one
        // dispatch per expert group (256 of each per layer).
        bool fusedDone = false;
        // One op per layer: gate/up/down are one dispatch each for the whole
        // layer (llama.cpp's mul_mat_id shape) instead of 24 (decode) or 768
        // (prefill).  The groups kernel steals tasks when nGroups > 32:
        // router group sizes vary and a static split leaves the big groups on
        // one worker (pp512 46 -> 86 with stealing).
        if (!forceScalarPath() && !fused &&
            gateM.type == GGML_TYPE_Q8_0 &&
            upType == GGML_TYPE_Q8_0 &&
            w.ffnDownExpsMoe.type == GGML_TYPE_Q8_0) {
            static thread_local std::vector<uint32_t> gExpert, gFirst, gCount,
                    memberPair, memberXRow;
            gExpert.clear();
            gFirst.clear();
            gCount.clear();
            memberPair.clear();
            memberXRow.clear();
            gExpert.reserve(expertCount);
            gFirst.reserve(expertCount);
            gCount.reserve(expertCount);
            memberPair.reserve(static_cast<size_t>(seqLen) * eu);
            memberXRow.reserve(static_cast<size_t>(seqLen) * eu);
            for (uint32_t e = 0; e < expertCount; ++e) {
                const auto &mem = expertGroups[e];
                if (mem.empty()) continue;
                gExpert.push_back(e);
                gFirst.push_back(static_cast<uint32_t>(memberPair.size()));
                gCount.push_back(static_cast<uint32_t>(mem.size()));
                for (const auto &pr: mem) {
                    memberPair.push_back(pr.first * eu + pr.second);
                    memberXRow.push_back(pr.first);
                }
            }
            const uint32_t nGroups = static_cast<uint32_t>(gExpert.size());
            const uint32_t nPairs = static_cast<uint32_t>(memberPair.size());
            if (nGroups != 0 &&
                nPairs == static_cast<uint32_t>(seqLen) * eu) {
                static thread_local std::vector<float> gateBuf, upBuf;
                gateBuf.resize(static_cast<size_t>(nPairs) * expertFF);
                upBuf.resize(static_cast<size_t>(nPairs) * expertFF);
                const uint64_t gRB = rowBytes(gateM);
                const uint64_t uRB = rowBytes(*upM);
                const uint64_t dRB = rowBytes(w.ffnDownExpsMoe);
                bool ok = matMulVecBatchQ8_0Groups_SIMD(
                        gateM.data.data(), expertFF, gRB, gExpert.data(),
                        gFirst.data(), gCount.data(), nGroups,
                        memberPair.data(), memberXRow.data(), nPairs, ffnNorm,
                        hiddenSize, gateBuf.data());
                if (ok)
                    ok = matMulVecBatchQ8_0Groups_SIMD(
                            upM->data.data(), expertFF, uRB, gExpert.data(),
                            gFirst.data(), gCount.data(), nGroups,
                            memberPair.data(), memberXRow.data(), nPairs,
                            ffnNorm, hiddenSize, upBuf.data());
                if (ok) {
                    // Capture the DATA POINTERS, not the thread_local vector
                    // objects: a worker resolving a thread_local reference
                    // against its own (never resized) instance reads a null
                    // buffer.
                    float *const gBase = gateBuf.data();
                    const float *const uBase = upBuf.data();
                    ThreadPool::current().parallelForSlab(
                            0, nPairs, [&, gBase, uBase](uint32_t p) {
                                float *g = gBase +
                                           static_cast<size_t>(p) * expertFF;
                                const float *u = uBase +
                                                 static_cast<size_t>(p) *
                                                         expertFF;
                                for (uint32_t i = 0; i < expertFF; ++i)
                                    g[i] = (g[i] /
                                            (1.0f + std::exp(-g[i]))) *
                                           u[i];
                            });
                    ok = matMulVecBatchQ8_0Groups_SIMD(
                            w.ffnDownExpsMoe.data.data(), hiddenSize, dRB,
                            gExpert.data(), gFirst.data(), gCount.data(),
                            nGroups, memberPair.data(), memberPair.data(),
                            nPairs, gateBuf.data(), expertFF,
                            partial.data());
                }
                if (ok) {
                    // The routing weight is applied inside the reduction
                    // below (per (s, rank), where the pair index is exact), so
                    // the separate nPairs x hidden scaling pass over 33 MB per
                    // layer is not needed: it was 2.6 GB of read+write traffic
                    // per prefill.
                    fusedDone = true;
                }
            }
        }

        if (!fusedDone) {
            for (uint32_t ue = 0; ue < expertCount; ++ue) {
                const auto &members = expertGroups[ue];
                const uint32_t grpCount = static_cast<uint32_t>(members.size());
                if (grpCount == 0) continue;

                const uint32_t gRows0 = ue * expertFF;
                const uint32_t dRows0 = ue * hiddenSize;

                if (canBatch) {
                    // Gather the group's x rows (contiguous [grpCount][hiddenSize]).
                    // Stream from ffnNorm (read-only) into the reusable scratch.
                    for (uint32_t m = 0; m < grpCount; ++m) {
                        const uint32_t s = members[m].first;
                        const uint32_t r = members[m].second;
                        grpS[m] = s;
                        grpR[m] = r;
                        std::memcpy(grpX.data() + static_cast<size_t>(m) * hiddenSize,
                                    ffnNorm + static_cast<size_t>(s) * hiddenSize,
                                    hiddenSize * sizeof(float));
                    }

                    const uint8_t *gateRows, *upRows, *downRows;
                    if (fused) {
                        // Fused [exp*ff*2, hidden]: gate half then up half, both
                        // inside the same matrix (rows e*ff*2 .. e*ff*2 + 2*ff).
                        const uint64_t gBpr = rowBytes(gateM);
                        gateRows = gateM.data.data() +
                                   static_cast<uint64_t>(gRows0) * 2 * gBpr;
                        upRows = gateRows + static_cast<uint64_t>(expertFF) * gBpr;
                    } else {
                        // Separate gate/up matrices, same row base.
                        gateRows = gateM.data.data() +
                                   static_cast<uint64_t>(gRows0) * rowBytes(gateM);
                        upRows = upM->data.data() +
                                 static_cast<uint64_t>(gRows0) * rowBytes(*upM);
                    }
                    downRows = w.ffnDownExpsMoe.data.data() +
                               static_cast<uint64_t>(dRows0) *
                                       rowBytes(w.ffnDownExpsMoe);

                    const double tB0 = cpuProf ? cpuNow() : 0.0;
                    if (routeBatch(grpCount, gateRows, upRows, downRows)) {
                        if (cpuProf) tGemm += cpuNow() - tB0;
                        const double tS0 = cpuProf ? cpuNow() : 0.0;
                        // Scatter the weighted partials into the disjoint slab
                        // rows (bit-identical wg * down per (s, r)).
                        for (uint32_t m = 0; m < grpCount; ++m) {
                            const uint32_t s = grpS[m];
                            const uint32_t r = grpR[m];
                            const float wg =
                                    expertWgt[static_cast<size_t>(s) * eu + r];
                            const float *src =
                                    grpD.data() + static_cast<size_t>(m) * hiddenSize;
                            float *dst = partial.data() +
                                         (static_cast<size_t>(s) * eu + r) * hiddenSize;
                            for (uint32_t i = 0; i < hiddenSize; ++i) {
                                dst[i] = wg * src[i];
                            }
                        }
                        if (cpuProf) tScatter += cpuNow() - tS0;
                        continue;
                    }
                }

                // Fallback (non-AVX2 host / forceScalar / non-batchable layout):
                // the exact per-member single-token math (identical results).  The
                // fused row base is e*ff*2 (gate half then up half) — same as the
                // reference computeQwen35MoE.
                std::vector<float> g(expertFF), u(expertFF), d(hiddenSize);
                for (uint32_t m = 0; m < grpCount; ++m) {
                    const uint32_t s = members[m].first;
                    const uint32_t r = members[m].second;
                    const float wg = expertWgt[static_cast<size_t>(s) * eu + r];
                    const float *x = ffnNorm + static_cast<size_t>(s) * hiddenSize;
                    if (fused) {
                        gateM.matMulVecRows(x, gRows0 * 2, expertFF, g.data());
                        gateM.matMulVecRows(x, gRows0 * 2 + expertFF, expertFF,
                                            u.data());
                    } else {
                        gateM.matMulVecRows(x, gRows0, expertFF, g.data());
                        upM->matMulVecRows(x, gRows0, expertFF, u.data());
                    }
                    for (uint32_t i = 0; i < expertFF; ++i) {
                        g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                    }
                    w.ffnDownExpsMoe.matMulVecRows(g.data(), dRows0, hiddenSize,
                                                   d.data());
                    float *dst = partial.data() +
                                 (static_cast<size_t>(s) * eu + r) * hiddenSize;
                    for (uint32_t i = 0; i < hiddenSize; ++i) {
                        dst[i] = wg * d[i];
                    }
                }
            }
        }
        // Reduce the per-(s, r) partials into ffnOut in rank order (matches the
        // reference accumulation: rank 0 first ... rank eu-1 last).
        std::fill(ffnOut, ffnOut + static_cast<size_t>(seqLen) * hiddenSize, 0.0f);
        auto reduceToken = [&](uint32_t s) {
            float *o = ffnOut + static_cast<size_t>(s) * hiddenSize;
            for (uint32_t r = 0; r < eu; ++r) {
                const size_t p = static_cast<size_t>(s) * eu + r;
                const float *src = partial.data() + p * hiddenSize;
                if (fusedDone) {
                    // Fused partials are unweighted (down kernel output).
                    const float wg = expertWgt[p];
                    for (uint32_t i = 0; i < hiddenSize; ++i) {
                        o[i] += wg * src[i];
                    }
                } else {
                    // Per-group path already scaled its partials.
                    for (uint32_t i = 0; i < hiddenSize; ++i) {
                        o[i] += src[i];
                    }
                }
            }
        };
        if (seqLen > 1) {
            // This reduction is independent per token; it was the third-largest
            // prefill item (29 ms/layer at seq=512) because the serial loop is
            // latency-bound.  Rank order is preserved WITHIN each token, which
            // is the reference accumulation order.
            ThreadPool::current().parallelForSlab(0, seqLen, reduceToken);
        } else {
            reduceToken(0);
        }
        if (cpuProf) {
            const double total = cpuNow() - tR0;
            std::fprintf(stderr,
                         "[moe cpu] seq=%u router=%.1f gemm+swiglu=%.1f "
                         "scatter=%.1f reduce+rest=%.1f total=%.1f ms\n",
                         seqLen, tRouter, tGemm, tScatter,
                         total - tRouter - tGemm - tScatter, total);
        }
    }

}// namespace tinycoder
