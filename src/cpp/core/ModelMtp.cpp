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

// Native MTP (multi-token prediction / nextn) drafter for checkpoints that
// carry the MTP block in their GGUF format:
//
//   * qwen35 / qwen35moe: one full-attention MTP block (blk.<nReal>.nextn.*),
//     fed by [RMSNorm(enorm, embed(token)) ; RMSNorm(hnorm, h_prev)] through
//     eh_proj, then the block's attention + FFN (dense SwiGLU or MoE), then
//     shared_head_norm -> LM head.
//   * qwen4exp: the MTP block keeps the hc-stream layout; its hidden input is
//     the flat hc*n_embd residual (hnorm over the full width), eh_proj runs per
//     stream, the block runs the normal hc-mix + attention + MoE + head mixer.
//
// The drafter owns its own KV cache (the MTP block's full-attention cache is
// separate from the trunk layers) and follows llama.cpp's draft-mtp protocol:
// every committed target token is paired with the target hidden of the
// previous position to keep the MTP KV cache aligned, and drafting walks the
// single MTP block autoregressively for up to K tokens.
//
// The caller (Model::generate / tinycoder_bench) verifies the drafts with the
// normal multi-token forward and feeds the accepted tokens back through
// mtpSyncCommitted() before the next draft step.

#include "Model.hpp"

#include "GGMLDequantize.hpp"
#include "LMHead.hpp"
#include "ModelInternal.hpp"
#include "SIMDMatMulVec.hpp"
#include "ThreadPool.hpp"
#ifdef USE_CUDA
#include "gpu/Qwen4Runtime.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace tinycoder {

    namespace {

        inline float mtpSigmoid(float x) {
            return 1.0f / (1.0f + std::exp(-x));
        }

        // Gated RMSNorm over one hc stream (same math as forwardQwen4's
        // qw4StreamNorm).
        inline void mtpStreamNorm(const float *x, float *out, const float *gamma,
                                  uint32_t n) {
            rmsNormSIMD(x, out, gamma, n);
        }

        // One query head over `cacheLen` cached rows (online softmax), matching
        // the qwen35/qwen4 attention accumulation order.
        void mtpAttnHead(const float *qPtr, const float *kCache, const float *vCache,
                         uint32_t g, uint32_t nKVHeads, uint32_t headDim,
                         uint32_t cacheLen, float kqScale, const float *gate,
                         float *acc, float *out) {
            constexpr float LOG2E = 1.4426950408889634f;
            for (uint32_t d = 0; d < headDim; ++d) acc[d] = 0.0f;
            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            for (uint32_t cs = 0; cs < cacheLen; ++cs) {
                const float *kPtr =
                        kCache + (static_cast<size_t>(cs) * nKVHeads + g) * headDim;
                const float score = dotProductFMA(qPtr, kPtr, headDim) * kqScale;
                if (score > m) {
                    const float alpha = std::exp2f((m - score) * LOG2E);
                    for (uint32_t d = 0; d < headDim; ++d) acc[d] *= alpha;
                    l *= alpha;
                    m = score;
                }
                const float p = std::exp2f((score - m) * LOG2E);
                l += p;
                const float *vPtr =
                        vCache + (static_cast<size_t>(cs) * nKVHeads + g) * headDim;
                for (uint32_t d = 0; d < headDim; ++d) acc[d] += p * vPtr[d];
            }
            const float inv = 1.0f / l;
            for (uint32_t d = 0; d < headDim; ++d) out[d] = acc[d] * inv;
            if (gate != nullptr) {
                for (uint32_t d = 0; d < headDim; ++d) out[d] *= mtpSigmoid(gate[d]);
            }
        }

        inline uint32_t mtpHeadDimOf(const ModelConfig &cfg) {
            const uint32_t H = cfg.hiddenSize;
            if (cfg.attentionKeyLength > 0) return cfg.attentionKeyLength;
            return cfg.headDim > 0 ? cfg.headDim : H / std::max(cfg.numAttentionHeads, 1u);
        }

    }// namespace

    uint32_t Model::mtpLayerIndex() const {
        if (config_.nextnPredictLayers == 0) return 0;
        if (config_.numLayers <= config_.nextnPredictLayers) return 0;
        return config_.numLayers - config_.nextnPredictLayers;
    }

    bool Model::mtpHeadCandidate() const {
        if (config_.architecture != ARCH_QWEN35 &&
            config_.architecture != ARCH_QWEN35MOE &&
            config_.architecture != ARCH_QWEN4EXP) {
            return false;
        }
        if (config_.nextnPredictLayers == 0) return false;
        const uint32_t idx = mtpLayerIndex();
        if (idx >= layers_.size()) return false;
        return !layers_[idx].nextnEhProj.empty();
    }

    void Model::mtpBeginCapture(uint32_t rows, uint32_t width) {
        lastFwdHiddenWidth_ = width;
        lastFwdHidden_.assign(static_cast<size_t>(rows) * width, 0.0f);
        lastFwdHiddenValid_ = true;
    }

    void Model::mtpCaptureRows(const float *rows, uint32_t rowsCount, uint32_t width) {
        lastFwdHiddenWidth_ = width;
        lastFwdHidden_.assign(rows,
                              rows + static_cast<size_t>(rowsCount) * width);
        lastFwdHiddenValid_ = true;
    }

    void Model::setMtpCapture(bool on) {
        mtpCaptureRequested_ = on;
        if (!on) lastFwdHiddenValid_ = false;
    }

    void Model::mtpReset() {
        mtpInitialized_ = false;
        mtpPos_ = 0;
        mtpPendingH_.clear();
        mtpKvK_.clear();
        mtpKvV_.clear();
        mtpKvHeads_ = 0;
        mtpHeadDim_ = 0;
        mtpHiddenWidth_ = 0;
        lastFwdHiddenValid_ = false;
        lastFwdTokens_.clear();
    }

    bool Model::mtpAvailable() const {
        return mtpHeadCandidate() && mtpInitialized_;
    }

    void Model::computeLmHeadRow(const float *hiddenRow, float *logitOut) {
        const uint32_t H = config_.hiddenSize;
        const uint32_t V = config_.vocabSize;
        if (!lmHeadTied_) {
            if (!lmHeadQ8K_.empty() &&
                matMulVecBatchQ8K_SIMD(lmHeadQ8K_.data(), hiddenRow, 1, V, H, logitOut)) {
                return;
            }
            if (!lmHead_.empty()) {
                lmHead_.matMulVec(hiddenRow, logitOut);
                return;
            }
        }
        if (!dequantizedEmbeddings_.dataQ8K.empty()) {
            LMHead::computeCPUQ8K(hiddenRow, dequantizedEmbeddings_.dataQ8K.data(), V,
                                  H, logitOut);
            return;
        }
        if (!dequantizedEmbeddings_.dataF16.empty()) {
            LMHead::computeCPUF16(hiddenRow, dequantizedEmbeddings_.dataF16.data(), V,
                                  H, logitOut);
            return;
        }
        if (!dequantizedEmbeddings_.data.empty()) {
            LMHead::computeCPU(hiddenRow, dequantizedEmbeddings_.data.data(), V, H,
                               logitOut);
            return;
        }
        for (uint32_t i = 0; i < V; ++i) {
            logitOut[i] = quantizedEmbeddings_.dotRow(hiddenRow, i);
        }
    }

    // -----------------------------------------------------------------------
    // qwen35 / qwen35moe MTP block (full attention + dense FFN or MoE).
    // -----------------------------------------------------------------------
    void Model::mtpStepQwen35(int32_t token, const float *hIn, size_t pos,
                              float *hOut, float *logitsOut, bool computeLogits) {
        const uint32_t idx = mtpLayerIndex();
        const LayerWeights &w = layers_[idx];
        const uint32_t H = config_.hiddenSize;
        const uint32_t nHeads = config_.numAttentionHeads;
        const uint32_t nKVHeads = config_.numKVHeads;
        const uint32_t headDim = mtpHeadDimOf(config_);
        const uint32_t qgDims = nHeads * 2 * headDim;

        std::vector<float> e = quantizedEmbeddings_.getRow(static_cast<uint32_t>(token));
        if (e.size() != H) e.assign(H, 0.0f);
        std::vector<float> eNorm(H), hInNorm(H);
        rmsNormSIMD(e.data(), eNorm.data(), w.nextnEnorm.data(), H);
        rmsNormSIMD(hIn, hInNorm.data(), w.nextnHnorm.data(), H);

        std::vector<float> concat(static_cast<size_t>(2) * H);
        std::memcpy(concat.data(), eNorm.data(), static_cast<size_t>(H) * sizeof(float));
        std::memcpy(concat.data() + H, hInNorm.data(), static_cast<size_t>(H) * sizeof(float));
        std::vector<float> cur(H);
        const float *ehFolded = applyPrismTransform(concat.data(), 2 * H, false);
        w.nextnEhProj.matMulVec(ehFolded, cur.data());

        // ---- attention block ----
        std::vector<float> attnNorm(H);
        rmsNormSIMD(cur.data(), attnNorm.data(), w.rmsNormAttn.data(), H);
        const float *aFolded = applyPrismTransform(attnNorm.data(), H, false);
        std::vector<float> qGate(qgDims);
        // Q/K/V buffers: symmetric by design (K and V share nKVHeads).
        std::vector<float> q(static_cast<size_t>(nHeads) * headDim);//-V525
        std::vector<float> k(static_cast<size_t>(nKVHeads) * headDim);
        std::vector<float> v(static_cast<size_t>(nKVHeads) * headDim);
        w.attnQ.matMulVec(aFolded, qGate.data());
        w.attnK.matMulVec(aFolded, k.data());
        w.attnV.matMulVec(aFolded, v.data());
        for (uint32_t h = 0; h < nHeads; ++h) {
            rmsNormSIMD(qGate.data() + static_cast<size_t>(h) * 2 * headDim,
                        q.data() + static_cast<size_t>(h) * headDim,
                        w.attnQNorm.data(), headDim);
        }
        for (uint32_t h = 0; h < nKVHeads; ++h) {
            rmsNormSIMD(k.data() + static_cast<size_t>(h) * headDim,
                        k.data() + static_cast<size_t>(h) * headDim,
                        w.attnKNorm.data(), headDim);
        }
        applyMRoPE(q.data(), k.data(), 1, 1, nHeads, nKVHeads,
                   static_cast<uint32_t>(pos));

        float *kCache = mtpKvK_.data();
        float *vCache = mtpKvV_.data();
        const size_t kvRow = static_cast<size_t>(nKVHeads) * headDim;
        std::memcpy(kCache + pos * kvRow, k.data(), kvRow * sizeof(float));
        std::memcpy(vCache + pos * kvRow, v.data(), kvRow * sizeof(float));

        const uint32_t nGroups = std::max(nHeads / nKVHeads, 1u);
        const float invSqrt = 1.0f / std::sqrt(static_cast<float>(headDim));
        std::vector<float> attnOut(static_cast<size_t>(nHeads) * headDim);
        std::vector<float> acc(headDim);
        for (uint32_t g = 0; g < nKVHeads; ++g) {
            for (uint32_t hh = 0; hh < nGroups; ++hh) {
                const uint32_t qh = g * nGroups + hh;
                if (qh >= nHeads) continue;
                const float *gate = qGate.data() +
                                    static_cast<size_t>(qh) * 2 * headDim + headDim;
                mtpAttnHead(q.data() + static_cast<size_t>(qh) * headDim, kCache,
                            vCache, g, nKVHeads, headDim,
                            static_cast<uint32_t>(pos) + 1, invSqrt, gate, acc.data(),
                            attnOut.data() + static_cast<size_t>(qh) * headDim);
            }
        }
        std::vector<float> attnProj(H);
        const float *oFolded =
                applyPrismTransform(attnOut.data(), nHeads * headDim, false);
        w.attnO.matMulVec(oFolded, attnProj.data());
        for (uint32_t i = 0; i < H; ++i) cur[i] += attnProj[i];

        // ---- FFN block ----
        std::vector<float> ffnResidual = cur;
        std::vector<float> ffnNorm(H);
        rmsNormSIMD(cur.data(), ffnNorm.data(), w.postAttnNorm.data(), H);
        std::vector<float> ffnOut(H, 0.0f);
        if (config_.architecture == ARCH_QWEN35MOE && config_.expertCount > 0) {
            computeQwen35MoE(ffnNorm.data(), ffnOut.data(), 1, H,
                             config_.intermediateSize, w, idx);
        } else {
            const uint32_t I = static_cast<uint32_t>(w.ffnGate.rows);
            std::vector<float> gate(I), up(I);
            const float *xFolded = applyPrismTransform(ffnNorm.data(), H, false);
            w.ffnGate.matMulVecFusedGateUp(w.ffnUp, xFolded, gate.data(), up.data());
            for (uint32_t i = 0; i < I; ++i) {
                gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
            }
            const float *gFolded = applyPrismTransform(gate.data(), I, false);
            w.ffnDown.matMulVec(gFolded, ffnOut.data());
        }
        for (uint32_t i = 0; i < H; ++i) cur[i] = ffnResidual[i] + ffnOut[i];

        // ---- head norm + LM head ----
        const float *headNormPtr =
                !w.nextnSharedHeadNorm.empty() ? w.nextnSharedHeadNorm.data()
                                               : finalNorm_.data();
        std::vector<float> hNorm(H);
        rmsNormSIMD(cur.data(), hNorm.data(), headNormPtr, H);
        if (hOut != nullptr) {
            std::memcpy(hOut, hNorm.data(), static_cast<size_t>(H) * sizeof(float));
        }
        if (computeLogits && logitsOut != nullptr) {
            computeLmHeadRow(hNorm.data(), logitsOut);
        }
    }

    // -----------------------------------------------------------------------
    // qwen4exp MTP block (hc streams + full attention + MoE + hc head mixer).
    // -----------------------------------------------------------------------
    void Model::mtpStepQwen4(int32_t token, const float *hIn, size_t pos,
                             float *hOut, float *logitsOut, bool computeLogits,
                             float *headMixOut) {
        const uint32_t idx = mtpLayerIndex();
        const LayerWeights &w = layers_[idx];
        const uint32_t H = config_.hiddenSize;
        const uint32_t hc = std::max(config_.hcCount, 1u);
        const uint32_t hcDim = H * hc;
        const uint32_t hcLR = config_.hcLowRank;
        const uint32_t nHeads = config_.numAttentionHeads;
        const uint32_t nKVHeads = config_.numKVHeads;
        const uint32_t headDim = mtpHeadDimOf(config_);
        const uint32_t qgDims = nHeads * 2 * headDim;
        const uint32_t nGroups = std::max(nHeads / nKVHeads, 1u);
        const float kqScale = 1.0f / std::sqrt(static_cast<float>(headDim));

        // ---- eh_proj per hc stream ----
        std::vector<float> e = quantizedEmbeddings_.getRow(static_cast<uint32_t>(token));
        if (e.size() != H) e.assign(H, 0.0f);
        std::vector<float> eNorm(H), hNorm(hcDim);
        rmsNormSIMD(e.data(), eNorm.data(), w.nextnEnorm.data(), H);
        rmsNormSIMD(hIn, hNorm.data(), w.nextnHnorm.data(), hcDim);

        std::vector<float> res(hcDim, 0.0f);
        std::vector<float> concat(static_cast<size_t>(2) * H);
        for (uint32_t s = 0; s < hc; ++s) {
            std::memcpy(concat.data(), eNorm.data(),
                        static_cast<size_t>(H) * sizeof(float));
            std::memcpy(concat.data() + H,
                        hNorm.data() + static_cast<size_t>(s) * H,
                        static_cast<size_t>(H) * sizeof(float));
            w.nextnEhProj.matMulVec(concat.data(),
                                    res.data() + static_cast<size_t>(s) * H);
        }

        // hc mixer: grouped per-stream RMSNorm, down (+inject) -> silu -> up,
        // mean over streams with sigmoid gates.
        auto hcMixMtp = [&](const std::vector<float> &x, const tinycoder::Array<float> &normW,
                            const QuantizedMatrix &down, const QuantizedMatrix &up,
                            std::vector<float> &outMix, float *outInject) {
            std::vector<float> xn(hcDim);
            for (uint32_t s = 0; s < hc; ++s) {
                mtpStreamNorm(x.data() + static_cast<size_t>(s) * H,
                              xn.data() + static_cast<size_t>(s) * H,
                              normW.data() + static_cast<size_t>(s) * H, H);
            }
            std::vector<float> loInj(static_cast<size_t>(down.rows), 0.0f);
            down.matMulVec(xn.data(), loInj.data());
            const float invHc = 1.0f / static_cast<float>(hc);
            for (float &v: loInj) v *= invHc;
            if (outInject != nullptr) {
                std::memcpy(outInject, loInj.data() + hcLR,
                            static_cast<size_t>(hc) * sizeof(float));
            }
            std::vector<float> lo(hcLR);
            std::memcpy(lo.data(), loInj.data(),
                        static_cast<size_t>(hcLR) * sizeof(float));
            siluSIMD(lo.data(), hcLR);
            std::vector<float> gate(static_cast<size_t>(up.rows), 0.0f);
            up.matMulVec(lo.data(), gate.data());
            outMix.resize(H);
            for (uint32_t i = 0; i < H; ++i) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) {
                    const size_t o = static_cast<size_t>(s) * H + i;
                    acc += xn[o] * mtpSigmoid(gate[o]);
                }
                outMix[i] = acc * invHc;
            }
        };
        auto hcCombine = [&](std::vector<float> &streams, const std::vector<float> &block,
                             const float *inject) {
            for (uint32_t s = 0; s < hc; ++s) {
                const float wgt = 2.0f * mtpSigmoid(inject[s]);
                float *dst = streams.data() + static_cast<size_t>(s) * H;
                for (uint32_t i = 0; i < H; ++i) dst[i] += block[i] * wgt;
            }
        };

        // ---- attention block ----
        std::vector<float> mix;
        std::vector<float> inject(hc, 0.0f);
        hcMixMtp(res, w.qwen4HcAttnNorm, w.qwen4HcAttnDown, w.qwen4HcAttnUp, mix,
                 inject.data());

        std::vector<float> qGate(qgDims), q(static_cast<size_t>(nHeads) * headDim),
                k(static_cast<size_t>(nKVHeads) * headDim),
                v(static_cast<size_t>(nKVHeads) * headDim);
        w.attnQ.matMulVec(mix.data(), qGate.data());
        w.attnK.matMulVec(mix.data(), k.data());
        w.attnV.matMulVec(mix.data(), v.data());
        for (uint32_t h = 0; h < nHeads; ++h) {
            rmsNormSIMD(qGate.data() + static_cast<size_t>(h) * 2 * headDim,
                        q.data() + static_cast<size_t>(h) * headDim,
                        w.attnQNorm.data(), headDim);
        }
        for (uint32_t h = 0; h < nKVHeads; ++h) {
            rmsNormSIMD(k.data() + static_cast<size_t>(h) * headDim,
                        k.data() + static_cast<size_t>(h) * headDim,
                        w.attnKNorm.data(), headDim);
        }
        applyMRoPE(q.data(), k.data(), 1, 1, nHeads, nKVHeads,
                   static_cast<uint32_t>(pos));

        float *kCache = mtpKvK_.data();
        float *vCache = mtpKvV_.data();
        const size_t kvRow = static_cast<size_t>(nKVHeads) * headDim;
        std::memcpy(kCache + pos * kvRow, k.data(), kvRow * sizeof(float));
        std::memcpy(vCache + pos * kvRow, v.data(), kvRow * sizeof(float));

        std::vector<float> attnOut(static_cast<size_t>(nHeads) * headDim);
        std::vector<float> acc(headDim);
        for (uint32_t g = 0; g < nKVHeads; ++g) {
            for (uint32_t hh = 0; hh < nGroups; ++hh) {
                const uint32_t qh = g * nGroups + hh;
                if (qh >= nHeads) continue;
                const float *gate = qGate.data() +
                                    static_cast<size_t>(qh) * 2 * headDim + headDim;
                mtpAttnHead(q.data() + static_cast<size_t>(qh) * headDim, kCache,
                            vCache, g, nKVHeads, headDim,
                            static_cast<uint32_t>(pos) + 1, kqScale, gate,
                            acc.data(),
                            attnOut.data() + static_cast<size_t>(qh) * headDim);
            }
        }
        std::vector<float> blockOut(H, 0.0f);
        w.attnO.matMulVec(attnOut.data(), blockOut.data());
        hcCombine(res, blockOut, inject.data());

        // ---- FFN block (MoE) ----
        hcMixMtp(res, w.qwen4HcFfnNorm, w.qwen4HcFfnDown, w.qwen4HcFfnUp, mix,
                 inject.data());
        std::vector<float> ffnOut(H, 0.0f);
        computeQwen35MoE(mix.data(), ffnOut.data(), 1, H, config_.intermediateSize,
                         w, idx);
        hcCombine(res, ffnOut, inject.data());

        if (hOut != nullptr) {
            std::memcpy(hOut, res.data(), static_cast<size_t>(hcDim) * sizeof(float));
        }
        if (computeLogits && logitsOut != nullptr) {
            std::vector<float> headMix;
            hcMixMtp(res, w.qwen4NextnHcHeadNorm, w.qwen4NextnHcHeadDown,
                     w.qwen4NextnHcHeadUp, headMix, nullptr);
            if (headMixOut != nullptr) {
                std::memcpy(headMixOut, headMix.data(),
                            static_cast<size_t>(H) * sizeof(float));
            } else {
                computeLmHeadRow(headMix.data(), logitsOut);
            }
        }
    }

    bool Model::mtpSyncCommitted(size_t newTokens) {
        if (!mtpHeadCandidate()) return false;
        if (!lastFwdHiddenValid_ || newTokens == 0 ||
            newTokens > lastFwdTokens_.size()) {
            mtpInitialized_ = false;
            return false;
        }
        const uint32_t width = config_.architecture == ARCH_QWEN4EXP
                                       ? config_.hcCount * config_.hiddenSize
                                       : config_.hiddenSize;
        if (lastFwdHiddenWidth_ != width ||
            lastFwdHidden_.size() <
                    newTokens * static_cast<size_t>(width)) {
            mtpInitialized_ = false;
            return false;
        }
        const size_t fwdStart = kvCache_.pos >= lastFwdTokens_.size()
                                        ? kvCache_.pos - lastFwdTokens_.size()
                                        : 0;
        if (!mtpInitialized_ || mtpPos_ != fwdStart) {
            // Initialise only from a clean prefill (position 0).  Any other
            // mismatch means the target prefix moved without a sync; fall back
            // to the N-gram drafter rather than serve wrong MTP context.
            if (fwdStart != 0 || newTokens != lastFwdTokens_.size()) {
                mtpInitialized_ = false;
                return false;
            }
            mtpPos_ = 0;
            mtpHiddenWidth_ = width;
            mtpPendingH_.assign(width, 0.0f);
            mtpKvHeads_ = config_.numKVHeads;
            mtpHeadDim_ = mtpHeadDimOf(config_);
            const size_t kvSize = static_cast<size_t>(config_.maxSeqLen) *
                                  mtpKvHeads_ * mtpHeadDim_;
            mtpKvK_.assign(kvSize, 0.0f);
            mtpKvV_.assign(kvSize, 0.0f);
            mtpInitialized_ = true;
        }
        if (mtpHiddenWidth_ != width ||
            mtpPos_ + newTokens > config_.maxSeqLen) {
            mtpInitialized_ = false;
            return false;
        }

        std::vector<float> hIn(width), hOut(width);
        for (size_t j = 0; j < newTokens; ++j) {
            const int32_t tok = lastFwdTokens_[j];
            const float *hPtr =
                    j == 0 ? mtpPendingH_.data()
                           : lastFwdHidden_.data() +
                                     (j - 1) * static_cast<size_t>(width);
            std::memcpy(hIn.data(), hPtr, static_cast<size_t>(width) * sizeof(float));
            const size_t pos = mtpPos_ + j;
            if (config_.architecture == ARCH_QWEN4EXP) {
                mtpStepQwen4(tok, hIn.data(), pos, hOut.data(), nullptr, false);
            } else {
                mtpStepQwen35(tok, hIn.data(), pos, hOut.data(), nullptr, false);
            }
        }
        std::memcpy(mtpPendingH_.data(),
                    lastFwdHidden_.data() +
                            (newTokens - 1) * static_cast<size_t>(width),
                    static_cast<size_t>(width) * sizeof(float));
        mtpPos_ += newTokens;
        lastFwdHiddenValid_ = false;
        return true;
    }

    std::vector<int32_t> Model::mtpDraft(int32_t pendingToken, uint32_t maxDraft) {
        std::vector<int32_t> out;
        if (!mtpAvailable() || maxDraft == 0) return out;
        const size_t room = config_.maxSeqLen > mtpPos_
                                    ? static_cast<size_t>(config_.maxSeqLen) - mtpPos_
                                    : 0;
        const uint32_t k = static_cast<uint32_t>(
                std::min<size_t>(maxDraft, room > 1 ? room - 1 : 0));
        if (k == 0) return out;
        const uint32_t width = mtpHiddenWidth_;
        std::vector<float> hChain(width), hNext(width);
        std::vector<float> logits(config_.vocabSize, 0.0f);
        // The nextn headMix row is reused across draft steps; without this
        // hoist the GPU head allocated a fresh host row for every draft token.
        std::vector<float> q4HeadMix;
#ifdef USE_CUDA
        const bool q4GpuHead =
                config_.architecture == ARCH_QWEN4EXP &&
                qwen4GpuHeadRequested() && !lmHead_.empty();
        if (q4GpuHead) q4HeadMix.resize(config_.hiddenSize);
#else
        const bool q4GpuHead = false;
#endif
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t tok = (i == 0) ? pendingToken : out.back();
            const float *hIn = (i == 0) ? mtpPendingH_.data() : hChain.data();
            const size_t pos = mtpPos_ + i;
            if (config_.architecture == ARCH_QWEN4EXP) {
                mtpStepQwen4(tok, hIn, pos, hNext.data(), logits.data(), true,
                             q4GpuHead ? q4HeadMix.data() : nullptr);
#ifdef USE_CUDA
                if (q4GpuHead) {
                    std::string herr;
                    const auto hst = qwen4GpuLmHeadHost(
                            q4HeadMix.data(), 1, logits.data(), herr);
                    if (hst == gpu::Qwen4LmHeadStatus::Ok) {
                        static bool loggedMtHead = false;
                        if (!loggedMtHead) {
                            loggedMtHead = true;
                            std::fprintf(stderr,
                                         "[qwen4] gpu head: mtp rows=1\n");
                        }
                        gpu::qwen4GpuHeadMarkPrepared();
                    } else if (hst == gpu::Qwen4LmHeadStatus::Refused) {
                        static bool loggedMtRefused = false;
                        if (!loggedMtRefused) {
                            loggedMtRefused = true;
                            std::fprintf(
                                    stderr,
                                    "[qwen4] gpu head: mtp refused: %s\n",
                                    herr.c_str());
                        }
                        gpu::qwen4GpuHeadMarkPrepared();
                        computeLmHeadRow(q4HeadMix.data(), logits.data());
                    } else {
                        std::fprintf(stderr, "[qwen4] gpu head: mtp error: %s\n",
                                     herr.c_str());
                        gpu::qwen4TokenRuntimePoison();
                        break;
                    }
                }
#endif
            } else {
                mtpStepQwen35(tok, hIn, pos, hNext.data(), logits.data(), true);
            }
            int32_t best = 0;
            float bestVal = logits[0];
            for (uint32_t v = 1; v < config_.vocabSize; ++v) {
                if (logits[v] > bestVal) {
                    bestVal = logits[v];
                    best = static_cast<int32_t>(v);
                }
            }
            out.push_back(best);
            hChain = hNext;
            if (tokenizer_.isEogToken(best)) break;
        }
        return out;
    }

}// namespace tinycoder
