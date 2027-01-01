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

// ============================================================================
// NVIDIA-Nemotron-Labs Dory2.0-4B (`dory2`) CPU forward.
//
// A looped hybrid decoder.  numLayers (52) is the number of PHYSICAL blocks:
//   input band    [0, nInput)                      runs once
//   shared band   [nInput, nInput + nRecurrent)    runs loopCount (4) times
//   output band   [nInput + nRecurrent, numLayers) runs once
// A block's mixer is selected by layerPattern: 'M' = gated delta product
// (GDP), '*' = full attention (NoPE), '-' = relu2 MLP.  Only the shared band
// repeats, and every virtual GDP occurrence keeps its own convolution and
// delta state.
//
// Loop seam (per token):
//   input_h = hidden after the input band; state = input_h
//   for k in 0..K-1:
//     loop_input = state + input_h
//     cur = loop_input; if k > 0:
//       cur = rmsnorm(loop_input, entry_norm) * (1 + entry_gamma(c_k)) +
//             entry_beta(c_k) + input_h * input_mix(c_k)   (mixing optional)
//     run the shared band with condition c_k
//     beta  = sigmoid(state_update(loop_input)) * softplus(state_alpha)
//     new_state = state + beta * (cur - state)
//     exit  = exit_gate(c_k) + (k == 0 ? 1 : 0)
//     state = state + (new_state - state) * exit
//   hidden = state, then the output band with condition c_{K-1}.
//
// Conditioning vector c_k (nCond = 256):
//   freq_i = exp(-ln(100) * i / (nCond/2))
//   embed(v) = [cos(freq_i * 100 * v), sin(freq_i * 100 * v)]
//   c = cond_down(silu(cond_up([embed((k+1)/K), embed(min(K,maxLoops)/maxLoops)])))
//
// GDP block (hk=8 key heads, hv=96 value heads, sk=64, sv=32, m=3
// householders, conv kernel 4):
//   q/k/v/z projections; q is 1 house-holder, k and v are m; conv over
//   concat(v, k, q) with silu; L2-normalise q and each k; repeat key heads to
//   value heads (grouped: hv reads hk = hv / (hv/hk)); for each householder
//   apply the delta rule to the [sk, sv] value-head state (decay only on the
//   first householder of a token); take the last householder's output, scale
//   by 1/sqrt(sk), gate with silu(z), group-RMSNorm over valueDim/hk (384)
//   values with ssm_norm, then ssm_out.
// ============================================================================

#include "Model.hpp"

#include "ModelInternal.hpp"
#include "SIMDMatMulVec.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace tinycoder {

    namespace {

        inline float dorySigmoid(float x) {
            return 1.0f / (1.0f + std::exp(-x));
        }

        /// softplus(x) = log(1 + exp(x)); x > 20 is x to float precision.
        inline float dorySoftplus(float x) {
            if (x > 20.0f) return x;
            return std::log1p(std::exp(x));
        }

    }// namespace

    bool Model::buildDoryConditionCache() {
        const ModelConfig &cfg = config_;
        const uint32_t nLoops = cfg.loopCount;
        const uint32_t nCond = cfg.loopCondHiddenSize;
        const uint32_t hidden = cfg.hiddenSize;
        const uint32_t rank = cfg.loopAdapterRank;
        const uint32_t nLayers = cfg.numLayers;
        std::vector<std::vector<float>> conds(nLoops);
        for (uint32_t k = 0; k < nLoops; ++k) {
            const uint32_t half = nCond / 2;
            const float progress =
                    static_cast<float>(k + 1) / static_cast<float>(nLoops);
            const float budget =
                    static_cast<float>(std::min(nLoops, cfg.loopCondMaxLoops)) /
                    static_cast<float>(std::max(cfg.loopCondMaxLoops, 1u));
            std::vector<float> in(2 * static_cast<size_t>(nCond), 0.0f);
            for (uint32_t i = 0; i < half; ++i) {
                const float freq = std::exp(
                        -std::log(100.0f) * static_cast<float>(i) /
                        static_cast<float>(half));
                in[i] = std::cos(freq * 100.0f * progress);
                in[half + i] = std::sin(freq * 100.0f * progress);
                in[nCond + i] = std::cos(freq * 100.0f * budget);
                in[nCond + half + i] = std::sin(freq * 100.0f * budget);
            }
            std::vector<float> up(nCond), down(nCond);
            doryCondUp.matMulVec(in.data(), up.data());
            for (uint32_t i = 0; i < nCond; ++i) up[i] += doryCondUpBias.data()[i];
            siluSIMD(up.data(), nCond);
            doryCondDown.matMulVec(up.data(), down.data());
            for (uint32_t i = 0; i < nCond; ++i) down[i] += doryCondDownBias.data()[i];
            conds[k] = std::move(down);
        }
        auto linear = [](const QuantizedMatrix &w, const std::vector<float> &c,
                         const tinycoder::Array<float> &bias, float addOne,
                         float *dst) {
            std::vector<float> y(w.rows);
            w.matMulVec(c.data(), y.data());
            for (uint32_t i = 0; i < w.rows; ++i) dst[i] = y[i] + bias.data()[i] + addOne;
        };
        doryCacheEntryGamma_.assign(static_cast<size_t>(nLoops) * hidden, 0.0f);
        doryCacheEntryBeta_.assign(static_cast<size_t>(nLoops) * hidden, 0.0f);
        doryCacheExitGate_.assign(static_cast<size_t>(nLoops) * hidden, 0.0f);
        doryCacheEntryMix_.assign(cfg.loopInputMixing
                                          ? static_cast<size_t>(nLoops) * hidden
                                          : 0,
                                  0.0f);
        for (uint32_t k = 0; k < nLoops; ++k) {
            linear(doryEntryGamma, conds[k], doryEntryGammaBias, 1.0f,
                   doryCacheEntryGamma_.data() + static_cast<size_t>(k) * hidden);
            linear(doryEntryBeta, conds[k], doryEntryBetaBias, 0.0f,
                   doryCacheEntryBeta_.data() + static_cast<size_t>(k) * hidden);
            linear(doryExitGate, conds[k], doryExitGateBias, k == 0 ? 1.0f : 0.0f,
                   doryCacheExitGate_.data() + static_cast<size_t>(k) * hidden);
            if (cfg.loopInputMixing) {
                linear(doryInputMix, conds[k], doryInputMixBias, 0.0f,
                       doryCacheEntryMix_.data() + static_cast<size_t>(k) * hidden);
            }
        }
        doryCacheLayerGamma_.assign(static_cast<size_t>(nLayers) * nLoops * hidden, 0.0f);
        doryCacheLayerBeta_.assign(static_cast<size_t>(nLayers) * nLoops * hidden, 0.0f);
        doryCacheLayerGate_.assign(static_cast<size_t>(nLayers) * nLoops * hidden, 0.0f);
        doryCacheAdapterGate_.assign(
                rank ? static_cast<size_t>(nLayers) * nLoops * rank : 0, 0.0f);
        for (uint32_t p = cfg.nInputLayers; p < nLayers; ++p) {
            const LayerWeights &w = layers_[p];
            for (uint32_t k = 0; k < nLoops; ++k) {
                const size_t off = (static_cast<size_t>(p) * nLoops + k) * hidden;
                linear(w.doryLoopGamma, conds[k], w.doryLoopGammaBias, 1.0f,
                       doryCacheLayerGamma_.data() + off);
                linear(w.doryLoopBeta, conds[k], w.doryLoopBetaBias, 0.0f,
                       doryCacheLayerBeta_.data() + off);
                linear(w.doryLoopGate, conds[k], w.doryLoopGateBias, 1.0f,
                       doryCacheLayerGate_.data() + off);
                if (rank > 0) {
                    const size_t aoff = (static_cast<size_t>(p) * nLoops + k) * rank;
                    linear(w.doryAdapterGate, conds[k], w.doryAdapterGateBias, 0.0f,
                           doryCacheAdapterGate_.data() + aoff);
                }
            }
        }
        doryCacheAlpha_.resize(hidden);
        for (uint32_t i = 0; i < hidden; ++i) {
            const float a = doryStateAlpha.data()[i];
            doryCacheAlpha_[i] = a > 20.0f ? a : std::log1p(std::exp(a));
        }
        doryCacheLoops_ = nLoops;
        doryCacheReady_ = true;
        return true;
    }

    tinycoder::Array<float> Model::forwardDory2(const std::vector<int32_t> &tokens,
                                                bool computeAllLogits) {
        const ModelConfig &cfg = config_;
        const uint32_t hidden = cfg.hiddenSize;
        const uint32_t nHeads = cfg.numAttentionHeads;
        const uint32_t nKvHeads = cfg.numKVHeads;
        const uint32_t headDim = cfg.headDim;
        const uint32_t hk = cfg.ssmGroupCount;
        const uint32_t hv = cfg.ssmTimeStepRank;
        const uint32_t sk = cfg.ssmStateSize;
        const uint32_t m = cfg.ssmHouseholderCount;
        const uint32_t valueDim = cfg.ssmInnerSize;
        const uint32_t sv = hv ? valueDim / hv : 0;
        const uint32_t keyDim = hk * sk;
        const uint32_t kDim = m * keyDim;
        const uint32_t vDim = m * valueDim;
        const uint32_t convChannels = vDim + kDim + keyDim;
        const uint32_t convKernel = cfg.ssmConvKernel;
        const uint32_t nKV = nKvHeads * headDim;
        const uint32_t nQ = nHeads * headDim;
        const uint32_t vocab = cfg.vocabSize;
        const uint32_t seqLen = static_cast<uint32_t>(tokens.size());
        const uint32_t nVirtual = cfg.doryVirtualLayerCount();
        const uint32_t nCond = cfg.loopCondHiddenSize;
        const uint32_t rank = cfg.loopAdapterRank;
        const float eps = cfg.layerNormEpsilon > 0.0f ? cfg.layerNormEpsilon : 1e-5f;
        const float l2Eps = 1e-6f;
        const float gdpScale = 1.0f / std::sqrt(static_cast<float>(sk));

        if (hidden == 0 || nVirtual == 0 || nCond == 0 || convChannels == 0 ||
            sk == 0 || sv == 0 || hv == 0 || hk == 0 || m == 0 ||
            convKernel < 2 || convKernel > 16 || seqLen == 0 || vocab == 0) {
            std::cerr << "[TinyCoder] Dory2 forward: incomplete geometry"
                      << std::endl;
            return tinycoder::Array<float>{};
        }
        if (nHeads % nKvHeads != 0 || hv % hk != 0 || nQ != hidden) {
            std::cerr << "[TinyCoder] Dory2 forward: inconsistent head geometry"
                      << std::endl;
            return tinycoder::Array<float>{};
        }
        if (cfg.maxSeqLen != 0 &&
            kvCache_.pos + seqLen > static_cast<size_t>(cfg.maxSeqLen)) {
            contextFull_ = true;
            std::cerr << "[TinyCoder] context full: " << kvCache_.pos << " cached + "
                      << seqLen << " new > " << cfg.maxSeqLen
                      << "-token window" << std::endl;
            return tinycoder::Array<float>{};
        }
        if (doryConvState_.size() != cfg.doryGdpSlotCount() ||
            doryGdnState_.size() != cfg.doryGdpSlotCount()) {
            std::cerr << "[TinyCoder] Dory2 forward: recurrent state was not "
                         "initialised"
                      << std::endl;
            return tinycoder::Array<float>{};
        }

        ThreadPoolBinding poolBinding(pool_.get());
        // The generic forward allocates the host K/V cache lazily; this path
        // bypasses it, so allocate the slots it will write here.
        if (!ensureHostKv(0)) {
            std::cerr << "[TinyCoder] Dory2 forward: cannot allocate the K/V cache"
                      << std::endl;
            return tinycoder::Array<float>{};
        }
        if (!doryCacheReady_ || doryCacheLoops_ != cfg.loopCount) {
            if (!buildDoryConditionCache()) {
                std::cerr << "[TinyCoder] Dory2 forward: condition cache failed"
                          << std::endl;
                return tinycoder::Array<float>{};
            }
        }

        // ---- Batched prefill path -------------------------------------
        // A prompt is processed in chunks of at most 128 tokens, layer-major.
        // Projections become batched matrix-matrix multiplies (the weight row
        // is decoded once for the whole chunk), while the GDP convolution/delta
        // recurrence and the attention cache stay token-ordered inside the
        // layer.  The loop seam is token-wise, so it runs over the chunk too.
        if (seqLen > 1) {
            const uint32_t maxChunk = std::min<uint32_t>(seqLen, 128u);
            const uint32_t keyGroupP = hv / hk;
            const uint32_t groupLenP = hk ? valueDim / hk : valueDim;
            const uint32_t interP = cfg.intermediateSize;
            const uint32_t nLoopsP = cfg.loopCount;
            const uint32_t maxSeqLenP = cfg.maxSeqLen;

            std::vector<float> ex(static_cast<size_t>(maxChunk) * hidden),
                    en(static_cast<size_t>(maxChunk) * hidden),
                    eb(static_cast<size_t>(maxChunk) * hidden),
                    eih(static_cast<size_t>(maxChunk) * hidden),
                    est(static_cast<size_t>(maxChunk) * hidden),
                    eli(static_cast<size_t>(maxChunk) * hidden),
                    ebl(static_cast<size_t>(maxChunk) * hidden);
            std::vector<float> eadA(static_cast<size_t>(maxChunk) * std::max(rank, 1u)),
                    eadO(static_cast<size_t>(maxChunk) * hidden);
            std::vector<float> eq(static_cast<size_t>(maxChunk) * std::max(nQ, keyDim)),
                    ek(static_cast<size_t>(maxChunk) * std::max(nKV, kDim)),
                    ev(static_cast<size_t>(maxChunk) * std::max(nKV, vDim)),
                    ez(static_cast<size_t>(maxChunk) * valueDim),
                    eao(static_cast<size_t>(maxChunk) * nQ);
            std::vector<float> ealpha(static_cast<size_t>(maxChunk) * hv),
                    ebeta(static_cast<size_t>(maxChunk) * m * hv);
            std::vector<float> egdp(static_cast<size_t>(maxChunk) * valueDim);
            std::vector<float> effn(static_cast<size_t>(maxChunk) * interP);
            std::vector<float> econv(static_cast<size_t>(maxChunk) * convChannels);
            std::vector<float> eqN(static_cast<size_t>(maxChunk) * keyDim);
            std::vector<float> ekN(static_cast<size_t>(maxChunk) * kDim);
            tinycoder::Array<float> ptLogits(
                    tinycoder::Shape{computeAllLogits ? size_t(seqLen) : size_t(1),
                                     size_t(vocab)});
            std::vector<float> ptLogitsRow(vocab);

            auto batchLayer = [&](uint32_t il, uint32_t T, uint32_t posC) -> bool {
                const uint32_t p = cfg.doryPhysicalLayer(il);
                if (p >= layers_.size() || p >= cfg.layerPattern.size()) return false;
                const char kind = cfg.layerPattern[p];
                LayerWeights &w = layers_[p];
                detail::ScopedProfile spLayer("b_layer");
                const int32_t ci = cfg.doryLoopCondition(il);
                const float *gPtr = nullptr;
                const float *bPtr = nullptr;
                const float *gaPtr = nullptr;
                const float *agaPtr = nullptr;
                if (ci >= 0) {
                    const size_t off =
                            (static_cast<size_t>(p) * nLoopsP +
                             static_cast<uint32_t>(ci)) *
                            hidden;
                    gPtr = doryCacheLayerGamma_.data() + off;
                    bPtr = doryCacheLayerBeta_.data() + off;
                    gaPtr = doryCacheLayerGate_.data() + off;
                    if (rank > 0) {
                        agaPtr = doryCacheAdapterGate_.data() +
                                 (static_cast<size_t>(p) * nLoopsP +
                                  static_cast<uint32_t>(ci)) *
                                         rank;
                    }
                }
                ThreadPool::current().parallelForSlab(0, T, [&](uint32_t t) {
                    float *dst = en.data() + static_cast<size_t>(t) * hidden;
                    rmsNormSIMD(ex.data() + static_cast<size_t>(t) * hidden, dst,
                                w.rmsNormAttn.data(), hidden, eps);
                    if (gPtr != nullptr) {
                        for (uint32_t i = 0; i < hidden; ++i)
                            dst[i] = dst[i] * gPtr[i] + bPtr[i];
                    }
                });
                if (ci >= 0 && rank > 0) {
                    detail::matMulVecBatchQuantized(w.doryAdapterDown, en.data(), T, eadA.data());
                    for (uint32_t t = 0; t < T; ++t) {
                        for (uint32_t i = 0; i < rank; ++i)
                            eadA[static_cast<size_t>(t) * rank + i] *= agaPtr[i];
                    }
                    detail::matMulVecBatchQuantized(w.doryAdapterUp, eadA.data(), T, eadO.data());
                    ThreadPool::current().parallelForSlab(
                            0, T * hidden, [&](uint32_t idx) { en[idx] += eadO[idx]; });
                }
                if (kind == '-') {
                    detail::ScopedProfile spMlp("b_mlp");
                    detail::matMulVecBatchQuantized(w.ffnUp, en.data(), T, effn.data());
                    ThreadPool::current().parallelForSlab(0, T * interP, [&](uint32_t idx) {
                        const float v = effn[idx];
                        const float r = v > 0.0f ? v : 0.0f;
                        effn[idx] = r * r;
                    });
                    detail::matMulVecBatchQuantized(w.ffnDown, effn.data(), T, eb.data());
                } else if (kind == '*') {
                    detail::ScopedProfile spAttn("b_attn");
                    detail::matMulVecBatchQuantized(w.attnQ, en.data(), T, eq.data());
                    detail::matMulVecBatchQuantized(w.attnK, en.data(), T, ek.data());
                    detail::matMulVecBatchQuantized(w.attnV, en.data(), T, ev.data());
                    const uint32_t slot = hostKvSlot(il);
                    float *kCache = kvCache_.k.data() +
                                    static_cast<size_t>(slot) * maxSeqLenP * nKV;
                    float *vCache = kvCache_.v.data() +
                                    static_cast<size_t>(slot) * maxSeqLenP * nKV;
                    ThreadPool::current().parallelForSlab(0, T, [&](uint32_t t) {
                        std::memcpy(kCache + (static_cast<size_t>(posC) + t) * nKV,
                                    ek.data() + static_cast<size_t>(t) * nKV,
                                    nKV * sizeof(float));
                        std::memcpy(vCache + (static_cast<size_t>(posC) + t) * nKV,
                                    ev.data() + static_cast<size_t>(t) * nKV,
                                    nKV * sizeof(float));
                    });
                    attentionFused(eq.data(), kCache, vCache, eao.data(), T, posC,
                                   posC + T, il);
                    detail::matMulVecBatchQuantized(w.attnO, eao.data(), T, eb.data());
                } else if (kind == 'M') {
                    detail::ScopedProfile spGdp("b_gdp");
                    detail::matMulVecBatchQuantized(w.attnQ, en.data(), T, eq.data());
                    detail::matMulVecBatchQuantized(w.attnK, en.data(), T, ek.data());
                    detail::matMulVecBatchQuantized(w.attnV, en.data(), T, ev.data());
                    detail::matMulVecBatchQuantized(w.attnGate, en.data(), T, ez.data());
                    detail::matMulVecBatchQuantized(w.ssmAlphaQ, en.data(), T, ealpha.data());
                    detail::matMulVecBatchQuantized(w.ssmBetaQ, en.data(), T, ebeta.data());
                    const uint32_t slot = cfg.doryGdpSlot(il);
                    std::vector<float> &convState = doryConvState_[slot];
                    std::vector<float> &stateM = doryGdnState_[slot];
                    const float *convW =
                            reinterpret_cast<const float *>(w.ssmConv1d.data.data());
                    const uint32_t hist = convKernel - 1;
                    // Causal convolution over the whole chunk: one task per
                    // channel, each streaming its T inputs with the history in
                    // registers.  This replaces T per-token parallel regions.
                    {
                        detail::ScopedProfile spConv("b_gdp_conv");
                        ThreadPool::current().parallelForSlab(0, convChannels, [&](uint32_t c) {
                            float h[16];
                            for (uint32_t i = 0; i < hist; ++i)
                                h[i] = convState[static_cast<size_t>(i) * convChannels + c];
                            float wt[16];
                            for (uint32_t i = 0; i < convKernel; ++i)
                                wt[i] = convW[static_cast<size_t>(c) * convKernel + i];
                            for (uint32_t t = 0; t < T; ++t) {
                                const float src =
                                        c < vDim
                                                ? ev[static_cast<size_t>(t) * vDim + c]
                                        : c < vDim + kDim
                                                ? ek[static_cast<size_t>(t) * kDim +
                                                     (c - vDim)]
                                                : eq[static_cast<size_t>(t) * keyDim +
                                                     (c - vDim - kDim)];
                                float sum = wt[hist] * src;
                                for (uint32_t i = 0; i < hist; ++i) sum += wt[i] * h[i];
                                econv[static_cast<size_t>(t) * convChannels + c] = sum;
                                for (uint32_t i = 0; i + 1u < hist; ++i) h[i] = h[i + 1u];
                                if (hist > 0) h[hist - 1] = src;
                            }
                            for (uint32_t i = 0; i < hist; ++i)
                                convState[static_cast<size_t>(i) * convChannels + c] = h[i];
                        });
                        for (uint32_t t = 0; t < T; ++t)
                            siluSIMD(econv.data() + static_cast<size_t>(t) * convChannels,
                                     convChannels);
                    }
                    {
                        detail::ScopedProfile spL2("b_gdp_l2");
                        // L2-normalise q and k per key head, all tokens in parallel.
                        ThreadPool::current().parallelForSlab(0, T * hk, [&](uint32_t idx) {
                            const uint32_t t = idx / hk;
                            const uint32_t h = idx % hk;
                            const float *src =
                                    econv.data() + static_cast<size_t>(t) * convChannels +
                                    vDim + kDim + h * sk;
                            double ss = 0.0;
                            for (uint32_t d = 0; d < sk; ++d) ss += double(src[d]) * src[d];
                            const float inv = static_cast<float>(
                                    1.0 / std::max(std::sqrt(ss), double(l2Eps)));
                            float *dst = eqN.data() + static_cast<size_t>(t) * keyDim +
                                         h * sk;
                            for (uint32_t d = 0; d < sk; ++d) dst[d] = src[d] * inv;
                        });
                        ThreadPool::current().parallelForSlab(0, T * hk * m, [&](uint32_t idx) {
                            const uint32_t t = idx / (hk * m);
                            const uint32_t rem = idx % (hk * m);
                            const uint32_t hh = rem / hk;
                            const uint32_t h = rem % hk;
                            const float *src =
                                    econv.data() + static_cast<size_t>(t) * convChannels +
                                    vDim + static_cast<size_t>(hh) * keyDim + h * sk;
                            double ss = 0.0;
                            for (uint32_t d = 0; d < sk; ++d) ss += double(src[d]) * src[d];
                            const float inv = static_cast<float>(
                                    1.0 / std::max(std::sqrt(ss), double(l2Eps)));
                            float *dst = ekN.data() + static_cast<size_t>(t) * kDim +
                                         static_cast<size_t>(hh) * keyDim + h * sk;
                            for (uint32_t d = 0; d < sk; ++d) dst[d] = src[d] * inv;
                        });
                    }
                    {
                        detail::ScopedProfile spRec("b_gdp_recur");
                        // Delta rule per value head, all tokens in order; the state
                        // stays in this thread's registers for the whole chunk.
                        ThreadPool::current().parallelForSlab(0, hv, [&](uint32_t h) {
                            const uint32_t hkr = h / keyGroupP;
                            std::vector<float> S(static_cast<size_t>(sv) * sk);
                            float *srcS =
                                    stateM.data() + static_cast<size_t>(h) * sv * sk;
                            std::memcpy(S.data(), srcS, S.size() * sizeof(float));
                            for (uint32_t t = 0; t < T; ++t) {
                                const float a = dorySoftplus(
                                        ealpha[static_cast<size_t>(t) * hv + h] +
                                        w.ssmDtBiasFull.data()[h]);
                                const float dec = std::exp(a * w.ssmA.data()[h]);
                                for (uint32_t i = 0; i < sv * sk; ++i) S[i] *= dec;
                                const float *qp =
                                        eqN.data() + static_cast<size_t>(t) * keyDim +
                                        hkr * sk;
                                float *outRow =
                                        egdp.data() + static_cast<size_t>(t) * valueDim +
                                        static_cast<size_t>(h) * sv;
                                for (uint32_t hh = 0; hh < m; ++hh) {
                                    const float *kp =
                                            ekN.data() + static_cast<size_t>(t) * kDim +
                                            static_cast<size_t>(hh) * keyDim + hkr * sk;
                                    const float *vp =
                                            econv.data() +
                                            static_cast<size_t>(t) * convChannels +
                                            static_cast<size_t>(hh) * valueDim +
                                            static_cast<size_t>(h) * sv;
                                    const float b = dorySigmoid(
                                            ebeta[static_cast<size_t>(t) * m * hv +
                                                  static_cast<size_t>(hh) * hv + h]);
                                    for (uint32_t j = 0; j < sv; ++j) {
                                        float *row = S.data() + static_cast<size_t>(j) * sk;
                                        float dot = 0.0f;
                                        for (uint32_t i = 0; i < sk; ++i) dot += row[i] * kp[i];
                                        const float delta = (vp[j] - dot) * b;
                                        float o = 0.0f;
                                        for (uint32_t i = 0; i < sk; ++i) {
                                            row[i] += delta * kp[i];
                                            o += row[i] * qp[i];
                                        }
                                        if (hh == m - 1) outRow[j] = o * gdpScale;
                                    }
                                }
                                for (uint32_t j = 0; j < sv; ++j) {
                                    const float z =
                                            ez[static_cast<size_t>(t) * valueDim +
                                               static_cast<size_t>(h) * sv + j];
                                    outRow[j] *= dorySigmoid(z) * z;
                                }
                            }
                            std::memcpy(srcS, S.data(), S.size() * sizeof(float));
                        });
                    }
                    {
                        detail::ScopedProfile spNorm("b_gdp_norm");
                        ThreadPool::current().parallelForSlab(0, T * hk, [&](uint32_t idx) {
                            const uint32_t t = idx / hk;
                            const uint32_t g = idx % hk;
                            float *row = egdp.data() +
                                         static_cast<size_t>(t) * valueDim +
                                         static_cast<size_t>(g) * groupLenP;
                            rmsNormSIMD(row, row,
                                        w.ssmNorm.data() +
                                                static_cast<size_t>(g) * groupLenP,
                                        groupLenP, eps);
                        });
                    }
                    detail::matMulVecBatchQuantized(w.ssmOut, egdp.data(), T, eb.data());
                } else {
                    return false;
                }
                if (gaPtr != nullptr) {
                    ThreadPool::current().parallelForSlab(
                            0, T * hidden, [&](uint32_t idx) {
                                const uint32_t i = idx % hidden;
                                ex[idx] += eb[idx] * gaPtr[i];
                            });
                } else {
                    ThreadPool::current().parallelForSlab(
                            0, T * hidden, [&](uint32_t idx) { ex[idx] += eb[idx]; });
                }
                (void) posC;
                return true;
            };

            for (uint32_t done = 0; done < seqLen;) {
                const uint32_t T = std::min(maxChunk, seqLen - done);
                const uint32_t posC = static_cast<uint32_t>(kvCache_.pos) + done;
                for (uint32_t t = 0; t < T; ++t) {
                    const int32_t tok = tokens[done + t];
                    if (tok < 0 ||
                        tok >= static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                        std::cerr << "[TinyCoder] Dory2 prefill: token " << tok
                                  << " outside the embedding table" << std::endl;
                        return tinycoder::Array<float>{};
                    }
                    auto emb = quantizedEmbeddings_.getRow(static_cast<uint32_t>(tok));
                    if (emb.size() != hidden) {
                        std::cerr << "[TinyCoder] Dory2 prefill: bad embedding row"
                                  << std::endl;
                        return tinycoder::Array<float>{};
                    }
                    std::memcpy(ex.data() + static_cast<size_t>(t) * hidden,
                                emb.data(), hidden * sizeof(float));
                }
                uint32_t il = 0;
                for (uint32_t p = 0; p < cfg.nInputLayers; ++p) {
                    if (!batchLayer(il++, T, posC)) {
                        std::cerr << "[TinyCoder] Dory2 prefill: layer failure"
                                  << std::endl;
                        return tinycoder::Array<float>{};
                    }
                }
                std::memcpy(eih.data(), ex.data(), static_cast<size_t>(T) * hidden * 4);
                std::memcpy(est.data(), ex.data(), static_cast<size_t>(T) * hidden * 4);
                for (uint32_t k = 0; k < nLoopsP; ++k) {
                    ThreadPool::current().parallelForSlab(
                            0, T * hidden, [&](uint32_t idx) {
                                eli[idx] = est[idx] + eih[idx];
                            });
                    if (k > 0) {
                        const float *eg = doryCacheEntryGamma_.data() +
                                          static_cast<size_t>(k) * hidden;
                        const float *eep = doryCacheEntryBeta_.data() +
                                           static_cast<size_t>(k) * hidden;
                        const float *em = cfg.loopInputMixing
                                                  ? doryCacheEntryMix_.data() +
                                                            static_cast<size_t>(k) * hidden
                                                  : nullptr;
                        ThreadPool::current().parallelForSlab(0, T, [&](uint32_t t) {
                            float *dst = en.data() + static_cast<size_t>(t) * hidden;
                            rmsNormSIMD(eli.data() + static_cast<size_t>(t) * hidden, dst,
                                        doryEntryNorm.data(), hidden, eps);
                            const float *ih =
                                    eih.data() + static_cast<size_t>(t) * hidden;
                            float *xr = ex.data() + static_cast<size_t>(t) * hidden;
                            for (uint32_t i = 0; i < hidden; ++i) {
                                float v = dst[i] * eg[i] + eep[i];
                                if (em != nullptr) v += ih[i] * em[i];
                                xr[i] = v;
                            }
                        });
                    } else {
                        std::memcpy(ex.data(), eli.data(),
                                    static_cast<size_t>(T) * hidden * 4);
                    }
                    for (uint32_t r = 0; r < cfg.nRecurrentLayers; ++r) {
                        if (!batchLayer(il++, T, posC)) {
                            std::cerr << "[TinyCoder] Dory2 prefill: layer failure"
                                      << std::endl;
                            return tinycoder::Array<float>{};
                        }
                    }
                    detail::matMulVecBatchQuantized(doryStateUpdate, eli.data(), T, ebl.data());
                    const float *exitV =
                            doryCacheExitGate_.data() + static_cast<size_t>(k) * hidden;
                    ThreadPool::current().parallelForSlab(0, T, [&](uint32_t t) {
                        const float *bl = ebl.data() + static_cast<size_t>(t) * hidden;
                        const float *xr = ex.data() + static_cast<size_t>(t) * hidden;
                        float *st = est.data() + static_cast<size_t>(t) * hidden;
                        for (uint32_t i = 0; i < hidden; ++i) {
                            const uint32_t idx = t * hidden + i;
                            (void) idx;
                            const float b =
                                    dorySigmoid(bl[i] + doryStateUpdateBias.data()[i]) *
                                    doryCacheAlpha_[i];
                            st[i] += b * (xr[i] - st[i]) * exitV[i];
                        }
                    });
                }
                std::memcpy(ex.data(), est.data(), static_cast<size_t>(T) * hidden * 4);
                for (uint32_t r = 0; r < cfg.nOutputLayers; ++r) {
                    if (!batchLayer(il++, T, posC)) {
                        std::cerr << "[TinyCoder] Dory2 prefill: layer failure"
                                  << std::endl;
                        return tinycoder::Array<float>{};
                    }
                }
                if (computeAllLogits) {
                    for (uint32_t t = 0; t < T; ++t) {
                        rmsNormSIMD(ex.data() + static_cast<size_t>(t) * hidden,
                                    en.data() + static_cast<size_t>(t) * hidden,
                                    finalNorm_.data(), hidden, eps);
                        if (!lmHead_.empty() && !lmHeadTied_) {
                            lmHead_.matMulVec(en.data() + static_cast<size_t>(t) * hidden,
                                              ptLogitsRow.data());
                        } else {
                            for (uint32_t v = 0; v < vocab; ++v)
                                ptLogitsRow[v] = quantizedEmbeddings_.dotRow(
                                        en.data() + static_cast<size_t>(t) * hidden, v);
                        }
                        std::memcpy(ptLogits.data() +
                                            static_cast<size_t>(done + t) * vocab,
                                    ptLogitsRow.data(),
                                    static_cast<size_t>(vocab) * sizeof(float));
                    }
                } else if (done + T == seqLen) {
                    const uint32_t t = T - 1;
                    rmsNormSIMD(ex.data() + static_cast<size_t>(t) * hidden,
                                en.data() + static_cast<size_t>(t) * hidden,
                                finalNorm_.data(), hidden, eps);
                    if (!lmHead_.empty() && !lmHeadTied_) {
                        lmHead_.matMulVec(en.data() + static_cast<size_t>(t) * hidden,
                                          ptLogitsRow.data());
                    } else {
                        for (uint32_t v = 0; v < vocab; ++v)
                            ptLogitsRow[v] = quantizedEmbeddings_.dotRow(
                                    en.data() + static_cast<size_t>(t) * hidden, v);
                    }
                    std::memcpy(ptLogits.data(), ptLogitsRow.data(),
                                static_cast<size_t>(vocab) * sizeof(float));
                }
                done += T;
            }
            kvCache_.pos += seqLen;
            return ptLogits;
        }

        tinycoder::Array<float> logits(
                tinycoder::Shape{computeAllLogits ? size_t(seqLen) : size_t(1),
                                 size_t(vocab)});
        std::vector<float> logitsRow(vocab);

        // Per-token scratch, reused for every token and block.
        std::vector<float> x(hidden), normed(hidden), branch(hidden);
        std::vector<float> gamma(hidden);
        std::vector<float> adapterA(rank ? rank : 1);
        // GDP and attention write different row counts into the shared
        // projection buffers: GDP q/k/v are keyDim/kDim/vDim wide.
        std::vector<float> qVec(std::max(nQ, keyDim)),
                kVec(std::max(nKV, kDim)), vVec(std::max(nKV, vDim)),
                attnOut(nQ);
        std::vector<float> zVec(valueDim), alphaRaw(hv),
                betaRaw(static_cast<size_t>(m) * hv);
        std::vector<float> betaSig(static_cast<size_t>(m) * hv), decayV(hv);
        std::vector<float> mixed(convChannels), convOut(convChannels);
        std::vector<float> qN(keyDim), kN(kDim);
        std::vector<float> gdpOut(valueDim);
        std::vector<float> ffnAct(cfg.intermediateSize);
        std::vector<float> inputH(hidden), state(hidden), loopInput(hidden),
                blend(hidden);

        const uint32_t maxSeqLen = cfg.maxSeqLen;
        const uint32_t keyGroup = hv / hk;
        const uint32_t groupLen = hk ? valueDim / hk : valueDim;
        const uint32_t inter = cfg.intermediateSize;

        // ---- Per-block mixer.  `il` is the virtual (executed) layer index;
        // the weights and the layer pattern are indexed by the physical block.
        auto runLayer = [&](uint32_t il, uint32_t tokenPos) -> bool {
            const uint32_t p = cfg.doryPhysicalLayer(il);
            if (p >= layers_.size() || p >= cfg.layerPattern.size()) return false;
            const char kind = cfg.layerPattern[p];
            LayerWeights &w = layers_[p];

            detail::ScopedProfile spCond("dory_layer");
            rmsNormSIMD(x.data(), normed.data(), w.rmsNormAttn.data(), hidden, eps);

            const int32_t ci = cfg.doryLoopCondition(il);
            const float *gPtr = nullptr;
            const float *bPtr = nullptr;
            const float *gaPtr = nullptr;
            const float *agaPtr = nullptr;
            if (ci >= 0) {
                const size_t off =
                        (static_cast<size_t>(p) * cfg.loopCount +
                         static_cast<uint32_t>(ci)) *
                        hidden;
                gPtr = doryCacheLayerGamma_.data() + off;
                bPtr = doryCacheLayerBeta_.data() + off;
                gaPtr = doryCacheLayerGate_.data() + off;
                if (rank > 0) {
                    agaPtr = doryCacheAdapterGate_.data() +
                             (static_cast<size_t>(p) * cfg.loopCount +
                              static_cast<uint32_t>(ci)) *
                                     rank;
                }
                for (uint32_t i = 0; i < hidden; ++i) {
                    normed[i] = normed[i] * gPtr[i] + bPtr[i];
                }
                if (rank > 0) {
                    w.doryAdapterDown.matMulVec(normed.data(), adapterA.data());
                    for (uint32_t i = 0; i < rank; ++i) adapterA[i] *= agaPtr[i];
                    w.doryAdapterUp.matMulVec(adapterA.data(), gamma.data());
                    for (uint32_t i = 0; i < hidden; ++i) {
                        normed[i] += gamma[i];
                    }
                }
            }

            if (kind == '-') {
                detail::ScopedProfile spMlp("dory_mlp");
                // relu2 MLP: down(relu(up(x))^2), no gate projection.
                w.ffnUp.matMulVec(normed.data(), ffnAct.data());
                ThreadPool::current().parallelForSlab(0, inter, [&](uint32_t i) {
                    const float v = ffnAct[i];
                    const float r = v > 0.0f ? v : 0.0f;
                    ffnAct[i] = r * r;
                });
                w.ffnDown.matMulVec(ffnAct.data(), branch.data());
            } else if (kind == '*') {
                detail::ScopedProfile spAttn("dory_attn");
                // Full attention, NoPE, causal over the granted window.
                w.attnQ.matMulVec(normed.data(), qVec.data());
                w.attnK.matMulVec(normed.data(), kVec.data());
                w.attnV.matMulVec(normed.data(), vVec.data());
                const uint32_t slot = hostKvSlot(il);
                float *kCache = kvCache_.k.data() +
                                static_cast<size_t>(slot) * maxSeqLen * nKV;
                float *vCache = kvCache_.v.data() +
                                static_cast<size_t>(slot) * maxSeqLen * nKV;
                std::memcpy(kCache + static_cast<size_t>(tokenPos) * nKV,
                            kVec.data(), nKV * sizeof(float));
                std::memcpy(vCache + static_cast<size_t>(tokenPos) * nKV,
                            vVec.data(), nKV * sizeof(float));
                attentionFused(qVec.data(), kCache, vCache, attnOut.data(), 1,
                               tokenPos, tokenPos + 1, il);
                w.attnO.matMulVec(attnOut.data(), branch.data());
            } else if (kind == 'M') {
                detail::ScopedProfile spGdp("dory_gdp");
                // ---- Gated delta product ----
                {
                    detail::ScopedProfile spProj("dory_gdp_proj");
                    w.attnQ.matMulVec(normed.data(), qVec.data());
                    w.attnK.matMulVec(normed.data(), kVec.data());
                    w.attnV.matMulVec(normed.data(), vVec.data());
                    w.attnGate.matMulVec(normed.data(), zVec.data());
                    w.ssmAlphaQ.matMulVec(normed.data(), alphaRaw.data());
                    w.ssmBetaQ.matMulVec(normed.data(), betaRaw.data());
                }

                for (uint32_t h = 0; h < hv; ++h) {
                    const float a =
                            dorySoftplus(alphaRaw[h] + w.ssmDtBiasFull.data()[h]);
                    decayV[h] = a * w.ssmA.data()[h];
                }
                for (uint32_t i = 0; i < static_cast<uint32_t>(m) * hv; ++i) {
                    betaSig[i] = dorySigmoid(betaRaw[i]);
                }

                // mixed = [v (m*vd) | k (m*kd) | q (kd)]
                std::memcpy(mixed.data(), vVec.data(), vDim * sizeof(float));
                std::memcpy(mixed.data() + vDim, kVec.data(), kDim * sizeof(float));
                std::memcpy(mixed.data() + vDim + kDim, qVec.data(),
                            keyDim * sizeof(float));

                std::vector<float> &convState = doryConvState_[cfg.doryGdpSlot(il)];
                const float *convW =
                        reinterpret_cast<const float *>(w.ssmConv1d.data.data());
                const uint32_t hist = convKernel - 1;
                ThreadPool::current().parallelForSlab(0, convChannels, [&](uint32_t c) {
                    float sum = 0.0f;
                    for (uint32_t i = 0; i < convKernel; ++i) {
                        const float in = i < hist
                                                 ? convState[static_cast<size_t>(i) *
                                                                     convChannels +
                                                             c]
                                                 : mixed[c];
                        sum += convW[static_cast<size_t>(c) * convKernel + i] * in;
                    }
                    convOut[c] = sum;
                });
                siluSIMD(convOut.data(), convChannels);
                if (hist > 1) {
                    std::memmove(convState.data(), convState.data() + convChannels,
                                 static_cast<size_t>(hist - 1) * convChannels * sizeof(float));
                }
                std::memcpy(convState.data() + static_cast<size_t>(hist - 1) * convChannels,
                            mixed.data(), convChannels * sizeof(float));

                // L2-normalise q (1) and k (m) per key head.
                {
                    detail::ScopedProfile spRec("dory_gdp_recur");
                    ThreadPool::current().parallelForSlab(0, hk, [&](uint32_t h) {
                        double ss = 0.0;
                        const float *src = convOut.data() + vDim + kDim + h * sk;
                        for (uint32_t d = 0; d < sk; ++d) ss += double(src[d]) * src[d];
                        const float inv = static_cast<float>(
                                1.0 / std::max(std::sqrt(ss), double(l2Eps)));
                        for (uint32_t d = 0; d < sk; ++d) qN[h * sk + d] = src[d] * inv;
                    });
                    ThreadPool::current().parallelForSlab(0, hk * m, [&](uint32_t idx) {
                        const uint32_t hh = idx / hk;
                        const uint32_t h = idx % hk;
                        const float *src = convOut.data() + vDim +
                                           static_cast<size_t>(hh) * keyDim + h * sk;
                        double ss = 0.0;
                        for (uint32_t d = 0; d < sk; ++d) ss += double(src[d]) * src[d];
                        const float inv = static_cast<float>(
                                1.0 / std::max(std::sqrt(ss), double(l2Eps)));
                        float *dst = kN.data() + static_cast<size_t>(hh) * keyDim + h * sk;
                        for (uint32_t d = 0; d < sk; ++d) dst[d] = src[d] * inv;
                    });

                    std::vector<float> &stateM = doryGdnState_[cfg.doryGdpSlot(il)];
                    const float *convV = convOut.data();
                    ThreadPool::current().parallelForSlab(0, hv, [&](uint32_t h) {
                        const uint32_t hkr = h / keyGroup;
                        float *S = stateM.data() + static_cast<size_t>(h) * sv * sk;
                        const float dec = std::exp(decayV[h]);
                        for (uint32_t i = 0; i < sv * sk; ++i) S[i] *= dec;
                        const float *qp = qN.data() + hkr * sk;
                        float *outRow = gdpOut.data() + static_cast<size_t>(h) * sv;
                        for (uint32_t hh = 0; hh < m; ++hh) {
                            const float *kp = kN.data() +
                                              static_cast<size_t>(hh) * keyDim + hkr * sk;
                            const float *vp = convV +
                                              static_cast<size_t>(hh) * valueDim +
                                              static_cast<size_t>(h) * sv;
                            const float b = betaSig[static_cast<size_t>(hh) * hv + h];
                            for (uint32_t j = 0; j < sv; ++j) {
                                float *row = S + static_cast<size_t>(j) * sk;
                                float dot = 0.0f;
                                for (uint32_t i = 0; i < sk; ++i) dot += row[i] * kp[i];
                                const float delta = (vp[j] - dot) * b;
                                float o = 0.0f;
                                for (uint32_t i = 0; i < sk; ++i) {
                                    row[i] += delta * kp[i];
                                    o += row[i] * qp[i];
                                }
                                if (hh == m - 1) outRow[j] = o * gdpScale;
                            }
                        }
                        for (uint32_t j = 0; j < sv; ++j) {
                            const float z = zVec[static_cast<size_t>(h) * sv + j];
                            outRow[j] *= dorySigmoid(z) * z;
                        }
                    });
                    // Group RMSNorm over valueDim/hk elements, then ssm_norm.
                    for (uint32_t g = 0; g < hk; ++g) {
                        float *row = gdpOut.data() + static_cast<size_t>(g) * groupLen;
                        rmsNormSIMD(row, row, w.ssmNorm.data() + static_cast<size_t>(g) * groupLen,
                                    groupLen, eps);
                    }
                }
                {
                    detail::ScopedProfile spOut("dory_gdp_out");
                    w.ssmOut.matMulVec(gdpOut.data(), branch.data());
                }
            } else {
                return false;
            }

            if (gaPtr != nullptr) {
                for (uint32_t i = 0; i < hidden; ++i) {
                    branch[i] *= gaPtr[i];
                }
            }
            for (uint32_t i = 0; i < hidden; ++i) x[i] += branch[i];
            return true;
        };

        for (uint32_t s = 0; s < seqLen; ++s) {
            const int32_t tok = tokens[s];
            if (tok < 0 ||
                tok >= static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                std::cerr << "[TinyCoder] Dory2 forward: token " << tok
                          << " outside the embedding table" << std::endl;
                return tinycoder::Array<float>{};
            }
            auto emb = quantizedEmbeddings_.getRow(static_cast<uint32_t>(tok));
            if (emb.size() != hidden) {
                std::cerr << "[TinyCoder] Dory2 forward: bad embedding row"
                          << std::endl;
                return tinycoder::Array<float>{};
            }
            std::memcpy(x.data(), emb.data(), hidden * sizeof(float));

            const uint32_t tokenPos =
                    static_cast<uint32_t>(kvCache_.pos) + s;
            uint32_t il = 0;
            for (uint32_t p = 0; p < cfg.nInputLayers; ++p) {
                if (!runLayer(il++, tokenPos)) {
                    std::cerr << "[TinyCoder] Dory2 forward: layer failure at "
                              << (il - 1) << std::endl;
                    return tinycoder::Array<float>{};
                }
            }
            std::memcpy(inputH.data(), x.data(), hidden * sizeof(float));
            std::memcpy(state.data(), x.data(), hidden * sizeof(float));

            for (uint32_t k = 0; k < cfg.loopCount; ++k) {
                for (uint32_t i = 0; i < hidden; ++i) {
                    loopInput[i] = state[i] + inputH[i];
                }
                std::memcpy(x.data(), loopInput.data(), hidden * sizeof(float));
                if (k > 0) {
                    rmsNormSIMD(loopInput.data(), normed.data(), doryEntryNorm.data(),
                                hidden, eps);
                    const float *eg =
                            doryCacheEntryGamma_.data() + static_cast<size_t>(k) * hidden;
                    const float *eb =
                            doryCacheEntryBeta_.data() + static_cast<size_t>(k) * hidden;
                    for (uint32_t i = 0; i < hidden; ++i) {
                        x[i] = normed[i] * eg[i] + eb[i];
                    }
                    if (cfg.loopInputMixing) {
                        const float *em = doryCacheEntryMix_.data() +
                                          static_cast<size_t>(k) * hidden;
                        for (uint32_t i = 0; i < hidden; ++i) {
                            x[i] += inputH[i] * em[i];
                        }
                    }
                }
                for (uint32_t r = 0; r < cfg.nRecurrentLayers; ++r) {
                    if (!runLayer(il++, tokenPos)) {
                        std::cerr << "[TinyCoder] Dory2 forward: layer failure at "
                                  << (il - 1) << std::endl;
                        return tinycoder::Array<float>{};
                    }
                }

                // State blend: state += (new_state - state) * exit_gate, where
                // new_state = state + beta * (cur - state).  exit_gate is the
                // linear head (plus its bias) and, on the first pass only, +1.
                doryStateUpdate.matMulVec(loopInput.data(), blend.data());
                const float *exitV =
                        doryCacheExitGate_.data() + static_cast<size_t>(k) * hidden;
                for (uint32_t i = 0; i < hidden; ++i) {
                    const float b = dorySigmoid(blend[i] + doryStateUpdateBias.data()[i]) *
                                    doryCacheAlpha_[i];
                    state[i] += b * (x[i] - state[i]) * exitV[i];
                }
            }
            std::memcpy(x.data(), state.data(), hidden * sizeof(float));

            for (uint32_t r = 0; r < cfg.nOutputLayers; ++r) {
                if (!runLayer(il++, tokenPos)) {
                    std::cerr << "[TinyCoder] Dory2 forward: layer failure at "
                              << (il - 1) << std::endl;
                    return tinycoder::Array<float>{};
                }
            }

            if (computeAllLogits || s + 1 == seqLen) {
                rmsNormSIMD(x.data(), normed.data(), finalNorm_.data(), hidden, eps);
                if (!lmHead_.empty() && !lmHeadTied_) {
                    lmHead_.matMulVec(normed.data(), logitsRow.data());
                } else {
                    for (uint32_t v = 0; v < vocab; ++v) {
                        logitsRow[v] = quantizedEmbeddings_.dotRow(normed.data(), v);
                    }
                }
                const size_t row = computeAllLogits ? s : 0u;
                std::memcpy(logits.data() + row * vocab, logitsRow.data(),
                            static_cast<size_t>(vocab) * sizeof(float));
            }
        }

        kvCache_.pos += seqLen;
        return logits;
    }

}// namespace tinycoder
