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

// Qwen4-35B-A3B (qwen4exp) CPU forward.
//
// This architecture does not fit ModelForward's dense loop: the residual is hc
// parallel streams of n_embd (4 x 2048 = 8192 wide), every per-block RMSNorm is
// replaced by the hyper-connection mixer, and there is no output_norm (the
// final mixer is the norm).  The per-block order, taken from the reference
// implementation in llama.cpp's src/models/qwen4exp.cpp, is:
//
//   res = hc identical copies of the embedding
//   for each block:
//     if PLE block: res += gated_value + conv(causal, dilation 3, kernel 4)
//     mix   = hc_mix(res, hc_attn_*)         // gated mean of the normed streams
//     out   = GDN(mix) or attention(mix)      // sigmoid output gates in both
//     res   = hc_combine(res, out, inject)
//     mix   = hc_mix(res, hc_ffn_*)
//     out   = MoE(mix) + shared_expert(mix)
//     res   = hc_combine(res, out, inject)
//   head = hc_mix(res, output_hc_*) -> output projection
//
// hc_mix: per-stream RMSNorm with the [n_embd, hc] gamma, a [hc_low_rank + hc]
// projection (the last hc rows are the scatter weights), silu, a
// [hc_low_rank -> hc*n_embd] gate, then the per-stream mean of xn*sigmoid(gate).
// hc_combine: every stream adds the same block output scaled by
// 2*sigmoid(inject[stream]).
//
// Decode is token-at-a-time: the recurrent state, the K/V cache and the PLE
// conv history are updated per token, so a prefill of N tokens is N decode
// steps.  Correct, not fast; batching the linear layers is the next milestone.
//
// QSA is implemented as DENSE attention.  The reference selects the top
// indexer_top_k/kpool pools; with the 2048-token window the engine grants, all
// 512 pools are selected, so dense attention is the same computation here.
// Beyond 2048 tokens the selection matters and this path would diverge.

#include "GGMLDequantize.hpp"
#include "IModelLoader.hpp"
#include "Model.hpp"
#include "ModelInternal.hpp"
#include "SIMDMatMulVec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace tinycoder {

    namespace {

        float qw4Sigmoid(float x) {
            return 1.0f / (1.0f + std::exp(-x));
        }

        float qw4Softplus(float x) {
            return x > 20.0f ? x : std::log1p(std::exp(x));
        }

        /// @brief RMSNorm over one hc stream with a per-stream gamma slice.
        void qw4StreamNorm(const float *x, float *out, const float *gamma,
                           uint32_t n) {
            rmsNormSIMD(x, out, gamma, n);
        }

        /// @brief Dequantize one row of a quantized matrix into `out[cols]`.
        void qw4DequantRow(const QuantizedMatrix &m, uint32_t row, float *out) {
            const uint32_t blockSize = ggmlBlockSize(m.type);
            const uint32_t typeSize = ggmlTypeSize(m.type);
            const uint64_t blocksPerRow =
                    (static_cast<uint64_t>(m.cols) + blockSize - 1) / blockSize;
            const uint8_t *rowPtr = m.data.data() + static_cast<size_t>(row) *
                                                            blocksPerRow * typeSize;
            for (uint64_t b = 0; b < blocksPerRow; ++b) {
                GGMLDequantize::dequantizeBlock(m.type, rowPtr + b * typeSize,
                                                out + b * blockSize, blockSize);
            }
        }

    }// namespace

    tinycoder::Array<float> Model::forwardQwen4(const std::vector<int32_t> &tokens,
                                                bool computeAllLogits) {
        const ModelConfig &c = config_;
        const uint32_t H = c.hiddenSize;    // 2048
        const uint32_t hc = c.hcCount;      // 4
        const uint32_t hcDim = H * hc;      // 8192
        const uint32_t hcLR = c.hcLowRank;  // 256
        const uint32_t vocab = c.vocabSize; // 248320
        const uint32_t nLayer = c.numLayers;// 41 (last = MTP, not run)
        const float eps = c.layerNormEpsilon > 0.0f ? c.layerNormEpsilon : 1e-6f;

        // GDN geometry.
        const uint32_t dInner = c.ssmInnerSize;             // 4096
        const uint32_t headK = c.ssmStateSize;              // 128
        const uint32_t nKHeads = c.ssmGroupCount;           // 16
        const uint32_t nVHeads = c.ssmTimeStepRank;         // 32
        const uint32_t headV = headK;                       // 128
        const uint32_t keyDim = headK * nKHeads;            // 2048
        const uint32_t valueDim = headV * nVHeads;          // 4096
        const uint32_t convChannels = 2 * keyDim + valueDim;// 8192
        const uint32_t convKernel = c.ssmConvKernel;        // 4
        const uint32_t qkvDim = 2 * keyDim + valueDim;      // 8192

        // Full-attention geometry.
        const uint32_t nHeads = c.numAttentionHeads;// 16
        const uint32_t nKVHeads = c.numKVHeads;     // 2
        const uint32_t headDim = c.attentionKeyLength > 0 ? c.attentionKeyLength
                                                          : H / nHeads;// 256
        const uint32_t nGroups = nHeads / nKVHeads;
        const float kqScale = 1.0f / std::sqrt(static_cast<float>(headDim));

        // PLE geometry.
        const uint32_t pleHeads = c.pleHeadsPerNgram * (c.pleNgramSize - 1);// 16
        const uint32_t pleHeadDim = c.perLayerInputDim;                     // 128
        const uint32_t pleWidth = pleHeads * pleHeadDim;                    // 2048
        const uint32_t pleKernel = c.pleConvKernel;                         // 4
        const uint32_t pleDil = c.pleNgramSize;                             // 3
        const uint32_t pleHist = (pleKernel - 1) * pleDil;                  // 9

        if (quantizedEmbeddings_.vocabSize == 0) {
            std::cerr << "[TinyCoder] qwen4exp: token embedding table is empty"
                      << std::endl;
            return tinycoder::Array<float>{};
        }
        if (kvCache_.pos + tokens.size() > c.maxSeqLen) {
            contextFull_ = true;
            std::cerr << "[TinyCoder] context full: " << kvCache_.pos
                      << " cached + " << tokens.size() << " new > "
                      << c.maxSeqLen << "-token window" << std::endl;
            return tinycoder::Array<float>{};
        }
        if (!ensureHostKv(0)) return tinycoder::Array<float>{};

        // The PLE conv history belongs to the PLE block only; one buffer is
        // enough (pleLayer is a single block).
        if (kvCache_.pos == 0) {
            qwen4Tokens_.clear();
            // pleHist past rows + the current one (the conv window is
            // [t - (K-1)*dil, t], which is pleHist+1 samples for a kernel of
            // K and a dilation of dil).
            qwen4PleConvHist_.assign(static_cast<size_t>(pleHist + 1) * hcDim, 0.0f);
        }
        if (qwen4PleConvHist_.size() !=
            static_cast<size_t>(pleHist + 1) * hcDim) {
            qwen4PleConvHist_.assign(static_cast<size_t>(pleHist + 1) * hcDim, 0.0f);
        }

        const bool qw4Trace = std::getenv("TINYCODER_QWEN4_TRACE") != nullptr;
        const char *qw4DumpDir = std::getenv("TINYCODER_QWEN4_DUMP");
        std::vector<std::vector<float>> qw4Dump;
        std::vector<float> qw4DumpInit, qw4DumpHead;
        if (qw4DumpDir != nullptr && qw4DumpDir[0] != '\0') {
            qw4Dump.assign(nLayer,
                           std::vector<float>(tokens.size() * hcDim, 0.0f));
            qw4DumpInit.assign(tokens.size() * hcDim, 0.0f);
            qw4DumpHead.assign(tokens.size() * H, 0.0f);
        }

        // ---- buffers (one set per forward call) ----
        std::vector<float> res(static_cast<size_t>(hc) * H, 0.0f);// streams
        std::vector<float> xn(static_cast<size_t>(hc) * H, 0.0f); // normed streams
        std::vector<float> loInj(hcLR + hc, 0.0f);
        std::vector<float> lo(hcLR, 0.0f);
        std::vector<float> hcGate(static_cast<size_t>(hc) * H, 0.0f);
        std::vector<float> mix(H, 0.0f);
        std::vector<float> inject(hc, 0.0f);
        std::vector<float> blockOut(H, 0.0f);
        std::vector<float> ffnOut(H, 0.0f);

        // GDN scratch.
        std::vector<float> qkvz(static_cast<size_t>(qkvDim) + valueDim, 0.0f);
        std::vector<float> betaAlpha(2 * nVHeads, 0.0f);
        std::vector<float> beta(nVHeads, 0.0f), alpha(nVHeads, 0.0f),
                gateV(nVHeads, 0.0f);
        std::vector<float> convInput(static_cast<size_t>(convKernel) * convChannels,
                                     0.0f);
        std::vector<float> convOut(convChannels, 0.0f);
        std::vector<float> qN(static_cast<size_t>(headK) * nVHeads, 0.0f);
        std::vector<float> kN(static_cast<size_t>(headK) * nVHeads, 0.0f);
        std::vector<float> vN(static_cast<size_t>(headV) * nVHeads, 0.0f);
        std::vector<float> gdnOut(static_cast<size_t>(headV) * nVHeads, 0.0f);
        std::vector<float> gdnNorm(static_cast<size_t>(headV) * nVHeads, 0.0f);
        std::vector<float> gdnGated(dInner, 0.0f);

        // Attention scratch.
        std::vector<float> qg(static_cast<size_t>(nHeads) * 2 * headDim, 0.0f);
        std::vector<float> q(static_cast<size_t>(nHeads) * headDim, 0.0f);
        std::vector<float> k(static_cast<size_t>(nKVHeads) * headDim, 0.0f);
        std::vector<float> v(static_cast<size_t>(nKVHeads) * headDim, 0.0f);
        std::vector<float> attnOut(static_cast<size_t>(nHeads) * headDim, 0.0f);
        std::vector<float> attnAcc(headDim, 0.0f);

        // PLE scratch.
        std::vector<float> pleEmb(pleWidth, 0.0f);
        std::vector<float> pleKey(static_cast<size_t>(hc) * H, 0.0f);
        std::vector<float> pleValue(H, 0.0f);
        std::vector<float> pleQuery(static_cast<size_t>(hc) * H, 0.0f);
        std::vector<float> pleGated(static_cast<size_t>(hc) * H, 0.0f);
        std::vector<float> pleConv(static_cast<size_t>(hc) * H, 0.0f);
        std::vector<float> pleNorm(static_cast<size_t>(hc) * H, 0.0f);

        auto l2 = [](const float *v, size_t n) {
            double s = 0.0;
            for (size_t i = 0; i < n; ++i) s += double(v[i]) * v[i];
            return std::sqrt(s / double(n));
        };

        auto dumpF32 = [&](const char *name, const float *v, size_t n) {
            if (qw4DumpDir == nullptr || qw4DumpDir[0] == '\0') return;
            const std::string path = std::string(qw4DumpDir) + "/" + name + ".bin";
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char *>(v),
                    static_cast<std::streamsize>(n * sizeof(float)));
        };

        auto hcMix = [&](const float *x, const tinycoder::Array<float> &normW,
                         const QuantizedMatrix &down, const QuantizedMatrix &up,
                         float *outMix, float *outInject) {
            // Per-stream RMSNorm with the [n_embd, hc] gamma.
            for (uint32_t s = 0; s < hc; ++s) {
                qw4StreamNorm(x + static_cast<size_t>(s) * H,
                              xn.data() + static_cast<size_t>(s) * H,
                              normW.data() + static_cast<size_t>(s) * H, H);
            }
            down.matMulVec(xn.data(), loInj.data());
            const float invHc = 1.0f / static_cast<float>(hc);
            for (uint32_t i = 0; i < down.rows; ++i) loInj[i] *= invHc;
            std::memcpy(lo.data(), loInj.data(), hcLR * sizeof(float));
            if (outInject != nullptr) {
                std::memcpy(outInject, loInj.data() + hcLR, hc * sizeof(float));
            }
            siluSIMD(lo.data(), hcLR);
            up.matMulVec(lo.data(), hcGate.data());

            for (uint32_t i = 0; i < H; ++i) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) {
                    const size_t idx = static_cast<size_t>(s) * H + i;
                    acc += xn[idx] * qw4Sigmoid(hcGate[idx]);
                }
                outMix[i] = acc * invHc;
            }
        };

        auto hcCombine = [&](const float *block, const float *inj) {
            for (uint32_t s = 0; s < hc; ++s) {
                const float w = 2.0f * qw4Sigmoid(inj[s]);
                float *dst = res.data() + static_cast<size_t>(s) * H;
                for (uint32_t i = 0; i < H; ++i) {
                    dst[i] += block[i] * w;
                }
            }
        };

        // ---- PLE n-gram gather -------------------------------------------
        auto pleEmbedding = [&](int64_t pos, int32_t tok) {
            const uint32_t nGram = c.pleNgramSize;
            const int32_t eos = static_cast<int32_t>(c.pleEosTokenId);
            int64_t ctx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            ctx[0] = tok;
            bool cut = false;
            for (uint32_t s = 1; s < nGram; ++s) {
                const int64_t prevIdx = pos - static_cast<int64_t>(s);
                int32_t prev = -1;
                if (prevIdx >= 0 &&
                    prevIdx < static_cast<int64_t>(qwen4Tokens_.size())) {
                    prev = qwen4Tokens_[static_cast<size_t>(prevIdx)];
                }
                cut = cut || prev < 0 || prev == eos;
                ctx[s] = cut ? eos : prev;
            }

            std::fill(pleEmb.begin(), pleEmb.end(), 0.0f);
            for (uint32_t n = 2; n <= nGram; ++n) {
                uint64_t mixed = static_cast<uint64_t>(ctx[0]) *
                                 c.pleLayerMultipliers[0];
                for (uint32_t j = 1; j < n; ++j) {
                    mixed ^= static_cast<uint64_t>(ctx[j]) *
                             c.pleLayerMultipliers[j];
                }
                const uint32_t base = (n - 2) * c.pleHeadsPerNgram;
                for (uint32_t g = 0; g < c.pleHeadsPerNgram; ++g) {
                    const uint32_t hIdx = base + g;
                    const uint64_t row =
                            mixed % c.pleHeadVocabSizes[hIdx] +
                            c.pleHeadOffsets[hIdx];
                    qw4DequantRow(qwen4PerLayerTokEmbd, static_cast<uint32_t>(row),
                                  pleEmb.data() + static_cast<size_t>(hIdx) * pleHeadDim);
                }
            }
        };

        tinycoder::Array<float> logits(tinycoder::Shape{
                computeAllLogits ? tokens.size() : size_t(1),
                static_cast<size_t>(vocab)});

        for (size_t ti = 0; ti < tokens.size(); ++ti) {
            const int32_t tok = tokens[ti];
            const size_t pos = kvCache_.pos + ti;

            // ---- token embedding, broadcast over the hc streams ----
            if (tok < 0 ||
                tok >= static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                std::cerr << "[TinyCoder] qwen4exp: token " << tok
                          << " outside the embedding table" << std::endl;
                return tinycoder::Array<float>{};
            }
            const auto embRow = quantizedEmbeddings_.getRow(tok);
            for (uint32_t s = 0; s < hc; ++s) {
                std::memcpy(res.data() + static_cast<size_t>(s) * H,
                            embRow.data(), H * sizeof(float));
            }
            if (!qw4Dump.empty()) {
                std::memcpy(qw4DumpInit.data() + ti * hcDim, res.data(),
                            hcDim * sizeof(float));
            }
            if (qw4Trace) std::fprintf(stderr, "[qw4] tok=%d pos=%zu emb ok\n", tok, pos);

            for (uint32_t layer = 0; layer + 1 < nLayer; ++layer) {
                const LayerWeights &w = layers_[layer];

                // ---- PLE block (before the attention mixer) ----
                if (layer == c.pleLayer) {
                    if (qw4Trace) {
                        std::fprintf(stderr, "[qw4] PLE begin: key %ux%u type=%u value %ux%u type=%u conv %ux%u type=%u hist=%zu\n",
                                     w.qwen4PleKey.rows, w.qwen4PleKey.cols, w.qwen4PleKey.type,
                                     w.qwen4PleValue.rows, w.qwen4PleValue.cols, w.qwen4PleValue.type,
                                     w.qwen4PleConv1d.rows, w.qwen4PleConv1d.cols, w.qwen4PleConv1d.type,
                                     qwen4PleConvHist_.size());
                    }
                    pleEmbedding(static_cast<int64_t>(pos), tok);
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE emb ok emb0=%f\n", pleEmb[0]);

                    w.qwen4PleKey.matMulVec(pleEmb.data(), pleKey.data());
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE key ok key0=%f\n", pleKey[0]);
                    w.qwen4PleValue.matMulVec(pleEmb.data(), pleValue.data());
                    for (uint32_t s = 0; s < hc; ++s) {
                        qw4StreamNorm(pleKey.data() + static_cast<size_t>(s) * H,
                                      pleKey.data() + static_cast<size_t>(s) * H,
                                      w.qwen4PleNormKey.data() +
                                              static_cast<size_t>(s) * H,
                                      H);
                        qw4StreamNorm(res.data() + static_cast<size_t>(s) * H,
                                      pleQuery.data() + static_cast<size_t>(s) * H,
                                      w.qwen4PleNormQuery.data() +
                                              static_cast<size_t>(s) * H,
                                      H);
                    }
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE value+norms ok\n");
                    const float invSqrt = 1.0f / std::sqrt(static_cast<float>(H));
                    for (uint32_t s = 0; s < hc; ++s) {
                        double dot = 0.0;
                        for (uint32_t i = 0; i < H; ++i) {
                            dot += static_cast<double>(pleKey[static_cast<size_t>(s) * H + i]) *
                                   pleQuery[static_cast<size_t>(s) * H + i];
                        }
                        const float sv = static_cast<float>(dot) * invSqrt;
                        const float mag =
                                std::sqrt(std::max(std::abs(sv), 1e-6f));
                        const float gate = qw4Sigmoid((sv < 0.0f ? -1.0f : 1.0f) * mag);
                        for (uint32_t i = 0; i < H; ++i) {
                            pleGated[static_cast<size_t>(s) * H + i] =
                                    pleValue[i] * gate;
                        }
                    }
                    // norm over the gated value, then the dilated depthwise conv
                    for (uint32_t s = 0; s < hc; ++s) {
                        qw4StreamNorm(
                                pleGated.data() + static_cast<size_t>(s) * H,
                                pleNorm.data() + static_cast<size_t>(s) * H,
                                w.qwen4PleNormConv.data() +
                                        static_cast<size_t>(s) * H,
                                H);
                    }
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE gate ok\n");
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE conv-norm ok n0=%f\n", pleNorm[0]);
                    // shift the window left and append this token at the end
                    std::memmove(qwen4PleConvHist_.data(),
                                 qwen4PleConvHist_.data() + hcDim,
                                 static_cast<size_t>(pleHist) * hcDim *
                                         sizeof(float));
                    std::memcpy(qwen4PleConvHist_.data() +
                                        static_cast<size_t>(pleHist) * hcDim,
                                pleNorm.data(), hcDim * sizeof(float));
                    // ple_conv1d is stored F16 (the converter squeezes the
                    // kernel); read it through halfToFloat rather than
                    // reinterpreting the bytes as float, which read 4x past
                    // the tensor.
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE history shifted ptr=%p bytes=%zu\n",
                                               (const void *) w.qwen4PleConv1d.data.data(),
                                               w.qwen4PleConv1d.data.size());
                    const bool convF16 = w.qwen4PleConv1d.type == GGML_TYPE_F16;
                    const float *convW = convF16
                                                 ? nullptr
                                                 : reinterpret_cast<const float *>(
                                                           w.qwen4PleConv1d.data.data());
                    const uint16_t *convW16 =
                            convF16 ? reinterpret_cast<const uint16_t *>(
                                              w.qwen4PleConv1d.data.data())
                                    : nullptr;
                    for (uint32_t ch = 0; ch < hcDim; ++ch) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < pleKernel; ++k) {
                            // tap k reads (pleKernel-1-k)*dilation positions back
                            const uint32_t back = (pleKernel - 1 - k) * pleDil;
                            const uint32_t row = pleHist - back;
                            const size_t wi = static_cast<size_t>(ch) * pleKernel + k;
                            const float wv = convF16
                                                     ? GGMLDequantize::halfToFloat(convW16[wi])
                                                     : convW[wi];
                            acc += wv *
                                   qwen4PleConvHist_[static_cast<size_t>(row) * hcDim + ch];
                        }
                        pleConv[ch] = acc;
                    }
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE conv loop ok c0=%f\n", pleConv[0]);
                    siluSIMD(pleConv.data(), hcDim);
                    for (size_t i = 0; i < static_cast<size_t>(hcDim); ++i) {
                        res[i] += pleGated[i] + pleConv[i];
                    }
                    if (qw4Trace) std::fprintf(stderr, "[qw4] PLE conv+add ok\n");
                }

                if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                    std::fprintf(stderr, "[qw4] L%u res rms=%.6f\n", layer, l2(res.data(), res.size()));
                }

                // ---- attention mixer + block ----
                hcMix(res.data(), w.qwen4HcAttnNorm, w.qwen4HcAttnDown,
                      w.qwen4HcAttnUp, mix.data(), inject.data());
                if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                    std::fprintf(stderr, "[qw4] L%u mix rms=%.6f inj0=%.4f\n", layer,
                                 l2(mix.data(), mix.size()), inject[0]);
                }

                std::fill(blockOut.begin(), blockOut.end(), 0.0f);
                if (c.qwen4Recurrent(layer)) {
                    // ---- gated delta net ----
                    auto &convState = kvCache_.q35ConvState[layer];
                    auto &gdnState = kvCache_.q35GdnState[layer];

                    w.qwen4AttnQKVGate.matMulVec(mix.data(), qkvz.data());
                    const float *z = qkvz.data() + qkvDim;
                    w.qwen4SsmBetaAlpha.matMulVec(mix.data(), betaAlpha.data());
                    for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                        beta[hv] = qw4Sigmoid(betaAlpha[hv]);
                        const float a = qw4Softplus(
                                betaAlpha[nVHeads + hv] + w.ssmDtBiasFull.data()[hv]);
                        gateV[hv] = a * w.ssmABroadcast.data()[hv];
                    }

                    // conv over [history | qkv], silu
                    std::memcpy(convInput.data(), convState.data(),
                                static_cast<size_t>(convKernel - 1) * convChannels *
                                        sizeof(float));
                    std::memcpy(convInput.data() +
                                        static_cast<size_t>(convKernel - 1) * convChannels,
                                qkvz.data(), qkvDim * sizeof(float));
                    const float *convW = reinterpret_cast<const float *>(
                            w.ssmConv1d.data.data());
                    for (uint32_t ch = 0; ch < convChannels; ++ch) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < convKernel; ++k) {
                            acc += convW[static_cast<size_t>(ch) * convKernel + k] *
                                   convInput[static_cast<size_t>(k) * convChannels + ch];
                        }
                        convOut[ch] = acc;
                    }
                    siluSIMD(convOut.data(), convChannels);
                    if (layer == 0 && ti == 0) {
                        dumpF32("conv_output_silu-0", convOut.data(), convChannels);
                        dumpF32("beta_sigmoid-0", beta.data(), nVHeads);
                    }
                    std::memmove(convState.data(),
                                 convState.data() + convChannels,
                                 static_cast<size_t>(convKernel - 2) * convChannels *
                                         sizeof(float));
                    std::memcpy(convState.data() +
                                        static_cast<size_t>(convKernel - 2) * convChannels,
                                qkvz.data(), qkvDim * sizeof(float));

                    const float *convQ = convOut.data();
                    const float *convK = convOut.data() + keyDim;
                    const float *convV = convOut.data() + 2 * keyDim;

                    // L2-norm per k-head, then pair value heads (grouped order:
                    // the qwen4exp converter does NOT reorder the V side).
                    for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                        // llama.cpp's gated-delta-net op pairs value head hv
                        // with q/k head hv % nKHeads (the kernel's iq1 =
                        // iv1 % neq1), while v/beta/alpha/A/dt/z/ssm_out stay in
                        // the file's (grouped) order: the qwen4exp converter
                        // does not permute the V side.  Using the grouped
                        // pairing here produced the right magnitudes but the
                        // wrong heads (final_output maxdiff 2.2 vs the
                        // reference).
                        const uint32_t hk = hv % nKHeads;
                        const float *qSrc = convQ + static_cast<size_t>(hk) * headK;
                        const float *kSrc = convK + static_cast<size_t>(hk) * headK;
                        double sq = 0.0, sk = 0.0;
                        for (uint32_t d = 0; d < headK; ++d) {
                            sq += static_cast<double>(qSrc[d]) * qSrc[d];
                            sk += static_cast<double>(kSrc[d]) * kSrc[d];
                        }
                        const float iq = static_cast<float>(
                                1.0 / std::sqrt(std::max(sq, static_cast<double>(eps))));
                        const float ik = static_cast<float>(
                                1.0 / std::sqrt(std::max(sk, static_cast<double>(eps))));
                        float *qDst = qN.data() + static_cast<size_t>(hv) * headK;
                        float *kDst = kN.data() + static_cast<size_t>(hv) * headK;
                        for (uint32_t d = 0; d < headK; ++d) {
                            qDst[d] = qSrc[d] * iq;
                            kDst[d] = kSrc[d] * ik;
                        }
                        std::memcpy(vN.data() + static_cast<size_t>(hv) * headV,
                                    convV + static_cast<size_t>(hv) * headV,
                                    headV * sizeof(float));
                    }

                    if (layer == 0 && ti == 0) {
                        dumpF32("q_conv_predelta-0", qN.data(), qN.size());
                        dumpF32("k_conv_predelta-0", kN.data(), kN.size());
                        dumpF32("v_conv_predelta-0", vN.data(), vN.size());
                    }
                    // gated delta net recurrence (state stored transposed:
                    // M[j*headV + i] = S[i][j])
                    const float scale = 1.0f / std::sqrt(static_cast<float>(headV));
                    for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                        float *state =
                                gdnState.data() + static_cast<size_t>(hv) * headV * headV;
                        const float *qHead = qN.data() + static_cast<size_t>(hv) * headK;
                        const float *kHead = kN.data() + static_cast<size_t>(hv) * headK;
                        const float *vHead = vN.data() + static_cast<size_t>(hv) * headV;
                        const float decay = std::exp(gateV[hv]);
                        for (uint32_t i = 0; i < headV * headV; ++i) {
                            state[i] *= decay;
                        }
                        for (uint32_t j = 0; j < headV; ++j) {
                            double sum = 0.0;
                            const float *rowJ = state + static_cast<size_t>(j) * headV;
                            for (uint32_t i = 0; i < headV; ++i) {
                                sum += static_cast<double>(rowJ[i]) * kHead[i];
                            }
                            gdnOut[j] = (vHead[j] - static_cast<float>(sum)) * beta[hv];
                        }
                        for (uint32_t j = 0; j < headV; ++j) {
                            float dj = gdnOut[j];
                            float *rowJ = state + static_cast<size_t>(j) * headV;
                            for (uint32_t i = 0; i < headV; ++i) {
                                rowJ[i] += dj * kHead[i];
                            }
                        }
                        float *outHead =
                                gdnNorm.data() + static_cast<size_t>(hv) * headV;
                        for (uint32_t j = 0; j < headV; ++j) {
                            double sum = 0.0;
                            const float *rowJ = state + static_cast<size_t>(j) * headV;
                            for (uint32_t i = 0; i < headV; ++i) {
                                sum += static_cast<double>(rowJ[i]) * qHead[i];
                            }
                            outHead[j] = static_cast<float>(sum) * scale;
                        }
                    }

                    // gated RMSNorm: rms(out, ssm_norm) * sigmoid(z)
                    for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                        rmsNormSIMD(gdnNorm.data() + static_cast<size_t>(hv) * headV,
                                    gdnOut.data() + static_cast<size_t>(hv) * headV,
                                    w.ssmNorm.data(), headV);
                    }
                    for (uint32_t i = 0; i < dInner; ++i) {
                        gdnGated[i] = gdnOut[i] * qw4Sigmoid(z[i]);
                    }
                    if (layer == 0 && ti == 0) {
                        dumpF32("final_output-0", gdnGated.data(), dInner);
                    }
                    w.ssmOut.matMulVec(gdnGated.data(), blockOut.data());
                    if (layer == 0 && ti == 0) {
                        dumpF32("linear_attn_out-0", blockOut.data(), H);
                    }
                } else {
                    // ---- full attention with the Q+gated projection ----
                    w.attnQ.matMulVec(mix.data(), qg.data());
                    w.attnK.matMulVec(mix.data(), k.data());
                    w.attnV.matMulVec(mix.data(), v.data());

                    for (uint32_t h = 0; h < nHeads; ++h) {
                        const float *qSrc = qg.data() + static_cast<size_t>(h) * 2 * headDim;
                        float *qDst = q.data() + static_cast<size_t>(h) * headDim;
                        rmsNormSIMD(qSrc, qDst, w.attnQNorm.data(), headDim);
                    }
                    for (uint32_t h = 0; h < nKVHeads; ++h) {
                        float *kDst = k.data() + static_cast<size_t>(h) * headDim;
                        rmsNormSIMD(kDst, kDst, w.attnKNorm.data(), headDim);
                    }

                    applyMRoPE(q.data(), k.data(), 1, 1, nHeads, nKVHeads,
                               static_cast<uint32_t>(pos));

                    const uint32_t maxSeq = c.maxSeqLen;
                    float *kCache = kvCache_.k.data() +
                                    static_cast<size_t>(hostKvSlot(layer)) *
                                            maxSeq * nKVHeads * headDim;
                    float *vCache = kvCache_.v.data() +
                                    static_cast<size_t>(hostKvSlot(layer)) *
                                            maxSeq * nKVHeads * headDim;
                    std::memcpy(kCache + pos * nKVHeads * headDim, k.data(),
                                static_cast<size_t>(nKVHeads) * headDim * sizeof(float));
                    std::memcpy(vCache + pos * nKVHeads * headDim, v.data(),
                                static_cast<size_t>(nKVHeads) * headDim * sizeof(float));

                    constexpr float LOG2E = 1.4426950408889634f;
                    const uint32_t cacheLen = static_cast<uint32_t>(pos) + 1;
                    for (uint32_t g = 0; g < nKVHeads; ++g) {
                        for (uint32_t h = 0; h < nGroups; ++h) {
                            const uint32_t qHead = g * nGroups + h;
                            const float *qPtr =
                                    q.data() + static_cast<size_t>(qHead) * headDim;
                            std::fill(attnAcc.begin(), attnAcc.end(), 0.0f);
                            float m = -std::numeric_limits<float>::infinity();
                            float l = 0.0f;
                            for (uint32_t cs = 0; cs < cacheLen; ++cs) {
                                const float *kPtr = kCache +
                                                    (static_cast<size_t>(cs) * nKVHeads + g) * headDim;
                                float score =
                                        dotProductFMA(qPtr, kPtr, headDim) * kqScale;
                                if (score > m) {
                                    const float mNew = score;
                                    const float a = std::exp2f((m - mNew) * LOG2E);
                                    for (uint32_t d = 0; d < headDim; ++d) {
                                        attnAcc[d] *= a;
                                    }
                                    l *= a;
                                    m = mNew;
                                }
                                const float p = std::exp2f((score - m) * LOG2E);
                                l += p;
                                const float *vPtr = vCache +
                                                    (static_cast<size_t>(cs) * nKVHeads + g) * headDim;
                                for (uint32_t d = 0; d < headDim; ++d) {
                                    attnAcc[d] += p * vPtr[d];
                                }
                            }
                            const float inv = 1.0f / l;
                            float *oPtr = attnOut.data() +
                                          static_cast<size_t>(qHead) * headDim;
                            for (uint32_t d = 0; d < headDim; ++d) {
                                oPtr[d] = attnAcc[d] * inv;
                            }
                        }
                    }

                    // sigmoid output gate, per (head, dim)
                    for (uint32_t h = 0; h < nHeads; ++h) {
                        const float *gateSrc =
                                qg.data() + static_cast<size_t>(h) * 2 * headDim +
                                headDim;
                        float *oPtr = attnOut.data() + static_cast<size_t>(h) * headDim;
                        for (uint32_t d = 0; d < headDim; ++d) {
                            oPtr[d] *= qw4Sigmoid(gateSrc[d]);
                        }
                    }

                    w.attnO.matMulVec(attnOut.data(), blockOut.data());
                }

                if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                    std::fprintf(stderr, "[qw4] L%u block rms=%.6f\n", layer, l2(blockOut.data(), blockOut.size()));
                }
                hcCombine(blockOut.data(), inject.data());

                // ---- FFN mixer + MoE ----
                hcMix(res.data(), w.qwen4HcFfnNorm, w.qwen4HcFfnDown,
                      w.qwen4HcFfnUp, mix.data(), inject.data());
                if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                    std::fprintf(stderr, "[qw4] L%u ffnmix rms=%.6f\n", layer, l2(mix.data(), mix.size()));
                }
                computeQwen35MoE(mix.data(), ffnOut.data(), 1, H,
                                 c.intermediateSize, w, layer);
                if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                    std::fprintf(stderr, "[qw4] L%u moe rms=%.6f\n", layer, l2(ffnOut.data(), ffnOut.size()));
                }
                hcCombine(ffnOut.data(), inject.data());
                if (layer == 0 && ti == 0) {
                    dumpF32("ffn_out-0", ffnOut.data(), H);
                    dumpF32("hc_combine-0", res.data(), hcDim);
                }
                if (!qw4Dump.empty()) {
                    std::memcpy(qw4Dump[layer].data() + ti * hcDim, res.data(),
                                hcDim * sizeof(float));
                }
            }

            // ---- head mixer (its own norm; there is no output_norm) ----
            std::vector<float> headMix(H, 0.0f);
            hcMix(res.data(), qwen4OutputHcNorm, qwen4OutputHcDown,
                  qwen4OutputHcUp, headMix.data(), nullptr);

            if (!qw4Dump.empty()) {
                std::memcpy(qw4DumpHead.data() + ti * H, headMix.data(),
                            H * sizeof(float));
            }
            const bool wantRow = computeAllLogits || ti + 1 == tokens.size();
            if (wantRow) {
                float *row = logits.data() +
                             (computeAllLogits ? ti * vocab : size_t(0));
                if (!lmHead_.empty()) {
                    lmHead_.matMulVec(headMix.data(), row);
                } else {
                    for (uint32_t id = 0; id < vocab; ++id) {
                        row[id] = quantizedEmbeddings_.dotRow(headMix.data(), id);
                    }
                }
            }

            // The PLE hash reads the predecessors from this history; appending
            // per token keeps it aligned with kvCache_.pos + ti inside a
            // multi-token prefill as well as across decode steps.
            qwen4Tokens_.push_back(tok);
        }

        if (qw4DumpDir != nullptr && qw4DumpDir[0] != '\0') {
            auto writeFile = [&](const std::string &name, const std::vector<float> &v) {
                const std::string path = std::string(qw4DumpDir) + "/" + name + ".bin";
                std::ofstream f(path, std::ios::binary);
                f.write(reinterpret_cast<const char *>(v.data()),
                        static_cast<std::streamsize>(v.size() * sizeof(float)));
            };
            writeFile("hc_init", qw4DumpInit);
            for (uint32_t l = 0; l + 1 < nLayer; ++l) {
                writeFile("l_last-" + std::to_string(l), qw4Dump[l]);
            }
            writeFile("result_norm", qw4DumpHead);
        }

        kvCache_.pos += tokens.size();
        return logits;
    }

}// namespace tinycoder
