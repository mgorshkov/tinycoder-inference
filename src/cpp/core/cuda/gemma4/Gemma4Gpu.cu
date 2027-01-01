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

#include "gpu/Gemma4Gpu.hpp"
#include "gpu/Gemma4Kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "GGMLDequantize.hpp"
#include "GGMLQuantize.hpp"
#include "Int8Gemm.hpp"
#include "Model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// Resident weights for the gemma4 forward: uploaded once, read from the device
// for every token.
//
// Two facts about this checkpoint drive the layout.  First, its blocks come in
// two shapes: the sliding-window blocks have a 2048-row attn_q with 256-wide
// heads, the full-attention blocks 4096 rows with 512-wide heads, so the shape is
// recorded per block.  Second, 18 of the 42 blocks share another block's K/V
// cache, so the cache has one slot per KV-owning block (24), not 42.
namespace tinycoder::gemma4gpu {

    namespace {

        constexpr float kRmsEps = 1e-6f;

        // Q4_K rows are 256 values (144 B) and int8Gemm needs 512 columns, so the
        // per-layer projection back to hidden (2560 x 256) is uploaded as
        // 2560 x 512 with a zero block appended to every row.  A zero block
        // dequantises to 0, so the extra half contributes nothing; it exists only
        // to satisfy the column contract, which turns 512 per-row GEMVs per layer
        // into one GEMM.
        const void *uploadPleProjPad(struct Uploader &U, const QuantizedMatrix &q,
                                     uint32_t layer);

        // Q8_0: 32 values per block, fp16 scale, 32 int8.  Used only for the
        // per-layer model projection, which the checkpoint stores as BF16->f32 and
        // which therefore cannot go through int8Gemm as it arrives.
        void quantizeQ8_0(const float *x, uint8_t *out, size_t n) {
            constexpr uint32_t kBlock = 32;
            const size_t blocks = n / kBlock;
            for (size_t b = 0; b < blocks; ++b) {
                const float *src = x + b * kBlock;
                float amax = 0.0f;
                for (uint32_t i = 0; i < kBlock; ++i) amax = std::max(amax, std::fabs(src[i]));
                const float d = amax / 127.0f;
                uint8_t *dst = out + b * 34;
                const __half hd = __float2half(d);
                std::memcpy(dst, &hd, 2);
                int8_t *qs = reinterpret_cast<int8_t *>(dst + 2);
                for (uint32_t i = 0; i < kBlock; ++i)
                    qs[i] = (amax == 0.0f)
                                    ? static_cast<int8_t>(0)
                                    : static_cast<int8_t>(roundf(src[i] / d));
            }
        }

        bool envDisabled() {
            const char *e = std::getenv("TINYCODER_GEMMA4_GPU");
            return e != nullptr && (e[0] == '0' || e[0] == '\0');
        }

        struct Uploader {
            Resident *R = nullptr;
            bool failed = false;
            std::string why;

            void *up(const void *src, size_t bytes, const char *what) {
                if (failed) return nullptr;
                void *d = nullptr;
                if (cudaMalloc(&d, bytes) != cudaSuccess) {
                    cudaGetLastError();
                    failed = true;
                    why = std::string("upload of ") + what + " (" +
                          std::to_string(bytes >> 20) + " MiB) failed: device out of memory";
                    return nullptr;
                }
                if (cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(d);
                    failed = true;
                    why = std::string("copy of ") + what + " failed";
                    return nullptr;
                }
                R->bytes += bytes;
                return d;
            }

            // Quantised matrices upload as their raw GGUF blocks: the GEMV and
            // GEMM kernels read that layout directly.
            const void *qm(const QuantizedMatrix &q, const char *what) {
                if (q.empty()) {
                    failed = true;
                    why = std::string("missing tensor: ") + what;
                    return nullptr;
                }
                return up(q.data.data(), q.data.size(), what);
            }

            float *f32(const tinycoder::Array<float> &a, const char *what) {
                if (a.empty()) {
                    failed = true;
                    why = std::string("missing tensor: ") + what;
                    return nullptr;
                }
                return static_cast<float *>(up(a.data(), a.size() * sizeof(float), what));
            }
        };

        void releaseAll(Resident &R) {
            if (R.decodeGraphExec != nullptr) {
                cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(R.decodeGraphExec));
                R.decodeGraphExec = nullptr;
            }
            if (R.decodeGraph != nullptr) {
                cudaGraphDestroy(static_cast<cudaGraph_t>(R.decodeGraph));
                R.decodeGraph = nullptr;
            }
            if (R.stream != nullptr) {
                cudaStreamDestroy(static_cast<cudaStream_t>(R.stream));
                R.stream = nullptr;
            }
            for (auto &b: R.blocks) {
                void *ptrs[] = {const_cast<void *>(b.attnQ), const_cast<void *>(b.attnK),
                                const_cast<void *>(b.attnV), const_cast<void *>(b.attnO),
                                const_cast<void *>(b.ffnGate), const_cast<void *>(b.ffnUp),
                                const_cast<void *>(b.ffnDown), const_cast<void *>(b.pleGate),
                                const_cast<void *>(b.pleProj), b.normAttn,
                                b.normPostAttn, b.normFfn,
                                b.normPostFfn, b.normPlePost,
                                b.qNorm, b.kNorm};
                for (void *p: ptrs)
                    if (p != nullptr) cudaFree(p);
            }
            auto freeOne = [](void *p) {
                if (p != nullptr) cudaFree(p);
            };
            freeOne(const_cast<void *>(R.pleModelProj));
            freeOne(const_cast<void *>(R.pleModelProjBf16));
            freeOne(const_cast<void *>(R.pleModelProjQ8));
            freeOne(R.pleProjNorm);
            freeOne(const_cast<void *>(R.lmHead));
            freeOne(R.finalNorm);
            freeOne(R.kvK);
            freeOne(R.kvV);
            freeOne(R.cosFull);
            if (R.cosSwa != R.cosFull) freeOne(R.cosSwa);
            if (R.sinFull != nullptr) freeOne(R.sinFull);
            if (R.sinSwa != R.sinFull) freeOne(R.sinSwa);
            freeOne(R.dHidden);
            freeOne(R.dNorm);
            freeOne(R.dQ);
            freeOne(R.dK);
            freeOne(R.dV);
            freeOne(R.dBranch);
            freeOne(R.dGate);
            freeOne(R.dUp);
            freeOne(R.dPlePe);
            freeOne(R.dPleModel);
            freeOne(R.dPleTok);
            freeOne(R.dLogits);
            freeOne(R.dPleGate);
            freeOne(R.dAttnOut);
            freeOne(R.dAttnPart);
            freeOne(R.bHidden);
            freeOne(R.bNorm);
            freeOne(R.bBranch);
            freeOne(R.bAttnOut);
            freeOne(R.bQ);
            freeOne(R.bK);
            freeOne(R.bV);
            freeOne(R.bGate);
            freeOne(R.bUp);
            freeOne(R.bPlePe);
            freeOne(R.bPleModel);
            freeOne(R.bPleTok);
            freeOne(R.bPleGate);
            freeOne(R.bPleProjIn);
            freeOne(R.dQ81);
            freeOne(R.dPos);

            R = Resident{};
        }

        const void *uploadPleProjPad(Uploader &U, const QuantizedMatrix &q, uint32_t layer) {
            if (q.empty() || q.type != 12 || q.cols % 256u != 0) {
                U.failed = true;
                U.why = "per-layer projection is not Q4_K with 256-aligned columns";
                return nullptr;
            }
            const uint32_t srcBlocks = q.cols / 256u;// 1
            const uint32_t dstBlocks = srcBlocks * 2u;
            const size_t srcRow = static_cast<size_t>(srcBlocks) * 144u;
            const size_t dstRow = static_cast<size_t>(dstBlocks) * 144u;
            std::vector<uint8_t> buf(static_cast<size_t>(q.rows) * dstRow, 0);
            for (uint32_t r = 0; r < q.rows; ++r)
                std::memcpy(buf.data() + static_cast<size_t>(r) * dstRow,
                            q.data.data() + static_cast<size_t>(r) * srcRow, srcRow);
            const std::string what = "blk." + std::to_string(layer) + ".proj(padded)";
            return U.up(buf.data(), buf.size(), what.c_str());
        }

    }// namespace

    bool available() {
        static const bool ok = [] {
            if (envDisabled()) return false;
            int n = 0;
            return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
        }();
        return ok;
    }

    bool build(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen) {
        if (R.built) return true;
        if (!available()) {
            err = "no CUDA device";
            return false;
        }
        const ModelConfig &cfg = m.config();
        const auto &layers = m.debugGetLayers();
        if (layers.empty()) {
            err = "no layers";
            return false;
        }
        if (layers[0].perLayerInpGate.empty()) {
            err = "checkpoint carries no per-layer input block";
            return false;
        }

        releaseAll(R);
        R.nLayers = static_cast<uint32_t>(layers.size());
        R.hidden = cfg.hiddenSize;
        R.nHeads = cfg.numAttentionHeads;
        R.nKVHeads = cfg.numKVHeads;
        R.vocab = cfg.vocabSize;
        R.nEmbdPerLayer = layers[0].perLayerInpGate.rows;
        R.rmsEps = kRmsEps;
        R.softcap = cfg.finalLogitSoftcapping;
        R.attnScale = 1.0f;
        R.ropeThetaFull = cfg.ropeTheta;
        R.ropeThetaSwa = cfg.ropeThetaSwa;
        R.ropeDim = cfg.attentionKeyLength != 0 ? cfg.attentionKeyLength : cfg.headDim;
        R.ropeDimSwa =
                cfg.attentionKeyLengthSwa != 0 ? cfg.attentionKeyLengthSwa : R.ropeDim;
        R.maxSeqLen = maxSeqLen != 0 ? maxSeqLen : cfg.maxSeqLen;
        if (R.maxSeqLen == 0) {
            err = "no context window";
            return false;
        }
        R.nKvSlots = cfg.nLayerKvFromStart > 0 ? cfg.nLayerKvFromStart : R.nLayers;
        R.headDimMax = 0;
        for (uint32_t l = 0; l < R.nLayers; ++l)
            R.headDimMax = std::max(R.headDimMax, cfg.headDimForLayer(l));

        // A private non-blocking stream: everything this resident enqueues runs
        // on it and every public entry point synchronises before returning, so
        // it is ordered with the host's default-stream work.  It is also what
        // makes the decode-step CUDA graph capturable (the legacy stream is not
        // a legal capture target).
        cudaStream_t st = nullptr;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess) {
            R.stream = static_cast<void *>(st);
        } else {
            cudaGetLastError();
            st = nullptr;
            R.stream = nullptr;
        }

        R.blocks.resize(R.nLayers);

        // ---- K/V cache, f16, one slot per KV-owning block ----
        const size_t slotBytes =
                static_cast<size_t>(R.maxSeqLen) * R.nKVHeads * R.headDimMax * sizeof(__half);
        void *kvK = nullptr;
        void *kvV = nullptr;
        if (cudaMalloc(&kvK, slotBytes * R.nKvSlots) != cudaSuccess ||
            cudaMalloc(&kvV, slotBytes * R.nKvSlots) != cudaSuccess) {
            cudaGetLastError();
            if (kvK != nullptr) cudaFree(kvK);
            if (kvV != nullptr) cudaFree(kvV);
            releaseAll(R);
            err = "K/V cache of " + std::to_string((slotBytes * R.nKvSlots) >> 20) +
                  " MiB per tensor does not fit in device memory";
            return false;
        }
        cudaMemsetAsync(kvK, 0, slotBytes * R.nKvSlots, st);
        cudaMemsetAsync(kvV, 0, slotBytes * R.nKvSlots, st);
        R.kvK = kvK;
        R.kvV = kvV;
        R.bytes += slotBytes * R.nKvSlots * 2;

        Uploader U;
        U.R = &R;
        R.ffn = layers[0].ffnGate.rows;

        // ---- RoPE tables, one pair per head width ----
        {
            auto buildTable = [&](uint32_t headDim, float theta, float *&cosT,
                                  float *&sinT) {
                const uint32_t pairs = headDim / 2u;
                std::vector<float> c(static_cast<size_t>(pairs) * R.maxSeqLen);
                std::vector<float> s(static_cast<size_t>(pairs) * R.maxSeqLen);
                for (uint32_t j = 0; j < pairs; ++j) {
                    // NEOX pairing: dim j rotates against dim j + pairs, and the
                    // frequency follows theta^(-2j/headDim).
                    const double freq =
                            std::pow(static_cast<double>(theta),
                                     -2.0 * static_cast<double>(j) /
                                             static_cast<double>(headDim));
                    for (uint32_t p = 0; p < R.maxSeqLen; ++p) {
                        const double a = static_cast<double>(p) * freq;
                        c[static_cast<size_t>(p) * pairs + j] =
                                static_cast<float>(std::cos(a));
                        s[static_cast<size_t>(p) * pairs + j] =
                                static_cast<float>(std::sin(a));
                    }
                }
                cosT = static_cast<float *>(U.up(c.data(), c.size() * sizeof(float), "rope cos"));
                sinT = static_cast<float *>(U.up(s.data(), s.size() * sizeof(float), "rope sin"));
            };
            buildTable(R.ropeDim, R.ropeThetaFull, R.cosFull, R.sinFull);
            if (R.ropeDimSwa != 0 && R.ropeDimSwa != R.ropeDim)
                buildTable(R.ropeDimSwa, R.ropeThetaSwa > 0.0f ? R.ropeThetaSwa : R.ropeThetaFull,
                           R.cosSwa, R.sinSwa);
            else {
                R.cosSwa = R.cosFull;
                R.sinSwa = R.sinFull;
            }
        }

        // ---- per-token scratch ----
        {
            auto allocF = [&](float *&p, size_t n, const char *what) {
                p = static_cast<float *>(U.up(nullptr, 0, what));// placeholder, replaced below
                p = nullptr;
                if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
                    cudaGetLastError();
                    U.failed = true;
                    U.why = std::string("scratch allocation failed: ") + what;
                    return;
                }
                R.bytes += n * sizeof(float);
            };
            const size_t ple = static_cast<size_t>(R.nLayers) * R.nEmbdPerLayer;
            allocF(R.dHidden, R.hidden, "hidden");
            allocF(R.dNorm, R.hidden, "norm");
            allocF(R.dQ, static_cast<size_t>(R.nHeads) * R.headDimMax, "q");
            allocF(R.dK, static_cast<size_t>(R.nKVHeads) * R.headDimMax, "k");
            allocF(R.dV, static_cast<size_t>(R.nKVHeads) * R.headDimMax, "v");
            allocF(R.dBranch, R.hidden, "branch");
            allocF(R.dGate, R.ffn, "gate");
            allocF(R.dUp, R.ffn, "up");
            allocF(R.dPlePe, ple, "ple pe");
            allocF(R.dPleModel, ple, "ple model");
            allocF(R.dPleTok, ple, "ple tok");
            allocF(R.dLogits, R.vocab, "logits");
            allocF(R.dPleGate, R.nEmbdPerLayer, "ple gate");
            // The attention output is nHeads*headDimMax wide, which is WIDER than
            // hidden for the 512-wide blocks (8*512 = 4096 > 2560): sizing it by
            // hidden wrote 1.5 KB past the buffer per row.
            const size_t attnRow = std::max<size_t>(R.hidden,
                                                    static_cast<size_t>(R.nHeads) * R.headDimMax);
            allocF(R.dAttnOut, attnRow, "attn out");
            // Split-KV partials: [rows][heads][chunks][headDimMax + 2].  Only a
            // decode step (one row) uses them.
            allocF(R.dAttnPart,
                   static_cast<size_t>(R.nHeads) * kG4SplitChunks * (R.headDimMax + 2u),
                   "attn partials");
            const size_t M = Resident::mMax;
            allocF(R.bHidden, M * R.hidden, "chunk hidden");
            allocF(R.bNorm, M * R.hidden, "chunk norm");
            allocF(R.bBranch, M * R.hidden, "chunk branch");
            allocF(R.bAttnOut, M * attnRow, "chunk attn out");
            allocF(R.bQ, M * R.nHeads * R.headDimMax, "chunk q");
            allocF(R.bK, M * R.nKVHeads * R.headDimMax, "chunk k");
            allocF(R.bV, M * R.nKVHeads * R.headDimMax, "chunk v");
            allocF(R.bGate, M * R.ffn, "chunk gate");
            allocF(R.bUp, M * R.ffn, "chunk up");
            allocF(R.bPlePe, M * ple, "chunk ple pe");
            allocF(R.bPleModel, M * ple, "chunk ple model");
            allocF(R.bPleTok, M * ple, "chunk ple tok");
            allocF(R.bPleGate, M * R.nEmbdPerLayer, "chunk ple gate");
            allocF(R.bPleProjIn, M * 512u, "chunk ple proj in");
            // One Q8_1 row must fit the WIDEST activation this path quantises:
            // the ffn-down input is `ffn` wide (10240 here), not `hidden`.
            const size_t q81Bytes = std::max(
                    {static_cast<size_t>(::tinycoder::gpu::int8GemvQuantRowBytes(R.hidden)),
                     static_cast<size_t>(::tinycoder::gpu::int8GemvQuantRowBytes(R.ffn)),
                     static_cast<size_t>(
                             ::tinycoder::gpu::int8GemvQuantRowBytes(R.nEmbdPerLayer))});
            if (cudaMalloc(&R.dQ81, q81Bytes) != cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: q8_1";
            }
            R.bytes += q81Bytes;
            if (cudaMalloc(&R.dPos, sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: pos";
            }
            R.bytes += sizeof(uint32_t);
        }
        if (U.failed) {
            err = U.why;
            releaseAll(R);
            return false;
        }

        // ---- per-block weights ----
        for (uint32_t l = 0; l < R.nLayers && !U.failed; ++l) {
            const auto &w = layers[l];
            auto &b = R.blocks[l];
            b.headDim = cfg.headDimForLayer(l);
            b.swa = l < cfg.swaPattern.size() && cfg.swaPattern[l];
            b.kvSlot = (cfg.nLayerKvFromStart == 0 || l < cfg.nLayerKvFromStart)
                               ? l
                               : cfg.nLayerKvFromStart - (b.swa ? 2u : 1u);
            b.attnRows = w.attnQ.rows;
            b.kvRows = w.attnK.rows;
            const std::string p = "blk." + std::to_string(l) + ".";
            b.attnQ = U.qm(w.attnQ, (p + "attn_q").c_str());
            b.attnK = U.qm(w.attnK, (p + "attn_k").c_str());
            b.attnV = U.qm(w.attnV, (p + "attn_v").c_str());
            b.attnO = U.qm(w.attnO, (p + "attn_output").c_str());
            b.ffnGate = U.qm(w.ffnGate, (p + "ffn_gate").c_str());
            b.ffnUp = U.qm(w.ffnUp, (p + "ffn_up").c_str());
            b.ffnDown = U.qm(w.ffnDown, (p + "ffn_down").c_str());
            b.pleGate = U.qm(w.perLayerInpGate, (p + "inp_gate").c_str());
            b.pleProj = U.qm(w.perLayerProj, (p + "proj").c_str());
            b.pleProjPad = uploadPleProjPad(U, w.perLayerProj, l);
            b.normAttn = U.f32(w.rmsNormAttn, (p + "attn_norm").c_str());
            b.normPostAttn = U.f32(w.postAttnNorm, (p + "post_attention_norm").c_str());
            b.normFfn = U.f32(w.rmsNormFFN, (p + "ffn_norm").c_str());
            b.normPostFfn = U.f32(w.postFFWNorm, (p + "post_ffw_norm").c_str());
            b.normPlePost = U.f32(w.perLayerPostNorm, (p + "post_norm").c_str());
            b.qNorm = U.f32(w.attnQNorm, (p + "attn_q_norm").c_str());
            b.kNorm = U.f32(w.attnKNorm, (p + "attn_k_norm").c_str());
            b.outScale = w.layerOutputScale.empty() ? 1.0f : w.layerOutputScale.data()[0];
        }

        // ---- shared weights ----
        if (!U.failed) R.pleModelProj = U.qm(m.debugPerLayerModelProj(), "per_layer_model_proj");
        if (!U.failed) {
            // Quantised twin of the per-layer model projection: the batched prefill
            // runs it through int8Gemm like every other wide projection.
            const auto &q = m.debugPerLayerModelProj();
            const size_t n = static_cast<size_t>(q.rows) * q.cols;
            if (q.type != 0 || q.data.empty()) {
                U.failed = true;
                U.why = "per_layer_model_proj is not f32";
            } else {
                std::vector<uint8_t> q80(n / 32 * 34);
                quantizeQ8_0(reinterpret_cast<const float *>(q.data.data()), q80.data(), n);
                R.pleModelProjQ8 = U.up(q80.data(), q80.size(), "per_layer_model_proj(q8_0)");
                R.pleModelProjRows = q.rows;
                R.pleModelProjCols = q.cols;
                // Raw BF16 twin for the decode mat-vec: the loader widened this
                // tensor from BF16, so the top 16 bits of every f32 value are the
                // original exact weight.  Reading 2 B instead of 4 B halves the
                // per-token traffic of this projection while keeping the math
                // bit-identical.
                std::vector<uint16_t> bf16(n);
                const uint32_t *f32 = reinterpret_cast<const uint32_t *>(q.data.data());
                for (size_t i = 0; i < n; ++i) bf16[i] = static_cast<uint16_t>(f32[i] >> 16);
                R.pleModelProjBf16 = U.up(bf16.data(), bf16.size() * sizeof(uint16_t),
                                          "per_layer_model_proj(bf16)");
            }
        }
        if (!U.failed) {
            uint32_t n = 0;
            const float *pn = m.debugPerLayerProjNorm(&n);
            if (pn == nullptr || n == 0) {
                U.failed = true;
                U.why = "missing tensor: per_layer_proj_norm";
            } else {
                R.pleProjNorm = static_cast<float *>(
                        U.up(pn, static_cast<size_t>(n) * sizeof(float),
                             "per_layer_proj_norm"));
            }
        }
        if (!U.failed) {
            const float *fn = m.debugFinalNorm();
            if (fn == nullptr) {
                U.failed = true;
                U.why = "missing tensor: output_norm";
            } else {
                R.finalNorm = static_cast<float *>(
                        U.up(fn, static_cast<size_t>(R.hidden) * sizeof(float),
                             "output_norm"));
            }
        }
        if (!U.failed) {
            const QuantizedMatrix &lm = m.debugGetLMHead();
            if (!lm.empty()) {
                R.lmHead = U.qm(lm, "output.weight");
                R.lmHeadType = lm.type;
                R.lmHeadRows = lm.rows;
            } else {
                // Tied head: the token embedding table IS the LM head, exactly as
                // the CPU path uses it.
                const auto &emb = m.debugGetEmbeddings();
                if (emb.empty()) {
                    U.failed = true;
                    U.why = "no LM head and no embedding table";
                } else {
                    R.lmHead = U.up(emb.data.data(), emb.data.size(), "token_embd (LM head)");
                    R.lmHeadType = emb.type;
                    R.lmHeadRows = emb.vocabSize;
                }
            }
        }
        if (U.failed) {
            err = U.why;
            releaseAll(R);
            return false;
        }

        if (cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            releaseAll(R);
            err = "upload did not complete";
            return false;
        }
        if (std::getenv("TINYCODER_GEMMA4_DEBUG") != nullptr) {
            // One-off: prove the weight uploads are byte-identical for the
            // matrices the token path reads.
            for (uint32_t l: {0u, 5u}) {
                const auto &w = layers[l];
                auto cmp = [&](const void *dev, const QuantizedMatrix &q, const char *what) {
                    const size_t n = std::min<size_t>(q.data.size(), 4096);
                    std::vector<uint8_t> h(n), d(n);
                    std::memcpy(h.data(), q.data.data(), n);
                    cudaMemcpy(d.data(), dev, n, cudaMemcpyDeviceToHost);
                    std::fprintf(stderr, "[g4u] L%u %s bytes=%zu %s\n", l, what, q.data.size(),
                                 std::memcmp(h.data(), d.data(), n) == 0 ? "MATCH" : "MISMATCH");
                };
                cmp(R.blocks[l].attnQ, w.attnQ, "attn_q");
                cmp(R.blocks[l].attnK, w.attnK, "attn_k");
                cmp(R.blocks[l].attnV, w.attnV, "attn_v");
            }
        }
        R.built = true;
        return true;
    }

    void reset(Resident &R) {
        if (!R.built || R.kvK == nullptr) return;
        const size_t slotBytes =
                static_cast<size_t>(R.maxSeqLen) * R.nKVHeads * R.headDimMax * sizeof(__half);
        cudaStream_t st = static_cast<cudaStream_t>(R.stream);
        cudaMemsetAsync(R.kvK, 0, slotBytes * R.nKvSlots, st);
        cudaMemsetAsync(R.kvV, 0, slotBytes * R.nKvSlots, st);
        cudaStreamSynchronize(st);
    }

    size_t deviceBytes(const Resident &R) {
        return R.bytes;
    }

    bool hasBlockWeights(const Resident &R, uint32_t layer) {
        if (layer >= R.blocks.size()) return false;
        const auto &b = R.blocks[layer];
        return b.attnQ != nullptr && b.attnK != nullptr && b.attnV != nullptr &&
               b.attnO != nullptr && b.ffnGate != nullptr && b.ffnUp != nullptr &&
               b.ffnDown != nullptr && b.normAttn != nullptr && b.normFfn != nullptr;
    }

    uint32_t blockAttnRows(const Resident &R, uint32_t layer) {
        return layer < R.blocks.size() ? R.blocks[layer].attnRows : 0u;
    }

    void clear(Resident &R) {
        releaseAll(R);
    }

    namespace {

        // gemma4 scales the token embedding by sqrt(hidden) before the residual
        // stream starts, and its per-layer input row is scaled by
        // sqrt(nEmbdPerLayer)/sqrt(2) (folded into the combine kernel).
        void scaleEmbedding(std::vector<float> &row) {
            const float s = std::sqrt(static_cast<float>(row.size()));
            for (auto &v: row) v *= s;
        }

        // Dequantise one row of a quantised matrix on the host (the per-layer
        // token table is 3 GB on the device's worth of weights for a 43 KB row).
        bool gatherRow(const QuantizedMatrix &q, uint32_t row, std::vector<float> &out) {
            if (q.empty() || row >= q.rows) return false;
            const uint32_t bs = ggmlBlockSize(q.type);
            const uint32_t ts = ggmlTypeSize(q.type);
            const uint32_t blocks = (q.cols + bs - 1) / bs;
            out.resize(static_cast<size_t>(blocks) * bs);
            const uint8_t *rowPtr = q.data.data() +
                                    static_cast<size_t>(row) *
                                            static_cast<size_t>(blocks) * ts;
            for (uint32_t b = 0; b < blocks; ++b)
                GGMLDequantize::dequantizeBlock(q.type, rowPtr + static_cast<size_t>(b) * ts,
                                                out.data() + static_cast<size_t>(b) * bs, bs);
            return true;
        }

        // int8Gemm needs the block count per row for its quantisation layout:
        // cols/256 for the K-quants, cols/32 for Q8_0.
        bool gemm(const QuantizedMatrix &w, const void *devW, const float *x, float *out,
                  uint32_t m, uint32_t rows, uint32_t cols, cudaStream_t st) {
            if (w.empty()) return false;
            uint32_t blocksPerRow = 0;
            switch (w.type) {
                case 12:// Q4_K
                case 13:// Q5_K
                case 14:// Q6_K
                case 10:// Q2_K
                case 11:// Q3_K
                    blocksPerRow = cols / 256u;
                    break;
                case 8:// Q8_0
                    blocksPerRow = cols / 32u;
                    break;
                default:
                    return false;
            }
            // Speculative verification batches are small (2..8 rows): int8Gemm
            // requires at least 8 rows and a 128-row tile, so 2..7 rows use the
            // batched DP4A GEMV instead (the weight rows are still read once for
            // the whole batch).
            if (m < 8u) {
                return ::tinycoder::gpu::int8Gemv(static_cast<int>(w.type), devW, x, out,
                                                  m, rows, cols, static_cast<void *>(st));
            }
            return ::tinycoder::gpu::int8Gemm(static_cast<int>(w.type), devW, x, out, m, rows,
                                              cols, blocksPerRow, static_cast<void *>(st));
        }

        // Same as gemm(), for a weight that was zero-padded to 512 columns: the
        // block count comes from the padded width, not the original one.
        bool gemm640(const QuantizedMatrix &w, const void *devW, const float *x, float *out,
                     uint32_t m, uint32_t rows, uint32_t padCols, cudaStream_t st) {
            if (w.empty() || w.type != 12 || padCols % 256u != 0) return false;
            if (m < 8u) {
                return ::tinycoder::gpu::int8Gemv(12, devW, x, out, m, rows, padCols,
                                                  static_cast<void *>(st));
            }
            return ::tinycoder::gpu::int8Gemm(12, devW, x, out, m, rows, padCols,
                                              padCols / 256u, static_cast<void *>(st));
        }

        // Batched per-layer-input combine: `rows` tokens of `ple` values, the
        // per-256 layer slices inside each token row.
        bool launchPleCombineBatch(float *dstPe, const float *modelProj, const float *tokenRow,
                                   const float *projNorm, uint32_t ple, uint32_t nEmbd,
                                   uint32_t rows, float eps, cudaStream_t st) {
            if (dstPe == nullptr || modelProj == nullptr || tokenRow == nullptr ||
                projNorm == nullptr || ple == 0 || nEmbd == 0)
                return false;
            const uint32_t threads = 256;
            const size_t shBytes = static_cast<size_t>(threads) * sizeof(float);
            const uint32_t layers = ple / nEmbd;
            kG4PleCombine<<<layers * rows, threads, shBytes, st>>>(dstPe, modelProj, tokenRow,
                                                                   projNorm, nEmbd, layers, rows,
                                                                   eps);
            return cudaGetLastError() == cudaSuccess;
        }

        // The chunk size the caller may use (public constant, kept here so the
        // orchestration and the scratch allocation cannot drift apart).
        inline uint32_t M_cast(const Resident &) {
            return Resident::mMax;
        }

        // (definition follows the Uploader struct)
        inline const float *ropeCos(const Resident &R, bool swa) {
            return swa ? R.cosSwa : R.cosFull;
        }
        inline const float *ropeSin(const Resident &R, bool swa) {
            return swa ? R.sinSwa : R.sinFull;
        }

    }// namespace

    // GPU-time profiler: a cudaEvent at every stage boundary, read once at the end.
    // A wall-clock version of this measured host enqueue gaps instead and blamed
    // the per-layer projection for two thirds of a chunk it was not spending there.
    struct StageProf {
        bool on = std::getenv("TINYCODER_GEMMA4_PROF") != nullptr;
        cudaStream_t st = nullptr;
        std::vector<std::string> names;
        std::vector<cudaEvent_t> ev;
        void start(cudaStream_t s) {
            st = s;
            if (!on) return;
            mark("start");
        }
        void mark(const char *name) {
            if (!on) return;
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            cudaEventRecord(e, st);
            ev.push_back(e);
            names.push_back(name);
        }
        ~StageProf() {
            if (!on || ev.size() < 2) {
                for (auto e: ev) cudaEventDestroy(e);
                return;
            }
            cudaEventSynchronize(ev.back());
            std::map<std::string, double> ms;
            for (size_t i = 1; i < ev.size(); ++i) {
                float d = 0.0f;
                cudaEventElapsedTime(&d, ev[i - 1], ev[i]);
                ms[names[i]] += d;
            }
            double total = 0.0;
            for (auto &kv: ms) total += kv.second;
            std::fprintf(stderr, "[g4prof] gpu total %.2f ms\n", total);
            for (auto &kv: ms)
                std::fprintf(stderr, "[g4prof] %-22s %7.2f ms  %5.1f%%\n", kv.first.c_str(),
                             kv.second, 100.0 * kv.second / total);
            for (auto e: ev) cudaEventDestroy(e);
        }
    };

    namespace {

        bool decodeGraphAllowed() {
            return std::getenv("TINYCODER_GEMMA4_DEBUG") == nullptr &&
                   std::getenv("TINYCODER_GEMMA4_PROF") == nullptr &&
                   std::getenv("TINYCODER_GEMMA4_NOGRAPH") == nullptr;
        }

        // The kernel-only body of one decode token: everything after the host
        // has uploaded the embedding / per-layer token row and the position into
        // dHidden / dPleTok / dPos.  When posDev != nullptr the position is read
        // on the device (CUDA-graph path, where the value changes per replay);
        // otherwise posArg is the position.  No host sync and no allocation here,
        // so the same function can be recorded into the decode graph.
        int runDecodeTokenKernels(Resident &R, const Model &m, uint32_t posArg,
                                  const uint32_t *posDev, cudaStream_t st,
                                  std::string &err) {
            StageProf prof;
            prof.start(st);
            if (!launchBf16MatVec(R.pleModelProjBf16, R.dHidden, R.dPleModel,
                                  R.nLayers * R.nEmbdPerLayer, R.hidden, st)) {
                err = "per_layer_model_proj matvec refused";
                return -1;
            }
            if (!launchPleCombine(R.dPlePe, R.dPleModel, R.dPleTok, R.pleProjNorm, R.nLayers,
                                  R.nEmbdPerLayer, 1u, R.rmsEps, st)) {
                err = "PLE combine launch failed";
                return -1;
            }
            for (uint32_t l = 0; l < R.nLayers; ++l) {
                const DevBlock &b = R.blocks[l];
                const uint32_t hd = b.headDim;
                const float *cosT = ropeCos(R, b.swa);
                const float *sinT = ropeSin(R, b.swa);
                const bool ownsKv = b.kvSlot == l;

                // ---- attention branch ----
                prof.mark("attn norm");
                if (!launchNormQ81(R.dHidden, b.normAttn, R.dNorm, R.dQ81, R.hidden, 1,
                                   R.rmsEps, st)) {
                    err = "attn norm launch failed";
                    return -1;
                }
                // K and V share the Q8_1 activation the norm already produced, so
                // every projection over the normalized hidden reads one buffer and
                // no per-call quantization launch is issued.
                const auto &lw = m.debugGetLayers()[l];
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.attnQ.type),
                                                  b.attnQ, R.dQ81, R.dQ, b.attnRows,
                                                  R.hidden, st)) {
                    err = "q GEMV refused";
                    return -1;
                }
                if (ownsKv) {
                    if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.attnK.type),
                                                      b.attnK, R.dQ81, R.dK, b.kvRows,
                                                      R.hidden, st) ||
                        !::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.attnV.type),
                                                      b.attnV, R.dQ81, R.dV, b.kvRows,
                                                      R.hidden, st)) {
                        err = "k/v GEMV refused";
                        return -1;
                    }
                }
                prof.mark("qkv gemv");
                // K/V go to the block's KV slot; shared blocks read another block's.
                const size_t slot =
                        static_cast<size_t>(b.kvSlot) * R.maxSeqLen * R.nKVHeads * R.headDimMax;
                // Row stride is the CACHE's head width, not this block's: the
                // cache is allocated with the widest head so a narrow block's rows
                // still sit at the same spacing.
                const uint32_t rowStride = R.nKVHeads * R.headDimMax;
                __half *kvK = static_cast<__half *>(R.kvK) + slot;
                __half *kvV = static_cast<__half *>(R.kvV) + slot;
                if (!launchDecodeAttnPrep(R.dQ, b.qNorm, R.dK, b.kNorm, R.dV, kvK, kvV,
                                          cosT, sinT, posArg, posDev, R.nHeads, R.nKVHeads,
                                          hd, rowStride, ownsKv, R.rmsEps, st)) {
                    err = "attention prep launch failed";
                    return -1;
                }
                // A decode step has one row, i.e. 8 warps of attention work in the
                // whole grid, so its 512-position scan is split across warps; a
                // chunk of prompt rows already parallelises over rows.
                prof.mark("attn prep");
                if (!launchAttentionSplit(R.dQ, kvK, kvV, R.dAttnOut, R.dAttnPart, R.nHeads,
                                          R.nKVHeads, hd, rowStride, posArg, 1u, R.attnScale,
                                          st, posDev, R.dQ81)) {
                    err = "attention launch failed";
                    return -1;
                }
                prof.mark("attention");
                // ---- output projection and the post-attention add ----
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.attnO.type),
                                                  b.attnO, R.dQ81, R.dBranch, R.hidden,
                                                  b.attnRows, st)) {
                    err = "attn_o GEMV refused";
                    return -1;
                }
                if (!launchPostNormAdd(R.dHidden, R.dBranch, b.normPostAttn, R.hidden, 1,
                                       R.rmsEps, st)) {
                    err = "post-attention add failed";
                    return -1;
                }


                // ---- FFN branch ----
                prof.mark("attnO+postnorm");
                if (!launchNormQ81(R.dHidden, b.normFfn, R.dNorm, R.dQ81, R.hidden, 1,
                                   R.rmsEps, st)) {
                    err = "ffn norm launch failed";
                    return -1;
                }
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.ffnGate.type),
                                                  b.ffnGate, R.dQ81, R.dGate, R.ffn,
                                                  R.hidden, st) ||
                    !::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.ffnUp.type),
                                                  b.ffnUp, R.dQ81, R.dUp, R.ffn, R.hidden,
                                                  st)) {
                    err = "ffn gate/up GEMV refused";
                    return -1;
                }
                prof.mark("ffn gate/up");
                if (!launchGeluMulQ81(R.dGate, R.dUp, R.dQ81, R.ffn,
                                      (R.ffn + 511u) & ~511u, st)) {
                    err = "gelu-mul launch failed";
                    return -1;
                }
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.ffnDown.type),
                                                  b.ffnDown, R.dQ81, R.dBranch, R.hidden,
                                                  R.ffn, st)) {
                    err = "ffn down GEMV refused";
                    return -1;
                }
                if (!launchPostNormAdd(R.dHidden, R.dBranch, b.normPostFfn, R.hidden, 1,
                                       R.rmsEps, st, 1.0f, R.dQ81)) {
                    err = "post-ffn add failed";
                    return -1;
                }

                prof.mark("ffn down+adds");
                // ---- per-layer input block ----
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.perLayerInpGate.type),
                                                  b.pleGate, R.dQ81, R.dPleGate,
                                                  R.nEmbdPerLayer, R.hidden, st)) {
                    err = "PLE gate GEMV refused";
                    return -1;
                }
                // gelu(gate) * pe for this layer; pe itself is read-only here.
                if (!launchGeluMulQ81(R.dPleGate,
                                      R.dPlePe + static_cast<size_t>(l) * R.nEmbdPerLayer,
                                      R.dQ81, R.nEmbdPerLayer,
                                      (R.nEmbdPerLayer + 511u) & ~511u, st)) {
                    err = "PLE gate activation failed";
                    return -1;
                }
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(lw.perLayerProj.type),
                                                  b.pleProj, R.dQ81, R.dBranch, R.hidden,
                                                  R.nEmbdPerLayer, st)) {
                    err = "PLE proj GEMV refused";
                    return -1;
                }
                // The layer output scale is the last op of the block, so it folds
                // into the same post-norm add pass (same multiply, one fewer launch).
                if (!launchPostNormAdd(R.dHidden, R.dBranch, b.normPlePost, R.hidden, 1,
                                       R.rmsEps, st, b.outScale)) {
                    err = "PLE post-norm add failed";
                    return -1;
                }
                prof.mark("ple");
                if (std::getenv("TINYCODER_GEMMA4_DEBUG") != nullptr) {
                    std::vector<float> h(R.hidden);
                    cudaStreamSynchronize(st);
                    cudaMemcpy(h.data(), R.dHidden, R.hidden * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    double sum = 0.0;
                    bool nan = false;
                    for (float v: h) {
                        sum += v;
                        if (!std::isfinite(v)) nan = true;
                    }
                    std::fprintf(stderr, "[g4] L%u sum=%.4f%s\n", l, sum, nan ? " NaN" : "");
                }
            }

            prof.mark("layers");
            // ---- final norm, LM head, softcap ----
            if (!launchNormQ81(R.dHidden, R.finalNorm, R.dNorm, R.dQ81, R.hidden, 1,
                               R.rmsEps, st)) {
                err = "final norm launch failed";
                return -1;
            }
            if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(R.lmHeadType), R.lmHead, R.dQ81,
                                              R.dLogits, R.lmHeadRows, R.hidden, st)) {
                err = "LM head GEMV refused";
                return -1;
            }
            if (R.softcap > 0.0f && !launchSoftcap(R.dLogits, R.vocab, R.softcap, st)) {
                err = "softcap launch failed";
                return -1;
            }
            return 1;
        }

    }// namespace

    int enqueueToken(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                     uint32_t pos, bool allLogits, float *logits, std::string &err) {
        if (!R.built) {
            err = "resident state not built";
            return 0;
        }
        cudaStream_t st = static_cast<cudaStream_t>(R.stream);
        const auto &tokTable = m.debugPerLayerTokEmbd();
        std::vector<float> embRow;
        std::vector<float> pleTokRow;
        const size_t ple = static_cast<size_t>(R.nLayers) * R.nEmbdPerLayer;

        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t p = pos + t;
            if (p >= R.maxSeqLen) {
                err = "position beyond the granted window";
                return -1;
            }
            embRow = m.debugGetEmbedding(tokens[t]);
            if (embRow.size() != R.hidden) {
                err = "embedding row missing for token " + std::to_string(tokens[t]);
                return -1;
            }
            scaleEmbedding(embRow);
            if (cudaMemcpyAsync(R.dHidden, embRow.data(), R.hidden * sizeof(float),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                cudaGetLastError();
                err = "embedding upload failed";
                return -1;
            }
            if (!gatherRow(tokTable, static_cast<uint32_t>(tokens[t]), pleTokRow)) {
                err = "per-layer token row gather failed";
                return -1;
            }
            if (cudaMemcpyAsync(R.dPleTok, pleTokRow.data(), ple * sizeof(float),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                cudaGetLastError();
                err = "per-layer token upload failed";
                return -1;
            }
            if (cudaMemcpyAsync(R.dPos, &p, sizeof(uint32_t), cudaMemcpyHostToDevice, st) !=
                cudaSuccess) {
                cudaGetLastError();
                err = "position upload failed";
                return -1;
            }

            const bool wantGraph =
                    (n == 1u) && !allLogits && decodeGraphAllowed() && R.stream != nullptr;
            if (wantGraph) {
                if (!R.decodeGraphTried) {
                    R.decodeGraphTried = true;
                    // int8Gemv's global Q8_1 workspace must already exist before
                    // capture (cudaMalloc is not capturable).
                    const uint32_t maxCols = std::max({R.hidden, R.ffn, R.nEmbdPerLayer});
                    ::tinycoder::gpu::int8GemvReserve(maxCols, 1u);
                    cudaStreamSynchronize(st);
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) ==
                        cudaSuccess) {
                        std::string berr;
                        const int brc = runDecodeTokenKernels(R, m, 0u, R.dPos, st, berr);
                        const cudaError_t endErr = cudaStreamEndCapture(st, &g);
                        if (brc == 1 && endErr == cudaSuccess && g != nullptr &&
                            cudaGraphInstantiate(&ge, g, 0) == cudaSuccess &&
                            ge != nullptr) {
                            R.decodeGraph = g;
                            R.decodeGraphExec = ge;
                        } else {
                            cudaGetLastError();
                            if (ge != nullptr) cudaGraphExecDestroy(ge);
                            if (g != nullptr) cudaGraphDestroy(g);
                            cudaStreamSynchronize(st);
                            cudaGetLastError();
                        }
                    } else {
                        cudaGetLastError();
                    }
                }
                if (R.decodeGraphExec != nullptr) {
                    if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(R.decodeGraphExec), st) !=
                        cudaSuccess) {
                        cudaGetLastError();
                        cudaStreamSynchronize(st);
                        if (runDecodeTokenKernels(R, m, p, nullptr, st, err) != 1) return -1;
                    }
                } else if (runDecodeTokenKernels(R, m, p, nullptr, st, err) != 1) {
                    return -1;
                }
            } else if (runDecodeTokenKernels(R, m, p, nullptr, st, err) != 1) {
                return -1;
            }

            if (allLogits || t + 1u == n)
                cudaMemcpyAsync(logits + (allLogits ? static_cast<size_t>(t) * R.vocab : 0u),
                                R.dLogits, static_cast<size_t>(R.vocab) * sizeof(float),
                                cudaMemcpyDeviceToHost, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                cudaGetLastError();
                err = "token stream failed";
                return -1;
            }
        }
        return 1;
    }

    namespace {
    }// namespace

    int enqueuePrefill(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                       uint32_t pos, float *logitsLast, std::string &err,
                       bool allLogits, float *logitsAll) {
        if (!R.built) {
            err = "resident state not built";
            return 0;
        }
        cudaStream_t st = static_cast<cudaStream_t>(R.stream);
        StageProf prof;
        prof.start(st);
        const auto &tokTable = m.debugPerLayerTokEmbd();
        const size_t ple = static_cast<size_t>(R.nLayers) * R.nEmbdPerLayer;
        uint32_t done = 0;
        uint32_t lastChunkRows = 0;
        // Staging for one chunk: the widest of (hidden, nLayers*nEmbdPerLayer) per row.
        std::vector<float> host(static_cast<size_t>(M_cast(R)) * std::max<size_t>(R.hidden, ple));
        std::vector<float> pleTok;

        // Whole 128-row chunks on the device; the remainder goes through the
        // per-token path, which keeps a padded int8Gemm from writing its tail rows
        // over the next buffer.
        while (done < n) {
            static const uint32_t chunkCap = [] {
                const char *e = std::getenv("TINYCODER_GEMMA4_CHUNK");
                const uint32_t v = e != nullptr ? static_cast<uint32_t>(std::atoi(e)) : 0u;
                return (v >= 128u && v <= Resident::mMax) ? v : Resident::mMax;
            }();
            uint32_t m32 = 0;
            if (allLogits && logitsAll != nullptr) {
                // Verification batch: up to 8 rows go through the batched
                // kernels (gemm()/gemm640() fall back to int8Gemv below 8 rows).
                m32 = std::min<uint32_t>(8u, n - done);
            } else {
                m32 = std::min<uint32_t>(chunkCap, ((n - done) / 128u) * 128u);
                if (m32 < 128u) break;
            }
            if (m32 == 0) break;
            const uint32_t p0 = pos + done;

            // ---- embeddings and per-layer inputs for the chunk ----
            for (uint32_t i = 0; i < m32; ++i) {
                auto row = m.debugGetEmbedding(tokens[done + i]);
                if (row.size() != R.hidden) {
                    err = "embedding row missing";
                    return -1;
                }
                scaleEmbedding(row);
                std::memcpy(host.data() + static_cast<size_t>(i) * R.hidden, row.data(),
                            R.hidden * sizeof(float));
            }
            cudaMemcpyAsync(R.bHidden, host.data(), static_cast<size_t>(m32) * R.hidden * 4,
                            cudaMemcpyHostToDevice, st);
            for (uint32_t i = 0; i < m32; ++i) {
                if (!gatherRow(tokTable, static_cast<uint32_t>(tokens[done + i]), pleTok)) {
                    err = "per-layer token row gather failed";
                    return -1;
                }
                std::memcpy(host.data() + static_cast<size_t>(i) * ple, pleTok.data(),
                            ple * sizeof(float));
            }
            cudaMemcpyAsync(R.bPleTok, host.data(), static_cast<size_t>(m32) * ple * 4,
                            cudaMemcpyHostToDevice, st);
            const bool f32ModelProj = std::getenv("TINYCODER_GEMMA4_PLEF32") != nullptr;
            if (f32ModelProj) {
                for (uint32_t r = 0; r < m32; ++r)
                    launchF32MatVec(static_cast<const float *>(R.pleModelProj),
                                    R.bHidden + static_cast<size_t>(r) * R.hidden,
                                    R.bPleModel + static_cast<size_t>(r) * ple,
                                    R.pleModelProjRows, R.pleModelProjCols, st);
            } else if (m32 < 8u
                               ? !::tinycoder::gpu::int8Gemv(
                                         8 /*Q8_0*/, R.pleModelProjQ8, R.bHidden,
                                         R.bPleModel, m32, R.pleModelProjRows,
                                         R.pleModelProjCols,
                                         static_cast<void *>(st))
                               : !::tinycoder::gpu::int8Gemm(
                                         8 /*Q8_0*/, R.pleModelProjQ8, R.bHidden,
                                         R.bPleModel, m32, R.pleModelProjRows,
                                         R.pleModelProjCols,
                                         R.pleModelProjCols / 32u,
                                         static_cast<void *>(st))) {
                // Q8_0 wants blocksPerRow = cols/32; int8Gemm's signature takes the
                // block count, so this call is the Q8_0 form.
                err = "per_layer_model_proj GEMM refused";
                return -1;
            }
            if (!launchPleCombineBatch(R.bPlePe, R.bPleModel, R.bPleTok, R.pleProjNorm,
                                       static_cast<uint32_t>(ple), R.nEmbdPerLayer, m32,
                                       R.rmsEps, st)) {
                err = "PLE combine launch failed";
                return -1;
            }
            cudaMemcpyAsync(R.dPos, &p0, sizeof(uint32_t), cudaMemcpyHostToDevice, st);

            for (uint32_t l = 0; l < R.nLayers; ++l) {
                const DevBlock &b = R.blocks[l];
                const uint32_t hd = b.headDim;
                const float *cosT = ropeCos(R, b.swa);
                const float *sinT = ropeSin(R, b.swa);
                const uint32_t rowStride = R.nKVHeads * R.headDimMax;

                prof.mark("attn norm");
                if (!launchNormQ81(R.bHidden, b.normAttn, R.bNorm, nullptr, R.hidden, m32,
                                   R.rmsEps, st))
                    return err = "attn norm", -1;
                const auto &lw = m.debugGetLayers()[l];
                const bool ownsKv = b.kvSlot == l;
                if (std::getenv("TINYCODER_GEMMA4_GEMVQKV") != nullptr) {
                    for (uint32_t r = 0; r < m32; ++r) {
                        const float *xr = R.bNorm + static_cast<size_t>(r) * R.hidden;
                        if (!::tinycoder::gpu::int8Gemv(static_cast<int>(lw.attnQ.type),
                                                        b.attnQ, xr, R.bQ + static_cast<size_t>(r) * b.attnRows,
                                                        1, b.attnRows, R.hidden, st))
                            return err = "q/k/v GEMV refused", -1;
                        if (ownsKv &&
                            (!::tinycoder::gpu::int8Gemv(static_cast<int>(lw.attnK.type),
                                                         b.attnK, xr, R.bK + static_cast<size_t>(r) * b.kvRows,
                                                         1, b.kvRows, R.hidden, st) ||
                             !::tinycoder::gpu::int8Gemv(static_cast<int>(lw.attnV.type),
                                                         b.attnV, xr, R.bV + static_cast<size_t>(r) * b.kvRows,
                                                         1, b.kvRows, R.hidden, st)))
                            return err = "q/k/v GEMV refused", -1;
                    }
                } else if (!gemm(lw.attnQ, b.attnQ, R.bNorm, R.bQ, m32, b.attnRows, R.hidden, st) ||
                           (ownsKv &&
                            (!gemm(lw.attnK, b.attnK, R.bNorm, R.bK, m32, b.kvRows, R.hidden, st) ||
                             !gemm(lw.attnV, b.attnV, R.bNorm, R.bV, m32, b.kvRows, R.hidden, st))))
                    return err = "q/k/v GEMM", -1;
                prof.mark("qkv gemm");
                if (!launchHeadNorm(R.bQ, b.qNorm, R.nHeads, hd, m32, R.rmsEps, st) ||
                    (ownsKv &&
                     (!launchHeadNorm(R.bK, b.kNorm, R.nKVHeads, hd, m32, R.rmsEps, st) ||
                      !launchHeadNorm(R.bV, nullptr, R.nKVHeads, hd, m32, R.rmsEps, st))))
                    return err = "per-head norm", -1;
                prof.mark("headnorm");
                if (!launchRoPEQ(R.bQ, cosT, sinT, R.nHeads, hd, p0, m32, st))
                    return err = "rope(q)", -1;
                const size_t slot = static_cast<size_t>(b.kvSlot) * R.maxSeqLen *
                                    R.nKVHeads * R.headDimMax;
                __half *kvK = static_cast<__half *>(R.kvK) + slot;
                __half *kvV = static_cast<__half *>(R.kvV) + slot;
                if (b.kvSlot == l &&
                    !launchStoreKV(R.bK, R.bV, kvK, kvV, R.nKVHeads, hd, rowStride, p0, m32,
                                   cosT, sinT, st))
                    return err = "KV store", -1;
                prof.mark("kv+rope");
                if (!launchAttention(R.bQ, kvK, kvV, R.bAttnOut, R.nHeads, R.nKVHeads, hd,
                                     rowStride, p0, m32, R.attnScale, st))
                    return err = "attention", -1;
                prof.mark("attention");
                if (!gemm(lw.attnO, b.attnO, R.bAttnOut, R.bBranch, m32, R.hidden, b.attnRows,
                          st))
                    return err = "attn_o GEMM", -1;
                if (!launchPostNormAdd(R.bHidden, R.bBranch, b.normPostAttn, R.hidden, m32,
                                       R.rmsEps, st))
                    return err = "post-attention add", -1;

                prof.mark("attnO gemm");
                if (!launchNormQ81(R.bHidden, b.normFfn, R.bNorm, nullptr, R.hidden, m32,
                                   R.rmsEps, st))
                    return err = "ffn norm", -1;
                if (!gemm(lw.ffnGate, b.ffnGate, R.bNorm, R.bGate, m32, R.ffn, R.hidden, st) ||
                    !gemm(lw.ffnUp, b.ffnUp, R.bNorm, R.bUp, m32, R.ffn, R.hidden, st))
                    return err = "ffn gate/up GEMM", -1;
                prof.mark("ffn gate/up");
                if (!launchGeluMul(R.bGate, R.bUp, m32 * R.ffn, st))
                    return err = "gelu-mul", -1;
                prof.mark("gelu");
                if (!gemm(lw.ffnDown, b.ffnDown, R.bGate, R.bBranch, m32, R.hidden, R.ffn, st))
                    return err = "ffn down GEMM", -1;
                if (!launchPostNormAdd(R.bHidden, R.bBranch, b.normPostFfn, R.hidden, m32,
                                       R.rmsEps, st))
                    return err = "post-ffn add", -1;

                // Per-layer input block: one gate GEMM, one batched activation that
                // writes the zero-padded 512-column form, then one projection GEMM
                // (the padding is what lets int8Gemm take a 256-column matrix).
                prof.mark("ffn down+adds");
                if (!gemm(lw.perLayerInpGate, b.pleGate, R.bHidden, R.bPleGate, m32,
                          R.nEmbdPerLayer, R.hidden, st))
                    return err = "PLE gate GEMM", -1;
                prof.mark("ple gate");
                // The projection back to hidden is 2560 x 256: K is only 256 values,
                // which makes int8Gemm's tile (a 128-row output tile over 2 blocks of
                // K) dominated by staging rather than arithmetic — it measured 99 ms
                // of a 158 ms chunk.  Eight activation rows per GEMV call is the shape
                // that kernel is built for.
                if (!launchPleGateMul(R.bPleGate, R.bPlePe, R.bPleProjIn, R.nEmbdPerLayer,
                                      static_cast<uint32_t>(ple), l * R.nEmbdPerLayer, 512u,
                                      m32, st))
                    return err = "PLE gate activation", -1;
                if (!gemm640(lw.perLayerProj, b.pleProjPad, R.bPleProjIn, R.bBranch, m32,
                             R.hidden, 512u, st))
                    return err = "PLE proj GEMM", -1;
                if (!launchPostNormAdd(R.bHidden, R.bBranch, b.normPlePost, R.hidden, m32,
                                       R.rmsEps, st))
                    return err = "PLE post-norm add", -1;
                prof.mark("ple proj+adds");
                if (b.outScale != 1.0f &&
                    !launchScale(R.bHidden, m32 * R.hidden, b.outScale, st))
                    return err = "layer output scale", -1;
                if (std::getenv("TINYCODER_GEMMA4_DEBUG") != nullptr) {
                    std::vector<float> row(R.hidden);
                    cudaStreamSynchronize(st);
                    cudaMemcpy(row.data(),
                               R.bHidden + static_cast<size_t>(m32 - 1) * R.hidden,
                               R.hidden * 4, cudaMemcpyDeviceToHost);
                    double sum = 0.0;
                    bool nan = false;
                    for (float v: row) {
                        sum += v;
                        if (!std::isfinite(v)) nan = true;
                    }
                    std::fprintf(stderr, "[g4p] L%u lastrow=%.4f%s\n", l, sum,
                                 nan ? " NaN" : "");
                }
            }
            if (allLogits && logitsAll != nullptr) {
                for (uint32_t r = 0; r < m32; ++r) {
                    const float *row =
                            R.bHidden + static_cast<size_t>(r) * R.hidden;
                    if (!launchNormQ81(row, R.finalNorm, R.dNorm, R.dQ81,
                                       R.hidden, 1, R.rmsEps, st))
                        return err = "final norm", -1;
                    if (!::tinycoder::gpu::int8GemvQ8(
                                static_cast<int>(R.lmHeadType), R.lmHead, R.dQ81,
                                R.dLogits, R.lmHeadRows, R.hidden, st))
                        return err = "LM head GEMV", -1;
                    if (R.softcap > 0.0f &&
                        !launchSoftcap(R.dLogits, R.vocab, R.softcap, st))
                        return err = "softcap", -1;
                    if (cudaMemcpyAsync(
                                logitsAll +
                                        static_cast<size_t>(done + r) * R.vocab,
                                R.dLogits,
                                static_cast<size_t>(R.vocab) * sizeof(float),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                        cudaGetLastError();
                        return err = "logits copy", -1;
                    }
                }
                if (cudaStreamSynchronize(st) != cudaSuccess) {
                    cudaGetLastError();
                    return err = "prefill stream", -1;
                }
            }
            if (std::getenv("TINYCODER_GEMMA4_DEBUG") != nullptr)
                std::fprintf(stderr, "[g4m] chunk m32=%u done=%u n=%u\n", m32, done, n);
            lastChunkRows = m32;
            done += m32;
        }

        if (allLogits && logitsAll != nullptr) {
            if (done < n) return err = "verify batch incomplete", -1;
            return 1;
        }

        // Remainder (and any prompt shorter than one chunk) through the per-token
        // path, which is also what produced the verified logits.
        if (done < n) {
            const int rc = enqueueToken(R, m, tokens + done, n - done, pos + done,
                                        /*allLogits=*/false, logitsLast, err);
            if (rc != 1) return rc;
            return 1;
        }
        // Logits for the last token of the last chunk: one more LM head pass over
        // the final row.
        {
            // The last row of the LAST chunk, not `done - 1`: every chunk restarts
            // bHidden at row 0, so for a prompt that is not a whole multiple of the
            // chunk size `done - 1` would index rows the chunk never filled.
            const uint32_t lastIdx = lastChunkRows - 1u;
            const float *row = R.bHidden + static_cast<size_t>(lastIdx) * R.hidden;
            if (!launchNormQ81(row, R.finalNorm, R.dNorm, R.dQ81, R.hidden, 1, R.rmsEps, st))
                return err = "final norm", -1;
            if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(R.lmHeadType), R.lmHead,
                                              R.dQ81, R.dLogits, R.lmHeadRows, R.hidden, st))
                return err = "LM head GEMV", -1;
            if (R.softcap > 0.0f && !launchSoftcap(R.dLogits, R.vocab, R.softcap, st))
                return err = "softcap", -1;
            if (cudaMemcpyAsync(logitsLast, R.dLogits, static_cast<size_t>(R.vocab) * 4,
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                cudaGetLastError();
                return err = "logits copy", -1;
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                cudaGetLastError();
                return err = "prefill stream", -1;
            }
        }
        return 1;
    }

    // ---- host launchers ----
    // 256 threads with a full-width shared reduction tree; `n` floats of staging
    // are needed for the norm kernels.
    bool launchNormQ81(const float *x, const float *w, float *y, uint8_t *q81,
                       uint32_t n, uint32_t rows, float eps, cudaStream_t st) {
        // q81 may be null: the batched prefill feeds int8Gemm, which quantises
        // internally, and has no use for a Q8_1 row.
        if (x == nullptr || w == nullptr || y == nullptr || n == 0 || n % 32u != 0 ||
            rows == 0)
            return false;
        constexpr uint32_t kThreads = 256;
        const size_t shBytes = static_cast<size_t>(n) * sizeof(float);
        if (rows == 1) {
            kG4NormQ81<<<1, kThreads, shBytes, st>>>(x, w, y, q81, n, 1, nullptr, eps);
        } else {
            // Batched: one block per row, and the Q8_1 rows are strided
            // (n/32 blocks of 36 B each) rather than packed contiguously.
            kG4NormQ81<<<rows, kThreads, shBytes, st>>>(x, w, y, nullptr, n, rows, q81, eps);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchPostNormAdd(float *residual, const float *branch, const float *w,
                           uint32_t n, uint32_t rows, float eps, cudaStream_t st, float scale,
                           uint8_t *q81) {
        if (residual == nullptr || branch == nullptr || w == nullptr || n == 0 || rows == 0)
            return false;
        constexpr uint32_t kThreads = 256;
        const size_t shBytes = static_cast<size_t>(kThreads) * sizeof(float);
        kG4PostNormAdd<<<rows, kThreads, shBytes, st>>>(residual, branch, w, n, rows, eps, scale,
                                                        q81);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchGeluMul(float *gate, const float *up, uint32_t n, cudaStream_t st) {
        if (gate == nullptr || up == nullptr || n == 0) return false;
        const uint32_t threads = 256;
        kG4GeluMul<<<(n + threads - 1u) / threads, threads, 0, st>>>(gate, up, n);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchGeluMulQ81(float *gate, const float *up, uint8_t *q81, uint32_t n,
                          uint32_t nPadded, cudaStream_t st) {
        if (gate == nullptr || up == nullptr || q81 == nullptr || n == 0 || nPadded < n)
            return false;
        const uint32_t warpsPerBlock = 4u;
        const uint32_t blocks = nPadded / 32u;
        const uint32_t grid = (blocks + warpsPerBlock - 1u) / warpsPerBlock;
        kG4GeluMulQ81<<<grid, 32u * warpsPerBlock, 0, st>>>(gate, up, q81, n, nPadded);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchPleCombine(float *dstPe, const float *modelProj, const float *tokenRow,
                          const float *projNorm, uint32_t nLayers, uint32_t nEmbd,
                          uint32_t rows, float eps, cudaStream_t st) {
        if (dstPe == nullptr || modelProj == nullptr || tokenRow == nullptr ||
            projNorm == nullptr || nLayers == 0 || nEmbd == 0 || rows == 0)
            return false;
        constexpr uint32_t kThreads = 256;
        const size_t shBytes = static_cast<size_t>(kThreads) * sizeof(float);
        kG4PleCombine<<<nLayers * rows, kThreads, shBytes, st>>>(dstPe, modelProj, tokenRow,
                                                                 projNorm, nEmbd, nLayers, rows,
                                                                 eps);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchHeadNorm(float *x, const float *w, uint32_t heads, uint32_t headDim,
                        uint32_t rows, float eps, cudaStream_t st) {
        if (x == nullptr || heads == 0 || headDim == 0 || rows == 0) return false;
        constexpr uint32_t kThreads = 128;
        const size_t shBytes = static_cast<size_t>(kThreads) * sizeof(float);
        kG4HeadNorm<<<heads * rows, kThreads, shBytes, st>>>(x, w, heads, headDim, rows, eps);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchRoPEQ(float *q, const float *cosT, const float *sinT, uint32_t heads,
                     uint32_t headDim, uint32_t pos, uint32_t rows, cudaStream_t st,
                     const uint32_t *posDev) {
        if (q == nullptr || cosT == nullptr || sinT == nullptr || heads == 0 || rows == 0)
            return false;
        const uint32_t total = heads * (headDim / 2u);
        const uint32_t threads = 128;
        const dim3 grid((total + threads - 1u) / threads, rows);
        kG4RoPEQ<<<grid, threads, 0, st>>>(q, cosT, sinT, heads, headDim, pos, posDev, rows);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchStoreKV(const float *kSrc, const float *vSrc, void *kDst, void *vDst,
                       uint32_t nKVHeads, uint32_t headDim, uint32_t rowStride, uint32_t pos,
                       uint32_t rows, const float *cosT, const float *sinT,
                       cudaStream_t st, const uint32_t *posDev) {
        if (kSrc == nullptr || vSrc == nullptr || kDst == nullptr || vDst == nullptr ||
            rows == 0)
            return false;
        const uint32_t total = nKVHeads * headDim;
        const uint32_t threads = 256;
        const dim3 grid((total + threads - 1u) / threads, rows);
        kG4StoreKV<<<grid, threads, 0, st>>>(
                kSrc, vSrc, static_cast<__half *>(kDst), static_cast<__half *>(vDst), nKVHeads,
                headDim, rowStride, pos, cosT, sinT, posDev, rows);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchAttention(const float *q, const void *kCache, const void *vCache, float *out,
                         uint32_t nHeads, uint32_t nKVHeads, uint32_t headDim,
                         uint32_t rowStride, uint32_t pos, uint32_t rows, float scale,
                         cudaStream_t st) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            rows == 0)
            return false;
        const dim3 grid(rows, (nHeads + 3u) / 4u);
        const dim3 block(32, 4);
        const __half *k = static_cast<const __half *>(kCache);
        const __half *v = static_cast<const __half *>(vCache);
        if (headDim == 256u) {
            kG4Attention<256><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                      rowStride, pos, rows, scale);
        } else if (headDim == 512u) {
            kG4Attention<512><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                      rowStride, pos, rows, scale);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchF32MatVec(const float *w, const float *x, float *out, uint32_t rows,
                         uint32_t cols, cudaStream_t st) {
        if (w == nullptr || x == nullptr || out == nullptr || rows == 0 || cols == 0)
            return false;
        kG4F32MatVec<<<rows, 128, 0, st>>>(w, x, out, rows, cols);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchBf16MatVec(const void *w, const float *x, float *out, uint32_t rows,
                          uint32_t cols, cudaStream_t st) {
        if (w == nullptr || x == nullptr || out == nullptr || rows == 0 || cols == 0)
            return false;
        kG4Bf16MatVec<<<rows, 128, 0, st>>>(static_cast<const uint16_t *>(w), x, out, rows,
                                            cols);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchPleGateMul(const float *gate, const float *pe, float *dst, uint32_t nEmbd,
                          uint32_t pleStride, uint32_t layerBase, uint32_t padCols,
                          uint32_t rows, cudaStream_t st) {
        if (gate == nullptr || pe == nullptr || dst == nullptr || nEmbd == 0 || rows == 0 ||
            padCols < nEmbd)
            return false;
        const uint32_t total = rows * padCols;
        const uint32_t threads = 256;
        kG4PleGateMul<<<(total + threads - 1u) / threads, threads, 0, st>>>(
                gate, pe, dst, nEmbd, pleStride, layerBase, padCols, rows);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchAttentionSplit(const float *q, const void *kCache, const void *vCache,
                              float *out, float *part, uint32_t nHeads, uint32_t nKVHeads,
                              uint32_t headDim, uint32_t rowStride, uint32_t pos,
                              uint32_t rows, float scale, cudaStream_t st,
                              const uint32_t *posDev, uint8_t *q81) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            part == nullptr || rows == 0 || nHeads == 0)
            return false;
        const uint32_t warpsPerBlock = 4u;
        const uint32_t totalWarps = nHeads * kG4SplitChunks;
        const dim3 gridS(rows, (totalWarps + warpsPerBlock - 1u) / warpsPerBlock);
        const dim3 blockS(32, warpsPerBlock);
        const dim3 gridC(rows, nHeads);
        const dim3 blockC(32, 4);
        const __half *k = static_cast<const __half *>(kCache);
        const __half *v = static_cast<const __half *>(vCache);
        if (headDim == 256u) {
            kG4AttentionSplit<256><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads, nKVHeads,
                                                             rowStride, pos, posDev, rows, scale);
            kG4AttentionCombine<256><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else if (headDim == 512u) {
            kG4AttentionSplit<512><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads, nKVHeads,
                                                             rowStride, pos, posDev, rows, scale);
            kG4AttentionCombine<512><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchDecodeAttnPrep(float *q, const float *qNorm, float *k, const float *kNorm,
                              float *v, void *kDst, void *vDst, const float *cosT,
                              const float *sinT, uint32_t pos, const uint32_t *posDev,
                              uint32_t nHeads, uint32_t nKVHeads, uint32_t headDim,
                              uint32_t rowStride, bool ownsKv, float eps, cudaStream_t st) {
        if (q == nullptr || qNorm == nullptr || k == nullptr || kNorm == nullptr ||
            v == nullptr || kDst == nullptr || vDst == nullptr || cosT == nullptr ||
            sinT == nullptr || nHeads == 0 || nKVHeads == 0)
            return false;
        const uint32_t gridX = nHeads + (ownsKv ? 2u * nKVHeads : 0u);
        __half *kd = static_cast<__half *>(kDst);
        __half *vd = static_cast<__half *>(vDst);
        if (headDim == 256u) {
            kG4DecodeAttnPrep<256><<<gridX, 128, 0, st>>>(
                    q, qNorm, k, kNorm, v, kd, vd, cosT, sinT, pos, posDev, nHeads, nKVHeads,
                    rowStride, ownsKv ? 1u : 0u, eps);
        } else if (headDim == 512u) {
            kG4DecodeAttnPrep<512><<<gridX, 128, 0, st>>>(
                    q, qNorm, k, kNorm, v, kd, vd, cosT, sinT, pos, posDev, nHeads, nKVHeads,
                    rowStride, ownsKv ? 1u : 0u, eps);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchSoftcap(float *logits, uint32_t n, float cap, cudaStream_t st) {
        if (logits == nullptr || n == 0 || cap <= 0.0f) return false;
        const uint32_t threads = 256;
        kG4Softcap<<<(n + threads - 1u) / threads, threads, 0, st>>>(logits, n, cap);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchScale(float *x, uint32_t n, float s, cudaStream_t st) {
        if (x == nullptr || n == 0) return false;
        const uint32_t threads = 256;
        kG4Scale<<<(n + threads - 1u) / threads, threads, 0, st>>>(x, n, s);
        return cudaGetLastError() == cudaSuccess;
    }

}// namespace tinycoder::gemma4gpu
