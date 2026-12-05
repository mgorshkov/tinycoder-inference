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

#include "gpu/Gemma4Gpu.hpp"
#include "gpu/Gemma4Kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "Model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
            freeOne(R.pleProjNorm);
            freeOne(const_cast<void *>(R.lmHead));
            freeOne(R.finalNorm);
            freeOne(R.kvK);
            freeOne(R.kvV);
            if (R.stream != nullptr) cudaStreamDestroy(static_cast<cudaStream_t>(R.stream));
            R = Resident{};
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

        cudaStream_t st = nullptr;
        if (cudaStreamCreate(&st) != cudaSuccess) {
            cudaGetLastError();
            err = "stream creation failed";
            return false;
        }
        R.stream = static_cast<void *>(st);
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

    // ---- host launchers ----
    // 256 threads with a full-width shared reduction tree; `n` floats of staging
    // are needed for the norm kernels.
    bool launchNormQ81(const float *x, const float *w, float *y, uint8_t *q81,
                       uint32_t n, float eps, cudaStream_t st) {
        if (x == nullptr || w == nullptr || y == nullptr || q81 == nullptr || n == 0 ||
            n % 32u != 0)
            return false;
        constexpr uint32_t kThreads = 256;
        const size_t shBytes = static_cast<size_t>(n) * sizeof(float);
        kG4NormQ81<<<1, kThreads, shBytes, st>>>(x, w, y, q81, n, eps);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchPostNormAdd(float *residual, const float *branch, const float *w,
                           uint32_t n, float eps, cudaStream_t st) {
        if (residual == nullptr || branch == nullptr || w == nullptr || n == 0) return false;
        constexpr uint32_t kThreads = 256;
        const size_t shBytes = static_cast<size_t>(kThreads) * sizeof(float);
        kG4PostNormAdd<<<1, kThreads, shBytes, st>>>(residual, branch, w, n, eps);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchGeluMul(float *gate, const float *up, uint32_t n, cudaStream_t st) {
        if (gate == nullptr || up == nullptr || n == 0) return false;
        const uint32_t threads = 256;
        kG4GeluMul<<<(n + threads - 1u) / threads, threads, 0, st>>>(gate, up, n);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchPleCombine(float *dstPe, const float *modelProj, const float *tokenRow,
                          const float *projNorm, uint32_t nLayers, uint32_t nEmbd,
                          float eps, cudaStream_t st) {
        if (dstPe == nullptr || modelProj == nullptr || tokenRow == nullptr ||
            projNorm == nullptr || nLayers == 0 || nEmbd == 0)
            return false;
        constexpr uint32_t kThreads = 256;
        const size_t shBytes = static_cast<size_t>(kThreads) * sizeof(float);
        kG4PleCombine<<<nLayers, kThreads, shBytes, st>>>(dstPe, modelProj, tokenRow,
                                                          projNorm, nEmbd, eps);
        return cudaGetLastError() == cudaSuccess;
    }

}// namespace tinycoder::gemma4gpu
