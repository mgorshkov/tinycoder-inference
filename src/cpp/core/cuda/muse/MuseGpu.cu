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

// Resident CUDA forward for Muse-Glimmer-1.5-30B (official Q4_K GGUF).
// Derived from the gemma4 resident engine: the model is a dense transformer
// with sandwich RMS norms, per-head QK RMSNorm, gated attention and a
// multiplied/soft-capped head.  Muse adds NoPE on the global layers (identity
// RoPE tables), an attention output gate, and SiLU FFN instead of GeGLU.

#include "gpu/MuseGpu.hpp"
#include "gpu/MuseKernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "Int8Gemm.hpp"
#include "Model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace tinycoder::musegpu {

    namespace {

        constexpr float kDefaultRmsEps = 1e-5f;
        constexpr float kDefaultPostEps = 1e-8f;

        bool envDisabled() {
            const char *e = std::getenv("TINYCODER_MUSE_GPU");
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
                if (src != nullptr &&
                    cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(d);
                    failed = true;
                    why = std::string("copy of ") + what + " failed";
                    return nullptr;
                }
                R->bytes += bytes;
                return d;
            }

            const void *qm(const QuantizedMatrix &q, const char *what) {
                if (q.empty()) {
                    failed = true;
                    why = std::string("missing tensor: ") + what;
                    return nullptr;
                }
                return up(q.data.data(), q.data.size(), what);
            }

            bool qmPair(const QuantizedMatrix &a, const QuantizedMatrix &b,
                        const char *what, const void *&pa, const void *&pb) {
                if (a.empty() || b.empty() || a.type != b.type ||
                    a.rows != b.rows || a.cols != b.cols) {
                    failed = true;
                    why = std::string("missing or mismatched tensor pair: ") + what;
                    return false;
                }
                const size_t ab = a.data.size(), bb = b.data.size();
                uint8_t *base = static_cast<uint8_t *>(up(nullptr, ab + bb, what));
                if (base == nullptr) return false;
                // `up` with a null source only allocated; copy both matrices now.
                if (cudaMemcpy(base, a.data.data(), ab, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(base + ab, b.data.data(), bb, cudaMemcpyHostToDevice) !=
                            cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(base);
                    R->bytes -= ab + bb;
                    failed = true;
                    why = std::string("copy of ") + what + " failed";
                    return false;
                }
                pa = base;
                pb = base + ab;
                return true;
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
                                b.kvShared ? nullptr : const_cast<void *>(b.attnV),
                                const_cast<void *>(b.attnO),
                                b.qGateShared ? nullptr
                                              : const_cast<void *>(b.attnGate),
                                const_cast<void *>(b.ffnGate),
                                b.ffnGateUpShared ? nullptr : const_cast<void *>(b.ffnUp),
                                const_cast<void *>(b.ffnDown), b.normAttn,
                                b.normPostAttn, b.normFfn, b.normPostFfn, b.qNorm,
                                b.kNorm, b.fp16QGate};
                for (void *p: ptrs)
                    if (p != nullptr) cudaFree(p);
            }
            auto freeOne = [](void *p) {
                if (p != nullptr) cudaFree(p);
            };
            freeOne(const_cast<void *>(R.lmHead));
            freeOne(const_cast<void *>(R.tokenEmbd));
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
            freeOne(R.dLogits);
            freeOne(R.dLogitsBatch);
            freeOne(R.dAttnOut);
            freeOne(R.dAttnGate);
            freeOne(R.dAttnPart);
            freeOne(R.bHidden);
            freeOne(R.bNorm);
            freeOne(R.bBranch);
            freeOne(R.bAttnOut);
            freeOne(R.bAttnGate);
            freeOne(R.bQ);
            freeOne(R.bQGate);
            freeOne(R.bNormF16);
            freeOne(R.bK);
            freeOne(R.bV);
            freeOne(R.bKV);
            freeOne(R.bGate);
            freeOne(R.bUp);
            freeOne(R.bGateUp);
            freeOne(R.dQ81);
            freeOne(R.dPos);
            freeOne(R.dToken);
            freeOne(R.dTokens);
            freeOne(R.attnQ16);
            freeOne(R.attnScores);
            freeOne(R.attnP16);
            freeOne(R.bActQ8);
            if (R.cublasHandle != nullptr) {
                cublasDestroy(static_cast<cublasHandle_t>(R.cublasHandle));
                R.cublasHandle = nullptr;
            }
            if (R.dflashTapStage != nullptr) {
                cudaFree(R.dflashTapStage);
                R.dflashTapStage = nullptr;
            }

            R = Resident{};
        }

        // Muse applies a scaleless RMSNorm to the token embedding before the
        // first layer (reference embed_norm, eps 1e-5).  The embedding rows are
        // gathered on the host; the norm is cheap enough to do there.
        void scaleEmbedding(std::vector<float> &row, float eps) {
            double ss = 0.0;
            for (float v: row) ss += static_cast<double>(v) * v;
            const float inv = 1.0f /
                              std::sqrt(static_cast<float>(ss / row.size()) + eps);
            for (auto &v: row) v *= inv;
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
            if (m < 8u) {
                return ::tinycoder::gpu::int8Gemv(static_cast<int>(w.type), devW, x, out,
                                                  m, rows, cols, static_cast<void *>(st));
            }
            return ::tinycoder::gpu::int8Gemm(static_cast<int>(w.type), devW, x, out, m, rows,
                                              cols, blocksPerRow, static_cast<void *>(st));
        }

        inline const float *ropeCos(const Resident &R, bool swa) {
            return swa ? R.cosSwa : R.cosFull;
        }
        inline const float *ropeSin(const Resident &R, bool swa) {
            return swa ? R.sinSwa : R.sinFull;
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

    bool build(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen,
               uint32_t layerBegin, uint32_t layerEnd, uint32_t twinBudget) {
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
        const uint32_t modelLayers = static_cast<uint32_t>(layers.size());
        if (layerBegin >= modelLayers) {
            err = "layer range starts beyond the model";
            return false;
        }
        if (layerEnd == 0 || layerEnd > modelLayers) layerEnd = modelLayers;
        if (layerEnd <= layerBegin) {
            err = "empty layer range";
            return false;
        }

        releaseAll(R);
        R.layerBase = layerBegin;
        R.layerEnd = layerEnd;
        R.modelLayers = modelLayers;
        R.isFirstStage = layerBegin == 0;
        R.isLastStage = layerEnd == modelLayers;
        R.nLayers = layerEnd - layerBegin;
        R.hidden = cfg.hiddenSize;
        R.nHeads = cfg.numAttentionHeads;
        R.nKVHeads = cfg.numKVHeads;
        R.vocab = cfg.vocabSize;
        R.rmsEps = cfg.layerNormEpsilon > 0.0f ? cfg.layerNormEpsilon : kDefaultRmsEps;
        R.postEps = cfg.postNormEpsilon > 0.0f ? cfg.postNormEpsilon : kDefaultPostEps;
        R.softcap = cfg.finalLogitSoftcapping;
        R.logitScale = cfg.outputMultiplier > 0.0f ? cfg.outputMultiplier : 1.0f;
        R.ropeDim = cfg.headDim;
        R.ropeThetaSwa = cfg.ropeTheta;
        R.attnScale = 1.0f / std::sqrt(static_cast<float>(cfg.headDim));
        R.maxSeqLen = maxSeqLen != 0 ? maxSeqLen : cfg.maxSeqLen;
        if (R.maxSeqLen == 0) {
            err = "no context window";
            return false;
        }
        R.localWindow = cfg.slidingWindow;
        R.localRing = R.localWindow != 0 ? R.localWindow + Resident::mMax - 1u
                                         : R.maxSeqLen;
        R.nKvSlots = 0;
        R.layerSlotRows.resize(R.nLayers);
        R.layerSlotOffset.resize(R.nLayers);
        {
            uint64_t totalRows = 0;
            for (uint32_t l = 0; l < R.nLayers; ++l) {
                const bool swa = l < cfg.swaPattern.size() && cfg.swaPattern[l] != 0;
                R.layerSlotRows[l] = swa ? R.localRing : R.maxSeqLen;
                R.layerSlotOffset[l] = static_cast<uint32_t>(totalRows);
                totalRows += R.layerSlotRows[l];
            }
            R.nKvSlots = static_cast<uint32_t>(totalRows);
        }
        R.headDimMax = cfg.headDim;

        cudaStream_t st = nullptr;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess) {
            R.stream = static_cast<void *>(st);
        } else {
            cudaGetLastError();
            st = nullptr;
            R.stream = nullptr;
        }

        R.blocks.resize(R.nLayers);

        // ---- K/V cache, f16: local layers keep a window+chunk ring, global
        // layers keep the full granted window ----
        const size_t rowBytes =
                static_cast<size_t>(R.nKVHeads) * R.headDimMax * sizeof(__half);
        const size_t totalBytes = rowBytes * R.nKvSlots;
        void *kvK = nullptr;
        void *kvV = nullptr;
        if (cudaMalloc(&kvK, totalBytes) != cudaSuccess ||
            cudaMalloc(&kvV, totalBytes) != cudaSuccess) {
            cudaGetLastError();
            if (kvK != nullptr) cudaFree(kvK);
            if (kvV != nullptr) cudaFree(kvV);
            releaseAll(R);
            err = "K/V cache of " + std::to_string(totalBytes >> 20) +
                  " MiB per tensor does not fit in device memory";
            return false;
        }
        cudaMemsetAsync(kvK, 0, totalBytes, st);
        cudaMemsetAsync(kvV, 0, totalBytes, st);
        R.kvK = kvK;
        R.kvV = kvV;
        R.bytes += totalBytes * 2;

        Uploader U;
        U.R = &R;
        R.ffn = layers[0].ffnGate.rows;

        // ---- RoPE tables: local blocks use theta 500k; global blocks are NoPE
        // (identity cos=1 / sin=0). ----
        {
            const uint32_t pairs = R.ropeDim / 2u;
            std::vector<float> ones(static_cast<size_t>(pairs) * R.maxSeqLen, 1.0f);
            std::vector<float> zeros(static_cast<size_t>(pairs) * R.maxSeqLen, 0.0f);
            R.cosFull = static_cast<float *>(
                    U.up(ones.data(), ones.size() * sizeof(float), "rope cos (NoPE)"));
            R.sinFull = static_cast<float *>(
                    U.up(zeros.data(), zeros.size() * sizeof(float), "rope sin (NoPE)"));
            std::vector<float> c(static_cast<size_t>(pairs) * R.maxSeqLen);
            std::vector<float> s(static_cast<size_t>(pairs) * R.maxSeqLen);
            for (uint32_t j = 0; j < pairs; ++j) {
                const double freq =
                        std::pow(static_cast<double>(R.ropeThetaSwa),
                                 -2.0 * static_cast<double>(j) /
                                         static_cast<double>(R.ropeDim));
                for (uint32_t p = 0; p < R.maxSeqLen; ++p) {
                    const double a = static_cast<double>(p) * freq;
                    c[static_cast<size_t>(p) * pairs + j] =
                            static_cast<float>(std::cos(a));
                    s[static_cast<size_t>(p) * pairs + j] =
                            static_cast<float>(std::sin(a));
                }
            }
            R.cosSwa = static_cast<float *>(
                    U.up(c.data(), c.size() * sizeof(float), "rope cos (local)"));
            R.sinSwa = static_cast<float *>(
                    U.up(s.data(), s.size() * sizeof(float), "rope sin (local)"));
        }

        // ---- per-token scratch ----
        {
            auto allocF = [&](float *&p, size_t n, const char *what) {
                p = nullptr;
                if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
                    cudaGetLastError();
                    U.failed = true;
                    U.why = std::string("scratch allocation failed: ") + what;
                    return;
                }
                R.bytes += n * sizeof(float);
            };
            const size_t attnRow = std::max<size_t>(
                    R.hidden, static_cast<size_t>(R.nHeads) * R.headDimMax);
            allocF(R.dHidden, R.hidden, "hidden");
            allocF(R.dNorm, R.hidden, "norm");
            allocF(R.dQ, static_cast<size_t>(R.nHeads) * R.headDimMax, "q");
            allocF(R.dK, static_cast<size_t>(R.nKVHeads) * R.headDimMax, "k");
            allocF(R.dV, static_cast<size_t>(R.nKVHeads) * R.headDimMax, "v");
            allocF(R.dBranch, R.hidden, "branch");
            allocF(R.dGate, R.ffn, "gate");
            allocF(R.dUp, R.ffn, "up");
            allocF(R.dLogits, R.vocab, "logits");
            allocF(R.dLogitsBatch, 8u * static_cast<size_t>(R.vocab), "logits batch");
            allocF(R.dAttnOut, attnRow, "attn out");
            allocF(R.dAttnGate, attnRow, "attn gate");
            allocF(R.dAttnPart,
                   static_cast<size_t>(R.nHeads) * kMuseSplitChunks * (R.headDimMax + 2u),
                   "attn partials");
            const size_t M = Resident::mMax;
            allocF(R.bHidden, M * R.hidden, "chunk hidden");
            allocF(R.bNorm, M * R.hidden, "chunk norm");
            allocF(R.bBranch, M * R.hidden, "chunk branch");
            allocF(R.bAttnOut, M * attnRow, "chunk attn out");
            allocF(R.bAttnGate, M * attnRow, "chunk attn gate");
            allocF(R.bQ, M * R.nHeads * R.headDimMax, "chunk q");
            allocF(R.bQGate, M * 2u * R.nHeads * R.headDimMax, "chunk q+gate");
            if (cudaMalloc(&R.bNormF16,
                           static_cast<size_t>(Resident::mMax) * R.hidden *
                                   sizeof(__half)) != cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: norm fp16";
            }
            R.bytes += static_cast<size_t>(Resident::mMax) * R.hidden * sizeof(__half);
            allocF(R.bK, M * R.nKVHeads * R.headDimMax, "chunk k");
            allocF(R.bV, M * R.nKVHeads * R.headDimMax, "chunk v");
            allocF(R.bKV, M * 2u * R.nKVHeads * R.headDimMax, "chunk k+v");
            allocF(R.bGate, M * R.ffn, "chunk gate");
            allocF(R.bUp, M * R.ffn, "chunk up");
            allocF(R.bGateUp, M * 2u * R.ffn, "chunk gate+up");
            const size_t q81Bytes = std::max(
                    {static_cast<size_t>(::tinycoder::gpu::int8GemvQuantRowBytes(R.hidden)),
                     static_cast<size_t>(::tinycoder::gpu::int8GemvQuantRowBytes(R.ffn)),
                     static_cast<size_t>(::tinycoder::gpu::int8GemvQuantRowBytes(
                             static_cast<uint32_t>(attnRow)))});
            if (cudaMalloc(&R.dQ81, q81Bytes) != cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: q8_1";
            }
            R.bytes += q81Bytes;
            const size_t prefillQ8Cols = std::max(R.hidden, R.ffn);
            const size_t prefillQ8Bytes =
                    static_cast<size_t>(Resident::mMax) *
                    ((prefillQ8Cols / 128u) * 144u);
            if (cudaMalloc(&R.bActQ8, prefillQ8Bytes) != cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: prefill Q8_1";
            }
            R.bytes += prefillQ8Bytes;
            if (cudaMalloc(&R.dPos, sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: pos";
            }
            R.bytes += sizeof(uint32_t);
            if (cudaMalloc(&R.dToken, sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&R.dTokens, static_cast<size_t>(Resident::mMax) * sizeof(int32_t)) !=
                        cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: token ids";
            }
            R.bytes += sizeof(int32_t) + static_cast<size_t>(Resident::mMax) * sizeof(int32_t);

            const size_t qLen = static_cast<size_t>(R.nHeads) * R.headDimMax;
            const size_t q16Bytes = static_cast<size_t>(Resident::mMax) * qLen *
                                    sizeof(__half);
            const size_t scoreElems =
                    static_cast<size_t>(R.nHeads) * Resident::mMax * Resident::mMax;
            const size_t scoresBytes = scoreElems * sizeof(float);
            const size_t p16Bytes = scoreElems * sizeof(__half);
            if (cudaMalloc(&R.attnQ16, q16Bytes) != cudaSuccess ||
                cudaMalloc(&R.attnScores, scoresBytes) != cudaSuccess ||
                cudaMalloc(&R.attnP16, p16Bytes) != cudaSuccess) {
                cudaGetLastError();
                U.failed = true;
                U.why = "scratch allocation failed: prefill attention";
            }
            R.bytes += q16Bytes + scoresBytes + p16Bytes;
            if (!U.failed) {
                cublasHandle_t h = nullptr;
                if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
                    cudaGetLastError();
                    U.failed = true;
                    U.why = "cublas handle creation failed";
                } else {
                    R.cublasHandle = h;
                }
            }
        }
        if (U.failed) {
            err = U.why;
            releaseAll(R);
            return false;
        }

        // ---- per-block weights ----
        for (uint32_t l = 0; l < R.nLayers && !U.failed; ++l) {
            const uint32_t layer = R.layerBase + l;
            const auto &w = layers[layer];
            auto &b = R.blocks[l];
            b.headDim = cfg.headDim;
            b.swa = layer < cfg.swaPattern.size() && cfg.swaPattern[layer];
            b.attnRows = w.attnQ.rows;
            b.kvRows = w.attnK.rows;
            const std::string p = "blk." + std::to_string(layer) + ".";
            if (!U.qmPair(w.attnQ, w.attnGate, (p + "attn_q+gate").c_str(),
                          b.attnQ, b.attnGate)) {
                U.failed = false;
                U.why.clear();
                b.attnQ = U.qm(w.attnQ, (p + "attn_q").c_str());
                b.attnGate = U.qm(w.attnGate, (p + "attn_gate").c_str());
            } else {
                b.qGateShared = true;
            }
            if (!U.qmPair(w.attnK, w.attnV, (p + "attn_k+v").c_str(),
                          b.attnK, b.attnV)) {
                U.failed = false;
                U.why.clear();
                b.attnK = U.qm(w.attnK, (p + "attn_k").c_str());
                b.attnV = U.qm(w.attnV, (p + "attn_v").c_str());
            } else {
                b.kvShared = true;
            }
            b.attnO = U.qm(w.attnO, (p + "attn_output").c_str());
            if (!U.qmPair(w.ffnGate, w.ffnUp, (p + "ffn_gate+up").c_str(),
                          b.ffnGate, b.ffnUp)) {
                // fall back to separate uploads; the combined prefill path will
                // be skipped because ffnGateUpShared stays false.
                U.failed = false;
                U.why.clear();
                b.ffnGate = U.qm(w.ffnGate, (p + "ffn_gate").c_str());
                b.ffnUp = U.qm(w.ffnUp, (p + "ffn_up").c_str());
            } else {
                b.ffnGateUpShared = true;
            }
            b.ffnDown = U.qm(w.ffnDown, (p + "ffn_down").c_str());
            b.normAttn = U.f32(w.rmsNormAttn, (p + "attn_norm").c_str());
            b.normPostAttn = U.f32(w.postAttnNorm, (p + "post_attention_norm").c_str());
            b.normFfn = U.f32(w.rmsNormFFN, (p + "ffn_norm").c_str());
            b.normPostFfn = U.f32(w.postFFWNorm, (p + "post_ffw_norm").c_str());
            b.qNorm = U.f32(w.attnQNorm, (p + "attn_q_norm").c_str());
            b.kNorm = U.f32(w.attnKNorm, (p + "attn_k_norm").c_str());
        }

        if (!U.failed && R.isLastStage) {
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
        if (!U.failed && R.isLastStage) {
            const QuantizedMatrix &lm = m.debugGetLMHead();
            if (!lm.empty()) {
                R.lmHead = U.qm(lm, "output.weight");
                R.lmHeadType = lm.type;
                R.lmHeadRows = lm.rows;
            } else {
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
        if (!U.failed && R.isFirstStage) {
            const auto &emb = m.debugGetEmbeddings();
            if (!emb.empty() && emb.type == GGML_TYPE_Q4_K && emb.hiddenSize == R.hidden) {
                R.tokenEmbd = U.up(emb.data.data(), emb.data.size(), "token_embd");
                R.tokenEmbdRows = emb.vocabSize;
            }
        }
        if (U.failed) {
            err = U.why;
            releaseAll(R);
            return false;
        }

        // Optional resident fp16 twins of the combined Q+gate projections.
        // The fp16 cuBLAS GEMM measured 11.7% faster than the int8 path for
        // this shape; only use the spare VRAM, leaving a safety margin for
        // cuBLAS workspace and the decode graph.  sm_75 is the reference card;
        // other architectures can opt in with TINYCODER_MUSE_FP16=1.
        if (!U.failed) {
            int dev = 0, major = 0, minor = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            const bool sm75 = (major == 7 && minor == 5);
            const char *fp16Env = std::getenv("TINYCODER_MUSE_FP16");
            const bool fp16Enabled =
                    (fp16Env == nullptr || fp16Env[0] == '\0') ? sm75 : (fp16Env[0] != '0');
            if (fp16Enabled) {
                size_t freeBytes = 0, totalBytes = 0;
                if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
                    cudaGetLastError();
                    freeBytes = 0;
                }
                const size_t reserve = 1024ull * 1024 * 1024;
                uint32_t count = 0;
                for (uint32_t l = 0; l < R.nLayers; ++l) {
                    if (twinBudget != 0 && count >= twinBudget) break;
                    auto &b = R.blocks[l];
                    if (!b.qGateShared || b.attnQ == nullptr) continue;
                    const size_t bytes =
                            static_cast<size_t>(2u) * b.attnRows * R.hidden * sizeof(__half);
                    if (freeBytes < bytes + reserve) break;
                    void *twin = nullptr;
                    if (cudaMalloc(&twin, bytes) != cudaSuccess) {
                        cudaGetLastError();
                        break;
                    }
                    if (!launchDequantQ4KF16(b.attnQ, twin, 2u * b.attnRows, R.hidden, st)) {
                        cudaGetLastError();
                        cudaFree(twin);
                        break;
                    }
                    b.fp16QGate = twin;
                    R.fp16TwinLayers.push_back(R.layerBase + l);
                    R.bytes += bytes;
                    freeBytes -= bytes;
                    ++count;
                }
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr) {
                    std::fprintf(stderr, "[musegpu] fp16 Q+gate twins: %u/%u layers\n", count,
                                 R.nLayers);
                }
            }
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
        const size_t rowBytes =
                static_cast<size_t>(R.nKVHeads) * R.headDimMax * sizeof(__half);
        cudaStream_t st = static_cast<cudaStream_t>(R.stream);
        cudaMemsetAsync(R.kvK, 0, rowBytes * R.nKvSlots, st);
        cudaMemsetAsync(R.kvV, 0, rowBytes * R.nKvSlots, st);
        cudaStreamSynchronize(st);
    }

    size_t deviceBytes(const Resident &R) {
        return R.bytes;
    }

    bool hasBlockWeights(const Resident &R, uint32_t layer) {
        if (layer >= R.blocks.size()) return false;
        const auto &b = R.blocks[layer];
        return b.attnQ != nullptr && b.attnK != nullptr && b.attnV != nullptr &&
               b.attnO != nullptr && b.attnGate != nullptr && b.ffnGate != nullptr &&
               b.ffnUp != nullptr && b.ffnDown != nullptr && b.normAttn != nullptr &&
               b.normFfn != nullptr;
    }

    uint32_t blockAttnRows(const Resident &R, uint32_t layer) {
        return layer < R.blocks.size() ? R.blocks[layer].attnRows : 0u;
    }

    bool allocateDflashTapStage(Resident &R, const uint32_t *layers,
                                uint32_t layerCount, uint32_t rows,
                                std::string &err) {
        if (!R.built) {
            err = "target resident is not built";
            return false;
        }
        if (layers == nullptr || layerCount == 0 || rows == 0 || R.hidden == 0) {
            err = "invalid DFlash tap stage request";
            return false;
        }
        for (uint32_t i = 0; i < layerCount; ++i) {
            if (layers[i] >= R.modelLayers) {
                err = "DFlash tap layer is outside the target";
                return false;
            }
            if (i > 0 && layers[i] <= layers[i - 1]) {
                err = "DFlash tap layers must be ascending";
                return false;
            }
        }
        if (R.dflashTapStage != nullptr) freeDflashTapStage(R);
        const size_t bytes = static_cast<size_t>(rows) * layerCount * R.hidden *
                             sizeof(float);
        size_t freeBytes = 0, totalBytes = 0;
        if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
            cudaGetLastError();
            err = "cudaMemGetInfo failed";
            return false;
        }
        const size_t reserve = 1024ull * 1024 * 1024;
        if (freeBytes < bytes + reserve) {
            err = "not enough free VRAM for the DFlash tap stage";
            return false;
        }
        float *stage = nullptr;
        if (cudaMalloc(&stage, bytes) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash tap stage allocation failed";
            return false;
        }
        R.dflashTapStage = stage;
        R.dflashTapLayers.assign(layers, layers + layerCount);
        R.dflashTapMaxRows = rows;
        R.dflashDeferredRows = 0;
        R.dflashDeferredPos = 0;
        R.bytes += bytes;
        return true;
    }

    void freeDflashTapStage(Resident &R) {
        if (R.dflashTapStage == nullptr) return;
        const size_t bytes = static_cast<size_t>(R.dflashTapMaxRows) *
                             R.dflashTapLayers.size() * R.hidden * sizeof(float);
        cudaFree(R.dflashTapStage);
        R.dflashTapStage = nullptr;
        R.dflashTapLayers.clear();
        R.dflashTapMaxRows = 0;
        R.dflashDeferredRows = 0;
        R.dflashDeferredPos = 0;
        if (R.bytes >= bytes) R.bytes -= bytes;
    }

    void clear(Resident &R) {
        releaseAll(R);
    }

    namespace {

        // Per-stage GPU timing (TINYCODER_MUSE_PROF=1): one cudaEvent at each
        // stage boundary, read once at the end and summed by stage name.
        struct StageProf {
            bool on = std::getenv("TINYCODER_MUSE_PROF") != nullptr;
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
                std::fprintf(stderr, "[museprof] gpu total %.2f ms\n", total);
                for (auto &kv: ms)
                    std::fprintf(stderr, "[museprof] %-22s %7.2f ms  %5.1f%%\n",
                                 kv.first.c_str(), kv.second,
                                 100.0 * kv.second / total);
                for (auto e: ev) cudaEventDestroy(e);
            }
        };

        bool decodeGraphAllowed() {
            return std::getenv("TINYCODER_MUSE_DEBUG") == nullptr &&
                   std::getenv("TINYCODER_MUSE_PROF") == nullptr &&
                   std::getenv("TINYCODER_MUSE_NOGRAPH") == nullptr;
        }

        bool captureDflashTap(Resident &R, const TapSink *tap, uint32_t layer,
                              const float *hidden, uint32_t rows, uint32_t rowBase,
                              cudaStream_t st) {
            if (tap == nullptr || R.dflashTapStage == nullptr) return true;
            const uint32_t n = static_cast<uint32_t>(R.dflashTapLayers.size());
            uint32_t idx = n;
            for (uint32_t i = 0; i < n; ++i) {
                if (R.dflashTapLayers[i] == layer) {
                    idx = i;
                    break;
                }
            }
            if (idx == n) return true;
            if (rowBase + rows > R.dflashTapMaxRows) return false;
            const size_t dstPitch = static_cast<size_t>(n) * R.hidden * sizeof(float);
            float *dst = R.dflashTapStage +
                         (static_cast<size_t>(rowBase) * n + idx) * R.hidden;
            if (cudaMemcpy2DAsync(dst, dstPitch, hidden, R.hidden * sizeof(float),
                                  R.hidden * sizeof(float), rows,
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            return true;
        }

        int runDecodeTokenKernels(Resident &R, const Model &m, uint32_t posArg,
                                  const uint32_t *posDev, cudaStream_t st,
                                  std::string &err, const TapSink *tap,
                                  uint32_t tapRowBase, bool firstStage, bool lastStage) {
            StageProf prof;
            if (std::getenv("TINYCODER_MUSE_NOGRAPH") != nullptr) prof.start(st);
            if (firstStage && R.tokenEmbd != nullptr) {
                prof.mark("embed");
                if (!launchEmbedQ4K(R.tokenEmbd, R.dToken, R.dHidden, 1u, R.hidden,
                                    R.tokenEmbdRows, R.rmsEps, st)) {
                    err = "token embedding launch failed";
                    return -1;
                }
                prof.mark("embed done");
            }
            if (firstStage && !R.mediaRows.empty()) {
                for (size_t mi = 0; mi < R.mediaPositions.size(); ++mi) {
                    if (R.mediaPositions[mi] != static_cast<int32_t>(posArg)) continue;
                    if (cudaMemcpyAsync(R.dHidden,
                                        R.mediaRows.data() + mi * R.hidden,
                                        static_cast<size_t>(R.hidden) * sizeof(float),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
                        cudaGetLastError();
                        err = "media row upload";
                        return -1;
                    }
                    break;
                }
            }
            const auto &lw = m.debugGetLayers();
            for (uint32_t l = 0; l < R.nLayers; ++l) {
                if (!captureDflashTap(R, tap, R.layerBase + l, R.dHidden, 1u, tapRowBase,
                                      st)) {
                    err = "dflash tap capture failed";
                    return -1;
                }
                const DevBlock &b = R.blocks[l];
                const auto &w = lw[R.layerBase + l];
                const uint32_t hd = b.headDim;
                const float *cosT = ropeCos(R, b.swa);
                const float *sinT = ropeSin(R, b.swa);
                const uint32_t rowStride = R.nKVHeads * R.headDimMax;

                if (!launchNormQ81(R.dHidden, b.normAttn, R.dNorm, R.dQ81, R.hidden, 1,
                                   R.rmsEps, st)) {
                    err = "attn norm launch failed";
                    return -1;
                }
                prof.mark("attn norm");
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.attnQ.type), b.attnQ,
                                                  R.dQ81, R.dQ, b.attnRows, R.hidden, st) ||
                    !::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.attnK.type), b.attnK,
                                                  R.dQ81, R.dK, b.kvRows, R.hidden, st) ||
                    !::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.attnV.type), b.attnV,
                                                  R.dQ81, R.dV, b.kvRows, R.hidden, st) ||
                    !::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.attnGate.type),
                                                  b.attnGate, R.dQ81, R.dAttnGate,
                                                  b.attnRows, R.hidden, st)) {
                    err = "q/k/v/gate GEMV refused";
                    return -1;
                }
                prof.mark("qkv gate gemv");
                if (!launchHeadNorm(R.dQ, b.qNorm, R.nHeads, hd, 1, R.rmsEps, st) ||
                    !launchHeadNorm(R.dK, b.kNorm, R.nKVHeads, hd, 1, R.rmsEps, st)) {
                    err = "per-head norm launch failed";
                    return -1;
                }
                prof.mark("headnorm");
                if (!launchRoPEQ(R.dQ, cosT, sinT, R.nHeads, hd, posArg, 1u, st, posDev)) {
                    err = "rope(q) launch failed";
                    return -1;
                }
                const size_t slot = static_cast<size_t>(R.layerSlotOffset[l]) * rowStride;
                const uint32_t ring = R.layerSlotRows[l];
                __half *kvK = static_cast<__half *>(R.kvK) + slot;
                __half *kvV = static_cast<__half *>(R.kvV) + slot;
                if (!launchStoreKV(R.dK, R.dV, kvK, kvV, R.nKVHeads, hd, rowStride, posArg,
                                   1u, cosT, sinT, st, posDev, ring)) {
                    err = "KV store launch failed";
                    return -1;
                }
                prof.mark("rope store");
                if (!launchAttentionSplit(R.dQ, kvK, kvV, R.dAttnOut, R.dAttnPart, R.nHeads,
                                          R.nKVHeads, hd, rowStride, posArg, 1u, R.attnScale,
                                          st, posDev, nullptr)) {
                    err = "attention launch failed";
                    return -1;
                }
                prof.mark("attention");
                if (!launchSigmoidMulQ81(R.dAttnOut, R.dAttnGate, R.dQ81, b.attnRows,
                                         (b.attnRows + 511u) & ~511u, st)) {
                    err = "attention gate launch failed";
                    return -1;
                }
                prof.mark("attention gate");
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.attnO.type), b.attnO,
                                                  R.dQ81, R.dBranch, R.hidden, b.attnRows,
                                                  st)) {
                    err = "attn_o GEMV refused";
                    return -1;
                }
                prof.mark("attnO gemv");
                if (!launchPostNormAdd(R.dHidden, R.dBranch, b.normPostAttn, R.hidden, 1,
                                       R.postEps, st)) {
                    err = "post-attention add failed";
                    return -1;
                }
                prof.mark("post-attn add");
                if (!launchNormQ81(R.dHidden, b.normFfn, R.dNorm, R.dQ81, R.hidden, 1,
                                   R.rmsEps, st)) {
                    err = "ffn norm launch failed";
                    return -1;
                }
                prof.mark("ffn norm");
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.ffnGate.type),
                                                  b.ffnGate, R.dQ81, R.dGate, R.ffn,
                                                  R.hidden, st) ||
                    !::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.ffnUp.type), b.ffnUp,
                                                  R.dQ81, R.dUp, R.ffn, R.hidden, st)) {
                    err = "ffn gate/up GEMV refused";
                    return -1;
                }
                prof.mark("ffn gate/up");
                if (!launchSiluMulQ81(R.dGate, R.dUp, R.dQ81, R.ffn,
                                      (R.ffn + 511u) & ~511u, st)) {
                    err = "silu-mul launch failed";
                    return -1;
                }
                prof.mark("silu");
                if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(w.ffnDown.type),
                                                  b.ffnDown, R.dQ81, R.dBranch, R.hidden,
                                                  R.ffn, st)) {
                    err = "ffn down GEMV refused";
                    return -1;
                }
                prof.mark("ffn down");
                if (!launchPostNormAdd(R.dHidden, R.dBranch, b.normPostFfn, R.hidden, 1,
                                       R.postEps, st)) {
                    err = "post-ffn add failed";
                    return -1;
                }
                prof.mark("post-ffn add");
            }
            if (!lastStage) return 1;
            if (!launchNormQ81(R.dHidden, R.finalNorm, R.dNorm, R.dQ81, R.hidden, 1,
                               R.rmsEps, st)) {
                err = "final norm launch failed";
                return -1;
            }
            prof.mark("final norm");
            if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(R.lmHeadType), R.lmHead,
                                              R.dQ81, R.dLogits, R.lmHeadRows, R.hidden,
                                              st)) {
                err = "LM head GEMV refused";
                return -1;
            }
            prof.mark("lm head");
            if (R.logitScale != 1.0f &&
                !launchScale(R.dLogits, R.vocab, R.logitScale, st)) {
                err = "logit scale launch failed";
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
                     uint32_t pos, bool allLogits, float *logits, std::string &err,
                     const TapSink *tap, bool firstStage, bool lastStage,
                     const float *hiddenIn) {
        if (!R.built) {
            err = "resident state not built";
            return 0;
        }
        cudaStream_t st = static_cast<cudaStream_t>(R.stream);
        const bool tapCapturing = tap != nullptr && R.dflashTapStage != nullptr;
        const bool tapDeferred = tapCapturing && (allLogits || tap->captureOnly);
        std::vector<float> embRow;

        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t p = pos + t;
            const uint32_t tapRowBase = tapDeferred ? t : 0u;
            if (p >= R.maxSeqLen) {
                err = "position beyond the granted window";
                return -1;
            }
            if (firstStage && R.tokenEmbd != nullptr) {
                if (cudaMemcpyAsync(R.dToken, &tokens[t], sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess) {
                    cudaGetLastError();
                    err = "token upload failed";
                    return -1;
                }
            } else if (firstStage) {
                embRow = m.debugGetEmbedding(tokens[t]);
                if (embRow.size() != R.hidden) {
                    err = "embedding row missing for token " +
                          std::to_string(tokens[t]);
                    return -1;
                }
                scaleEmbedding(embRow, R.rmsEps);
                if (cudaMemcpyAsync(R.dHidden, embRow.data(), R.hidden * sizeof(float),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess) {
                    cudaGetLastError();
                    err = "embedding upload failed";
                    return -1;
                }
            } else if (hiddenIn != nullptr) {
                if (cudaMemcpyAsync(R.dHidden, hiddenIn, R.hidden * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    cudaGetLastError();
                    err = "hidden handoff upload failed";
                    return -1;
                }
            }
            if (cudaMemcpyAsync(R.dPos, &p, sizeof(uint32_t), cudaMemcpyHostToDevice, st) !=
                cudaSuccess) {
                cudaGetLastError();
                err = "position upload failed";
                return -1;
            }

            const bool wantGraph =
                    (n == 1u) && !allLogits && firstStage && lastStage &&
                    decodeGraphAllowed() && R.stream != nullptr && tap == nullptr;
            if (wantGraph) {
                if (!R.decodeGraphTried) {
                    R.decodeGraphTried = true;
                    const uint32_t maxCols =
                            std::max({R.hidden, R.ffn,
                                      static_cast<uint32_t>(R.nHeads * R.headDimMax)});
                    ::tinycoder::gpu::int8GemvReserve(maxCols, 1u);
                    cudaStreamSynchronize(st);
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) ==
                        cudaSuccess) {
                        std::string berr;
                        const int brc =
                                runDecodeTokenKernels(R, m, 0u, R.dPos, st, berr,
                                                      nullptr, 0u, firstStage, lastStage);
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
                        if (runDecodeTokenKernels(R, m, p, nullptr, st, err, tap,
                                                  tapRowBase, firstStage, lastStage) != 1)
                            return -1;
                    }
                } else if (runDecodeTokenKernels(R, m, p, nullptr, st, err, tap,
                                                 tapRowBase, firstStage, lastStage) != 1) {
                    return -1;
                }
            } else if (runDecodeTokenKernels(R, m, p, nullptr, st, err, tap,
                                             tapRowBase, firstStage, lastStage) != 1) {
                return -1;
            }

            if (lastStage && (allLogits || t + 1u == n))
                cudaMemcpyAsync(logits + (allLogits ? static_cast<size_t>(t) * R.vocab : 0u),
                                R.dLogits, static_cast<size_t>(R.vocab) * sizeof(float),
                                cudaMemcpyDeviceToHost, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                cudaGetLastError();
                err = "token stream failed";
                return -1;
            }
            if (tapCapturing && !tapDeferred && tap->fn != nullptr &&
                !tap->fn(tap->ctx, R.dflashTapStage, 1u, p, R.hidden, st)) {
                err = "dflash tap sink failed";
                return -1;
            }
        }
        if (tapCapturing && tapDeferred) {
            R.dflashDeferredRows = n;
            R.dflashDeferredPos = pos;
        }
        return 1;
    }

    int enqueuePrefill(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                       uint32_t pos, float *logitsLast, std::string &err,
                       bool allLogits, float *logitsAll, const TapSink *tap,
                       bool firstStage, bool lastStage, const float *hiddenIn) {
        if (!R.built) {
            err = "resident state not built";
            return 0;
        }
        cudaStream_t st = static_cast<cudaStream_t>(R.stream);
        const bool tapCapturing = tap != nullptr && R.dflashTapStage != nullptr;
        const bool tapDeferred = tapCapturing && (allLogits || tap->captureOnly);
        StageProf prof;
        prof.start(st);
        uint32_t done = 0;
        uint32_t lastChunkRows = 0;
        // Allocated only by the host-embedding fallback; the normal GPU path
        // should not pay for a 13.6 MB zero-initialised vector per prefill.
        std::vector<float> host;
        std::vector<int32_t> hostIds(Resident::mMax);

        while (done < n) {
            static const uint32_t chunkCap = [] {
                const char *e = std::getenv("TINYCODER_MUSE_CHUNK");
                const uint32_t v = e != nullptr ? static_cast<uint32_t>(std::atoi(e)) : 0u;
                return (v >= 128u && v <= Resident::mMax) ? v : Resident::mMax;
            }();
            uint32_t m32 = 0;
            if (allLogits) {
                m32 = std::min<uint32_t>(8u, n - done);
            } else {
                m32 = std::min<uint32_t>(chunkCap, ((n - done) / 128u) * 128u);
                if (m32 < 128u) break;
            }
            if (m32 == 0) break;
            const uint32_t p0 = pos + done;
            const uint32_t tapRowBase = tapDeferred ? done : 0u;
            const bool prequant = m32 >= 128u && (m32 & 127u) == 0u &&
                                  R.bActQ8 != nullptr;

            if (!firstStage) {
                if (hiddenIn != nullptr) {
                    if (cudaMemcpyAsync(R.bHidden, hiddenIn,
                                        static_cast<size_t>(m32) * R.hidden * 4,
                                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                        cudaGetLastError();
                        return err = "hidden handoff upload", -1;
                    }
                }
            } else if (R.tokenEmbd != nullptr) {
                for (uint32_t i = 0; i < m32; ++i) hostIds[i] = tokens[done + i];
                if (cudaMemcpyAsync(R.dTokens, hostIds.data(), m32 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess) {
                    cudaGetLastError();
                    return err = "token id upload", -1;
                }
                if (!launchEmbedQ4K(R.tokenEmbd, R.dTokens, R.bHidden, m32, R.hidden,
                                    R.tokenEmbdRows, R.rmsEps, st))
                    return err = "token embedding", -1;
            } else {
                if (host.empty())
                    host.resize(static_cast<size_t>(Resident::mMax) * R.hidden);
                for (uint32_t i = 0; i < m32; ++i) {
                    auto row = m.debugGetEmbedding(tokens[done + i]);
                    if (row.size() != R.hidden) {
                        err = "embedding row missing";
                        return -1;
                    }
                    scaleEmbedding(row, R.rmsEps);
                    std::memcpy(host.data() + static_cast<size_t>(i) * R.hidden,
                                row.data(), R.hidden * sizeof(float));
                }
                cudaMemcpyAsync(R.bHidden, host.data(),
                                static_cast<size_t>(m32) * R.hidden * 4,
                                cudaMemcpyHostToDevice, st);
            }
            if (!R.mediaRows.empty()) {
                for (size_t mi = 0; mi < R.mediaPositions.size(); ++mi) {
                    const uint32_t mp = static_cast<uint32_t>(R.mediaPositions[mi]);
                    if (mp < p0 || mp >= p0 + m32) continue;
                    if (cudaMemcpyAsync(R.bHidden + static_cast<size_t>(mp - p0) * R.hidden,
                                        R.mediaRows.data() + mi * R.hidden,
                                        static_cast<size_t>(R.hidden) * sizeof(float),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
                        cudaGetLastError();
                        err = "media row upload";
                        return -1;
                    }
                }
            }
            cudaMemcpyAsync(R.dPos, &p0, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            prof.mark("embed");

            const auto &lw = m.debugGetLayers();
            for (uint32_t l = 0; l < R.nLayers; ++l) {
                if (!captureDflashTap(R, tap, R.layerBase + l, R.bHidden, m32,
                                      tapRowBase, st)) {
                    err = "dflash tap capture failed";
                    return -1;
                }
                const DevBlock &b = R.blocks[l];
                const auto &w = lw[R.layerBase + l];
                const uint32_t hd = b.headDim;
                const float *cosT = ropeCos(R, b.swa);
                const float *sinT = ropeSin(R, b.swa);
                const uint32_t rowStride = R.nKVHeads * R.headDimMax;

                const bool attnCanQ8 =
                        prequant && w.attnQ.type == 12 && w.attnK.type == 12 &&
                        w.attnV.type == 12 && w.attnGate.type == 12;
                const bool qGateCombinedEligible =
                        attnCanQ8 && b.qGateShared && R.bQGate != nullptr &&
                        p0 == 0u && m32 >= 256u && hd == 128u &&
                        R.attnQ16 != nullptr && R.attnScores != nullptr &&
                        R.attnP16 != nullptr && R.cublasHandle != nullptr;
                const bool useFp16Activation =
                        qGateCombinedEligible && b.fp16QGate != nullptr &&
                        R.bNormF16 != nullptr;
                bool attnNormQ8 = false;
                bool qGateFp16Ready = false;
                if (attnCanQ8 &&
                    launchNormQ8Ds4(
                            R.bHidden, b.normAttn, R.bActQ8, m32, R.hidden,
                            R.rmsEps, st,
                            useFp16Activation ? R.bNormF16 : nullptr)) {
                    attnNormQ8 = true;
                    qGateFp16Ready = useFp16Activation;
                } else if (!launchNormQ81(R.bHidden, b.normAttn, R.bNorm, nullptr,
                                          R.hidden, m32, R.rmsEps, st)) {
                    return err = "attn norm", -1;
                }
                prof.mark("attn norm");
                bool qkvDone = false;
                bool qGateCombined = false;
                if (attnCanQ8) {
                    bool yqReady = attnNormQ8;
                    if (!yqReady)
                        yqReady = ::tinycoder::gpu::int8QuantizeActivations(
                                12, R.bNorm, R.bActQ8, m32, R.hidden,
                                static_cast<void *>(st));
                    if (yqReady) {
                        const uint32_t blocks = R.hidden / 256u;
                        // K and V are contiguous when the upload paired them; the
                        // combined GEMM is faster and its 1 MB output is split by
                        // two device-to-device 2D copies.
                        auto runKV = [&]() -> bool {
                            if (b.kvShared && R.bKV != nullptr) {
                                if (!::tinycoder::gpu::int8GemmQ8TileX(
                                            12, b.attnK, R.bActQ8, R.bKV, m32,
                                            2u * b.kvRows, R.hidden, blocks, 64,
                                            static_cast<void *>(st)))
                                    return false;
                                const size_t kvBytes =
                                        static_cast<size_t>(b.kvRows) * sizeof(float);
                                if (cudaMemcpy2DAsync(
                                            R.bK, kvBytes, R.bKV, 2u * kvBytes, kvBytes,
                                            m32, cudaMemcpyDeviceToDevice, st) !=
                                            cudaSuccess ||
                                    cudaMemcpy2DAsync(
                                            R.bV, kvBytes, R.bKV + b.kvRows,
                                            2u * kvBytes, kvBytes, m32,
                                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                                    cudaGetLastError();
                                    return false;
                                }
                                return true;
                            }
                            return ::tinycoder::gpu::int8GemmQ8TileX(
                                           12, b.attnK, R.bActQ8, R.bK, m32, b.kvRows,
                                           R.hidden, blocks, 64, static_cast<void *>(st)) &&
                                   ::tinycoder::gpu::int8GemmQ8TileX(
                                           12, b.attnV, R.bActQ8, R.bV, m32, b.kvRows,
                                           R.hidden, blocks, 64, static_cast<void *>(st));
                        };
                        const bool wantQGateCombined =
                                attnNormQ8 && qGateCombinedEligible;
                        if (wantQGateCombined) {
                            if (qGateFp16Ready && b.fp16QGate != nullptr &&
                                R.bNormF16 != nullptr) {
                                cublasHandle_t h =
                                        static_cast<cublasHandle_t>(R.cublasHandle);
                                if (cublasSetStream(h, st) == CUBLAS_STATUS_SUCCESS) {
                                    const float alpha = 1.0f, beta = 0.0f;
                                    qGateCombined =
                                            cublasGemmEx(
                                                    h, CUBLAS_OP_T, CUBLAS_OP_N,
                                                    static_cast<int>(2u * b.attnRows),
                                                    static_cast<int>(m32),
                                                    static_cast<int>(R.hidden), &alpha,
                                                    b.fp16QGate, CUDA_R_16F,
                                                    static_cast<int>(R.hidden),
                                                    R.bNormF16, CUDA_R_16F,
                                                    static_cast<int>(R.hidden), &beta,
                                                    R.bQGate, CUDA_R_32F,
                                                    static_cast<int>(2u * b.attnRows),
                                                    CUDA_R_32F,
                                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP) ==
                                            CUBLAS_STATUS_SUCCESS;
                                }
                            }
                            if (!qGateCombined) {
                                qGateCombined =
                                        ::tinycoder::gpu::int8GemmQ8TileX(
                                                12, b.attnQ, R.bActQ8, R.bQGate, m32,
                                                2u * b.attnRows, R.hidden, blocks, 128,
                                                static_cast<void *>(st));
                            }
                            if (qGateCombined) qkvDone = runKV();
                        }
                        if (!qGateCombined) {
                            qkvDone =
                                    ::tinycoder::gpu::int8GemmQ8TileX(
                                            12, b.attnQ, R.bActQ8, R.bQ, m32,
                                            b.attnRows, R.hidden, blocks, 128,
                                            static_cast<void *>(st)) &&
                                    ::tinycoder::gpu::int8GemmQ8TileX(
                                            12, b.attnGate, R.bActQ8, R.bAttnGate, m32,
                                            b.attnRows, R.hidden, blocks, 128,
                                            static_cast<void *>(st)) &&
                                    runKV();
                        }
                    }
                }
                if (!qkvDone) {
                    if (attnNormQ8) return err = "q/k/v/gate GEMM", -1;
                    if (!gemm(w.attnQ, b.attnQ, R.bNorm, R.bQ, m32, b.attnRows,
                              R.hidden, st) ||
                        !gemm(w.attnK, b.attnK, R.bNorm, R.bK, m32, b.kvRows,
                              R.hidden, st) ||
                        !gemm(w.attnV, b.attnV, R.bNorm, R.bV, m32, b.kvRows,
                              R.hidden, st) ||
                        !gemm(w.attnGate, b.attnGate, R.bNorm, R.bAttnGate, m32,
                              b.attnRows, R.hidden, st))
                        return err = "q/k/v/gate GEMM", -1;
                }
                prof.mark("qkv gate gemm");
                float *qBuf = qGateCombined ? R.bQGate : R.bQ;
                const uint32_t qStrideArg = qGateCombined ? 2u * b.attnRows : 0u;
                if (!launchHeadNorm(qBuf, b.qNorm, R.nHeads, hd, m32, R.rmsEps, st,
                                    qStrideArg) ||
                    !launchHeadNorm(R.bK, b.kNorm, R.nKVHeads, hd, m32, R.rmsEps, st))
                    return err = "per-head norm", -1;
                prof.mark("headnorm");
                if (!launchRoPEQ(qBuf, cosT, sinT, R.nHeads, hd, p0, m32, st, nullptr,
                                 qStrideArg))
                    return err = "rope(q)", -1;
                const size_t slot = static_cast<size_t>(R.layerSlotOffset[l]) * rowStride;
                const uint32_t ring = R.layerSlotRows[l];
                __half *kvK = static_cast<__half *>(R.kvK) + slot;
                __half *kvV = static_cast<__half *>(R.kvV) + slot;
                if (!launchStoreKV(R.bK, R.bV, kvK, kvV, R.nKVHeads, hd, rowStride, p0,
                                   m32, cosT, sinT, st, nullptr, ring))
                    return err = "KV store", -1;
                prof.mark("rope store");
                bool attnDone = false;
                if (p0 == 0u && m32 >= 256u && hd == 128u &&
                    R.attnScores != nullptr && R.cublasHandle != nullptr) {
                    attnDone = launchAttentionGemm(
                            qBuf, kvK, kvV, R.bAttnOut, R.attnQ16, R.attnScores,
                            R.attnP16, R.cublasHandle, R.nHeads, R.nKVHeads, hd,
                            rowStride, m32, R.attnScale, st, qStrideArg, b.swa,
                            R.localWindow);
                }
                if (!attnDone) {
                    if (qGateCombined) return err = "attention", -1;
                    if (!launchAttention(R.bQ, kvK, kvV, R.bAttnOut, R.nHeads,
                                         R.nKVHeads, hd, rowStride, p0, m32,
                                         R.attnScale, st, b.swa, R.localWindow, ring))
                        return err = "attention", -1;
                }
                prof.mark("attention");
                const float *gateBuf =
                        qGateCombined ? R.bQGate + b.attnRows : R.bAttnGate;
                const uint32_t gateStride = qGateCombined ? 2u * b.attnRows : 0u;
                const bool fusedGate =
                        prequant && w.attnO.type == 12 && R.bActQ8 != nullptr &&
                        ::tinycoder::gpu::int8QuantizeSigmoidActivations(
                                R.bAttnOut, gateBuf, R.bActQ8, m32, b.attnRows,
                                gateStride, static_cast<void *>(st));
                if (!fusedGate) {
                    if (qGateCombined) return err = "attention gate", -1;
                    if (!launchSigmoidMul(R.bAttnOut, R.bAttnGate, m32 * b.attnRows, st))
                        return err = "attention gate", -1;
                }
                prof.mark("attention gate");
                if (fusedGate) {
                    if (!::tinycoder::gpu::int8GemmQ8(
                                12, b.attnO, R.bActQ8, R.bBranch, m32, R.hidden,
                                b.attnRows, b.attnRows / 256u, static_cast<void *>(st)))
                        return err = "attn_o GEMM", -1;
                } else {
                    if (!gemm(w.attnO, b.attnO, R.bAttnOut, R.bBranch, m32, R.hidden,
                              b.attnRows, st))
                        return err = "attn_o GEMM", -1;
                }
                prof.mark("attnO gemm");
                if (!launchPostNormAdd(R.bHidden, R.bBranch, b.normPostAttn, R.hidden, m32,
                                       R.postEps, st))
                    return err = "post-attention add", -1;
                prof.mark("post-attn add");
                const bool ffnCanQ8 =
                        prequant && w.ffnGate.type == 12 && w.ffnUp.type == 12;
                bool ffnNormQ8 = false;
                if (ffnCanQ8 &&
                    launchNormQ8Ds4(
                            R.bHidden, b.normFfn, R.bActQ8, m32, R.hidden,
                            R.rmsEps, st)) {
                    ffnNormQ8 = true;
                } else if (!launchNormQ81(R.bHidden, b.normFfn, R.bNorm, nullptr,
                                          R.hidden, m32, R.rmsEps, st)) {
                    return err = "ffn norm", -1;
                }
                prof.mark("ffn norm");
                bool ffnCombined = false;
                bool ffnDone = false;
                if (ffnCanQ8) {
                    bool yqReady = ffnNormQ8;
                    if (!yqReady)
                        yqReady = ::tinycoder::gpu::int8QuantizeActivations(
                                12, R.bNorm, R.bActQ8, m32, R.hidden,
                                static_cast<void *>(st));
                    if (yqReady) {
                        const uint32_t blocks = R.hidden / 256u;
                        if (b.ffnGateUpShared && R.bGateUp != nullptr) {
                            // Gate and up were uploaded consecutively; one 2*ffn
                            // GEMM is ~2.3% faster than two separate calls.
                            ffnCombined = ::tinycoder::gpu::int8GemmQ8(
                                    12, b.ffnGate, R.bActQ8, R.bGateUp, m32,
                                    2u * R.ffn, R.hidden, blocks,
                                    static_cast<void *>(st));
                            ffnDone = ffnCombined;
                        }
                        if (!ffnDone) {
                            ffnDone =
                                    ::tinycoder::gpu::int8GemmQ8(
                                            12, b.ffnGate, R.bActQ8, R.bGate, m32, R.ffn,
                                            R.hidden, blocks, static_cast<void *>(st)) &&
                                    ::tinycoder::gpu::int8GemmQ8(
                                            12, b.ffnUp, R.bActQ8, R.bUp, m32, R.ffn,
                                            R.hidden, blocks, static_cast<void *>(st));
                        }
                    }
                }
                if (!ffnDone) {
                    if (ffnNormQ8) return err = "ffn gate/up GEMM", -1;
                    if (!gemm(w.ffnGate, b.ffnGate, R.bNorm, R.bGate, m32, R.ffn,
                              R.hidden, st) ||
                        !gemm(w.ffnUp, b.ffnUp, R.bNorm, R.bUp, m32, R.ffn, R.hidden,
                              st))
                        return err = "ffn gate/up GEMM", -1;
                }
                prof.mark("ffn gate/up");
                bool fusedSilu = false;
                if (prequant && w.ffnDown.type == 12 && R.bActQ8 != nullptr) {
                    const float *gate = ffnCombined ? R.bGateUp : R.bGate;
                    const float *up = ffnCombined ? R.bGateUp + R.ffn : R.bUp;
                    const uint32_t rs = ffnCombined ? 2u * R.ffn : R.ffn;
                    fusedSilu = ::tinycoder::gpu::int8QuantizeSiluActivations(
                            gate, up, R.bActQ8, m32, R.ffn, rs,
                            static_cast<void *>(st));
                    if (!fusedSilu && ffnCombined)
                        return err = "silu quantize", -1;
                }
                if (!fusedSilu) {
                    if (!launchSiluMul(R.bGate, R.bUp, m32 * R.ffn, st))
                        return err = "silu-mul", -1;
                }
                prof.mark("silu");
                if (fusedSilu) {
                    if (!::tinycoder::gpu::int8GemmQ8(
                                12, b.ffnDown, R.bActQ8, R.bBranch, m32, R.hidden,
                                R.ffn, R.ffn / 256u, static_cast<void *>(st)))
                        return err = "ffn down GEMM", -1;
                } else {
                    if (!gemm(w.ffnDown, b.ffnDown, R.bGate, R.bBranch, m32, R.hidden,
                              R.ffn, st))
                        return err = "ffn down GEMM", -1;
                }
                prof.mark("ffn down");
                if (!launchPostNormAdd(R.bHidden, R.bBranch, b.normPostFfn, R.hidden, m32,
                                       R.postEps, st))
                    return err = "post-ffn add", -1;
                prof.mark("post-ffn add");
            }
            if (lastStage && allLogits && logitsAll != nullptr) {
                // Verification batch: normalize all rows and read the
                // (202048 x 6656) LM head ONCE for the whole batch.  The
                // per-row loop this replaces read the head m times and made
                // every n-gram verification batch cost m times the decode
                // head traffic.
                if (!launchNormQ81(R.bHidden, R.finalNorm, R.bNorm, nullptr, R.hidden,
                                   m32, R.rmsEps, st))
                    return err = "final norm", -1;
                if (!::tinycoder::gpu::int8Gemv(
                            static_cast<int>(R.lmHeadType), R.lmHead, R.bNorm,
                            R.dLogitsBatch, m32, R.lmHeadRows, R.hidden, st))
                    return err = "LM head GEMV", -1;
                if (R.logitScale != 1.0f &&
                    !launchScale(R.dLogitsBatch, m32 * R.vocab, R.logitScale, st))
                    return err = "logit scale", -1;
                if (R.softcap > 0.0f &&
                    !launchSoftcap(R.dLogitsBatch, m32 * R.vocab, R.softcap, st))
                    return err = "softcap", -1;
                if (cudaMemcpyAsync(logitsAll + static_cast<size_t>(done) * R.vocab,
                                    R.dLogitsBatch,
                                    static_cast<size_t>(m32) * R.vocab * sizeof(float),
                                    cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    cudaGetLastError();
                    return err = "logits copy", -1;
                }
                if (cudaStreamSynchronize(st) != cudaSuccess) {
                    cudaGetLastError();
                    return err = "prefill stream", -1;
                }
            }
            if (tapCapturing && !tapDeferred && tap->fn != nullptr &&
                !tap->fn(tap->ctx, R.dflashTapStage, m32, pos + done, R.hidden, st)) {
                err = "dflash tap sink failed";
                return -1;
            }
            lastChunkRows = m32;
            done += m32;
        }

        if (tapCapturing && tapDeferred && allLogits) {
            R.dflashDeferredRows = n;
            R.dflashDeferredPos = pos;
        }
        if (allLogits && logitsAll != nullptr) {
            if (done < n) return err = "verify batch incomplete", -1;
            return 1;
        }
        if (done < n) {
            const int rc = enqueueToken(R, m, tokens + done, n - done, pos + done,
                                        /*allLogits=*/false, logitsLast, err, tap,
                                        firstStage, lastStage, hiddenIn);
            if (rc != 1) return rc;
            return 1;
        }
        if (!lastStage) return 1;
        {
            const uint32_t lastIdx = lastChunkRows - 1u;
            const float *row = R.bHidden + static_cast<size_t>(lastIdx) * R.hidden;
            if (!launchNormQ81(row, R.finalNorm, R.dNorm, R.dQ81, R.hidden, 1, R.rmsEps,
                               st))
                return err = "final norm", -1;
            if (!::tinycoder::gpu::int8GemvQ8(static_cast<int>(R.lmHeadType), R.lmHead,
                                              R.dQ81, R.dLogits, R.lmHeadRows, R.hidden,
                                              st))
                return err = "LM head GEMV", -1;
            if (R.logitScale != 1.0f &&
                !launchScale(R.dLogits, R.vocab, R.logitScale, st))
                return err = "logit scale", -1;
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

    namespace {
        int splitTokenOne(Resident &R0, Resident &R1, const Model &m,
                          const int32_t *tokens, uint32_t n, uint32_t pos,
                          bool allLogits, float *logits, std::string &err,
                          const TapSink *tap) {
            int prev = 0;
            cudaGetDevice(&prev);
            TapSink firstTap;
            const TapSink *tap0 = nullptr;
            if (tap != nullptr) {
                firstTap = *tap;
                firstTap.captureOnly = true;
                tap0 = &firstTap;
            }
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t p = pos + t;
                cudaSetDevice(0);
                int rc = enqueueToken(R0, m, tokens + t, 1u, p, false, nullptr, err,
                                      tap0, true, false, nullptr);
                if (rc != 1) {
                    cudaSetDevice(prev);
                    return rc;
                }
                cudaSetDevice(1);
                rc = enqueueToken(R1, m, tokens + t, 1u, p, allLogits,
                                  allLogits ? logits + static_cast<size_t>(t) * R1.vocab
                                            : logits,
                                  err, tap, false, true, R0.dHidden);
                if (rc != 1) {
                    cudaSetDevice(prev);
                    return rc;
                }
            }
            cudaSetDevice(prev);
            return 1;
        }
    }// namespace

    int enqueueTokenSplit(Resident &R0, Resident &R1, const Model &m,
                          const int32_t *tokens, uint32_t n, uint32_t pos,
                          bool allLogits, float *logits, std::string &err,
                          const TapSink *tap) {
        if (!R0.built || !R1.built) {
            err = "split stage not built";
            return 0;
        }
        if (R0.layerBase != 0 || R0.layerEnd != R1.layerBase ||
            R1.layerEnd != R1.modelLayers) {
            err = "split layers are not contiguous";
            return -1;
        }
        return splitTokenOne(R0, R1, m, tokens, n, pos, allLogits, logits, err, tap);
    }

    int enqueuePrefillSplit(Resident &R0, Resident &R1, const Model &m,
                            const int32_t *tokens, uint32_t n, uint32_t pos,
                            float *logitsLast, std::string &err, bool allLogits,
                            float *logitsAll, const TapSink *tap) {
        if (!R0.built || !R1.built) {
            err = "split stage not built";
            return 0;
        }
        if (R0.layerBase != 0 || R0.layerEnd != R1.layerBase ||
            R1.layerEnd != R1.modelLayers) {
            err = "split layers are not contiguous";
            return -1;
        }
        TapSink firstTap;
        const TapSink *tap0 = nullptr;
        if (tap != nullptr) {
            firstTap = *tap;
            firstTap.captureOnly = true;
            tap0 = &firstTap;
        }
        const uint32_t chunkCap = [] {
            const char *e = std::getenv("TINYCODER_MUSE_CHUNK");
            const uint32_t v = e != nullptr ? static_cast<uint32_t>(std::atoi(e)) : 0u;
            return (v >= 128u && v <= Resident::mMax) ? v : Resident::mMax;
        }();
        int prev = 0;
        cudaGetDevice(&prev);
        uint32_t done = 0;
        while (done < n) {
            uint32_t m32 = 0;
            if (allLogits)
                m32 = std::min<uint32_t>(8u, n - done);
            else {
                m32 = std::min<uint32_t>(chunkCap, ((n - done) / 128u) * 128u);
                if (m32 < 128u) break;
            }
            if (m32 == 0) break;
            const uint32_t p0 = pos + done;
            cudaSetDevice(0);
            int rc = enqueuePrefill(R0, m, tokens + done, m32, p0, nullptr, err,
                                    allLogits, nullptr, tap0, true, false, nullptr);
            if (rc != 1) {
                cudaSetDevice(prev);
                return rc;
            }
            // The first stage's layers are still in flight on card 0's stream;
            // the peer copy that hands the hidden to card 1 must see them done.
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(R0.stream)) != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(prev);
                return err = "split stage 0 sync", -1;
            }
            cudaSetDevice(1);
            rc = enqueuePrefill(
                    R1, m, tokens + done, m32, p0, logitsLast, err, allLogits,
                    allLogits ? logitsAll + static_cast<size_t>(done) * R1.vocab
                              : nullptr,
                    tap, false, true, R0.bHidden);
            if (rc != 1) {
                cudaSetDevice(prev);
                return rc;
            }
            done += m32;
        }
        cudaSetDevice(prev);
        if (done < n) {
            return allLogits
                           ? splitTokenOne(R0, R1, m, tokens + done, n - done, pos + done,
                                           true,
                                           logitsAll + static_cast<size_t>(done) * R1.vocab,
                                           err, tap)
                           : splitTokenOne(R0, R1, m, tokens + done, n - done, pos + done,
                                           false, logitsLast, err, tap);
        }
        return 1;
    }

    // ---- host launchers ----
    bool launchNormQ81(const float *x, const float *w, float *y, uint8_t *q81,
                       uint32_t n, uint32_t rows, float eps, cudaStream_t st) {
        if (x == nullptr || w == nullptr || y == nullptr || n == 0 || n % 32u != 0 ||
            rows == 0)
            return false;
        constexpr uint32_t kThreads = 256;
        const size_t shBytes = static_cast<size_t>(n) * sizeof(float);
        if (rows == 1) {
            kMuseNormQ81<<<1, kThreads, shBytes, st>>>(x, w, y, q81, n, 1, nullptr, eps);
        } else {
            kMuseNormQ81<<<rows, kThreads, shBytes, st>>>(x, w, y, nullptr, n, rows, q81, eps);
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
        kMusePostNormAdd<<<rows, kThreads, shBytes, st>>>(residual, branch, w, n, rows, eps,
                                                          scale, q81);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchSiluMul(float *gate, const float *up, uint32_t n, cudaStream_t st) {
        if (gate == nullptr || up == nullptr || n == 0) return false;
        const uint32_t threads = 256;
        kMuseSiluMul<<<(n + threads - 1u) / threads, threads, 0, st>>>(gate, up, n);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchSiluMulQ81(float *gate, const float *up, uint8_t *q81, uint32_t n,
                          uint32_t nPadded, cudaStream_t st) {
        if (gate == nullptr || up == nullptr || q81 == nullptr || n == 0 || nPadded < n)
            return false;
        const uint32_t warpsPerBlock = 4u;
        const uint32_t blocks = nPadded / 32u;
        const uint32_t grid = (blocks + warpsPerBlock - 1u) / warpsPerBlock;
        kMuseSiluMulQ81<<<grid, 32u * warpsPerBlock, 0, st>>>(gate, up, q81, n, nPadded);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchSigmoidMul(float *out, const float *gate, uint32_t n, cudaStream_t st) {
        if (out == nullptr || gate == nullptr || n == 0) return false;
        const uint32_t threads = 256;
        kMuseSigmoidMul<<<(n + threads - 1u) / threads, threads, 0, st>>>(out, gate, n);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchSigmoidMulQ81(float *out, const float *gate, uint8_t *q81, uint32_t n,
                             uint32_t nPadded, cudaStream_t st) {
        if (out == nullptr || gate == nullptr || q81 == nullptr || n == 0 || nPadded < n)
            return false;
        const uint32_t warpsPerBlock = 4u;
        const uint32_t blocks = nPadded / 32u;
        const uint32_t grid = (blocks + warpsPerBlock - 1u) / warpsPerBlock;
        kMuseSigmoidMulQ81<<<grid, 32u * warpsPerBlock, 0, st>>>(out, gate, q81, n, nPadded);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchHeadNorm(float *x, const float *w, uint32_t heads, uint32_t headDim,
                        uint32_t rows, float eps, cudaStream_t st,
                        uint32_t rowStride) {
        if (x == nullptr || heads == 0 || headDim == 0 || rows == 0) return false;
        if (rowStride == 0) rowStride = heads * headDim;
        if (rowStride < heads * headDim) return false;
        constexpr uint32_t kThreads = 128;
        const size_t shBytes = static_cast<size_t>(kThreads) * sizeof(float);
        kMuseHeadNorm<<<heads * rows, kThreads, shBytes, st>>>(x, w, heads, headDim, rows,
                                                               eps, rowStride);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchNormQ8Ds4(const float *x, const float *w, void *yq, uint32_t rows,
                         uint32_t cols, float eps, cudaStream_t st, void *f16Out) {
        if (x == nullptr || w == nullptr || yq == nullptr || rows == 0 || cols == 0 ||
            (cols % 512u) != 0u)
            return false;
        kMuseNormQ8Ds4<<<rows, 128, 0, st>>>(
                x, w, static_cast<uint8_t *>(yq), rows, cols, eps,
                static_cast<__half *>(f16Out));
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchDequantQ4KF16(const void *wq, void *out, uint32_t rows, uint32_t cols,
                             cudaStream_t st) {
        if (wq == nullptr || out == nullptr || rows == 0 || cols == 0 ||
            (cols % 256u) != 0u)
            return false;
        const dim3 grid(cols / 256u, rows);
        kMuseDequantQ4KF16<<<grid, 256, 0, st>>>(
                static_cast<const uint8_t *>(wq), static_cast<__half *>(out), rows, cols);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchEmbedQ4K(const void *embed, const int32_t *tokens, float *out,
                        uint32_t rows, uint32_t hidden, uint32_t vocabSize,
                        float eps, cudaStream_t st) {
        if (embed == nullptr || tokens == nullptr || out == nullptr || rows == 0 ||
            hidden == 0 || (hidden % 256u) != 0 || vocabSize == 0)
            return false;
        const uint32_t threads = 256;
        const size_t shBytes = (static_cast<size_t>(hidden) + threads) * sizeof(float);
        const uint32_t blocksPerRow = hidden / 256u;
        const uint32_t rowBytes = blocksPerRow * 144u;
        kMuseEmbedQ4K<<<rows, threads, shBytes, st>>>(
                static_cast<const uint8_t *>(embed), tokens, out, rows, hidden,
                blocksPerRow, rowBytes, vocabSize, eps);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchSoftcap(float *logits, uint32_t n, float cap, cudaStream_t st) {
        if (logits == nullptr || n == 0 || cap <= 0.0f) return false;
        const uint32_t threads = 256;
        kMuseSoftcap<<<(n + threads - 1u) / threads, threads, 0, st>>>(logits, n, cap);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchScale(float *x, uint32_t n, float s, cudaStream_t st) {
        if (x == nullptr || n == 0) return false;
        const uint32_t threads = 256;
        kMuseScale<<<(n + threads - 1u) / threads, threads, 0, st>>>(x, n, s);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchRoPEQ(float *q, const float *cosT, const float *sinT, uint32_t heads,
                     uint32_t headDim, uint32_t pos, uint32_t rows, cudaStream_t st,
                     const uint32_t *posDev, uint32_t rowStride) {
        if (q == nullptr || cosT == nullptr || sinT == nullptr || heads == 0 || rows == 0)
            return false;
        if (rowStride == 0) rowStride = heads * headDim;
        if (rowStride < heads * headDim) return false;
        const uint32_t total = heads * (headDim / 2u);
        const uint32_t threads = 128;
        const dim3 grid((total + threads - 1u) / threads, rows);
        kMuseRoPEQ<<<grid, threads, 0, st>>>(q, cosT, sinT, heads, headDim, pos, posDev,
                                             rows, rowStride);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchStoreKV(const float *kSrc, const float *vSrc, void *kDst, void *vDst,
                       uint32_t nKVHeads, uint32_t headDim, uint32_t rowStride, uint32_t pos,
                       uint32_t rows, const float *cosT, const float *sinT,
                       cudaStream_t st, const uint32_t *posDev, uint32_t ring) {
        if (kSrc == nullptr || vSrc == nullptr || kDst == nullptr || vDst == nullptr ||
            rows == 0)
            return false;
        const uint32_t total = nKVHeads * headDim;
        const uint32_t threads = 256;
        const dim3 grid((total + threads - 1u) / threads, rows);
        kMuseStoreKV<<<grid, threads, 0, st>>>(
                kSrc, vSrc, static_cast<__half *>(kDst), static_cast<__half *>(vDst), nKVHeads,
                headDim, rowStride, pos, cosT, sinT, posDev, rows, ring);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchAttention(const float *q, const void *kCache, const void *vCache, float *out,
                         uint32_t nHeads, uint32_t nKVHeads, uint32_t headDim,
                         uint32_t rowStride, uint32_t pos, uint32_t rows, float scale,
                         cudaStream_t st, bool swa, uint32_t window, uint32_t ring) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            rows == 0)
            return false;
        const dim3 grid(rows, (nHeads + 3u) / 4u);
        const dim3 block(32, 4);
        const __half *k = static_cast<const __half *>(kCache);
        const __half *v = static_cast<const __half *>(vCache);
        if (headDim == 128u) {
            kMuseAttention<128><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                        rowStride, pos, rows, scale, swa,
                                                        window, ring);
        } else if (headDim == 256u) {
            kMuseAttention<256><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                        rowStride, pos, rows, scale, swa,
                                                        window, ring);
        } else if (headDim == 512u) {
            kMuseAttention<512><<<grid, block, 0, st>>>(q, k, v, out, nHeads, nKVHeads,
                                                        rowStride, pos, rows, scale, swa,
                                                        window, ring);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Materialised prefill attention: QK^T and PV run on the tensor cores via
    // cuBLAS fp16, with a causal softmax between them.  The warp-per-token
    // kernel does the same two GEMMs on the FMA pipe at ~1.9 TFLOPS; this is
    // the prefill-only replacement for rows >= 64 at pos 0 (the benchmark's
    // single 512-token chunk).  Shared with the generic GPU path, but K/V are
    // already fp16 here, so only Q is converted and the cache rows are read
    // directly.
    bool launchAttentionGemm(const float *q, const void *kCache, const void *vCache,
                             float *out, void *q16, void *scores, void *p16,
                             void *cublasHandle, uint32_t nHeads, uint32_t nKVHeads,
                             uint32_t headDim, uint32_t rowStride, uint32_t rows,
                             float scale, cudaStream_t st, uint32_t qStride,
                             bool swa, uint32_t window) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            q16 == nullptr || scores == nullptr || p16 == nullptr ||
            cublasHandle == nullptr || rows < 2u || rows > Resident::mMax ||
            nHeads == 0u || nKVHeads == 0u || (nHeads % nKVHeads) != 0u ||
            headDim != 128u || rowStride < nKVHeads * headDim)
            return false;
        const uint32_t qLen = nHeads * headDim;
        const uint32_t gw = nHeads / nKVHeads;
        const uint32_t s2 = rows * rows;
        if (qStride == 0) qStride = qLen;
        if (qStride < qLen) return false;
        const uint64_t qElems = static_cast<uint64_t>(rows) * qLen;
        kMuseF32ToF16<<<(qElems + 255u) / 256u, 256, 0, st>>>(
                q, static_cast<__half *>(q16), rows, qLen, qStride);
        cublasHandle_t h = static_cast<cublasHandle_t>(cublasHandle);
        if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return false;
        const float alpha = 1.0f, beta = 0.0f;
        const __half *k16 = static_cast<const __half *>(kCache);
        const __half *v16 = static_cast<const __half *>(vCache);
        __half *q16h = static_cast<__half *>(q16);
        __half *p16h = static_cast<__half *>(p16);
        float *sc = static_cast<float *>(scores);
        // One batched GEMM per KV head: the query heads that share a KV head
        // are interleaved in Q (stride headDim) and contiguous in the scores.
        // This replaces 32 single-head launches per GEMM with 2.
        for (uint32_t g = 0; g < nKVHeads; ++g) {
            if (cublasGemmStridedBatchedEx(
                        h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows),
                        static_cast<int>(rows), static_cast<int>(headDim), &alpha,
                        k16 + static_cast<size_t>(g) * headDim, CUDA_R_16F,
                        static_cast<int>(rowStride), 0LL,
                        q16h + static_cast<size_t>(g) * gw * headDim, CUDA_R_16F,
                        static_cast<int>(qLen), static_cast<long long>(headDim),
                        &beta,
                        sc + static_cast<size_t>(g) * gw * s2, CUDA_R_32F,
                        static_cast<int>(rows), static_cast<long long>(s2),
                        static_cast<int>(gw), CUDA_R_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        {
            const uint32_t warpsPerBlock = 4u;
            const uint32_t total = rows * nHeads;
            const uint32_t blocks = (total + warpsPerBlock - 1u) / warpsPerBlock;
            kMuseAttnSoftmaxCausalWarp<<<blocks, 32u * warpsPerBlock, 0, st>>>(
                    sc, p16h, rows, s2, 0u, scale, nHeads, swa, window);
        }
        for (uint32_t g = 0; g < nKVHeads; ++g) {
            if (cublasGemmStridedBatchedEx(
                        h, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(headDim),
                        static_cast<int>(rows), static_cast<int>(rows), &alpha,
                        v16 + static_cast<size_t>(g) * headDim, CUDA_R_16F,
                        static_cast<int>(rowStride), 0LL,
                        p16h + static_cast<size_t>(g) * gw * s2, CUDA_R_16F,
                        static_cast<int>(rows), static_cast<long long>(s2), &beta,
                        out + static_cast<size_t>(g) * gw * headDim, CUDA_R_32F,
                        static_cast<int>(qLen), static_cast<long long>(headDim),
                        static_cast<int>(gw), CUDA_R_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchAttentionSplit(const float *q, const void *kCache, const void *vCache,
                              float *out, float *part, uint32_t nHeads, uint32_t nKVHeads,
                              uint32_t headDim, uint32_t rowStride, uint32_t pos,
                              uint32_t rows, float scale, cudaStream_t st,
                              const uint32_t *posDev, uint8_t *q81, bool swa,
                              uint32_t window, uint32_t ring) {
        if (q == nullptr || kCache == nullptr || vCache == nullptr || out == nullptr ||
            part == nullptr || rows == 0 || nHeads == 0)
            return false;
        const uint32_t warpsPerBlock = 4u;
        const uint32_t totalWarps = nHeads * kMuseSplitChunks;
        const dim3 gridS(rows, (totalWarps + warpsPerBlock - 1u) / warpsPerBlock);
        const dim3 blockS(32, warpsPerBlock);
        const dim3 gridC(rows, nHeads);
        const dim3 blockC(32, 4);
        const __half *k = static_cast<const __half *>(kCache);
        const __half *v = static_cast<const __half *>(vCache);
        if (headDim == 128u) {
            kMuseAttentionSplit<128><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads,
                                                               nKVHeads, rowStride, pos,
                                                               posDev, rows, scale, swa,
                                                               window, ring);
            kMuseAttentionCombine<128><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else if (headDim == 256u) {
            kMuseAttentionSplit<256><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads,
                                                               nKVHeads, rowStride, pos,
                                                               posDev, rows, scale, swa,
                                                               window, ring);
            kMuseAttentionCombine<256><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else if (headDim == 512u) {
            kMuseAttentionSplit<512><<<gridS, blockS, 0, st>>>(q, k, v, part, nHeads,
                                                               nKVHeads, rowStride, pos,
                                                               posDev, rows, scale, swa,
                                                               window, ring);
            kMuseAttentionCombine<512><<<gridC, blockC, 0, st>>>(part, out, nHeads, rows, q81);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

}// namespace tinycoder::musegpu
