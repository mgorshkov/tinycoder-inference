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
#include "ThreadPool.hpp"

#ifdef USE_CUDA
#include "GPUCompute.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace tinycoder {

#ifdef USE_CUDA
    namespace {
        /// @brief Process-lifetime device engine for the streamed/cached GPU
        /// path.  Default construction allocates nothing; the first GEMV grows
        /// the scratch and the resident-matrix cache.
        gpu::GPUModel *qwen4GpuModel() {
            static gpu::GPUModel *model = new gpu::GPUModel();
            return model;
        }
    }// namespace
#endif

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
        // This architecture is dispatched from Model::forward before its own
        // pool binding (it returns early), so bind the model's pool here: the
        // gated-delta-net recurrence below runs one value head per parallel
        // task.
        ThreadPoolBinding poolBinding(pool_.get());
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
        std::vector<float> attnAcc(static_cast<size_t>(nHeads) * headDim, 0.0f);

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

        std::function<void(const QuantizedMatrix &, const float *, uint32_t,
                           uint32_t, float *)>
                mmRows;

        // Mixer numerics dump (TINYCODER_QWEN4_DUMP): the normed streams, the
        // down projection, the gate and the mixed output of the layer-0
        // attention mixer, first token, on both prefill paths.  A path sets
        // dumpMixTag around its mixer call; nullptr (the default) dumps nothing.
        const char *dumpMixTag = nullptr;
        auto dumpMix = [&](const char *tag, const float *xn, const float *loInj,
                           const float *gate, const float *mixv) {
            if (qw4DumpDir == nullptr || qw4DumpDir[0] == '\0') return;
            dumpF32((std::string("mix_xn-") + tag).c_str(), xn, hcDim);
            dumpF32((std::string("mix_loinj-") + tag).c_str(), loInj, hcLR + hc);
            dumpF32((std::string("mix_gate-") + tag).c_str(), gate, hcDim);
            dumpF32((std::string("mix_mix-") + tag).c_str(), mixv, H);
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
            mmRows(down, xn.data(), 0, down.rows, loInj.data());
            const float invHc = 1.0f / static_cast<float>(hc);
            for (uint32_t i = 0; i < down.rows; ++i) loInj[i] *= invHc;
            std::memcpy(lo.data(), loInj.data(), hcLR * sizeof(float));
            if (outInject != nullptr) {
                std::memcpy(outInject, loInj.data() + hcLR, hc * sizeof(float));
            }
            siluSIMD(lo.data(), hcLR);
            mmRows(up, lo.data(), 0, up.rows, hcGate.data());
            for (uint32_t i = 0; i < H; ++i) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) {
                    const size_t idx = static_cast<size_t>(s) * H + i;
                    acc += xn[idx] * qw4Sigmoid(hcGate[idx]);
                }
                outMix[i] = acc * invHc;
            }
            if (dumpMixTag != nullptr) {
                dumpMix(dumpMixTag, xn.data(), loInj.data(), hcGate.data(),
                        outMix);
            }
        };

        auto hcCombineInto = [&](float *resPtr, const float *block,
                                 const float *inj) {
            for (uint32_t s = 0; s < hc; ++s) {
                const float w = 2.0f * qw4Sigmoid(inj[s]);
                float *dst = resPtr + static_cast<size_t>(s) * H;
                for (uint32_t i = 0; i < H; ++i) {
                    dst[i] += block[i] * w;
                }
            }
        };
        auto hcCombine = [&](const float *block, const float *inj) {
            hcCombineInto(res.data(), block, inj);
        };

        // GPU-path diagnostics and strictness.  The CPU path is no longer a
        // silent fallback: a device failure refuses the forward unless
        // TINYCODER_QWEN4_GPU_FALLBACK=1.  TINYCODER_QWEN4_GPU_PROF=1 prints
        // per-call device GEMV cost.
        const bool gpuProf = std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr;
        const char *fbEnv = std::getenv("TINYCODER_QWEN4_GPU_FALLBACK");
        const bool gpuFallback = fbEnv != nullptr && fbEnv[0] != '0';
        double gpuMsTotal = 0.0;
        double gpuMsStream = 0.0;
        uint64_t gpuCalls = 0;
        uint64_t gpuStreamCalls = 0;
        // Layer-major prefill breakdown (TINYCODER_QWEN4_GPU_PROF=1): the
        // per-token front, the router+CSR, the grouped expert GEMMs, the shared
        // expert, and the final combine.
        double bgMsFront = 0.0, bgMsRoute = 0.0, bgMsGemm = 0.0, bgMsShexp = 0.0,
               bgMsCombine = 0.0;
        // Front sub-parts: PLE block, the gated-delta-net recurrence, and the
        // full-attention score loop -- the O(headV^2) and O(seqLen) CPU work.
        double fPleMs = 0.0, fGdnRecMs = 0.0, fAttnLoopMs = 0.0;
        uint64_t bgGemmCalls = 0;
        bool gpuFailed = false;

        // ---- GPU path selection -------------------------------------------
        // The 30 GB checkpoint cannot be resident on an 11 GB card, so this is
        // the streamed shape: whole matrices are cached on the device up to a
        // byte budget (default 7 GiB) and expert row slices are streamed
        // through scratch.  Activations, routing and control stay here.
        bool useGpu = false;
#ifdef USE_CUDA
        {
            const char *ge = std::getenv("TINYCODER_QWEN4_GPU");
            const char *gg = std::getenv("TINYCODER_GPU");
            const bool wanted = !(ge != nullptr && ge[0] == '0') &&
                                !(gg != nullptr && gg[0] == '0');
            int devices = 0;
            if (wanted && cudaGetDeviceCount(&devices) == cudaSuccess &&
                devices > 0) {
                useGpu = true;
            }
        }
        qwen4GpuRan_ = useGpu;
        if (useGpu) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                std::fprintf(stderr,
                             "[qwen4] GPU path: device GEMV, host orchestration "
                             "(resident cache + streamed expert slices)\n");
            }
        }
#endif

        mmRows = [&](const QuantizedMatrix &m, const float *x, uint32_t rowStart,
                     uint32_t nRows, float *out) {
#ifdef USE_CUDA
            if (useGpu && !m.empty()) {
                const uint32_t bs = ggmlBlockSize(m.type);
                const uint32_t ts = ggmlTypeSize(m.type);
                const uint64_t bpr =
                        (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                std::string gerr;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = qwen4GpuModel()->gemvStream(
                        m.type, m.data.data(), static_cast<uint32_t>(bpr * ts),
                        rowStart, nRows, m.cols, x, out, gerr);
                if (gpuProf) {
                    const double ms =
                            std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
                    gpuMsTotal += ms;
                    ++gpuCalls;
                    if (rowStart != 0 || nRows != m.rows) {
                        gpuMsStream += ms;
                        ++gpuStreamCalls;
                    }
                }
                if (ok) return;
                // The CPU path is not a silent fallback any more: a device
                // failure is reported and the forward is refused.  Set
                // TINYCODER_QWEN4_GPU_FALLBACK=1 to keep the old behaviour.
                static bool reported = false;
                if (!reported) {
                    reported = true;
                    std::fprintf(stderr,
                                 "[qwen4] gpu gemv FAILED%s: %s (reported once)\n",
                                 gpuFallback ? " (falling back to CPU)" : "",
                                 gerr.c_str());
                }
                if (!gpuFallback) {
                    gpuFailed = true;
                    std::memset(out, 0, static_cast<size_t>(nRows) * sizeof(float));
                    return;
                }
            }
#endif
            if (rowStart == 0 && nRows == m.rows) {
                m.matMulVec(x, out);
            } else {
                m.matMulVecRows(x, rowStart, nRows, out);
            }
        };
        auto mm = [&](const QuantizedMatrix &m, const float *x, float *out) {
            mmRows(m, x, 0, m.rows, out);
        };

        // Batched projection: out[mRows][rows] = W(rows x cols) @ x[mRows][cols].
        // The layer-major prefill applies each front matrix to all N prompt
        // tokens in one call, so the N per-token gemvStream round-trips collapse
        // to one staged upload + one batched GEMM + one sync per matrix per
        // layer.  The GEMM kernel is the same launchQGemm the expert path uses.
        auto bmm = [&](const QuantizedMatrix &m, const float *xAll, float *outAll,
                       uint32_t mRows, std::string &gerr) -> bool {
#ifdef USE_CUDA
            if (useGpu && !m.empty()) {
                const uint32_t bs = ggmlBlockSize(m.type);
                const uint32_t ts = ggmlTypeSize(m.type);
                const uint64_t bpr =
                        (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = qwen4GpuModel()->gemmGrouped(
                        m.type, m.data.data(), static_cast<uint32_t>(bpr * ts), 0,
                        m.rows, m.cols, mRows, xAll, outAll, gerr);
                if (gpuProf) {
                    gpuMsTotal += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count();
                    ++gpuCalls;
                }
                if (ok) return true;
                static bool reportedB = false;
                if (!reportedB) {
                    reportedB = true;
                    std::fprintf(stderr,
                                 "[qwen4] batched gemm FAILED%s: %s (reported "
                                 "once)\n",
                                 gpuFallback ? " (falling back to CPU)" : "",
                                 gerr.c_str());
                }
                if (!gpuFallback) return false;
            }
#endif
            for (uint32_t i = 0; i < mRows; ++i) {
                m.matMulVec(xAll + static_cast<size_t>(i) * m.cols,
                            outAll + static_cast<size_t>(i) * m.rows);
            }
            return true;
        };

        // ---- MoE FFN (qwen4exp's own copy so its GEMVs go through mmRows) --
        // Same routing as computeQwen35MoE: softmax over all experts, top-k,
        // renormalise, SwiGLU per expert, plus the shared expert with its own
        // single-token sigmoid gate.  Reimplemented here only because the
        // shared routine calls QuantizedMatrix directly and therefore cannot be
        // offloaded.
        std::vector<float> moeLogits(c.expertCount, 0.0f);
        std::vector<float> moeProbs(c.expertCount, 0.0f);
        std::vector<std::pair<float, uint32_t>> moeScored(c.expertCount);
        std::vector<float> moeGate(c.expertFeedForwardLength, 0.0f);
        std::vector<float> moeUp(c.expertFeedForwardLength, 0.0f);
        std::vector<float> moeDown(H, 0.0f);
        std::vector<float> moeAcc(H, 0.0f);
        std::vector<float> moeShexpGate(c.expertSharedFeedForwardLength, 0.0f);
        std::vector<float> moeShexpUp(c.expertSharedFeedForwardLength, 0.0f);
        // One gathered upload for all top-k experts per matrix type: 1 upload +
        // 1 launch instead of 8 (the profile showed 8x~199 us of staging).
        std::vector<float> moeGateAll(static_cast<size_t>(c.expertUsedCount) *
                                              c.expertFeedForwardLength,
                                      0.0f);
        std::vector<float> moeUpAll(static_cast<size_t>(c.expertUsedCount) *
                                            c.expertFeedForwardLength,
                                    0.0f);
        std::vector<const uint8_t *> moeGateSlices(c.expertUsedCount, nullptr);
        std::vector<const uint8_t *> moeUpSlices(c.expertUsedCount, nullptr);

        auto moeFfn = [&](const LayerWeights &lw, const float *x, float *out) {
            const uint32_t E = c.expertCount;
            const uint32_t K = c.expertUsedCount;
            const uint32_t FF = c.expertFeedForwardLength;

            mm(lw.ffnGateInpMoe, x, moeLogits.data());
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < E; ++e) mx = std::max(mx, moeLogits[e]);
            double sum = 0.0;
            for (uint32_t e = 0; e < E; ++e) {
                moeProbs[e] = std::exp(moeLogits[e] - mx);
                sum += moeProbs[e];
            }
            const float invSum = static_cast<float>(1.0 / sum);
            for (uint32_t e = 0; e < E; ++e) moeProbs[e] *= invSum;
            for (uint32_t e = 0; e < E; ++e) moeScored[e] = {moeProbs[e], e};
            std::partial_sort(moeScored.begin(), moeScored.begin() + K,
                              moeScored.end(),
                              [](const auto &a, const auto &b) {
                                  return a.first > b.first;
                              });
            double wsum = 0.0;
            for (uint32_t r = 0; r < K; ++r) wsum += moeScored[r].first;
            const float invW = static_cast<float>(
                    1.0 / std::max(wsum, 6.103515625e-05));

            std::fill(moeAcc.begin(), moeAcc.end(), 0.0f);
#ifdef USE_CUDA
            bool gathered = false;
            if (useGpu && lw.ffnGateExps.type == lw.ffnUpExps.type) {
                const uint32_t gbs = ggmlBlockSize(lw.ffnGateExps.type);
                const uint64_t gbpr =
                        (static_cast<uint64_t>(lw.ffnGateExps.cols) + gbs - 1) / gbs;
                const uint32_t rowBytes =
                        static_cast<uint32_t>(gbpr * ggmlTypeSize(lw.ffnGateExps.type));
                for (uint32_t r = 0; r < K; ++r) {
                    const uint32_t e = moeScored[r].second;
                    moeGateSlices[r] = lw.ffnGateExps.data.data() +
                                       static_cast<size_t>(e) * FF * rowBytes;
                    moeUpSlices[r] = lw.ffnUpExps.data.data() +
                                     static_cast<size_t>(e) * FF * rowBytes;
                }
                std::string gerr;
                gathered = qwen4GpuModel()->gemvGathered(
                                   lw.ffnGateExps.type, moeGateSlices.data(), FF, K,
                                   rowBytes, lw.ffnGateExps.cols, x,
                                   moeGateAll.data(), gerr) &&
                           qwen4GpuModel()->gemvGathered(
                                   lw.ffnUpExps.type, moeUpSlices.data(), FF, K,
                                   rowBytes, lw.ffnUpExps.cols, x,
                                   moeUpAll.data(), gerr);
                if (!gathered) {
                    std::fprintf(stderr,
                                 "[qwen4] gathered expert GEMV failed, per-expert "
                                 "fallback: %s\n",
                                 gerr.c_str());
                }
            }
#endif
            for (uint32_t r = 0; r < K; ++r) {
                const uint32_t e = moeScored[r].second;
                const float rw = moeScored[r].first * invW;
                if (gathered) {
                    std::memcpy(moeGate.data(),
                                moeGateAll.data() + static_cast<size_t>(r) * FF,
                                FF * sizeof(float));
                    std::memcpy(moeUp.data(),
                                moeUpAll.data() + static_cast<size_t>(r) * FF,
                                FF * sizeof(float));
                } else {
                    mmRows(lw.ffnGateExps, x, e * FF, FF, moeGate.data());
                    mmRows(lw.ffnUpExps, x, e * FF, FF, moeUp.data());
                }
                for (uint32_t i = 0; i < FF; ++i) {
                    const float g = moeGate[i];
                    moeGate[i] = (g / (1.0f + std::exp(-g))) * moeUp[i];
                }
                mmRows(lw.ffnDownExpsMoe, moeGate.data(), e * H, H,
                       moeDown.data());
                for (uint32_t i = 0; i < H; ++i) moeAcc[i] += rw * moeDown[i];
            }

            if (!lw.ffnGateShexp.empty() && !lw.ffnUpShexp.empty() &&
                !lw.ffnDownShexp.empty()) {
                float g = 0.0f;
                if (!lw.ffnGateInpShexp.empty()) {
                    mm(lw.ffnGateInpShexp, x, &g);
                }
                mm(lw.ffnGateShexp, x, moeShexpGate.data());
                mm(lw.ffnUpShexp, x, moeShexpUp.data());
                for (uint32_t i = 0; i < c.expertSharedFeedForwardLength; ++i) {
                    const float v = moeShexpGate[i];
                    moeShexpGate[i] = (v / (1.0f + std::exp(-v))) * moeShexpUp[i];
                }
                mm(lw.ffnDownShexp, moeShexpGate.data(), moeDown.data());
                const float sg = 1.0f / (1.0f + std::exp(-g));
                for (uint32_t i = 0; i < H; ++i) moeAcc[i] += sg * moeDown[i];
            }
            std::memcpy(out, moeAcc.data(), H * sizeof(float));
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

        struct TokenCtx {
            float *res;
            float *mix;
            float *inject;
            float *blockOut;
            size_t pos;
            int32_t tok;
            size_t ti;
        };
        // ---- per-layer-embedding block (the PLE block only) ---------------
        // The n-gram hash and the dilated conv window advance in token order,
        // so both prefill paths call this once per token, in sequence.
        auto pleBlock = [&](const LayerWeights &w, TokenCtx &tc) {
            if (qw4Trace) {
                std::fprintf(stderr, "[qw4] PLE begin: key %ux%u type=%u value %ux%u type=%u conv %ux%u type=%u hist=%zu\n",
                             w.qwen4PleKey.rows, w.qwen4PleKey.cols, w.qwen4PleKey.type,
                             w.qwen4PleValue.rows, w.qwen4PleValue.cols, w.qwen4PleValue.type,
                             w.qwen4PleConv1d.rows, w.qwen4PleConv1d.cols, w.qwen4PleConv1d.type,
                             qwen4PleConvHist_.size());
            }
            pleEmbedding(static_cast<int64_t>(tc.pos), tc.tok);
            if (qw4Trace) std::fprintf(stderr, "[qw4] PLE emb ok emb0=%f\n", pleEmb[0]);

            mm(w.qwen4PleKey, pleEmb.data(), pleKey.data());
            if (qw4Trace) std::fprintf(stderr, "[qw4] PLE key ok key0=%f\n", pleKey[0]);
            mm(w.qwen4PleValue, pleEmb.data(), pleValue.data());
            for (uint32_t s = 0; s < hc; ++s) {
                qw4StreamNorm(pleKey.data() + static_cast<size_t>(s) * H,
                              pleKey.data() + static_cast<size_t>(s) * H,
                              w.qwen4PleNormKey.data() +
                                      static_cast<size_t>(s) * H,
                              H);
                qw4StreamNorm(tc.res + static_cast<size_t>(s) * H,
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
                tc.res[i] += pleGated[i] + pleConv[i];
            }
            if (qw4Trace) std::fprintf(stderr, "[qw4] PLE conv+add ok\n");
        };

        // One value head's gated-delta-net step, shared by both prefill paths so
        // the recurrence exists once.  State is stored transposed (M[j*headV +
        // i] = S[i][j]).  Order: scale by the decay, the delta rule, the output
        // projection, then the gated RMSNorm and the sigmoid(z) gate.  Every
        // loop and its summation order are those the token-major path has
        // always used, so that path's results are unchanged.
        auto gdnHeadStep = [&](float *state, const float *qHead,
                               const float *kHead, const float *vHead,
                               const float *zHead, float betaHv, float decay,
                               float scale, const float *normW, float *gHead,
                               float *normHead, float *gated) {
            for (uint32_t i = 0; i < headV * headV; ++i) {
                state[i] *= decay;
            }
            for (uint32_t j = 0; j < headV; ++j) {
                double sum = 0.0;
                const float *rowJ = state + static_cast<size_t>(j) * headV;
                for (uint32_t i = 0; i < headV; ++i) {
                    sum += static_cast<double>(rowJ[i]) * kHead[i];
                }
                gHead[j] = (vHead[j] - static_cast<float>(sum)) * betaHv;
            }
            for (uint32_t j = 0; j < headV; ++j) {
                const float dj = gHead[j];
                float *rowJ = state + static_cast<size_t>(j) * headV;
                for (uint32_t i = 0; i < headV; ++i) {
                    rowJ[i] += dj * kHead[i];
                }
            }
            for (uint32_t j = 0; j < headV; ++j) {
                double sum = 0.0;
                const float *rowJ = state + static_cast<size_t>(j) * headV;
                for (uint32_t i = 0; i < headV; ++i) {
                    sum += static_cast<double>(rowJ[i]) * qHead[i];
                }
                normHead[j] = static_cast<float>(sum) * scale;
            }
            // gated RMSNorm: rms(out, ssm_norm) * sigmoid(z)
            rmsNormSIMD(normHead, gHead, normW, headV);
            for (uint32_t j = 0; j < headV; ++j) {
                gated[j] = gHead[j] * qw4Sigmoid(zHead[j]);
            }
        };

        // Online-softmax attention of one query head over cacheLen cached rows
        // of its KV group, then the sigmoid output gate (gate == nullptr skips
        // the gate).  Shared by both prefill paths; the accumulation order is
        // the token-major path's.
        auto attnHeadStep = [&](const float *qPtr, const float *kCache,
                                const float *vCache, uint32_t g,
                                uint32_t cacheLen, const float *gate,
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
                    const float mNew = score;
                    const float a = std::exp2f((m - mNew) * LOG2E);
                    for (uint32_t d = 0; d < headDim; ++d) acc[d] *= a;
                    l *= a;
                    m = mNew;
                }
                const float p = std::exp2f((score - m) * LOG2E);
                l += p;
                const float *vPtr =
                        vCache + (static_cast<size_t>(cs) * nKVHeads + g) * headDim;
                for (uint32_t d = 0; d < headDim; ++d) {
                    acc[d] += p * vPtr[d];
                }
            }
            const float inv = 1.0f / l;
            for (uint32_t d = 0; d < headDim; ++d) out[d] = acc[d] * inv;
            if (gate != nullptr) {
                for (uint32_t d = 0; d < headDim; ++d) {
                    out[d] *= qw4Sigmoid(gate[d]);
                }
            }
        };

        auto runFront = [&](uint32_t layer, TokenCtx &tc) {
            const LayerWeights &w = layers_[layer];
            const auto fPleT = std::chrono::steady_clock::now();
            if (layer == c.pleLayer) pleBlock(w, tc);
            if (gpuProf) {
                fPleMs += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - fPleT)
                                  .count();
            }

            if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                std::fprintf(stderr, "[qw4] L%u res rms=%.6f\n", layer, l2(tc.res, res.size()));
            }

            // ---- attention mixer + block ----
            dumpMixTag = (layer == 0 && tc.ti == 0) ? "ref" : nullptr;
            hcMix(tc.res, w.qwen4HcAttnNorm, w.qwen4HcAttnDown,
                  w.qwen4HcAttnUp, tc.mix, tc.inject);
            dumpMixTag = nullptr;
            if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                std::fprintf(stderr, "[qw4] L%u mix rms=%.6f inj0=%.4f\n", layer,
                             l2(tc.mix, mix.size()), tc.inject[0]);
            }

            std::fill(blockOut.begin(), blockOut.end(), 0.0f);
            if (c.qwen4Recurrent(layer)) {
                // ---- gated delta net ----
                auto &convState = kvCache_.q35ConvState[layer];
                auto &gdnState = kvCache_.q35GdnState[layer];

                mm(w.qwen4AttnQKVGate, tc.mix, qkvz.data());
                const float *z = qkvz.data() + qkvDim;
                mm(w.qwen4SsmBetaAlpha, tc.mix, betaAlpha.data());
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
                if (layer == 0 && tc.ti == 0) {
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

                if (layer == 0 && tc.ti == 0) {
                    dumpF32("q_conv_predelta-0", qN.data(), qN.size());
                    dumpF32("k_conv_predelta-0", kN.data(), kN.size());
                    dumpF32("v_conv_predelta-0", vN.data(), vN.size());
                }
                // gated delta net recurrence (state stored transposed:
                // M[j*headV + i] = S[i][j])
                const float scale = 1.0f / std::sqrt(static_cast<float>(headV));
                const auto fGdnT = std::chrono::steady_clock::now();
                // The nVHeads value heads are independent: each owns its state
                // matrix, its q/k/v slices and its output slice, so one head per
                // parallel task is race-free and bit-identical.  gdnOut now
                // carries one headV slice per head (it used to be a single
                // headV scratch reused across heads); the gated RMSNorm below
                // overwrites every slice, so the result is unchanged.
                ThreadPool::current().parallelForChunks(
                        nVHeads, [&](uint32_t hv) {
                            gdnHeadStep(
                                    gdnState.data() + static_cast<size_t>(hv) *
                                                              headV * headV,
                                    qN.data() + static_cast<size_t>(hv) * headK,
                                    kN.data() + static_cast<size_t>(hv) * headK,
                                    vN.data() + static_cast<size_t>(hv) * headV,
                                    z + static_cast<size_t>(hv) * headV, beta[hv],
                                    std::exp(gateV[hv]), scale, w.ssmNorm.data(),
                                    gdnOut.data() +
                                            static_cast<size_t>(hv) * headV,
                                    gdnNorm.data() +
                                            static_cast<size_t>(hv) * headV,
                                    gdnGated.data() +
                                            static_cast<size_t>(hv) * headV);
                        });
                if (gpuProf) {
                    fGdnRecMs += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - fGdnT)
                                         .count();
                }

                // (the gated RMSNorm and the sigmoid(z) gate are inside
                // gdnHeadStep)
                if (layer == 0 && tc.ti == 0) {
                    dumpF32("final_output-0", gdnGated.data(), dInner);
                }
                mm(w.ssmOut, gdnGated.data(), tc.blockOut);
                if (layer == 0 && tc.ti == 0) {
                    dumpF32("linear_attn_out-0", tc.blockOut, H);
                }
            } else {
                // ---- full attention with the Q+gated projection ----
                mm(w.attnQ, tc.mix, qg.data());
                mm(w.attnK, tc.mix, k.data());
                mm(w.attnV, tc.mix, v.data());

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
                           static_cast<uint32_t>(tc.pos));

                const uint32_t maxSeq = c.maxSeqLen;
                float *kCache = kvCache_.k.data() +
                                static_cast<size_t>(hostKvSlot(layer)) *
                                        maxSeq * nKVHeads * headDim;
                float *vCache = kvCache_.v.data() +
                                static_cast<size_t>(hostKvSlot(layer)) *
                                        maxSeq * nKVHeads * headDim;
                std::memcpy(kCache + tc.pos * nKVHeads * headDim, k.data(),
                            static_cast<size_t>(nKVHeads) * headDim * sizeof(float));
                std::memcpy(vCache + tc.pos * nKVHeads * headDim, v.data(),
                            static_cast<size_t>(nKVHeads) * headDim * sizeof(float));

                const uint32_t cacheLen = static_cast<uint32_t>(tc.pos) + 1;
                const auto fAttnT = std::chrono::steady_clock::now();
                // The nHeads query heads are independent (each owns its softmax
                // accumulator and output slice), so one head per parallel task.
                // attnAcc now carries one headDim slice per head.
                ThreadPool::current().parallelForChunks(
                        nHeads, [&](uint32_t qHead) {
                            attnHeadStep(
                                    q.data() + static_cast<size_t>(qHead) * headDim,
                                    kCache, vCache, qHead / nGroups, cacheLen,
                                    qg.data() + static_cast<size_t>(qHead) * 2 * headDim +
                                            headDim,
                                    attnAcc.data() +
                                            static_cast<size_t>(qHead) * headDim,
                                    attnOut.data() +
                                            static_cast<size_t>(qHead) * headDim);
                        });
                if (gpuProf) {
                    fAttnLoopMs += std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - fAttnT)
                                           .count();
                }

                mm(w.attnO, attnOut.data(), tc.blockOut);
            }

            if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                std::fprintf(stderr, "[qw4] L%u block rms=%.6f\n", layer, l2(tc.blockOut, blockOut.size()));
            }
            hcCombineInto(tc.res, tc.blockOut, tc.inject);

            // ---- FFN mixer + MoE ----
            hcMix(tc.res, w.qwen4HcFfnNorm, w.qwen4HcFfnDown,
                  w.qwen4HcFfnUp, tc.mix, tc.inject);
            if (qw4Trace && (layer < 3 || layer == nLayer - 2)) {
                std::fprintf(stderr, "[qw4] L%u ffnmix rms=%.6f\n", layer, l2(tc.mix, mix.size()));
            }
        };

        // ---- layer-major batched prefill path ----------------------------
        // The token-major loop below is correct but feeds the prompt one token
        // at a time, so every token re-reads the expert slices it routes to and
        // prefill is PCIe-bound.  This path runs a whole layer for every token
        // first (the GDN recurrence, the KV append and the PLE conv window stay
        // in token order, so the result is unchanged), then gathers the tokens
        // that route to each expert and runs ONE grouped GEMM per expert
        // (gemmGrouped) instead of one staged GEMV per (token, expert).
        // Decode (N == 1) and TINYCODER_QWEN4_BATCH=0 keep the token-major path.
        const bool useBatch =
                useGpu && tokens.size() > 1 &&
                (std::getenv("TINYCODER_QWEN4_BATCH") == nullptr ||
                 std::getenv("TINYCODER_QWEN4_BATCH")[0] != '0');
#ifdef USE_CUDA
        if (useBatch) {
            const size_t N = tokens.size();
            for (size_t ti = 0; ti < N; ++ti) {
                const int32_t tok = tokens[ti];
                if (tok < 0 ||
                    tok >= static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                    std::cerr << "[TinyCoder] qwen4exp: token " << tok
                              << " outside the embedding table" << std::endl;
                    return tinycoder::Array<float>{};
                }
            }
            // Pre-append the prompt so pleEmbedding sees its predecessors; the
            // lookup only ever reads indices < pos, so this is identical to
            // appending after each token's pass.
            for (size_t ti = 0; ti < N; ++ti) qwen4Tokens_.push_back(tokens[ti]);

            std::vector<float> resAll(N * hcDim, 0.0f);
            std::vector<float> mixAll(N * H, 0.0f);
            std::vector<float> injectAll(N * hc, 0.0f);
            std::vector<float> blockOutAll(N * H, 0.0f);
            std::vector<float> ffnOutAll(N * H, 0.0f);
            std::vector<float> moeAccAll(N * H, 0.0f);
            std::vector<float> groupX(N * H, 0.0f);
            std::vector<float> groupG(N * c.expertFeedForwardLength, 0.0f);
            std::vector<float> groupU(N * c.expertFeedForwardLength, 0.0f);
            std::vector<float> groupD(N * H, 0.0f);
            std::vector<float> moeShexpG(N, 0.0f);
            std::vector<float> routerLogitsAll(N * c.expertCount, 0.0f);
            std::vector<uint32_t> tokExpert(N * c.expertUsedCount, 0);
            std::vector<float> tokWeight(N * c.expertUsedCount, 0.0f);

            // Layer-major front scratch: per-token copies of the vectors the
            // batched projections produce/consume.
            std::vector<float> xnAll(N * hcDim, 0.0f);
            std::vector<float> loInjAll(N * (hcLR + hc), 0.0f);
            std::vector<float> loAll(N * hcLR, 0.0f);
            std::vector<float> hcGateAll(N * hcDim, 0.0f);
            std::vector<float> qkvzAll(N * (qkvDim + valueDim), 0.0f);
            std::vector<float> betaAlphaAll(N * 2 * nVHeads, 0.0f);
            std::vector<float> gdnGatedAll(N * dInner, 0.0f);
            std::vector<float> qgAll(
                    N * static_cast<size_t>(nHeads) * 2 * headDim, 0.0f);
            std::vector<float> kAll(
                    N * static_cast<size_t>(nKVHeads) * headDim, 0.0f);
            std::vector<float> vAll(
                    N * static_cast<size_t>(nKVHeads) * headDim, 0.0f);
            std::vector<float> attnOutAll(
                    N * static_cast<size_t>(nHeads) * headDim, 0.0f);
            const uint32_t nTok = static_cast<uint32_t>(N);
            // GDN: the conv window as one padded array ([state | qkv rows]),
            // per-token conv output and normalised q/k/v, per-token beta and
            // decay.  Attention: compacted Q (one RoPE call for the prompt)
            // and one softmax accumulator per (token, query head).
            std::vector<float> convPad((static_cast<size_t>(convKernel - 1) + N) *
                                               convChannels,
                                       0.0f);
            std::vector<float> convOutAll(N * convChannels, 0.0f);
            std::vector<float> qNAll(N * static_cast<size_t>(nVHeads) * headK, 0.0f);
            std::vector<float> kNAll(N * static_cast<size_t>(nVHeads) * headK, 0.0f);
            std::vector<float> vNAll(N * static_cast<size_t>(nVHeads) * headV, 0.0f);
            std::vector<float> betaAll(N * nVHeads, 0.0f);
            std::vector<float> gateVAll(N * nVHeads, 0.0f);
            std::vector<float> qAll(N * static_cast<size_t>(nHeads) * headDim, 0.0f);
            std::vector<float> attnAccAll(
                    N * static_cast<size_t>(nHeads) * headDim, 0.0f);

            // The hyper-connection mixer for all N tokens: per-stream RMSNorm,
            // batched down projection, silu, batched up projection, then the
            // gated per-stream mean.  Identical arithmetic to hcMix, hoisted so
            // its two GEMMs batch across the prompt.
            auto hcMixBatch = [&](const tinycoder::Array<float> &normW,
                                  const QuantizedMatrix &down,
                                  const QuantizedMatrix &up, std::string &gerr) {
                // Token loops go to the pool: the per-stream RMSNorm and the
                // gated mean are 2 x 8192 floats per token per layer, which is
                // seconds per pass when run on one thread.
                ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                    for (uint32_t s = 0; s < hc; ++s) {
                        qw4StreamNorm(resAll.data() + ti * hcDim +
                                              static_cast<size_t>(s) * H,
                                      xnAll.data() + ti * hcDim +
                                              static_cast<size_t>(s) * H,
                                      normW.data() + static_cast<size_t>(s) * H,
                                      H);
                    }
                });
                if (!bmm(down, xnAll.data(), loInjAll.data(), nTok, gerr)) {
                    return false;
                }
                const float invHc = 1.0f / static_cast<float>(hc);
                ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                    float *li = loInjAll.data() + ti * (hcLR + hc);
                    for (uint32_t i = 0; i < hcLR + hc; ++i) li[i] *= invHc;
                    std::memcpy(loAll.data() + ti * hcLR, li,
                                hcLR * sizeof(float));
                    std::memcpy(injectAll.data() + ti * hc, li + hcLR,
                                hc * sizeof(float));
                    siluSIMD(loAll.data() + ti * hcLR, hcLR);
                });
                if (!bmm(up, loAll.data(), hcGateAll.data(), nTok, gerr)) {
                    return false;
                }
                ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                    const float *x = xnAll.data() + ti * hcDim;
                    const float *g = hcGateAll.data() + ti * hcDim;
                    float *om = mixAll.data() + ti * H;
                    for (uint32_t i = 0; i < H; ++i) {
                        float acc = 0.0f;
                        for (uint32_t s = 0; s < hc; ++s) {
                            const size_t idx = static_cast<size_t>(s) * H + i;
                            acc += x[idx] * qw4Sigmoid(g[idx]);
                        }
                        om[i] = acc * invHc;
                    }
                });
                if (dumpMixTag != nullptr) {
                    dumpMix(dumpMixTag, xnAll.data(), loInjAll.data(),
                            hcGateAll.data(), mixAll.data());
                }
                return true;
            };
            for (size_t ti = 0; ti < N; ++ti) {
                const auto embRow = quantizedEmbeddings_.getRow(tokens[ti]);
                for (uint32_t s = 0; s < hc; ++s) {
                    std::memcpy(resAll.data() + ti * hcDim +
                                        static_cast<size_t>(s) * H,
                                embRow.data(), H * sizeof(float));
                }
                if (!qw4Dump.empty()) {
                    std::memcpy(qw4DumpInit.data() + ti * hcDim,
                                resAll.data() + ti * hcDim, hcDim * sizeof(float));
                }
            }

            for (uint32_t layer = 0; layer + 1 < nLayer; ++layer) {
                const LayerWeights &w = layers_[layer];
                const auto bgT0 = std::chrono::steady_clock::now();
                // Layer-major front: each dense projection sees every prompt
                // token in one batched call, and only the stateful parts (the
                // PLE conv window, the GDN recurrence, the KV append and the
                // softmax) walk the tokens in order.  Same arithmetic as
                // runFront, phase by phase.
                std::string gerr;
                const bool frontOk = [&]() -> bool {
                    if (layer == c.pleLayer) {
                        const auto fPleT = std::chrono::steady_clock::now();
                        for (size_t ti = 0; ti < N; ++ti) {
                            TokenCtx tc{resAll.data() + ti * hcDim,
                                        mixAll.data() + ti * H,
                                        injectAll.data() + ti * hc,
                                        blockOutAll.data() + ti * H,
                                        kvCache_.pos + ti, tokens[ti], ti};
                            pleBlock(w, tc);
                        }
                        if (gpuProf) {
                            fPleMs += std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() -
                                              fPleT)
                                              .count();
                        }
                    }
                    dumpMixTag = (layer == 0) ? "batch" : nullptr;
                    if (!hcMixBatch(w.qwen4HcAttnNorm, w.qwen4HcAttnDown,
                                    w.qwen4HcAttnUp, gerr)) {
                        dumpMixTag = nullptr;
                        std::fprintf(stderr,
                                     "[qwen4] batched attention mixer failed: %s\n",
                                     gerr.c_str());
                        return false;
                    }
                    dumpMixTag = nullptr;

                    if (c.qwen4Recurrent(layer)) {
                        // ---- gated delta net ----
                        auto &convState = kvCache_.q35ConvState[layer];
                        auto &gdnState = kvCache_.q35GdnState[layer];
                        if (!bmm(w.qwen4AttnQKVGate, mixAll.data(),
                                 qkvzAll.data(), nTok, gerr) ||
                            !bmm(w.qwen4SsmBetaAlpha, mixAll.data(),
                                 betaAlphaAll.data(), nTok, gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] batched GDN projection failed: "
                                         "%s\n",
                                         gerr.c_str());
                            return false;
                        }

                        // The conv window for token ti is [qkv(ti-3) .. qkv(ti)],
                        // with the first rows taken from the stored state, so
                        // every token's window is a slice of one padded array
                        // and the tokens are independent.  The state after the
                        // prompt is the last convKernel-1 rows of that array:
                        // the same thing the shift-per-token loop leaves.
                        const uint32_t convHist = convKernel - 1;
                        std::memcpy(convPad.data(), convState.data(),
                                    static_cast<size_t>(convHist) * convChannels *
                                            sizeof(float));
                        // The fused rows are qkvDim + valueDim wide (z, the
                        // sigmoid gate, follows q|k|v in each row), so the
                        // conv input is gathered with that stride.
                        for (uint32_t ti = 0; ti < nTok; ++ti) {
                            std::memcpy(
                                    convPad.data() +
                                            (static_cast<size_t>(convHist) +
                                             ti) *
                                                    convChannels,
                                    qkvzAll.data() +
                                            static_cast<size_t>(ti) *
                                                    (qkvDim + valueDim),
                                    qkvDim * sizeof(float));
                        }
                        const float *gdnConvW = reinterpret_cast<const float *>(
                                w.ssmConv1d.data.data());
                        ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                            const float *rows =
                                    convPad.data() +
                                    static_cast<size_t>(ti) * convChannels;
                            float *dst = convOutAll.data() +
                                         static_cast<size_t>(ti) * convChannels;
                            for (uint32_t ch = 0; ch < convChannels; ++ch) {
                                float acc = 0.0f;
                                for (uint32_t k = 0; k < convKernel; ++k) {
                                    acc += gdnConvW[static_cast<size_t>(ch) *
                                                            convKernel +
                                                    k] *
                                           rows[static_cast<size_t>(k) *
                                                        convChannels +
                                                ch];
                                }
                                dst[ch] = acc;
                            }
                            siluSIMD(dst, convChannels);
                        });
                        std::memcpy(convState.data(),
                                    convPad.data() +
                                            static_cast<size_t>(nTok) *
                                                    convChannels,
                                    static_cast<size_t>(convHist) *
                                            convChannels * sizeof(float));

                        // Per-token scalars first, then the head-parallel part.
                        const float *dtBias = w.ssmDtBiasFull.data();
                        const float *ssmA = w.ssmABroadcast.data();
                        for (uint32_t ti = 0; ti < nTok; ++ti) {
                            const float *ba = betaAlphaAll.data() +
                                              static_cast<size_t>(ti) * 2 *
                                                      nVHeads;
                            float *betaRow = betaAll.data() +
                                             static_cast<size_t>(ti) * nVHeads;
                            float *gateRow = gateVAll.data() +
                                             static_cast<size_t>(ti) * nVHeads;
                            for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                                betaRow[hv] = qw4Sigmoid(ba[hv]);
                                const float a =
                                        qw4Softplus(ba[nVHeads + hv] + dtBias[hv]);
                                gateRow[hv] = a * ssmA[hv];
                            }
                        }

                        // L2-norm per k-head and pair value heads (grouped
                        // order, see runFront): tokens are independent here.
                        const auto fGdnT = std::chrono::steady_clock::now();
                        ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                            const float *convRow =
                                    convOutAll.data() +
                                    static_cast<size_t>(ti) * convChannels;
                            const float *convQ = convRow;
                            const float *convK = convRow + keyDim;
                            const float *convV = convRow + 2 * keyDim;
                            const size_t row = static_cast<size_t>(ti) * nVHeads;
                            for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                                const uint32_t hk = hv % nKHeads;
                                const float *qSrc =
                                        convQ + static_cast<size_t>(hk) * headK;
                                const float *kSrc =
                                        convK + static_cast<size_t>(hk) * headK;
                                double sq = 0.0, sk = 0.0;
                                for (uint32_t d = 0; d < headK; ++d) {
                                    sq += static_cast<double>(qSrc[d]) * qSrc[d];
                                    sk += static_cast<double>(kSrc[d]) * kSrc[d];
                                }
                                const float iq = static_cast<float>(
                                        1.0 / std::sqrt(std::max(
                                                      sq, static_cast<double>(eps))));
                                const float ik = static_cast<float>(
                                        1.0 / std::sqrt(std::max(
                                                      sk, static_cast<double>(eps))));
                                float *qDst = qNAll.data() + (row + hv) * headK;
                                float *kDst = kNAll.data() + (row + hv) * headK;
                                for (uint32_t d = 0; d < headK; ++d) {
                                    qDst[d] = qSrc[d] * iq;
                                    kDst[d] = kSrc[d] * ik;
                                }
                                std::memcpy(vNAll.data() + (row + hv) * headV,
                                            convV + static_cast<size_t>(hv) *
                                                            headV,
                                            headV * sizeof(float));
                            }
                        });
                        if (layer == 0) {
                            dumpF32("conv_output_silu-0", convOutAll.data(),
                                    convChannels);
                            dumpF32("beta_sigmoid-0", betaAll.data(), nVHeads);
                            dumpF32("q_conv_predelta-0", qNAll.data(),
                                    nVHeads * headK);
                            dumpF32("k_conv_predelta-0", kNAll.data(),
                                    nVHeads * headK);
                            dumpF32("v_conv_predelta-0", vNAll.data(),
                                    nVHeads * headV);
                        }

                        // gated delta net recurrence (state stored transposed:
                        // M[j*headV + i] = S[i][j]).  One value head per task
                        // as in runFront, but each task now walks the whole
                        // prompt: a head's state depends only on that head's
                        // earlier tokens, so this is one dispatch per layer
                        // instead of one per token, and the per-head arithmetic
                        // and its order are unchanged.
                        const float gdnScale =
                                1.0f / std::sqrt(static_cast<float>(headV));
                        ThreadPool::current().parallelForChunks(
                                nVHeads, [&](uint32_t hv) {
                                    // One value head per task, each walking the
                                    // whole prompt: a head's state depends only
                                    // on that head's earlier tokens.
                                    for (uint32_t ti = 0; ti < nTok; ++ti) {
                                        const size_t row =
                                                static_cast<size_t>(ti) * nVHeads;
                                        gdnHeadStep(
                                                gdnState.data() +
                                                        static_cast<size_t>(hv) *
                                                                headV * headV,
                                                qNAll.data() + (row + hv) * headK,
                                                kNAll.data() + (row + hv) * headK,
                                                vNAll.data() + (row + hv) * headV,
                                                qkvzAll.data() +
                                                        static_cast<size_t>(ti) *
                                                                (qkvDim + valueDim) +
                                                        qkvDim +
                                                        static_cast<size_t>(hv) *
                                                                headV,
                                                betaAll.data()[row + hv],
                                                std::exp(gateVAll.data()[row + hv]),
                                                gdnScale, w.ssmNorm.data(),
                                                gdnOut.data() +
                                                        static_cast<size_t>(hv) *
                                                                headV,
                                                gdnNorm.data() +
                                                        static_cast<size_t>(hv) *
                                                                headV,
                                                gdnGatedAll.data() +
                                                        static_cast<size_t>(ti) *
                                                                dInner +
                                                        static_cast<size_t>(hv) *
                                                                headV);
                                    }
                                });
                        if (gpuProf) {
                            fGdnRecMs +=
                                    std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() -
                                            fGdnT)
                                            .count();
                        }
                        if (layer == 0) {
                            dumpF32("final_output-0", gdnGatedAll.data(),
                                    dInner);
                        }
                        if (!bmm(w.ssmOut, gdnGatedAll.data(),
                                 blockOutAll.data(), nTok, gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] batched ssm_out failed: %s\n",
                                         gerr.c_str());
                            return false;
                        }
                        if (layer == 0) {
                            dumpF32("linear_attn_out-0", blockOutAll.data(), H);
                        }
                    } else {
                        // ---- full attention with the Q+gated projection ----
                        const size_t qgStride =
                                static_cast<size_t>(nHeads) * 2 * headDim;
                        if (!bmm(w.attnQ, mixAll.data(), qgAll.data(), nTok,
                                 gerr) ||
                            !bmm(w.attnK, mixAll.data(), kAll.data(), nTok,
                                 gerr) ||
                            !bmm(w.attnV, mixAll.data(), vAll.data(), nTok,
                                 gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] batched attention projection "
                                         "failed: %s\n",
                                         gerr.c_str());
                            return false;
                        }
                        // Q is compacted out of the interleaved [q | gate]
                        // rows so the whole prompt's RoPE is one call.
                        ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                            const float *qgRow =
                                    qgAll.data() +
                                    static_cast<size_t>(ti) * qgStride;
                            float *qDst = qAll.data() +
                                          static_cast<size_t>(ti) * nHeads *
                                                  headDim;
                            for (uint32_t h = 0; h < nHeads; ++h) {
                                rmsNormSIMD(
                                        qgRow + static_cast<size_t>(h) * 2 *
                                                        headDim,
                                        qDst + static_cast<size_t>(h) *
                                                        headDim,
                                        w.attnQNorm.data(), headDim);
                            }
                            float *kDst = kAll.data() +
                                          static_cast<size_t>(ti) * nKVHeads *
                                                  headDim;
                            for (uint32_t h = 0; h < nKVHeads; ++h) {
                                rmsNormSIMD(kDst + static_cast<size_t>(h) *
                                                            headDim,
                                            kDst + static_cast<size_t>(h) *
                                                            headDim,
                                            w.attnKNorm.data(), headDim);
                            }
                        });
                        const uint32_t pos0 = static_cast<uint32_t>(kvCache_.pos);
                        if (config_.headDim == headDim) {
                            applyMRoPE(qAll.data(), kAll.data(), nTok, nTok,
                                       nHeads, nKVHeads, pos0);
                        } else {
                            for (uint32_t ti = 0; ti < nTok; ++ti) {
                                applyMRoPE(qAll.data() +
                                                   static_cast<size_t>(ti) *
                                                           nHeads * headDim,
                                           kAll.data() +
                                                   static_cast<size_t>(ti) *
                                                           nKVHeads * headDim,
                                           1, 1, nHeads, nKVHeads,
                                           pos0 + ti);
                            }
                        }
                        const uint32_t maxSeq = c.maxSeqLen;
                        float *kCache = kvCache_.k.data() +
                                        static_cast<size_t>(hostKvSlot(layer)) *
                                                maxSeq * nKVHeads * headDim;
                        float *vCache = kvCache_.v.data() +
                                        static_cast<size_t>(hostKvSlot(layer)) *
                                                maxSeq * nKVHeads * headDim;
                        std::memcpy(kCache + static_cast<size_t>(pos0) *
                                                     nKVHeads * headDim,
                                    kAll.data(),
                                    static_cast<size_t>(nTok) * nKVHeads *
                                            headDim * sizeof(float));
                        std::memcpy(vCache + static_cast<size_t>(pos0) *
                                                     nKVHeads * headDim,
                                    vAll.data(),
                                    static_cast<size_t>(nTok) * nKVHeads *
                                            headDim * sizeof(float));

                        const auto fAttnT = std::chrono::steady_clock::now();
                        // One (token, query head) pair per task: every pair
                        // owns its softmax accumulator and its output slice,
                        // and reads only the KV rows at or before its token,
                        // which are all stored by now.  The dynamic index
                        // keeps the longer (later-token) rows from piling up
                        // on one thread.
                        ThreadPool::current().parallelFor(
                                0, nTok * nHeads, [&](uint32_t idx) {
                                    const uint32_t ti = idx / nHeads;
                                    const uint32_t qHead = idx % nHeads;
                                    attnHeadStep(
                                            qAll.data() +
                                                    static_cast<size_t>(ti) *
                                                            nHeads * headDim +
                                                    static_cast<size_t>(qHead) *
                                                            headDim,
                                            kCache, vCache, qHead / nGroups,
                                            pos0 + ti + 1,
                                            qgAll.data() +
                                                    static_cast<size_t>(ti) *
                                                            qgStride +
                                                    static_cast<size_t>(qHead) * 2 *
                                                            headDim +
                                                    headDim,
                                            attnAccAll.data() +
                                                    static_cast<size_t>(idx) *
                                                            headDim,
                                            attnOutAll.data() +
                                                    static_cast<size_t>(ti) *
                                                            nHeads * headDim +
                                                    static_cast<size_t>(qHead) *
                                                            headDim);
                                });
                        if (gpuProf) {
                            fAttnLoopMs +=
                                    std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() -
                                            fAttnT)
                                            .count();
                        }
                        if (!bmm(w.attnO, attnOutAll.data(),
                                 blockOutAll.data(), nTok, gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] batched attn_output failed: "
                                         "%s\n",
                                         gerr.c_str());
                            return false;
                        }
                    }

                    ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
                        hcCombineInto(resAll.data() + ti * hcDim,
                                      blockOutAll.data() + ti * H,
                                      injectAll.data() + ti * hc);
                    });
                    if (!hcMixBatch(w.qwen4HcFfnNorm, w.qwen4HcFfnDown,
                                    w.qwen4HcFfnUp, gerr)) {
                        std::fprintf(stderr,
                                     "[qwen4] batched FFN mixer failed: %s\n",
                                     gerr.c_str());
                        return false;
                    }
                    return true;
                }();
                if (!frontOk) gpuFailed = true;
                if (gpuProf) {
                    bgMsFront += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - bgT0)
                                         .count();
                }
                if (gpuFailed) break;

                const uint32_t E = c.expertCount;
                const uint32_t K = c.expertUsedCount;
                const uint32_t FF = c.expertFeedForwardLength;

                const auto bgT1 = std::chrono::steady_clock::now();
                // Router logits for the whole prompt in one call; the
                // softmax / top-k / renormalise below is the token-major code
                // on the same per-token row.
                if (!bmm(w.ffnGateInpMoe, mixAll.data(), routerLogitsAll.data(),
                         nTok, gerr)) {
                    std::fprintf(stderr, "[qwen4] batched router failed: %s\n",
                                 gerr.c_str());
                    gpuFailed = true;
                    break;
                }
                for (size_t ti = 0; ti < N; ++ti) {
                    float *routerRow = routerLogitsAll.data() + ti * E;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (uint32_t e = 0; e < E; ++e) mx = std::max(mx, routerRow[e]);
                    double sum = 0.0;
                    for (uint32_t e = 0; e < E; ++e) {
                        moeProbs[e] = std::exp(routerRow[e] - mx);
                        sum += moeProbs[e];
                    }
                    const float invSum = static_cast<float>(1.0 / sum);
                    for (uint32_t e = 0; e < E; ++e) moeProbs[e] *= invSum;
                    for (uint32_t e = 0; e < E; ++e) moeScored[e] = {moeProbs[e], e};
                    std::partial_sort(moeScored.begin(), moeScored.begin() + K,
                                      moeScored.end(),
                                      [](const auto &a, const auto &b) {
                                          return a.first > b.first;
                                      });
                    double wsum = 0.0;
                    for (uint32_t r = 0; r < K; ++r) wsum += moeScored[r].first;
                    const float invW = static_cast<float>(
                            1.0 / std::max(wsum, 6.103515625e-05));
                    for (uint32_t r = 0; r < K; ++r) {
                        tokExpert[ti * K + r] = moeScored[r].second;
                        tokWeight[ti * K + r] = moeScored[r].first * invW;
                    }
                }
                std::fill(moeAccAll.begin(), moeAccAll.end(), 0.0f);

                // CSR: expert -> the (token, rank) items routed to it.
                std::vector<uint32_t> start(E + 1, 0);
                for (size_t ti = 0; ti < N; ++ti) {
                    for (uint32_t r = 0; r < K; ++r) ++start[tokExpert[ti * K + r] + 1];
                }
                for (uint32_t e = 0; e < E; ++e) start[e + 1] += start[e];
                std::vector<uint32_t> cursor(start.begin(), start.end());
                std::vector<std::pair<uint32_t, uint32_t>> items(N * K);
                for (size_t ti = 0; ti < N; ++ti) {
                    for (uint32_t r = 0; r < K; ++r) {
                        const uint32_t e = tokExpert[ti * K + r];
                        items[cursor[e]++] = {static_cast<uint32_t>(ti), r};
                    }
                }
                if (gpuProf) {
                    bgMsRoute += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - bgT1)
                                         .count();
                }

                const uint32_t gbs = ggmlBlockSize(w.ffnGateExps.type);
                const uint64_t gbpr =
                        (static_cast<uint64_t>(w.ffnGateExps.cols) + gbs - 1) / gbs;
                const uint32_t gateRowBytes =
                        static_cast<uint32_t>(gbpr * ggmlTypeSize(w.ffnGateExps.type));
                const uint32_t dbs = ggmlBlockSize(w.ffnDownExpsMoe.type);
                const uint64_t dbpr =
                        (static_cast<uint64_t>(w.ffnDownExpsMoe.cols) + dbs - 1) / dbs;
                const uint32_t downRowBytes =
                        static_cast<uint32_t>(dbpr * ggmlTypeSize(w.ffnDownExpsMoe.type));

                const auto bgT2 = std::chrono::steady_clock::now();
                for (uint32_t e = 0; e < E && !gpuFailed; ++e) {
                    const uint32_t b = start[e], en = start[e + 1];
                    const uint32_t m = en - b;
                    if (m == 0) continue;
                    for (uint32_t i = 0; i < m; ++i) {
                        const uint32_t ti = items[b + i].first;
                        std::memcpy(groupX.data() + static_cast<size_t>(i) * H,
                                    mixAll.data() + static_cast<size_t>(ti) * H,
                                    H * sizeof(float));
                    }
                    bool ok = qwen4GpuModel()->gemmGrouped(
                            w.ffnGateExps.type, w.ffnGateExps.data.data(),
                            gateRowBytes, e * FF, FF, w.ffnGateExps.cols, m,
                            groupX.data(), groupG.data(), gerr);
                    ok = ok && qwen4GpuModel()->gemmGrouped(
                                       w.ffnUpExps.type, w.ffnUpExps.data.data(),
                                       gateRowBytes, e * FF, FF, w.ffnUpExps.cols, m,
                                       groupX.data(), groupU.data(), gerr);
                    if (ok) {
                        for (uint32_t i = 0; i < m; ++i) {
                            for (uint32_t j = 0; j < FF; ++j) {
                                const float g = groupG[static_cast<size_t>(i) * FF + j];
                                groupG[static_cast<size_t>(i) * FF + j] =
                                        (g / (1.0f + std::exp(-g))) *
                                        groupU[static_cast<size_t>(i) * FF + j];
                            }
                        }
                        ok = qwen4GpuModel()->gemmGrouped(
                                w.ffnDownExpsMoe.type, w.ffnDownExpsMoe.data.data(),
                                downRowBytes, e * H, H, w.ffnDownExpsMoe.cols, m,
                                groupG.data(), groupD.data(), gerr);
                    }
                    if (!ok) {
                        std::fprintf(stderr,
                                     "[qwen4] batched expert GEMM failed: %s\n",
                                     gerr.c_str());
                        gpuFailed = true;
                        break;
                    }
                    for (uint32_t i = 0; i < m; ++i) {
                        const uint32_t ti = items[b + i].first;
                        const uint32_t r = items[b + i].second;
                        const float rw = tokWeight[ti * K + r];
                        const float *d = groupD.data() + static_cast<size_t>(i) * H;
                        float *acc = moeAccAll.data() + static_cast<size_t>(ti) * H;
                        for (uint32_t j = 0; j < H; ++j) acc[j] += rw * d[j];
                    }
                    if (gpuProf) bgGemmCalls += 3;
                }
                if (gpuProf) {
                    bgMsGemm += std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - bgT2)
                                        .count();
                }

                // Shared expert: dense over all tokens, so no gather.
                const auto bgT3 = std::chrono::steady_clock::now();
                if (!gpuFailed && !w.ffnGateShexp.empty() &&
                    !w.ffnUpShexp.empty() && !w.ffnDownShexp.empty()) {
                    const uint32_t SFF = c.expertSharedFeedForwardLength;
                    const uint32_t sbs = ggmlBlockSize(w.ffnGateShexp.type);
                    const uint64_t sbpr =
                            (static_cast<uint64_t>(w.ffnGateShexp.cols) + sbs - 1) / sbs;
                    const uint32_t sRowBytes = static_cast<uint32_t>(
                            sbpr * ggmlTypeSize(w.ffnGateShexp.type));
                    if (!w.ffnGateInpShexp.empty()) {
                        if (!bmm(w.ffnGateInpShexp, mixAll.data(),
                                 moeShexpG.data(), nTok, gerr)) {
                            std::fprintf(stderr,
                                         "[qwen4] batched shexp gate failed: %s\n",
                                         gerr.c_str());
                            gpuFailed = true;
                        }
                    }
                    bool ok = !gpuFailed &&
                              qwen4GpuModel()->gemmGrouped(
                                      w.ffnGateShexp.type, w.ffnGateShexp.data.data(), sRowBytes,
                                      0, SFF, w.ffnGateShexp.cols, static_cast<uint32_t>(N),
                                      mixAll.data(), groupG.data(), gerr);
                    ok = ok && qwen4GpuModel()->gemmGrouped(
                                       w.ffnUpShexp.type, w.ffnUpShexp.data.data(),
                                       sRowBytes, 0, SFF, w.ffnUpShexp.cols,
                                       static_cast<uint32_t>(N), mixAll.data(),
                                       groupU.data(), gerr);
                    if (ok) {
                        for (size_t i = 0; i < static_cast<size_t>(N) * SFF; ++i) {
                            const float g = groupG[i];
                            groupG[i] = (g / (1.0f + std::exp(-g))) * groupU[i];
                        }
                        const uint32_t dsb = ggmlBlockSize(w.ffnDownShexp.type);
                        const uint64_t dpr =
                                (static_cast<uint64_t>(w.ffnDownShexp.cols) + dsb - 1) /
                                dsb;
                        const uint32_t dRowBytes = static_cast<uint32_t>(
                                dpr * ggmlTypeSize(w.ffnDownShexp.type));
                        ok = qwen4GpuModel()->gemmGrouped(
                                w.ffnDownShexp.type, w.ffnDownShexp.data.data(),
                                dRowBytes, 0, H, w.ffnDownShexp.cols,
                                static_cast<uint32_t>(N), groupG.data(),
                                groupD.data(), gerr);
                        if (ok) {
                            for (size_t ti = 0; ti < N; ++ti) {
                                const float sg =
                                        1.0f / (1.0f + std::exp(-moeShexpG[ti]));
                                const float *d = groupD.data() + ti * H;
                                float *acc = moeAccAll.data() + ti * H;
                                for (uint32_t j = 0; j < H; ++j) acc[j] += sg * d[j];
                            }
                        }
                    }
                    if (!ok) {
                        std::fprintf(stderr,
                                     "[qwen4] batched shared expert failed: %s\n",
                                     gerr.c_str());
                        gpuFailed = true;
                    }
                    if (gpuProf) bgGemmCalls += 3;
                }
                if (gpuProf) {
                    bgMsShexp += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - bgT3)
                                         .count();
                }
                if (gpuFailed) break;

                const auto bgT4 = std::chrono::steady_clock::now();
                for (size_t ti = 0; ti < N; ++ti) {
                    std::memcpy(ffnOutAll.data() + ti * H, moeAccAll.data() + ti * H,
                                H * sizeof(float));
                    hcCombineInto(resAll.data() + ti * hcDim,
                                  ffnOutAll.data() + ti * H,
                                  injectAll.data() + ti * hc);
                    if (!qw4Dump.empty()) {
                        std::memcpy(qw4Dump[layer].data() + ti * hcDim,
                                    resAll.data() + ti * hcDim, hcDim * sizeof(float));
                    }
                }
                if (gpuProf) {
                    bgMsCombine += std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - bgT4)
                                           .count();
                }
            }// layer

            if (!gpuFailed) {
                for (size_t ti = 0; ti < N; ++ti) {
                    std::vector<float> headMix(H, 0.0f);
                    hcMix(resAll.data() + ti * hcDim, qwen4OutputHcNorm,
                          qwen4OutputHcDown, qwen4OutputHcUp, headMix.data(), nullptr);
                    if (!qw4Dump.empty()) {
                        std::memcpy(qw4DumpHead.data() + ti * H, headMix.data(),
                                    H * sizeof(float));
                    }
                    const bool wantRow = computeAllLogits || ti + 1 == N;
                    if (wantRow) {
                        float *row =
                                logits.data() + (computeAllLogits ? ti * vocab : size_t(0));
                        if (!lmHead_.empty()) {
                            mm(lmHead_, headMix.data(), row);
                        } else {
                            for (uint32_t id = 0; id < vocab; ++id) {
                                row[id] = quantizedEmbeddings_.dotRow(headMix.data(), id);
                            }
                        }
                    }
                }
            }
        }
#endif// USE_CUDA

        if (!useBatch)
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

                if (gpuFailed) break;
                for (uint32_t layer = 0; layer + 1 < nLayer; ++layer) {
                    const LayerWeights &w = layers_[layer];

                    // ---- PLE block (before the attention mixer) ----
                    TokenCtx tc{res.data(), mix.data(), inject.data(),
                                blockOut.data(), pos, tok, ti};
                    runFront(layer, tc);
                    moeFfn(w, mix.data(), ffnOut.data());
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
                        mm(lmHead_, headMix.data(), row);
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

        if (gpuFailed) {
            std::cerr << "[qwen4] forward refused: a device GEMV failed and the "
                         "CPU fallback is disabled (TINYCODER_QWEN4_GPU_FALLBACK=1 "
                         "allows it)"
                      << std::endl;
            return tinycoder::Array<float>{};
        }
        if (gpuProf && gpuCalls > 0) {
            std::fprintf(stderr,
                         "[qwen4] gpu gemv: %llu calls in %.1f ms (%.0f us/call); "
                         "streamed %llu calls in %.1f ms (%.0f us/call, %.0f%%)\n",
                         static_cast<unsigned long long>(gpuCalls), gpuMsTotal,
                         gpuMsTotal * 1000.0 / static_cast<double>(gpuCalls),
                         static_cast<unsigned long long>(gpuStreamCalls),
                         gpuMsStream,
                         gpuStreamCalls ? gpuMsStream * 1000.0 /
                                                  static_cast<double>(gpuStreamCalls)
                                        : 0.0,
                         gpuMsTotal > 0.0 ? gpuMsStream * 100.0 / gpuMsTotal : 0.0);
        }
        if (gpuProf && bgGemmCalls > 0) {
            const double bgSum =
                    bgMsFront + bgMsRoute + bgMsGemm + bgMsShexp + bgMsCombine;
            std::fprintf(stderr,
                         "[qwen4] prefill breakdown: front %.1f ms, route %.1f ms, "
                         "expert-gemm %.1f ms (%llu calls, %.0f us/call), shexp "
                         "%.1f ms, combine %.1f ms; total %.1f ms\n",
                         bgMsFront, bgMsRoute, bgMsGemm,
                         static_cast<unsigned long long>(bgGemmCalls),
                         bgGemmCalls
                                 ? bgMsGemm * 1000.0 /
                                           static_cast<double>(bgGemmCalls)
                                 : 0.0,
                         bgMsShexp, bgMsCombine, bgSum);
            std::fprintf(stderr,
                         "[qwen4] front split: ple %.1f ms, gdn-rec %.1f ms, "
                         "attn-loop %.1f ms (front %.1f ms)\n",
                         fPleMs, fGdnRecMs, fAttnLoopMs, bgMsFront);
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
