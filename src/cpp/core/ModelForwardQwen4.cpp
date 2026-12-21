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
#include "gpu/Qwen4GdnState.hpp"
#include "GPUCompute.hpp"
#include "Qwen4Peer.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace tinycoder {

#ifdef USE_CUDA
    // Per-thread override for the qwen4 front's GPUModel: the main thread uses
    // the process-lifetime card-0 singleton, the peer worker sets its thread to
    // its own card-1 GPUModel.  The batch/token front code and its per-thread
    // helper caches then follow the card that owns the layer.
    thread_local gpu::GPUModel *g_qwen4FrontTlsModel = nullptr;
    void qwen4SetGpuModel(gpu::GPUModel *model) { g_qwen4FrontTlsModel = model; }
    namespace {
        /// @brief Process-lifetime device engine for the streamed/cached GPU
        /// path.  Default construction allocates nothing; the first GEMV grows
        /// the scratch and the resident-matrix cache.
        gpu::GPUModel *qwen4GpuModel() {
            if (g_qwen4FrontTlsModel != nullptr) return g_qwen4FrontTlsModel;
            static gpu::GPUModel *model = new gpu::GPUModel();
            return model;
        }


        /// @brief Page-locked float buffer for the qwen4exp batched-prefill GDN
        /// path.  The device recurrence reads q/k/v and writes its gated output
        /// directly from/to these buffers, so they must stay page-locked for
        /// async copies.
        struct Q4PinnedF32 {
            float *ptr = nullptr;
            bool alloc(size_t count) {
                if (ptr != nullptr) return true;
                void *p = nullptr;
                cudaError_t e = cudaHostAlloc(&p, count * sizeof(float),
                                              cudaHostAllocDefault);
                if (e != cudaSuccess) return false;
                ptr = static_cast<float *>(p);
                return true;
            }
            ~Q4PinnedF32() {
                if (ptr != nullptr) cudaFreeHost(ptr);
            }
            float *data() { return ptr; }
            const float *data() const { return ptr; }
        };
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


        struct TokenCtx {
            float *res;
            float *mix;
            float *inject;
            float *blockOut;
            size_t pos;
            int32_t tok;
            size_t ti;
        };
    }// namespace

}// namespace tinycoder

// The layer-major batched prefill (the useBatch branch of forwardQwen4) is a
// member template; its definition is included here, in this namespace, after
// the anonymous-namespace helpers it calls.
#include "ModelForwardQwen4Batch.hpp"

namespace tinycoder {

    tinycoder::Array<float> Model::forwardQwen4(const std::vector<int32_t> &tokens,
                                                bool computeAllLogits) {
        // This architecture is dispatched from Model::forward before its own
        // pool binding (it returns early), so bind the model's pool here: the
        // gated-delta-net recurrence below runs one value head per parallel
        // task.
        ThreadPoolBinding poolBinding(pool_.get());
#ifdef USE_CUDA
        Qwen4Peer::instance().setPool(pool_.get());
#endif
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
            qwen4PleConvHist_.assign((static_cast<size_t>(pleHist) + 1) * hcDim, 0.0f);
        }
        if (qwen4PleConvHist_.size() !=
            (static_cast<size_t>(pleHist) + 1) * hcDim) {
            qwen4PleConvHist_.assign((static_cast<size_t>(pleHist) + 1) * hcDim, 0.0f);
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

        // GPU-path diagnostics and strictness.  The CPU path is no longer a
        // silent fallback: a device failure refuses the forward unless
        // TINYCODER_QWEN4_GPU_FALLBACK=1.  TINYCODER_QWEN4_GPU_PROF=1 prints
        // per-call device GEMV cost.
        const bool gpuProf = std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr;
        const char *fbEnv = std::getenv("TINYCODER_QWEN4_GPU_FALLBACK");
        // Read only by the device GEMV helpers, which exist under USE_CUDA.
        [[maybe_unused]] const bool gpuFallback = fbEnv != nullptr && fbEnv[0] != '0';
        double gpuMsTotal = 0.0;
        // Device-only counters: updated by the USE_CUDA blocks, so unused in a
        // CPU-only build.
        [[maybe_unused]] double gpuMsStream = 0.0;
        double gpuMsGathered = 0.0;
        [[maybe_unused]] uint64_t gpuCalls = 0;
        [[maybe_unused]] uint64_t gpuStreamCalls = 0;
        [[maybe_unused]] uint64_t gpuGatheredCalls = 0;
        double gpuMsMoeDecode = 0.0;
        [[maybe_unused]] uint64_t gpuMoeDecodeCalls = 0;
        // Layer-major prefill breakdown (TINYCODER_QWEN4_GPU_PROF=1): the
        // per-token front, the router+CSR, the grouped expert GEMMs, the shared
        // expert, and the final combine.
        [[maybe_unused]] double bgMsFront = 0.0;
        [[maybe_unused]] double bgMsRoute = 0.0;
        [[maybe_unused]] double bgMsGemm = 0.0;
        [[maybe_unused]] double bgMsShexp = 0.0;
        [[maybe_unused]] double bgMsCombine = 0.0;
        // Front sub-parts: PLE block, the gated-delta-net recurrence, and the
        // full-attention score loop -- the O(headV^2) and O(seqLen) CPU work.
        double fPleMs = 0.0, fGdnRecMs = 0.0, fAttnLoopMs = 0.0;
        double dHcMixWallMs = 0.0, dHcMixGpuMs = 0.0;
        double dMoeWallMs = 0.0, dMoeGpuMs = 0.0;
        double dHeadWallMs = 0.0, dHeadGpuMs = 0.0;
        [[maybe_unused]] uint64_t bgGemmCalls = 0;
#ifdef USE_CUDA
        bool gpuFailed = false;
        // Token decode's N=1 device front: lets hcMix use the batch's device
        // hc_mix path (residual upload, device RMSNorm/down/up/gated mean,
        // host mix/inject download) instead of the two host GEMVs.
        bool tokenDevFront = false;
        // Token decode layer split (A/B, TINYCODER_QWEN4_LAYER_SPLIT=1):
        // card 0 runs layers 0-21, the peer thread runs 22-39 on its card-1
        // model and its full expert set; the residual stays in the host `res`
        // and each card's device front mirrors it per mixer.  The expert split
        // is disabled in this mode.
        static const bool tokenLayerSplitWanted = [] {
            const char *e = std::getenv("TINYCODER_QWEN4_LAYER_SPLIT");
            return e != nullptr && e[0] == '1';
        }();
        const bool tokenLayerSplit = tokenLayerSplitWanted &&
                                     qwen4PeerEnabled() && nLayer > 23u;
        const uint32_t tokenLayerSplitAt = 22u;
#endif

        auto hcMix = [&](const float *x, const tinycoder::Array<float> &normW,
                         const QuantizedMatrix &down, const QuantizedMatrix &up,
                         float *outMix, float *outInject) {
            const auto profT0 = std::chrono::steady_clock::now();
            const double profG0 = gpuMsTotal + gpuMsGathered;
#ifdef USE_CUDA
            if (tokenDevFront && dumpMixTag == nullptr && qw4Dump.empty()) {
                auto rowBytesOf = [](const QuantizedMatrix &m) {
                    const uint32_t bs = ggmlBlockSize(m.type);
                    const uint32_t ts = ggmlTypeSize(m.type);
                    const uint64_t bpr =
                            (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                    return static_cast<uint32_t>(bpr * ts);
                };
                std::string herr;
                if (qwen4GpuModel()->qwen4FrontResUpload(x, herr) &&
                    qwen4GpuModel()->qwen4HcMixBatchDev(
                            1, hc, H, hcLR, normW.data(), down.type,
                            down.data.data(), rowBytesOf(down), down.rows,
                            down.cols, up.type, up.data.data(),
                            rowBytesOf(up), up.rows, up.cols, outMix,
                            outInject, nullptr, nullptr, nullptr, herr)) {
                    if (gpuProf) {
                        dHcMixWallMs +=
                                std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() -
                                        profT0)
                                        .count();
                        dHcMixGpuMs += (gpuMsTotal + gpuMsGathered) - profG0;
                    }
                    return;
                }
                static bool reportedHcDev = false;
                if (!reportedHcDev) {
                    reportedHcDev = true;
                    std::fprintf(stderr,
                                 "[qwen4] token device hcMix unavailable, "
                                 "using host path: %s\n",
                                 herr.c_str());
                }
            }
#endif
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
            ThreadPool::current().parallelForSlab(0, H, [&](uint32_t i) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) {
                    const size_t idx = static_cast<size_t>(s) * H + i;
                    acc += xn[idx] * qw4Sigmoid(hcGate[idx]);
                }
                outMix[i] = acc * invHc;
            });
            if (dumpMixTag != nullptr) {
                dumpMix(dumpMixTag, xn.data(), loInj.data(), hcGate.data(),
                        outMix);
            }
            if (gpuProf) {
                dHcMixWallMs += std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() -
                                        profT0)
                                        .count();
                dHcMixGpuMs += (gpuMsTotal + gpuMsGathered) - profG0;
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

        // ---- GPU path selection -------------------------------------------
        // The 30 GB checkpoint cannot be resident on an 11 GB card, so this is
        // the streamed shape: whole matrices and MoE expert matrices are
        // cached on the device up to a byte budget (7 GiB on small cards; on
        // >= 24 GiB cards the free VRAM minus headroom, which holds every
        // dense and expert matrix) and uncached expert row slices stream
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

                // Log the cache budget for debugging
                const char *cacheEnv = std::getenv("TINYCODER_QWEN4_GPU_CACHE_MB");
                if (cacheEnv != nullptr) {
                    std::fprintf(stderr,
                                 "[qwen4] Cache budget: %s MB (from environment)\n",
                                 cacheEnv);
                } else {
                    // Query the actual budget that was set
                    // The budget is set in ensureStreamCacheBudget() which is called
                    // on first use. We'll log a message about adaptive selection.
                    std::fprintf(stderr,
                                 "[qwen4] Cache budget: adaptive (set on first GPU use)\n");
                }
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
        // Several whole matrices sharing one activation (decode qwen4exp):
        // one upload, one activation quantize, one download and sync.
        auto mmMulti = [&](const float *x,
                           std::initializer_list<std::pair<const QuantizedMatrix *, float *>> mats) {
#ifdef USE_CUDA
            if (useGpu) {
                std::vector<gpu::GPUModel::GemvMultiDesc> descs;
                bool okAll = true;
                for (const auto &p: mats) {
                    const QuantizedMatrix &m = *p.first;
                    if (m.empty()) {
                        okAll = false;
                        break;
                    }
                    const uint32_t bs = ggmlBlockSize(m.type);
                    const uint32_t ts = ggmlTypeSize(m.type);
                    if (bs == 0 || ts == 0) {
                        okAll = false;
                        break;
                    }
                    const uint64_t bpr =
                            (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                    gpu::GPUModel::GemvMultiDesc d;
                    d.ggmlType = m.type;
                    d.hostW = m.data.data();
                    d.rowBytes = static_cast<uint32_t>(bpr * ts);
                    d.rows = m.rows;
                    d.cols = m.cols;
                    d.hostOut = p.second;
                    descs.push_back(d);
                }
                if (okAll && !descs.empty()) {
                    std::string gerr;
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok = qwen4GpuModel()->gemvMulti(
                            descs.data(), static_cast<uint32_t>(descs.size()),
                            x, gerr);
                    if (gpuProf) {
                        gpuMsTotal += std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() -
                                              t0)
                                              .count();
                        ++gpuCalls;
                    }
                    if (ok) return;
                    static bool reportedM = false;
                    if (!reportedM) {
                        reportedM = true;
                        std::fprintf(stderr, "[qwen4] gemvMulti failed: %s\n",
                                     gerr.c_str());
                    }
                }
            }
#endif
            for (const auto &p: mats) {
                const QuantizedMatrix &m = *p.first;
                if (!m.empty()) mmRows(m, x, 0, m.rows, p.second);
            }
        };

        // The batched layer-major prefill that calls bmm is device-only, so the
        // lambda is compiled only with CUDA; otherwise it is dead code.
#ifdef USE_CUDA
        // Batched projection: out[mRows][rows] = W(rows x cols) @ x[mRows][cols].
        // The layer-major prefill applies each front matrix to all N prompt
        // tokens in one call, so the N per-token gemvStream round-trips collapse
        // to one staged upload + one batched GEMM + one sync per matrix per
        // layer.  The GEMM kernel is the same launchQGemm the expert path uses.
        auto bmmDev = [&](const QuantizedMatrix &m, const float *xAll,
                          const float *devX, float *outAll, uint32_t mRows,
                          std::string &gerr) -> bool {
#ifdef USE_CUDA
            if (useGpu && !m.empty()) {
                const uint32_t bs = ggmlBlockSize(m.type);
                const uint32_t ts = ggmlTypeSize(m.type);
                const uint64_t bpr =
                        (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = qwen4GpuModel()->gemmGrouped(
                        m.type, m.data.data(), static_cast<uint32_t>(bpr * ts), 0,
                        m.rows, m.cols, mRows, xAll, outAll, gerr, devX);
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
            // CPU-only build: the device path above is compiled out.
            (void) devX;
            (void) gerr;
            for (uint32_t i = 0; i < mRows; ++i) {
                m.matMulVec(xAll + static_cast<size_t>(i) * m.cols,
                            outAll + static_cast<size_t>(i) * m.rows);
            }
            return true;
        };
        auto bmm = [&](const QuantizedMatrix &m, const float *xAll, float *outAll,
                       uint32_t mRows, std::string &gerr) -> bool {
            return bmmDev(m, xAll, nullptr, outAll, mRows, gerr);
        };
        // Batched projection whose result stays on the device (for the
        // device-resident GDN front / hc_combine chain): no D2H copy, no sync.
        auto bmmDevOut = [&](const QuantizedMatrix &m, const float *xAll,
                             const float *devX, float *devOut,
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
                        m.rows, m.cols, mRows, xAll, nullptr, gerr, devX,
                        devOut);
                if (gpuProf) {
                    gpuMsTotal += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count();
                    ++gpuCalls;
                }
                if (ok) return true;
                static bool reportedBO = false;
                if (!reportedBO) {
                    reportedBO = true;
                    std::fprintf(stderr,
                                 "[qwen4] device-output batched gemm FAILED: "
                                 "%s (reported once)\n",
                                 gerr.c_str());
                }
                return false;
            }
#endif
            (void) m;
            (void) xAll;
            (void) devX;
            (void) devOut;
            (void) mRows;
            (void) gerr;
            return false;
        };
#endif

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
        std::vector<float> moeDownAll(static_cast<size_t>(c.expertUsedCount) * H,
                                      0.0f);
        std::vector<const uint8_t *> moeGateSlices(c.expertUsedCount, nullptr);
        std::vector<const uint8_t *> moeUpSlices(c.expertUsedCount, nullptr);
        std::vector<const uint8_t *> moeDownSlices(c.expertUsedCount, nullptr);
        std::vector<uint32_t> moeExpertIds(c.expertUsedCount, 0);
        std::vector<float> moeExpertW(c.expertUsedCount, 0.0f);
        auto qw4RowBytes = [](const QuantizedMatrix &m) -> uint32_t {
            const uint32_t bs = ggmlBlockSize(m.type);
            const uint32_t ts = ggmlTypeSize(m.type);
            const uint64_t bpr =
                    (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
            return static_cast<uint32_t>(bpr * ts);
        };
#ifndef USE_CUDA
        // Read only by the fused MoE decode call, which exists under USE_CUDA.
        (void) qw4RowBytes;
#endif
        auto moeFfn = [&](const LayerWeights &lw, const float *x, float *out,
                          uint32_t layer, size_t pos) {
            const auto profT0 = std::chrono::steady_clock::now();
            const double profG0 =
                    gpuMsTotal + gpuMsGathered + gpuMsMoeDecode;
            const uint32_t E = c.expertCount;
            const uint32_t K = c.expertUsedCount;
            const uint32_t FF = c.expertFeedForwardLength;

            const bool haveShexp = !lw.ffnGateShexp.empty() &&
                                   !lw.ffnUpShexp.empty() &&
                                   !lw.ffnDownShexp.empty();
            float shexpGateInp = 0.0f;
            if (haveShexp) {
                std::vector<std::pair<const QuantizedMatrix *, float *>> ms;
                ms.reserve(4);
                ms.push_back({&lw.ffnGateInpMoe, moeLogits.data()});
                if (!lw.ffnGateInpShexp.empty()) {
                    ms.push_back({&lw.ffnGateInpShexp, &shexpGateInp});
                }
                ms.push_back({&lw.ffnGateShexp, moeShexpGate.data()});
                ms.push_back({&lw.ffnUpShexp, moeShexpUp.data()});
                // Default to the CPU fallback: the CUDA block below flips this
                // to true only when the batched device GEMV succeeded.
                bool allOk = false;
#ifdef USE_CUDA
                if (!useGpu) allOk = false;
                if (useGpu) {
                    std::vector<gpu::GPUModel::GemvMultiDesc> descs;
                    bool okAll = true;
                    for (const auto &p: ms) {
                        const QuantizedMatrix &m = *p.first;
                        if (m.empty()) {
                            okAll = false;
                            break;
                        }
                        const uint32_t bs = ggmlBlockSize(m.type);
                        const uint32_t ts = ggmlTypeSize(m.type);
                        if (bs == 0 || ts == 0) {
                            okAll = false;
                            break;
                        }
                        const uint64_t bpr =
                                (static_cast<uint64_t>(m.cols) + bs - 1) / bs;
                        gpu::GPUModel::GemvMultiDesc d;
                        d.ggmlType = m.type;
                        d.hostW = m.data.data();
                        d.rowBytes = static_cast<uint32_t>(bpr * ts);
                        d.rows = m.rows;
                        d.cols = m.cols;
                        d.hostOut = p.second;
                        descs.push_back(d);
                    }
                    if (okAll && !descs.empty()) {
                        std::string gerr;
                        const auto t0 = std::chrono::steady_clock::now();
                        const bool ok = qwen4GpuModel()->gemvMulti(
                                descs.data(),
                                static_cast<uint32_t>(descs.size()), x, gerr);
                        if (gpuProf) {
                            gpuMsTotal +=
                                    std::chrono::duration<double,
                                                          std::milli>(
                                            std::chrono::steady_clock::now() -
                                            t0)
                                            .count();
                            ++gpuCalls;
                        }
                        if (ok) {
                            allOk = true;
                        } else {
                            allOk = false;
                        }
                    }
                }
#endif
                if (!allOk) {
                    mm(lw.ffnGateInpMoe, x, moeLogits.data());
                    if (!lw.ffnGateInpShexp.empty()) {
                        mm(lw.ffnGateInpShexp, x, &shexpGateInp);
                    }
                    mm(lw.ffnGateShexp, x, moeShexpGate.data());
                    mm(lw.ffnUpShexp, x, moeShexpUp.data());
                }
            } else {
                mm(lw.ffnGateInpMoe, x, moeLogits.data());
            }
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
            // Debug (TINYCODER_QWEN4_ROUTE_HASH / _GAP): the same per-layer
            // router fingerprint the batched prefill prints, keyed by the
            // token position, so the parity script can tell a route near-tie
            // from a routing defect on the single-token decode path.  Both
            // switches are off by default and do not change the computation.
            static const bool qw4RouteHash =
                    std::getenv("TINYCODER_QWEN4_ROUTE_HASH") != nullptr;
            static const bool qw4RouteGap =
                    std::getenv("TINYCODER_QWEN4_ROUTE_GAP") != nullptr;
            if (qw4RouteHash) {
                // Order-insensitive over the selected set: the split adds the
                // card partials in a different order, so a rank swap inside
                // the top-k is not a routing change.  Summing a splitmix64 of
                // each id makes a set change (the one that matters at the
                // K-th/K+1-th boundary) and ignores a reorder.
                uint64_t h = 0;
                for (uint32_t r = 0; r < K; ++r) {
                    uint64_t v =
                            static_cast<uint64_t>(moeScored[r].second) +
                            0x9E3779B97F4A7C15ull;
                    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
                    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
                    v ^= v >> 31;
                    h += v;
                }
                std::fprintf(stderr,
                             "[qwen4] route hash layer=%u pos=%zu h=%016llx\n",
                             static_cast<unsigned>(layer), pos,
                             static_cast<unsigned long long>(h));
            }
            if (qw4RouteGap) {
                // The K-th probability (`moeScored[K-1]`) minus the largest
                // of the remaining ones, i.e. the K-th vs (K+1)-th gap.
                float next = 0.0f;
                for (uint32_t e = K; e < E; ++e)
                    next = std::max(next, moeScored[e].first);
                const double gap =
                        static_cast<double>(moeScored[K - 1u].first) -
                        static_cast<double>(next);
                std::fprintf(stderr,
                             "[qwen4] route gap layer=%u pos=%zu min=%.3e\n",
                             static_cast<unsigned>(layer), pos, gap);
            }
            double wsum = 0.0;
            for (uint32_t r = 0; r < K; ++r) wsum += moeScored[r].first;
            const float invW = static_cast<float>(
                    1.0 / std::max(wsum, 6.103515625e-05));

            std::fill(moeAcc.begin(), moeAcc.end(), 0.0f);
#ifdef USE_CUDA
            bool expertsFused = false;
            if (useGpu && !lw.ffnGateExps.empty() &&
                !lw.ffnUpExps.empty() && !lw.ffnDownExpsMoe.empty()) {
                for (uint32_t r = 0; r < K; ++r) {
                    moeExpertIds[r] = moeScored[r].second;
                    moeExpertW[r] = moeScored[r].first * invW;
                }
                const uint32_t gateRowBytes = qw4RowBytes(lw.ffnGateExps);
                const uint32_t upRowBytes = qw4RowBytes(lw.ffnUpExps);
                const uint32_t downRowBytes = qw4RowBytes(lw.ffnDownExpsMoe);
                // Expert parallel (TINYCODER_GPUS=2): card 0 owns experts
                // [0,E/2), card 1 owns [E/2,E).  Each card caches only its
                // half, so the set fits twice over, and the two host partial
                // sums add to the single-card result up to accumulation order.
                const uint32_t half = E / 2u;
                // A failed split disables it for the process: retrying a shape
                // that does not fit on every layer would only re-pay the cost.
                static bool epFellBack = false;
                const bool splittable =
                        !epFellBack && (E % 2u) == 0u && half > 0u &&
                        qwen4PeerEnabled() && !tokenLayerSplit &&
                        lw.ffnGateExps.rows == E * FF &&
                        lw.ffnUpExps.rows == E * FF &&
                        lw.ffnDownExpsMoe.rows == E * H;
                const auto fT0 = std::chrono::steady_clock::now();
                if (splittable) {
                    // Reused across layers and tokens: the split runs once per
                    // layer per token, and six fresh vectors (two of H floats)
                    // per call would allocate inside the decode loop.
                    static thread_local std::vector<uint32_t> idsLo, idsHi;
                    static thread_local std::vector<float> wLo, wHi, accLo,
                            accHi;
                    if (idsLo.capacity() < K) {
                        idsLo.reserve(K);
                        idsHi.reserve(K);
                        wLo.reserve(K);
                        wHi.reserve(K);
                    }
                    idsLo.clear();
                    idsHi.clear();
                    wLo.clear();
                    wHi.clear();
                    accLo.assign(H, 0.0f);
                    accHi.assign(H, 0.0f);
                    for (uint32_t r = 0; r < K; ++r) {
                        if (moeExpertIds[r] < half) {
                            idsLo.push_back(moeExpertIds[r]);
                            wLo.push_back(moeExpertW[r]);
                        } else {
                            idsHi.push_back(moeExpertIds[r] - half);
                            wHi.push_back(moeExpertW[r]);
                        }
                    }
                    std::string loErr, hiErr;
                    const uint8_t *gateBase = lw.ffnGateExps.data.data();
                    const uint8_t *upBase = lw.ffnUpExps.data.data();
                    const uint8_t *downBase = lw.ffnDownExpsMoe.data.data();
                    const uint64_t gateOff =
                            static_cast<uint64_t>(half) * FF * gateRowBytes;
                    const uint64_t upOff =
                            static_cast<uint64_t>(half) * FF * upRowBytes;
                    const uint64_t downOff =
                            static_cast<uint64_t>(half) * H * downRowBytes;
                    // Post card 1's half, run card 0's half, then join: the
                    // two cards must overlap, so join is not part of post.
                    static const bool epTiming =
                            std::getenv("TINYCODER_QWEN4_EP_TIMING") != nullptr;
                    const auto tPost = std::chrono::steady_clock::now();
                    bool hiOk = true;
                    bool hiPosted = !idsHi.empty();
                    // The scratch is thread_local and a lambda does not capture
                    // statics (it reads the executing thread's own instance),
                    // so hand the worker plain pointers into card 0's vectors.
                    const uint32_t nHi = static_cast<uint32_t>(idsHi.size());
                    const uint32_t *idsHiPtr = idsHi.data();
                    const float *wHiPtr = wHi.data();
                    float *accHiPtr = accHi.data();
                    // Declared outside the if: the job runs asynchronously and
                    // must not reference a variable whose scope has ended.
                    gpu::GPUModel *peer = Qwen4Peer::instance().model();
                    if (hiPosted) {
                        Qwen4Peer::instance().post([&] {
                            hiOk = peer->qwen4MoeDecode(
                                    lw.ffnGateExps.type, gateBase + gateOff,
                                    gateRowBytes, (E - half) * FF,
                                    lw.ffnUpExps.type, upBase + upOff, upRowBytes,
                                    (E - half) * FF, lw.ffnDownExpsMoe.type,
                                    downBase + downOff, downRowBytes,
                                    (E - half) * H, H, FF, H, idsHiPtr, nHi,
                                    wHiPtr, x, accHiPtr, hiErr);
                        });
                    }
                    const auto tLo0 = std::chrono::steady_clock::now();
                    bool loOk = true;
                    if (!idsLo.empty()) {
                        loOk = qwen4GpuModel()->qwen4MoeDecode(
                                lw.ffnGateExps.type, lw.ffnGateExps.data.data(),
                                gateRowBytes, half * FF, lw.ffnUpExps.type,
                                lw.ffnUpExps.data.data(), upRowBytes, half * FF,
                                lw.ffnDownExpsMoe.type,
                                lw.ffnDownExpsMoe.data.data(), downRowBytes,
                                half * H, H, FF, H, idsLo.data(),
                                static_cast<uint32_t>(idsLo.size()), wLo.data(), x,
                                accLo.data(), loErr);
                    }
                    const auto tLo1 = std::chrono::steady_clock::now();
                    if (hiPosted) {
                        try {
                            Qwen4Peer::instance().join();
                        } catch (const std::exception &ex) {
                            hiOk = false;
                            hiErr = std::string("card 1 threw: ") + ex.what();
                        } catch (...) {
                            hiOk = false;
                            hiErr = "card 1 threw a non-standard exception";
                        }
                    }
                    const auto tJoin = std::chrono::steady_clock::now();
                    if (epTiming) {
                        static int shown = 0;
                        ++shown;
                        // Skip the first token's layers: their first-use staging
                        // is not the steady state the split is measured on.
                        if (shown > 40 && shown < 45) {
                            const auto ms = [](const auto &a, const auto &b) {
                                return std::chrono::duration<double, std::milli>(
                                               b - a)
                                        .count();
                            };
                            std::fprintf(stderr,
                                         "[qwen4] ep: timing post_to_lo=%.3f "
                                         "lo=%.3f join_wait=%.3f total=%.3f ms\n",
                                         ms(tPost, tLo0), ms(tLo0, tLo1),
                                         ms(tLo1, tJoin), ms(tPost, tJoin));
                        }
                    }
                    expertsFused = loOk && hiOk;
                    // Full-result check (TINYCODER_QWEN4_EP_CHECK=1): the split
                    // sum must match the single-card call over the full
                    // pointers, full rows and the original ids.  The cross-card
                    // recompute this replaces used the same offsets and ids as
                    // the peer call, so it could not catch a wrong offset or
                    // rebase; this can.  Once per process, on the first split
                    // layer.  The reference allocates one layer of full expert
                    // matrices in card 0's cache (the log line says so).
                    static const bool epCheck =
                            std::getenv("TINYCODER_QWEN4_EP_CHECK") != nullptr;
                    if (epCheck && expertsFused) {
                        static bool checked = false;
                        if (!checked) {
                            checked = true;
                            std::vector<float> accFull(H, 0.0f);
                            std::string refErr;
                            const bool refOk = qwen4GpuModel()->qwen4MoeDecode(
                                    lw.ffnGateExps.type, lw.ffnGateExps.data.data(),
                                    gateRowBytes, lw.ffnGateExps.rows,
                                    lw.ffnUpExps.type, lw.ffnUpExps.data.data(),
                                    upRowBytes, lw.ffnUpExps.rows,
                                    lw.ffnDownExpsMoe.type,
                                    lw.ffnDownExpsMoe.data.data(), downRowBytes,
                                    lw.ffnDownExpsMoe.rows, H, FF, H,
                                    moeExpertIds.data(), K, moeExpertW.data(), x,
                                    accFull.data(), refErr);
                            if (refOk) {
                                float maxAbs = 0.0f;
                                double sq = 0.0;
                                for (uint32_t i = 0; i < H; ++i) {
                                    const float split = accLo[i] + accHi[i];
                                    const float d = std::fabs(split - accFull[i]);
                                    if (d > maxAbs) maxAbs = d;
                                    sq += static_cast<double>(d) * d;
                                }
                                std::fprintf(stderr,
                                             "[qwen4] ep: full-result check "
                                             "maxAbsDiff=%.3e rms=%.3e "
                                             "(reference adds one layer of full "
                                             "experts to card 0's cache)\n",
                                             static_cast<double>(maxAbs),
                                             std::sqrt(sq / static_cast<double>(H)));
                            } else {
                                std::fprintf(stderr,
                                             "[qwen4] ep: full-result check "
                                             "reference failed: %s\n",
                                             refErr.c_str());
                            }
                        }
                    }
                    if (expertsFused) {
                        for (uint32_t i = 0; i < H; ++i)
                            moeAcc[i] = accLo[i] + accHi[i];
                        static uint64_t epCalls = 0;
                        if (++epCalls == 1 || (epCalls % 4096u) == 0u) {
                            std::fprintf(stderr,
                                         "[qwen4] ep: split k0=%u k1=%u\n",
                                         static_cast<unsigned>(idsLo.size()),
                                         static_cast<unsigned>(idsHi.size()));
                        }
                    } else {
                        epFellBack = true;
                        std::fprintf(stderr,
                                     "[qwen4] ep: split unavailable "
                                     "(lo=%d hi=%d E=%u FF=%u H=%u loErr=%s "
                                     "hiErr=%s); single-card fallback\n",
                                     static_cast<int>(loOk),
                                     static_cast<int>(hiOk), E, FF, H,
                                     loErr.c_str(), hiErr.c_str());
                    }
                }
                if (!expertsFused && !splittable) {
                    std::string ferr;
                    expertsFused = qwen4GpuModel()->qwen4MoeDecode(
                            lw.ffnGateExps.type, lw.ffnGateExps.data.data(),
                            gateRowBytes, lw.ffnGateExps.rows,
                            lw.ffnUpExps.type, lw.ffnUpExps.data.data(),
                            upRowBytes, lw.ffnUpExps.rows,
                            lw.ffnDownExpsMoe.type,
                            lw.ffnDownExpsMoe.data.data(), downRowBytes,
                            lw.ffnDownExpsMoe.rows, H, FF, H,
                            moeExpertIds.data(), K, moeExpertW.data(), x,
                            moeAcc.data(), ferr);
                    if (!expertsFused &&
                        ferr.find("do not fit") == std::string::npos) {
                        static bool reportedF = false;
                        if (!reportedF) {
                            reportedF = true;
                            std::fprintf(stderr,
                                         "[qwen4] fused moe decode unavailable: "
                                         "%s\n",
                                         ferr.c_str());
                        }
                    }
                }
                if (gpuProf) {
                    gpuMsMoeDecode +=
                            std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - fT0)
                                    .count();
                    ++gpuMoeDecodeCalls;
                }
            }
            if (!expertsFused) {
#else
            // CPU-only build: no device decode, always the per-expert fallback.
            {
#endif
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
                    const auto gT0 = std::chrono::steady_clock::now();
                    const bool gateOk = qwen4GpuModel()->gemvGathered(
                            lw.ffnGateExps.type, moeGateSlices.data(), FF, K,
                            rowBytes, lw.ffnGateExps.cols, x, moeGateAll.data(),
                            gerr, 0, lw.ffnGateExps.data.data(),
                            lw.ffnGateExps.rows);
                    if (gpuProf) {
                        gpuMsGathered += std::chrono::duration<double, std::milli>(
                                                 std::chrono::steady_clock::now() -
                                                 gT0)
                                                 .count();
                        ++gpuGatheredCalls;
                    }
                    const auto gT1 = std::chrono::steady_clock::now();
                    const bool upOk = gateOk &&
                                      qwen4GpuModel()->gemvGathered(
                                              lw.ffnUpExps.type,
                                              moeUpSlices.data(), FF, K, rowBytes,
                                              lw.ffnUpExps.cols, x,
                                              moeUpAll.data(), gerr, 0,
                                              lw.ffnUpExps.data.data(),
                                              lw.ffnUpExps.rows);
                    if (gpuProf && gateOk) {
                        gpuMsGathered += std::chrono::duration<double, std::milli>(
                                                 std::chrono::steady_clock::now() -
                                                 gT1)
                                                 .count();
                        ++gpuGatheredCalls;
                    }
                    gathered = gateOk && upOk;
                    if (!gathered) {
                        std::fprintf(stderr,
                                     "[qwen4] gathered expert GEMV failed, per-expert "
                                     "fallback: %s\n",
                                     gerr.c_str());
                    }
                }
                bool downGathered = false;
                if (gathered) {
                    const uint32_t dbs = ggmlBlockSize(lw.ffnDownExpsMoe.type);
                    const uint64_t dbpr =
                            (static_cast<uint64_t>(lw.ffnDownExpsMoe.cols) + dbs - 1) /
                            dbs;
                    const uint32_t downRowBytes = static_cast<uint32_t>(
                            dbpr * ggmlTypeSize(lw.ffnDownExpsMoe.type));
                    for (uint32_t r = 0; r < K; ++r) {
                        const uint32_t e = moeScored[r].second;
                        moeDownSlices[r] = lw.ffnDownExpsMoe.data.data() +
                                           static_cast<size_t>(e) * H * downRowBytes;
                        float *gRow = moeGateAll.data() + static_cast<size_t>(r) * FF;
                        const float *uRow =
                                moeUpAll.data() + static_cast<size_t>(r) * FF;
                        for (uint32_t i = 0; i < FF; ++i) {
                            const float g = gRow[i];
                            gRow[i] = (g / (1.0f + std::exp(-g))) * uRow[i];
                        }
                    }
                    std::string dgerr;
                    const auto dT0 = std::chrono::steady_clock::now();
                    downGathered = qwen4GpuModel()->gemvGathered(
                            lw.ffnDownExpsMoe.type, moeDownSlices.data(), H, K,
                            downRowBytes, lw.ffnDownExpsMoe.cols,
                            moeGateAll.data(), moeDownAll.data(), dgerr, FF,
                            lw.ffnDownExpsMoe.data.data(),
                            lw.ffnDownExpsMoe.rows);
                    if (gpuProf) {
                        gpuMsGathered += std::chrono::duration<double, std::milli>(
                                                 std::chrono::steady_clock::now() -
                                                 dT0)
                                                 .count();
                        ++gpuGatheredCalls;
                    }
                    if (!downGathered) {
                        std::fprintf(stderr,
                                     "[qwen4] gathered expert down GEMV failed, "
                                     "per-expert fallback: %s\n",
                                     dgerr.c_str());
                    }
                }
#endif
                for (uint32_t r = 0; r < K; ++r) {
                    const uint32_t e = moeScored[r].second;
                    const float rw = moeScored[r].first * invW;
#ifdef USE_CUDA
                    if (downGathered) {
                        const float *d =
                                moeDownAll.data() + static_cast<size_t>(r) * H;
                        for (uint32_t i = 0; i < H; ++i) moeAcc[i] += rw * d[i];
                        continue;
                    }
                    if (gathered) {
                        std::memcpy(moeGate.data(),
                                    moeGateAll.data() + static_cast<size_t>(r) * FF,
                                    FF * sizeof(float));
                        std::memcpy(moeUp.data(),
                                    moeUpAll.data() + static_cast<size_t>(r) * FF,
                                    FF * sizeof(float));
                    } else
#endif
                    {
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
            }// !expertsFused

            if (haveShexp) {
                for (uint32_t i = 0; i < c.expertSharedFeedForwardLength; ++i) {
                    const float v = moeShexpGate[i];
                    moeShexpGate[i] = (v / (1.0f + std::exp(-v))) * moeShexpUp[i];
                }
                mm(lw.ffnDownShexp, moeShexpGate.data(), moeDown.data());
                const float sg = 1.0f / (1.0f + std::exp(-shexpGateInp));
                for (uint32_t i = 0; i < H; ++i) moeAcc[i] += sg * moeDown[i];
            }
            std::memcpy(out, moeAcc.data(), H * sizeof(float));
            if (gpuProf) {
                dMoeWallMs += std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - profT0)
                                      .count();
                dMoeGpuMs +=
                        (gpuMsTotal + gpuMsGathered + gpuMsMoeDecode) - profG0;
            }
        };

        // ---- PLE n-gram gather -------------------------------------------
        auto pleEmbeddingInto = [&](int64_t pos, int32_t tok, float *dst) {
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

            std::fill(dst, dst + pleWidth, 0.0f);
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
                                  dst + static_cast<size_t>(hIdx) * pleHeadDim);
                }
            }
        };
        auto pleEmbedding = [&](int64_t pos, int32_t tok) {
            pleEmbeddingInto(pos, tok, pleEmb.data());
        };

        tinycoder::Array<float> logits(tinycoder::Shape{
                computeAllLogits ? tokens.size() : size_t(1),
                static_cast<size_t>(vocab)});

        // ---- per-layer-embedding block (the PLE block only) ---------------
        // The n-gram hash and the dilated conv window advance in token order,
        // so both prefill paths call this once per token, in sequence.
        // Tail of the PLE block after the key/value projections, shared by
        // the token path and the batched prefill (which runs one GEMM over
        // the prompt and then walks the conv window in token order).
        auto pleBlockRest = [&](const LayerWeights &w, TokenCtx &tc,
                                const float *keyRaw, const float *valueRaw) {
            for (uint32_t s = 0; s < hc; ++s) {
                qw4StreamNorm(keyRaw + static_cast<size_t>(s) * H,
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
                            valueRaw[i] * gate;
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
            if (qw4Trace) {
                std::fprintf(stderr, "[qw4] PLE gate ok\n");
                std::fprintf(stderr, "[qw4] PLE conv-norm ok n0=%f\n", pleNorm[0]);
            }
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
            if ((convF16 && convW16 == nullptr) || (!convF16 && convW == nullptr)) {
                std::fill(pleConv.begin(), pleConv.end(), 0.0f);
            } else {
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
            }
            if (qw4Trace) std::fprintf(stderr, "[qw4] PLE conv loop ok c0=%f\n", pleConv[0]);
            siluSIMD(pleConv.data(), hcDim);
            for (size_t i = 0; i < static_cast<size_t>(hcDim); ++i) {
                tc.res[i] += pleGated[i] + pleConv[i];
            }
            if (qw4Trace) std::fprintf(stderr, "[qw4] PLE conv+add ok\n"); };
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

            mmMulti(pleEmb.data(),
                    {{&w.qwen4PleKey, pleKey.data()},
                     {&w.qwen4PleValue, pleValue.data()}});
            if (qw4Trace) std::fprintf(stderr, "[qw4] PLE key ok key0=%f\n", pleKey[0]);
            pleBlockRest(w, tc, pleKey.data(), pleValue.data());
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
                accumulateFMA(acc, vPtr, p, headDim);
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

                float *qkvzDev = nullptr;
                const float *gnMixDev =
                        tokenDevFront
                                ? qwen4GpuModel()->qwen4HcMixDevPtr()
                                : nullptr;
                if (gnMixDev != nullptr) {
                    // The device hc_mix buffer is zero by the GDN point; feed
                    // the host hc_mix output to the device QKV projection.
                    cudaError_t xce = cudaMemcpyAsync(
                            const_cast<float *>(gnMixDev), tc.mix,
                            static_cast<size_t>(H) * sizeof(float),
                            cudaMemcpyHostToDevice, gpu::currentStream());
                    std::string qerr;
                    qkvzDev = xce == cudaSuccess
                                      ? qwen4GpuModel()->qwen4GdnQkvDev(
                                                1, qkvDim + valueDim, qerr)
                                      : nullptr;
                    if (qkvzDev == nullptr ||
                        !qwen4GpuModel()->gemvDevice(
                                w.qwen4AttnQKVGate.type,
                                w.qwen4AttnQKVGate.data.data(),
                                qw4RowBytes(w.qwen4AttnQKVGate),
                                w.qwen4AttnQKVGate.rows,
                                w.qwen4AttnQKVGate.cols, gnMixDev, qkvzDev,
                                qerr)) {
                        qkvzDev = nullptr;
                    }
                }
                if (qkvzDev != nullptr) {
                    mmMulti(tc.mix,
                            {{&w.qwen4SsmBetaAlpha, betaAlpha.data()}});
                } else {
                    mmMulti(tc.mix,
                            {{&w.qwen4AttnQKVGate, qkvz.data()},
                             {&w.qwen4SsmBetaAlpha, betaAlpha.data()}});
                }
                const float *z = qkvz.data() + qkvDim;
                for (uint32_t hv = 0; hv < nVHeads; ++hv) {
                    beta[hv] = qw4Sigmoid(betaAlpha[hv]);
                    const float a = qw4Softplus(
                            betaAlpha[nVHeads + hv] + w.ssmDtBiasFull.data()[hv]);
                    gateV[hv] = a * w.ssmABroadcast.data()[hv];
                }

                if (tokenDevFront) {
                    std::string gerr;
                    float *gdnQkvDev = qkvzDev;
                    if (gdnQkvDev == nullptr) {
                        gdnQkvDev = qwen4GpuModel()->qwen4GdnQkvDev(
                                1, qkvDim + valueDim, gerr);
                    }
                    float *gatedDev = nullptr;
                    bool gdnOk = gdnQkvDev != nullptr;
                    cudaError_t ce = cudaSuccess;
                    if (!gdnOk) {
                        ce = cudaErrorInvalidValue;
                    } else if (qkvzDev == nullptr) {
                        ce = cudaMemcpyAsync(
                                gdnQkvDev, qkvz.data(),
                                static_cast<size_t>(qkvDim + valueDim) *
                                        sizeof(float),
                                cudaMemcpyHostToDevice,
                                gpu::currentStream());
                    }
                    if (ce == cudaSuccess &&
                        !gpu::qwen4GdnStateUpload(
                                layer, gdnState.data(), convState.data(), 1,
                                nVHeads, headV, convChannels, convKernel,
                                true, gerr)) {
                        ce = cudaErrorInvalidValue;
                    }
                    float *devState = nullptr;
                    const float *devConvIn = nullptr;
                    float *devConvOut = nullptr;
                    float *gdnPin = nullptr;
                    if (ce == cudaSuccess &&
                        (!gpu::qwen4GdnStatePointers(layer, devState,
                                                     devConvIn, devConvOut,
                                                     gerr) ||
                         !gpu::qwen4GdnStatePin(layer, gdnPin, gerr) ||
                         !qwen4GpuModel()->qwen4GdnFrontDev(
                                 1, nVHeads, nKHeads, headV, convChannels,
                                 convKernel, gdnQkvDev, qkvDim + valueDim,
                                 reinterpret_cast<const float *>(
                                         w.ssmConv1d.data.data()),
                                 nullptr, nullptr, beta.data(), gateV.data(),
                                 nullptr, w.ssmNorm.data(), eps, devState,
                                 devConvIn, devConvOut, gdnPin, gatedDev,
                                 gerr))) {
                        ce = cudaErrorInvalidValue;
                    }
                    if (ce == cudaSuccess) {
                        gpu::qwen4GdnStateCommit(layer);
                        ce = cudaMemcpyAsync(
                                gdnGated.data(), gatedDev,
                                static_cast<size_t>(dInner) * sizeof(float),
                                cudaMemcpyDeviceToHost,
                                gpu::currentStream());
                        if (ce == cudaSuccess) {
                            ce = cudaStreamSynchronize(gpu::currentStream());
                        }
                    }
                    if (ce != cudaSuccess) {
                        std::fprintf(stderr,
                                     "[qwen4] token device GDN failed: %s\n",
                                     gerr.c_str());
                        gpuFailed = true;
                        return;
                    }
                    mm(w.ssmOut, gdnGated.data(), tc.blockOut);
                } else {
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
                }
            } else {
                // ---- full attention with the Q+gated projection ----
                mmMulti(tc.mix,
                        {{&w.attnQ, qg.data()},
                         {&w.attnK, k.data()},
                         {&w.attnV, v.data()}});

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
            if (!qwen4BatchPrefill(
                        std::forward_as_tuple(
                                tokens, computeAllLogits, H, bgGemmCalls, bgMsCombine, bgMsFront,
                                bgMsGemm, bgMsRoute, bgMsShexp, bmmDevOut, c, convChannels,
                                convKernel, dInner, dumpMixTag, eps, fAttnLoopMs, fGdnRecMs,
                                fPleMs, gdnNorm, gdnOut, gpuFailed, gpuFallback, gpuProf, hc,
                                hcDim, hcLR, headDim, headK, headV, k, keyDim, kqScale, logits,
                                nGroups, nHeads, nKHeads, nKVHeads, nLayer, nVHeads, pleDil,
                                pleEmb, pleHist, pleKernel, pleWidth, qkvDim, qw4Dump,
                                qw4DumpHead, qw4DumpInit, res, v, valueDim, vocab),
                        std::forward_as_tuple(
                                dumpF32, dumpMix, hcCombineInto, mm, bmmDev, bmm, pleEmbedding,
                                pleEmbeddingInto, gdnHeadStep))) {
                return tinycoder::Array<float>{};
            }
        }
#endif// USE_CUDA

        if (!useBatch) {
            if (mtpCaptureRequested_ && mtpHeadCandidate()) {
                mtpBeginCapture(static_cast<uint32_t>(tokens.size()), hcDim);
            }
        }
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
#ifdef USE_CUDA
                tokenDevFront = false;
                if (useGpu && qw4Dump.empty()) {
                    std::string ferr;
                    if (qwen4GpuModel()->qwen4FrontResInit(
                                1, hc, H, hcLR, res.data(), ferr)) {
                        tokenDevFront = true;
                    } else {
                        static bool reportedTokenFront = false;
                        if (!reportedTokenFront) {
                            reportedTokenFront = true;
                            std::fprintf(stderr,
                                         "[qwen4] token device front init "
                                         "failed, using host hcMix: %s\n",
                                         ferr.c_str());
                        }
                    }
                }
#endif
                if (!qw4Dump.empty()) {
                    std::memcpy(qw4DumpInit.data() + ti * hcDim, res.data(),
                                hcDim * sizeof(float));
                }
                if (qw4Trace) std::fprintf(stderr, "[qw4] tok=%d pos=%zu emb ok\n", tok, pos);

#ifdef USE_CUDA
                if (gpuFailed) break;
#endif
                for (uint32_t layer = 0; layer + 1 < nLayer; ++layer) {
                    if (tokenLayerSplit && layer >= tokenLayerSplitAt) break;
                    const LayerWeights &w = layers_[layer];

                    // ---- PLE block (before the attention mixer) ----
                    TokenCtx tc{res.data(), mix.data(), inject.data(),
                                blockOut.data(), pos, tok, ti};
                    runFront(layer, tc);
                    moeFfn(w, mix.data(), ffnOut.data(), layer, pos);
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
                if (tokenLayerSplit) {
                    if (!gpuFailed) {
                        Qwen4Peer::instance().post([&] {
                            if (tokenDevFront) {
                                std::string ferr;
                                if (!qwen4GpuModel()->qwen4FrontResInit(
                                            1, hc, H, hcLR, res.data(),
                                            ferr)) {
                                    std::fprintf(stderr,
                                                 "[qwen4] token layer-split peer "
                                                 "front init failed: %s\n",
                                                 ferr.c_str());
                                    tokenDevFront = false;
                                }
                            }
                            for (uint32_t l = tokenLayerSplitAt;
                                 l + 1 < nLayer && !gpuFailed; ++l) {
                                const LayerWeights &w = layers_[l];
                                TokenCtx ptc{res.data(), mix.data(),
                                             inject.data(), blockOut.data(),
                                             pos, tok, ti};
                                runFront(l, ptc);
                                moeFfn(w, mix.data(), ffnOut.data(), l, pos);
                                hcCombine(ffnOut.data(), inject.data());
                                if (!qw4Dump.empty()) {
                                    std::memcpy(
                                            qw4Dump[l].data() +
                                                    ti * hcDim,
                                            res.data(),
                                            hcDim * sizeof(float));
                                }
                            }
                        });
                        Qwen4Peer::instance().join();
                    }
                }
                // Native MTP drafter: the nextn head consumes the flat hc-stream
                // residual (before the head mixer).
                bool captureHead = mtpCaptureRequested_ && mtpHeadCandidate() &&
                                   lastFwdHidden_.size() >=
                                           (ti + 1) * static_cast<size_t>(hcDim);
#ifdef USE_CUDA
                captureHead = captureHead && !gpuFailed;
#endif
                if (captureHead) {
                    std::memcpy(lastFwdHidden_.data() + ti * hcDim, res.data(),
                                hcDim * sizeof(float));
                }

                // ---- head mixer (its own norm; there is no output_norm) ----
                const auto headT0 = std::chrono::steady_clock::now();
                const double headG0 = gpuMsTotal + gpuMsGathered;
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

                if (gpuProf && tokens.size() == 1) {
                    dHeadWallMs += std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() -
                                           headT0)
                                           .count();
                    dHeadGpuMs += (gpuMsTotal + gpuMsGathered) - headG0;
                }
                // The PLE hash reads the predecessors from this history; appending
                // per token keeps it aligned with kvCache_.pos + ti inside a
                // multi-token prefill as well as across decode steps.
                qwen4Tokens_.push_back(tok);
            }

#ifdef USE_CUDA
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
        if (gpuProf && gpuGatheredCalls > 0) {
            std::fprintf(stderr,
                         "[qwen4] gpu gathered: %llu calls in %.1f ms "
                         "(%.0f us/call)\n",
                         static_cast<unsigned long long>(gpuGatheredCalls),
                         gpuMsGathered,
                         gpuMsGathered * 1000.0 /
                                 static_cast<double>(gpuGatheredCalls));
        }
        if (gpuProf && gpuMoeDecodeCalls > 0) {
            std::fprintf(stderr,
                         "[qwen4] gpu moe-decode: %llu calls in %.1f ms "
                         "(%.0f us/call)\n",
                         static_cast<unsigned long long>(gpuMoeDecodeCalls),
                         gpuMsMoeDecode,
                         gpuMsMoeDecode * 1000.0 /
                                 static_cast<double>(gpuMoeDecodeCalls));
        }
        if (gpuProf && tokens.size() == 1 && gpuCalls > 0) {
            std::fprintf(stderr,
                         "[qwen4] decode cpu: ple %.2f ms, gdn-rec %.2f ms, "
                         "attn-loop %.2f ms, hcmix cpu %.2f (wall %.2f) ms, "
                         "moe cpu %.2f (wall %.2f) ms, head cpu %.2f ms\n",
                         fPleMs, fGdnRecMs, fAttnLoopMs,
                         dHcMixWallMs - dHcMixGpuMs, dHcMixWallMs,
                         dMoeWallMs - dMoeGpuMs, dMoeWallMs,
                         dHeadWallMs - dHeadGpuMs);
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
#endif// USE_CUDA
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
