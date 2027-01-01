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

#include "gpu/DFlashGpu.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "DFlashLoader.hpp"
#include "Int8Gemm.hpp"
#include "gpu/DFlashKernels.hpp"

namespace tinycoder::musegpu {
    // Defined in cuda/muse/MuseGpu.cu. Including MuseKernels.hpp here would
    // instantiate the device kernels in a second translation unit.
    bool launchHeadNorm(float *x, const float *w, uint32_t heads, uint32_t headDim,
                        uint32_t rows, float eps, cudaStream_t st,
                        uint32_t rowStride = 0);
    bool launchSiluMul(float *gate, const float *up, uint32_t n, cudaStream_t st);
}// namespace tinycoder::musegpu

namespace tinycoder::dflash {

    namespace {

        struct DeviceGuard {
            int prev = 0;
            explicit DeviceGuard(int device) {
                cudaGetDevice(&prev);
                cudaSetDevice(device);
            }
            ~DeviceGuard() { cudaSetDevice(prev); }
            DeviceGuard(const DeviceGuard &) = delete;
            DeviceGuard &operator=(const DeviceGuard &) = delete;
        };

        struct Uploader {
            cudaStream_t stream = nullptr;
            int device = 1;
            size_t bytes = 0;

            bool uploadRaw(const Loader &loader, const char *name, void **out,
                           std::string &err) {
                *out = nullptr;
                const TensorInfo *info = loader.tensorInfo(name);
                if (info == nullptr) {
                    err = std::string("DFlash: missing tensor ") + name;
                    return false;
                }
                const uint32_t type = info->type;
                size_t numel = 1;
                for (const uint32_t d: info->shape) numel *= d;
                const uint32_t block = ggmlBlockSize(type);
                const uint32_t typeSize = ggmlTypeSize(type);
                if (block == 0 || numel % block != 0) {
                    err = std::string("DFlash: bad shape for ") + name;
                    return false;
                }
                const size_t size = (numel / block) * typeSize;
                const void *src = loader.tensor(name);
                if (src == nullptr) {
                    err = std::string("DFlash: unreadable tensor ") + name;
                    return false;
                }
                void *dst = nullptr;
                if (cudaMalloc(&dst, size) != cudaSuccess) {
                    cudaGetLastError();
                    err = std::string("DFlash: allocation failed for ") + name;
                    return false;
                }
                if (cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(dst);
                    err = std::string("DFlash: upload failed for ") + name;
                    return false;
                }
                *out = dst;
                bytes += size;
                return true;
            }

            bool uploadF32(const Loader &loader, const char *name, float **out,
                           std::string &err) {
                void *p = nullptr;
                if (!uploadRaw(loader, name, &p, err)) return false;
                *out = static_cast<float *>(p);
                return true;
            }

            bool uploadBF16ToF32(const Loader &loader, const char *name, float **out,
                                 std::string &err) {
                *out = nullptr;
                const TensorInfo *info = loader.tensorInfo(name);
                if (info == nullptr) {
                    err = std::string("DFlash: missing tensor ") + name;
                    return false;
                }
                if (info->type != static_cast<uint32_t>(GGML_TYPE_BF16)) {
                    err = std::string("DFlash: expected BF16 for ") + name;
                    return false;
                }
                size_t numel = 1;
                for (const uint32_t d: info->shape) numel *= d;
                const void *src = loader.tensor(name);
                if (src == nullptr) {
                    err = std::string("DFlash: unreadable tensor ") + name;
                    return false;
                }
                const auto *src16 = static_cast<const uint16_t *>(src);
                std::vector<float> host(numel);
                for (size_t i = 0; i < numel; ++i) {
                    const uint32_t bits = static_cast<uint32_t>(src16[i]) << 16;
                    float value = 0.0f;
                    std::memcpy(&value, &bits, sizeof(value));
                    host[i] = value;
                }
                const size_t size = numel * sizeof(float);
                float *dst = nullptr;
                if (cudaMalloc(&dst, size) != cudaSuccess) {
                    cudaGetLastError();
                    err = std::string("DFlash: allocation failed for ") + name;
                    return false;
                }
                if (cudaMemcpyAsync(dst, host.data(), size, cudaMemcpyHostToDevice,
                                    stream) != cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(dst);
                    err = std::string("DFlash: upload failed for ") + name;
                    return false;
                }
                *out = dst;
                bytes += size;
                return true;
            }

            bool uploadHostBF16(const Loader &loader, const char *name, uint16_t **out,
                                std::string &err) {
                *out = nullptr;
                const TensorInfo *info = loader.tensorInfo(name);
                if (info == nullptr) {
                    err = std::string("DFlash: missing tensor ") + name;
                    return false;
                }
                if (info->type != static_cast<uint32_t>(GGML_TYPE_BF16)) {
                    err = std::string("DFlash: expected BF16 for ") + name;
                    return false;
                }
                size_t numel = 1;
                for (const uint32_t d: info->shape) numel *= d;
                const void *src = loader.tensor(name);
                if (src == nullptr) {
                    err = std::string("DFlash: unreadable tensor ") + name;
                    return false;
                }
                uint16_t *dst = nullptr;
                if (cudaHostAlloc(&dst, numel * sizeof(uint16_t), cudaHostAllocDefault) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    err = std::string("DFlash: pinned allocation failed for ") + name;
                    return false;
                }
                std::memcpy(dst, src, numel * sizeof(uint16_t));
                *out = dst;
                return true;
            }
        };

    }// namespace

    struct Drafter::Impl {
        bool built = false;
        int device = 1;
        int targetDevice = 0;
        uint32_t hidden = 0, vocab = 0, nLayers = 0, ffn = 0;
        uint32_t nHeads = 0, nKVHeads = 0, headDim = 0;
        uint32_t blockSize = 0, convKernel = 0, convGroup = 0;
        uint32_t selectorRank = 0, selectorTopK = 0, contextLength = 0;
        uint32_t slidingWindow = 0, maskTokenId = 0;
        float rmsEps = 0.0f, ropeTheta = 0.0f;
        std::vector<uint32_t> targetLayers;

        cudaStream_t stream = nullptr;
        cublasHandle_t cublas = nullptr;

        const void *lmHead = nullptr;
        uint32_t lmHeadType = 0, lmHeadRows = 0;
        const void *tokenEmbd = nullptr;
        uint32_t tokenEmbdRows = 0;
        float logitScale = 1.0f, softcap = 0.0f;

        void *fc = nullptr;
        float *encNorm = nullptr;
        float *outNorm = nullptr;
        float *selectorHidden = nullptr;
        uint16_t *selectorPred = nullptr;
        uint16_t *selectorSucc = nullptr;

        struct Layer {
            float *attnNorm = nullptr;
            void *attnQ = nullptr, *attnK = nullptr, *attnV = nullptr;
            void *attnO = nullptr;
            float *attnQNorm = nullptr, *attnKNorm = nullptr;
            float *ffnNorm = nullptr;
            void *ffnGate = nullptr, *ffnUp = nullptr, *ffnDown = nullptr;
            float *attnConvBase = nullptr;
            float *attnConvProj = nullptr;
            float *ffnConvBase = nullptr;
            float *ffnConvProj = nullptr;
        };
        std::vector<Layer> layers;

        // Target-feature encoder and context ring.
        uint32_t validEnd = 0;
        uint32_t handoffRows = 0;
        uint32_t ringPositions = 0;
        float *handoffSlot = nullptr;
        float *fcOut = nullptr;
        float *hOut = nullptr;
        float *tmpK = nullptr;
        float *tmpV = nullptr;
        __half *ringK = nullptr;
        __half *ringV = nullptr;
        cudaEvent_t slotFree = nullptr;
        cudaEvent_t copyDone = nullptr;

        // Draft block scratch (maxBlock = block size).
        uint32_t maxBlock = 0;
        float *blkHidden = nullptr;
        float *blkNorm = nullptr;
        float *blkQ = nullptr;
        float *blkK = nullptr;
        float *blkV = nullptr;
        float *blkAttn = nullptr;
        float *blkAttnO = nullptr;
        float *blkGate = nullptr;
        float *blkUp = nullptr;
        float *blkFfnOut = nullptr;
        float *blkConvDyn = nullptr;
        float *blkConvOut = nullptr;
        float *blkLogits = nullptr;
        int32_t *blkCandIds = nullptr;
        float *blkUnary = nullptr;
        float *blkHproj = nullptr;
        int32_t *blkIds = nullptr;

        size_t bytes = 0;
    };

    namespace {

        void freeDevice(void *p) {
            if (p != nullptr) cudaFree(p);
        }

        void freeImpl(Drafter::Impl &I) {
            freeDevice(const_cast<void *>(I.lmHead));
            freeDevice(const_cast<void *>(I.tokenEmbd));
            freeDevice(I.fc);
            freeDevice(I.encNorm);
            freeDevice(I.outNorm);
            freeDevice(I.selectorHidden);
            freeDevice(I.handoffSlot);
            freeDevice(I.fcOut);
            freeDevice(I.hOut);
            freeDevice(I.tmpK);
            freeDevice(I.tmpV);
            freeDevice(I.ringK);
            freeDevice(I.ringV);
            freeDevice(I.blkHidden);
            freeDevice(I.blkNorm);
            freeDevice(I.blkQ);
            freeDevice(I.blkK);
            freeDevice(I.blkV);
            freeDevice(I.blkAttn);
            freeDevice(I.blkAttnO);
            freeDevice(I.blkGate);
            freeDevice(I.blkUp);
            freeDevice(I.blkFfnOut);
            freeDevice(I.blkConvDyn);
            freeDevice(I.blkConvOut);
            freeDevice(I.blkLogits);
            freeDevice(I.blkCandIds);
            freeDevice(I.blkUnary);
            freeDevice(I.blkHproj);
            freeDevice(I.blkIds);
            if (I.selectorPred != nullptr) cudaFreeHost(I.selectorPred);
            if (I.selectorSucc != nullptr) cudaFreeHost(I.selectorSucc);
            for (auto &l: I.layers) {
                freeDevice(l.attnNorm);
                freeDevice(l.attnQ);
                freeDevice(l.attnK);
                freeDevice(l.attnV);
                freeDevice(l.attnO);
                freeDevice(l.attnQNorm);
                freeDevice(l.attnKNorm);
                freeDevice(l.ffnNorm);
                freeDevice(l.ffnGate);
                freeDevice(l.ffnUp);
                freeDevice(l.ffnDown);
                freeDevice(l.attnConvBase);
                freeDevice(l.attnConvProj);
                freeDevice(l.ffnConvBase);
                freeDevice(l.ffnConvProj);
            }
            if (I.slotFree != nullptr) cudaEventDestroy(I.slotFree);
            if (I.copyDone != nullptr) cudaEventDestroy(I.copyDone);
            I.slotFree = nullptr;
            I.copyDone = nullptr;
            if (I.cublas != nullptr) cublasDestroy(I.cublas);
            if (I.stream != nullptr) cudaStreamDestroy(I.stream);
            I.cublas = nullptr;
            I.stream = nullptr;
        }

        bool runLinear(const void *w, uint32_t outRows, uint32_t inCols,
                       const float *x, float *out, uint32_t rows,
                       cudaStream_t stream) {
            if (rows == 0) return true;
            const uint32_t blocks = inCols / 256u;
            if (rows >= 8u) {
                return tinycoder::gpu::int8Gemm(
                        static_cast<int>(GGML_TYPE_Q4_K), w, x, out, rows, outRows,
                        inCols, blocks, static_cast<void *>(stream));
            }
            return tinycoder::gpu::int8Gemv(
                    static_cast<int>(GGML_TYPE_Q4_K), w, x, out, rows, outRows,
                    inCols, static_cast<void *>(stream));
        }

        bool computeFeatureH(Drafter::Impl &I, uint32_t rows, std::string &err) {
            if (!runLinear(I.fc, I.hidden, 5u * I.hidden, I.handoffSlot, I.fcOut,
                           rows, I.stream)) {
                err = "DFlash: fc projection failed";
                return false;
            }
            if (!launchRmsNormRows(I.fcOut, I.encNorm, I.hOut, rows, I.hidden,
                                   I.rmsEps, I.stream)) {
                err = "DFlash: encoder output norm failed";
                return false;
            }
            return true;
        }

        bool computeLayerKV(Drafter::Impl &I, uint32_t layer, uint32_t rows,
                            uint32_t pos, std::string &err) {
            auto &L = I.layers[layer];
            const uint32_t kvRows = I.nKVHeads * I.headDim;
            if (!runLinear(L.attnK, kvRows, I.hidden, I.hOut, I.tmpK, rows, I.stream) ||
                !runLinear(L.attnV, kvRows, I.hidden, I.hOut, I.tmpV, rows, I.stream)) {
                err = "DFlash: target-feature K/V projection failed";
                return false;
            }
            if (!launchRmsNormHeads(I.tmpK, L.attnKNorm, I.tmpK, rows, I.nKVHeads,
                                    I.headDim, I.rmsEps, I.stream)) {
                err = "DFlash: target-feature K norm failed";
                return false;
            }
            if (!launchRopeHeads(I.tmpK, I.tmpK, rows, I.nKVHeads, I.headDim, pos,
                                 I.ropeTheta, I.stream)) {
                err = "DFlash: target-feature K RoPE failed";
                return false;
            }
            if (!launchRingStore(I.tmpK, I.tmpV, I.ringK, I.ringV, layer, rows, pos,
                                 I.nKVHeads, I.headDim, I.ringPositions, I.stream)) {
                err = "DFlash: target-feature ring store failed";
                return false;
            }
            return true;
        }

        bool convProject(Drafter::Impl &I, const float *norm, float *dynamic,
                         const float *weight, uint32_t rows, std::string &err) {
            const uint32_t groups = I.hidden / I.convGroup;
            const uint32_t projected = 2u * I.convKernel * groups;
            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t st = cublasSgemm(
                    I.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(projected), static_cast<int>(rows),
                    static_cast<int>(I.hidden), &alpha, weight,
                    static_cast<int>(I.hidden), norm, static_cast<int>(I.hidden),
                    &beta, dynamic, static_cast<int>(projected));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "DFlash: conv projection GEMM failed";
                return false;
            }
            return true;
        }

        bool runDraftLayer(Drafter::Impl &I, uint32_t layer, uint32_t rows,
                           uint32_t pos0, std::string &err) {
            if (rows == 0 || rows > I.maxBlock || layer >= I.nLayers) {
                err = "DFlash: invalid draft layer batch";
                return false;
            }
            auto &L = I.layers[layer];
            cudaStream_t st = I.stream;
            const uint32_t qRows = I.nHeads * I.headDim;
            const uint32_t kvRows = I.nKVHeads * I.headDim;
            if (!launchRmsNormRows(I.blkHidden, L.attnNorm, I.blkNorm, rows, I.hidden,
                                   I.rmsEps, st)) {
                err = "DFlash: attention norm failed";
                return false;
            }
            if (!convProject(I, I.blkNorm, I.blkConvDyn, L.attnConvProj, rows, err)) {
                return false;
            }
            if (!launchDflashConv(I.blkNorm, I.blkConvDyn, L.attnConvBase, I.blkConvOut,
                                  rows, I.hidden, I.convGroup, I.convKernel, 0u, st)) {
                err = "DFlash: attention input conv failed";
                return false;
            }
            if (!runLinear(L.attnQ, qRows, I.hidden, I.blkConvOut, I.blkQ, rows, st) ||
                !runLinear(L.attnK, kvRows, I.hidden, I.blkConvOut, I.blkK, rows, st) ||
                !runLinear(L.attnV, kvRows, I.hidden, I.blkConvOut, I.blkV, rows, st)) {
                err = "DFlash: draft Q/K/V projection failed";
                return false;
            }
            if (!tinycoder::musegpu::launchHeadNorm(I.blkQ, L.attnQNorm, I.nHeads,
                                                    I.headDim, rows, I.rmsEps, st) ||
                !tinycoder::musegpu::launchHeadNorm(I.blkK, L.attnKNorm, I.nKVHeads,
                                                    I.headDim, rows, I.rmsEps, st)) {
                err = "DFlash: draft Q/K head norm failed";
                return false;
            }
            if (!launchRopeHeads(I.blkQ, I.blkQ, rows, I.nHeads, I.headDim, pos0,
                                 I.ropeTheta, st) ||
                !launchRopeHeads(I.blkK, I.blkK, rows, I.nKVHeads, I.headDim, pos0,
                                 I.ropeTheta, st)) {
                err = "DFlash: draft Q/K RoPE failed";
                return false;
            }
            const size_t ringLayer =
                    static_cast<size_t>(layer) * I.nKVHeads * I.ringPositions * I.headDim;
            const float scale = 1.0f / std::sqrt(static_cast<float>(I.headDim));
            if (!launchDraftAttention(I.blkQ, I.blkK, I.blkV, I.ringK + ringLayer,
                                      I.ringV + ringLayer, I.blkAttn, rows, I.nHeads,
                                      I.nKVHeads, I.headDim, pos0, I.slidingWindow,
                                      I.ringPositions, scale, st)) {
                err = "DFlash: draft attention failed";
                return false;
            }
            if (!runLinear(L.attnO, I.hidden, qRows, I.blkAttn, I.blkAttnO, rows, st)) {
                err = "DFlash: draft output projection failed";
                return false;
            }
            if (!launchDflashConv(I.blkAttnO, I.blkConvDyn, L.attnConvBase, I.blkConvOut,
                                  rows, I.hidden, I.convGroup, I.convKernel, 1u, st)) {
                err = "DFlash: attention output conv failed";
                return false;
            }
            if (!launchAddInPlace(I.blkHidden, I.blkConvOut, rows * I.hidden, st)) {
                err = "DFlash: draft attention residual failed";
                return false;
            }
            if (!launchRmsNormRows(I.blkHidden, L.ffnNorm, I.blkNorm, rows, I.hidden,
                                   I.rmsEps, st)) {
                err = "DFlash: FFN norm failed";
                return false;
            }
            if (!convProject(I, I.blkNorm, I.blkConvDyn, L.ffnConvProj, rows, err)) {
                return false;
            }
            if (!launchDflashConv(I.blkNorm, I.blkConvDyn, L.ffnConvBase, I.blkConvOut,
                                  rows, I.hidden, I.convGroup, I.convKernel, 0u, st)) {
                err = "DFlash: FFN input conv failed";
                return false;
            }
            if (!runLinear(L.ffnGate, I.ffn, I.hidden, I.blkConvOut, I.blkGate, rows, st) ||
                !runLinear(L.ffnUp, I.ffn, I.hidden, I.blkConvOut, I.blkUp, rows, st)) {
                err = "DFlash: FFN gate/up projection failed";
                return false;
            }
            if (!tinycoder::musegpu::launchSiluMul(I.blkGate, I.blkUp, rows * I.ffn,
                                                   st)) {
                err = "DFlash: FFN SwiGLU failed";
                return false;
            }
            if (!runLinear(L.ffnDown, I.hidden, I.ffn, I.blkGate, I.blkFfnOut, rows, st) ||
                !launchDflashConv(I.blkFfnOut, I.blkConvDyn, L.ffnConvBase, I.blkConvOut,
                                  rows, I.hidden, I.convGroup, I.convKernel, 1u, st) ||
                !launchAddInPlace(I.blkHidden, I.blkConvOut, rows * I.hidden, st)) {
                err = "DFlash: FFN down/conv/residual failed";
                return false;
            }
            return true;
        }

    }// namespace

    Drafter::Drafter() = default;

    Drafter::~Drafter() {
        if (impl) clear(*this);
    }

    Drafter::Drafter(Drafter &&) noexcept = default;

    Drafter &Drafter::operator=(Drafter &&other) noexcept {
        if (this != &other) {
            if (impl) clear(*this);
            impl = std::move(other.impl);
        }
        return *this;
    }

    bool build(Drafter &D, const Loader &loader, const TargetSource &src,
               std::string &err) {
        if (D.impl) clear(D);
        err.clear();
        const Config &cfg = loader.config();
        if (!validateConfig(cfg, err)) return false;
        if (!validateTarget(cfg, src.nLayers, src.hidden, src.vocab, err)) return false;
        if (src.lmHead == nullptr || src.tokenEmbd == nullptr) {
            err = "DFlash: target LM head or token embedding is missing";
            return false;
        }
        if (src.lmHeadType != static_cast<uint32_t>(GGML_TYPE_Q4_K) ||
            src.hidden % 256u != 0 || src.hidden == 0) {
            err = "DFlash: target head/embedding must be Q4_K with hidden % 256";
            return false;
        }
        if (src.lmHeadRows < src.vocab || src.tokenEmbdRows < src.vocab) {
            err = "DFlash: target head/embedding rows are below the vocabulary";
            return false;
        }
        if (src.targetDevice == 1) {
            err = "DFlash: target and drafter must be on different cards";
            return false;
        }
        if (src.lmHeadDevice != 0 && src.lmHeadDevice != 1) {
            err = "DFlash: target LM head device must be card 0 or 1";
            return false;
        }

        DeviceGuard guard(1);
        D.impl = std::make_unique<Drafter::Impl>();
        Drafter::Impl &I = *D.impl;
        I.device = 1;
        I.targetDevice = src.targetDevice;
        I.hidden = cfg.hidden;
        I.vocab = cfg.vocab;
        I.nLayers = cfg.nLayers;
        I.ffn = cfg.ffn;
        I.nHeads = cfg.nHeads;
        I.nKVHeads = cfg.nKVHeads;
        I.headDim = cfg.headDim;
        I.blockSize = cfg.blockSize;
        I.convKernel = cfg.convKernel;
        I.convGroup = cfg.convGroup;
        I.selectorRank = cfg.selectorRank;
        I.selectorTopK = cfg.selectorTopK;
        I.contextLength = cfg.contextLength;
        I.slidingWindow = cfg.slidingWindow;
        I.maskTokenId = cfg.maskTokenId;
        I.rmsEps = cfg.rmsEps;
        I.ropeTheta = cfg.ropeTheta;
        I.targetLayers = cfg.targetLayers;
        I.logitScale = src.logitScale;
        I.softcap = src.softcap;
        I.lmHeadType = src.lmHeadType;
        I.lmHeadRows = src.lmHeadRows;
        I.tokenEmbdRows = src.tokenEmbdRows;

        if (cudaStreamCreateWithFlags(&I.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cublasCreate(&I.cublas) != CUBLAS_STATUS_SUCCESS) {
            cudaGetLastError();
            err = "DFlash: cannot create the device stream or cuBLAS handle";
            clear(D);
            return false;
        }
        cublasSetStream(I.cublas, I.stream);

        // The bridge has already checked and enabled the peer directions; this
        // is a direct copy and leaves the target untouched.
        const cudaError_t enable = cudaDeviceEnablePeerAccess(src.targetDevice, 0);
        if (enable != cudaSuccess && enable != cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            err = "DFlash: peer access to the target card is unavailable";
            clear(D);
            return false;
        }
        if (enable == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

        const uint32_t blocksPerRow = src.hidden / 256u;
        const size_t headBytes = static_cast<size_t>(src.lmHeadRows) * blocksPerRow * 144u;
        const size_t embedBytes = static_cast<size_t>(src.tokenEmbdRows) * blocksPerRow * 144u;
        void *head = nullptr;
        void *embed = nullptr;
        if (cudaMalloc(&head, headBytes) != cudaSuccess ||
            cudaMalloc(&embed, embedBytes) != cudaSuccess) {
            cudaGetLastError();
            if (head != nullptr) cudaFree(head);
            if (embed != nullptr) cudaFree(embed);
            err = "DFlash: cannot allocate the target head/embedding copies";
            clear(D);
            return false;
        }
        // The split target keeps the LM head on card 1 (the drafter's card),
        // so that copy is a local D2D; the token embedding stays on card 0.
        const cudaError_t headCopy =
                src.lmHeadDevice == 1
                        ? cudaMemcpyAsync(head, src.lmHead, headBytes,
                                          cudaMemcpyDeviceToDevice, I.stream)
                        : cudaMemcpyPeerAsync(head, 1, src.lmHead, src.lmHeadDevice,
                                              headBytes, I.stream);
        if (headCopy != cudaSuccess ||
            cudaMemcpyPeerAsync(embed, 1, src.tokenEmbd, src.targetDevice, embedBytes,
                                I.stream) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(head);
            cudaFree(embed);
            err = "DFlash: target head/embedding peer copy failed";
            clear(D);
            return false;
        }
        I.lmHead = head;
        I.tokenEmbd = embed;
        I.bytes += headBytes + embedBytes;

        Uploader up;
        up.stream = I.stream;
        up.device = 1;
        if (!up.uploadRaw(loader, "fc.weight", &I.fc, err) ||
            !up.uploadF32(loader, "enc.output_norm.weight", &I.encNorm, err) ||
            !up.uploadF32(loader, "output_norm.weight", &I.outNorm, err) ||
            !up.uploadBF16ToF32(loader, "selector_hidden.weight", &I.selectorHidden, err) ||
            !up.uploadHostBF16(loader, "selector_predecessor.weight",
                               &I.selectorPred, err) ||
            !up.uploadHostBF16(loader, "selector_successor.weight",
                               &I.selectorSucc, err)) {
            I.bytes += up.bytes;
            clear(D);
            return false;
        }
        I.layers.resize(cfg.nLayers);
        for (uint32_t i = 0; i < cfg.nLayers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto &L = I.layers[i];
            if (!up.uploadF32(loader, (p + "attn_norm.weight").c_str(), &L.attnNorm, err) ||
                !up.uploadRaw(loader, (p + "attn_q.weight").c_str(), &L.attnQ, err) ||
                !up.uploadRaw(loader, (p + "attn_k.weight").c_str(), &L.attnK, err) ||
                !up.uploadRaw(loader, (p + "attn_v.weight").c_str(), &L.attnV, err) ||
                !up.uploadRaw(loader, (p + "attn_output.weight").c_str(), &L.attnO, err) ||
                !up.uploadF32(loader, (p + "attn_q_norm.weight").c_str(),
                              &L.attnQNorm, err) ||
                !up.uploadF32(loader, (p + "attn_k_norm.weight").c_str(),
                              &L.attnKNorm, err) ||
                !up.uploadF32(loader, (p + "ffn_norm.weight").c_str(), &L.ffnNorm, err) ||
                !up.uploadRaw(loader, (p + "ffn_gate.weight").c_str(), &L.ffnGate, err) ||
                !up.uploadRaw(loader, (p + "ffn_up.weight").c_str(), &L.ffnUp, err) ||
                !up.uploadRaw(loader, (p + "ffn_down.weight").c_str(), &L.ffnDown, err) ||
                !up.uploadF32(loader, (p + "attn_conv_base").c_str(),
                              &L.attnConvBase, err) ||
                !up.uploadBF16ToF32(loader, (p + "attn_conv_proj.weight").c_str(),
                                    &L.attnConvProj, err) ||
                !up.uploadF32(loader, (p + "ffn_conv_base").c_str(),
                              &L.ffnConvBase, err) ||
                !up.uploadBF16ToF32(loader, (p + "ffn_conv_proj.weight").c_str(),
                                    &L.ffnConvProj, err)) {
                I.bytes += up.bytes;
                clear(D);
                return false;
            }
        }
        I.bytes += up.bytes;
        I.handoffRows = 512u;
        I.ringPositions = cfg.slidingWindow;
        const size_t handoffBytes =
                static_cast<size_t>(I.handoffRows) * 5u * I.hidden * sizeof(float);
        const size_t featureBytes =
                static_cast<size_t>(I.handoffRows) * I.hidden * sizeof(float);
        const size_t kvBytes = static_cast<size_t>(I.handoffRows) *
                               I.nKVHeads * I.headDim * sizeof(float);
        const size_t ringBytes = static_cast<size_t>(cfg.nLayers) * I.nKVHeads *
                                 I.ringPositions * I.headDim * sizeof(__half);
        auto allocOne = [&](size_t size, void **ptr, const char *what) {
            if (cudaMalloc(ptr, size) != cudaSuccess) {
                cudaGetLastError();
                err = std::string("DFlash: cannot allocate ") + what;
                return false;
            }
            I.bytes += size;
            return true;
        };
        if (I.ringPositions == 0 ||
            !allocOne(handoffBytes, reinterpret_cast<void **>(&I.handoffSlot),
                      "target handoff slot") ||
            !allocOne(featureBytes, reinterpret_cast<void **>(&I.fcOut),
                      "feature scratch") ||
            !allocOne(featureBytes, reinterpret_cast<void **>(&I.hOut),
                      "feature output") ||
            !allocOne(kvBytes, reinterpret_cast<void **>(&I.tmpK), "K scratch") ||
            !allocOne(kvBytes, reinterpret_cast<void **>(&I.tmpV), "V scratch") ||
            !allocOne(ringBytes, reinterpret_cast<void **>(&I.ringK),
                      "K context ring") ||
            !allocOne(ringBytes, reinterpret_cast<void **>(&I.ringV),
                      "V context ring")) {
            clear(D);
            return false;
        }
        I.maxBlock = cfg.blockSize;
        const size_t blkHiddenBytes =
                static_cast<size_t>(I.maxBlock) * I.hidden * sizeof(float);
        const size_t blkQBytes = static_cast<size_t>(I.maxBlock) *
                                 I.nHeads * I.headDim * sizeof(float);
        const size_t blkKVBytes =
                static_cast<size_t>(I.maxBlock) * I.nKVHeads * I.headDim * sizeof(float);
        const size_t blkFfnBytes =
                static_cast<size_t>(I.maxBlock) * I.ffn * sizeof(float);
        const size_t convProjCols =
                2u * I.convKernel * (I.hidden / I.convGroup);
        const size_t blkConvBytes =
                static_cast<size_t>(I.maxBlock) * convProjCols * sizeof(float);
        if (I.maxBlock == 0 ||
            !allocOne(blkHiddenBytes, reinterpret_cast<void **>(&I.blkHidden),
                      "block hidden") ||
            !allocOne(blkHiddenBytes, reinterpret_cast<void **>(&I.blkNorm),
                      "block norm") ||
            !allocOne(blkQBytes, reinterpret_cast<void **>(&I.blkQ), "block Q") ||
            !allocOne(blkKVBytes, reinterpret_cast<void **>(&I.blkK), "block K") ||
            !allocOne(blkKVBytes, reinterpret_cast<void **>(&I.blkV), "block V") ||
            !allocOne(blkQBytes, reinterpret_cast<void **>(&I.blkAttn), "block attn") ||
            !allocOne(blkHiddenBytes, reinterpret_cast<void **>(&I.blkAttnO),
                      "block attnO") ||
            !allocOne(blkFfnBytes, reinterpret_cast<void **>(&I.blkGate),
                      "block gate") ||
            !allocOne(blkFfnBytes, reinterpret_cast<void **>(&I.blkUp), "block up") ||
            !allocOne(blkHiddenBytes, reinterpret_cast<void **>(&I.blkFfnOut),
                      "block ffnOut") ||
            !allocOne(blkConvBytes, reinterpret_cast<void **>(&I.blkConvDyn),
                      "block conv dynamic") ||
            !allocOne(blkHiddenBytes, reinterpret_cast<void **>(&I.blkConvOut),
                      "block conv output") ||
            !allocOne(static_cast<size_t>(8u) * I.vocab * sizeof(float),
                      reinterpret_cast<void **>(&I.blkLogits), "target head logits") ||
            !allocOne(static_cast<size_t>(8u) * I.selectorTopK * sizeof(int32_t),
                      reinterpret_cast<void **>(&I.blkCandIds), "top-k ids") ||
            !allocOne(static_cast<size_t>(8u) * I.selectorTopK * sizeof(float),
                      reinterpret_cast<void **>(&I.blkUnary), "top-k unary") ||
            !allocOne(static_cast<size_t>(I.maxBlock) * I.selectorRank *
                              sizeof(float),
                      reinterpret_cast<void **>(&I.blkHproj), "selector hproj") ||
            !allocOne(static_cast<size_t>(I.maxBlock) * sizeof(int32_t),
                      reinterpret_cast<void **>(&I.blkIds), "block token ids")) {
            clear(D);
            return false;
        }
        if (cudaEventCreateWithFlags(&I.slotFree, cudaEventDisableTiming) !=
                    cudaSuccess ||
            cudaEventCreateWithFlags(&I.copyDone, cudaEventDisableTiming) !=
                    cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: cannot create handoff events";
            clear(D);
            return false;
        }
        if (cudaEventRecord(I.slotFree, I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: cannot prime the handoff event";
            clear(D);
            return false;
        }
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: build stream failed";
            clear(D);
            return false;
        }
        I.built = true;
        return true;
    }

    void clear(Drafter &D) {
        if (!D.impl) return;
        DeviceGuard guard(1);
        freeImpl(*D.impl);
        D.impl.reset();
    }

    void reset(Drafter &D) {
        if (!D.impl) return;
        D.impl->validEnd = 0;
    }

    bool ingestTargetRows(Drafter &D, const float *taps, uint32_t rows, uint32_t pos,
                          void *sourceStream, std::string &err) {
        if (!D.impl || !D.impl->built) {
            err = "DFlash: drafter is not built";
            return false;
        }
        if (rows == 0) return true;
        Drafter::Impl &I = *D.impl;
        if (taps == nullptr || sourceStream == nullptr) {
            err = "DFlash: target tap pointer or stream is missing";
            return false;
        }
        if (rows > I.handoffRows) {
            err = "DFlash: target tap batch exceeds the handoff slot";
            return false;
        }
        if (pos != I.validEnd) {
            err = "DFlash: target taps are not at the valid context end";
            return false;
        }
        DeviceGuard guard(1);
        cudaStream_t src = static_cast<cudaStream_t>(sourceStream);
        // Synchronous single-slot handoff: the target stream is already idle
        // at the deferred commit; normal prompt/single chunks complete before
        // the sink returns. The slot is protected by syncing the DFlash stream
        // before overwriting it.
        if (cudaStreamSynchronize(I.stream) != cudaSuccess ||
            cudaStreamSynchronize(src) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: handoff stream sync failed";
            return false;
        }
        const size_t bytes = static_cast<size_t>(rows) * 5u * I.hidden * sizeof(float);
        if (cudaMemcpyPeer(I.handoffSlot, 1, taps, I.targetDevice, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: target stage peer copy failed";
            return false;
        }
        if (!computeFeatureH(I, rows, err)) return false;
        for (uint32_t layer = 0; layer < I.nLayers; ++layer) {
            if (!computeLayerKV(I, layer, rows, pos, err)) return false;
        }
        I.validEnd += rows;
        return true;
    }

    std::vector<int32_t> draft(Drafter &D, int32_t pendingToken, uint32_t anchorPos,
                               uint32_t maxDraft, std::string &err) {
        if (!D.impl || !D.impl->built) {
            err = "DFlash: drafter is not built";
            return {};
        }
        Drafter::Impl &I = *D.impl;
        if (anchorPos != I.validEnd) {
            err = "DFlash: draft anchor does not match the committed context";
            return {};
        }
        if (pendingToken < 0 || static_cast<uint32_t>(pendingToken) >= I.vocab) {
            err = "DFlash: pending token is outside the vocabulary";
            return {};
        }
        const uint32_t nDraft = std::min<uint32_t>(maxDraft, 15u);
        if (nDraft == 0) return {};
        const uint32_t rows = 1u + nDraft;
        if (rows > I.maxBlock || I.selectorRank == 0 || I.selectorTopK == 0 ||
            I.lmHead == nullptr || I.tokenEmbd == nullptr ||
            I.selectorPred == nullptr || I.selectorSucc == nullptr) {
            err = "DFlash: draft state is incomplete";
            return {};
        }
        DeviceGuard guard(1);
        std::vector<int32_t> blockIds(rows, I.maskTokenId);
        blockIds[0] = pendingToken;
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: draft stream sync failed";
            return {};
        }
        if (cudaMemcpyAsync(I.blkIds, blockIds.data(), rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, I.stream) != cudaSuccess ||
            !launchEmbedRaw(I.tokenEmbd, I.lmHeadType, I.tokenEmbdRows, I.blkIds,
                            I.blkHidden, rows, I.hidden, I.stream)) {
            cudaGetLastError();
            err = "DFlash: draft embedding failed";
            return {};
        }
        for (uint32_t layer = 0; layer < I.nLayers; ++layer) {
            if (!runDraftLayer(I, layer, rows, anchorPos, err)) return {};
        }
        if (!launchRmsNormRows(I.blkHidden, I.outNorm, I.blkNorm, rows, I.hidden,
                               I.rmsEps, I.stream)) {
            err = "DFlash: output norm failed";
            return {};
        }
        const uint32_t rank = I.selectorRank;
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t hst = cublasSgemm(
                I.cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rank),
                static_cast<int>(nDraft), static_cast<int>(I.hidden), &alpha,
                I.selectorHidden, static_cast<int>(I.hidden), I.blkNorm + I.hidden,
                static_cast<int>(I.hidden), &beta, I.blkHproj,
                static_cast<int>(rank));
        if (hst != CUBLAS_STATUS_SUCCESS) {
            err = "DFlash: selector hproj GEMM failed";
            return {};
        }
        std::vector<std::vector<int32_t>> candidates(nDraft);
        std::vector<std::vector<float>> unary(nDraft);
        for (uint32_t g = 0; g < nDraft; g += 8u) {
            const uint32_t n = std::min(8u, nDraft - g);
            const float *x = I.blkNorm + static_cast<size_t>(1u + g) * I.hidden;
            if (!tinycoder::gpu::int8Gemv(static_cast<int>(I.lmHeadType), I.lmHead, x,
                                          I.blkLogits, n, I.lmHeadRows, I.hidden,
                                          static_cast<void *>(I.stream))) {
                err = "DFlash: target head GEMV failed";
                return {};
            }
            if (!launchTopK16(I.blkLogits, n, I.vocab, I.logitScale, I.softcap,
                              I.blkCandIds, I.blkUnary, I.stream)) {
                err = "DFlash: target head top-k failed";
                return {};
            }
            if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
                cudaGetLastError();
                err = "DFlash: top-k stream failed";
                return {};
            }
            std::vector<int32_t> ids(static_cast<size_t>(n) * 16u);
            std::vector<float> vals(static_cast<size_t>(n) * 16u);
            if (cudaMemcpy(ids.data(), I.blkCandIds, ids.size() * sizeof(int32_t),
                           cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(vals.data(), I.blkUnary, vals.size() * sizeof(float),
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();
                err = "DFlash: top-k copy failed";
                return {};
            }
            for (uint32_t r = 0; r < n; ++r) {
                candidates[g + r].assign(ids.begin() + static_cast<size_t>(r) * 16u,
                                         ids.begin() + static_cast<size_t>(r + 1u) * 16u);
                unary[g + r].assign(vals.begin() + static_cast<size_t>(r) * 16u,
                                    vals.begin() + static_cast<size_t>(r + 1u) * 16u);
            }
        }
        std::vector<std::vector<float>> hproj(nDraft);
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: selector stream sync failed";
            return {};
        }
        std::vector<float> hprojHost(static_cast<size_t>(nDraft) * rank);
        if (cudaMemcpy(hprojHost.data(), I.blkHproj, hprojHost.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: selector hproj copy failed";
            return {};
        }
        for (uint32_t r = 0; r < nDraft; ++r) {
            hproj[r].assign(hprojHost.begin() + static_cast<size_t>(r) * rank,
                            hprojHost.begin() + static_cast<size_t>(r + 1u) * rank);
        }
        const SelectorWalkResult walk = selectorWalk(
                pendingToken, candidates, unary, hproj, I.selectorPred,
                I.selectorSucc, rank, I.selectorTopK);
        if (walk.tokens.size() != nDraft) {
            err = "DFlash: selector walk failed";
            return {};
        }
        return walk.tokens;
    }

    size_t deviceBytes(const Drafter &D) {
        return D.impl ? D.impl->bytes : 0;
    }

    bool debugEmbedRaw(Drafter &D, int32_t token, std::vector<float> &out,
                       std::string &err) {
        if (!D.impl || !D.impl->built) {
            err = "DFlash: drafter is not built";
            return false;
        }
        Drafter::Impl &I = *D.impl;
        DeviceGuard guard(1);
        int32_t *dIds = nullptr;
        float *dOut = nullptr;
        if (cudaMalloc(&dIds, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&dOut, static_cast<size_t>(I.hidden) * sizeof(float)) !=
                    cudaSuccess) {
            cudaGetLastError();
            if (dIds != nullptr) cudaFree(dIds);
            if (dOut != nullptr) cudaFree(dOut);
            err = "DFlash: cannot allocate the raw embedding probe";
            return false;
        }
        if (cudaMemcpyAsync(dIds, &token, sizeof(int32_t), cudaMemcpyHostToDevice,
                            I.stream) != cudaSuccess ||
            !launchEmbedRaw(I.tokenEmbd, I.lmHeadType, I.tokenEmbdRows, dIds, dOut,
                            1u, I.hidden, I.stream) ||
            cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(dIds);
            cudaFree(dOut);
            err = "DFlash: raw embedding probe failed";
            return false;
        }
        out.resize(I.hidden);
        const cudaError_t copy =
                cudaMemcpy(out.data(), dOut, static_cast<size_t>(I.hidden) * sizeof(float),
                           cudaMemcpyDeviceToHost);
        cudaFree(dIds);
        cudaFree(dOut);
        if (copy != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: raw embedding probe copy failed";
            return false;
        }
        return true;
    }

    bool debugTargetFeatures(Drafter &D, const float *hostTaps, uint32_t rows,
                             uint32_t pos, uint32_t layer, std::vector<float> &h,
                             std::vector<float> &k, std::vector<float> &v,
                             std::string &err) {
        if (!D.impl || !D.impl->built) {
            err = "DFlash: drafter is not built";
            return false;
        }
        Drafter::Impl &I = *D.impl;
        if (hostTaps == nullptr || rows == 0 || rows > I.handoffRows ||
            layer >= I.nLayers) {
            err = "DFlash: invalid feature probe";
            return false;
        }
        DeviceGuard guard(1);
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: feature probe stream sync failed";
            return false;
        }
        const size_t tapBytes = static_cast<size_t>(rows) * 5u * I.hidden * sizeof(float);
        if (cudaMemcpyAsync(I.handoffSlot, hostTaps, tapBytes, cudaMemcpyHostToDevice,
                            I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: feature probe upload failed";
            return false;
        }
        if (!computeFeatureH(I, rows, err) || !computeLayerKV(I, layer, rows, pos, err))
            return false;
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: feature probe compute failed";
            return false;
        }
        h.resize(static_cast<size_t>(rows) * I.hidden);
        const uint32_t kvRows = I.nKVHeads * I.headDim;
        k.resize(static_cast<size_t>(rows) * kvRows);
        v.resize(static_cast<size_t>(rows) * kvRows);
        if (cudaMemcpy(h.data(), I.hOut, h.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(k.data(), I.tmpK, k.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(v.data(), I.tmpV, v.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: feature probe copy failed";
            return false;
        }
        return true;
    }

    bool debugIngestHost(Drafter &D, const float *hostTaps, uint32_t rows,
                         uint32_t pos, std::string &err) {
        if (!D.impl || !D.impl->built) {
            err = "DFlash: drafter is not built";
            return false;
        }
        Drafter::Impl &I = *D.impl;
        if (rows == 0) return true;
        if (hostTaps == nullptr || rows > I.handoffRows) {
            err = "DFlash: invalid host ingest probe";
            return false;
        }
        if (pos != I.validEnd) {
            err = "DFlash: host ingest is not at the valid context end";
            return false;
        }
        DeviceGuard guard(1);
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: host ingest stream sync failed";
            return false;
        }
        const size_t bytes = static_cast<size_t>(rows) * 5u * I.hidden * sizeof(float);
        if (cudaMemcpyAsync(I.handoffSlot, hostTaps, bytes, cudaMemcpyHostToDevice,
                            I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: host ingest upload failed";
            return false;
        }
        if (!computeFeatureH(I, rows, err)) return false;
        for (uint32_t layer = 0; layer < I.nLayers; ++layer) {
            if (!computeLayerKV(I, layer, rows, pos, err)) return false;
        }
        I.validEnd += rows;
        return true;
    }

    uint32_t debugValidEnd(const Drafter &D) {
        return D.impl ? D.impl->validEnd : 0u;
    }

    bool debugAnchorValid(const Drafter &D, uint32_t anchorPos) {
        return D.impl && anchorPos == D.impl->validEnd;
    }

    std::vector<float> debugRingK(const Drafter &D, uint32_t layer, uint32_t head,
                                  uint32_t pos) {
        std::vector<float> out;
        if (!D.impl || !D.impl->built || layer >= D.impl->nLayers ||
            head >= D.impl->nKVHeads || D.impl->ringPositions == 0) {
            return out;
        }
        Drafter::Impl &I = *D.impl;
        DeviceGuard guard(1);
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            return out;
        }
        const size_t offset =
                ((static_cast<size_t>(layer) * I.nKVHeads + head) * I.ringPositions +
                 (pos % I.ringPositions)) *
                I.headDim;
        std::vector<__half> host(I.headDim);
        if (cudaMemcpy(host.data(), I.ringK + offset, I.headDim * sizeof(__half),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return out;
        }
        out.resize(I.headDim);
        for (uint32_t d = 0; d < I.headDim; ++d) out[d] = __half2float(host[d]);
        return out;
    }

    std::vector<float> debugRingV(const Drafter &D, uint32_t layer, uint32_t head,
                                  uint32_t pos) {
        std::vector<float> out;
        if (!D.impl || !D.impl->built || layer >= D.impl->nLayers ||
            head >= D.impl->nKVHeads || D.impl->ringPositions == 0) {
            return out;
        }
        Drafter::Impl &I = *D.impl;
        DeviceGuard guard(1);
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            return out;
        }
        const size_t offset =
                ((static_cast<size_t>(layer) * I.nKVHeads + head) * I.ringPositions +
                 (pos % I.ringPositions)) *
                I.headDim;
        std::vector<__half> host(I.headDim);
        if (cudaMemcpy(host.data(), I.ringV + offset, I.headDim * sizeof(__half),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return out;
        }
        out.resize(I.headDim);
        for (uint32_t d = 0; d < I.headDim; ++d) out[d] = __half2float(host[d]);
        return out;
    }

    bool debugDflashConvProj(Drafter &D, const float *hostNorm, uint32_t rows,
                             uint32_t layer, bool ffn, std::vector<float> &out,
                             std::string &err) {
        if (!D.impl || !D.impl->built) {
            err = "DFlash: drafter is not built";
            return false;
        }
        Drafter::Impl &I = *D.impl;
        if (hostNorm == nullptr || rows == 0 || rows > I.maxBlock ||
            layer >= I.nLayers) {
            err = "DFlash: invalid conv projection probe";
            return false;
        }
        Drafter::Impl::Layer &L = I.layers[layer];
        DeviceGuard guard(1);
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: conv projection stream sync failed";
            return false;
        }
        const size_t bytes = static_cast<size_t>(rows) * I.hidden * sizeof(float);
        if (cudaMemcpyAsync(I.blkNorm, hostNorm, bytes, cudaMemcpyHostToDevice,
                            I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: conv projection upload failed";
            return false;
        }
        if (!convProject(I, I.blkNorm, I.blkConvDyn,
                         ffn ? L.ffnConvProj : L.attnConvProj, rows, err)) {
            return false;
        }
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: conv projection compute failed";
            return false;
        }
        const size_t projected =
                2u * I.convKernel * (I.hidden / I.convGroup);
        out.resize(static_cast<size_t>(rows) * projected);
        if (cudaMemcpy(out.data(), I.blkConvDyn, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: conv projection copy failed";
            return false;
        }
        return true;
    }

    bool debugDraftLayer(Drafter &D, const float *hostHidden, uint32_t rows,
                         uint32_t pos0, uint32_t layer, std::vector<float> &out,
                         std::string &err) {
        if (!D.impl || !D.impl->built) {
            err = "DFlash: drafter is not built";
            return false;
        }
        Drafter::Impl &I = *D.impl;
        if (hostHidden == nullptr || rows == 0 || rows > I.maxBlock ||
            layer >= I.nLayers || pos0 != I.validEnd) {
            err = "DFlash: invalid draft layer probe";
            return false;
        }
        DeviceGuard guard(1);
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: layer probe stream sync failed";
            return false;
        }
        const size_t bytes = static_cast<size_t>(rows) * I.hidden * sizeof(float);
        if (cudaMemcpyAsync(I.blkHidden, hostHidden, bytes, cudaMemcpyHostToDevice,
                            I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: layer probe upload failed";
            return false;
        }
        if (!runDraftLayer(I, layer, rows, pos0, err)) return false;
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: layer probe compute failed";
            return false;
        }
        out.resize(static_cast<size_t>(rows) * I.hidden);
        if (cudaMemcpy(out.data(), I.blkHidden, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = "DFlash: layer probe copy failed";
            return false;
        }
        return true;
    }

}// namespace tinycoder::dflash
