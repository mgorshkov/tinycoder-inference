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

// GPUComputeQwen4Attn.cu -- qwen4exp full-attention batch prefill on the device.
//
// The prefill front keeps the host KV cache as the source of truth (the token
// decode path still reads it), uploads the rows needed by this prompt to a
// device mirror, and runs the existing qwen35 grouped-query prefill attention
// kernel (headDim 256, GQA) over them.  Q is the host normed/RoPE'd compact Q;
// the caller applies the sigmoid output gate after this returns the ungated
// attention output.  Any other head width returns false so the caller keeps the
// host attention loop.

#include "gpu/Qwen4Attn.hpp"

#ifdef USE_CUDA

#include "GPUComputeInternal.hpp"
#include "Model.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace tinycoder::gpu {
    namespace {
        constexpr uint32_t kQ4AttnHd = 256u;

        struct Q4AttnState {
            float *k = nullptr;
            float *v = nullptr;
            uint64_t kvBytes = 0;
            float *q = nullptr;
            uint64_t qBytes = 0;
            float *out = nullptr;
            uint64_t outBytes = 0;
            float *qg = nullptr;
            uint64_t qgBytes = 0;
            float *kProj = nullptr;
            uint64_t kProjBytes = 0;
            float *vProj = nullptr;
            uint64_t vProjBytes = 0;
            float *qNormDev = nullptr;
            uint64_t qNormBytes = 0;
            float *kNormDev = nullptr;
            uint64_t kNormBytes = 0;
            float *cosDev = nullptr;
            uint64_t cosBytes = 0;
            float *sinDev = nullptr;
            uint64_t sinBytes = 0;
            uint32_t mropeNdim = 0;
            uint32_t mropeMaxSeq = 0;
            float mropeTheta = 0.0f;
            std::vector<uint32_t> kvValidRows;
            uint32_t nSlots = 0;
            uint32_t maxSeq = 0;
            uint32_t nKV = 0;
            uint32_t hd = 0;
        };

        Q4AttnState &q4AttnState() {
            thread_local Q4AttnState s;
            return s;
        }

        bool ensureBuffer(float *&p, uint64_t &cap, uint64_t need) {
            if (p != nullptr && cap >= need) return true;
            if (cudaStreamSynchronize(g_stream) != cudaSuccess) return false;
            if (p != nullptr) cudaFree(p);
            p = nullptr;
            cap = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&p), need) !=
                cudaSuccess) {
                return false;
            }
            cap = need;
            return true;
        }

    }// namespace

    bool qwen4AttnPrefill(uint32_t nTok, uint32_t nHeads, uint32_t nKVHeads,
                          uint32_t headDim, uint32_t slot, uint32_t nSlots,
                          uint32_t maxSeq, uint32_t pos0, const float *hostQ,
                          const float *hostKCache, const float *hostVCache,
                          float *hostOut, std::string &errMsg) {
        if (nTok == 0u || nHeads == 0u || nKVHeads == 0u || nSlots == 0u ||
            headDim != kQ4AttnHd || hostQ == nullptr ||
            hostKCache == nullptr || hostVCache == nullptr ||
            hostOut == nullptr || slot >= nSlots || maxSeq < pos0 + nTok ||
            (nHeads % nKVHeads) != 0u) {
            errMsg = "qwen4AttnPrefill: unsupported geometry or range";
            return false;
        }
        const uint32_t group = nHeads / nKVHeads;
        if (group == 0u || group > 32u) {
            errMsg = "qwen4AttnPrefill: unsupported head group";
            return false;
        }
        const uint64_t qNeed =
                static_cast<uint64_t>(nTok) * nHeads * headDim * sizeof(float);
        const uint64_t rowFloats =
                static_cast<uint64_t>(nKVHeads) * headDim;
        const uint64_t kvNeed = static_cast<uint64_t>(nSlots) * maxSeq *
                                rowFloats * sizeof(float);
        Q4AttnState &st = q4AttnState();
        if (st.nSlots != nSlots || st.maxSeq != maxSeq ||
            st.nKV != nKVHeads || st.hd != headDim) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (st.k != nullptr) cudaFree(st.k);
            if (st.v != nullptr) cudaFree(st.v);
            st.k = nullptr;
            st.v = nullptr;
            st.kvBytes = 0;
            st.nSlots = nSlots;
            st.maxSeq = maxSeq;
            st.nKV = nKVHeads;
            st.hd = headDim;
            st.kvValidRows.assign(nSlots, 0u);
        }
        if (st.k == nullptr || st.v == nullptr || st.kvBytes < kvNeed) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (st.k != nullptr) cudaFree(st.k);
            if (st.v != nullptr) cudaFree(st.v);
            st.k = nullptr;
            st.v = nullptr;
            st.kvBytes = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&st.k), kvNeed) !=
                cudaSuccess) {
                errMsg = "qwen4AttnPrefill: K cache allocation failed";
                return false;
            }
            if (cudaMalloc(reinterpret_cast<void **>(&st.v), kvNeed) !=
                cudaSuccess) {
                cudaFree(st.k);
                st.k = nullptr;
                errMsg = "qwen4AttnPrefill: V cache allocation failed";
                return false;
            }
            st.kvBytes = kvNeed;
            st.kvValidRows.assign(nSlots, 0u);
        }
        if (!ensureBuffer(st.q, st.qBytes, qNeed) ||
            !ensureBuffer(st.out, st.outBytes, qNeed)) {
            errMsg = "qwen4AttnPrefill: scratch allocation failed";
            return false;
        }

        const uint64_t rows = static_cast<uint64_t>(pos0) + nTok;
        const uint64_t slotOff =
                static_cast<uint64_t>(slot) * maxSeq * rowFloats;
        const uint64_t rowBytes = rows * rowFloats * sizeof(float);
        cudaError_t ce = cudaMemcpyAsync(st.q, hostQ, qNeed,
                                         cudaMemcpyHostToDevice, g_stream);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(st.k + slotOff, hostKCache, rowBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        }
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(st.v + slotOff, hostVCache, rowBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnPrefill: upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }

        uint32_t tq = 2u;
        if (const char *e = std::getenv("TINYCODER_QWEN4_ATTN_TQ")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 4) tq = static_cast<uint32_t>(v);
        }
        if (group * tq > 32u) tq = 32u / group;
        if (tq == 0u) tq = 1u;
        // The qwen35 kernel reads the qGate pointer as the interleaved
        // [q|gate] projection; nullptr skips the gate and the caller applies
        // it on the host from the already-available host qg buffer.
        const uint32_t gridX = (nTok + tq - 1u) / tq;
        kQ35PrefillAttnSharedKVGroupMQ<kQ4AttnHd>
                <<<dim3(gridX, nKVHeads), dim3(32u, group * tq), 0, g_stream>>>(
                        st.q, st.k + slotOff, st.v + slotOff, nullptr, st.out,
                        nTok, nHeads, nKVHeads, pos0, nullptr,
                        1.0f / std::sqrt(static_cast<float>(headDim)), tq);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnPrefill: launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpyAsync(hostOut, st.out, qNeed, cudaMemcpyDeviceToHost,
                             g_stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnPrefill: download: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        return true;
    }


    bool qwen4AttnFull(GPUModel *gpu, uint32_t nTok, uint32_t nHeads,
                       uint32_t nKVHeads, uint32_t headDim, uint32_t nDims,
                       float theta, uint32_t maxSeq, uint32_t slot,
                       uint32_t nSlots, uint32_t pos0,
                       const QuantizedMatrix *qW, const QuantizedMatrix *kW,
                       const QuantizedMatrix *vW, const float *mixDev,
                       const float *qNorm, const float *kNorm,
                       float *hostKCache, float *hostVCache,
                       std::string &errMsg, const uint32_t *posDev,
                       bool graphMode) {
        if (gpu == nullptr || nTok == 0u || nHeads == 0u || nKVHeads == 0u ||
            nSlots == 0u || headDim != kQ4AttnHd || nDims == 0u ||
            (nDims & 1u) != 0u || nDims > headDim || theta <= 0.0f ||
            maxSeq < pos0 + nTok || slot >= nSlots || qW == nullptr ||
            kW == nullptr || vW == nullptr || mixDev == nullptr ||
            qNorm == nullptr || kNorm == nullptr ||
            (!graphMode && (hostKCache == nullptr || hostVCache == nullptr)) ||
            (graphMode && posDev == nullptr) || (nHeads % nKVHeads) != 0u) {
            errMsg = "qwen4AttnFull: unsupported geometry or null buffer";
            return false;
        }
        struct Q4AttnProfScope {
            bool on = false;
            cudaStream_t s = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            double *acc = nullptr;
            Q4AttnProfScope(bool enable, cudaStream_t stream, double *a)
                : on(enable), s(stream), acc(a) {
                if (on) {
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, s);
                }
            }
            ~Q4AttnProfScope() {
                if (!on) return;
                if (cudaEventRecord(e1, s) == cudaSuccess &&
                    cudaEventSynchronize(e1) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess)
                        *acc += static_cast<double>(ms);
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
        } attnProf(std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr &&
                           nTok == 1u,
                   g_stream, gpu->qwen4AttnGpuMsPtr());
        const uint32_t group = nHeads / nKVHeads;
        if (group == 0u || group > 32u) {
            errMsg = "qwen4AttnFull: unsupported head group";
            return false;
        }
        const uint32_t hidden = qW->cols;
        if (qW->empty() || kW->empty() || vW->empty() || hidden == 0u ||
            qW->rows != nHeads * 2u * headDim ||
            kW->rows != nKVHeads * headDim ||
            vW->rows != nKVHeads * headDim || kW->cols != hidden ||
            vW->cols != hidden) {
            errMsg = "qwen4AttnFull: unsupported projection shape";
            return false;
        }
        auto rowBytesOf = [](const QuantizedMatrix &m) -> uint64_t {
            const uint32_t bs = ggmlBlockSize(m.type);
            const uint32_t ts = ggmlTypeSize(m.type);
            if (bs == 0u || ts == 0u) return 0u;
            return ((static_cast<uint64_t>(m.cols) + bs - 1u) / bs) * ts;
        };
        const uint64_t qRowBytes = rowBytesOf(*qW);
        const uint64_t kRowBytes = rowBytesOf(*kW);
        const uint64_t vRowBytes = rowBytesOf(*vW);
        if (qRowBytes == 0u || kRowBytes == 0u || vRowBytes == 0u) {
            errMsg = "qwen4AttnFull: unmapped projection type";
            return false;
        }
        const uint64_t qNeed =
                static_cast<uint64_t>(nTok) * nHeads * headDim * sizeof(float);
        const uint64_t qgNeed = static_cast<uint64_t>(nTok) * nHeads * 2u *
                                headDim * sizeof(float);
        const uint64_t kvProjNeed =
                static_cast<uint64_t>(nTok) * nKVHeads * headDim *
                sizeof(float);
        const uint64_t rowFloats =
                static_cast<uint64_t>(nKVHeads) * headDim;
        const uint64_t kvNeed = static_cast<uint64_t>(nSlots) * maxSeq *
                                rowFloats * sizeof(float);
        Q4AttnState &st = q4AttnState();
        if (st.nSlots != nSlots || st.maxSeq != maxSeq ||
            st.nKV != nKVHeads || st.hd != headDim) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (st.k != nullptr) cudaFree(st.k);
            if (st.v != nullptr) cudaFree(st.v);
            st.k = nullptr;
            st.v = nullptr;
            st.kvBytes = 0;
            st.nSlots = nSlots;
            st.maxSeq = maxSeq;
            st.nKV = nKVHeads;
            st.hd = headDim;
            st.kvValidRows.assign(nSlots, 0u);
        }
        if (st.k == nullptr || st.v == nullptr || st.kvBytes < kvNeed) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (st.k != nullptr) cudaFree(st.k);
            if (st.v != nullptr) cudaFree(st.v);
            st.k = nullptr;
            st.v = nullptr;
            st.kvBytes = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&st.k), kvNeed) !=
                cudaSuccess) {
                errMsg = "qwen4AttnFull: K cache allocation failed";
                return false;
            }
            if (cudaMalloc(reinterpret_cast<void **>(&st.v), kvNeed) !=
                cudaSuccess) {
                cudaFree(st.k);
                st.k = nullptr;
                errMsg = "qwen4AttnFull: V cache allocation failed";
                return false;
            }
            st.kvBytes = kvNeed;
            st.kvValidRows.assign(nSlots, 0u);
        }
        if (!ensureBuffer(st.q, st.qBytes, qNeed) ||
            !ensureBuffer(st.out, st.outBytes, qNeed) ||
            !ensureBuffer(st.qg, st.qgBytes, qgNeed) ||
            !ensureBuffer(st.kProj, st.kProjBytes, kvProjNeed) ||
            !ensureBuffer(st.vProj, st.vProjBytes, kvProjNeed) ||
            !ensureBuffer(st.qNormDev, st.qNormBytes,
                          static_cast<uint64_t>(headDim) * sizeof(float)) ||
            !ensureBuffer(st.kNormDev, st.kNormBytes,
                          static_cast<uint64_t>(headDim) * sizeof(float))) {
            errMsg = "qwen4AttnFull: scratch allocation failed";
            return false;
        }
        const uint64_t tableBytes =
                static_cast<uint64_t>(maxSeq) * (nDims / 2u) * sizeof(float);
        if (st.mropeNdim != nDims || st.mropeMaxSeq != maxSeq ||
            st.mropeTheta != theta) {
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (!ensureBuffer(st.cosDev, st.cosBytes, tableBytes) ||
                !ensureBuffer(st.sinDev, st.sinBytes, tableBytes)) {
                errMsg = "qwen4AttnFull: MRoPE table allocation failed";
                return false;
            }
            const uint32_t half = nDims / 2u;
            const size_t nEl = static_cast<size_t>(maxSeq) * half;
            std::vector<float> cosHost(nEl);
            std::vector<float> sinHost(nEl);
            const float thetaScale =
                    std::pow(theta, -2.0f / static_cast<float>(nDims));
            for (uint32_t p = 0; p < maxSeq; ++p) {
                float thetaCur = 1.0f;
                for (uint32_t d2 = 0; d2 < half; ++d2) {
                    const float ang = static_cast<float>(p) * thetaCur;
                    cosHost[static_cast<size_t>(p) * half + d2] = std::cos(ang);
                    sinHost[static_cast<size_t>(p) * half + d2] = std::sin(ang);
                    thetaCur *= thetaScale;
                }
            }
            cudaError_t ce = cudaMemcpy(st.cosDev, cosHost.data(), tableBytes,
                                        cudaMemcpyHostToDevice);
            if (ce == cudaSuccess) {
                ce = cudaMemcpy(st.sinDev, sinHost.data(), tableBytes,
                                cudaMemcpyHostToDevice);
            }
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4AttnFull: MRoPE table upload: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            st.mropeNdim = nDims;
            st.mropeMaxSeq = maxSeq;
            st.mropeTheta = theta;
        }
        cudaError_t ce = cudaMemcpyAsync(
                st.qNormDev, qNorm,
                static_cast<size_t>(headDim) * sizeof(float),
                cudaMemcpyHostToDevice, g_stream);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(
                    st.kNormDev, kNorm,
                    static_cast<size_t>(headDim) * sizeof(float),
                    cudaMemcpyHostToDevice, g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnFull: norm upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        if (!gpu->gemmGrouped(qW->type, qW->data.data(),
                              static_cast<uint32_t>(qRowBytes), 0u, qW->rows,
                              qW->cols, nTok, nullptr, nullptr, errMsg, mixDev,
                              st.qg)) {
            return false;
        }
        if (!gpu->gemmGrouped(kW->type, kW->data.data(),
                              static_cast<uint32_t>(kRowBytes), 0u, kW->rows,
                              kW->cols, nTok, nullptr, nullptr, errMsg, mixDev,
                              st.kProj)) {
            return false;
        }
        if (!gpu->gemmGrouped(vW->type, vW->data.data(),
                              static_cast<uint32_t>(vRowBytes), 0u, vW->rows,
                              vW->cols, nTok, nullptr, nullptr, errMsg, mixDev,
                              st.vProj)) {
            return false;
        }
        const uint64_t slotOff =
                static_cast<uint64_t>(slot) * maxSeq * rowFloats;
        uint32_t have = slot < st.kvValidRows.size() ? st.kvValidRows[slot] : 0u;
        if (graphMode) {
            // A replay's device mirror must already contain every prior row;
            // the captured kernels have no host-upload node.  Rows beyond pos0
            // (a rejected speculative draft) are simply ignored.
            if (pos0 > have) {
                errMsg = "qwen4AttnFull: graph replay needs current device KV";
                return false;
            }
        } else {
            if (pos0 < have) have = 0u;
            if (pos0 > have) {
                const uint64_t off = static_cast<uint64_t>(have) * rowFloats;
                const uint64_t bytes =
                        static_cast<uint64_t>(pos0 - have) * rowFloats *
                        sizeof(float);
                ce = cudaMemcpyAsync(st.k + slotOff + off, hostKCache + off,
                                     bytes, cudaMemcpyHostToDevice, g_stream);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(st.v + slotOff + off, hostVCache + off,
                                         bytes, cudaMemcpyHostToDevice,
                                         g_stream);
                }
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4AttnFull: prior KV upload: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        kQ35QNormRoPE<<<dim3(nTok, nHeads), 128, 128 * sizeof(float),
                        g_stream>>>(
                st.qg, st.q, st.qNormDev, headDim, nDims, nHeads, nTok, pos0,
                posDev, st.cosDev, st.sinDev);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnFull: Q norm/RoPE launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQ35KNormRoPECache<<<dim3(nTok, nKVHeads), 128, 128 * sizeof(float),
                             g_stream>>>(
                st.kProj, st.vProj, st.kNormDev, st.k + slotOff, st.v + slotOff,
                headDim, nDims, nKVHeads, nTok, pos0, posDev, st.cosDev,
                st.sinDev);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnFull: KV norm/cache launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        if (!graphMode) {
            const uint64_t newOff = static_cast<uint64_t>(pos0) * rowFloats;
            const uint64_t newBytes =
                    static_cast<uint64_t>(nTok) * rowFloats * sizeof(float);
            ce = cudaMemcpyAsync(hostKCache + newOff, st.k + slotOff + newOff,
                                 newBytes, cudaMemcpyDeviceToHost, g_stream);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(hostVCache + newOff,
                                     st.v + slotOff + newOff, newBytes,
                                     cudaMemcpyDeviceToHost, g_stream);
            }
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4AttnFull: host KV download: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        uint32_t tq = 2u;
        if (const char *e = std::getenv("TINYCODER_QWEN4_ATTN_TQ")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 4) tq = static_cast<uint32_t>(v);
        }
        if (group * tq > 32u) tq = 32u / group;
        if (tq == 0u) tq = 1u;
        const uint32_t gridX = (nTok + tq - 1u) / tq;
        kQ35PrefillAttnSharedKVGroupMQ<kQ4AttnHd>
                <<<dim3(gridX, nKVHeads), dim3(32u, group * tq), 0, g_stream>>>(
                        st.q, st.k + slotOff, st.v + slotOff, st.qg, st.out,
                        nTok, nHeads, nKVHeads, pos0, posDev,
                        1.0f / std::sqrt(static_cast<float>(headDim)), tq);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnFull: attention launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        if (!graphMode) st.kvValidRows[slot] = pos0 + nTok;
        return true;
    }

    bool qwen4AttnSyncHostKv(uint32_t slot, uint32_t pos0, uint32_t nTok,
                             float *hostKCache, float *hostVCache,
                             std::string &errMsg) {
        Q4AttnState &st = q4AttnState();
        if (st.k == nullptr || st.v == nullptr || st.maxSeq == 0u ||
            st.nKV == 0u || st.hd == 0u || slot >= st.nSlots ||
            hostKCache == nullptr || hostVCache == nullptr ||
            pos0 > st.maxSeq || nTok > st.maxSeq - pos0) {
            errMsg = "qwen4AttnSyncHostKv: device cache not ready";
            return false;
        }
        const uint32_t rowFloats = st.nKV * st.hd;
        const uint64_t slotOff =
                static_cast<uint64_t>(slot) * st.maxSeq * rowFloats;
        const uint64_t newOff = static_cast<uint64_t>(pos0) * rowFloats;
        const uint64_t newBytes =
                static_cast<uint64_t>(nTok) * rowFloats * sizeof(float);
        cudaError_t ce = cudaMemcpyAsync(hostKCache + newOff,
                                         st.k + slotOff + newOff, newBytes,
                                         cudaMemcpyDeviceToHost, g_stream);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(hostVCache + newOff,
                                 st.v + slotOff + newOff, newBytes,
                                 cudaMemcpyDeviceToHost, g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4AttnSyncHostKv: download: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        if (slot < st.kvValidRows.size()) st.kvValidRows[slot] = pos0 + nTok;
        return true;
    }

    const float *qwen4AttnOutDev() {
        return q4AttnState().out;
    }

    void qwen4AttnInvalidateKv(uint32_t slot) {
        Q4AttnState &st = q4AttnState();
        if (slot < st.kvValidRows.size()) st.kvValidRows[slot] = 0u;
    }

    void qwen4AttnRelease() {
        Q4AttnState &st = q4AttnState();
        if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
        if (st.k != nullptr) cudaFree(st.k);
        if (st.v != nullptr) cudaFree(st.v);
        if (st.q != nullptr) cudaFree(st.q);
        if (st.out != nullptr) cudaFree(st.out);
        if (st.qg != nullptr) cudaFree(st.qg);
        if (st.kProj != nullptr) cudaFree(st.kProj);
        if (st.vProj != nullptr) cudaFree(st.vProj);
        if (st.qNormDev != nullptr) cudaFree(st.qNormDev);
        if (st.kNormDev != nullptr) cudaFree(st.kNormDev);
        if (st.cosDev != nullptr) cudaFree(st.cosDev);
        if (st.sinDev != nullptr) cudaFree(st.sinDev);
        st = Q4AttnState{};
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
