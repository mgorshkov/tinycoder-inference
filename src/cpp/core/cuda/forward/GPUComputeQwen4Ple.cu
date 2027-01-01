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

// GPUComputeQwen4Ple.cu -- Qwen4 PLE tail on the device.
//
// The batch PLE tail (key/query norms, gate, gated value, conv-norm, dilated
// conv over the history, residual and history update) used the host thread
// pool.  These kernels run the same math per token/head on the GPU; the caller
// keeps the n-gram embedding and the key/value projections.

#include "gpu/Qwen4Ple.hpp"

#ifdef USE_CUDA

#include "GPUComputeInternal.hpp"
#include "GGMLDequantize.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace tinycoder::gpu {
    namespace {
        struct Q4PleState {
            float *key = nullptr;
            float *value = nullptr;
            float *res = nullptr;
            float *norm = nullptr;
            float *gate = nullptr;
            float *histIn = nullptr;
            float *histOut = nullptr;
            float *nk = nullptr;
            float *nq = nullptr;
            float *nc = nullptr;
            float *conv = nullptr;
            float *emb = nullptr;
            uint64_t keyBytes = 0, valueBytes = 0, resBytes = 0, normBytes = 0;
            uint64_t embBytes = 0;
            uint64_t gateBytes = 0, histBytes = 0, wBytes = 0, convBytes = 0;
        };

        Q4PleState &q4PleState() {
            thread_local Q4PleState s;
            return s;
        }

        bool ensurePle(void *&p, uint64_t &cap, uint64_t need) {
            if (p != nullptr && cap >= need) return true;
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (p != nullptr) cudaFree(p);
            p = nullptr;
            cap = 0;
            if (cudaMalloc(&p, need) != cudaSuccess) return false;
            cap = need;
            return true;
        }

        __device__ float blockSum(float v, float *red) {
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) red[warp] = v;
            __syncthreads();
            if (threadIdx.x < 32u) {
                float total = threadIdx.x < 8u ? red[threadIdx.x] : 0.0f;
                for (int off = 16; off > 0; off >>= 1) {
                    total += __shfl_down_sync(0xffffffffu, total, off);
                }
                if (threadIdx.x == 0) red[0] = total;
            }
            __syncthreads();
            return red[0];
        }

        __device__ double blockSumD(double v, double *red) {
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) red[warp] = v;
            __syncthreads();
            if (threadIdx.x < 32u) {
                double total = threadIdx.x < 8u ? red[threadIdx.x] : 0.0;
                for (int off = 16; off > 0; off >>= 1) {
                    total += __shfl_down_sync(0xffffffffu, total, off);
                }
                if (threadIdx.x == 0) red[0] = total;
            }
            __syncthreads();
            return red[0];
        }

        __global__ void kQwen4PleHeads(
                const float *key, const float *value, const float *res,
                const float *nk, const float *nq, const float *nc, uint32_t H,
                uint32_t hc, uint32_t keyRows, uint32_t valueRows, float *norm,
                float *gate) {
            const uint32_t s = blockIdx.x % hc;
            const uint32_t t = blockIdx.x / hc;
            extern __shared__ float smem[];
            float *sk = smem;
            float *sq = smem + H;
            float *sg = smem + 2u * H;
            __shared__ float redF[32];
            __shared__ double redD[32];
            const float *krow = key + static_cast<size_t>(t) * keyRows +
                                static_cast<size_t>(s) * H;
            const float *qrow = res + static_cast<size_t>(t) * hc * H +
                                static_cast<size_t>(s) * H;
            const float *vrow = value + static_cast<size_t>(t) * valueRows;
            const float *nkr = nk + static_cast<size_t>(s) * H;
            const float *nqr = nq + static_cast<size_t>(s) * H;
            const float *ncr = nc + static_cast<size_t>(s) * H;
            float sumK = 0.0f, sumQ = 0.0f;
            for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                sumK += krow[i] * krow[i];
                sumQ += qrow[i] * qrow[i];
            }
            sumK = blockSum(sumK, redF);
            __syncthreads();
            sumQ = blockSum(sumQ, redF);
            const float invK = rsqrtf(sumK / static_cast<float>(H) + 1e-6f);
            const float invQ = rsqrtf(sumQ / static_cast<float>(H) + 1e-6f);
            for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                sk[i] = krow[i] * invK * nkr[i];
                sq[i] = qrow[i] * invQ * nqr[i];
            }
            __syncthreads();
            double dot = 0.0;
            for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                dot += static_cast<double>(sk[i]) * static_cast<double>(sq[i]);
            }
            dot = blockSumD(dot, redD);
            const float sv = static_cast<float>(dot) /
                             sqrtf(static_cast<float>(H));
            const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            const float g = 1.0f / (1.0f + expf(-(sv < 0.0f ? -mag : mag)));
            if (threadIdx.x == 0) gate[static_cast<size_t>(t) * hc + s] = g;
            float sumG = 0.0f;
            for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                sg[i] = vrow[i] * g;
                sumG += sg[i] * sg[i];
            }
            sumG = blockSum(sumG, redF);
            const float invC = rsqrtf(sumG / static_cast<float>(H) + 1e-6f);
            float *nout = norm + static_cast<size_t>(t) * hc * H +
                          static_cast<size_t>(s) * H;
            for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                nout[i] = sg[i] * invC * ncr[i];
            }
        }

        __global__ void kQwen4PleConv(
                const float *norm, const float *value, const float *gate,
                const float *histIn, const float *convW, uint32_t H,
                uint32_t hc, uint32_t valueRows, uint32_t convKernel,
                uint32_t convDil, uint32_t hist, float *res) {
            const uint32_t t = blockIdx.x;
            const uint32_t hcDim = H * hc;
            const uint32_t win = hist + 1u;
            for (uint32_t ch = threadIdx.x; ch < hcDim; ch += blockDim.x) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < convKernel; ++k) {
                    const uint32_t back = (convKernel - 1u - k) * convDil;
                    const int64_t srcT = static_cast<int64_t>(t) -
                                         static_cast<int64_t>(back);
                    const float *src = srcT >= 0
                                               ? norm + static_cast<size_t>(srcT) * hcDim
                                               : histIn +
                                                         static_cast<size_t>(srcT + win) *
                                                                 hcDim;
                    acc += convW[static_cast<size_t>(ch) * convKernel + k] *
                           src[ch];
                }
                const float silu = acc / (1.0f + expf(-acc));
                const uint32_t s = ch / H;
                const uint32_t i = ch % H;
                res[static_cast<size_t>(t) * hcDim + ch] +=
                        value[static_cast<size_t>(t) * valueRows + i] *
                                gate[static_cast<size_t>(t) * hc + s] +
                        silu;
            }
        }

        __global__ void kQwen4PleHist(const float *norm, const float *histIn,
                                      uint32_t nTok, uint32_t hcDim,
                                      uint32_t win, float *histOut) {
            for (uint32_t r = blockIdx.x; r < win; r += gridDim.x) {
                const int64_t t = static_cast<int64_t>(nTok) -
                                  static_cast<int64_t>(win) +
                                  static_cast<int64_t>(r);
                const float *src = t >= 0
                                           ? norm + static_cast<size_t>(t) * hcDim
                                           : histIn +
                                                     static_cast<size_t>(t + win) *
                                                             hcDim;
                for (uint32_t ch = threadIdx.x; ch < hcDim; ch += blockDim.x) {
                    histOut[static_cast<size_t>(r) * hcDim + ch] = src[ch];
                }
            }
        }
    }// namespace

    bool qwen4PleEmbDev(uint32_t width, float **embDev, std::string &errMsg) {
        if (width == 0u || embDev == nullptr) {
            errMsg = "qwen4PleEmbDev: empty width";
            return false;
        }
        if (g_stream == nullptr && cudaStreamCreate(&g_stream) != cudaSuccess) {
            errMsg = "qwen4PleEmbDev: stream create failed";
            return false;
        }
        Q4PleState &st = q4PleState();
        if (!ensurePle(reinterpret_cast<void *&>(st.emb), st.embBytes,
                       static_cast<uint64_t>(width) * sizeof(float))) {
            errMsg = "qwen4PleEmbDev: scratch allocation failed";
            return false;
        }
        *embDev = st.emb;
        return true;
    }

    bool qwen4PleKeyValueDev(uint32_t nTok, uint32_t keyRows,
                             uint32_t valueRows, float **keyDev,
                             float **valueDev, std::string &errMsg) {
        if (nTok == 0u || keyRows == 0u || valueRows == 0u ||
            keyDev == nullptr || valueDev == nullptr) {
            errMsg = "qwen4PleKeyValueDev: unsupported geometry";
            return false;
        }
        if (g_stream == nullptr && cudaStreamCreate(&g_stream) != cudaSuccess) {
            errMsg = "qwen4PleKeyValueDev: stream create failed";
            return false;
        }
        Q4PleState &st = q4PleState();
        const uint64_t keyBytes = static_cast<uint64_t>(nTok) * keyRows * sizeof(float);
        const uint64_t valueBytes = static_cast<uint64_t>(nTok) * valueRows * sizeof(float);
        if (!ensurePle(reinterpret_cast<void *&>(st.key), st.keyBytes, keyBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.value), st.valueBytes, valueBytes)) {
            errMsg = "qwen4PleKeyValueDev: scratch allocation failed";
            return false;
        }
        *keyDev = st.key;
        *valueDev = st.value;
        return true;
    }

    namespace {
        thread_local double gQwen4PleGpuMs = 0.0;
        struct Q4PleGpuScope {
            bool on = false;
            cudaStream_t s = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            explicit Q4PleGpuScope(bool enable, cudaStream_t stream)
                : on(enable), s(stream) {
                if (on) {
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, s);
                }
            }
            ~Q4PleGpuScope() {
                if (!on) return;
                if (cudaEventRecord(e1, s) == cudaSuccess &&
                    cudaEventSynchronize(e1) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess)
                        gQwen4PleGpuMs += static_cast<double>(ms);
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
        };
    }// namespace

    double qwen4PleGpuMsTake() {
        const double v = gQwen4PleGpuMs;
        gQwen4PleGpuMs = 0.0;
        return v;
    }

    bool qwen4PleBatchDev(uint32_t nTok, uint32_t hidden, uint32_t heads,
                          uint32_t keyRows, uint32_t valueRows,
                          const float *keyDev, const float *valueDev,
                          float *resDev, const float *normKey,
                          const float *normQuery, const float *normConv,
                          const void *convW, uint32_t convType,
                          uint32_t convKernel, uint32_t convDil, uint32_t hist,
                          const float *histIn, float *histOut,
                          std::string &errMsg) {
        if (nTok == 0u || hidden == 0u || heads == 0u || keyRows == 0u ||
            valueRows == 0u || convKernel == 0u || convDil == 0u ||
            keyDev == nullptr || valueDev == nullptr || resDev == nullptr ||
            normKey == nullptr || normQuery == nullptr || normConv == nullptr ||
            convW == nullptr || histIn == nullptr || histOut == nullptr ||
            keyRows < heads * hidden || valueRows < hidden) {
            errMsg = "qwen4PleBatchDev: unsupported geometry or null buffer";
            return false;
        }
        if (g_stream == nullptr && cudaStreamCreate(&g_stream) != cudaSuccess) {
            errMsg = "qwen4PleBatchDev: stream create failed";
            return false;
        }
        Q4PleGpuScope pleProf(
                std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr, g_stream);
        const uint32_t hcDim = heads * hidden;
        const uint32_t win = hist + 1u;
        const uint64_t histBytes = static_cast<uint64_t>(win) * hcDim * sizeof(float);
        const uint64_t wBytes = static_cast<uint64_t>(hcDim) * sizeof(float);
        const uint64_t convBytes =
                static_cast<uint64_t>(hcDim) * convKernel * sizeof(float);
        Q4PleState &st = q4PleState();
        if (!ensurePle(reinterpret_cast<void *&>(st.norm), st.normBytes,
                       static_cast<uint64_t>(nTok) * hcDim * sizeof(float)) ||
            !ensurePle(reinterpret_cast<void *&>(st.gate), st.gateBytes,
                       static_cast<uint64_t>(nTok) * heads * sizeof(float)) ||
            !ensurePle(reinterpret_cast<void *&>(st.histIn), st.histBytes, histBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.histOut), st.histBytes, histBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.nk), st.wBytes, wBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.nq), st.wBytes, wBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.nc), st.wBytes, wBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.conv), st.convBytes, convBytes)) {
            errMsg = "qwen4PleBatchDev: scratch allocation failed";
            return false;
        }
        std::vector<float> convFloat;
        const float *convSrc = nullptr;
        if (convType == GGML_TYPE_F16) {
            convFloat.resize(static_cast<size_t>(hcDim) * convKernel);
            const uint16_t *w16 = static_cast<const uint16_t *>(convW);
            for (size_t i = 0; i < convFloat.size(); ++i) {
                convFloat[i] = GGMLDequantize::halfToFloat(w16[i]);
            }
            convSrc = convFloat.data();
        } else {
            convSrc = static_cast<const float *>(convW);
        }
        cudaError_t ce = cudaMemcpyAsync(st.histIn, histIn, histBytes,
                                         cudaMemcpyHostToDevice, g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.nk, normKey, wBytes, cudaMemcpyHostToDevice,
                                 g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.nq, normQuery, wBytes, cudaMemcpyHostToDevice,
                                 g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.nc, normConv, wBytes, cudaMemcpyHostToDevice,
                                 g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.conv, convSrc, convBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatchDev: upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQwen4PleHeads<<<nTok * heads, 256, 3u * hidden * sizeof(float), g_stream>>>(
                keyDev, valueDev, resDev, st.nk, st.nq, st.nc, hidden, heads,
                keyRows, valueRows, st.norm, st.gate);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatchDev: heads launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQwen4PleConv<<<nTok, 256, 0, g_stream>>>(
                st.norm, valueDev, st.gate, st.histIn, st.conv, hidden, heads,
                valueRows, convKernel, convDil, hist, resDev);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatchDev: conv launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQwen4PleHist<<<win, 256, 0, g_stream>>>(
                st.norm, st.histIn, nTok, hcDim, win, st.histOut);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatchDev: history launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpyAsync(histOut, st.histOut, histBytes,
                             cudaMemcpyDeviceToHost, g_stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatchDev: history download: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    bool qwen4PleBatch(uint32_t nTok, uint32_t hidden, uint32_t heads,
                       uint32_t keyRows, uint32_t valueRows, const float *key,
                       const float *value, const float *res,
                       const float *normKey, const float *normQuery,
                       const float *normConv, const void *convW,
                       uint32_t convType, uint32_t convKernel, uint32_t convDil,
                       uint32_t hist, const float *histIn, float *resOut,
                       float *histOut, std::string &errMsg) {
        if (nTok == 0u || hidden == 0u || heads == 0u || keyRows == 0u ||
            valueRows == 0u || convKernel == 0u || convDil == 0u ||
            key == nullptr || value == nullptr || res == nullptr ||
            normKey == nullptr || normQuery == nullptr || normConv == nullptr ||
            convW == nullptr || histIn == nullptr || resOut == nullptr ||
            histOut == nullptr || keyRows < heads * hidden ||
            valueRows < hidden) {
            errMsg = "qwen4PleBatch: unsupported geometry or null buffer";
            return false;
        }
        if (g_stream == nullptr && cudaStreamCreate(&g_stream) != cudaSuccess) {
            errMsg = "qwen4PleBatch: stream create failed";
            return false;
        }
        const uint32_t hcDim = heads * hidden;
        const uint32_t win = hist + 1u;
        const uint64_t keyBytes = static_cast<uint64_t>(nTok) * keyRows * sizeof(float);
        const uint64_t valueBytes = static_cast<uint64_t>(nTok) * valueRows * sizeof(float);
        const uint64_t resBytes = static_cast<uint64_t>(nTok) * hcDim * sizeof(float);
        const uint64_t normBytes = resBytes;
        const uint64_t gateBytes = static_cast<uint64_t>(nTok) * heads * sizeof(float);
        const uint64_t histBytes = static_cast<uint64_t>(win) * hcDim * sizeof(float);
        const uint64_t wBytes = static_cast<uint64_t>(hcDim) * sizeof(float);
        const uint64_t convBytes =
                static_cast<uint64_t>(hcDim) * convKernel * sizeof(float);
        Q4PleState &st = q4PleState();
        if (!ensurePle(reinterpret_cast<void *&>(st.key), st.keyBytes, keyBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.value), st.valueBytes, valueBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.res), st.resBytes, resBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.norm), st.normBytes, normBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.gate), st.gateBytes, gateBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.histIn), st.histBytes, histBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.histOut), st.histBytes, histBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.nk), st.wBytes, wBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.nq), st.wBytes, wBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.nc), st.wBytes, wBytes) ||
            !ensurePle(reinterpret_cast<void *&>(st.conv), st.convBytes, convBytes)) {
            errMsg = "qwen4PleBatch: scratch allocation failed";
            return false;
        }
        std::vector<float> convFloat;
        const float *convSrc = nullptr;
        if (convType == GGML_TYPE_F16) {
            convFloat.resize(static_cast<size_t>(hcDim) * convKernel);
            const uint16_t *w16 = static_cast<const uint16_t *>(convW);
            for (size_t i = 0; i < convFloat.size(); ++i) {
                convFloat[i] = GGMLDequantize::halfToFloat(w16[i]);
            }
            convSrc = convFloat.data();
        } else {
            convSrc = static_cast<const float *>(convW);
        }
        cudaError_t ce = cudaMemcpyAsync(st.key, key, keyBytes,
                                         cudaMemcpyHostToDevice, g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.value, value, valueBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.res, res, resBytes, cudaMemcpyHostToDevice,
                                 g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.histIn, histIn, histBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.nk, normKey, wBytes, cudaMemcpyHostToDevice,
                                 g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.nq, normQuery, wBytes, cudaMemcpyHostToDevice,
                                 g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.nc, normConv, wBytes, cudaMemcpyHostToDevice,
                                 g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(st.conv, convSrc, convBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatch: upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQwen4PleHeads<<<nTok * heads, 256, 3u * hidden * sizeof(float), g_stream>>>(
                st.key, st.value, st.res, st.nk, st.nq, st.nc, hidden, heads,
                keyRows, valueRows, st.norm, st.gate);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatch: heads launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQwen4PleConv<<<nTok, 256, 0, g_stream>>>(
                st.norm, st.value, st.gate, st.histIn, st.conv, hidden, heads,
                valueRows, convKernel, convDil, hist, st.res);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatch: conv launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQwen4PleHist<<<win, 256, 0, g_stream>>>(
                st.norm, st.histIn, nTok, hcDim, win, st.histOut);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatch: history launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpyAsync(resOut, st.res, resBytes, cudaMemcpyDeviceToHost,
                             g_stream);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(histOut, st.histOut, histBytes,
                                 cudaMemcpyDeviceToHost, g_stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4PleBatch: download: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

}// namespace tinycoder::gpu

#endif//USE_CUDA
