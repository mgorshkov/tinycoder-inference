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


#pragma once

// Muse-Glimmer host-side launcher wrappers for the device kernels defined in
// MuseKernels.hpp.  Split out of MuseGpu.cu when that file crossed the
// 2,000-line limit.  Included once by MuseGpu.cu (single translation unit), so
// the kernel definitions in MuseKernels.hpp are not duplicated.

#include "gpu/MuseKernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tinycoder::musegpu {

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

}// namespace tinycoder::musegpu
