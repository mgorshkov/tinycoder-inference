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

/*

 * TinyCoder CUDA GPU offload engine -- qwen4exp decode path
 *
 * gemvGathered / gemvMulti / qwen4MoeDecode: the single-token projections of
 * the qwen4exp CPU-orchestrated GPU path -- dense matrix groups sharing one
 * activation, the gathered expert GEMV and the fused decode MoE pass -- on
 * resident whole matrices; an expert buffer is filled slice by slice on
 * first use.
 *
 * Split out of GPUComputeStream.cu at the 2000-line rule, a pure movement.
 * The shared kernels/device helpers live in GPUComputeInternal.hpp (anonymous
 * namespace, so each translation unit gets its own internal-linkage copy).
 * The resident-cache helpers (streamCacheKey, ensureStreamCacheBudget), the
 * streamed GEMV (gemvStream, gemvHostParity), clearGpuStreamCache and the
 * layer-major batched grouped GEMM (gemmGrouped, qwen4Moe*) stay in
 * GPUComputeStream.cu.
 */

#ifdef USE_CUDA

#include "EXL3Kernels.hpp"
#include "GPUComputeInternal.hpp"
#include "gpu/Qwen4MoeShape.hpp"
#include "gpu/Qwen4Budget.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tinycoder::gpu {
    // Expert-indexed Q8_1 GEMV helpers from gemv/Gemv.cu (extern "C"), used by
    // the whole-matrix resident expert fast path of gemvGathered.
    extern "C" void gemvLaunchQuantizeQ8F32(const void *x, void *vy, int kx,
                                            int kx_padded, int num_rows,
                                            void *stream);
    extern "C" void gemvLaunchQ80F32Plain(const void *vx, const void *vy,
                                          void *dst, int ncols_x, int nrows_x,
                                          int stride_col_y, int stride_col_dst,
                                          int b_size, void *stream);
    extern "C" void gemvLaunchQ4KF32Plain(const void *vx, const void *vy,
                                          void *dst, int ncols_x, int nrows_x,
                                          int stride_col_y, int stride_col_dst,
                                          int b_size, void *stream);
    extern "C" void gemvLaunchQ5KF32Plain(const void *vx, const void *vy,
                                          void *dst, int ncols_x, int nrows_x,
                                          int stride_col_y, int stride_col_dst,
                                          int b_size, void *stream);
    extern "C" void gemvLaunchExpertQ4K(const void *vx, const void *vy,
                                        void *dst, int ncols_x, int nrows_x,
                                        int stride_col_y, const int *rowIdx,
                                        int rowsPer, void *stream);
    extern "C" void gemvLaunchExpertQ5K(const void *vx, const void *vy,
                                        void *dst, int ncols_x, int nrows_x,
                                        int stride_col_y, const int *rowIdx,
                                        int rowsPer, void *stream);

    namespace {
        // Expert-indexed Q8_K row GEMV for the gathered decode path, bit-exact
        // with kQGemvKxQ8K: same block-batched independent accumulators, same
        // in-block kxQ8KBlockDot, same store.  The weight row of expert u
        // (rowIdx[u]) is rowIdx[u]*rowsPer + local row; the activation is
        // shared (xStrideBytes == 0) or one Q8_K row per expert.
        template<int TYPE>
        __global__ void kQwen4ExpertRowsQ8K(const uint8_t *__restrict__ w,
                                            const uint8_t *__restrict__ xq,
                                            const int *__restrict__ rowIdx,
                                            float *__restrict__ out,
                                            uint32_t totalRows,
                                            uint32_t rowsPer,
                                            uint32_t blocksPerRow,
                                            uint32_t rowBytes,
                                            uint32_t xStrideBytes) {
            const uint32_t outRow = blockIdx.x * blockDim.y + threadIdx.y;
            if (outRow >= totalRows) return;
            const uint32_t u = outRow / rowsPer;
            const uint32_t rr = outRow - u * rowsPer;
            const uint32_t row =
                    static_cast<uint32_t>(rowIdx[u]) * rowsPer + rr;
            const uint8_t *rp =
                    w + static_cast<uint64_t>(row) * rowBytes;
            const uint8_t *xp =
                    xq + static_cast<uint64_t>(u) * xStrideBytes;
            const uint32_t lane = threadIdx.x;
            float sumf = 0.0f;
            constexpr uint32_t kBlkBytes =
                    (TYPE == kTypeQ4K)     ? kQ4K_BYTES
                    : (TYPE == kTypeQ5K)   ? kQ5K_BYTES
                    : (TYPE == kTypeIQ4XS) ? kIQ4XS_BYTES
                                           : kQ6K_BYTES;
            uint32_t b = 0;
            for (; b + 4u <= blocksPerRow; b += 4u) {
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                kxQ8KBlockDot<TYPE>(
                        r0, rp + static_cast<uint64_t>(b + 0u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 0u) * kQ8K_STRIDE, lane);
                kxQ8KBlockDot<TYPE>(
                        r1, rp + static_cast<uint64_t>(b + 1u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 1u) * kQ8K_STRIDE, lane);
                kxQ8KBlockDot<TYPE>(
                        r2, rp + static_cast<uint64_t>(b + 2u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 2u) * kQ8K_STRIDE, lane);
                kxQ8KBlockDot<TYPE>(
                        r3, rp + static_cast<uint64_t>(b + 3u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 3u) * kQ8K_STRIDE, lane);
                if (TYPE == kTypeQ6K) {
                    sumf = r0 + sumf;
                    sumf = r1 + sumf;
                    sumf = r2 + sumf;
                    sumf = r3 + sumf;
                } else if (lane == 0) {
                    sumf = r0 + sumf;
                    sumf = r1 + sumf;
                    sumf = r2 + sumf;
                    sumf = r3 + sumf;
                }
            }
            for (; b < blocksPerRow; ++b) {
                kxQ8KBlockDot<TYPE>(
                        sumf, rp + static_cast<uint64_t>(b) * kBlkBytes,
                        xp + static_cast<uint64_t>(b) * kQ8K_STRIDE, lane);
            }
            if (TYPE == kTypeQ4K || TYPE == kTypeQ5K ||
                TYPE == kTypeIQ4XS) {
                if (lane == 0) out[outRow] = sumf;
            } else {
                const float p = sumf + __shfl_xor_sync(0xffffffffu, sumf, 4);
                const float q = p + __shfl_xor_sync(0xffffffffu, p, 1);
                const float r = q + __shfl_xor_sync(0xffffffffu, q, 2);
                if (lane == 0) out[outRow] = r;
            }
        }

        // Four-rows-per-warp variant of kQwen4ExpertRowsQ8K: lanes 0-7,
        // 8-15, 16-23 and 24-31 each own one row (GROUPED kxQ8KBlockDot), so
        // all 32 lanes work instead of the 8 active lanes of the 1-row kernel.
        // Per-row integer/float arithmetic and reduction order are identical.
        // IDENTITY=true reads rows sequentially from `w` (a staged compact
        // slice buffer, no rowIdx indirection).
        template<int TYPE, bool IDENTITY = false>
        __global__ void kQwen4ExpertRowsQ8K4W(const uint8_t *__restrict__ w,
                                              const uint8_t *__restrict__ xq,
                                              const int *__restrict__ rowIdx,
                                              float *__restrict__ out,
                                              uint32_t totalRows,
                                              uint32_t rowsPer,
                                              uint32_t blocksPerRow,
                                              uint32_t rowBytes,
                                              uint32_t xStrideBytes) {
            const uint32_t warpId = blockIdx.x * blockDim.y + threadIdx.y;
            const uint32_t lane = threadIdx.x;
            const uint32_t group = lane >> 3u;
            const uint32_t Iid = lane & 7u;
            const uint32_t baseRow = warpId * 4u;
            if (baseRow >= totalRows) return;
            const uint32_t row = baseRow + group;
            const bool valid = row < totalRows;
            const uint32_t rowSafe = valid ? row : totalRows - 1u;
            const uint32_t u = rowSafe / rowsPer;
            const uint32_t rr = rowSafe - u * rowsPer;
            const uint32_t wrow =
                    IDENTITY ? rowSafe
                             : static_cast<uint32_t>(rowIdx[u]) * rowsPer + rr;
            const uint8_t *rp =
                    w + static_cast<uint64_t>(wrow) * rowBytes;
            const uint8_t *xp =
                    xq + static_cast<uint64_t>(u) * xStrideBytes;
            constexpr uint32_t kBlkBytes =
                    (TYPE == kTypeQ4K)     ? kQ4K_BYTES
                    : (TYPE == kTypeQ5K)   ? kQ5K_BYTES
                    : (TYPE == kTypeIQ4XS) ? kIQ4XS_BYTES
                                           : kQ6K_BYTES;
            float sumf = 0.0f;
            uint32_t b = 0;
            for (; b + 4u <= blocksPerRow; b += 4u) {
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                kxQ8KBlockDot<TYPE, false, true>(
                        r0, rp + static_cast<uint64_t>(b + 0u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 0u) * kQ8K_STRIDE, lane);
                kxQ8KBlockDot<TYPE, false, true>(
                        r1, rp + static_cast<uint64_t>(b + 1u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 1u) * kQ8K_STRIDE, lane);
                kxQ8KBlockDot<TYPE, false, true>(
                        r2, rp + static_cast<uint64_t>(b + 2u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 2u) * kQ8K_STRIDE, lane);
                kxQ8KBlockDot<TYPE, false, true>(
                        r3, rp + static_cast<uint64_t>(b + 3u) * kBlkBytes,
                        xp + static_cast<uint64_t>(b + 3u) * kQ8K_STRIDE, lane);
                if (Iid == 0u) {
                    sumf = r0 + sumf;
                    sumf = r1 + sumf;
                    sumf = r2 + sumf;
                    sumf = r3 + sumf;
                }
            }
            for (; b < blocksPerRow; ++b) {
                kxQ8KBlockDot<TYPE, false, true>(
                        sumf, rp + static_cast<uint64_t>(b) * kBlkBytes,
                        xp + static_cast<uint64_t>(b) * kQ8K_STRIDE, lane);
            }
            if (Iid == 0u && valid) out[row] = sumf;
        }

        // Fused decode MoE epilogue: SwiGLU over the [K][ff] gate/up slabs and
        // the weighted rank-major sum of the [K][hidden] down output.  The
        // weighted sum uses the CPU reference's mul-then-add order (no FMA
        // contraction), one thread per hidden element looping the ranks.
        __global__ void kQwen4DecodeSwiGlu(const float *__restrict__ gate,
                                           const float *__restrict__ up,
                                           float *__restrict__ out,
                                           uint32_t n) {
            for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += blockDim.x * gridDim.x) {
                const float g = gate[i];
                out[i] = (g / (1.0f + expf(-g))) * up[i];
            }
        }

        __global__ void kQwen4DecodeWeightedSum(
                const float *__restrict__ down, const float *__restrict__ wgt,
                float *__restrict__ acc, uint32_t K, uint32_t hidden) {
            for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
                 i < hidden; i += blockDim.x * gridDim.x) {
                float a = 0.0f;
                for (uint32_t r = 0; r < K; ++r) {
                    a = __fadd_rn(
                            __fmul_rn(wgt[r],
                                      down[static_cast<size_t>(r) * hidden + i]),
                            a);
                }
                acc[i] = a;
            }
        }
    }// namespace

    bool GPUModel::gemvGathered(uint32_t ggmlType, const uint8_t *const *slices,
                                uint32_t sliceRows, uint32_t nSlices,
                                uint32_t rowBytes, uint32_t cols,
                                const float *hostX, float *hostOut,
                                std::string &errMsg,
                                uint32_t xSliceStrideFloats,
                                const uint8_t *matrixBase,
                                uint32_t matrixRows) {
        if (slices == nullptr || hostX == nullptr || hostOut == nullptr ||
            sliceRows == 0 || nSlices == 0 || cols == 0 || rowBytes == 0) {
            errMsg = "gemvGathered: null buffer or empty shape";
            return false;
        }
        const uint32_t blockSize = ggmlBlockSize(ggmlType);
        const uint32_t typeSize = ggmlTypeSize(ggmlType);
        if (blockSize == 0 || typeSize == 0) {
            errMsg = "gemvGathered: unmapped GGML type";
            return false;
        }
        const uint64_t blocksPerRow =
                (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
        const uint32_t rows = sliceRows * nSlices;
        const uint64_t sliceBytes = static_cast<uint64_t>(sliceRows) * rowBytes;
        const uint64_t xFloats =
                xSliceStrideFloats == 0
                        ? static_cast<uint64_t>(cols)
                        : static_cast<uint64_t>(nSlices - 1) *
                                          xSliceStrideFloats +
                                  cols;
        const uint64_t xBytes = xFloats * sizeof(float);
        const uint64_t oBytes = static_cast<uint64_t>(rows) * sizeof(float);

        ensureStreamCacheBudget();
        if (g_stream == nullptr) cudaStreamCreate(&g_stream);

        // Common activation/output staging.  The activation is uploaded once on
        // g_stream; every path below orders its work after this copy.
        if (streamPinXCap_ < xBytes) {
            if (streamPinX_) cudaFreeHost(streamPinX_);
            streamPinX_ = nullptr;
            streamPinXCap_ = 0;
            cudaError_t e =
                    cudaHostAlloc(&streamPinX_, xBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaHostAlloc(x): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamPinXCap_ = xBytes;
        }
        std::memcpy(streamPinX_, hostX, xBytes);
        if (streamXCap_ < xBytes) {
            if (streamX_) cudaFree(streamX_);
            streamX_ = nullptr;
            streamXCap_ = 0;
            cudaError_t e = cudaMalloc(&streamX_, xBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaMalloc(x): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamXCap_ = xBytes;
        }
        if (streamOCap_ < oBytes) {
            if (streamO_) cudaFree(streamO_);
            streamO_ = nullptr;
            streamOCap_ = 0;
            cudaError_t e = cudaMalloc(&streamO_, oBytes);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaMalloc(out): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamOCap_ = oBytes;
        }
        if (streamPinOCap_ < oBytes) {
            if (streamPinO_) cudaFreeHost(streamPinO_);
            streamPinO_ = nullptr;
            streamPinOCap_ = 0;
            cudaError_t e =
                    cudaHostAlloc(&streamPinO_, oBytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                errMsg = std::string("gemvGathered: cudaHostAlloc(out): ") +
                         cudaGetErrorString(e);
                return false;
            }
            streamPinOCap_ = oBytes;
        }
        cudaError_t e = cudaMemcpyAsync(streamX_, streamPinX_, xBytes,
                                        cudaMemcpyHostToDevice, g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvGathered: upload x: ") +
                     cudaGetErrorString(e);
            return false;
        }

        // Fast path: the whole source matrix is resident on the device (a
        // single contiguous buffer, filled slice-by-slice on first use), so
        // one expert-indexed Q5_K GEMV launch computes every slice.  Bit-exact
        // with the per-slice launchQGemv path: same Q8_1 quantize, same
        // vec_dot, same four-warp reduction order.
        if (qwen4CacheWholeExpertMatrices(streamCacheBudget_) &&
            matrixBase != nullptr && matrixRows != 0 &&
            (ggmlType == kTypeQ5K || ggmlType == kTypeQ4K ||
             ggmlType == kTypeIQ4XS) &&
            (matrixRows % sliceRows) == 0 &&
            (xSliceStrideFloats == 0 || xSliceStrideFloats == cols)) {
            const uint64_t fullBytes =
                    static_cast<uint64_t>(matrixRows) * rowBytes;
            const uint64_t fkey = streamCacheKey(matrixBase, ggmlType, 0,
                                                 matrixRows, cols);
            auto fit = streamCache_.find(fkey);
            if (fit == streamCache_.end()) {
                if (streamCacheBytes_ + fullBytes <= streamCacheBudget_) {
                    void *dev = nullptr;
                    if (cudaMalloc(&dev, fullBytes) == cudaSuccess) {
                        StreamCacheEntry ent;
                        ent.dev = dev;
                        ent.bytes = fullBytes;
                        ent.lastUse = ++streamClock_;
                        const uint32_t totalSlices = matrixRows / sliceRows;
                        ent.valid.assign((totalSlices + 63u) / 64u, 0ull);
                        ent.wholeExpert = true;
                        fit = streamCache_.emplace(fkey, std::move(ent)).first;
                        streamCacheBytes_ += fullBytes;
                    }
                }
            }
            if (fit != streamCache_.end() && fit->second.bytes >= fullBytes &&
                !fit->second.valid.empty()) {
                StreamCacheEntry &ent = fit->second;
                const uint32_t totalSlices = matrixRows / sliceRows;
                std::vector<int> eids(nSlices, 0);
                bool offsetsOk = true;
                for (uint32_t s = 0; s < nSlices; ++s) {
                    const intptr_t off = slices[s] - matrixBase;
                    if (off < 0 ||
                        (static_cast<uint64_t>(off) % sliceBytes) != 0) {
                        offsetsOk = false;
                        break;
                    }
                    const uint64_t e = static_cast<uint64_t>(off) / sliceBytes;
                    if (e >= totalSlices) {
                        offsetsOk = false;
                        break;
                    }
                    eids[s] = static_cast<int>(e);
                }
                if (offsetsOk) {
                    ent.lastUse = ++streamClock_;
                    bool anyMiss = false;
                    for (uint32_t s = 0; s < nSlices; ++s) {
                        const uint32_t eid = static_cast<uint32_t>(eids[s]);
                        if (!(ent.valid[eid >> 6u] &
                              (1ull << (eid & 63u)))) {
                            anyMiss = true;
                            break;
                        }
                    }
                    if (anyMiss) {
                        const uint64_t wBytes = sliceBytes * nSlices;
                        if (streamPinWCap_ < wBytes) {
                            if (streamPinW_) cudaFreeHost(streamPinW_);
                            streamPinW_ = nullptr;
                            streamPinWCap_ = 0;
                            cudaError_t ce = cudaHostAlloc(
                                    &streamPinW_, wBytes,
                                    cudaHostAllocDefault);
                            if (ce != cudaSuccess) {
                                errMsg = std::string(
                                                 "gemvGathered: cudaHostAlloc: ") +
                                         cudaGetErrorString(ce);
                                return false;
                            }
                            streamPinWCap_ = wBytes;
                        }
                        for (uint32_t s = 0; s < nSlices; ++s) {
                            const uint32_t eid =
                                    static_cast<uint32_t>(eids[s]);
                            if (ent.valid[eid >> 6u] &
                                (1ull << (eid & 63u))) {
                                continue;
                            }
                            std::memcpy(static_cast<uint8_t *>(streamPinW_) +
                                                s * sliceBytes,
                                        slices[s], sliceBytes);
                        }
                        for (uint32_t s = 0; s < nSlices; ++s) {
                            const uint32_t eid =
                                    static_cast<uint32_t>(eids[s]);
                            if (ent.valid[eid >> 6u] &
                                (1ull << (eid & 63u))) {
                                continue;
                            }
                            uint8_t *dst = static_cast<uint8_t *>(ent.dev) +
                                           static_cast<uint64_t>(eid) *
                                                   sliceBytes;
                            cudaError_t ce = cudaMemcpyAsync(
                                    dst,
                                    static_cast<uint8_t *>(streamPinW_) +
                                            s * sliceBytes,
                                    sliceBytes, cudaMemcpyHostToDevice,
                                    g_stream);
                            if (ce != cudaSuccess) {
                                errMsg = std::string(
                                                 "gemvGathered: upload slice: ") +
                                         cudaGetErrorString(ce);
                                return false;
                            }
                            ent.valid[eid >> 6u] |=
                                    (1ull << (eid & 63u));
                        }
                    }
                    const uint64_t idxBytes =
                            static_cast<uint64_t>(nSlices) * sizeof(int);
                    if (streamRowIdxPinCap_ < idxBytes) {
                        if (streamRowIdxPin_) cudaFreeHost(streamRowIdxPin_);
                        streamRowIdxPin_ = nullptr;
                        streamRowIdxPinCap_ = 0;
                        cudaError_t ce = cudaHostAlloc(
                                &streamRowIdxPin_, idxBytes,
                                cudaHostAllocDefault);
                        if (ce != cudaSuccess) {
                            errMsg = std::string(
                                             "gemvGathered: rowIdx pin: ") +
                                     cudaGetErrorString(ce);
                            return false;
                        }
                        streamRowIdxPinCap_ = idxBytes;
                    }
                    std::memcpy(streamRowIdxPin_, eids.data(), idxBytes);
                    if (streamRowIdxCap_ < idxBytes) {
                        if (streamRowIdxDev_) cudaFree(streamRowIdxDev_);
                        streamRowIdxDev_ = nullptr;
                        streamRowIdxCap_ = 0;
                        cudaError_t ce = cudaMalloc(&streamRowIdxDev_, idxBytes);
                        if (ce != cudaSuccess) {
                            errMsg = std::string(
                                             "gemvGathered: rowIdx cudaMalloc: ") +
                                     cudaGetErrorString(ce);
                            return false;
                        }
                        streamRowIdxCap_ = idxBytes;
                    }
                    cudaError_t ce = cudaMemcpyAsync(
                            streamRowIdxDev_, streamRowIdxPin_, idxBytes,
                            cudaMemcpyHostToDevice, g_stream);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("gemvGathered: rowIdx upload: ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    const uint32_t colsPadded = (cols + 511u) & ~511u;
                    const uint32_t qRanks =
                            xSliceStrideFloats == 0 ? 1u : nSlices;
                    const uint64_t qNeed =
                            ggmlType == kTypeIQ4XS
                                    ? static_cast<uint64_t>(qRanks) *
                                              blocksPerRow * kQ8K_STRIDE
                                    : static_cast<uint64_t>(qRanks) *
                                              (colsPadded / 32u) * 36ull;
                    if (streamQ81Cap_ < qNeed) {
                        if (streamQ81_) cudaFree(streamQ81_);
                        streamQ81_ = nullptr;
                        streamQ81Cap_ = 0;
                        cudaError_t ce = cudaMalloc(&streamQ81_, qNeed);
                        if (ce != cudaSuccess) {
                            errMsg = std::string(
                                             "gemvGathered: q81 cudaMalloc: ") +
                                     cudaGetErrorString(ce);
                            return false;
                        }
                        streamQ81Cap_ = qNeed;
                    }
                    if (ggmlType == kTypeIQ4XS) {
                        const uint32_t qStride = static_cast<uint32_t>(
                                blocksPerRow * kQ8K_STRIDE);
                        dim3 qgrid(static_cast<uint32_t>(blocksPerRow),
                                   qRanks);
                        kQuantizeQ8K_Batch<<<qgrid, 256, 0, g_stream>>>(
                                static_cast<const float *>(streamX_),
                                static_cast<uint8_t *>(streamQ81_),
                                static_cast<uint32_t>(cols), qRanks, qStride);
                        const uint32_t xStrideBytes =
                                xSliceStrideFloats == 0 ? 0u : qStride;
                        dim3 block(32, 8);
                        dim3 grid((rows + 31u) / 32u);
                        kQwen4ExpertRowsQ8K4W<kTypeIQ4XS>
                                <<<grid, block, 0, g_stream>>>(
                                        static_cast<const uint8_t *>(ent.dev),
                                        static_cast<const uint8_t *>(streamQ81_),
                                        streamRowIdxDev_,
                                        static_cast<float *>(streamO_), rows,
                                        sliceRows,
                                        static_cast<uint32_t>(blocksPerRow),
                                        rowBytes, xStrideBytes);
                    } else {
                        gemvLaunchQuantizeQ8F32(streamX_, streamQ81_,
                                                static_cast<int>(cols),
                                                static_cast<int>(colsPadded),
                                                static_cast<int>(qRanks),
                                                reinterpret_cast<void *>(g_stream));
                        const int strideColY =
                                xSliceStrideFloats == 0
                                        ? 0
                                        : static_cast<int>(colsPadded / 32u);
                        if (ggmlType == kTypeQ4K) {
                            gemvLaunchExpertQ4K(
                                    ent.dev, streamQ81_, streamO_,
                                    static_cast<int>(cols),
                                    static_cast<int>(rows), strideColY,
                                    streamRowIdxDev_,
                                    static_cast<int>(sliceRows),
                                    reinterpret_cast<void *>(g_stream));
                        } else {
                            gemvLaunchExpertQ5K(
                                    ent.dev, streamQ81_, streamO_,
                                    static_cast<int>(cols),
                                    static_cast<int>(rows), strideColY,
                                    streamRowIdxDev_,
                                    static_cast<int>(sliceRows),
                                    reinterpret_cast<void *>(g_stream));
                        }
                    }
                    const cudaError_t le = cudaGetLastError();
                    if (le != cudaSuccess) {
                        errMsg = std::string("gemvGathered: launch: ") +
                                 cudaGetErrorString(le);
                        return false;
                    }
                    ce = cudaMemcpyAsync(streamPinO_, streamO_, oBytes,
                                         cudaMemcpyDeviceToHost, g_stream);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("gemvGathered: copy result: ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    ce = cudaStreamSynchronize(g_stream);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("gemvGathered: sync: ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    std::memcpy(hostOut, streamPinO_, oBytes);
                    return true;
                }
            }
        }

        // Per-slice cache path (fallback for other quant types, small cards
        // whose budget cannot hold a whole expert matrix, or non-uniform
        // slices).  Each slice is cached individually once the expert set is
        // warm; misses are staged through pinned memory.
        std::vector<void *> wPtrs(nSlices, nullptr);
        std::vector<uint64_t> keys(nSlices, 0);
        bool anyMiss = false;
        for (uint32_t s = 0; s < nSlices; ++s) {
            keys[s] = streamCacheKey(slices[s], ggmlType, 0, sliceRows, cols);
            auto it = streamCache_.find(keys[s]);
            if (it != streamCache_.end() && it->second.bytes >= sliceBytes) {
                it->second.lastUse = ++streamClock_;
                wPtrs[s] = it->second.dev;
            } else {
                anyMiss = true;
            }
        }
        if (anyMiss) {
            const uint64_t wBytes = sliceBytes * nSlices;
            if (streamPinWCap_ < wBytes) {
                if (streamPinW_) cudaFreeHost(streamPinW_);
                streamPinW_ = nullptr;
                streamPinWCap_ = 0;
                cudaError_t ce =
                        cudaHostAlloc(&streamPinW_, wBytes, cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("gemvGathered: cudaHostAlloc: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamPinWCap_ = wBytes;
            }
            for (uint32_t s = 0; s < nSlices; ++s) {
                if (wPtrs[s] != nullptr) continue;
                std::memcpy(static_cast<uint8_t *>(streamPinW_) + s * sliceBytes,
                            slices[s], sliceBytes);
            }
            bool needScratch = false;
            for (uint32_t s = 0; s < nSlices; ++s) {
                if (wPtrs[s] != nullptr) continue;
                if (streamCacheBytes_ + sliceBytes <= streamCacheBudget_ &&
                    qwen4SliceCacheHasRoom(sliceBytes)) {
                    void *dev = nullptr;
                    if (cudaMalloc(&dev, sliceBytes) == cudaSuccess) {
                        cudaError_t ce = cudaMemcpyAsync(
                                dev,
                                static_cast<uint8_t *>(streamPinW_) +
                                        s * sliceBytes,
                                sliceBytes, cudaMemcpyHostToDevice, g_stream);
                        if (ce == cudaSuccess) {
                            streamCache_[keys[s]] = {dev, sliceBytes, ++streamClock_, {}};
                            streamCacheBytes_ += sliceBytes;
                            wPtrs[s] = dev;
                            continue;
                        }
                        cudaFree(dev);
                    }
                }
                needScratch = true;
            }
            if (needScratch) {
                if (streamWCap_ < wBytes) {
                    cudaStreamSynchronize(g_stream);
                    if (streamW_) cudaFree(streamW_);
                    streamW_ = nullptr;
                    streamWCap_ = 0;
                    cudaError_t ce = cudaMalloc(&streamW_, wBytes);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("gemvGathered: cudaMalloc(w): ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    streamWCap_ = wBytes;
                }
                for (uint32_t s = 0; s < nSlices; ++s) {
                    if (wPtrs[s] != nullptr) continue;
                    uint8_t *dst = static_cast<uint8_t *>(streamW_) +
                                   static_cast<uint64_t>(s) * sliceBytes;
                    cudaError_t ce = cudaMemcpyAsync(
                            dst,
                            static_cast<uint8_t *>(streamPinW_) +
                                    s * sliceBytes,
                            sliceBytes, cudaMemcpyHostToDevice, g_stream);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("gemvGathered: upload w: ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    wPtrs[s] = dst;
                }
            }
        }
        // IQ4_XS fallback: launchQGemv runs the 8-active-lane
        // kQGemvKxQ8K per slice.  The 4-rows-per-warp kernel uses all 32
        // lanes and one Q8_K quantisation across the selected slices; its
        // per-row arithmetic and reduction order are identical to the
        // resident fast path above.  This covers every per-slice layout:
        // all slices in the scratch buffer (one launch), all slices in the
        // per-slice cache (one launch per slice), and the mixed cache/scratch
        // case.  TINYCODER_QWEN4_IQ4XS_4W=0 restores the generic kernel.
        static const bool iq4xs4wOn = [] {
            const char *e = std::getenv("TINYCODER_QWEN4_IQ4XS_4W");
            return e == nullptr || e[0] != '0';
        }();
        const bool iq4xsSameShape =
                ggmlType == kTypeIQ4XS && (sliceRows % 4u) == 0u &&
                (xSliceStrideFloats == 0u || xSliceStrideFloats == cols);
        bool allScratch = iq4xsSameShape && streamW_ != nullptr;
        for (uint32_t s = 0; s < nSlices && allScratch; ++s) {
            const uint8_t *want = static_cast<uint8_t *>(streamW_) +
                                  static_cast<uint64_t>(s) * sliceBytes;
            if (wPtrs[s] != want) allScratch = false;
        }
        if (iq4xs4wOn && iq4xsSameShape) {
            const uint32_t qRanks = xSliceStrideFloats == 0u ? 1u : nSlices;
            const uint32_t qStride =
                    static_cast<uint32_t>(blocksPerRow * kQ8K_STRIDE);
            const uint64_t qNeed = static_cast<uint64_t>(qRanks) * qStride;
            if (q8k_ == nullptr || q8kBytes_ < qNeed) {
                if (q8k_) cudaFree(q8k_);
                q8k_ = nullptr;
                q8kBytes_ = 0;
                cudaError_t ce = cudaMalloc(&q8k_, qNeed);
                if (ce != cudaSuccess) {
                    errMsg = std::string("gemvGathered: cudaMalloc(q8k): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                q8kBytes_ = qNeed;
            }
            dim3 qgrid(static_cast<uint32_t>(blocksPerRow), qRanks);
            kQuantizeQ8K_Batch<<<qgrid, 256, 0, g_stream>>>(
                    static_cast<const float *>(streamX_),
                    static_cast<uint8_t *>(q8k_),
                    static_cast<uint32_t>(cols), qRanks, qStride);
            const dim3 rowBlock(32, 8);
            if (allScratch) {
                const uint32_t total = sliceRows * nSlices;
                const dim3 rowGrid(
                        static_cast<uint32_t>((total + 31ull) / 32ull));
                kQwen4ExpertRowsQ8K4W<kTypeIQ4XS, true>
                        <<<rowGrid, rowBlock, 0, g_stream>>>(
                                static_cast<const uint8_t *>(streamW_),
                                static_cast<const uint8_t *>(q8k_), nullptr,
                                static_cast<float *>(streamO_), total, sliceRows,
                                static_cast<uint32_t>(blocksPerRow), rowBytes,
                                xSliceStrideFloats == 0u ? 0u : qStride);
            } else {
                const dim3 rowGrid(
                        static_cast<uint32_t>((sliceRows + 31ull) / 32ull));
                for (uint32_t s = 0; s < nSlices; ++s) {
                    if (wPtrs[s] == nullptr) {
                        errMsg = "gemvGathered: IQ4_XS null slice";
                        return false;
                    }
                    const uint8_t *xq =
                            xSliceStrideFloats == 0u
                                    ? static_cast<const uint8_t *>(q8k_)
                                    : static_cast<const uint8_t *>(q8k_) +
                                              static_cast<uint64_t>(s) * qStride;
                    kQwen4ExpertRowsQ8K4W<kTypeIQ4XS, true>
                            <<<rowGrid, rowBlock, 0, g_stream>>>(
                                    static_cast<const uint8_t *>(wPtrs[s]), xq,
                                    nullptr,
                                    static_cast<float *>(streamO_) +
                                            static_cast<uint64_t>(s) * sliceRows,
                                    sliceRows, sliceRows,
                                    static_cast<uint32_t>(blocksPerRow),
                                    rowBytes, 0u);
                }
            }
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                errMsg = std::string("gemvGathered: IQ4_XS launch: ") +
                         cudaGetErrorString(le);
                return false;
            }
        } else {
            for (uint32_t s = 0; s < nSlices; ++s) {
                const uint64_t xOff =
                        xSliceStrideFloats == 0
                                ? 0
                                : static_cast<uint64_t>(s) * xSliceStrideFloats;
                launchQGemv(static_cast<int>(ggmlType), wPtrs[s],
                            static_cast<const float *>(streamX_) + xOff,
                            static_cast<float *>(streamO_) +
                                    static_cast<uint64_t>(s) * sliceRows,
                            sliceRows, cols, rowBytes,
                            static_cast<uint32_t>(blocksPerRow), q8k_, q8kBytes_);
            }
        }
        e = cudaMemcpyAsync(streamPinO_, streamO_, oBytes, cudaMemcpyDeviceToHost,
                            g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvGathered: copy result: ") +
                     cudaGetErrorString(e);
            return false;
        }
        e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("gemvGathered: sync: ") + cudaGetErrorString(e);
            return false;
        }
        std::memcpy(hostOut, streamPinO_, oBytes);
        return true;
    }

    void GPUModel::qwen4TokenGpuBegin() {
        cudaEvent_t e0 = static_cast<cudaEvent_t>(qwen4TokenEv0_);
        cudaEvent_t e1 = static_cast<cudaEvent_t>(qwen4TokenEv1_);
        if (e0 == nullptr) {
            if (cudaEventCreate(&e0) != cudaSuccess) return;
            qwen4TokenEv0_ = e0;
        }
        if (e1 == nullptr) {
            if (cudaEventCreate(&e1) != cudaSuccess) {
                cudaEventDestroy(e0);
                qwen4TokenEv0_ = nullptr;
                return;
            }
            qwen4TokenEv1_ = e1;
        }
        cudaEventRecord(e0, g_stream);
    }

    void GPUModel::qwen4TokenGpuEnd() {
        cudaEvent_t e0 = static_cast<cudaEvent_t>(qwen4TokenEv0_);
        cudaEvent_t e1 = static_cast<cudaEvent_t>(qwen4TokenEv1_);
        if (e0 == nullptr || e1 == nullptr) return;
        if (cudaEventRecord(e1, g_stream) == cudaSuccess &&
            cudaEventSynchronize(e1) == cudaSuccess) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess)
                qwen4TokenGpuMs_ += static_cast<double>(ms);
        }
    }

    bool GPUModel::gemvMulti(const GemvMultiDesc *items, uint32_t count,
                             const float *hostX, std::string &errMsg) {
        if (items == nullptr || count == 0 || hostX == nullptr) {
            errMsg = "gemvMulti: null buffer or empty group";
            return false;
        }
        const uint32_t cols = items[0].cols;
        if (cols == 0) {
            errMsg = "gemvMulti: zero cols";
            return false;
        }
        struct Q4GpuProfScope {
            bool on = false;
            cudaStream_t s = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            double *acc = nullptr;
            Q4GpuProfScope(bool enable, cudaStream_t stream, double *a)
                : on(enable), s(stream), acc(a) {
                if (on) {
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, s);
                }
            }
            ~Q4GpuProfScope() {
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
        };
        Q4GpuProfScope multiProf(
                std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr,
                g_stream, &qwen4GemvMultiGpuMs_);
        const uint64_t xBytes = static_cast<uint64_t>(cols) * sizeof(float);
        ensureStreamCacheBudget();
        if (g_stream == nullptr) cudaStreamCreate(&g_stream);

        std::vector<uint32_t> hitIdx;
        hitIdx.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const GemvMultiDesc &it = items[i];
            if (it.hostW == nullptr || it.hostOut == nullptr ||
                it.rows == 0 || it.rowBytes == 0 || it.cols != cols) {
                errMsg = "gemvMulti: invalid item";
                return false;
            }
            const uint32_t bs = ggmlBlockSize(it.ggmlType);
            const uint32_t ts = ggmlTypeSize(it.ggmlType);
            if (bs == 0 || ts == 0) {
                errMsg = "gemvMulti: unmapped GGML type";
                return false;
            }
            const uint64_t wBytes =
                    static_cast<uint64_t>(it.rows) * it.rowBytes;
            const uint64_t key = streamCacheKey(it.hostW, it.ggmlType, 0,
                                                it.rows, cols);
            auto cit = streamCache_.find(key);
            if (cit != streamCache_.end() && cit->second.bytes >= wBytes) {
                cit->second.lastUse = ++streamClock_;
                hitIdx.push_back(i);
            } else {
                std::string sub;
                if (!gemvStream(it.ggmlType, it.hostW, it.rowBytes, 0, it.rows,
                                cols, hostX, it.hostOut, sub)) {
                    errMsg = std::string("gemvMulti: miss fallback: ") + sub;
                    return false;
                }
            }
        }
        if (hitIdx.empty()) return true;

        if (streamPinXCap_ < xBytes) {
            if (streamPinX_) cudaFreeHost(streamPinX_);
            streamPinX_ = nullptr;
            streamPinXCap_ = 0;
            cudaError_t ce =
                    cudaHostAlloc(&streamPinX_, xBytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("gemvMulti: cudaHostAlloc(x): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            streamPinXCap_ = xBytes;
        }
        std::memcpy(streamPinX_, hostX, xBytes);
        if (streamXCap_ < xBytes) {
            if (streamX_) cudaFree(streamX_);
            streamX_ = nullptr;
            streamXCap_ = 0;
            cudaError_t ce = cudaMalloc(&streamX_, xBytes);
            if (ce != cudaSuccess) {
                errMsg = std::string("gemvMulti: cudaMalloc(x): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            streamXCap_ = xBytes;
        }
        uint64_t totalRows = 0;
        for (uint32_t i: hitIdx) totalRows += items[i].rows;
        const uint64_t oBytes = totalRows * sizeof(float);
        if (streamOCap_ < oBytes) {
            if (streamO_) cudaFree(streamO_);
            streamO_ = nullptr;
            streamOCap_ = 0;
            cudaError_t ce = cudaMalloc(&streamO_, oBytes);
            if (ce != cudaSuccess) {
                errMsg = std::string("gemvMulti: cudaMalloc(out): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            streamOCap_ = oBytes;
        }
        if (streamPinOCap_ < oBytes) {
            if (streamPinO_) cudaFreeHost(streamPinO_);
            streamPinO_ = nullptr;
            streamPinOCap_ = 0;
            cudaError_t ce =
                    cudaHostAlloc(&streamPinO_, oBytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("gemvMulti: cudaHostAlloc(out): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            streamPinOCap_ = oBytes;
        }
        cudaError_t ce = cudaMemcpyAsync(streamX_, streamPinX_, xBytes,
                                         cudaMemcpyHostToDevice, g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("gemvMulti: upload x: ") +
                     cudaGetErrorString(ce);
            return false;
        }

        const bool int8Avail = int8GemmAvailable();
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const bool anyInt8 =
                int8Avail &&
                std::any_of(hitIdx.begin(), hitIdx.end(), [&](uint32_t i) {
                    const uint32_t t = items[i].ggmlType;
                    return t == kTypeQ8_0 || t == kTypeQ4K || t == kTypeQ5K;
                });
        if (anyInt8) {
            const uint64_t qNeed =
                    static_cast<uint64_t>(colsPadded / 32u) * 36ull;
            if (streamQ81Cap_ < qNeed) {
                if (streamQ81_) cudaFree(streamQ81_);
                streamQ81_ = nullptr;
                streamQ81Cap_ = 0;
                cudaError_t qe = cudaMalloc(&streamQ81_, qNeed);
                if (qe != cudaSuccess) {
                    errMsg = std::string("gemvMulti: cudaMalloc(q81): ") +
                             cudaGetErrorString(qe);
                    return false;
                }
                streamQ81Cap_ = qNeed;
            }
            gemvLaunchQuantizeQ8F32(streamX_, streamQ81_,
                                    static_cast<int>(cols),
                                    static_cast<int>(colsPadded), 1,
                                    reinterpret_cast<void *>(g_stream));
        }
        uint64_t outOff = 0;
        for (uint32_t i: hitIdx) {
            const GemvMultiDesc &it = items[i];
            const uint64_t key = streamCacheKey(it.hostW, it.ggmlType, 0,
                                                it.rows, cols);
            void *wDev = streamCache_[key].dev;
            float *outDev = static_cast<float *>(streamO_) + outOff;
            const bool useInt8 =
                    int8Avail && (it.ggmlType == kTypeQ8_0 ||
                                  it.ggmlType == kTypeQ4K ||
                                  it.ggmlType == kTypeQ5K);
            if (useInt8) {
                const int strideY = static_cast<int>(colsPadded / 32u);
                if (it.ggmlType == kTypeQ8_0) {
                    gemvLaunchQ80F32Plain(
                            wDev, streamQ81_, outDev, static_cast<int>(cols),
                            static_cast<int>(it.rows), strideY,
                            static_cast<int>(it.rows), 1,
                            reinterpret_cast<void *>(g_stream));
                } else if (it.ggmlType == kTypeQ4K) {
                    gemvLaunchQ4KF32Plain(
                            wDev, streamQ81_, outDev, static_cast<int>(cols),
                            static_cast<int>(it.rows), strideY,
                            static_cast<int>(it.rows), 1,
                            reinterpret_cast<void *>(g_stream));
                } else {
                    gemvLaunchQ5KF32Plain(
                            wDev, streamQ81_, outDev, static_cast<int>(cols),
                            static_cast<int>(it.rows), strideY,
                            static_cast<int>(it.rows), 1,
                            reinterpret_cast<void *>(g_stream));
                }
            } else {
                const uint32_t bs = ggmlBlockSize(it.ggmlType);
                const uint64_t bpr =
                        (static_cast<uint64_t>(cols) + bs - 1) / bs;
                launchQGemv(static_cast<int>(it.ggmlType), wDev,
                            static_cast<const float *>(streamX_), outDev,
                            it.rows, cols, it.rowBytes,
                            static_cast<uint32_t>(bpr), q8k_, q8kBytes_);
            }
            outOff += it.rows;
        }
        ce = cudaMemcpyAsync(streamPinO_, streamO_, oBytes,
                             cudaMemcpyDeviceToHost, g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("gemvMulti: copy result: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        ce = cudaStreamSynchronize(g_stream);
        if (ce != cudaSuccess) {
            errMsg = std::string("gemvMulti: sync: ") + cudaGetErrorString(ce);
            return false;
        }
        outOff = 0;
        for (uint32_t i: hitIdx) {
            const uint64_t rows = items[i].rows;
            std::memcpy(items[i].hostOut,
                        streamPinO_ + outOff, rows * sizeof(float));
            outOff += rows;
        }
        return true;
    }

    bool GPUModel::qwen4WholeExpertCacheEnabled() {
        ensureStreamCacheBudget();
        return qwen4CacheWholeExpertMatrices(streamCacheBudget_);
    }

    bool GPUModel::qwen4SliceCacheHasRoom(uint64_t bytes) {
        if (qwen4SliceCacheCapped_) return false;
        size_t freeB = 0, totalB = 0;
        if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) return false;
        if (freeB >= qwen4SliceCacheHeadroomBytes + bytes) return true;
        qwen4SliceCacheCapped_ = true;
        std::fprintf(stderr,
                     "[qwen4] slice cache capped at %llu MiB of %llu MiB "
                     "budget: keeping %llu MiB device headroom\n",
                     static_cast<unsigned long long>(streamCacheBytes_ >> 20),
                     static_cast<unsigned long long>(streamCacheBudget_ >> 20),
                     static_cast<unsigned long long>(
                             qwen4SliceCacheHeadroomBytes >> 20));
        return false;
    }

    bool GPUModel::qwen4MoeDecode(
            uint32_t gateType, const uint8_t *gateW, uint32_t gateRowBytes,
            uint32_t gateRows, uint32_t upType, const uint8_t *upW,
            uint32_t upRowBytes, uint32_t upRows, uint32_t downType,
            const uint8_t *downW, uint32_t downRowBytes, uint32_t downRows,
            uint32_t cols, uint32_t ff, uint32_t hidden,
            const uint32_t *expertIds, uint32_t K, const float *expertWeights,
            const float *hostX, float *hostOut, std::string &errMsg,
            const float *devX, float *devOut, const int32_t *devExpertIds,
            const float *devExpertWeights) {
        const bool useDevX = devX != nullptr;
        const bool useDevOut = devOut != nullptr;
        const bool useDevIds = devExpertIds != nullptr;
        const bool useDevWgt = devExpertWeights != nullptr;
        if (gateType != kTypeIQ4XS || upType != kTypeIQ4XS ||
            downType != kTypeQ4K || gateW == nullptr || upW == nullptr ||
            downW == nullptr || useDevIds != useDevWgt ||
            (!useDevIds && (expertIds == nullptr || expertWeights == nullptr)) ||
            (!useDevX && hostX == nullptr) ||
            (!useDevOut && hostOut == nullptr) || K == 0 || ff == 0 ||
            hidden == 0 || cols != hidden || (cols % 256u) != 0u ||
            (ff % 256u) != 0u || gateRowBytes == 0 || upRowBytes == 0 ||
            downRowBytes == 0) {
            return false;
        }
        const uint32_t totalGateSlices = gateRows / ff;
        const uint32_t totalUpSlices = upRows / ff;
        const uint32_t totalDownSlices = downRows / hidden;
        if (totalGateSlices == 0 || totalUpSlices == 0 ||
            totalDownSlices == 0 || (gateRows % ff) != 0u ||
            (upRows % ff) != 0u || (downRows % hidden) != 0u) {
            return false;
        }
        if (K > totalGateSlices || K > totalUpSlices ||
            K > totalDownSlices) {
            return false;
        }
        if (!useDevIds) {
            for (uint32_t r = 0; r < K; ++r) {
                if (expertIds[r] >= totalGateSlices ||
                    expertIds[r] >= totalUpSlices ||
                    expertIds[r] >= totalDownSlices) {
                    return false;
                }
            }
        }
        ensureStreamCacheBudget();
        if (g_stream == nullptr) {
            cudaError_t ce = cudaStreamCreate(&g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeDecode: stream: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        if (!useDevIds &&
            !qwen4CacheWholeExpertMatrices(streamCacheBudget_)) {
            bool anyWhole = false;
            for (const auto &kv: streamCache_) {
                if (kv.second.wholeExpert) {
                    anyWhole = true;
                    break;
                }
            }
            if (anyWhole) {
                // The prefill allocates whole expert matrices for speed; the
                // low-budget decode needs those bytes as per-slice entries
                // across all layers.  Synchronize the device once before
                // freeing so no queued kernel still reads an evicted matrix.
                cudaError_t se = cudaDeviceSynchronize();
                if (se != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: evict sync: ") +
                             cudaGetErrorString(se);
                    return false;
                }
                size_t evicted = 0;
                uint64_t evictedBytes = 0;
                for (auto it = streamCache_.begin(); it != streamCache_.end();) {
                    if (it->second.wholeExpert) {
                        if (it->second.dev != nullptr)
                            cudaFree(it->second.dev);
                        streamCacheBytes_ -= it->second.bytes;
                        evictedBytes += it->second.bytes;
                        ++evicted;
                        it = streamCache_.erase(it);
                    } else {
                        ++it;
                    }
                }
                std::fprintf(stderr,
                             "[qwen4] expert cache: evicted %zu whole matrices "
                             "(%.0f MiB) for per-slice caching\n",
                             evicted,
                             static_cast<double>(evictedBytes) /
                                     (1024.0 * 1024.0));
            }
        }
        auto resolveFull = [&](const uint8_t *hostW, uint32_t type,
                               uint32_t totalRows, uint32_t rowBytes,
                               uint32_t sliceRows,
                               uint32_t colsIn) -> StreamCacheEntry * {
            const uint64_t fullBytes =
                    static_cast<uint64_t>(totalRows) * rowBytes;
            const uint64_t key =
                    streamCacheKey(hostW, type, 0, totalRows, colsIn);
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= fullBytes) {
                const uint32_t totalSlices = totalRows / sliceRows;
                const uint32_t words = (totalSlices + 63u) / 64u;
                if (it->second.valid.size() < words) {
                    it->second.valid.assign(words, 0ull);
                }
                it->second.lastUse = ++streamClock_;
                return &it->second;
            }
            if (streamCacheBytes_ + fullBytes > streamCacheBudget_) {
                return nullptr;
            }
            void *dev = nullptr;
            if (cudaMalloc(&dev, fullBytes) != cudaSuccess) return nullptr;
            StreamCacheEntry ent;
            ent.dev = dev;
            ent.bytes = fullBytes;
            ent.lastUse = ++streamClock_;
            const uint32_t totalSlices = totalRows / sliceRows;
            ent.valid.assign((totalSlices + 63u) / 64u, 0ull);
            ent.wholeExpert = true;
            auto ins = streamCache_.emplace(key, std::move(ent));
            streamCacheBytes_ += fullBytes;
            return &ins.first->second;
        };
        const Qwen4MoeCacheKeyCols keyCols = qwen4MoeCacheKeyCols(cols, ff);
        const uint64_t gFullBytes =
                static_cast<uint64_t>(gateRows) * gateRowBytes;
        const uint64_t uFullBytes =
                static_cast<uint64_t>(upRows) * upRowBytes;
        const uint64_t dFullBytes =
                static_cast<uint64_t>(downRows) * downRowBytes;
        auto fullEntry = [&](const uint8_t *hostW, uint32_t type,
                             uint32_t totalRows, uint64_t fullBytes,
                             uint32_t colsIn) -> StreamCacheEntry * {
            const uint64_t key =
                    streamCacheKey(hostW, type, 0, totalRows, colsIn);
            auto it = streamCache_.find(key);
            return (it != streamCache_.end() && it->second.bytes >= fullBytes)
                           ? &it->second
                           : nullptr;
        };
        StreamCacheEntry *gEnt = fullEntry(gateW, gateType, gateRows,
                                           gFullBytes, keyCols.gate);
        StreamCacheEntry *uEnt = fullEntry(upW, upType, upRows, uFullBytes,
                                           keyCols.up);
        StreamCacheEntry *dEnt = fullEntry(downW, downType, downRows,
                                           dFullBytes, keyCols.down);
        uint64_t missingFullBytes = 0;
        if (gEnt == nullptr) missingFullBytes += gFullBytes;
        if (uEnt == nullptr) missingFullBytes += uFullBytes;
        if (dEnt == nullptr) missingFullBytes += dFullBytes;
        // Do not allocate a layer's full expert matrices unless all three fit.
        // A partial layer (gate+up only) can never be consumed and would take
        // budget away from the per-slice cache on an 8 GB card.
        const bool packed =
                !useDevIds &&
                (!qwen4CacheWholeExpertMatrices(streamCacheBudget_) ||
                 (missingFullBytes > 0 &&
                  streamCacheBytes_ + missingFullBytes > streamCacheBudget_));
        if (!packed) {
            if (gEnt == nullptr)
                gEnt = resolveFull(gateW, gateType, gateRows, gateRowBytes, ff,
                                   keyCols.gate);
            if (uEnt == nullptr)
                uEnt = resolveFull(upW, upType, upRows, upRowBytes, ff,
                                   keyCols.up);
            if (dEnt == nullptr)
                dEnt = resolveFull(downW, downType, downRows, downRowBytes,
                                   hidden, keyCols.down);
            if (gEnt == nullptr || uEnt == nullptr || dEnt == nullptr) {
                errMsg = "qwen4MoeDecode: expert matrices do not fit the cache";
                return false;
            }
        }
        const uint64_t gSliceBytes =
                static_cast<uint64_t>(ff) * gateRowBytes;
        const uint64_t uSliceBytes = static_cast<uint64_t>(ff) * upRowBytes;
        const uint64_t dSliceBytes =
                static_cast<uint64_t>(hidden) * downRowBytes;
        std::vector<uint32_t> rankIds;
        std::vector<uint8_t> missG(K, 0), missU(K, 0), missD(K, 0);
        uint64_t missBytes = 0;
        StreamCacheEntry packGate, packUp, packDown;
        if (packed) {
            const uint64_t gatePack = static_cast<uint64_t>(K) * gSliceBytes;
            const uint64_t upPack = static_cast<uint64_t>(K) * uSliceBytes;
            const uint64_t downPack = static_cast<uint64_t>(K) * dSliceBytes;
            const uint64_t packBytes = gatePack + upPack + downPack;
            if (q4DecPackWCap_ < packBytes) {
                if (q4DecPackW_ != nullptr) {
                    cudaStreamSynchronize(g_stream);
                    cudaFree(q4DecPackW_);
                }
                q4DecPackW_ = nullptr;
                q4DecPackWCap_ = 0;
                cudaError_t ce = cudaMalloc(&q4DecPackW_, packBytes);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: cudaMalloc(pack): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                q4DecPackWCap_ = packBytes;
            }
            if (streamPinWCap_ < packBytes) {
                cudaStreamSynchronize(g_stream);
                if (streamPinW_) cudaFreeHost(streamPinW_);
                streamPinW_ = nullptr;
                streamPinWCap_ = 0;
                cudaError_t ce =
                        cudaHostAlloc(&streamPinW_, packBytes,
                                      cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: cudaHostAlloc(pack): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamPinWCap_ = packBytes;
            }
            uint8_t *packBase = static_cast<uint8_t *>(q4DecPackW_);
            uint8_t *pin = static_cast<uint8_t *>(streamPinW_);
            packGate.dev = packBase;
            packGate.bytes = gatePack;
            packUp.dev = packBase + gatePack;
            packUp.bytes = upPack;
            packDown.dev = packBase + gatePack + upPack;
            packDown.bytes = downPack;
            gEnt = &packGate;
            uEnt = &packUp;
            dEnt = &packDown;
            rankIds.resize(K);
            for (uint32_t r = 0; r < K; ++r) rankIds[r] = r;
            struct PackCopy {
                uint8_t *dst = nullptr;
                const void *src = nullptr;
                uint64_t bytes = 0;
                bool srcOnHost = false;
                StreamCacheEntry *cacheDest = nullptr;
            };
            std::vector<PackCopy> copies;
            copies.reserve(3u * K);
            auto stageSlice = [&](const uint8_t *hostSlice, uint32_t type,
                                  uint32_t rows, uint32_t colsIn,
                                  uint8_t *dst, uint64_t bytes) {
                const uint64_t key =
                        streamCacheKey(hostSlice, type, 0u, rows, colsIn);
                auto it = streamCache_.find(key);
                if (it != streamCache_.end() &&
                    it->second.bytes >= bytes) {
                    it->second.lastUse = ++streamClock_;
                    PackCopy c;
                    c.dst = dst;
                    c.src = it->second.dev;
                    c.bytes = bytes;
                    copies.push_back(c);
                    return;
                }
                const uint64_t pinOff =
                        static_cast<uint64_t>(dst - packBase);
                std::memcpy(pin + pinOff, hostSlice, bytes);
                PackCopy c;
                c.dst = dst;
                c.src = pin + pinOff;
                c.bytes = bytes;
                c.srcOnHost = true;
                copies.push_back(c);
                // Keep a future hit for this slice if the cache budget allows.
                // The copy into the entry is issued after the H2D that fills
                // the packed destination, so it is never used before it is
                // valid.
                if (streamCacheBytes_ + bytes <= streamCacheBudget_ &&
                    qwen4SliceCacheHasRoom(bytes)) {
                    void *dev = nullptr;
                    if (cudaMalloc(&dev, bytes) == cudaSuccess) {
                        StreamCacheEntry ent;
                        ent.dev = dev;
                        ent.bytes = bytes;
                        ent.lastUse = ++streamClock_;
                        auto ins = streamCache_.emplace(key, std::move(ent));
                        if (ins.second) {
                            streamCacheBytes_ += bytes;
                            copies.back().cacheDest = &ins.first->second;
                        } else {
                            cudaFree(dev);
                        }
                    }
                }
            };
            for (uint32_t r = 0; r < K; ++r) {
                const uint32_t e = expertIds[r];
                stageSlice(gateW + static_cast<uint64_t>(e) * gSliceBytes,
                           gateType, ff, keyCols.gate,
                           packBase + static_cast<uint64_t>(r) * gSliceBytes,
                           gSliceBytes);
                stageSlice(upW + static_cast<uint64_t>(e) * uSliceBytes, upType,
                           ff, keyCols.up,
                           packBase + gatePack +
                                   static_cast<uint64_t>(r) * uSliceBytes,
                           uSliceBytes);
                stageSlice(downW + static_cast<uint64_t>(e) * dSliceBytes,
                           downType, hidden, keyCols.down,
                           packBase + gatePack + upPack +
                                   static_cast<uint64_t>(r) * dSliceBytes,
                           dSliceBytes);
            }
            for (const auto &c: copies) {
                cudaMemcpyKind kind =
                        c.srcOnHost ? cudaMemcpyHostToDevice
                                    : cudaMemcpyDeviceToDevice;
                cudaError_t ce = cudaMemcpyAsync(c.dst, c.src, c.bytes, kind,
                                                 g_stream);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: pack copy: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
            }
            for (const auto &c: copies) {
                if (c.cacheDest == nullptr) continue;
                cudaError_t ce = cudaMemcpyAsync(c.cacheDest->dev, c.dst,
                                                 c.bytes,
                                                 cudaMemcpyDeviceToDevice,
                                                 g_stream);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: pack cache: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
            }
        } else if (useDevIds) {
            // The host does not know the selected ids, so no slice can be
            // staged here.  The batched prefill warms every full matrix with
            // the same cache key, allowing the graph/token path to skip the
            // host round trip; an unwarmed cache falls back to the host route.
            auto allSlicesValid = [](const StreamCacheEntry *ent,
                                     uint32_t totalRows,
                                     uint32_t sliceRows) -> bool {
                if (ent == nullptr || sliceRows == 0 ||
                    (totalRows % sliceRows) != 0u) {
                    return false;
                }
                const uint32_t slices = totalRows / sliceRows;
                if (ent->valid.size() < (slices + 63u) / 64u) {
                    return false;
                }
                for (uint32_t s = 0; s < slices; ++s) {
                    if (!(ent->valid[s >> 6u] & (1ull << (s & 63u)))) {
                        return false;
                    }
                }
                return true;
            };
            if (!allSlicesValid(gEnt, gateRows, ff) ||
                !allSlicesValid(uEnt, upRows, ff) ||
                !allSlicesValid(dEnt, downRows, hidden)) {
                errMsg = "qwen4MoeDecode: expert slices not resident";
                return false;
            }
        } else {
            for (uint32_t r = 0; r < K; ++r) {
                const uint32_t e = expertIds[r];
                if (!(gEnt->valid[e >> 6u] & (1ull << (e & 63u)))) {
                    missG[r] = 1;
                    missBytes += gSliceBytes;
                }
                if (!(uEnt->valid[e >> 6u] & (1ull << (e & 63u)))) {
                    missU[r] = 1;
                    missBytes += uSliceBytes;
                }
                if (!(dEnt->valid[e >> 6u] & (1ull << (e & 63u)))) {
                    missD[r] = 1;
                    missBytes += dSliceBytes;
                }
            }
        }
        if (!packed && missBytes > 0) {
            if (streamPinWCap_ < missBytes) {
                if (streamPinW_) cudaFreeHost(streamPinW_);
                streamPinW_ = nullptr;
                streamPinWCap_ = 0;
                cudaError_t ce = cudaHostAlloc(&streamPinW_, missBytes,
                                               cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: cudaHostAlloc: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamPinWCap_ = missBytes;
            }
            uint8_t *pin = static_cast<uint8_t *>(streamPinW_);
            uint64_t off = 0;
            for (uint32_t r = 0; r < K; ++r) {
                if (missG[r]) {
                    const uint32_t e = expertIds[r];
                    std::memcpy(pin + off,
                                gateW + static_cast<uint64_t>(e) * ff *
                                                gateRowBytes,
                                gSliceBytes);
                    off += gSliceBytes;
                }
            }
            for (uint32_t r = 0; r < K; ++r) {
                if (missU[r]) {
                    const uint32_t e = expertIds[r];
                    std::memcpy(pin + off,
                                upW + static_cast<uint64_t>(e) * ff *
                                                upRowBytes,
                                uSliceBytes);
                    off += uSliceBytes;
                }
            }
            for (uint32_t r = 0; r < K; ++r) {
                if (missD[r]) {
                    const uint32_t e = expertIds[r];
                    std::memcpy(pin + off,
                                downW + static_cast<uint64_t>(e) * hidden *
                                                downRowBytes,
                                dSliceBytes);
                    off += dSliceBytes;
                }
            }
            off = 0;
            for (uint32_t r = 0; r < K; ++r) {
                if (missG[r]) {
                    const uint32_t e = expertIds[r];
                    uint8_t *dst = static_cast<uint8_t *>(gEnt->dev) +
                                   static_cast<uint64_t>(e) * gSliceBytes;
                    cudaError_t ce = cudaMemcpyAsync(
                            dst, pin + off, gSliceBytes,
                            cudaMemcpyHostToDevice, g_stream);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("qwen4MoeDecode: slice gate: ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    gEnt->valid[e >> 6u] |= (1ull << (e & 63u));
                    off += gSliceBytes;
                }
            }
            for (uint32_t r = 0; r < K; ++r) {
                if (missU[r]) {
                    const uint32_t e = expertIds[r];
                    uint8_t *dst = static_cast<uint8_t *>(uEnt->dev) +
                                   static_cast<uint64_t>(e) * uSliceBytes;
                    cudaError_t ce = cudaMemcpyAsync(
                            dst, pin + off, uSliceBytes,
                            cudaMemcpyHostToDevice, g_stream);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("qwen4MoeDecode: slice up: ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    uEnt->valid[e >> 6u] |= (1ull << (e & 63u));
                    off += uSliceBytes;
                }
            }
            for (uint32_t r = 0; r < K; ++r) {
                if (missD[r]) {
                    const uint32_t e = expertIds[r];
                    uint8_t *dst = static_cast<uint8_t *>(dEnt->dev) +
                                   static_cast<uint64_t>(e) * dSliceBytes;
                    cudaError_t ce = cudaMemcpyAsync(
                            dst, pin + off, dSliceBytes,
                            cudaMemcpyHostToDevice, g_stream);
                    if (ce != cudaSuccess) {
                        errMsg = std::string("qwen4MoeDecode: slice down: ") +
                                 cudaGetErrorString(ce);
                        return false;
                    }
                    dEnt->valid[e >> 6u] |= (1ull << (e & 63u));
                    off += dSliceBytes;
                }
            }
        }
        auto ensureDev = [&](float *&p, uint64_t &cap,
                             uint64_t need) -> bool {
            if (p != nullptr && cap >= need) return true;
            cudaStreamSynchronize(g_stream);
            if (p) cudaFree(p);
            p = nullptr;
            cap = 0;
            if (cudaMalloc(&p, need * sizeof(float)) != cudaSuccess) {
                p = nullptr;
                return false;
            }
            cap = need;
            return true;
        };
        const uint64_t kff = static_cast<uint64_t>(K) * ff;
        const uint64_t khid = static_cast<uint64_t>(K) * hidden;
        if (!ensureDev(q4DecGate_, q4DecGateCap_, kff) ||
            !ensureDev(q4DecUp_, q4DecUpCap_, kff) ||
            !ensureDev(q4DecAct_, q4DecActCap_, kff) ||
            !ensureDev(q4DecDown_, q4DecDownCap_, khid) ||
            !ensureDev(q4DecAcc_, q4DecAccCap_, hidden)) {
            errMsg = "qwen4MoeDecode: scratch cudaMalloc failed";
            return false;
        }
        if (hostOut != nullptr && q4DecAccPinCap_ < hidden) {
            if (q4DecAccPin_) cudaFreeHost(q4DecAccPin_);
            q4DecAccPin_ = nullptr;
            q4DecAccPinCap_ = 0;
            cudaError_t ce = cudaHostAlloc(
                    &q4DecAccPin_, hidden * sizeof(float),
                    cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeDecode: cudaHostAlloc(acc): ") +
                         cudaGetErrorString(ce);
                return false;
            }
            q4DecAccPinCap_ = hidden;
        }
        const uint64_t xBytes = static_cast<uint64_t>(cols) * sizeof(float);
        if (!useDevX) {
            if (streamPinXCap_ < xBytes) {
                if (streamPinX_) cudaFreeHost(streamPinX_);
                streamPinX_ = nullptr;
                streamPinXCap_ = 0;
                cudaError_t ce =
                        cudaHostAlloc(&streamPinX_, xBytes, cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: cudaHostAlloc(x): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamPinXCap_ = xBytes;
            }
            std::memcpy(streamPinX_, hostX, xBytes);
            if (streamXCap_ < xBytes) {
                if (streamX_) cudaFree(streamX_);
                streamX_ = nullptr;
                streamXCap_ = 0;
                cudaError_t ce = cudaMalloc(&streamX_, xBytes);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: cudaMalloc(x): ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamXCap_ = xBytes;
            }
        }
        const uint64_t idxBytes = static_cast<uint64_t>(K) * sizeof(int);
        if (!useDevIds) {
            if (streamRowIdxPinCap_ < idxBytes) {
                if (streamRowIdxPin_) cudaFreeHost(streamRowIdxPin_);
                streamRowIdxPin_ = nullptr;
                streamRowIdxPinCap_ = 0;
                cudaError_t ce = cudaHostAlloc(&streamRowIdxPin_, idxBytes,
                                               cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: rowIdx pin: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamRowIdxPinCap_ = idxBytes;
            }
            const void *idsHost =
                    packed ? static_cast<const void *>(rankIds.data())
                           : static_cast<const void *>(expertIds);
            std::memcpy(streamRowIdxPin_, idsHost, idxBytes);
            if (streamRowIdxCap_ < idxBytes) {
                if (streamRowIdxDev_) cudaFree(streamRowIdxDev_);
                streamRowIdxDev_ = nullptr;
                streamRowIdxCap_ = 0;
                cudaError_t ce = cudaMalloc(&streamRowIdxDev_, idxBytes);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: rowIdx cudaMalloc: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamRowIdxCap_ = idxBytes;
            }
        }
        const uint64_t wgtBytes = static_cast<uint64_t>(K) * sizeof(float);
        if (!useDevWgt) {
            if (streamMoeWgtPinCap_ < wgtBytes) {
                if (streamMoeWgtPin_) cudaFreeHost(streamMoeWgtPin_);
                streamMoeWgtPin_ = nullptr;
                streamMoeWgtPinCap_ = 0;
                cudaError_t ce = cudaHostAlloc(&streamMoeWgtPin_, wgtBytes,
                                               cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: wgt pin: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamMoeWgtPinCap_ = wgtBytes;
            }
            std::memcpy(streamMoeWgtPin_, expertWeights, wgtBytes);
            if (streamMoeWgtCap_ < wgtBytes) {
                if (streamMoeWgtDev_) cudaFree(streamMoeWgtDev_);
                streamMoeWgtDev_ = nullptr;
                streamMoeWgtCap_ = 0;
                cudaError_t ce = cudaMalloc(&streamMoeWgtDev_, wgtBytes);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeDecode: wgt cudaMalloc: ") +
                             cudaGetErrorString(ce);
                    return false;
                }
                streamMoeWgtCap_ = wgtBytes;
            }
        }
        const uint32_t gateBs = ggmlBlockSize(gateType);
        const uint64_t blocksGate =
                (static_cast<uint64_t>(cols) + gateBs - 1) / gateBs;
        const uint32_t ffPadded = (ff + 511u) & ~511u;
        const uint64_t qNeedDown =
                static_cast<uint64_t>(K) * (ffPadded / 32u) * 36ull;
        const uint64_t qNeedUp =
                static_cast<uint64_t>(blocksGate) * kQ8K_STRIDE;
        const uint64_t qNeed = std::max(qNeedDown, qNeedUp);
        if (streamQ81Cap_ < qNeed) {
            if (streamQ81_) cudaFree(streamQ81_);
            streamQ81_ = nullptr;
            streamQ81Cap_ = 0;
            cudaError_t ce = cudaMalloc(&streamQ81_, qNeed);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeDecode: q scratch: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            streamQ81Cap_ = qNeed;
        }
        cudaError_t ce = cudaSuccess;
        if (!useDevX) {
            ce = cudaMemcpyAsync(streamX_, streamPinX_, xBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        }
        if (ce == cudaSuccess && !useDevIds) {
            ce = cudaMemcpyAsync(streamRowIdxDev_, streamRowIdxPin_, idxBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        }
        if (ce == cudaSuccess && !useDevWgt) {
            ce = cudaMemcpyAsync(streamMoeWgtDev_, streamMoeWgtPin_, wgtBytes,
                                 cudaMemcpyHostToDevice, g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeDecode: upload: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        const float *xDev = useDevX ? devX
                                    : static_cast<const float *>(streamX_);
        const int *idsDev = useDevIds ? devExpertIds : streamRowIdxDev_;
        const float *wgtDev = useDevWgt ? devExpertWeights : streamMoeWgtDev_;
        float *outDev = useDevOut ? devOut : q4DecAcc_;
        const bool profGpu =
                std::getenv("TINYCODER_QWEN4_GPU_PROF") != nullptr;
        cudaEvent_t profEv0 = nullptr, profEv1 = nullptr;
        if (profGpu) {
            cudaEventCreate(&profEv0);
            cudaEventCreate(&profEv1);
            cudaEventRecord(profEv0, g_stream);
        }
        const uint32_t qStrideUp =
                static_cast<uint32_t>(blocksGate * kQ8K_STRIDE);
        dim3 qGrid(static_cast<uint32_t>(blocksGate), 1);
        kQuantizeQ8K_Batch<<<qGrid, 256, 0, g_stream>>>(
                xDev, static_cast<uint8_t *>(streamQ81_),
                static_cast<uint32_t>(cols), 1u, qStrideUp);
        dim3 rowBlock(32, 8);
        dim3 rowGrid(static_cast<uint32_t>((kff + 31ull) / 32ull));
        kQwen4ExpertRowsQ8K4W<kTypeIQ4XS><<<rowGrid, rowBlock, 0, g_stream>>>(
                static_cast<const uint8_t *>(gEnt->dev),
                static_cast<const uint8_t *>(streamQ81_), idsDev, q4DecGate_,
                static_cast<uint32_t>(kff), ff,
                static_cast<uint32_t>(blocksGate), gateRowBytes, 0u);
        kQwen4ExpertRowsQ8K4W<kTypeIQ4XS><<<rowGrid, rowBlock, 0, g_stream>>>(
                static_cast<const uint8_t *>(uEnt->dev),
                static_cast<const uint8_t *>(streamQ81_), idsDev, q4DecUp_,
                static_cast<uint32_t>(kff), ff,
                static_cast<uint32_t>(blocksGate), upRowBytes, 0u);
        const uint32_t swigluBlocks =
                static_cast<uint32_t>((kff + 255ull) / 256ull);
        kQwen4DecodeSwiGlu<<<swigluBlocks, 256, 0, g_stream>>>(
                q4DecGate_, q4DecUp_, q4DecAct_,
                static_cast<uint32_t>(kff));
        gemvLaunchQuantizeQ8F32(
                q4DecAct_, streamQ81_, static_cast<int>(ff),
                static_cast<int>(ffPadded), static_cast<int>(K),
                reinterpret_cast<void *>(g_stream));
        gemvLaunchExpertQ4K(
                dEnt->dev, streamQ81_, q4DecDown_, static_cast<int>(ff),
                static_cast<int>(khid), static_cast<int>(ffPadded / 32u),
                idsDev, static_cast<int>(hidden),
                reinterpret_cast<void *>(g_stream));
        const uint32_t accBlocks = (hidden + 255u) / 256u;
        kQwen4DecodeWeightedSum<<<accBlocks, 256, 0, g_stream>>>(
                q4DecDown_, wgtDev, outDev, K, hidden);
        if (profGpu) {
            cudaEventRecord(profEv1, g_stream);
            cudaEventSynchronize(profEv1);
            float pms = 0.0f;
            cudaEventElapsedTime(&pms, profEv0, profEv1);
            qwen4MoeDecodeGpuMs_ += static_cast<double>(pms);
            cudaEventDestroy(profEv0);
            cudaEventDestroy(profEv1);
        }
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            errMsg = std::string("qwen4MoeDecode: launch: ") +
                     cudaGetErrorString(le);
            return false;
        }
        if (hostOut != nullptr) {
            ce = cudaMemcpyAsync(q4DecAccPin_, outDev,
                                 hidden * sizeof(float), cudaMemcpyDeviceToHost,
                                 g_stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeDecode: download: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            std::memcpy(hostOut, q4DecAccPin_, hidden * sizeof(float));
        }
        return true;
    }

    bool GPUModel::qwen4MoeDecodeDev(
            uint32_t gateType, const uint8_t *gateW, uint32_t gateRowBytes,
            uint32_t gateRows, uint32_t upType, const uint8_t *upW,
            uint32_t upRowBytes, uint32_t upRows, uint32_t downType,
            const uint8_t *downW, uint32_t downRowBytes, uint32_t downRows,
            uint32_t cols, uint32_t ff, uint32_t hidden,
            const int32_t *devExpertIds, uint32_t K,
            const float *devExpertWeights, const float *devX,
            std::string &errMsg) {
        if (devExpertIds == nullptr || devExpertWeights == nullptr ||
            devX == nullptr) {
            errMsg = "qwen4MoeDecodeDev: null device buffer";
            return false;
        }
        if (!qwen4MoeAccReset(1u, hidden, errMsg)) return false;
        return qwen4MoeDecode(
                gateType, gateW, gateRowBytes, gateRows, upType, upW,
                upRowBytes, upRows, downType, downW, downRowBytes, downRows,
                cols, ff, hidden, nullptr, K, nullptr, nullptr, nullptr, errMsg,
                devX, static_cast<float *>(moeAccDev_), devExpertIds,
                devExpertWeights);
    }

    bool GPUModel::qwen4MoeDecodeDevReady(
            uint32_t gateType, const uint8_t *gateW, uint32_t gateRowBytes,
            uint32_t gateRows, uint32_t upType, const uint8_t *upW,
            uint32_t upRowBytes, uint32_t upRows, uint32_t downType,
            const uint8_t *downW, uint32_t downRowBytes, uint32_t downRows,
            uint32_t cols, uint32_t ff, uint32_t hidden,
            std::string &errMsg) {
        if (gateType != kTypeIQ4XS || upType != kTypeIQ4XS ||
            downType != kTypeQ4K || gateW == nullptr || upW == nullptr ||
            downW == nullptr || ff == 0u || hidden == 0u || cols != hidden ||
            (cols % 256u) != 0u || (ff % 256u) != 0u || gateRowBytes == 0u ||
            upRowBytes == 0u || downRowBytes == 0u ||
            (gateRows % ff) != 0u || (upRows % ff) != 0u ||
            (downRows % hidden) != 0u) {
            errMsg = "qwen4MoeDecodeDevReady: unsupported shape or type";
            return false;
        }
        auto resident = [&](const uint8_t *hostW, uint32_t type,
                            uint32_t rows, uint32_t rowBytes,
                            uint32_t sliceRows, uint32_t keyCols) -> bool {
            const uint64_t fullBytes =
                    static_cast<uint64_t>(rows) * rowBytes;
            const uint64_t key =
                    streamCacheKey(hostW, type, 0u, rows, keyCols);
            auto it = streamCache_.find(key);
            if (it == streamCache_.end() || it->second.bytes < fullBytes) {
                return false;
            }
            const uint32_t slices = rows / sliceRows;
            if (it->second.valid.size() < (slices + 63u) / 64u) {
                return false;
            }
            for (uint32_t s = 0; s < slices; ++s) {
                if (!(it->second.valid[s >> 6u] & (1ull << (s & 63u)))) {
                    return false;
                }
            }
            return true;
        };
        const Qwen4MoeCacheKeyCols keyCols = qwen4MoeCacheKeyCols(cols, ff);
        if (!resident(gateW, gateType, gateRows, gateRowBytes, ff,
                      keyCols.gate) ||
            !resident(upW, upType, upRows, upRowBytes, ff, keyCols.up) ||
            !resident(downW, downType, downRows, downRowBytes, hidden,
                      keyCols.down)) {
            errMsg = "qwen4MoeDecodeDevReady: expert slices not resident";
            return false;
        }
        return true;
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
