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

#include "GGMLDequantize.hpp"
#include "Model.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "CpuFeatures.hpp"
#include "TinyArray.hpp"

namespace tinycoder {

    tinycoder::Array<float> QuantizedMatrix::matMulVec(const float *x) const {
        // Allocate result and delegate to the out-parameter version
        tinycoder::Array<float> result(tinycoder::Shape{rows});
        matMulVec(x, result.data());
        return result;
    }

    uint32_t ggmlTypeSize(uint32_t type);

    // AVX2 batch kernels for the Inkling-2-Mini block types. Defined in
    // SIMDMatMulVecAVX2.cpp (the only TU compiled with -mavx2 -mfma); each
    // wrapper does its own runtime AVX2 check and returns false on a host
    // without it, so the caller falls back to the scalar dequantize+dot path.
    bool matMulVecBatchNVFP4_SIMD(const uint8_t *data, const float *x,
                                  uint32_t seqLen, uint32_t rows,
                                  uint32_t cols, float *out);
    bool matMulVecBatchQ2_0_SIMD(const uint8_t *data, const float *x,
                                 uint32_t seqLen, uint32_t rows,
                                 uint32_t cols, float *out);
    // IQ1_S (256-weight blocks): AVX2/AVX-512 batch kernel for the 1-bit MoE
    // expert path. Same contract; returns false on a host without AVX2 so the
    // caller falls back to the scalar fused dot (which is fully supported).
    bool matMulVecBatchIQ1S_SIMD(const uint8_t *data, const float *x,
                                 uint32_t seqLen, uint32_t rows,
                                 uint32_t cols, float *out);
    // Generic 256-weight i-quant batch kernel (IQ2_XXS/XS/S, IQ3_XXS/S).
    bool matMulVecBatchIQGeneric_SIMD(uint32_t type, const uint8_t *data,
                                      const float *x, uint32_t seqLen,
                                      uint32_t rows, uint32_t cols, float *out);

    // AVX-512 variants for the same two types (SIMDMatMulVecAVX512.cpp). They
    // are compiled only when the AVX-512 TU is (-mavx512f), i.e. an
    // ENABLE_AVX512 build; this mirrors the existing Q4_K/Q6_K AVX-512 arms in
    // SIMDMatMulVec.cpp, which are guarded the same way because the shared
    // CMake config then adds -mavx512f to every TU, defining __AVX512F__. In a
    // non-AVX-512 build the guard is false and the dispatch below falls back to
    // the AVX2 wrapper.
#if defined(__AVX512F__) && defined(__FMA__)
    namespace simd {
        void matMulVecBatchNVFP4_AVX512(const uint8_t *data, const float *x,
                                        uint32_t seqLen, uint32_t rows,
                                        uint32_t cols, float *out);
        void matMulVecBatchQ2_0_AVX512(const uint8_t *data, const float *x,
                                       uint32_t seqLen, uint32_t rows,
                                       uint32_t cols, float *out);
    }// namespace simd

    // Runtime probe, cached after the first call. Compile-time AVX-512 support
    // is not enough: the binary may run on a host without it, in which case
    // executing a zmm kernel is a SIGILL. Any level below AVX512 uses the AVX2
    // kernel (AVX-512 CPUs are a superset of AVX2, and the AVX2 wrapper itself
    // checks for AVX2 at runtime).
    static bool hostHasAVX512() {
        static const bool ok =
                tinycoder::cpu::maxSimdLevel() >= tinycoder::cpu::SimdLevel::AVX512;
        return ok;
    }
#endif

    // Dispatch statistics (A/B diagnostics): count how many matMulVec calls
    // went through the SIMD batch kernels vs the scalar fallback, per quant
    // type. Printed once at process exit via std::atexit — zero runtime cost
    // (relaxed atomic increments).
    namespace {
        std::atomic<uint64_t> g_batchKernelCalls{0};
        std::atomic<uint64_t> g_scalarFallbackCalls{0};
        std::atomic<int> g_batchKernelTypes[64]{};
        struct BatchKernelStatsDumper {
            BatchKernelStatsDumper() {
                std::atexit([] {
                    if (g_batchKernelCalls.load() == 0 &&
                        g_scalarFallbackCalls.load() == 0)
                        return;
                    std::fprintf(stderr,
                                 "[TinyCoder] matMulVec dispatch: SIMD-batch=%llu "
                                 "scalar=%llu | per-type (type:calls) ",
                                 static_cast<unsigned long long>(
                                         g_batchKernelCalls.load()),
                                 static_cast<unsigned long long>(
                                         g_scalarFallbackCalls.load()));
                    for (int t = 0; t < 64; ++t) {
                        int c = g_batchKernelTypes[t].load();
                        if (c > 0)
                            std::fprintf(stderr, "[%d:%d] ", t, c);
                    }
                    std::fprintf(stderr, "\n");
                });
            }
        };
        inline BatchKernelStatsDumper g_batchKernelStatsDumper;
    }// namespace

    // Single-token (seqLen==1) dispatcher into the register-tiled AVX2 batch
    // GEMM kernels. These are the same kernels that give the LM head ~36
    // GFLOP/s (vs the scalar double-precision dotProductFused path at ~0.3
    // GFLOP/s) — the dominant qwen35 per-token cost was the scalar path.
    //
    // Contract: all kernels require cols % 256 == 0 (a whole number of K-quant
    // blocks), which holds for every real qwen2/qwen35 matrix (embedding 5120,
    // FFN intermediate 17408, headDim 128/256). Non-multiple cols fall back to
    // the scalar fused path below.
    static bool matMulVecBatchSIMD(uint32_t type, const uint8_t *data,
                                   const float *x, uint32_t seqLen, uint32_t rows,
                                   uint32_t cols, float *out) {
        // Q8_0 uses 32-wide blocks, so it only needs cols % 32 == 0 (its AVX2
        // kernel is defined over the smaller blocks); every other dispatched
        // quant type uses 256-wide K-quant blocks and needs cols % 256 == 0.
        if (type == GGML_TYPE_Q8_0) {
            if (cols == 0 || (cols & 31) != 0) {
                return false;
            }
            return matMulVecBatchQ8_0_SIMD(data, x, seqLen, rows, cols, out);
        }
        // F32 (the qwen35moe ROUTER ffnGateInpMoe is an F32 [expertCount x
        // hiddenSize] host matrix): the register-tiled AVX2 FMA kernel handles
        // ANY positive cols (vecGroups = cols/8 with a scalar tail), so no
        // 256-multiple alignment gate applies — only cols > 0.
        if (type == GGML_TYPE_F32) {
            if (cols == 0) {
                return false;
            }
            return matMulVecBatchF32_SIMD(
                    reinterpret_cast<const float *>(data), x, seqLen, rows, cols,
                    out);
        }
        // Inkling-2-Mini block types: NVFP4 and Q2_0 both use 64-element
        // blocks, so they need cols % 64 == 0 rather than the K-quant
        // cols % 256 == 0 gate below. The kernels decode each block with the
        // same GGMLDequantize block function the scalar path uses and dot in
        // 8-wide FMA; every (row, token) accumulates over blocks in ascending
        // order, so seqLen==1 and seqLen>1 are the same code path.
        if (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q2_0) {
            if (cols == 0 || (cols & 63) != 0) {
                return false;
            }
#if defined(__AVX512F__) && defined(__FMA__)
            // Prefer the 16-wide kernel when this build compiled it AND the
            // host can execute it; otherwise the AVX2 wrapper decides on its
            // own runtime check and may still return false for a scalar host.
            if (hostHasAVX512()) {
                if (type == GGML_TYPE_NVFP4) {
                    simd::matMulVecBatchNVFP4_AVX512(data, x, seqLen, rows, cols, out);
                } else {
                    simd::matMulVecBatchQ2_0_AVX512(data, x, seqLen, rows, cols, out);
                }
                return true;
            }
#endif
            return type == GGML_TYPE_NVFP4
                           ? matMulVecBatchNVFP4_SIMD(data, x, seqLen, rows, cols, out)
                           : matMulVecBatchQ2_0_SIMD(data, x, seqLen, rows, cols, out);
        }
        if (cols == 0 || (cols & 255) != 0) {
            return false;
        }
        // Each case dispatches to the register-tiled AVX2 batch kernel for that
        // quant type (see SIMDMatMulVecAVX2.cpp). All kernels require the
        // cols % 256 == 0 contract checked above. Q5_K needs its own kernel
        // (176 B/block: the high bit lives in a separate qh array, not in the
        // low nibbles), IQ4_XS its own (136 B/block with per-32 scale), and
        // IQ4_NL has 32-wide blocks (18 B/block) — none can share another
        // type's layout.
        switch (type) {
            case GGML_TYPE_Q6_K:
                return matMulVecBatchQ6K_SIMD(data, x, seqLen, rows, cols, out);
            case GGML_TYPE_Q5_K:
                // Q5_K yields exactly the same block size (256) and the same
                // scale/min extraction as Q4_K except the weights are 5-bit
                // (low 4 bits in qs, high bit in qh). Use a dedicated AVX2
                // kernel (see below); no generic fallback here.
                return matMulVecBatchQ5K_SIMD(data, x, seqLen, rows, cols, out);
            case GGML_TYPE_Q4_K:
                return matMulVecBatchQ4K_SIMD(data, x, seqLen, rows, cols, out);
            case GGML_TYPE_IQ4_XS:
                return matMulVecBatchIQ4XS_SIMD(data, x, seqLen, rows, cols, out);
            case GGML_TYPE_IQ4_NL:
                return matMulVecBatchIQ4NL_SIMD(data, x, seqLen, rows, cols, out);
            case GGML_TYPE_Q3_K:
                return matMulVecBatchQ3K_SIMD(data, x, seqLen, rows, cols, out);
            case GGML_TYPE_IQ1_S:
                return matMulVecBatchIQ1S_SIMD(data, x, seqLen, rows, cols, out);
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
                return matMulVecBatchIQGeneric_SIMD(type, data, x, seqLen, rows,
                                                    cols, out);
            case GGML_TYPE_Q8_K:
                return matMulVecBatchQ8K_SIMD(
                        reinterpret_cast<const Q8KBlock *>(data), x, seqLen, rows,
                        cols, out);
            default:
                return false;
        }
    }

    void QuantizedMatrix::matMulVec(const float *x, float *out) const {
        // Compute y = x * W where W is this quantized matrix.
        // W has dimensions (rows x cols) = (out_features x in_features), stored
        // row-major in GGUF format. x is a row vector of size cols (in_features).
        // y is a row vector of size rows (out_features).
        //
        // GGUF stores weight matrices as (out_features x in_features) row-major:
        //   W[j][i] = data[j * cols + i]
        // where j indexes output features and i indexes input features.
        //
        // The computation is: y_j = sum_i x[i] * W[j][i]  for j in [0, rows), i in
        // [0, cols)
        //
        // OPTIMIZATION: Instead of dequantizing the entire matrix to float and then
        // doing the dot product, we use a block-level fused dequantize-dot approach:
        // for each output row, we dequantize one block at a time and compute the
        // dot product directly. This avoids:
        //   1. Allocating a large float buffer for the full dequantized matrix
        //      (e.g., 13.76M elements = ~55 MB for ffnGate)
        //   2. The memory bandwidth bottleneck of writing/reading all those floats
        //   3. The overhead of copying into tinycoder::Array for the dot product
        //
        // For F32 matrices, we still use the CUDA/CPU path.

        // For F32 type (the qwen35moe ROUTER ffnGateInpMoe), the FAST path is the
        // register-tiled AVX2 FMA batch kernel (matMulVecBatchF32_AVX2): it
        // parallelizes the 256 output rows across the pool and accumulates each
        // row into four __m256 FMA chains.  This replaced the scalar fp64 loop
        // below (the dominant CPU cost of the hybrid GPU callback — ~16.6
        // ms/token decode, ~17.4 ms/token prefill).  TINYCODER_FORCE_SCALAR=1
        // (or a non-AVX2 host) keeps the exact fp64 reference below.
        //
        // Numerics: fp32 FMA vs fp64 accumulation produces tiny logit deltas.
        // The router output feeds ONLY the top-k EXPERT SELECTION (softmax +
        // partial_sort) and the GPU-vs-CPU parity tests use top-10 membership,
        // not bit-equality.  Every router call (pure-CPU, hybrid callback, batch
        // & single-token prefill) funnels through this same matMulVec, so
        // batch-vs-sequential and CPU-vs-hybrid parity hold BY CONSTRUCTION.
        if (type == GGML_TYPE_F32) {
            if (!forceScalarPath() &&
                matMulVecBatchSIMD(type, data.data(), x, 1, rows, cols, out)) {
                g_batchKernelCalls.fetch_add(1, std::memory_order_relaxed);
                if (type < 64)
                    g_batchKernelTypes[type].fetch_add(1, std::memory_order_relaxed);
                return;
            }
            g_scalarFallbackCalls.fetch_add(1, std::memory_order_relaxed);
            const float *W_f32 = reinterpret_cast<const float *>(data.data());
            // For F32, compute directly into out (avoiding the CUDA path's allocation)
            for (uint32_t j = 0; j < rows; ++j) {
                double dot = 0.0;
                for (uint32_t i = 0; i < cols; ++i) {
                    dot += static_cast<double>(x[i]) * W_f32[static_cast<size_t>(j) * cols + i];
                }
                out[j] = static_cast<float>(dot);
            }
            return;
        }

        // For quantized types, use block-level fused dequantize-dot
        // matMulVecFused computes y_j = sum_i x[i] * W[j][i]
        // where x has size cols, result has size rows

        // OPTIMIZATION: register-tiled AVX2 batch GEMM fast path (single token).
        // The LM head reaches ~36 GFLOP/s through these kernels while the
        // generic scalar dotProductFused path below crawls at ~0.3 GFLOP/s.
        // This is the dominant qwen35 per-token cost (FFN gate/up/down +
        // attention projections all call matMulVec with seqLen==1). All real
        // model matrices have cols % 256 == 0; non-multiple cols fall back.
        // TINYCODER_FORCE_SCALAR=1 bypasses the kernels to establish a scalar
        // correctness baseline (A/B the same generation between the SIMD batch
        // kernels and the reference dequantize+dot path).
        if (!forceScalarPath() &&
            matMulVecBatchSIMD(type, data.data(), x, 1, rows, cols, out)) {
            g_batchKernelCalls.fetch_add(1, std::memory_order_relaxed);
            if (type < 64)
                g_batchKernelTypes[type].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        g_scalarFallbackCalls.fetch_add(1, std::memory_order_relaxed);

        // OPTIMIZATION: Use pre-packed kernel for Q2_K matrices that have been
        // pre-packed at load time. The pre-packed format eliminates the 2-bit
        // extraction overhead in the SIMD kernel.
        if (type == GGML_TYPE_Q2_K && !prepackedData.empty()) {
            // quantize x to Q8_K (int8) once per matmul,
            // then use _mm256_maddubs_epi16 (32 int8×int8->int16 multiply-adds
            // per instruction) instead of float FMAs (8 per instruction).
            GGMLDequantize::matMulVecFusedQ2_K_PrePacked_Q8(prepackedData.data(), x, rows, cols, out);
            return;
        }

        // Use cache-blocked version for large matrices (rows > 256) to keep
        // the x vector in L1 cache. For small matrices, the non-blocked version
        // is fine and avoids the memset overhead.
        if (rows > 256) {
            GGMLDequantize::matMulVecFusedCacheBlocked(type, data.data(), x, rows, cols, out);
        } else {
            GGMLDequantize::matMulVecFused(type, data.data(), x, rows, cols, out);
        }
    }

    tinycoder::Array<float> QuantizedMatrix::matMulVecRows(const float *x, uint32_t rowStart, uint32_t numRows) const {
        // Allocate result and delegate to the out-parameter version
        tinycoder::Array<float> result(tinycoder::Shape{numRows});
        matMulVecRows(x, rowStart, numRows, result.data());
        return result;
    }

    void QuantizedMatrix::matMulVecFusedGateUp(const QuantizedMatrix &other,
                                               const float *x, float *gateOut,
                                               float *upOut,
                                               bool applySwish) const {
        // Compute gate = x * this^T and up = x * other^T in a single pass over x.
        // Both matrices must share the same dimensions and quantized type.
        if (rows != other.rows || cols != other.cols || type != other.type) {
            // Fallback: two separate matmuls
            matMulVec(x, gateOut);
            other.matMulVec(x, upOut);
            return;
        }

        if (GGMLDequantize::supportsQ8KDot(type)) {
            GGMLDequantize::matMulVecFusedQ8K(type, data.data(), x, rows, cols,
                                              gateOut);
            GGMLDequantize::matMulVecFusedQ8K(type, other.data.data(), x, rows,
                                              cols, upOut);
            if (applySwish) {
                for (uint32_t j = 0; j < rows; ++j) {
                    float g = gateOut[j];
                    gateOut[j] = (g / (1.0f + std::exp(-g))) * upOut[j];
                }
            }
            return;
        }

        // Fast path: fused Q2_K gate+up kernel over the COMPACT (raw) blocks.
        // The kernel unpacks the 2-bit quants on the fly (verified
        // index-identical to the prepacked expansion) and computes both dot
        // products per row, quantizing x to Q8_K once.
        if (!forceScalarPath() && type == GGML_TYPE_Q2_K && !data.empty() &&
            !other.data.empty()) {
            GGMLDequantize::matMulVecFusedGateUpQ2_K_Compact_Q8(
                    data.data(), other.data.data(), x, rows, cols,
                    gateOut, upOut, applySwish);
            return;
        }

        // Fallback fast path: pre-packed Q2_K gate+up fused kernel (same maths,
        // 3.3x larger weight read — used when the compact data is unavailable).
        if (!forceScalarPath() && type == GGML_TYPE_Q2_K && !prepackedData.empty() &&
            !other.prepackedData.empty()) {
            GGMLDequantize::matMulVecFusedGateUpQ2_K_PrePacked_Q8(
                    prepackedData.data(), other.prepackedData.data(), x, rows, cols,
                    gateOut, upOut);
            return;
        }

        // General fallback: two separate matmuls
        matMulVec(x, gateOut);
        other.matMulVec(x, upOut);

        // The Q2_K fast paths fuse the SwiGLU activation into their epilogues,
        // so the caller relies on this function to apply it consistently for
        // EVERY dispatch route.  The general fallback must therefore honour
        // applySwish too — otherwise single-token generation skips the
        // silu(gate)*up activation entirely for non-Q2_K quant types (Q5_0 /
        // Q8_0 / Q4_K / Q6_K), producing garbage logits and diverging from the
        // batched prefill path (which always applies it).
        if (applySwish) {
            for (uint32_t j = 0; j < rows; ++j) {
                float g = gateOut[j];
                gateOut[j] = (g / (1.0f + std::exp(-g))) * upOut[j];
            }
        }
    }

    void QuantizedMatrix::matMulVecRows(const float *x, uint32_t rowStart, uint32_t numRows, float *out) const {
        // Compute y = x * W for a contiguous range of rows [rowStart, rowStart + numRows).
        // W has dimensions (rows x cols) = (out_features x in_features), stored row-major.
        // This is used for expert sub-matrices in MoE architectures where multiple
        // experts are stored in a single QuantizedMatrix.
        //
        // The data layout is: expert 0 rows, expert 1 rows, ..., expert N-1 rows.
        // Each expert has expertFF rows (for gate/up) or hiddenSize rows (for down).
        //
        // We compute y_j = sum_i x[i] * W[rowStart + j][i] for j in [0, numRows)

        if (rowStart + numRows > rows) {
            std::cerr << "[TinyCoder] matMulVecRows: rowStart=" << rowStart
                      << " numRows=" << numRows << " exceeds rows=" << rows << std::endl;
            std::memset(out, 0, static_cast<size_t>(numRows) * sizeof(float));
            return;
        }

        if (type == GGML_TYPE_F32) {
            // Same register-tiled AVX2 FMA batch kernel as matMulVec's F32
            // path, applied to the contiguous row slice [rowStart,
            // rowStart + numRows).  The kernel's out layout is
            // out[s*rows + j] with seqLen==1, so it writes out[j] in place —
            // exactly the matMulVecRows format.  Handles any positive cols
            // (vecGroups = cols/8 + scalar tail), so unlike the K-quant batch
            // kernels there is no cols % 8 == 0 gate.  The fp64 scalar loop
            // below is the TINYCODER_FORCE_SCALAR / non-AVX2 reference.
            const float *W_f32 = reinterpret_cast<const float *>(data.data());
            const float *W_start = W_f32 + static_cast<size_t>(rowStart) * cols;
            if (!forceScalarPath() &&
                matMulVecBatchF32_SIMD(W_start, x, 1, numRows, cols, out)) {
                return;
            }
            for (uint32_t j = 0; j < numRows; ++j) {
                double dot = 0.0;
                for (uint32_t i = 0; i < cols; ++i) {
                    dot += static_cast<double>(x[i]) * W_start[static_cast<size_t>(j) * cols + i];
                }
                out[j] = static_cast<float>(dot);
            }
        } else if (type == GGML_TYPE_Q8_0 && !forceScalarPath() &&
                   (cols & 31) == 0) {
            // Q8_0 fast path: the AVX2 batch GEMV (32-wide blocks) covers an
            // arbitrary CONTIGUOUS row range — exactly the MoE expert slice
            // [rowStart, rowStart + numRows) — so the routed-expert matmuls
            // (the dominant qwen35moe decode cost) get the ~100x batch-kernel
            // speedup instead of the scalar ~0.3 GFLOP/s dotProductFused loop.
            // This is ALSO what restores multi-core parallelism: each expert's
            // 512-row matmul dispatches 64+ tiles across the pool, while the
            // previous per-row scalar loop ran entirely on one core (and the
            // hybrid callback's parallelFor2D(1,8) serial shortcut kept the 8
            // experts on the calling thread).
            uint32_t blockSize = ggmlBlockSize(type);
            uint32_t typeSize = ggmlTypeSize(type);
            uint64_t blocksPerRow = (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
            uint64_t bytesPerRow = blocksPerRow * typeSize;
            const uint8_t *rowData =
                    data.data() + static_cast<size_t>(rowStart) * bytesPerRow;
            if (matMulVecBatchSIMD(GGML_TYPE_Q8_0, rowData, x, 1, numRows, cols,
                                   out)) {
                g_batchKernelCalls.fetch_add(1, std::memory_order_relaxed);
                if (type < 64)
                    g_batchKernelTypes[type].fetch_add(1, std::memory_order_relaxed);
                return;
            }
            // Fall through to scalar if no AVX2 host.
            const uint8_t *rowDataScalar =
                    data.data() + static_cast<size_t>(rowStart) * bytesPerRow;
            for (uint32_t j = 0; j < numRows; ++j) {
                const uint8_t *rowPtr = rowDataScalar + j * bytesPerRow;
                double dot = 0.0;
                uint32_t remaining = cols;
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    uint32_t blockN = std::min(blockSize, remaining);
                    dot += static_cast<double>(
                            GGMLDequantize::dotProductFused(type,
                                                            rowPtr + b * typeSize,
                                                            x + b * blockSize,
                                                            blockN));
                    remaining -= blockN;
                }
                out[j] = static_cast<float>(dot);
            }
        } else if ((type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q2_0 ||
                    type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                    type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS ||
                    type == GGML_TYPE_IQ3_S) &&
                   !forceScalarPath() && cols != 0 &&
                   ((type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q2_0)
                            ? ((cols & 63) == 0)
                            : ((cols & 255) == 0))) {
            // Inkling-2-Mini expert slices: the 64-element-block AVX2 kernels
            // take a contiguous row range exactly like the Q8_0 arm above, so
            // the routed-expert matmuls get the batch kernel instead of the
            // scalar per-row loop. The wrapper returns false on a non-AVX2
            // host, in which case the scalar loop below still runs.
            uint32_t blockSize = ggmlBlockSize(type);
            uint32_t typeSize = ggmlTypeSize(type);
            uint64_t blocksPerRow = (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
            uint64_t bytesPerRow = blocksPerRow * typeSize;
            const uint8_t *rowData =
                    data.data() + static_cast<size_t>(rowStart) * bytesPerRow;
            if (matMulVecBatchSIMD(type, rowData, x, 1, numRows, cols, out)) {
                g_batchKernelCalls.fetch_add(1, std::memory_order_relaxed);
                if (type < 64)
                    g_batchKernelTypes[type].fetch_add(1, std::memory_order_relaxed);
                return;
            }
            for (uint32_t j = 0; j < numRows; ++j) {
                const uint8_t *rowPtr = rowData + j * bytesPerRow;
                double dot = 0.0;
                uint32_t remaining = cols;
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    uint32_t blockN = std::min(blockSize, remaining);
                    dot += static_cast<double>(
                            GGMLDequantize::dotProductFused(type,
                                                            rowPtr + b * typeSize,
                                                            x + b * blockSize,
                                                            blockN));
                    remaining -= blockN;
                }
                out[j] = static_cast<float>(dot);
            }
        } else if (type == GGML_TYPE_IQ1_S && !forceScalarPath() &&
                   cols != 0 && (cols & 255) == 0) {
            // 1-bit expert slices: same contiguous row range as the Q8_0 arm,
            // 256-element blocks. The wrapper prefers AVX-512 when the build
            // has it, else AVX2, else returns false for the scalar loop below.
            uint32_t blockSize = ggmlBlockSize(type);
            uint32_t typeSize = ggmlTypeSize(type);
            uint64_t blocksPerRow = (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
            uint64_t bytesPerRow = blocksPerRow * typeSize;
            const uint8_t *rowData =
                    data.data() + static_cast<size_t>(rowStart) * bytesPerRow;
            if (matMulVecBatchSIMD(type, rowData, x, 1, numRows, cols, out)) {
                g_batchKernelCalls.fetch_add(1, std::memory_order_relaxed);
                if (type < 64)
                    g_batchKernelTypes[type].fetch_add(1, std::memory_order_relaxed);
                return;
            }
            for (uint32_t j = 0; j < numRows; ++j) {
                const uint8_t *rowPtr = rowData + j * bytesPerRow;
                double dot = 0.0;
                uint32_t remaining = cols;
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    uint32_t blockN = std::min(blockSize, remaining);
                    dot += static_cast<double>(
                            GGMLDequantize::dotProductFused(type,
                                                            rowPtr + b * typeSize,
                                                            x + b * blockSize,
                                                            blockN));
                    remaining -= blockN;
                }
                out[j] = static_cast<float>(dot);
            }
        } else {
            // For quantized types, compute row by row using the fused quantized dot product.
            // This eliminates the float blockBuf[256] temporary and the extra memory pass.
            uint32_t blockSize = ggmlBlockSize(type);
            uint32_t typeSize = ggmlTypeSize(type);
            uint64_t blocksPerRow = (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
            uint64_t bytesPerRow = blocksPerRow * typeSize;
            const uint8_t *rowData = data.data() + static_cast<size_t>(rowStart) * bytesPerRow;

            for (uint32_t j = 0; j < numRows; ++j) {
                const uint8_t *rowPtr = rowData + j * bytesPerRow;
                double dot = 0.0;
                uint32_t remaining = cols;
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    uint32_t blockN = std::min(blockSize, remaining);
                    // Fused quantized dot product: dequantize and dot in one pass
                    dot += static_cast<double>(GGMLDequantize::dotProductFused(type, rowPtr + b * typeSize, x + b * blockSize, blockN));
                    remaining -= blockN;
                }
                out[j] = static_cast<float>(dot);
            }
        }
    }

    namespace detail {

        // Prefill/batch entry point for the register-tiled AVX2 int8 kernels.
        // Returns false when no vector kernel covers this (type, cols) pair or on a
        // host without AVX2, so the caller can keep its reference scalar path.
        bool quantizedMatMulVecBatchSIMD(uint32_t type, const uint8_t *data,
                                         const float *X, uint32_t seqLen,
                                         uint32_t rows, uint32_t cols, float *out) {
            if (rows == 0 || cols == 0 || seqLen == 0 || forceScalarPath()) {
                return false;
            }
            return matMulVecBatchSIMD(type, data, X, seqLen, rows, cols, out);
        }

        // Single-token GEMV over a raw GGUF slice (no QuantizedMatrix copy).  This
        // is the same kernel QuantizedMatrix::matMulVec uses, so a 3-D tensor's
        // per-expert / per-head slice costs one dot over the bytes in place instead
        // of a memcpy of the whole slice followed by the dot.
        void quantizedMatMulVecRaw(uint32_t type, const uint8_t *data, const float *x,
                                   uint32_t rows, uint32_t cols, float *out) {
            if (rows == 0 || cols == 0) {
                return;
            }
            if (!forceScalarPath() &&
                matMulVecBatchSIMD(type, data, x, 1, rows, cols, out)) {
                return;
            }
            if (rows > 256) {
                GGMLDequantize::matMulVecFusedCacheBlocked(type, data, x, rows, cols, out);
            } else {
                GGMLDequantize::matMulVecFused(type, data, x, rows, cols, out);
            }
        }

        void quantizedMatMulVecGrouped(uint32_t type, const uint8_t *W, const float *X,
                                       uint32_t rowsPer, uint32_t cols, uint32_t nGroups,
                                       uint32_t xStride, float *out,
                                       const uint32_t *groupIdx) {
            if (rowsPer == 0 || cols == 0 || nGroups == 0) {
                return;
            }
            if (!forceScalarPath() &&
                matMulVecBatchGrouped_SIMD(type, W, X, rowsPer, cols, nGroups, xStride,
                                           out, groupIdx)) {
                return;
            }
            // No grouped vector kernel: one raw GEMV per group.  Still avoids the
            // old scratch-matrix copy.
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            const uint64_t groupBytes =
                    ((static_cast<uint64_t>(rowsPer) * cols + bs - 1) / bs) * ts;
            for (uint32_t g = 0; g < nGroups; ++g) {
                const uint32_t ge = groupIdx ? groupIdx[g] : g;
                quantizedMatMulVecRaw(type, W + ge * groupBytes, X + g * xStride,
                                      rowsPer, cols, out + g * rowsPer);
            }
        }

    }// namespace detail

}// namespace tinycoder
