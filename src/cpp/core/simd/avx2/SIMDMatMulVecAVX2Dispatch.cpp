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

#include "CpuFeatures.hpp"
#include "GGMLDequantize.hpp"
#include "SIMDMatMulVecInternal.hpp"
#include "ThreadPool.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>


// AVX2 kernels defined in the split kernel TUs; the wrappers below call them
// under the ISA guard, so these declarations are all this TU needs.
namespace tinycoder::simd {
    void matMulVecBatchNVFP4_AVX2(const uint8_t *W, const float *X,
                                  uint32_t seqLen, uint32_t rows, uint32_t cols,
                                  float *out);
    void matMulVecBatchQ2_0_AVX2(const uint8_t *W, const float *X,
                                 uint32_t seqLen, uint32_t rows, uint32_t cols,
                                 float *out);
    void matMulVecBatchIQ1S_AVX2(const uint8_t *W, const float *X,
                                 uint32_t seqLen, uint32_t rows, uint32_t cols,
                                 float *out);
    bool matMulVecBatchGrouped_AVX2(uint32_t type, const uint8_t *W,
                                    const float *X, uint32_t rowsPer,
                                    uint32_t cols, uint32_t nGroups,
                                    uint32_t xStride, float *out,
                                    const uint32_t *groupIdx);
    bool matMulVecBatchIQGeneric_SIMD(uint32_t type, const uint8_t *data,
                                      const float *x, uint32_t seqLen,
                                      uint32_t rows, uint32_t cols, float *out);
}// namespace tinycoder::simd

// ---------------------------------------------------------------------------
// Runtime-dispatch entry points for the Inkling-2-Mini block types.
//
// The wrappers live in THIS translation unit, outside the ISA guard, so they
// exist (and return false) when ENABLE_AVX2 is OFF -- exactly like the
// matMulVecBatch*_SIMD wrappers in SIMDMatMulVec.cpp, whose runtime level check
// they mirror. A false return makes QuantizedMatrix fall back to the scalar
// dequantize+dot path, so a non-AVX2 host still computes correct output.
//
// An AVX-512 build (ENABLE_AVX512=ON) compiles EVERY TU with -mavx512f (the
// shared CMake config's add_compile_options), so __AVX512F__ is defined here
// too; the wrappers then
// prefer the 16-wide kernels for direct callers as well (e.g. ModelMoE's batch
// prefill), not just for QuantizedMatrix's dispatch. In a non-AVX-512 build the
// guard is false, no AVX-512 symbol is referenced, and the AVX2 kernel runs.
// ---------------------------------------------------------------------------
#if defined(__AVX512F__) && defined(__FMA__)
namespace tinycoder::simd {
    void matMulVecBatchNVFP4_AVX512(const uint8_t *data, const float *x,
                                    uint32_t seqLen, uint32_t rows,
                                    uint32_t cols, float *out);
    void matMulVecBatchQ2_0_AVX512(const uint8_t *data, const float *x,
                                   uint32_t seqLen, uint32_t rows,
                                   uint32_t cols, float *out);
    void matMulVecBatchIQ1S_AVX512(const uint8_t *data, const float *x,
                                   uint32_t seqLen, uint32_t rows,
                                   uint32_t cols, float *out);
}// namespace tinycoder::simd
#endif

namespace tinycoder {

    bool matMulVecBatchIQGeneric_SIMD(uint32_t type, const uint8_t *data,
                                      const float *x, uint32_t seqLen,
                                      uint32_t rows, uint32_t cols, float *out) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
        if (level < static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            return false;
        }
#if defined(__AVX2__) && defined(__FMA__)
        return simd::matMulVecBatchIQGeneric_SIMD(type, data, x, seqLen, rows,
                                                  cols, out);
#else
        // Non-AVX2 build (aarch64, or ENABLE_AVX2=OFF): the kernel was not
        // compiled, so report "unavailable" and let the caller use the scalar
        // path.  Without this branch the reference above is a compile error.
        (void) type;
        (void) data;
        (void) x;
        (void) seqLen;
        (void) rows;
        (void) cols;
        (void) out;
        return false;
#endif
    }

    bool matMulVecBatchNVFP4_SIMD(const uint8_t *data, const float *x,
                                  uint32_t seqLen, uint32_t rows,
                                  uint32_t cols, float *out) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX512F__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX512)) {
            simd::matMulVecBatchNVFP4_AVX512(data, x, seqLen, rows, cols, out);
            return true;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::matMulVecBatchNVFP4_AVX2(data, x, seqLen, rows, cols, out);
            return true;
        }
#endif
        (void) data;
        (void) x;
        (void) seqLen;
        (void) rows;
        (void) cols;
        (void) out;
        return false;
    }

    bool matMulVecBatchQ2_0_SIMD(const uint8_t *data, const float *x,
                                 uint32_t seqLen, uint32_t rows,
                                 uint32_t cols, float *out) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX512F__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX512)) {
            simd::matMulVecBatchQ2_0_AVX512(data, x, seqLen, rows, cols, out);
            return true;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::matMulVecBatchQ2_0_AVX2(data, x, seqLen, rows, cols, out);
            return true;
        }
#endif
        (void) data;
        (void) x;
        (void) seqLen;
        (void) rows;
        (void) cols;
        (void) out;
        return false;
    }

    bool matMulVecBatchIQ1S_SIMD(const uint8_t *data, const float *x,
                                 uint32_t seqLen, uint32_t rows,
                                 uint32_t cols, float *out) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX512F__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX512)) {
            simd::matMulVecBatchIQ1S_AVX512(data, x, seqLen, rows, cols, out);
            return true;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::matMulVecBatchIQ1S_AVX2(data, x, seqLen, rows, cols, out);
            return true;
        }
#endif
        (void) data;
        (void) x;
        (void) seqLen;
        (void) rows;
        (void) cols;
        (void) out;
        return false;
    }


    bool matMulVecBatchGrouped_SIMD(uint32_t type, const uint8_t *W,
                                    const float *X, uint32_t rowsPer,
                                    uint32_t cols, uint32_t nGroups,
                                    uint32_t xStride, float *out,
                                    const uint32_t *groupIdx) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            return simd::matMulVecBatchGrouped_AVX2(type, W, X, rowsPer, cols,
                                                    nGroups, xStride, out,
                                                    groupIdx);
        }
#endif
        (void) type;
        (void) W;
        (void) X;
        (void) rowsPer;
        (void) cols;
        (void) nGroups;
        (void) xStride;
        (void) out;
        return false;
    }

}// namespace tinycoder
