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

#include "SIMDMatMulVec.hpp"
#include "GGMLDequantize.hpp"
#include "SIMDMatMulVecInternal.hpp"
#include "SIMDMatMulVecScalar.hpp"

#include <atomic>
#include <cmath>
#include <mutex>
#include <utility>
#include <cstdint>
#include <cstring>
#include <limits>

// Runtime ISA detection (scalar on non-x86).
#include "CpuFeatures.hpp"

// ============================================================================
// Runtime dispatch — selects the best implementation once and caches it.
// ============================================================================

namespace tinycoder {

    using simd_scalar::accumulateFMA_Scalar;
    using simd_scalar::add_Scalar;
    using simd_scalar::dotProductFMA_F16_Scalar;
    using simd_scalar::dotProductFMA_Scalar;
    using simd_scalar::dotProductQ2_K_PrePacked_Q8_Scalar;
    using simd_scalar::dotProductQ2_K_PrePacked_Scalar;
    using simd_scalar::dotProductQ2_K_Scalar;
    using simd_scalar::dotProductQ8K_Q8K_Scalar;
    using simd_scalar::rmsNorm_Scalar;
    using simd_scalar::scale_Scalar;
    using simd_scalar::scaledAdd_Scalar;
    using simd_scalar::silu_Scalar;
    using simd_scalar::softmax_Scalar;
    using simd_scalar::swiGLU_Scalar;

    // ---- accumulateFMA ----
    void accumulateFMA(float *local, const float *blockOut, float alpha,
                       uint32_t n) {
        static std::atomic<void (*)(float *, const float *, float, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::accumulateFMA_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::accumulateFMA_AVX2;
                    break;
#endif
                default:
                    impl = accumulateFMA_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(local, blockOut, alpha, n);
    }

    // ---- dotProductFMA ----
    float dotProductFMA(const float *hidden, const float *blockOut, uint32_t n) {
        static std::atomic<float (*)(const float *, const float *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::dotProductFMA_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::dotProductFMA_AVX2;
                    break;
#endif
                default:
                    impl = dotProductFMA_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        return impl(hidden, blockOut, n);
    }

    // ---- dotProductFMA_F16 ----
    // Computes dot(hidden, W) where W is stored as FP16 (uint16_t).
    // Uses F16C _mm256_cvtph_ps for on-the-fly FP16->FP32 conversion.
    float dotProductFMA_F16(const float *hidden, const uint16_t *W_f16, uint32_t n) {
        static std::atomic<float (*)(const float *, const uint16_t *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::dotProductFMA_F16_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::dotProductFMA_F16_AVX2;
                    break;
#endif
                default:
                    impl = dotProductFMA_F16_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        return impl(hidden, W_f16, n);
    }

    // ---- dotProductFMA_F16_get ----
    // Resolves the SIMD implementation pointer once and returns it, so callers
    // in tight inner loops can hoist the dispatch out of the loop (P3).
    float (*dotProductFMA_F16_get())(const float *, const uint16_t *, uint32_t) {
        static std::atomic<float (*)(const float *, const uint16_t *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::dotProductFMA_F16_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::dotProductFMA_F16_AVX2;
                    break;
#endif
                default:
                    impl = dotProductFMA_F16_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        return impl;
    }

    // ---- rmsNormSIMD ----
    void rmsNormSIMD(const float *x, float *out, const float *weight,
                     uint32_t n, float eps) {
        static std::atomic<void (*)(const float *, float *, const float *, uint32_t, float)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::rmsNorm_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::rmsNorm_AVX2;
                    break;
#endif
                default:
                    impl = rmsNorm_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(x, out, weight, n, eps);
    }

    // ---- softmaxSIMD ----
    void softmaxSIMD(float *x, uint32_t n) {
        static std::atomic<void (*)(float *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::softmax_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::softmax_AVX2;
                    break;
#endif
                default:
                    impl = softmax_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(x, n);
    }

    // ---- siluSIMD ----
    void siluSIMD(float *x, uint32_t n) {
        static std::atomic<void (*)(float *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::silu_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::silu_AVX2;
                    break;
#endif
                default:
                    impl = silu_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(x, n);
    }

    // ---- swiGLUSIMD ----
    void swiGLUSIMD(float *x, const float *y, uint32_t n) {
        static std::atomic<void (*)(float *, const float *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::swiGLU_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::swiGLU_AVX2;
                    break;
#endif
                default:
                    impl = swiGLU_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(x, y, n);
    }

    // ---- addSIMD ----
    void addSIMD(float *x, const float *y, uint32_t n) {
        static std::atomic<void (*)(float *, const float *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::add_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::add_AVX2;
                    break;
#endif
                default:
                    impl = add_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(x, y, n);
    }

    bool matMulVecGroupedBatch_SIMD(uint32_t type, const uint8_t *W,
                                    const float *X, uint32_t nGroups,
                                    uint32_t rowsPer, uint32_t cols,
                                    uint32_t nTokens, float *out) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            return simd::matMulVecGroupedBatch_AVX2(type, W, X, nGroups, rowsPer,
                                                    cols, nTokens, out);
        }
#endif
        (void) type;
        (void) W;
        (void) X;
        (void) nGroups;
        (void) rowsPer;
        (void) cols;
        (void) nTokens;
        (void) out;
        return false;
    }

    bool matMulVecQ8_0Row_SIMD(const uint8_t *W, const float *x, uint32_t rows,
                               uint32_t cols, float *out) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            return simd::matMulVecQ8_0Row_AVX2(W, x, rows, cols, out);
        }
#endif
        (void) W;
        (void) x;
        (void) rows;
        (void) cols;
        (void) out;
        return false;
    }

    // ---- geluSIMD ----
    void geluInPlace_Scalar(float *x, uint32_t n) {
        constexpr float sqrt2OverPi = 0.7978845608028654f;
        for (uint32_t i = 0; i < n; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v *
                   (1.0f + std::tanh(sqrt2OverPi *
                                     (v + 0.044715f * v * v * v)));
        }
    }

    void geluSIMD(float *x, uint32_t n) {
        static std::atomic<void (*)(float *, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX512:
                case SimdLevel::AVX2:
                    impl = simd::gelu_AVX2;
                    break;
#endif
                default:
                    impl = geluInPlace_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(x, n);
    }

    // ---- scaledAddSIMD ----
    void scaledAddSIMD(float *y, const float *x, float a, uint32_t n) {
        static std::atomic<void (*)(float *, const float *, float, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX512:
                case SimdLevel::AVX2:
                    impl = simd::scaledAdd_AVX2;
                    break;
#endif
                default:
                    impl = scaledAdd_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(y, x, a, n);
    }

    // ---- scaleSIMD ----
    void scaleSIMD(float *x, float alpha, uint32_t n) {
        static std::atomic<void (*)(float *, float, uint32_t)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::scale_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::scale_AVX2;
                    break;
#endif
                default:
                    impl = scale_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        impl(x, alpha, n);
    }

    void roundToF16InPlaceSIMD(float *x, uint32_t n) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::roundToF16_AVX2(x, n);
            return;
        }
#endif
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = GGMLDequantize::halfToFloat(GGMLDequantize::floatToHalf(x[i]));
        }
    }

    void roundToF16TruncInPlaceSIMD(float *x, uint32_t n) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::roundToF16Trunc_AVX2(x, n);
            return;
        }
#endif
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = GGMLDequantize::halfToFloat(GGMLDequantize::floatToHalf(x[i]));
        }
    }

    // Scalar round-to-nearest-even float -> half (the F16C path is the same
    // conversion; this keeps non-AVX2 hosts consistent with it).
    static uint16_t floatToHalfNearestScalar(float f) {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(x));
        const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
        x &= 0x7fffffffu;
        if (((x >> 23) & 0xffu) == 0xffu) {
            if ((x & 0x7fffffu) != 0)
                return static_cast<uint16_t>(sign | 0x7e00u);
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
        if (x >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);
        if (x < 0x38800000u) {
            const long q = std::lrint(std::fabs(std::ldexp(
                    static_cast<double>(f), 24)));
            if (q >= 1024) return static_cast<uint16_t>(sign | (1u << 10));
            return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
        }
        const uint32_t mant = x & 0x7fffffu;
        uint32_t m10 = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u) != 0)) ++m10;
        uint32_t e = ((x >> 23) & 0xffu) - 127u + 15u;
        if (m10 == 0x400u) {
            m10 = 0;
            ++e;
        }
        if (e >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (e << 10) | m10);
    }

    void roundToF16StoreSIMD(uint16_t *dst, const float *src, uint32_t n) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::roundToF16Store_AVX2(dst, src, n);
            return;
        }
#endif
        for (uint32_t i = 0; i < n; ++i)
            dst[i] = floatToHalfNearestScalar(src[i]);
    }

    void mlaScoresSIMD(const float *q, const uint16_t *cache, uint32_t kRow,
                       uint32_t nPos, float scale, float *out) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::mlaScores_AVX2(q, cache, kRow, nPos, scale, out);
            return;
        }
#endif
        for (uint32_t j = 0; j < nPos; ++j) {
            const uint16_t *kr = cache + static_cast<size_t>(j) * kRow;
            float acc = 0.0f;
            for (uint32_t d = 0; d < kRow; ++d)
                acc += q[d] * GGMLDequantize::halfToFloat(kr[d]);
            out[j] = acc * scale;
        }
    }

    void mlaScores4SIMD(const float *const q[4], const uint16_t *cache,
                        uint32_t kRow, uint32_t nPos, float scale,
                        float *const out[4]) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::mlaScores4_AVX2(q, cache, kRow, nPos, scale, out);
            return;
        }
#endif
        for (uint32_t h = 0; h < 4; ++h)
            for (uint32_t j = 0; j < nPos; ++j) {
                const uint16_t *kr = cache + static_cast<size_t>(j) * kRow;
                float acc = 0.0f;
                for (uint32_t d = 0; d < kRow; ++d)
                    acc += q[h][d] * GGMLDequantize::halfToFloat(kr[d]);
                out[h][j] = acc * scale;
            }
    }

    void mlaWeightedSumSIMD(const float *w, const uint16_t *cache, uint32_t lora,
                            uint32_t kRow, uint32_t nPos, float *v) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::mlaWeightedSum_AVX2(w, cache, lora, kRow, nPos, v);
            return;
        }
#endif
        std::fill(v, v + lora, 0.0f);
        for (uint32_t j = 0; j < nPos; ++j)
            for (uint32_t d = 0; d < lora; ++d)
                v[d] += w[j] * GGMLDequantize::halfToFloat(
                                       cache[static_cast<size_t>(j) * kRow + d]);
    }

    void mlaWeightedSum4SIMD(const float *const w[4], const uint16_t *cache,
                             uint32_t lora, uint32_t kRow, uint32_t nPos,
                             float *const v[4]) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::mlaWeightedSum4_AVX2(w, cache, lora, kRow, nPos, v);
            return;
        }
#endif
        for (uint32_t h = 0; h < 4; ++h)
            std::fill(v[h], v[h] + lora, 0.0f);
        for (uint32_t h = 0; h < 4; ++h)
            for (uint32_t j = 0; j < nPos; ++j)
                for (uint32_t d = 0; d < lora; ++d)
                    v[h][d] += w[h][j] *
                               GGMLDequantize::halfToFloat(
                                       cache[static_cast<size_t>(j) * kRow + d]);
    }

    void mlaSoftmaxWeightsSIMD(float *scores, uint32_t nPos, bool roundF16) {
        static std::atomic<int> s_level{-1};
        int level = s_level.load(std::memory_order_acquire);
        if (level < 0) {
            level = static_cast<int>(tinycoder::cpu::maxSimdLevel());
            s_level.store(level, std::memory_order_release);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (level >= static_cast<int>(tinycoder::cpu::SimdLevel::AVX2)) {
            simd::mlaSoftmaxWeights_AVX2(scores, nPos, roundF16);
            return;
        }
#endif
        if (nPos == 0) return;
        float mx = scores[0];
        for (uint32_t j = 1; j < nPos; ++j)
            if (scores[j] > mx) mx = scores[j];
        float sum = 0.0f;
        for (uint32_t j = 0; j < nPos; ++j) {
            scores[j] = std::exp(scores[j] - mx);
            sum += scores[j];
        }
        const float invSum = 1.0f / sum;
        for (uint32_t j = 0; j < nPos; ++j) {
            float w = scores[j] * invSum;
            if (roundF16)
                w = GGMLDequantize::halfToFloat(
                            GGMLDequantize::floatToHalf(w)) *
                    sum;
            scores[j] = w * invSum;
        }
    }

    // ---- dotProductQ2_K_SIMD ----
    float dotProductQ2_K_SIMD(const uint8_t *blockData, const float *x) {
        static std::atomic<float (*)(const uint8_t *, const float *)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::dotProductQ2_K_AVX2;
                    break;
#endif
                default:
                    impl = dotProductQ2_K_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        return impl(blockData, x);
    }

    // ---- dotProductQ2_K_get ----
    // Resolves the SIMD implementation pointer once and returns it, so callers
    // in tight inner loops (e.g. the native Q2_K LM head) can hoist the dispatch
    // out of the loop (P3).
    float (*dotProductQ2_K_get())(const uint8_t *, const float *) {
        static std::atomic<float (*)(const uint8_t *, const float *)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::dotProductQ2_K_AVX2;
                    break;
#endif
                default:
                    impl = dotProductQ2_K_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        return impl;
    }

    // ---- dotProductQ2_K_PrePacked_SIMD ----
    float dotProductQ2_K_PrePacked_SIMD(const uint8_t *prepackedBlock, const float *x) {
        static std::atomic<float (*)(const uint8_t *, const float *)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::dotProductQ2_K_AVX2_PrePacked;
                    break;
#endif
                default:
                    impl = dotProductQ2_K_PrePacked_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        return impl(prepackedBlock, x);
    }

    // ---- dotProductQ2_K_PrePacked_Q8_SIMD ----
    float dotProductQ2_K_PrePacked_Q8_SIMD(const uint8_t *prepackedBlock,
                                           const Q8KBlock *q8) {
        static std::atomic<float (*)(const uint8_t *, const Q8KBlock *)> s_impl{nullptr};
        auto impl = s_impl.load(std::memory_order_acquire);
        if (!impl) {
            using tinycoder::cpu::SimdLevel;
            SimdLevel level = tinycoder::cpu::maxSimdLevel();
            switch (level) {
#if defined(__AVX512F__) && defined(__FMA__)
                case SimdLevel::AVX512:
                    impl = simd::dotProductQ2_K_PrePacked_Q8_AVX512;
                    break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                case SimdLevel::AVX2:
                    impl = simd::dotProductQ2_K_PrePacked_Q8_AVX2;
                    break;
#endif
                default:
                    impl = dotProductQ2_K_PrePacked_Q8_Scalar;
                    break;
            }
            s_impl.store(impl, std::memory_order_release);
        }
        return impl(prepackedBlock, q8);
    }


}// namespace tinycoder
