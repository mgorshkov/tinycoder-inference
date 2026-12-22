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

// ============================================================================
// AVX2 implementations of the SIMD mat-vec kernels.
//
// This translation unit is compiled with -mavx2 -mfma -mf16c (see CMakeLists.txt)
// so the AVX2/FMA/F16C intrinsics below are always available here. The kernels
// are declared in SIMDMatMulVecInternal.hpp and referenced by the runtime
// dispatch in SIMDMatMulVec.cpp.

#include "SIMDMatMulVecAVX2Common.hpp"

#if defined(__AVX2__) && defined(__FMA__)
namespace tinycoder::simd {

    void accumulateFMA_AVX2(float *local, const float *blockOut, float alpha,
                            uint32_t n) {
        __m256 alphaVec = _mm256_set1_ps(alpha);
        uint32_t j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 blockVec = _mm256_loadu_ps(blockOut + j);
            __m256 localVec = _mm256_loadu_ps(local + j);
            __m256 result = _mm256_fmadd_ps(alphaVec, blockVec, localVec);
            _mm256_storeu_ps(local + j, result);
        }
        for (; j < n; ++j) {
            local[j] += alpha * blockOut[j];
        }
    }

    float dotProductFMA_AVX2(const float *hidden, const float *blockOut,
                             uint32_t n) {
        __m256 sumVec = _mm256_setzero_ps();
        uint32_t j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 hVec = _mm256_loadu_ps(hidden + j);
            __m256 bVec = _mm256_loadu_ps(blockOut + j);
            sumVec = _mm256_fmadd_ps(hVec, bVec, sumVec);
        }
        __m128 hi = _mm256_extractf128_ps(sumVec, 1);
        __m128 lo = _mm256_castps256_ps128(sumVec);
        __m128 sum128 = _mm_add_ps(lo, hi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        float result = _mm_cvtss_f32(sum128);
        for (; j < n; ++j) {
            result += hidden[j] * blockOut[j];
        }
        return result;
    }

    // Round a float vector to fp16 and back with F16C (one instruction per 8),
    // the same operation the MLA head loop performed with a scalar
    // floatToHalf/halfToFloat per element (~7.7M conversions per prefill).
    void roundToF16_AVX2(float *x, uint32_t n) {
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m128i h = _mm256_cvtps_ph(
                    v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(x + i, _mm256_cvtph_ps(h));
        }
        for (; i < n; ++i) {
            x[i] = tinycoder::GGMLDequantize::halfToFloat(
                    tinycoder::GGMLDequantize::floatToHalf(x[i]));
        }
    }

    // Same round-trip, but truncating the mantissa toward zero like
    // GGMLDequantize::floatToHalf (which the attn_v_b output rounding used).
    // F16C with FROUND_TO_ZERO matches the scalar decode for every finite
    // value; the scalar function maps overflow to inf/NaN where F16C gives the
    // max finite half, so a lane above 65504 takes the scalar path.
    void roundToF16Trunc_AVX2(float *x, uint32_t n) {
        const __m256 lim = _mm256_set1_ps(65504.0f);
        const __m256 sign = _mm256_set1_ps(-0.0f);
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 av = _mm256_andnot_ps(sign, v);
            if (_mm256_movemask_ps(_mm256_cmp_ps(av, lim, _CMP_GT_OQ)) != 0) {
                for (uint32_t k = 0; k < 8; ++k)
                    x[i + k] = tinycoder::GGMLDequantize::halfToFloat(
                            tinycoder::GGMLDequantize::floatToHalf(x[i + k]));
                continue;
            }
            const __m128i h = _mm256_cvtps_ph(
                    v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(x + i, _mm256_cvtph_ps(h));
        }
        for (; i < n; ++i) {
            x[i] = tinycoder::GGMLDequantize::halfToFloat(
                    tinycoder::GGMLDequantize::floatToHalf(x[i]));
        }
    }

    // Store the fp16 conversion of src at dst with round-to-nearest-even (what
    // llama.cpp's ggml_fp32_to_fp16 does for its f16 KV cache).  Keeping the
    // half bits makes the MLA KV cache half the size of the old float storage.
    void roundToF16Store_AVX2(uint16_t *dst, const float *src, uint32_t n) {
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(src + i);
            const __m128i h = _mm256_cvtps_ph(
                    v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
        }
        if (i < n) {
            alignas(32) float tmp[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                                        0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t k = 0; i + k < n; ++k) tmp[k] = src[i + k];
            const __m128i h = _mm256_cvtps_ph(
                    _mm256_load_ps(tmp),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            alignas(16) uint16_t ht[8];
            _mm_store_si128(reinterpret_cast<__m128i *>(ht), h);
            for (uint32_t k = 0; i + k < n; ++k) dst[i + k] = ht[k];
        }
    }

    // MLA scores: out[j] = scale * dot(q, cache[j]) for j in [0, nPos).
    // The cache rows are f16 (kRow halves each), converted with F16C in the
    // inner loop.  Eight positions per pass; the old loop issued one
    // dotProductFMA call per (head, position) -- ~2.4M calls per prefill.
    void mlaScores_AVX2(const float *q, const uint16_t *cache, uint32_t kRow,
                        uint32_t nPos, float scale, float *out) {
        uint32_t j = 0;
        for (; j + 8 <= nPos; j += 8) {
            __m256 a[8];
            for (int t = 0; t < 8; ++t) a[t] = _mm256_setzero_ps();
            const uint16_t *k0 = cache + static_cast<size_t>(j) * kRow;
            uint32_t d = 0;
            for (; d + 8 <= kRow; d += 8) {
                const __m256 qv = _mm256_loadu_ps(q + d);
                for (int t = 0; t < 8; ++t) {
                    const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128(
                            reinterpret_cast<const __m128i *>(
                                    k0 + static_cast<size_t>(t) * kRow + d)));
                    a[t] = _mm256_fmadd_ps(kv, qv, a[t]);
                }
            }
            for (int t = 0; t < 8; ++t) {
                float tail = 0.0f;
                for (uint32_t dd = d; dd < kRow; ++dd) {
                    tail += q[dd] * tinycoder::GGMLDequantize::halfToFloat(
                                            k0[static_cast<size_t>(t) * kRow + dd]);
                }
                __m128 lo = _mm256_castps256_ps128(a[t]);
                __m128 hi = _mm256_extractf128_ps(a[t], 1);
                __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
                ss = _mm_hadd_ps(ss, ss);
                out[j + t] = (_mm_cvtss_f32(ss) + tail) * scale;
            }
        }
        for (; j < nPos; ++j) {
            const uint16_t *kr = cache + static_cast<size_t>(j) * kRow;
            __m256 acc = _mm256_setzero_ps();
            uint32_t d = 0;
            for (; d + 8 <= kRow; d += 8) {
                const __m256 kv = _mm256_cvtph_ps(
                        _mm_loadu_si128(reinterpret_cast<const __m128i *>(kr + d)));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), kv, acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
            ss = _mm_hadd_ps(ss, ss);
            float v = _mm_cvtss_f32(ss);
            for (; d < kRow; ++d)
                v += q[d] * tinycoder::GGMLDequantize::halfToFloat(kr[d]);
            out[j] = v * scale;
        }
    }

    namespace {
        inline float hsum256_ps(__m256 v) {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 ss = _mm_add_ps(lo, hi);
            ss = _mm_hadd_ps(ss, ss);
            ss = _mm_hadd_ps(ss, ss);
            return _mm_cvtss_f32(ss);
        }
    }// namespace

    void mlaScores4_AVX2(const float *const q[4], const uint16_t *cache,
                         uint32_t kRow, uint32_t nPos, float scale,
                         float *const out[4]) {
        const float *q0 = q[0], *q1 = q[1], *q2 = q[2], *q3 = q[3];
        uint32_t j = 0;
        for (; j + 2 <= nPos; j += 2) {
            const uint16_t *r0 = cache + static_cast<size_t>(j) * kRow;
            const uint16_t *r1 = r0 + kRow;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            uint32_t d = 0;
            for (; d + 8 <= kRow; d += 8) {
                const __m256 c0 = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(r0 + d)));
                const __m256 c1 = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(r1 + d)));
                const __m256 v0 = _mm256_loadu_ps(q0 + d);
                a00 = _mm256_fmadd_ps(v0, c0, a00);
                a01 = _mm256_fmadd_ps(v0, c1, a01);
                const __m256 v1 = _mm256_loadu_ps(q1 + d);
                a10 = _mm256_fmadd_ps(v1, c0, a10);
                a11 = _mm256_fmadd_ps(v1, c1, a11);
                const __m256 v2 = _mm256_loadu_ps(q2 + d);
                a20 = _mm256_fmadd_ps(v2, c0, a20);
                a21 = _mm256_fmadd_ps(v2, c1, a21);
                const __m256 v3 = _mm256_loadu_ps(q3 + d);
                a30 = _mm256_fmadd_ps(v3, c0, a30);
                a31 = _mm256_fmadd_ps(v3, c1, a31);
            }
            float t00 = 0, t01 = 0, t10 = 0, t11 = 0, t20 = 0, t21 = 0,
                  t30 = 0, t31 = 0;
            for (uint32_t dd = d; dd < kRow; ++dd) {
                const float x0 = tinycoder::GGMLDequantize::halfToFloat(r0[dd]);
                const float x1 = tinycoder::GGMLDequantize::halfToFloat(r1[dd]);
                t00 += q0[dd] * x0;
                t01 += q0[dd] * x1;
                t10 += q1[dd] * x0;
                t11 += q1[dd] * x1;
                t20 += q2[dd] * x0;
                t21 += q2[dd] * x1;
                t30 += q3[dd] * x0;
                t31 += q3[dd] * x1;
            }
            out[0][j] = (hsum256_ps(a00) + t00) * scale;
            out[0][j + 1] = (hsum256_ps(a01) + t01) * scale;
            out[1][j] = (hsum256_ps(a10) + t10) * scale;
            out[1][j + 1] = (hsum256_ps(a11) + t11) * scale;
            out[2][j] = (hsum256_ps(a20) + t20) * scale;
            out[2][j + 1] = (hsum256_ps(a21) + t21) * scale;
            out[3][j] = (hsum256_ps(a30) + t30) * scale;
            out[3][j + 1] = (hsum256_ps(a31) + t31) * scale;
        }
        for (; j < nPos; ++j) {
            const uint16_t *r = cache + static_cast<size_t>(j) * kRow;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            uint32_t d = 0;
            for (; d + 8 <= kRow; d += 8) {
                const __m256 c = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(r + d)));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), c, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), c, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), c, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), c, a3);
            }
            float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            for (uint32_t dd = d; dd < kRow; ++dd) {
                const float x = tinycoder::GGMLDequantize::halfToFloat(r[dd]);
                t0 += q0[dd] * x;
                t1 += q1[dd] * x;
                t2 += q2[dd] * x;
                t3 += q3[dd] * x;
            }
            out[0][j] = (hsum256_ps(a0) + t0) * scale;
            out[1][j] = (hsum256_ps(a1) + t1) * scale;
            out[2][j] = (hsum256_ps(a2) + t2) * scale;
            out[3][j] = (hsum256_ps(a3) + t3) * scale;
        }
    }

    void mlaWeightedSum_AVX2(const float *w, const uint16_t *cache, uint32_t lora,
                             uint32_t kRow, uint32_t nPos, float *v) {
        // Single-head fallback (wide pools and the trace path): one 8-float
        // output block per pass so every cache row is read once per head.
        uint32_t d0 = 0;
        for (; d0 + 8 <= lora; d0 += 8) {
            __m256 a0 = _mm256_setzero_ps();
            for (uint32_t j = 0; j < nPos; ++j) {
                const __m256 c = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(
                                cache + static_cast<size_t>(j) * kRow + d0)));
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(w[j]), c, a0);
            }
            _mm256_storeu_ps(v + d0, a0);
        }
        for (; d0 < lora; ++d0) {
            float a0 = 0.0f;
            for (uint32_t j = 0; j < nPos; ++j) {
                a0 += w[j] * tinycoder::GGMLDequantize::halfToFloat(
                                      cache[static_cast<size_t>(j) * kRow + d0]);
            }
            v[d0] = a0;
        }
    }

    void mlaWeightedSum4_AVX2(const float *const w[4], const uint16_t *cache,
                              uint32_t lora, uint32_t kRow, uint32_t nPos,
                              float *const v[4]) {
        // Block the output dimension by 16 floats (two ymm): four heads x two
        // vectors = eight register accumulators, so the value sum writes the
        // result once per block instead of reading and rewriting v (8 KB) on
        // every cached position.  Each pass over the positions reads one
        // 32-byte cache line per row, shared by all four heads.
        const float *w0p = w[0], *w1p = w[1], *w2p = w[2], *w3p = w[3];
        float *v0p = v[0], *v1p = v[1], *v2p = v[2], *v3p = v[3];
        uint32_t d0 = 0;
        for (; d0 + 16 <= lora; d0 += 16) {
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            for (uint32_t j = 0; j < nPos; ++j) {
                const uint16_t *cr =
                        cache + static_cast<size_t>(j) * kRow + d0;
                if (j + 2 < nPos)
                    _mm_prefetch(
                            reinterpret_cast<const char *>(
                                    cache + static_cast<size_t>(j + 2) * kRow +
                                    d0),
                            _MM_HINT_T0);
                const __m256 c0 = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(cr)));
                const __m256 c1 = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(cr + 8)));
                const __m256 w0 = _mm256_set1_ps(w0p[j]);
                a00 = _mm256_fmadd_ps(w0, c0, a00);
                a01 = _mm256_fmadd_ps(w0, c1, a01);
                const __m256 w1 = _mm256_set1_ps(w1p[j]);
                a10 = _mm256_fmadd_ps(w1, c0, a10);
                a11 = _mm256_fmadd_ps(w1, c1, a11);
                const __m256 w2 = _mm256_set1_ps(w2p[j]);
                a20 = _mm256_fmadd_ps(w2, c0, a20);
                a21 = _mm256_fmadd_ps(w2, c1, a21);
                const __m256 w3 = _mm256_set1_ps(w3p[j]);
                a30 = _mm256_fmadd_ps(w3, c0, a30);
                a31 = _mm256_fmadd_ps(w3, c1, a31);
            }
            _mm256_storeu_ps(v0p + d0, a00);
            _mm256_storeu_ps(v0p + d0 + 8, a01);
            _mm256_storeu_ps(v1p + d0, a10);
            _mm256_storeu_ps(v1p + d0 + 8, a11);
            _mm256_storeu_ps(v2p + d0, a20);
            _mm256_storeu_ps(v2p + d0 + 8, a21);
            _mm256_storeu_ps(v3p + d0, a30);
            _mm256_storeu_ps(v3p + d0 + 8, a31);
        }
        for (; d0 + 8 <= lora; d0 += 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (uint32_t j = 0; j < nPos; ++j) {
                const uint16_t *cr =
                        cache + static_cast<size_t>(j) * kRow + d0;
                const __m256 c0 = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(cr)));
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(w0p[j]), c0, a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(w1p[j]), c0, a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(w2p[j]), c0, a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps(w3p[j]), c0, a3);
            }
            _mm256_storeu_ps(v0p + d0, a0);
            _mm256_storeu_ps(v1p + d0, a1);
            _mm256_storeu_ps(v2p + d0, a2);
            _mm256_storeu_ps(v3p + d0, a3);
        }
        for (; d0 < lora; ++d0) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t j = 0; j < nPos; ++j) {
                const float x = tinycoder::GGMLDequantize::halfToFloat(
                        cache[static_cast<size_t>(j) * kRow + d0]);
                a0 += w0p[j] * x;
                a1 += w1p[j] * x;
                a2 += w2p[j] * x;
                a3 += w3p[j] * x;
            }
            v0p[d0] = a0;
            v1p[d0] = a1;
            v2p[d0] = a2;
            v3p[d0] = a3;
        }
    }

    // ---- AVX2 F16 dot product ----
    // Computes dot(hidden, W) where W is stored as FP16 (uint16_t).
    // Uses F16C _mm256_cvtph_ps to convert 8 FP16 values to FP32 in one instruction.
    // -mavx2 implies -mf16c on GCC/Clang, so this intrinsic is always available
    // when AVX2 is enabled.
    float dotProductFMA_F16_AVX2(const float *hidden, const uint16_t *W_f16,
                                 uint32_t n) {
        // Four independent FP32 accumulator chains break the serial FMA
        // dependency chain on the compute-bound single-token FP16 projections
        // (BENCHMARK_REPORT §9.2 item 1). The old single accumulator forced each
        // _mm256_fmadd_ps to wait on the previous one, serializing behind the
        // ~4-cycle FMA latency and the F16C _mm256_cvtph_ps conversion latency.
        // Four independent chains let the FMAs and vcvtph2ps conversions overlap
        // (instruction-level parallelism), the same technique ggml_fp16_mul_mat
        // uses. The 32-FP16-per-iteration body issues 4 loads + 4 converts +
        // 4 FMAs with no cross-iteration dependency.
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        uint32_t j = 0;
        for (; j + 32 <= n; j += 32) {
            acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(hidden + j),
                    _mm256_cvtph_ps(loadu128(W_f16 + j)),
                    acc0);
            acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(hidden + j + 8),
                    _mm256_cvtph_ps(loadu128(W_f16 + j + 8)),
                    acc1);
            acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(hidden + j + 16),
                    _mm256_cvtph_ps(loadu128(W_f16 + j + 16)),
                    acc2);
            acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(hidden + j + 24),
                    _mm256_cvtph_ps(loadu128(W_f16 + j + 24)),
                    acc3);
        }
        for (; j + 8 <= n; j += 8) {
            // Remainder: keep accumulating into acc0 (single chain).
            acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(hidden + j),
                    _mm256_cvtph_ps(loadu128(W_f16 + j)),
                    acc0);
        }
        __m256 sumVec = _mm256_add_ps(_mm256_add_ps(acc0, acc1),
                                      _mm256_add_ps(acc2, acc3));
        __m128 hi = _mm256_extractf128_ps(sumVec, 1);
        __m128 lo = _mm256_castps256_ps128(sumVec);
        __m128 sum128 = _mm_add_ps(lo, hi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        float result = _mm_cvtss_f32(sum128);
        for (; j < n; ++j) {
            // Scalar tail: convert FP16 to float manually
            uint16_t h = W_f16[j];
            uint32_t sign = (h >> 15) & 1;
            uint32_t exp = (h >> 10) & 0x1F;
            uint32_t mant = h & 0x3FF;
            uint32_t f32;
            if (exp == 0) {
                if (mant == 0) {
                    f32 = sign << 31;
                } else {
                    int nz = 0;
                    while ((mant & 0x200) == 0 && nz < 10) {
                        mant <<= 1;
                        nz++;
                    }
                    mant &= 0x3FF;
                    uint32_t mant_low = mant - 512;
                    exp = 112 - nz;
                    f32 = (sign << 31) | (exp << 23) | (mant_low << 14);
                }
            } else if (exp == 31) {
                f32 = (sign << 31) | (0xFF << 23) | (mant << 13);
            } else {
                exp = exp + (127 - 15);
                f32 = (sign << 31) | (exp << 23) | (mant << 13);
            }
            float wVal;
            std::memcpy(&wVal, &f32, sizeof(float));
            result += hidden[j] * wVal;
        }
        return result;
    }

    void rmsNorm_AVX2(const float *x, float *out, const float *weight,
                      uint32_t n, float eps) {
        // Compute sum of squares using double-precision accumulation
        __m256 sumSqVec = _mm256_setzero_ps();
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 xVec = _mm256_loadu_ps(x + i);
            sumSqVec = _mm256_fmadd_ps(xVec, xVec, sumSqVec);
        }
        // Horizontal add
        __m128 hi = _mm256_extractf128_ps(sumSqVec, 1);
        __m128 lo = _mm256_castps256_ps128(sumSqVec);
        __m128 sum128 = _mm_add_ps(lo, hi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        double sumSq = static_cast<double>(_mm_cvtss_f32(sum128));
        for (; i < n; ++i) {
            sumSq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        // ggml computes scale = 1/sqrtf(mean + eps) -- eps INSIDE the sqrt.
        float invRms = 1.0f / (std::sqrt(static_cast<float>(sumSq / static_cast<double>(n)) + eps));

        __m256 invRmsVec = _mm256_set1_ps(invRms);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 xVec = _mm256_loadu_ps(x + i);
            __m256 wVec = _mm256_loadu_ps(weight + i);
            __m256 outVec = _mm256_mul_ps(_mm256_mul_ps(xVec, invRmsVec), wVec);
            _mm256_storeu_ps(out + i, outVec);
        }
        for (; i < n; ++i) {
            out[i] = x[i] * invRms * weight[i];
        }
    }

    static inline __m256 exp256_ps(__m256 x);

    void softmax_AVX2(float *x, uint32_t n) {
        // Find max using AVX2
        __m256 maxVec = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 xVec = _mm256_loadu_ps(x + i);
            maxVec = _mm256_max_ps(maxVec, xVec);
        }
        // Horizontal max of 8-wide vector
        __m128 lo = _mm256_castps256_ps128(maxVec);
        __m128 hi = _mm256_extractf128_ps(maxVec, 1);
        __m128 max128 = _mm_max_ps(lo, hi);
        max128 = _mm_max_ps(max128, _mm_shuffle_ps(max128, max128, 0x55));
        max128 = _mm_max_ps(max128, _mm_shuffle_ps(max128, max128, 0xAA));
        max128 = _mm_max_ps(max128, _mm_shuffle_ps(max128, max128, 0xFF));
        float maxVal = _mm_cvtss_f32(max128);
        // Scalar tail
        for (; i < n; ++i) {
            if (x[i] > maxVal) maxVal = x[i];
        }

        // Compute exp(x - maxVal) and sum, store exp in-place.
        // exp256_ps (below) is the range-reduced degree-6 polynomial with
        // ~1e-7 relative error.  The previous plain Horner series was neither
        // bounded nor accurate over the [-60, 0] softmax range and could
        // return negative "exponentials".

        __m256 maxBroadcast = _mm256_set1_ps(maxVal);
        __m256 sumVec = _mm256_setzero_ps();
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 xVec = _mm256_loadu_ps(x + i);
            __m256 sub = _mm256_sub_ps(xVec, maxBroadcast);
            __m256 expVec = exp256_ps(sub);
            _mm256_storeu_ps(x + i, expVec);
            sumVec = _mm256_add_ps(sumVec, expVec);
        }
        // Horizontal sum of 8-wide vector
        __m128 sumLo = _mm256_castps256_ps128(sumVec);
        __m128 sumHi = _mm256_extractf128_ps(sumVec, 1);
        __m128 sum128 = _mm_add_ps(sumLo, sumHi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        double sumExp = static_cast<double>(_mm_cvtss_f32(sum128));
        // Scalar tail
        for (; i < n; ++i) {
            float ev = std::exp(x[i] - maxVal);
            x[i] = ev;
            sumExp += static_cast<double>(ev);
        }

        // Normalize
        float invSum = static_cast<float>(1.0 / sumExp);
        __m256 invBroadcast = _mm256_set1_ps(invSum);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 val = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(val, invBroadcast));
        }
        for (; i < n; ++i) {
            x[i] *= invSum;
        }
    }

    // Vector exp for the activation functions.  The previous "AVX2" SiLU/GELU
    // stored each vector to the stack and called std::exp/std::tanh per lane,
    // i.e. 6.9M scalar transcendentals in one Nemotron pp16 prefill.  The
    // range reduction is exact (n = round(x/ln2), r in [-ln2/2, ln2/2]) and a
    // degree-6 polynomial on |r| <= 0.347 has ~1e-7 relative error.
    static inline __m256 exp256_ps(__m256 x) {
        x = _mm256_max_ps(_mm256_set1_ps(-87.0f),
                          _mm256_min_ps(_mm256_set1_ps(88.0f), x));
        const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
        const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                                         _MM_FROUND_TO_NEAREST_INT |
                                                 _MM_FROUND_NO_EXC);
        const __m256 r = _mm256_fnmadd_ps(
                n, _mm256_set1_ps(0.6931471805599453f), x);
        __m256 p = _mm256_set1_ps(1.0f / 720.0f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        const __m256i ni = _mm256_cvtps_epi32(n);
        const __m256i e = _mm256_slli_epi32(
                _mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
        return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
    }

    void mlaSoftmaxWeights_AVX2(float *scores, uint32_t nPos, bool roundF16) {
        if (nPos == 0) return;
        __m256 maxv = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
        uint32_t i = 0;
        for (; i + 8 <= nPos; i += 8)
            maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(scores + i));
        __m128 lo = _mm256_castps256_ps128(maxv);
        __m128 hi = _mm256_extractf128_ps(maxv, 1);
        __m128 mx128 = _mm_max_ps(lo, hi);
        mx128 = _mm_max_ps(mx128, _mm_shuffle_ps(mx128, mx128, 0x55));
        mx128 = _mm_max_ps(mx128, _mm_shuffle_ps(mx128, mx128, 0xAA));
        mx128 = _mm_max_ps(mx128, _mm_shuffle_ps(mx128, mx128, 0xFF));
        float mx = _mm_cvtss_f32(mx128);
        for (; i < nPos; ++i)
            if (scores[i] > mx) mx = scores[i];

        const __m256 mxB = _mm256_set1_ps(mx);
        __m256 sumVec = _mm256_setzero_ps();
        i = 0;
        for (; i + 8 <= nPos; i += 8) {
            const __m256 e = exp256_ps(
                    _mm256_sub_ps(_mm256_loadu_ps(scores + i), mxB));
            _mm256_storeu_ps(scores + i, e);
            sumVec = _mm256_add_ps(sumVec, e);
        }
        __m128 sumLo = _mm256_castps256_ps128(sumVec);
        __m128 sumHi = _mm256_extractf128_ps(sumVec, 1);
        __m128 sum128 = _mm_add_ps(sumLo, sumHi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        float sum = _mm_cvtss_f32(sum128);
        for (; i < nPos; ++i) {
            const float e = std::exp(scores[i] - mx);
            scores[i] = e;
            sum += e;
        }
        const float invSum = 1.0f / sum;
        const __m256 invB = _mm256_set1_ps(invSum);
        const __m256 sumB = _mm256_set1_ps(sum);
        i = 0;
        for (; i + 8 <= nPos; i += 8) {
            __m256 w = _mm256_mul_ps(_mm256_loadu_ps(scores + i), invB);
            if (roundF16) {
                const __m128i h = _mm256_cvtps_ph(
                        w, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                w = _mm256_mul_ps(_mm256_cvtph_ps(h), sumB);
            }
            _mm256_storeu_ps(scores + i, _mm256_mul_ps(w, invB));
        }
        for (; i < nPos; ++i) {
            float w = scores[i] * invSum;
            if (roundF16)
                w = GGMLDequantize::halfToFloat(
                            GGMLDequantize::floatToHalf(w)) *
                    sum;
            scores[i] = w * invSum;
        }
    }

    static inline __m256 tanh256_ps(__m256 y) {
        // tanh(y) = 1 - 2 / (1 + exp(2y)); exp clamps at +-88.
        const __m256 e = exp256_ps(_mm256_add_ps(y, y));
        const __m256 den = _mm256_add_ps(_mm256_set1_ps(1.0f), e);
        // vdivps ymm has ~14-cycle reciprocal throughput on this core; an rcp
        // plus two Newton steps is ~4 and is accurate to ~1 ulp here.
        const __m256 r0 = _mm256_rcp_ps(den);
        const __m256 two = _mm256_set1_ps(2.0f);
        const __m256 r1 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(den, r0, two));
        const __m256 r2 = _mm256_mul_ps(r1, _mm256_fnmadd_ps(den, r1, two));
        return _mm256_fnmadd_ps(two, r2, _mm256_set1_ps(1.0f));
    }

    void silu_AVX2(float *x, uint32_t n) {
        const __m256 one = _mm256_set1_ps(1.0f);
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 s = _mm256_div_ps(
                    one, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(
                                                    _mm256_setzero_ps(), v))));
            _mm256_storeu_ps(x + i, _mm256_mul_ps(v, s));
        }
        for (; i < n; ++i) x[i] = x[i] / (1.0f + std::exp(-x[i]));
    }

    void swiGLU_AVX2(float *x, const float *y, uint32_t n) {
        const __m256 one = _mm256_set1_ps(1.0f);
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 s = _mm256_div_ps(
                    one, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(
                                                    _mm256_setzero_ps(), v))));
            const __m256 yv = _mm256_loadu_ps(y + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(v, s), yv));
        }
        for (; i < n; ++i) {
            x[i] = (x[i] / (1.0f + std::exp(-x[i]))) * y[i];
        }
    }

    // Native Q8_0 row GEMV for the tied LM head.  The existing batch entry
    // point's two-phase scheduler is pathological at seqLen==1/262k rows; this
    // is a plain row-per-task kernel over the 34-byte blocks (one fp16 d + 32
    // int8 per block), and it reads the native table instead of the larger
    // Q8_K copy.
    bool matMulVecQ8_0Row_AVX2(const uint8_t *W, const float *x, uint32_t rows,
                               uint32_t cols, float *out) {
        if (rows == 0 || cols == 0 || (cols & 31u) != 0) return false;
        const uint32_t blocks = cols / 32;
        std::vector<float> xd(blocks);
        std::vector<int8_t> xq(static_cast<size_t>(blocks) * 32);
        for (uint32_t b = 0; b < blocks; ++b) {
            float amax = 0.0f, maxv = 0.0f;
            for (uint32_t j = 0; j < 32; ++j) {
                const float ax = std::fabs(x[b * 32 + j]);
                if (ax > amax) {
                    amax = ax;
                    maxv = x[b * 32 + j];
                }
            }
            int8_t *dst = xq.data() + static_cast<size_t>(b) * 32;
            if (amax <= 0.0f) {
                xd[b] = 0.0f;
                std::memset(dst, 0, 32);
                continue;
            }
            const float iscale = -127.0f / maxv;
            for (uint32_t j = 0; j < 32; ++j) {
                const int v = static_cast<int>(
                        std::lrintf(iscale * x[b * 32 + j]));
                dst[j] = static_cast<int8_t>(std::min(127, v));
            }
            xd[b] = 1.0f / iscale;
        }
        const __m256i one16 = _mm256_set1_epi16(1);
        ThreadPool::current().parallelForSlab(0, rows, [&](uint32_t row) {
            const uint8_t *rp = W + static_cast<uint64_t>(row) * blocks * 34;
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t b = 0; b < blocks; ++b) {
                const uint8_t *blk = rp + static_cast<uint64_t>(b) * 34;
                const float d = _cvtsh_ss(
                        *reinterpret_cast<const uint16_t *>(blk));
                const __m256i wq = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(blk + 2));
                const __m256i xqb = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(
                                xq.data() + static_cast<size_t>(b) * 32));
                const __m256i xabs = _mm256_sign_epi8(xqb, xqb);
                const __m256i wsign = _mm256_sign_epi8(wq, xqb);
                const __m256i prod = _mm256_maddubs_epi16(xabs, wsign);
                const __m256i sumi = _mm256_madd_epi16(prod, one16);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * xd[b]),
                                      _mm256_cvtepi32_ps(sumi), acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
            ss = _mm_hadd_ps(ss, ss);
            out[row] = _mm_cvtss_f32(ss);
        });
        return true;
    }

    void gelu_AVX2(float *x, uint32_t n) {
        const __m256 half = _mm256_set1_ps(0.5f);
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 c = _mm256_set1_ps(0.7978845608028654f);
        const __m256 k = _mm256_set1_ps(0.044715f);
        // Unrolled 4x.  The chain v -> v^3 -> y -> tanh -> result is ~40 cycles
        // deep and carries a vdivps (~14 cycles), so one vector at a time leaves
        // the pipeline empty: this measured 3.73 ns/element against 1.19 for
        // swiGLU_AVX2, which does the same exp+div but has a shorter chain.
        // Four independent streams give the scheduler something to overlap.
        auto gelu8 = [&](const __m256 v) {
            const __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
            const __m256 y = _mm256_mul_ps(c, _mm256_fmadd_ps(k, v3, v));
            const __m256 t = tanh256_ps(y);
            return _mm256_mul_ps(_mm256_mul_ps(half, v),
                                 _mm256_add_ps(one, t));
        };
        uint32_t i = 0;
        for (; i + 32 <= n; i += 32) {
            const __m256 v0 = _mm256_loadu_ps(x + i);
            const __m256 v1 = _mm256_loadu_ps(x + i + 8);
            const __m256 v2 = _mm256_loadu_ps(x + i + 16);
            const __m256 v3 = _mm256_loadu_ps(x + i + 24);
            const __m256 r0 = gelu8(v0);
            const __m256 r1 = gelu8(v1);
            const __m256 r2 = gelu8(v2);
            const __m256 r3 = gelu8(v3);
            _mm256_storeu_ps(x + i, r0);
            _mm256_storeu_ps(x + i + 8, r1);
            _mm256_storeu_ps(x + i + 16, r2);
            _mm256_storeu_ps(x + i + 24, r3);
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(x + i, gelu8(_mm256_loadu_ps(x + i)));
        }
        for (; i < n; ++i) {
            const float v = x[i];
            const float v3 = v * v * v;
            x[i] = 0.5f * v *
                   (1.0f + std::tanh(0.7978845608028654f *
                                     (v + 0.044715f * v3)));
        }
    }

    void add_AVX2(float *x, const float *y, uint32_t n) {
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 xVec = _mm256_loadu_ps(x + i);
            __m256 yVec = _mm256_loadu_ps(y + i);
            _mm256_storeu_ps(x + i, _mm256_add_ps(xVec, yVec));
        }
        for (; i < n; ++i) {
            x[i] += y[i];
        }
    }

    void scaledAdd_AVX2(float *y, const float *x, float a, uint32_t n) {
        const __m256 av = _mm256_set1_ps(a);
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 xv = _mm256_loadu_ps(x + i);
            const __m256 yv = _mm256_loadu_ps(y + i);
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, xv, yv));
        }
        for (; i < n; ++i) y[i] += a * x[i];
    }

    void scale_AVX2(float *x, float alpha, uint32_t n) {
        __m256 alphaVec = _mm256_set1_ps(alpha);
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 xVec = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(xVec, alphaVec));
        }
        for (; i < n; ++i) {
            x[i] *= alpha;
        }
    }

    // ---- AVX2 Q2_K fused dot product ----
    // Computes dot(x, dequantize(blockData)) for one Q2_K block (256 weights, 84 bytes).
    //
    // Q2_K block layout:
    //   Offset 0-15:   scales[16] (16 bytes, 4-bit quantized scales and mins)
    //   Offset 16-79:  qs[64]   (64 bytes, 2-bit quantized data)
    //   Offset 80-81:  d        (2 bytes, fp16 - super-block scale)
    //   Offset 82-83:  dmin     (2 bytes, fp16 - super-block min)
    //
    // Strategy:
    //   For each group of 16 weights sharing the same (scale, min):
    //     1. Load 16 bytes of q data, extract 2-bit values via 32-bit shift+mask
    //     2. Convert extracted values to float
    //     3. Compute val = dl * quant - ml (exact float computation)
    //     4. Accumulate acc += x * val (exact float computation via FMA)
    //
    // This processes 8 elements per iteration using full float precision.
    float dotProductQ2_K_AVX2(const uint8_t *blockData, const float *x) {
        // Helper: convert IEEE 754 half-precision (16-bit) to float
        auto halfToFloat = [](uint16_t h) -> float {
            uint32_t sign = (h >> 15) & 1;
            uint32_t exp = (h >> 10) & 0x1F;
            uint32_t mant = h & 0x3FF;
            uint32_t f32;
            if (exp == 0) {
                if (mant == 0) {
                    f32 = sign << 31;
                } else {
                    int n = 0;
                    while ((mant & 0x200) == 0 && n < 10) {
                        mant <<= 1;
                        n++;
                    }
                    mant &= 0x3FF;
                    uint32_t mant_low = mant - 512;
                    exp = 112 - n;
                    f32 = (sign << 31) | (exp << 23) | (mant_low << 14);
                }
            } else if (exp == 31) {
                f32 = (sign << 31) | (0xFF << 23) | (mant << 13);
            } else {
                exp = exp + (127 - 15);
                f32 = (sign << 31) | (exp << 23) | (mant << 13);
            }
            float result;
            std::memcpy(&result, &f32, sizeof(float));
            return result;
        };

        uint16_t d_half, dmin_half;
        std::memcpy(&d_half, blockData + 80, sizeof(uint16_t));
        std::memcpy(&dmin_half, blockData + 82, sizeof(uint16_t));
        float d = halfToFloat(d_half);
        float dmin = halfToFloat(dmin_half);

        const uint8_t *scales = blockData;
        const uint8_t *q = blockData + 16;

        __m256 acc = _mm256_setzero_ps();
        int is = 0;

        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                // ---- Group 0: q[0..15] ----
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF);
                float ml = dmin * (sc >> 4);

                // Load 16 bytes of q data
                __m128i q16 = loadu128(q);

                // Lower 8 bytes -> 8 x 32-bit ints
                __m256i q_lo = _mm256_cvtepu8_epi32(q16);
                // Variable shift right by `shift` bits (0,2,4,6)
                q_lo = _mm256_srlv_epi32(q_lo, _mm256_set1_epi32(shift));
                // Mask to 2 bits
                q_lo = _mm256_and_si256(q_lo, _mm256_set1_epi32(3));
                __m256 q_lo_f = _mm256_cvtepi32_ps(q_lo);

                // Upper 8 bytes -> 8 x 32-bit ints
                __m128i q16_hi = _mm_srli_si128(q16, 8);
                __m256i q_hi = _mm256_cvtepu8_epi32(q16_hi);
                q_hi = _mm256_srlv_epi32(q_hi, _mm256_set1_epi32(shift));
                q_hi = _mm256_and_si256(q_hi, _mm256_set1_epi32(3));
                __m256 q_hi_f = _mm256_cvtepi32_ps(q_hi);

                // Load x values for this group
                int base = n + j * 32;
                __m256 x_lo = _mm256_loadu_ps(x + base);
                __m256 x_hi = _mm256_loadu_ps(x + base + 8);

                __m256 dl_vec = _mm256_set1_ps(dl);
                __m256 ml_vec = _mm256_set1_ps(ml);

                // val = dl * quant - ml
                __m256 val_lo = _mm256_fmsub_ps(dl_vec, q_lo_f, ml_vec);
                __m256 val_hi = _mm256_fmsub_ps(dl_vec, q_hi_f, ml_vec);

                // acc += x * val
                acc = _mm256_fmadd_ps(x_lo, val_lo, acc);
                acc = _mm256_fmadd_ps(x_hi, val_hi, acc);

                // ---- Group 1: q[16..31] ----
                sc = scales[is++];
                dl = d * (sc & 0xF);
                ml = dmin * (sc >> 4);

                __m128i q16_2 = loadu128(q + 16);

                __m256i q2_lo = _mm256_cvtepu8_epi32(q16_2);
                q2_lo = _mm256_srlv_epi32(q2_lo, _mm256_set1_epi32(shift));
                q2_lo = _mm256_and_si256(q2_lo, _mm256_set1_epi32(3));
                __m256 q2_lo_f = _mm256_cvtepi32_ps(q2_lo);

                __m128i q16_2_hi = _mm_srli_si128(q16_2, 8);
                __m256i q2_hi = _mm256_cvtepu8_epi32(q16_2_hi);
                q2_hi = _mm256_srlv_epi32(q2_hi, _mm256_set1_epi32(shift));
                q2_hi = _mm256_and_si256(q2_hi, _mm256_set1_epi32(3));
                __m256 q2_hi_f = _mm256_cvtepi32_ps(q2_hi);

                __m256 x2_lo = _mm256_loadu_ps(x + base + 16);
                __m256 x2_hi = _mm256_loadu_ps(x + base + 24);

                dl_vec = _mm256_set1_ps(dl);
                ml_vec = _mm256_set1_ps(ml);

                __m256 val2_lo = _mm256_fmsub_ps(dl_vec, q2_lo_f, ml_vec);
                __m256 val2_hi = _mm256_fmsub_ps(dl_vec, q2_hi_f, ml_vec);

                acc = _mm256_fmadd_ps(x2_lo, val2_lo, acc);
                acc = _mm256_fmadd_ps(x2_hi, val2_hi, acc);

                shift += 2;
            }
            q += 32;
        }

        // Horizontal sum of 8-wide accumulator
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 sum128 = _mm_add_ps(lo, hi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        return _mm_cvtss_f32(sum128);
    }

    // ---- AVX2 pre-packed Q2_K fused dot product (float precision) ----
    // Pre-packed blocks have qs_expanded[256] (bytes 0-3) in element order,
    // eliminating the 2-bit extraction overhead entirely.
    //
    // Pre-packed block format (276 bytes):
    //   Offset 0-15:   scales[16]   (copied from original)
    //   Offset 16-17:  d            (fp16, copied from original)
    //   Offset 18-19:  dmin         (fp16, copied from original)
    //   Offset 20-275: qs_expanded[256] (each byte is 0-3, in element order)
    //
    // Compared to dotProductQ2_K_AVX2, this kernel:
    //   - Eliminates the shift/mask/expand/pack sequence (10 instructions per group)
    //   - Loads pre-expanded byte values directly with _mm_loadu_si128
    //   - Saves ~80 instructions per block
    //   - Uses full float precision (no maddubs int8 rounding)
    float dotProductQ2_K_AVX2_PrePacked(const uint8_t *prepackedBlock, const float *x) {
        auto halfToFloat = [](uint16_t h) -> float {
            uint32_t sign = (h >> 15) & 1;
            uint32_t exp = (h >> 10) & 0x1F;
            uint32_t mant = h & 0x3FF;
            uint32_t f32;
            if (exp == 0) {
                if (mant == 0) {
                    f32 = sign << 31;
                } else {
                    int n = 0;
                    while ((mant & 0x200) == 0 && n < 10) {
                        mant <<= 1;
                        n++;
                    }
                    mant &= 0x3FF;
                    uint32_t mant_low = mant - 512;
                    exp = 112 - n;
                    f32 = (sign << 31) | (exp << 23) | (mant_low << 14);
                }
            } else if (exp == 31) {
                f32 = (sign << 31) | (0xFF << 23) | (mant << 13);
            } else {
                exp = exp + (127 - 15);
                f32 = (sign << 31) | (exp << 23) | (mant << 13);
            }
            float result;
            std::memcpy(&result, &f32, sizeof(float));
            return result;
        };

        uint16_t d_half, dmin_half;
        std::memcpy(&d_half, prepackedBlock + 16, sizeof(uint16_t));
        std::memcpy(&dmin_half, prepackedBlock + 18, sizeof(uint16_t));
        float d = halfToFloat(d_half);
        float dmin = halfToFloat(dmin_half);

        const uint8_t *scales = prepackedBlock;
        const uint8_t *qs_expanded = prepackedBlock + 20;

        __m256 acc = _mm256_setzero_ps();
        int is = 0;

        for (int n = 0; n < 256; n += 128) {
            for (int j = 0; j < 4; ++j) {
                // ---- Group 0: qs_expanded[0..15] ----
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF);
                float ml = dmin * (sc >> 4);

                // Load 16 pre-expanded byte values (0-3) directly — no bit extraction needed!
                __m128i q16 = loadu128(qs_expanded);

                // Expand to 32-bit ints, convert to float
                __m256i q_lo = _mm256_cvtepu8_epi32(q16);
                __m256i q_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(q16, 8));
                __m256 q_lo_f = _mm256_cvtepi32_ps(q_lo);
                __m256 q_hi_f = _mm256_cvtepi32_ps(q_hi);

                // Load 16 x values for this group
                int base = n + j * 32;
                __m256 x_lo = _mm256_loadu_ps(x + base);
                __m256 x_hi = _mm256_loadu_ps(x + base + 8);

                __m256 dl_vec = _mm256_set1_ps(dl);
                __m256 ml_vec = _mm256_set1_ps(ml);

                // val = dl * quant - ml (exact float computation)
                __m256 val_lo = _mm256_fmsub_ps(dl_vec, q_lo_f, ml_vec);
                __m256 val_hi = _mm256_fmsub_ps(dl_vec, q_hi_f, ml_vec);

                // acc += x * val
                acc = _mm256_fmadd_ps(x_lo, val_lo, acc);
                acc = _mm256_fmadd_ps(x_hi, val_hi, acc);

                // ---- Group 1: qs_expanded[16..31] ----
                sc = scales[is++];
                dl = d * (sc & 0xF);
                ml = dmin * (sc >> 4);

                // Load next 16 pre-expanded byte values directly
                __m128i q16_2 = loadu128(qs_expanded + 16);

                __m256i q2_lo = _mm256_cvtepu8_epi32(q16_2);
                __m256i q2_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(q16_2, 8));
                __m256 q2_lo_f = _mm256_cvtepi32_ps(q2_lo);
                __m256 q2_hi_f = _mm256_cvtepi32_ps(q2_hi);

                __m256 x2_lo = _mm256_loadu_ps(x + base + 16);
                __m256 x2_hi = _mm256_loadu_ps(x + base + 24);

                dl_vec = _mm256_set1_ps(dl);
                ml_vec = _mm256_set1_ps(ml);

                __m256 val2_lo = _mm256_fmsub_ps(dl_vec, q2_lo_f, ml_vec);
                __m256 val2_hi = _mm256_fmsub_ps(dl_vec, q2_hi_f, ml_vec);

                acc = _mm256_fmadd_ps(x2_lo, val2_lo, acc);
                acc = _mm256_fmadd_ps(x2_hi, val2_hi, acc);

                qs_expanded += 32;
            }
        }

        // Horizontal sum of 8-wide accumulator
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 sum128 = _mm_add_ps(lo, hi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        return _mm_cvtss_f32(sum128);
    }

    // ---- AVX2 Q8_K dot product for pre-packed Q2_K ----
    // x is quantized to int8 (Q8_K) once per matmul. The dot product then uses
    // _mm256_maddubs_epi16, which computes 32 int8×int8->int16 multiply-adds per
    // instruction (vs 8 float FMAs per instruction in the float kernel).
    //
    // Pre-packed block layout (276 bytes):
    //   Offset 0-15:   scales[16]   (4-bit scale low, 4-bit min high)
    //   Offset 16-17:  d            (fp16)
    //   Offset 18-19:  dmin         (fp16)
    //   Offset 20-275: qs_expanded[256] (each byte is 0-3, in element order)
    //
    // For each 16-element group g with scale dl and min ml:
    //   sum_xq = d * sum(qs[i] * q2[i])   via maddubs
    //   sum_x  = d * bsums[g]             via madd (mins * bsums)
    //   dot   += dl * sum_xq - ml * sum_x
    float dotProductQ2_K_PrePacked_Q8_AVX2(const uint8_t *prepackedBlock,
                                           const tinycoder::Q8KBlock *q8) {
        auto halfToFloat = [](uint16_t h) -> float {
            uint32_t sign = (h >> 15) & 1;
            uint32_t exp = (h >> 10) & 0x1F;
            uint32_t mant = h & 0x3FF;
            uint32_t f32;
            if (exp == 0) {
                if (mant == 0) {
                    f32 = sign << 31;
                } else {
                    int n = 0;
                    while ((mant & 0x200) == 0 && n < 10) {
                        mant <<= 1;
                        n++;
                    }
                    mant &= 0x3FF;
                    uint32_t mant_low = mant - 512;
                    exp = 112 - n;
                    f32 = (sign << 31) | (exp << 23) | (mant_low << 14);
                }
            } else if (exp == 31) {
                f32 = (sign << 31) | (0xFF << 23) | (mant << 13);
            } else {
                exp = exp + (127 - 15);
                f32 = (sign << 31) | (exp << 23) | (mant << 13);
            }
            float result;
            std::memcpy(&result, &f32, sizeof(float));
            return result;
        };

        const float d = q8->d;
        const float dq = halfToFloat(*(const uint16_t *) (prepackedBlock + 16));
        const float dmin = halfToFloat(*(const uint16_t *) (prepackedBlock + 18));
        const uint8_t *scales = prepackedBlock;
        const uint8_t *qs_expanded = prepackedBlock + 20;

        __m256 acc = _mm256_setzero_ps();

        // Fold the min term: acc += -dmin * d * sum_g mins[g] * bsums[g].
        // mins are 4-bit (0-15), bsums are int16. madd_epi16 -> int32.
        {
            __m128i mins_and_scales = loadu128(scales);
            // Extract high nibble of each byte: (scales >> 4) & 0xF
            __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), _mm_set1_epi8(0xF));
            // Sign-extend to 16-bit
            __m256i mins = _mm256_cvtepi8_epi16(mins8);
            __m256i prod = _mm256_madd_epi16(mins, loadu256(q8->bsums));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(-dmin * d), _mm256_cvtepi32_ps(prod), acc);
        }

        // Scale shuffle table (q3k pattern): for each 16-element group, duplicate
        // its 16-bit scale across 8 int16 lanes. scales_shuf holds 16-bit scales,
        // so each scale occupies 2 consecutive bytes (low, high).
        static const uint8_t k_shuffle[128] = {
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                2,
                3,
                2,
                3,
                2,
                3,
                2,
                3,
                2,
                3,
                2,
                3,
                2,
                3,
                2,
                3,
                4,
                5,
                4,
                5,
                4,
                5,
                4,
                5,
                4,
                5,
                4,
                5,
                4,
                5,
                4,
                5,
                6,
                7,
                6,
                7,
                6,
                7,
                6,
                7,
                6,
                7,
                6,
                7,
                6,
                7,
                6,
                7,
                8,
                9,
                8,
                9,
                8,
                9,
                8,
                9,
                8,
                9,
                8,
                9,
                8,
                9,
                8,
                9,
                10,
                11,
                10,
                11,
                10,
                11,
                10,
                11,
                10,
                11,
                10,
                11,
                10,
                11,
                10,
                11,
                12,
                13,
                12,
                13,
                12,
                13,
                12,
                13,
                12,
                13,
                12,
                13,
                12,
                13,
                12,
                13,
                14,
                15,
                14,
                15,
                14,
                15,
                14,
                15,
                14,
                15,
                14,
                15,
                14,
                15,
                14,
                15,
        };

        // Optimization: pre-load all 4 shuffle vectors into registers before the
        // inner loop to avoid redundant _mm256_loadu_si256 in the inner loop.
        __m256i k_shuf[4] = {
                loadu256(k_shuffle + 0),
                loadu256(k_shuffle + 32),
                loadu256(k_shuffle + 64),
                loadu256(k_shuffle + 96),
        };

        // Load all 16 scale bytes once. scales_shuf[0] holds scales 0-7 (16-bit),
        // scales_shuf[1] holds scales 8-15.
        __m128i sc128 = loadu128(scales);
        __m128i scales8 = _mm_and_si128(sc128, _mm_set1_epi8(0xF));
        __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
        __m128i slo = _mm256_extracti128_si256(scales16, 0);
        __m128i shi = _mm256_extracti128_si256(scales16, 1);
        __m256i scales_shuf[2] = {
                _mm256_set_m128i(slo, slo),
                _mm256_set_m128i(shi, shi),
        };

        for (int n = 0; n < 256; n += 128) {
            const int chunk = n / 128;// 0 or 1
            __m256i sumi = _mm256_setzero_si256();

            // 4 sub-chunks of 32 elements each = 128 elements.
            // sub 0 -> groups 0,1 (scales 0,1) -> k_shuffle + 0
            // sub 1 -> groups 2,3 (scales 2,3) -> k_shuffle + 32
            // sub 2 -> groups 4,5 (scales 4,5) -> k_shuffle + 64
            // sub 3 -> groups 6,7 (scales 6,7) -> k_shuffle + 96
            for (int sub = 0; sub < 4; ++sub) {
                __m256i q2 = loadu256(qs_expanded + sub * 32);
                __m256i q8v = loadu256(&q8->qs[n + sub * 32]);
                // q2 values are 0-3 (unsigned), q8 are int8 (signed).
                // maddubs treats the first operand as unsigned, second as signed.
                __m256i p = _mm256_maddubs_epi16(q2, q8v);
                __m256i shuf = k_shuf[sub];
                p = _mm256_madd_epi16(_mm256_shuffle_epi8(scales_shuf[chunk], shuf), p);
                sumi = _mm256_add_epi32(sumi, p);
            }

            // acc += dq * d * sumi
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dq * d), _mm256_cvtepi32_ps(sumi), acc);

            qs_expanded += 128;
        }

        // Horizontal sum of 8-wide accumulator
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 sum128 = _mm_add_ps(lo, hi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        return _mm_cvtss_f32(sum128);
    }

}// namespace tinycoder::simd
#endif// __AVX2__ && __FMA__
