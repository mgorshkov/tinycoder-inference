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

// AVX2 grouped GEMV for per-head MLA slices and the multi-group batch.

#include "SIMDMatMulVecAVX2Common.hpp"

#if defined(__AVX2__) && defined(__FMA__)
namespace tinycoder::simd {

    static inline const uint64_t *q5BitExpandTable();


    // Expand a Q5_0 row to unsigned 5-bit values in 0..31.  The int8 dot
    // subtracts the -16 centering through the block activation sum (`bias` from
    // quantizeQ8_0RowAVX2), so the weight loop saves the subtract and keeps the
    // values in the range maddubs wants for
    // its unsigned operand.
    static inline void q5_0RowToUInt5(const uint8_t *row, uint32_t cols,
                                      uint8_t *out) {
        const uint32_t blocks = cols / 32;
        const __m128i lowmask = _mm_set1_epi8(0x0F);
        const uint64_t *texp = q5BitExpandTable();
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t *blk = row + static_cast<uint64_t>(b) * 22;
            uint32_t qh;
            std::memcpy(&qh, blk + 2, sizeof(uint32_t));
            const __m128i qsv = _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(blk + 6));
            const __m128i lo = _mm_and_si128(qsv, lowmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qsv, 4), lowmask);
            const __m128i xh0 = _mm_set_epi64x(
                    static_cast<long long>(texp[(qh >> 8) & 0xFF]),
                    static_cast<long long>(texp[qh & 0xFF]));
            const __m128i xh1 = _mm_set_epi64x(
                    static_cast<long long>(texp[(qh >> 24) & 0xFF]),
                    static_cast<long long>(texp[(qh >> 16) & 0xFF]));
            _mm_storeu_si128(
                    reinterpret_cast<__m128i *>(out + b * 32),
                    _mm_or_si128(lo, xh0));
            _mm_storeu_si128(
                    reinterpret_cast<__m128i *>(out + b * 32 + 16),
                    _mm_or_si128(hi, xh1));
        }
    }

    // Vectorised Q8_0 row quantiser with the same arithmetic as
    // (a scalar version dominated the earlier int8 Q5_0 attempt).  `bias`
    // receives one 8-lane int32 vector per 32-weight block whose first lane is
    // 16 * sum(xq); subtracting it from the integer block dot removes the
    // unsigned 5-bit center without a per-block horizontal sum.
    static inline void quantizeQ8_0RowAVX2(const float *x, uint32_t cols,
                                           int8_t *xq, int32_t *bias,
                                           float *xd) {
        const uint32_t blocks = cols / 32;
        const __m256 sgn = _mm256_set1_ps(-0.0f);
        const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const __m256i lim = _mm256_set1_epi32(127);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i one16 = _mm256_set1_epi16(1);
        for (uint32_t b = 0; b < blocks; ++b) {
            const float *xb = x + b * 32;
            __m256 mx = _mm256_setzero_ps();
            __m256 mv = _mm256_setzero_ps();
            for (int i = 0; i < 4; ++i) {
                const __m256 v = _mm256_loadu_ps(xb + 8 * i);
                const __m256 av = _mm256_andnot_ps(sgn, v);
                const __m256 gt = _mm256_cmp_ps(av, mx, _CMP_GT_OQ);
                mx = _mm256_blendv_ps(mx, av, gt);
                mv = _mm256_blendv_ps(mv, v, gt);
            }
            alignas(32) float av[8];
            alignas(32) float vv[8];
            _mm256_store_ps(av, mx);
            _mm256_store_ps(vv, mv);
            int best = 0;
            for (int i = 1; i < 8; ++i)
                if (av[i] > av[best]) best = i;
            int8_t *dst = xq + b * 32;
            int32_t *dstBias = bias ? bias + b * 8 : nullptr;
            if (av[best] == 0.0f) {
                xd[b] = 0.0f;
                std::memset(dst, 0, 32);
                if (dstBias) std::memset(dstBias, 0, 8 * sizeof(int32_t));
                continue;
            }
            const float iscale = -127.0f / vv[best];
            xd[b] = 1.0f / iscale;
            const __m256 isv = _mm256_set1_ps(iscale);
            __m256i q[4];
            for (int i = 0; i < 4; ++i) {
                q[i] = _mm256_min_epi32(
                        _mm256_cvtps_epi32(
                                _mm256_mul_ps(_mm256_loadu_ps(xb + 8 * i), isv)),
                        lim);
            }
            const __m256i p01 = _mm256_packs_epi32(q[0], q[1]);
            const __m256i p23 = _mm256_packs_epi32(q[2], q[3]);
            __m256i p = _mm256_packs_epi16(p01, p23);
            p = _mm256_permutevar8x32_epi32(p, order);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), p);
            if (dstBias) {
                const __m256i s32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones8, p), one16);
                __m128i s = _mm_add_epi32(
                        _mm256_castsi256_si128(s32),
                        _mm256_extracti128_si256(s32, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                for (int i = 0; i < 8; ++i) dstBias[i] = 0;
                dstBias[0] = 16 * _mm_cvtsi128_si32(s);
            }
        }
    }



    // Expand 8 qh bits into 8 bytes of 0x00 / 0x10.  A 256-entry table
    // turns one byte of qh into its 8 high-bit bytes without a scalar loop.
    static inline const uint64_t *q5BitExpandTable() {
        static const auto table = [] {
            struct T {
                uint64_t v[256]{};
            } t;
            for (int b = 0; b < 256; ++b) {
                uint64_t x = 0;
                for (int j = 0; j < 8; ++j)
                    if ((b >> j) & 1) x |= static_cast<uint64_t>(0x10) << (8 * j);
                t.v[b] = x;
            }
            return t;
        }();
        return table.v;
    }

    // Decode a Q5_0 row to the float layout the reference dot uses:
    // per 32-weight block, the 16 low-nibble weights first and the 16
    // high-nibble weights second (dotProductQ5_0's x[j] / x[j+16] split).
    static inline void q5_0RowToFloats(const uint8_t *row, uint32_t cols,
                                       float *out) {
        const uint32_t blocks = cols / 32;
        const __m128i lowmask = _mm_set1_epi8(0x0F);
        const __m128i sixteen = _mm_set1_epi8(16);
        const uint64_t *texp = q5BitExpandTable();
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t *blk = row + static_cast<uint64_t>(b) * 22;
            const float d = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                    *reinterpret_cast<const uint16_t *>(blk));
            uint32_t qh;
            std::memcpy(&qh, blk + 2, sizeof(uint32_t));
            const __m128i qsv = _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(blk + 6));
            __m128i lo = _mm_and_si128(qsv, lowmask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(qsv, 4), lowmask);
            const __m128i xh0 = _mm_set_epi64x(
                    static_cast<long long>(texp[(qh >> 8) & 0xFF]),
                    static_cast<long long>(texp[qh & 0xFF]));
            const __m128i xh1 = _mm_set_epi64x(
                    static_cast<long long>(texp[(qh >> 24) & 0xFF]),
                    static_cast<long long>(texp[(qh >> 16) & 0xFF]));
            lo = _mm_sub_epi8(_mm_or_si128(lo, xh0), sixteen);
            hi = _mm_sub_epi8(_mm_or_si128(hi, xh1), sixteen);
            const __m256 dv = _mm256_set1_ps(d);
            const __m256i l0 = _mm256_cvtepi8_epi32(lo);
            const __m256i l1 =
                    _mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8));
            const __m256i h0 = _mm256_cvtepi8_epi32(hi);
            const __m256i h1 =
                    _mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8));
            _mm256_storeu_ps(out + b * 32 + 0,
                             _mm256_mul_ps(_mm256_cvtepi32_ps(l0), dv));
            _mm256_storeu_ps(out + b * 32 + 8,
                             _mm256_mul_ps(_mm256_cvtepi32_ps(l1), dv));
            _mm256_storeu_ps(out + b * 32 + 16,
                             _mm256_mul_ps(_mm256_cvtepi32_ps(h0), dv));
            _mm256_storeu_ps(out + b * 32 + 24,
                             _mm256_mul_ps(_mm256_cvtepi32_ps(h1), dv));
        }
    }

    // Decode the 12 scale/min bytes of a Q4_K block into eight float scales
    // (d * scv) and eight float mins (dmin * mv) with packed integer tricks.
    // The scalar per-subblock if/else did 8 branches and 8 int-to-float
    // converts per block; this is 4 masks/shifts + two byte-to-dword extends.
    static inline void q4kScaleMin_AVX2(const uint8_t *scales, float d, float dmin,
                                        __m256 &ds, __m256 &mn) {
        uint32_t w0, w1, w2;
        std::memcpy(&w0, scales, 4);
        std::memcpy(&w1, scales + 4, 4);
        std::memcpy(&w2, scales + 8, 4);
        const uint32_t scLo = w0 & 0x3f3f3f3fu;
        const uint32_t scHi = (w2 & 0x0f0f0f0fu) | ((w0 >> 2) & 0x30303030u);
        const uint32_t mvLo = w1 & 0x3f3f3f3fu;
        const uint32_t mvHi = ((w2 >> 4) & 0x0f0f0f0fu) | ((w1 >> 2) & 0x30303030u);
        const uint64_t sc64 = static_cast<uint64_t>(scLo) |
                              (static_cast<uint64_t>(scHi) << 32);
        const uint64_t mv64 = static_cast<uint64_t>(mvLo) |
                              (static_cast<uint64_t>(mvHi) << 32);
        const __m128i sc8 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i *>(&sc64));
        const __m128i mv8 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i *>(&mv64));
        ds = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sc8)),
                _mm256_set1_ps(d));
        mn = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mv8)),
                _mm256_set1_ps(dmin));
    }

    static inline void q4kRowDotMulti_AVX2(
            const uint8_t *row, const tinycoder::Q8KBlock *q8Base,
            size_t q8TokenStrideBlocks, uint32_t nTokens, uint32_t blocks,
            float *out, size_t outStride);

    // AVX2 dot for ONE Q4_K row against one Q8_K activation array.  Uses the
    // integer-domain multi-token kernel with one token: its int16 sub-block
    // scales replace eight float conversions per block, measured faster on the
    // decode expert rows than the former per-sub-block float path.
    static inline float q4kRowDot_AVX2(const uint8_t *row,
                                       const tinycoder::Q8KBlock *q8,
                                       uint32_t blocks) {
        float r = 0.0f;
        q4kRowDotMulti_AVX2(row, q8, 1, 1, blocks, &r, 1);
        return r;
    }

    // Multi-token Q4_K row: decode each weight block's scales, mins and nibble
    // vectors once, then dot every token's Q8_K block against that setup.
    // Sub-block products accumulate in int32 (madd_epi16 by a broadcast 6-bit
    // scale; the min term folds through a duplicated min vector), so each
    // token-block pays two float converts instead of eight and one scale
    // multiply per block instead of per sub-block.
    // out[t * outStride] = dot(row, token t).
    static inline void q4kRowDotMulti_AVX2(
            const uint8_t *row, const tinycoder::Q8KBlock *q8Base,
            size_t q8TokenStrideBlocks, uint32_t nTokens, uint32_t blocks,
            float *out, size_t outStride) {
        static constexpr uint32_t Q4K_BLOCK_BYTES = 144;
        const __m256i lowmask = _mm256_set1_epi8(0x0F);
        alignas(32) __m256 accStack[16];
        Vector256 accHeap;
        __m256 *acc;
        if (nTokens <= 16) {
            acc = accStack;
            for (uint32_t t = 0; t < nTokens; ++t)
                acc[t] = _mm256_setzero_ps();
        } else {
            accHeap.assign(nTokens, _mm256_setzero_ps());
            acc = accHeap.data();
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t *block =
                    row + static_cast<uint64_t>(b) * Q4K_BLOCK_BYTES;
            if (b + 2 < blocks) {
                _mm_prefetch(reinterpret_cast<const char *>(
                                     block + 2 * Q4K_BLOCK_BYTES),
                             _MM_HINT_T0);
            }
            const float d = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                    *reinterpret_cast<const uint16_t *>(block));
            const float dmin = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                    *reinterpret_cast<const uint16_t *>(block + 2));
            const uint8_t *scales = block + 4;
            const uint8_t *qs = block + 16;
            uint32_t w0, w1, w2;
            std::memcpy(&w0, scales, 4);
            std::memcpy(&w1, scales + 4, 4);
            std::memcpy(&w2, scales + 8, 4);
            const uint32_t scLo = w0 & 0x3f3f3f3fu;
            const uint32_t scHi = (w2 & 0x0f0f0f0fu) | ((w0 >> 2) & 0x30303030u);
            const uint32_t mvLo = w1 & 0x3f3f3f3fu;
            const uint32_t mvHi =
                    ((w2 >> 4) & 0x0f0f0f0fu) | ((w1 >> 2) & 0x30303030u);
            const uint64_t sc64 = static_cast<uint64_t>(scLo) |
                                  (static_cast<uint64_t>(scHi) << 32);
            const uint64_t mv64 = static_cast<uint64_t>(mvLo) |
                                  (static_cast<uint64_t>(mvHi) << 32);
            const __m128i sc8 = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i *>(&sc64));
            const __m128i mv8 = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i *>(&mv64));
            const __m128i sc16x = _mm_cvtepu8_epi16(sc8);
            const __m128i mv16x = _mm_cvtepu8_epi16(mv8);
            alignas(16) int16_t sc16[8];
            _mm_store_si128(reinterpret_cast<__m128i *>(sc16), sc16x);
            const __m256i mvDup = _mm256_set_m128i(
                    _mm_unpackhi_epi16(mv16x, mv16x),
                    _mm_unpacklo_epi16(mv16x, mv16x));
            __m256i nv[8];
            for (int h = 0; h < 4; ++h) {
                const __m256i bv = loadu256(qs + 32 * h);
                nv[2 * h] = _mm256_and_si256(bv, lowmask);
                nv[2 * h + 1] =
                        _mm256_and_si256(_mm256_srli_epi16(bv, 4), lowmask);
            }
            for (uint32_t t = 0; t < nTokens; ++t) {
                const tinycoder::Q8KBlock &q =
                        q8Base[static_cast<size_t>(t) * q8TokenStrideBlocks + b];
                __m256i accS = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i) {
                    const __m256i xraw = loadu256(q.qs + i * 32);
                    const __m256i prod = _mm256_maddubs_epi16(nv[i], xraw);
                    accS = _mm256_add_epi32(
                            accS, _mm256_madd_epi16(
                                          prod, _mm256_set1_epi16(sc16[i])));
                }
                const __m256i accM = _mm256_madd_epi16(
                        loadu256(q.bsums), mvDup);
                __m256 v = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(accS),
                        _mm256_set1_ps(d * q.d), acc[t]);
                v = _mm256_fnmadd_ps(
                        _mm256_cvtepi32_ps(accM),
                        _mm256_set1_ps(dmin * q.d), v);
                acc[t] = v;
            }
        }
        for (uint32_t t = 0; t < nTokens; ++t) {
            __m128 lo = _mm256_castps256_ps128(acc[t]);
            __m128 hi = _mm256_extractf128_ps(acc[t], 1);
            __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
            ss = _mm_hadd_ps(ss, ss);
            out[static_cast<size_t>(t) * outStride] = _mm_cvtss_f32(ss);
        }
    }

    // AVX2 dot for ONE Q6_K row against one Q8_K activation block array.
    // The grouped GEMV used the scalar GGMLDequantize::dotProductQ6_K_Q8K per
    // row; this is the same arithmetic as the batch kernel's blockDot, so the
    // per-head `vb` projection stops running at scalar speed.
    static inline float q6kRowDot_AVX2(const uint8_t *row, const tinycoder::Q8KBlock *q8,
                                       uint32_t blocks) {
        const __m256i mask3 = _mm256_set1_epi8(0x03);
        const __m256i lowmask = _mm256_set1_epi8(0x0F);
        // k_shuffle[sub] = (4s,4s+1) x8 then (4s+2,4s+3) x8.
        struct KShuf {
            uint8_t v[128];
        };
        static const KShuf k_tbl = [] {
            KShuf t{};
            for (int sub = 0; sub < 4; ++sub) {
                for (int k = 0; k < 16; ++k) {
                    t.v[sub * 32 + k] =
                            static_cast<uint8_t>(4 * sub + (k & 1));
                    t.v[sub * 32 + 16 + k] =
                            static_cast<uint8_t>(4 * sub + 2 + (k & 1));
                }
            }
            return t;
        }();
        __m256i k_shuf[4] = {
                loadu256(k_tbl.v + 0),
                loadu256(k_tbl.v + 32),
                loadu256(k_tbl.v + 64),
                loadu256(k_tbl.v + 96),
        };
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t *block = row + static_cast<uint64_t>(b) * 210;
            const float d = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                    *reinterpret_cast<const uint16_t *>(block + 208));
            const uint8_t *ql = block;
            const uint8_t *qh = block + 128;
            const int8_t *sc = reinterpret_cast<const int8_t *>(block + 192);
            __m256i s16 = _mm256_cvtepi8_epi16(
                    loadu128(sc));
            __m128i slo = _mm256_extracti128_si256(s16, 0);
            __m128i shi = _mm256_extracti128_si256(s16, 1);
            __m256i scales_shuf[2] = {_mm256_set_m128i(slo, slo),
                                      _mm256_set_m128i(shi, shi)};
            __m256i w[8];
            for (int sub = 0; sub < 8; ++sub) {
                const uint8_t *qsrc = ql + 32 * (sub & 1) + 64 * (sub >> 2);
                __m256i qb = loadu256(qsrc);
                __m256i qlq = ((sub & 2) == 0)
                                      ? _mm256_and_si256(qb, lowmask)
                                      : _mm256_and_si256(
                                                _mm256_srli_epi16(qb, 4), lowmask);
                const uint8_t *qhsrc = qh + 32 * (sub >> 2);
                __m256i qhb = loadu256(qhsrc);
                __m256i qhi = _mm256_and_si256(
                        _mm256_srli_epi16(qhb, 2 * (sub & 3)), mask3);
                w[sub] = _mm256_or_si256(qlq, _mm256_slli_epi16(qhi, 4));
            }
            const tinycoder::Q8KBlock &q = q8[b];
            __m256i xv[8];
            for (int i = 0; i < 8; ++i) {
                xv[i] = loadu256(q.qs + i * 32);
            }
            __m256i bprod = _mm256_madd_epi16(
                    s16, loadu256(q.bsums));
            __m256 blk = _mm256_mul_ps(
                    _mm256_set1_ps(-32.0f * d * q.d),
                    _mm256_cvtepi32_ps(bprod));
            for (int chunk = 0; chunk < 2; ++chunk) {
                __m256i sumi = _mm256_setzero_si256();
                for (int sub = 0; sub < 4; ++sub) {
                    const int idx = chunk * 4 + sub;
                    __m256i p = _mm256_maddubs_epi16(w[idx], xv[idx]);
                    p = _mm256_madd_epi16(
                            _mm256_shuffle_epi8(scales_shuf[chunk], k_shuf[sub]),
                            p);
                    sumi = _mm256_add_epi32(sumi, p);
                }
                blk = _mm256_fmadd_ps(_mm256_set1_ps(d * q.d),
                                      _mm256_cvtepi32_ps(sumi), blk);
            }
            acc = _mm256_add_ps(acc, blk);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
        ss = _mm_hadd_ps(ss, ss);
        return _mm_cvtss_f32(ss);
    }

    // Multi-token Q6_K row with the block setup (scale shuffles and eight w'
    // planes) decoded once per row block and reused across the prompt.
    static inline void q6kRowDotMulti_AVX2(
            const uint8_t *row, const tinycoder::Q8KBlock *q8Base,
            size_t q8TokenStrideBlocks, uint32_t nTokens, uint32_t blocks,
            float *out, size_t outStride) {
        const __m256i mask3 = _mm256_set1_epi8(0x03);
        const __m256i lowmask = _mm256_set1_epi8(0x0F);
        struct KShuf {
            uint8_t v[128];
        };
        static const KShuf k_tbl = [] {
            KShuf t{};
            for (int sub = 0; sub < 4; ++sub) {
                for (int k = 0; k < 16; ++k) {
                    t.v[sub * 32 + k] =
                            static_cast<uint8_t>(4 * sub + (k & 1));
                    t.v[sub * 32 + 16 + k] =
                            static_cast<uint8_t>(4 * sub + 2 + (k & 1));
                }
            }
            return t;
        }();
        const __m256i k_shuf[4] = {
                loadu256(k_tbl.v + 0),
                loadu256(k_tbl.v + 32),
                loadu256(k_tbl.v + 64),
                loadu256(k_tbl.v + 96),
        };
        alignas(32) __m256 accStack[16];
        Vector256 accHeap;
        __m256 *acc;
        if (nTokens <= 16) {
            acc = accStack;
            for (uint32_t t = 0; t < nTokens; ++t)
                acc[t] = _mm256_setzero_ps();
        } else {
            accHeap.assign(nTokens, _mm256_setzero_ps());
            acc = accHeap.data();
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t *block = row + static_cast<uint64_t>(b) * 210;
            const float d = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                    *reinterpret_cast<const uint16_t *>(block + 208));
            const uint8_t *ql = block;
            const uint8_t *qh = block + 128;
            const int8_t *sc = reinterpret_cast<const int8_t *>(block + 192);
            __m256i s16 = _mm256_cvtepi8_epi16(
                    loadu128(sc));
            __m128i slo = _mm256_extracti128_si256(s16, 0);
            __m128i shi = _mm256_extracti128_si256(s16, 1);
            __m256i scales_shuf[2] = {_mm256_set_m128i(slo, slo),
                                      _mm256_set_m128i(shi, shi)};
            __m256i qlq4[4];
            for (int h = 0; h < 4; ++h) {
                qlq4[h] = loadu256(ql + 32 * h);
            }
            __m256i qhb2[2];
            for (int h = 0; h < 2; ++h) {
                qhb2[h] = loadu256(qh + 32 * h);
            }
            __m256i w[8];
            for (int sub = 0; sub < 8; ++sub) {
                __m256i qb = qlq4[(sub & 1) + 2 * (sub >> 2)];
                __m256i qlq = ((sub & 2) == 0)
                                      ? _mm256_and_si256(qb, lowmask)
                                      : _mm256_and_si256(
                                                _mm256_srli_epi16(qb, 4), lowmask);
                __m256i qhi = _mm256_and_si256(
                        _mm256_srli_epi16(qhb2[sub >> 2], 2 * (sub & 3)), mask3);
                w[sub] = _mm256_or_si256(qlq, _mm256_slli_epi16(qhi, 4));
            }
            for (uint32_t t = 0; t < nTokens; ++t) {
                const tinycoder::Q8KBlock &q =
                        q8Base[static_cast<size_t>(t) * q8TokenStrideBlocks + b];
                __m256i xv[8];
                for (int i = 0; i < 8; ++i) {
                    xv[i] = loadu256(q.qs + i * 32);
                }
                __m256i bprod = _mm256_madd_epi16(
                        s16, loadu256(q.bsums));
                __m256 blk = _mm256_mul_ps(
                        _mm256_set1_ps(-32.0f * d * q.d),
                        _mm256_cvtepi32_ps(bprod));
                for (int chunk = 0; chunk < 2; ++chunk) {
                    __m256i sumi = _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; ++sub) {
                        const int idx = chunk * 4 + sub;
                        __m256i p = _mm256_maddubs_epi16(w[idx], xv[idx]);
                        p = _mm256_madd_epi16(
                                _mm256_shuffle_epi8(scales_shuf[chunk], k_shuf[sub]),
                                p);
                        sumi = _mm256_add_epi32(sumi, p);
                    }
                    blk = _mm256_fmadd_ps(_mm256_set1_ps(d * q.d),
                                          _mm256_cvtepi32_ps(sumi), blk);
                }
                acc[t] = _mm256_add_ps(acc[t], blk);
            }
        }
        for (uint32_t t = 0; t < nTokens; ++t) {
            __m128 lo = _mm256_castps256_ps128(acc[t]);
            __m128 hi = _mm256_extractf128_ps(acc[t], 1);
            __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
            ss = _mm_hadd_ps(ss, ss);
            out[static_cast<size_t>(t) * outStride] = _mm_cvtss_f32(ss);
        }
    }

    // Four-row variants of the multi-token K-quant row dots.  The single-row
    // kernels above read the whole Q8_K activation row once per matrix row
    // (292 B per block against 144-210 B of weights), which made the grouped
    // batch GEMMs activation-bandwidth bound: one 6156x6144 v_b prefill read
    // ~48 GB of Q8_K blocks per forward on GigaChat q6_K.  Processing four
    // rows of the same group against one activation load cuts that traffic
    // four-fold without changing any row's block order (the result stays
    // bit-identical).
    static inline void q4kRowDotMulti4_AVX2(
            const uint8_t *const rows[4], const tinycoder::Q8KBlock *q8Base,
            size_t q8TokenStrideBlocks, uint32_t nTokens, uint32_t blocks,
            float *out, size_t outStride) {
        constexpr uint32_t R = 4;
        const __m256i lowmask = _mm256_set1_epi8(0x0F);
        struct Q4KSetup {
            float d;
            float dmin;
            alignas(16) int16_t sc16[8];
            __m256i mvDup;
            __m256i nv[8];
        };
        alignas(32) __m256 accStack[64];
        Vector256 accHeap;
        __m256 *acc;
        if (R * nTokens <= 64) {
            acc = accStack;
            for (uint32_t i = 0; i < R * nTokens; ++i)
                accStack[i] = _mm256_setzero_ps();
        } else {
            accHeap.assign(static_cast<size_t>(R) * nTokens,
                           _mm256_setzero_ps());
            acc = accHeap.data();
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            Q4KSetup st[R];
            for (uint32_t r = 0; r < R; ++r) {
                const uint8_t *block =
                        rows[r] + static_cast<uint64_t>(b) * 144;
                if (b + 2 < blocks) {
                    _mm_prefetch(
                            reinterpret_cast<const char *>(
                                    rows[r] + static_cast<uint64_t>(b + 2) * 144),
                            _MM_HINT_T0);
                }
                st[r].d = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                        *reinterpret_cast<const uint16_t *>(block));
                st[r].dmin = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                        *reinterpret_cast<const uint16_t *>(block + 2));
                const uint8_t *scales = block + 4;
                const uint8_t *qs = block + 16;
                uint32_t w0, w1, w2;
                std::memcpy(&w0, scales, 4);
                std::memcpy(&w1, scales + 4, 4);
                std::memcpy(&w2, scales + 8, 4);
                const uint32_t scLo = w0 & 0x3f3f3f3fu;
                const uint32_t scHi =
                        (w2 & 0x0f0f0f0fu) | ((w0 >> 2) & 0x30303030u);
                const uint32_t mvLo = w1 & 0x3f3f3f3fu;
                const uint32_t mvHi =
                        ((w2 >> 4) & 0x0f0f0f0fu) | ((w1 >> 2) & 0x30303030u);
                const uint64_t sc64 = static_cast<uint64_t>(scLo) |
                                      (static_cast<uint64_t>(scHi) << 32);
                const uint64_t mv64 = static_cast<uint64_t>(mvLo) |
                                      (static_cast<uint64_t>(mvHi) << 32);
                const __m128i sc8 = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i *>(&sc64));
                const __m128i mv8 = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i *>(&mv64));
                const __m128i sc16x = _mm_cvtepu8_epi16(sc8);
                const __m128i mv16x = _mm_cvtepu8_epi16(mv8);
                _mm_store_si128(
                        reinterpret_cast<__m128i *>(st[r].sc16), sc16x);
                st[r].mvDup = _mm256_set_m128i(
                        _mm_unpackhi_epi16(mv16x, mv16x),
                        _mm_unpacklo_epi16(mv16x, mv16x));
                for (int h = 0; h < 4; ++h) {
                    const __m256i bv = loadu256(qs + 32 * h);
                    st[r].nv[2 * h] = _mm256_and_si256(bv, lowmask);
                    st[r].nv[2 * h + 1] = _mm256_and_si256(
                            _mm256_srli_epi16(bv, 4), lowmask);
                }
            }
            for (uint32_t t = 0; t < nTokens; ++t) {
                const tinycoder::Q8KBlock &q =
                        q8Base[static_cast<size_t>(t) * q8TokenStrideBlocks + b];
                __m256i accS[R];
                for (uint32_t r = 0; r < R; ++r)
                    accS[r] = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i) {
                    // One activation sub-block load serves all four rows.
                    const __m256i xraw = loadu256(q.qs + i * 32);
                    for (uint32_t r = 0; r < R; ++r) {
                        const __m256i prod =
                                _mm256_maddubs_epi16(st[r].nv[i], xraw);
                        accS[r] = _mm256_add_epi32(
                                accS[r],
                                _mm256_madd_epi16(
                                        prod,
                                        _mm256_set1_epi16(st[r].sc16[i])));
                    }
                }
                const __m256i bsums = loadu256(q.bsums);
                for (uint32_t r = 0; r < R; ++r) {
                    const __m256i accM =
                            _mm256_madd_epi16(bsums, st[r].mvDup);
                    const size_t ai = static_cast<size_t>(r) * nTokens + t;
                    __m256 v = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(accS[r]),
                            _mm256_set1_ps(st[r].d * q.d), acc[ai]);
                    v = _mm256_fnmadd_ps(
                            _mm256_cvtepi32_ps(accM),
                            _mm256_set1_ps(st[r].dmin * q.d), v);
                    acc[ai] = v;
                }
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t t = 0; t < nTokens; ++t) {
                __m256 v = acc[static_cast<size_t>(r) * nTokens + t];
                __m128 lo = _mm256_castps256_ps128(v);
                __m128 hi = _mm256_extractf128_ps(v, 1);
                __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                        _mm_add_ps(lo, hi));
                ss = _mm_hadd_ps(ss, ss);
                out[static_cast<size_t>(t) * outStride + r] =
                        _mm_cvtss_f32(ss);
            }
        }
    }

    static inline void q6kRowDotMulti4_AVX2(
            const uint8_t *const *rows, const tinycoder::Q8KBlock *q8Base,
            size_t q8TokenStrideBlocks, uint32_t nTokens, uint32_t blocks,
            float *out, size_t outStride) {
        constexpr uint32_t R = 4;
        const __m256i mask3 = _mm256_set1_epi8(0x03);
        const __m256i lowmask = _mm256_set1_epi8(0x0F);
        struct KShuf {
            uint8_t v[128];
        };
        static const KShuf k_tbl = [] {
            KShuf t{};
            for (int sub = 0; sub < 4; ++sub) {
                for (int k = 0; k < 16; ++k) {
                    t.v[sub * 32 + k] =
                            static_cast<uint8_t>(4 * sub + (k & 1));
                    t.v[sub * 32 + 16 + k] =
                            static_cast<uint8_t>(4 * sub + 2 + (k & 1));
                }
            }
            return t;
        }();
        const __m256i k_shuf[4] = {
                loadu256(k_tbl.v + 0), loadu256(k_tbl.v + 32),
                loadu256(k_tbl.v + 64), loadu256(k_tbl.v + 96)};
        struct Q6KSetup {
            float d;
            __m256i s16;
            __m256i scales_shuf[2];
            __m256i w[8];
        };
        alignas(32) __m256 accStack[64];
        Vector256 accHeap;
        __m256 *acc;
        if (R * nTokens <= 64) {
            acc = accStack;
            for (uint32_t i = 0; i < R * nTokens; ++i)
                accStack[i] = _mm256_setzero_ps();
        } else {
            accHeap.assign(static_cast<size_t>(R) * nTokens,
                           _mm256_setzero_ps());
            acc = accHeap.data();
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            Q6KSetup st[R];
            for (uint32_t r = 0; r < R; ++r) {
                const uint8_t *block =
                        rows[r] + static_cast<uint64_t>(b) * 210;
                if (b + 2 < blocks) {
                    _mm_prefetch(
                            reinterpret_cast<const char *>(
                                    rows[r] + static_cast<uint64_t>(b + 2) * 210),
                            _MM_HINT_T0);
                }
                st[r].d = tinycoder::GGMLDequantize::halfToFloatBranchFree(
                        *reinterpret_cast<const uint16_t *>(block + 208));
                const uint8_t *ql = block;
                const uint8_t *qh = block + 128;
                const int8_t *sc =
                        reinterpret_cast<const int8_t *>(block + 192);
                st[r].s16 = _mm256_cvtepi8_epi16(loadu128(sc));
                __m128i slo = _mm256_extracti128_si256(st[r].s16, 0);
                __m128i shi = _mm256_extracti128_si256(st[r].s16, 1);
                st[r].scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st[r].scales_shuf[1] = _mm256_set_m128i(shi, shi);
                __m256i qlq4[4];
                for (int h = 0; h < 4; ++h) qlq4[h] = loadu256(ql + 32 * h);
                __m256i qhb2[2];
                for (int h = 0; h < 2; ++h) qhb2[h] = loadu256(qh + 32 * h);
                for (int sub = 0; sub < 8; ++sub) {
                    const __m256i qb = qlq4[(sub & 1) + 2 * (sub >> 2)];
                    const __m256i qlq =
                            ((sub & 2) == 0)
                                    ? _mm256_and_si256(qb, lowmask)
                                    : _mm256_and_si256(
                                              _mm256_srli_epi16(qb, 4), lowmask);
                    const __m256i qhi = _mm256_and_si256(
                            _mm256_srli_epi16(qhb2[sub >> 2], 2 * (sub & 3)),
                            mask3);
                    st[r].w[sub] =
                            _mm256_or_si256(qlq, _mm256_slli_epi16(qhi, 4));
                }
            }
            for (uint32_t t = 0; t < nTokens; ++t) {
                const tinycoder::Q8KBlock &q =
                        q8Base[static_cast<size_t>(t) * q8TokenStrideBlocks + b];
                __m256i xv[8];
                for (int i = 0; i < 8; ++i) xv[i] = loadu256(q.qs + i * 32);
                for (uint32_t r = 0; r < R; ++r) {
                    const __m256i bprod =
                            _mm256_madd_epi16(st[r].s16, loadu256(q.bsums));
                    __m256 blk = _mm256_mul_ps(
                            _mm256_set1_ps(-32.0f * st[r].d * q.d),
                            _mm256_cvtepi32_ps(bprod));
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        __m256i sumi = _mm256_setzero_si256();
                        for (int sub = 0; sub < 4; ++sub) {
                            const int idx = chunk * 4 + sub;
                            __m256i p = _mm256_maddubs_epi16(st[r].w[idx],
                                                             xv[idx]);
                            p = _mm256_madd_epi16(
                                    _mm256_shuffle_epi8(
                                            st[r].scales_shuf[chunk],
                                            k_shuf[sub]),
                                    p);
                            sumi = _mm256_add_epi32(sumi, p);
                        }
                        blk = _mm256_fmadd_ps(
                                _mm256_set1_ps(st[r].d * q.d),
                                _mm256_cvtepi32_ps(sumi), blk);
                    }
                    const size_t ai = static_cast<size_t>(r) * nTokens + t;
                    acc[ai] = _mm256_add_ps(acc[ai], blk);
                }
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t t = 0; t < nTokens; ++t) {
                __m256 v = acc[static_cast<size_t>(r) * nTokens + t];
                __m128 lo = _mm256_castps256_ps128(v);
                __m128 hi = _mm256_extractf128_ps(v, 1);
                __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                        _mm_add_ps(lo, hi));
                ss = _mm_hadd_ps(ss, ss);
                out[static_cast<size_t>(t) * outStride + r] =
                        _mm_cvtss_f32(ss);
            }
        }
    }

    // Grouped GEMV with a token loop inside the group: out[t][g][r] =
    // dot(W[g][r], X[t][g]).  The per-token grouped call read each head's matrix
    // once PER TOKEN (2.16 GB per GigaChat prefill); this reads it once for the
    // whole prompt and reuses the row in L1 across the token loop.
    bool matMulVecGroupedBatch_AVX2(uint32_t type, const uint8_t *W,
                                    const float *X, uint32_t nGroups,
                                    uint32_t rowsPer, uint32_t cols,
                                    uint32_t nTokens, float *out) {
        if (rowsPer == 0 || cols == 0 || nGroups == 0 || nTokens == 0) return true;
        const uint32_t groupRows = nGroups * rowsPer;
        if (type == tinycoder::GGML_TYPE_Q8_0) {
            if ((cols & 31u) != 0) return false;
            const uint32_t blocks = cols / 32;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 34;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            const size_t slots = static_cast<size_t>(nTokens) * nGroups;
            std::vector<int8_t> xq(slots * blocks * 32);
            std::vector<float> xd(slots * blocks);
            for (uint32_t t = 0; t < nTokens; ++t) {
                for (uint32_t g = 0; g < nGroups; ++g) {
                    const size_t slot = static_cast<size_t>(t) * nGroups + g;
                    quantizeQ8_0RowAVX2(
                            X + slot * cols, cols,
                            xq.data() + slot * blocks * 32, nullptr,
                            xd.data() + slot * blocks);
                }
            }
            const __m256i one16 = _mm256_set1_epi16(1);
            auto hsum = [](__m256 v) -> float {
                __m128 lo = _mm256_castps256_ps128(v);
                __m128 hi = _mm256_extractf128_ps(v, 1);
                __m128 ss = _mm_add_ps(lo, hi);
                ss = _mm_hadd_ps(ss, ss);
                ss = _mm_hadd_ps(ss, ss);
                return _mm_cvtss_f32(ss);
            };
            const uint32_t tilesPer = rowsPer / 4;
            const size_t slotStride = static_cast<size_t>(nGroups) * blocks;
            const bool blocked = (rowsPer % 4) == 0 && nTokens >= 1;
            if (blocked) {
                // Four rows of one group per task, activation block shared across
                // them: the per-row loop re-read the head's activation from L2/L3
                // on every row, the same bottleneck the Q5_0 batch path hit.
                ThreadPool::current().parallelForSlab(
                        0, nGroups * tilesPer, [&](uint32_t task) {
                            const uint32_t g = task / tilesPer;
                            const uint32_t r0 = (task % tilesPer) * 4;
                            const uint8_t *rows[4] = {
                                    W + static_cast<uint64_t>(g) * groupBytes +
                                            static_cast<uint64_t>(r0 + 0) * rowBytes,
                                    W + static_cast<uint64_t>(g) * groupBytes +
                                            static_cast<uint64_t>(r0 + 1) * rowBytes,
                                    W + static_cast<uint64_t>(g) * groupBytes +
                                            static_cast<uint64_t>(r0 + 2) * rowBytes,
                                    W + static_cast<uint64_t>(g) * groupBytes +
                                            static_cast<uint64_t>(r0 + 3) * rowBytes};
                            const size_t outBase =
                                    static_cast<size_t>(g) * rowsPer + r0;
                            auto blockPair = [&](uint32_t b, __m256i x0,
                                                 __m256i x1, __m256i xa0,
                                                 __m256i xa1, float xd0, float xd1,
                                                 __m256 *acc0, __m256 *acc1) {
                                for (int r = 0; r < 4; ++r) {
                                    const uint8_t *blk =
                                            rows[r] + static_cast<uint64_t>(b) * 34;
                                    const float d = _cvtsh_ss(
                                            *reinterpret_cast<const uint16_t *>(blk));
                                    const __m256i w = _mm256_loadu_si256(
                                            reinterpret_cast<const __m256i *>(blk + 2));
                                    const __m256i p0 = _mm256_maddubs_epi16(
                                            xa0, _mm256_sign_epi8(w, x0));
                                    acc0[r] = _mm256_fmadd_ps(
                                            _mm256_set1_ps(d * xd0),
                                            _mm256_cvtepi32_ps(
                                                    _mm256_madd_epi16(p0, one16)),
                                            acc0[r]);
                                    const __m256i p1 = _mm256_maddubs_epi16(
                                            xa1, _mm256_sign_epi8(w, x1));
                                    acc1[r] = _mm256_fmadd_ps(
                                            _mm256_set1_ps(d * xd1),
                                            _mm256_cvtepi32_ps(
                                                    _mm256_madd_epi16(p1, one16)),
                                            acc1[r]);
                                }
                            };
                            uint32_t t = 0;
                            for (; t + 2 <= nTokens; t += 2) {
                                __m256 acc0[4] = {_mm256_setzero_ps(),
                                                  _mm256_setzero_ps(),
                                                  _mm256_setzero_ps(),
                                                  _mm256_setzero_ps()};
                                __m256 acc1[4] = {_mm256_setzero_ps(),
                                                  _mm256_setzero_ps(),
                                                  _mm256_setzero_ps(),
                                                  _mm256_setzero_ps()};
                                const size_t base0 =
                                        (static_cast<size_t>(t) * nGroups + g) *
                                        blocks;
                                const size_t base1 =
                                        (static_cast<size_t>(t + 1) * nGroups + g) *
                                        blocks;
                                for (uint32_t b = 0; b < blocks; ++b) {
                                    const __m256i x0 = _mm256_loadu_si256(
                                            reinterpret_cast<const __m256i *>(
                                                    xq.data() + (base0 + b) * 32));
                                    const __m256i x1 = _mm256_loadu_si256(
                                            reinterpret_cast<const __m256i *>(
                                                    xq.data() + (base1 + b) * 32));
                                    blockPair(b, x0, x1, _mm256_sign_epi8(x0, x0),
                                              _mm256_sign_epi8(x1, x1), xd[base0 + b],
                                              xd[base1 + b], acc0, acc1);
                                }
                                const size_t o0 = static_cast<size_t>(t) * groupRows + outBase;
                                const size_t o1 = static_cast<size_t>(t + 1) * groupRows + outBase;
                                for (int r = 0; r < 4; ++r) {
                                    out[o0 + r] = hsum(acc0[r]);
                                    out[o1 + r] = hsum(acc1[r]);
                                }
                            }
                            for (; t < nTokens; ++t) {
                                __m256 acc0[4] = {_mm256_setzero_ps(),
                                                  _mm256_setzero_ps(),
                                                  _mm256_setzero_ps(),
                                                  _mm256_setzero_ps()};
                                const size_t base0 =
                                        (static_cast<size_t>(t) * nGroups + g) *
                                        blocks;
                                for (uint32_t b = 0; b < blocks; ++b) {
                                    const __m256i x0 = _mm256_loadu_si256(
                                            reinterpret_cast<const __m256i *>(
                                                    xq.data() + (base0 + b) * 32));
                                    const __m256i xa0 = _mm256_sign_epi8(x0, x0);
                                    const float xd0 = xd[base0 + b];
                                    for (int r = 0; r < 4; ++r) {
                                        const uint8_t *blk =
                                                rows[r] + static_cast<uint64_t>(b) * 34;
                                        const float d = _cvtsh_ss(
                                                *reinterpret_cast<const uint16_t *>(blk));
                                        const __m256i w = _mm256_loadu_si256(
                                                reinterpret_cast<const __m256i *>(blk + 2));
                                        const __m256i p0 = _mm256_maddubs_epi16(
                                                xa0, _mm256_sign_epi8(w, x0));
                                        acc0[r] = _mm256_fmadd_ps(
                                                _mm256_set1_ps(d * xd0),
                                                _mm256_cvtepi32_ps(
                                                        _mm256_madd_epi16(p0, one16)),
                                                acc0[r]);
                                    }
                                }
                                const size_t o0 = static_cast<size_t>(t) * groupRows + outBase;
                                for (int r = 0; r < 4; ++r)
                                    out[o0 + r] = hsum(acc0[r]);
                            }
                        });
                return true;
            }
            (void) slotStride;
        }
        if (type == tinycoder::GGML_TYPE_Q5_0) {
            if ((cols & 31u) != 0) return false;
            const uint32_t blocks = cols / 32;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 22;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            // Blocked float kernel: decode four rows of one group, then reuse
            // each activation vector across them.  The per-row loop re-read the
            // prompt-wide activation from L2/L3 on every row (32 KB per head at
            // 16 tokens) and plateaued at ~35 GMAC/s; keeping x in registers
            // across four rows removes that traffic and leaves the FMA ports
            // as the limit.
            if ((rowsPer % 4) == 0 && nTokens >= 2) {
                const uint32_t tilesPer = static_cast<uint32_t>(rowsPer / 4);
                auto hsum = [](__m256 v) -> float {
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 ss = _mm_add_ps(lo, hi);
                    ss = _mm_hadd_ps(ss, ss);
                    ss = _mm_hadd_ps(ss, ss);
                    return _mm_cvtss_f32(ss);
                };
                ThreadPool::current().parallelForSlab(
                        0, nGroups * tilesPer, [&](uint32_t task) {
                            const uint32_t g = task / tilesPer;
                            const uint32_t r0 = (task % tilesPer) * 4;
                            static thread_local std::vector<float> wrows;
                            if (wrows.size() < static_cast<size_t>(4) * cols)
                                wrows.resize(static_cast<size_t>(4) * cols);
                            for (uint32_t k = 0; k < 4; ++k) {
                                const uint8_t *row =
                                        W + static_cast<uint64_t>(g) * groupBytes +
                                        static_cast<uint64_t>(r0 + k) * rowBytes;
                                q5_0RowToFloats(row, cols, wrows.data() + k * cols);
                            }
                            const float *wr0 = wrows.data();
                            const float *wr1 = wr0 + cols;
                            const float *wr2 = wr1 + cols;
                            const float *wr3 = wr2 + cols;
                            uint32_t t = 0;
                            for (; t + 2 <= nTokens; t += 2) {
                                const float *x0 =
                                        X + (static_cast<size_t>(t) * nGroups + g) * cols;
                                const float *x1 =
                                        X + (static_cast<size_t>(t + 1) * nGroups + g) * cols;
                                __m256 a00 = _mm256_setzero_ps(),
                                       a01 = _mm256_setzero_ps(),
                                       a02 = _mm256_setzero_ps(),
                                       a03 = _mm256_setzero_ps();
                                __m256 a10 = _mm256_setzero_ps(),
                                       a11 = _mm256_setzero_ps(),
                                       a12 = _mm256_setzero_ps(),
                                       a13 = _mm256_setzero_ps();
                                for (uint32_t j = 0; j < cols; j += 8) {
                                    const __m256 vx0 = _mm256_loadu_ps(x0 + j);
                                    const __m256 vx1 = _mm256_loadu_ps(x1 + j);
                                    const __m256 w0 = _mm256_loadu_ps(wr0 + j);
                                    const __m256 w1 = _mm256_loadu_ps(wr1 + j);
                                    const __m256 w2 = _mm256_loadu_ps(wr2 + j);
                                    const __m256 w3 = _mm256_loadu_ps(wr3 + j);
                                    a00 = _mm256_fmadd_ps(w0, vx0, a00);
                                    a01 = _mm256_fmadd_ps(w1, vx0, a01);
                                    a02 = _mm256_fmadd_ps(w2, vx0, a02);
                                    a03 = _mm256_fmadd_ps(w3, vx0, a03);
                                    a10 = _mm256_fmadd_ps(w0, vx1, a10);
                                    a11 = _mm256_fmadd_ps(w1, vx1, a11);
                                    a12 = _mm256_fmadd_ps(w2, vx1, a12);
                                    a13 = _mm256_fmadd_ps(w3, vx1, a13);
                                }
                                const size_t base0 =
                                        static_cast<size_t>(t) * groupRows +
                                        static_cast<size_t>(g) * rowsPer + r0;
                                const size_t base1 =
                                        static_cast<size_t>(t + 1) * groupRows +
                                        static_cast<size_t>(g) * rowsPer + r0;
                                out[base0 + 0] = hsum(a00);
                                out[base0 + 1] = hsum(a01);
                                out[base0 + 2] = hsum(a02);
                                out[base0 + 3] = hsum(a03);
                                out[base1 + 0] = hsum(a10);
                                out[base1 + 1] = hsum(a11);
                                out[base1 + 2] = hsum(a12);
                                out[base1 + 3] = hsum(a13);
                            }
                            for (; t < nTokens; ++t) {
                                const float *x0 =
                                        X + (static_cast<size_t>(t) * nGroups + g) * cols;
                                __m256 a0 = _mm256_setzero_ps(),
                                       a1 = _mm256_setzero_ps(),
                                       a2 = _mm256_setzero_ps(),
                                       a3 = _mm256_setzero_ps();
                                for (uint32_t j = 0; j < cols; j += 8) {
                                    const __m256 vx = _mm256_loadu_ps(x0 + j);
                                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0 + j), vx, a0);
                                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1 + j), vx, a1);
                                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2 + j), vx, a2);
                                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3 + j), vx, a3);
                                }
                                const size_t base =
                                        static_cast<size_t>(t) * groupRows +
                                        static_cast<size_t>(g) * rowsPer + r0;
                                out[base + 0] = hsum(a0);
                                out[base + 1] = hsum(a1);
                                out[base + 2] = hsum(a2);
                                out[base + 3] = hsum(a3);
                            }
                        });
                return true;
            }
            // Float dot with the row dequantised once into a reusable thread
            // buffer: exact (the Q8_0 activation quantisation diverged on this
            // tensor in-model), and no heap allocation per row.
            ThreadPool::current().parallelForSlab(0, groupRows, [&](uint32_t gr) {
                const uint32_t g = gr / rowsPer;
                const uint32_t r = gr % rowsPer;
                const uint8_t *row = W + static_cast<uint64_t>(g) * groupBytes +
                                     static_cast<uint64_t>(r) * rowBytes;
                static thread_local std::vector<float> wrow;
                if (wrow.size() < cols) wrow.resize(cols);
                q5_0RowToFloats(row, cols, wrow.data());
                auto hsum = [](__m256 v) -> float {
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 ss = _mm_add_ps(lo, hi);
                    ss = _mm_hadd_ps(ss, ss);
                    ss = _mm_hadd_ps(ss, ss);
                    return _mm_cvtss_f32(ss);
                };
                uint32_t t = 0;
                for (; t + 4 <= nTokens; t += 4) {
                    const float *x0 =
                            X + (static_cast<size_t>(t + 0) * nGroups + g) * cols;
                    const float *x1 =
                            X + (static_cast<size_t>(t + 1) * nGroups + g) * cols;
                    const float *x2 =
                            X + (static_cast<size_t>(t + 2) * nGroups + g) * cols;
                    const float *x3 =
                            X + (static_cast<size_t>(t + 3) * nGroups + g) * cols;
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    uint32_t j = 0;
                    for (; j + 8 <= cols; j += 8) {
                        const __m256 wv = _mm256_loadu_ps(wrow.data() + j);
                        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + j), a0);
                        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + j), a1);
                        a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + j), a2);
                        a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + j), a3);
                    }
                    float r0 = hsum(a0), r1 = hsum(a1), r2 = hsum(a2),
                          r3 = hsum(a3);
                    for (; j < cols; ++j) {
                        const float wv = wrow.data()[j];
                        r0 += wv * x0[j];
                        r1 += wv * x1[j];
                        r2 += wv * x2[j];
                        r3 += wv * x3[j];
                    }
                    out[static_cast<size_t>(t + 0) * groupRows + gr] = r0;
                    out[static_cast<size_t>(t + 1) * groupRows + gr] = r1;
                    out[static_cast<size_t>(t + 2) * groupRows + gr] = r2;
                    out[static_cast<size_t>(t + 3) * groupRows + gr] = r3;
                }
                for (; t < nTokens; ++t) {
                    const size_t slot = static_cast<size_t>(t) * nGroups + g;
                    out[static_cast<size_t>(t) * groupRows + gr] =
                            dotProductFMA_AVX2(wrow.data(), X + slot * cols, cols);
                }
            });
            return true;
        }
        if (type == tinycoder::GGML_TYPE_Q4_K ||
            type == tinycoder::GGML_TYPE_Q6_K) {
            if ((cols & 255u) != 0) return false;
            const bool isQ4 = type == tinycoder::GGML_TYPE_Q4_K;
            const uint32_t blocks = cols / 256;
            const uint64_t rowBytes =
                    static_cast<uint64_t>(blocks) * (isQ4 ? 144 : 210);
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            const size_t slots = static_cast<size_t>(nTokens) * nGroups;
            std::vector<tinycoder::Q8KBlock> q8(slots * blocks);
            for (uint32_t t = 0; t < nTokens; ++t) {
                for (uint32_t g = 0; g < nGroups; ++g) {
                    const size_t slot = static_cast<size_t>(t) * nGroups + g;
                    tinycoder::GGMLDequantize::quantizeQ8K(
                            X + slot * cols, cols, q8.data() + slot * blocks);
                }
            }
            const size_t stride = static_cast<size_t>(nGroups) * blocks;
            if ((rowsPer & 3u) == 0) {
                ThreadPool::current().parallelForSlab(
                        0, groupRows / 4, [&](uint32_t task) {
                            const uint32_t gr0 = task * 4;
                            const uint32_t g = gr0 / rowsPer;
                            const uint32_t r0 = gr0 % rowsPer;
                            const uint8_t *rows[4];
                            for (uint32_t k = 0; k < 4; ++k)
                                rows[k] =
                                        W + static_cast<uint64_t>(g) * groupBytes +
                                        static_cast<uint64_t>(r0 + k) * rowBytes;
                            const tinycoder::Q8KBlock *q8Base =
                                    q8.data() + static_cast<size_t>(g) * blocks;
                            if (isQ4) {
                                q4kRowDotMulti4_AVX2(rows, q8Base, stride,
                                                     nTokens, blocks, out + gr0,
                                                     groupRows);
                            } else {
                                q6kRowDotMulti4_AVX2(rows, q8Base, stride,
                                                     nTokens, blocks, out + gr0,
                                                     groupRows);
                            }
                        });
            } else {
                ThreadPool::current().parallelForSlab(
                        0, groupRows, [&](uint32_t gr) {
                            const uint32_t g = gr / rowsPer;
                            const uint32_t r = gr % rowsPer;
                            const uint8_t *row =
                                    W + static_cast<uint64_t>(g) * groupBytes +
                                    static_cast<uint64_t>(r) * rowBytes;
                            const tinycoder::Q8KBlock *q8Base =
                                    q8.data() + static_cast<size_t>(g) * blocks;
                            if (isQ4) {
                                q4kRowDotMulti_AVX2(row, q8Base, stride, nTokens,
                                                    blocks, out + gr, groupRows);
                            } else {
                                q6kRowDotMulti_AVX2(row, q8Base, stride, nTokens,
                                                    blocks, out + gr, groupRows);
                            }
                        });
            }
            return true;
        }
        return false;
    }

    // ---- grouped GEMV for per-head MLA slices (Q8_0 / Q6_K) -------------
    // out[g * rowsPer + r] = dot(W[g][r], X + g * xStride)
    //
    // W is nGroups contiguous [rowsPer x cols] slices -- a 3-D GGUF tensor --
    // and each group has its own activation row.  The absorbed-MLA projections
    // used to issue one dispatch per head (32 heads x 2 matrices x 26 layers per
    // token) over a 65-98 KB slice; measured 33 ms + 21 ms per token, almost
    // all of it dispatch and cold-start latency on a slice too small to keep 36
    // threads busy.  One dispatch over nGroups * rowsPer rows amortises both.
    bool matMulVecBatchGrouped_AVX2(uint32_t type, const uint8_t *W,
                                    const float *X, uint32_t rowsPer,
                                    uint32_t cols, uint32_t nGroups,
                                    uint32_t xStride, float *out,
                                    const uint32_t *groupIdx) {
        if (type == tinycoder::GGML_TYPE_Q8_0) {
            if ((cols & 31u) != 0) return false;
            const uint32_t blocks = cols / 32;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 34;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            if ((rowsPer % 4) != 0) return false;
            std::vector<int8_t> xq(static_cast<size_t>(nGroups) * blocks * 32);
            std::vector<float> xd(static_cast<size_t>(nGroups) * blocks);
            for (uint32_t g = 0; g < nGroups; ++g) {
                quantizeQ8_0RowAVX2(
                        X + static_cast<size_t>(g) * xStride, cols,
                        xq.data() + static_cast<size_t>(g) * blocks * 32, nullptr,
                        xd.data() + static_cast<size_t>(g) * blocks);
            }
            const __m256i one16 = _mm256_set1_epi16(1);
            auto hsum = [](__m256 v) -> float {
                __m128 lo = _mm256_castps256_ps128(v);
                __m128 hi = _mm256_extractf128_ps(v, 1);
                __m128 ss = _mm_add_ps(lo, hi);
                ss = _mm_hadd_ps(ss, ss);
                ss = _mm_hadd_ps(ss, ss);
                return _mm_cvtss_f32(ss);
            };
            const uint32_t tilesPer = rowsPer / 4;
            ThreadPool::current().parallelForSlab(
                    0, nGroups * tilesPer, [&](uint32_t task) {
                        const uint32_t g = task / tilesPer;
                        const uint32_t r0 = (task % tilesPer) * 4;
                        const uint32_t ge = groupIdx ? groupIdx[g] : g;
                        const uint8_t *gbase =
                                W + static_cast<uint64_t>(ge) * groupBytes;
                        const uint8_t *rows[4] = {
                                gbase + static_cast<uint64_t>(r0 + 0) * rowBytes,
                                gbase + static_cast<uint64_t>(r0 + 1) * rowBytes,
                                gbase + static_cast<uint64_t>(r0 + 2) * rowBytes,
                                gbase + static_cast<uint64_t>(r0 + 3) * rowBytes};
                        __m256 acc[4] = {_mm256_setzero_ps(),
                                         _mm256_setzero_ps(),
                                         _mm256_setzero_ps(),
                                         _mm256_setzero_ps()};
                        const size_t xb = static_cast<size_t>(g) * blocks;
                        for (uint32_t b = 0; b < blocks; ++b) {
                            const __m256i x = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(
                                            xq.data() + (xb + b) * 32));
                            const __m256i xa = _mm256_sign_epi8(x, x);
                            const float xdv = xd[xb + b];
                            for (int r = 0; r < 4; ++r) {
                                const uint8_t *blk =
                                        rows[r] + static_cast<uint64_t>(b) * 34;
                                const float d = _cvtsh_ss(
                                        *reinterpret_cast<const uint16_t *>(blk));
                                const __m256i w = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i *>(blk + 2));
                                const __m256i p = _mm256_maddubs_epi16(
                                        xa, _mm256_sign_epi8(w, x));
                                acc[r] = _mm256_fmadd_ps(
                                        _mm256_set1_ps(d * xdv),
                                        _mm256_cvtepi32_ps(
                                                _mm256_madd_epi16(p, one16)),
                                        acc[r]);
                            }
                        }
                        const size_t o = static_cast<size_t>(g) * rowsPer + r0;
                        for (int r = 0; r < 4; ++r) out[o + r] = hsum(acc[r]);
                    });
            return true;
        }

        if (type == tinycoder::GGML_TYPE_Q5_0) {
            if ((cols & 31u) != 0) return false;
            const uint32_t blocks = cols / 32;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 22;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            static const bool q5Float = [] {
                const char *e = std::getenv("TINYCODER_Q5_0_FLOAT");
                return e != nullptr && e[0] == '1';
            }();
            if (!q5Float) {
                // One parallel region for every (group, row): the per-group
                // fallback issued 32 dispatches per token and ran the scalar
                // dot.  Q8_0 activation quantisation is vectorised and the
                // weights are expanded to unsigned 5-bit bytes once per row.
                std::vector<int8_t> xq(static_cast<size_t>(nGroups) * blocks * 32);
                std::vector<int32_t> bias(static_cast<size_t>(nGroups) * blocks * 8);
                std::vector<float> xd(static_cast<size_t>(nGroups) * blocks);
                for (uint32_t g = 0; g < nGroups; ++g) {
                    quantizeQ8_0RowAVX2(
                            X + static_cast<size_t>(g) * xStride, cols,
                            xq.data() + static_cast<size_t>(g) * blocks * 32,
                            bias.data() + static_cast<size_t>(g) * blocks * 8,
                            xd.data() + static_cast<size_t>(g) * blocks);
                }
                const __m256i one16 = _mm256_set1_epi16(1);
                ThreadPool::current().parallelForSlab(
                        0, nGroups * rowsPer, [&](uint32_t gr) {
                            const uint32_t g = gr / rowsPer;
                            const uint32_t r = gr % rowsPer;
                            const uint32_t ge = groupIdx ? groupIdx[g] : g;
                            const uint8_t *row =
                                    W + static_cast<uint64_t>(ge) * groupBytes +
                                    static_cast<uint64_t>(r) * rowBytes;
                            static thread_local std::vector<uint8_t> wbuf;
                            if (wbuf.size() < cols) wbuf.resize(cols);
                            q5_0RowToUInt5(row, cols, wbuf.data());
                            __m256 acc = _mm256_setzero_ps();
                            const size_t gb = static_cast<size_t>(g) * blocks;
                            for (uint32_t b = 0; b < blocks; ++b) {
                                const float d =
                                        tinycoder::GGMLDequantize::halfToFloatBranchFree(
                                                *reinterpret_cast<const uint16_t *>(
                                                        row + static_cast<uint64_t>(b) * 22));
                                const size_t sb = gb + b;
                                const __m256i w = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i *>(
                                                wbuf.data() + b * 32));
                                const __m256i x = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i *>(
                                                xq.data() + sb * 32));
                                __m256i pi = _mm256_madd_epi16(
                                        _mm256_maddubs_epi16(w, x), one16);
                                pi = _mm256_sub_epi32(
                                        pi,
                                        _mm256_loadu_si256(
                                                reinterpret_cast<const __m256i *>(
                                                        bias.data() + sb * 8)));
                                acc = _mm256_fmadd_ps(
                                        _mm256_set1_ps(d * xd[sb]),
                                        _mm256_cvtepi32_ps(pi), acc);
                            }
                            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc),
                                                  _mm256_extractf128_ps(acc, 1));
                            s = _mm_hadd_ps(s, s);
                            s = _mm_hadd_ps(s, s);
                            out[static_cast<size_t>(g) * rowsPer + r] =
                                    _mm_cvtss_f32(s);
                        });
                return true;
            }
            ThreadPool::current().parallelForSlab(0, nGroups * rowsPer, [&](uint32_t gr) {
                const uint32_t g = gr / rowsPer;
                const uint32_t r = gr % rowsPer;
                const uint32_t ge = groupIdx ? groupIdx[g] : g;
                const uint8_t *row = W + static_cast<uint64_t>(ge) * groupBytes +
                                     static_cast<uint64_t>(r) * rowBytes;
                const float *x = X + g * xStride;
                static thread_local std::vector<float> wf;
                if (wf.size() < cols) wf.resize(cols);
                q5_0RowToFloats(row, cols, wf.data());
                out[static_cast<size_t>(g) * rowsPer + r] =
                        dotProductFMA_AVX2(wf.data(), x, cols);
            });
            return true;
        }

        if (type == tinycoder::GGML_TYPE_Q4_K) {
            if ((cols & 255u) != 0) return false;
            const uint32_t blocks = cols / 256;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 144;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            std::vector<tinycoder::Q8KBlock> q8(
                    static_cast<size_t>(nGroups) * blocks);
            for (uint32_t g = 0; g < nGroups; ++g) {
                tinycoder::GGMLDequantize::quantizeQ8K(
                        X + static_cast<size_t>(g) * xStride, cols,
                        q8.data() + static_cast<size_t>(g) * blocks);
            }
            if ((rowsPer & 3u) == 0) {
                const uint32_t tilesPer = rowsPer / 4;
                ThreadPool::current().parallelForSlab(
                        0, nGroups * tilesPer, [&](uint32_t task) {
                            const uint32_t g = task / tilesPer;
                            const uint32_t r0 = (task % tilesPer) * 4;
                            const uint32_t ge = groupIdx ? groupIdx[g] : g;
                            const uint8_t *rows[4];
                            for (uint32_t k = 0; k < 4; ++k)
                                rows[k] =
                                        W + static_cast<uint64_t>(ge) * groupBytes +
                                        static_cast<uint64_t>(r0 + k) * rowBytes;
                            q4kRowDotMulti4_AVX2(
                                    rows,
                                    q8.data() + static_cast<size_t>(g) * blocks,
                                    blocks, 1, blocks,
                                    out + static_cast<size_t>(g) * rowsPer + r0,
                                    rowsPer);
                        });
            } else {
                ThreadPool::current().parallelForSlab(
                        0, rowsPer * nGroups, [&](uint32_t gr) {
                            const uint32_t g = gr / rowsPer;
                            const uint32_t r = gr % rowsPer;
                            const uint32_t ge = groupIdx ? groupIdx[g] : g;
                            const uint8_t *row =
                                    W + static_cast<uint64_t>(ge) * groupBytes +
                                    static_cast<uint64_t>(r) * rowBytes;
                            out[gr] = q4kRowDot_AVX2(
                                    row,
                                    q8.data() + static_cast<size_t>(g) * blocks,
                                    blocks);
                        });
            }
            return true;
        }
        if (type == tinycoder::GGML_TYPE_Q6_K) {
            if ((cols & 255u) != 0) return false;
            const uint32_t blocks = cols / 256;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 210;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            std::vector<tinycoder::Q8KBlock> q8(
                    static_cast<size_t>(nGroups) * blocks);
            for (uint32_t g = 0; g < nGroups; ++g) {
                tinycoder::GGMLDequantize::quantizeQ8K(
                        X + static_cast<size_t>(g) * xStride, cols,
                        q8.data() + static_cast<size_t>(g) * blocks);
            }
            if ((rowsPer & 3u) == 0) {
                const uint32_t tilesPer = rowsPer / 4;
                ThreadPool::current().parallelForSlab(
                        0, nGroups * tilesPer, [&](uint32_t task) {
                            const uint32_t g = task / tilesPer;
                            const uint32_t r0 = (task % tilesPer) * 4;
                            const uint32_t ge = groupIdx ? groupIdx[g] : g;
                            const uint8_t *rows[4];
                            for (uint32_t k = 0; k < 4; ++k)
                                rows[k] =
                                        W + static_cast<uint64_t>(ge) * groupBytes +
                                        static_cast<uint64_t>(r0 + k) * rowBytes;
                            q6kRowDotMulti4_AVX2(
                                    rows,
                                    q8.data() + static_cast<size_t>(g) * blocks,
                                    blocks, 1, blocks,
                                    out + static_cast<size_t>(g) * rowsPer + r0,
                                    rowsPer);
                        });
            } else {
                ThreadPool::current().parallelForSlab(
                        0, rowsPer * nGroups, [&](uint32_t gr) {
                            const uint32_t g = gr / rowsPer;
                            const uint32_t r = gr % rowsPer;
                            const uint32_t ge = groupIdx ? groupIdx[g] : g;
                            const uint8_t *row =
                                    W + static_cast<uint64_t>(ge) * groupBytes +
                                    static_cast<uint64_t>(r) * rowBytes;
                            out[gr] = q6kRowDot_AVX2(
                                    row,
                                    q8.data() + static_cast<size_t>(g) * blocks,
                                    blocks);
                        });
            }
            return true;
        }
        return false;
    }


}// namespace tinycoder::simd

namespace tinycoder {
    bool matMulVecExpertGrouped_SIMD(uint32_t type, const uint8_t *W,
                                     uint32_t rowsPerExpert, uint32_t cols,
                                     const uint32_t *expertIds, uint32_t nExperts,
                                     const uint32_t *slotStart,
                                     uint32_t totalSlots, const float *X,
                                     float *out) {
        if (nExperts == 0 || totalSlots == 0) return true;
        if ((type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q6_K) ||
            (cols & 255u) != 0 || rowsPerExpert == 0) {
            return false;
        }
        const uint32_t blocks = cols / 256;
        const bool isQ4 = type == GGML_TYPE_Q4_K;
        const uint64_t rowBytes =
                static_cast<uint64_t>(blocks) * (isQ4 ? 144 : 210);
        const uint64_t expertBytes =
                static_cast<uint64_t>(rowsPerExpert) * rowBytes;
        static thread_local std::vector<Q8KBlock> q8;
        q8.resize(static_cast<size_t>(totalSlots) * blocks);
        for (uint32_t t = 0; t < totalSlots; ++t) {
            GGMLDequantize::quantizeQ8K(X + static_cast<size_t>(t) * cols, cols,
                                        q8.data() + static_cast<size_t>(t) * blocks);
        }
        const Q8KBlock *q8p = q8.data();
        static constexpr uint32_t TILE_ROWS = 256;
        const uint32_t tiles = (rowsPerExpert + TILE_ROWS - 1) / TILE_ROWS;
        const uint32_t nTasks = nExperts * tiles;
        ThreadPool::current().parallelFor(0, nTasks, [&](uint32_t task) {
            const uint32_t j = task / tiles;
            const uint32_t tile = task % tiles;
            const uint32_t cs = slotStart[j];
            const uint32_t m = slotStart[j + 1] - cs;
            if (m == 0) return;
            const uint8_t *expertBase =
                    W + static_cast<uint64_t>(expertIds[j]) * expertBytes;
            const Q8KBlock *qb = q8p + static_cast<size_t>(cs) * blocks;
            const uint32_t r0 = tile * TILE_ROWS;
            const uint32_t r1 = std::min(r0 + TILE_ROWS, rowsPerExpert);
            uint32_t r = r0;
            // Four rows share one activation load when an expert has enough
            // tokens to amortise the four-row stride.  At pp16 a routed expert
            // usually has one to four tokens; there the row-streaming loop
            // below is faster (q4_K_M pp16 62.6 -> 65.8, q6_K 55.4 -> 59.0).
            for (; m >= 8 && r + 4 <= r1; r += 4) {
                const uint8_t *rows[4];
                for (uint32_t k = 0; k < 4; ++k)
                    rows[k] = expertBase +
                              static_cast<uint64_t>(r + k) * rowBytes;
                float *o = out + static_cast<size_t>(cs) * rowsPerExpert + r;
                if (isQ4) {
                    simd::q4kRowDotMulti4_AVX2(rows, qb, blocks, m, blocks, o,
                                               rowsPerExpert);
                } else {
                    simd::q6kRowDotMulti4_AVX2(rows, qb, blocks, m, blocks, o,
                                               rowsPerExpert);
                }
            }
            for (; r < r1; ++r) {
                const uint8_t *row =
                        expertBase + static_cast<uint64_t>(r) * rowBytes;
                if (r + 2 < r1) {
                    _mm_prefetch(
                            reinterpret_cast<const char *>(row + 2 * rowBytes),
                            _MM_HINT_T0);
                }
                float *o = out + static_cast<size_t>(cs) * rowsPerExpert + r;
                if (m == 1) {
                    o[0] = isQ4 ? simd::q4kRowDot_AVX2(row, qb, blocks)
                                : simd::q6kRowDot_AVX2(row, qb, blocks);
                } else if (isQ4) {
                    simd::q4kRowDotMulti_AVX2(row, qb, blocks, m, blocks, o,
                                              rowsPerExpert);
                } else {
                    simd::q6kRowDotMulti_AVX2(row, qb, blocks, m, blocks, o,
                                              rowsPerExpert);
                }
            }
        });
        return true;
    }
}// namespace tinycoder
#endif// __AVX2__ && __FMA__
