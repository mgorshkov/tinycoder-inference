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

    // Q5_0 (22-byte block: d, qh 4B, ql 16B): decode a row to centred int8
    // weights once, then dot against Q8_0 activations with maddubs.  The
    // grouped fallback was scalar float and, worse, the batch call left its
    // output untouched for this type (GigaChat-Q4_K_M's attn_k_b is Q5_0).
    static inline void q5_0RowToInt8(const uint8_t *row, uint32_t cols,
                                     int8_t *out) {
        const uint32_t blocks = cols / 32;
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t *blk = row + static_cast<uint64_t>(b) * 22;
            uint32_t qh;
            std::memcpy(&qh, blk + 2, 4);
            const uint8_t *qs = blk + 6;
            for (int j = 0; j < 16; ++j) {
                const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10);
                const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);
                out[b * 32 + j] =
                        static_cast<int8_t>(((qs[j] & 0x0F) | xh0) - 16);
                out[b * 32 + j + 16] =
                        static_cast<int8_t>(((qs[j] >> 4) | xh1) - 16);
            }
        }
    }

    static inline void quantizeQ8_0Row(const float *x, uint32_t cols, int8_t *xq,
                                       float *xd) {
        const uint32_t blocks = cols / 32;
        for (uint32_t b = 0; b < blocks; ++b) {
            float amax = 0.0f, maxv = 0.0f;
            for (uint32_t j = 0; j < 32; ++j) {
                const float ax = std::fabs(x[b * 32 + j]);
                if (ax > amax) {
                    amax = ax;
                    maxv = x[b * 32 + j];
                }
            }
            if (amax == 0.0f) {
                xd[b] = 0.0f;
                std::memset(xq + b * 32, 0, 32);
                continue;
            }
            const float iscale = -127.0f / maxv;
            for (uint32_t j = 0; j < 32; ++j) {
                xq[b * 32 + j] = static_cast<int8_t>(std::min(
                        127, static_cast<int>(std::lrintf(iscale * x[b * 32 + j]))));
            }
            xd[b] = 1.0f / iscale;
        }
    }

    static inline __m256 q5_0BlockDot(const int8_t *w, const int8_t *xq,
                                      const __m256i one16) {
        const __m256i wv = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(w));
        const __m256i xv = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(xq));
        return _mm256_cvtepi32_ps(_mm256_madd_epi16(
                one16, _mm256_maddubs_epi16(_mm256_sign_epi8(xv, xv),
                                            _mm256_sign_epi8(wv, xv))));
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
                _mm256_loadu_si256((const __m256i *) (k_tbl.v + 0)),
                _mm256_loadu_si256((const __m256i *) (k_tbl.v + 32)),
                _mm256_loadu_si256((const __m256i *) (k_tbl.v + 64)),
                _mm256_loadu_si256((const __m256i *) (k_tbl.v + 96)),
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
                    _mm_loadu_si128((const __m128i *) sc));
            __m128i slo = _mm256_extracti128_si256(s16, 0);
            __m128i shi = _mm256_extracti128_si256(s16, 1);
            __m256i scales_shuf[2] = {_mm256_set_m128i(slo, slo),
                                      _mm256_set_m128i(shi, shi)};
            __m256i w[8];
            for (int sub = 0; sub < 8; ++sub) {
                const uint8_t *qsrc = ql + 32 * (sub & 1) + 64 * (sub >> 2);
                __m256i qb = _mm256_loadu_si256((const __m256i *) qsrc);
                __m256i qlq = ((sub & 2) == 0)
                                      ? _mm256_and_si256(qb, lowmask)
                                      : _mm256_and_si256(
                                                _mm256_srli_epi16(qb, 4), lowmask);
                const uint8_t *qhsrc = qh + 32 * (sub >> 2);
                __m256i qhb = _mm256_loadu_si256((const __m256i *) qhsrc);
                __m256i qhi = _mm256_and_si256(
                        _mm256_srli_epi16(qhb, 2 * (sub & 3)), mask3);
                w[sub] = _mm256_or_si256(qlq, _mm256_slli_epi16(qhi, 4));
            }
            const tinycoder::Q8KBlock &q = q8[b];
            __m256i xv[8];
            for (int i = 0; i < 8; ++i) {
                xv[i] = _mm256_loadu_si256((const __m256i *) (q.qs + i * 32));
            }
            __m256i bprod = _mm256_madd_epi16(
                    s16, _mm256_loadu_si256((const __m256i *) q.bsums));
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
            std::vector<float> xd(slots * blocks);
            std::vector<int8_t> xq(slots * blocks * 32);
            for (uint32_t t = 0; t < nTokens; ++t) {
                for (uint32_t g = 0; g < nGroups; ++g) {
                    const float *xs = X + (static_cast<size_t>(t) * nGroups + g) * cols;
                    const size_t slot = static_cast<size_t>(t) * nGroups + g;
                    int8_t *xqs = xq.data() + slot * blocks * 32;
                    for (uint32_t b = 0; b < blocks; ++b) {
                        float amax = 0.0f, maxv = 0.0f;
                        for (uint32_t j = 0; j < 32; ++j) {
                            const float ax = std::fabs(xs[b * 32 + j]);
                            if (ax > amax) {
                                amax = ax;
                                maxv = xs[b * 32 + j];
                            }
                        }
                        const size_t idx = slot * blocks + b;
                        if (amax == 0.0f) {
                            xd[idx] = 0.0f;
                            std::memset(xqs + b * 32, 0, 32);
                            continue;
                        }
                        const float iscale = -127.0f / maxv;
                        for (uint32_t j = 0; j < 32; ++j) {
                            const int v = static_cast<int>(
                                    std::lrintf(iscale * xs[b * 32 + j]));
                            xqs[b * 32 + j] = static_cast<int8_t>(std::min(127, v));
                        }
                        xd[idx] = 1.0f / iscale;
                    }
                }
            }
            const __m256i one16 = _mm256_set1_epi16(1);
            ThreadPool::current().parallelForSlab(0, groupRows, [&](uint32_t gr) {
                const uint32_t g = gr / rowsPer;
                const uint32_t r = gr % rowsPer;
                const uint8_t *row = W + static_cast<uint64_t>(g) * groupBytes +
                                     static_cast<uint64_t>(r) * rowBytes;
                for (uint32_t t = 0; t < nTokens; ++t) {
                    const size_t slot = static_cast<size_t>(t) * nGroups + g;
                    __m256 acc = _mm256_setzero_ps();
                    for (uint32_t b = 0; b < blocks; ++b) {
                        const uint8_t *blk = row + static_cast<uint64_t>(b) * 34;
                        const float d = _cvtsh_ss(
                                *reinterpret_cast<const uint16_t *>(blk));
                        const __m256i wq = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(blk + 2));
                        const __m256i xqb = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(
                                        xq.data() + (slot * blocks + b) * 32));
                        const __m256i xabs = _mm256_sign_epi8(xqb, xqb);
                        const __m256i wsign = _mm256_sign_epi8(wq, xqb);
                        const __m256i prod = _mm256_maddubs_epi16(xabs, wsign);
                        const __m256i sumi = _mm256_madd_epi16(prod, one16);
                        acc = _mm256_fmadd_ps(
                                _mm256_set1_ps(d * xd[slot * blocks + b]),
                                _mm256_cvtepi32_ps(sumi), acc);
                    }
                    __m128 lo = _mm256_castps256_ps128(acc);
                    __m128 hi = _mm256_extractf128_ps(acc, 1);
                    __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                            _mm_add_ps(lo, hi));
                    ss = _mm_hadd_ps(ss, ss);
                    out[static_cast<size_t>(t) * groupRows + gr] =
                            _mm_cvtss_f32(ss);
                }
            });
            return true;
        }
        if (type == tinycoder::GGML_TYPE_Q5_0) {
            if ((cols & 31u) != 0) return false;
            const uint32_t blocks = cols / 32;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 22;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            // Float dot with the row dequantised once: exact (the Q8_0
            // activation quantisation diverged on this tensor in-model), and
            // one parallel region for all tokens instead of 32 per token.
            ThreadPool::current().parallelForSlab(0, groupRows, [&](uint32_t gr) {
                const uint32_t g = gr / rowsPer;
                const uint32_t r = gr % rowsPer;
                const uint8_t *row = W + static_cast<uint64_t>(g) * groupBytes +
                                     static_cast<uint64_t>(r) * rowBytes;
                std::vector<float> wrow(cols);
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t *blk = row + static_cast<uint64_t>(b) * 22;
                    const float d =
                            tinycoder::GGMLDequantize::halfToFloatBranchFree(
                                    *reinterpret_cast<const uint16_t *>(blk));
                    uint32_t qh;
                    std::memcpy(&qh, blk + 2, 4);
                    const uint8_t *qs = blk + 6;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10);
                        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);
                        wrow[b * 32 + j] =
                                static_cast<float>(((qs[j] & 0x0F) | xh0) - 16) * d;
                        wrow[b * 32 + j + 16] =
                                static_cast<float>(((qs[j] >> 4) | xh1) - 16) * d;
                    }
                }
                for (uint32_t t = 0; t < nTokens; ++t) {
                    const size_t slot = static_cast<size_t>(t) * nGroups + g;
                    out[static_cast<size_t>(t) * groupRows + gr] =
                            dotProductFMA_AVX2(wrow.data(), X + slot * cols, cols);
                }
            });
            return true;
        }
        if (type == tinycoder::GGML_TYPE_Q6_K) {
            if ((cols & 255u) != 0) return false;
            const uint32_t blocks = cols / 256;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 210;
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
            ThreadPool::current().parallelForSlab(0, groupRows, [&](uint32_t gr) {
                const uint32_t g = gr / rowsPer;
                const uint32_t r = gr % rowsPer;
                const uint8_t *row = W + static_cast<uint64_t>(g) * groupBytes +
                                     static_cast<uint64_t>(r) * rowBytes;
                for (uint32_t t = 0; t < nTokens; ++t) {
                    const size_t slot = static_cast<size_t>(t) * nGroups + g;
                    out[static_cast<size_t>(t) * groupRows + gr] =
                            q6kRowDot_AVX2(row, q8.data() + slot * blocks, blocks);
                }
            });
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
            std::vector<float> xd(static_cast<size_t>(nGroups) * blocks);
            std::vector<int8_t> xq(static_cast<size_t>(nGroups) * blocks * 32);
            for (uint32_t g = 0; g < nGroups; ++g) {
                const float *xs = X + static_cast<size_t>(g) * xStride;
                int8_t *xqs = xq.data() + static_cast<size_t>(g) * blocks * 32;
                for (uint32_t b = 0; b < blocks; ++b) {
                    float amax = 0.0f, maxv = 0.0f;
                    for (uint32_t j = 0; j < 32; ++j) {
                        const float ax = std::fabs(xs[b * 32 + j]);
                        if (ax > amax) {
                            amax = ax;
                            maxv = xs[b * 32 + j];
                        }
                    }
                    const size_t idx = static_cast<size_t>(g) * blocks + b;
                    if (amax == 0.0f) {
                        xd[idx] = 0.0f;
                        std::memset(xqs + b * 32, 0, 32);
                        continue;
                    }
                    const float iscale = -127.0f / maxv;
                    for (uint32_t j = 0; j < 32; ++j) {
                        const int v = static_cast<int>(
                                std::lrintf(iscale * xs[b * 32 + j]));
                        xqs[b * 32 + j] = static_cast<int8_t>(std::min(127, v));
                    }
                    xd[idx] = 1.0f / iscale;
                }
            }
            const __m256i one16 = _mm256_set1_epi16(1);
            ThreadPool::current().parallelForSlab(
                    0, rowsPer * nGroups, [&](uint32_t gr) {
                        const uint32_t g = gr / rowsPer;
                        const uint32_t r = gr % rowsPer;
                        const uint32_t ge = groupIdx ? groupIdx[g] : g;
                        const uint8_t *row = W +
                                             static_cast<uint64_t>(ge) * groupBytes +
                                             static_cast<uint64_t>(r) * rowBytes;
                        __m256 acc = _mm256_setzero_ps();
                        for (uint32_t b = 0; b < blocks; ++b) {
                            const uint8_t *blk = row + static_cast<uint64_t>(b) * 34;
                            const float d = _cvtsh_ss(
                                    *reinterpret_cast<const uint16_t *>(blk));
                            const __m256i xqb = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(
                                            xq.data() +
                                            (static_cast<size_t>(g) * blocks + b) * 32));
                            const __m256i xabs = _mm256_sign_epi8(xqb, xqb);
                            const __m256i wq = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(blk + 2));
                            const __m256i wsign = _mm256_sign_epi8(wq, xqb);
                            const __m256i prod =
                                    _mm256_maddubs_epi16(xabs, wsign);
                            const __m256i sumi = _mm256_madd_epi16(prod, one16);
                            acc = _mm256_fmadd_ps(
                                    _mm256_set1_ps(
                                            d * xd[static_cast<size_t>(g) * blocks + b]),
                                    _mm256_cvtepi32_ps(sumi), acc);
                        }
                        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc),
                                              _mm256_extractf128_ps(acc, 1));
                        s = _mm_hadd_ps(s, s);
                        s = _mm_hadd_ps(s, s);
                        out[gr] = _mm_cvtss_f32(s);
                    });
            return true;
        }

        if (type == tinycoder::GGML_TYPE_Q5_0) {
            if ((cols & 31u) != 0) return false;
            const uint32_t blocks = cols / 32;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 22;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            // One parallel region for every (group, row): the per-group fallback
            // issued 32 dispatches per token and ran the scalar dot.
            ThreadPool::current().parallelForSlab(0, nGroups * rowsPer, [&](uint32_t gr) {
                const uint32_t g = gr / rowsPer;
                const uint32_t r = gr % rowsPer;
                const uint8_t *row = W + static_cast<uint64_t>(g) * groupBytes +
                                     static_cast<uint64_t>(r) * rowBytes;
                const float *x = X + g * xStride;
                // Same double-accumulated dot as the scalar fallback (the
                // float-FMA variant changed the answer), but one parallel
                // region over all rows instead of one dispatch per group.
                float acc = 0.0f;
                for (uint32_t b = 0; b < blocks; ++b) {
                    acc += tinycoder::GGMLDequantize::dotProductQ5_0(
                            row + static_cast<uint64_t>(b) * 22, x + b * 32);
                }
                out[static_cast<size_t>(g) * rowsPer + r] = acc;
            });
            return true;
        }

        if (type == tinycoder::GGML_TYPE_Q4_K) {
            if ((cols & 255u) != 0) return false;
            const uint32_t blocks = cols / 256;
            const uint64_t rowBytes = static_cast<uint64_t>(blocks) * 144;
            const uint64_t groupBytes = static_cast<uint64_t>(rowsPer) * rowBytes;
            ThreadPool::current().parallelForSlab(0, nGroups * rowsPer, [&](uint32_t gr) {
                const uint32_t g = gr / rowsPer;
                const uint32_t r = gr % rowsPer;
                const uint8_t *row = W + static_cast<uint64_t>(g) * groupBytes +
                                     static_cast<uint64_t>(r) * rowBytes;
                // Dequantise one 256 block at a time into a stack buffer and
                // dot it immediately: no 512-float row materialised per row per
                // token.  Measured faster than the int8 unpack for this shape.
                const float *x = X + g * xStride;
                float acc = 0.0f;
                float wb[256];
                for (uint32_t b = 0; b < blocks; ++b) {
                    tinycoder::GGMLDequantize::dequantizeBlock(
                            type, row + static_cast<uint64_t>(b) * 144, wb, 256);
                    acc += dotProductFMA_AVX2(wb, x + b * 256, 256);
                }
                out[static_cast<size_t>(g) * rowsPer + r] = acc;
            });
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
            ThreadPool::current().parallelForSlab(
                    0, rowsPer * nGroups, [&](uint32_t gr) {
                        const uint32_t g = gr / rowsPer;
                        const uint32_t r = gr % rowsPer;
                        const uint32_t ge = groupIdx ? groupIdx[g] : g;
                        const uint8_t *row = W +
                                             static_cast<uint64_t>(ge) * groupBytes +
                                             static_cast<uint64_t>(r) * rowBytes;
                        out[gr] = q6kRowDot_AVX2(
                                row, q8.data() + static_cast<size_t>(g) * blocks,
                                blocks);
                    });
            return true;
        }
        return false;
    }


}// namespace tinycoder::simd
#endif// __AVX2__ && __FMA__
