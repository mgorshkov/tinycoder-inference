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

// AVX2 batch GEMM kernels for Q5_K (176 B/block: d, dmin, scales, qh, qs),
// split from SIMDMatMulVecAVX2BatchK.cpp along the kernel boundary.

#include "SIMDMatMulVecAVX2Common.hpp"

#if defined(__AVX2__) && defined(__FMA__)
namespace tinycoder::simd {

    // ---- AVX2 register-tiled batch GEMM for a single Q5_K matrix over a batch ----
    // Q5_K (176 B/block, 256 weights): d(2) + dmin(2) + scales(12) + qh(32) +
    // qs(64). Decomposes like Q4_K (8 sub-blocks of 32 with the same 6-bit
    // scale/min extraction) but each weight is 5-bit: low 4 bits in qs, the
    // 5th bit in qh with the u1/u2 bit pattern per 64-weight chunk. The
    // weight value is q5 = (qs_nibble | (qh_bit ? 16 : 0)) in [0,31], so
    // value = d*(sc)*q5 - dmin*(m): the main term is the 5-bit expansion in
    // the unsigned operand slot of _mm256_maddubs_epi16, and the min term
    // folds through the Q8KBlock bsums exactly like Q4_K.
    void matMulVecBatchQ5K_Q8K_AVX2(const uint8_t *W_q5k, const float *X,
                                    uint32_t seqLen, uint32_t rows,
                                    uint32_t cols, float *out) {
        constexpr uint32_t BATCH_SIZE = 8;
        constexpr uint32_t BLOCK_SIZE = 256;
        constexpr uint32_t Q5K_BLOCK_BYTES = 176;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStride = static_cast<uint64_t>(blocksPerRow) * Q5K_BLOCK_BYTES;

        auto halfToFloat = [](uint16_t h) -> float {
            return tinycoder::GGMLDequantize::halfToFloatBranchFree(h);
        };

        static thread_local std::vector<tinycoder::Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        GGMLDequantize::quantizeQ8KBatch(X, seqLen, cols,
                                         q8All.data());
        // Snapshot the (per-thread) activation pointer: the parallel
        // region below must not resolve `q8All` by name, or every worker
        // would see its own empty copy (that segfaulted).
        const tinycoder::Q8KBlock *q8p = q8All.data();

        const __m256i lowmask = _mm256_set1_epi8(0x0F);

        // Single-token fast path: stream one row contiguously (the same reason
        // the Q4_K kernel has one).  The batch loop below is block-major over
        // 8-row tiles, which has no streaming prefetch at seqLen==1 and
        // measured ~8 GB/s on these checkpoints; the row path runs at the
        // Q4_K row-path rate.  The arithmetic per (row, block) is the same
        // float accumulation the batch path performs for seqLen==1, so the
        // two agree for a single token.
        if (seqLen == 1) {
            const tinycoder::Q8KBlock *q8 = q8p;
            ThreadPool::current().parallelForSlab(0, rows, [&](uint32_t row) {
                const uint8_t *rp =
                        W_q5k + static_cast<uint64_t>(row) * rowStride;
                __m256 rowAcc = _mm256_setzero_ps();
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    if (b + 2u < blocksPerRow) {
                        _mm_prefetch(
                                reinterpret_cast<const char *>(
                                        rp + static_cast<uint64_t>(b + 2u) *
                                                     Q5K_BLOCK_BYTES),
                                _MM_HINT_T0);
                    }
                    const uint8_t *blockData =
                            rp + static_cast<uint64_t>(b) * Q5K_BLOCK_BYTES;
                    const float d = halfToFloat(
                            *reinterpret_cast<const uint16_t *>(blockData));
                    const float dmin = halfToFloat(
                            *reinterpret_cast<const uint16_t *>(blockData + 2));
                    const uint8_t *scales = blockData + 4;
                    const uint8_t *qh = blockData + 16;
                    const uint8_t *qs = blockData + 48;
                    const tinycoder::Q8KBlock &q8b = q8[b];
                    // Integer-domain sub-block scaling, the same form the Q4_K
                    // row path uses: each 32-weight product stays in int16 and
                    // the 6-bit scales enter through madd_epi16, so the eight
                    // sub-blocks need two float converts per block instead of
                    // eight cvt/mul/add chains.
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
                    alignas(16) int16_t sc16[8];
                    _mm_store_si128(reinterpret_cast<__m128i *>(sc16), sc16x);
                    const __m256i mvDup = _mm256_set_m128i(
                            _mm_unpackhi_epi16(mv16x, mv16x),
                            _mm_unpacklo_epi16(mv16x, mv16x));
                    const __m256i qv = loadu256(qh);
                    __m256i accS = _mm256_setzero_si256();
                    for (int i = 0; i < 8; ++i) {
                        const int c = i >> 1;
                        const int half = i & 1;
                        const int bit = 2 * c + half;
                        __m256i low = loadu256(qs + 32 * c);
                        if (half == 1) {
                            low = _mm256_and_si256(
                                    _mm256_srli_epi16(low, 4), lowmask);
                        } else {
                            low = _mm256_and_si256(low, lowmask);
                        }
                        const __m256i sel = _mm256_and_si256(
                                qv, _mm256_set1_epi8(
                                            static_cast<int8_t>(1 << bit)));
                        const __m256i hiBits = _mm256_and_si256(
                                _mm256_cmpeq_epi8(
                                        sel, _mm256_set1_epi8(
                                                     static_cast<int8_t>(1 << bit))),
                                _mm256_set1_epi8(0x10));
                        const __m256i nv = _mm256_or_si256(low, hiBits);
                        const __m256i p = _mm256_maddubs_epi16(
                                nv, loadu256(q8b.qs + i * 32));
                        accS = _mm256_add_epi32(
                                accS,
                                _mm256_madd_epi16(
                                        p, _mm256_set1_epi16(sc16[i])));
                    }
                    const __m256i accM =
                            _mm256_madd_epi16(loadu256(q8b.bsums), mvDup);
                    rowAcc = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(accS),
                            _mm256_set1_ps(d * q8b.d), rowAcc);
                    rowAcc = _mm256_fnmadd_ps(
                            _mm256_cvtepi32_ps(accM),
                            _mm256_set1_ps(dmin * q8b.d), rowAcc);
                }
                __m128 slo = _mm256_castps256_ps128(rowAcc);
                __m128 shi = _mm256_extractf128_ps(rowAcc, 1);
                __m128 ss =
                        _mm_hadd_ps(_mm_add_ps(slo, shi), _mm_add_ps(slo, shi));
                ss = _mm_hadd_ps(ss, ss);
                out[row] = _mm_cvtss_f32(ss);
            });
            return;
        }

        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            static thread_local Vector256 acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen,
                       _mm256_setzero_ps());

            struct Q5KSetup {
                int16_t sc16[8];
                __m256i mvDup;
                __m256i nv[8];// 5-bit weights expanded from qs(4) + qh(1)
                float d;
                float dmin;
            };
            auto makeSetup = [&](const uint8_t *blockData) -> Q5KSetup {
                Q5KSetup st;
                st.d = halfToFloat(*(const uint16_t *) (blockData + 0));
                st.dmin = halfToFloat(*(const uint16_t *) (blockData + 2));
                const uint8_t *scales = blockData + 4;
                const uint8_t *qh = blockData + 16;
                const uint8_t *qs = blockData + 48;
                // Integer-domain sub-block scales/mins, the same layout the
                // Q4_K kernels use: eight 6-bit scales and eight 6-bit mins.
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
                _mm_store_si128(reinterpret_cast<__m128i *>(st.sc16), sc16x);
                st.mvDup = _mm256_set_m128i(
                        _mm_unpackhi_epi16(mv16x, mv16x),
                        _mm_unpacklo_epi16(mv16x, mv16x));
                const __m256i qv = loadu256(qh);
                for (int i = 0; i < 8; ++i) {
                    const int c = i >> 1;
                    const int half = i & 1;
                    const int bit = 2 * c + half;
                    __m256i low = loadu256(qs + 32 * c);
                    if (half == 1) {
                        low = _mm256_and_si256(_mm256_srli_epi16(low, 4), lowmask);
                    } else {
                        low = _mm256_and_si256(low, lowmask);
                    }
                    const __m256i sel = _mm256_and_si256(
                            qv, _mm256_set1_epi8(static_cast<int8_t>(1 << bit)));
                    const __m256i hiBits = _mm256_and_si256(
                            _mm256_cmpeq_epi8(
                                    sel, _mm256_set1_epi8(static_cast<int8_t>(1 << bit))),
                            _mm256_set1_epi8(0x10));
                    st.nv[i] = _mm256_or_si256(low, hiBits);
                }
                return st;
            };

            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                Q5KSetup st[8];
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *block =
                            W_q5k + (static_cast<uint64_t>(rowStart) + r) * rowStride +
                            static_cast<uint64_t>(b) * Q5K_BLOCK_BYTES;
                    st[r] = makeSetup(block);
                }
                for (uint32_t s = 0; s < seqLen; ++s) {
                    const tinycoder::Q8KBlock &q8 =
                            q8p[static_cast<size_t>(s) * blocksPerRow + b];
                    const float xd = q8.d;
                    __m256i xraw[8];
                    for (int i = 0; i < 8; ++i) xraw[i] = loadu256(q8.qs + i * 32);
                    for (uint32_t r = 0; r < batchSize; ++r) {
                        // Two independent integer accumulator chains: the
                        // eight sub-block dots are serial on one accumulator
                        // (madd_epi16 latency), so splitting even/odd leaves
                        // the scheduler two chains to interleave across rows.
                        __m256i accS0 = _mm256_setzero_si256();
                        __m256i accS1 = _mm256_setzero_si256();
                        for (int i = 0; i < 8; i += 2) {
                            const __m256i p0 =
                                    _mm256_maddubs_epi16(st[r].nv[i], xraw[i]);
                            const __m256i p1 =
                                    _mm256_maddubs_epi16(st[r].nv[i + 1], xraw[i + 1]);
                            accS0 = _mm256_add_epi32(
                                    accS0,
                                    _mm256_madd_epi16(
                                            p0, _mm256_set1_epi16(st[r].sc16[i])));
                            accS1 = _mm256_add_epi32(
                                    accS1,
                                    _mm256_madd_epi16(
                                            p1, _mm256_set1_epi16(st[r].sc16[i + 1])));
                        }
                        const __m256i accS = _mm256_add_epi32(accS0, accS1);
                        const __m256i accM = _mm256_madd_epi16(
                                loadu256(q8.bsums), st[r].mvDup);
                        const size_t idx = static_cast<size_t>(r) * seqLen + s;
                        acc[idx] = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(accS),
                                _mm256_set1_ps(st[r].d * xd), acc[idx]);
                        acc[idx] = _mm256_fnmadd_ps(
                                _mm256_cvtepi32_ps(accM),
                                _mm256_set1_ps(st[r].dmin * xd), acc[idx]);
                    }
                }
            }

            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    const __m256 v = acc[static_cast<size_t>(r) * seqLen + s];
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 ss = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                            _mm_add_ps(lo, hi));
                    ss = _mm_hadd_ps(ss, ss);
                    out[static_cast<size_t>(s) * rows + rowStart + r] =
                            _mm_cvtss_f32(ss);
                }
            }
        });
    }

}// namespace tinycoder::simd
#endif
