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

// AVX2 batch GEMM kernels for the K-quant and i-quant types (Q4_K, Q5_K,
// IQ4_XS/NL, Q8_0, Q6_K, compact Q2_K), split from the Q2_K/Q3_K batch file.

#include "SIMDMatMulVecAVX2Common.hpp"

#if defined(__AVX2__) && defined(__FMA__)
namespace tinycoder::simd {

    // ---- AVX2 register-tiled batch GEMM for a single Q4_K matrix over a batch ----
    //
    // Prefill kernel. Computes out[s*rows + j] = sum_i X[s*cols + i] * W[j*cols + i]
    // for all tokens s and output rows j using Q4_K weights (attnV). The generic
    // path (dotProductQ4_K) runs a scalar double-precision loop per (row, token,
    // block); this kernel instead quantizes each token's x to Q8_K once, tiles
    // over 8 rows, and hoists the per-block Q4_K scale/min unpacking and nibble
    // expansion out of the token loop (weight-stationary), so that setup is done
    // once per (block, row) instead of once per (block, row, token). The inner
    // 32-element sub-block dots run through _mm256_maddubs_epi16 (Q4_K nibbles are
    // unsigned-safe in the unsigned operand slot; the Q8_K x values are signed).
    //
    // Per 256-block, Q4_K holds 8 sub-blocks of 32 elements. Sub-block i uses
    // qs[32*(i>>1)]..qs[32*(i>>1)+31], with the LOW nibbles for even i and the
    // HIGH nibbles for odd i, scaled by d*sc[i] minus dmin*m[i] (dotProductQ4_K
    // layout). Each sub-block contributes:
    //   xd * ( d*sc[i]*sum32(qs_x*nibble) - dmin*m[i]*sum32(qs_x) )
    // where sum32(qs_x) comes from the Q8KBlock bsums.
    void matMulVecBatchQ4K_Q8KPre_AVX2(const uint8_t *W_q4k,
                                       const tinycoder::Q8KBlock *q8,
                                       uint32_t seqLen, uint32_t rows,
                                       uint32_t cols, float *out);

    static void q4kBatchImpl(const uint8_t *W_q4k,
                             const tinycoder::Q8KBlock *q8Data, uint32_t seqLen,
                             uint32_t rows, uint32_t cols, float *out) {
        constexpr uint32_t BATCH_SIZE = 8;
        constexpr uint32_t BLOCK_SIZE = 256;
        constexpr uint32_t Q4K_BLOCK_BYTES = 144;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStride = static_cast<uint64_t>(blocksPerRow) * Q4K_BLOCK_BYTES;

        // Branch-free fp16->fp32 via the shared LUT (this Q4_K batch kernel
        // calls it per (row, block) for d/dmin — 6 calls per Q4_K block).
        auto halfToFloat = [](uint16_t h) -> float {
            return tinycoder::GGMLDequantize::halfToFloatBranchFree(h);
        };

        // Quantize each token's x to Q8_K once (reused across all rows). SHARED
        // buffer, written by the calling thread before parallelFor, read by workers.
        // Activations arrive pre-quantised: gate/up and the QKV triple share one
        // Q8_K buffer instead of re-quantising the same rows per call.

        const __m256i one16 = _mm256_set1_epi16(1);
        const __m256i lowmask = _mm256_set1_epi8(0x0F);

        // Single-token fast path (2026-11-04): process ONE ROW CONTIGUOUSLY.
        // The batch path is block-major (8 rows per tile, per 256-block), which
        // has no streaming prefetch at seqLen==1 -- measured ~10 GB/s with 8
        // threads on the 35B experts (the per-block setup dominated and every
        // access was a cold DRAM line).  Row-major lets the hardware
        // prefetcher stream the 2304-B row; same block math and same
        // block-order accumulation -> bit-identical to the batch path at
        // seqLen==1.
        if (seqLen == 1) {
            const tinycoder::Q8KBlock *q8 = q8Data;
            ThreadPool::current().parallelForSlab(0, rows, [&](uint32_t row) {
                const uint8_t *rp =
                        W_q4k + static_cast<uint64_t>(row) * rowStride;
                __m256 rowAcc = _mm256_setzero_ps();
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    if (b + 2u < blocksPerRow) {
                        _mm_prefetch(
                                reinterpret_cast<const char *>(
                                        rp + static_cast<uint64_t>(b + 2u) *
                                                     Q4K_BLOCK_BYTES),
                                _MM_HINT_T0);
                    }
                    const uint8_t *blockData =
                            rp + static_cast<uint64_t>(b) * Q4K_BLOCK_BYTES;
                    const float d = halfToFloat(
                            *reinterpret_cast<const uint16_t *>(blockData));
                    const float dmin = halfToFloat(
                            *reinterpret_cast<const uint16_t *>(blockData + 2));
                    const uint8_t *scales = blockData + 4;
                    const uint8_t *qs = blockData + 16;
                    const tinycoder::Q8KBlock &q8b = q8[b];
                    // Integer-domain sub-block scaling (the grouped multi-token
                    // kernel's form): each 32-weight product stays in int16 and
                    // the 6-bit scales are applied through madd_epi16 with a
                    // broadcast; two float converts per block replace eight.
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
                    __m256i accS = _mm256_setzero_si256();
                    for (int h = 0; h < 4; ++h) {
                        const __m256i bv = loadu256(qs + 32 * h);
                        const __m256i nv0 = _mm256_and_si256(bv, lowmask);
                        const __m256i nv1 = _mm256_and_si256(
                                _mm256_srli_epi16(bv, 4), lowmask);
                        const __m256i p0 = _mm256_maddubs_epi16(
                                nv0, loadu256(q8b.qs + (2 * h) * 32));
                        const __m256i p1 = _mm256_maddubs_epi16(
                                nv1, loadu256(q8b.qs + (2 * h + 1) * 32));
                        accS = _mm256_add_epi32(
                                accS,
                                _mm256_madd_epi16(
                                        p0, _mm256_set1_epi16(sc16[2 * h])));
                        accS = _mm256_add_epi32(
                                accS,
                                _mm256_madd_epi16(
                                        p1,
                                        _mm256_set1_epi16(sc16[2 * h + 1])));
                    }
                    const __m256i accM = _mm256_madd_epi16(
                            loadu256(q8b.bsums), mvDup);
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

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Per-output VECTOR accumulators [batchSize][seqLen]: the eight
            // sub-block sums stay in registers (memory here), and the only
            // horizontal sum is at store.  A float accumulator forced one hsum
            // per (row, block, token) -- the cost this rewrite removes.
            static thread_local Vector256 acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen,
                       _mm256_setzero_ps());

            // Per-block weight setup, computed once per (block, row) and reused
            // across all tokens (weight-stationary): the 8 sub-block scales/mins
            // (float) and the 8 expanded nibble vectors.
            struct Q4KSetup {
                float ds[8];
                float mn[8];
                __m256i nv[8];
            };
            auto makeSetup = [&](const uint8_t *blockData) -> Q4KSetup {
                Q4KSetup st;
                const float d = halfToFloat(*(const uint16_t *) (blockData + 0));
                const float dmin = halfToFloat(*(const uint16_t *) (blockData + 2));
                const uint8_t *scales = blockData + 4;
                const uint8_t *qs = blockData + 16;
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc, m;
                    if (j < 4) {
                        sc = scales[j] & 63;
                        m = scales[j + 4] & 63;
                    } else {
                        sc = (uint8_t) ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
                        m = (uint8_t) ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
                    }
                    st.ds[j] = d * static_cast<float>(sc);
                    st.mn[j] = dmin * static_cast<float>(m);
                }
                for (int i = 0; i < 8; ++i) {
                    __m256i b = loadu256(qs + 32 * (i >> 1));
                    if ((i & 1) == 0) {
                        st.nv[i] = _mm256_and_si256(b, lowmask);
                    } else {
                        st.nv[i] = _mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask);
                    }
                }
                return st;
            };

            // §4 Optimization: block-outer, activation shared across the row
            // tile.  The previous r-inner/s-inner order re-read every token's
            // Q8_K block (292 B) once per row (144 B of Q4_K weights), which
            // made the batch GEMMs activation-bandwidth bound.  One setup per
            // row per block, then one activation load per (block, token) for
            // all rows in the tile; each row keeps its ascending block order.
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                {
                    uint32_t prefetchB = std::min(b + 128, blocksPerRow - 1);
                    const uint8_t *prefetchBlock =
                            W_q4k +
                            static_cast<uint64_t>(rowStart) * rowStride +
                            static_cast<uint64_t>(prefetchB) *
                                    Q4K_BLOCK_BYTES;
                    _mm_prefetch((const char *) prefetchBlock, _MM_HINT_T0);
                }
                Q4KSetup st[8];
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *block =
                            W_q4k +
                            (static_cast<uint64_t>(rowStart) + r) * rowStride +
                            static_cast<uint64_t>(b) * Q4K_BLOCK_BYTES;
                    st[r] = makeSetup(block);
                }
                for (uint32_t s = 0; s < seqLen; ++s) {
                    const tinycoder::Q8KBlock &q8 =
                            q8Data[static_cast<size_t>(s) * blocksPerRow + b];
                    const float xd = q8.d;
                    __m256i xraw[8];
                    for (int i = 0; i < 8; ++i) {
                        xraw[i] = loadu256(q8.qs + i * 32);
                    }
                    const __m256i bpair =
                            _mm256_madd_epi16(loadu256(q8.bsums), one16);
                    const __m256 bpairf = _mm256_cvtepi32_ps(bpair);
                    for (uint32_t r = 0; r < batchSize; ++r) {
                        // One vector accumulator per (row, token) for the
                        // eight sub-blocks, horizontal-summed once at store.
                        __m256 accM0 = _mm256_setzero_ps();
                        __m256 accM1 = accM0;
                        for (int i = 0; i < 8; ++i) {
                            __m256i p = _mm256_maddubs_epi16(st[r].nv[i],
                                                             xraw[i]);
                            __m256i pi = _mm256_madd_epi16(p, one16);
                            __m256 sv = _mm256_mul_ps(
                                    _mm256_set1_ps(st[r].ds[i]),
                                    _mm256_cvtepi32_ps(pi));
                            if ((i & 1) != 0)
                                accM1 = _mm256_add_ps(accM1, sv);
                            else
                                accM0 = _mm256_add_ps(accM0, sv);
                        }
                        __m256 accM = _mm256_add_ps(accM0, accM1);
                        accM = _mm256_sub_ps(
                                accM,
                                _mm256_mul_ps(_mm256_loadu_ps(st[r].mn),
                                              bpairf));
                        const size_t accIdx =
                                static_cast<size_t>(r) * seqLen + s;
                        acc[accIdx] = _mm256_fmadd_ps(
                                _mm256_set1_ps(xd), accM, acc[accIdx]);
                    }
                }
            }

            // Store results: one horizontal sum per (row, token).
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

    // ---- AVX2 register-tiled batch GEMM for a single Q5_K matrix over a batch ----
    // Q5_K (176 B/block, 256 weights): d(2) + dmin(2) + scales(12) + qh(32) +
    // qs(64). Decomposes like Q4_K (8 sub-blocks of 32 with the same 6-bit
    // scale/min extraction) but each weight is 5-bit: low 4 bits in qs, the
    // 5th bit in qh with the u1/u2 bit pattern per 64-weight chunk. The
    // weight value is q5 = (qs_nibble | (qh_bit ? 16 : 0)) in [0,31], so
    // value = d*(sc)*q5 - dmin*(m): the main term is the 5-bit expansion in
    // the unsigned operand slot of _mm256_maddubs_epi16, and the min term
    // folds through the Q8KBlock bsums exactly like Q4_K.
    void matMulVecBatchQ4K_Q8KPre_AVX2(const uint8_t *W_q4k,
                                       const tinycoder::Q8KBlock *q8,
                                       uint32_t seqLen, uint32_t rows,
                                       uint32_t cols, float *out) {
        q4kBatchImpl(W_q4k, q8, seqLen, rows, cols, out);
    }

    void matMulVecBatchQ4K_Q8K_AVX2(const uint8_t *W_q4k, const float *X,
                                    uint32_t seqLen, uint32_t rows,
                                    uint32_t cols, float *out) {
        const uint32_t blocksPerRow = (cols + 255u) / 256u;
        static thread_local std::vector<tinycoder::Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        GGMLDequantize::quantizeQ8KBatch(X, seqLen, cols,
                                         q8All.data());
        // Snapshot the (per-thread) activation pointer: the parallel
        // region below must not resolve `q8All` by name, or every worker
        // would see its own empty copy (that segfaulted).
        const tinycoder::Q8KBlock *q8p = q8All.data();
        q4kBatchImpl(W_q4k, q8p, seqLen, rows, cols, out);
    }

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

        const __m256i one16 = _mm256_set1_epi16(1);
        const __m256i lowmask = _mm256_set1_epi8(0x0F);

        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            static thread_local std::vector<float> acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen, 0.0f);

            struct Q5KSetup {
                float ds[8];
                float mn[8];
                __m256i nv[8];// 5-bit weights expanded from qs(4) + qh(1)
            };
            auto makeSetup = [&](const uint8_t *blockData) -> Q5KSetup {
                Q5KSetup st;
                const float d = halfToFloat(*(const uint16_t *) (blockData + 0));
                const float dmin = halfToFloat(*(const uint16_t *) (blockData + 2));
                const uint8_t *scales = blockData + 4;
                const uint8_t *qh = blockData + 16;
                const uint8_t *qs = blockData + 48;
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc, m;
                    if (j < 4) {
                        sc = scales[j] & 63;
                        m = scales[j + 4] & 63;
                    } else {
                        sc = (uint8_t) ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
                        m = (uint8_t) ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
                    }
                    st.ds[j] = d * static_cast<float>(sc);
                    st.mn[j] = dmin * static_cast<float>(m);
                }
                // Expand the 8 sub-blocks of 32 weights to unsigned bytes
                // (value 0..31). The reference dequantizeQ5_KBlock uses:
                //   for chunk c (4 chunks of 64 weights):
                //     first 32: q5 = (qs[32c+l] & 0xF) | ((qh[l] & u1) ? 16 : 0)
                //     next  32: q5 = (qs[32c+l] >> 4) | ((qh[l] & u2) ? 16 : 0)
                //   with u1 = 1<<(2c), u2 = 1<<(2c+1). CRUCIALLY, qh (32 bytes,
                //   offset 16) is NOT advanced inside the chunk loop — the SAME
                //   32 qh bytes serve every chunk, selecting bits 2c and 2c+1.
                // Sub-block i = chunk (i>>1), half (i&1):
                //   byte j = (qs[32c+j] >> (4h)) & 0xF
                //            | ((qh[j] >> (2c+h)) & 1) << 4
                const __m256i qv = loadu256(qh);
                for (int i = 0; i < 8; ++i) {
                    const int c = i >> 1;
                    const int half = i & 1;
                    const int bit = 2 * c + half;
                    __m256i low = loadu256(qs + 32 * c);
                    if (half == 1) {
                        // srli_epi16 on the byte-pair lanes gives output byte j
                        // = qs[32c+j] >> 4 (the byte-boundary mix is masked by
                        // the 0x0F AND).
                        low = _mm256_and_si256(_mm256_srli_epi16(low, 4), lowmask);
                    } else {
                        low = _mm256_and_si256(low, lowmask);
                    }
                    __m256i sel = _mm256_and_si256(
                            qv, _mm256_set1_epi8(static_cast<int8_t>(1 << bit)));
                    __m256i hiBits = _mm256_and_si256(
                            _mm256_cmpeq_epi8(
                                    sel, _mm256_set1_epi8(static_cast<int8_t>(1 << bit))),
                            _mm256_set1_epi8(0x10));
                    st.nv[i] = _mm256_or_si256(low, hiBits);
                }
                return st;
            };

            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *block =
                            W_q5k + (static_cast<uint64_t>(rowStart) + r) * rowStride +
                            static_cast<uint64_t>(b) * Q5K_BLOCK_BYTES;
                    Q5KSetup st = makeSetup(block);

                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const tinycoder::Q8KBlock &q8 =
                                q8p[static_cast<size_t>(s) * blocksPerRow + b];
                        const float xd = q8.d;
                        const int16_t *bsums = q8.bsums;

                        __m256i xraw[8];
                        for (int i = 0; i < 8; ++i) {
                            xraw[i] = loadu256(q8.qs + i * 32);
                        }

                        float mainS = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            __m256i p = _mm256_maddubs_epi16(st.nv[i], xraw[i]);
                            __m256i pi = _mm256_madd_epi16(p, one16);
                            __m128i lo = _mm256_castsi256_si128(pi);
                            __m128i hi = _mm256_extracti128_si256(pi, 1);
                            __m128i s = _mm_add_epi32(lo, hi);
                            s = _mm_hadd_epi32(s, s);
                            s = _mm_hadd_epi32(s, s);
                            int s32q = _mm_cvtsi128_si32(s);
                            mainS += st.ds[i] * static_cast<float>(s32q);
                        }

                        float minS = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            minS += st.mn[i] *
                                    static_cast<float>(bsums[2 * i] + bsums[2 * i + 1]);
                        }

                        acc[static_cast<size_t>(r) * seqLen + s] +=
                                xd * (mainS - minS);
                    }
                }
            }

            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    out[static_cast<size_t>(s) * rows + rowStart + r] =
                            acc[static_cast<size_t>(r) * seqLen + s];
                }
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for a single IQ4_XS matrix over a batch ----
    void matMulVecBatchIQ4XS_Q8K_AVX2(const uint8_t *W_iq4xs, const float *X,
                                      uint32_t seqLen, uint32_t rows,
                                      uint32_t cols, float *out) {
        constexpr uint32_t BATCH_SIZE = 8;
        constexpr uint32_t BLOCK_SIZE = 256;
        constexpr uint32_t IQ4XS_BLOCK_BYTES = 136;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStride = static_cast<uint64_t>(blocksPerRow) * IQ4XS_BLOCK_BYTES;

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

        const __m256i one16 = _mm256_set1_epi16(1);

        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            static thread_local std::vector<float> acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen, 0.0f);

            struct IQ4XSSetup {
                // dl[8]: SIGNED per-sub-block scale d*(ls-32).
                float dl[8];
                // nv[8]: |kvalues_iq4nl| (1..127, ALL POSITIVE) — safe in the
                // unsigned operand slot of _mm256_maddubs_epi16.
                __m256i nv[8];
                // sgn[8]: sign bytes (-1 where kvalues_iq4nl < 0, +1 otherwise),
                // used with _mm256_sign_epi8 to flip x's sign before the dot.
                __m256i sgn[8];
            };
            auto makeSetup = [&](const uint8_t *blockData) -> IQ4XSSetup {
                IQ4XSSetup st;
                const float d = halfToFloat(*(const uint16_t *) (blockData + 0));
                uint16_t scales_h;
                std::memcpy(&scales_h, blockData + 2, sizeof(uint16_t));
                const uint8_t *scales_l = blockData + 4;
                const uint8_t *qs = blockData + 8;
                for (int j = 0; j < 8; ++j) {
                    int ls = (scales_l[j / 2] >> (4 * (j % 2))) & 0xF;
                    ls |= ((scales_h >> (2 * j)) & 0x3) << 4;
                    st.dl[j] = d * static_cast<float>(ls - 32);
                }
                // IQ4_XS (reference dequantizeIQ4_XS):
                //   value[ib*32 + j]      = dl * kvalues_iq4nl[qs[j] & 0xF]
                //   value[ib*32 + 16 + j] = dl * kvalues_iq4nl[qs[j] >> 4]
                // with qs advancing 16 bytes per 32-elem sub-block ib.
                // maddubs(a, b) = sum a(UNSIGNED) * b(SIGNED) per 16-bit lane.
                // Decompose: w = sign(w) * |w|. Then w*x = (|w|) * (sign(w)*x),
                // so store |w| in the unsigned slot and pre-flip x's lanes with
                // _mm256_sign_epi8(x, sign). |w| <= 127 and |x| <= 127, so each
                // pair product fits int16 (2*127*127 = 32258 < 32767).
                for (int i = 0; i < 8; ++i) {
                    const uint8_t *q = qs + 16 * i;
                    int8_t absIdx[32];
                    int8_t sgnIdx[32];
                    for (int k = 0; k < 16; ++k) {
                        const int8_t v0 =
                                tinycoder::GGMLDequantize::kvalues_iq4nl[q[k] & 0xF];
                        const int8_t v1 =
                                tinycoder::GGMLDequantize::kvalues_iq4nl[q[k] >> 4];
                        absIdx[k] = static_cast<int8_t>(v0 < 0 ? -v0 : v0);
                        absIdx[16 + k] = static_cast<int8_t>(v1 < 0 ? -v1 : v1);
                        sgnIdx[k] = v0 < 0 ? -1 : 1;
                        sgnIdx[16 + k] = v1 < 0 ? -1 : 1;
                    }
                    st.nv[i] = loadu256(absIdx);
                    st.sgn[i] = loadu256(sgnIdx);
                }
                return st;
            };

            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *block =
                            W_iq4xs + (static_cast<uint64_t>(rowStart) + r) * rowStride +
                            static_cast<uint64_t>(b) * IQ4XS_BLOCK_BYTES;
                    IQ4XSSetup st = makeSetup(block);

                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const tinycoder::Q8KBlock &q8 =
                                q8p[static_cast<size_t>(s) * blocksPerRow + b];
                        const float xd = q8.d;

                        __m256i xraw[8];
                        for (int i = 0; i < 8; ++i) {
                            xraw[i] = loadu256(q8.qs + i * 32);
                        }

                        float mainS = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            // Flip x where the weight is negative, then the
                            // |w| (unsigned) * x' (signed) dot via maddubs.
                            const __m256i xn =
                                    _mm256_sign_epi8(xraw[i], st.sgn[i]);
                            __m256i p = _mm256_maddubs_epi16(st.nv[i], xn);
                            __m256i pi = _mm256_madd_epi16(p, one16);
                            __m128i lo = _mm256_castsi256_si128(pi);
                            __m128i hi = _mm256_extracti128_si256(pi, 1);
                            __m128i s = _mm_add_epi32(lo, hi);
                            s = _mm_hadd_epi32(s, s);
                            s = _mm_hadd_epi32(s, s);
                            const int s32q = _mm_cvtsi128_si32(s);
                            mainS += st.dl[i] * static_cast<float>(s32q);
                        }

                        // No min term — IQ4_XS has no dmin offset (the (ls-32)
                        // already centers the scale).
                        acc[static_cast<size_t>(r) * seqLen + s] +=
                                xd * mainS;
                    }
                }
            }

            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    out[static_cast<size_t>(s) * rows + rowStart + r] =
                            acc[static_cast<size_t>(r) * seqLen + s];
                }
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for a single IQ4_NL matrix over a batch ----
    // IQ4_NL (18 B per 32 weights): d(2) + 16 nibble bytes. Each byte holds
    // 2 weights (low nibble k -> weight k, high nibble -> weight 16+k). There
    // is no min offset; the scale d multiplies the whole 32-vector. Since
    // blocks are 32-wide (not 256) the number of blocks per row is cols/32.
    void matMulVecBatchIQ4NL_Q8K_AVX2(const uint8_t *W_iq4nl, const float *X,
                                      uint32_t seqLen, uint32_t rows,
                                      uint32_t cols, float *out) {
        constexpr uint32_t BATCH_SIZE = 8;
        constexpr uint32_t BLOCK_SIZE = 32;
        constexpr uint32_t IQ4NL_BLOCK_BYTES = 18;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStride = static_cast<uint64_t>(blocksPerRow) * IQ4NL_BLOCK_BYTES;

        auto halfToFloat = [](uint16_t h) -> float {
            return tinycoder::GGMLDequantize::halfToFloatBranchFree(h);
        };

        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            static thread_local std::vector<float> acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen, 0.0f);

            for (uint32_t r = 0; r < batchSize; ++r) {
                const uint8_t *rowBase =
                        W_iq4nl + (static_cast<uint64_t>(rowStart) + r) * rowStride;
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    const uint8_t *block = rowBase +
                                           static_cast<uint64_t>(b) * IQ4NL_BLOCK_BYTES;
                    const float d = halfToFloat(*(const uint16_t *) (block + 0));
                    const uint8_t *qs = block + 2;
                    // Expand 16 nibbles to 32 SIGNED bytes.
                    // Expand each nibble to signed bytes, then to FLOAT32
                    // vectors (bytes[0..7], [8..15], [16..23], [24..31]) for
                    // an AVX2 float FMA dot per 32-elem block. The array is
                    // padded to 48 bytes so the 16-byte loads at offsets
                    // 16/24/32 stay in-bounds.
                    int8_t bytes[48];
                    for (int k = 0; k < 16; ++k) {
                        bytes[k] = tinycoder::GGMLDequantize::kvalues_iq4nl[qs[k] & 0xF];
                        bytes[16 + k] = tinycoder::GGMLDequantize::kvalues_iq4nl[qs[k] >> 4];
                    }
                    auto f32v = [](const int8_t *p) -> __m256 {
                        __m128i s = loadu128(p);
                        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s));
                    };
                    const __m256 w0 = f32v(bytes + 0);
                    const __m256 w1 = f32v(bytes + 8);
                    const __m256 w2 = f32v(bytes + 16);
                    const __m256 w3 = f32v(bytes + 24);
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const float *x = X + static_cast<size_t>(s) * cols + b * BLOCK_SIZE;
                        // NOTE: the accumulator var MUST NOT be named `acc` — the
                        // tile accumulator below is also `acc` (std::vector) and
                        // the __m256 would shadow it, so the `acc[r*seqLen+s] +=`
                        // would write into the __m256's vector elements (discarded
                        // every iteration) and the kernel would emit ALL ZEROS.
#if defined(__FMA__)
                        __m256 vAcc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + 0), _mm256_setzero_ps());
                        vAcc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), vAcc);
                        vAcc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), vAcc);
                        vAcc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), vAcc);
#else
                        __m256 vAcc = _mm256_mul_ps(w0, _mm256_loadu_ps(x + 0));
                        vAcc = _mm256_add_ps(vAcc, _mm256_mul_ps(w1, _mm256_loadu_ps(x + 8)));
                        vAcc = _mm256_add_ps(vAcc, _mm256_mul_ps(w2, _mm256_loadu_ps(x + 16)));
                        vAcc = _mm256_add_ps(vAcc, _mm256_mul_ps(w3, _mm256_loadu_ps(x + 24)));
#endif
                        __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vAcc),
                                                 _mm256_extractf128_ps(vAcc, 1));
                        s128 = _mm_hadd_ps(s128, s128);
                        s128 = _mm_hadd_ps(s128, s128);
                        const float sum = _mm_cvtss_f32(s128);
                        acc[static_cast<size_t>(r) * seqLen + s] += d * sum;
                    }
                }
            }

            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    out[static_cast<size_t>(s) * rows + rowStart + r] =
                            acc[static_cast<size_t>(r) * seqLen + s];
                }
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for a single Q8_0 matrix over a batch ----
    //
    // Q8_0 (34 B per 32 weights): d(fp16,2) + qs(int8,32) — 32-wide legacy
    // blocks (block size 32, unlike the 256-wide K-quants). This is the format
    // the qwen35moe routed-expert matrices (ffnGateUpExpsMoe / ffnDownExpsMoe)
    // and the ffn_*_shexp shared-expert matrices use in Q8_0 model files — and
    // the ONLY format whose per-token matmuls previously ran through the scalar
    // dotProductFused loop in QuantizedMatrix::matMulVecRows:
    // matMulVecBatchSIMD had no Q8_0 case AND required cols % 256 == 0, so the
    // 8 routed experts per layer (the dominant decode cost) fell to the
    // ~0.3 GFLOP/s scalar path.
    //
    //
    // Because blocks are 32-wide, this kernel — unlike the 256-wide K-quant
    // kernels — is ALSO usable for single-token mat-vec over an arbitrary
    // contiguous row range, which is exactly what the MoE expert path needs
    // (QuantizedMatrix::matMulVecRows): the row range (expertFF=512 or
    // hiddenSize=2048) is contiguous, so the kernel covers it with rows
    // starting at an arbitrary rowStart. The dispatch therefore allows
    // cols % 32 == 0 (no 256-row alignment needed; still requires full blocks).
    //
    // Rows are processed in tiles of 8, parallelized over tiles through the
    // ThreadPool — this ALSO restores the 8-core parallelism the MoE path was
    // missing: the hybrid callback's parallelFor2D(1, 8) hits parallelFor's
    // serial shortcut (tasks <= numThreads => run on the calling thread), so
    // previously all 8 experts ran serially on ONE core (~80% utilization).
    // Here each expert matmul (512 rows -> 64 tiles) dispatches across all
    // pool workers.

    // ---- Q8_0 4-row x 2-token tile ---------------------------------------
    // tinyBLAS_Q0_AVX's AVX2 tile is 4 rows x 2 tokens (VECTOR_REGISTERS==16
    // selects gemm4xN<2>): 8 accumulators, one weight block loaded once and
    // reused for BOTH tokens.  That halves the weight loads per MAC versus the
    // 4-row x 1-token loop and still fits the 16 YMM registers.
    template<uint32_t RN, uint32_t SN, bool PRECONV = false>
    static inline void q8DotTile(const uint8_t *const *rowBase,
                                 const int8_t *const *xqS,
                                 const float *const *xdS,
                                 uint32_t blocksPerRow,
                                 float *const *outPtr,
                                 const float *const *dRows = nullptr) {
        constexpr uint32_t BLOCK_SIZE = 32;
        constexpr uint32_t Q8_0_BLOCK_BYTES = 34;
        __m256 acc[RN][SN];
        const __m256i one16 = _mm256_set1_epi16(1);
#pragma GCC unroll 2
        for (uint32_t t = 0; t < SN; ++t)
#pragma GCC unroll 4
            for (uint32_t q = 0; q < RN; ++q)
                acc[q][t] = _mm256_setzero_ps();
        for (uint32_t b = 0; b < blocksPerRow; ++b) {
            __m256i xqb[SN];
            __m256i xabs[SN];
#pragma GCC unroll 2
            for (uint32_t t = 0; t < SN; ++t) {
                xqb[t] = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(xqS[t] +
                                                          b * BLOCK_SIZE));
                xabs[t] = _mm256_sign_epi8(xqb[t], xqb[t]);
            }
#pragma GCC unroll 4
            for (uint32_t q = 0; q < RN; ++q) {
                const uint8_t *block =
                        rowBase[q] +
                        static_cast<uint64_t>(b) * Q8_0_BLOCK_BYTES;
                _mm_prefetch(reinterpret_cast<const char *>(
                                     block + 8 * Q8_0_BLOCK_BYTES),
                             _MM_HINT_T0);
                const float d = PRECONV
                                        ? dRows[q][b]
                                        : _cvtsh_ss(*reinterpret_cast<
                                                    const uint16_t *>(block));
                const __m256i wq = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(block + 2));
#pragma GCC unroll 2
                for (uint32_t t = 0; t < SN; ++t) {
                    const __m256i wsign = _mm256_sign_epi8(wq, xqb[t]);
                    const __m256i prod =
                            _mm256_maddubs_epi16(xabs[t], wsign);
                    const __m256i sumi = _mm256_madd_epi16(prod, one16);
                    acc[q][t] = _mm256_fmadd_ps(
                            _mm256_set1_ps(d * xdS[t][b]),
                            _mm256_cvtepi32_ps(sumi), acc[q][t]);
                }
            }
        }
        auto hsum8 = [](__m256 v) -> float {
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                                  _mm256_extractf128_ps(v, 1));
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            return _mm_cvtss_f32(s);
        };
#pragma GCC unroll 2
        for (uint32_t t = 0; t < SN; ++t)
#pragma GCC unroll 4
            for (uint32_t q = 0; q < RN; ++q)
                outPtr[t][q] = hsum8(acc[q][t]);
    }

    void matMulVecBatchQ8_0_Q8K_AVX2(const uint8_t *W_q8_0, const float *X,
                                     uint32_t seqLen, uint32_t rows,
                                     uint32_t cols, float *out) {
        // llama.cpp's Q8_0 mul_mat shape (ggml_compute_forward_mul_mat):
        //   * token-outer, row-tile-inner: for one token, dot a tile of rows;
        //     the next token re-reads that tile from L1/L2.  This keeps the
        //     working set tiny (one row per block iteration, one token's
        //     activation = 2 KB) instead of holding 8 token accumulators plus
        //     8 activation pointers, which spilled and cost ~4x in this loop.
        //   * one vector accumulator per (row, token) across ALL blocks,
        //     hsum once (ggml_vec_dot_q8_0_q8_0's `acc = fmadd(d, q, acc)`).
        //   * activation quantised once per call (phase 1), not per worker.
        constexpr uint32_t BLOCK_SIZE = 32;
        constexpr uint32_t Q8_0_BLOCK_BYTES = 34;
        constexpr uint32_t TILE_ROWS = 4;
        const uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const uint64_t rowStride =
                static_cast<uint64_t>(blocksPerRow) * Q8_0_BLOCK_BYTES;
        // Token-major activation: xq[s][block][32] is one contiguous 2 KB row.
        std::vector<float> xd(static_cast<size_t>(seqLen) * blocksPerRow);
        std::vector<int8_t> xq(static_cast<size_t>(seqLen) * blocksPerRow *
                               BLOCK_SIZE);
        const uint32_t numTiles = (rows + TILE_ROWS - 1) / TILE_ROWS;

        ThreadPool::current().parallelForSlab2(
                0, seqLen,
                [&](uint32_t s) {
                    const float *xs = X + static_cast<size_t>(s) * cols;
                    int8_t *xqs = xq.data() +
                                  static_cast<size_t>(s) * blocksPerRow *
                                          BLOCK_SIZE;
                    for (uint32_t b = 0; b < blocksPerRow; ++b) {
                        float amax = 0.0f, maxv = 0.0f;
                        for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                            float ax = std::fabs(xs[b * BLOCK_SIZE + j]);
                            if (ax > amax) {
                                amax = ax;
                                maxv = xs[b * BLOCK_SIZE + j];
                            }
                        }
                        const uint32_t idx = s * blocksPerRow + b;
                        if (amax <= 0.0f) {
                            xd[idx] = 0.0f;
                            std::memset(xqs + b * BLOCK_SIZE, 0, BLOCK_SIZE);
                            continue;
                        }
                        const float iscale = -127.0f / maxv;
                        for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                            int v = static_cast<int>(std::lrintf(iscale * xs[b * BLOCK_SIZE + j]));
                            xqs[b * BLOCK_SIZE + j] = static_cast<int8_t>(std::min(127, v));
                        }
                        xd[idx] = 1.0f / iscale;
                    }
                },
                [] {},
                0, numTiles,
                [&](uint32_t tile) {
                    const uint32_t rowStart = tile * TILE_ROWS;
                    const uint32_t nRows =
                            std::min(TILE_ROWS, rows - rowStart);
                    for (uint32_t s0 = 0; s0 < seqLen; s0 += 2) {
                        const bool two = (s0 + 1 < seqLen);
                        const int8_t *xqP[2] = {
                                xq.data() +
                                        static_cast<size_t>(s0) * blocksPerRow *
                                                BLOCK_SIZE,
                                xq.data() +
                                        (static_cast<size_t>(s0) + 1) *
                                                blocksPerRow * BLOCK_SIZE};
                        const float *xdP[2] = {
                                xd.data() + static_cast<size_t>(s0) * blocksPerRow,
                                xd.data() +
                                        (static_cast<size_t>(s0) + 1) *
                                                blocksPerRow};
                        const uint8_t *rowBase[4];
                        for (uint32_t q = 0; q < nRows; ++q)
                            rowBase[q] = W_q8_0 +
                                         (static_cast<uint64_t>(rowStart) + q) *
                                                 rowStride;
                        float *dst = out + static_cast<size_t>(s0) * rows +
                                     rowStart;
                        float *outPtr2[2] = {dst, dst + rows};
                        float *outPtr1[1] = {dst};
                        if (two) {
                            switch (nRows) {
                                case 4:
                                    q8DotTile<4, 2>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr2);
                                    break;
                                case 3:
                                    q8DotTile<3, 2>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr2);
                                    break;
                                case 2:
                                    q8DotTile<2, 2>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr2);
                                    break;
                                default:
                                    q8DotTile<1, 2>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr2);
                                    break;
                            }
                        } else {
                            switch (nRows) {
                                case 4:
                                    q8DotTile<4, 1>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr1);
                                    break;
                                case 3:
                                    q8DotTile<3, 1>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr1);
                                    break;
                                case 2:
                                    q8DotTile<2, 1>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr1);
                                    break;
                                default:
                                    q8DotTile<1, 1>(rowBase, xqP, xdP,
                                                    blocksPerRow, outPtr1);
                                    break;
                            }
                        }
                    }
                });
    }

    // ---- Fused Q8_0 expert groups: ONE dispatch per matrix per layer -------
    // llama.cpp's mul_mat_id is a single op per layer; the previous CPU-expert
    // path here issued one kernel call per (layer, expert, matrix) — 768
    // dispatches/layer, each paying the threadpool publish/barrier.  This
    // kernel takes the whole layer's (group, row-tile) product as its task
    // axis, so gate/up/down are one dispatch each.
    bool matMulVecBatchQ8_0Groups_AVX2(
            const uint8_t *W_q8_0, uint32_t rowsPerExpert, uint64_t rowBytes,
            const uint32_t *groupExpert, const uint32_t *groupFirst,
            const uint32_t *groupCount, uint32_t nGroups,
            const uint32_t *memberPair, const uint32_t *memberXRow,
            uint32_t xRows, const float *X, uint32_t cols, float *out) {
        constexpr uint32_t BLOCK_SIZE = 32;
        constexpr uint32_t Q8_0_BLOCK_BYTES = 34;
        constexpr uint32_t TILE_ROWS = 4;
        const uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const uint32_t tilesPerExpert =
                (rowsPerExpert + TILE_ROWS - 1) / TILE_ROWS;
        const uint32_t numTasks = nGroups * tilesPerExpert;
        if (numTasks == 0 || xRows == 0) return true;

        std::vector<float> xd(static_cast<size_t>(xRows) * blocksPerRow);
        std::vector<int8_t> xq(static_cast<size_t>(xRows) * blocksPerRow *
                               BLOCK_SIZE);

        auto groupsPhase1 = [&](uint32_t m) {
            const float *xs =
                    X + static_cast<size_t>(memberXRow[m]) * cols;
            int8_t *xqs = xq.data() +
                          static_cast<size_t>(m) * blocksPerRow *
                                  BLOCK_SIZE;
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                float amax = 0.0f, maxv = 0.0f;
                for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                    float ax = std::fabs(xs[b * BLOCK_SIZE + j]);
                    if (ax > amax) {
                        amax = ax;
                        maxv = xs[b * BLOCK_SIZE + j];
                    }
                }
                const uint32_t idx = m * blocksPerRow + b;
                if (amax <= 0.0f) {
                    xd[idx] = 0.0f;
                    std::memset(xqs + b * BLOCK_SIZE, 0, BLOCK_SIZE);
                    continue;
                }
                const float iscale = -127.0f / maxv;
                for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                    int v = static_cast<int>(
                            std::lrintf(iscale * xs[b * BLOCK_SIZE + j]));
                    xqs[b * BLOCK_SIZE + j] =
                            static_cast<int8_t>(std::min(127, v));
                }
                xd[idx] = 1.0f / iscale;
            }
        };
        auto groupsPhase2 = [&](uint32_t task) {
            const uint32_t g = task / tilesPerExpert;
            const uint32_t tile = task % tilesPerExpert;
            const uint32_t rowStart = tile * TILE_ROWS;
            const uint32_t nRows =
                    std::min(TILE_ROWS, rowsPerExpert - rowStart);
            const uint32_t first = groupFirst[g];
            const uint32_t count = groupCount[g];
            const uint8_t *base =
                    W_q8_0 +
                    (static_cast<uint64_t>(groupExpert[g]) *
                             rowsPerExpert +
                     rowStart) *
                            rowBytes;
            const uint8_t *rowBase[4];
            for (uint32_t q = 0; q < nRows; ++q)
                rowBase[q] = base + static_cast<uint64_t>(q) * rowBytes;
            // fp16 -> fp32 weight scales ONCE per tile, not once per
            // member pass: the conversion (vpxor+vpinsrw+vcvtph2ps)
            // was 12 of the 100 instructions in the 4x2 inner loop and
            // is re-done for every token pair otherwise.
            float dTile[4 * 64];
            const float *dRows[4];
            if (blocksPerRow <= 64) {
                for (uint32_t q = 0; q < nRows; ++q) {
                    const uint8_t *rb = rowBase[q];
                    float *dOut = dTile + q * 64;
                    for (uint32_t b = 0; b < blocksPerRow; ++b) {
                        dOut[b] = _cvtsh_ss(*reinterpret_cast<
                                            const uint16_t *>(
                                rb + static_cast<uint64_t>(b) *
                                             Q8_0_BLOCK_BYTES));
                    }
                    dRows[q] = dOut;
                }
            } else {
                for (uint32_t q = 0; q < nRows; ++q)
                    dRows[q] = nullptr;
            }
            for (uint32_t m = 0; m < count; m += 2) {
                const uint32_t p0 = memberPair[first + m];
                const uint32_t x0 = first + m;
                if (m + 1 < count) {
                    const uint32_t p1 = memberPair[first + m + 1];
                    const uint32_t x1 = first + m + 1;
                    const int8_t *xqP[2] = {
                            xq.data() +
                                    static_cast<size_t>(x0) *
                                            blocksPerRow * BLOCK_SIZE,
                            xq.data() +
                                    static_cast<size_t>(x1) *
                                            blocksPerRow * BLOCK_SIZE};
                    const float *xdP[2] = {
                            xd.data() +
                                    static_cast<size_t>(x0) * blocksPerRow,
                            xd.data() +
                                    static_cast<size_t>(x1) * blocksPerRow};
                    float *outP[2] = {
                            out + static_cast<size_t>(p0) * rowsPerExpert +
                                    rowStart,
                            out + static_cast<size_t>(p1) * rowsPerExpert +
                                    rowStart};
                    switch (nRows) {
                        case 4:
                            q8DotTile<4, 2, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                        case 3:
                            q8DotTile<3, 2, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                        case 2:
                            q8DotTile<2, 2, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                        default:
                            q8DotTile<1, 2, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                    }
                } else {
                    const int8_t *xqP[1] = {
                            xq.data() +
                            static_cast<size_t>(x0) * blocksPerRow *
                                    BLOCK_SIZE};
                    const float *xdP[1] = {
                            xd.data() +
                            static_cast<size_t>(x0) * blocksPerRow};
                    float *outP[1] = {
                            out + static_cast<size_t>(p0) * rowsPerExpert +
                            rowStart};
                    switch (nRows) {
                        case 4:
                            q8DotTile<4, 1, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                        case 3:
                            q8DotTile<3, 1, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                        case 2:
                            q8DotTile<2, 1, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                        default:
                            q8DotTile<1, 1, true>(rowBase, xqP, xdP,
                                                  blocksPerRow, outP, dRows);
                            break;
                    }
                }
            }
        };
        if (nGroups > 32) {
            // Prefill: router group sizes vary; a static task-count split puts
            // the big groups on single workers.  Steal tasks dynamically.
            // One shared-atomic fetch per chunk of tiles.  At chunk 1 the
            // stealing atomic on a single cache line serialised the workers and
            // the kernel stopped scaling past ~18 threads, which is the range
            // where llama.cpp keeps scaling to 32.  TINYCODER_MOE_STEAL_CHUNK
            // overrides the default for A/B without a rebuild.
            static const uint32_t stealChunk = [] {
                const char *e = std::getenv("TINYCODER_MOE_STEAL_CHUNK");
                const long v = e ? std::strtol(e, nullptr, 10) : 0;
                return static_cast<uint32_t>(v > 0 ? v : 12);
            }();
            ThreadPool::current().parallelForSteal2(
                    0, xRows, 4, groupsPhase1, [] {}, 0, numTasks,
                    stealChunk, groupsPhase2);
        } else {
            // Decode: eight tiny groups; the static slab is cheaper.
            ThreadPool::current().parallelForSlab2(
                    0, xRows, groupsPhase1, [] {}, 0, numTasks, groupsPhase2);
        }
        return true;
    }

    // ---- AVX2 register-tiled batch GEMM for a single Q6_K matrix over a batch ----
    //
    // Generation-path kernel for the separate LM head (stored as Q6_K in the
    // model file). Computes out[s*rows + j] = sum_i X[s*cols + i] * W[j*cols + i]
    // for all tokens s and output rows j. Like the Q3_K/Q4_K kernels, each
    // token's x is quantized to Q8_K once (reused across all rows), rows are
    // tiled over 8 at a time, and the per-block Q6_K unpacking (scales, weight
    // planes) is hoisted out of the token loop (weight-stationary).
    //
    // Q6_K block layout (210 bytes per 256 elements = 0.82 B/elem vs 1.14 B/elem
    // for the Q8_K copy that would otherwise be streamed — ~28% less per-token
    // LM-head weight traffic):
    //   ql[128] @0    low 4 bits, 2 elems/byte
    //   qh[64]  @128  high 2 bits, 4 elems/byte
    //   sc[16]  @192  one SIGNED int8 scale per 16-element group
    //   d       @208  fp16 block scale
    // Sub-block s (8 sub-blocks of 32 elements) reads ql + 32*(s&1) + 64*(s>>2),
    // taking the LOW nibbles for s&2==0 (subs 0,1,4,5 — the scalar's q1/q2) or
    // the HIGH nibbles for s&2==2 (subs 2,3,6,7 — q3/q4), and qh + 32*(s>>2)
    // shifted by 2*(s&3): w' = nibble | ((qh >> 2*(s&3)) & 3) << 4 is the raw
    // 6-bit value (0..63), value = d*sc[2s or 2s+1]*(w' - 32). w' is
    // unsigned-safe in _mm256_maddubs_epi16's unsigned operand slot; the -32
    // folds through the per-lane bsum compensation (-32*sum_g sc[g]*bsum[g]),
    // the same vector-accumulator trick as the Q3_K kernel (never a scalar
    // broadcast — that counted the offset 8x and caused the Q3K bug).
    void matMulVecBatchQ6K_Q8K_AVX2(const uint8_t *W_q6k, const float *X,
                                    uint32_t seqLen, uint32_t rows,
                                    uint32_t cols, float *out) {
        // Prefill (seqLen > 1): eight rows per tile share one Q8_K activation
        // load per (block, token).  The row-outer/block-inner order this
        // replaced re-read every token's Q8_K block (292 B) for every matrix
        // row (5.5 GB of L3 traffic for one 6144x1536 layer, against 7.7 MB
        // of weights), which capped Q6_K prefill at ~70 GMAC/s.  Short
        // sequences (seqLen <= 16, the pp16 path) keep the old two-row
        // row-outer loop: the eight-row interleave costs ~5% there (q6_K pp16
        // 56.0 against 59.0).
        const uint32_t BATCH_SIZE = seqLen >= 32 ? 8u : 2u;
        constexpr uint32_t BLOCK_SIZE = 256;
        constexpr uint32_t Q6K_BLOCK_BYTES = 210;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStride = static_cast<uint64_t>(blocksPerRow) * Q6K_BLOCK_BYTES;

        // Branch-free fp16->fp32 via the shared LUT (branch-per-call
        // elimination: this kernel calls it 2x per (row, block) — ~97k vocab
        // rows x 6 blocks x 2 per generated token).
        auto halfToFloat = [](uint16_t h) -> float {
            return tinycoder::GGMLDequantize::halfToFloatBranchFree(h);
        };

        // Quantize each token's x to Q8_K once (reused across all rows). SHARED
        // buffer — written by the calling thread before parallelFor, read by workers.
        static thread_local std::vector<tinycoder::Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        GGMLDequantize::quantizeQ8KBatch(X, seqLen, cols,
                                         q8All.data());
        // Snapshot the (per-thread) activation pointer: the parallel
        // region below must not resolve `q8All` by name, or every worker
        // would see its own empty copy (that segfaulted).
        const tinycoder::Q8KBlock *q8p = q8All.data();

        // Scale shuffle table (q3k pattern): Q6_K also has 16 scales (one per
        // 16-element group), so each 32-element sub-block uses TWO scales:
        // sc[2s] for its first 16 lanes and sc[2s+1] for its last 16 lanes.
        // The 4 rows below operate on the 32-byte scale vector {sc[0..7],
        // sc[0..7]} (chunk 0) or {sc[8..15], sc[8..15]} (chunk 1); each row
        // broadcasts bytes (4s, 4s+1) = sc[2s] to lanes 0-7 and bytes (4s+2,
        // 4s+3) = sc[2s+1] to lanes 8-15.
        static const uint8_t k_shuffle[128] = {
                // sub 0: sc[0] -> lanes 0-7, sc[1] -> lanes 8-15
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
                // sub 1: sc[2] -> lanes 0-7, sc[3] -> lanes 8-15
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
                // sub 2: sc[4] -> lanes 0-7, sc[5] -> lanes 8-15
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
                // sub 3: sc[6] -> lanes 0-7, sc[7] -> lanes 8-15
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
        const __m256i mask3 = _mm256_set1_epi8(0x03);
        const __m256i lowmask = _mm256_set1_epi8(0x0F);

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Accumulators kept as __m256 in memory: [batchSize][seqLen].
            static thread_local Vector256 acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen,
                       _mm256_setzero_ps());

            // Per-block weight setup for a COMPACT Q6_K block: the fp16 block
            // scale d, the 16 SIGNED int16 scales (raw sc[g], no -32 shift —
            // unlike Q3_K), the two shuffled scale vectors, and the 8 w' byte
            // planes (raw 6-bit 0..63). Computed ONCE per (block, row), then
            // reused across all seqLen tokens.
            struct Q6KSetup {
                float d;               // fp16 block scale
                __m256i s16;           // 16 signed int16 scales sc[0..15]
                __m256i scales_shuf[2];// chunk c = {sc[8c..8c+7] x2}
                __m256i w[8];          // 8 sub-blocks of 32 w' bytes (0..63)
            };
            auto makeSetup = [&](const uint8_t *blockData) -> Q6KSetup {
                Q6KSetup st;
                st.d = halfToFloat(*(const uint16_t *) (blockData + 208));
                const uint8_t *ql = blockData;
                const uint8_t *qh = blockData + 128;
                const int8_t *sc = reinterpret_cast<const int8_t *>(blockData + 192);

                // Sign-extend the 16 raw int8 scales to int16 for both the bsum
                // compensation (madd_epi16) and the shuffle broadcast.
                __m256i s16 = _mm256_cvtepi8_epi16(
                        loadu128(sc));
                st.s16 = s16;
                __m128i slo = _mm256_extracti128_si256(s16, 0);
                __m128i shi = _mm256_extracti128_si256(s16, 1);
                st.scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st.scales_shuf[1] = _mm256_set_m128i(shi, shi);

                for (int s = 0; s < 8; ++s) {
                    const uint8_t *qsrc = ql + 32 * (s & 1) + 64 * (s >> 2);
                    __m256i qb = loadu256(qsrc);
                    __m256i qlq;
                    if ((s & 2) == 0) {
                        // subs 0,1,4,5: the scalar's q1/q2 low-nibble pairs
                        qlq = _mm256_and_si256(qb, lowmask);
                    } else {
                        // subs 2,3,6,7: the scalar's q3/q4 high-nibble pairs
                        qlq = _mm256_and_si256(_mm256_srli_epi16(qb, 4), lowmask);
                    }
                    const uint8_t *qhsrc = qh + 32 * (s >> 2);
                    __m256i qhb = loadu256(qhsrc);
                    __m256i qhi = _mm256_and_si256(
                            _mm256_srli_epi16(qhb, 2 * (s & 3)), mask3);
                    st.w[s] = _mm256_or_si256(qlq, _mm256_slli_epi16(qhi, 4));
                }
                return st;
            };

            // Compute the block contribution for one matrix row block:
            //   d * d8 * sum_s sub-block( sc * w' * qs_x ) - 32 * d * d8 * sum_g sc[g]*bsum[g]
            // L7: the k_shuffle table is hoisted to the TILE level (identical
            // for every block/row of the matrix) instead of being reloaded per
            // (row, block) — ~97k vocab rows × 6 blocks × 4 loads per token.
            __m256i k_shuf[4] = {
                    loadu256(k_shuffle + 0),
                    loadu256(k_shuffle + 32),
                    loadu256(k_shuffle + 64),
                    loadu256(k_shuffle + 96),
            };
            auto blockDot = [&](const Q6KSetup &st, const __m256i *xv,
                                const int16_t *bsums, float d8) -> __m256 {
                // Offset term (folds the -32 of w_eff = w' - 32 through the
                // bsums): -32 * d * d8 * sum_g sc[g]*bsum[g].
                //
                // IMPORTANT: keep this as a VECTOR of per-lane products. The
                // store code horizontally sums the 8 accumulator lanes, so a
                // scalar broadcast (_mm256_set1_ps) of the TOTAL would count it
                // 8x (the Q3K bug). Scaling each lane of bprod and summing at
                // store counts it exactly once.
                __m256i bprod = _mm256_madd_epi16(
                        st.s16, loadu256(bsums));
                __m256 acc = _mm256_mul_ps(
                        _mm256_set1_ps(-32.0f * st.d * d8),
                        _mm256_cvtepi32_ps(bprod));

                for (int chunk = 0; chunk < 2; ++chunk) {
                    __m256i sumi = _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; ++sub) {
                        int idx = chunk * 4 + sub;
                        // w' in the unsigned slot, x (signed int8) in the signed slot.
                        __m256i p = _mm256_maddubs_epi16(st.w[idx], xv[idx]);
                        __m256i shuf = k_shuf[sub];
                        p = _mm256_madd_epi16(
                                _mm256_shuffle_epi8(
                                        st.scales_shuf[chunk], shuf),
                                p);
                        sumi = _mm256_add_epi32(sumi, p);
                    }
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(st.d * d8),
                                          _mm256_cvtepi32_ps(sumi), acc);
                }
                return acc;
            };

            if (seqLen <= 1) {
                // Generation: stream one row sequentially through DRAM.
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *rowBase =
                            W_q6k +
                            (static_cast<uint64_t>(rowStart) + r) * rowStride;
                    if (r + 1 < batchSize) {
                        _mm_prefetch((const char *) (rowBase + rowStride),
                                     _MM_HINT_T0);
                    }
                    Q6KSetup st;
                    for (uint32_t b = 0; b < blocksPerRow; ++b) {
                        const uint8_t *block =
                                rowBase +
                                static_cast<uint64_t>(b) * Q6K_BLOCK_BYTES;
                        if (b + 2 < blocksPerRow) {
                            _mm_prefetch(
                                    (const char *) (block + 2 * Q6K_BLOCK_BYTES),
                                    _MM_HINT_T0);
                        }
                        st = makeSetup(block);
                        const tinycoder::Q8KBlock &q8 =
                                q8p[static_cast<size_t>(b)];
                        __m256i xv[8];
                        for (int i = 0; i < 8; ++i) {
                            xv[i] = loadu256(q8.qs + i * 32);
                        }
                        size_t accIdx = static_cast<size_t>(r);
                        acc[accIdx] = _mm256_add_ps(
                                acc[accIdx],
                                blockDot(st, xv, q8.bsums, q8.d));
                    }
                }
            } else if (seqLen < 32) {
                // Short prefill: sequential row streaming.  The old order
                // keeps one setup in L1 while walking that row's 16 tokens and
                // lets the prefetcher follow one contiguous weight stream; the
                // eight-row interleave below lost q6_K pp16 59.0 -> 56.0.
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *rowBase =
                            W_q6k +
                            (static_cast<uint64_t>(rowStart) + r) * rowStride;
                    if (r + 1 < batchSize) {
                        _mm_prefetch((const char *) (rowBase + rowStride),
                                     _MM_HINT_T0);
                    }
                    Q6KSetup st;
                    for (uint32_t b = 0; b < blocksPerRow; ++b) {
                        const uint8_t *block =
                                rowBase +
                                static_cast<uint64_t>(b) * Q6K_BLOCK_BYTES;
                        if (b + 2 < blocksPerRow) {
                            _mm_prefetch(
                                    (const char *) (block +
                                                    2 * Q6K_BLOCK_BYTES),
                                    _MM_HINT_T0);
                        }
                        st = makeSetup(block);
                        for (uint32_t s = 0; s < seqLen; ++s) {
                            const tinycoder::Q8KBlock &q8 =
                                    q8p[static_cast<size_t>(s) * blocksPerRow +
                                        b];
                            __m256i xv[8];
                            for (int i = 0; i < 8; ++i) {
                                xv[i] = loadu256(q8.qs + i * 32);
                            }
                            const size_t accIdx =
                                    static_cast<size_t>(r) * seqLen + s;
                            acc[accIdx] = _mm256_add_ps(
                                    acc[accIdx],
                                    blockDot(st, xv, q8.bsums, q8.d));
                        }
                    }
                }
            } else {
                // Prefill: one setup per row for the current block, then walk
                // the token's Q8_K block once and apply it to every row in the
                // tile.  The contributions are added in ascending block order
                // per (row, token), so the result is bit-identical to the
                // row-outer order.
                Q6KSetup st[8];
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    for (uint32_t r = 0; r < batchSize; ++r) {
                        const uint8_t *block =
                                W_q6k +
                                (static_cast<uint64_t>(rowStart) + r) *
                                        rowStride +
                                static_cast<uint64_t>(b) * Q6K_BLOCK_BYTES;
                        if (b + 2 < blocksPerRow) {
                            _mm_prefetch(
                                    (const char *) (block +
                                                    2 * Q6K_BLOCK_BYTES),
                                    _MM_HINT_T0);
                        }
                        st[r] = makeSetup(block);
                    }
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const tinycoder::Q8KBlock &q8 =
                                q8p[static_cast<size_t>(s) * blocksPerRow + b];
                        __m256i xv[8];
                        for (int i = 0; i < 8; ++i) {
                            xv[i] = loadu256(q8.qs + i * 32);
                        }
                        for (uint32_t r = 0; r < batchSize; ++r) {
                            const size_t accIdx =
                                    static_cast<size_t>(r) * seqLen + s;
                            acc[accIdx] = _mm256_add_ps(
                                    acc[accIdx],
                                    blockDot(st[r], xv, q8.bsums, q8.d));
                        }
                    }
                }
            }

            // Store results (horizontal sum each accumulator once).
            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    __m256 v = acc[static_cast<size_t>(r) * seqLen + s];
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 sum128 = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                                _mm_add_ps(lo, hi));
                    sum128 = _mm_hadd_ps(sum128, sum128);
                    out[static_cast<size_t>(s) * rows + rowStart + r] =
                            _mm_cvtss_f32(sum128);
                }
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for COMPACT (raw GGUF) Q2_K weights ----
    // Used for the separate LM head after the load-time Q2_K re-quant (Lever C:
    // 84 B/block vs Q6_K's 210 B/block, ~191->76 MB/token of LM-head weight
    // traffic). The per-block setup (fp16 d/dmin, 4-bit scale/min nibbles, 8
    // unpacked 2-bit planes) is hoisted out of the token loop
    // (weight-stationary) and the inner 32-element sub-block dots run through
    // _mm256_maddubs_epi16 against the Q8_K x-vector (the min term folds through
    // the Q8KBlock bsums) — the same machinery as
    // matMulVecFusedGateUpQ2_K_Compact_Q8_AVX2's blockDot, but streaming a
    // single LM-head matrix over a batch of tokens. Accumulators stay in __m256
    // registers; out is written [seqLen, rows] row-major to match the other
    // LM-head batch kernels.
    void matMulVecBatchQ2K_Compact_Q8K_AVX2(const uint8_t *W_q2k,
                                            const float *X,
                                            uint32_t seqLen, uint32_t rows,
                                            uint32_t cols, float *out) {
        constexpr uint32_t BATCH_SIZE = 8;
        constexpr uint32_t BLOCK_SIZE = 256;
        constexpr uint32_t COMPACT_BLOCK_BYTES = 84;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStrideBytes = static_cast<uint64_t>(blocksPerRow) * COMPACT_BLOCK_BYTES;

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

        // Quantize each token's x to Q8_K once (reused across all rows). SHARED
        // buffer — written by the calling thread before parallelFor, read by workers.
        static thread_local std::vector<tinycoder::Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        GGMLDequantize::quantizeQ8KBatch(X, seqLen, cols,
                                         q8All.data());
        // Snapshot the (per-thread) activation pointer: the parallel
        // region below must not resolve `q8All` by name, or every worker
        // would see its own empty copy (that segfaulted).
        const tinycoder::Q8KBlock *q8p = q8All.data();

        // Scale shuffle table (q2k compact pattern): for each 16-element group,
        // duplicate its (scale, next-scale) 16-bit pair across 8 int16 lanes.
        // Identical to the fused gate+up compact kernel (element order matches
        // the compact block's 4-bit scale nibble expansion).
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
        const __m256i mask3 = _mm256_set1_epi8(0x03);

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Accumulators kept as __m256 in memory: [batchSize][seqLen].
            static thread_local Vector256 acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen,
                       _mm256_setzero_ps());

            // Per-block weight setup for a COMPACT Q2_K block: the fp16 d/dmin,
            // the min nibbles (int16), the two shuffled scale vectors, and the
            // 8 unpacked q2 planes (256 expanded values). Computed ONCE per
            // (block column, row), then reused across all seqLen tokens.
            struct QKSetup {
                float dq;
                float ndmin;
                __m256i mins;
                __m256i scales_shuf[2];
                __m256i q2[8];
            };
            auto makeSetup = [&](const uint8_t *blockData) -> QKSetup {
                QKSetup st;
                st.dq = halfToFloat(*(const uint16_t *) (blockData + 80));
                st.ndmin = -halfToFloat(*(const uint16_t *) (blockData + 82));
                const uint8_t *scales = blockData;
                // Min term mins (high nibbles).
                __m128i ms = loadu128(scales);
                __m128i mins8 = _mm_and_si128(_mm_srli_epi16(ms, 4), _mm_set1_epi8(0xF));
                st.mins = _mm256_cvtepi8_epi16(mins8);
                // Scales (low nibbles) -> shuffled scale vectors.
                __m128i scales8 = _mm_and_si128(ms, _mm_set1_epi8(0xF));
                __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
                __m128i slo = _mm256_extracti128_si256(scales16, 0);
                __m128i shi = _mm256_extracti128_si256(scales16, 1);
                st.scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st.scales_shuf[1] = _mm256_set_m128i(shi, shi);
                // Unpack the 2-bit planes (byte-identical to prepackQ2_K's
                // expansion, so the scale/min shuffle math stays valid).
                for (int h = 0; h < 2; ++h) {
                    const uint8_t *qsrc = blockData + 16 + h * 32;
                    __m256i b = loadu256(qsrc);
                    st.q2[h * 4 + 0] = _mm256_and_si256(b, mask3);
                    __m256i s2 = _mm256_srli_epi16(b, 2);
                    st.q2[h * 4 + 1] = _mm256_and_si256(s2, mask3);
                    __m256i s4 = _mm256_srli_epi16(s2, 2);
                    st.q2[h * 4 + 2] = _mm256_and_si256(s4, mask3);
                    __m256i s6 = _mm256_srli_epi16(s4, 2);
                    st.q2[h * 4 + 3] = _mm256_and_si256(s6, mask3);
                }
                return st;
            };

            // Compute the block contribution for one matrix row block:
            //   dq * d * sum_g sc[g]*(q2 . q8)_g - dmin * d * sum_g mn[g]*bsum[g]
            auto blockDot = [&](const QKSetup &st, const __m256i *q8_ymm,
                                const int16_t *bsums, float d) -> __m256 {
                // Min term: -dmin * d * sum(mins * bsums). Kept as a per-lane
                // vector so the horizontal sum at store counts it exactly once.
                __m256i prod = _mm256_madd_epi16(
                        st.mins, loadu256(bsums));
                __m256 minTerm = _mm256_fmadd_ps(
                        _mm256_set1_ps(st.ndmin * d), _mm256_cvtepi32_ps(prod),
                        _mm256_setzero_ps());

                // §3 Optimization: Hoist k_shuffle tables into registers.
                __m256i k_shuf[4] = {
                        loadu256(k_shuffle + 0),
                        loadu256(k_shuffle + 32),
                        loadu256(k_shuffle + 64),
                        loadu256(k_shuffle + 96),
                };

                __m256 acc = _mm256_setzero_ps();
                // 2 chunks of 128 elements each (256 total)
                for (int chunk = 0; chunk < 2; ++chunk) {
                    __m256i sumi = _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; ++sub) {
                        int idx = chunk * 4 + sub;
                        // q2 (0..3 unsigned) in the unsigned slot, x (int8) in
                        // the signed slot.
                        __m256i p = _mm256_maddubs_epi16(st.q2[idx], q8_ymm[idx]);
                        __m256i shuf = k_shuf[sub];
                        p = _mm256_madd_epi16(
                                _mm256_shuffle_epi8(st.scales_shuf[chunk], shuf), p);
                        sumi = _mm256_add_epi32(sumi, p);
                    }
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(st.dq * d),
                                          _mm256_cvtepi32_ps(sumi), acc);
                }
                return _mm256_add_ps(acc, minTerm);
            };

            // §4 Optimization: Prefetch weights one block ahead to hide DRAM latency.
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                {
                    uint32_t prefetchB = std::min(b + 128, blocksPerRow - 1);
                    const uint8_t *prefetchBlock = W_q2k +
                                                   static_cast<uint64_t>(rowStart) * rowStrideBytes +
                                                   static_cast<uint64_t>(prefetchB) * COMPACT_BLOCK_BYTES;
                    _mm_prefetch((const char *) prefetchBlock, _MM_HINT_T0);
                }
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *block =
                            W_q2k + (static_cast<uint64_t>(rowStart) + r) * rowStrideBytes +
                            static_cast<uint64_t>(b) * COMPACT_BLOCK_BYTES;
                    QKSetup st = makeSetup(block);

                    // Q8_K x data loaded once per (block, token), reused across
                    // the batchSize rows in this tile.
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const tinycoder::Q8KBlock &q8 =
                                q8p[static_cast<size_t>(s) * blocksPerRow + b];
                        __m256i xv[8];
                        for (int i = 0; i < 8; ++i) {
                            xv[i] = loadu256(q8.qs + i * 32);
                        }
                        size_t accIdx = static_cast<size_t>(r) * seqLen + s;
                        acc[accIdx] = _mm256_add_ps(
                                acc[accIdx],
                                blockDot(st, xv, q8.bsums, q8.d));
                    }
                }
            }

            // Store results (horizontal sum each accumulator once).
            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    __m256 v = acc[static_cast<size_t>(r) * seqLen + s];
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 sum128 = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                                _mm_add_ps(lo, hi));
                    sum128 = _mm_hadd_ps(sum128, sum128);
                    out[static_cast<size_t>(s) * rows + rowStart + r] =
                            _mm_cvtss_f32(sum128);
                }
            }
        });
    }


}// namespace tinycoder::simd
#endif// __AVX2__ && __FMA__
