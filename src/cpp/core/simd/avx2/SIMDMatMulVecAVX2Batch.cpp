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

// AVX2 batch GEMM kernels (Q2_K through Q6_K, i-quants, compact layouts).
// Split out of SIMDMatMulVecAVX2.cpp; the shared aligned allocator and
// Vector256 live in SIMDMatMulVecAVX2Common.hpp.

#include "SIMDMatMulVecAVX2Common.hpp"

#if defined(__AVX2__) && defined(__FMA__)
namespace tinycoder::simd {

    // ---- AVX2 register-tiled batch GEMM for Q2_K (8 rows at a time) ----
    //
    // This kernel processes BATCH_SIZE=8 rows in parallel using AVX2 registers.
    // For each tile of 8 rows, we accumulate into ymm registers across all
    // block columns before storing. This eliminates redundant reads of the
    // Q8_K x-vector data and keeps intermediate results in registers.
    //
    // The key optimization over the row-by-row approach:
    //   - Q8_K data is loaded once per block column and reused across 8 rows
    //   - Accumulators stay in ymm registers across all block columns
    //   - Reduced memory bandwidth for x-vector (Q8_K) by ~8x
    //
    void matMulVecBatchQ2_K_PrePacked_Q8_AVX2(
            const uint8_t *prepackedData,
            const float *x,
            uint32_t rows,
            uint32_t cols,
            float *result) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t PREPACKED_BLOCK_BYTES = 276;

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

        // Quantize x to Q8_K once
        // Copy x to a mutable buffer to handle partial blocks (zero-padding)
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        std::vector<float> xCopy(cols + blocksPerRow * BLOCK_SIZE - cols);
        std::memcpy(xCopy.data(), x, cols * sizeof(float));
        // Zero-pad remaining elements
        std::memset(xCopy.data() + cols, 0, (xCopy.size() - cols) * sizeof(float));

        std::vector<Q8KBlock> q8(blocksPerRow);
        {
            // Inline quantizeQ8K
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                const float *xb = xCopy.data() + b * BLOCK_SIZE;
                Q8KBlock &blk = q8[b];
                float max = 0.0f;
                float amax = 0.0f;
                for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                    float ax = std::fabs(xb[j]);
                    if (ax > amax) {
                        amax = ax;
                        max = xb[j];
                    }
                }
                if (amax == 0.0f) {
                    blk.d = 0.0f;
                    std::memset(blk.qs, 0, BLOCK_SIZE);
                    std::memset(blk.bsums, 0, sizeof(blk.bsums));
                    continue;
                }
                const float iscale = -127.0f / max;
                for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                    int v = static_cast<int>(std::lrintf(iscale * xb[j]));
                    blk.qs[j] = static_cast<int8_t>(std::min(127, v));
                }
                for (uint32_t j = 0; j < BLOCK_SIZE / 16; ++j) {
                    int sum = 0;
                    for (uint32_t ii = 0; ii < 16; ++ii) {
                        sum += blk.qs[j * 16 + ii];
                    }
                    blk.bsums[j] = static_cast<int16_t>(sum);
                }
                blk.d = 1.0f / iscale;
            }
        }

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        // Each tile of 8 rows is independent; the Q8_K x-vector data (q8) is
        // shared read-only across threads.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Initialize accumulators for this batch
            // acc[8][8] = accumulators for 8 rows x 8 float lanes
            __m256 acc[8] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                             _mm256_setzero_ps(), _mm256_setzero_ps(),
                             _mm256_setzero_ps(), _mm256_setzero_ps(),
                             _mm256_setzero_ps(), _mm256_setzero_ps()};

            // Process each block column
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                const Q8KBlock &q8Block = q8[b];
                const float d = q8Block.d;

                // Load Q8_K block into registers once per batch
                // We'll process it for all 8 rows
                __m256i q8_ymm[8];// 8 x 32-byte blocks = 256 elements
                for (int i = 0; i < 8; ++i) {
                    q8_ymm[i] = _mm256_loadu_si256((const __m256i *) (q8Block.qs + i * 32));
                }

                // Process each row in the batch
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *rowData = prepackedData +
                                             static_cast<uint64_t>(rowStart + r) *
                                                     static_cast<uint64_t>(blocksPerRow) *
                                                     PREPACKED_BLOCK_BYTES;
                    const uint8_t *blockData = rowData + b * PREPACKED_BLOCK_BYTES;

                    const float dq = halfToFloat(*(const uint16_t *) (blockData + 16));
                    const float dmin = halfToFloat(*(const uint16_t *) (blockData + 18));
                    const uint8_t *scales = blockData;
                    const uint8_t *qs_expanded = blockData + 20;

                    // Compute min term: -dmin * d * sum(mins * bsums)
                    // NOTE: The min term does NOT include dq (unlike the main term which uses dq * d)
                    __m128i mins_and_scales = _mm_loadu_si128((const __m128i *) scales);
                    __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), _mm_set1_epi8(0xF));
                    __m256i mins = _mm256_cvtepi8_epi16(mins8);
                    __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i *) q8Block.bsums));
                    __m256 minTerm = _mm256_fmadd_ps(_mm256_set1_ps(-dmin * d), _mm256_cvtepi32_ps(prod), _mm256_setzero_ps());

                    // Scale shuffle table (same as in dotProductQ2_K_PrePacked_Q8_AVX2)
                    // §3 Optimization: hoist shuffle table load out of inner loop — register copy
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

                    // Load scale bytes — plus hoist shuffle tables into registers
                    __m128i sc128 = _mm_loadu_si128((const __m128i *) scales);
                    __m128i scales8 = _mm_and_si128(sc128, _mm_set1_epi8(0xF));
                    __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
                    __m128i slo = _mm256_extracti128_si256(scales16, 0);
                    __m128i shi = _mm256_extracti128_si256(scales16, 1);
                    __m256i scales_shuf[2] = {
                            _mm256_set_m128i(slo, slo),
                            _mm256_set_m128i(shi, shi),
                    };

                    // Hoist 4 shuffle vectors into registers once per block row setup
                    __m256i k_shuf[4] = {
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                    };

                    // Load scale bytes (re-do, scales needed below)
                    sc128 = _mm_loadu_si128((const __m128i *) scales);
                    scales8 = _mm_and_si128(sc128, _mm_set1_epi8(0xF));
                    scales16 = _mm256_cvtepi8_epi16(scales8);
                    slo = _mm256_extracti128_si256(scales16, 0);
                    shi = _mm256_extracti128_si256(scales16, 1);
                    scales_shuf[0] = _mm256_set_m128i(slo, slo);
                    scales_shuf[1] = _mm256_set_m128i(shi, shi);

                    // Process 2 chunks of 128 elements each (256 total).
                    // chunk 0 -> elements 0-127, scales_shuf[0] (scales 0-7)
                    // chunk 1 -> elements 128-255, scales_shuf[1] (scales 8-15)
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        __m256i sumi = _mm256_setzero_si256();

                        // 4 sub-chunks of 32 elements each = 128 elements.
                        for (int sub = 0; sub < 4; ++sub) {
                            int idx = chunk * 4 + sub;
                            __m256i q2 = _mm256_loadu_si256((const __m256i *) (qs_expanded + idx * 32));
                            __m256i q8v = q8_ymm[idx];// Already loaded Q8_K for this sub-chunk
                            __m256i p = _mm256_maddubs_epi16(q2, q8v);
                            __m256i shuf = k_shuf[sub];
                            p = _mm256_madd_epi16(_mm256_shuffle_epi8(scales_shuf[chunk], shuf), p);
                            sumi = _mm256_add_epi32(sumi, p);
                        }

                        // acc[r] += dq * d * sumi
                        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dq * d), _mm256_cvtepi32_ps(sumi), acc[r]);
                    }

                    // acc[r] -= dmin * d * sum(mins * bsums)
                    acc[r] = _mm256_add_ps(acc[r], minTerm);
                }
            }

            // Store results for this batch
            for (uint32_t r = 0; r < batchSize; ++r) {
                __m128 hi = _mm256_extractf128_ps(acc[r], 1);
                __m128 lo = _mm256_castps256_ps128(acc[r]);
                __m128 sum128 = _mm_add_ps(lo, hi);
                sum128 = _mm_hadd_ps(sum128, sum128);
                sum128 = _mm_hadd_ps(sum128, sum128);
                result[rowStart + r] = _mm_cvtss_f32(sum128);
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for fused Q2_K gate+up (8 rows) ----
    //
    // Computes gate = x * W_gate^T and up = x * W_up^T in a single register-tiled
    // pass. For each tile of BATCH_SIZE=8 rows, the Q8_K x-vector data is loaded
    // once and reused across all 8 rows AND both matrices, halving the dominant
    // x-vector memory traffic vs. computing gate and up separately.
    void matMulVecBatchGateUpQ2_K_PrePacked_Q8_AVX2(
            const uint8_t *gatePrepacked,
            const uint8_t *upPrepacked,
            const float *x,
            uint32_t rows,
            uint32_t cols,
            float *gateOut,
            float *upOut) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t PREPACKED_BLOCK_BYTES = 276;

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

        // Quantize x to Q8_K once (reused across all rows AND both matrices)
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        std::vector<float> xCopy(cols + blocksPerRow * BLOCK_SIZE - cols);
        std::memcpy(xCopy.data(), x, cols * sizeof(float));
        std::memset(xCopy.data() + cols, 0, (xCopy.size() - cols) * sizeof(float));

        std::vector<Q8KBlock> q8(blocksPerRow);
        {
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                const float *xb = xCopy.data() + b * BLOCK_SIZE;
                Q8KBlock &blk = q8[b];
                float max = 0.0f;
                float amax = 0.0f;
                for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                    float ax = std::fabs(xb[j]);
                    if (ax > amax) {
                        amax = ax;
                        max = xb[j];
                    }
                }
                if (amax == 0.0f) {
                    blk.d = 0.0f;
                    std::memset(blk.qs, 0, BLOCK_SIZE);
                    std::memset(blk.bsums, 0, sizeof(blk.bsums));
                    continue;
                }
                const float iscale = -127.0f / max;
                for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
                    int v = static_cast<int>(std::lrintf(iscale * xb[j]));
                    blk.qs[j] = static_cast<int8_t>(std::min(127, v));
                }
                for (uint32_t j = 0; j < BLOCK_SIZE / 16; ++j) {
                    int sum = 0;
                    for (uint32_t ii = 0; ii < 16; ++ii) {
                        sum += blk.qs[j * 16 + ii];
                    }
                    blk.bsums[j] = static_cast<int16_t>(sum);
                }
                blk.d = 1.0f / iscale;
            }
        }

        // Scale shuffle table (q3k pattern): for each 16-element group, duplicate
        // its 16-bit scale across 8 int16 lanes.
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

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        // Each tile of 8 rows is independent; the Q8_K x-vector data (q8) is
        // shared read-only across threads.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            __m256 gateAcc[8] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                                 _mm256_setzero_ps(), _mm256_setzero_ps(),
                                 _mm256_setzero_ps(), _mm256_setzero_ps(),
                                 _mm256_setzero_ps(), _mm256_setzero_ps()};
            __m256 upAcc[8] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                               _mm256_setzero_ps(), _mm256_setzero_ps(),
                               _mm256_setzero_ps(), _mm256_setzero_ps(),
                               _mm256_setzero_ps(), _mm256_setzero_ps()};

            // Process each block column
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                const Q8KBlock &q8Block = q8[b];
                const float d = q8Block.d;

                // Load Q8_K block into registers once per batch
                __m256i q8_ymm[8];// 8 x 32-byte blocks = 256 elements
                for (int i = 0; i < 8; ++i) {
                    q8_ymm[i] = _mm256_loadu_si256((const __m256i *) (q8Block.qs + i * 32));
                }

                // Compute the block contribution for one matrix row block.
                // Returns the accumulated __m256 (main term + min term).
                auto blockDot = [&](const uint8_t *blockData) -> __m256 {
                    const float dq = halfToFloat(*(const uint16_t *) (blockData + 16));
                    const float dmin = halfToFloat(*(const uint16_t *) (blockData + 18));
                    const uint8_t *scales = blockData;
                    const uint8_t *qs_expanded = blockData + 20;

                    // Min term: -dmin * d * sum(mins * bsums)
                    __m128i mins_and_scales = _mm_loadu_si128((const __m128i *) scales);
                    __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), _mm_set1_epi8(0xF));
                    __m256i mins = _mm256_cvtepi8_epi16(mins8);
                    __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i *) q8Block.bsums));
                    __m256 minTerm = _mm256_fmadd_ps(_mm256_set1_ps(-dmin * d), _mm256_cvtepi32_ps(prod), _mm256_setzero_ps());

                    // Load scale bytes
                    __m128i sc128 = _mm_loadu_si128((const __m128i *) scales);
                    __m128i scales8 = _mm_and_si128(sc128, _mm_set1_epi8(0xF));
                    __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
                    __m128i slo = _mm256_extracti128_si256(scales16, 0);
                    __m128i shi = _mm256_extracti128_si256(scales16, 1);
                    __m256i scales_shuf[2] = {
                            _mm256_set_m128i(slo, slo),
                            _mm256_set_m128i(shi, shi),
                    };

                    // §3 Optimization: Hoist k_shuffle tables into registers before inner loop
                    __m256i k_shuf[4] = {
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                            _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                    };

                    __m256 acc = _mm256_setzero_ps();
                    // 2 chunks of 128 elements each (256 total)
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        __m256i sumi = _mm256_setzero_si256();
                        for (int sub = 0; sub < 4; ++sub) {
                            int idx = chunk * 4 + sub;
                            __m256i q2 = _mm256_loadu_si256((const __m256i *) (qs_expanded + idx * 32));
                            __m256i q8v = q8_ymm[idx];
                            __m256i p = _mm256_maddubs_epi16(q2, q8v);
                            __m256i shuf = k_shuf[sub];
                            p = _mm256_madd_epi16(_mm256_shuffle_epi8(scales_shuf[chunk], shuf), p);
                            sumi = _mm256_add_epi32(sumi, p);
                        }
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(dq * d), _mm256_cvtepi32_ps(sumi), acc);
                    }
                    acc = _mm256_add_ps(acc, minTerm);
                    return acc;
                };

                // Process each row in the batch
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *gateRow = gatePrepacked +
                                             static_cast<uint64_t>(rowStart + r) *
                                                     static_cast<uint64_t>(blocksPerRow) *
                                                     PREPACKED_BLOCK_BYTES;
                    const uint8_t *upRow = upPrepacked +
                                           static_cast<uint64_t>(rowStart + r) *
                                                   static_cast<uint64_t>(blocksPerRow) *
                                                   PREPACKED_BLOCK_BYTES;
                    const uint8_t *gateBlock = gateRow + b * PREPACKED_BLOCK_BYTES;
                    const uint8_t *upBlock = upRow + b * PREPACKED_BLOCK_BYTES;

                    gateAcc[r] = _mm256_add_ps(gateAcc[r], blockDot(gateBlock));
                    upAcc[r] = _mm256_add_ps(upAcc[r], blockDot(upBlock));
                }
            }

            // Store results for this batch
            for (uint32_t r = 0; r < batchSize; ++r) {
                auto hsum = [](__m256 v) -> float {
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 sum128 = _mm_add_ps(lo, hi);
                    sum128 = _mm_hadd_ps(sum128, sum128);
                    sum128 = _mm_hadd_ps(sum128, sum128);
                    return _mm_cvtss_f32(sum128);
                };
                gateOut[rowStart + r] = hsum(gateAcc[r]);
                upOut[rowStart + r] = hsum(upAcc[r]);
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for fused Q2_K gate+up over a batch ----
    //
    // Prefill kernel. Computes gateOut[s*rows + j] and upOut[s*rows + j] for all
    // tokens s and output rows j. The dominant prefill cost is re-reading the
    // weight matrix once per token. This kernel fixes that: for each tile of 8
    // rows, the weight blocks are loaded once and reused across all seqLen tokens,
    // cutting weight-matrix memory traffic by ~seqLen. Q8_K x-vector data is
    // loaded once per (token, block) and reused across the 8 rows in the tile.
    void matMulVecBatchGateUpQ2_K_PrePacked_Q8_Batch_AVX2(
            const uint8_t *gatePrepacked,
            const uint8_t *upPrepacked,
            const float *X,
            uint32_t seqLen,
            uint32_t rows,
            uint32_t cols,
            float *gateOut,
            float *upOut,
            bool applySwish) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t PREPACKED_BLOCK_BYTES = 276;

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

        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStrideBytes = static_cast<uint64_t>(blocksPerRow) * PREPACKED_BLOCK_BYTES;

        // Quantize each token's x to Q8_K once (reused across all rows AND both
        // matrices).
        // P7: reusable grow-only scratch instead of a fresh heap allocation on
        // every prefill call. This buffer is written by the CALLING thread
        // before the parallelFor and only read by workers afterwards, so it
        // must be SHARED (a thread_local would give workers an empty copy).
        // The kernels are invoked serially from the forward() path, so a plain
        // static is safe.
        static std::vector<Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        for (uint32_t s = 0; s < seqLen; ++s) {
            GGMLDequantize::quantizeQ8K(X + static_cast<size_t>(s) * cols, cols,
                                        q8All.data() + static_cast<size_t>(s) * blocksPerRow);
        }

        // Scale shuffle table (q3k pattern): for each 16-element group, duplicate
        // its 16-bit scale across 8 int16 lanes.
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

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Accumulators kept as __m256 in memory: [batchSize][seqLen].
            // Vector256 uses a 32-byte-aligned allocator so the _mm256_* stores
            // below stay aligned and no -Wignored-attributes warning is emitted.
            // P7: thread-local reusable accumulators (grows on demand, zeroed per
            // tile) — no per-tile heap allocation.
            static thread_local Vector256 gateAcc;
            static thread_local Vector256 upAcc;
            gateAcc.assign(static_cast<size_t>(batchSize) * seqLen,
                           _mm256_setzero_ps());
            upAcc.assign(static_cast<size_t>(batchSize) * seqLen,
                         _mm256_setzero_ps());

            // Per-block weight setup: the fp16 d/dmin, the int16 mins (for the
            // min term), the two shuffled scale vectors, and the 256 expanded q2
            // values. This is computed ONCE per (block column, row) and reused
            // across all tokens by running the token loop inside the row loop
            // (weight-stationary registers), instead of re-loading the q2 values
            // and recomputing the port-5-heavy scale setup for every token.
            struct QKSetup {
                float dq;
                float ndmin;
                __m256i mins;
                __m256i scales_shuf[2];
                const uint8_t *qs;
            };
            auto makeSetup = [&](const uint8_t *blockData) -> QKSetup {
                QKSetup st;
                st.dq = halfToFloat(*(const uint16_t *) (blockData + 16));
                st.ndmin = -halfToFloat(*(const uint16_t *) (blockData + 18));
                const uint8_t *scales = blockData;
                // Min term mins (high nibbles).
                __m128i ms = _mm_loadu_si128((const __m128i *) scales);
                __m128i mins8 = _mm_and_si128(_mm_srli_epi16(ms, 4), _mm_set1_epi8(0xF));
                st.mins = _mm256_cvtepi8_epi16(mins8);
                // Scales (low nibbles) -> shuffled scale vectors.
                __m128i scales8 = _mm_and_si128(ms, _mm_set1_epi8(0xF));
                __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
                __m128i slo = _mm256_extracti128_si256(scales16, 0);
                __m128i shi = _mm256_extracti128_si256(scales16, 1);
                st.scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st.scales_shuf[1] = _mm256_set_m128i(shi, shi);
                st.qs = blockData + 20;
                return st;
            };

            // Compute the block contribution for one matrix row block.
            // q8_ymm holds the Q8_K block's 256 int8 values in 8 ymm registers.
            auto blockDot = [&](const QKSetup &st, const __m256i *q8_ymm,
                                const int16_t *bsums, float d) -> __m256 {
                // Min term: -dmin * d * sum(mins * bsums)
                __m256i prod = _mm256_madd_epi16(st.mins, _mm256_loadu_si256((const __m256i *) bsums));
                __m256 minTerm = _mm256_fmadd_ps(_mm256_set1_ps(st.ndmin * d), _mm256_cvtepi32_ps(prod), _mm256_setzero_ps());

                // §3 Optimization: Hoist k_shuffle tables into registers before inner loop
                __m256i k_shuf[4] = {
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                };

                __m256 acc = _mm256_setzero_ps();
                // 2 chunks of 128 elements each (256 total)
                for (int chunk = 0; chunk < 2; ++chunk) {
                    __m256i sumi = _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; ++sub) {
                        int idx = chunk * 4 + sub;
                        __m256i q2 = _mm256_loadu_si256((const __m256i *) (st.qs + idx * 32));
                        __m256i q8v = q8_ymm[idx];
                        __m256i p = _mm256_maddubs_epi16(q2, q8v);
                        __m256i shuf = k_shuf[sub];
                        p = _mm256_madd_epi16(_mm256_shuffle_epi8(st.scales_shuf[chunk], shuf), p);
                        sumi = _mm256_add_epi32(sumi, p);
                    }
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(st.dq * d), _mm256_cvtepi32_ps(sumi), acc);
                }
                return _mm256_add_ps(acc, minTerm);
            };

            // For each block column, process each row with the weight data held in
            // registers across the whole token batch (weight-stationary).
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *gateBlock =
                            gatePrepacked + static_cast<uint64_t>(rowStart + r) * rowStrideBytes +
                            static_cast<uint64_t>(b) * PREPACKED_BLOCK_BYTES;
                    const uint8_t *upBlock =
                            upPrepacked + static_cast<uint64_t>(rowStart + r) * rowStrideBytes +
                            static_cast<uint64_t>(b) * PREPACKED_BLOCK_BYTES;
                    QKSetup gateSt = makeSetup(gateBlock);
                    QKSetup upSt = makeSetup(upBlock);

                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const Q8KBlock &q8 = q8All[static_cast<size_t>(s) * blocksPerRow + b];
                        const float d = q8.d;
                        __m256i q8_ymm[8];
                        for (int i = 0; i < 8; ++i) {
                            q8_ymm[i] = _mm256_loadu_si256((const __m256i *) (q8.qs + i * 32));
                        }
                        size_t accIdx = static_cast<size_t>(r) * seqLen + s;
                        gateAcc[accIdx] = _mm256_add_ps(gateAcc[accIdx],
                                                        blockDot(gateSt, q8_ymm, q8.bsums, d));
                        upAcc[accIdx] = _mm256_add_ps(upAcc[accIdx],
                                                      blockDot(upSt, q8_ymm, q8.bsums, d));
                    }
                }
            }

            // Store results (horizontal sum each accumulator once).
            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    __m256 g = gateAcc[static_cast<size_t>(r) * seqLen + s];
                    __m256 u = upAcc[static_cast<size_t>(r) * seqLen + s];
                    __m128 ghi = _mm256_extractf128_ps(g, 1);
                    __m128 glo = _mm256_castps256_ps128(g);
                    __m128 gs = _mm_hadd_ps(_mm_add_ps(glo, ghi), _mm_add_ps(glo, ghi));
                    gs = _mm_hadd_ps(gs, gs);
                    __m128 uhi = _mm256_extractf128_ps(u, 1);
                    __m128 ulo = _mm256_castps256_ps128(u);
                    __m128 us = _mm_hadd_ps(_mm_add_ps(ulo, uhi), _mm_add_ps(ulo, uhi));
                    us = _mm_hadd_ps(us, us);
                    float gVal = _mm_cvtss_f32(gs);
                    float uVal = _mm_cvtss_f32(us);
                    if (applySwish) {
                        // P5: fuse the SwiGLU activation into the kernel's epilogue
                        // (silu(gate) * up) so the separate swiGLUSIMD activation
                        // pass over the (seqLen x rows) activation tensors is
                        // removed from the prefill hot loop.
                        gVal = gVal / (1.0f + std::exp(-gVal)) * uVal;
                    }
                    gateOut[static_cast<size_t>(s) * rows + rowStart + r] = gVal;
                    upOut[static_cast<size_t>(s) * rows + rowStart + r] = uVal;
                }
            }
        });
    }

    // ---- AVX2 register-tiled fused gate+up matvec for COMPACT Q2_K weights ----
    //
    // Single-token (generation) kernel. Generation is DRAM-bandwidth-bound and
    // the fused gate+up is the dominant per-token cost; the compact 84-byte
    // Q2_K blocks (vs 276-byte prepacked) cut the weight traffic ~3.3x. The
    // 2-bit quants are unpacked to bytes on the fly (repeated srli_epi16 + and
    // 0x03), producing exactly the element indices that prepackQ2_K produces,
    // so this kernel's math is bit-identical to the prepacked batch kernel.
    void matMulVecFusedGateUpQ2_K_Compact_Q8_AVX2(
            const uint8_t *gateData,
            const uint8_t *upData,
            const float *x,
            uint32_t rows,
            uint32_t cols,
            float *gateOut,
            float *upOut,
            bool applySwish) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t COMPACT_BLOCK_BYTES = 84;

        // Branch-free fp16->fp32 via the shared LUT (this fused Q+K kernel
        // calls it per (row, block) for both matrices — per generated token).
        auto halfToFloat = [](uint16_t h) -> float {
            return tinycoder::GGMLDequantize::halfToFloatBranchFree(h);
        };

        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStrideBytes = static_cast<uint64_t>(blocksPerRow) * COMPACT_BLOCK_BYTES;

        // Quantize each token's x to Q8_K once (reused across all rows AND both
        // matrices). SHARED buffer — written by the calling thread before
        // parallelFor, read by workers.
        static std::vector<Q8KBlock> q8All;
        q8All.resize(blocksPerRow);
        GGMLDequantize::quantizeQ8K(x, cols, q8All.data());

        // Scale shuffle table (q3k pattern): for each 16-element group,
        // duplicate its 16-bit scale across 8 int16 lanes. Identical to the
        // prepacked kernels (element order matches the prepacked expansion).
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

        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Accumulators kept as __m256 in memory: [batchSize] (one per row).
            static thread_local Vector256 gateAcc;
            static thread_local Vector256 upAcc;
            gateAcc.assign(batchSize, _mm256_setzero_ps());
            upAcc.assign(batchSize, _mm256_setzero_ps());

            // Per-block weight setup for a COMPACT block: the fp16 d/dmin, the
            // int16 mins, the two shuffled scale vectors, and the 8 unpacked q2
            // planes (256 expanded values). Computed ONCE per (block column,
            // row); with seqLen==1 there is no token loop to hoist out of.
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
                __m128i ms = _mm_loadu_si128((const __m128i *) scales);
                __m128i mins8 = _mm_and_si128(_mm_srli_epi16(ms, 4), _mm_set1_epi8(0xF));
                st.mins = _mm256_cvtepi8_epi16(mins8);
                // Scales (low nibbles) -> shuffled scale vectors.
                __m128i scales8 = _mm_and_si128(ms, _mm_set1_epi8(0xF));
                __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
                __m128i slo = _mm256_extracti128_si256(scales16, 0);
                __m128i shi = _mm256_extracti128_si256(scales16, 1);
                st.scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st.scales_shuf[1] = _mm256_set_m128i(shi, shi);
                // Unpack the 2-bit planes. Each of the two 32-byte qs quarters
                // contains 4 planes (2 bits per byte): plane p = (byte >> 2p) & 3.
                // The element order produced (quarter 0 shift 0,2,4,6 then
                // quarter 1 shift 0,2,4,6) is byte-identical to prepackQ2_K's
                // expansion, so the scale/min shuffle math stays valid.
                for (int h = 0; h < 2; ++h) {
                    const uint8_t *qsrc = blockData + 16 + h * 32;
                    __m256i b = _mm256_loadu_si256((const __m256i *) qsrc);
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

            // Compute the block contribution for one matrix row block.
            auto blockDot = [&](const QKSetup &st, const __m256i *q8_ymm,
                                const int16_t *bsums, float d) -> __m256 {
                // Min term: -dmin * d * sum(mins * bsums)
                __m256i prod = _mm256_madd_epi16(
                        st.mins, _mm256_loadu_si256((const __m256i *) bsums));
                __m256 minTerm = _mm256_fmadd_ps(
                        _mm256_set1_ps(st.ndmin * d), _mm256_cvtepi32_ps(prod),
                        _mm256_setzero_ps());

                // §3 Optimization: Hoist k_shuffle tables into registers.
                __m256i k_shuf[4] = {
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                };

                __m256 acc = _mm256_setzero_ps();
                // 2 chunks of 128 elements each (256 total)
                for (int chunk = 0; chunk < 2; ++chunk) {
                    __m256i sumi = _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; ++sub) {
                        int idx = chunk * 4 + sub;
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

            // For each block column, load the Q8_K x data once and reuse it
            // across all rows in the tile (and both matrices).
            // §4 Optimization: Prefetch weights one block ahead to hide DRAM latency.
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                // Prefetch next block's gate+up weights ~128 blocks ahead.
                {
                    uint32_t prefetchB = std::min(b + 128, blocksPerRow - 1);
                    const uint8_t *prefetchGate = gateData +
                                                  static_cast<uint64_t>(rowStart) * rowStrideBytes +
                                                  static_cast<uint64_t>(prefetchB) * COMPACT_BLOCK_BYTES;
                    const uint8_t *prefetchUp = upData +
                                                static_cast<uint64_t>(rowStart) * rowStrideBytes +
                                                static_cast<uint64_t>(prefetchB) * COMPACT_BLOCK_BYTES;
                    _mm_prefetch((const char *) prefetchGate, _MM_HINT_T0);
                    _mm_prefetch((const char *) prefetchUp, _MM_HINT_T0);
                }

                const Q8KBlock &q8 = q8All[b];
                const float d = q8.d;
                __m256i q8_ymm[8];
                for (int i = 0; i < 8; ++i) {
                    q8_ymm[i] = _mm256_loadu_si256(
                            (const __m256i *) (q8.qs + i * 32));
                }
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *gateBlock =
                            gateData + static_cast<uint64_t>(rowStart + r) * rowStrideBytes +
                            static_cast<uint64_t>(b) * COMPACT_BLOCK_BYTES;
                    const uint8_t *upBlock =
                            upData + static_cast<uint64_t>(rowStart + r) * rowStrideBytes +
                            static_cast<uint64_t>(b) * COMPACT_BLOCK_BYTES;
                    QKSetup gateSt = makeSetup(gateBlock);
                    QKSetup upSt = makeSetup(upBlock);

                    gateAcc[r] = _mm256_add_ps(gateAcc[r],
                                               blockDot(gateSt, q8_ymm, q8.bsums, d));
                    upAcc[r] = _mm256_add_ps(upAcc[r],
                                             blockDot(upSt, q8_ymm, q8.bsums, d));
                }
            }

            // Store results (horizontal sum each accumulator once).
            for (uint32_t r = 0; r < batchSize; ++r) {
                __m256 g = gateAcc[r];
                __m256 u = upAcc[r];
                __m128 ghi = _mm256_extractf128_ps(g, 1);
                __m128 glo = _mm256_castps256_ps128(g);
                __m128 gs = _mm_hadd_ps(_mm_add_ps(glo, ghi), _mm_add_ps(glo, ghi));
                gs = _mm_hadd_ps(gs, gs);
                __m128 uhi = _mm256_extractf128_ps(u, 1);
                __m128 ulo = _mm256_castps256_ps128(u);
                __m128 us = _mm_hadd_ps(_mm_add_ps(ulo, uhi), _mm_add_ps(ulo, uhi));
                us = _mm_hadd_ps(us, us);
                float gVal = _mm_cvtss_f32(gs);
                float uVal = _mm_cvtss_f32(us);
                if (applySwish) {
                    // Fuse SwiGLU (silu(gate) * up) into the epilogue so the
                    // separate swiGLUSIMD pass over the (rows) gate/up arrays is
                    // removed from the per-token generation hot loop. gateOut
                    // receives the activated output; upOut stays the raw up
                    // projection (the ffnDown matmul below consumes the combined
                    // activation directly).
                    gVal = gVal / (1.0f + std::exp(-gVal)) * uVal;
                }
                gateOut[rowStart + r] = gVal;
                upOut[rowStart + r] = uVal;
            }
        });
    }

    // ---- AVX2 fused Q+K matvec for COMPACT (raw GGUF) Q2_K weights, single token ----
    //
    // Generation kernel. Computes qOut = x * Q^T and kOut = x * K^T in a single
    // pass, where both Q and K are compact Q2_K (84 B/block) with the same
    // column count (so the row stride is identical). The triangle is DRAM-
    // bandwidth-bound; compact Q2_K (84 B/block) cuts the Q/K weight traffic
    // ~3.3x vs the pre-packed layout (276 B/block) that the int8 batch kernels
    // consume. The combined row space (qRows + kRows) is tiled in 8-row batches
    // exactly like the fused gate+up kernel; the Q8_K x-vector is quantized once
    // and reused across all rows of both matrices.
    void matMulVecFusedQKQ2_K_Compact_Q8_AVX2(
            const uint8_t *qData,
            const uint8_t *kData,
            const float *x,
            uint32_t qRows,
            uint32_t kRows,
            uint32_t cols,
            float *qOut,
            float *kOut) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t COMPACT_BLOCK_BYTES = 84;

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

        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStrideBytes = static_cast<uint64_t>(blocksPerRow) * COMPACT_BLOCK_BYTES;

        // Quantize x to Q8_K once (reused across all rows of both matrices).
        static std::vector<Q8KBlock> q8All;
        q8All.resize(blocksPerRow);
        GGMLDequantize::quantizeQ8K(x, cols, q8All.data());

        // Scale shuffle table (identical to the compact fused gate+up kernel).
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

        uint32_t totalRows = qRows + kRows;
        uint32_t numTiles = (totalRows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, totalRows - rowStart);

            static thread_local Vector256 acc;
            acc.assign(batchSize, _mm256_setzero_ps());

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
                __m128i ms = _mm_loadu_si128((const __m128i *) scales);
                __m128i mins8 = _mm_and_si128(_mm_srli_epi16(ms, 4), _mm_set1_epi8(0xF));
                st.mins = _mm256_cvtepi8_epi16(mins8);
                __m128i scales8 = _mm_and_si128(ms, _mm_set1_epi8(0xF));
                __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
                __m128i slo = _mm256_extracti128_si256(scales16, 0);
                __m128i shi = _mm256_extracti128_si256(scales16, 1);
                st.scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st.scales_shuf[1] = _mm256_set_m128i(shi, shi);
                for (int h = 0; h < 2; ++h) {
                    const uint8_t *qsrc = blockData + 16 + h * 32;
                    __m256i b = _mm256_loadu_si256((const __m256i *) qsrc);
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

            auto blockDot = [&](const QKSetup &st, const __m256i *q8_ymm,
                                const int16_t *bsums, float d) -> __m256 {
                // Min term: -dmin * d * sum(mins * bsums). Per-lane vector term:
                // each lane holds its own bsum contribution (NEVER scalar-broadcast
                // offsets — the store-time horizontal sum would count a broadcast
                // 8x, the Q3K maxDiff 10.06 bug).
                __m256i prod = _mm256_madd_epi16(
                        st.mins, _mm256_loadu_si256((const __m256i *) bsums));
                __m256 minTerm = _mm256_fmadd_ps(
                        _mm256_set1_ps(st.ndmin * d), _mm256_cvtepi32_ps(prod),
                        _mm256_setzero_ps());

                // §3 Optimization: Hoist k_shuffle tables into registers.
                __m256i k_shuf[4] = {
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                };

                __m256 accB = _mm256_setzero_ps();
                for (int chunk = 0; chunk < 2; ++chunk) {
                    __m256i sumi = _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; ++sub) {
                        int idx = chunk * 4 + sub;
                        __m256i p = _mm256_maddubs_epi16(st.q2[idx], q8_ymm[idx]);
                        __m256i shuf = k_shuf[sub];
                        p = _mm256_madd_epi16(
                                _mm256_shuffle_epi8(st.scales_shuf[chunk], shuf), p);
                        sumi = _mm256_add_epi32(sumi, p);
                    }
                    accB = _mm256_fmadd_ps(_mm256_set1_ps(st.dq * d),
                                           _mm256_cvtepi32_ps(sumi), accB);
                }
                return _mm256_add_ps(accB, minTerm);
            };

            // Decode each combined-row-space index: [0, qRows) -> Q matrix,
            // [qRows, totalRows) -> K matrix. Both share the identical compact
            // row stride, so the block pointers are computed uniformly.
            auto rowBase = [&](uint32_t globalRow) -> const uint8_t * {
                if (globalRow < qRows) {
                    return qData + static_cast<uint64_t>(globalRow) * rowStrideBytes;
                }
                return kData + static_cast<uint64_t>(globalRow - qRows) * rowStrideBytes;
            };

            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                const Q8KBlock &q8 = q8All[b];
                const float d = q8.d;
                __m256i q8_ymm[8];
                for (int i = 0; i < 8; ++i) {
                    q8_ymm[i] = _mm256_loadu_si256(
                            (const __m256i *) (q8.qs + i * 32));
                }
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *blockData = rowBase(rowStart + r) +
                                               static_cast<uint64_t>(b) * COMPACT_BLOCK_BYTES;
                    QKSetup st = makeSetup(blockData);
                    acc[r] = _mm256_add_ps(acc[r], blockDot(st, q8_ymm, q8.bsums, d));
                }
            }

            for (uint32_t r = 0; r < batchSize; ++r) {
                uint32_t globalRow = rowStart + r;
                __m256 g = acc[r];
                __m128 ghi = _mm256_extractf128_ps(g, 1);
                __m128 glo = _mm256_castps256_ps128(g);
                __m128 gs = _mm_hadd_ps(_mm_add_ps(glo, ghi), _mm_add_ps(glo, ghi));
                gs = _mm_hadd_ps(gs, gs);
                float val = _mm_cvtss_f32(gs);
                if (globalRow < qRows) {
                    qOut[globalRow] = val;
                } else {
                    kOut[globalRow - qRows] = val;
                }
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for a single Q2_K matrix over a batch ----
    //
    // Prefill kernel. Computes out[s*rows + j] for all tokens s and output rows j.
    // The dominant prefill cost is re-reading the weight matrix once per token.
    // This kernel fixes that: for each tile of 8 rows, the weight blocks are
    // loaded once and reused across all seqLen tokens, cutting weight-matrix
    // memory traffic by ~seqLen. Q8_K x-vector data is loaded once per
    // (token, block) and reused across the 8 rows in the tile. This is the
    // single-matrix analogue of matMulVecBatchGateUpQ2_K_PrePacked_Q8_Batch_AVX2,
    // used for the ffnDown projection.
    void matMulVecBatchQ2_K_PrePacked_Q8_Batch_AVX2(
            const uint8_t *prepackedData,
            const float *X,
            uint32_t seqLen,
            uint32_t rows,
            uint32_t cols,
            float *out) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t PREPACKED_BLOCK_BYTES = 276;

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

        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStrideBytes = static_cast<uint64_t>(blocksPerRow) * PREPACKED_BLOCK_BYTES;

        // Quantize each token's x to Q8_K once (reused across all rows).
        // P7: reusable grow-only scratch instead of a fresh heap allocation on
        // every prefill call. SHARED buffer — written by the calling thread
        // before the parallelFor, read by workers (see the gate/up kernel note).
        static std::vector<Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        for (uint32_t s = 0; s < seqLen; ++s) {
            GGMLDequantize::quantizeQ8K(X + static_cast<size_t>(s) * cols, cols,
                                        q8All.data() + static_cast<size_t>(s) * blocksPerRow);
        }

        // Scale shuffle table (q3k pattern): for each 16-element group, duplicate
        // its 16-bit scale across 8 int16 lanes.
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

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Accumulators kept as __m256 in memory: [batchSize][seqLen].
            // P7: thread-local reusable accumulator (grows on demand, zeroed per
            // tile) — no per-tile heap allocation.
            static thread_local Vector256 acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen,
                       _mm256_setzero_ps());

            // Per-block weight setup (fp16 d/dmin, int16 mins, shuffled scale
            // vectors, and the 256 expanded q2 values), computed once per
            // (block column, row) and reused across all tokens by running the
            // token loop inside the row loop (weight-stationary registers).
            struct QKSetup {
                float dq;
                float ndmin;
                __m256i mins;
                __m256i scales_shuf[2];
                const uint8_t *qs;
            };
            auto makeSetup = [&](const uint8_t *blockData) -> QKSetup {
                QKSetup st;
                st.dq = halfToFloat(*(const uint16_t *) (blockData + 16));
                st.ndmin = -halfToFloat(*(const uint16_t *) (blockData + 18));
                const uint8_t *scales = blockData;
                __m128i ms = _mm_loadu_si128((const __m128i *) scales);
                __m128i mins8 = _mm_and_si128(_mm_srli_epi16(ms, 4), _mm_set1_epi8(0xF));
                st.mins = _mm256_cvtepi8_epi16(mins8);
                __m128i scales8 = _mm_and_si128(ms, _mm_set1_epi8(0xF));
                __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
                __m128i slo = _mm256_extracti128_si256(scales16, 0);
                __m128i shi = _mm256_extracti128_si256(scales16, 1);
                st.scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st.scales_shuf[1] = _mm256_set_m128i(shi, shi);
                st.qs = blockData + 20;
                return st;
            };

            // Compute the block contribution for one matrix row block.
            auto blockDot = [&](const QKSetup &st, const __m256i *q8_ymm,
                                const int16_t *bsums, float d) -> __m256 {
                // Min term: -dmin * d * sum(mins * bsums)
                __m256i prod = _mm256_madd_epi16(st.mins, _mm256_loadu_si256((const __m256i *) bsums));
                __m256 minTerm = _mm256_fmadd_ps(_mm256_set1_ps(st.ndmin * d), _mm256_cvtepi32_ps(prod), _mm256_setzero_ps());

                // §3 Optimization: Hoist k_shuffle tables into registers before inner loop
                __m256i k_shuf[4] = {
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                };

                __m256 accv = _mm256_setzero_ps();
                // 2 chunks of 128 elements each (256 total)
                for (int chunk = 0; chunk < 2; ++chunk) {
                    __m256i sumi = _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; ++sub) {
                        int idx = chunk * 4 + sub;
                        __m256i q2 = _mm256_loadu_si256((const __m256i *) (st.qs + idx * 32));
                        __m256i q8v = q8_ymm[idx];
                        __m256i p = _mm256_maddubs_epi16(q2, q8v);
                        __m256i shuf = k_shuf[sub];
                        p = _mm256_madd_epi16(_mm256_shuffle_epi8(st.scales_shuf[chunk], shuf), p);
                        sumi = _mm256_add_epi32(sumi, p);
                    }
                    accv = _mm256_fmadd_ps(_mm256_set1_ps(st.dq * d), _mm256_cvtepi32_ps(sumi), accv);
                }
                return _mm256_add_ps(accv, minTerm);
            };

            // For each block column, process each row with the weight data held in
            // registers across the whole token batch (weight-stationary).
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *block = prepackedData +
                                           static_cast<uint64_t>(rowStart + r) * rowStrideBytes +
                                           static_cast<uint64_t>(b) * PREPACKED_BLOCK_BYTES;
                    QKSetup st = makeSetup(block);

                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const Q8KBlock &q8 = q8All[static_cast<size_t>(s) * blocksPerRow + b];
                        const float d = q8.d;
                        __m256i q8_ymm[8];
                        for (int i = 0; i < 8; ++i) {
                            q8_ymm[i] = _mm256_loadu_si256((const __m256i *) (q8.qs + i * 32));
                        }
                        size_t accIdx = static_cast<size_t>(r) * seqLen + s;
                        acc[accIdx] = _mm256_add_ps(acc[accIdx],
                                                    blockDot(st, q8_ymm, q8.bsums, d));
                    }
                }
            }

            // Store results (horizontal sum each accumulator once).
            for (uint32_t r = 0; r < batchSize; ++r) {
                for (uint32_t s = 0; s < seqLen; ++s) {
                    __m256 v = acc[static_cast<size_t>(r) * seqLen + s];
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 sum128 = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
                    sum128 = _mm_hadd_ps(sum128, sum128);
                    out[static_cast<size_t>(s) * rows + rowStart + r] = _mm_cvtss_f32(sum128);
                }
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for a single F32 matrix over a batch ----
    //
    // Router kernel. Computes out[s*rows + j] = sum_i X[s*cols + i] * W[j*cols + i]
    // for all tokens s and output rows j, where W is a ROW-MAJOR fp32 matrix
    // (the qwen35moe ffnGateInpMoe router is F32 [expertCount x hiddenSize]).
    // Replaces the per-token scalar fp64-accumulation loop in
    // QuantizedMatrix::matMulVec, which was the dominant CPU cost of the hybrid
    // GPU callback (~16.6 ms/token decode, ~17.4 ms/token prefill on a 256x2048
    // router x 40 layers).
    //
    // Design (mirrors the Q8_K/Q4_K batch kernels):
    //   - Rows are processed in tiles of 8 (parallelForSlab over tiles), so the
    //     x-vector is loaded once per (token, 8-lane group) and reused across
    //     the 8 tile rows.
    //   - Each (row, token) output accumulates into four __m256 FMA chains
    //     (32 independent FMA lanes per chain step, classic latency-hiding),
    //     horizontal-summed exactly once at the end.
    //   - For prefill (seqLen > 1) the weight rows are streamed once and reused
    //     across all seqLen tokens (weight-stationary, the prefill GEMM
    //     optimization).
    //
    // Numerical stance: float FMA accumulation (vs the scalar fp64 loop). The
    // router's output feeds only the top-k EXPERT SELECTION (probs = softmax,
    // partial_sort) — tiny logit deltas from fp32-vs-fp64 rounding cannot flip a
    // well-separated top-8, and the GPU-vs-CPU parity tests use top-10
    // membership, not bit-equality. All router computations (pure-CPU path,
    // hybrid CPU callback, decode and prefill) funnel through
    // QuantizedMatrix::matMulVec, so batch-vs-sequential and CPU-vs-hybrid
    // parity are preserved BY CONSTRUCTION (every path uses this same kernel).
    void matMulVecBatchF32_AVX2(const float *W_f32, const float *X,
                                uint32_t seqLen, uint32_t rows, uint32_t cols,
                                float *out) {
        static constexpr uint32_t BATCH_SIZE = 8;
        if (seqLen == 0 || rows == 0 || cols == 0) {
            return;
        }
        // ---- seqLen == 1: parallelize over ROWS (2026-11-04) --------------
        // The tile path below uses 8 rows/tile, so a 256-row router produces
        // 32 tiles and ThreadPool::parallelForSlab serializes any range
        // <= numThreads (32 <= 36) -- the qwen35moe router (256x2048 fp32 per
        // layer) then ran on ONE core and cost ~10 ms/token in the hybrid
        // decode.  Rows are independent and the per-row dot is the identical
        // code, so this is bit-identical to the tile path at seqLen==1.
        if (seqLen == 1) {
            const uint32_t vecGroups = cols >> 3;
            const uint32_t tail = cols & 7u;
            const float *xrow = X;
            ThreadPool::current().parallelForSlab(0, rows, [&](uint32_t row) {
                const float *wrow = W_f32 + static_cast<size_t>(row) * cols;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                uint32_t i = 0;
                for (; i + 31 < vecGroups * 8; i += 32) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i),
                                           _mm256_loadu_ps(wrow + i), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i + 8),
                                           _mm256_loadu_ps(wrow + i + 8), acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i + 16),
                                           _mm256_loadu_ps(wrow + i + 16), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i + 24),
                                           _mm256_loadu_ps(wrow + i + 24), acc3);
                }
                for (; i + 7 < vecGroups * 8; i += 8) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i),
                                           _mm256_loadu_ps(wrow + i), acc0);
                }
                __m256 sv01 = _mm256_add_ps(acc0, acc1);
                __m256 sv23 = _mm256_add_ps(acc2, acc3);
                __m256 sv = _mm256_add_ps(sv01, sv23);
                __m128 hi = _mm256_extractf128_ps(sv, 1);
                __m128 lo = _mm256_castps256_ps128(sv);
                __m128 sum128 = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                            _mm_add_ps(lo, hi));
                sum128 = _mm_hadd_ps(sum128, sum128);
                float v = _mm_cvtss_f32(sum128);
                for (uint32_t k = 0; k < tail; ++k) {
                    v += xrow[vecGroups * 8 + k] * wrow[vecGroups * 8 + k];
                }
                out[row] = v;
            });
            return;
        }

        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Vector lanes: cols / 8 full __m256 groups; tail handled by the
            // scalar epilogue.
            const uint32_t vecGroups = cols >> 3;
            const uint32_t tail = cols & 7u;

            for (uint32_t r = 0; r < batchSize; ++r) {
                const float *wrow = W_f32 +
                                    static_cast<size_t>(rowStart + r) * cols;
                for (uint32_t s = 0; s < seqLen; ++s) {
                    const float *xrow = X + static_cast<size_t>(s) * cols;
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    __m256 acc2 = _mm256_setzero_ps();
                    __m256 acc3 = _mm256_setzero_ps();
                    uint32_t i = 0;
                    for (; i + 31 < vecGroups * 8; i += 32) {
                        // 4 independent FMAs per step = 32 multiply-accumulates
                        // in flight per accumulator chain pair.
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i),
                                               _mm256_loadu_ps(wrow + i),
                                               acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i + 8),
                                               _mm256_loadu_ps(wrow + i + 8),
                                               acc1);
                        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i + 16),
                                               _mm256_loadu_ps(wrow + i + 16),
                                               acc2);
                        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i + 24),
                                               _mm256_loadu_ps(wrow + i + 24),
                                               acc3);
                    }
                    for (; i + 7 < vecGroups * 8; i += 8) {
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i),
                                               _mm256_loadu_ps(wrow + i),
                                               acc0);
                    }
                    // Horizontal sum of the 4 chains.
                    __m256 sv01 = _mm256_add_ps(acc0, acc1);
                    __m256 sv23 = _mm256_add_ps(acc2, acc3);
                    __m256 sv = _mm256_add_ps(sv01, sv23);
                    __m128 hi = _mm256_extractf128_ps(sv, 1);
                    __m128 lo = _mm256_castps256_ps128(sv);
                    __m128 sum128 = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                                _mm_add_ps(lo, hi));
                    sum128 = _mm_hadd_ps(sum128, sum128);
                    float v = _mm_cvtss_f32(sum128);
                    // Scalar tail (cols % 8): accumulated separately so the
                    // vector part is never polluted by a partial-lane group.
                    for (uint32_t k = 0; k < tail; ++k) {
                        v += xrow[vecGroups * 8 + k] *
                             wrow[vecGroups * 8 + k];
                    }
                    out[static_cast<size_t>(s) * rows + rowStart + r] = v;
                }
            }
        });
    }

    // ---- AVX2 register-tiled batch GEMM for a single Q8_K matrix over a batch ----
    //
    // Prefill kernel. Computes out[s*rows + j] = sum_i X[s*cols + i] * W[j*cols + i]
    // for all tokens s and output rows j, using Q8_K weights (attnO, ffnDown).
    // For each tile of 8 rows the weight blocks are loaded once and reused across
    // all seqLen tokens. The Q8_K x-vector is loaded and sign-processed once per
    // (token, block) and reused across the 8 rows in the tile, and the 8 partial
    // sums are accumulated in __m256 registers and horizontal-summed once per
    // output. This replaces the previous per-(row, token, block) scalar
    // function-pointer dispatch (dotProductQ8K_Q8K_SIMD) plus scalar
    // accumulator round-trips that dominated the Q8_K prefill GEMMs.
    void matMulVecBatchQ8K_Q8K_AVX2(const tinycoder::Q8KBlock *W_q8k,
                                    const float *X, uint32_t seqLen,
                                    uint32_t rows, uint32_t cols,
                                    float *out) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;

        // Quantize each token's x to Q8_K once (reused across all rows). SHARED
        // buffer — written by the calling thread before parallelFor, read by
        // workers (same grow-only-reusable scheme as the Q2_K batch kernels).
        static std::vector<tinycoder::Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        for (uint32_t s = 0; s < seqLen; ++s) {
            GGMLDequantize::quantizeQ8K(X + static_cast<size_t>(s) * cols, cols,
                                        q8All.data() + static_cast<size_t>(s) * blocksPerRow);
        }

        const __m256i one16 = _mm256_set1_epi16(1);

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Accumulators kept as __m256 in memory: [batchSize][seqLen].
            // P7: thread-local reusable accumulator (grows on demand, zeroed per
            // tile) — no per-tile heap allocation.
            static thread_local Vector256 acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen,
                       _mm256_setzero_ps());

            // For each block column, load the batchSize rows' weight blocks once
            // and reuse them across all seqLen tokens.
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                const tinycoder::Q8KBlock *wblocks[BATCH_SIZE];
                for (uint32_t r = 0; r < batchSize; ++r) {
                    wblocks[r] = W_q8k +
                                 static_cast<size_t>(rowStart + r) * blocksPerRow + b;
                }

                for (uint32_t s = 0; s < seqLen; ++s) {
                    const tinycoder::Q8KBlock &q8 =
                            q8All[static_cast<size_t>(s) * blocksPerRow + b];
                    // Load + sign-process the x block once, reuse across all rows.
                    __m256i xv[BATCH_SIZE];
                    __m256i xabs[BATCH_SIZE];
                    for (int i = 0; i < 8; ++i) {
                        xv[i] = _mm256_loadu_si256(
                                (const __m256i *) (q8.qs + i * 32));
                        // |x| depends only on the token block, NOT on the weight
                        // row — hoist it out of the row loop (was recomputed for
                        // every one of the 8 tile rows below).
                        xabs[i] = _mm256_sign_epi8(xv[i], xv[i]);
                    }
                    const float xd = q8.d;

                    for (uint32_t r = 0; r < batchSize; ++r) {
                        const tinycoder::Q8KBlock &w = *wblocks[r];
                        __m256i sumi = _mm256_setzero_si256();
                        for (int i = 0; i < 8; ++i) {
                            __m256i wv = _mm256_loadu_si256(
                                    (const __m256i *) (w.qs + i * 32));
                            __m256i wsig = _mm256_sign_epi8(wv, xv[i]);
                            __m256i p = _mm256_maddubs_epi16(xabs[i], wsig);
                            sumi = _mm256_add_epi32(
                                    sumi, _mm256_madd_epi16(p, one16));
                        }
                        // acc += x.d * w.d * sum(int dot)  (float accumulate)
                        __m256 scale = _mm256_set1_ps(xd * w.d);
                        size_t accIdx = static_cast<size_t>(r) * seqLen + s;
                        acc[accIdx] = _mm256_fmadd_ps(
                                scale, _mm256_cvtepi32_ps(sumi), acc[accIdx]);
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

    // ---- AVX2 register-tiled batch GEMM for a single COMPACT Q3_K matrix over a batch ----
    //
    // attnO and ffnDown are stored as Q3_K in the GGUF (110 bytes per
    // 256-element block = 0.43 B/elem).
    //
    // Q3_K block layout (dequantizeQ3_KBlock):
    //   hm[32]    @0     sign mask (bit s selects sub-block s, never advanced)
    //   q[64]     @32    2-bit planes, two 32-byte halves (one per 128-chunk)
    //   scales[12] @96   16 packed 6-bit scales (see aux transform below)
    //   d_all     @108   fp16 super-block scale
    // A sub-block s (0..7) covers elements [32s, 32s+32): q2 = (q[32*(s>>2)+l] >> 2*(s&3)) & 3,
    // hm bit s folded as w_eff = q2 - 4*hm_bit, scale = d_all*(sc[g]-32) per 16-group g=2s,2s+1.
    // The kernel rewrites w_eff as w' = w_eff + 4 (0..7, safe in maddubs' unsigned slot A)
    // and compensates with a per-block offset: dot -= 4*sum_g (sc[g]-32)*bsum[g].
    void matMulVecBatchQ3K_Q8K_AVX2(const uint8_t *W_q3k, const float *X,
                                    uint32_t seqLen, uint32_t rows,
                                    uint32_t cols, float *out,
                                    const float *residual) {
        static constexpr uint32_t BATCH_SIZE = 8;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t Q3K_BLOCK_BYTES = 110;
        uint32_t blocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t rowStride = static_cast<uint64_t>(blocksPerRow) * Q3K_BLOCK_BYTES;

        // Branch-free fp16->fp32 via the shared LUT (this Q3_K batch kernel
        // calls it once per (row, block) to unpack BOTH the d_all fp16 and
        // the 8 sub-block d/sc scales — the LUT removes the per-call branches).
        auto halfToFloat = [](uint16_t h) -> float {
            return tinycoder::GGMLDequantize::halfToFloatBranchFree(h);
        };

        // Quantize each token's x to Q8_K once (reused across all rows). SHARED
        // buffer — written by the calling thread before parallelFor, read by workers.
        static std::vector<tinycoder::Q8KBlock> q8All;
        q8All.resize(static_cast<size_t>(seqLen) * blocksPerRow);
        for (uint32_t s = 0; s < seqLen; ++s) {
            GGMLDequantize::quantizeQ8K(X + static_cast<size_t>(s) * cols, cols,
                                        q8All.data() + static_cast<size_t>(s) * blocksPerRow);
        }

        // Scale shuffle table (q3k pattern): DIFFERENT from the Q2_K compact
        // kernel. Q3_K has 16 scales (one per 16-element half), so each 32-element
        // sub-block uses TWO scales: sc[2s] for its first 16 lanes (elements 0-15)
        // and sc[2s+1] for its last 16 lanes (elements 16-31) — matching the
        // scalar's sc[is++] per 16-element half. The 4 rows below operate on the
        // 32-byte scale vector {sc[0..7], sc[0..7]} (chunk 0) or {sc[8..15],
        // sc[8..15]} (chunk 1); each row broadcasts bytes (4s, 4s+1) = sc[2s] to
        // lanes 0-7 and bytes (4s+2, 4s+3) = sc[2s+1] to lanes 8-15.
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
        static const uint32_t kmask1 = 0x03030303;
        static const uint32_t kmask2 = 0x0f0f0f0f;
        const __m256i mask3 = _mm256_set1_epi8(0x03);
        const __m256i mask1 = _mm256_set1_epi8(0x01);
        const __m256i thirtytwo = _mm256_set1_epi16(32);

        // Process rows in tiles of BATCH_SIZE, parallelized over tiles.
        uint32_t numTiles = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        ThreadPool::current().parallelForSlab(0, numTiles, [&](uint32_t tile) {
            uint32_t rowStart = tile * BATCH_SIZE;
            uint32_t batchSize = std::min(BATCH_SIZE, rows - rowStart);

            // Accumulators kept as __m256 in memory: [batchSize][seqLen].
            static thread_local Vector256 acc;
            acc.assign(static_cast<size_t>(batchSize) * seqLen,
                       _mm256_setzero_ps());

            // Per-block weight setup for a COMPACT Q3_K block: the fp16 super
            // scale, the 16 signed int16 scales (sc-32), the two shuffled scale
            // vectors, and the 8 w' byte planes (q2 - 4*hm + 4). Computed ONCE
            // per (block, row), then reused across all seqLen tokens.
            struct Q3KSetup {
                float dq;
                __m256i s16;// 16 signed int16 (sc[g]-32)
                __m256i scales_shuf[2];
                __m256i w[8];// 8 sub-blocks of 32 w' bytes (0..7)
            };
            auto makeSetup = [&](const uint8_t *blockData) -> Q3KSetup {
                Q3KSetup st;
                st.dq = halfToFloat(*(const uint16_t *) (blockData + 108));
                const uint8_t *hm = blockData;
                const uint8_t *q = blockData + 32;
                const uint8_t *scales = blockData + 96;

                // Unpack the 16 6-bit scales into 16 signed int8 (0..63), then
                // subtract 32 to match dl = d_all * (sc[is] - 32).
                uint32_t aux[4];
                std::memcpy(aux, scales, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const int8_t *sc = (const int8_t *) aux;

                __m256i s16 = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128((const __m128i *) sc));
                st.s16 = _mm256_sub_epi16(s16, thirtytwo);
                __m128i slo = _mm256_extracti128_si256(st.s16, 0);
                __m128i shi = _mm256_extracti128_si256(st.s16, 1);
                st.scales_shuf[0] = _mm256_set_m128i(slo, slo);
                st.scales_shuf[1] = _mm256_set_m128i(shi, shi);

                // Load each unique source ONCE (3 vector loads) and derive all
                // eight w' planes in registers. Sub-blocks 0-3 come from
                // q[0..31] (bits [2*(s&3), 2*(s&3)+1]), sub-blocks 4-7 from
                // q[32..63]. hm is never advanced per chunk: bit s of each of the
                // 32 hm bytes selects this sub-block's sign, so the single hb
                // load is reused for all 8 planes with different shift amounts.
                // This removes 13 redundant L1 loads per (block, row) setup — the
                // Q3_K kernel recomputes the setup for every token on every block
                // (~1.5M setups/token), so load-port pressure is first-order.
                //
                // The scalar reference is quant = q2 - (hm_bit ? 0 : 4) =
                // q2 - 4 + 4*hm_bit, so w' = quant + 4 = q2 + 4*hm_bit (bytes
                // 0..7, unsigned-slot safe for _mm256_maddubs_epi16); the -4
                // folds through the bsum compensation in blockDot
                // (-4*Σ(sc-32)*bsum).
                __m256i qb0 = _mm256_loadu_si256((const __m256i *) q);
                __m256i qb1 = _mm256_loadu_si256((const __m256i *) (q + 32));
                __m256i hb = _mm256_loadu_si256((const __m256i *) hm);
                // Split into two fixed-source loops so the compiler never needs a
                // register-select (vblendvb) for qb0/qb1 and every vpsrlw uses an
                // immediate shift count.
                for (int s = 0; s < 4; ++s) {
                    __m256i q2 = _mm256_and_si256(
                            _mm256_srli_epi16(qb0, 2 * s), mask3);
                    __m256i hbit = _mm256_and_si256(
                            _mm256_srli_epi16(hb, s), mask1);
                    st.w[s] = _mm256_add_epi8(q2, _mm256_slli_epi16(hbit, 2));
                }
                for (int s = 4; s < 8; ++s) {
                    __m256i q2 = _mm256_and_si256(
                            _mm256_srli_epi16(qb1, 2 * (s - 4)), mask3);
                    __m256i hbit = _mm256_and_si256(
                            _mm256_srli_epi16(hb, s), mask1);
                    st.w[s] = _mm256_add_epi8(q2, _mm256_slli_epi16(hbit, 2));
                }
                return st;
            };

            // Compute the block contribution for one matrix row block:
            //   d_all * d * sum_s sub-block( (sc-32) * w' * qs_x ) - 4 * d_all * d * sum_g (sc[g]-32)*bsum[g]
            auto blockDot = [&](const Q3KSetup &st, const __m256i *xv,
                                const int16_t *bsums, float d) -> __m256 {
                // Offset term (folds the -4 of w_eff = w' - 4 through the bsums):
                //   -4 * d_all * d * sum_g (sc[g]-32)*bsum[g]
                //
                // IMPORTANT: keep this as a VECTOR of per-lane products. The
                // store code horizontally sums the 8 accumulator lanes, so a
                // scalar broadcast (_mm256_set1_ps) of the TOTAL would count it
                // 8x. Scaling each lane of bprod and summing at store counts it
                // exactly once (same trick as the Q2_K compact kernel's minTerm).
                __m256i bprod = _mm256_madd_epi16(
                        st.s16, _mm256_loadu_si256((const __m256i *) bsums));
                __m256 acc = _mm256_mul_ps(
                        _mm256_set1_ps(-4.0f * st.dq * d),
                        _mm256_cvtepi32_ps(bprod));
                // §3 Optimization: Hoist k_shuffle tables into registers.
                __m256i k_shuf[4] = {
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                        _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                };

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
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(st.dq * d),
                                          _mm256_cvtepi32_ps(sumi), acc);
                }
                return acc;
            };

            // §4 Optimization: Prefetch weights one block ahead to hide DRAM latency.
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                // Prefetch next block's Q3_K weights ~128 blocks ahead.
                {
                    uint32_t prefetchB = std::min(b + 128, blocksPerRow - 1);
                    const uint8_t *prefetchBlock = W_q3k +
                                                   static_cast<uint64_t>(rowStart) * rowStride +
                                                   static_cast<uint64_t>(prefetchB) * Q3K_BLOCK_BYTES;
                    _mm_prefetch((const char *) prefetchBlock, _MM_HINT_T0);
                }

                for (uint32_t r = 0; r < batchSize; ++r) {
                    const uint8_t *block =
                            W_q3k + static_cast<uint64_t>(rowStart + r) * rowStride +
                            static_cast<uint64_t>(b) * Q3K_BLOCK_BYTES;
                    Q3KSetup st = makeSetup(block);

                    for (uint32_t s = 0; s < seqLen; ++s) {
                        const tinycoder::Q8KBlock &q8 =
                                q8All[static_cast<size_t>(s) * blocksPerRow + b];
                        __m256i xv[8];
                        for (int i = 0; i < 8; ++i) {
                            xv[i] = _mm256_loadu_si256(
                                    (const __m256i *) (q8.qs + i * 32));
                        }
                        size_t accIdx = static_cast<size_t>(r) * seqLen + s;
                        acc[accIdx] = _mm256_add_ps(
                                acc[accIdx],
                                blockDot(st, xv, q8.bsums, q8.d));
                    }
                }
            }

            // Store results (horizontal sum each accumulator once).
            // Residual-fused store: when `residual` is non-null, fold it into
            // the epilogue (out[i] = dot + residual[i]). The attnO single-token
            // path passes hidden as BOTH out and residual, so this performs the
            // attention residual add in-place inside the kernel — eliminating
            // the attnProj buffer round-trip and the separate addSIMD pass over
            // the hidden vector (stage fusion: attnO + residual chain). The
            // branch is hoisted OUT of the store loop (residual is loop-
            // invariant) so the fused path has no per-iteration branch.
            if (residual != nullptr) {
                for (uint32_t r = 0; r < batchSize; ++r) {
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        __m256 v = acc[static_cast<size_t>(r) * seqLen + s];
                        __m128 hi = _mm256_extractf128_ps(v, 1);
                        __m128 lo = _mm256_castps256_ps128(v);
                        __m128 sum128 = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                                    _mm_add_ps(lo, hi));
                        sum128 = _mm_hadd_ps(sum128, sum128);
                        size_t outIdx =
                                static_cast<size_t>(s) * rows + rowStart + r;
                        out[outIdx] = _mm_cvtss_f32(sum128) + residual[outIdx];
                    }
                }
            } else {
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
            }
        });
    }

}// namespace tinycoder::simd
#endif// __AVX2__ && __FMA__
