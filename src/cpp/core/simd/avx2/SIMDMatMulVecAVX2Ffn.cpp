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

// AVX2 fused gate+up+down FFN kernel, the Q8_K x Q8_K dot, and the
// remaining 256-weight i-quant batch kernels.

#include "SIMDMatMulVecAVX2Common.hpp"

#if defined(__AVX2__) && defined(__FMA__)
namespace tinycoder::simd {

    // ---- AVX2 Q8_K × Q8_K dot product ----
    // Computes dot(x, w) where both x and w are Q8_K blocks (256 int8 values +
    // a block scale). Uses _mm256_maddubs_epi16 (32 int8×int8->int16
    // multiply-adds per instruction) instead of float FMAs (8 per instruction).
    // Result = x.d * w.d * sum(x.qs[i] * w.qs[i]).
    float dotProductQ8K_Q8K_AVX2(const tinycoder::Q8KBlock *x,
                                 const tinycoder::Q8KBlock *w) {
        __m256i sumi = _mm256_setzero_si256();
        for (int i = 0; i < 256; i += 32) {
            // _mm256_maddubs_epi16 treats its FIRST operand as unsigned bytes
            // and the second as signed bytes. Both qs arrays are signed int8,
            // so the raw values cannot be fed into the unsigned slot: a negative
            // byte there would be reinterpreted as value+256, corrupting the
            // product (e.g. x=-5, w=3 would compute 251*3 instead of -15).
            //
            // |x| is non-negative so it is safe in the unsigned slot, and |x| *
            // (w*sign(x)) == x*w exactly. Per-byte products are bounded by
            // 127*127, so the int16 intermediate in maddubs cannot saturate.
            __m256i xv = _mm256_loadu_si256((const __m256i *) &x->qs[i]);
            __m256i wv = _mm256_loadu_si256((const __m256i *) &w->qs[i]);
            __m256i xabs = _mm256_sign_epi8(xv, xv);
            __m256i wsig = _mm256_sign_epi8(wv, xv);
            __m256i p = _mm256_maddubs_epi16(xabs, wsig);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
        }
        __m128i lo = _mm256_castsi256_si128(sumi);
        __m128i hi = _mm256_extracti128_si256(sumi, 1);
        __m128i sum128 = _mm_add_epi32(lo, hi);
        sum128 = _mm_hadd_epi32(sum128, sum128);
        sum128 = _mm_hadd_epi32(sum128, sum128);
        int sum = _mm_cvtsi128_si32(sum128);
        return x->d * w->d * static_cast<float>(sum);
    }

    // ---- AVX2 fused gate+up+down FFN kernel for single-token generation ----
    //
    // Combines gate=Q2_K, up=Q2_K, down=Q3_K into a single kernel that
    // computes: out = residual + down @ (silu(gate)*up)
    // where gate = x * W_gate^T, up = x * W_up^T (both Q2_K),
    // and down = act * W_down^T (act=silu(gate)*up, W_down is Q3_K).
    //
    // Algorithm (two phases; phase 1 and phase 2 are separated by the pool
    // barrier so each is a single parallelForSlab with thread-local state):
    //   Phase 1: For each row j [0, gRows), compute gate_j and up_j using the
    //            Q2_K compact decomposition (Q8_K-quantize x once for all
    //            blocksPerRow, tile over 8 rows, dot via _mm256_maddubs_epi16),
    //            then apply silu(gate_j) * up_j = act_j.
    //   Phase 2: Run Q3_K ffnDown on 'act' (Q8_K-quantize the act vector once
    //            per block, shared across all hRows), folding 'residual' into
    //            the store epilogue.
    //
    // NOTE: the phase-1 inner loop must NOT read x directly. The call site
    // enables this kernel only when cols % 256 == 0 (a multiple of the Q2_K
    // block size); when that holds, phase 1 reproduces the verified compact
    // gate+up kernel (matMulVecFusedGateUpQ2_K_Compact_Q8_AVX2) exactly.
    template<bool DownIsQ2K>
    void matMulVecFusedGateUpDownQ2K_Compact_AVX2_impl(
            const uint8_t *gateData,
            const uint8_t *upData,
            const uint8_t *downData,
            const float *x,
            uint32_t gRows,
            uint32_t hRows,
            uint32_t cols,
            float *out,
            float *residual) {
        static constexpr uint32_t BATCH_SIZE = 16;
        static constexpr uint32_t BLOCK_SIZE = 256;
        static constexpr uint32_t Q2K_COMPACT_BLOCK_BYTES = 84;
        static constexpr uint32_t Q3K_BLOCK_BYTES = 110;
        // ffnDown row stride (bytes): Q3_K source 110 B/block vs load-time
        // Q2_K re-quant 84 B/block (Lever C).
        static constexpr uint32_t DOWN_BLOCK_BYTES =
                DownIsQ2K ? Q2K_COMPACT_BLOCK_BYTES : Q3K_BLOCK_BYTES;

        // Fixed-point table for branch-free fp16->fp32 (the fused kernel calls
        // this per (row, block) for gate+up+down — the table is branch-free and
        // L1-resident, removing the unpredictable branches + shifts from the
        // hot loop). One 64 KiB table covers all 65536 fp16 bit patterns; the
        // output is bit-exact vs the scalar halfToFloat above.
        //
        // NOTE (measurement): this is an experiment to establish whether the
        // dominant fused FFN stage is ALU-bound (per-block makeSetup) or
        // DRAM-bound. If gen time drops, per-block setup is the wall and we
        // should pursue the deeper pre-flight re-layout (prepacked 8-row tiles).
        // If it stays flat, we are DRAM-bound and the table only adds footprint.
        static const float *s_h2fTable = []() -> const float * {
            static std::vector<float> table(65536);
            for (uint32_t i = 0; i < 65536; ++i) {
                // Replicate the scalar conversion exactly.
                uint16_t h = static_cast<uint16_t>(i);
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
                std::memcpy(&table[i], &f32, sizeof(float));
            }
            return table.data();
        }();
        auto halfToFloat = [](uint16_t h) -> float {
            return s_h2fTable[h];
        };

        // Dimension mapping:
        //   gRows = intermediateSize (gate/up output dimension)
        //   hRows = hiddenSize (down output dimension)
        //   cols = hiddenSize (input dimension to gate+up)
        //   down has shape [hRows x gRows] (rows x cols_in_down)
        uint32_t gBlocksPerRow = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint32_t dBlocksPerRow = (gRows + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint64_t gRowStride = static_cast<uint64_t>(gBlocksPerRow) * Q2K_COMPACT_BLOCK_BYTES;
        uint64_t hRowStride = static_cast<uint64_t>(dBlocksPerRow) * DOWN_BLOCK_BYTES;

        // Q8_K-quantized form of the shared act vector (phase-2 input). The
        // `between` step (main thread) fills it after phase 1; phase-2 workers
        // read it. Declared at kernel scope so both lambdas see it.
        struct ActQ8Block {
            float d;
            int8_t qs[256];
            int16_t bsums[16];
        };
        static std::vector<ActQ8Block> q8actBuf;
        if (q8actBuf.size() < static_cast<size_t>(dBlocksPerRow)) {
            q8actBuf.resize(dBlocksPerRow);
        }

        // SHARED activation buffer (like the reference kernels' q8All): written
        // by the phase-1 workers (each writes only its own slab's disjoint rows
        // — no cross-thread write race), then read by the main thread's phase-2
        // quantize loop. The pool barrier between the two parallelForSlab calls
        // orders the writes before phase-2 reads. A thread_local buffer would be
        // wrong here: each worker's slab writes are invisible to other threads.
        static std::vector<float> actBuf;
        if (actBuf.size() < static_cast<size_t>(gRows)) {
            actBuf.resize(gRows);
        }
        float *act = actBuf.data();

#if defined(TINYCODER_USE_COOP_QUANTIZE)
        // Each 256-row Q8_K block of `act` is produced by 16 phase-1 tiles
        // (BATCH_SIZE == 16 rows each). Instead of the serial `between`
        // callback (main thread quantizes ALL blocks after barrier-1 while
        // every worker spins on phase2Ready_), every phase-1 tile increments
        // its block's arrival counter as soon as it stores; the 16th (LAST)
        // arriver runs that block's quantize inline.
        //
        // Ordering: the acq_rel fetch_add chain orders the other 15 tiles'
        // act[] writes before the last arriver's quantize reads; the pool's
        // barrier-1 + phase1Arrived_ orders every quantize write before any
        // phase-2 reader (phase2Ready_ release → worker acquire). Phase 2 is
        // still gated on the full barrier because every phase-2 down row
        // consumes all dBlocksPerRow act blocks.
        // Fixed-size heap array (std::atomic is non-movable, so a std::vector
        // cannot reallocate it — unique_ptr arrays carry no move/copy cost).
        static std::unique_ptr<std::atomic<uint32_t>[]> actArrivals;
        static uint32_t actArrivalsSize = 0;
        if (actArrivalsSize < dBlocksPerRow) {
            actArrivals.reset(new std::atomic<uint32_t>[dBlocksPerRow]);
            actArrivalsSize = dBlocksPerRow;
        }
        for (uint32_t ab = 0; ab < dBlocksPerRow; ++ab) {
            actArrivals[ab].store(0, std::memory_order_relaxed);
        }
        // Phase-1 tile count per act block: BLOCK_SIZE/BATCH_SIZE (16), except
        // a partial tail block when gRows % BLOCK_SIZE != 0.
        static std::vector<uint32_t> actArrivalExpected;
        actArrivalExpected.resize(dBlocksPerRow);
        for (uint32_t ab = 0; ab < dBlocksPerRow; ++ab) {
            const uint32_t base = ab * BLOCK_SIZE;
            const uint32_t rows = std::min(BLOCK_SIZE, gRows - base);
            actArrivalExpected[ab] = (rows + BATCH_SIZE - 1) / BATCH_SIZE;
        }

        // Per-block act → Q8_K quantize, bit-identical to the scalar reference
        // math (this was the `between` loop body; now the LAST ARRIVER calls
        // it inline from phase 1 — the serial `between` fallback keeps its own
        // byte-identical copy under #else below).
        auto quantizeActBlock = [&](uint32_t b) {
            // Vectorized act → Q8_K quantize (AVX2), bit-identical to the
            // scalar reference math:
            //   amax = max |x|;  maxVal = first x with |x|==amax
            //   iscale = -127/maxVal;  q = clamp(lrintf(iscale*x))
            // The earlier corruption was a pack bug: vpacks operates in 128-bit
            // lanes, so packs_epi32(vi,vi) + packs_epi16(p,p) stored only lanes
            // 0..3 (4 bytes) per 8-element group. Fixed by narrowing through the
            // two 128-bit halves with _mm_packs_epi32(lo,hi) -> 8 int16 ->
            // _mm_packs_epi16 -> low 64 bits = 8 contiguous int8. Rounding:
            // vcvtps2dq honors the MXCSR rounding mode (RN by default) exactly
            // like lrintf, so q values match bit-for-bit.
            const __m256 vabsMask = _mm256_castsi256_ps(
                    _mm256_set1_epi32(static_cast<int>(0x7FFFFFFF)));
            const uint32_t base = b * BLOCK_SIZE;
            const uint32_t n = std::min(BLOCK_SIZE, gRows - base);
            const float *src = act + base;
            int8_t *qs = q8actBuf[b].qs;

            // ---- Pass 1: |x| max (vectorized max-of-8) ----
            float amaxVal = 0.0f, maxVal = 0.0f;
            uint32_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m256 v = _mm256_loadu_ps(src + i);
                const __m256 av = _mm256_and_ps(v, vabsMask);// |x|
                __m128 lo = _mm256_castps256_ps128(av);
                __m128 hi = _mm256_extractf128_ps(av, 1);
                __m128 m = _mm_max_ps(lo, hi);
                m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0xB1));// [1,0,3,2]
                m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0x4E));// [2,3,0,1]
                const float mv = _mm_cvtss_f32(m);
                if (mv > amaxVal) {
                    amaxVal = mv;
                }
            }
            for (; i < n; ++i) {
                const float ax = std::fabs(src[i]);
                if (ax > amaxVal) {
                    amaxVal = ax;
                }
            }
            // Sign resolution (first element achieving max |x|).
            for (uint32_t k = 0; k < n; ++k) {
                if (std::fabs(src[k]) == amaxVal) {
                    maxVal = src[k];
                    break;
                }
            }
            if (amaxVal == 0.0f) {
                q8actBuf[b].d = 0.0f;
                std::memset(qs, 0, BLOCK_SIZE);
                std::memset(q8actBuf[b].bsums, 0, sizeof(q8actBuf[b].bsums));
                return;
            }
            const float iscale = -127.0f / maxVal;
            q8actBuf[b].d = 1.0f / iscale;

            // ---- Pass 2: q = clamp(lrintf(iscale*x)) via vcvtps2dq ----
            const __m256 viscale = _mm256_set1_ps(iscale);
            const __m256 v127 = _mm256_set1_ps(127.0f);
            const __m256 vm128 = _mm256_set1_ps(-128.0f);
            i = 0;
            for (; i + 8 <= n; i += 8) {
                __m256 v = _mm256_loadu_ps(src + i);
                v = _mm256_mul_ps(v, viscale);
                v = _mm256_min_ps(_mm256_max_ps(v, vm128), v127);
                const __m256i vi = _mm256_cvtps_epi32(v);
                // Narrow 8xint32 -> 8xint8 correctly across the 128-bit lane
                // boundary.
                const __m128i lo32 = _mm256_castsi256_si128(vi);
                const __m128i hi32 = _mm256_extracti128_si256(vi, 1);
                const __m128i p16 = _mm_packs_epi32(lo32, hi32);// 8xint16
                const __m128i p8 = _mm_packs_epi16(p16, p16);   // low64 = 8xint8
                _mm_storel_epi64(reinterpret_cast<__m128i *>(qs + i), p8);
            }
            for (; i < n; ++i) {
                const int v = static_cast<int>(std::lrintf(iscale * src[i]));
                qs[i] = static_cast<int8_t>(std::min(127, std::max(-128, v)));
            }
            if (n < BLOCK_SIZE) {
                std::memset(qs + n, 0, BLOCK_SIZE - n);
            }
            // Vectorized per-16-group byte sums (AVX2). Each group is 16 int8;
            // two adjacent groups (32 bytes) fit one ymm:
            //   _mm256_maddubs_epi16(1, v) -> 16 int16 lanes,
            //     lane k = v[2k] + v[2k+1]
            //   _mm256_madd_epi16(p, 1)   -> 8 int32 lanes,
            //     lane k = bytes v[4k..4k+3]
            // Lanes 0-3 = bytes 0..15 (group j), lanes 4-7 = bytes 16..31
            // (group j+1). Each group sums to <= 2032, well inside int16, so
            // the int32 accumulation is exact and identical to the scalar
            // reference (parity checked).
            int j = 0;
            for (; j + 2 <= 16; j += 2) {
                const __m256i v = _mm256_loadu_si256(
                        (const __m256i *) (qs + j * 16));
                const __m256i p = _mm256_maddubs_epi16(
                        _mm256_set1_epi8(1), v);
                const __m256i s32 = _mm256_madd_epi16(
                        p, _mm256_set1_epi16(1));
                const __m128i loS = _mm256_castsi256_si128(s32);
                const __m128i hiS = _mm256_extracti128_si256(s32, 1);
                __m128i bj = _mm_hadd_epi32(loS, loS);
                bj = _mm_hadd_epi32(bj, bj);
                __m128i bj1 = _mm_hadd_epi32(hiS, hiS);
                bj1 = _mm_hadd_epi32(bj1, bj1);
                q8actBuf[b].bsums[j] =
                        static_cast<int16_t>(_mm_cvtsi128_si32(bj));
                q8actBuf[b].bsums[j + 1] =
                        static_cast<int16_t>(_mm_cvtsi128_si32(bj1));
            }
            for (; j < 16; ++j) {
                int s = 0;
                for (int ii = 0; ii < 16; ++ii) {
                    s += qs[j * 16 + ii];
                }
                q8actBuf[b].bsums[j] = static_cast<int16_t>(s);
            }
        };
#endif

        // ---- Phase 1: act[j] = silu(gate_j) * up_j for j in [0, gRows) ----
        //
        // Reuse the tiled maddubs machinery of the verified compact gate+up
        // kernel: quantize x to Q8_K once (reused across all rows AND both
        // matrices), unpack each compact Q2_K block's 2-bit planes on the fly,
        // and keep the per-tile gate/up accumulators in __m256 registers.
        //
        // SEQUENTIAL-STREAMING LAYOUT (reference-style, lever A): each thread
        // owns a contiguous slab of ROWS; within a row it iterates BLOCKS
        // sequentially (r-outer / b-inner). This gives each thread ONE
        // contiguous 84-byte-block stream per matrix (gate / up) instead of the
        // 16 interleaved strided streams the old b-outer/r-inner tiling opened
        // (which exceeded the HW prefetcher's ~8-stream capacity and caused DRAM
        // row-buffer misses). Row-block accumulators stay in float registers
        // (one __m256 per active row), so the r-outer loop costs no reloads.
        {
            static std::vector<Q8KBlock> q8All;
            q8All.resize(gBlocksPerRow);
            GGMLDequantize::quantizeQ8K(x, cols, q8All.data());
            // Scale shuffle table (q2k/q3k pattern): for each 16-element group,
            // duplicate its 16-bit scale across 8 int16 lanes — identical to the
            // prepacked kernels / the compact gate+up kernel (element order of
            // the on-the-fly unpack matches prepackQ2_K's expansion).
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

            uint32_t numTiles = (gRows + BATCH_SIZE - 1) / BATCH_SIZE;
            uint32_t phase2NumTiles = (hRows + BATCH_SIZE - 1) / BATCH_SIZE;
#if defined(TINYCODER_USE_FFN_STEAL)
            // Phase 2 steals 4 tiles at a time.
            ThreadPool::current().parallelForSteal2(
                    0, numTiles, /*chunk1=*/TINYCODER_STEAL_CHUNK,
#else
            ThreadPool::current().parallelForSlab2(
                    0, numTiles,
#endif
                    [&](uint32_t tile) {
                        (void) numTiles;
                        uint32_t rowStart = tile * BATCH_SIZE;
                        uint32_t batchSize = std::min(BATCH_SIZE, gRows - rowStart);

                        // Accumulators kept as __m256 in memory: [batchSize] (one per row).
                        static thread_local Vector256 gateAcc;
                        static thread_local Vector256 upAcc;
                        gateAcc.assign(batchSize, _mm256_setzero_ps());
                        upAcc.assign(batchSize, _mm256_setzero_ps());

                        // Per-block weight setup for a COMPACT Q2_K block: the fp16
                        // d/dmin, the int16 mins (for the min term), the two shuffled
                        // scale vectors, and the 8 unpacked q2 planes. Computed ONCE per
                        // (block column, row); with seqLen==1 there is no token loop to
                        // hoist out of.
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
                            // Unpack the 2-bit planes. Each of the two 32-byte qs
                            // quarters contains 4 planes (2 bits per byte): plane p =
                            // (byte >> 2p) & 3. The element order produced (quarter 0
                            // shift 0,2,4,6 then quarter 1 shift 0,2,4,6) is
                            // byte-identical to prepackQ2_K's expansion, so the
                            // scale/min shuffle math stays valid.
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

                        // Hoist the shuffle table out of the per-row loop (the §3
                        // pattern): identical for every (block, row) of both matrices.
                        __m256i k_shuf[4] = {
                                _mm256_loadu_si256((const __m256i *) (k_shuffle + 0)),
                                _mm256_loadu_si256((const __m256i *) (k_shuffle + 32)),
                                _mm256_loadu_si256((const __m256i *) (k_shuffle + 64)),
                                _mm256_loadu_si256((const __m256i *) (k_shuffle + 96)),
                        };

                        // Compute the block contribution for one matrix row block.
                        auto blockDot = [&](const QKSetup &st, const __m256i *q8_ymm,
                                            const int16_t *bsums, float d) -> __m256 {
                            // Min term: -dmin * d * sum(mins * bsums). Kept as a VECTOR
                            // of per-lane products so the store-time horizontal sum
                            // counts it exactly once (scalar broadcast would count 8x).
                            __m256i prod = _mm256_madd_epi16(
                                    st.mins, _mm256_loadu_si256((const __m256i *) bsums));
                            __m256 minTerm = _mm256_fmadd_ps(
                                    _mm256_set1_ps(st.ndmin * d), _mm256_cvtepi32_ps(prod),
                                    _mm256_setzero_ps());

                            // Uses the k_shuf[4] table hoisted at the tile level (the
                            // §3 pattern) — rebuilt here per (block,row) would defeat
                            // the point of the hoist.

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

                        // SEQUENTIAL-STREAMING LOOP (lever A): iterate ROWS outer,
                        // BLOCKS inner. Each thread walks its rows' weight blocks
                        // CONTIGUOUSLY — gate blocks for row r are [r*stride, (r+1)*
                        // stride) — giving the HW prefetcher a single sequential stream
                        // per matrix instead of the 8 interleaved strided streams the
                        // old b-outer tiling opened. The Q8_K x-vector is reloaded per
                        // row (it's L1-resident, ~6 KB), which is far cheaper than the
                        // DRAM row-buffer misses saved.
                        //
                        // MEASURED 2026-08-24: b-outer/row-inner (LM-head style, one
                        // x-load per block) measured 1064 ms vs this row-outer at
                        // 1009 ms (+5.5%, net loss) — the 2 matrices x batchSize rows
                        // of b-outer open 16 interleaved strided streams that defeat
                        // both the HW prefetcher and L3 (shared with phase-2's down
                        // matrix), so the sequential row-outer streaming is kept.
                        for (uint32_t r = 0; r < batchSize; ++r) {
                            const uint8_t *gateRow = gateData +
                                                     static_cast<uint64_t>(rowStart + r) * gRowStride;
                            const uint8_t *upRow = upData +
                                                   static_cast<uint64_t>(rowStart + r) * gRowStride;

                            for (uint32_t b = 0; b < gBlocksPerRow; ++b) {
                                // Prefetch one block ahead (sequential stream).
                                // T1 (L2-leaning) keeps the gate/up stream out of the
                                // way of phase-2's down stream within the shared 8 MiB
                                // L3, which the per-token effective rate (~18 GB/s)
                                // shows is the contention point.
                                {
                                    uint32_t prefetchB = std::min(b + 64, gBlocksPerRow - 1);
                                    _mm_prefetch((const char *) (gateRow +
                                                                 static_cast<uint64_t>(prefetchB) * Q2K_COMPACT_BLOCK_BYTES),
                                                 _MM_HINT_T1);
                                    _mm_prefetch((const char *) (upRow +
                                                                 static_cast<uint64_t>(prefetchB) * Q2K_COMPACT_BLOCK_BYTES),
                                                 _MM_HINT_T1);
                                }

                                const Q8KBlock &q8 = q8All[b];
                                const float d = q8.d;
                                __m256i q8_ymm[8];
                                for (int i = 0; i < 8; ++i) {
                                    q8_ymm[i] = _mm256_loadu_si256(
                                            (const __m256i *) (q8.qs + i * 32));
                                }
                                const uint8_t *gateBlock = gateRow +
                                                           static_cast<uint64_t>(b) * Q2K_COMPACT_BLOCK_BYTES;
                                const uint8_t *upBlock = upRow +
                                                         static_cast<uint64_t>(b) * Q2K_COMPACT_BLOCK_BYTES;
                                QKSetup gateSt = makeSetup(gateBlock);
                                QKSetup upSt = makeSetup(upBlock);

                                gateAcc[r] = _mm256_add_ps(gateAcc[r],
                                                           blockDot(gateSt, q8_ymm, q8.bsums, d));
                                upAcc[r] = _mm256_add_ps(upAcc[r],
                                                         blockDot(upSt, q8_ymm, q8.bsums, d));
                            }
                        }

                        // Store results with fused SwiGLU: act[row] = silu(gate)*up.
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
                            act[rowStart + r] = gVal / (1.0f + std::exp(-gVal)) * uVal;
                        }
#if defined(TINYCODER_USE_COOP_QUANTIZE)
                        // This tile stored act rows [rowStart,
                        // rowStart+batchSize), all within act block coopB =
                        // rowStart/256 (BLOCK_SIZE divides BATCH_SIZE exactly).
                        // Increment the block's arrival counter (acq_rel: the
                        // RMW chain orders the other 15 tiles' act[] writes
                        // before this read); the expected-th arriver quantizes
                        // the whole block inline, overlapping the quantize ALU
                        // with other threads' phase-1 DRAM streaming instead of
                        // a serial `between` bubble after barrier-1.
                        const uint32_t coopB = rowStart / BLOCK_SIZE;
                        const uint32_t prev = actArrivals[coopB].fetch_add(
                                1, std::memory_order_acq_rel);
                        if (prev + 1 == actArrivalExpected[coopB]) {
                            quantizeActBlock(coopB);
                        }
#endif
                    },
            // ---- Phase 2: Q3_K ffnDown on 'act', fold residual into store ----
            //
            // Quantize the act vector to Q8_K ONCE per block (shared across ALL
            // hRows — the down matrix rows all consume the same act input). Then
            // tile over hRows in 8-row batches, unpack each compact Q3_K block's
            // 2-bit planes + folded sign mask (w' = q2 + 4*hm), and run the proven
            // _mm256_maddubs_epi16 sub-block dots with the (sc-32) shuffle and the
            // -4*(sc-32).bsums offset term folded through the Q8KBlock bsums.
            // 'residual' (the transformer hidden state) is added in the store
            // epilogue — exactly like the attnO+residual fusion.
            //
            // SINGLE-LAUNCH MERGE (lever B): the quantize below runs as the
            // `between` callback (main thread) of ONE parallelForSlab2 whose
            // phase-1 work is the gate+up pass above (the phase-1 tiles wrote
            // act[]), and the ffnDown tiles run as its phase-2 slab. This removes
            // one task publication + one full cv barrier from every layer (28 per
            // token) vs the previous two separate parallelForSlab launches.
            // act → Q8_K quantize of the shared act vector (one Q8_K block per
            // dBlocksPerRow act-column, consumed by every phase-2 down row).
#if defined(TINYCODER_USE_COOP_QUANTIZE)
                    // O1 cooperative path (default): each block was quantized inline by
                    // the LAST ARRIVER during phase 1 (see the phase-1 lambda above), so
                    // barrier-1 + the arrival-counter release chains already published
                    // the whole q8actBuf[]. Nothing to do — release phase 2 directly.
                    nullptr,
#else
                    // Serial fallback (pre-O1 baseline, byte-for-byte): the main thread
                    // quantizes ALL blocks after barrier-1 while every worker spins on
                    // phase2Ready_ (each block's quantize is shared across all down rows;
                    // the pool barrier-1 guarantees all act[] writes are visible).
                    [&]() {
                        // Vectorized act → Q8_K quantize (AVX2), bit-identical to
                        // the scalar reference math:
                        //   amax = max |x|;  maxVal = first x with |x|==amax
                        //   iscale = -127/maxVal;  q = clamp(lrintf(iscale*x))
                        // The earlier corruption was a pack bug: vpacks operates in
                        // 128-bit lanes, so packs_epi32(vi,vi) + packs_epi16(p,p)
                        // stored only lanes 0..3 (4 bytes) per 8-element group.
                        // Fixed by narrowing through the two 128-bit halves with
                        // _mm_packs_epi32(lo,hi) -> 8 int16 -> _mm_packs_epi16
                        // -> low 64 bits = 8 contiguous int8. Rounding: vcvtps2dq
                        // honors the MXCSR rounding mode (RN by default) exactly
                        // like lrintf, so q values match bit-for-bit.
                        const __m256 vabsMask = _mm256_castsi256_ps(
                                _mm256_set1_epi32(static_cast<int>(0x7FFFFFFF)));
                        for (uint32_t b = 0; b < dBlocksPerRow; ++b) {
                            uint32_t base = b * BLOCK_SIZE;
                            uint32_t n = std::min(BLOCK_SIZE, gRows - base);
                            const float *src = act + base;
                            int8_t *qs = q8actBuf[b].qs;

                            // ---- Pass 1: |x| max (vectorized max-of-8) ----
                            float amaxVal = 0.0f, maxVal = 0.0f;
                            uint32_t i = 0;
                            for (; i + 8 <= n; i += 8) {
                                const __m256 v = _mm256_loadu_ps(src + i);
                                const __m256 av = _mm256_and_ps(v, vabsMask);// |x|
                                __m128 lo = _mm256_castps256_ps128(av);
                                __m128 hi = _mm256_extractf128_ps(av, 1);
                                __m128 m = _mm_max_ps(lo, hi);
                                m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0xB1));// [1,0,3,2]
                                m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0x4E));// [2,3,0,1]
                                const float mv = _mm_cvtss_f32(m);
                                if (mv > amaxVal) {
                                    amaxVal = mv;
                                }
                            }
                            for (; i < n; ++i) {
                                const float ax = std::fabs(src[i]);
                                if (ax > amaxVal) {
                                    amaxVal = ax;
                                }
                            }
                            // Sign resolution (first element achieving max |x|).
                            for (uint32_t k = 0; k < n; ++k) {
                                if (std::fabs(src[k]) == amaxVal) {
                                    maxVal = src[k];
                                    break;
                                }
                            }
                            if (amaxVal == 0.0f) {
                                q8actBuf[b].d = 0.0f;
                                std::memset(qs, 0, BLOCK_SIZE);
                                std::memset(q8actBuf[b].bsums, 0, sizeof(q8actBuf[b].bsums));
                                continue;
                            }
                            const float iscale = -127.0f / maxVal;
                            q8actBuf[b].d = 1.0f / iscale;

                            // ---- Pass 2: q = clamp(lrintf(iscale*x)) via vcvtps2dq ----
                            const __m256 viscale = _mm256_set1_ps(iscale);
                            const __m256 v127 = _mm256_set1_ps(127.0f);
                            const __m256 vm128 = _mm256_set1_ps(-128.0f);
                            i = 0;
                            for (; i + 8 <= n; i += 8) {
                                __m256 v = _mm256_loadu_ps(src + i);
                                v = _mm256_mul_ps(v, viscale);
                                v = _mm256_min_ps(_mm256_max_ps(v, vm128), v127);
                                const __m256i vi = _mm256_cvtps_epi32(v);
                                // Narrow 8xint32 -> 8xint8 correctly across the
                                // 128-bit lane boundary.
                                const __m128i lo32 = _mm256_castsi256_si128(vi);
                                const __m128i hi32 = _mm256_extracti128_si256(vi, 1);
                                const __m128i p16 = _mm_packs_epi32(lo32, hi32);// 8xint16
                                const __m128i p8 = _mm_packs_epi16(p16, p16);   // low64 = 8xint8
                                _mm_storel_epi64(reinterpret_cast<__m128i *>(qs + i), p8);
                            }
                            for (; i < n; ++i) {
                                const int v = static_cast<int>(std::lrintf(iscale * src[i]));
                                qs[i] = static_cast<int8_t>(std::min(127, std::max(-128, v)));
                            }
                            if (n < BLOCK_SIZE) {
                                std::memset(qs + n, 0, BLOCK_SIZE - n);
                            }
                            // Vectorized per-16-group byte sums (AVX2). Each group
                            // is 16 int8; two adjacent groups (32 bytes) fit one ymm.
                            //   _mm256_maddubs_epi16(1, v) -> 16 int16 lanes,
                            //     lane k = v[2k] + v[2k+1]
                            //   _mm256_madd_epi16(p, 1)   -> 8 int32 lanes,
                            //     lane k = bytes v[4k..4k+3]
                            // Lanes 0-3 = bytes 0..15 (group j), lanes 4-7 = bytes
                            // 16..31 (group j+1). Each group sums to <= 2032, well
                            // inside int16, so the int32 accumulation is exact and
                            // identical to the scalar reference (parity checked).
                            int j = 0;
                            for (; j + 2 <= 16; j += 2) {
                                const __m256i v = _mm256_loadu_si256(
                                        (const __m256i *) (qs + j * 16));
                                const __m256i p = _mm256_maddubs_epi16(
                                        _mm256_set1_epi8(1), v);
                                const __m256i s32 = _mm256_madd_epi16(
                                        p, _mm256_set1_epi16(1));
                                const __m128i loS = _mm256_castsi256_si128(s32);
                                const __m128i hiS = _mm256_extracti128_si256(s32, 1);
                                __m128i bj = _mm_hadd_epi32(loS, loS);
                                bj = _mm_hadd_epi32(bj, bj);
                                __m128i bj1 = _mm_hadd_epi32(hiS, hiS);
                                bj1 = _mm_hadd_epi32(bj1, bj1);
                                q8actBuf[b].bsums[j] =
                                        static_cast<int16_t>(_mm_cvtsi128_si32(bj));
                                q8actBuf[b].bsums[j + 1] =
                                        static_cast<int16_t>(_mm_cvtsi128_si32(bj1));
                            }
                            for (; j < 16; ++j) {
                                int s = 0;
                                for (int ii = 0; ii < 16; ++ii) {
                                    s += qs[j * 16 + ii];
                                }
                                q8actBuf[b].bsums[j] = static_cast<int16_t>(s);
                            }
                        }
                    },
#endif
#if defined(TINYCODER_USE_FFN_STEAL)
                    0, phase2NumTiles, /*chunk2=*/TINYCODER_STEAL_CHUNK,
#else
                    0, phase2NumTiles,
#endif
                    [&](uint32_t tile) {
                        uint32_t rowStart = tile * BATCH_SIZE;
                        uint32_t batchSize = std::min(BATCH_SIZE, hRows - rowStart);

                        static thread_local std::vector<float> accum;
                        accum.assign(batchSize, 0.0f);
                        // Q2_K down-path accumulation in __m256 registers (hsum at
                        // store). Only the DownIsQ2K instantiation uses it.
                        [[maybe_unused]] static thread_local Vector256 accumV;
                        if constexpr (DownIsQ2K) {
                            accumV.assign(batchSize, _mm256_setzero_ps());
                        }

                        // Scale shuffle table (q3k pattern): for each 16-element group,
                        // duplicate its 16-bit (sc-32) across 8 int16 lanes. This is the
                        // SAME table the verified batch Q3_K kernel uses.
                        static const uint8_t k_shuffle3k[128] = {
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
                        const __m256i mask1 = _mm256_set1_epi8(0x01);
                        const __m256i thirtytwo = _mm256_set1_epi16(32);
                        const uint32_t kmask1 = 0x03030303;
                        const uint32_t kmask2 = 0x0f0f0f0f;

                        // Hoist the Q3K shuffle table out of the per-row loop (the §3
                        // pattern): identical for every (block, row) of the down matrix.
                        __m256i k_shuf[4] = {
                                _mm256_loadu_si256((const __m256i *) (k_shuffle3k + 0)),
                                _mm256_loadu_si256((const __m256i *) (k_shuffle3k + 32)),
                                _mm256_loadu_si256((const __m256i *) (k_shuffle3k + 64)),
                                _mm256_loadu_si256((const __m256i *) (k_shuffle3k + 96)),
                        };

                        // Q2_K down-path (Lever C): inlined block dot of one COMPACT
                        // Q2_K weight block (84 B, the load-time re-quant layout)
                        // against the shared act Q8_K x-block. Returns a __m256 of
                        // per-lane partials (NOT a horizontal sum) so phase-2 keeps
                        // the row accumulator in registers and hsums ONCE at store.
                        // Inlined (not a lambda) so the k_shuf[4]/q8 registers stay
                        // live and the accumV accumulator never spills.
                        [[maybe_unused]] auto q2kRowDot =
                                [&](const uint8_t *dB, const __m256i *q8,
                                    const int16_t *bsums, float xd) -> __m256 {
                            const float dq = halfToFloat(*(const uint16_t *) (dB + 80));
                            const float ndmin = -halfToFloat(*(const uint16_t *) (dB + 82));
                            const __m128i ms = _mm_loadu_si128((const __m128i *) dB);
                            __m256i mins = _mm256_cvtepi8_epi16(
                                    _mm_and_si128(_mm_srli_epi16(ms, 4),
                                                  _mm_set1_epi8(0xF)));
                            __m256i scales16 = _mm256_cvtepi8_epi16(
                                    _mm_and_si128(ms, _mm_set1_epi8(0xF)));
                            __m128i slo = _mm256_extracti128_si256(scales16, 0);
                            __m128i shi = _mm256_extracti128_si256(scales16, 1);
                            const __m256i scales_shuf[2] = {
                                    _mm256_set_m128i(slo, slo),
                                    _mm256_set_m128i(shi, shi)};
                            __m256i prod = _mm256_madd_epi16(
                                    mins, _mm256_loadu_si256((const __m256i *) bsums));
                            __m256 minTerm = _mm256_fmadd_ps(
                                    _mm256_set1_ps(ndmin * xd),
                                    _mm256_cvtepi32_ps(prod),
                                    _mm256_setzero_ps());
                            __m256 acc = _mm256_setzero_ps();
                            // 2 qs quarters (128 elems each), 4 planes per quarter.
                            for (int h = 0; h < 2; ++h) {
                                const __m256i bq =
                                        _mm256_loadu_si256((const __m256i *) (dB + 16 + h * 32));
                                __m256i q2[4];
                                q2[0] = _mm256_and_si256(bq, mask3);
                                __m256i s2 = _mm256_srli_epi16(bq, 2);
                                q2[1] = _mm256_and_si256(s2, mask3);
                                __m256i s4 = _mm256_srli_epi16(s2, 2);
                                q2[2] = _mm256_and_si256(s4, mask3);
                                __m256i s6 = _mm256_srli_epi16(s4, 2);
                                q2[3] = _mm256_and_si256(s6, mask3);
                                __m256i sumi = _mm256_setzero_si256();
                                for (int sub = 0; sub < 4; ++sub) {
                                    const int idx = h * 4 + sub;
                                    __m256i p = _mm256_maddubs_epi16(q2[sub], q8[idx]);
                                    p = _mm256_madd_epi16(
                                            _mm256_shuffle_epi8(scales_shuf[h], k_shuf[sub]),
                                            p);
                                    sumi = _mm256_add_epi32(sumi, p);
                                }
                                acc = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dq * xd),
                                        _mm256_cvtepi32_ps(sumi), acc);
                            }
                            return _mm256_add_ps(acc, minTerm);
                        };

                        if constexpr (DownIsQ2K) {
                            // Q2_K phase-2: ROW-OUTER / BLOCK-INNER sequential streaming
                            // (the phase-1 proving pattern). The old b-outer/r-inner
                            // layout opened hRowStride-strided streams per tile row —
                            // 16 interleaved streams per thread capped the LSU and
                            // delivered only ~2.4 GB/s. Row-outer walks each row's
                            // blocks CONTIGUOUSLY (one sequential stream per row) and
                            // hits the ~12.5 GB/s the LM-head kernel sustains.
                            for (uint32_t r = 0; r < batchSize; ++r) {
                                const uint32_t jr = rowStart + r;
                                const uint8_t *dRow =
                                        downData + static_cast<uint64_t>(jr) * hRowStride;
                                for (uint32_t b = 0; b < dBlocksPerRow; ++b) {
                                    // Prefetch one block ahead (sequential row stream).
                                    const uint32_t prefetchB =
                                            std::min(b + 64, dBlocksPerRow - 1);
                                    _mm_prefetch(
                                            (const char *) (dRow + static_cast<uint64_t>(prefetchB) * Q2K_COMPACT_BLOCK_BYTES),
                                            _MM_HINT_T0);

                                    const uint8_t *dB = dRow +
                                                        static_cast<uint64_t>(b) * Q2K_COMPACT_BLOCK_BYTES;
                                    // Lever C: compact Q2_K ffnDown (84 B/block) — dot
                                    // against the shared Q8_K act block, INLINED (no
                                    // helper call). Unpack the 2-bit planes on the fly
                                    // and accumulate the __m256 partial directly into
                                    // accumV (hsum once at store). The Q8_K act x-vectors
                                    // are reloaded per (row, block) — L1-resident at ~6 KB,
                                    // far cheaper than the strided-stream stalls avoided.
                                    __m256i q8[8];
                                    for (int i = 0; i < 8; ++i) {
                                        q8[i] = _mm256_loadu_si256(
                                                (const __m256i *) (q8actBuf[b].qs + i * 32));
                                    }
                                    const float dq =
                                            halfToFloat(*(const uint16_t *) (dB + 80));
                                    const float ndmin =
                                            -halfToFloat(*(const uint16_t *) (dB + 82));
                                    const __m128i ms =
                                            _mm_loadu_si128((const __m128i *) dB);
                                    const __m256i mins = _mm256_cvtepi8_epi16(
                                            _mm_and_si128(_mm_srli_epi16(ms, 4),
                                                          _mm_set1_epi8(0xF)));
                                    __m256i scales16 = _mm256_cvtepi8_epi16(
                                            _mm_and_si128(ms, _mm_set1_epi8(0xF)));
                                    const __m128i slo =
                                            _mm256_extracti128_si256(scales16, 0);
                                    const __m128i shi =
                                            _mm256_extracti128_si256(scales16, 1);
                                    const __m256i ssc[2] = {
                                            _mm256_set_m128i(slo, slo),
                                            _mm256_set_m128i(shi, shi)};
                                    const __m256i bsumsV = _mm256_loadu_si256(
                                            (const __m256i *) q8actBuf[b].bsums);
                                    const __m256 gminT = _mm256_fmadd_ps(
                                            _mm256_set1_ps(ndmin * q8actBuf[b].d),
                                            _mm256_cvtepi32_ps(
                                                    _mm256_madd_epi16(mins, bsumsV)),
                                            _mm256_setzero_ps());
                                    __m256 pacc = _mm256_setzero_ps();
                                    for (int h = 0; h < 2; ++h) {
                                        const __m256i bq = _mm256_loadu_si256(
                                                (const __m256i *) (dB + 16 + h * 32));
                                        __m256i q2[4];
                                        q2[0] = _mm256_and_si256(bq, mask3);
                                        __m256i s2 = _mm256_srli_epi16(bq, 2);
                                        q2[1] = _mm256_and_si256(s2, mask3);
                                        __m256i s4 = _mm256_srli_epi16(s2, 2);
                                        q2[2] = _mm256_and_si256(s4, mask3);
                                        __m256i s6 = _mm256_srli_epi16(s4, 2);
                                        q2[3] = _mm256_and_si256(s6, mask3);
                                        __m256i sumi = _mm256_setzero_si256();
                                        for (int sub = 0; sub < 4; ++sub) {
                                            const int idx = h * 4 + sub;
                                            __m256i p = _mm256_maddubs_epi16(q2[sub], q8[idx]);
                                            p = _mm256_madd_epi16(
                                                    _mm256_shuffle_epi8(ssc[h], k_shuf[sub]),
                                                    p);
                                            sumi = _mm256_add_epi32(sumi, p);
                                        }
                                        pacc = _mm256_fmadd_ps(
                                                _mm256_set1_ps(dq * q8actBuf[b].d),
                                                _mm256_cvtepi32_ps(sumi), pacc);
                                    }
                                    accumV[r] = _mm256_add_ps(
                                            _mm256_add_ps(pacc, gminT), accumV[r]);
                                }
                            }
                        } else {
                            // Q3_K phase-2: ROW-OUTER / BLOCK-INNER sequential
                            // streaming, matching the Q2_K phase-2 pattern (which
                            // measures ~12.5 GB/s vs the old b-outer layout's ~5.3
                            // GB/s — the b-outer/r-inner loop opened 16 interleaved
                            // hRowStride-strided streams per thread that defeated
                            // both the HW prefetcher and the shared 8 MiB L3).
                            // Each thread's per-row walk is ONE contiguous 9.9
                            // MB/layer stream; block accumulators stay in __m256
                            // registers and the horizontal sum runs ONCE per row in
                            // the store epilogue (matching the Q2K path's
                            // hsum-once-at-store pattern).
                            for (uint32_t r = 0; r < batchSize; ++r) {
                                const uint32_t jr = rowStart + r;
                                const uint8_t *dRow =
                                        downData + static_cast<uint64_t>(jr) * hRowStride;
                                __m256 accRow = _mm256_setzero_ps();
                                for (uint32_t b = 0; b < dBlocksPerRow; ++b) {
                                    // Prefetch one block ahead (sequential row stream).
                                    const uint32_t prefetchB =
                                            std::min(b + 64, dBlocksPerRow - 1);
                                    _mm_prefetch(
                                            (const char *) (dRow + static_cast<uint64_t>(prefetchB) * Q3K_BLOCK_BYTES),
                                            _MM_HINT_T0);

                                    const uint8_t *dB =
                                            dRow + static_cast<uint64_t>(b) * Q3K_BLOCK_BYTES;
                                    float dq3k = halfToFloat(*(const uint16_t *) (dB + 108));
                                    const uint8_t *hm = dB;
                                    const uint8_t *q3k = dB + 32;

                                    // Unpack the 16 6-bit scales into 16 signed int8
                                    // (0..63), then subtract 32 to match dl = d_all*(sc-32).
                                    uint32_t aux[4];
                                    std::memcpy(aux, dB + 96, 12);
                                    uint32_t tmp32 = aux[2];
                                    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp32 >> 4) & kmask1) << 4);
                                    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp32 >> 6) & kmask1) << 4);
                                    aux[0] = (aux[0] & kmask2) | (((tmp32 >> 0) & kmask1) << 4);
                                    aux[1] = (aux[1] & kmask2) | (((tmp32 >> 2) & kmask1) << 4);
                                    const int8_t *sc = reinterpret_cast<const int8_t *>(aux);

                                    __m256i s16v = _mm256_cvtepi8_epi16(
                                            _mm_loadu_si128((const __m128i *) sc));
                                    s16v = _mm256_sub_epi16(s16v, thirtytwo);
                                    __m128i slo = _mm256_extracti128_si256(s16v, 0);
                                    __m128i shi = _mm256_extracti128_si256(s16v, 1);
                                    __m256i scales_shuf[2] = {
                                            _mm256_set_m128i(slo, slo),
                                            _mm256_set_m128i(shi, shi)};

                                    // Q3_K weight planes (once per row/block): split into
                                    // two fixed-source loops so the compiler never needs a
                                    // register-select for qb0/qb1 and every vpsrlw uses an
                                    // immediate shift.
                                    __m256i qb0 = _mm256_loadu_si256((const __m256i *) q3k);
                                    __m256i qb1 = _mm256_loadu_si256((const __m256i *) (q3k + 32));
                                    __m256i hb = _mm256_loadu_si256((const __m256i *) hm);
                                    __m256i w[8];
                                    for (int sp = 0; sp < 4; ++sp) {
                                        __m256i q2sp = _mm256_and_si256(
                                                _mm256_srli_epi16(qb0, 2 * sp), mask3);
                                        __m256i hbit = _mm256_and_si256(
                                                _mm256_srli_epi16(hb, sp), mask1);
                                        w[sp] = _mm256_add_epi8(q2sp, _mm256_slli_epi16(hbit, 2));
                                    }
                                    for (int sp = 4; sp < 8; ++sp) {
                                        __m256i q2sp = _mm256_and_si256(
                                                _mm256_srli_epi16(qb1, 2 * (sp - 4)), mask3);
                                        __m256i hbit = _mm256_and_si256(
                                                _mm256_srli_epi16(hb, sp), mask1);
                                        w[sp] = _mm256_add_epi8(q2sp, _mm256_slli_epi16(hbit, 2));
                                    }

                                    // Shared Q8_K act block for this block column
                                    // (reloaded per row — L1-resident, ~6 KB).
                                    __m256i q8[8];
                                    for (int i = 0; i < 8; ++i) {
                                        q8[i] = _mm256_loadu_si256(
                                                (const __m256i *) (q8actBuf[b].qs + i * 32));
                                    }
                                    __m256i bsumsV = _mm256_loadu_si256(
                                            (const __m256i *) q8actBuf[b].bsums);

                                    // Offset term (folds the -4 of w_eff = w' - 4 through
                                    // the bsums): -4*d_all*d*sum_g (sc[g]-32)*bsum[g]. Kept
                                    // as a VECTOR of per-lane products so the store-time
                                    // horizontal sum counts it exactly once (the reference
                                    // Q3K bug: a scalar broadcast counts it 8x).
                                    __m256i bprod = _mm256_madd_epi16(s16v, bsumsV);
                                    __m256 acc = _mm256_mul_ps(
                                            _mm256_set1_ps(-4.0f * dq3k * q8actBuf[b].d),
                                            _mm256_cvtepi32_ps(bprod));

                                    for (int chunk = 0; chunk < 2; ++chunk) {
                                        __m256i sumi = _mm256_setzero_si256();
                                        for (int sub = 0; sub < 4; ++sub) {
                                            int idx = chunk * 4 + sub;
                                            __m256i p = _mm256_maddubs_epi16(w[idx], q8[idx]);
                                            __m256i shuf = k_shuf[sub];
                                            p = _mm256_madd_epi16(
                                                    _mm256_shuffle_epi8(scales_shuf[chunk], shuf),
                                                    p);
                                            sumi = _mm256_add_epi32(sumi, p);
                                        }
                                        acc = _mm256_fmadd_ps(
                                                _mm256_set1_ps(dq3k * q8actBuf[b].d),
                                                _mm256_cvtepi32_ps(sumi), acc);
                                    }
                                    accRow = _mm256_add_ps(accRow, acc);
                                }
                                // Horizontal sum ONCE per row.
                                const __m128 hi = _mm256_extractf128_ps(accRow, 1);
                                const __m128 lo = _mm256_castps256_ps128(accRow);
                                __m128 s = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                                       _mm_add_ps(lo, hi));
                                s = _mm_hadd_ps(s, s);
                                accum[r] += static_cast<float>(_mm_cvtss_f32(s));
                            }
                        }

                        // Store results with residual fold (hidden += down). The branch
                        // is loop-invariant; the fused path has no per-iteration branch.
                        if constexpr (DownIsQ2K) {
                            // Q2_K path accumulated __m256 partials in accumV; hsum
                            // ONCE per row here.
                            if (residual != nullptr) {
                                for (uint32_t r = 0; r < batchSize; ++r) {
                                    const __m256 v = accumV[r];
                                    const __m128 hi = _mm256_extractf128_ps(v, 1);
                                    const __m128 lo = _mm256_castps256_ps128(v);
                                    __m128 s = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                                           _mm_add_ps(lo, hi));
                                    s = _mm_hadd_ps(s, s);
                                    out[rowStart + r] =
                                            _mm_cvtss_f32(s) + residual[rowStart + r];
                                }
                            } else {
                                for (uint32_t r = 0; r < batchSize; ++r) {
                                    const __m256 v = accumV[r];
                                    const __m128 hi = _mm256_extractf128_ps(v, 1);
                                    const __m128 lo = _mm256_castps256_ps128(v);
                                    __m128 s = _mm_hadd_ps(_mm_add_ps(lo, hi),
                                                           _mm_add_ps(lo, hi));
                                    s = _mm_hadd_ps(s, s);
                                    out[rowStart + r] = _mm_cvtss_f32(s);
                                }
                            }
                        } else if (residual != nullptr) {
                            for (uint32_t r = 0; r < batchSize; ++r) {
                                out[rowStart + r] = accum[r] + residual[rowStart + r];
                            }
                        } else {
                            for (uint32_t r = 0; r < batchSize; ++r) {
                                out[rowStart + r] = accum[r];
                            }
                        }
                    });
        }
    }

    // Non-template entry points. The Q3_K ffnDown (raw GGUF) variant is the
    // default; when the caller supplies a load-time Q2_K re-quant copy of the
    // down matrix (Lever C), the DownIsQ2K=true instantiation streams 84-byte
    // blocks with the Q2_K dot (24% less weight traffic than Q3_K's 110 B).
    void matMulVecFusedGateUpDownQ2K_Q3K_Compact_AVX2(
            const uint8_t *gateData,
            const uint8_t *upData,
            const uint8_t *downData,
            const float *x,
            uint32_t gRows,
            uint32_t hRows,
            uint32_t cols,
            float *out,
            float *residual) {
        matMulVecFusedGateUpDownQ2K_Compact_AVX2_impl<false>(
                gateData, upData, downData, x, gRows, hRows, cols, out, residual);
    }

    void matMulVecFusedGateUpDownQ2K_Q2K_Compact_AVX2(
            const uint8_t *gateData,
            const uint8_t *upData,
            const uint8_t *downData,
            const float *x,
            uint32_t gRows,
            uint32_t hRows,
            uint32_t cols,
            float *out,
            float *residual) {
        matMulVecFusedGateUpDownQ2K_Compact_AVX2_impl<true>(
                gateData, upData, downData, x, gRows, hRows, cols, out, residual);
    }

    // ---- AVX2 batch GEMM for NVFP4 / Q2_0 (Inkling-2-Mini MoE experts) ----
    //
    // Both types use 64-element blocks, so unlike the K-quant kernels above
    // there is no Q8_K integer path: the E2M1/2-bit codes and their scales are
    // decoded to floats per block (through the SAME GGMLDequantize block
    // functions the scalar path uses, so the reconstruction is identical) and
    // dotted with 8-wide FMA. Block order is ascending and each (row, token)
    // accumulates in one float register chain, so seqLen==1 and seqLen>1 share
    // one code path and out[s*rows + j] is the only layout.
    //
    // AMX is not applicable to these types: AMX is an int8/BF16 tile engine, so
    // a 4-bit/2-bit code with a per-block UE4M3/fp16 scale must first be
    // expanded to int8 and the scale applied separately -- which is exactly
    // this dequant + FMA, plus tile setup cost. See the AVX-512 twin
    // (SIMDMatMulVecAVX512.cpp) for the full note.
    namespace {

        inline float dotBlockFMA_AVX2(const float *w, const float *x, uint32_t n) {
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            uint32_t i = 0;
            for (; i + 32u <= n; i += 32u) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 0u),
                                     _mm256_loadu_ps(x + i + 0u), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8u),
                                     _mm256_loadu_ps(x + i + 8u), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16u),
                                     _mm256_loadu_ps(x + i + 16u), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24u),
                                     _mm256_loadu_ps(x + i + 24u), a3);
            }
            for (; i + 8u <= n; i += 8u) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),
                                     _mm256_loadu_ps(x + i), a0);
            }
            __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1),
                                     _mm256_add_ps(a2, a3));
            __m128 lo = _mm256_castps256_ps128(s);
            __m128 hi = _mm256_extractf128_ps(s, 1);
            __m128 t = _mm_add_ps(lo, hi);
            t = _mm_hadd_ps(t, t);
            t = _mm_hadd_ps(t, t);
            float sum = _mm_cvtss_f32(t);
            // Partial last block only (cols not a multiple of the block size).
            for (; i < n; ++i) {
                sum += w[i] * x[i];
            }
            return sum;
        }

        // QK = elements per block, BLOCK_BYTES = storage per block. blockFn is
        // one of GGMLDequantize::dequantize{NVFP4,Q2_0}Block.
        template<uint32_t QK, uint32_t BLOCK_BYTES>
        void matMulVecBatchBlocks_AVX2(const uint8_t *W, const float *X,
                                       uint32_t seqLen, uint32_t rows,
                                       uint32_t cols, float *out,
                                       void (*blockFn)(const uint8_t *, float *)) {
            if (seqLen == 0 || rows == 0 || cols == 0) {
                return;
            }
            const uint32_t blocksPerRow = (cols + QK - 1) / QK;
            const uint64_t rowStride =
                    static_cast<uint64_t>(blocksPerRow) * BLOCK_BYTES;

            // One row at a time (streaming: the hardware prefetcher sees the
            // whole packed row), parallel over rows. Each thread keeps seqLen
            // accumulators and decodes each weight block once, reusing it for
            // every token.
            ThreadPool::current().parallelForSlab(0, rows, [&](uint32_t row) {
                static thread_local std::vector<float> acc;
                acc.assign(seqLen, 0.0f);

                const uint8_t *rp = W + static_cast<uint64_t>(row) * rowStride;
                float blockOut[QK];
                for (uint32_t b = 0; b < blocksPerRow; ++b) {
                    if (b + 2u < blocksPerRow) {
                        _mm_prefetch(
                                reinterpret_cast<const char *>(
                                        rp + static_cast<uint64_t>(b + 2u) *
                                                     BLOCK_BYTES),
                                _MM_HINT_T0);
                    }
                    const uint8_t *blockData =
                            rp + static_cast<uint64_t>(b) * BLOCK_BYTES;
                    blockFn(blockData, blockOut);

                    const uint32_t start = b * QK;
                    const uint32_t n = std::min(QK, cols - start);
                    for (uint32_t s = 0; s < seqLen; ++s) {
                        acc[s] += dotBlockFMA_AVX2(
                                blockOut,
                                X + static_cast<uint64_t>(s) * cols + start,
                                n);
                    }
                }
                for (uint32_t s = 0; s < seqLen; ++s) {
                    out[static_cast<uint64_t>(s) * rows + row] = acc[s];
                }
            });
        }

    }// namespace

    void matMulVecBatchNVFP4_AVX2(const uint8_t *W_nvfp4, const float *X,
                                  uint32_t seqLen, uint32_t rows,
                                  uint32_t cols, float *out) {
        matMulVecBatchBlocks_AVX2<tinycoder::GGMLDequantize::QK_NVFP4,
                                  tinycoder::GGMLDequantize::NVFP4_BLOCK_BYTES>(
                W_nvfp4, X, seqLen, rows, cols, out,
                tinycoder::GGMLDequantize::dequantizeNVFP4Block);
    }

    void matMulVecBatchQ2_0_AVX2(const uint8_t *W_q2_0, const float *X,
                                 uint32_t seqLen, uint32_t rows,
                                 uint32_t cols, float *out) {
        matMulVecBatchBlocks_AVX2<tinycoder::GGMLDequantize::QK_Q2_0,
                                  tinycoder::GGMLDequantize::Q2_0_BLOCK_BYTES>(
                W_q2_0, X, seqLen, rows, cols, out,
                tinycoder::GGMLDequantize::dequantizeQ2_0Block);
    }

    // ---- AVX2 batch GEMM for the remaining 256-weight i-quants ----
    // The IQ2/IQ3 family (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) previously had
    // no batch kernel: every expert matvec went through the scalar fused-dot
    // loop at ~0.08 GFLOP/s (measured 64 ms for one 2304-row expert slice),
    // which made a whole token 9-11 s. Decode one 256-weight block through the
    // same GGMLDequantize function the scalar path uses, then four 8-wide FMA
    // chains: identical reconstruction, ~30x faster.
    template<uint32_t BLOCK_BYTES>
    void matMulVecBatchDequant256_AVX2(const uint8_t *W, const float *X,
                                       uint32_t seqLen, uint32_t rows,
                                       uint32_t cols, float *out,
                                       uint32_t type) {
        if (seqLen == 0 || rows == 0 || cols == 0) return;
        constexpr uint32_t QK = 256;
        const uint32_t blocksPerRow = (cols + QK - 1) / QK;
        const uint64_t rowStride =
                static_cast<uint64_t>(blocksPerRow) * BLOCK_BYTES;
        ThreadPool::current().parallelForSlab(0, rows, [&](uint32_t row) {
            static thread_local std::vector<float> acc;
            acc.assign(seqLen, 0.0f);
            const uint8_t *rp = W + static_cast<uint64_t>(row) * rowStride;
            float blockOut[QK];
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                const uint8_t *blockData =
                        rp + static_cast<uint64_t>(b) * BLOCK_BYTES;
                tinycoder::GGMLDequantize::dequantizeBlock(type, blockData,
                                                           blockOut, QK);
                const uint32_t startIdx = b * QK;
                const uint32_t n = std::min(QK, cols - startIdx);
                for (uint32_t s = 0; s < seqLen; ++s) {
                    acc[s] += dotBlockFMA_AVX2(
                            blockOut,
                            X + static_cast<uint64_t>(s) * cols + startIdx, n);
                }
            }
            for (uint32_t s = 0; s < seqLen; ++s) {
                out[static_cast<uint64_t>(s) * rows + row] = acc[s];
            }
        });
    }

    bool matMulVecBatchIQGeneric_SIMD(uint32_t type, const uint8_t *data,
                                      const float *x, uint32_t seqLen,
                                      uint32_t rows, uint32_t cols, float *out) {
#if defined(__AVX2__) && defined(__FMA__)
        if (cols == 0 || (cols & 255) != 0) return false;
        switch (type) {
            case tinycoder::GGML_TYPE_IQ2_XXS:
                matMulVecBatchDequant256_AVX2<66>(data, x, seqLen, rows, cols,
                                                  out, type);
                return true;
            case tinycoder::GGML_TYPE_IQ2_XS:
                matMulVecBatchDequant256_AVX2<74>(data, x, seqLen, rows, cols,
                                                  out, type);
                return true;
            case tinycoder::GGML_TYPE_IQ2_S:
                matMulVecBatchDequant256_AVX2<82>(data, x, seqLen, rows, cols,
                                                  out, type);
                return true;
            case tinycoder::GGML_TYPE_IQ3_XXS:
                matMulVecBatchDequant256_AVX2<98>(data, x, seqLen, rows, cols,
                                                  out, type);
                return true;
            case tinycoder::GGML_TYPE_IQ3_S:
                matMulVecBatchDequant256_AVX2<110>(data, x, seqLen, rows, cols,
                                                   out, type);
                return true;
            default:
                return false;
        }
#else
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

    // ---- AVX2 batch GEMM for IQ1_S (1.5625 bpw, 256-weight blocks) ----
    // Same structure as the NVFP4/Q2_0 kernels above: each 50-byte block is
    // decoded by GGMLDequantize::dequantizeIQ1_SBlock (the same function the
    // scalar path uses) and dotted with 8-wide FMA, one accumulator per token
    // per row. Every 8-weight grid lookup is a table gather in the dequant, so
    // the kernel is dequant-bound; there is no integer-tile shortcut.
    //
    // AMX does not help for the same reason as the 4-bit types, and more so:
    // the 1-bit grid values are {-1,0,+1} plus a per-group 0.125 delta, so an
    // AMX int8 tile would still need the fp32 reconstruct-and-scale pass that
    // dominates here.
    void matMulVecBatchIQ1S_AVX2(const uint8_t *W_iq1s, const float *X,
                                 uint32_t seqLen, uint32_t rows,
                                 uint32_t cols, float *out) {
        matMulVecBatchBlocks_AVX2<tinycoder::GGMLDequantize::QK_IQ1,
                                  tinycoder::GGMLDequantize::IQ1_S_BLOCK_BYTES>(
                W_iq1s, X, seqLen, rows, cols, out,
                tinycoder::GGMLDequantize::dequantizeIQ1_SBlock);
    }


}// namespace tinycoder::simd
#endif// __AVX2__ && __FMA__
