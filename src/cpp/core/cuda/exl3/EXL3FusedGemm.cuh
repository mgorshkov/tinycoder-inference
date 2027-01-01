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

// Fused prefill GEMM: the WMMA kernel and the native HMMA stage.
#pragma once

template<int WARPS, int NT, int KC, bool DECODE_FIRST, int MLOOP = 1>
__global__ void gemmFusedRawT(const uint16_t *__restrict__ packed, uint32_t K,
                              int codebook, uint32_t tilesN, uint32_t tileU16,
                              const __half *__restrict__ A, float *__restrict__ C,
                              uint32_t m, uint32_t k, uint32_t n,
                              uint32_t dbgMode) {
    using namespace nvcuda;
    static const int kNativeLane[16] = {0, 1, 2, 3, 8, 9, 10, 11,
                                        16, 17, 18, 19, 24, 25, 26, 27};
    using AFrag = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                                 wmma::row_major>;
    constexpr int kTilesPerPass = WARPS * 2;// two half-warps per warp
    constexpr int kDecodePasses = (NT * KC + kTilesPerPass - 1) / kTilesPerPass;
    // One shared buffer, two uses: the double-buffered B staging tiles
    // during the k-loop, then (the loop is over and a barrier has passed)
    // the per-warp fp32 epilogue tile.  Sharing them keeps the block at
    // 16 KB for the default shape, which is what allows 4 resident blocks
    // per SM (a separate epilogue array cost a whole extra residency slot).
    constexpr int kBBytes = 2 * NT * KC * 16 * 16 * 2;
    constexpr int kCBytes = WARPS * 16 * 16 * 4;
    constexpr int kSmemBytes = kBBytes > kCBytes ? kBBytes : kCBytes;
    __shared__ __align__(16) unsigned char smemRaw[kSmemBytes];
    __half *const bT = reinterpret_cast<__half *>(smemRaw);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int vl = kNativeLane[lane & 15u];
    const uint32_t hw = lane >> 4;       // 0/1: which tile this half decodes
    const uint32_t nt0 = blockIdx.x * NT;// first n-tile of this block
    const uint32_t mBase = (blockIdx.y * WARPS * MLOOP) * 16u;
    const uint32_t m0 = mBase + warp * 16u;// first strip (MLOOP == 1 path)
    const uint32_t kTiles = k / 16u;
    const int nChunks = static_cast<int>((kTiles + KC - 1) / KC);
    const __half *aRow = A + static_cast<size_t>(m0) * k;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MLOOP][NT];
#pragma unroll
    for (int ml = 0; ml < MLOOP; ++ml)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) wmma::fill_fragment(acc[ml][nt], 0.0f);

    // Decode one k-chunk of NT*KC tiles into bT[buf].
    auto decodeChunk = [&](int chunk, int buf) {
        if ((dbgMode & 1u) != 0u) return;
        const uint32_t kc = static_cast<uint32_t>(chunk) * KC;
#pragma unroll
        for (int p = 0; p < kDecodePasses; ++p) {
            const int t = p * kTilesPerPass + static_cast<int>(warp) * 2 +
                          static_cast<int>(hw);
            const int nt = t % NT;
            const int kk = t / NT;
            const uint32_t kt = kc + static_cast<uint32_t>(kk);
            const uint32_t ni = nt0 + static_cast<uint32_t>(nt);
            if (nt < NT && kk < KC && kt < kTiles && ni < tilesN) {
                const uint32_t tile = kt * tilesN + ni;
                const uint32_t *pp = reinterpret_cast<const uint32_t *>(
                        packed + static_cast<size_t>(tile) * tileU16);
                float f[8], nn[8];
                exl3LaneFragNative(pp, K, codebook, vl, f);
                exl3LaneFragNative(pp, K, codebook, vl + 4, nn);
                const int r0 = (vl % 4) * 2, c0 = vl / 8, c1 = c0 + 4;
                const int rows[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
                __half *b = bT + (((buf * NT) + nt) * KC + kk) * 256;
                for (int i = 0; i < 4; ++i) {
                    __half *row = b + rows[i] * 16;
                    reinterpret_cast<__half2 *>(row)[c0] =
                            __floats2half2_rn(f[i], nn[i]);
                    reinterpret_cast<__half2 *>(row)[c1] =
                            __floats2half2_rn(f[4 + i], nn[4 + i]);
                }
            }
        }
    };
    auto loadA = [&](int chunk, AFrag(&aF)[KC]) {
        if (MLOOP > 1) return;// MLOOP>1 loads A per strip inside mmaChunk
        if (m0 >= m || (dbgMode & 4u) != 0u) return;
        const uint32_t kc = static_cast<uint32_t>(chunk) * KC;
#pragma unroll
        for (int kk = 0; kk < KC; ++kk) {
            if (kc + static_cast<uint32_t>(kk) < kTiles)
                wmma::load_matrix_sync(aF[kk], aRow + kc * 16u + kk * 16u, k);
        }
    };
    auto mmaChunk = [&](int chunk, AFrag(&aF)[KC], int buf) {
        if ((dbgMode & 2u) != 0u) return;
        const uint32_t kc = static_cast<uint32_t>(chunk) * KC;
#pragma unroll
        for (int ml = 0; ml < MLOOP; ++ml) {
            const uint32_t strip = mBase + (ml * WARPS + warp) * 16u;
            if (strip >= m) continue;
            AFrag aLocal[KC];
            const __half *row = A + static_cast<size_t>(strip) * k;
            if (MLOOP > 1) {
#pragma unroll
                for (int kk = 0; kk < KC; ++kk)
                    if (kc + static_cast<uint32_t>(kk) < kTiles)
                        wmma::load_matrix_sync(aLocal[kk], row + kc * 16u + kk * 16u, k);
            }
#pragma unroll
            for (int kk = 0; kk < KC; ++kk) {
                if (kc + static_cast<uint32_t>(kk) >= kTiles) break;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                                   wmma::row_major>
                            bF;
                    wmma::load_matrix_sync(
                            bF, bT + (((buf * NT) + nt) * KC + kk) * 256, 16);
                    const AFrag &aUse = (MLOOP > 1) ? aLocal[kk] : aF[kk];
                    wmma::mma_sync(acc[ml][nt], aUse, bF, acc[ml][nt]);
                }
            }
        }
    };

    AFrag aF[2][KC];
    decodeChunk(0, 0);
    loadA(0, aF[0]);
    __syncthreads();
    for (int c = 0; c < nChunks; ++c) {
        const int b = c & 1, nb = b ^ 1;
        const bool more = (c + 1) < nChunks;
        if (DECODE_FIRST) {
            // Decode the next chunk first: its ALU work then interleaves with
            // this chunk's MMAs across warps instead of stalling in lockstep.
            if (more) decodeChunk(c + 1, nb);
            if (more) loadA(c + 1, aF[nb]);
            mmaChunk(c, aF[b], b);
        } else {
            loadA(c + 1, aF[nb]);
            mmaChunk(c, aF[b], b);
            if (more) decodeChunk(c + 1, nb);
        }
        __syncthreads();
    }
#pragma unroll
    for (int ml = 0; ml < MLOOP; ++ml) {
        const uint32_t strip = mBase + (ml * WARPS + warp) * 16u;
        if (strip >= m) continue;
        const uint32_t rows = (m - strip < 16u) ? (m - strip) : 16u;
        for (int nt = 0; nt < NT; ++nt) {
            const uint32_t ni = nt0 + static_cast<uint32_t>(nt);
            if (ni >= tilesN) break;
            float *cTw = reinterpret_cast<float *>(smemRaw) + warp * 256;
            wmma::store_matrix_sync(cTw, acc[ml][nt], 16, wmma::mem_row_major);
            __syncwarp();
            if (lane < 16u && lane < rows) {
                const float *src = cTw + lane * 16u;
                float *dst = C + static_cast<size_t>(strip + lane) * n + ni * 16u;
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    const float4 *s4 = reinterpret_cast<const float4 *>(src);
                    float4 *d4 = reinterpret_cast<float4 *>(dst);
#pragma unroll
                    for (int q = 0; q < 4; ++q) d4[q] = s4[q];
                } else {
                    for (int c = 0; c < 16; ++c) dst[c] = src[c];
                }
            }
            __syncwarp();
        }
    }
}

// ---- Native HMMA stage: mma.sync.m16n8k8 driven by ldmatrix ----
// Replaces the wmma::m16n16k16 stage above (spec docs/specs/
// exl3-hmma-fused-gemm.md).  decodeChunk is byte-identical to the wmma
// kernel's, so the trellis decode, the tile layout and the double buffer
// are unchanged; only the MMA stage and the epilogue differ.
//
// NOTE on the instruction: the spec asks for m16n8k16, which ptxas
// rejects here ("Feature '.m16n8k16' requires .target sm_80 or higher")
// -- Turing's widest fp16 tensor-core shape is HMMA.1688, i.e.
// mma.sync.aligned.m16n8k8.  That is also exactly what
// wmma::m16n16k16 decomposes into (2 n-halves x 2 k-halves = 4 HMMA per
// wmma::mma_sync), so this kernel issues the same tensor instructions as
// the wmma version but schedules them, and their operand loads, by hand.
//
// A 16x8 fp16 B fragment is ONE .b32 per lane:
//   b0,b1 -> rows 2*(t%4)+{0,1}, col t/4          (rows = k, col = n)
// decodeChunk stages the tile as [k][n] with n contiguous, i.e. the exact
// transpose of that, so fragments come from `ldmatrix.x4.trans` on the
// staging buffer.  One x4.trans yields all four B fragments of a k-tile:
//   r0 = (k 0..7,   n 0..7)   r1 = (k 8..15, n 0..7)
//   r2 = (k 0..7,   n 8..15)  r3 = (k 8..15, n 8..15)
// i.e. the two n-halves of an m16n16 output and both k-halves, from one
// instruction and with no per-fragment address arithmetic.
//
// A 16x8 fp16 A fragment is 2 x .b32: a0,a1 = row t/4, cols 2*(t%4)+{0,1};
// a2,a3 = row t/4+8.  For a 16-k chunk that is 4 x .b32 per lane:
// rows t/4, t/4+8 x cols 2*(t%4)+{0,1} and +8.  A does not have to go
// through shared memory: the four 4-byte loads per lane land on 16 whole
// 32-byte rows per warp, so every sector fetched is fully consumed.
// AREAD=1 stages those rows through shared memory and uses
// ldmatrix.x4.b16 instead, for A/B comparison only.
//
// Register budget (spec section 7: <= 64 accumulator regs): the
// accumulators are MLOOP*NT*2 m16n8 tiles x 4 regs, so every shape
// instantiated below is 32 or 64.
// Called directly below on sm_75 and only through hmma16816's sm_75
// fallback on sm_80+, which is why it is unreferenced in an sm_86 pass.
[[maybe_unused]]
__device__ __forceinline__ void hmma1688(float *d, const uint32_t *a, uint32_t b) {
    asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(b));
}
// sm_80+ native width: one m16n8k16 per 16x8x16 tile instead of two
// m16n8k8.  On Ampere the k16 instruction issues at the same rate as
// k8 (the hardware's FP16 tensor op is 16 wide), so this doubles the
// tensor-core throughput of the fused kernel.  Fragment layouts are
// the k8 pair concatenated: A = {a0..a3} is the four .b32 already
// loaded by loadA, B = {b0,b1} the two k-halves of the staged tile.
__device__ __forceinline__ void hmma16816(float *d, const uint32_t *a,
                                          uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0),
              "r"(b1));
#else
    hmma1688(d, a, b0);
    hmma1688(d, a + 2, b1);
#endif
}
// fp16-accumulate twin of hmma1688: 2x the tensor-core rate on consumer
// Turing (sm_75), where fp32-acc HMMA runs at half rate.  The D/C operand
// is 2 x .b32 (d0,d1 = row t/4; d2,d3 = row t/4+8), half the registers of
// the fp32 form.  Precision is protected by folding into the fp32
// accumulators once per k-chunk, exactly as exllamav3 does
// (EXL3_GEMM_H_ACC in exl3_gemm_inner.cuh, which is guarded to sm_86 and
// reports ~1% of output RMS error at k=4096 -- below quantization noise).
__device__ __forceinline__ void hmma1688H(uint32_t *d, const uint32_t *a, uint32_t b) {
    asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
            "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
            : "+r"(d[0]), "+r"(d[1])
            : "r"(a[0]), "r"(a[1]), "r"(b));
}
__device__ __forceinline__ void ldmX4(uint32_t *r, const void *p) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
__device__ __forceinline__ void ldmX4Trans(uint32_t *r, const void *p) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}

// FULL: the host has verified that m covers every m-strip of the block
// exactly, that n is a whole multiple of the block's column span and
// that k is a whole number of KC chunks.  Every inner-loop guard then
// disappears, which is what lets ptxas hoist the ldmatrix loads and
// software-pipeline the mma stream instead of branching around each
// group (the guarded and unguarded variants are both kept: the parity
// harness runs seqLen=16, which is not a whole block).
template<int WARPS, int MLOOP, int NT, int KC, bool DECODE_FIRST, int AREAD,
         bool FULL, bool HACC = false>
__launch_bounds__(WARPS * 32, 2) __global__ void gemmFusedHmmaT(const uint16_t *__restrict__ packed, uint32_t K,
                                                                int codebook, uint32_t tilesN, uint32_t tileU16,
                                                                const __half *__restrict__ A, float *__restrict__ C,
                                                                uint32_t m, uint32_t k, uint32_t n,
                                                                uint32_t dbgMode) {
    static const int kNativeLane[16] = {0, 1, 2, 3, 8, 9, 10, 11,
                                        16, 17, 18, 19, 24, 25, 26, 27};
    constexpr int kTilesPerPass = WARPS * 2;
    constexpr int kDecodePasses = (NT * KC + kTilesPerPass - 1) / kTilesPerPass;
    constexpr int kRowsPerWarp = MLOOP * 16;
    // bT: the double-buffered decoded B tiles ([k][n], pitch 16 halfs).
    // aS: optional A staging, warp-local and per k-tile; each warp owns
    // kRowsPerWarp rows of 16 halfs = 32 bytes each.
    // bT rows use a 24-half (48 B) pitch instead of 16 halfs: 32 B rows
    // alias the same shared-memory banks for rows 4 apart, which made
    // every ldmatrix.x4.trans a 2-way conflict; 48 B spreads each
    // 8-row ldmatrix tile over all 32 banks.
    constexpr int kBTPitch = 24;
    __shared__ __align__(16) __half bT[2 * NT * KC * 16 * kBTPitch];
    __shared__ __align__(16) __half aS[AREAD != 0 ? WARPS * kRowsPerWarp * 16 : 1];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int vl = kNativeLane[lane & 15u];
    const uint32_t hw = lane >> 4;
    const uint32_t nt0 = blockIdx.x * NT;
    const uint32_t mBase = (blockIdx.y * WARPS * MLOOP) * 16u;
    const uint32_t kTiles = k / 16u;
    const int nChunks = static_cast<int>((kTiles + KC - 1) / KC);
    // A fragment mapping: row t/4 and t/4+8, cols 2*(t%4)+{0,8}.
    const uint32_t ar = lane >> 2;
    const uint32_t ac = (lane & 3u) * 2u;
    const __half *aStrip[MLOOP];// row (strip + t/4), col 0
    bool stripOk[MLOOP];
#pragma unroll
    for (int ml = 0; ml < MLOOP; ++ml) {
        const uint32_t s = mBase + (ml * WARPS + warp) * 16u;
        stripOk[ml] = FULL || s < m;
        aStrip[ml] = A + static_cast<size_t>(s + ar) * k;
    }
    float acc[MLOOP][NT][2][4];
    // HACC: fp16 partials, folded into acc once per k-chunk (see hmma1688H).
    uint32_t accH[MLOOP][NT][2][2];
#pragma unroll
    for (int ml = 0; ml < MLOOP; ++ml)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[ml][nt][h][q] = 0.0f;
#pragma unroll
                for (int q = 0; q < 2; ++q) accH[ml][nt][h][q] = 0u;
            }

    // ---- decode one k-chunk of NT*KC tiles into bT[buf] ----
    // Identical to gemmFusedRawT's decodeChunk (validated bit-exact).
    auto decodeChunk = [&](int chunk, int buf) {
        if ((dbgMode & 1u) != 0u) return;
        const uint32_t kc = static_cast<uint32_t>(chunk) * KC;
#pragma unroll
        for (int p = 0; p < kDecodePasses; ++p) {
            const int t = p * kTilesPerPass + static_cast<int>(warp) * 2 +
                          static_cast<int>(hw);
            const int nt = t % NT;
            const int kk = t / NT;
            const uint32_t kt = kc + static_cast<uint32_t>(kk);
            const uint32_t ni = nt0 + static_cast<uint32_t>(nt);
            if (nt < NT && kk < KC && kt < kTiles && ni < tilesN) {
                const uint32_t tile = kt * tilesN + ni;
                const uint32_t *pp = reinterpret_cast<const uint32_t *>(
                        packed + static_cast<size_t>(tile) * tileU16);
                float f[8], nn[8];
                if (codebook == 2) {
                    exl3LaneFragNativeT<2>(pp, K, vl, f);
                    exl3LaneFragNativeT<2>(pp, K, vl + 4, nn);
                } else {
                    exl3LaneFragNative(pp, K, codebook, vl, f);
                    exl3LaneFragNative(pp, K, codebook, vl + 4, nn);
                }
                const int r0 = (vl % 4) * 2, c0 = vl / 8, c1 = c0 + 4;
                const int rows[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
                __half *b = bT + (((buf * NT) + nt) * KC + kk) * (16 * kBTPitch);
                for (int i = 0; i < 4; ++i) {
                    __half *row = b + rows[i] * kBTPitch;
                    reinterpret_cast<__half2 *>(row)[c0] =
                            __floats2half2_rn(f[i], nn[i]);
                    reinterpret_cast<__half2 *>(row)[c1] =
                            __floats2half2_rn(f[4 + i], nn[4 + i]);
                }
            }
        }
    };

    // ---- A fragments for one k-tile (16 k values) ----
    auto loadA = [&](uint32_t kbase, uint32_t (&af)[MLOOP][4]) {
        if (AREAD == 0) {
#pragma unroll
            for (int ml = 0; ml < MLOOP; ++ml) {
                const __half *p = aStrip[ml] + kbase + ac;
#pragma unroll
                for (int q = 0; q < 4; ++q) af[ml][q] = 0u;
                if (FULL || stripOk[ml]) {
                    af[ml][0] = ldPersist32(
                            reinterpret_cast<const uint32_t *>(p));
                    af[ml][1] = ldPersist32(reinterpret_cast<const uint32_t *>(
                            p + static_cast<size_t>(8u) * k));
                    af[ml][2] = ldPersist32(
                            reinterpret_cast<const uint32_t *>(p + 8u));
                    af[ml][3] = ldPersist32(reinterpret_cast<const uint32_t *>(
                            p + static_cast<size_t>(8u) * k + 8u));
                }
            }
            return;
        }
        // AREAD == 1: coalesced 32-byte-row copy into this warp's staging
        // area, then ldmatrix.x4.b16 per strip.
        __half *w = aS + warp * (kRowsPerWarp * 16);
        const uint32_t row = lane >> 1;          // 0..15
        const uint32_t half16 = (lane & 1u) * 8u;// 16-byte half of the row
#pragma unroll
        for (int ml = 0; ml < MLOOP; ++ml) {
            const uint32_t s = mBase + (ml * WARPS + warp) * 16u;
            __half *dst = w + (ml * 16u + row) * 16u + half16;
            if (FULL || s + row < m) {
                const float4 v = *reinterpret_cast<const float4 *>(
                        A + static_cast<size_t>(s + row) * k + kbase + half16);
                *reinterpret_cast<float4 *>(dst) = v;
            }
        }
        __syncwarp();
#pragma unroll
        for (int ml = 0; ml < MLOOP; ++ml)
            ldmX4(af[ml], w + ((ml * 16u) + (lane & 15u)) * 16u + (lane >> 4) * 8u);
    };

    // ---- MMA stage for one k-chunk ----
    auto mmaChunk = [&](int chunk, int buf) {
        if ((dbgMode & 2u) != 0u) return;
        const uint32_t kc = static_cast<uint32_t>(chunk) * KC;
        uint32_t af[2][MLOOP][4];
        loadA(kc * 16u, af[0]);
#pragma unroll
        for (int kk = 0; kk < KC; ++kk) {
            if constexpr (!FULL) {
                if (kc + static_cast<uint32_t>(kk) >= kTiles) break;
            }
            const int cur = kk & 1;
            // A for the next k-tile is fetched while this tile's MMAs
            // drain: the global-load latency never sits in front of an
            // MMA (the wmma kernel's biggest stall).
            if (kk + 1 < KC) loadA(kc * 16u + (uint32_t) (kk + 1) * 16u, af[cur ^ 1]);
            uint32_t bf[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if constexpr (!FULL) {
                    if (nt0 + static_cast<uint32_t>(nt) >= tilesN) break;
                }
                ldmX4Trans(bf[nt],
                           bT + (((buf * NT) + nt) * KC + kk) * (16 * kBTPitch) +
                                   (lane & 15u) * kBTPitch + (lane >> 4) * 8u);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if constexpr (!FULL) {
                    if (nt0 + static_cast<uint32_t>(nt) >= tilesN) break;
                }
#pragma unroll
                for (int ml = 0; ml < MLOOP; ++ml) {
                    if (!stripOk[ml]) continue;
                    const uint32_t *ap = af[cur][ml];
                    if constexpr (HACC) {
                        hmma1688H(accH[ml][nt][0], ap + 0, bf[nt][0]);
                        hmma1688H(accH[ml][nt][0], ap + 2, bf[nt][1]);
                        hmma1688H(accH[ml][nt][1], ap + 0, bf[nt][2]);
                        hmma1688H(accH[ml][nt][1], ap + 2, bf[nt][3]);
                    } else {
                        hmma16816(acc[ml][nt][0], ap, bf[nt][0], bf[nt][1]);
                        hmma16816(acc[ml][nt][1], ap, bf[nt][2], bf[nt][3]);
                    }
                }
            }
        }
    };

    // HACC fold: once per k-chunk, fp16 partials -> fp32 masters.
    auto foldAcc = [&]() {
#pragma unroll
        for (int ml = 0; ml < MLOOP; ++ml)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 g0 = __half22float2(
                            *reinterpret_cast<const __half2 *>(&accH[ml][nt][h][0]));
                    const float2 g1 = __half22float2(
                            *reinterpret_cast<const __half2 *>(&accH[ml][nt][h][1]));
                    acc[ml][nt][h][0] += g0.x;
                    acc[ml][nt][h][1] += g0.y;
                    acc[ml][nt][h][2] += g1.x;
                    acc[ml][nt][h][3] += g1.y;
                    accH[ml][nt][h][0] = 0u;
                    accH[ml][nt][h][1] = 0u;
                }
    };
    decodeChunk(0, 0);
    __syncthreads();
    for (int c = 0; c < nChunks; ++c) {
        const int b = c & 1, nb = b ^ 1;
        const bool more = (c + 1) < nChunks;
        if (DECODE_FIRST) {
            if (more) decodeChunk(c + 1, nb);
            mmaChunk(c, b);
            if constexpr (HACC) foldAcc();
        } else {
            mmaChunk(c, b);
            if constexpr (HACC) foldAcc();
            if (more) decodeChunk(c + 1, nb);
        }
        __syncthreads();
    }

    // ---- epilogue: store straight from the accumulators ----
    // C/lane holds rows t/4, t/4+8 x cols 2*(t%4)+{0,1}, so a float2 per
    // row half writes the tile with no shared-memory bounce.  Rows past
    // m are masked, so a partial strip cannot write past y.
#pragma unroll
    for (int ml = 0; ml < MLOOP; ++ml) {
        if (!stripOk[ml]) continue;
        const uint32_t strip = mBase + (ml * WARPS + warp) * 16u;
        const uint32_t rows = FULL ? 16u
                                   : ((m - strip < 16u) ? (m - strip) : 16u);
        const uint32_t r0 = lane >> 2, r1 = r0 + 8u;
        const uint32_t cOff = (lane & 3u) * 2u;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint32_t ni = nt0 + static_cast<uint32_t>(nt);
            if constexpr (!FULL) {
                if (ni >= tilesN) break;
            }
            float *dst = C + static_cast<size_t>(strip + r0) * n +
                         ni * 16u + cOff;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t co = static_cast<uint32_t>(h) * 8u;
                if (r0 < rows)
                    *reinterpret_cast<float2 *>(dst + co) =
                            make_float2(acc[ml][nt][h][0], acc[ml][nt][h][1]);
                if (r1 < rows)
                    *reinterpret_cast<float2 *>(dst + co +
                                                static_cast<size_t>(8u) * n) =
                            make_float2(acc[ml][nt][h][2], acc[ml][nt][h][3]);
            }
        }
    }
}
