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

// Decode GEMV, fp32 accumulate: V2, V3 and K1.
#pragma once

// -------------------------------------------------------------------
// V2 decode GEMV (opt-in: TINYCODER_EXL3_GEMV=2).
//
// Three defects of exl3FusedMatVec are fixed here:
//  * all 32 lanes own distinct columns (V1 used `lane & 15`, so lanes
//    16-31 duplicated 0-15, and only 16 lanes ever decoded);
//  * the 128-point activation Hadamard is computed once per 128-k
//    chunk by the whole block into shared memory, not per warp;
//  * the trellis is read by consecutive lanes at consecutive word
//    addresses and redistributed with __shfl_sync, instead ofeach lane
//    gathering its own strided bit window.
//
// Block = 256 threads (8 warps).  A group of SPLIT warps owns one
// 16-column output tile and splits the k range between its warps;
// 8/SPLIT groups per block.  Within a 128-k chunk the 8 row-tiles are
// spread over the group's warps, and every one of them needs the whole
// transformed chunk, so the eight warps transform eight chunks in
// parallel into shared memory once per round and all of them consume
// it with a single barrier per round (no per-tile barriers at all).
//
// Lane role inside one 16x16 tile (same decomposition as
// exl3LaneFrag, so the decode is bit-identical to the V1 path):
//   rowpair = lane & 3, frag = (lane >> 2) & 1, colgroup = lane >> 3
//   rows = 2*rowpair + {0,1,8,9}; cols = 2*(colgroup + 4*frag) + {0,1}
// 32 lanes x 8 weights = 256 weights = one tile, one pass, no idle
// lanes.  The 4 lanes sharing a column pair are contiguous, so the
// partial sums reduce with two shfl_xor.
// -------------------------------------------------------------------
__device__ __forceinline__ int exl3RowOff(int i) {
    return (i & 1) + ((i & 2) ? 8 : 0);// 0,1,8,9
}

// 128-point FWHT of x[kb..kb+128) with the suh pre-scale, one warp,
// four values per lane.  Butterfly order is copied verbatim from
// exl3FusedMatVec so the transform stays numerically identical.
template<int CB>
__device__ __forceinline__ void exl3Fwht128(const float *__restrict__ x,
                                            const float *__restrict__ suh,
                                            uint32_t kb, int lane,
                                            float *__restrict__ out) {
    const uint32_t i0 = static_cast<uint32_t>(lane) * 4u;
    float v0 = x[kb + i0];
    float v1 = x[kb + i0 + 1u];
    float v2 = x[kb + i0 + 2u];
    float v3 = x[kb + i0 + 3u];
    if (suh) {
        v0 *= suh[kb + i0];
        v1 *= suh[kb + i0 + 1u];
        v2 *= suh[kb + i0 + 2u];
        v3 *= suh[kb + i0 + 3u];
    }
    {
        const float a = v0, b = v1;
        v0 = a + b;
        v1 = a - b;
        const float c = v2, d = v3;
        v2 = c + d;
        v3 = c - d;
    }
    {
        const float a = v0, b = v2;
        v0 = a + b;
        v2 = a - b;
        const float c = v1, d = v3;
        v1 = c + d;
        v3 = c - d;
    }
#pragma unroll
    for (int st = 0; st < 5; ++st) {
        const int bit = 1 << st;
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, bit);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, bit);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, bit);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, bit);
        if (lane & bit) {
            v0 = o0 - v0;
            v1 = o1 - v1;
            v2 = o2 - v2;
            v3 = o3 - v3;
        } else {
            v0 = v0 + o0;
            v1 = v1 + o1;
            v2 = v2 + o2;
            v3 = v3 + o3;
        }
    }
    float kScale = 0.08838834764831845f;// 1/sqrt(128)
    if constexpr (CB == 2) {
        // mul1 only: fold kInv into the transformed activation.
        kScale *= __half2float(__ushort_as_half(static_cast<uint16_t>(0x1eee)));
    }
    out[i0] = v0 * kScale;
    out[i0 + 1u] = v1 * kScale;
    out[i0 + 2u] = v2 * kScale;
    out[i0 + 3u] = v3 * kScale;
}

// Quantize one transformed 128-element activation chunk to int8
// byte-splats in shared memory.  mul1's codebook value is affine in
// the byte sum S of window*M, so with splat(a) = a in all four bytes
// dp4a(window*M, splat(a), acc) evaluates S*a exactly in int32; the
// remaining float conversion/FMA per weight disappears.  q is the
// chunk's max-abs scale; RESIDUAL adds a second int8 splat of the
// error (15-16 bit effective precision, matching the fp16 path).
__device__ __forceinline__ float exl3ChunkMax(const float *__restrict__ sx,
                                              int lane) {
    const int i0 = lane * 4;
    const float v[4] = {sx[i0], sx[i0 + 1], sx[i0 + 2], sx[i0 + 3]};
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    return m;
}

template<bool RESIDUAL>
__device__ __forceinline__ void exl3QuantizeChunkQ(
        const float *__restrict__ sx, uint32_t *__restrict__ sA,
        uint32_t *__restrict__ sA2, int lane, float q, float q2) {
    const int i0 = lane * 4;
    const float v[4] = {sx[i0], sx[i0 + 1], sx[i0 + 2], sx[i0 + 3]};
    const float invq = (q > 0.0f) ? (1.0f / q) : 0.0f;
    const float invq2 = (q2 > 0.0f) ? (1.0f / q2) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int a = __float2int_rn(v[j] * invq);
        a = a < -127 ? -127 : (a > 127 ? 127 : a);
        sA[i0 + j] = static_cast<uint32_t>(
                             static_cast<uint8_t>(static_cast<int8_t>(a))) *
                     0x01010101u;
        if constexpr (RESIDUAL) {
            const float r = v[j] - q * static_cast<float>(a);
            int b = __float2int_rn(r * invq2);
            b = b < -127 ? -127 : (b > 127 ? 127 : b);
            sA2[i0 + j] = static_cast<uint32_t>(
                                  static_cast<uint8_t>(static_cast<int8_t>(b))) *
                          0x01010101u;
        }
    }
}

template<bool RESIDUAL>
__device__ __forceinline__ void exl3QuantizeChunk(const float *__restrict__ sx,
                                                  uint32_t *__restrict__ sA,
                                                  uint32_t *__restrict__ sA2,
                                                  int lane, float &q, float &q2) {
    const float m = exl3ChunkMax(sx, lane);
    q = (m > 0.0f) ? m * (1.0f / 127.0f) : 0.0f;
    q2 = (RESIDUAL && m > 0.0f) ? q * (1.0f / 254.0f) : 0.0f;
    exl3QuantizeChunkQ<RESIDUAL>(sx, sA, sA2, lane, q, q2);
}

// Which two words of the tile a lane needs, and at what bit offset.
// Mirrors the per-lane 16-bit-window stream of exl3LaneFrag; depends
// only on the lane id, so it is hoisted out of the k loop.
__device__ __forceinline__ void exl3LaneWords(uint32_t K, int lane,
                                              uint32_t &loIdx,
                                              uint32_t &hiIdx,
                                              uint32_t &sh) {
    const uint32_t to = static_cast<uint32_t>(lane) * 8u;
    if (K == 1u) {
        const uint32_t i1 = to >> 5;
        loIdx = i1;
        hiIdx = (i1 + 7u) & 7u;
        sh = (~to) & 24u;
    } else if (K == 2u) {
        const uint32_t i1 = to >> 4;
        loIdx = i1;
        hiIdx = (i1 + 15u) & 15u;
        sh = ((~to) & 8u) << 1;
    } else {
        const int nw = static_cast<int>(8u * K);
        const int b1 = static_cast<int>(to + 257u) * 3;
        const int b2 = b1 + 21;
        const int i0 = (b1 - 16) / 32;
        const int i2 = (b2 - 1) / 32;
        loIdx = static_cast<uint32_t>(i2 % nw);
        hiIdx = static_cast<uint32_t>(i0 % nw);
        sh = static_cast<uint32_t>((i2 + 1) * 32 - b2);
    }
}

template<int CB, int SPLIT>
__global__ void exl3GemvV2(const uint16_t *__restrict__ trellis,
                           const float *__restrict__ suh,
                           uint32_t k, uint32_t K,
                           uint32_t tilesN, uint32_t tileU16,
                           const float *__restrict__ x,
                           float *__restrict__ z) {
    constexpr int GROUPS = 8 / SPLIT;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = warp / SPLIT;
    const int wi = warp % SPLIT;
    const uint32_t pair = blockIdx.x * GROUPS + static_cast<uint32_t>(group);
    const uint32_t nWords = 8u * K;
    const uint32_t nChunks = k >> 7;

    uint32_t loIdx, hiIdx, sh;
    exl3LaneWords(K, lane, loIdx, hiIdx, sh);
    const uint32_t rowOff = static_cast<uint32_t>(lane & 3) * 2u;
    // A frag's first four weights land on column B, the last four on
    // column B+8 (see exl3FusedMatVec's put(): f[4..7] go to c1*2 with
    // c1 = c0+4).  B covers 0..7 over (colgroup, frag).
    const int frag = (lane >> 2) & 1;
    const uint32_t colA = static_cast<uint32_t>(2 * (lane >> 3) + frag);

    __shared__ float sX[8][128];// eight transformed 128-k chunks
    __shared__ float sRed[GROUPS][SPLIT][16];

    float accA = 0.0f, accB = 0.0f;

    for (uint32_t c0 = 0; c0 < nChunks; c0 += 8u) {
        // Every warp transforms one chunk: all 256 threads cooperate,
        // each chunk is transformed exactly once per block.
        const uint32_t ch = c0 + static_cast<uint32_t>(warp);
        if (ch < nChunks) {
            exl3Fwht128<0>(x, suh, ch * 128u, lane, sX[warp]);
        }
        __syncthreads();
        uint32_t nC = nChunks - c0;
        if (nC > 8u) nC = 8u;
        for (uint32_t cc = 0; cc < nC; ++cc) {
            const float *xs = sX[cc];
            const uint32_t kt0 = (c0 + cc) * 8u;
            for (uint32_t t = static_cast<uint32_t>(wi); t < 8u;
                 t += SPLIT) {
                const size_t off =
                        (static_cast<size_t>(kt0 + t) * tilesN + pair) *
                        static_cast<size_t>(tileU16);
                const uint32_t *p32 =
                        reinterpret_cast<const uint32_t *>(trellis + off);
                // Consecutive lanes read consecutive words: 24 lanes
                // (K=3) cover one tile's 96 bytes as three sectors.
                uint32_t w = (static_cast<uint32_t>(lane) < nWords)
                                     ? p32[lane]
                                     : 0u;
                const uint32_t lo =
                        __shfl_sync(0xffffffffu, w, static_cast<int>(loIdx));
                const uint32_t hi =
                        __shfl_sync(0xffffffffu, w, static_cast<int>(hiIdx));
                const uint64_t m = (static_cast<uint64_t>(hi) << 32) | lo;
                const float *xsr = xs + t * 16u + rowOff;
                // Code i of the lane stream is w[i] = the window at
                // sh + K*(7-i): exl3LaneFrag's w[] runs from the last
                // code (w[7], lowest window) back to the first.
                uint32_t bp = sh + 7u * K;
                float aA = 0.0f, aB = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    // 16-bit window of the per-lane stream: same value
                    // as exl3LaneFrag's w[i] for every codebook.
                    // mul1 (CB == 2) is every tensor in the shipped checkpoints,
                    // so this fold is what actually runs on the decode path.
                    const uint32_t win = static_cast<uint32_t>((m >> bp) & 0xffffu);
                    const float f = (CB == 2) ? decodeMul1Fold(win) : decodeCode(win, CB);
                    bp -= K;
                    const float xv = xsr[exl3RowOff(i & 3)];
                    if (i < 4) {
                        aA = fmaf(f, xv, aA);
                    } else {
                        aB = fmaf(f, xv, aB);
                    }
                }
                accA += aA;
                accB += aB;
            }
        }
        __syncthreads();
    }

    // The four lanes sharing a column pair hold the four row groups.
    float sA = accA, sB = accB;
    sA += __shfl_xor_sync(0xffffffffu, sA, 1);
    sB += __shfl_xor_sync(0xffffffffu, sB, 1);
    sA += __shfl_xor_sync(0xffffffffu, sA, 2);
    sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    if ((lane & 3) == 0) {
        sRed[group][wi][colA] = sA;
        sRed[group][wi][colA + 8u] = sB;
    }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < GROUPS * 16) {
        const int g = tid >> 4;
        const int col = tid & 15;
        float sum = 0.0f;
#pragma unroll
        for (int q = 0; q < SPLIT; ++q) sum += sRed[g][q][col];
        z[(blockIdx.x * GROUPS + static_cast<uint32_t>(g)) * 16u +
          static_cast<uint32_t>(col)] = sum;
    }
}

// -------------------------------------------------------------------
// V3 decode GEMV: V2 with a deeper memory pipeline.
//
// V2 issues ONE trellis load per warp per k-chunk and then immediately
// consumes it, so a warp has a single request in flight and the two
// __shfl_sync calls between loads act as scheduling barriers: the
// compiler cannot overlap adjacent tiles' loads.  Instrumented on the
// 27B that shows up as a constant ~420 G weights/s across EVERY shape
// and every SPLIT, and as bandwidth that scales with bytes-per-tile
// (K=3 -> 128-200 GB/s, K=1 -> 46-58 GB/s) rather than with anything
// the kernel does differently: the limit is loads-in-flight, not DRAM.
//
// V3 gives each warp TT CONSECUTIVE output tiles and issues all
// 8/SPLIT x TT loads for the chunk BEFORE decoding any of them, so a
// warp keeps TT (or more) requests outstanding.  The per-column
// accumulation order is untouched (each tile still sees its k-chunk in
// the same order, the four-lane shuffle tree and the SPLIT reduction
// are unchanged), so the output stays bit-identical to V2.
// -------------------------------------------------------------------
template<int CB, int SPLIT, int TT, int KSPLIT = 1>
// 256 threads x 4 blocks needs <= 64 registers.  V3 sat at 67 (3 blocks,
// 24 of 48 warps) -- three registers away from a whole residency slot --
// and the K=1 kernel next to it has carried (256,4) since it was written.
__global__ __launch_bounds__(256, 3) void exl3GemvV3(const uint16_t *__restrict__ trellis,
                                                     const float *__restrict__ suh,
                                                     uint32_t k, uint32_t K,
                                                     uint32_t tilesN, uint32_t tileU16,
                                                     const float *__restrict__ x,
                                                     float *__restrict__ z) {
    constexpr int GROUPS = 8 / SPLIT;
    constexpr int KT = 8 / SPLIT;// k-tiles per warp per chunk
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = warp / SPLIT;
    const int wi = warp % SPLIT;
    const uint32_t pair0 =
            blockIdx.x * static_cast<uint32_t>(GROUPS * TT) +
            static_cast<uint32_t>(group * TT);
    const uint32_t nWords = 8u * K;
    const uint32_t nChunks = k >> 7;
    // See exl3GemvK1: same block-starvation fix, same order caveat.
    uint32_t cBase = 0, cEnd = nChunks;
    if constexpr (KSPLIT > 1) {
        const uint32_t per = (nChunks + static_cast<uint32_t>(KSPLIT) - 1u) /
                             static_cast<uint32_t>(KSPLIT);
        cBase = static_cast<uint32_t>(blockIdx.y) * per;
        cEnd = cBase + per;
        if (cEnd > nChunks) cEnd = nChunks;
        if (cBase >= cEnd) return;
    }
    const bool loads = (static_cast<uint32_t>(lane) < nWords);

    uint32_t loIdx, hiIdx, sh;
    exl3LaneWords(K, lane, loIdx, hiIdx, sh);
    const uint32_t rowOff = static_cast<uint32_t>(lane & 3) * 2u;
    const int frag = (lane >> 2) & 1;
    const uint32_t colA = static_cast<uint32_t>(2 * (lane >> 3) + frag);

    __shared__ float sX[8][128];
    __shared__ float sRed[GROUPS][SPLIT][TT * 16];
    __shared__ float sBias;

    float accA[TT], accB[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        accA[i] = 0.0f;
        accB[i] = 0.0f;
    }

    for (uint32_t c0 = cBase; c0 < cEnd; c0 += 8u) {
        const uint32_t ch = c0 + static_cast<uint32_t>(warp);
        if (ch < cEnd) {
            exl3Fwht128<CB>(x, suh, ch * 128u, lane, sX[warp]);
        }
        __syncthreads();
        uint32_t nC = cEnd - c0;
        if (nC > 8u) nC = 8u;
        // Double-buffered trellis loads: the next chunk's requests are
        // issued BEFORE this chunk is decoded, so the decode hides
        // their latency instead of stalling on it.  Without this the
        // kernel serialises load-latency and ALU work: with the decode
        // arithmetic removed it runs 2.15x faster (measured on the
        // 27B), i.e. the two halves never overlapped.
        uint32_t wc[KT][TT], wn[KT][TT];
#define EXL3_LOAD_CHUNK(dst, cc_)                                           \
    do {                                                                    \
        const uint32_t kt_ = (c0 + (cc_)) * 8u;                             \
        _Pragma("unroll") for (int kk = 0; kk < KT; ++kk) {                 \
            const uint32_t t_ = static_cast<uint32_t>(wi + kk * SPLIT);     \
            _Pragma("unroll") for (int tt = 0; tt < TT; ++tt) {             \
                const size_t off_ =                                         \
                        (static_cast<size_t>(kt_ + t_) * tilesN +           \
                         (pair0 + static_cast<uint32_t>(tt))) *             \
                        static_cast<size_t>(tileU16);                       \
                const uint32_t *p32_ =                                      \
                        reinterpret_cast<const uint32_t *>(trellis + off_); \
                dst[kk][tt] = loads ? p32_[lane] : 0u;                      \
            }                                                               \
        }                                                                   \
    } while (0)
        EXL3_LOAD_CHUNK(wc, 0u);
        for (uint32_t cc = 0; cc < nC; ++cc) {
            if (cc + 1u < nC) EXL3_LOAD_CHUNK(wn, cc + 1u);
            const float *xs = sX[cc];
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                const uint32_t t = static_cast<uint32_t>(wi + kk * SPLIT);
                const float *xsr = xs + t * 16u + rowOff;
#pragma unroll
                for (int tt = 0; tt < TT; ++tt) {
                    const uint32_t lo =
                            __shfl_sync(0xffffffffu, wc[kk][tt], static_cast<int>(loIdx));
                    const uint32_t hi =
                            __shfl_sync(0xffffffffu, wc[kk][tt], static_cast<int>(hiIdx));
                    const uint64_t m = (static_cast<uint64_t>(hi) << 32) | lo;
                    uint32_t bp = sh + 7u * K;
                    float aA = 0.0f, aB = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        // mul1 (CB == 2) is every tensor in the shipped checkpoints,
                        // so this fold is what actually runs on the decode path.
                        const uint32_t win = static_cast<uint32_t>((m >> bp) & 0xffffu);
                        const float f = (CB == 2) ? decodeMul1H(win) : decodeCode(win, CB);
                        bp -= K;
                        const float xv = xsr[exl3RowOff(i & 3)];
                        if (i < 4) {
                            aA = fmaf(f, xv, aA);
                        } else {
                            aB = fmaf(f, xv, aB);
                        }
                    }
                    accA[tt] += aA;
                    accB[tt] += aB;
                }
            }
#pragma unroll
            for (int kk = 0; kk < KT; ++kk)
#pragma unroll
                for (int tt = 0; tt < TT; ++tt) wc[kk][tt] = wn[kk][tt];
        }
#undef EXL3_LOAD_CHUNK
        __syncthreads();
    }

    if constexpr (CB == 2) {
        const float kBias =
                __half2float(__ushort_as_half(static_cast<uint16_t>(0xc931)));
        if (warp == 0) {
            float s = 0.0f;
            for (uint32_t ch = cBase + static_cast<uint32_t>(lane); ch < cEnd;
                 ch += 32u) {
                float xv = x[ch * 128u];
                if (suh) xv *= suh[ch * 128u];
                s += xv;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) sBias = kBias * 11.313708498984761f * s;
        }
    }
    const uint32_t laneGroup = static_cast<uint32_t>(lane & 3);
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float sA = accA[tt], sB = accB[tt];
        sA += __shfl_xor_sync(0xffffffffu, sA, 1);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1);
        sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        if (laneGroup == 0u) {
            sRed[group][wi][tt * 16 + static_cast<int>(colA)] = sA;
            sRed[group][wi][tt * 16 + static_cast<int>(colA) + 8] = sB;
        }
    }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < GROUPS * TT * 16) {
        const int g = tid / (TT * 16);
        const int rem = tid % (TT * 16);
        const int tt = rem >> 4;
        const int col = rem & 15;
        float sum = 0.0f;
#pragma unroll
        for (int q = 0; q < SPLIT; ++q) sum += sRed[g][q][tt * 16 + col];
        if constexpr (CB == 2) sum += sBias;
        const uint32_t pair =
                blockIdx.x * static_cast<uint32_t>(GROUPS * TT) +
                static_cast<uint32_t>(g * TT + tt);
        if constexpr (KSPLIT > 1) {
            z[static_cast<size_t>(blockIdx.y) * tilesN * 16u +
              pair * 16u + static_cast<uint32_t>(col)] = sum;
        } else {
            z[pair * 16u + static_cast<uint32_t>(col)] = sum;
        }
    }
}

// -------------------------------------------------------------------
// V4: the K=1 decode GEMV.
//
// A K=1 tile holds ONE BIT per weight, but a weight is NOT a two-valued
// symbol and the decode is NOT a LUT of two constants.  EXL3 is a
// TRELLIS codec: `decodeCode()` is fed a 16-bit WINDOW that spans the
// lane's code plus the fifteen codes that follow it, so one bit inserts
// itself into every overlapping window and a 1-bit tile decodes to
// hundreds of distinct values (measured: 214 in one real tile of
// blk.0.mlp.down_proj).  Reducing a window to its own bit and looking
// up decode(0)/decode(1) is exactly the "mask to the low K bits" error
// that was already falsified for K=3; here it produced 5120/5120 wrong
// output columns while every shipped gate stayed green, because no
// shipped gate runs a decode GEMV at all (see the K=1 probe below).
//
// What is actually specialised here, all of it bit-identical to the V3
// path (same per-accumulator FMA order, exact codebook arithmetic):
//
//  1. mul1 (cb=2) in 3 instructions per weight, the same three V3
//     spends per code minus the byte extraction: mul1's decode is
//     h2f(0x6400+S) * kInv + kBias with S = bytesum(window*M), and the
//     "+0x6400" is just a constant in dp4a's accumulator, so one IMAD +
//     one dp4a yield the half's bit pattern directly.  V3 gets there via
//     four scalar byte extracts and an FADD.  (Taking the I2F route
//     instead, i.e. (float)(1024+S), is also exact but runs on the
//     quarter-rate conversion pipe: measured 90 GB/s vs 118 GB/s.)
//  2. The load is one 128-byte warp transaction for TT=4 tiles
//     (2 x 64 B for TT=2, 1 x 32 B for TT=1) instead of TT separate
//     8-lane 32-byte requests.  Both of a lane's two words still have
//     to be shuffled in: the windows run past the code byte into the
//     word that owns the following codes, which is why the "hi word is
//     dead for K=1" claim was wrong too.
// -------------------------------------------------------------------
//
// One K=1 weight from its codebook window, bit-identical to
// decodeCode(window, CB).  The window is passed un-masked (shifted), so
// the mask lives here.
template<int CB>
__device__ __forceinline__ float decodeWindowK1(uint32_t shifted,
                                                float kInv, float kBias) {
    const uint32_t w = shifted & 0xffffu;
    if constexpr (CB == 2) {
        // Affine folds into the pre-scaled activation (see
        // decodeMul1H); the constant kBias term is added once per
        // output column from the block's sum of xh.
        (void) kInv;
        (void) kBias;
        return decodeMul1H(w);
    }
    return decodeCode(w, CB);
}

// KSPLIT: grid.y, the number of blocks that share one output tile by
// taking disjoint contiguous ranges of k chunks.  This exists because
// the k=17408, n=5120 down projection can field only 80 blocks with
// SPLIT=8/TT=4 (tilesN is 320 and TT trades blocks for request width
// one-for-one), i.e. 1.2 blocks per SM, and it is latency-limited:
// bytes in flight = blocks x 1 KB, so the rate tracks the block count
// (80 -> 90 GB/s, 272 -> 204, 544 -> 219 in exl3_gemv_probe).  A finer
// k split is the only way to add blocks without narrowing a block's
// 128 B warp request, and it keeps TT=4.
//
// KSPLIT > 1 gives up bit-identity with V3: the sum becomes
// sum_ks(sum_q p_q^ks) instead of sum_q(chain over all k).  It is
// deterministic (the partial index, not arrival order, fixes the
// order) and is checked against the double reference, not against
// V3's == 0.  Gate 2's +-2e-3 band licenses exactly this
// re-association; TINYCODER_EXL3_LT=0 keeps the old order.
template<int CB, int SPLIT, int TT, int DIAG = 0, int KSPLIT = 1>
__global__ __launch_bounds__(256, 3) void exl3GemvK1(const uint16_t *__restrict__ trellis,
                                                     const float *__restrict__ suh, uint32_t k,
                                                     uint32_t tilesN, uint32_t tileU16,
                                                     const float *__restrict__ x,
                                                     float *__restrict__ z) {
    constexpr int GROUPS = 8 / SPLIT;
    constexpr int KT = 8 / SPLIT;// k-tiles per warp per chunk
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = warp / SPLIT;
    const int wi = warp % SPLIT;
    const uint32_t pair0 =
            blockIdx.x * static_cast<uint32_t>(GROUPS * TT) +
            static_cast<uint32_t>(group * TT);
    const uint32_t nChunks = k >> 7;
    // This block's contiguous k-chunk range.  With KSPLIT == 1 the
    // arithmetic below is the old kernel exactly (base 0, end nChunks,
    // z stride 0).
    uint32_t cBase = 0, cEnd = nChunks;
    if constexpr (KSPLIT > 1) {
        const uint32_t per = (nChunks + static_cast<uint32_t>(KSPLIT) - 1u) /
                             static_cast<uint32_t>(KSPLIT);
        cBase = static_cast<uint32_t>(blockIdx.y) * per;
        cEnd = cBase + per;
        if (cEnd > nChunks) cEnd = nChunks;
        if (cBase >= cEnd) return;// whole block: no __syncthreads below
    }
    // The lane's eight code bits are bits 7..0 of the 32-bit window
    // b = fshift(word[i1], word[(i1+7)&7], sh) with i1 = lane>>2 and
    // sh = ~lane*8 & 24 -- exactly exl3LaneWords(K=1) +
    // exl3Fshift.  Both words are needed: b's upper bytes come from
    // the wrapped word, and the window of code 0 reaches 15 bits past
    // the code byte.
    const uint32_t byteShift = 8u * ((~static_cast<uint32_t>(lane)) & 3u);
    const uint32_t wordInTile = static_cast<uint32_t>(lane) >> 2;
    const uint32_t prevWordInTile = (wordInTile + 7u) & 7u;
    const uint32_t rowOff = static_cast<uint32_t>(lane & 3) * 2u;
    const int frag = (lane >> 2) & 1;
    const uint32_t colA = static_cast<uint32_t>(2 * (lane >> 3) + frag);

    __shared__ float sX[8][128];
    __shared__ float sRed[GROUPS][SPLIT][TT * 16];
    __shared__ float sBias;

    // mul1's two fp16 constants, as fp32 (exact: both are fp16
    // values, so no rounding happens here).
    constexpr uint16_t kInvHalf = 0x1eee; // 1774/2^18
    constexpr uint16_t kBiasHalf = 0xc931;// -1329/2^16
    const float kInv = __half2float(__ushort_as_half(kInvHalf));
    const float kBias = __half2float(__ushort_as_half(kBiasHalf));

    float accA[TT], accB[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        accA[i] = 0.0f;
        accB[i] = 0.0f;
    }

    // Whole-round software pipeline: a round of eight 128-value k
    // chunks is prefetched into registers, and the NEXT round's loads
    // are issued before the barrier that publishes this round's sX.
    // They do not depend on sX, so this is free, and it puts eight
    // 128 B warp loads (1 KB) in flight instead of one.  That matters
    // because with the decode ALU made cheap the K=1 shapes stopped
    // being instruction-bound and became LATENCY-bound: TT=4 beat
    // TT=2 beat TT=1 in the sweep (84.9 / 78.4 / 68.2 GB/s), which is
    // the signature of too few requests outstanding, not of DRAM.
    uint32_t wc[8][KT], wn[8][KT];
#define EXL3_LOAD_ROUND_K1(dst, base_)                                                     \
    _Pragma("unroll") for (int cc_ = 0; cc_ < 8; ++cc_) {                                  \
        if ((base_) + static_cast<uint32_t>(cc_) < cEnd) {                                 \
            _Pragma("unroll") for (int kk = 0; kk < KT; ++kk) {                            \
                const uint32_t t_ = static_cast<uint32_t>(wi + kk * SPLIT);                \
                const size_t off_ =                                                        \
                        (static_cast<size_t>(((base_) + static_cast<uint32_t>(cc_)) * 8u + \
                                             t_) *                                         \
                                 tilesN +                                                  \
                         pair0) *                                                          \
                        static_cast<size_t>(tileU16);                                      \
                const uint32_t *p32_ =                                                     \
                        reinterpret_cast<const uint32_t *>(trellis + off_);                \
                dst[cc_][kk] = (lane < 8 * TT) ? p32_[lane] : 0u;                          \
            }                                                                              \
        }                                                                                  \
    }                                                                                      \
    while (0)
    EXL3_LOAD_ROUND_K1(wc, cBase);
    for (uint32_t c0 = cBase; c0 < cEnd; c0 += 8u) {
        const uint32_t ch = c0 + static_cast<uint32_t>(warp);
        if (ch < cEnd) {
            exl3Fwht128<CB>(x, suh, ch * 128u, lane, sX[warp]);
        }
        EXL3_LOAD_ROUND_K1(wn, c0 + 8u);
        __syncthreads();
        uint32_t nC = cEnd - c0;
        if (nC > 8u) nC = 8u;
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
            if (cc >= static_cast<int>(nC)) continue;
            const float *xs = sX[cc];
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                const uint32_t t = static_cast<uint32_t>(wi + kk * SPLIT);
                const float *xsr = xs + t * 16u + rowOff;
                const float x4[4] = {xsr[0], xsr[1], xsr[8], xsr[9]};
#pragma unroll
                for (int tt = 0; tt < TT; ++tt) {
                    // Word (lane>>2) of tile tt, and the wrapped word
                    // its 32-bit window continues into.
                    const uint32_t wLo = __shfl_sync(
                            0xffffffffu, wc[cc][kk],
                            static_cast<int>(static_cast<uint32_t>(tt) * 8u +
                                             wordInTile));
                    const uint32_t wHi = __shfl_sync(
                            0xffffffffu, wc[cc][kk],
                            static_cast<int>(static_cast<uint32_t>(tt) * 8u +
                                             prevWordInTile));
                    const uint32_t b =
                            exl3Fshift(wLo, wHi, static_cast<int>(byteShift));
                    if (DIAG == 1) {// diagnostic: no codebook, no FMA
                        accA[tt] += __uint_as_float(b);
                        accB[tt] += __uint_as_float(wLo);
                        continue;
                    }
                    float aA = 0.0f, aB = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        // Code i is bit 7-i of the byte, and its
                        // codebook window starts there: rows
                        // {0,1,8,9} within the k-tile, in code order.
                        const float f = decodeWindowK1<CB>(b >> (7 - i), kInv, kBias);
                        if (i < 4) {
                            aA = fmaf(f, x4[i & 3], aA);
                        } else {
                            aB = fmaf(f, x4[i & 3], aB);
                        }
                    }
                    accA[tt] += aA;
                    accB[tt] += aB;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int cc = 0; cc < 8; ++cc)
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) wc[cc][kk] = wn[cc][kk];
        // The copy above must be visible to every warp before any warp
        // reaches the next round's EXL3_LOAD_ROUND_K1(wn, ...), which
        // sits BEFORE the sX barrier and therefore does not order
        // against this copy.  Without this barrier a warp that ran a
        // round ahead overwrote wn under a warp still reading it: a
        // rare, load-dependent corruption that left the 4-token logit
        // probe within 7e-5 of the V3 path while generation produced
        // token salad (FullQuestions 0/4 with this kernel, 4/4 with it
        // disabled).  Measured cost: ~0.2 ms/token, well under the
        // ~3 ms the corrupted kernel appeared to save.
        __syncthreads();
    }
#undef EXL3_LOAD_ROUND_K1

    if constexpr (CB == 2) {
        if (warp == 0) {
            float s = 0.0f;
            for (uint32_t ch = cBase + static_cast<uint32_t>(lane); ch < cEnd;
                 ch += 32u) {
                float xv = x[ch * 128u];
                if (suh) xv *= suh[ch * 128u];
                s += xv;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) sBias = kBias * 11.313708498984761f * s;
        }
    }
    const uint32_t laneGroup = static_cast<uint32_t>(lane & 3);
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float sA = accA[tt], sB = accB[tt];
        sA += __shfl_xor_sync(0xffffffffu, sA, 1);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1);
        sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        if (laneGroup == 0u) {
            sRed[group][wi][tt * 16 + static_cast<int>(colA)] = sA;
            sRed[group][wi][tt * 16 + static_cast<int>(colA) + 8] = sB;
        }
    }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < GROUPS * TT * 16) {
        const int g = tid / (TT * 16);
        const int rem = tid % (TT * 16);
        const int tt = rem >> 4;
        const int col = rem & 15;
        float sum = 0.0f;
#pragma unroll
        for (int q = 0; q < SPLIT; ++q) sum += sRed[g][q][tt * 16 + col];
        if constexpr (CB == 2) sum += sBias;
        const uint32_t pair =
                blockIdx.x * static_cast<uint32_t>(GROUPS * TT) +
                static_cast<uint32_t>(g * TT + tt);
        if constexpr (KSPLIT > 1) {
            // Partial sum over this block's k range, one slice per
            // grid.y block astride the full output row.
            z[static_cast<size_t>(blockIdx.y) * tilesN * 16u +
              pair * 16u + static_cast<uint32_t>(col)] = sum;
        } else {
            z[pair * 16u + static_cast<uint32_t>(col)] = sum;
        }
    }
}
