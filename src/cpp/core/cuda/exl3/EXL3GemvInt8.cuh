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

// Decode GEMV with int8-quantised activations (DP4A).
#pragma once

// -------------------------------------------------------------------
// Int8-activation DP4A decode GEMV (mul1 codebook).  The codebook value
// is f = (1024+S)*kInv + kBias with S = byte-sum of window*M, so
// quantizing the transformed activation to int8 and using
// dp4a(window*M, splat(a)) evaluates S*a in a single integer
// instruction; the per-weight half-convert + two float FMAs of the
// fp32 path disappear.  Per 128-k chunk the activation is scaled by
// its own max-abs q, and the int32 partial is folded into the float
// accumulator with kInv*q.  The constant (1024*kInv + kBias)*sum(xh)
// term is added once per output column exactly as in the float path.
// RESIDUAL adds a second int8 splat for the quantization error.
// SPLIT is fixed at 8 (one warp per k-tile inside a 128-k chunk).
// -------------------------------------------------------------------
template<bool RESIDUAL, int TT, int KSPLIT>
__global__ __launch_bounds__(256, 3) void exl3GemvV3Int8(
        const uint16_t *__restrict__ trellis, const float *__restrict__ suh,
        uint32_t k, uint32_t K, uint32_t tilesN, uint32_t tileU16,
        const float *__restrict__ x, float *__restrict__ z) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t pair0 = blockIdx.x * static_cast<uint32_t>(TT);
    const uint32_t nChunks = k >> 7;
    uint32_t cBase = 0, cEnd = nChunks;
    if constexpr (KSPLIT > 1) {
        const uint32_t per = (nChunks + static_cast<uint32_t>(KSPLIT) - 1u) /
                             static_cast<uint32_t>(KSPLIT);
        cBase = static_cast<uint32_t>(blockIdx.y) * per;
        cEnd = cBase + per;
        if (cEnd > nChunks) cEnd = nChunks;
        if (cBase >= cEnd) return;
    }
    uint32_t loIdx, hiIdx, sh;
    exl3LaneWords(K, lane, loIdx, hiIdx, sh);
    const uint32_t rowOff = static_cast<uint32_t>(lane & 3) * 2u;
    const int frag = (lane >> 2) & 1;
    const uint32_t colA = static_cast<uint32_t>(2 * (lane >> 3) + frag);
    const float kInv = __half2float(__ushort_as_half(static_cast<uint16_t>(0x1eee)));
    const float kBias = __half2float(__ushort_as_half(static_cast<uint16_t>(0xc931)));

    __shared__ float sX[8][128];
    __shared__ uint32_t sA[8][128];
    __shared__ uint32_t sA2[8][128];
    __shared__ float sQ[8], sQ2[8];
    __shared__ float sRed[8][TT * 16];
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
            exl3Fwht128<0>(x, suh, ch * 128u, lane, sX[warp]);
            float q = 0.0f, q2 = 0.0f;
            exl3QuantizeChunk<RESIDUAL>(sX[warp], sA[warp], sA2[warp], lane, q, q2);
            if (lane == 0) {
                sQ[warp] = q;
                sQ2[warp] = q2;
            }
        }
        __syncthreads();
        uint32_t nC = cEnd - c0;
        if (nC > 8u) nC = 8u;
        const uint32_t t = static_cast<uint32_t>(warp);
        const uint32_t rowBase = t * 16u + rowOff;
        for (uint32_t cc = 0; cc < nC; ++cc) {
            const float scaleQ = kInv * sQ[cc];
            const float scaleQ2 = kInv * sQ2[cc];
            const uint32_t *sa = sA[cc];
            const uint32_t *sa2 = sA2[cc];
            uint32_t sp[4], sp2[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t idx =
                        rowBase + static_cast<uint32_t>(exl3RowOff(r));
                sp[r] = sa[idx];
                if constexpr (RESIDUAL) sp2[r] = sa2[idx];
            }
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                const uint32_t kt = (c0 + cc) * 8u + t;
                const size_t off =
                        (static_cast<size_t>(kt) * tilesN +
                         (pair0 + static_cast<uint32_t>(tt))) *
                        static_cast<size_t>(tileU16);
                const uint32_t *p32 =
                        reinterpret_cast<const uint32_t *>(trellis + off);
                // Each lane decodes its own 8-weight fragment (exactly
                // exl3LaneFragNativeT's lane mapping), so it reads its
                // two words directly from the tile instead of staging
                // one word per lane and shuffling them in.
                const uint32_t lo = p32[loIdx];
                const uint32_t hi = p32[hiIdx];
                const uint64_t m = (static_cast<uint64_t>(hi) << 32) | lo;
                uint32_t bp = sh + 7u * K;
                int aA = 0, aB = 0, rA = 0, rB = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t win = static_cast<uint32_t>((m >> bp) & 0xffffu);
                    bp -= K;
                    const uint32_t prod = win * 0x83DCD12Du;
                    if (i < 4) {
                        aA = exl3Dp4aUs(prod, sp[i & 3], aA);
                        if constexpr (RESIDUAL) rA = exl3Dp4aUs(prod, sp2[i & 3], rA);
                    } else {
                        aB = exl3Dp4aUs(prod, sp[i & 3], aB);
                        if constexpr (RESIDUAL) rB = exl3Dp4aUs(prod, sp2[i & 3], rB);
                    }
                }
                accA[tt] += scaleQ * static_cast<float>(aA);
                accB[tt] += scaleQ * static_cast<float>(aB);
                if constexpr (RESIDUAL) {
                    accA[tt] += scaleQ2 * static_cast<float>(rA);
                    accB[tt] += scaleQ2 * static_cast<float>(rB);
                }
            }
        }
        __syncthreads();
    }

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
        if (lane == 0)
            sBias = (1024.0f * kInv + kBias) * 11.313708498984761f * s;
    }
    const uint32_t laneGroup = static_cast<uint32_t>(lane & 3);
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float sA_ = accA[tt], sB_ = accB[tt];
        sA_ += __shfl_xor_sync(0xffffffffu, sA_, 1);
        sB_ += __shfl_xor_sync(0xffffffffu, sB_, 1);
        sA_ += __shfl_xor_sync(0xffffffffu, sA_, 2);
        sB_ += __shfl_xor_sync(0xffffffffu, sB_, 2);
        if (laneGroup == 0u) {
            sRed[warp][tt * 16 + static_cast<int>(colA)] = sA_;
            sRed[warp][tt * 16 + static_cast<int>(colA) + 8] = sB_;
        }
    }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < TT * 16) {
        const int tt = tid >> 4;
        const int col = tid & 15;
        float sum = sBias;
#pragma unroll
        for (int q = 0; q < 8; ++q) sum += sRed[q][tt * 16 + col];
        const uint32_t pair =
                blockIdx.x * static_cast<uint32_t>(TT) + static_cast<uint32_t>(tt);
        if constexpr (KSPLIT > 1) {
            z[static_cast<size_t>(blockIdx.y) * tilesN * 16u +
              pair * 16u + static_cast<uint32_t>(col)] = sum;
        } else {
            z[pair * 16u + static_cast<uint32_t>(col)] = sum;
        }
    }
}

template<bool RESIDUAL, int TT, int KSPLIT>
__global__ __launch_bounds__(256, 3) void exl3GemvK1Int8(
        const uint16_t *__restrict__ trellis, const float *__restrict__ suh,
        uint32_t k, uint32_t tilesN, uint32_t tileU16,
        const float *__restrict__ x, float *__restrict__ z) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t pair0 = blockIdx.x * static_cast<uint32_t>(TT);
    const uint32_t nChunks = k >> 7;
    uint32_t cBase = 0, cEnd = nChunks;
    if constexpr (KSPLIT > 1) {
        const uint32_t per = (nChunks + static_cast<uint32_t>(KSPLIT) - 1u) /
                             static_cast<uint32_t>(KSPLIT);
        cBase = static_cast<uint32_t>(blockIdx.y) * per;
        cEnd = cBase + per;
        if (cEnd > nChunks) cEnd = nChunks;
        if (cBase >= cEnd) return;
    }
    const uint32_t byteShift = 8u * ((~static_cast<uint32_t>(lane)) & 3u);
    const uint32_t wordInTile = static_cast<uint32_t>(lane) >> 2;
    const uint32_t prevWordInTile = (wordInTile + 7u) & 7u;
    const uint32_t rowOff = static_cast<uint32_t>(lane & 3) * 2u;
    const int frag = (lane >> 2) & 1;
    const uint32_t colA = static_cast<uint32_t>(2 * (lane >> 3) + frag);
    const float kInv = __half2float(__ushort_as_half(static_cast<uint16_t>(0x1eee)));
    const float kBias = __half2float(__ushort_as_half(static_cast<uint16_t>(0xc931)));

    __shared__ float sX[8][128];
    __shared__ uint32_t sA[8][128];
    __shared__ uint32_t sA2[8][128];
    __shared__ float sQ[8], sQ2[8];
    __shared__ float sRed[8][TT * 16];
    __shared__ float sBias;

    float accA[TT], accB[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        accA[i] = 0.0f;
        accB[i] = 0.0f;
    }
    const uint32_t t = static_cast<uint32_t>(warp);
    const uint32_t rowBase = t * 16u + rowOff;
    for (uint32_t c0 = cBase; c0 < cEnd; c0 += 8u) {
        const uint32_t ch = c0 + static_cast<uint32_t>(warp);
        if (ch < cEnd) {
            exl3Fwht128<0>(x, suh, ch * 128u, lane, sX[warp]);
            float q = 0.0f, q2 = 0.0f;
            exl3QuantizeChunk<RESIDUAL>(sX[warp], sA[warp], sA2[warp], lane, q, q2);
            if (lane == 0) {
                sQ[warp] = q;
                sQ2[warp] = q2;
            }
        }
        __syncthreads();
        uint32_t nC = cEnd - c0;
        if (nC > 8u) nC = 8u;
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
            if (cc >= static_cast<int>(nC)) continue;
            const float scaleQ = kInv * sQ[cc];
            const float scaleQ2 = kInv * sQ2[cc];
            const uint32_t *sa = sA[cc];
            const uint32_t *sa2 = sA2[cc];
            uint32_t sp[4], sp2[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t idx =
                        rowBase + static_cast<uint32_t>(exl3RowOff(r));
                sp[r] = sa[idx];
                if constexpr (RESIDUAL) sp2[r] = sa2[idx];
            }
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                const uint32_t kt = (c0 + cc) * 8u + t;
                const size_t off =
                        (static_cast<size_t>(kt) * tilesN +
                         (pair0 + static_cast<uint32_t>(tt))) *
                        static_cast<size_t>(tileU16);
                const uint32_t *p32 =
                        reinterpret_cast<const uint32_t *>(trellis + off);
                const uint32_t wLo = p32[wordInTile];
                const uint32_t wHi = p32[prevWordInTile];
                const uint32_t b = exl3Fshift(wLo, wHi, static_cast<int>(byteShift));
                int aA = 0, aB = 0, rA = 0, rB = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t win = (b >> (7 - i)) & 0xffffu;
                    const uint32_t prod = win * 0x83DCD12Du;
                    if (i < 4) {
                        aA = exl3Dp4aUs(prod, sp[i & 3], aA);
                        if constexpr (RESIDUAL) rA = exl3Dp4aUs(prod, sp2[i & 3], rA);
                    } else {
                        aB = exl3Dp4aUs(prod, sp[i & 3], aB);
                        if constexpr (RESIDUAL) rB = exl3Dp4aUs(prod, sp2[i & 3], rB);
                    }
                }
                accA[tt] += scaleQ * static_cast<float>(aA);
                accB[tt] += scaleQ * static_cast<float>(aB);
                if constexpr (RESIDUAL) {
                    accA[tt] += scaleQ2 * static_cast<float>(rA);
                    accB[tt] += scaleQ2 * static_cast<float>(rB);
                }
            }
        }
        __syncthreads();
    }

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
        if (lane == 0)
            sBias = (1024.0f * kInv + kBias) * 11.313708498984761f * s;
    }
    const uint32_t laneGroup = static_cast<uint32_t>(lane & 3);
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float sA_ = accA[tt], sB_ = accB[tt];
        sA_ += __shfl_xor_sync(0xffffffffu, sA_, 1);
        sB_ += __shfl_xor_sync(0xffffffffu, sB_, 1);
        sA_ += __shfl_xor_sync(0xffffffffu, sA_, 2);
        sB_ += __shfl_xor_sync(0xffffffffu, sB_, 2);
        if (laneGroup == 0u) {
            sRed[warp][tt * 16 + static_cast<int>(colA)] = sA_;
            sRed[warp][tt * 16 + static_cast<int>(colA) + 8] = sB_;
        }
    }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < TT * 16) {
        const int tt = tid >> 4;
        const int col = tid & 15;
        float sum = sBias;
#pragma unroll
        for (int q = 0; q < 8; ++q) sum += sRed[q][tt * 16 + col];
        const uint32_t pair =
                blockIdx.x * static_cast<uint32_t>(TT) + static_cast<uint32_t>(tt);
        if constexpr (KSPLIT > 1) {
            z[static_cast<size_t>(blockIdx.y) * tilesN * 16u +
              pair * 16u + static_cast<uint32_t>(col)] = sum;
        } else {
            z[pair * 16u + static_cast<uint32_t>(col)] = sum;
        }
    }
}

// Deterministic finish for KSPLIT > 1: sum the KSPLIT partials of one
// output row in INCREASING k order, fixed by the partial index rather
// than by arrival order, so the result is reproducible run to run.
