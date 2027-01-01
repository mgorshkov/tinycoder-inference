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

// Decode GEMV shared by every variant: the fused-linear registry, the first fused kernel, the output transform and the k-split finish.
#pragma once


struct FusedRegistry {
    std::mutex mx;
    std::unordered_map<const void *, Exl3FusedLinear> map;
};
FusedRegistry &fusedRegistry() {
    static FusedRegistry r;
    return r;
}

// Decode one code out of the warp-staged 32-bit words.
template<bool FRAC>
__device__ __forceinline__ uint32_t codeAt(const uint32_t *words, uint32_t nWords,
                                           uint32_t j, uint32_t K) {
    uint32_t pos, width;
    if constexpr (FRAC) {
        const uint32_t even = (j + 1u) / 2u;
        const uint32_t odd = j / 2u;
        pos = even * (K + 1u) + odd * K;
        width = (j & 1u) ? K : (K + 1u);
    } else {
        pos = j * K;
        width = K;
    }
    const uint32_t word = pos >> 5;
    const uint32_t sh = pos & 31u;
    // Runtime modulo compiles to an integer-division CALL here (one per
    // code!), which dominated the hot loop.  The wrap can only happen
    // at the last word, so a select is equivalent and branch-free.
    const uint32_t next = (word + 1u == nWords) ? 0u : (word + 1u);
    const uint32_t lo = words[word];
    const uint32_t hi = words[next];
    const uint32_t raw = __funnelshift_r(lo, hi, sh);
    return (width >= 32u) ? raw : (raw & ((1u << width) - 1u));
}

// Each warp owns TWO output tiles (32 columns) and each lane owns one
// output column.  The 16 weights of a column are decoded into registers
// and accumulated immediately: no shared decoded-tile round trip, no
// intra-tile barriers, no half-warp divergence.  SPLIT warps split k
// and their partial sums are reduced through sRed.
//
// Codes are read from the upload-permuted trellis (row-major order), so
// a column's weight at row r is simply code index t = r*16 + c.
__device__ __forceinline__ uint32_t exl3Fshift(uint32_t b, uint32_t a, int sh) {
    const uint64_t m = (static_cast<uint64_t>(a) << 32) | b;
    return static_cast<uint32_t>(m >> sh);
}
// dp4a with UNSIGNED first operand bytes (the trellis product bytes,
// 0..255) and SIGNED second operand bytes (the int8 activation splat).
__device__ __forceinline__ int exl3Dp4aUs(uint32_t a, uint32_t b, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ uint32_t exl3Bfe16(uint32_t x, int off) {
    return (x >> off) & 0xffffu;
}

// Decode 8 weights of one 16x16 EXL3 tile for one lane (CPU port of
// the EXL3 reference dq8_aligned_{1,2,3}bit).  The packed stream is a per-lane
// 16-bit-window stream, NOT a plain K-bit code stream.
template<int CB>
__device__ __forceinline__ void exl3LaneFrag(const uint32_t *p, uint32_t K,
                                             int lane, float *f) {
    const int to = lane * 8;
    uint32_t w[8];
    if (K == 1) {
        const uint32_t i1 = static_cast<uint32_t>(to) >> 5;
        const uint32_t i0 = (i1 + 7u) & 7u;
        uint32_t b = exl3Fshift(p[i1], p[i0],
                                static_cast<int>((static_cast<uint32_t>(~to)) & 24u));
        w[7] = b & 0xffffu;
#pragma unroll
        for (int i = 6; i >= 0; --i) w[i] = exl3Bfe16(b, 7 - i);
    } else if (K == 2) {
        const uint32_t i1 = static_cast<uint32_t>(to) >> 4;
        const uint32_t i0 = (i1 + 15u) & 15u;
        uint32_t b = exl3Fshift(p[i1], p[i0],
                                static_cast<int>(((static_cast<uint32_t>(~to)) & 8u) << 1));
        w[7] = b & 0xffffu;
#pragma unroll
        for (int i = 6; i >= 0; --i) w[i] = exl3Bfe16(b, 14 - 2 * i);
    } else {
        const int b1 = (to + 257) * 3, b2 = b1 + 21;
        const int i0 = (b1 - 16) / 32, i2 = (b2 - 1) / 32;
        const int s2 = (i2 + 1) * 32 - b2;
        const int nw = 3 * 256 / 32;
        const uint32_t a = p[i0 % nw], b = p[i2 % nw];
        w[7] = exl3Fshift(b, a, s2);
        w[6] = w[7] >> 3;
        w[5] = w[6] >> 3;
        w[4] = w[5] >> 3;
        w[3] = exl3Fshift(b, a, s2 + 12);
        w[2] = w[3] >> 3;
        w[1] = w[2] >> 3;
        w[0] = w[1] >> 3;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = decodeCode(w[i] & 0xffffu, CB);
}

// 3 blocks/SM at 256 threads is the geometry the arch_check budget
// records (<=85 registers).  CUDA 13.2 allocated 97-104 registers here
// without a bound (12.4 used 75), which placed 2 blocks/SM; the bound
// restores the contract and removes the toolkit-dependent occupancy.
// This is the opt-in V1 decode path (TINYCODER_EXL3_GEMV=1).
template<int CB, int SPLIT, bool GENERIC>
__global__ void __launch_bounds__(256, 3)
        exl3FusedMatVec(const uint16_t *__restrict__ trellis,
                        const float *__restrict__ suh,
                        uint32_t k, uint32_t K,
                        uint32_t tilesN, uint32_t tileU16,
                        const float *__restrict__ x,
                        float *__restrict__ z) {
    constexpr int TPB = 8 / SPLIT;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = warp / SPLIT;
    const int wi = warp % SPLIT;
    const uint32_t pair = blockIdx.x * TPB + group;
    // One warp-group handles ONE 16-column output tile; all its lanes
    // decode that tile cooperatively (SPLIT warps split k).
    const uint32_t ni = pair;

    const uint32_t kChunk = k / SPLIT;
    const uint32_t kStart = wi * kChunk;
    const uint32_t kEnd = kStart + kChunk;

    __shared__ float sX[8][128];  // input Hadamard (per warp)
    __shared__ float sDec[8][256];// decoded 16x16 tile (per warp)
    __shared__ float sRed[8][32]; // per-warp partial outputs

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint32_t kb = kStart; kb < kEnd; kb += 128u) {
        // 128-point FWHT with four values per lane and shuffle-xor
        // butterflies.  The previous shared-memory version needed one
        // __syncwarp per stage (7 per block); on sm_75 nvcc lowers each
        // __syncwarp to an out-of-line CALL, which dominated this loop.
        float v0, v1, v2, v3;
        {
            const uint32_t i0 = static_cast<uint32_t>(lane) * 4u;
            v0 = x[kb + i0];
            v1 = x[kb + i0 + 1u];
            v2 = x[kb + i0 + 2u];
            v3 = x[kb + i0 + 3u];
            // xh = H128 (suh ⊙ x): W = Dsu Hk What Hn Dsv, so
            // W^T x = Dsv Hn What^T Hk (Dsu x).
            if (suh) {
                v0 *= suh[kb + i0];
                v1 *= suh[kb + i0 + 1u];
                v2 *= suh[kb + i0 + 2u];
                v3 *= suh[kb + i0 + 3u];
            }
        }
        // bits 0 and 1 of the element index live inside the lane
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
        // bits 2..6: butterfly with the lane whose id differs in bit s
#pragma unroll
        for (int st = 0; st < 5; ++st) {
            const int bit = 1 << st;
            float o0 = __shfl_xor_sync(0xffffffffu, v0, bit);
            float o1 = __shfl_xor_sync(0xffffffffu, v1, bit);
            float o2 = __shfl_xor_sync(0xffffffffu, v2, bit);
            float o3 = __shfl_xor_sync(0xffffffffu, v3, bit);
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
        constexpr float kScale = 0.08838834764831845f;// 1/sqrt(128)
        // Publish the transformed block for the column dot products.
        const uint32_t i0 = static_cast<uint32_t>(lane) * 4u;
        sX[warp][i0] = v0 * kScale;
        sX[warp][i0 + 1u] = v1 * kScale;
        sX[warp][i0 + 2u] = v2 * kScale;
        sX[warp][i0 + 3u] = v3 * kScale;
        __syncwarp();

        const uint32_t kt0 = kb >> 4;
        for (uint32_t kt = kt0; kt < kt0 + 8u; ++kt) {
            const uint16_t *tp = trellis +
                                 (static_cast<size_t>(kt) * tilesN + ni) * tileU16;
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(tp);
            if (GENERIC) {
                // K>=4 has no lane fragment (those tables are 1/2/3
                // bit; a 4-bit layout read as 3-bit codes gave
                // fused-vs-cpu 46-48 on the parity probe).  Decode with
                // the generic unpacker and scatter to the (r,c) the
                // permutation dictates -- the same map the CPU
                // reference and decodeTilesInt use.
                for (int i = 0; i < 8; ++i) {
                    const uint32_t j = static_cast<uint32_t>(lane) * 8u +
                                       static_cast<uint32_t>(i);
                    sDec[warp][c_perm[j]] =
                            decodeCode(unpackCode(tp, K, j), CB);
                }
            } else if ((lane & 4) == 0) {
                float f[8], nb[8];
                exl3LaneFrag<CB>(p32, K, lane, f);
                exl3LaneFrag<CB>(p32, K, lane + 4, nb);
                const int r0 = (lane % 4) * 2, r1 = r0 + 1;
                const int r2 = r0 + 8, r3 = r0 + 9;
                const int c0 = lane / 8, c1 = c0 + 4;
                auto put = [&](int r, int cc, float a, float b) {
                    sDec[warp][r * 16 + cc] = a;
                    sDec[warp][r * 16 + cc + 1] = b;
                };
                put(r0, c0 * 2, f[0], nb[0]);
                put(r1, c0 * 2, f[1], nb[1]);
                put(r2, c0 * 2, f[2], nb[2]);
                put(r3, c0 * 2, f[3], nb[3]);
                put(r0, c1 * 2, f[4], nb[4]);
                put(r1, c1 * 2, f[5], nb[5]);
                put(r2, c1 * 2, f[6], nb[6]);
                put(r3, c1 * 2, f[7], nb[7]);
            }
            __syncwarp();
            if (lane < 16) {
                const float *xs = sX[warp] + ((kt << 4) - kb);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float wv = sDec[warp][r * 16 + lane];
                    const float xv = xs[r];
                    if ((r & 3) == 0) {
                        acc0 = fmaf(wv, xv, acc0);
                    } else if ((r & 3) == 1) {
                        acc1 = fmaf(wv, xv, acc1);
                    } else if ((r & 3) == 2) {
                        acc2 = fmaf(wv, xv, acc2);
                    } else {
                        acc3 = fmaf(wv, xv, acc3);
                    }
                }
            }
            __syncwarp();
        }
    }
    sRed[warp][lane] = acc0 + acc1 + acc2 + acc3;
    __syncthreads();
    if (wi == 0 && lane < 16) {
        float s = sRed[group * SPLIT][lane];
#pragma unroll
        for (int q = 1; q < SPLIT; ++q) {
            s += sRed[group * SPLIT + q][lane];
        }
        z[pair * 16u + static_cast<uint32_t>(lane)] = s;
    }
}

// y = svh ⊙ H128(z) for each 128-wide output block.
//
// This transform runs IN PLACE: the only caller (gemvFused) passes the
// same pointer for z and y.  Both parameters must therefore stay
// non-restrict.  It is well defined because a block reads its 128
// inputs into shared memory, __syncthreads(), and only then writes the
// same 128 outputs back, so no thread writes a word another thread has
// yet to read.
__global__ void exl3FusedOutTransform(const float *z,
                                      const float *svh,
                                      float *y) {
    // One warp per 128-wide output block, four elements per lane,
    // register/shuffle FWHT (same butterfly order as the former
    // shared-memory kernel: L = 1,2,4,...,64), no barriers.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint32_t base = blockIdx.x * 128u + static_cast<uint32_t>(lane) * 4u;
    const float4 f4 = *reinterpret_cast<const float4 *>(z + base);
    float v[4] = {f4.x, f4.y, f4.z, f4.w};
    {
        const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        v[0] = a0 + a1;
        v[1] = a0 - a1;
        v[2] = a2 + a3;
        v[3] = a2 - a3;
        const float b0 = v[0], b1 = v[1], b2 = v[2], b3 = v[3];
        v[0] = b0 + b2;
        v[2] = b0 - b2;
        v[1] = b1 + b3;
        v[3] = b1 - b3;
    }
#pragma unroll
    for (int st = 0; st < 5; ++st) {
        const int mask = 1 << st;
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float part = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = hi ? (part - v[j]) : (v[j] + part);
        }
    }
    constexpr float kScale = 0.08838834764831845f;// 1/sqrt(128)
    float o0 = v[0] * kScale;
    float o1 = v[1] * kScale;
    float o2 = v[2] * kScale;
    float o3 = v[3] * kScale;
    if (svh) {
        const float4 s4 = *reinterpret_cast<const float4 *>(svh + base);
        o0 *= s4.x;
        o1 *= s4.y;
        o2 *= s4.z;
        o3 *= s4.w;
    }
    const float4 out = make_float4(o0, o1, o2, o3);
    *reinterpret_cast<float4 *>(y + base) = out;
}

// KSPLIT finish + output Hadamard in one launch: sum the ks partials
// per output column in increasing k order, then the same warp FWHT /
// svh transform as exl3FusedOutTransform.  Replaces the separate
// reduce + transform kernels (two launches -> one) with bit-identical
// arithmetic.
__global__ void exl3GemvReduceOutTransform(const float *__restrict__ part,
                                           uint32_t n, int ks,
                                           const float *__restrict__ svh,
                                           float *__restrict__ y) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint32_t base = blockIdx.x * 128u + static_cast<uint32_t>(lane) * 4u;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t col = base + static_cast<uint32_t>(j);
        float s = part[col];
        for (int q = 1; q < ks; ++q)
            s += part[static_cast<size_t>(q) * n + col];
        v[j] = s;
    }
    {
        const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        v[0] = a0 + a1;
        v[1] = a0 - a1;
        v[2] = a2 + a3;
        v[3] = a2 - a3;
        const float b0 = v[0], b1 = v[1], b2 = v[2], b3 = v[3];
        v[0] = b0 + b2;
        v[2] = b0 - b2;
        v[1] = b1 + b3;
        v[3] = b1 - b3;
    }
#pragma unroll
    for (int st = 0; st < 5; ++st) {
        const int mask = 1 << st;
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
    constexpr float kScale = 0.08838834764831845f;
    float o0 = v[0] * kScale;
    float o1 = v[1] * kScale;
    float o2 = v[2] * kScale;
    float o3 = v[3] * kScale;
    if (svh) {
        const float4 s4 = *reinterpret_cast<const float4 *>(svh + base);
        o0 *= s4.x;
        o1 *= s4.y;
        o2 *= s4.z;
        o3 *= s4.w;
    }
    *reinterpret_cast<float4 *>(y + base) = make_float4(o0, o1, o2, o3);
}

template<int CB>
void launchFusedSplit(int split, const Exl3FusedLinear &lin,
                      const float *xDev, float *yDev,
                      cudaStream_t stream) {
    const bool generic = lin.K >= 4u;
    const uint32_t tilesN = lin.n / 16u;
    const uint32_t tileU16 = lin.tileU16;
    const uint32_t gridTiles = lin.n / 16u;// tiles total
#define LAUNCH_SPLIT(SP)                                                      \
    do {                                                                      \
        const uint32_t grid = gridTiles / (8u / (SP));                        \
        if (generic) {                                                        \
            exl3FusedMatVec<CB, SP, true><<<grid, 256, 0, stream>>>(          \
                    reinterpret_cast<const uint16_t *>(lin.trellis), lin.suh, \
                    lin.k, lin.K, tilesN, tileU16, xDev, yDev);               \
        } else {                                                              \
            exl3FusedMatVec<CB, SP, false><<<grid, 256, 0, stream>>>(         \
                    reinterpret_cast<const uint16_t *>(lin.trellis), lin.suh, \
                    lin.k, lin.K, tilesN, tileU16, xDev, yDev);               \
        }                                                                     \
    } while (0)
    switch (split) {
        case 8:
            LAUNCH_SPLIT(8);
            break;
        case 4:
            LAUNCH_SPLIT(4);
            break;
        case 2:
            LAUNCH_SPLIT(2);
            break;
        default:
            LAUNCH_SPLIT(1);
            break;
    }
#undef LAUNCH_SPLIT
}
