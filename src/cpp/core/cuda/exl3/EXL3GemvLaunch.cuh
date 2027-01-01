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

// Host-side selection and launch of the decode GEMV variants.
#pragma once

__global__ void exl3GemvK1Reduce(const float *__restrict__ part, uint32_t n,
                                 int ks, float *__restrict__ z) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        float s = part[i];
        for (int q = 1; q < ks; ++q) {
            s += part[static_cast<size_t>(q) * n + i];
        }
        z[i] = s;
    }
}

// Scratch for the KSPLIT partials (KSPLIT * n floats), grown on demand
// and reused: one buffer per process is enough because every use is
// stream-ordered behind the previous one.
inline float *gemvPartialBuf(size_t need) {
    static float *p = nullptr;
    static size_t cap = 0;
    if (need <= cap) return p;
    if (p) {
        cudaFree(p);
        p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(&p, need * sizeof(float)) != cudaSuccess) {
        p = nullptr;
        return nullptr;
    }
    cap = need;
    return p;
}

// Tiles per warp for V3.  0 = auto: the largest of {4,2} that still
// leaves at least two blocks per SM (144 blocks on this card), else 1.
// A shape that cannot fill the GPU wants blocks, not depth.
inline int gemvTtEnv() {
    static const int s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_GEMV_TT");
        int v = e ? std::atoi(e) : 0;
        if (v != 0 && v != 1 && v != 2 && v != 4) v = 0;
        return v;
    }();
    return s;
}

// The same knob GPUComputeForward uses for the prefill GEMM rebaseline
// (TINYCODER_EXL3_LT, default on).  Gate 2 accepts a re-associated k
// sum under it and demands the exact old order with it off, so the
// K=1 kernel's k-split reduction order is allowed under exactly the
// same licence: without it, 17408x5120 stays at 80 blocks.
inline bool gemvLtOn() {
    static const bool s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_LT");
        return e ? std::atoi(e) != 0 : true;
    }();
    return s;
}

// TINYCODER_EXL3_GEMV_SPLIT = warps cooperating on one 16-column tile
// (1/2/4/8).  Larger values give more blocks and a wider k split.
inline int gemvSplitEnv() {
    static const int s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_GEMV_SPLIT");
        int v = e ? std::atoi(e) : 8;
        if (v != 1 && v != 2 && v != 4 && v != 8) v = 8;
        return v;
    }();
    return s;
}

// TINYCODER_EXL3_GEMV_K1=0 disables the K=1 kernel (A/B against V3).
//
// DEFAULT ON since the trellis-window fix.  What went wrong before: the
// kernel treated a 1-bit code as a two-symbol alphabet and looked up
// decode(0)/decode(1) from a 16-entry nibble LUT, but the codebook is
// fed a 16-bit codebook WINDOW, so a 1-bit tile decodes to hundreds of
// distinct values.  Every shipped gate stayed green because none of
// them runs a decode GEMV at all.  tools/exl3_k1_probe.cu closes that
// hole: on blk.0.mlp.down_proj (k=17408, n=5120) it decodes the real
// tiles on the CPU and compares per output element, and the fixed
// kernel is now bit-identical to V3 (maxAbsDiff=0.0 over 5120 outputs
// and 22 activation patterns, including one-hot rows that make a single
// wrong weight visible) and within 2.1e-6 of the double reference.
inline bool gemvK1On() {
    static const bool s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_GEMV_K1");
        return e ? std::atoi(e) != 0 : true;
    }();
    return s;
}

// DIAGNOSTIC ONLY (TINYCODER_EXL3_K1DIAG=1): results are wrong by
// design.  1 = loads + shuffles only, no codebook and no FMA, which
// prices the decode against the memory side of the same access pattern.
inline int gemvK1Diag() {
    static const int s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_K1DIAG");
        return (e && std::atoi(e) != 0) ? 1 : 0;
    }();
    return s;
}

// Tiles per warp for the K=1 kernel; 0 = auto.
inline int gemvK1TtEnv() {
    static const int s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_GEMV_K1TT");
        int v = e ? std::atoi(e) : 0;
        if (v != 0 && v != 1 && v != 2 && v != 4) v = 0;
        return v;
    }();
    return s;
}

// TINYCODER_EXL3_GEMV_KSPLIT = number of blocks sharing one output
// tile across disjoint k ranges (grid.y).  0 = auto, 1 = off.
inline int gemvKsplitEnv() {
    static const int s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_GEMV_KSPLIT");
        int v = e ? std::atoi(e) : 4;
        if (v != 0 && v != 1 && v != 2 && v != 4 && v != 8) v = 0;
        return v;
    }();
    return s;
}

// How many blocks share one output tile across k (1 = no split).
// Probe-measured on this card for k=17408,n=5120 (80 blocks):
// ks = 1/2/4/8 -> 90.9/121.0/135.8/135.6 GB/s, i.e. the rate tracks
// the total block count until ~4 blocks per SM (272) and stops there.
// A shape already at 192 blocks (5120x12288) is NOT helped
// (138.7 -> 133.3).  Same story for the V3 kernel used by the K=3
// shapes: 6144x5120 fields 160 blocks and goes 155.7 -> 181.0 GB/s at
// ks=2 (181.1 at 8), while 5120x10240 at 160 blocks does not want it.
// So: give blocks only to a grid under 3 per SM, and only up to 4 per
// SM.  Both constants were measured at 68 SMs (192 = 2.8/SM, 272 =
// 4/SM); they are scaled by the device's SM count so that a 82-SM card
// gets the same blocks *per SM* instead of 17% fewer.  On the 68-SM
// card this evaluates to exactly the old integers.
inline int pickKsplit(uint32_t grid, uint32_t chunks, bool allow) {
    if (!allow) return 1;
    int ks = 1;
    // Grid geometry is a multiple of the SM count, so it must be the
    // device's (a MIG slice's, a 148-SM B200's), not the 68 the
    // constants below were scaled from.  gpu/GpuCaps.hpp owns the query.
    static const uint32_t nsm = [] {
        const int n = tinycoder::gpu::gpuCaps().smCount;
        return static_cast<uint32_t>(n > 0 ? n : 68);
    }();
    const uint32_t gridLow = 192u * nsm / 68u;
    const uint32_t gridFull = 272u * nsm / 68u;
    const uint32_t gridCap = 136u * 8u * nsm / 68u;
    const int want = gemvKsplitEnv();
    if (want >= 2) {
        ks = want;
    } else if (want == 0 && grid < gridLow) {
        ks = 2;
        while (grid * static_cast<uint32_t>(ks) < gridFull && ks < 8) ks *= 2;
    }
    // At least one full round of eight chunks per block, or the
    // whole-round prefetch just pays the prologue.
    while (ks > 1 && chunks < 8u * static_cast<uint32_t>(ks)) ks >>= 1;
    while (ks > 1 && grid * static_cast<uint32_t>(ks) > gridCap) ks >>= 1;
    return ks;
}

// TINYCODER_EXL3_INT8: 0 = off (fp32 path), 1 = int8 + residual splat,
// 2 = plain int8 (exllamav3-style ~0.9% RMS activation quantisation).
inline int gemvInt8Mode() {
    static const int s = [] {
        const char *e = std::getenv("TINYCODER_EXL3_INT8");
        int v = e ? std::atoi(e) : 2;
        return (v == 1 || v == 2) ? v : 0;
    }();
    return s;
}

template<bool RES>
bool launchGemvK1Int8Body(int tt, const Exl3FusedLinear &lin,
                          const float *xDev, float *yDev, cudaStream_t stream,
                          bool *outDone) {
    const uint32_t tilesN = lin.n / 16u;
    const uint32_t tileU16 = lin.tileU16;
    uint32_t use = (tt == 4) ? 4u : (tt == 2) ? 2u
                            : (tt == 1)       ? 1u
                                              : 0u;
    if (use == 0u) {
        use = 1u;
        for (uint32_t cand: {4u, 2u}) {
            if (tilesN % cand != 0) continue;
            if (tilesN / cand < 68u) continue;
            use = cand;
            break;
        }
    }
    if (use == 0u || tilesN % use != 0) return false;
    const uint32_t grid = tilesN / use;
    if (grid == 0u) return false;
    int ks = pickKsplit(grid, lin.k >> 7, gemvLtOn());
    float *yOut = yDev;
    if (ks > 1) {
        float *pb = gemvPartialBuf(static_cast<size_t>(ks) * lin.n);
        if (pb == nullptr) ks = 1;
        else
            yOut = pb;
    }
    const uint16_t *tr = reinterpret_cast<const uint16_t *>(lin.trellis);
    const dim3 g(grid, static_cast<uint32_t>(ks));
#define EXL3_I8_K1(TTV, KS_)                              \
    exl3GemvK1Int8<RES, TTV, KS_><<<g, 256, 0, stream>>>( \
            tr, lin.suh, lin.k, tilesN, tileU16, xDev, yOut)
#define EXL3_I8_K1_KS(TTV)               \
    do {                                 \
        if (ks == 8) EXL3_I8_K1(TTV, 8); \
        else if (ks == 4)                \
            EXL3_I8_K1(TTV, 4);          \
        else if (ks == 2)                \
            EXL3_I8_K1(TTV, 2);          \
        else                             \
            EXL3_I8_K1(TTV, 1);          \
    } while (0)
    if (use == 4u) EXL3_I8_K1_KS(4);
    else if (use == 2u)
        EXL3_I8_K1_KS(2);
    else
        EXL3_I8_K1_KS(1);
#undef EXL3_I8_K1_KS
#undef EXL3_I8_K1
    if (ks > 1) {
        if (outDone != nullptr) {
            exl3GemvReduceOutTransform<<<lin.n / 128u, 32, 0, stream>>>(
                    yOut, lin.n, ks, lin.svh, yDev);
            *outDone = true;
        } else {
            const uint32_t nb = (lin.n + 255u) / 256u;
            exl3GemvK1Reduce<<<nb, 256, 0, stream>>>(yOut, lin.n, ks, yDev);
        }
    }
    return true;
}

bool launchGemvK1Int8(int tt, const Exl3FusedLinear &lin,
                      const float *xDev, float *yDev, cudaStream_t stream,
                      bool *outDone) {
    if (gemvInt8Mode() == 1)
        return launchGemvK1Int8Body<true>(tt, lin, xDev, yDev, stream, outDone);
    return launchGemvK1Int8Body<false>(tt, lin, xDev, yDev, stream, outDone);
}

template<bool RES>
bool launchGemvV3Int8Body(int tt, const Exl3FusedLinear &lin,
                          const float *xDev, float *yDev, cudaStream_t stream,
                          bool *outDone) {
    const uint32_t tilesN = lin.n / 16u;
    const uint32_t tileU16 = lin.tileU16;
    uint32_t use = (tt == 4) ? 4u : (tt == 2) ? 2u
                            : (tt == 1)       ? 1u
                                              : 0u;
    if (use == 0u) {
        use = 1u;
        for (uint32_t cand: {4u, 2u}) {
            if (tilesN % cand != 0) continue;
            if (tilesN / cand < 144u) continue;
            use = cand;
            break;
        }
    }
    if (use == 0u || tilesN % use != 0) return false;
    const uint32_t grid = tilesN / use;
    if (grid == 0u) return false;
    const int ks = pickKsplit(grid, lin.k >> 7, gemvLtOn());
    float *yOut = yDev;
    if (ks > 1) {
        float *pb = gemvPartialBuf(static_cast<size_t>(ks) * lin.n);
        if (pb == nullptr) return false;
        yOut = pb;
    }
    const uint16_t *tr = reinterpret_cast<const uint16_t *>(lin.trellis);
    const dim3 g(grid, static_cast<uint32_t>(ks));
#define EXL3_I8_V3(TTV, KS_)                              \
    exl3GemvV3Int8<RES, TTV, KS_><<<g, 256, 0, stream>>>( \
            tr, lin.suh, lin.k, lin.K, tilesN, tileU16, xDev, yOut)
#define EXL3_I8_V3_KS(TTV)               \
    do {                                 \
        if (ks == 8) EXL3_I8_V3(TTV, 8); \
        else if (ks == 4)                \
            EXL3_I8_V3(TTV, 4);          \
        else if (ks == 2)                \
            EXL3_I8_V3(TTV, 2);          \
        else                             \
            EXL3_I8_V3(TTV, 1);          \
    } while (0)
    if (use == 4u) EXL3_I8_V3_KS(4);
    else if (use == 2u)
        EXL3_I8_V3_KS(2);
    else
        EXL3_I8_V3_KS(1);
#undef EXL3_I8_V3_KS
#undef EXL3_I8_V3
    if (ks > 1) {
        if (outDone != nullptr) {
            exl3GemvReduceOutTransform<<<lin.n / 128u, 32, 0, stream>>>(
                    yOut, lin.n, ks, lin.svh, yDev);
            *outDone = true;
        } else {
            const uint32_t nb = (lin.n + 255u) / 256u;
            exl3GemvK1Reduce<<<nb, 256, 0, stream>>>(yOut, lin.n, ks, yDev);
        }
    }
    return true;
}

bool launchGemvV3Int8(int tt, const Exl3FusedLinear &lin,
                      const float *xDev, float *yDev, cudaStream_t stream,
                      bool *outDone) {
    if (gemvInt8Mode() == 1)
        return launchGemvV3Int8Body<true>(tt, lin, xDev, yDev, stream, outDone);
    return launchGemvV3Int8Body<false>(tt, lin, xDev, yDev, stream, outDone);
}

template<int CB, int SP, int TTV>
inline void launchK1One(int dg, int ks, uint32_t grid,
                        const Exl3FusedLinear &lin, uint32_t tilesN,
                        uint32_t tileU16, const float *xDev, float *yDev,
                        cudaStream_t stream) {
    const uint16_t *tr = reinterpret_cast<const uint16_t *>(lin.trellis);
    if constexpr (SP == 8) {
        if (ks > 1) {
            // Only the production geometry (SPLIT=8) is instantiated:
            // it is the one that can be block-starved.
            const dim3 g(grid, static_cast<uint32_t>(ks));
            switch (ks) {
                case 8:
                    exl3GemvK1<CB, SP, TTV, 0, 8><<<g, 256, 0, stream>>>(
                            tr, lin.suh, lin.k, tilesN, tileU16, xDev, yDev);
                    return;
                case 4:
                    exl3GemvK1<CB, SP, TTV, 0, 4><<<g, 256, 0, stream>>>(
                            tr, lin.suh, lin.k, tilesN, tileU16, xDev, yDev);
                    return;
                default:
                    exl3GemvK1<CB, SP, TTV, 0, 2><<<g, 256, 0, stream>>>(
                            tr, lin.suh, lin.k, tilesN, tileU16, xDev, yDev);
                    return;
            }
        }
        if (dg == 1) {
            exl3GemvK1<CB, SP, TTV, 1><<<grid, 256, 0, stream>>>(
                    tr, lin.suh, lin.k, tilesN, tileU16, xDev, yDev);
            return;
        }
    }
    exl3GemvK1<CB, SP, TTV, 0><<<grid, 256, 0, stream>>>(
            tr, lin.suh, lin.k, tilesN, tileU16, xDev, yDev);
}

template<int CB>
bool launchGemvK1(int split, int tt, const Exl3FusedLinear &lin,
                  const float *xDev, float *yDev, cudaStream_t stream,
                  bool *outDone = nullptr) {
    if constexpr (CB == 2) {
        if (split == 8 && gemvInt8Mode() != 0 && gemvK1Diag() == 0) {
            if (launchGemvK1Int8(tt, lin, xDev, yDev, stream, outDone))
                return true;
        }
    }
    const uint32_t tilesN = lin.n / 16u;
    const uint32_t tileU16 = lin.tileU16;
    const uint32_t groups = 8u / static_cast<uint32_t>(split);
    const int dg = gemvK1Diag();
    // Tiles per warp.  Measured, not guessed: the widest TT that keeps
    // at least one block per SM wins on every production geometry
    // (see the ledger), because the per-chunk cost -- the k-side x
    // reads, the shuffle, the loop bookkeeping -- is amortised over TT
    // tiles instead of one.  TT=4 beat TT=2 by 13% on the 17408x5120
    // down projection even at 80 blocks, so the old ">=144 blocks"
    // floor was leaving that on the table.
    uint32_t use = (tt == 4) ? 4u : (tt == 2) ? 2u
                            : (tt == 1)       ? 1u
                                              : 0u;
    if (use == 0u) {
        use = 1u;
        for (uint32_t cand: {4u, 2u}) {
            const uint32_t perCand = groups * cand;
            if (tilesN % perCand != 0) continue;
            if (tilesN / perCand < 68u) continue;
            use = cand;
            break;
        }
    }
    const uint32_t per = groups * use;
    if (per == 0u || tilesN % per != 0) return false;
    const uint32_t grid = tilesN / per;
    if (grid == 0u) return false;
    // Block starvation: this grid is `grid` blocks of 8 warps, and the
    // kernel's rate tracks the number of 128 B warp requests it can
    // keep in flight, i.e. grid (see exl3GemvProbe's block-count
    // table).  Below two blocks per SM, buy blocks with a finer k
    // split instead of narrowing the request, which TT only trades
    // one-for-one.  The sum becomes sum_ks(sum_q ...) -- deterministic
    // but not V3's order -- so it is allowed only where the gate
    // already accepts re-association (TINYCODER_EXL3_LT != 0); LT=0
    // keeps the exact old order, which is what gate 2 pins.
    int ks = pickKsplit(grid, lin.k >> 7,
                        split == 8 && dg == 0 && gemvLtOn());
    float *yOut = yDev;
    if (ks > 1) {
        float *pb = gemvPartialBuf(static_cast<size_t>(ks) * lin.n);
        if (pb == nullptr) {
            ks = 1;// no scratch: keep the plain single-pass order
        } else {
            yOut = pb;
        }
    }
    if (use == 4u) {
        switch (split) {
            case 8:
                launchK1One<CB, 8, 4>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            case 4:
                launchK1One<CB, 4, 4>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            case 2:
                launchK1One<CB, 2, 4>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            default:
                launchK1One<CB, 1, 4>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
        }
    } else if (use == 2u) {
        switch (split) {
            case 8:
                launchK1One<CB, 8, 2>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            case 4:
                launchK1One<CB, 4, 2>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            case 2:
                launchK1One<CB, 2, 2>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            default:
                launchK1One<CB, 1, 2>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
        }
    } else {
        switch (split) {
            case 8:
                launchK1One<CB, 8, 1>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            case 4:
                launchK1One<CB, 4, 1>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            case 2:
                launchK1One<CB, 2, 1>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
            default:
                launchK1One<CB, 1, 1>(dg, ks, grid, lin, tilesN, tileU16, xDev, yOut, stream);
                break;
        }
    }
    if (ks > 1) {
        if (outDone != nullptr) {
            exl3GemvReduceOutTransform<<<lin.n / 128u, 32, 0, stream>>>(
                    yOut, lin.n, ks, lin.svh, yDev);
            *outDone = true;
        } else {
            const uint32_t nb = (lin.n + 255u) / 256u;
            exl3GemvK1Reduce<<<nb, 256, 0, stream>>>(yOut, lin.n, ks, yDev);
        }
    }
    return true;
}

template<int CB>
void launchGemvV2(int split, const Exl3FusedLinear &lin,
                  const float *xDev, float *yDev, cudaStream_t stream) {
    const uint32_t tilesN = lin.n / 16u;
    const uint32_t tileU16 = lin.tileU16;
#define LAUNCH_V2(SP)                                                            \
    do {                                                                         \
        const uint32_t grid = tilesN / (8u / (SP));                              \
        exl3GemvV2<CB, SP><<<grid, 256, 0, stream>>>(                            \
                reinterpret_cast<const uint16_t *>(lin.trellis), lin.suh, lin.k, \
                lin.K, tilesN, tileU16, xDev, yDev);                             \
    } while (0)
    switch (split) {
        case 8:
            LAUNCH_V2(8);
            break;
        case 4:
            LAUNCH_V2(4);
            break;
        case 2:
            LAUNCH_V2(2);
            break;
        default:
            LAUNCH_V2(1);
            break;
    }
#undef LAUNCH_V2
}

// V3 launcher: `tt` is the caller's tiles-per-warp request (0 = auto).
// Returns false when no V3 geometry divides this n, so gemvFused can
// fall back to V2 rather than launch a partial grid.
template<int CB>
bool launchGemvV3(int split, int tt, const Exl3FusedLinear &lin,
                  const float *xDev, float *yDev, cudaStream_t stream,
                  bool *outDone = nullptr) {
    if constexpr (CB == 2) {
        if (split == 8 && gemvInt8Mode() != 0) {
            if (launchGemvV3Int8(tt, lin, xDev, yDev, stream, outDone))
                return true;
        }
    }
    const uint32_t tilesN = lin.n / 16u;
    const uint32_t tileU16 = lin.tileU16;
    const uint32_t groups = 8u / static_cast<uint32_t>(split);
    uint32_t use = (tt == 4) ? 4u : (tt == 2) ? 2u
                            : (tt == 1)       ? 1u
                                              : 0u;
    if (use == 0u) {
        // Auto: depth costs blocks, so take 4 while two blocks per SM
        // (144 on this card) still fit, else 2, else 1.
        use = 1u;
        for (uint32_t cand: {4u, 2u}) {
            const uint32_t per = groups * cand;
            if (tilesN % per != 0) continue;
            if (tilesN / per < 144u) continue;
            use = cand;
            break;
        }
    }
    const uint32_t per = groups * use;
    if (per == 0u || tilesN % per != 0) return false;
    const uint32_t grid = tilesN / per;
    if (grid == 0u) return false;
    const int ks = pickKsplit(grid, lin.k >> 7, split == 8 && gemvLtOn());
    float *yOut = yDev;
    if (ks > 1) {
        float *pb = gemvPartialBuf(static_cast<size_t>(ks) * lin.n);
        if (pb == nullptr) return false;
        yOut = pb;
    }
#define LAUNCH_V3(SP, TT)                                                      \
    do {                                                                       \
        const dim3 g_(grid, static_cast<uint32_t>(ks));                        \
        const uint16_t *tr_ = reinterpret_cast<const uint16_t *>(lin.trellis); \
        if (ks == 8) {                                                         \
            exl3GemvV3<CB, SP, TT, 8><<<g_, 256, 0, stream>>>(                 \
                    tr_, lin.suh, lin.k, lin.K, tilesN, tileU16, xDev, yOut);  \
        } else if (ks == 4) {                                                  \
            exl3GemvV3<CB, SP, TT, 4><<<g_, 256, 0, stream>>>(                 \
                    tr_, lin.suh, lin.k, lin.K, tilesN, tileU16, xDev, yOut);  \
        } else if (ks == 2) {                                                  \
            exl3GemvV3<CB, SP, TT, 2><<<g_, 256, 0, stream>>>(                 \
                    tr_, lin.suh, lin.k, lin.K, tilesN, tileU16, xDev, yOut);  \
        } else {                                                               \
            exl3GemvV3<CB, SP, TT, 1><<<grid, 256, 0, stream>>>(               \
                    tr_, lin.suh, lin.k, lin.K, tilesN, tileU16, xDev, yOut);  \
        }                                                                      \
    } while (0)
    if (use == 4u) {
        switch (split) {
            case 8:
                LAUNCH_V3(8, 4);
                break;
            case 4:
                LAUNCH_V3(4, 4);
                break;
            case 2:
                LAUNCH_V3(2, 4);
                break;
            default:
                LAUNCH_V3(1, 4);
                break;
        }
    } else if (use == 2u) {
        switch (split) {
            case 8:
                LAUNCH_V3(8, 2);
                break;
            case 4:
                LAUNCH_V3(4, 2);
                break;
            case 2:
                LAUNCH_V3(2, 2);
                break;
            default:
                LAUNCH_V3(1, 2);
                break;
        }
    } else {
        switch (split) {
            case 8:
                LAUNCH_V3(8, 1);
                break;
            case 4:
                LAUNCH_V3(4, 1);
                break;
            case 2:
                LAUNCH_V3(2, 1);
                break;
            default:
                LAUNCH_V3(1, 1);
                break;
        }
    }
#undef LAUNCH_V3
    if (ks > 1) {
        if (outDone != nullptr) {
            exl3GemvReduceOutTransform<<<lin.n / 128u, 32, 0, stream>>>(
                    yOut, lin.n, ks, lin.svh, yDev);
            *outDone = true;
        } else {
            const uint32_t nb = (lin.n + 255u) / 256u;
            exl3GemvK1Reduce<<<nb, 256, 0, stream>>>(yOut, lin.n, ks, yDev);
        }
    }
    return true;
}
