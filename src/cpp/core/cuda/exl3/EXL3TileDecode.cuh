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

// Trellis tile decode into the rotated-basis weight matrix.
#pragma once

// ---- Integer-K lane shuffle (port of EXL3Codec::decodeTileNative) ----
// For K = 1..3 the CPU decodes 16-bit windows per lane and writes each
// (f[i], n[i]) pair into ADJACENT columns, which is not the layout
// c_perm encodes (columns 8 apart).  Ported verbatim so the GPU
// reconstruct/materialise reproduce the CPU reference matrix.
__device__ __forceinline__ uint32_t exl3NatFshift(uint32_t b, uint32_t a, int sh) {
    const uint64_t m = (static_cast<uint64_t>(a) << 32) | b;
    return static_cast<uint32_t>(m >> sh);
}
__device__ __forceinline__ uint32_t exl3NatBfe16(uint32_t x, int off) {
    return (x >> off) & 0xffffu;
}

__device__ __forceinline__ void exl3LaneFragNative(
        const uint32_t *__restrict__ p, uint32_t K, int codebook, int lane,
        float *f) {
    const int to = lane * 8;
    uint32_t w[8];
    if (K == 1) {
        const uint32_t i1 = static_cast<uint32_t>(to) >> 5;
        const uint32_t i0 = (i1 + 7u) & 7u;
        const uint32_t b = exl3NatFshift(ldTrellis32(&p[i1]), ldTrellis32(&p[i0]),
                                         static_cast<int>(static_cast<uint32_t>(~to) & 24u));
        w[7] = b & 0xffffu;
        for (int i = 6; i >= 0; --i) w[i] = exl3NatBfe16(b, 7 - i);
    } else if (K == 2) {
        const uint32_t i1 = static_cast<uint32_t>(to) >> 4;
        const uint32_t i0 = (i1 + 15u) & 15u;
        const uint32_t b = exl3NatFshift(ldTrellis32(&p[i1]), ldTrellis32(&p[i0]),
                                         static_cast<int>((static_cast<uint32_t>(~to) & 8u) << 1));
        w[7] = b & 0xffffu;
        for (int i = 6; i >= 0; --i) w[i] = exl3NatBfe16(b, 14 - 2 * i);
    } else {
        const int b1 = (to + 257) * 3;
        const int b2 = b1 + 21;
        const int i0 = (b1 - 16) / 32;
        const int i2 = (b2 - 1) / 32;
        const int s2 = (i2 + 1) * 32 - b2;
        const int nw = 3 * 256 / 32;
        const uint32_t a = ldTrellis32(&p[i0 % nw]);
        const uint32_t b = ldTrellis32(&p[i2 % nw]);
        w[7] = exl3NatFshift(b, a, s2);
        w[6] = w[7] >> 3;
        w[5] = w[6] >> 3;
        w[4] = w[5] >> 3;
        w[3] = exl3NatFshift(b, a, s2 + 12);
        w[2] = w[3] >> 3;
        w[1] = w[2] >> 3;
        w[0] = w[1] >> 3;
    }
    for (int i = 0; i < 8; ++i) {
        f[i] = decodeCode(static_cast<uint16_t>(w[i] & 0xffffu), codebook);
    }
}

// Compile-time codebook twin of exl3LaneFragNative: mul1 takes the
// dp4a-folded decode (bit-identical to decodeMul1 for all 65536
// windows, checked exhaustively against the reference).
template<int CB>
__device__ __forceinline__ void exl3LaneFragNativeT(
        const uint32_t *__restrict__ p, uint32_t K, int lane, float *f) {
    const int to = lane * 8;
    uint32_t w[8];
    if (K == 1) {
        const uint32_t i1 = static_cast<uint32_t>(to) >> 5;
        const uint32_t i0 = (i1 + 7u) & 7u;
        const uint32_t b = exl3NatFshift(ldTrellis32(&p[i1]), ldTrellis32(&p[i0]),
                                         static_cast<int>(static_cast<uint32_t>(~to) & 24u));
        w[7] = b & 0xffffu;
        for (int i = 6; i >= 0; --i) w[i] = exl3NatBfe16(b, 7 - i);
    } else if (K == 2) {
        const uint32_t i1 = static_cast<uint32_t>(to) >> 4;
        const uint32_t i0 = (i1 + 15u) & 15u;
        const uint32_t b = exl3NatFshift(ldTrellis32(&p[i1]), ldTrellis32(&p[i0]),
                                         static_cast<int>((static_cast<uint32_t>(~to) & 8u) << 1));
        w[7] = b & 0xffffu;
        for (int i = 6; i >= 0; --i) w[i] = exl3NatBfe16(b, 14 - 2 * i);
    } else {
        const int b1 = (to + 257) * 3;
        const int b2 = b1 + 21;
        const int i0 = (b1 - 16) / 32;
        const int i2 = (b2 - 1) / 32;
        const int s2 = (i2 + 1) * 32 - b2;
        const int nw = 3 * 256 / 32;
        const uint32_t a = ldTrellis32(&p[i0 % nw]);
        const uint32_t b = ldTrellis32(&p[i2 % nw]);
        w[7] = exl3NatFshift(b, a, s2);
        w[6] = w[7] >> 3;
        w[5] = w[6] >> 3;
        w[4] = w[5] >> 3;
        w[3] = exl3NatFshift(b, a, s2 + 12);
        w[2] = w[3] >> 3;
        w[1] = w[2] >> 3;
        w[0] = w[1] >> 3;
    }
    for (int i = 0; i < 8; ++i) {
        const uint32_t win = w[i] & 0xffffu;
        f[i] = (CB == 2) ? decodeMul1Fold(win) : decodeCode(win, CB);
    }
}

// Half-output twin for the RAW path: writes the decoded weight straight to
// fp16, so materialise is read-trellis + write-fp16 with no 10.6 GB F32
// staging write/read pair (profile: 54% of the batch path before this).
// Eight tiles per 256-thread block (one warp each).  A single warp per block
// left the SM under-occupied and the decode latency-bound (it was 32% of
// prefill); this keeps eight warps resident with independent work.
// Each warp walks TILES_PER_WARP independent tiles with the loop unrolled, so
// the trellis loads of all of them are in flight at once.  The decode was
// bound by memory-level parallelism, not occupancy: one 32-byte sector per
// tile left too few outstanding requests to hide DRAM latency (more warps and
// more active lanes both measured neutral).
template<int TILES_PER_WARP, int CB>
__global__ void decodeTilesIntNativeH(const uint16_t *__restrict__ packed, uint32_t K,
                                      uint32_t tilesN, uint32_t tileU16,
                                      __half *__restrict__ recon, uint32_t n,
                                      uint32_t nTiles) {
    // One warp per 16x16 tile.  All 32 lanes decode (one 8-weight
    // fragment each) instead of only the 16 even-fragment lanes, and
    // the decoded tile is staged through padded shared memory so the
    // write to the [k][n] fp16 matrix is one 16-byte vector store per
    // lane: two adjacent lanes fill each 32-byte row segment, the whole
    // warp writes 16 full 32-byte sectors per instruction.  The old
    // direct store touched 4 rows with 4-byte stores per instruction
    // (half a sector per row) and was the prefill materialise limit.
    // Padded row stride 24 halfs (48 B) keeps every row 16-byte
    // aligned for the uint4 read while spreading banks.
    __shared__ __half sTile[8][16][24];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t laneId = threadIdx.x & 31;
    const uint32_t warpsPerGrid = gridDim.x * (blockDim.x >> 5);
    for (uint32_t tile = blockIdx.x * (blockDim.x >> 5) + warp;
         tile < nTiles; tile += warpsPerGrid * TILES_PER_WARP) {
        const uint32_t ki = tile / tilesN;
        const uint32_t ni = tile % tilesN;
        const uint32_t *p = reinterpret_cast<const uint32_t *>(
                packed + static_cast<size_t>(tile) * tileU16);
        const int lane = static_cast<int>(laneId);
        float f[8];
        exl3LaneFragNativeT<CB>(p, K, lane, f);
        // laneArg 0..31: bit 2 selects the "n" half of the pair
        // (column 2*c + 1) versus the "f" half (column 2*c).
        const int c0 = lane >> 3;
        const int c1 = c0 + 4;
        const int colLo = 2 * c0 + ((lane >> 2) & 1);
        const int colHi = 2 * c1 + ((lane >> 2) & 1);
        const int r0 = (lane & 3) * 2;
        const int rows[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
        __half *ts = &sTile[warp][0][0];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ts[rows[i] * 24 + colLo] = __float2half_rn(f[i]);
            ts[rows[i] * 24 + colHi] = __float2half_rn(f[4 + i]);
        }
        __syncwarp();
        const uint32_t r = laneId >> 1;
        const uint32_t c = laneId & 1u;
        const uint4 val = *reinterpret_cast<const uint4 *>(
                &sTile[warp][r][c * 8u]);
        __half *dst = recon + static_cast<size_t>(ki * 16u + r) * n +
                      ni * 16u + c * 8u;
        *reinterpret_cast<uint4 *>(dst) = val;
        __syncwarp();
    }
}

// One warp per tile: lane 0..31, lanes with bit 2 set are the "n" half of
// lane&~4 and are loaded by their partner's loop iteration.
__global__ void decodeTilesIntNative(const uint16_t *__restrict__ packed, uint32_t K,
                                     int codebook, uint32_t tilesN, uint32_t tileU16,
                                     float *__restrict__ recon, uint32_t n) {
    const uint32_t tile = blockIdx.x;
    const uint32_t ki = tile / tilesN;
    const uint32_t ni = tile % tilesN;
    const uint32_t *p = reinterpret_cast<const uint32_t *>(
            packed + static_cast<size_t>(tile) * tileU16);
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= 32 || (lane & 4) != 0) return;
    float f[8];
    float nn[8];
    exl3LaneFragNative(p, K, codebook, lane, f);
    exl3LaneFragNative(p, K, codebook, lane + 4, nn);
    const int r0 = (lane % 4) * 2;
    const int c0 = lane / 8;
    const int c1 = c0 + 4;
    // Rows are r0, r0+1, r0+8, r0+9 (the tensor-core half split), NOT
    // four consecutive rows.
    const int rows[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
    for (int i = 0; i < 4; ++i) {
        float *row = recon + static_cast<size_t>(ki * 16u + rows[i]) * n + ni * 16u;
        row[c0 * 2 + 0] = f[i];
        row[c0 * 2 + 1] = nn[i];
        row[c1 * 2 + 0] = f[4 + i];
        row[c1 * 2 + 1] = nn[4 + i];
    }
}

// ---- Decode one tile grid into the rotated-basis weight [k][n] ----
// Grid: one block per (ki, ni) tile, 256 threads (one per code).
__global__ void decodeTilesInt(const uint16_t *__restrict__ packed, uint32_t K,
                               int codebook, uint32_t tilesN, uint32_t tileU16,
                               float *__restrict__ recon, uint32_t n) {
    const uint32_t tile = blockIdx.x;
    const uint32_t ki = tile / tilesN;
    const uint32_t ni = tile % tilesN;
    const uint16_t *t = packed + static_cast<size_t>(tile) * tileU16;
    const uint32_t j = threadIdx.x;// 0..255
    const uint16_t code = unpackCode(t, K, j);
    const float v = decodeCode(code, codebook);
    const uint32_t rmIdx = c_perm[j];// r*16 + c
    const uint32_t r = rmIdx >> 4;
    const uint32_t cc = rmIdx & 15u;
    recon[(static_cast<size_t>(ki) * 16 + r) * n + ni * 16 + cc] = v;
}

__global__ void decodeTilesFrac(const uint16_t *__restrict__ packed, uint32_t KA,
                                uint32_t tilesN, uint32_t tileU16,
                                float *__restrict__ recon, uint32_t n) {
    const uint32_t tile = blockIdx.x;
    const uint32_t ki = tile / tilesN;
    const uint32_t ni = tile % tilesN;
    const uint16_t *t = packed + static_cast<size_t>(tile) * tileU16;
    const uint32_t j = threadIdx.x;
    const uint16_t code = unpackCodeFrac(t, KA, j);
    const float v = decodeMul1(code);
    const uint32_t rmIdx = c_perm[j];
    const uint32_t r = rmIdx >> 4;
    const uint32_t cc = rmIdx & 15u;
    recon[(static_cast<size_t>(ki) * 16 + r) * n + ni * 16 + cc] = v;
}

// Fused decode + WMMA GEMM, register-blocked in n and software-pipelined.
//
// A block covers WARPS*16 rows of A and NT*16 columns of B.  v2 covered only
// 16 columns, so every block re-read the whole A matrix: (n/16) x seq x k
// halfs = 3.2 GB per forward at k=5120/n=10240, which was measured to be the
// dominant cost (widening m instead of n changed nothing, ruling out decode
// amplification).  With NT accumulators per warp one A fragment load feeds
// NT MMAs, so A traffic drops by NT.
//
// Decode: NT*KC trellis tiles per k-chunk are decoded into shared memory and
// shared by all warps in the block (one decode per tile per block).  Both
// HALF-warps decode a different tile -- v2 fed lane 16..31 through the same
// lane index as lane 0..15 and simply duplicated their work, so half the
// decode throughput was being thrown away.
//
// Pipeline (this is what makes it competitive): with the barriers in the
// decode-then-MMA form, every chunk paid the FULL latency of its A-fragment
// loads and of the trellis loads before any MMA could issue -- measured as
// 0.7 ms of pure stall per 5120x10240 matrix, more than the MMA itself.
// Both operand sources are therefore fetched one chunk ahead:
//   * B tiles are decoded into a double-buffered smem pair, chunk c+1 while
//     chunk c is still being consumed;
//   * A fragments live in registers as a two-deep pair, so the global loads
//     issued for chunk c+1 are in flight for the whole of chunk c's MMA.
// The two buffers also cut the barrier count to one per chunk.
//
// The epilogue stages each accumulator tile through smem and copies only the
// rows below m, so a partial row strip cannot write past y (v1's bug).
// MLOOP: how many m-strips (of WARPS warps each) one block covers.  With
// MLOOP*WARPS*16 >= seqLen a block spans the whole activation matrix, so
// every trellis tile is decoded exactly once per k-chunk instead of once
// per m-block (the 4x duplication that made the fused kernel lose to the
// materialise+cuBLAS path).  MLOOP > 1 loads A inside the MMA stage: the
// two-deep A preload would otherwise cost MLOOP*KC fragments of registers.
