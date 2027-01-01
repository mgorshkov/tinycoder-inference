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

// Shared device helpers of EXL3Kernels.cu: the permutation table, the module stream and one-shot init, and the codebook decode.
#pragma once

// ---- Device tensor-core permutation (packed index -> row-major) ----
// Mirror of EXL3Codec::tensorCorePerm() (quantize.py tensor_core_perm).
__constant__ uint8_t c_perm[256];

void ensurePermTable() {
    static std::once_flag once;
    std::call_once(once, [] {
        uint8_t t[256] = {0};
        for (int tile = 0; tile < 32; ++tile) {
            const int r0 = (tile % 4) * 2;
            const int r1 = r0 + 1;
            const int r2 = r0 + 8;
            const int r3 = r0 + 9;
            const int c0 = tile / 4;
            const int c1 = c0 + 8;
            t[tile * 8 + 0] = static_cast<uint8_t>(r0 * 16 + c0);
            t[tile * 8 + 1] = static_cast<uint8_t>(r1 * 16 + c0);
            t[tile * 8 + 2] = static_cast<uint8_t>(r2 * 16 + c0);
            t[tile * 8 + 3] = static_cast<uint8_t>(r3 * 16 + c0);
            t[tile * 8 + 4] = static_cast<uint8_t>(r0 * 16 + c1);
            t[tile * 8 + 5] = static_cast<uint8_t>(r1 * 16 + c1);
            t[tile * 8 + 6] = static_cast<uint8_t>(r2 * 16 + c1);
            t[tile * 8 + 7] = static_cast<uint8_t>(r3 * 16 + c1);
        }
        cudaMemcpyToSymbol(c_perm, t, 256);
    });
}

cudaStream_t &stream() {
    static cudaStream_t s = nullptr;
    return s;
}
std::once_flag &initFlag() {
    static std::once_flag f;
    return f;
}
bool g_ok = false;
std::string g_initErr;

bool initOnce() {
    std::call_once(initFlag(), [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            g_initErr = "no CUDA device";
            g_ok = false;
            return;
        }
        if (cudaStreamCreateWithFlags(&stream(), cudaStreamNonBlocking) !=
            cudaSuccess) {
            g_initErr = "cudaStreamCreate failed";
            g_ok = false;
            return;
        }
        ensurePermTable();
        g_ok = true;
    });
    return g_ok;
}

// ---- Codebook decode (device mirror of EXL3Codec) ----
__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}
// Named word-load helpers for the fused-GEMM load sites (plain cached
// loads; a seam for experimenting with cache hints).
__device__ __forceinline__ uint32_t ldTrellis32(const uint32_t *p) {
    return *p;
}
__device__ __forceinline__ uint32_t ldPersist32(const uint32_t *p) {
    return *p;
}
__device__ __forceinline__ float decode3INST(uint32_t x) {
    x = x * 89226354u + 64248484u;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    return h2f(static_cast<uint16_t>(x & 0xffff)) +
           h2f(static_cast<uint16_t>(x >> 16));
}
__device__ __forceinline__ float decodeMcG(uint32_t x) {
    x = x * 0xCBAC1FEDu;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    return h2f(static_cast<uint16_t>(x & 0xffff)) +
           h2f(static_cast<uint16_t>(x >> 16));
}
__device__ __forceinline__ float decodeMul1(uint32_t x) {
    x = x * 0x83DCD12Du;
    uint32_t sum = 0x6400u + (x & 0xff) + ((x >> 8) & 0xff) +
                   ((x >> 16) & 0xff) + ((x >> 24) & 0xff);
    const float kInv = h2f(0x1eee);
    const float kBias = h2f(0xc931);
    return h2f(static_cast<uint16_t>(sum)) * kInv + kBias;
}
// decodeMul1, folded to one IMAD + one dp4a.
//
// mul1's value is h2f(0x6400 + S) with S the four-byte sum of
// w*0x83DCD12D.  A dp4a with a 0x01010101 multiplicand and a 0x6400
// accumulator computes S + 0x6400 in 32 bits, so its low half is
// exactly the uint16_t payload decodeMul1() passes to h2f().  The same
// fold has been in the K=1 kernel since it was written
// (decodeWindowK1<2> below); this exposes it to the K=2/K=3 path.
//
// Bit-identical to decodeMul1() above for all 65536 windows of `w`
// (checked exhaustively, /tmp-verified with this file's flags): the two
// paths differ only in how they reach that payload.
//
// Two details this depends on, neither of them incidental:
//  * the UNSIGNED __dp4a overload, which reads each byte as 0..255.
//    With the signed overload the negative bytes subtract 256 each and
//    61437 of 65536 windows decode to a different value -- measured,
//    not assumed.  The overload is picked by argument type, so `w` must
//    stay uint32_t.
//  * 0x6400 + S is NOT exactly representable in fp16 (S <= 1020 puts it
//    at 25600..26620, where fp16 has 16-ulp spacing); it is *rounded*,
//    identically on both paths, which is all bit-identity needs.  An
//    earlier version of this comment claimed exactness -- the fold was
//    right, the reason was wrong.
//
// --use_fast_math contracts f*kInv + kBias to FFMA, which is what
// fmaf() is.
__device__ __forceinline__ float decodeMul1Fold(uint32_t w) {
    const uint32_t bits = __dp4a(w * 0x83DCD12Du, 0x01010101u, 0x6400u);
    return fmaf(h2f(static_cast<uint16_t>(bits)), h2f(0x1eee), h2f(0xc931));
}
// The same dp4a payload without the affine: h2f(0x6400+S) = 1024+S.
// Split mul1 as f = h*kInv + kBias and factor the activation-side
// constants out of the per-weight loop: xh is pre-scaled by kInv in
// the FWHT (cheap, once per k element) and the constant kBias term is
// added once per output column as kBias * sum(xh).  This removes one
// FFMA per weight from the hot loop.  Algebraically identical; rounding
// differs only in the association of the constant scale.
__device__ __forceinline__ float decodeMul1H(uint32_t w) {
    const uint32_t bits = __dp4a(w * 0x83DCD12Du, 0x01010101u, 0x6400u);
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}
__device__ __forceinline__ float decodeCode(uint32_t code, int codebook) {
    if (codebook == 1) return decodeMcG(code);
    if (codebook == 2) return decodeMul1(code);
    return decode3INST(code);
}

// One thread unpacks one code (j = threadIdx.x < 256).
__device__ __forceinline__ uint16_t unpackCode(const uint16_t *packed, uint32_t K,
                                               uint32_t j) {
    const uint32_t mask = (K >= 16) ? 0xFFFFu : ((1u << K) - 1u);
    const uint32_t nWords = 8u * K;
    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(packed);
    const uint32_t pos = j * K;
    const uint32_t word = pos >> 5;
    const uint32_t within = pos & 31;
    const uint32_t lo = w32[word];
    const uint32_t hi = w32[(word + 1) % nWords];
    const uint64_t merged = static_cast<uint64_t>(lo) |
                            (static_cast<uint64_t>(hi) << 32);
    return static_cast<uint16_t>((merged >> within) & mask);
}

// Half-integer bitrate: code j is (KA+1) bits when j is even, KA when odd.
__device__ __forceinline__ uint16_t unpackCodeFrac(const uint16_t *packed,
                                                   uint32_t KA, uint32_t j) {
    const uint32_t K = KA + 1;
    const uint32_t nWords = 8u * K;
    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(packed);
    const uint32_t eCnt = (j + 1u) / 2u;// even j' < j
    const uint32_t oCnt = j / 2u;       // odd  j' < j
    const uint32_t bitpos = eCnt * (KA + 1u) + oCnt * KA;
    const uint32_t width = (j % 2u == 0u) ? (KA + 1u) : KA;
    const uint32_t mask = (width >= 32u) ? 0xFFFFFFFFu : ((1u << width) - 1u);
    const uint32_t word = bitpos >> 5;
    const uint32_t within = bitpos & 31;
    const uint32_t lo = w32[word];
    const uint32_t hi = w32[(word + 1) % nWords];
    const uint64_t merged = static_cast<uint64_t>(lo) |
                            (static_cast<uint64_t>(hi) << 32);
    return static_cast<uint16_t>((merged >> within) & mask);
}
