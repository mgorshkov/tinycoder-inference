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

#include "SIMDMatMulVec.hpp"
#include "GGMLDequantize.hpp"
#include "SIMDMatMulVecInternal.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <mutex>
#include <utility>

// Runtime ISA detection (scalar on non-x86).
#include "CpuFeatures.hpp"

// llama-compatible Q4_K x8 / Q8_K x4 packing and the scalar reference GEMM.

namespace tinycoder {
    namespace {
        std::mutex g_m;
        std::vector<std::pair<const uint8_t *, const uint8_t *>> g_r;
    }// namespace
    void registerQ4KX8(const uint8_t *a, const uint8_t *b) {
        if (!a || !b) return;
        std::lock_guard<std::mutex> l(g_m);
        g_r.emplace_back(a, b);
    }
    const uint8_t *lookupQ4KX8(const uint8_t *a) {
        for (const auto &e: g_r)
            if (e.first == a) return e.second;
        return nullptr;
    }

    // ---- llama-compatible Q4_K x8 / Q8_K x4 packing + reference GEMM ----
    std::vector<uint8_t> repackQ4Kx8(const uint8_t *src, uint32_t rows,
                                     uint32_t cols) {
        std::vector<uint8_t> out;
        if (src == nullptr || rows == 0 || cols == 0 || (rows % 8) != 0 ||
            (cols % 256) != 0) {
            return out;
        }
        const uint32_t blocks = cols / 256;
        const size_t rowStride = static_cast<size_t>(blocks) * 144;
        out.resize(static_cast<size_t>(rows / 8) * blocks * sizeof(BlockQ4Kx8));
        for (uint32_t t = 0; t < rows / 8; ++t) {
            for (uint32_t l = 0; l < blocks; ++l) {
                auto *o = reinterpret_cast<BlockQ4Kx8 *>(
                        out.data() +
                        (static_cast<size_t>(t) * blocks + l) * sizeof(BlockQ4Kx8));
                const uint8_t *in[8];
                for (int j = 0; j < 8; ++j) {
                    in[j] = src + (static_cast<size_t>(t) * 8 + j) * rowStride +
                            static_cast<size_t>(l) * 144;
                    o->d[j] = *reinterpret_cast<const uint16_t *>(in[j]);
                    o->dmin[j] = *reinterpret_cast<const uint16_t *>(in[j] + 2);
                }
                for (int i = 0; i < 128; ++i) {
                    std::memcpy(o->qs + i * 8, in[i % 8] + 16 + (i / 8) * 8, 8);
                }
                uint8_t s[8], m[8];
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        s[j] = in[j][4 + i] & 63;
                        m[j] = in[j][4 + i + 4] & 63;
                    }
                    uint8_t *sc = o->scales + i * 12;
                    for (int j = 0; j < 4; ++j) {
                        sc[j] = static_cast<uint8_t>((s[j] & 63) |
                                                     ((s[j + 4] & 48) << 2));
                        sc[4 + j] = static_cast<uint8_t>((m[j] & 63) |
                                                         ((m[j + 4] & 48) << 2));
                        sc[8 + j] = static_cast<uint8_t>((s[j + 4] & 15) |
                                                         ((m[j + 4] & 15) << 4));
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        s[j] = static_cast<uint8_t>(((in[j][4 + i] & 192) >> 2) |
                                                    (in[j][4 + i + 8] & 15));
                        m[j] = static_cast<uint8_t>(
                                ((in[j][4 + i + 4] & 192) >> 2) |
                                ((in[j][4 + i + 8] & 240) >> 4));
                    }
                    uint8_t *sc = o->scales + 48 + i * 12;
                    for (int j = 0; j < 4; ++j) {
                        sc[j] = static_cast<uint8_t>((s[j] & 63) |
                                                     ((s[j + 4] & 48) << 2));
                        sc[4 + j] = static_cast<uint8_t>((m[j] & 63) |
                                                         ((m[j + 4] & 48) << 2));
                        sc[8 + j] = static_cast<uint8_t>((s[j + 4] & 15) |
                                                         ((m[j + 4] & 15) << 4));
                    }
                }
            }
        }
        return out;
    }

    void packQ8Kx4(const Q8KBlock *q8PerToken, uint32_t nTokens,
                   uint32_t blocksPerRow, uint8_t *dst) {
        for (uint32_t y = 0; y < nTokens / 4; ++y) {
            const Q8KBlock *tok[4];
            for (int m = 0; m < 4; ++m) {
                tok[m] = q8PerToken + (static_cast<size_t>(y) * 4 + m) * blocksPerRow;
            }
            for (uint32_t l = 0; l < blocksPerRow; ++l) {
                auto *o = reinterpret_cast<BlockQ8Kx4 *>(
                        dst + (static_cast<size_t>(y) * blocksPerRow + l) *
                                      sizeof(BlockQ8Kx4));
                for (int m = 0; m < 4; ++m) {
                    o->d[m] = tok[m][l].d;
                    for (uint32_t g = 0; g < 4; ++g) {
                        for (uint32_t w = 0; w < 4; ++w) {
                            for (uint32_t i = 0; i < 8; ++i) {
                                o->qs[g * 256 + w * 32 + m * 8 + i] =
                                        tok[m][l].qs[64 * g + 8 * w + i];
                                o->qs[g * 256 + 128 + w * 32 + m * 8 + i] =
                                        tok[m][l].qs[64 * g + 32 + 8 * w + i];
                            }
                        }
                    }
                    for (uint32_t t = 0; t < 4; ++t)
                        for (uint32_t p = 0; p < 2; ++p)
                            for (uint32_t j = 0; j < 2; ++j)
                                o->bsums[16 * t + 4 * m + 2 * p + j] =
                                        tok[m][l].bsums[4 * t + 2 * p + j];
                }
            }
        }
    }

    void gemmQ4Kx8Generic(const uint8_t *Wx8, const uint8_t *q8x4,
                          uint32_t nTokens, uint32_t rows, uint32_t cols,
                          float *out) {
        static const uint32_t kmask1 = 0x3f3f3f3f;
        static const uint32_t kmask2 = 0x0f0f0f0f;
        static const uint32_t kmask3 = 0x03030303;
        if ((nTokens % 4) != 0 || (rows % 8) != 0 || (cols % 256) != 0) return;
        const uint32_t blocks = cols / 256;
        for (uint32_t y = 0; y < nTokens / 4; ++y) {
            const auto *a = reinterpret_cast<const BlockQ8Kx4 *>(q8x4) +
                            static_cast<size_t>(y) * blocks;
            for (uint32_t x = 0; x < rows / 8; ++x) {
                const auto *b = reinterpret_cast<const BlockQ4Kx8 *>(Wx8) +
                                static_cast<size_t>(x) * blocks;
                float sumf[4][8], sum_minf[4][8];
                uint32_t utmp[32];
                for (int m = 0; m < 4; ++m)
                    for (int j = 0; j < 8; ++j) sumf[m][j] = sum_minf[m][j] = 0.0f;
                for (uint32_t l = 0; l < blocks; ++l) {
                    for (int sb = 0; sb < 8; ++sb) {
                        std::memcpy(utmp + sb * 4, b[l].scales + sb * 12, 12);
                        utmp[sb * 4 + 3] =
                                ((utmp[sb * 4 + 2] >> 4) & kmask2) |
                                (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                        const uint32_t uaux = utmp[sb * 4 + 1] & kmask1;
                        utmp[sb * 4 + 1] =
                                (utmp[sb * 4 + 2] & kmask2) |
                                (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                        utmp[sb * 4 + 2] = uaux;
                        utmp[sb * 4 + 0] &= kmask1;
                    }
                    for (uint32_t k = 0; k < 16; ++k) {
                        const uint8_t *scales_0 =
                                reinterpret_cast<uint8_t *>(utmp) + (k / 4) * 32;
                        const uint8_t *scales_1 = scales_0 + 16;
                        for (int m = 0; m < 4; ++m) {
                            for (int j = 0; j < 8; ++j) {
                                int sumi = 0;
                                for (int i = 0; i < 8; ++i) {
                                    const int v0 = b[l].qs[k * 64 + j * 8 + i] & 0xF;
                                    const int v1 = b[l].qs[k * 64 + j * 8 + i] >> 4;
                                    const int x0 =
                                            a[l].qs[(k >> 2) * 256 + (k % 4) * 32 +
                                                    m * 8 + i];
                                    const int x1 =
                                            a[l].qs[(k >> 2) * 256 + 128 +
                                                    (k % 4) * 32 + m * 8 + i];
                                    sumi += v0 * x0 * scales_0[j] +
                                            v1 * x1 * scales_1[j];
                                }
                                sumf[m][j] += static_cast<float>(sumi) *
                                              GGMLDequantize::halfToFloatBranchFree(b[l].d[j]) *
                                              a[l].d[m];
                            }
                        }
                    }
                    for (int sb = 0; sb < 8; ++sb) {
                        const uint8_t *mins =
                                reinterpret_cast<uint8_t *>(utmp) + 8 + sb * 16;
                        for (int m = 0; m < 4; ++m) {
                            const int16_t *bsums =
                                    a[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                            for (int j = 0; j < 8; ++j) {
                                sum_minf[m][j] +=
                                        static_cast<float>(mins[j]) *
                                        static_cast<float>(bsums[0] + bsums[1]) *
                                        GGMLDequantize::halfToFloatBranchFree(b[l].dmin[j]) *
                                        a[l].d[m];
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; ++m) {
                    for (int j = 0; j < 8; ++j) {
                        out[(static_cast<size_t>(y) * 4 + m) * rows + x * 8 + j] =
                                sumf[m][j] - sum_minf[m][j];
                    }
                }
            }
        }
    }

}// namespace tinycoder
