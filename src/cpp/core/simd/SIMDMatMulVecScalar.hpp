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

#pragma once

#include "SIMDMatMulVec.hpp"
#include "GGMLDequantize.hpp"
#include "SIMDMatMulVecInternal.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// Runtime ISA detection (scalar on non-x86).
#include "CpuFeatures.hpp"

namespace tinycoder::simd_scalar {


    inline void accumulateFMA_Scalar(float *local, const float *blockOut, float alpha,
                                     uint32_t n) {
        for (uint32_t j = 0; j < n; ++j) {
            local[j] += alpha * blockOut[j];
        }
    }

    inline float dotProductFMA_Scalar(const float *hidden, const float *blockOut,
                                      uint32_t n) {
        double sum = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            sum += static_cast<double>(hidden[j]) * blockOut[j];
        }
        return static_cast<float>(sum);
    }

    // ---- Scalar F16 dot product ----
    // Computes dot(hidden, W) where W is stored as FP16 (uint16_t).
    // Converts FP16 to float on-the-fly.
    inline float dotProductFMA_F16_Scalar(const float *hidden, const uint16_t *W_f16,
                                          uint32_t n) {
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
        double sum = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            sum += static_cast<double>(hidden[j]) * halfToFloat(W_f16[j]);
        }
        return static_cast<float>(sum);
    }

    inline void rmsNorm_Scalar(const float *x, float *out, const float *weight,
                               uint32_t n, float eps) {
        double sumSq = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            sumSq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        // ggml computes scale = 1/sqrtf(mean + eps) -- eps INSIDE the sqrt.
        float invRms = 1.0f / (std::sqrt(static_cast<float>(sumSq / static_cast<double>(n)) + eps));
        for (uint32_t i = 0; i < n; ++i) {
            out[i] = x[i] * invRms * weight[i];
        }
    }

    inline void softmax_Scalar(float *x, uint32_t n) {
        float maxVal = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < n; ++i) {
            if (x[i] > maxVal) maxVal = x[i];
        }
        double sumExp = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            sumExp += static_cast<double>(std::exp(static_cast<double>(x[i] - maxVal)));
        }
        float invSum = static_cast<float>(1.0 / sumExp);
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = static_cast<float>(std::exp(static_cast<double>(x[i] - maxVal))) * invSum;
        }
    }

    inline void silu_Scalar(float *x, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = x[i] / (1.0f + std::exp(-x[i]));
        }
    }

    inline void swiGLU_Scalar(float *x, const float *y, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            float siluVal = x[i] / (1.0f + std::exp(-x[i]));
            x[i] = siluVal * y[i];
        }
    }

    inline void add_Scalar(float *x, const float *y, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            x[i] += y[i];
        }
    }

    inline void scaledAdd_Scalar(float *y, const float *x, float a, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) y[i] += a * x[i];
    }

    inline void scale_Scalar(float *x, float alpha, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            x[i] *= alpha;
        }
    }

    // ---- Scalar Q2_K fused dot product ----
    inline float dotProductQ2_K_Scalar(const uint8_t *blockData, const float *x) {
        // Q2_K block layout (84 bytes):
        //   Offset 0-15:   scales[16] (16 bytes, 4-bit quantized scales and mins)
        //   Offset 16-79:  qs[64]   (64 bytes, 2-bit quantized data)
        //   Offset 80-81:  d        (2 bytes, fp16 - super-block scale)
        //   Offset 82-83:  dmin     (2 bytes, fp16 - super-block min)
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

        float d = halfToFloat(*(const uint16_t *) (blockData + 80));
        float dmin = halfToFloat(*(const uint16_t *) (blockData + 82));
        const uint8_t *scales = blockData;
        const uint8_t *q = blockData + 16;

        double dot = 0.0;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF);
                float ml = dmin * (sc >> 4);
                double sum_xq = 0.0, sum_x = 0.0;
                for (int l = 0; l < 16; ++l) {
                    float xv = x[n + j * 32 + l];
                    int8_t quant = (int8_t) ((q[l] >> shift) & 3);
                    sum_xq += static_cast<double>(xv) * quant;
                    sum_x += static_cast<double>(xv);
                }
                dot += static_cast<double>(dl) * sum_xq - static_cast<double>(ml) * sum_x;

                sc = scales[is++];
                dl = d * (sc & 0xF);
                ml = dmin * (sc >> 4);
                sum_xq = 0.0;
                sum_x = 0.0;
                for (int l = 0; l < 16; ++l) {
                    float xv = x[n + j * 32 + 16 + l];
                    int8_t quant = (int8_t) ((q[l + 16] >> shift) & 3);
                    sum_xq += static_cast<double>(xv) * quant;
                    sum_x += static_cast<double>(xv);
                }
                dot += static_cast<double>(dl) * sum_xq - static_cast<double>(ml) * sum_x;

                shift += 2;
            }
            q += 32;
        }
        return static_cast<float>(dot);
    }

    // ---- Scalar pre-packed Q2_K fused dot product ----
    // Pre-packed blocks have qs_expanded[256] (bytes 0-3) in element order,
    // eliminating the 2-bit extraction overhead.
    inline float dotProductQ2_K_PrePacked_Scalar(const uint8_t *prepackedBlock, const float *x) {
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

        float d = halfToFloat(*(const uint16_t *) (prepackedBlock + 16));
        float dmin = halfToFloat(*(const uint16_t *) (prepackedBlock + 18));
        const uint8_t *scales = prepackedBlock;
        const uint8_t *qs_expanded = prepackedBlock + 20;

        double dot = 0.0;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            for (int j = 0; j < 4; ++j) {
                // qs_expanded is in element order: the 128-element chunk at
                // offset n holds four 32-element sub-chunks, and sub-chunk j
                // starts at j*32 within it.  (The pointer advances by 128 per
                // chunk.)  Omitting the j*32 term re-read sub-chunk 0 four
                // times and made the scalar path disagree with the vector
                // kernels; the Q2_K parity tests catch it on a non-AVX2 host.
                const int off = j * 32;
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF);
                float ml = dmin * (sc >> 4);
                double sum_xq = 0.0, sum_x = 0.0;
                int base = n + j * 32;
                for (int l = 0; l < 16; ++l) {
                    sum_xq += static_cast<double>(x[base + l]) * qs_expanded[off + l];
                    sum_x += static_cast<double>(x[base + l]);
                }
                dot += static_cast<double>(dl) * sum_xq - static_cast<double>(ml) * sum_x;

                sc = scales[is++];
                dl = d * (sc & 0xF);
                ml = dmin * (sc >> 4);
                sum_xq = 0.0;
                sum_x = 0.0;
                for (int l = 0; l < 16; ++l) {
                    sum_xq += static_cast<double>(x[base + 16 + l]) *
                              qs_expanded[off + 16 + l];
                    sum_x += static_cast<double>(x[base + 16 + l]);
                }
                dot += static_cast<double>(dl) * sum_xq - static_cast<double>(ml) * sum_x;
            }
            qs_expanded += 128;
        }
        return static_cast<float>(dot);
    }

    // ---- Scalar Q8_K × Q8_K dot product ----
    // Computes dot(x, w) where both x and w are Q8_K blocks (256 int8 values +
    // a block scale). Result = x.d * w.d * sum(x.qs[i] * w.qs[i]).
    inline float dotProductQ8K_Q8K_Scalar(const tinycoder::Q8KBlock *x,
                                          const tinycoder::Q8KBlock *w) {
        int sum = 0;
        for (int i = 0; i < 256; ++i) {
            sum += static_cast<int>(x->qs[i]) * static_cast<int>(w->qs[i]);
        }
        return x->d * w->d * static_cast<float>(sum);
    }

    // ---- Scalar Q8_K dot product for pre-packed Q2_K ----
    // For each 16-element group g with scale dl and min ml:
    //   sum_xq = d * sum(qs[i] * q2[i])
    //   sum_x  = d * bsums[g]   (bsums precomputed at quantization time)
    //   dot   += dl * sum_xq - ml * sum_x
    inline float dotProductQ2_K_PrePacked_Q8_Scalar(const uint8_t *prepackedBlock,
                                                    const tinycoder::Q8KBlock *q8) {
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

        const float d = q8->d;
        const float dq = halfToFloat(*(const uint16_t *) (prepackedBlock + 16));
        const float dmin = halfToFloat(*(const uint16_t *) (prepackedBlock + 18));
        const uint8_t *scales = prepackedBlock;
        const uint8_t *qs_expanded = prepackedBlock + 20;

        double dot = 0.0;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = dq * (sc & 0xF);
                float ml = dmin * (sc >> 4);
                int base = n + j * 32;
                int g = (n / 128) * 8 + j * 2;

                // See dotProductQ2_K_PrePacked_Scalar: sub-chunk j starts at
                // j*32 within the 128-element chunk qs_expanded points at.
                const int off = j * 32;
                int sum_xq = 0;
                for (int l = 0; l < 16; ++l) {
                    sum_xq += static_cast<int>(q8->qs[base + l]) * qs_expanded[off + l];
                }
                dot += static_cast<double>(dl) * d * sum_xq - static_cast<double>(ml) * d * q8->bsums[g];

                sc = scales[is++];
                dl = dq * (sc & 0xF);
                ml = dmin * (sc >> 4);
                sum_xq = 0;
                for (int l = 0; l < 16; ++l) {
                    sum_xq += static_cast<int>(q8->qs[base + 16 + l]) *
                              qs_expanded[off + 16 + l];
                }
                dot += static_cast<double>(dl) * d * sum_xq - static_cast<double>(ml) * d * q8->bsums[g + 1];
            }
            qs_expanded += 128;
        }
        return static_cast<float>(dot);
    }


}// namespace tinycoder::simd_scalar
