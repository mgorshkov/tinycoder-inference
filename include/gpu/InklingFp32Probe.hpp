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
#include <cstdint>

// Prototype-only entry points for the "dequantize an expert layer to FP32 once,
// then run cuBLAS SGEMM over the token columns" experiment.
//
// Nothing in the shipped forward graph calls these: they exist so
// tools/inkling_fp32_gemm_probe can measure the dequant + SGEMM cost against
// the exact grouped float GEMV path on the real blk.0 expert tensors, and can
// check that the dequantized values are the exact GGMLDequantize values.
namespace tinycoder::gpu {

    /// GGML types with a device dequant-to-FP32 kernel here: 19 (IQ1_S) and
    /// 42 (Q2_0), the two types blk.0's routed experts carry in the
    /// IQ2_XXS checkpoint.
    bool inklingFp32DequantSupported(uint32_t type);

    /// Dequantize `numElements` weights (a multiple of the type's block size)
    /// from `w` into `out` as FP32.  Bit-exact with
    /// GGMLDequantize::dequantize(): the kernel repeats the host arithmetic
    /// operation for operation, and every dequantized value is exactly
    /// representable in FP32 (fp16 scale * small integer).
    bool inklingFp32Dequant(uint32_t type, const void *w, float *out,
                            uint64_t numElements, void *stream);

    /// out[m][rows] = x[m][cols] * W[rows][cols]^T with W and x FP32
    /// row-major, via cublasSgemm (op(A)=T, op(B)=N in column-major terms).
    /// cuBLAS is used as a plain GEMM, which the repo rules allow.
    bool inklingFp32Gemm(const float *w, const float *x, float *out,
                         uint32_t rows, uint32_t cols, uint32_t m,
                         void *stream);

}// namespace tinycoder::gpu
