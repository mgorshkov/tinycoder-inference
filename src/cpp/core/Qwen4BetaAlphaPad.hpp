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

// Qwen4BetaAlphaPad.hpp -- 128-row Q8_0 copy of the recurrent ssm_beta_alpha
// tensor for the two-card prefill.  The real tensor has 64 rows; the existing
// int8 tensor-core GEMM requires a whole 128-row tile, so the copy adds 64
// zero Q8_0 rows and leaves the original 64-row tensor untouched for the token
// decode path.
#pragma once

#include <cstring>

#include "IModelLoader.hpp"
#include "Model.hpp"

namespace tinycoder {
    inline QuantizedMatrix qwen4BuildBetaAlphaPad(const QuantizedMatrix &src,
                                                  uint32_t paddedRows) {
        auto pad = src;
        const uint32_t bs = ggmlBlockSize(src.type);
        const uint32_t ts = ggmlTypeSize(src.type);
        const uint64_t bpr = (static_cast<uint64_t>(src.cols) + bs - 1u) / bs;
        const uint64_t rowBytes = bpr * ts;
        const size_t oldBytes = static_cast<size_t>(src.rows) * rowBytes;
        pad.rows = paddedRows;
        pad.data.resize(static_cast<size_t>(paddedRows) * rowBytes);
        std::memset(pad.data.data(), 0, pad.data.size());
        std::memcpy(pad.data.data(), src.data.data(), oldBytes);
        return pad;
    }
}// namespace tinycoder
