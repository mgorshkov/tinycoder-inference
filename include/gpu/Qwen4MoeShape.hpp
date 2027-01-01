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

namespace tinycoder::gpu {
    /// @brief The stream-cache column count used as the last cache-key field
    /// for the three qwen4 routed-MoE matrices.  Gate and up are [E*FF x H],
    /// so their key columns are H; down is [E*H x FF], so its key columns are
    /// FF.  Keeping this in one place prevents the readiness probe from
    /// looking up the down matrix under H and never finding the resident copy.
    struct Qwen4MoeCacheKeyCols {
        uint32_t gate;
        uint32_t up;
        uint32_t down;
    };

    constexpr Qwen4MoeCacheKeyCols qwen4MoeCacheKeyCols(uint32_t cols,
                                                        uint32_t ff) {
        return {cols, cols, ff};
    }
}// namespace tinycoder::gpu
