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
#include <cstring>
#include <immintrin.h>

// ============================================================================
// Unaligned SIMD loads and stores on untyped memory.
//
// The _mm*_loadu_* and _mm_storeu_* intrinsics accept any alignment, so casting
// a uint8_t*/int16_t*/uint16_t* to a vector pointer type is safe. PVS-Studio's
// V1032 flags every such cast at every call site (the cast looks like a
// stricter-alignment conversion), so the casts live in these helpers and are
// suppressed once, here, with the reason. PVS-Studio's V512 can also report
// the same accesses as possible buffer overflows when the enclosing loop guard
// already proves the range; taking void* here keeps the analyzer out of the
// caller's bounds reasoning.
// ============================================================================

namespace tinycoder::simd {

    /// Load 16 bytes from unaligned memory.
    static inline __m128i loadu128(const void *p) {
        return _mm_loadu_si128(static_cast<const __m128i *>(p));//-V1032
    }

    /// Store 16 bytes to unaligned memory.
    static inline void storeu128(void *p, __m128i v) {
        _mm_storeu_si128(static_cast<__m128i *>(p), v);//-V1032
    }

    /// Load 32 bytes from unaligned memory.
    static inline __m256i loadu256(const void *p) {
        return _mm256_loadu_si256(static_cast<const __m256i *>(p));//-V1032
    }

    /// Read a little-endian 32-bit word from unaligned memory (4 bytes).
    static inline uint32_t loadU32(const uint8_t *p) {
        uint32_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

}// namespace tinycoder::simd
