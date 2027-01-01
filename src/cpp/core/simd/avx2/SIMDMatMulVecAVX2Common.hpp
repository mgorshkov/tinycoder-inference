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

#include "CpuFeatures.hpp"
#include "GGMLDequantize.hpp"
#include "SIMDMatMulVecInternal.hpp"
#include "../SimdUnalignedLoad.hpp"
#include "ThreadPool.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#include <vector>

namespace tinycoder::simd {

// Storing SIMD vector types (__m256 carries an `aligned(32)` attribute) as a
// std::vector template argument triggers GCC's benign `-Wignored-attributes`
// diagnostic: the compiler cannot statically verify the alignment attribute
// propagates through the template. The AlignedAllocator below provides correct
// 32-byte-aligned storage at runtime, so this warning is spurious here. GCC and
// Clang both accept this pragma.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"

    /// @brief Minimal aligned allocator for `std::vector<__m256>`.
    ///
    /// `std::vector<__m256>` with the default allocator triggers GCC's
    /// `-Wignored-attributes` warning because `::operator new` does not honor
    /// `__m256`'s 32-byte alignment. This allocator backs the buffer with
    /// `posix_memalign(32)`, so every `_mm256_*` load/store in the batch GEMM
    /// kernels hits a 32-byte-aligned base and the warning is eliminated.
    template<typename T>
    class AlignedAllocator {
    public:
        using value_type = T;

        AlignedAllocator() = default;
        template<typename U>
        AlignedAllocator(const AlignedAllocator<U> &) noexcept {}

        T *allocate(std::size_t n) {
            if (n == 0) {
                return nullptr;
            }
            void *ptr = nullptr;
            if (posix_memalign(&ptr, alignof(T),
                               n * sizeof(T)) != 0 ||
                ptr == nullptr) {
                throw std::bad_alloc();
            }
            return static_cast<T *>(ptr);
        }

        void deallocate(T *p, std::size_t) noexcept {
            std::free(p);
        }

        template<typename U>
        struct rebind {
            using other = AlignedAllocator<U>;
        };

        template<typename U, typename... Args>
        void construct(U *p, Args &&...args) {
            ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
        }

        template<typename U>
        void destroy(U *p) noexcept {
            p->~U();
        }
    };

    template<typename T, typename U>
    inline bool operator==(const AlignedAllocator<T> &, const AlignedAllocator<U> &) noexcept {
        return true;
    }

    template<typename T, typename U>
    inline bool operator!=(const AlignedAllocator<T> &, const AlignedAllocator<U> &) noexcept {
        return false;
    }

    /// @brief A `std::vector<__m256>` with 32-byte-aligned storage.
    using Vector256 = std::vector<__m256, AlignedAllocator<__m256>>;

#pragma GCC diagnostic pop

}// namespace tinycoder::simd
#endif// __AVX2__ && __FMA__
