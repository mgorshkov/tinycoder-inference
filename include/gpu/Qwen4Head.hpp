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
#include <initializer_list>

namespace tinycoder::gpu {

    /// @brief Result of a qwen4 LM-head request.  Refused is a pre-launch
    /// policy decision (unsupported shape/type or no cache budget) and the
    /// caller may use the existing head.  Error means the device operation
    /// failed after it was attempted and the qwen4 session must fail closed.
    enum class Qwen4LmHeadStatus { Ok,
                                   Refused,
                                   Error };

    /// @brief Stage 1 opt-in gate: TINYCODER_QWEN4_GPU_HEAD=1 enables the
    /// shared GPU LM head; unset, empty, "0" and every other value leave it
    /// off.
    inline bool qwen4GpuHeadEnvEnabled(const char *value) {
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }

    /// @brief The call-site policy for the target head: the head must be
    /// requested, the qwen4 device front must own the residual, no dump/trace
    /// may need the host headMix, and a separate LM-head matrix must exist.
    inline bool qwen4GpuHeadUsable(bool requested, bool deviceFront, bool dump,
                                   bool trace, bool hasLmHead) {
        return requested && deviceFront && !dump && !trace && hasLmHead;
    }

    /// @brief Row shape for the target batch GPU head.  computeAllLogits=true
    /// covers every token row from row 0; false covers only the last row.
    struct Qwen4GpuHeadRows {
        uint32_t count;
        uint32_t firstRow;
    };
    inline Qwen4GpuHeadRows qwen4GpuHeadRows(bool computeAllLogits,
                                             uint32_t nTok) {
        return computeAllLogits ? Qwen4GpuHeadRows{nTok, 0u}
                                : Qwen4GpuHeadRows{1u, nTok - 1u};
    }

    /// @brief Hash the captured scratch pointers into the token-graph key.
    /// A reallocation changes a pointer and therefore the signature.
    inline uint64_t qwen4ScratchSignatureMix(
            std::initializer_list<const void *> ptrs) {
        uint64_t h = 0x9e3779b97f4a7c15ull;
        for (const void *p: ptrs) {
            uint64_t v = static_cast<uint64_t>(
                    reinterpret_cast<uintptr_t>(p));
            v += 0x9e3779b97f4a7c15ull;
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
            v ^= v >> 31;
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return h;
    }

}// namespace tinycoder::gpu
