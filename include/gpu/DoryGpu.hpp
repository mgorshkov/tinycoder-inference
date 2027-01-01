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
#include <string>

namespace tinycoder {
    class Model;
}

namespace tinycoder::dorygpu {

    /// True when a CUDA device is present and TINYCODER_DORY_GPU is not "0".
    bool available();

    /// Owning resident state; defined in DoryGpu.cu.
    struct Resident;

    /// Build (or return) the single resident for `m`.  `ok` is false when the
    /// device path cannot be used (caller falls back to the CPU forward).
    Resident &residentFor(const Model &m, bool &ok, std::string &err);

    /// Enqueue one forward batch at absolute position `pos`.
    /// Returns 1 on success (logitsOut filled and the engine's K/V/state
    /// advanced), -1 on a device failure after state was touched.
    /// `computeAllLogits` requests one logit row per token; otherwise only the
    /// last token's row is written to logitsOut[0].
    int enqueue(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                uint32_t pos, bool computeAllLogits, float *logitsOut,
                uint32_t logitsRows, std::string &err);

    /// Zero the resident's K/V cache and recurrent (GDP/conv) state.
    void reset();

    /// Free every device allocation held by the resident.
    void release();

}// namespace tinycoder::dorygpu
