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

// Internal two-thread lockstep state for the C2 tensor-parallel layer loops.

#pragma once

#include "gpu/MuseGpu.hpp"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>

namespace tinycoder::musegpu {

    /// Shared state for the two host threads that run a card's layer loops in
    /// lockstep.  Each barrier is reached by both ranks; abort() wakes a peer
    /// waiting at a barrier when its thread has already failed.
    struct TpPeer {
        Resident *r[2] = {nullptr, nullptr};
        std::mutex mutex;
        std::condition_variable cv;
        uint32_t arrived = 0;
        uint32_t generation = 0;
        bool failed = false;
        std::string failure;
        cudaEvent_t branchEvent[2] = {nullptr, nullptr};

        void barrier();
        void abort(std::string why);
        bool check(std::string &err);
    };

    /// All-reduce R's partial branch across the two peer cards.  Both rank
    /// threads call this at the same layer point; `rows` is the current chunk
    /// height (1 for a decode token).  The peer copies finish before either
    /// local sum, and the sums are enqueued before the next post-norm add.
    bool tpAllReduceBranch(Resident &R, uint32_t rows, std::string &err, bool decode = false);

}// namespace tinycoder::musegpu
