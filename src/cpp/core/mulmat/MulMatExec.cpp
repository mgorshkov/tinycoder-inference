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

#include "MulMatPlan.hpp"

#include "ModelInternal.hpp"
#include "ThreadPool.hpp"

namespace tinycoder::mulmat {

    MulMatPlan makeMulMatPlan(uint32_t type, uint32_t rows, uint32_t cols,
                              uint32_t seq) {
        MulMatPlan p;
        p.type = type;
        p.rows = rows;
        p.cols = cols;
        p.seq = seq;
        p.chunks = static_cast<uint16_t>(
                std::min<uint32_t>(1024, 4u * static_cast<uint32_t>(
                                                      ThreadPool::current().numThreads())));
        // M1: every shape delegates to the existing tile; M2/M3 add the
        // tile-resident microkernels.  p.fallback stays the MulMatPlan
        // default (true).
        return p;
    }

    bool runMulMat(const MulMatPlan &plan, const uint8_t *W, const float *X,
                   float *out) {
        if (plan.rows == 0 || plan.cols == 0 || plan.seq == 0 || W == nullptr) {
            return false;
        }
        if (plan.fallback) {
            return tinycoder::detail::quantizedMatMulVecBatchSIMD(
                    plan.type, W, X, plan.seq, plan.rows, plan.cols, out);
        }
        return false;
    }

}// namespace tinycoder::mulmat
