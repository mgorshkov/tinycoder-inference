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

#include "Deepseek2Gpu.hpp"

#include <cstdio>

// Stub: the CUDA implementation lives in Deepseek2Gpu.cu and replaces this
// translation unit's definitions when ENABLE_CUDA is on.  Until then every call
// refuses, so the CPU fallback keeps the model correct and the parity test
// fails loudly instead of silently measuring a CPU path dressed as a GPU one.
namespace tinycoder::deepseek2gpu {

    bool available() {
        return false;
    }

    bool gemv(uint32_t /*type*/, const void * /*hostWeights*/, uint32_t /*rows*/,
              uint32_t /*cols*/, const float * /*hostX*/, float * /*hostOut*/) {
        return false;
    }

    bool headBatchGemv(uint32_t /*type*/, const void * /*hostWeights*/,
                       uint32_t /*nHeads*/, uint32_t /*rows*/, uint32_t /*cols*/,
                       const float * /*hostX*/, float * /*hostOut*/) {
        return false;
    }

    bool headBatchGemvPadded(uint32_t, const void *, uint32_t, uint32_t, uint32_t,
                             uint32_t, const float *, float *) {
        return false;
    }

    bool expertBatchGemv(uint32_t, const void *, uint32_t, uint32_t, const int32_t *,
                         uint32_t, uint32_t, const float *, float *) {
        return false;
    }

    bool mlaAttnDecode(const float *, uint32_t, const float *, const float *, uint32_t,
                       uint32_t, uint32_t, float, float *, uint32_t) {
        return false;
    }

    bool kvInit(uint32_t, uint32_t) { return false; }
    bool kvStoreRow(uint32_t, uint32_t, const float *) { return false; }
    bool kvAttend(uint32_t, const float *, uint32_t, uint32_t, uint32_t, float, float *) {
        return false;
    }

    bool kvAttendDev(uint32_t, const float *, uint32_t, uint32_t, uint32_t, float, float *) {
        return false;
    }

    void clear() {}

    bool residentAvailable() { return false; }

    int residentForward(const Model &, const std::vector<int32_t> &, uint32_t, bool,
                        float *, std::string *outErr) {
        if (outErr != nullptr) *outErr = "no CUDA build";
        return 0;
    }

    void residentReset() {}

}// namespace tinycoder::deepseek2gpu
