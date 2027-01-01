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

#include "gpu/Gemma4Gpu.hpp"

// No-CUDA fallback: the device definitions live in cuda/gemma4/Gemma4Gpu.cu.
// Every entry point refuses, so the CPU forward keeps the model correct and
// available() reports false rather than pretending a device path exists.
namespace tinycoder::gemma4gpu {

    bool available() {
        return false;
    }

    bool build(Resident & /*R*/, const Model & /*m*/, std::string &err, uint32_t /*maxSeqLen*/) {
        err = "built without CUDA";
        return false;
    }

    void reset(Resident & /*R*/) {}

    size_t deviceBytes(const Resident & /*R*/) {
        return 0;
    }

    bool hasBlockWeights(const Resident & /*R*/, uint32_t /*layer*/) {
        return false;
    }

    uint32_t blockAttnRows(const Resident & /*R*/, uint32_t /*layer*/) {
        return 0;
    }

    void clear(Resident & /*R*/) {}

    int enqueueToken(Resident & /*R*/, const Model & /*m*/, const int32_t * /*tokens*/,
                     uint32_t /*n*/, uint32_t /*pos*/, bool /*allLogits*/,
                     float * /*logits*/, std::string &err) {
        err = "built without CUDA";
        return 0;
    }

    int enqueuePrefill(Resident & /*R*/, const Model & /*m*/, const int32_t * /*tokens*/,
                       uint32_t /*n*/, uint32_t /*pos*/, float * /*logitsLast*/,
                       std::string &err, bool /*allLogits*/, float * /*logitsAll*/) {
        err = "built without CUDA";
        return 0;
    }

}// namespace tinycoder::gemma4gpu
