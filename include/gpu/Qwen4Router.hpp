/*
 ⚡ TinyCoder AI

 Copyright (c) 2026 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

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

namespace tinycoder::gpu {

    /// @brief qwen4exp router for a whole prompt, on the device.
    ///
    /// Computes the F32 router logits, softmax, top-k and renormalisation with
    /// the qwen35 router kernels and copies only the selected ids/weights (plus
    /// the logits when hostLogits is non-null, for the route-gap diagnostic) to
    /// the host for the CSR build.  The per-layer F32 router weight is cached
    /// on the device, so only the first use uploads it.  When hostIdx/hostWgt
    /// are null the selected ids/weights stay on the device and no blocking
    /// download is performed; devIdx/devWgt return their stable pointers for
    /// the token device-front MoE.  Returns false for an unsupported shape or a
    /// CUDA failure; the caller keeps the CPU route.
    bool qwen4MoeRouter(uint32_t nTok, uint32_t hidden, uint32_t nExp,
                        uint32_t k, const float *mixDev,
                        const float *routerW, uint32_t *hostIdx,
                        float *hostWgt, float *hostLogits,
                        std::string &errMsg, const int32_t **devIdx = nullptr,
                        const float **devWgt = nullptr);

    /// @brief Release the calling thread's qwen4 router device buffers.
    void qwen4RouterRelease();

}// namespace tinycoder::gpu
