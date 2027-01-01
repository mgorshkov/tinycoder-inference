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

namespace tinycoder::gpu {

    class GPUModel;

    /// @brief qwen4exp shared expert over a whole prompt, fused on the device.
    ///
    /// gate/up are computed into device scratch with devOut, the SwiGLU product
    /// runs in a device kernel, the down projection reads the device product,
    /// and only the down result is downloaded.  The caller's host accumulator
    /// receives sigmoid(hostGateInp[ti]) * hostDown[ti] (hostGateInp is the
    /// already-computed shared-expert gate input, one value per token).  With
    /// deviceAccum the down result is added to the device MoE accumulator
    /// instead and nothing is downloaded.  Returns
    /// false on a CUDA failure or an unsupported argument; the caller then keeps
    /// its existing host staged shared expert.
    bool qwen4ShexpBatch(GPUModel *gpu, uint32_t nTok, uint32_t hidden,
                         uint32_t sff, uint32_t gateType, const uint8_t *gateW,
                         uint32_t gateRowBytes, uint32_t upType,
                         const uint8_t *upW, uint32_t upRowBytes,
                         uint32_t downType, const uint8_t *downW,
                         uint32_t downRowBytes, const float *mixDev,
                         const float *hostGateInp, float *hostDown,
                         float *hostAcc, std::string &errMsg,
                         const float *devGateInp = nullptr,
                         bool deviceAccum = false);

    /// @brief Release the calling thread's qwen4 shared-expert device scratch.
    void qwen4ShexpRelease();

}// namespace tinycoder::gpu
