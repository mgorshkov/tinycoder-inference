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

    /// @brief qwen4exp full-attention batch prefill on the device.
    ///
    /// Runs the online-softmax attention over one full-attention layer's host
    /// K/V cache for every prompt token.  hostQ is the compact, already
    /// normed/RoPE'd Q ([nTok][nHeads][headDim]); hostKCache/hostVCache are
    /// the layer's host cache rows laid out [position][nKVHeads][headDim].
    /// The rows up to pos0+nTok are uploaded to a per-thread device mirror and
    /// the ungated attention output is written to hostOut
    /// ([nTok][nHeads][headDim]); the caller applies the sigmoid gate.  Returns
    /// false in cases where the caller should keep the host attention loop
    /// (headDim != 256, unsupported head group, or a CUDA failure).
    bool qwen4AttnPrefill(uint32_t nTok, uint32_t nHeads, uint32_t nKVHeads,
                          uint32_t headDim, uint32_t slot, uint32_t nSlots,
                          uint32_t maxSeq, uint32_t pos0,
                          const float *hostQ, const float *hostKCache,
                          const float *hostVCache, float *hostOut,
                          std::string &errMsg);

    /// @brief Release the calling thread's qwen4 attention device buffers.
    void qwen4AttnRelease();

}// namespace tinycoder::gpu
