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
    struct QuantizedMatrix;
}

namespace tinycoder::gpu {

    class GPUModel;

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


    /// @brief Full device attention for one batch layer: Q/K/V projections via
    /// the model's resident weight cache into device scratch, Q/K RMSNorm +
    /// MRoPE + KV-cache store with the qwen35 kernels, and the grouped-query
    /// attention with the output gate.  The host KV cache is updated from the
    /// device cache for the token decode path.  Returns false so the caller can
    /// keep its host projections/attention path.
    bool qwen4AttnFull(GPUModel *gpu, uint32_t nTok, uint32_t nHeads,
                       uint32_t nKVHeads, uint32_t headDim, uint32_t nDims,
                       float theta, uint32_t maxSeq, uint32_t slot,
                       uint32_t nSlots, uint32_t pos0,
                       const QuantizedMatrix *qW, const QuantizedMatrix *kW,
                       const QuantizedMatrix *vW, const float *mixDev,
                       const float *qNorm, const float *kNorm,
                       float *hostKCache, float *hostVCache,
                       std::string &errMsg,
                       const uint32_t *posDev = nullptr,
                       bool graphMode = false);

    /// @brief Copy one decoded token's new K/V rows from the device mirror to
    /// the layer's host cache after a CUDA-graph replay.  The graph's attention
    /// kernels used the device position; the host cache is brought up to date
    /// asynchronously on the current stream.
    bool qwen4AttnSyncHostKv(uint32_t slot, uint32_t pos0, uint32_t nTok,
                             float *hostKCache, float *hostVCache,
                             std::string &errMsg);

    /// @brief Device pointer to the most recent full-device attention output.
    const float *qwen4AttnOutDev();

    /// @brief Invalidate the device K/V rows for one slot (a host-path prefill
    /// or a context rewind means the next full-device call must re-upload them).
    void qwen4AttnInvalidateKv(uint32_t slot);

    /// @brief Release the calling thread's qwen4 attention device buffers.
    void qwen4AttnRelease();

}// namespace tinycoder::gpu
