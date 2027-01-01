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

    /// @brief Invalidate every layer's device GDN state because the host
    /// mirror changed (clear, replay reset or rollback restore).  The next
    /// upload re-reads the host state and resets the conv parity.
    void qwen4GdnInvalidateHostState();

    /// @brief Invalidate one layer's device GDN state after a host-fallback
    /// layer advanced the host mirror for that layer only.
    void qwen4GdnInvalidateHostLayer(uint32_t layer);

    /// @brief Keep one qwen4 GDN layer's state and conv history on the device
    /// for a whole batched prefill: upload the host state/conv history once at
    /// the batch start, run every layer against the device buffers, and
    /// download once at the end.
    bool qwen4GdnStateUpload(uint32_t layer, const float *hostState,
                             const float *hostConv, uint32_t nTok,
                             uint32_t nVHeads, uint32_t headV,
                             uint32_t convChannels, uint32_t convKernel,
                             bool skipIfCurrent, std::string &errMsg);

    /// @brief Device pointers for one layer's state and current/next conv
    /// history.  The caller commits after the layer's GDN front to swap them.
    bool qwen4GdnStatePointers(uint32_t layer, float *&stateDev,
                               const float *&convInDev, float *&convOutDev,
                               std::string &errMsg);

    /// @brief Per-layer pinned buffer for the beta/decay/norm uploads (the
    /// state-resident GDN front writes them there, avoiding the shared pinIn
    /// race between consecutive layers).
    bool qwen4GdnStatePin(uint32_t layer, float *&hostPin,
                          std::string &errMsg);

    /// @brief Swap the current/next conv-history device pointers for a layer.
    void qwen4GdnStateCommit(uint32_t layer);

    /// @brief Read or flip a layer's current conv-history index.  A CUDA graph
    /// captures the two parity variants; the host flips this index after each
    /// replay to keep the next graph (or a batch) on the next buffer.
    bool qwen4GdnStateConvIn(uint32_t layer, uint32_t &convIn,
                             std::string &errMsg);
    bool qwen4GdnStateSetConvIn(uint32_t layer, uint32_t convIn,
                                std::string &errMsg);

    /// @brief True while the layer's device state is authoritative (token
    /// decode has advanced it without updating the host mirror).  A token
    /// CUDA graph may only capture/replay over a current device state.
    bool qwen4GdnStateCurrent(uint32_t layer, bool &current,
                              std::string &errMsg);

    /// @brief Schedule the state/conv-history download for one layer.  Call
    /// qwen4GdnStateFinish once after the layer loop to sync and copy to host.
    bool qwen4GdnStateDownload(uint32_t layer, float *hostState,
                               float *hostConv, std::string &errMsg);

    /// @brief Synchronize the pending state/conv downloads and copy them to
    /// the host buffers recorded by qwen4GdnStateDownload.
    bool qwen4GdnStateFinish(std::string &errMsg);

    /// @brief Release the calling thread's device/pinned GDN state cache.
    void qwen4GdnStateRelease();

}// namespace tinycoder::gpu
