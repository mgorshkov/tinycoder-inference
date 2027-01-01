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

    /// @brief Device-side CSR/grouping for the Qwen4 batch MoE.
    ///
    /// Counts the selected experts, splits every expert into the grouped
    /// large pass (groups with at least minRows rows) and the exact tail,
    /// and writes the deterministic token/dst/bounds arrays (token/rank
    /// order within each expert, expert-major) for a card's expert range,
    /// plus the optional exact-tail token -> tail-row map.
    /// All arrays are device-resident; counts is a device scratch of nExp
    /// uint32 entries.  The host does not read any of them.
    struct Qwen4MoeGroupDev {
        const int32_t *ids = nullptr;
        uint32_t nTok = 0;
        uint32_t k = 0;
        uint32_t nExp = 0;
        uint32_t firstExp = 0;
        uint32_t minRows = 8;
        int32_t *largeTok = nullptr;
        int32_t *largeDst = nullptr;
        int32_t *largeBounds = nullptr;
        int32_t *tailTok = nullptr;
        int32_t *tailDst = nullptr;
        int32_t *tailBounds = nullptr;
        // Optional exact-tail token -> tail-row map (hostOff/hostList
        // equivalent): tailOff[nTok+1], tailList[nTok*k], tailCursor[nTok].
        // When supplied, all three must be device buffers.
        int32_t *tailOff = nullptr;
        int32_t *tailList = nullptr;
        int32_t *tailCursor = nullptr;
        uint32_t *counts = nullptr;
    };

    bool qwen4MoeRouteGroupDev(const Qwen4MoeGroupDev &g, std::string &errMsg);

    /// @brief Owned grouping scratch: ensure this thread's device buffers,
    /// fill `out`'s pointers and run the grouping.  The buffers stay valid
    /// until the next call on this thread (or qwen4BatchRouteRelease).
    bool qwen4MoeRouteGroupDev(const int32_t *idsDev, uint32_t nTok, uint32_t k,
                               uint32_t nExp, uint32_t firstExp,
                               uint32_t minRows, Qwen4MoeGroupDev &out,
                               std::string &errMsg);
    void qwen4BatchRouteRelease();

    /// @brief Release the calling thread's qwen4 router device buffers.
    void qwen4RouterRelease();

}// namespace tinycoder::gpu
