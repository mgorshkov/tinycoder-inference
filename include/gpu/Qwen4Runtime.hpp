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

namespace tinycoder::gpu {

    /// @brief Clear the qwen4 CUDA-graph runtime poison, the calling thread's
    /// token-graph state and the shared GPU-head prepared gate.  Called on a
    /// fresh model/session.
    void qwen4TokenRuntimeReset();

    /// @brief Record that a shared qwen4 GPU head settled its first decision
    /// (a successful read or a deterministic refusal).  The token graph waits
    /// for this before its first capture when the head is enabled; a refusal
    /// allocates nothing, so settling it keeps the graph alive in a
    /// cache-tight run.
    void qwen4GpuHeadMarkPrepared();
    bool qwen4GpuHeadPrepared();

    /// @brief Mark the qwen4 device state as inconsistent after a graph launch
    /// or post-launch state update failed.  Subsequent qwen4 forwards refuse
    /// until a fresh model/session reset.
    void qwen4TokenRuntimePoison();

    bool qwen4TokenRuntimePoisoned();

}// namespace tinycoder::gpu
