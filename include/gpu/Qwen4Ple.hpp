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

    /// @brief Qwen4 PLE tail for a prompt batch, on the device.
    ///
    /// Runs the per-token key/query RMSNorm, the scaled-dot gate, the gated
    /// value, the conv RMSNorm, the dilated depthwise conv with the previous
    /// history, the residual add and the history update.  The embedding and
    /// the key/value projections stay with the caller; this replaces the host
    /// PLE tail.  key/value/res are host row-major arrays; resOut and histOut
    /// may alias resIn/histIn.  convW is F16 or F32 (convType selects it).
    /// @brief Ensure the thread's device PLE embedding buffer (pleWidth
    /// floats) and return it.
    bool qwen4PleEmbDev(uint32_t width, float **embDev, std::string &errMsg);

    /// @brief Ensure the thread's device key/value projection buffers and
    /// return them for a caller that writes them with bmmDevOut.
    bool qwen4PleKeyValueDev(uint32_t nTok, uint32_t keyRows,
                             uint32_t valueRows, float **keyDev,
                             float **valueDev, std::string &errMsg);

    /// @brief Device-input PLE tail: key/value/res stay on the device; only
    /// the norm/conv weights and the history are host arrays.  resDev is
    /// updated in place and nothing is copied back except the history.
    bool qwen4PleBatchDev(uint32_t nTok, uint32_t hidden, uint32_t heads,
                          uint32_t keyRows, uint32_t valueRows,
                          const float *keyDev, const float *valueDev,
                          float *resDev, const float *normKey,
                          const float *normQuery, const float *normConv,
                          const void *convW, uint32_t convType,
                          uint32_t convKernel, uint32_t convDil, uint32_t hist,
                          const float *histIn, float *histOut,
                          std::string &errMsg);
    /// @brief Take (and reset) the profiled PLE GPU milliseconds.
    double qwen4PleGpuMsTake();

    bool qwen4PleBatch(uint32_t nTok, uint32_t hidden, uint32_t heads,
                       uint32_t keyRows, uint32_t valueRows, const float *key,
                       const float *value, const float *res,
                       const float *normKey, const float *normQuery,
                       const float *normConv, const void *convW,
                       uint32_t convType, uint32_t convKernel, uint32_t convDil,
                       uint32_t hist, const float *histIn, float *resOut,
                       float *histOut, std::string &errMsg);

}// namespace tinycoder::gpu
