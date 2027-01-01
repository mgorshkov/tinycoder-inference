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
#include <vector>

namespace tinycoder {
    class Model;
}

// GPU GEMV for the deepseek2 (GigaChat3.1 MLA + MoE) decode path.
//
// The engine's existing quantised GEMV launchers (launchQGemvQ81) already
// dispatch Q4_K / Q5_K / Q6_K / Q8_0 and the IQ types, but they expect the
// weights to be device-resident.  deepseek2 weights are Q6_K (all the big
// matrices) and Q8_0 (attn_k_b), so this module keeps a device copy of each
// matrix, keyed by its host pointer, and uploads it once.
//
// Every entry point returns false when there is no CUDA device or the type or
// shape is unsupported, so the caller can fall back to the CPU path and the
// result stays correct — just slower.
namespace tinycoder::deepseek2gpu {

    /// True when a CUDA device is present and the kernels are compiled in.
    bool available();

    /// y = W x, with W a GGUF-quantised matrix of `rows` x `cols` (ne0 = cols,
    /// the input dimension) at `hostWeights`, and `hostX` a float32 vector of
    /// `cols` elements.  `hostOut` receives `rows` floats.
    ///
    /// `hostWeights` is uploaded on first use and kept resident; it must stay
    /// alive at the same address for the lifetime of the process, which holds
    /// for GGUF weights held in the model.  Returns false when unsupported.
    bool gemv(uint32_t type, const void *hostWeights, uint32_t rows, uint32_t cols,
              const float *hostX, float *hostOut);

    /// Batched per-head GEMV: `nHeads` independent matrices of `rows` x `cols`,
    /// weights contiguous per head (the 3-D MLA tensors), inputs and outputs
    /// contiguous per head.  This collapses the 32 per-head `attn_v_b` calls of
    /// the decode loop into ONE launch: the loop issued 64 of the 82 GEMV calls
    /// per layer, each ending in a stream synchronisation, which is why the GPU
    /// path measured 0.99 tok/s.
    bool headBatchGemv(uint32_t type, const void *hostWeights, uint32_t nHeads,
                       uint32_t rows, uint32_t cols, const float *hostX, float *hostOut);

    /// As headBatchGemv, for a matrix narrower than the 256-column block size
    /// (attn_k_b is 128 wide): weights are zero-padded to `padCols` once and the
    /// activation zero-extended, which leaves the dot unchanged.
    bool headBatchGemvPadded(uint32_t type, const void *hostWeights, uint32_t nHeads,
                             uint32_t rows, uint32_t cols, uint32_t padCols,
                             const float *hostX, float *hostOut);

    /// Batched routed-expert GEMV over `nUsed` of the 64 experts of one tensor.
    /// `xStride` is 0 when all experts share the activation row (gate/up) and
    /// `cols` when each has its own (down).  The full expert tensor is uploaded
    /// once and kept resident -- this is what turns 12 per-layer launches into 2.
    bool expertBatchGemv(uint32_t type, const void *hostWeights, uint32_t rowsPer,
                         uint32_t cols, const int32_t *hostIdx, uint32_t nUsed,
                         uint32_t xStride, const float *hostX, float *hostOut);

    /// MLA decode attention for the absorbed form: one query per head, Q/K 576
    /// wide, V and the output 512 wide, against a device KV cache of `positions`
    /// rows (cachePos is the last valid index).
    bool mlaAttnDecode(const float *hostQ, uint32_t nHeads, const float *hostK,
                       const float *hostV, uint32_t nKVHeads, uint32_t positions,
                       uint32_t cachePos, float scale, float *hostOut,
                       uint32_t vStride);

    /// Persistent device latent-KV cache: `layers` x `maxPos` rows of 576 floats
    /// ([512 latent | 64 rope]).  Written once per token per layer by the decode
    /// loop, read by the attention kernel; nothing crosses the bus in between.
    bool kvInit(uint32_t layers, uint32_t maxPos);

    /// Upload one position's latent row (576 floats) for `layer`.
    bool kvStoreRow(uint32_t layer, uint32_t pos, const float *hostRow);

    /// Attention for one query per head against the device cache of `layer`.
    /// `positions` rows are live; `cachePos` is the last valid index.  Q is
    /// nHeads x 576 host floats, out is nHeads x 512 host floats.
    bool kvAttend(uint32_t layer, const float *hostQ, uint32_t nHeads, uint32_t positions,
                  uint32_t cachePos, float scale, float *hostOut);

    /// Device-to-device attention against the resident cache: no upload, no
    /// download, no synchronisation.  Used to chain the projections around the
    /// attention; `qDev` is nHeads x 576, `outDev` is nHeads x 512.
    bool kvAttendDev(uint32_t layer, const float *qDev, uint32_t nHeads,
                     uint32_t positions, uint32_t cachePos, float scale, float *outDev);

    /// Drop every resident copy (test teardown, model unload).
    void clear();

    // -----------------------------------------------------------------------
    // Resident decode graph: all weights uploaded once, one CUDA graph per
    // token, no host round-trip inside it.  This replaces the per-projection
    // entry points above for the decode path; see Deepseek2Resident.cu.
    // -----------------------------------------------------------------------

    /// True when the resident path can run at all (CUDA device present).
    bool residentAvailable();

    /// Run `tokens` through the resident graph, starting at position `startPos`,
    /// and leave the logits in `logits` (n rows when `computeAllLogits`, else 1).
    ///
    /// @return 1 on success, 0 when the path is unsupported (nothing was run,
    ///         the caller keeps the CPU path), -1 on a runtime failure after the
    ///         device state was touched (the caller must NOT fall back).
    int residentForward(const tinycoder::Model &model,
                        const std::vector<int32_t> &tokens, uint32_t startPos,
                        bool computeAllLogits, float *logits, std::string *outErr);

    /// Release the resident weights, buffers and the captured graph.
    void residentReset();

}// namespace tinycoder::deepseek2gpu
