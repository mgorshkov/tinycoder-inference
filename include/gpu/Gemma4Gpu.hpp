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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tinycoder {
    class Model;
}

namespace tinycoder::gemma4gpu {

    /// True when a CUDA device is present and TINYCODER_GEMMA4_GPU is not "0".
    bool available();

    /// One block's device-resident weights.  The two block classes of this
    /// checkpoint differ in shape (attnRows 2048 with headDim 256 for the
    /// sliding-window blocks, 4096 with headDim 512 for the full-attention ones),
    /// so the shape is recorded per block rather than assumed.
    struct DevBlock {
        const void *attnQ = nullptr;
        const void *attnK = nullptr;
        const void *attnQk = nullptr;// attn_q + attn_k concatenated (one GEMV)
        uint32_t attnQkRows = 0;
        const void *attnV = nullptr;
        const void *attnO = nullptr;
        const void *ffnGate = nullptr;
        const void *ffnUp = nullptr;
        const void *ffnDown = nullptr;
        const void *pleGate = nullptr;   // nEmbdPerLayer x hidden
        const void *pleProj = nullptr;   // hidden x nEmbdPerLayer
        const void *pleProjPad = nullptr;// same matrix, zero-padded to 512 columns
        // Dequantised f32 copies for cuBLAS: the projection back to hidden is
        // 2560 x 256, and int8Gemm's 128-row tile over a 2-block K measured 0.57
        // TFLOPS on it (62% of the whole prefill), so it runs on cuBLAS instead.
        float *normAttn = nullptr;    // hidden
        float *normPostAttn = nullptr;// hidden
        float *normFfn = nullptr;     // hidden
        float *normPostFfn = nullptr; // hidden
        float *normPlePost = nullptr; // hidden
        float *qNorm = nullptr;       // headDim
        float *kNorm = nullptr;       // headDim
        float outScale = 1.0f;
        uint32_t attnRows = 0;
        uint32_t kvRows = 0;
        uint32_t headDim = 0;
        bool swa = false;
        uint32_t kvSlot = 0;// shared-KV blocks read another slot
    };

    /// Everything the token path needs on the device, uploaded once.
    struct Resident {
        bool built = false;
        uint32_t nLayers = 0;
        uint32_t hidden = 0;
        uint32_t nHeads = 0;
        uint32_t nKVHeads = 0;
        uint32_t headDimMax = 0;
        uint32_t vocab = 0;
        uint32_t nEmbdPerLayer = 0;
        uint32_t ffn = 0;
        uint32_t nKvSlots = 0;
        uint32_t maxSeqLen = 0;
        float rmsEps = 1e-6f;
        float softcap = 0.0f;
        float attnScale = 1.0f;
        float ropeThetaFull = 1.0e6f;
        float ropeThetaSwa = 0.0f;
        uint32_t ropeDim = 0;
        uint32_t ropeDimSwa = 0;
        std::vector<DevBlock> blocks;
        const void *pleModelProj = nullptr;    // (nEmbdPerLayer*nLayers) x hidden, f32
        const void *pleModelProjBf16 = nullptr;// same matrix, raw BF16 bytes
        const void *pleModelProjQ8 = nullptr;  // same matrix, Q8_0 (batched prefill)
        uint32_t pleModelProjRows = 0;
        uint32_t pleModelProjCols = 0;
        float *pleProjNorm = nullptr;// nEmbdPerLayer
        const void *lmHead = nullptr;// vocab x hidden
        uint32_t lmHeadType = 0;     // GGML type of the LM-head rows
        uint32_t lmHeadRows = 0;
        float *finalNorm = nullptr;// hidden
        void *kvK = nullptr;       // __half, [slots][maxSeqLen][kvHeads][headDimMax]
        void *kvV = nullptr;
        // RoPE tables, one pair per head width (the two block classes rotate at
        // different bases and widths).
        float *cosFull = nullptr;
        float *sinFull = nullptr;
        float *cosSwa = nullptr;
        float *sinSwa = nullptr;
        // Per-token scratch, allocated once so the token loop allocates nothing.
        float *dHidden = nullptr;
        float *dNorm = nullptr;
        float *dQ = nullptr;
        float *dK = nullptr;
        float *dV = nullptr;
        float *dBranch = nullptr;
        float *dGate = nullptr;
        float *dUp = nullptr;
        float *dPlePe = nullptr;   // nLayers * nEmbdPerLayer
        float *dPleModel = nullptr;// nLayers * nEmbdPerLayer
        float *dPleTok = nullptr;  // nLayers * nEmbdPerLayer
        float *dLogits = nullptr;  // vocab
        float *dPleGate = nullptr; // nEmbdPerLayer
        uint8_t *dQ81 = nullptr;   // one Q8_1 activation row (padded)
        uint32_t *dPos = nullptr;
        float *dAttnOut = nullptr; // hidden, attention output before the o projection
        float *dAttnPart = nullptr;// split-KV attention partials, [mMax][heads][chunks][HD+2]
        // Chunked-prefill scratch, [mMax][*]; one allocation per shape.
        static constexpr uint32_t mMax = 512;
        float *bHidden = nullptr;   // [m][hidden]
        float *bNorm = nullptr;     // [m][hidden]
        float *bBranch = nullptr;   // [m][hidden]
        float *bQ = nullptr;        // [m][nHeads*headDimMax]
        float *bK = nullptr;        // [m][nKVHeads*headDimMax]
        float *bV = nullptr;        // [m][nKVHeads*headDimMax]
        float *bGate = nullptr;     // [m][ffn]
        float *bUp = nullptr;       // [m][ffn]
        float *bAttnOut = nullptr;  // [m][hidden]
        float *bPlePe = nullptr;    // [m][nLayers*nEmbdPerLayer]
        float *bPleModel = nullptr; // [m][nLayers*nEmbdPerLayer]
        float *bPleTok = nullptr;   // [m][nLayers*nEmbdPerLayer]
        float *bPleGate = nullptr;  // [m][nEmbdPerLayer]
        float *bPleProjIn = nullptr;// [m][512] zero-padded gate output
        void *stream = nullptr;
        void *cublas = nullptr;// handle for the small-K projections
        // CUDA graph for the single-token decode step: the kernel sequence is
        // captured once and replayed per token (positions come from dPos).
        void *decodeGraph = nullptr;
        void *decodeGraphExec = nullptr;
        bool decodeGraphTried = false;
        size_t bytes = 0;
        std::string err;
    };

    /// Upload every weight once and allocate the K/V cache.  Idempotent.
    /// `maxSeqLen` 0 means the model's own window.  Returns false with `err` set
    /// when the device cannot hold it; the caller then keeps the CPU path.
    bool build(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen = 0);

    /// Zero the K/V cache so a new conversation starts at position 0.
    void reset(Resident &R);

    /// Bytes held on the device (weights + cache + scratch).
    size_t deviceBytes(const Resident &R);

    /// One token through the whole network; leaves `logits` (vocab floats).
    /// Returns 1 on success, 0 when unavailable, -1 on a device error.
    int enqueueToken(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                     uint32_t pos, bool allLogits, float *logits, std::string &err);

    /// Prompt of any length: whole 128-row chunks on the device, the remainder
    /// through the per-token path.  Leaves the last token's logits in `logitsLast`.
    /// When `allLogits` is true (speculative verification batch), the batch
    /// runs in chunks of at most 8 rows through the batched kernels and writes
    /// one logit row per input token to `logitsAll`.
    int enqueuePrefill(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                       uint32_t pos, float *logitsLast, std::string &err,
                       bool allLogits = false, float *logitsAll = nullptr);

    bool hasBlockWeights(const Resident &R, uint32_t layer);
    uint32_t blockAttnRows(const Resident &R, uint32_t layer);

    /// Release everything.
    void clear(Resident &R);

}// namespace tinycoder::gemma4gpu
