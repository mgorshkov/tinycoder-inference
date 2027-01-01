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

namespace tinycoder::dflash {

    /// Dequantize Q4_K token-embedding rows without the target's scaleless
    /// input norm. `rows` is the number of embedding rows (the vocab bound);
    /// `n` is the number of token ids. Output is [n][hidden] F32.
    bool launchEmbedRaw(const void *tokenEmbd, uint32_t type, uint32_t rows,
                        const int32_t *ids, float *out, uint32_t n, uint32_t hidden,
                        void *stream);

    /// Row-wise RMSNorm with a [cols] weight.
    bool launchRmsNormRows(const float *x, const float *weight, float *out,
                           uint32_t rows, uint32_t cols, float eps, void *stream);

    /// Per-head RMSNorm over [rows][heads*headDim] with a [headDim] weight.
    bool launchRmsNormHeads(const float *x, const float *weight, float *out,
                            uint32_t rows, uint32_t heads, uint32_t headDim,
                            float eps, void *stream);

    /// Apply interleaved-pair RoPE at absolute positions posBase.. with the
    /// target Muse convention (theta = ropeTheta^(-2j/headDim)).
    bool launchRopeHeads(const float *x, float *out, uint32_t rows, uint32_t heads,
                         uint32_t headDim, uint32_t posBase, float ropeTheta,
                         void *stream);

    /// Store one layer's rotated K and V into the F16 context ring at
    /// [layer][head][pos % ringPositions][headDim].
    bool launchRingStore(const float *k, const float *v, void *ringK, void *ringV,
                         uint32_t layer, uint32_t rows, uint32_t posBase,
                         uint32_t heads, uint32_t headDim, uint32_t ringPositions,
                         void *stream);

    /// DFlash dynamic grouped causal convolution around one module side.
    /// x/out are [rows][hidden]; dynamic is [rows][2*kernel*groups] laid out as
    /// [side][tap][group]; base is [hidden][kernel][2] laid out as
    /// [side][tap][channel]. `weight = base + dynamic`, shared per group of
    /// `group` channels, tap 0 current and tap 1 previous within the block.
    bool launchDflashConv(const float *x, const float *dynamic, const float *base,
                          float *out, uint32_t rows, uint32_t hidden,
                          uint32_t group, uint32_t kernel, uint32_t side,
                          void *stream);

    /// Per-row top-16 over `logits` with the target output transform applied to
    /// the selected unary values. Candidate order is descending raw logit, ties
    /// by the lower token index; the selected logits are overwritten with -inf
    /// in place. Outputs are [rows][16] token IDs and unary logits.
    bool launchTopK16(float *logits, uint32_t rows, uint32_t vocab,
                      float logitScale, float softcap, int32_t *outIds,
                      float *outUnary, void *stream);

    /// dst += src over n floats.
    bool launchAddInPlace(float *dst, const float *src, uint32_t n, void *stream);

    /// DFlash non-causal block attention. Queries are `rows` block rows at
    /// positions contextEnd..contextEnd+rows-1; keys are the target-feature
    /// context ring (positions 0..contextEnd-1, SWA window) plus every block
    /// key (non-causal). headDim must be 128; nQ must be divisible by nKV.
    bool launchDraftAttention(const float *q, const float *kBlock,
                              const float *vBlock, const void *ringK,
                              const void *ringV, float *out, uint32_t rows,
                              uint32_t nQ, uint32_t nKV, uint32_t headDim,
                              uint32_t contextEnd, uint32_t window,
                              uint32_t ringPositions, float scale, void *stream);

}// namespace tinycoder::dflash
