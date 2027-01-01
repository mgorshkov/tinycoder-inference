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
#include <functional>
#include <string>
#include <vector>

#include "gpu/MuseVisionGpu.hpp"

namespace tinycoder::musevision {

    /// Cache-backed lookup of a dequantized float weight (N out rows, K in cols).
    using VisionWeightLookup =
            std::function<const std::vector<float> &(const std::string &, uint32_t, uint32_t)>;

    /// Dequantize one vision weight to row-major fp32 [N][K].
    std::vector<float> visionWeightF32(const MuseVisionWeight &w, uint32_t N, uint32_t K);

    /// Row-wise layer norm shared by the CPU reference and the GPU hybrid.
    std::vector<float> visionLayerNorm(const std::vector<float> &x, const std::vector<float> &w,
                                       const std::vector<float> &b, uint32_t n, uint32_t c,
                                       float eps);

    /// 1-indexed 2D RoPE (first half w, second half h), in place.
    void visionRope2d(std::vector<float> &v, const std::vector<int> &px,
                      const std::vector<int> &py, uint32_t n, uint32_t heads,
                      uint32_t headDim, double theta);

    /// erf-GELU, in place.
    void visionGeluInPlace(std::vector<float> &x);

    /// Full or block-diagonal window attention; q/k/v are [n][heads*headDim].
    /// `allKeys` is 0..n-1; `blockKeys[b]` lists the keys of window block b.
    std::vector<float> visionAttention(const std::vector<float> &q,
                                       const std::vector<float> &k,
                                       const std::vector<float> &v, uint32_t n, uint32_t heads,
                                       uint32_t hd, bool full,
                                       const std::vector<uint32_t> &blockOf,
                                       const std::vector<uint32_t> &allKeys,
                                       const std::vector<std::vector<uint32_t>> &blockKeys);

    /// Device tiled attention (online softmax). Returns false when CUDA fails,
    /// so the caller falls back to visionAttention.
    bool visionAttentionGpu(const std::vector<float> &q, const std::vector<float> &k,
                            const std::vector<float> &v, uint32_t n, uint32_t heads,
                            uint32_t hd, bool full, const std::vector<uint32_t> &blockOf,
                            uint32_t win, uint32_t blocksX, uint32_t gridW,
                            std::vector<float> &out);

    /// Patch embed (temporal sum), bilinear position table, and ln_pre.
    bool visionTowerInput(const MuseVisionConfig &config, const VisionWeightLookup &weight,
                          const std::vector<float> &patches, uint32_t gridWidth,
                          uint32_t gridHeight, std::vector<float> &x, std::string &err);

}// namespace tinycoder::musevision
