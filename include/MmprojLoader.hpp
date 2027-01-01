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

namespace tinycoder::musevision {

    /// Geometry and projector contract read from the Muse mmproj.
    struct MuseVisionConfig {
        uint32_t blockCount = 0;
        uint32_t embeddingLength = 0;
        uint32_t feedForwardLength = 0;
        uint32_t headCount = 0;
        uint32_t headDim = 0;
        uint32_t patchSize = 0;
        uint32_t patchTemporal = 2;
        uint32_t spatialMergeSize = 0;
        uint32_t imageSize = 0;
        uint32_t projectionDim = 0;
        uint32_t maxPosition = 0;
        /// Reference video_max_frame_tokens: cap on merged tokens per two-frame group.
        uint32_t videoMaxFrameTokens = 256;
        uint32_t windowSide = 0;
        uint32_t fullEvery = 4;
        uint32_t ropeTheta = 10000;
        uint32_t imageTokenId = 200092;
        uint32_t videoTokenId = 200091;
        float layerNormEps = 1.0e-5f;
        float imageMean[3] = {0.5f, 0.5f, 0.5f};
        float imageStd[3] = {0.5f, 0.5f, 0.5f};
        bool useGelu = true;
        std::string projectorType;

        /// Full attention at every fourth layer plus the last (3,7,...,47,49).
        bool isFullLayer(uint32_t layer) const {
            return blockCount != 0 && (layer + 1u == blockCount ||
                                       ((layer + 1u) % fullEvery) == 0u);
        }
    };

    /// One tensor record from the mmproj's table.
    struct MuseVisionTensor {
        std::string name;
        uint32_t type = 0;
        std::vector<uint32_t> shape;
    };

    /// Read the Muse vision mmproj header, geometry and tensor table.
    class MmprojLoader {
    public:
        static bool load(const std::string &path, MuseVisionConfig &config,
                         std::vector<MuseVisionTensor> &tensors, std::string &err);
    };

}// namespace tinycoder::musevision
