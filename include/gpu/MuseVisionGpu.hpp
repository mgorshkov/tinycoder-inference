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

#include "MmprojLoader.hpp"

namespace tinycoder::musevision {

    /// One loaded vision weight (GGUF names v.* / mm.*).
    struct MuseVisionWeight {
        std::string name;
        uint32_t type = 0;
        std::vector<uint32_t> shape;
        std::vector<uint8_t> bytes;
    };

    /// Muse vision tower on the GPU. The implementation lands in
    /// cuda/muse/MuseVisionGpu.cu; build() resolves the vision source (mmproj or
    /// packed tensors) and encodeImage() runs patch embed, ln_pre, 50 blocks,
    /// ln_post, the 2x2 merge, the adapter and the vision projection.
    class MuseVisionGpu {
    public:
        static bool build(const std::string &modelPath, MuseVisionGpu &out, std::string &err);

        bool encodeImage(const std::vector<float> &patches, uint32_t gridWidth,
                         uint32_t gridHeight, std::vector<float> &features, std::string &err);

        const std::vector<MuseVisionWeight> &weights() const { return weights_; }
        const MuseVisionConfig &config() const { return config_; }

    private:
        std::vector<MuseVisionWeight> weights_;
        MuseVisionConfig config_;
    };

    /// Full CPU reference tower used to validate the GPU kernels.
    bool encodeVisionCpu(const MuseVisionConfig &config,
                         const std::vector<MuseVisionWeight> &weights,
                         const std::vector<float> &patches, uint32_t gridWidth,
                         uint32_t gridHeight, std::vector<float> &features, std::string &err);

    /// GPU hybrid encoder: projection GEMMs on the device, the rest on the
    /// CPU reference helpers. Used by MuseVisionGpu::encodeImage.
    bool encodeVisionHybrid(const MuseVisionConfig &config,
                            const std::vector<MuseVisionWeight> &weights,
                            const std::vector<float> &patches, uint32_t gridWidth,
                            uint32_t gridHeight, std::vector<float> &features, std::string &err);

}// namespace tinycoder::musevision
