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

#include "gpu/MuseVisionGpu.hpp"

#include "GGUFLoader.hpp"
#include "MuseLoader.hpp"

namespace tinycoder::musevision {
    bool MuseVisionGpu::build(const std::string &modelPath, MuseVisionGpu &out, std::string &err) {
        err.clear();
        out.weights_.clear();
        std::string sourceErr;
        const auto source = MuseLoader::selectVisionSource(modelPath, sourceErr);
        if (source.kind == MuseLoader::VisionSourceKind::None) {
            err = sourceErr.empty() ? "vision: no vision source for " + modelPath : sourceErr;
            return false;
        }
        auto addWeight = [&out](const TensorInfo &r, const uint8_t *data) {
            MuseVisionWeight w;
            w.name = r.name;
            w.type = r.type;
            w.shape = r.shape;
            size_t elems = 1;
            for (uint32_t d: r.shape) elems *= d;
            size_t bytes = r.size;
            if (bytes == 0) {
                if (r.type == 0) bytes = elems * 4;
                else if (r.type == 30)
                    bytes = elems * 2;
                else if (r.type == 3)
                    bytes = elems / 32 * 20;
                else if (r.type == 8)
                    bytes = elems / 32 * 34;
            }
            w.bytes.assign(data, data + bytes);
            out.weights_.push_back(std::move(w));
        };
        if (source.kind == MuseLoader::VisionSourceKind::Mmproj) {
            std::vector<MuseVisionTensor> mmprojTable;
            std::string cfgErr;
            if (!MmprojLoader::load(source.mmprojPath, out.config_, mmprojTable, cfgErr)) {
                err = cfgErr;
                return false;
            }
            GGUFLoader loader;
            if (!loader.load(source.mmprojPath)) {
                err = "vision: cannot load " + source.mmprojPath;
                return false;
            }
            for (const auto &r: loader.tensorRecords()) {
                if (r.name.rfind("v.", 0) != 0 && r.name.rfind("mm.", 0) != 0) continue;
                const uint8_t *data = loader.getTensor(r.name);
                if (data != nullptr) addWeight(r, data);
            }
        } else {
            MuseLoader loader;
            if (!loader.loadMetadata(modelPath)) {
                err = "vision: cannot load packed tensors from " + modelPath;
                return false;
            }
            for (const auto &r: loader.tensorRecords()) {
                if (r.name.rfind("v.", 0) != 0 && r.name.rfind("mm.", 0) != 0) continue;
                const uint8_t *data = loader.getTensor(r.name);
                if (data != nullptr) addWeight(r, data);
            }
            out.config_ = loader.visionConfig();
        }
        if (out.weights_.empty()) {
            err = "vision: no loaded vision weights";
            return false;
        }
        return true;
    }

    bool MuseVisionGpu::encodeImage(const std::vector<float> &patches, uint32_t gridWidth,
                                    uint32_t gridHeight, std::vector<float> &features,
                                    std::string &err) {
        // Device GEMMs first; the CPU reference remains the fallback when the
        // device path is unavailable or a GEMM is refused.
        if (encodeVisionHybrid(config_, weights_, patches, gridWidth, gridHeight, features, err))
            return true;
        return encodeVisionCpu(config_, weights_, patches, gridWidth, gridHeight, features, err);
    }
}// namespace tinycoder::musevision
