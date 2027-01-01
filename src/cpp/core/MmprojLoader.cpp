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

#include "MmprojLoader.hpp"

#include "GGUFLoader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace tinycoder::musevision {
    namespace {
        bool parseU32(const std::string &text, uint32_t &value) {
            if (text.empty()) return false;
            char *end = nullptr;
            const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
            if (end == text.c_str() || *end != '\0') return false;
            value = static_cast<uint32_t>(parsed);
            return true;
        }

        bool parseF32(const std::string &text, float &value) {
            if (text.empty()) return false;
            char *end = nullptr;
            const float parsed = std::strtof(text.c_str(), &end);
            if (end == text.c_str() || *end != '\0') return false;
            value = parsed;
            return true;
        }

        bool requireU32(const GGUFLoader &g, const char *key, uint32_t &out) {
            return parseU32(g.metadataValue(key), out) && out != 0;
        }
    }// namespace

    bool MmprojLoader::load(const std::string &path, MuseVisionConfig &config,
                            std::vector<MuseVisionTensor> &tensors, std::string &err) {
        err.clear();
        tensors.clear();
        config = MuseVisionConfig{};

        GGUFLoader loader;
        if (!loader.loadMetadata(path)) {
            err = "mmproj: cannot read " + path;
            return false;
        }
        if (loader.metadataValue("clip.has_vision_encoder") != "true") {
            err = "mmproj: not a Muse vision projector (no clip.has_vision_encoder)";
            return false;
        }

        MuseVisionConfig cfg;
        if (!requireU32(loader, "clip.vision.block_count", cfg.blockCount) ||
            !requireU32(loader, "clip.vision.embedding_length", cfg.embeddingLength) ||
            !requireU32(loader, "clip.vision.feed_forward_length", cfg.feedForwardLength) ||
            !requireU32(loader, "clip.vision.attention.head_count", cfg.headCount) ||
            !requireU32(loader, "clip.vision.patch_size", cfg.patchSize) ||
            !requireU32(loader, "clip.vision.spatial_merge_size", cfg.spatialMergeSize) ||
            !requireU32(loader, "clip.vision.image_size", cfg.imageSize) ||
            !requireU32(loader, "clip.vision.projection_dim", cfg.projectionDim)) {
            err = "mmproj: missing clip.vision geometry metadata";
            return false;
        }
        if (cfg.headCount != 0 && cfg.embeddingLength % cfg.headCount != 0) {
            err = "mmproj: embedding length is not divisible by the head count";
            return false;
        }
        cfg.headDim = cfg.embeddingLength / cfg.headCount;
        float eps = 0.0f;
        if (parseF32(loader.metadataValue("clip.vision.attention.layer_norm_epsilon"), eps)) {
            cfg.layerNormEps = eps;
        }
        float mean = 0.5f;
        float std = 0.5f;
        if (parseF32(loader.metadataValue("clip.vision.image_mean"), mean)) {
            for (float &v: cfg.imageMean) v = mean;
        }
        if (parseF32(loader.metadataValue("clip.vision.image_std"), std)) {
            for (float &v: cfg.imageStd) v = std;
        }
        cfg.useGelu = loader.metadataValue("clip.use_gelu") != "false";
        cfg.projectorType = loader.metadataValue("clip.vision.projector_type");

        for (const TensorInfo &t: loader.tensorRecords()) {
            MuseVisionTensor out;
            out.name = t.name;
            out.type = t.type;
            out.shape = t.shape;
            tensors.push_back(std::move(out));
        }
        if (tensors.empty()) {
            err = "mmproj: no vision tensors";
            return false;
        }
        // The two patch-embedding tensors are the temporal pair; the position
        // table's element count gives the 32x32 grid and the 1024 max positions.
        uint32_t patchEmbd = 0;
        for (const MuseVisionTensor &t: tensors) {
            if (t.name.rfind("v.patch_embd.weight", 0) == 0) ++patchEmbd;
            if (t.name == "v.position_embd.weight" && !t.shape.empty()) {
                uint32_t elems = 1;
                for (const uint32_t d: t.shape) elems *= d;
                cfg.maxPosition = elems / std::max(1u, cfg.embeddingLength);
            }
        }
        cfg.patchTemporal = patchEmbd != 0 ? patchEmbd : 2u;
        cfg.windowSide = cfg.maxPosition != 0
                                 ? static_cast<uint32_t>(std::lround(std::sqrt(
                                           static_cast<double>(cfg.maxPosition))))
                                 : 0u;
        config = cfg;
        return true;
    }
}// namespace tinycoder::musevision
