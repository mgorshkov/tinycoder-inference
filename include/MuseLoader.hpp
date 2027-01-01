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

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "IModelLoader.hpp"
#include "MmprojLoader.hpp"
#include "SafetensorsReader.hpp"

namespace tinycoder {

    /// @brief Loader for Meta's Muse-Glimmer-1.5-30B-INT4 packed safetensors
    /// checkpoint (the official folder, without a GGUF).
    ///
    /// The language-model weights are fractional_q4: one fp16 scale and one
    /// fp16 zero-point per row and 256 columns, two 4-bit codes per byte (low
    /// nibble = even column).  The engine's fast paths consume GGML Q4_K, so
    /// this loader dequantizes each packed group and requantizes it to Q4_K
    /// once.  The vision tensors are ignored; the text tower is the same model
    /// the official Q4_K GGUF carries.
    ///
    /// HF tensor names are mapped onto the GGUF names the engine already knows:
    ///   model.language_model.embed_tokens       -> token_embd.weight
    ///   lm_head                                 -> output.weight
    ///   model.language_model.layers.N...        -> blk.N...
    /// The four layer norms fold the HF `weight + 1` shift, Q/K rows are
    /// converted from HF's rotate_half layout to llama.cpp's NORM layout, and
    /// the QK-norm vectors are synthesized (Q = qk_scale_factor, K = 1).
    class MuseLoader : public IModelLoader {
    public:
        MuseLoader();
        ~MuseLoader() override;
        MuseLoader(const MuseLoader &) = delete;
        MuseLoader &operator=(const MuseLoader &) = delete;

        /// @brief Cheap path sniff: a directory holding packed_quant_config.json
        /// and config.json (the Meta INT4 release layout).
        static bool isMusePath(const std::string &path);

        bool load(const std::string &path) override;
        bool loadMetadata(const std::string &path) override;

        const ModelConfig &config() const override { return config_; }
        const PrismMetadata &prism() const override { return prism_; }
        const uint8_t *getTensor(const std::string &name) const override;
        const TensorInfo *getTensorInfo(const std::string &name) const override;
        const std::vector<TensorInfo> &tensorRecords() const override { return records_; }
        bool isGguf() const override { return false; }

        const std::string &directory() const { return directory_; }

        /// Vision geometry parsed from the packed folder's config/preprocessor.
        const musevision::MuseVisionConfig &visionConfig() const { return visionConfig_; }

        /// Vision source of a model folder: the mmproj sibling or the packed tensors.
        enum class VisionSourceKind { None,
                                      Mmproj,
                                      Packed };

        struct VisionSource {
            VisionSourceKind kind = VisionSourceKind::None;
            std::string mmprojPath;
        };

        /// Pick one vision source for `path` (file or folder); a folder carrying
        /// both an mmproj and the packed vision tensors is rejected.
        static VisionSource selectVisionSource(const std::string &path, std::string &err);

    private:
        bool discoverFiles(const std::string &path, std::string &configPath,
                           std::string &tokenizerPath, std::vector<std::string> &shards);
        bool parseConfig(const std::string &configPath);
        bool emitAllTensors();
        bool buildVisionTable();
        bool parseVisionConfig(const std::string &configPath);
        void addVisionRecord(const std::string &name, uint32_t type,
                             const std::vector<uint32_t> &shape, std::vector<uint8_t> bytes = {});

        // Emit one packed INT4 linear as Q4_K.  `rowMap` maps an output row in
        // the engine's layout to a source row (null = identity).
        bool emitPackedLinear(const std::string &ggmlName, const std::string &hfBase,
                              uint32_t expectedOut, uint32_t expectedIn,
                              const std::vector<uint32_t> *rowMap);
        // Emit one BF16/F16/F32 1-D norm, optionally folding the +1 shift.
        bool emitNorm(const std::string &ggmlName, const std::string &hfName, bool bump);
        // Synthesize a constant F32 vector.
        bool emitConstantVec(const std::string &ggmlName, uint32_t n, float value);

        void addTensor(const std::string &name, uint32_t ggmlType, uint32_t rows,
                       uint32_t cols, std::vector<uint8_t> bytes);

        ModelConfig config_;
        PrismMetadata prism_;

        std::string directory_;
        std::string tokenizerPath_;
        std::unique_ptr<SafetensorsReader> st_;

        std::vector<std::unique_ptr<std::vector<uint8_t>>> buffers_;
        std::vector<TensorInfo> records_;
        std::unordered_map<std::string, size_t> recIndex_;
        musevision::MuseVisionConfig visionConfig_;
        mutable TensorInfo infoScratch_;

        uint32_t hidden_ = 0;
        uint32_t nLayers_ = 0;
        uint32_t nHeads_ = 0;
        uint32_t nKvHeads_ = 0;
        uint32_t headDim_ = 0;
        uint32_t vocab_ = 0;
        uint32_t inter_ = 0;
        float qkScale_ = 1.0f;
    };

}// namespace tinycoder
