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

#include "GGUFLoader.hpp"

namespace tinycoder::dflash {

    /// @brief Metadata of the official Muse-Glimmer DFlash-2 drafter GGUF.
    struct Config {
        uint32_t nLayers = 0;
        uint32_t hidden = 0;
        uint32_t ffn = 0;
        uint32_t nHeads = 0;
        uint32_t nKVHeads = 0;
        uint32_t headDim = 0;
        uint32_t vocab = 0;
        uint32_t blockSize = 0;
        uint32_t convKernel = 0;
        uint32_t convGroup = 0;
        uint32_t selectorRank = 0;
        uint32_t selectorTopK = 0;
        uint32_t maskTokenId = 0;
        uint32_t contextLength = 0;
        uint32_t slidingWindow = 0;
        bool attentionCausal = false;
        float rmsEps = 0.0f;
        float ropeTheta = 0.0f;
        /// Layer input indices whose raw residuals feed the drafter.
        std::vector<uint32_t> targetLayers;
        bool hasSelector = false;
        bool hasConv = false;
    };

    bool validateConfig(const Config &cfg, std::string &err);
    bool validateTarget(const Config &cfg, uint32_t targetLayers, uint32_t targetHidden,
                        uint32_t targetVocab, std::string &err);

    /// @brief GGUF-backed reader for DFlash-2 weights and metadata.
    class Loader {
    public:
        Loader();
        ~Loader();
        Loader(const Loader &) = delete;
        Loader &operator=(const Loader &) = delete;

        bool load(const std::string &path, std::string &err);
        bool loadMetadata(const std::string &path, std::string &err);

        const Config &config() const { return config_; }
        const uint8_t *tensor(const std::string &name) const;
        const TensorInfo *tensorInfo(const std::string &name) const;
        const std::vector<TensorInfo> &tensors() const { return gguf_.tensorRecords(); }
        const std::string &path() const { return path_; }

    private:
        bool parseConfig(std::string &err);
        bool validateTensors(std::string &err);

        GGUFLoader gguf_;
        Config config_;
        std::string path_;
    };

    /// @brief Resolve the DFlash GGUF beside the target model (or an explicit
    /// TINYCODER_DFLASH_PATH). Returns empty with no error when none exists.
    std::string findDrafterPath(const std::string &targetPath, std::string &err);

}// namespace tinycoder::dflash
