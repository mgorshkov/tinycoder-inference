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

#include "DFlashLoader.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <sstream>
#include <vector>

namespace tinycoder::dflash {

    namespace {

        bool endsWith(const std::string &s, const std::string &suffix) {
            return s.size() >= suffix.size() &&
                   s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        bool parseU32(const std::string &v, uint32_t &out) {
            if (v.empty()) return false;
            try {
                size_t used = 0;
                const unsigned long long n = std::stoull(v, &used, 10);
                if (used != v.size() || n > std::numeric_limits<uint32_t>::max()) return false;
                out = static_cast<uint32_t>(n);
                return true;
            } catch (...) {
                return false;
            }
        }

        bool parseF32(const std::string &v, float &out) {
            if (v.empty()) return false;
            try {
                size_t used = 0;
                out = std::stof(v, &used);
                return used == v.size();
            } catch (...) {
                return false;
            }
        }

        bool parseCsvU32(const std::string &v, std::vector<uint32_t> &out) {
            out.clear();
            if (v.empty()) return true;
            std::stringstream ss(v);
            std::string item;
            while (std::getline(ss, item, ',')) {
                uint32_t n = 0;
                if (!parseU32(item, n)) return false;
                out.push_back(n);
            }
            return true;
        }

        std::vector<std::filesystem::path> candidatesIn(const std::filesystem::path &dir) {
            std::vector<std::filesystem::path> out;
            std::error_code ec;
            if (!std::filesystem::is_directory(dir, ec)) return out;
            for (const auto &entry: std::filesystem::directory_iterator(dir, ec)) {
                if (ec) break;
                if (!entry.is_regular_file(ec)) continue;
                const std::string name = entry.path().filename().string();
                if (name.size() > 7 && name.rfind("dflash-", 0) == 0 &&
                    endsWith(name, ".gguf")) {
                    out.push_back(entry.path());
                }
            }
            std::sort(out.begin(), out.end());
            return out;
        }

    }// namespace

    bool validateConfig(const Config &c, std::string &err) {
        if (c.nLayers != 5) {
            err = "DFlash-2: block_count must be 5";
            return false;
        }
        if (c.hidden != 6656 || c.ffn != 19968 || c.nHeads != 32 || c.nKVHeads != 8 ||
            c.headDim != 128) {
            err = "DFlash-2: unsupported model geometry";
            return false;
        }
        if (c.vocab != 202048) {
            err = "DFlash-2: vocab must be 202048";
            return false;
        }
        if (c.blockSize != 16 || c.convKernel != 2 || c.convGroup != 16 ||
            c.selectorRank != 256 || c.selectorTopK != 16) {
            err = "DFlash-2: unsupported conv/selector geometry";
            return false;
        }
        if (!c.hasSelector || !c.hasConv) {
            err = "DFlash-2: selector/conv tensors are required";
            return false;
        }
        if (c.slidingWindow != 2048 || c.attentionCausal || c.rmsEps <= 0.0f ||
            c.ropeTheta <= 0.0f || c.contextLength == 0) {
            err = "DFlash-2: invalid attention/norm metadata";
            return false;
        }
        if (c.targetLayers.size() != 5) {
            err = "DFlash-2: exactly five target layers are required";
            return false;
        }
        for (size_t i = 1; i < c.targetLayers.size(); ++i) {
            if (c.targetLayers[i] <= c.targetLayers[i - 1]) {
                err = "DFlash-2: target_layers must be strictly ascending";
                return false;
            }
        }
        if (c.maskTokenId >= c.vocab) {
            err = "DFlash-2: mask token is outside the vocabulary";
            return false;
        }
        return true;
    }

    bool validateTarget(const Config &c, uint32_t targetLayers, uint32_t targetHidden,
                        uint32_t targetVocab, std::string &err) {
        if (c.targetLayers.empty()) {
            err = "DFlash-2: no target layers";
            return false;
        }
        if (targetLayers <= c.targetLayers.back()) {
            err = "DFlash-2: target layer list exceeds the target depth";
            return false;
        }
        if (targetHidden != c.hidden || targetVocab != c.vocab) {
            err = "DFlash-2: target hidden/vocab does not match the drafter";
            return false;
        }
        return true;
    }

    Loader::Loader() = default;
    Loader::~Loader() = default;

    bool Loader::load(const std::string &path, std::string &err) {
        path_ = path;
        if (!gguf_.load(path)) {
            err = "cannot load DFlash GGUF: " + path;
            return false;
        }
        if (!parseConfig(err)) return false;
        if (!validateConfig(config_, err)) return false;
        return validateTensors(err);
    }

    bool Loader::loadMetadata(const std::string &path, std::string &err) {
        path_ = path;
        if (!gguf_.loadMetadata(path)) {
            err = "cannot read DFlash metadata: " + path;
            return false;
        }
        if (!parseConfig(err)) return false;
        if (!validateConfig(config_, err)) return false;
        return validateTensors(err);
    }

    const uint8_t *Loader::tensor(const std::string &name) const {
        return gguf_.getTensor(name);
    }

    const TensorInfo *Loader::tensorInfo(const std::string &name) const {
        return gguf_.getTensorInfo(name);
    }

    bool Loader::parseConfig(std::string &err) {
        const std::string &arch = gguf_.metadataValue("general.architecture");
        if (arch != "dflash") {
            err = "DFlash: general.architecture is not dflash";
            return false;
        }

        auto u32 = [&](const char *key, uint32_t &out) -> bool {
            if (!parseU32(gguf_.metadataValue(key), out)) {
                err = std::string("DFlash: missing/invalid metadata ") + key;
                return false;
            }
            return true;
        };
        auto f32 = [&](const char *key, float &out) -> bool {
            if (!parseF32(gguf_.metadataValue(key), out)) {
                err = std::string("DFlash: missing/invalid metadata ") + key;
                return false;
            }
            return true;
        };

        if (!u32("dflash.block_count", config_.nLayers) ||
            !u32("dflash.embedding_length", config_.hidden) ||
            !u32("dflash.feed_forward_length", config_.ffn) ||
            !u32("dflash.attention.head_count", config_.nHeads) ||
            !u32("dflash.attention.head_count_kv", config_.nKVHeads) ||
            !u32("dflash.attention.key_length", config_.headDim) ||
            !u32("dflash.context_length", config_.contextLength) ||
            !u32("dflash.attention.sliding_window", config_.slidingWindow) ||
            !u32("dflash.block_size", config_.blockSize) ||
            !u32("dflash.conv_kernel_size", config_.convKernel) ||
            !u32("dflash.conv_group_size", config_.convGroup) ||
            !u32("dflash.selector_rank", config_.selectorRank) ||
            !u32("dflash.selector_top_k", config_.selectorTopK) ||
            !u32("tokenizer.ggml.mask_token_id", config_.maskTokenId) ||
            !f32("dflash.attention.layer_norm_rms_epsilon", config_.rmsEps) ||
            !f32("dflash.rope.freq_base", config_.ropeTheta)) {
            return false;
        }

        uint32_t valueLength = 0;
        if (!u32("dflash.attention.value_length", valueLength)) return false;
        if (valueLength != config_.headDim) {
            err = "DFlash: key/value head lengths differ";
            return false;
        }

        const std::string &causal = gguf_.metadataValue("dflash.attention.causal");
        if (causal == "true" || causal == "1") {
            config_.attentionCausal = true;
        } else if (causal == "false" || causal == "0") {
            config_.attentionCausal = false;
        } else {
            err = "DFlash: invalid attention.causal metadata";
            return false;
        }

        if (!parseCsvU32(gguf_.metadataValue("dflash.target_layers"), config_.targetLayers)) {
            err = "DFlash: invalid target_layers array";
            return false;
        }

        config_.hasSelector = gguf_.getTensorInfo("selector_hidden.weight") != nullptr;
        config_.hasConv = gguf_.getTensorInfo("blk.0.attn_conv_proj.weight") != nullptr;
        // getTensorInfo() returns a per-loader scratch pointer; read it before
        // any later getTensorInfo() call overwrites it.
        const TensorInfo *pred = gguf_.getTensorInfo("selector_predecessor.weight");
        if (pred != nullptr && pred->shape.size() == 2) config_.vocab = pred->shape[1];
        return true;
    }

    bool Loader::validateTensors(std::string &err) {
        auto required = [&](const std::string &name, uint32_t type,
                            std::initializer_list<uint32_t> shape) -> bool {
            const TensorInfo *ti = gguf_.getTensorInfo(name);
            if (ti == nullptr) {
                err = "DFlash: missing tensor " + name;
                return false;
            }
            if (ti->type != type) {
                err = "DFlash: wrong tensor type for " + name;
                return false;
            }
            if (ti->shape.size() != shape.size()) {
                err = "DFlash: wrong tensor rank for " + name;
                return false;
            }
            size_t i = 0;
            for (uint32_t dim: shape) {
                if (ti->shape[i++] != dim) {
                    err = "DFlash: wrong tensor shape for " + name;
                    return false;
                }
            }
            return true;
        };

        if (!required("fc.weight", GGML_TYPE_Q4_K, {33280, 6656}) ||
            !required("enc.output_norm.weight", GGML_TYPE_F32, {6656}) ||
            !required("output_norm.weight", GGML_TYPE_F32, {6656}) ||
            !required("selector_hidden.weight", GGML_TYPE_BF16, {6656, 256}) ||
            !required("selector_predecessor.weight", GGML_TYPE_BF16, {256, 202048}) ||
            !required("selector_successor.weight", GGML_TYPE_BF16, {256, 202048})) {
            return false;
        }

        for (uint32_t i = 0; i < 5; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            if (!required(p + "attn_norm.weight", GGML_TYPE_F32, {6656}) ||
                !required(p + "attn_q.weight", GGML_TYPE_Q4_K, {6656, 4096}) ||
                !required(p + "attn_k.weight", GGML_TYPE_Q4_K, {6656, 1024}) ||
                !required(p + "attn_v.weight", GGML_TYPE_Q4_K, {6656, 1024}) ||
                !required(p + "attn_output.weight", GGML_TYPE_Q4_K, {4096, 6656}) ||
                !required(p + "attn_q_norm.weight", GGML_TYPE_F32, {128}) ||
                !required(p + "attn_k_norm.weight", GGML_TYPE_F32, {128}) ||
                !required(p + "ffn_norm.weight", GGML_TYPE_F32, {6656}) ||
                !required(p + "ffn_gate.weight", GGML_TYPE_Q4_K, {6656, 19968}) ||
                !required(p + "ffn_up.weight", GGML_TYPE_Q4_K, {6656, 19968}) ||
                !required(p + "ffn_down.weight", GGML_TYPE_Q4_K, {19968, 6656}) ||
                !required(p + "attn_conv_base", GGML_TYPE_F32, {6656, 2, 2}) ||
                !required(p + "attn_conv_proj.weight", GGML_TYPE_BF16, {6656, 1664}) ||
                !required(p + "ffn_conv_base", GGML_TYPE_F32, {6656, 2, 2}) ||
                !required(p + "ffn_conv_proj.weight", GGML_TYPE_BF16, {6656, 1664})) {
                return false;
            }
        }
        return true;
    }

    std::string findDrafterPath(const std::string &targetPath, std::string &err) {
        err.clear();
        const char *env = std::getenv("TINYCODER_DFLASH_PATH");
        if (env != nullptr && env[0] != '\0') {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(env, ec)) {
                err = "TINYCODER_DFLASH_PATH is not a regular file";
                return {};
            }
            return env;
        }

        std::filesystem::path target(targetPath);
        std::error_code ec;
        std::filesystem::path dir =
                std::filesystem::is_directory(target, ec) ? target : target.parent_path();
        if (dir.empty()) return {};

        auto local = candidatesIn(dir);
        if (local.size() > 1) {
            err = "multiple dflash-*.gguf candidates in the target directory";
            return {};
        }
        if (local.size() == 1) return local[0].string();

        const std::filesystem::path parent = dir.parent_path();
        if (parent.empty()) return {};
        const std::filesystem::path exact = parent / (dir.filename().string() + "-GGUF");
        auto preferred = candidatesIn(exact);
        if (preferred.size() > 1) {
            err = "multiple dflash-*.gguf candidates in the sibling directory";
            return {};
        }
        if (preferred.size() == 1) return preferred[0].string();

        std::vector<std::filesystem::path> siblings;
        for (const auto &entry: std::filesystem::directory_iterator(parent, ec)) {
            if (ec) break;
            if (!entry.is_directory(ec)) continue;
            const std::string name = entry.path().filename().string();
            if (!endsWith(name, "-GGUF")) continue;
            auto cand = candidatesIn(entry.path());
            if (cand.size() > 1) {
                err = "multiple dflash-*.gguf candidates in a sibling directory";
                return {};
            }
            if (!cand.empty()) siblings.push_back(cand[0]);
        }
        if (siblings.size() > 1) {
            err = "multiple sibling DFlash candidates; set TINYCODER_DFLASH_PATH";
            return {};
        }
        return siblings.empty() ? std::string() : siblings[0].string();
    }

}// namespace tinycoder::dflash
