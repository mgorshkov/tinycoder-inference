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

#include "MuseLoader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#include "GGMLDequantize.hpp"
#include "GGMLQuantize.hpp"
#include "ModelConfig.hpp"

namespace tinycoder {

    namespace fs = std::filesystem;

    namespace {
        bool endsWith(const std::string &s, const std::string &suffix) {
            return s.size() >= suffix.size() &&
                   s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        const JsonValue *cfgFind(const JsonValue &root, const std::string &key) {
            const JsonValue *tc = root.find("text_config");
            if (tc && tc->type == JsonValue::Type::Object) {
                if (const JsonValue *v = tc->find(key)) return v;
            }
            return root.find(key);
        }

        uint32_t cfgU32(const JsonValue &root, const std::string &key, uint32_t def) {
            const JsonValue *v = cfgFind(root, key);
            return v ? static_cast<uint32_t>(v->asU64()) : def;
        }

        float cfgF32(const JsonValue &root, const std::string &key, float def) {
            const JsonValue *v = cfgFind(root, key);
            return v ? static_cast<float>(v->asNumber()) : def;
        }

        const JsonValue *cfgFindRope(const JsonValue &root, const std::string &key) {
            auto sub = [&](const JsonValue &obj) -> const JsonValue * {
                const JsonValue *rp = obj.find("rope_parameters");
                if (rp && rp->type == JsonValue::Type::Object) {
                    if (const JsonValue *v = rp->find(key)) return v;
                }
                return nullptr;
            };
            const JsonValue *tc = root.find("text_config");
            if (tc && tc->type == JsonValue::Type::Object) {
                if (const JsonValue *v = sub(*tc)) return v;
                if (const JsonValue *v = tc->find(key)) return v;
            }
            if (const JsonValue *v = sub(root)) return v;
            return root.find(key);
        }

        float cfgF32Rope(const JsonValue &root, const std::string &key, float def) {
            const JsonValue *v = cfgFindRope(root, key);
            return v ? static_cast<float>(v->asNumber()) : def;
        }

        // Scalar element of a norm/scale tensor, converted to float.
        float readFloat(const uint8_t *raw, SafetensorsReader::DType dtype, uint64_t i) {
            switch (dtype) {
                case SafetensorsReader::DType::F32: {
                    float v;
                    std::memcpy(&v, raw + i * 4, 4);
                    return v;
                }
                case SafetensorsReader::DType::F16: {
                    uint16_t h;
                    std::memcpy(&h, raw + i * 2, 2);
                    return GGMLDequantize::halfToFloat(h);
                }
                case SafetensorsReader::DType::BF16: {
                    uint16_t b;
                    std::memcpy(&b, raw + i * 2, 2);
                    uint32_t bits = static_cast<uint32_t>(b) << 16;
                    float v;
                    std::memcpy(&v, &bits, 4);
                    return v;
                }
                default:
                    return 0.0f;
            }
        }

    }// namespace

    MuseLoader::MuseLoader() = default;
    MuseLoader::~MuseLoader() = default;

    bool MuseLoader::isMusePath(const std::string &path) {
        std::error_code ec;
        if (!fs::is_directory(fs::path(path), ec)) return false;
        return fs::is_regular_file(fs::path(path) / "packed_quant_config.json", ec) &&
               fs::is_regular_file(fs::path(path) / "config.json", ec);
    }

    bool MuseLoader::discoverFiles(const std::string &path, std::string &configPath,
                                   std::string &tokenizerPath,
                                   std::vector<std::string> &shards) {
        std::error_code ec;
        if (!fs::is_directory(fs::path(path), ec)) {
            std::cerr << "[Muse] Not a directory: " << path << std::endl;
            return false;
        }
        directory_ = path;
        configPath = (fs::path(path) / "config.json").string();
        const std::string tok = (fs::path(path) / "tokenizer.json").string();
        if (fs::is_regular_file(tok, ec)) tokenizerPath = tok;
        for (const auto &entry: fs::directory_iterator(path, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string name = entry.path().filename().string();
            if (endsWith(name, ".safetensors")) {
                shards.push_back(entry.path().string());
            }
        }
        std::sort(shards.begin(), shards.end());
        if (shards.empty()) {
            std::cerr << "[Muse] No *.safetensors shards in " << path << std::endl;
            return false;
        }
        return true;
    }

    bool MuseLoader::parseConfig(const std::string &configPath) {
        std::ifstream f(configPath, std::ios::binary);
        if (!f.is_open()) {
            std::cerr << "[Muse] Cannot open config: " << configPath << std::endl;
            return false;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();

        JsonValue root;
        std::string err;
        if (!JsonValue::parse(text, root, &err) ||
            root.type != JsonValue::Type::Object) {
            std::cerr << "[Muse] config.json parse failed: " << err << std::endl;
            return false;
        }

        hidden_ = cfgU32(root, "hidden_size", 0);
        nLayers_ = cfgU32(root, "num_hidden_layers", 0);
        nHeads_ = cfgU32(root, "num_attention_heads", 0);
        nKvHeads_ = cfgU32(root, "num_key_value_heads", nHeads_);
        headDim_ = cfgU32(root, "head_dim", 0);
        if (headDim_ == 0 && nHeads_ > 0) headDim_ = hidden_ / nHeads_;
        vocab_ = cfgU32(root, "vocab_size", 0);
        inter_ = cfgU32(root, "intermediate_size", 0);
        qkScale_ = cfgF32(root, "qk_scale_factor", 1.0f);

        if (!parseVisionConfig(configPath)) {
            std::cerr << "[Muse] Failed to parse the vision config" << std::endl;
            return false;
        }
        const float ropeTheta = cfgF32Rope(root, "rope_theta", 500000.0f);
        config_.architecture = ARCH_MUSE_GLIMMER;
        config_.modelPath = directory_;
        config_.tokenizerPath = tokenizerPath_;
        config_.modelName = fs::path(directory_).filename().string();
        config_.hiddenSize = hidden_;
        config_.numLayers = nLayers_;
        config_.numAttentionHeads = nHeads_;
        config_.numKVHeads = nKvHeads_;
        config_.headDim = headDim_;
        config_.ropeDimensionCount = headDim_;
        config_.vocabSize = vocab_;
        config_.intermediateSize = inter_;
        config_.ropeTheta = ropeTheta;
        config_.ropeThetaSwa = ropeTheta;
        config_.slidingWindow = cfgU32(root, "sliding_window", 2048);
        config_.finalLogitSoftcapping = cfgF32(root, "final_logit_softcapping", 0.0f);
        config_.outputMultiplier = cfgF32(root, "output_multiplier", 1.0f);
        config_.maxSeqLen = cfgU32(root, "max_position_embeddings", 1048576);
        config_.layerNormEpsilon = cfgF32(root, "rms_norm_eps", 1e-5f);
        config_.postNormEpsilon = cfgF32(root, "post_norm_eps", 1e-8f);

        // Per-layer local/global pattern.  The GGUF uses the same bool array;
        // local blocks (sliding_attention) carry RoPE, global blocks are NoPE.
        if (const JsonValue *lt = cfgFind(root, "layer_types");
            lt && lt->type == JsonValue::Type::Array) {
            config_.swaPattern.clear();
            config_.slidingWindowPattern.clear();
            for (const auto &v: lt->array) {
                const bool local = v.asString() == "sliding_attention";
                config_.swaPattern.push_back(local);
                config_.slidingWindowPattern.push_back(local ? 1u : 0u);
            }
        }
        if (config_.swaPattern.size() != nLayers_) {
            std::cerr << "[Muse] layer_types size " << config_.swaPattern.size()
                      << " != num_hidden_layers " << nLayers_ << std::endl;
            return false;
        }
        return true;
    }

    void MuseLoader::addTensor(const std::string &name, uint32_t ggmlType, uint32_t rows,
                               uint32_t cols, std::vector<uint8_t> bytes) {
        TensorInfo info;
        info.name = name;
        info.type = ggmlType;
        info.shape = {cols, rows};
        info.size = bytes.size();
        auto buf = std::make_unique<std::vector<uint8_t>>(std::move(bytes));
        const uint8_t *ptr = buf->data();
        buffers_.push_back(std::move(buf));
        info.offset = reinterpret_cast<uint64_t>(ptr);
        recIndex_[name] = records_.size();
        records_.push_back(std::move(info));
    }

    bool MuseLoader::emitConstantVec(const std::string &ggmlName, uint32_t n, float value) {
        std::vector<float> f(n, value);
        std::vector<uint8_t> bytes(n * sizeof(float));
        std::memcpy(bytes.data(), f.data(), bytes.size());
        TensorInfo info;
        info.name = ggmlName;
        info.type = GGML_TYPE_F32;
        info.shape = {n};
        info.size = bytes.size();
        auto buf = std::make_unique<std::vector<uint8_t>>(std::move(bytes));
        info.offset = reinterpret_cast<uint64_t>(buf->data());
        buffers_.push_back(std::move(buf));
        recIndex_[ggmlName] = records_.size();
        records_.push_back(std::move(info));
        return true;
    }

    bool MuseLoader::emitNorm(const std::string &ggmlName, const std::string &hfName,
                              bool bump) {
        const auto *t = st_->find(hfName);
        if (!t) {
            std::cerr << "[Muse] Missing norm tensor " << hfName << std::endl;
            return false;
        }
        const uint64_t n = SafetensorsReader::numel(*t);
        const uint8_t *raw = st_->data(*t);
        if (raw == nullptr) return false;
        std::vector<float> f(n);
        for (uint64_t i = 0; i < n; ++i) {
            f[i] = readFloat(raw, t->dtype, i);
            if (bump) f[i] += 1.0f;
        }
        std::vector<uint8_t> bytes(n * sizeof(float));
        std::memcpy(bytes.data(), f.data(), bytes.size());
        TensorInfo info;
        info.name = ggmlName;
        info.type = GGML_TYPE_F32;
        info.shape = {static_cast<uint32_t>(n)};
        info.size = bytes.size();
        auto buf = std::make_unique<std::vector<uint8_t>>(std::move(bytes));
        info.offset = reinterpret_cast<uint64_t>(buf->data());
        buffers_.push_back(std::move(buf));
        recIndex_[ggmlName] = records_.size();
        records_.push_back(std::move(info));
        return true;
    }

    bool MuseLoader::emitPackedLinear(const std::string &ggmlName,
                                      const std::string &hfBase, uint32_t expectedOut,
                                      uint32_t expectedIn,
                                      const std::vector<uint32_t> *rowMap) {
        const auto *tp = st_->find(hfBase + ".weight_packed");
        const auto *ts = st_->find(hfBase + ".weight_scale");
        const auto *to = st_->find(hfBase + ".weight_offset");
        if (!tp || !ts || !to) {
            std::cerr << "[Muse] Missing packed tensor " << hfBase << std::endl;
            return false;
        }
        if (tp->shape.size() != 2 || ts->shape.size() != 2) {
            std::cerr << "[Muse] Unexpected packed shape for " << hfBase << std::endl;
            return false;
        }
        const uint32_t rows = static_cast<uint32_t>(tp->shape[0]);
        const uint32_t groups = static_cast<uint32_t>(ts->shape[1]);
        const uint32_t cols = groups * 256u;
        if (rows != expectedOut || cols != expectedIn) {
            std::cerr << "[Muse] " << hfBase << " shape " << rows << "x" << cols
                      << " != expected " << expectedOut << "x" << expectedIn
                      << std::endl;
            return false;
        }
        const uint8_t *packed = st_->data(*tp);
        const uint8_t *scale = st_->data(*ts);
        const uint8_t *offset = st_->data(*to);
        if (!packed || !scale || !offset) return false;

        const size_t blockBytes = ggmlTypeSize(GGML_TYPE_Q4_K);
        std::vector<uint8_t> out(static_cast<size_t>(rows) * groups * blockBytes);
        const size_t packedRowBytes = static_cast<size_t>(cols) / 2u;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t srcRow = rowMap ? (*rowMap)[r] : r;
            const uint8_t *pRow = packed + static_cast<size_t>(srcRow) * packedRowBytes;
            const uint64_t sBase = static_cast<uint64_t>(srcRow) * groups;
            uint8_t *dst = out.data() + static_cast<size_t>(r) * groups * blockBytes;
            float vals[256];
            for (uint32_t g = 0; g < groups; ++g) {
                const float s = readFloat(scale, ts->dtype, sBase + g);
                const float o = readFloat(offset, to->dtype, sBase + g);
                const uint8_t *pg = pRow + static_cast<size_t>(g) * 128u;
                for (uint32_t k = 0; k < 256u; ++k) {
                    const uint8_t byte = pg[k / 2u];
                    const int code = (k & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                    vals[k] = (static_cast<float>(code) + o) * s;
                }
                GGMLQuantize::quantizeQ4KBlock(vals, dst + static_cast<size_t>(g) * blockBytes);
            }
        }
        addTensor(ggmlName, GGML_TYPE_Q4_K, rows, cols, std::move(out));
        return true;
    }

    bool MuseLoader::emitAllTensors() {
        const std::string lm = "model.language_model.";
        if (!emitPackedLinear("token_embd.weight", lm + "embed_tokens", vocab_, hidden_,
                              nullptr))
            return false;
        if (!emitPackedLinear("output.weight", "lm_head", vocab_, hidden_, nullptr))
            return false;
        if (!emitNorm("output_norm.weight", lm + "norm.weight", false)) return false;

        for (uint32_t i = 0; i < nLayers_; ++i) {
            const std::string hf = lm + "layers." + std::to_string(i) + ".";
            const std::string blk = "blk." + std::to_string(i) + ".";
            const uint32_t qRows = nHeads_ * headDim_;
            const uint32_t kvRows = nKvHeads_ * headDim_;

            // HF rotate_half -> llama.cpp NORM row order for Q and K.
            std::vector<uint32_t> qMap(qRows);
            for (uint32_t r = 0; r < qRows; ++r) {
                const uint32_t h = r / headDim_;
                const uint32_t within = r % headDim_;
                qMap[r] = h * headDim_ + (within & 1u) * (headDim_ / 2u) + (within >> 1);
            }
            std::vector<uint32_t> kMap(kvRows);
            for (uint32_t r = 0; r < kvRows; ++r) {
                const uint32_t h = r / headDim_;
                const uint32_t within = r % headDim_;
                kMap[r] = h * headDim_ + (within & 1u) * (headDim_ / 2u) + (within >> 1);
            }

            if (!emitPackedLinear(blk + "attn_q.weight", hf + "self_attn.q_proj", qRows,
                                  hidden_, &qMap))
                return false;
            if (!emitPackedLinear(blk + "attn_k.weight", hf + "self_attn.k_proj", kvRows,
                                  hidden_, &kMap))
                return false;
            if (!emitPackedLinear(blk + "attn_v.weight", hf + "self_attn.v_proj", kvRows,
                                  hidden_, nullptr))
                return false;
            if (!emitPackedLinear(blk + "attn_output.weight", hf + "self_attn.o_proj",
                                  hidden_, qRows, nullptr))
                return false;
            if (!emitPackedLinear(blk + "attn_gate.weight", hf + "self_attn.gate_proj",
                                  qRows, hidden_, nullptr))
                return false;
            if (!emitPackedLinear(blk + "ffn_gate.weight", hf + "mlp.gate_proj", inter_,
                                  hidden_, nullptr))
                return false;
            if (!emitPackedLinear(blk + "ffn_up.weight", hf + "mlp.up_proj", inter_,
                                  hidden_, nullptr))
                return false;
            if (!emitPackedLinear(blk + "ffn_down.weight", hf + "mlp.down_proj", hidden_,
                                  inter_, nullptr))
                return false;

            if (!emitNorm(blk + "attn_norm.weight", hf + "input_layernorm.weight", true))
                return false;
            if (!emitNorm(blk + "post_attention_norm.weight",
                          hf + "post_attention_layernorm.weight", true))
                return false;
            if (!emitNorm(blk + "ffn_norm.weight", hf + "pre_feedforward_layernorm.weight",
                          true))
                return false;
            if (!emitNorm(blk + "post_ffw_norm.weight",
                          hf + "post_feedforward_layernorm.weight", true))
                return false;
            // The packed checkpoint has no QK-norm tensors: the reference is a
            // scaleless RMSNorm followed by qk_scale_factor on Q.  llm.cpp
            // absorbs the factor into a synthesized weight vector, which the
            // engine's weighted QK norm reproduces exactly.
            if (!emitConstantVec(blk + "attn_q_norm.weight", headDim_, qkScale_))
                return false;
            if (!emitConstantVec(blk + "attn_k_norm.weight", headDim_, 1.0f))
                return false;
        }
        return true;
    }

    bool MuseLoader::loadMetadata(const std::string &path) {
        std::string configPath, tokenizerPath;
        std::vector<std::string> shards;
        if (!discoverFiles(path, configPath, tokenizerPath, shards)) return false;
        tokenizerPath_ = tokenizerPath;
        if (!parseConfig(configPath)) return false;
        st_ = std::make_unique<SafetensorsReader>();
        if (!st_->open(shards)) {
            std::cerr << "[Muse] Failed to open safetensors shards" << std::endl;
            return false;
        }
        return buildVisionTable();
    }

    bool MuseLoader::load(const std::string &path) {
        std::string configPath, tokenizerPath;
        std::vector<std::string> shards;
        if (!discoverFiles(path, configPath, tokenizerPath, shards)) return false;
        tokenizerPath_ = tokenizerPath;
        if (!parseConfig(configPath)) return false;

        st_ = std::make_unique<SafetensorsReader>();
        if (!st_->open(shards)) {
            std::cerr << "[Muse] Failed to open safetensors shards" << std::endl;
            return false;
        }
        std::cout << "[Muse] Opened " << shards.size() << " shard(s), "
                  << st_->tensors().size() << " tensors; converting packed INT4 to Q4_K"
                  << std::endl;

        // The conversion is OpenMP-parallel; widen the affinity mask for the
        // one-off load so a ThreadPool-pinned main thread does not serialize it.
        struct AffinityScope {
#if defined(__linux__)
            cpu_set_t saved{};
            bool haveSaved = false;
            AffinityScope() {
                if (pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t),
                                           &saved) == 0) {
                    haveSaved = true;
                    cpu_set_t all;
                    CPU_ZERO(&all);
                    const long n = sysconf(_SC_NPROCESSORS_ONLN);
                    for (long i = 0; i < n; ++i) CPU_SET(static_cast<int>(i), &all);
                    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &all);
                }
            }
            ~AffinityScope() {
                if (haveSaved) {
                    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &saved);
                }
            }
#else
            AffinityScope() = default;
#endif
        } affinityScope;
#if defined(_OPENMP)
        omp_set_num_threads(std::max(1, omp_get_num_procs()));
#endif
        const auto t0 = std::chrono::steady_clock::now();
        if (!emitAllTensors()) {
            std::cerr << "[Muse] Failed to materialize tensors" << std::endl;
            return false;
        }
        if (!buildVisionTable()) return false;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
        std::cout << "[Muse] Materialized " << records_.size()
                  << " GGUF-named tensors in " << ms << " ms" << std::endl;
        return true;
    }

    const uint8_t *MuseLoader::getTensor(const std::string &name) const {
        auto it = recIndex_.find(name);
        if (it == recIndex_.end()) return nullptr;
        return buffers_[it->second]->empty() ? nullptr : buffers_[it->second]->data();
    }

    const TensorInfo *MuseLoader::getTensorInfo(const std::string &name) const {
        auto it = recIndex_.find(name);
        if (it == recIndex_.end()) return nullptr;
        infoScratch_ = records_[it->second];
        return &infoScratch_;
    }


    bool MuseLoader::buildVisionTable() {
        if (!st_ || !st_->isOpen()) return false;
        const auto endsWith = [](const std::string &text, const std::string &suffix) {
            return text.size() >= suffix.size() &&
                   text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
        };
        auto mapRest = [&endsWith](const std::string &rest) -> std::string {
            static const std::pair<const char *, const char *> modules[] = {
                    {"attn.q_proj.", "attn_q."},
                    {"attn.k_proj.", "attn_k."},
                    {"attn.v_proj.", "attn_v."},
                    {"attn.proj.", "attn_out."},
                    {"mlp.fc1.", "ffn_up."},
                    {"mlp.fc2.", "ffn_down."},
                    {"norm1.", "ln1."},
                    {"norm2.", "ln2."},
            };
            std::string out = rest;
            for (const auto &[from, to]: modules) {
                const std::string prefix(from);
                if (out.rfind(prefix, 0) == 0) {
                    out = std::string(to) + out.substr(prefix.size());
                    break;
                }
            }
            if (endsWith(out, "weight_packed")) {
                out = out.substr(0, out.size() - std::strlen("weight_packed")) + "weight";
            }
            return out;
        };
        for (const SafetensorsReader::TensorDesc &d: st_->tensors()) {
            const std::string &hf = d.name;
            if (hf.rfind("model.vision", 0) != 0) continue;
            if (endsWith(hf, "weight_scale") || endsWith(hf, "weight_min")) continue;

            const bool isMm = hf.rfind("model.vision_adapter.", 0) == 0 ||
                              hf == "model.vision_projection.weight";
            const bool isPatch = hf == "model.vision_tower.patch_embedder.patch_embedding.weight";
            const bool isPackedWeight = endsWith(hf, "weight_packed");
            const bool isWeight = endsWith(hf, "weight") && !isPackedWeight;
            const bool isInt8Module = hf.find("attn.v_proj.") != std::string::npos ||
                                      hf.find("mlp.fc2.") != std::string::npos;

            if (isPatch) {
                const uint32_t out = static_cast<uint32_t>(d.shape[0]);
                const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(
                        static_cast<double>(d.shape[1]) / 6.0)));
                const std::vector<uint32_t> shape{side, side, 3u, out};
                addVisionRecord("v.patch_embd.weight", GGML_TYPE_F32, shape);
                addVisionRecord("v.patch_embd.weight.1", GGML_TYPE_F32, shape);
                continue;
            }

            std::string name;
            if (hf.rfind("model.vision_adapter.fc1.", 0) == 0) {
                name = "mm.0." + hf.substr(std::strlen("model.vision_adapter.fc1."));
            } else if (hf.rfind("model.vision_adapter.fc2.", 0) == 0) {
                name = "mm.1." + hf.substr(std::strlen("model.vision_adapter.fc2."));
            } else if (hf.rfind("model.vision_projection.", 0) == 0) {
                name = "mm.2." + hf.substr(std::strlen("model.vision_projection."));
            } else if (hf.rfind("model.vision_tower.ln_pre.", 0) == 0) {
                name = "v.pre_ln." + hf.substr(std::strlen("model.vision_tower.ln_pre."));
            } else if (hf.rfind("model.vision_tower.ln_post.", 0) == 0) {
                name = "v.post_ln." + hf.substr(std::strlen("model.vision_tower.ln_post."));
            } else if (hf == "model.vision_tower.patch_embedder.position_embedding_table.weight") {
                name = "v.position_embd.weight";
            } else if (hf.rfind("model.vision_tower.layers.", 0) == 0) {
                const std::string after = hf.substr(std::strlen("model.vision_tower.layers."));
                const std::size_t dot = after.find('.');
                if (dot == std::string::npos) return false;
                name = "v.blk." + after.substr(0, dot) + "." + mapRest(after.substr(dot + 1));
            } else {
                return false;
            }

            uint32_t type = GGML_TYPE_F32;
            std::vector<uint32_t> shape;
            if (isPackedWeight) {
                type = GGML_TYPE_Q4_1;
                shape = {static_cast<uint32_t>(d.shape[1] * 2), static_cast<uint32_t>(d.shape[0])};
            } else if (isInt8Module && isWeight) {
                type = GGML_TYPE_Q8_0;
                shape = {static_cast<uint32_t>(d.shape[1]), static_cast<uint32_t>(d.shape[0])};
            } else if (d.shape.size() == 1) {
                shape = {static_cast<uint32_t>(d.shape[0])};
            } else {
                type = isMm ? GGML_TYPE_BF16 : GGML_TYPE_F32;
                shape = {static_cast<uint32_t>(d.shape[1]), static_cast<uint32_t>(d.shape[0])};
            }
            std::vector<uint8_t> bytes;
            if (isPackedWeight) {
                const std::string prefix = hf.substr(0, hf.size() - std::strlen("weight_packed"));
                const auto *scaleDesc = st_->find(prefix + "weight_scale");
                const auto *minDesc = st_->find(prefix + "weight_min");
                if (!scaleDesc || !minDesc) return false;
                const uint32_t N = static_cast<uint32_t>(d.shape[0]);
                const uint32_t K = static_cast<uint32_t>(d.shape[1]) * 2;
                const uint32_t blocks = K / 32;
                const uint8_t *pk = st_->data(d);
                const uint8_t *sc = st_->data(*scaleDesc);
                const uint8_t *mn = st_->data(*minDesc);
                bytes.resize(static_cast<size_t>(N) * blocks * 20);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t b = 0; b < blocks; ++b) {
                        const uint8_t *pkRow = pk + (static_cast<size_t>(n) * blocks + b) * 16;
                        const uint8_t *s = sc + (static_cast<size_t>(n) * blocks + b) * 2;
                        const uint8_t *m = mn + (static_cast<size_t>(n) * blocks + b) * 2;
                        uint8_t *o = bytes.data() + (static_cast<size_t>(n) * blocks + b) * 20;
                        o[0] = s[0];
                        o[1] = s[1];
                        o[2] = m[0];
                        o[3] = m[1];
                        for (uint32_t j = 0; j < 16; ++j) {
                            const auto nib = [&](uint32_t col) -> uint8_t {
                                return static_cast<uint8_t>((pkRow[col / 2] >> ((col % 2) ? 4u : 0u)) & 0x0Fu);
                            };
                            o[4 + j] = static_cast<uint8_t>(nib(j) | (nib(j + 16) << 4));
                        }
                    }
                }
            } else if (isInt8Module && isWeight) {
                const std::string prefix = hf.substr(0, hf.size() - std::strlen("weight"));
                const auto *scaleDesc = st_->find(prefix + "weight_scale");
                if (!scaleDesc) return false;
                const uint32_t N = static_cast<uint32_t>(d.shape[0]);
                const uint32_t K = static_cast<uint32_t>(d.shape[1]);
                const uint32_t blocks = K / 32;
                const uint8_t *w = st_->data(d);
                const uint8_t *sc = st_->data(*scaleDesc);
                bytes.resize(static_cast<size_t>(N) * blocks * 34);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t b = 0; b < blocks; ++b) {
                        uint8_t *o = bytes.data() + (static_cast<size_t>(n) * blocks + b) * 34;
                        const uint8_t *s = sc + (static_cast<size_t>(n) * blocks + b) * 2;
                        o[0] = s[0];
                        o[1] = s[1];
                        std::memcpy(o + 2, w + (static_cast<size_t>(n) * K + b * 32), 32);
                    }
                }
            } else if (isMm) {
                const size_t n = st_->numel(d) * 2;
                const uint8_t *src = st_->data(d);
                bytes.assign(src, src + n);
            } else {
                const size_t n = st_->numel(d);
                const uint8_t *src = st_->data(d);
                if (d.dtype == SafetensorsReader::DType::BF16) {
                    bytes.resize(n * 4);
                    for (size_t i = 0; i < n; ++i) {
                        const uint32_t u = (static_cast<uint32_t>(src[2 * i]) << 16) |
                                           (static_cast<uint32_t>(src[2 * i + 1]) << 24);
                        std::memcpy(bytes.data() + i * 4, &u, 4);
                    }
                } else {
                    bytes.assign(src, src + n * 4);
                }
            }
            addVisionRecord(name, type, shape, std::move(bytes));
        }
        return true;
    }

    void MuseLoader::addVisionRecord(const std::string &name, uint32_t type,
                                     const std::vector<uint32_t> &shape,
                                     std::vector<uint8_t> bytes) {
        TensorInfo info;
        info.name = name;
        info.type = type;
        info.shape = shape;
        info.size = bytes.size();
        auto buf = std::make_unique<std::vector<uint8_t>>(std::move(bytes));
        info.offset = reinterpret_cast<uint64_t>(buf->data());
        buffers_.push_back(std::move(buf));
        recIndex_[name] = records_.size();
        records_.push_back(std::move(info));
    }

    MuseLoader::VisionSource MuseLoader::selectVisionSource(const std::string &path,
                                                            std::string &err) {
        err.clear();
        VisionSource result;
        std::error_code ec;
        const std::filesystem::path input(path);
        const std::filesystem::path dir = std::filesystem::is_directory(input, ec) ? input
                                                                                   : input.parent_path();
        std::string mmproj;
        for (const auto &entry: std::filesystem::directory_iterator(dir, ec)) {
            const std::string fn = entry.path().filename().string();
            if (fn.rfind("mmproj-", 0) == 0 && fn.size() > 12 &&
                fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                mmproj = entry.path().string();
                break;
            }
        }
        const bool packed = isMusePath(dir.string());
        if (!mmproj.empty() && packed) {
            err = "vision: both an mmproj and packed vision tensors in " + dir.string();
            return result;
        }
        if (!mmproj.empty()) {
            result.kind = VisionSourceKind::Mmproj;
            result.mmprojPath = mmproj;
        } else if (packed) {
            result.kind = VisionSourceKind::Packed;
        }
        return result;
    }

    bool MuseLoader::parseVisionConfig(const std::string &configPath) {
        std::ifstream f(configPath, std::ios::binary);
        if (!f.is_open()) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        JsonValue root;
        std::string perr;
        if (!JsonValue::parse(ss.str(), root, &perr) || root.type != JsonValue::Type::Object)
            return false;
        auto u32 = [](const JsonValue &obj, const char *key, uint32_t def) {
            const JsonValue *v = obj.find(key);
            if (!v) return def;
            return static_cast<uint32_t>(v->asNumber());
        };
        auto f32 = [](const JsonValue &obj, const char *key, float def) {
            const JsonValue *v = obj.find(key);
            if (!v) return def;
            return static_cast<float>(v->asNumber());
        };
        musevision::MuseVisionConfig cfg;
        const JsonValue *vc = root.find("vision_config");
        if (vc && vc->type == JsonValue::Type::Object) {
            cfg.blockCount = u32(*vc, "num_hidden_layers", 50);
            cfg.embeddingLength = u32(*vc, "hidden_size", 1536);
            cfg.feedForwardLength = u32(*vc, "intermediate_size", 8960);
            cfg.headCount = u32(*vc, "num_attention_heads", 16);
            cfg.patchSize = u32(*vc, "patch_size", 14);
            cfg.patchTemporal = u32(*vc, "patch_temporal", 2);
            cfg.spatialMergeSize = u32(*vc, "merge_size", 2);
            cfg.maxPosition = u32(*vc, "max_position_embeddings", 1024);
            cfg.layerNormEps = f32(*vc, "layer_norm_eps", 1.0e-5f);
            if (const JsonValue *rp = vc->find("rope_parameters");
                rp && rp->type == JsonValue::Type::Object)
                cfg.ropeTheta = u32(*rp, "rope_theta", 10000);
            const JsonValue *ac = vc->find("hidden_act");
            if (ac && ac->type == JsonValue::Type::String) cfg.useGelu = ac->asString() == "gelu";
        }
        cfg.headDim = cfg.headCount ? cfg.embeddingLength / cfg.headCount : 96;
        cfg.windowSide = static_cast<uint32_t>(std::lround(std::sqrt(
                static_cast<double>(cfg.maxPosition))));
        cfg.imageTokenId = u32(root, "image_token_id", 200092);
        cfg.videoTokenId = u32(root, "video_token_id", 200091);
        const std::filesystem::path pre =
                std::filesystem::path(configPath).parent_path() / "preprocessor_config.json";
        std::ifstream pf(pre, std::ios::binary);
        if (pf.is_open()) {
            std::stringstream pss;
            pss << pf.rdbuf();
            JsonValue proot;
            if (JsonValue::parse(pss.str(), proot, &perr) && proot.type == JsonValue::Type::Object) {
                cfg.imageSize = u32(proot, "image_size", cfg.imageSize);
                if (const JsonValue *v = proot.find("image_mean");
                    v && v->type == JsonValue::Type::Array && !v->array.empty())
                    for (float &m: cfg.imageMean) m = static_cast<float>(v->array[0].asNumber());
                if (const JsonValue *v = proot.find("image_std");
                    v && v->type == JsonValue::Type::Array && !v->array.empty())
                    for (float &sd: cfg.imageStd) sd = static_cast<float>(v->array[0].asNumber());
            }
        }
        if (cfg.imageSize == 0) cfg.imageSize = 896;
        visionConfig_ = cfg;
        return true;
    }

}// namespace tinycoder
