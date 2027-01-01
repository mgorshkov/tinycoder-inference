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

#include "GGUFLoader.hpp"
#include "MemHints.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tinycoder {

    /// @brief Derive the path of split part `index` (0-based) from the path of
    /// any part named `<prefix>-NNNNN-of-MMMMM.gguf`: both numbers are replaced
    /// with the requested part and the total, keeping the zero-padded width of
    /// the original.  Returns "" when the name has no `-NNNNN-of-MMMMM` tail, so
    /// the caller can report the naming it cannot follow instead of guessing.
    static std::string siblingShardPath(const std::string &path, uint32_t index,
                                        uint32_t count) {
        const size_t ext = path.rfind(".gguf");
        const size_t of = path.rfind("-of-");
        if (ext == std::string::npos || of == std::string::npos || of > ext) return {};

        size_t numStart = of;
        while (numStart > 0 &&
               std::isdigit(static_cast<unsigned char>(path[numStart - 1]))) {
            --numStart;
        }
        if (numStart == of) return {};
        const std::string digits = path.substr(numStart, of - numStart);

        // The total follows "-of-" with the same padding.
        const size_t totalStart = of + 4;
        if (totalStart + digits.size() > path.size()) return {};
        for (size_t i = 0; i < digits.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(path[totalStart + i])))
                return {};
        }

        auto pad = [&](uint32_t v) {
            std::string s = std::to_string(v);
            while (s.size() < digits.size()) s.insert(s.begin(), '0');
            return s;
        };
        std::string out = path;
        out.replace(numStart, digits.size(), pad(index + 1));
        out.replace(totalStart, digits.size(), pad(count));
        return out;
    }

    // GGUF magic bytes
    static constexpr uint32_t GGUF_MAGIC = 0x46554747;// "GGUF" little-endian
    static constexpr uint32_t GGUF_VERSION = 3;

    // GGUF metadata value types
    enum GGUFValueType : uint32_t {
        GGUF_TYPE_UINT8 = 0,
        GGUF_TYPE_INT8 = 1,
        GGUF_TYPE_UINT16 = 2,
        GGUF_TYPE_INT16 = 3,
        GGUF_TYPE_UINT32 = 4,
        GGUF_TYPE_INT32 = 5,
        GGUF_TYPE_FLOAT32 = 6,
        GGUF_TYPE_BOOL = 7,
        GGUF_TYPE_STRING = 8,
        GGUF_TYPE_ARRAY = 9,
        GGUF_TYPE_UINT64 = 10,
        GGUF_TYPE_INT64 = 11,
        GGUF_TYPE_FLOAT64 = 12,
    };

    uint32_t ggmlTypeSize(uint32_t type) {
        switch (type) {
            case GGML_TYPE_F32:
            case GGML_TYPE_I32:
                return 4;
            case GGML_TYPE_F16:
            case GGML_TYPE_I16:
            case GGML_TYPE_BF16:
                return 2;// 2 bytes/element (no quantized block)
            case GGML_TYPE_I8:
            case GGML_TYPE_F8_E4M3:
                return 1;// 1 element: OCP FP8 E4M3 (no block, not quantized)
            // Quantized types: bytes per block
            // Reference: the GGUF quant block layouts (block_q4_0, block_q4_1, etc.)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_IQ4_NL:
                return 18;// 32 weights: d(fp16,2) + qs(16) = 18 bytes
            case GGML_TYPE_Q1_0:
            case GGML_TYPE_Q2_0:
                return 18;// 128/64 weights: d(fp16,2) + qs(16) = 18 bytes
            case GGML_TYPE_Q4_1:
                return 20;// 32 weights: d(fp16,2) + m(fp16,2) + qs(16) = 20 bytes
            case GGML_TYPE_Q5_0:
                return 22;// 32 weights: d(fp16,2) + qh(4) + ql(16) = 22 bytes
            case GGML_TYPE_Q5_1:
                return 24;// 32 weights: d(fp16,2) + m(fp16,2) + qh(4) + ql(16) = 24 bytes
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_PQ2_0:
                return 34;// 32/128 weights: d(fp16,2) + qs(32) = 34 bytes
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_NVFP4:
                return 36;// Q8_1: 32 weights, d+s+qs; NVFP4: 64 weights, d[4]+qs(32)
            case GGML_TYPE_Q2_K:
                return 84;// 256 weights in 84 bytes (block_q2_K)
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_IQ3_S:
                return 110;// 256 weights in 110 bytes
            case GGML_TYPE_Q4_K:
                return 144;// 256 weights in 144 bytes (block_q4_K)
            case GGML_TYPE_Q5_K:
                return 176;// 256 weights in 176 bytes (block_q5_K)
            case GGML_TYPE_Q6_K:
                return 210;// 256 weights in 210 bytes (block_q6_K)
            case GGML_TYPE_Q8_K:
                return 292;// 256 weights: d(float,4) + qs(256) + bsums(32) = 292 bytes (block_q8_K)
            case GGML_TYPE_IQ2_XXS:
                return 66;// 256 weights in 66 bytes (block_iq2_xxs: d(fp16,2) + qs[32×uint16])
            case GGML_TYPE_IQ2_XS:
                return 74;// 256 weights in 74 bytes (d:2 + qs:64 + scales:8)
            case GGML_TYPE_IQ3_XXS:
                return 98;// 256 weights in 98 bytes (3.0625 bpw)
            case GGML_TYPE_IQ1_S:
                return 50;// 256 weights: d(fp16,2) + qs(32) + qh(8xuint16,16) = 50 bytes (block_iq1_s)
            case GGML_TYPE_IQ1_M:
                return 56;// 256 weights: qs(32) + qh(16) + scales(8) = 56 bytes (block_iq1_m)
            case GGML_TYPE_IQ2_S:
                return 82;// 256 weights in 82 bytes (block_iq2_s)
            case GGML_TYPE_IQ4_XS:
                return 136;// 256 weights: d(fp16,2) + scales_h(2) + scales_l(4) + qs(128) = 136 bytes (block_iq4_xs)
            case GGML_TYPE_PTQ1_0:
                return 28;// 128 weights: qs(24) + qh(2) + d(fp16,2)
            // Inkling-2-Mini types (ggml-common.h layouts, verified there):
            case GGML_TYPE_MXFP4:
                return 17;// 32 weights: e(E8M0,1) + qs(16) = 17 bytes (block_mxfp4)
            default:
                return 0;
        }
    }

    uint32_t ggmlBlockSize(uint32_t type) {
        switch (type) {
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_MXFP4:
                return 32;// 32 weights per block
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_Q8_K:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ1_M:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ3_XXS:
                return 256;// 256 weights per block
            case GGML_TYPE_PQ2_0:
            case GGML_TYPE_PTQ1_0:
            case GGML_TYPE_Q1_0:
                return 128;// 128 weights per block
            case GGML_TYPE_NVFP4:
            case GGML_TYPE_Q2_0:
                return 64;// 64 weights per block
            case GGML_TYPE_F8_E4M3:
                return 1;// 1 element per "block" (unquantized)
            default:
                return 1;
        }
    }

    bool GGUFLoader::loadMetadata(const std::string &path) {
        file_.open(path, std::ios::binary);
        if (!file_.is_open()) {
            std::cerr << "[TinyCoder] Failed to open model file: " << path << std::endl;
            return false;
        }

        if (!readHeader()) {
            file_.close();
            return false;
        }
        if (!readMetadata()) {
            file_.close();
            return false;
        }
        // Also enumerate the tensor records (name/type/shape/offset) so that
        // metadata-only consumers (e.g. the type census tool) can inspect them
        // without mapping the tensor payloads.
        if (!readTensorInfos()) {
            file_.close();
            return false;
        }

        file_.close();
        return true;
    }

    GGUFLoader::~GGUFLoader() {
        unmapTensorData();
    }

    void GGUFLoader::unmapTensorData() {
#if defined(__linux__)
        // Every split part owns one mapping (part 0's is mirrored by
        // mmapPtr_/mmapFd_ but must be released exactly once).
        for (auto &s: shards_) {
            if (s.mapPtr != nullptr) {
                ::munmap(s.mapPtr, s.mapLen);
            }
            if (s.fd >= 0) {
                ::close(s.fd);
            }
        }
        shards_.clear();
        mmapPtr_ = nullptr;
        mmapLen_ = 0;
        mmapFd_ = -1;
        tensorData_ = nullptr;
#else
        // Heap fallback: the vector releases itself.
#endif
    }

    bool GGUFLoader::load(const std::string &path) {
        filePath_ = path;
        file_.open(path, std::ios::binary);
        if (!file_.is_open()) {
            std::cerr << "[TinyCoder] Failed to open model file: " << path << std::endl;
            return false;
        }

        if (!readHeader())
            return false;
        if (!readMetadata())
            return false;
        if (!readTensorInfos())
            return false;
#if defined(__linux__)
        if (!mapTensorData())
            return false;
#else
        if (!readTensorData())
            return false;
#endif

        // ---- Multi-part GGUF -------------------------------------------------
        // The metadata lives in part 0 (the file the caller named); parts 1..n-1
        // carry only their own tensor payloads.  The qwen4exp checkpoint is split
        // this way and its second part holds the single 11.5 GB PLE table, so
        // without this the load binds 911 of 912 tensors and block 1 has no
        // per-layer embedding to read.
        shards_.clear();
#if defined(__linux__)
        shards_.push_back(Shard{filePath_, tensorData_, mmapPtr_, mmapLen_, mmapFd_});
#endif
        uint32_t splitCount = 0;
        uint32_t splitNo = 0;
        if (const auto it = metadata_.find("split.count"); it != metadata_.end()) {
            splitCount = static_cast<uint32_t>(std::stoul(it->second));
        }
        if (const auto it = metadata_.find("split.no"); it != metadata_.end()) {
            splitNo = static_cast<uint32_t>(std::stoul(it->second));
        }
        if (splitCount > 1) {
            if (splitNo != 0) {
                std::cerr << "[TinyCoder] " << path << " is split part "
                          << (splitNo + 1) << " of " << splitCount
                          << "; load the -00001-of- part instead" << std::endl;
                return false;
            }
            for (uint32_t s = 1; s < splitCount; ++s) {
                const std::string sibling = siblingShardPath(filePath_, s, splitCount);
                if (sibling.empty()) {
                    std::cerr << "[TinyCoder] Cannot derive split part " << (s + 1)
                              << " path from " << filePath_ << std::endl;
                    return false;
                }
                if (!loadExtraShard(sibling, s))
                    return false;
            }
            std::cout << "[TinyCoder] Split GGUF: " << splitCount << " parts, "
                      << tensorInfos_.size() << " tensors bound" << std::endl;
        }

        file_.close();
        std::cout << "[TinyCoder] Model loaded: " << config_.numLayers
                  << " layers, " << config_.hiddenSize << " hidden, "
                  << config_.numAttentionHeads << " heads." << std::endl;
        return true;
    }

    bool GGUFLoader::readHeader() {
        file_.read(reinterpret_cast<char *>(&header_), sizeof(GGUFHeader));

        if (header_.magic != GGUF_MAGIC) {
            std::cerr << "[TinyCoder] Invalid GGUF magic: 0x" << std::hex
                      << header_.magic << std::endl;
            return false;
        }

        if (header_.version != GGUF_VERSION) {
            std::cerr << "[TinyCoder] Unsupported GGUF version: " << header_.version
                      << std::endl;
            return false;
        }

        return true;
    }

    /// @brief Get the byte size of a single GGUF value type.
    static uint32_t ggufValueTypeSize(uint32_t type) {
        switch (type) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:
                return 1;
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:
                return 2;
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32:
                return 4;
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64:
                return 8;
            default:
                return 0;
        }
    }

    /// @brief Split a comma-separated metadata array (the form readMetadata
    /// stores whole arrays in) into its elements.  Empty when the string is
    /// empty, so a missing key yields an empty vector rather than one blank
    /// token.
    static std::vector<std::string> splitCsv(const std::string &v) {
        std::vector<std::string> out;
        if (v.empty()) return out;
        size_t pos = 0;
        while (pos <= v.size()) {
            const size_t comma = v.find(',', pos);
            out.push_back(v.substr(pos, comma == std::string::npos ? std::string::npos
                                                                   : comma - pos));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return out;
    }

    bool GGUFLoader::readMetadata() {
        // Suffix test used by the array branches below.  Most per-layer arrays
        // keep only their first element (a legacy shortcut), but a few keys
        // carry information in every element and must be preserved.
        auto endsWith = [](const std::string &s, const std::string &suffix) {
            return s.size() >= suffix.size() &&
                   s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        };
        // Read a whole numeric array into the comma-separated form parseArchKey
        // consumes.  Used only for the keys whose every element carries state
        // (qwen4exp's per-block recurrent mask / pool ratios and the PLE tables);
        // the legacy shortcut below keeps a single element for everything else.
        auto readCsvArray = [&](uint32_t elemType, uint64_t n) -> std::string {
            std::string joined;
            for (uint64_t j = 0; j < n; ++j) {
                if (j > 0) joined += ",";
                switch (elemType) {
                    case GGUF_TYPE_BOOL: {
                        uint8_t v = 0;
                        file_.read(reinterpret_cast<char *>(&v), 1);
                        joined += v ? "1" : "0";
                        break;
                    }
                    case GGUF_TYPE_INT32: {
                        int32_t v = 0;
                        file_.read(reinterpret_cast<char *>(&v), 4);
                        joined += std::to_string(v);
                        break;
                    }
                    case GGUF_TYPE_UINT32: {
                        uint32_t v = 0;
                        file_.read(reinterpret_cast<char *>(&v), 4);
                        joined += std::to_string(v);
                        break;
                    }
                    case GGUF_TYPE_UINT64: {
                        uint64_t v = 0;
                        file_.read(reinterpret_cast<char *>(&v), 8);
                        joined += std::to_string(v);
                        break;
                    }
                    case GGUF_TYPE_INT64: {
                        int64_t v = 0;
                        file_.read(reinterpret_cast<char *>(&v), 8);
                        joined += std::to_string(v);
                        break;
                    }
                    case GGUF_TYPE_FLOAT32: {
                        float v = 0;
                        file_.read(reinterpret_cast<char *>(&v), 4);
                        joined += std::to_string(v);
                        break;
                    }
                    case GGUF_TYPE_FLOAT64: {
                        double v = 0;
                        file_.read(reinterpret_cast<char *>(&v), 8);
                        joined += std::to_string(v);
                        break;
                    }
                    default:
                        // Unknown element type: the caller cannot use it, and
                        // guessing a width would desynchronise the header read.
                        std::cerr << "[TinyCoder] Unsupported array element type "
                                  << elemType << " for a preserved key" << std::endl;
                        return joined;
                }
            }
            return joined;
        };
        for (uint64_t i = 0; i < header_.metadataKVCount; ++i) {
            // Read key
            uint64_t keyLen;
            file_.read(reinterpret_cast<char *>(&keyLen), sizeof(uint64_t));
            std::string key(keyLen, '\0');
            file_.read(key.data(), keyLen);

            // Read value type
            uint32_t valueType;
            file_.read(reinterpret_cast<char *>(&valueType), sizeof(uint32_t));

            // Read value based on type
            switch (valueType) {
                case GGUF_TYPE_UINT8: {
                    uint8_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(uint8_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_INT8: {
                    int8_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(int8_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_UINT16: {
                    uint16_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(uint16_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_INT16: {
                    int16_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(int16_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_UINT32: {
                    uint32_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(uint32_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_INT32: {
                    int32_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(int32_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_FLOAT32: {
                    float val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(float));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_BOOL: {
                    uint8_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(uint8_t));
                    metadata_[key] = val ? "true" : "false";
                    break;
                }
                case GGUF_TYPE_STRING: {
                    uint64_t strLen;
                    file_.read(reinterpret_cast<char *>(&strLen), sizeof(uint64_t));
                    std::string val(strLen, '\0');
                    file_.read(val.data(), strLen);
                    metadata_[key] = val;
                    break;
                }
                case GGUF_TYPE_UINT64: {
                    uint64_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(uint64_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_INT64: {
                    int64_t val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(int64_t));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_FLOAT64: {
                    double val;
                    file_.read(reinterpret_cast<char *>(&val), sizeof(double));
                    metadata_[key] = std::to_string(val);
                    break;
                }
                case GGUF_TYPE_ARRAY: {
                    uint32_t arrayType;
                    file_.read(reinterpret_cast<char *>(&arrayType), sizeof(uint32_t));
                    uint64_t arrayLen;
                    file_.read(reinterpret_cast<char *>(&arrayLen), sizeof(uint64_t));

                    // qwen4exp per-block arrays that must survive whole.  The
                    // first-element store below would make every block look
                    // like block 0 (the same defect the GLM-5 head_count_kv
                    // array had before it was preserved), which quietly turns
                    // 31 recurrent blocks into 31 copies of block 0.
                    if (endsWith(key, ".attention.recurrent_layers") ||
                        endsWith(key, ".attention.compress_ratios") ||
                        endsWith(key, ".ple.layers") ||
                        endsWith(key, ".ple.layer_multipliers") ||
                        endsWith(key, ".ple.head_offsets") ||
                        endsWith(key, ".ple.head_vocab_sizes")) {
                        metadata_[key] = readCsvArray(arrayType, arrayLen);
                        break;
                    }

                    // Prism Hadamard-fold arrays are captured whole in prism_
                    // (they are large: sign_values has 28672 entries, weight_names
                    // 401). The scalar metadata_ map cannot hold them.
                    if (key.rfind("prism.hadamard.", 0) == 0) {
                        if (arrayType == GGUF_TYPE_INT32) {
                            std::vector<int32_t> vals(arrayLen);
                            if (arrayLen > 0) {
                                file_.read(reinterpret_cast<char *>(vals.data()),
                                           static_cast<std::streamsize>(arrayLen) *
                                                   sizeof(int32_t));
                            }
                            if (key == "prism.hadamard.sign_widths") {
                                prism_.signWidths.assign(vals.begin(), vals.end());
                            } else if (key == "prism.hadamard.sign_values") {
                                prism_.signValues.resize(vals.size());
                                for (size_t si = 0; si < vals.size(); ++si) {
                                    prism_.signValues[si] =
                                            static_cast<int8_t>(vals[si]);
                                }
                            }
                        } else if (arrayType == GGUF_TYPE_STRING) {
                            std::vector<std::string> vals(arrayLen);
                            for (uint64_t j = 0; j < arrayLen; ++j) {
                                uint64_t elemLen;
                                file_.read(reinterpret_cast<char *>(&elemLen),
                                           sizeof(uint64_t));
                                vals[j].resize(elemLen);
                                file_.read(vals[j].data(),
                                           static_cast<std::streamsize>(elemLen));
                            }
                            if (key == "prism.hadamard.weight_names") {
                                prism_.foldedWeights = std::move(vals);
                            } else if (key == "prism.hadamard.inverse_weight_names") {
                                prism_.inverseWeights = std::move(vals);
                            }
                        } else {
                            uint32_t elemSize = ggufValueTypeSize(arrayType);
                            if (elemSize > 0) {
                                file_.seekg(static_cast<std::streamoff>(elemSize) *
                                                    static_cast<std::streamoff>(arrayLen),
                                            std::ios::cur);
                            }
                        }
                        break;
                    }

                    // Store first element for numeric arrays (used by parseArchKey)
                    // Some metadata (e.g. head_count_kv) is stored as per-layer arrays
                    if (arrayLen > 0) {
                        switch (arrayType) {
                            case GGUF_TYPE_UINT8: {
                                uint8_t val;
                                file_.read(reinterpret_cast<char *>(&val), sizeof(uint8_t));
                                metadata_[key] = std::to_string(val);
                                // Skip remaining elements
                                for (uint64_t j = 1; j < arrayLen; ++j) {
                                    file_.seekg(1, std::ios::cur);
                                }
                                break;
                            }
                            case GGUF_TYPE_INT8: {
                                int8_t val;
                                file_.read(reinterpret_cast<char *>(&val), sizeof(int8_t));
                                metadata_[key] = std::to_string(val);
                                for (uint64_t j = 1; j < arrayLen; ++j) {
                                    file_.seekg(1, std::ios::cur);
                                }
                                break;
                            }
                            case GGUF_TYPE_UINT16: {
                                uint16_t val;
                                file_.read(reinterpret_cast<char *>(&val), sizeof(uint16_t));
                                metadata_[key] = std::to_string(val);
                                for (uint64_t j = 1; j < arrayLen; ++j) {
                                    file_.seekg(2, std::ios::cur);
                                }
                                break;
                            }
                            case GGUF_TYPE_INT16: {
                                int16_t val;
                                file_.read(reinterpret_cast<char *>(&val), sizeof(int16_t));
                                metadata_[key] = std::to_string(val);
                                for (uint64_t j = 1; j < arrayLen; ++j) {
                                    file_.seekg(2, std::ios::cur);
                                }
                                break;
                            }
                            case GGUF_TYPE_UINT32: {
                                // MRoPE sections array (e.g. <qwen35|qwen35moe>.rope.dimension_sections
                                // = [11, 11, 10, 0]) is stored as a UINT32 array. Preserve all
                                // elements (comma-separated) so parseArchKey can read all four.
                                static const std::string SECTIONS_SUFFIX = ".rope.dimension_sections";
                                if ((key.size() > SECTIONS_SUFFIX.size() &&
                                     key.compare(key.size() - SECTIONS_SUFFIX.size(),
                                                 SECTIONS_SUFFIX.size(),
                                                 SECTIONS_SUFFIX) == 0) ||
                                    endsWith(key, ".target_layers")) {
                                    std::string joined;
                                    for (uint64_t j = 0; j < arrayLen; ++j) {
                                        uint32_t v;
                                        file_.read(reinterpret_cast<char *>(&v), sizeof(uint32_t));
                                        if (j > 0) joined += ",";
                                        joined += std::to_string(v);
                                    }
                                    metadata_[key] = joined;
                                } else {
                                    uint32_t val;
                                    file_.read(reinterpret_cast<char *>(&val), sizeof(uint32_t));
                                    metadata_[key] = std::to_string(val);
                                    for (uint64_t j = 1; j < arrayLen; ++j) {
                                        file_.seekg(4, std::ios::cur);
                                    }
                                }
                                break;
                            }
                            case GGUF_TYPE_INT32: {
                                // MRoPE sections array may also be stored as INT32
                                // (e.g. <qwen35>.rope.dimension_sections = [11,11,10,0]
                                // in Qwen3.8-27B-UD). Preserve all elements.
                                // GLM-5.3-Flash stores attention.head_count_kv as
                                // a per-block INT32 array (0 = KDA block, 1 = MLA
                                // block); preserving only the first element made
                                // every block look like block 0.
                                const bool glmKvArray =
                                        key.rfind("glm5-next.", 0) == 0 &&
                                        endsWith(key, ".attention.head_count_kv");
                                if (endsWith(key, ".rope.dimension_sections") || glmKvArray ||
                                    endsWith(key, ".target_layers")) {
                                    std::string joined;
                                    for (uint64_t j = 0; j < arrayLen; ++j) {
                                        int32_t v;
                                        file_.read(reinterpret_cast<char *>(&v), sizeof(int32_t));
                                        if (j > 0) joined += ",";
                                        joined += std::to_string(v);
                                    }
                                    metadata_[key] = joined;
                                } else {
                                    int32_t val;
                                    file_.read(reinterpret_cast<char *>(&val), sizeof(int32_t));
                                    metadata_[key] = std::to_string(val);
                                    for (uint64_t j = 1; j < arrayLen; ++j) {
                                        file_.seekg(4, std::ios::cur);
                                    }
                                }
                                break;
                            }
                            case GGUF_TYPE_FLOAT32: {
                                // swiglu_clamp_{exp,shexp} are per-block F32
                                // arrays (GLM-5.3-Flash: all 10.0 today, but the
                                // format allows a different clamp per block).
                                const bool glmClampArray =
                                        key.rfind("glm5-next.", 0) == 0 &&
                                        (endsWith(key, ".swiglu_clamp_exp") ||
                                         endsWith(key, ".swiglu_clamp_shexp"));
                                if (glmClampArray) {
                                    std::string joined;
                                    for (uint64_t j = 0; j < arrayLen; ++j) {
                                        float v;
                                        file_.read(reinterpret_cast<char *>(&v), sizeof(float));
                                        if (j > 0) joined += ",";
                                        joined += std::to_string(v);
                                    }
                                    metadata_[key] = joined;
                                } else {
                                    float val;
                                    file_.read(reinterpret_cast<char *>(&val), sizeof(float));
                                    metadata_[key] = std::to_string(val);
                                    for (uint64_t j = 1; j < arrayLen; ++j) {
                                        file_.seekg(4, std::ios::cur);
                                    }
                                }
                                break;
                            }
                            case GGUF_TYPE_BOOL: {
                                // The sliding-window pattern is a per-layer
                                // bool array; keeping only the first element
                                // makes every layer look like layer 0.  Store
                                // the whole pattern as "1,0,1,...".
                                static const std::string kSwPattern =
                                        ".attention.sliding_window_pattern";
                                const bool perLayerPattern =
                                        key.size() >= kSwPattern.size() &&
                                        key.compare(key.size() - kSwPattern.size(),
                                                    kSwPattern.size(), kSwPattern) == 0;
                                std::string joined;
                                for (uint64_t j = 0; j < arrayLen; ++j) {
                                    uint8_t val;
                                    file_.read(reinterpret_cast<char *>(&val), sizeof(uint8_t));
                                    if (j > 0) joined += ",";
                                    joined += val ? "1" : "0";
                                }
                                metadata_[key] = perLayerPattern ? joined
                                                                 : (joined == "1" ? "true" : "false");
                                break;
                            }
                            case GGUF_TYPE_UINT64:
                            case GGUF_TYPE_INT64: {
                                uint64_t bits;
                                file_.read(reinterpret_cast<char *>(&bits), sizeof(uint64_t));
                                metadata_[key] = arrayType == GGUF_TYPE_INT64
                                                         ? std::to_string(static_cast<int64_t>(bits))
                                                         : std::to_string(bits);
                                file_.seekg(static_cast<std::streamoff>((arrayLen - 1) * 8),
                                            std::ios::cur);
                                break;
                            }
                            case GGUF_TYPE_FLOAT64: {
                                double val;
                                file_.read(reinterpret_cast<char *>(&val), sizeof(double));
                                metadata_[key] = std::to_string(val);
                                file_.seekg(static_cast<std::streamoff>((arrayLen - 1) * 8),
                                            std::ios::cur);
                                break;
                            }
                            case GGUF_TYPE_STRING: {
                                // String arrays (e.g. tokenizer.ggml.tokens) - skip all elements
                                for (uint64_t j = 0; j < arrayLen; ++j) {
                                    uint64_t elemLen;
                                    file_.read(reinterpret_cast<char *>(&elemLen), sizeof(uint64_t));
                                    file_.seekg(elemLen, std::ios::cur);
                                }
                                break;
                            }
                            default: {
                                // Every fixed-size element type has its own case
                                // above, so only a nested GGUF_TYPE_ARRAY (or an
                                // unknown type) can reach here: no element size to
                                // skip by, so leave the stream where it is.
                                break;
                            }
                        }
                    }
                    break;
                }
                default:
                    std::cerr << "[TinyCoder] Unknown metadata type: " << valueType
                              << std::endl;
                    return false;
            }

            // Parse model configuration from metadata (architecture-agnostic)
            if (key == "general.architecture") {
                config_.architecture = metadata_[key];
            } else if (key == "general.name") {
                config_.modelName = metadata_[key];
            } else if (key == "tokenizer.ggml.vocab_size") {
                config_.vocabSize = std::stoul(metadata_[key]);
            } else if (key == "tokenizer.chat_template") {
                config_.chatTemplate = metadata_[key];
            } else if (key == "prism.hadamard.version") {
                prism_.version = std::stoul(metadata_[key]);
                prism_.present = true;
            } else if (key == "prism.hadamard.block_size") {
                prism_.blockSize = std::stoul(metadata_[key]);
            } else if (key == "prism.hadamard.gdn_v_grouped") {
                // Stored by the BOOL scalar path as the string "true"/"false"
                // (see the GGUF_TYPE_BOOL case above), NOT a numeric literal —
                // std::stoul("true") would throw std::invalid_argument.
                const std::string &gv = metadata_[key];
                prism_.gdnVGrouped = (gv == "true" || gv == "1");
            }

            // Architecture-specific keys - detect prefix from key
            // We check for known architecture prefixes
            auto parseArchKey = [&](const std::string &prefix) {
                if (key == prefix + ".block_count") {
                    config_.numLayers = std::stoul(metadata_[key]);
                } else if (key == prefix + ".context_length") {
                    config_.maxSeqLen = std::stoul(metadata_[key]);
                } else if (key == prefix + ".embedding_length") {
                    config_.hiddenSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".feed_forward_length") {
                    config_.intermediateSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.head_count") {
                    config_.numAttentionHeads = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.head_count_kv") {
                    // KV heads are an array on GLM-5.3-Flash: 0 marks a KDA
                    // block, 1 an MLA block.  Keep every element; the scalar
                    // path stays for the single-value architectures.
                    const std::string &kv = metadata_[key];
                    if (prefix == ARCH_GLM5_NEXT && kv.find(',') != std::string::npos) {
                        config_.glmKvHeads.clear();
                        size_t pos = 0;
                        while (pos <= kv.size()) {
                            const size_t comma = kv.find(',', pos);
                            const std::string tok = kv.substr(
                                    pos, comma == std::string::npos ? std::string::npos
                                                                    : comma - pos);
                            if (!tok.empty())
                                config_.glmKvHeads.push_back(
                                        static_cast<uint8_t>(std::stoul(tok)));
                            if (comma == std::string::npos) break;
                            pos = comma + 1;
                        }
                        config_.numKVHeads = 1;
                    } else {
                        config_.numKVHeads = std::stoul(kv);
                    }
                } else if (key == prefix + ".rope.freq_base_swa") {
                    config_.ropeThetaSwa = std::stof(metadata_[key]);
                } else if (key == prefix + ".rope.freq_base") {
                    config_.ropeTheta = std::stof(metadata_[key]);
                } else if (key == prefix + ".vocab_size") {
                    config_.vocabSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".final_logit_softcapping") {
                    config_.finalLogitSoftcapping = std::stof(metadata_[key]);
                } else if (key == prefix + ".logit_scale") {
                    config_.outputMultiplier = std::stof(metadata_[key]);
                } else if (key == prefix + ".expert_count") {
                    config_.expertCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".expert_gating_func") {
                    config_.expertGatingFunc = static_cast<uint32_t>(std::stoul(metadata_[key]));
                } else if (key == prefix + ".expert_used_count") {
                    config_.expertUsedCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".expert_feed_forward_length") {
                    config_.expertFeedForwardLength = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.shared_kv_layers") {
                    // The key counts the TRAILING blocks that share another
                    // block's K/V (llama.cpp: `n_layer_kv_from_start = n_layer -
                    // n_kv_shared_layers`), it is not the first sharing index.
                    // Storing the raw count made 6 extra blocks (18..23 on
                    // Nemotron) read layer 16/17's cache instead of their own,
                    // which drove those layers' attention output to zero.
                    const uint32_t shared = static_cast<uint32_t>(std::stoul(metadata_[key]));
                    const uint32_t nLayers = config_.numLayers != 0
                                                     ? config_.numLayers
                                                     : static_cast<uint32_t>(std::stoul(
                                                               metadata_[prefix + ".block_count"]));
                    config_.nLayerKvFromStart =
                            shared < nLayers ? nLayers - shared : 0u;
                } else if (key == prefix + ".attention.sliding_window_pattern") {
                    // Stored as a comma-separated per-block array ("1,0,..." for
                    // a BOOL array, an integer list for a UINT32 array).  One
                    // entry per block; true means the block uses sliding-window
                    // attention and reads a different shared-KV source than a
                    // full-attention block.  Both per-layer fields are filled
                    // here: swaPattern (gemma4 / qwen3.5 attention) and
                    // slidingWindowPattern (inkling2 / model-load layer
                    // selection).  This key used to have a second, unreachable
                    // branch lower in this chain, so inkling2 checkpoints
                    // never received a pattern.
                    config_.swaPattern.clear();
                    config_.slidingWindowPattern.clear();
                    const std::string &v = metadata_[key];
                    size_t p = 0;
                    while (p < v.size()) {
                        const size_t q = v.find(',', p);
                        const std::string tok =
                                v.substr(p, q == std::string::npos ? q : q - p);
                        if (!tok.empty()) {
                            const bool on = tok == "true" ||
                                            (tok != "false" &&
                                             std::stoi(tok) != 0);
                            config_.swaPattern.push_back(on);
                            config_.slidingWindowPattern.push_back(on ? 1u : 0u);
                        }
                        if (q == std::string::npos) break;
                        p = q + 1;
                    }
                } else if (key == prefix + ".expert_shared_feed_forward_length") {
                    config_.expertSharedFeedForwardLength = std::stoul(metadata_[key]);
                } else if (key == prefix + ".rope.dimension_count") {
                    config_.ropeDimensionCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".rope.dimension_sections") {
                    // MRoPE sections array (e.g. "11,11,10,0") — preserved in full by
                    // the GGUF_TYPE_UINT32 array handling above.
                    std::string secs = metadata_[key];
                    size_t start = 0;
                    uint32_t si = 0;
                    while (si < 4) {
                        size_t comma = secs.find(',', start);
                        std::string tok =
                                comma == std::string::npos ? secs.substr(start)
                                                           : secs.substr(start, comma - start);
                        config_.ropeDimensionSections[si++] =
                                tok.empty() ? 0 : static_cast<uint32_t>(std::stoul(tok));
                        if (comma == std::string::npos) break;
                        start = comma + 1;
                    }
                } else if (key == prefix + ".attention.key_length_mla") {
                    config_.attentionKeyLengthMla = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.kv_lora_rank") {
                    config_.kvLoraRank = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.key_length_swa") {
                    config_.attentionKeyLengthSwa = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.value_length_swa") {
                    config_.attentionValueLengthSwa = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.key_length") {
                    config_.attentionKeyLength = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.value_length") {
                    config_.attentionValueLength = std::stoul(metadata_[key]);
                } else if (key == prefix + ".full_attention_interval") {
                    config_.fullAttentionInterval = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ssm.inner_size") {
                    config_.ssmInnerSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ssm.state_size") {
                    config_.ssmStateSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ssm.conv_kernel") {
                    config_.ssmConvKernel = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ssm.group_count") {
                    config_.ssmGroupCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ssm.time_step_rank") {
                    config_.ssmTimeStepRank = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ssm.householder_count") {
                    config_.ssmHouseholderCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".input_layer_count") {
                    config_.nInputLayers = std::stoul(metadata_[key]);
                } else if (key == prefix + ".recurrent_layer_count") {
                    config_.nRecurrentLayers = std::stoul(metadata_[key]);
                } else if (key == prefix + ".output_layer_count") {
                    config_.nOutputLayers = std::stoul(metadata_[key]);
                } else if (key == prefix + ".layer_pattern") {
                    config_.layerPattern = metadata_[key];
                } else if (key == prefix + ".recurrent_kv_cache_mode") {
                    const std::string &mode = metadata_[key];
                    if (mode == "per_loop") {
                        config_.doryLastLoopKv = false;
                    } else if (mode == "last_loop") {
                        config_.doryLastLoopKv = true;
                    } else {
                        config_.doryKvModeValid = false;
                    }
                } else if (key == prefix + ".loop_conditioning.hidden_size") {
                    config_.loopCondHiddenSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".loop_conditioning.max_loops") {
                    config_.loopCondMaxLoops = std::stoul(metadata_[key]);
                } else if (key == prefix + ".loop_adapter_rank") {
                    config_.loopAdapterRank = std::stoul(metadata_[key]);
                } else if (key == prefix + ".loop_input_mixing") {
                    config_.loopInputMixing =
                            metadata_[key] != "0" && metadata_[key] != "false";
                } else if (key == prefix + ".nextn_predict_layers") {
                    config_.nextnPredictLayers = std::stoul(metadata_[key]);
                } else if (key == prefix + ".loop.start" ||
                           key == prefix + ".loop.core_start") {
                    config_.loopStart = std::stoul(metadata_[key]);
                } else if (key == prefix + ".loop.end" ||
                           key == prefix + ".loop.core_end") {
                    config_.loopEnd = std::stoul(metadata_[key]);
                } else if (key == prefix + ".loop.count" ||
                           key == prefix + ".num_loops") {
                    config_.loopCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.q_lora_rank") {
                    config_.qLoraRank = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.value_length_mla") {
                    config_.attentionValueLengthMla = std::stoul(metadata_[key]);
                } else if (key == prefix + ".kda.head_dim") {
                    config_.kdaHeadDim = std::stoul(metadata_[key]);
                } else if (key == prefix + ".kda.gate_lower_bound") {
                    config_.kdaGateLowerBound = std::stof(metadata_[key]);
                } else if (key == prefix + ".attention.indexer.head_count") {
                    config_.indexerHeadCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.indexer.key_length") {
                    config_.indexerKeyLength = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.indexer.top_k") {
                    config_.indexerTopK = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.indexer.kpool") {
                    config_.indexerKpool = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.layer_norm_epsilon") {
                    config_.layerNormEpsilon = std::stof(metadata_[key]);
                } else if (key == prefix + ".hyper_connection.count") {
                    config_.hcCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".hyper_connection.sinkhorn_iterations") {
                    config_.hcSinkhornIters = std::stoul(metadata_[key]);
                } else if (key == prefix + ".hyper_connection.epsilon") {
                    config_.hcEpsilon = std::stof(metadata_[key]);
                } else if (key == prefix + ".hyper_connection.low_rank") {
                    config_.hcLowRank = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.layer_norm_rms_epsilon") {
                    // qwen4exp (and the qwen2/qwen35 converters) spell the
                    // RMSNorm epsilon this way; GLM-5 uses
                    // .attention.layer_norm_epsilon.  Both land in the field the
                    // norm maths reads.
                    config_.layerNormEpsilon = std::stof(metadata_[key]);
                } else if (key == prefix + ".embedding_length_per_layer_input") {
                    config_.perLayerInputDim = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.recurrent_layers") {
                    config_.qwen4RecurrentLayers.clear();
                    for (const std::string &tok: splitCsv(metadata_[key])) {
                        config_.qwen4RecurrentLayers.push_back(
                                (tok == "1" || tok == "true") ? 1 : 0);
                    }
                } else if (key == prefix + ".attention.compress_ratios") {
                    config_.qwen4CompressRatios.clear();
                    for (const std::string &tok: splitCsv(metadata_[key])) {
                        if (!tok.empty())
                            config_.qwen4CompressRatios.push_back(
                                    static_cast<uint32_t>(std::stoul(tok)));
                    }
                } else if (key == prefix + ".ple.layers") {
                    const auto v = splitCsv(metadata_[key]);
                    config_.pleLayer = v.empty()
                                               ? 0u
                                               : static_cast<uint32_t>(std::stoul(v[0]));
                } else if (key == prefix + ".ple.ngram_size") {
                    config_.pleNgramSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ple.heads_per_ngram") {
                    config_.pleHeadsPerNgram = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ple.conv_kernel") {
                    config_.pleConvKernel = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ple.eos_token_id") {
                    config_.pleEosTokenId = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ple.image_token_id") {
                    config_.pleImageTokenId = std::stoul(metadata_[key]);
                } else if (key == prefix + ".ple.layer_multipliers") {
                    config_.pleLayerMultipliers.clear();
                    for (const std::string &tok: splitCsv(metadata_[key])) {
                        if (!tok.empty())
                            config_.pleLayerMultipliers.push_back(std::stoull(tok));
                    }
                } else if (key == prefix + ".ple.head_offsets") {
                    config_.pleHeadOffsets.clear();
                    for (const std::string &tok: splitCsv(metadata_[key])) {
                        if (!tok.empty())
                            config_.pleHeadOffsets.push_back(
                                    static_cast<uint32_t>(std::stoull(tok)));
                    }
                } else if (key == prefix + ".ple.head_vocab_sizes") {
                    config_.pleHeadVocabSizes.clear();
                    for (const std::string &tok: splitCsv(metadata_[key])) {
                        if (!tok.empty())
                            config_.pleHeadVocabSizes.push_back(
                                    static_cast<uint32_t>(std::stoull(tok)));
                    }
                } else if (key == prefix + ".expert_shared_count") {
                    config_.expertSharedCount = std::stoul(metadata_[key]);
                } else if (key == prefix + ".leading_dense_block_count") {
                    config_.leadingDenseBlocks = std::stoul(metadata_[key]);
                } else if (key == prefix + ".expert_weights_norm") {
                    const std::string &v = metadata_[key];
                    config_.expertWeightsNorm = (v == "true" || v == "1");
                } else if (key == prefix + ".swiglu_clamp_exp") {
                    config_.swigluClampExp.clear();
                    const std::string &v = metadata_[key];
                    size_t pos = 0;
                    while (pos <= v.size()) {
                        const size_t comma = v.find(',', pos);
                        const std::string tok = v.substr(
                                pos, comma == std::string::npos ? std::string::npos
                                                                : comma - pos);
                        if (!tok.empty())
                            config_.swigluClampExp.push_back(std::stof(tok));
                        if (comma == std::string::npos) break;
                        pos = comma + 1;
                    }
                } else if (key == prefix + ".swiglu_clamp_shexp") {
                    config_.swigluClampShexp.clear();
                    const std::string &v = metadata_[key];
                    size_t pos = 0;
                    while (pos <= v.size()) {
                        const size_t comma = v.find(',', pos);
                        const std::string tok = v.substr(
                                pos, comma == std::string::npos ? std::string::npos
                                                                : comma - pos);
                        if (!tok.empty())
                            config_.swigluClampShexp.push_back(std::stof(tok));
                        if (comma == std::string::npos) break;
                        pos = comma + 1;
                    }
                } else if (key == prefix + ".loop.gate_rank") {
                    config_.loopGateRank = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attn_res.block_size") {
                    config_.attnResBlockSize = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.relative_length") {
                    config_.relativeLength = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.relative_extent") {
                    config_.relativeExtent = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.qk_clip") {
                    config_.qkClip = std::stof(metadata_[key]);
                } else if (key == prefix + ".attention.relative_clip") {
                    config_.relativeClip = std::stof(metadata_[key]);
                } else if (key == prefix + ".attention.log_scale_floor") {
                    config_.logScaleFloor = std::stof(metadata_[key]);
                } else if (key == prefix + ".attention.log_scale_alpha") {
                    config_.logScaleAlpha = std::stof(metadata_[key]);
                } else if (key == prefix + ".shortconv.l_cache") {
                    config_.shortconvLCache = std::stoul(metadata_[key]);
                } else if (key == prefix + ".activation.situ_beta") {
                    config_.situBeta = std::stof(metadata_[key]);
                } else if (key == prefix + ".activation.situ_linear_beta") {
                    config_.situLinearBeta = std::stof(metadata_[key]);
                } else if (key == prefix + ".expert_weights_scale") {
                    config_.expertWeightsScale = std::stof(metadata_[key]);
                } else if (key == prefix + ".vocab_size_unpadded") {
                    config_.vocabSizeUnpadded = std::stoul(metadata_[key]);
                } else if (key == prefix + ".attention.sliding_window") {
                    config_.slidingWindow = std::stoul(metadata_[key]);
                }
            };

            // Try all known architecture prefixes
            parseArchKey("qwen2");
            parseArchKey("qwen3");
            parseArchKey("gemma4");
            parseArchKey("qwen35moe");
            parseArchKey("qwen35");
            parseArchKey("inkling2");
            parseArchKey("inkling2_loop");
            parseArchKey("deepseek2");
            parseArchKey("glm5-next");
            parseArchKey("qwen4exp");
            parseArchKey("muse-glimmer");
            parseArchKey("dory2");
        }

        // ---- Inkling-2-Mini looped layout -------------------------------
        // Both layouts describe the same 24 physical blocks.  The mainline
        // `inkling2_loop` file stores block_count = 24 and expands the cache
        // slots at load; the Unsloth `inkling2` file stores block_count = 48
        // (the expanded slots) but only the 24 physical block tensors.  The
        // forward pass wants physical blocks + one KV slot per logical run.
        if (config_.architecture == ARCH_INKLING2 ||
            config_.architecture == ARCH_INKLING2_LOOP) {
            const uint32_t logical = config_.numLayers;
            if (config_.loopCount < 2 || config_.loopEnd <= config_.loopStart ||
                config_.loopEnd > logical) {
                std::cerr << "[TinyCoder] inkling2: invalid loop "
                          << "[" << config_.loopStart << ", " << config_.loopEnd
                          << ") x " << config_.loopCount << " of " << logical
                          << " layers" << std::endl;
                return false;
            }
            const uint32_t core = config_.loopEnd - config_.loopStart;
            const uint32_t extra = (config_.loopCount - 1) * core;
            if (logical >= extra + config_.loopEnd) {
                // Expanded on-disk layout (block_count already includes slots).
                config_.numPhysicalLayers = logical - extra;
                config_.inklingExpandedLayout = true;
            } else {
                config_.numPhysicalLayers = logical;
                config_.inklingExpandedLayout = false;
            }
            config_.numKvSlots = config_.numPhysicalLayers + extra;
            // Head-count check (not numLayers: that is assigned just below).
            if (config_.numAttentionHeads == 0 || config_.numKVHeads == 0) {//-V1051
                std::cerr << "[TinyCoder] inkling2: missing head counts" << std::endl;
                return false;
            }
            config_.numLayers = config_.numPhysicalLayers;
            if (config_.vocabSizeUnpadded == 0) {
                config_.vocabSizeUnpadded = config_.vocabSize;
            }
            if (config_.relativeExtent == 0 || config_.relativeLength == 0 ||
                config_.attnResBlockSize == 0 || config_.shortconvLCache < 2) {
                std::cerr << "[TinyCoder] inkling2: missing relative/conv/block "
                             "geometry"
                          << std::endl;
                return false;
            }
            std::cout << "[TinyCoder] inkling2: " << config_.numPhysicalLayers
                      << " physical blocks, loop [" << config_.loopStart << ", "
                      << config_.loopEnd << ") x " << config_.loopCount << ", "
                      << config_.numKvSlots << " cache slots ("
                      << (config_.inklingExpandedLayout ? "expanded" : "mainline")
                      << " layout)" << std::endl;
        }

        // ---- NVIDIA-Nemotron-Labs Dory2.0-4B looped GDP layout -----------
        // numLayers stays the physical block count; the virtual layer count
        // and the K/V slot map come from the pattern plus the loop count.  The
        // adapter rank may legitimately be 0 (no per-layer adapter), so it is
        // not part of the required geometry.
        if (config_.architecture == ARCH_DORY2) {
            const uint32_t phys = config_.numLayers;
            const uint64_t virt = uint64_t(config_.nInputLayers) +
                                  uint64_t(config_.nRecurrentLayers) * config_.loopCount +
                                  config_.nOutputLayers;
            if (phys == 0 || config_.nInputLayers == 0 ||
                config_.nRecurrentLayers == 0 || config_.nOutputLayers == 0 ||
                config_.loopCount == 0 ||
                config_.nInputLayers + config_.nRecurrentLayers +
                                config_.nOutputLayers !=
                        phys ||
                config_.layerPattern.size() != phys ||
                config_.layerPattern.find_first_not_of("M*-") != std::string::npos ||
                config_.loopCondHiddenSize == 0 ||
                (config_.loopCondHiddenSize % 2u) != 0 ||
                config_.loopCondMaxLoops == 0 ||
                config_.loopCount > config_.loopCondMaxLoops ||
                config_.ssmHouseholderCount == 0 ||
                config_.ssmHouseholderCount > 16 || !config_.doryKvModeValid ||
                config_.loopAdapterRank > config_.hiddenSize ||
                config_.loopCondHiddenSize > config_.hiddenSize ||
                !config_.ssmConvKernel ||
                config_.numAttentionHeads == 0 || config_.numKVHeads == 0 ||
                config_.numAttentionHeads % config_.numKVHeads != 0) {
                std::cerr << "[TinyCoder] dory2: invalid recurrence metadata "
                             "(phys="
                          << phys << " in/rec/out=" << config_.nInputLayers << "/"
                          << config_.nRecurrentLayers << "/"
                          << config_.nOutputLayers << " loops=" << config_.loopCount
                          << " max_loops=" << config_.loopCondMaxLoops
                          << " pattern=" << config_.layerPattern.size()
                          << " cond=" << config_.loopCondHiddenSize
                          << " householder=" << config_.ssmHouseholderCount
                          << ")" << std::endl;
                return false;
            }
            config_.numKvSlots = config_.doryAttentionSlotCount();
            if (config_.numKvSlots == 0) {
                std::cerr << "[TinyCoder] dory2: layer pattern has no attention "
                             "block; nothing could own a K/V cache"
                          << std::endl;
                return false;
            }
            std::cout << "[TinyCoder] dory2: " << phys
                      << " physical blocks, " << virt
                      << " virtual layers (" << config_.nInputLayers << " + "
                      << config_.nRecurrentLayers << " x " << config_.loopCount
                      << " + " << config_.nOutputLayers << "), "
                      << config_.numKvSlots << " K/V slots ("
                      << (config_.doryLastLoopKv ? "last_loop" : "per_loop")
                      << "), " << config_.doryGdpSlotCount()
                      << " GDP state slots, pattern " << config_.layerPattern
                      << std::endl;
        }

        // Qwen35 (dense/gated-delta-net) and Qwen35MoE models declare the
        // attention head dimensions explicitly (attention.key_length /
        // attention.value_length = 256 for Qwen3.6-27B / Qwen3.6-35B-A3B).
        // Using hiddenSize/numAttentionHeads (5120/24 = 213, 2048/16 = 128)
        // would be wrong, so honor the explicit lengths when present.
        // Gemma4 checkpoints declare head widths too, and they differ from
        // hidden/heads: NVIDIA-Nemotron-3.5-Bolt declares key_length 512 with a
        // 2560 hidden and 8 heads (320 if derived), and its SWA blocks use 256.
        // Deriving 320 there under-sized every Q/K/V buffer -- the Q projection
        // wrote 4096 values per token into a 2560-wide buffer.
        if (config_.architecture == ARCH_MUSE_GLIMMER) {
            // The official Muse-Glimmer GGUF declares head_dim 128 through
            // rope.dimension_count; converted variants such as AtomicChat's
            // carry only attention.key_length.  Falling through to
            // hidden/heads (6656/32 = 208) makes every Muse attention launch
            // fail, because the kernels support only 128/256/512.
            if (config_.ropeDimensionCount > 0) {
                config_.headDim = config_.ropeDimensionCount;
            } else if (config_.attentionKeyLength > 0) {
                config_.headDim = config_.attentionKeyLength;
            } else {
                config_.headDim = config_.hiddenSize / config_.numAttentionHeads;
            }
        } else if ((config_.architecture == ARCH_QWEN35 ||
                    config_.architecture == ARCH_QWEN3 ||
                    config_.architecture == ARCH_QWEN35MOE ||
                    config_.architecture == ARCH_INKLING2 ||
                    config_.architecture == ARCH_INKLING2_LOOP ||
                    config_.architecture == ARCH_GEMMA4 ||
                    config_.architecture == ARCH_QWEN4EXP ||
                    config_.architecture == ARCH_DORY2) &&
                   config_.attentionKeyLength > 0) {
            config_.headDim = config_.attentionKeyLength;
        } else {
            config_.headDim = config_.hiddenSize / config_.numAttentionHeads;
        }
        // Muse-Glimmer's sandwich post norms use post_norm_eps = 1e-8 while
        // every pre norm uses rms_norm_eps = 1e-5 (the GGUF stores only the
        // latter, as attention.layer_norm_rms_epsilon).
        if (config_.architecture == ARCH_MUSE_GLIMMER) {
            config_.postNormEpsilon = 1e-8f;
        }

        // Gated-delta-net V-head layout: every GGUF of a qwen3.5-family model is
        // produced by llama.cpp's convert_hf_to_gguf.py, whose
        // `_reorder_v_heads` (conversion/qwen.py) permutes the V-side tensors
        // (v, z, alpha, beta, A_log, dt_bias, out_proj rows) from HF's grouped
        // order into tiled order, so value head `hv` reads key head
        // `hv % ssmGroupCount`.  EXL3/Prism exports carry HF's grouped order and
        // keep `gdnVHeadsTiled = false`; see ModelConfig.hpp.
        if (config_.architecture == ARCH_QWEN35 ||
            config_.architecture == ARCH_QWEN35MOE) {
            config_.gdnVHeadsTiled = true;
        }

        return true;
    }

    bool GGUFLoader::readTensorInfos() {
        tensorInfos_.reserve(header_.tensorCount);

        for (uint64_t i = 0; i < header_.tensorCount; ++i) {
            GGUFTensorInfo info;

            // Read name
            uint64_t nameLen;
            file_.read(reinterpret_cast<char *>(&nameLen), sizeof(uint64_t));
            info.name.resize(nameLen);
            file_.read(info.name.data(), nameLen);

            // Read number of dimensions
            uint32_t nDims;
            file_.read(reinterpret_cast<char *>(&nDims), sizeof(uint32_t));

            // Read dimensions (reversed: numpy shape order)
            // GGUF stores dimensions as uint64_t, but we store them as uint32_t
            info.shape.resize(nDims);
            for (uint32_t d = 0; d < nDims; ++d) {
                uint64_t dim;
                file_.read(reinterpret_cast<char *>(&dim), sizeof(uint64_t));
                info.shape[d] = static_cast<uint32_t>(dim);
            }

            // Read tensor type
            file_.read(reinterpret_cast<char *>(&info.type), sizeof(uint32_t));

            // Read offset (relative to tensor data start)
            file_.read(reinterpret_cast<char *>(&info.offset), sizeof(uint64_t));

            tensorInfos_.push_back(info);
            tensorNameIndex_[info.name] = tensorInfos_.size() - 1;
        }
        tensorRecordCacheValid_ = false;// invalidate any prior public view

        // Align to 32 bytes (GGUF alignment requirement)
        uint64_t pos = file_.tellg();
        uint64_t aligned = (pos + 31) & ~31;
        tensorDataOffset_ = aligned;
        file_.seekg(aligned);

        return true;
    }

    bool GGUFLoader::loadExtraShard(const std::string &path, uint32_t shardIndex) {
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) {
            std::cerr << "[TinyCoder] Failed to open split part: " << path
                      << std::endl;
            return false;
        }
        file_.close();
        file_ = std::move(in);

        // Split parts repeat the header and (usually) a small metadata block
        // (split.no / split.count), but never the architecture keys.  Parse
        // into the same members readHeader/readMetadata/readTensorInfos use and
        // restore the primary file's state afterwards: letting a part's stub
        // metadata overwrite the model config is exactly how a 41-block model
        // becomes a 28-block one.
        const GGUFHeader savedHeader = header_;
        auto savedMetadata = metadata_;
        const ModelConfig savedConfig = config_;
        const PrismMetadata savedPrism = prism_;

        const size_t firstTensor = tensorInfos_.size();
        const bool ok = readHeader() && readMetadata() && readTensorInfos();
        const uint64_t dataOffset = tensorDataOffset_;

        metadata_ = std::move(savedMetadata);
        config_ = savedConfig;
        header_ = savedHeader;
        prism_ = savedPrism;
        file_.close();
        if (!ok) {
            std::cerr << "[TinyCoder] Failed to read split part: " << path
                      << std::endl;
            return false;
        }
        for (size_t t = firstTensor; t < tensorInfos_.size(); ++t) {
            tensorInfos_[t].shard = shardIndex;
        }
        return mapShardData(path, dataOffset, firstTensor, shardIndex);
    }

    bool GGUFLoader::mapShardData(const std::string &path, uint64_t dataOffset,
                                  size_t firstTensor, uint32_t shardIndex) {
#if defined(__linux__)
        uint64_t totalSize = 0;
        for (size_t t = firstTensor; t < tensorInfos_.size(); ++t) {
            const auto &info = tensorInfos_[t];
            uint64_t tensorSize = ggmlTypeSize(info.type);
            const uint32_t blockSize = ggmlBlockSize(info.type);
            uint64_t numElements = 1;
            for (auto dim: info.shape) {
                numElements *= dim;
            }
            if (blockSize > 1) {
                tensorSize = ((numElements + blockSize - 1) / blockSize) * tensorSize;
            } else {
                tensorSize = numElements * tensorSize;
            }
            totalSize = std::max(totalSize, info.offset + tensorSize);
        }
        if (totalSize == 0) {
            std::cerr << "[TinyCoder] Split part " << (shardIndex + 1)
                      << " has no tensor data" << std::endl;
            return false;
        }

        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            std::cerr << "[TinyCoder] Failed to open split part for mmap: "
                      << std::strerror(errno) << std::endl;
            return false;
        }
        // Same page alignment dance as mapTensorData: the tensor section
        // starts at a 32-byte-aligned offset, mmap needs a page-aligned one.
        constexpr uint64_t kPageSize = 4096;
        const uint64_t pageOffset = dataOffset & (kPageSize - 1);
        const uint64_t mapOffset = dataOffset - pageOffset;
        const uint64_t mapLength = totalSize + pageOffset;
        void *mapResult = ::mmap(nullptr, mapLength, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE, fd, static_cast<off_t>(mapOffset));
        if (mapResult == MAP_FAILED) {
            std::cerr << "[TinyCoder] Failed to mmap split part: "
                      << std::strerror(errno) << std::endl;
            ::close(fd);
            return false;
        }
        shards_.push_back(Shard{path,
                                static_cast<const uint8_t *>(mapResult) + pageOffset,
                                mapResult, mapLength, fd});
        std::cout << "[TinyCoder] Mapped split part " << (shardIndex + 1) << ": "
                  << (mapLength / (1024 * 1024)) << " MB" << std::endl;
        return true;
#else
        (void) path;
        (void) dataOffset;
        (void) firstTensor;
        (void) shardIndex;
        std::cerr << "[TinyCoder] Split GGUF requires the mmap loader (Linux only)"
                  << std::endl;
        return false;
#endif
    }

#if defined(__linux__)
    bool GGUFLoader::mapTensorData() {
        // Calculate the actual total tensor data size from the file.
        // GGUF v3 stores tensors sequentially with 32-byte alignment padding
        // between them. The tensor offsets in the file are absolute positions
        // within the tensor data section, so the offsets are relative to the
        // mapped section base (which starts at tensorDataOffset_ in the file).
        uint64_t totalSize = 0;
        for (const auto &info: tensorInfos_) {
            uint64_t tensorSize = ggmlTypeSize(info.type);
            uint32_t blockSize = ggmlBlockSize(info.type);

            // Calculate number of elements
            uint64_t numElements = 1;
            for (auto dim: info.shape) {
                numElements *= dim;
            }

            // For quantized types, calculate block count
            if (blockSize > 1) {
                uint64_t numBlocks = (numElements + blockSize - 1) / blockSize;
                tensorSize = numBlocks * tensorSize;
            } else {
                tensorSize = numElements * tensorSize;
            }

            // The end of this tensor (offset + size), which may include
            // padding before the next tensor
            uint64_t tensorEnd = info.offset + tensorSize;
            if (tensorEnd > totalSize) {
                totalSize = tensorEnd;
            }
        }

        if (totalSize == 0) {
            std::cerr << "[TinyCoder] No tensor data to map" << std::endl;
            return false;
        }

        // Map the tensor data section from the file. File-backed pages are
        // shared with the page cache and reclaimable, so the loader holds no
        // private heap copy of the 16.4 GB weight section. Without this the
        // load path peaked near 41 GB (heap read + per-layer weight copies +
        // pre-dequantized embeddings) and was OOM-killed on RAM-constrained
        // (32 GB class) hosts.
        mmapFd_ = ::open(filePath_.c_str(), O_RDONLY);
        if (mmapFd_ < 0) {
            std::cerr << "[TinyCoder] Failed to open model file for mmap: "
                      << std::strerror(errno) << std::endl;
            return false;
        }

        // mmap() requires the file offset to be page-aligned. The GGUF tensor
        // section starts at tensorDataOffset_ which is only 32-byte aligned, so
        // round down to the page boundary and map a bit extra up front.
        constexpr uint64_t kPageSize = 4096;
        const uint64_t pageOffset = tensorDataOffset_ & (kPageSize - 1);
        const uint64_t mapOffset = tensorDataOffset_ - pageOffset;
        const uint64_t mapLength = totalSize + pageOffset;

        // PROT_WRITE is required only so the CUDA runtime will accept the
        // range in cudaHostRegister (it rejects read-only file mappings with
        // EINVAL).  MAP_PRIVATE means writes would copy-on-write, and nothing
        // ever writes through this mapping.
        void *mapResult = ::mmap(nullptr, mapLength, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE, mmapFd_,
                                 static_cast<off_t>(mapOffset));
        if (mapResult == MAP_FAILED) {
            std::cerr << "[TinyCoder] Failed to mmap tensor data: "
                      << std::strerror(errno) << std::endl;
            mmapPtr_ = nullptr;
            ::close(mmapFd_);
            mmapFd_ = -1;
            return false;
        }
        mmapPtr_ = mapResult;
        mmapLen_ = mapLength;
        tensorData_ = static_cast<const uint8_t *>(mapResult) + pageOffset;

        // No additional hint needed; MADV_HUGEPAGE would only hand khugepaged a
        // ~16 GB range to collapse during load/inference (MemHints.hpp §6.10
        // measured regression).

        // ---- Load-time page-cache prefetch (2026-09-16) ----
        // The mmap is faulted in lazily: pages are read from disk only on first
        // touch.  On a model larger than RAM that first-touch cost lands inside
        // the FIRST inference pass (measured on the 35 GB Ornith Q8_0 on a
        // 32 GB-RAM host: the question harness "warm-up" prefill took 140 s and
        // question decode crawled at 0.6-1.7 tok/s).  Pulling the whole tensor
        // section into the page cache at LOAD time moves that cost out of the
        // timed work whenever the section can stay resident.
        //
        // ADAPTIVE GATE (measured 2026-09-16): an eager whole-file prefetch
        // only pays when the section FITS in RAM.  For an over-RAM file (35 GB
        // section vs finite physical RAM) the eager read (a) wastes ~4 min of load
        // time and (b) perturbs the LRU: the prefetch reads layer-0..k pages
        // FIRST, so by the time inference starts they are the OLDEST cache
        // entries and get evicted in favour of later-layer pages — the layer
        // that runs at EVERY position refaults from disk, making the first
        // passes SLOWER than natural lazy streaming (0.22-0.51 tok/s vs
        // 0.62-1.76 tok/s without prefetch).  So: prefetch eagerly only when
        // the section comfortably fits (<= 3/4 of physical RAM, the point where
        // the 21-22 GB Q4 models stay resident in 32 GB but the 35 GB Q8_0 does
        // not); otherwise skip (lazy streaming + the kernel's own readahead
        // win).  Override:
        //   TINYCODER_PREFETCH=0  never prefetch
        //   TINYCODER_PREFETCH=1  force eager prefetch regardless of size
        //   unset                adaptive (default)
        {
            const long pages = ::sysconf(_SC_PHYS_PAGES);
            const uint64_t phys =
                    (pages > 0) ? static_cast<uint64_t>(pages) * 4096ull : 0ull;
            const bool forced =
                    ([] {
                        const char *e = std::getenv("TINYCODER_PREFETCH");
                        return e != nullptr && e[0] == '1';
                    })();
            const bool disabled =
                    ([] {
                        const char *e = std::getenv("TINYCODER_PREFETCH");
                        return e != nullptr && e[0] == '0';
                    })();
            const bool fits = (phys == 0ull) ||
                              (mapLength <= phys * 3ull / 4ull);
            const bool doPrefetch = !disabled && (forced || fits);
            if (disabled) {
                std::fprintf(stderr,
                             "[loader] page-cache prefetch disabled "
                             "(TINYCODER_PREFETCH=0)\n");
            } else if (!fits && !forced) {
                std::fprintf(stderr,
                             "[loader] tensor section (%llu MB) > 3/4 physical "
                             "RAM (%llu MB); skipping eager prefetch (lazy "
                             "streaming; force with TINYCODER_PREFETCH=1)\n",
                             static_cast<unsigned long long>(mapLength >> 20),
                             static_cast<unsigned long long>(phys >> 20));
            }
            if (doPrefetch) {
                auto t0 = std::chrono::steady_clock::now();
                // Kick kernel readahead for the whole section (asynchronous;
                // populates the page cache without faulting the mapping).
                ::posix_fadvise(mmapFd_, static_cast<off_t>(mapOffset),
                                static_cast<off_t>(mapLength),
                                POSIX_FADV_WILLNEED);
                // Completion barrier: touch one byte of every page so the
                // prefetch has finished before load() returns.  Pages stay
                // file-backed (reclaimable); RSS does not grow.
                volatile uint8_t sink = 0;
                const uint8_t *pfBase = static_cast<const uint8_t *>(mapResult);
                for (uint64_t off = 0; off < mapLength; off += 4096ull) {
                    sink ^= pfBase[off];
                }
                (void) sink;
                const double sec = std::chrono::duration<double>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count();
                std::fprintf(stderr,
                             "[loader] prefetched %llu MB (tensor section) into "
                             "page cache in %.1f s\n",
                             static_cast<unsigned long long>(mapLength >> 20),
                             sec);
            }
        }

        return true;
    }
#else
    bool GGUFLoader::readTensorData() {
        // Calculate the actual total tensor data size from the file.
        // GGUF v3 stores tensors sequentially with 32-byte alignment padding
        // between them. The tensor offsets in the file are absolute positions
        // within the tensor data section, so we must read the section as-is
        // (including padding gaps) for the offsets to be valid.
        uint64_t totalSize = 0;
        for (const auto &info: tensorInfos_) {
            uint64_t tensorSize = ggmlTypeSize(info.type);
            uint32_t blockSize = ggmlBlockSize(info.type);

            // Calculate number of elements
            uint64_t numElements = 1;
            for (auto dim: info.shape) {
                numElements *= dim;
            }

            // For quantized types, calculate block count
            if (blockSize > 1) {
                uint64_t numBlocks = (numElements + blockSize - 1) / blockSize;
                tensorSize = numBlocks * tensorSize;
            } else {
                tensorSize = numElements * tensorSize;
            }

            // The end of this tensor (offset + size), which may include
            // padding before the next tensor
            uint64_t tensorEnd = info.offset + tensorSize;
            if (tensorEnd > totalSize) {
                totalSize = tensorEnd;
            }
        }

        if (totalSize == 0) {
            std::cerr << "[TinyCoder] No tensor data to read" << std::endl;
            return false;
        }

        tensorData_.resize(totalSize);
        file_.read(reinterpret_cast<char *>(tensorData_.data()), totalSize);
        tinycoder::adviseHugePages(tensorData_.data(), totalSize);

        if (!file_) {
            std::cerr << "[TinyCoder] Failed to read tensor data: expected "
                      << totalSize << " bytes but read " << file_.gcount() << " bytes"
                      << std::endl;
            return false;
        }

        return true;
    }
#endif

    const uint8_t *GGUFLoader::getTensor(const std::string &name) const {
        auto it = tensorNameIndex_.find(name);
        if (it == tensorNameIndex_.end()) {
            return nullptr;
        }

        const auto &info = tensorInfos_[it->second];
        if (info.shard < shards_.size() && shards_[info.shard].data != nullptr) {
            return shards_[info.shard].data + info.offset;
        }
#if defined(__linux__)
        return tensorData_ + info.offset;
#else
        return tensorData_.data() + info.offset;
#endif
    }

    const TensorInfo *
    GGUFLoader::getTensorInfo(const std::string &name) const {
        auto it = tensorNameIndex_.find(name);
        if (it == tensorNameIndex_.end()) {
            return nullptr;
        }

        const auto &info = tensorInfos_[it->second];
        static thread_local TensorInfo result;
        result.offset = info.offset;
        result.size = 0;// Will be calculated
        result.shape = info.shape;
        result.type = info.type;
        return &result;
    }

    const std::string &GGUFLoader::metadataValue(const std::string &key) const {
        static const std::string empty;
        auto it = metadata_.find(key);
        return it == metadata_.end() ? empty : it->second;
    }

    const std::vector<TensorInfo> &
    GGUFLoader::tensorRecords() const {
        if (!tensorRecordCacheValid_) {
            tensorRecordCache_.clear();
            tensorRecordCache_.reserve(tensorInfos_.size());
            for (const auto &info: tensorInfos_) {
                TensorInfo rec;
                rec.name = info.name;
                rec.offset = info.offset;
                // rec.size stays 0: not computed here (see getTensorInfo).
                rec.shape = info.shape;
                rec.type = info.type;
                tensorRecordCache_.push_back(std::move(rec));
            }
            tensorRecordCacheValid_ = true;
        }
        return tensorRecordCache_;
    }

}// namespace tinycoder
