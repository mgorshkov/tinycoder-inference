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

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "GGUFLoader.hpp"

namespace {
    // GGUF metadata value types used by the synthetic file below.
    constexpr uint32_t kTypeUint32 = 4;
    constexpr uint32_t kTypeString = 8;

    void appendU32(std::vector<uint8_t> &out, uint32_t value) {
        for (int i = 0; i < 4; ++i) {
            out.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xFFu));
        }
    }

    void appendU64(std::vector<uint8_t> &out, uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            out.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xFFu));
        }
    }

    void appendString(std::vector<uint8_t> &out, const std::string &value) {
        appendU64(out, value.size());
        out.insert(out.end(), value.begin(), value.end());
    }

    void appendU32Kv(std::vector<uint8_t> &out, const std::string &key, uint32_t value) {
        appendString(out, key);
        appendU32(out, kTypeUint32);
        appendU32(out, value);
    }

    void appendStringKv(std::vector<uint8_t> &out, const std::string &key,
                        const std::string &value) {
        appendString(out, key);
        appendU32(out, kTypeString);
        appendString(out, value);
    }

    // Metadata-only GGUF v3 file: zero tensors, so loadMetadata suffices.
    class TempGguf {
    public:
        TempGguf() : path_(std::filesystem::temp_directory_path() /
                           "tinycoder-muse-attention-key-length.gguf") {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }

        ~TempGguf() {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }

        TempGguf(const TempGguf &) = delete;
        TempGguf &operator=(const TempGguf &) = delete;

        const std::filesystem::path &path() const { return path_; }

        bool write(const std::vector<uint8_t> &bytes) const {
            std::ofstream file(path_, std::ios::binary);
            if (!file.is_open()) return false;
            file.write(reinterpret_cast<const char *>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
            return file.good();
        }

    private:
        std::filesystem::path path_;
    };
}// namespace

TEST(GgufHeadDimTest, MuseUsesAttentionKeyLengthWhenRopeDimensionIsAbsent) {
    // The AtomicChat Muse-Glimmer GGUF declares attention.key_length=128 and
    // value_length=128, but no rope.dimension_count.  Falling back to
    // hidden/heads produced headDim=208 and every Muse attention launch failed.
    std::vector<uint8_t> bytes;
    appendU32(bytes, 0x46554747u);// "GGUF"
    appendU32(bytes, 3u);         // version
    appendU64(bytes, 0u);         // tensor_count
    appendU64(bytes, 9u);         // metadata_kv_count

    appendStringKv(bytes, "general.architecture", "muse-glimmer");
    appendU32Kv(bytes, "muse-glimmer.block_count", 52u);
    appendU32Kv(bytes, "muse-glimmer.context_length", 2048u);
    appendU32Kv(bytes, "muse-glimmer.embedding_length", 6656u);
    appendU32Kv(bytes, "muse-glimmer.feed_forward_length", 17920u);
    appendU32Kv(bytes, "muse-glimmer.attention.head_count", 32u);
    appendU32Kv(bytes, "muse-glimmer.attention.head_count_kv", 8u);
    appendU32Kv(bytes, "muse-glimmer.attention.key_length", 128u);
    appendU32Kv(bytes, "muse-glimmer.attention.value_length", 128u);

    // readTensorInfos aligns to the 32-byte GGUF boundary even with no tensors.
    bytes.resize((bytes.size() + 31u) & ~31u, 0u);

    TempGguf file;
    ASSERT_TRUE(file.write(bytes));

    tinycoder::GGUFLoader loader;
    ASSERT_TRUE(loader.loadMetadata(file.path().string()));
    EXPECT_EQ(loader.config().architecture, tinycoder::ARCH_MUSE_GLIMMER);
    EXPECT_EQ(loader.config().attentionKeyLength, 128u);
    EXPECT_EQ(loader.config().headDim, 128u);
}
