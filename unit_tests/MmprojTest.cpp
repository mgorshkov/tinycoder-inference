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

#include <filesystem>
#include <fstream>
#include <map>
#include <utility>
#include <string>
#include <vector>

#include "IModelLoader.hpp"
#include "MmprojLoader.hpp"
#include "MuseLoader.hpp"
#include "SharedTestEnv.hpp"

namespace {
    std::filesystem::path mmprojPath() {
        if (SharedTestEnv::modelPath.empty()) return {};
        const std::filesystem::path target(SharedTestEnv::modelPath);
        return target.parent_path() / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
    }
}// namespace

TEST(MmprojTest, LoadsMuseVisionMetadataAndTensorTable) {
    if (SharedTestEnv::modelPath.empty() ||
        SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER)
        GTEST_SKIP() << "requires a Muse target model";
    const auto path = mmprojPath();
    if (path.empty() || !std::filesystem::exists(path))
        GTEST_SKIP() << "mmproj not found at " << path;

    tinycoder::musevision::MuseVisionConfig cfg;
    std::vector<tinycoder::musevision::MuseVisionTensor> tensors;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::MmprojLoader::load(path.string(), cfg, tensors, err))
            << err;
    EXPECT_EQ(cfg.blockCount, 50u);
    EXPECT_EQ(cfg.embeddingLength, 1536u);
    EXPECT_EQ(cfg.feedForwardLength, 8960u);
    EXPECT_EQ(cfg.headCount, 16u);
    EXPECT_EQ(cfg.headDim, 96u);
    EXPECT_EQ(cfg.patchSize, 14u);
    EXPECT_EQ(cfg.patchTemporal, 2u);
    EXPECT_EQ(cfg.spatialMergeSize, 2u);
    EXPECT_EQ(cfg.imageSize, 896u);
    EXPECT_EQ(cfg.projectionDim, 6656u);
    EXPECT_EQ(cfg.maxPosition, 1024u);
    EXPECT_EQ(cfg.windowSide, 32u);
    EXPECT_EQ(cfg.projectorType, std::string("muse-glimmer-1.5"));
    EXPECT_TRUE(cfg.useGelu);
    uint32_t full = 0;
    for (uint32_t layer = 0; layer < cfg.blockCount; ++layer) {
        if (cfg.isFullLayer(layer)) ++full;
    }
    EXPECT_EQ(full, 13u);
    EXPECT_TRUE(cfg.isFullLayer(3));
    EXPECT_FALSE(cfg.isFullLayer(2));
    EXPECT_TRUE(cfg.isFullLayer(49));

    uint32_t q4 = 0;
    uint32_t q8 = 0;
    for (const auto &t: tensors) {
        if (t.type == static_cast<uint32_t>(tinycoder::GGML_TYPE_Q4_1)) ++q4;
        if (t.type == static_cast<uint32_t>(tinycoder::GGML_TYPE_Q8_0)) ++q8;
    }
    EXPECT_EQ(tensors.size(), 810u);
    EXPECT_EQ(q4, 200u);
    EXPECT_EQ(q8, 100u);
}

TEST(MmprojTest, RejectsTextOnlyTarget) {
    if (SharedTestEnv::modelPath.empty())
        GTEST_SKIP() << "requires a loadable model";
    tinycoder::musevision::MuseVisionConfig cfg;
    std::vector<tinycoder::musevision::MuseVisionTensor> tensors;
    std::string err;
    EXPECT_FALSE(tinycoder::musevision::MmprojLoader::load(SharedTestEnv::modelPath,
                                                           cfg, tensors, err));
    EXPECT_FALSE(err.empty());
}

TEST(MmprojTest, PackedVisionSourceMatchesMmproj) {
    if (SharedTestEnv::modelPath.empty() ||
        SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER)
        GTEST_SKIP() << "requires a Muse target model";
    const std::filesystem::path target(SharedTestEnv::modelPath);
    const std::filesystem::path packed =
            target.parent_path().parent_path() / "Muse-Glimmer-1.5-30B-INT4";
    if (!std::filesystem::exists(packed / "packed_quant_config.json"))
        GTEST_SKIP() << "packed folder not found at " << packed;
    const auto mmproj = mmprojPath();
    if (mmproj.empty() || !std::filesystem::exists(mmproj))
        GTEST_SKIP() << "mmproj not found at " << mmproj;

    tinycoder::MuseLoader loader;
    std::string err;
    ASSERT_TRUE(loader.loadMetadata(packed.string())) << err;
    tinycoder::musevision::MuseVisionConfig cfg;
    std::vector<tinycoder::musevision::MuseVisionTensor> vision;
    ASSERT_TRUE(tinycoder::musevision::MmprojLoader::load(mmproj.string(), cfg, vision, err))
            << err;

    std::map<std::string, std::pair<uint32_t, std::vector<uint32_t>>> expected;
    for (const auto &t: vision) expected[t.name] = {t.type, t.shape};
    std::map<std::string, std::pair<uint32_t, std::vector<uint32_t>>> actual;
    for (const auto &r: loader.tensorRecords()) actual[r.name] = {r.type, r.shape};

    EXPECT_EQ(actual.size(), 810u);
    EXPECT_EQ(expected.size(), actual.size());
    for (const auto &[name, value]: expected) {
        const auto it = actual.find(name);
        ASSERT_NE(it, actual.end()) << name;
        EXPECT_EQ(it->second.first, value.first) << name;
        EXPECT_EQ(it->second.second, value.second) << name;
    }
}

TEST(MmprojTest, VisionSourceSelector) {
    if (SharedTestEnv::modelPath.empty() ||
        SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER)
        GTEST_SKIP() << "requires a Muse target model";
    const std::filesystem::path target(SharedTestEnv::modelPath);
    const std::filesystem::path packed =
            target.parent_path().parent_path() / "Muse-Glimmer-1.5-30B-INT4";
    if (!std::filesystem::exists(packed / "packed_quant_config.json"))
        GTEST_SKIP() << "packed folder not found at " << packed;

    std::string err;
    const auto ggufSource = tinycoder::MuseLoader::selectVisionSource(target.string(), err);
    EXPECT_EQ(ggufSource.kind, tinycoder::MuseLoader::VisionSourceKind::Mmproj) << err;
    EXPECT_FALSE(ggufSource.mmprojPath.empty());

    const auto packedSource = tinycoder::MuseLoader::selectVisionSource(packed.string(), err);
    EXPECT_EQ(packedSource.kind, tinycoder::MuseLoader::VisionSourceKind::Packed) << err;

    const std::filesystem::path mixed =
            std::filesystem::temp_directory_path() / "tinycoder-muse-vision-mixed";
    std::filesystem::remove_all(mixed);
    std::filesystem::create_directories(mixed);
    {
        std::ofstream(mixed / "packed_quant_config.json") << "{}";
        std::ofstream(mixed / "config.json") << "{}";
        std::ofstream(mixed / "mmproj-test.gguf") << "";
    }
    const auto mixedSource = tinycoder::MuseLoader::selectVisionSource(mixed.string(), err);
    EXPECT_EQ(mixedSource.kind, tinycoder::MuseLoader::VisionSourceKind::None);
    EXPECT_FALSE(err.empty());
    std::filesystem::remove_all(mixed);
}

TEST(MmprojTest, PackedVisionDataPresent) {
    if (SharedTestEnv::modelPath.empty() ||
        SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER)
        GTEST_SKIP() << "requires a Muse target model";
    const std::filesystem::path target(SharedTestEnv::modelPath);
    const std::filesystem::path packed =
            target.parent_path().parent_path() / "Muse-Glimmer-1.5-30B-INT4";
    if (!std::filesystem::exists(packed / "packed_quant_config.json"))
        GTEST_SKIP() << "packed folder not found at " << packed;
    tinycoder::MuseLoader loader;
    std::string err;
    ASSERT_TRUE(loader.loadMetadata(packed.string())) << err;

    const auto *q4Info = loader.getTensorInfo("v.blk.0.attn_q.weight");
    ASSERT_NE(q4Info, nullptr);
    EXPECT_EQ(q4Info->type, static_cast<uint32_t>(tinycoder::GGML_TYPE_Q4_1));
    EXPECT_EQ(q4Info->size, static_cast<uint64_t>(20) * 1536 * 1536 / 32);
    EXPECT_NE(loader.getTensor("v.blk.0.attn_q.weight"), nullptr);

    const auto *q8Info = loader.getTensorInfo("v.blk.0.attn_v.weight");
    ASSERT_NE(q8Info, nullptr);
    EXPECT_EQ(q8Info->type, static_cast<uint32_t>(tinycoder::GGML_TYPE_Q8_0));
    EXPECT_EQ(q8Info->size, static_cast<uint64_t>(34) * 1536 * 1536 / 32);
    EXPECT_NE(loader.getTensor("v.blk.0.attn_v.weight"), nullptr);

    const auto *biasInfo = loader.getTensorInfo("v.blk.0.attn_q.bias");
    ASSERT_NE(biasInfo, nullptr);
    EXPECT_EQ(biasInfo->type, static_cast<uint32_t>(tinycoder::GGML_TYPE_F32));
    EXPECT_EQ(biasInfo->size, static_cast<uint64_t>(4) * 1536);

    const auto *mmInfo = loader.getTensorInfo("mm.0.weight");
    ASSERT_NE(mmInfo, nullptr);
    EXPECT_EQ(mmInfo->type, static_cast<uint32_t>(tinycoder::GGML_TYPE_BF16));
    EXPECT_EQ(mmInfo->size, static_cast<uint64_t>(2) * 4096 * 6144);
}

TEST(MmprojTest, PackedVisionConfig) {
    if (SharedTestEnv::modelPath.empty() ||
        SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER)
        GTEST_SKIP() << "requires a Muse target model";
    const std::filesystem::path target(SharedTestEnv::modelPath);
    const std::filesystem::path packed =
            target.parent_path().parent_path() / "Muse-Glimmer-1.5-30B-INT4";
    if (!std::filesystem::exists(packed / "packed_quant_config.json"))
        GTEST_SKIP() << "packed folder not found at " << packed;
    tinycoder::MuseLoader loader;
    std::string err;
    ASSERT_TRUE(loader.loadMetadata(packed.string())) << err;
    const auto &cfg = loader.visionConfig();
    EXPECT_EQ(cfg.blockCount, 50u);
    EXPECT_EQ(cfg.embeddingLength, 1536u);
    EXPECT_EQ(cfg.feedForwardLength, 8960u);
    EXPECT_EQ(cfg.headCount, 16u);
    EXPECT_EQ(cfg.headDim, 96u);
    EXPECT_EQ(cfg.patchSize, 14u);
    EXPECT_EQ(cfg.patchTemporal, 2u);
    EXPECT_EQ(cfg.spatialMergeSize, 2u);
    EXPECT_EQ(cfg.maxPosition, 1024u);
    EXPECT_EQ(cfg.imageSize, 896u);
    EXPECT_EQ(cfg.imageTokenId, 200092u);
    EXPECT_EQ(cfg.videoTokenId, 200091u);
}
