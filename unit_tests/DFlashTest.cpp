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

#include "DFlashLoader.hpp"
#include "gpu/DFlashGpu.hpp"

#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace tinycoder;
using namespace tinycoder::dflash;

namespace {

    Config validConfig() {
        Config c;
        c.nLayers = 5;
        c.hidden = 6656;
        c.ffn = 19968;
        c.nHeads = 32;
        c.nKVHeads = 8;
        c.headDim = 128;
        c.vocab = 202048;
        c.blockSize = 16;
        c.convKernel = 2;
        c.convGroup = 16;
        c.selectorRank = 256;
        c.selectorTopK = 16;
        c.maskTokenId = 201818;
        c.contextLength = 1048576;
        c.targetLayers = {2, 14, 26, 38, 50};
        c.rmsEps = 1e-5f;
        c.ropeTheta = 500000.0f;
        c.slidingWindow = 2048;
        c.attentionCausal = false;
        c.hasSelector = true;
        c.hasConv = true;
        return c;
    }

    struct TempTree {
        std::filesystem::path root;

        TempTree() {
            root = std::filesystem::temp_directory_path() /
                   ("tinycoder-dflash-test-" + std::to_string(::getpid()));
            std::filesystem::remove_all(root);
            std::filesystem::create_directories(root);
        }

        ~TempTree() {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
        }
    };

    void makeFile(const std::filesystem::path &p) {
        std::filesystem::create_directories(p.parent_path());
        std::ofstream f(p, std::ios::binary);
        f << "x";
    }

}// namespace

TEST(DFlashLoaderTest, LoadsOfficialMetadataAndTensors) {
    const char *path = std::getenv("TINYCODER_DFLASH_PATH");
    if (path == nullptr || path[0] == '\0') {
        GTEST_SKIP() << "set TINYCODER_DFLASH_PATH";
    }
    Loader l;
    std::string err;
    ASSERT_TRUE(l.load(path, err)) << err;
    const auto &c = l.config();
    EXPECT_EQ(c.nLayers, 5u);
    EXPECT_EQ(c.hidden, 6656u);
    EXPECT_EQ(c.ffn, 19968u);
    EXPECT_EQ(c.nHeads, 32u);
    EXPECT_EQ(c.nKVHeads, 8u);
    EXPECT_EQ(c.headDim, 128u);
    EXPECT_EQ(c.blockSize, 16u);
    EXPECT_EQ(c.convKernel, 2u);
    EXPECT_EQ(c.convGroup, 16u);
    EXPECT_EQ(c.selectorRank, 256u);
    EXPECT_EQ(c.selectorTopK, 16u);
    EXPECT_EQ(c.maskTokenId, 201818u);
    EXPECT_EQ(c.vocab, 202048u);
    EXPECT_EQ(c.targetLayers, (std::vector<uint32_t>{2, 14, 26, 38, 50}));
    EXPECT_NEAR(c.rmsEps, 1e-5f, 1e-8f);
    EXPECT_FLOAT_EQ(c.ropeTheta, 500000.0f);
    EXPECT_EQ(c.slidingWindow, 2048u);
    EXPECT_FALSE(c.attentionCausal);
    EXPECT_EQ(l.tensors().size(), 81u);
    EXPECT_EQ(l.tensor("token_embd.weight"), nullptr);
    EXPECT_EQ(l.tensor("output.weight"), nullptr);
    ASSERT_NE(l.tensor("selector_hidden.weight"), nullptr);
    ASSERT_NE(l.tensor("blk.0.attn_conv_proj.weight"), nullptr);
}

TEST(DFlashLoaderTest, LoadsMetadataOnly) {
    const char *path = std::getenv("TINYCODER_DFLASH_PATH");
    if (path == nullptr || path[0] == '\0') {
        GTEST_SKIP() << "set TINYCODER_DFLASH_PATH";
    }
    Loader l;
    std::string err;
    ASSERT_TRUE(l.loadMetadata(path, err)) << err;
    EXPECT_EQ(l.config().nLayers, 5u);
    EXPECT_EQ(l.config().hidden, 6656u);
    EXPECT_EQ(l.config().targetLayers.size(), 5u);
    EXPECT_EQ(l.tensors().size(), 81u);
    ASSERT_NE(l.tensorInfo("selector_hidden.weight"), nullptr);
    EXPECT_EQ(l.tensorInfo("selector_hidden.weight")->shape,
              (std::vector<uint32_t>{6656, 256}));
}

TEST(DFlashLoaderTest, RejectsMalformedConfigs) {
    std::string err;
    ASSERT_TRUE(validateConfig(validConfig(), err)) << err;

    {
        Config c = validConfig();
        c.hasSelector = false;
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.hasConv = false;
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.targetLayers.clear();
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.targetLayers = {50, 38, 26, 14, 2};
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.targetLayers = {2, 14, 26, 38};
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.hidden = 0;
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.nLayers = 0;
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.hidden = 6650;
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.maskTokenId = c.vocab;
        EXPECT_FALSE(validateConfig(c, err));
    }
    {
        Config c = validConfig();
        c.attentionCausal = true;
        EXPECT_FALSE(validateConfig(c, err));
    }
}

TEST(DFlashLoaderTest, RejectsTargetMismatch) {
    std::string err;
    const Config c = validConfig();
    EXPECT_TRUE(validateTarget(c, 52, 6656, 202048, err)) << err;
    EXPECT_FALSE(validateTarget(c, 50, 6656, 202048, err));
    EXPECT_FALSE(validateTarget(c, 52, 6655, 202048, err));
    EXPECT_FALSE(validateTarget(c, 52, 6656, 202047, err));
}

TEST(DFlashLoaderTest, Discovery) {
    TempTree tree;
    const std::filesystem::path targetDir = tree.root / "target";
    const std::filesystem::path targetFile = targetDir / "model.gguf";
    const std::filesystem::path localDflash = targetDir / "dflash-local.gguf";
    const std::filesystem::path siblingDir = tree.root / "target-GGUF";
    const std::filesystem::path siblingDflash = siblingDir / "dflash-sibling.gguf";
    const std::filesystem::path envDflash = tree.root / "env.gguf";

    makeFile(targetFile);
    makeFile(localDflash);
    makeFile(siblingDflash);

    const char *oldEnv = std::getenv("TINYCODER_DFLASH_PATH");
    const bool hadEnv = oldEnv != nullptr;
    const std::string saved = hadEnv ? std::string(oldEnv) : std::string();
    ::unsetenv("TINYCODER_DFLASH_PATH");

    std::string err;
    EXPECT_EQ(findDrafterPath(targetFile.string(), err), localDflash.string());
    EXPECT_EQ(findDrafterPath(targetDir.string(), err), localDflash.string());

    std::filesystem::remove(localDflash);
    err.clear();
    EXPECT_EQ(findDrafterPath(targetFile.string(), err), siblingDflash.string());

    makeFile(envDflash);
    ::setenv("TINYCODER_DFLASH_PATH", envDflash.c_str(), 1);
    EXPECT_EQ(findDrafterPath(targetFile.string(), err), envDflash.string());
    ::setenv("TINYCODER_DFLASH_PATH", (tree.root / "missing.gguf").c_str(), 1);
    err.clear();
    EXPECT_TRUE(findDrafterPath(targetFile.string(), err).empty());
    EXPECT_FALSE(err.empty());

    ::unsetenv("TINYCODER_DFLASH_PATH");
    std::filesystem::remove(siblingDflash);
    err.clear();
    EXPECT_TRUE(findDrafterPath(targetFile.string(), err).empty());
    EXPECT_TRUE(err.empty());

    if (hadEnv) {
        ::setenv("TINYCODER_DFLASH_PATH", saved.c_str(), 1);
    } else {
        ::unsetenv("TINYCODER_DFLASH_PATH");
    }
}

TEST(DFlashPlacementTest, AllowsPeering) {
    EXPECT_TRUE(placementUsable(true, true, true));
}

TEST(DFlashPlacementTest, RejectsOneCardOrNoPeer) {
    EXPECT_FALSE(placementUsable(false, true, true));
    EXPECT_FALSE(placementUsable(true, false, true));
    EXPECT_FALSE(placementUsable(true, true, false));
    EXPECT_FALSE(placementUsable(true, false, false));
}

TEST(DFlashTest, TargetHeadTransform) {
    const float inputs[] = {-100.0f, -5.0f, 0.0f, 5.0f, 100.0f};
    const float expected[] = {-15.0663433f, -0.979795694f, 0.0f, 0.979795694f,
                              15.0663433f};
    const float scale = 0.196116135f;
    const float softcap = 20.0f;
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_FLOAT_EQ(applyTargetLogitTransform(inputs[i], scale, softcap), expected[i])
                << "input " << inputs[i];
    }
    EXPECT_FLOAT_EQ(applyTargetLogitTransform(10.0f, 0.5f, 0.0f), 5.0f);
}

namespace {

    uint16_t selectorBf16(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return static_cast<uint16_t>(bits >> 16);
    }

    struct SelectorFixture {
        uint32_t vocab = 6;
        uint32_t rank = 2;
        std::vector<uint16_t> pred;
        std::vector<uint16_t> succ;

        SelectorFixture() : pred(vocab * rank, 0), succ(vocab * rank, 0) {
            for (uint32_t t = 0; t < vocab; ++t) {
                pred[static_cast<size_t>(t) * rank] = selectorBf16(1.0f);
            }
            for (uint32_t t = 0; t < vocab; ++t) {
                succ[static_cast<size_t>(t) * rank] = selectorBf16(static_cast<float>(t));
            }
        }
    };

}// namespace

TEST(DFlashTest, SelectorGreedyWalk) {
    SelectorFixture f;
    const int32_t anchor = 1;
    const std::vector<std::vector<int32_t>> candidates = {{2, 3}, {4, 5}};
    // Position 0: unary prefers candidate 0 (3 vs 0) while the transition
    // prefers candidate 1 (2 vs 3); the combined score picks candidate 0.
    const std::vector<std::vector<float>> unary = {{3.0f, 0.0f}, {0.0f, 0.0f}};
    const std::vector<std::vector<float>> hproj = {{1.0f, 1.0f}, {1.0f, 1.0f}};
    const auto result = dflash::selectorWalk(anchor, candidates, unary, hproj,
                                             f.pred.data(), f.succ.data(), f.rank, 2u);
    ASSERT_EQ(result.tokens.size(), 2u);
    EXPECT_EQ(result.tokens[0], 2);
    EXPECT_EQ(result.tokens[1], 5);
    EXPECT_EQ(result.candidateIndices[0], 0u);
    EXPECT_EQ(result.candidateIndices[1], 1u);
    EXPECT_FLOAT_EQ(result.scores[0], 5.0f);
    EXPECT_FLOAT_EQ(result.scores[1], 5.0f);
}

TEST(DFlashTest, SelectorTieBreak) {
    SelectorFixture f;
    // Equal transition and unary for both candidates: the lower candidate
    // index (token 2) wins, and the next position again picks the lower index.
    for (uint32_t t = 2; t <= 5; ++t) {
        f.succ[static_cast<size_t>(t) * f.rank] = selectorBf16(1.0f);
    }
    const std::vector<std::vector<int32_t>> candidates = {{2, 3}, {4, 5}};
    const std::vector<std::vector<float>> unary = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    const std::vector<std::vector<float>> hproj = {{1.0f, 1.0f}, {1.0f, 1.0f}};
    const auto result = dflash::selectorWalk(1, candidates, unary, hproj,
                                             f.pred.data(), f.succ.data(), f.rank, 2u);
    ASSERT_EQ(result.tokens.size(), 2u);
    EXPECT_EQ(result.tokens[0], 2);
    EXPECT_EQ(result.tokens[1], 4);
    EXPECT_EQ(result.candidateIndices[0], 0u);
    EXPECT_EQ(result.candidateIndices[1], 0u);
}
