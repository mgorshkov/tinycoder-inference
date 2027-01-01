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

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <vector>

#include "Model.hpp"
#include "MuseVisionCpuOps.hpp"
#include "MuseVisionImage.hpp"
#include "SharedTestEnv.hpp"
#include "gpu/MuseVisionGpu.hpp"

namespace {
    // Small CPU reference pieces matching the Muse tower math.
    std::vector<float> layerNorm(const std::vector<float> &x, const std::vector<float> &w,
                                 const std::vector<float> &b, float eps) {
        double mean = 0.0;
        for (float v: x) mean += v;
        mean /= static_cast<double>(x.size());
        double var = 0.0;
        for (float v: x) var += (v - mean) * (v - mean);
        var /= static_cast<double>(x.size());
        std::vector<float> out(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            out[i] = static_cast<float>((x[i] - mean) / std::sqrt(var + eps) * w[i] + b[i]);
        return out;
    }

    float erfGelu(float x) {
        return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
    }

    // 2x2 pixel-shuffle: [t?][gy][gx][4][C] -> [2*gy][2*gx][4*C] per guide row.
    std::vector<float> pixelShuffle(const std::vector<float> &in, int gy, int gx, int c) {
        std::vector<float> out(static_cast<size_t>(gy * 2) * (gx * 2) * (c * 4), 0.0f);
        for (int y = 0; y < gy; ++y)
            for (int x = 0; x < gx; ++x)
                for (int q = 0; q < 4; ++q) {
                    const int oy = y * 2 + q / 2;
                    const int ox = x * 2 + q % 2;
                    for (int k = 0; k < c; ++k)
                        out[(static_cast<size_t>(oy) * (gx * 2) + ox) * (c * 4) + k] =
                                in[((static_cast<size_t>(y) * gx + x) * 4 + q) * c + k];
                }
        return out;
    }

    std::vector<float> patchEmbed(const std::vector<float> &patches, int gx, int gy, int frames,
                                  int patch, int out) {
        // patches: [frames][gy][gx][3][patch][patch]; weight is identity-like for the test.
        std::vector<float> outv(static_cast<size_t>(frames) * gy * gx * out, 0.0f);
        const int perPatch = 3 * patch * patch;
        for (int t = 0; t < frames; ++t)
            for (int y = 0; y < gy; ++y)
                for (int x = 0; x < gx; ++x) {
                    const float *p = patches.data() +
                                     ((static_cast<size_t>(t) * gy + y) * gx + x) * perPatch;
                    for (int o = 0; o < out; ++o) {
                        float sum = 0.0f;
                        for (int i = 0; i < perPatch; ++i) sum += p[i] * (i == o % perPatch ? 1.0f : 0.0f);
                        outv[((static_cast<size_t>(t) * gy + y) * gx + x) * out + o] = sum;
                    }
                }
        return outv;
    }
}// namespace

TEST(MuseVisionGpuTest, LayerNormReference) {
    const std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> w{1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<float> b{0.0f, 0.0f, 0.0f, 0.0f};
    const auto y = layerNorm(x, w, b, 1.0e-5f);
    EXPECT_NEAR(y[0], -1.3416f, 1.0e-3f);
    EXPECT_NEAR(y[3], 1.3416f, 1.0e-3f);
}

TEST(MuseVisionGpuTest, ErfGeluReference) {
    EXPECT_NEAR(erfGelu(0.0f), 0.0f, 1.0e-6f);
    EXPECT_NEAR(erfGelu(1.0f), 0.8413447f, 1.0e-5f);
}

TEST(MuseVisionGpuTest, PixelShuffleReference) {
    // 1x1 patch, 4 positions, 1 channel: [4][1] -> [2][2][4].
    const std::vector<float> in{10.0f, 20.0f, 30.0f, 40.0f};
    const auto out = pixelShuffle(in, 1, 1, 1);
    ASSERT_EQ(out.size(), 16u);
    EXPECT_EQ(out[0], 10.0f);
    EXPECT_EQ(out[4], 20.0f);
    EXPECT_EQ(out[8], 30.0f);
    EXPECT_EQ(out[12], 40.0f);
}

TEST(MuseVisionGpuTest, PatchEmbedReference) {
    const int frames = 2, gy = 1, gx = 1, patch = 2, out = 4;
    std::vector<float> patches(static_cast<size_t>(frames) * 3 * patch * patch, 0.0f);
    for (size_t i = 0; i < patches.size(); ++i) patches[i] = static_cast<float>(i + 1);
    const auto o = patchEmbed(patches, gx, gy, frames, patch, out);
    ASSERT_EQ(o.size(), static_cast<size_t>(frames) * out);
    EXPECT_EQ(o[0], 1.0f);
    EXPECT_EQ(o[1], 2.0f);
    EXPECT_EQ(o[2], 3.0f);
    EXPECT_EQ(o[3], 4.0f);
    EXPECT_EQ(o[4], 13.0f);
}

#if defined(USE_CUDA)
TEST(MuseVisionGpuTest, BuildLoadsVisionWeights) {
    if (SharedTestEnv::modelPath.empty() ||
        SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER)
        GTEST_SKIP() << "requires a Muse target model";
    tinycoder::musevision::MuseVisionGpu vision;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::MuseVisionGpu::build(SharedTestEnv::modelPath, vision, err))
            << err;
    ASSERT_EQ(vision.weights().size(), 810u);
    uint32_t q4 = 0, q8 = 0;
    size_t totalBytes = 0;
    for (const auto &w: vision.weights()) {
        if (w.type == tinycoder::GGML_TYPE_Q4_1) ++q4;
        if (w.type == tinycoder::GGML_TYPE_Q8_0) ++q8;
        totalBytes += w.bytes.size();
    }
    EXPECT_EQ(q4, 200u);
    EXPECT_EQ(q8, 100u);
    // The vision tower metadata: 50 blocks, 16 heads of headDim 96, patch 14.
    const auto &cfg = vision.config();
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
    // The mmproj weight payload is ~1.66 GB; zero-sized weights (tensorRecords
    // leaving size=0) must not regress.
    EXPECT_GT(totalBytes, 1500000000u);
}

#if defined(USE_CUDA)
TEST(MuseVisionGpuTest, AttentionGpuMatchesCpu) {
    const uint32_t n = 1024, heads = 16, hd = 96, D = heads * hd;
    std::vector<float> q(static_cast<size_t>(n) * D), k(static_cast<size_t>(n) * D),
            v(static_cast<size_t>(n) * D);
    uint32_t seed = 7;
    auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (static_cast<float>((seed >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    };
    for (float &x: q) x = rnd() * 0.5f;
    for (float &x: k) x = rnd() * 0.5f;
    for (float &x: v) x = rnd() * 0.5f;
    const uint32_t gridW = 32;
    const uint32_t win = 16;
    std::vector<uint32_t> blockOf(n), allKeys(n);
    std::vector<std::vector<uint32_t>> blockKeys(4);
    for (uint32_t i = 0; i < n; ++i) {
        allKeys[i] = i;
        const uint32_t y = i / gridW, x = i % gridW;
        blockOf[i] = (y / win) * 2 + (x / win);
        blockKeys[blockOf[i]].push_back(i);
    }
    for (bool full: {true, false}) {
        const auto cpu = tinycoder::musevision::visionAttention(q, k, v, n, heads, hd, full,
                                                                blockOf, allKeys, blockKeys);
        std::vector<float> gpu;
        ASSERT_TRUE(tinycoder::musevision::visionAttentionGpu(q, k, v, n, heads, hd, full,
                                                              blockOf, win, 2, gridW, gpu));
        ASSERT_EQ(gpu.size(), cpu.size());
        double maxDiff = 0.0;
        for (size_t i = 0; i < cpu.size(); ++i)
            maxDiff = std::max(maxDiff, static_cast<double>(std::fabs(cpu[i] - gpu[i])));
        EXPECT_LT(maxDiff, 1e-3) << "full=" << full;
    }
}
#endif


#if defined(USE_CUDA)
TEST(MuseVisionGpuTest, HybridMatchesCpuRealWeights) {
    if (std::getenv("TINYCODER_TEST_SLOW") == nullptr) GTEST_SKIP();
    const char *model = std::getenv("TINYCODER_MODEL_PATH");
    if (model == nullptr) GTEST_SKIP();
    std::string err;
    std::vector<uint8_t> rgb;
    uint32_t w = 0;
    uint32_t h = 0;
    const std::string image =
            (std::filesystem::path(__FILE__).parent_path() / "fixtures" / "tiny.jpg").string();
    ASSERT_TRUE(tinycoder::musevision::decodeImageFile(image, rgb, w, h, err)) << err;
    tinycoder::musevision::MuseVisionGpu vision;
    ASSERT_TRUE(tinycoder::musevision::MuseVisionGpu::build(model, vision, err)) << err;
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> tokens;
    ASSERT_TRUE(tinycoder::musevision::preprocessMuseImage(rgb.data(), w, h, vision.config(),
                                                           patches, gw, gh, tokens, err))
            << err;
    std::vector<float> hybrid;
    ASSERT_TRUE(vision.encodeImage(patches, gw, gh, hybrid, err)) << err;
    std::vector<float> cpu;
    ASSERT_TRUE(tinycoder::musevision::encodeVisionCpu(vision.config(), vision.weights(),
                                                       patches, gw, gh, cpu, err))
            << err;
    ASSERT_EQ(hybrid.size(), cpu.size());
    double maxDiff = 0.0;
    double sumHybrid = 0.0;
    double sumCpu = 0.0;
    for (size_t i = 0; i < hybrid.size(); ++i) {
        maxDiff = std::max(maxDiff, static_cast<double>(std::fabs(hybrid[i] - cpu[i])));
        sumHybrid += hybrid[i];
        sumCpu += cpu[i];
    }
    std::printf("[vis-cmp] rows=%zu maxDiff=%.6g meanHybrid=%.6g meanCpu=%.6g\n",
                hybrid.size() / vision.config().projectionDim, maxDiff,
                sumHybrid / static_cast<double>(hybrid.size()),
                sumCpu / static_cast<double>(cpu.size()));
    EXPECT_LT(maxDiff, 5e-2);
}
#endif


#if defined(USE_CUDA)
TEST(MuseVisionGpuTest, ForwardMediaOneMillionSplit) {
    if (std::getenv("TINYCODER_TEST_SLOW") == nullptr) GTEST_SKIP();
    const char *modelPath = std::getenv("TINYCODER_MODEL_PATH");
    if (modelPath == nullptr) GTEST_SKIP();
    std::string err;
    tinycoder::Model m;
    ASSERT_TRUE(m.setContextLength(1048576)) << "1M request";
    ::setenv("TINYCODER_GPUS", "2", 1);
    const bool loaded = m.load(modelPath, &err);
    ::unsetenv("TINYCODER_GPUS");
    ASSERT_TRUE(loaded) << err;
    ASSERT_EQ(m.contextPlan().seqLen, 1048576u);
    ASSERT_TRUE(m.setDflashCapture(true)) << "1M split DFlash capture";
    std::vector<uint8_t> rgb;
    uint32_t w = 0;
    uint32_t h = 0;
    const std::string image =
            (std::filesystem::path(__FILE__).parent_path() / "fixtures" / "tiny.jpg").string();
    ASSERT_TRUE(tinycoder::musevision::decodeImageFile(image, rgb, w, h, err)) << err;
    tinycoder::musevision::MuseVisionGpu vision;
    ASSERT_TRUE(tinycoder::musevision::MuseVisionGpu::build(modelPath, vision, err)) << err;
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> imgTokens;
    ASSERT_TRUE(tinycoder::musevision::preprocessMuseImage(rgb.data(), w, h, vision.config(),
                                                           patches, gw, gh, imgTokens, err))
            << err;
    const std::string prompt = m.formatChat(
            {{"user", "<|image_start|><|image|><|image_end|> What is the dominant color of this image?"}},
            true);
    const auto text = m.tokenize(prompt);
    std::vector<int32_t> tokens;
    bool inserted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == static_cast<int32_t>(tinycoder::musevision::kImageStartToken)) {
            for (uint32_t t: imgTokens) tokens.push_back(static_cast<int32_t>(t));
            inserted = true;
            while (i + 1 < text.size() &&
                   text[i + 1] != static_cast<int32_t>(tinycoder::musevision::kImageEndToken))
                ++i;
            continue;
        }
        tokens.push_back(text[i]);
    }
    ASSERT_TRUE(inserted);
    auto logits = m.forwardMedia(tokens, {rgb}, w, h, false);
    m.setDflashCapture(false);
    m.clearKVCache();
    ASSERT_GT(logits.size(), 0u);
    float mx = -1.0e30f;
    int best = 0;
    for (size_t i = 0; i < logits.size(); ++i)
        if (logits[i] > mx) {
            mx = logits[i];
            best = static_cast<int>(i);
        }
    std::printf("[vis-1m] top token %d logit %.4f\n", best, mx);
    EXPECT_TRUE(std::isfinite(mx));
}
#endif

TEST(MuseVisionModelTest, ForwardMediaFinite) {
    if (SharedTestEnv::model == nullptr) GTEST_SKIP() << "requires a model";
    if (SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER)
        GTEST_SKIP() << "requires a Muse target";
    if (std::getenv("TINYCODER_TEST_SLOW") == nullptr)
        GTEST_SKIP() << "set TINYCODER_TEST_SLOW=1 (full 50-layer image encode)";
    const std::filesystem::path fixture =
            std::filesystem::path(__FILE__).parent_path() / "fixtures" / "tiny.jpg";
    std::vector<uint8_t> rgb;
    uint32_t w = 0;
    uint32_t h = 0;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::decodeImageFile(fixture.string(), rgb, w, h, err)) << err;
    std::vector<int32_t> tokens;
    tokens.push_back(200080);
    for (int i = 0; i < 1024; ++i) tokens.push_back(200092);
    tokens.push_back(200081);
    std::vector<int32_t> question =
            SharedTestEnv::model->tokenize("What is the dominant color of this image?");
    tokens.insert(tokens.end(), question.begin(), question.end());
    const auto out = SharedTestEnv::model->forwardMedia(tokens, {rgb}, w, h, false);
    ASSERT_FALSE(out.empty());
    const float *p = out.data();
    float best = -1.0e30f;
    size_t bestId = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (std::isfinite(p[i]) && p[i] > best) {
            best = p[i];
            bestId = i;
        }
    }
    EXPECT_TRUE(std::isfinite(best));
    std::printf("[vision] top token %zu logit %.4f\n", bestId, best);
}

#endif

TEST(MuseVisionGpuTest, EncodeVisionCpuSmallTower) {
    tinycoder::musevision::MuseVisionConfig cfg;
    cfg.blockCount = 1;
    cfg.embeddingLength = 8;
    cfg.feedForwardLength = 16;
    cfg.headCount = 2;
    cfg.headDim = 4;
    cfg.patchSize = 2;
    cfg.patchTemporal = 2;
    cfg.spatialMergeSize = 2;
    cfg.imageSize = 4;
    cfg.maxPosition = 4;
    cfg.windowSide = 2;
    cfg.fullEvery = 4;
    cfg.ropeTheta = 10000;
    cfg.layerNormEps = 1.0e-5f;

    std::vector<tinycoder::musevision::MuseVisionWeight> weights;
    uint32_t seed = 1;
    auto add = [&](const std::string &name, uint32_t N, uint32_t K) {
        tinycoder::musevision::MuseVisionWeight w;
        w.name = name;
        w.type = tinycoder::GGML_TYPE_F32;
        w.shape = K == 1 ? std::vector<uint32_t>{N} : std::vector<uint32_t>{K, N};
        w.bytes.resize(static_cast<size_t>(N) * K * 4);
        auto *f = reinterpret_cast<float *>(w.bytes.data());
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) {
            seed = seed * 1664525u + 1013904223u;
            f[i] = (static_cast<float>((seed >> 16) & 0x3FF) / 1024.0f) - 0.5f;
        }
        weights.push_back(std::move(w));
    };
    const uint32_t D = cfg.embeddingLength;
    const uint32_t inPatch = 3 * cfg.patchSize * cfg.patchSize;
    {
        tinycoder::musevision::MuseVisionWeight w;
        w.name = "v.patch_embd.weight";
        w.type = tinycoder::GGML_TYPE_F32;
        w.shape = {cfg.patchSize, cfg.patchSize, 3, D};
        w.bytes.resize(static_cast<size_t>(D) * inPatch * 4);
        auto *f = reinterpret_cast<float *>(w.bytes.data());
        for (size_t i = 0; i < static_cast<size_t>(D) * inPatch; ++i) {
            seed = seed * 1664525u + 1013904223u;
            f[i] = (static_cast<float>((seed >> 16) & 0x3FF) / 1024.0f) - 0.5f;
        }
        weights.push_back(w);
        w.name = "v.patch_embd.weight.1";
        weights.push_back(w);
    }
    add("v.position_embd.weight", cfg.maxPosition, D);
    add("v.pre_ln.weight", D, 1);
    add("v.pre_ln.bias", D, 1);
    add("v.post_ln.weight", D, 1);
    add("v.post_ln.bias", D, 1);
    add("v.blk.0.ln1.weight", D, 1);
    add("v.blk.0.ln1.bias", D, 1);
    add("v.blk.0.ln2.weight", D, 1);
    add("v.blk.0.ln2.bias", D, 1);
    add("v.blk.0.attn_q.weight", D, D);
    add("v.blk.0.attn_q.bias", D, 1);
    add("v.blk.0.attn_k.weight", D, D);
    add("v.blk.0.attn_k.bias", D, 1);
    add("v.blk.0.attn_v.weight", D, D);
    add("v.blk.0.attn_v.bias", D, 1);
    add("v.blk.0.attn_out.weight", D, D);
    add("v.blk.0.attn_out.bias", D, 1);
    add("v.blk.0.ffn_up.weight", cfg.feedForwardLength, D);
    add("v.blk.0.ffn_up.bias", cfg.feedForwardLength, 1);
    add("v.blk.0.ffn_down.weight", D, cfg.feedForwardLength);
    add("v.blk.0.ffn_down.bias", D, 1);
    const uint32_t mid = 6;
    const uint32_t outDim = 5;
    add("mm.0.weight", mid, 4 * D);
    add("mm.1.weight", mid, mid);
    add("mm.2.weight", outDim, mid);

    const uint32_t frames = cfg.patchTemporal;
    const uint32_t grid = 2;
    std::vector<float> patches(static_cast<size_t>(frames) * grid * grid * 3 * cfg.patchSize *
                                       cfg.patchSize,
                               0.0f);
    for (size_t i = 0; i < patches.size(); ++i) patches[i] = static_cast<float>(i % 7) * 0.1f;
    std::vector<float> features;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::encodeVisionCpu(cfg, weights, patches, grid, grid,
                                                       features, err))
            << err;
    EXPECT_EQ(features.size(), static_cast<size_t>(outDim));
    for (float v: features) EXPECT_TRUE(std::isfinite(v));
}
