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
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "MuseVisionImage.hpp"
#include "SharedTestEnv.hpp"

namespace {
    tinycoder::musevision::MuseVisionConfig museVisionConfig() {
        tinycoder::musevision::MuseVisionConfig cfg;
        cfg.imageSize = 896;
        cfg.patchSize = 14;
        cfg.spatialMergeSize = 2;
        cfg.patchTemporal = 2;
        cfg.embeddingLength = 1536;
        cfg.projectionDim = 6656;
        return cfg;
    }

    std::filesystem::path writePpm(const std::string &name, uint32_t width, uint32_t height,
                                   const std::vector<uint8_t> &rgb) {
        const auto path = std::filesystem::temp_directory_path() / name;
        std::ofstream out(path, std::ios::binary);
        out << "P6\n"
            << width << " " << height << "\n255\n";
        out.write(reinterpret_cast<const char *>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
        return path;
    }
}// namespace

TEST(MuseVisionImageTest, DecodesPpmAndTokenLayout) {
    const uint32_t w = 3;
    const uint32_t h = 2;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>(i * 11);
    const auto path = writePpm("tinycoder-muse-view.ppm", w, h, rgb);
    std::vector<uint8_t> decoded;
    uint32_t dw = 0;
    uint32_t dh = 0;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::decodeImageFile(path.string(), decoded, dw, dh, err)) << err;
    std::filesystem::remove(path);
    EXPECT_EQ(dw, w);
    EXPECT_EQ(dh, h);
    EXPECT_EQ(decoded, rgb);

    const auto cfg = museVisionConfig();
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> tokens;
    ASSERT_TRUE(tinycoder::musevision::preprocessMuseImage(decoded.data(), dw, dh, cfg, patches,
                                                           gw, gh, tokens, err))
            << err;
    EXPECT_EQ(gw, 2u);
    EXPECT_EQ(gh, 2u);
    EXPECT_EQ(patches.size(), 2u * 2u * 2u * 3u * 14u * 14u);
    ASSERT_EQ(tokens.size(), 1u + 2u);
    EXPECT_EQ(tokens.front(), tinycoder::musevision::kImageStartToken);
    EXPECT_EQ(tokens.back(), tinycoder::musevision::kImageEndToken);
    for (size_t i = 1; i + 1 < tokens.size(); ++i) EXPECT_EQ(tokens[i], 200092u);
}

TEST(MuseVisionImageTest, NonSquareStretchTokens) {
    const uint32_t w = 100;
    const uint32_t h = 50;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3, 128);
    const auto cfg = museVisionConfig();
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> tokens;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::preprocessMuseImage(rgb.data(), w, h, cfg, patches, gw, gh,
                                                           tokens, err))
            << err;
    EXPECT_EQ(gw, 8u);
    EXPECT_EQ(gh, 4u);
    EXPECT_EQ(tokens.size(), 8u + 2u);
    double sum = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < patches.size(); i += 1000) {
        sum += patches[i];
        ++count;
    }
    EXPECT_NEAR(sum / static_cast<double>(count), (128.0 / 255.0 - 0.5) / 0.5, 0.01);
}

TEST(MuseVisionImageTest, DecodesPngFixture) {
    const std::filesystem::path fixture =
            std::filesystem::path(__FILE__).parent_path() / "fixtures" / "tiny.png";
    if (!std::filesystem::exists(fixture)) GTEST_SKIP() << "missing " << fixture;
    std::vector<uint8_t> rgb;
    uint32_t w = 0;
    uint32_t h = 0;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::decodeImageFile(fixture.string(), rgb, w, h, err)) << err;
    EXPECT_EQ(w, 16u);
    EXPECT_EQ(h, 16u);
    ASSERT_EQ(rgb.size(), 16u * 16u * 3u);
    EXPECT_EQ(rgb[0], 30u);
    EXPECT_EQ(rgb[1], 180u);
    EXPECT_EQ(rgb[2], 90u);
    for (size_t i = 0; i < rgb.size(); i += 3) {
        ASSERT_EQ(rgb[i], 30u) << "pixel " << i / 3;
        ASSERT_EQ(rgb[i + 1], 180u) << "pixel " << i / 3;
        ASSERT_EQ(rgb[i + 2], 90u) << "pixel " << i / 3;
    }
}

TEST(MuseVisionImageTest, DecodesJpegFixture) {
    const std::filesystem::path fixture =
            std::filesystem::path(__FILE__).parent_path() / "fixtures" / "tiny.jpg";
    if (!std::filesystem::exists(fixture)) GTEST_SKIP() << "missing " << fixture;
    std::vector<uint8_t> rgb;
    uint32_t w = 0;
    uint32_t h = 0;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::decodeImageFile(fixture.string(), rgb, w, h, err)) << err;
    EXPECT_EQ(w, 16u);
    EXPECT_EQ(h, 16u);
    ASSERT_EQ(rgb.size(), 16u * 16u * 3u);
    EXPECT_NEAR(rgb[0], 200.0, 20.0);
    EXPECT_NEAR(rgb[1], 100.0, 20.0);
    EXPECT_NEAR(rgb[2], 50.0, 20.0);
}


TEST(MuseVisionImageTest, VideoAspectGrid) {
    // 100x50 frames: cell 56 -> (npw,nph) = (2,1) -> target 112x56,
    // 2x2-pooled grid 4x2, merged 2 tokens per group.
    const uint32_t w = 100;
    const uint32_t h = 50;
    std::vector<std::vector<uint8_t>> frames;
    for (uint32_t f = 0; f < 4; ++f)
        frames.emplace_back(static_cast<size_t>(w) * h * 3, static_cast<uint8_t>(40 + f * 10));
    const auto cfg = museVisionConfig();
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> tokens;
    std::vector<std::string> stamps;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::preprocessMuseVideo(frames, w, h, cfg, patches, gw, gh,
                                                           tokens, stamps, err))
            << err;
    EXPECT_EQ(gw, 4u);
    EXPECT_EQ(gh, 2u);
    EXPECT_EQ(patches.size(), 2u * 2u * 2u * 4u * 3u * 14u * 14u);
    EXPECT_EQ(tokens.size(), 1u + 2u * 2u + 1u + 1u);
}

TEST(MuseVisionImageTest, VideoGroupsPoolAndTokens) {
    const uint32_t w = 56;
    const uint32_t h = 56;
    std::vector<std::vector<uint8_t>> frames;
    for (uint32_t f = 0; f < 6; ++f)
        frames.emplace_back(static_cast<size_t>(w) * h * 3, static_cast<uint8_t>(50 + f * 20));
    const auto cfg = museVisionConfig();
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> tokens;
    std::vector<std::string> stamps;
    std::string err;
    ASSERT_TRUE(tinycoder::musevision::preprocessMuseVideo(frames, w, h, cfg, patches, gw, gh,
                                                           tokens, stamps, err))
            << err;
    EXPECT_EQ(gw, 2u);
    EXPECT_EQ(gh, 2u);
    EXPECT_EQ(patches.size(), 3u * 2u * 2u * 2u * 3u * 14u * 14u);
    ASSERT_EQ(tokens.size(), 3u + 2u + 1u + 1u);
    EXPECT_EQ(tokens.front(), 200082u);
    EXPECT_EQ(tokens[1], 200091u);
    EXPECT_EQ(tokens[2], 200087u);
    EXPECT_EQ(tokens[5], 200091u);
    EXPECT_EQ(tokens.back(), 200083u);
    EXPECT_EQ(stamps.size(), 3u);
    EXPECT_EQ(stamps[0], std::string("Time: 0.0s"));
    EXPECT_EQ(stamps[1], std::string("Time: 1.0s"));
    EXPECT_EQ(stamps[2], std::string("Time: 2.0s"));
}
