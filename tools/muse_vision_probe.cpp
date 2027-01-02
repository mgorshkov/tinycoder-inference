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
#include "TinyCoderVersion.hpp"

// muse_vision_probe: decode an image, splice the Muse image tokens into the
// chat prompt, run the media prefill, then greedily decode a few tokens.
//
//   muse_vision_probe <model> <image> "<question>" [max_tokens]

#include "Model.hpp"
#include "ModelConfig.hpp"
#include "MuseVisionImage.hpp"
#include "gpu/MuseVisionGpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    bool raw = false;
    int argBase = 1;
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s [--raw] [--video] <model> <image> <question> [max_tokens]\n",
                     argv[0]);
        return 2;
    }
    if (std::string(argv[argBase]) == "--raw") {
        raw = true;
        ++argBase;
    }
    const bool video = argc > argBase && std::string(argv[argBase]) == "--video";
    if (video) ++argBase;
    const std::string modelPath = argv[argBase];
    const std::string imagePath = argv[argBase + 1];
    const std::string question = argv[argBase + 2];
    const int maxTokens = argc > argBase + 3 ? std::atoi(argv[argBase + 3]) : 32;
    std::string err;

    std::vector<uint8_t> rgb;
    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<std::vector<uint8_t>> frames;
    if (video) {
        std::vector<std::string> paths;
        for (const auto &e: std::filesystem::directory_iterator(imagePath))
            if (e.is_regular_file()) paths.push_back(e.path().string());
        std::sort(paths.begin(), paths.end());
        for (const auto &p: paths) {
            std::vector<uint8_t> f;
            uint32_t fw = 0, fh = 0;
            if (tinycoder::musevision::decodeImageFile(p, f, fw, fh, err)) {
                if (w == 0) w = fw, h = fh;
                if (fw == w && fh == h) frames.push_back(std::move(f));
            }
        }
        if (frames.empty()) {
            std::fprintf(stderr, "video: no decodable frames in %s\n", imagePath.c_str());
            return 1;
        }
    } else {
        if (!tinycoder::musevision::decodeImageFile(imagePath, rgb, w, h, err)) {
            std::fprintf(stderr, "image decode failed: %s\n", err.c_str());
            return 1;
        }
    }
    tinycoder::musevision::MuseVisionGpu vision;
    if (!tinycoder::musevision::MuseVisionGpu::build(modelPath, vision, err)) {
        std::fprintf(stderr, "vision build failed: %s\n", err.c_str());
        return 1;
    }
    const auto &cfg = vision.config();
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> imgTokens;
    std::vector<std::string> stamps;
    if (video) {
        std::vector<uint32_t> vidTokens;
        if (!tinycoder::musevision::preprocessMuseVideo(frames, w, h, cfg, patches, gw, gh,
                                                        vidTokens, stamps, err)) {
            std::fprintf(stderr, "video preprocess failed: %s\n", err.c_str());
            return 1;
        }
    } else if (!tinycoder::musevision::preprocessMuseImage(rgb.data(), w, h, cfg, patches, gw,
                                                           gh, imgTokens, err)) {
        std::fprintf(stderr, "image preprocess failed: %s\n", err.c_str());
        return 1;
    }
    tinycoder::Model model;
    if (!model.load(modelPath, &err)) {
        std::fprintf(stderr, "model load failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> out;
    if (video) {
        // The reference wraps the video in <|vid_start|>...<|vid_end|>, with
        // "Time: X.Xs" before each group and <|vid_frame_separator|> between
        // groups (no image markers around individual frames).
        const uint32_t mergedPerGroup =
                (gw / std::max(1u, cfg.spatialMergeSize)) *
                (gh / std::max(1u, cfg.spatialMergeSize));
        const auto videoTokens = model.tokenize("<|vid_start|>");
        const auto videoTok = model.tokenize("<|video|>");
        const auto sepTokens = model.tokenize("<|vid_frame_separator|>");
        const auto endTokens = model.tokenize("<|vid_end|>");
        out.insert(out.end(), videoTokens.begin(), videoTokens.end());
        for (size_t g = 0; g < stamps.size(); ++g) {
            if (g != 0) out.insert(out.end(), sepTokens.begin(), sepTokens.end());
            const auto ts = model.tokenize(stamps[g]);
            out.insert(out.end(), ts.begin(), ts.end());
            for (uint32_t i = 0; i < mergedPerGroup; ++i)
                out.insert(out.end(), videoTok.begin(), videoTok.end());
        }
        out.insert(out.end(), endTokens.begin(), endTokens.end());
        const auto tail = model.tokenize(" " + question);
        out.insert(out.end(), tail.begin(), tail.end());
    } else {
        const std::string prompt = raw ? ("<|image_start|><|image|><|image_end|> " + question)
                                       : model.formatChat(
                                                 {{"user", "<|image_start|><|image|><|image_end|> " +
                                                                   question}},
                                                 true);
        const auto tokens = model.tokenize(prompt);
        out.reserve(tokens.size() + imgTokens.size());
        bool inserted = false;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == static_cast<int32_t>(tinycoder::musevision::kImageStartToken)) {
                for (uint32_t t: imgTokens) out.push_back(static_cast<int32_t>(t));
                inserted = true;
                while (i + 1 < tokens.size() &&
                       tokens[i + 1] !=
                               static_cast<int32_t>(tinycoder::musevision::kImageEndToken))
                    ++i;
                continue;
            }
            out.push_back(tokens[i]);
        }
        if (!inserted) {
            std::fprintf(stderr, "image token markers missing from the tokenized prompt\n");
            return 1;
        }
    }
    auto logits = video ? model.forwardVideo(out, frames, w, h, false)
                        : model.forwardMedia(out, {rgb}, w, h, false);
    if (logits.size() == 0) {
        std::fprintf(stderr, "media forward failed\n");
        return 1;
    }
    tinycoder::InferenceParams params;
    params.maxTokens = maxTokens;
    params.temperature = 0.0f;
    int32_t tok = model.sampleToken(logits, params);
    for (int i = 0; i < maxTokens; ++i) {
        const std::string piece = model.detokenize({tok});
        std::printf("%s", piece.c_str());
        std::fflush(stdout);
        if (model.isEogToken(tok)) break;
        logits = model.forward({tok}, false);
        if (logits.size() == 0) break;
        tok = model.sampleToken(logits, params);
    }
    std::printf("\n");
    return 0;
}
