/*
 ⚡ TinyCoder AI

 Copyright (c) 2026 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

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

// muse_vision_probe: decode an image, splice the Muse image tokens into the
// chat prompt, run the media prefill, then greedily decode a few tokens.
//
//   muse_vision_probe <model> <image> "<question>" [max_tokens]

#include "Model.hpp"
#include "ModelConfig.hpp"
#include "MuseVisionImage.hpp"
#include "gpu/MuseVisionGpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model> <image> <question> [max_tokens]\n", argv[0]);
        return 2;
    }
    const std::string modelPath = argv[1];
    const std::string imagePath = argv[2];
    const std::string question = argv[3];
    const int maxTokens = argc > 4 ? std::atoi(argv[4]) : 32;
    std::string err;

    std::vector<uint8_t> rgb;
    uint32_t w = 0;
    uint32_t h = 0;
    if (!tinycoder::musevision::decodeImageFile(imagePath, rgb, w, h, err)) {
        std::fprintf(stderr, "image decode failed: %s\n", err.c_str());
        return 1;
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
    if (!tinycoder::musevision::preprocessMuseImage(rgb.data(), w, h, cfg, patches, gw, gh,
                                                    imgTokens, err)) {
        std::fprintf(stderr, "image preprocess failed: %s\n", err.c_str());
        return 1;
    }
    tinycoder::Model model;
    if (!model.load(modelPath, &err)) {
        std::fprintf(stderr, "model load failed: %s\n", err.c_str());
        return 1;
    }
    const std::string prompt = model.formatChat(
            {{"user", "<|image_start|><|image|><|image_end|> " + question}}, true);
    const auto tokens = model.tokenize(prompt);
    std::vector<int32_t> out;
    out.reserve(tokens.size() + imgTokens.size());
    bool inserted = false;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == static_cast<int32_t>(tinycoder::musevision::kImageStartToken)) {
            for (uint32_t t: imgTokens) out.push_back(static_cast<int32_t>(t));
            inserted = true;
            while (i + 1 < tokens.size() &&
                   tokens[i + 1] != static_cast<int32_t>(tinycoder::musevision::kImageEndToken))
                ++i;
            continue;
        }
        out.push_back(tokens[i]);
    }
    if (!inserted) {
        std::fprintf(stderr, "image token markers missing from the tokenized prompt\n");
        return 1;
    }
    auto logits = model.forwardMedia(out, {rgb}, w, h, false);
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
