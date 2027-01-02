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

// glm5_model_probe.cpp — drive the Model path (not the tool) for GLM-5.3-Flash.
//
// Loads through Model::load, which now builds the Glm5Engine, and generates
// through Model::generate.  This is the integration gate for the Model path:
// the reference tool path is tools/glm5_forward_probe.cpp.
//
//   tinycoder_glm5_model <checkpoint.gguf> "The capital of France is"

#include <cstdio>
#include <string>

#include "Model.hpp"

using namespace tinycoder;

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <checkpoint.gguf> <prompt>\n", argv[0]);
        return 2;
    }
    Model model;
    std::string err;
    if (!model.load(argv[1], &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 2;
    }
    InferenceParams params;
    params.maxTokens = 3;
    params.temperature = 0.0f;
    params.topK = 0;
    params.topP = 1.0f;
    params.repeatPenalty = 1.0f;
    std::fputs("generated=[", stdout);
    auto ids = model.generate(argv[2], params,
                              [](int32_t, const std::string &text) {
                                  std::fputs(text.c_str(), stdout);
                                  std::fflush(stdout);
                                  return true;
                              });
    std::fputs("]\nids:", stdout);
    for (auto id: ids) std::printf(" %d", id);
    std::printf("\n");
    return 0;
}
