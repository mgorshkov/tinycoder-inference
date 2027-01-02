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

// qwen4_load_probe.cpp
//
// Loader gate for the qwen4exp architecture (Qwen4-35B-A3B UD-IQ4_XS):
// loads the checkpoint through Model::load and reports the resolved config plus
// the binding outcome.  It deliberately runs NO forward pass -- the loader
// milestone is "912 of 912 tensors bound, 0 missing, 0 shape mismatches", and
// a forward that has not been implemented yet would turn this gate into a
// segfault that says nothing about the binding.
//
// Build: `cmake --build build --target qwen4_load_probe` (the target links
// tinycoder_core and inherits its -D defines; compiling this file by hand
// without -DUSE_CUDA changes Model's layout and corrupts the stack after a
// successful load).
//
// Run:
//   TINYCODER_GPU=0 TINYCODER_HOST_F16=0 build/qwen4_load_probe <part-1.gguf>
// (part 1 of the split, i.e. ...-00001-of-00002.gguf)
//
// Exit 0 only when Model::load succeeds AND the resolved geometry is the one
// the checkpoint declares (41 blocks / 2048 hidden / 256 experts).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

#include "Model.hpp"

using namespace tinycoder;

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [--expect-missing]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];

    Model model;
    std::string error;
    const auto t0 = std::chrono::steady_clock::now();
    const bool loaded = model.load(path, &error);
    const double sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();

    if (!loaded) {
        std::printf("[qwen4] load FAILED after %.1f s: %s\n", sec,
                    error.empty() ? "(no error message)" : error.c_str());
        return 1;
    }

    const ModelConfig &cfg = model.config();
    std::printf("[qwen4] load OK in %.1f s\n", sec);
    std::printf("[qwen4] arch=%s blocks=%u hidden=%u heads=%u/%u "
                "key=%u value=%u experts=%u top=%u expertFF=%u\n",
                cfg.architecture.c_str(), cfg.numLayers, cfg.hiddenSize,
                cfg.numAttentionHeads, cfg.numKVHeads, cfg.attentionKeyLength,
                cfg.attentionValueLength, cfg.expertCount, cfg.expertUsedCount,
                cfg.expertFeedForwardLength);
    std::printf("[qwen4] recurrent mask=%zu pool ratios=%zu hc=%u/%u PLE layer=%u\n",
                cfg.qwen4RecurrentLayers.size(), cfg.qwen4CompressRatios.size(),
                cfg.hcCount, cfg.hcLowRank, cfg.pleLayer);
    std::printf("[qwen4] ssm gdn: inner=%u state=%u conv=%u groups=%u rank=%u\n",
                cfg.ssmInnerSize, cfg.ssmStateSize, cfg.ssmConvKernel,
                cfg.ssmGroupCount, cfg.ssmTimeStepRank);
    std::printf("[qwen4] vocab=%u PLE eos=%u PLE image=%u\n", cfg.vocabSize,
                cfg.pleEosTokenId, cfg.pleImageTokenId);

    // Geometry the checkpoint declares.  A wrong value here means the metadata
    // parse silently kept a default (the failure mode that reported a 41-block
    // model as "28 layers, 1536 hidden"), so it is a gate, not a print.
    bool ok = true;
    auto expect = [&](const char *what, uint64_t got, uint64_t want) {
        if (got != want) {
            std::printf("[qwen4] MISMATCH %s: got %llu, expected %llu\n", what,
                        static_cast<unsigned long long>(got),
                        static_cast<unsigned long long>(want));
            ok = false;
        }
    };
    expect("blocks", cfg.numLayers, 41);
    expect("hidden", cfg.hiddenSize, 2048);
    expect("heads", cfg.numAttentionHeads, 16);
    expect("kv heads", cfg.numKVHeads, 2);
    expect("key length", cfg.attentionKeyLength, 256);
    expect("value length", cfg.attentionValueLength, 256);
    expect("experts", cfg.expertCount, 256);
    expect("top-k", cfg.expertUsedCount, 8);
    expect("expert FFN", cfg.expertFeedForwardLength, 512);
    expect("recurrent mask entries", cfg.qwen4RecurrentLayers.size(), 41);
    expect("pool ratio entries", cfg.qwen4CompressRatios.size(), 41);
    expect("hc streams", cfg.hcCount, 4);
    expect("hc low rank", cfg.hcLowRank, 256);
    expect("PLE layer", cfg.pleLayer, 1);
    expect("PLE width", cfg.perLayerInputDim, 128);

    std::printf("[qwen4] %s\n", ok ? "PASS: loader binds the qwen4exp checkpoint"
                                   : "FAIL: geometry mismatch");
    return ok ? 0 : 1;
}
