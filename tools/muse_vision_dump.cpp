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

// muse_vision_dump: write the Muse vision features for a raw RGB buffer.
//
//   muse_vision_dump <model> <rgb.bin> <out.f32> [cpu]
//
// rgb.bin is int32 width, int32 height, then RGB bytes. The output is int32
// embd, int32 rows, then floats (row-major). Used to compare against the
// llama.cpp reference embeddings.

#include "MuseVisionCpuOps.hpp"
#include "MuseVisionImage.hpp"
#include "gpu/MuseVisionGpu.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model> <rgb.bin> <out.f32> [cpu]\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[2], std::ios::binary);
    int32_t w = 0;
    int32_t h = 0;
    in.read(reinterpret_cast<char *>(&w), 4);
    in.read(reinterpret_cast<char *>(&h), 4);
    if (w <= 0 || h <= 0) {
        std::fprintf(stderr, "bad rgb header\n");
        return 1;
    }
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    in.read(reinterpret_cast<char *>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    if (!in) {
        std::fprintf(stderr, "short rgb\n");
        return 1;
    }
    std::string err;
    tinycoder::musevision::MuseVisionGpu vision;
    if (!tinycoder::musevision::MuseVisionGpu::build(argv[1], vision, err)) {
        std::fprintf(stderr, "vision build failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> patches;
    uint32_t gw = 0;
    uint32_t gh = 0;
    std::vector<uint32_t> tokens;
    if (!tinycoder::musevision::preprocessMuseImage(rgb.data(), static_cast<uint32_t>(w),
                                                    static_cast<uint32_t>(h), vision.config(),
                                                    patches, gw, gh, tokens, err)) {
        std::fprintf(stderr, "preprocess failed: %s\n", err.c_str());
        return 1;
    }
    const bool cpu = argc > 4 && std::string(argv[4]) == "cpu";
    std::vector<float> feats;
    const bool ok = cpu ? tinycoder::musevision::encodeVisionCpu(vision.config(),
                                                                 vision.weights(), patches, gw,
                                                                 gh, feats, err)
                        : vision.encodeImage(patches, gw, gh, feats, err);
    if (!ok) {
        std::fprintf(stderr, "encode failed: %s\n", err.c_str());
        return 1;
    }
    std::FILE *out = std::fopen(argv[3], "wb");
    const int32_t dim = static_cast<int32_t>(vision.config().projectionDim);
    const int32_t rows = static_cast<int32_t>(feats.size() / dim);
    std::fwrite(&dim, 4, 1, out);
    std::fwrite(&rows, 4, 1, out);
    std::fwrite(feats.data(), sizeof(float), feats.size(), out);
    std::fclose(out);
    std::printf("rows %d dim %d grid %ux%u\n", rows, dim, gw, gh);
    return 0;
}
