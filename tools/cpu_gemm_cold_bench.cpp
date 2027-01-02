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

// Cold GEMM harness for the kernel project: evicts the weight stream between
// reps OUTSIDE the timed call, so the number describes streaming weights (what
// the model does) instead of a hot-L3 loop (what misled the x8/tiled work).
//
//   cpu_gemm_cold_bench --model <gguf> [--reps 5] [--threads 36] [--evict-mb 256]

#include "GGUFLoader.hpp"
#include "ModelInternal.hpp"
#include "SIMDMatMulVecInternal.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

    struct Opt {
        std::string model;
        uint32_t reps = 5;
        uint32_t threads = 36;
        uint32_t evictMb = 256;
    };

    const tinycoder::TensorInfo *find(const tinycoder::GGUFLoader &l,
                                      const std::string &name) {
        for (const auto &r: l.tensorRecords()) {
            if (r.name == name) return &r;
        }
        return nullptr;
    }

    double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    std::vector<uint8_t> flushBuf;

    void evict() {
        volatile uint64_t sink = 0;
        for (size_t i = 0; i < flushBuf.size(); i += 64) sink += flushBuf[i];
    }

    template<typename F>
    std::vector<double> timeIt(const Opt &opt, F &&f) {
        std::vector<double> ms;
        for (uint32_t r = 0; r < opt.reps; ++r) {
            evict();
            const auto t0 = std::chrono::steady_clock::now();
            f();
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        return ms;
    }

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    Opt opt;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            opt.model = argv[++i];
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            opt.reps = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            opt.threads = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--evict-mb") == 0 && i + 1 < argc) {
            opt.evictMb = static_cast<uint32_t>(std::atoi(argv[++i]));
        }
    }
    if (opt.model.empty()) {
        std::fprintf(stderr,
                     "usage: cpu_gemm_cold_bench --model <gguf> [--reps 5] "
                     "[--threads 36] [--evict-mb 256]\n");
        return 2;
    }
    tinycoder::ThreadPool::current().initialize(opt.threads);
    tinycoder::GGUFLoader loader;
    if (!loader.load(opt.model)) return 2;
    flushBuf.assign(static_cast<size_t>(opt.evictMb) << 20, 1);

    const uint32_t seq = 16;
    const char *names[] = {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight",
                           "blk.0.attn_q.weight"};
    for (const char *nm: names) {
        const auto *info = find(loader, nm);
        if (info == nullptr) continue;
        const uint32_t cols = info->shape[0], rows = info->shape[1];
        const uint8_t *W = loader.getTensor(nm);
        std::vector<float> X(static_cast<size_t>(seq) * cols);
        for (size_t i = 0; i < X.size(); ++i) {
            X[i] = 0.01f * std::sin(static_cast<float>((i * 7) % 97));
        }
        std::vector<float> out(static_cast<size_t>(seq) * rows);
        const double macs = static_cast<double>(rows) * cols * seq;

        auto tile = timeIt(opt, [&] {
            tinycoder::detail::quantizedMatMulVecBatchSIMD(
                    info->type, W, X.data(), seq, rows, cols, out.data());
        });
        std::printf("%-24s type=%2u %5ux%-5u tile    cold %7.3f ms  %6.1f GMAC/s\n",
                    nm, info->type, rows, cols, median(tile),
                    macs / 1e6 / median(tile));

        if (info->type == tinycoder::GGML_TYPE_Q4_K && rows % 8 == 0 &&
            cols % 256 == 0) {
            const auto x8 = tinycoder::repackQ4Kx8(W, rows, cols);
            std::vector<float> out8(out.size());
            auto t8 = timeIt(opt, [&] {
                tinycoder::simd::matMulVecBatchQ4K_X8i_SIMD(
                        x8.data(), X.data(), seq, rows, cols, out8.data());
            });
            double md = 0.0;
            for (size_t i = 0; i < out.size(); ++i) {
                md = std::max(md, static_cast<double>(std::fabs(out[i] - out8[i])));
            }
            std::printf("%-24s type=%2u %5ux%-5u x8      cold %7.3f ms  %6.1f GMAC/s  maxAbs %.2e\n",
                        nm, info->type, rows, cols, median(t8), macs / 1e6 / median(t8), md);
        }
    }
    return 0;
}
