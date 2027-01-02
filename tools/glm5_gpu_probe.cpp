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

// glm5_gpu_probe.cpp -- parity + timing gate for the GLM-5.3-Flash CUDA backend.
//
// Runs the same token list through the verified CPU reference (Glm5Engine, the
// path tools/glm5_forward_probe.cpp established) and through the CUDA backend
// (glm5gpu::Engine), then reports both top-5 lists, the max |dlogit| and the
// gate (identical top-5 order, max |dlogit| < --tol, default 1e-3).
//
// It also runs the host-resident expert streaming path (TINYCODER_GLM_STREAM=1)
// on the same tokens and compares it with the resident GPU store.  Streaming
// copies the router's top-k experts into a per-layer device cache and then
// runs the same expert GEMV with the cache slot as the expert index, so the
// streamed logits must be bit-identical to the resident ones; that exactness,
// plus the CPU parity band, is the gate.  --stream-cache N picks the per-layer
// cache capacity (default 1, i.e. smaller than the top-k, to force eviction).
//
// It also proves the TINYCODER_GLM_CUDA=1 wiring: a second Glm5Engine is built
// with the flag set and its logits must equal the direct GPU engine's bit for
// bit.  A GPU load failure is fatal, never a silent CPU fallback.
//
//   tinycoder_glm5_gpu /tmp/tiny-glm5.gguf --tokens 3,4,5
//   tinycoder_glm5_gpu /tmp/tiny-glm5-sparse.gguf --tokens 3,4,5,6,7,8,9,10
//   tinycoder_glm5_gpu /tmp/tiny-glm5-r4.gguf --tokens 3,4,5 --timing-tokens 40
//   tinycoder_glm5_gpu /tmp/r4-Q4_K_M.gguf --stream-cache 1 --tol 0.2
//
// The 101.8 GB UD-IQ2_XXS checkpoint does not fit one 11 GB card; this tool
// only ever runs checkpoints that fit.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "GGUFLoader.hpp"
#include "Glm5Engine.hpp"
#include "Glm5Gpu.hpp"

using namespace tinycoder;

namespace {

    std::vector<int> parseTokens(const char *s) {
        std::vector<int> out;
        const char *p = s;
        while (*p) {
            char *end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;
            out.push_back(static_cast<int>(v));
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
        return out;
    }

    std::vector<int> top5(const std::vector<float> &logits) {
        std::vector<int> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        idx.resize(5);
        return idx;
    }

    void printTop5(const char *tag, const std::vector<float> &logits) {
        const std::vector<int> t = top5(logits);
        std::printf("%s top5:", tag);
        for (int i: t) std::printf(" %d(%.6f)", i, logits[i]);
        std::printf("\n");
    }

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> [--tokens 3,4,5] [--tol 1e-3] "
                     "[--timing-tokens N] [--stream-cache N] [--no-stream] "
                     "[--stream-only] [--no-timing] [--no-cpu]\n",
                     argv[0]);
        return 2;
    }
    std::vector<int> tokens{3, 4, 5};
    double tol = 1e-3;
    int timingTokens = 64;
    int streamCache = 1;
    bool doStream = true;
    bool streamOnly = false;
    bool doTiming = true;
    bool doCpu = true;
    const char *dumpGpu = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens = parseTokens(argv[++i]);
        } else if (std::strcmp(argv[i], "--tol") == 0 && i + 1 < argc) {
            tol = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--timing-tokens") == 0 && i + 1 < argc) {
            timingTokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--stream-cache") == 0 && i + 1 < argc) {
            streamCache = std::atoi(argv[++i]);
            if (streamCache < 0) streamCache = 0;
        } else if (std::strcmp(argv[i], "--no-stream") == 0) {
            doStream = false;
        } else if (std::strcmp(argv[i], "--stream-only") == 0) {
            // Skip the resident GPU store, so a checkpoint that only fits as a
            // streamed model can still be gated (against the CPU reference).
            streamOnly = true;
        } else if (std::strcmp(argv[i], "--no-timing") == 0) {
            doTiming = false;
        } else if (std::strcmp(argv[i], "--no-cpu") == 0) {
            doCpu = false;
        } else if (std::strcmp(argv[i], "--dump-gpu") == 0 && i + 1 < argc) {
            dumpGpu = argv[++i];
        } else {
            std::fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (tokens.empty()) {
        std::fprintf(stderr, "empty token list\n");
        return 2;
    }

    GGUFLoader loader;
    if (!loader.load(argv[1])) {
        std::fprintf(stderr, "failed to load %s\n", argv[1]);
        return 2;
    }
    const ModelConfig &cfg = loader.config();
    std::printf("model %s: %u layers, hidden %u, heads %u, vocab %u, maxSeqLen %u\n",
                argv[1], cfg.numLayers, cfg.hiddenSize, cfg.numAttentionHeads,
                cfg.vocabSize, cfg.maxSeqLen);

    if (!glm5gpu::available()) {
        std::fprintf(stderr, "no CUDA device / kernels not compiled in\n");
        return 2;
    }

    // ---- CUDA backend (direct API) ----
    std::unique_ptr<glm5gpu::Engine> gpu;
    std::string err;
    std::vector<float> logitsGpu, logitsCpu;
    if (!streamOnly) {
        gpu = std::make_unique<glm5gpu::Engine>();
        if (!gpu->load(loader, cfg, &err)) {
            std::fprintf(stderr, "GPU load failed: %s\n", err.c_str());
            return 2;
        }
        std::printf("gpu: %.1f MB weights, %.1f MB state/scratch\n",
                    static_cast<double>(gpu->weightBytes()) / (1024.0 * 1024.0),
                    static_cast<double>(gpu->stateBytes()) / (1024.0 * 1024.0));

        const auto t0 = std::chrono::steady_clock::now();
        if (!gpu->forward(tokens, &logitsGpu)) {
            std::fprintf(stderr, "GPU forward failed\n");
            return 2;
        }
        const auto t1 = std::chrono::steady_clock::now();
        printTop5("gpu", logitsGpu);
        std::printf("gpu prompt (%zu tokens): %.1f ms\n", tokens.size(),
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (dumpGpu) {
            // Same format as tools/glm5_forward_probe.cpp's stdout, so the two
            // can be diffed directly (the probe is the llama-verified
            // reference).
            if (FILE *f = std::fopen(dumpGpu, "w")) {
                std::fprintf(f, "logits %zu\n", logitsGpu.size());
                for (size_t i = 0; i < logitsGpu.size(); ++i)
                    std::fprintf(f, "%zu %.9g\n", i, logitsGpu[i]);
                std::fclose(f);
                std::printf("gpu logits written to %s\n", dumpGpu);
            }
        }
    } else {
        std::printf("stream-only: resident GPU store not loaded\n");
    }

    int failures = 0;

    // ---- CPU reference ----
    if (doCpu) {
        Glm5Engine cpu;
        if (!cpu.load(loader, cfg, &err)) {
            std::fprintf(stderr, "CPU load failed: %s\n", err.c_str());
            return 2;
        }
        if (!cpu.forward(tokens, &logitsCpu)) {
            std::fprintf(stderr, "CPU forward failed\n");
            return 2;
        }
        printTop5("cpu", logitsCpu);
        if (!logitsGpu.empty() && logitsCpu.size() != logitsGpu.size()) {
            std::fprintf(stderr, "FAIL: logits size %zu vs %zu\n", logitsCpu.size(),
                         logitsGpu.size());
            return 1;
        }
        if (!logitsGpu.empty()) {
            double maxAbs = 0.0;
            int at = -1;
            for (size_t i = 0; i < logitsCpu.size(); ++i) {
                const double d = std::fabs(static_cast<double>(logitsCpu[i]) -
                                           static_cast<double>(logitsGpu[i]));
                if (d > maxAbs) {
                    maxAbs = d;
                    at = static_cast<int>(i);
                }
            }
            const std::vector<int> tc = top5(logitsCpu);
            const std::vector<int> tg = top5(logitsGpu);
            const bool sameOrder = tc == tg;
            std::printf("max |dlogit| = %.9g (token %d: cpu %.9g gpu %.9g)\n", maxAbs,
                        at, at >= 0 ? logitsCpu[at] : 0.0f,
                        at >= 0 ? logitsGpu[at] : 0.0f);
            std::printf("top5 order %s\n", sameOrder ? "IDENTICAL" : "DIFFERENT");
            if (!sameOrder || !(maxAbs < tol)) {
                std::fprintf(stderr,
                             "FAIL: parity gate (sameOrder=%d maxAbs=%.3g tol=%.3g)\n",
                             sameOrder ? 1 : 0, maxAbs, tol);
                ++failures;
            } else {
                std::printf(
                        "PASS: parity gate (top-5 identical, max |dlogit| %.3g < %.3g)\n",
                        maxAbs, tol);
            }
        }
    }

    // ---- host-resident expert streaming vs the resident GPU store ----
    // TINYCODER_GLM_STREAM=1 leaves the routed expert matrices in the host
    // GGUF mmap and copies only the router's top-k into a per-layer device
    // cache; the device then runs the same expert GEMV with the cache slot as
    // the expert index.  Same bytes, same kernel, same order, so the gate here
    // is bit-identical logits, not merely the same top-5.
    if (doStream) {
        char cacheStr[32];
        std::snprintf(cacheStr, sizeof(cacheStr), "%d", streamCache);
        setenv("TINYCODER_GLM_STREAM", "1", 1);
        setenv("TINYCODER_GLM_EXPERT_CACHE", cacheStr, 1);
        glm5gpu::Engine sgpu;
        std::string serr;
        const bool loaded = sgpu.load(loader, cfg, &serr);
        unsetenv("TINYCODER_GLM_STREAM");
        unsetenv("TINYCODER_GLM_EXPERT_CACHE");

        if (!loaded) {
            std::printf("stream: load refused: %s\n", serr.c_str());
            std::fprintf(stderr, "FAIL: streamed expert load failed\n");
            ++failures;
        } else if (!sgpu.streamingExperts()) {
            std::printf("stream: this model has no routed experts; nothing to stream\n");
        } else {
            std::printf("stream(cache=%d): %.1f MB weights, %.1f MB expert cache, "
                        "%.1f MB state/scratch\n",
                        streamCache,
                        static_cast<double>(sgpu.weightBytes()) / (1024.0 * 1024.0),
                        static_cast<double>(sgpu.cacheBytes()) / (1024.0 * 1024.0),
                        static_cast<double>(sgpu.stateBytes()) / (1024.0 * 1024.0));
            std::vector<float> logitsStream;
            if (!sgpu.forward(tokens, &logitsStream)) {
                std::fprintf(stderr, "FAIL: streamed GPU forward failed\n");
                ++failures;
            } else if (!logitsGpu.empty() &&
                       logitsStream.size() != logitsGpu.size()) {
                std::fprintf(stderr, "FAIL: streamed logits size %zu vs %zu\n",
                             logitsStream.size(), logitsGpu.size());
                ++failures;
            } else {
                printTop5("stream", logitsStream);
                std::printf("stream: %llu expert loads, %zu bytes over %zu tokens "
                            "= %zu B/token\n",
                            static_cast<unsigned long long>(sgpu.expertCopies()),
                            sgpu.bytesCopied(), tokens.size(),
                            sgpu.bytesCopied() / tokens.size());
                if (!logitsGpu.empty()) {
                    double maxAbs = 0.0;
                    for (size_t i = 0; i < logitsGpu.size(); ++i)
                        maxAbs = std::max(
                                maxAbs,
                                std::fabs(static_cast<double>(logitsGpu[i]) -
                                          static_cast<double>(logitsStream[i])));
                    const bool sameOrder = top5(logitsGpu) == top5(logitsStream);
                    std::printf("stream vs resident: max |dlogit| = %.9g, top5 %s\n",
                                maxAbs, sameOrder ? "IDENTICAL" : "DIFFERENT");
                    if (!sameOrder || maxAbs > 0.0) {
                        std::fprintf(stderr,
                                     "FAIL: streamed path differs from the resident "
                                     "store (sameOrder=%d maxAbs=%.3g)\n",
                                     sameOrder ? 1 : 0, maxAbs);
                        ++failures;
                    } else {
                        std::printf("PASS: streamed path is bit-identical to the "
                                    "resident store\n");
                    }
                }
                if (doCpu && logitsCpu.size() == logitsStream.size()) {
                    double maxAbsCpu = 0.0;
                    for (size_t i = 0; i < logitsCpu.size(); ++i)
                        maxAbsCpu = std::max(
                                maxAbsCpu,
                                std::fabs(static_cast<double>(logitsCpu[i]) -
                                          static_cast<double>(logitsStream[i])));
                    const bool sameOrderCpu = top5(logitsCpu) == top5(logitsStream);
                    std::printf("stream vs cpu: max |dlogit| = %.6g, top5 %s\n",
                                maxAbsCpu, sameOrderCpu ? "IDENTICAL" : "DIFFERENT");
                    if (!sameOrderCpu || !(maxAbsCpu < tol)) {
                        std::fprintf(stderr,
                                     "FAIL: streamed path vs CPU (sameOrder=%d "
                                     "maxAbs=%.3g tol=%.3g)\n",
                                     sameOrderCpu ? 1 : 0, maxAbsCpu, tol);
                        ++failures;
                    } else {
                        std::printf("PASS: streamed path within the CPU parity band "
                                    "(max |dlogit| %.3g < %.3g)\n",
                                    maxAbsCpu, tol);
                    }
                }
            }

            // Bytes/token and tok/s on the same one-token-per-call stream the
            // resident timing uses.  reset() clears the cache map, so the
            // warm-up repopulates it; the counters are cumulative since load.
            if (doTiming) {
                const uint32_t limit = cfg.maxSeqLen ? cfg.maxSeqLen : 128u;
                int n = timingTokens;
                if (n > static_cast<int>(limit)) n = static_cast<int>(limit);
                if (n < 8) n = 8;
                const std::vector<int32_t> stream(tokens.begin(), tokens.end());
                sgpu.reset();
                for (int i = 0; i < 2; ++i)
                    sgpu.forward({stream[i % stream.size()]}, nullptr);
                sgpu.reset();
                const size_t bytes0 = sgpu.bytesCopied();
                const uint64_t copies0 = sgpu.expertCopies();
                const double stage0 = sgpu.stageMillis();
                const double dma0 = sgpu.copyMillis();
                const auto a = std::chrono::steady_clock::now();
                bool ok = true;
                for (int i = 0; i < n; ++i) {
                    if (!sgpu.forward({stream[i % stream.size()]}, nullptr)) {
                        ok = false;
                        break;
                    }
                }
                const auto b = std::chrono::steady_clock::now();
                if (ok) {
                    const double s = std::chrono::duration<double>(b - a).count();
                    const size_t db = sgpu.bytesCopied() - bytes0;
                    const uint64_t dc = sgpu.expertCopies() - copies0;
                    const double stageMs = sgpu.stageMillis() - stage0;
                    const double dmaMs = sgpu.copyMillis() - dma0;
                    std::printf("stream decode: %d tokens in %.3f s = %.1f tok/s, "
                                "%zu B/token (%.2f GB/s implied), %.2f expert "
                                "loads/token\n",
                                n, s, n / s, db / static_cast<size_t>(n),
                                static_cast<double>(db) / s / 1e9,
                                static_cast<double>(dc) / n);
                    std::printf("stream copy: %.2f ms/token host staging + %.2f "
                                "ms/token DMA = %.2f GB/s DMA\n",
                                stageMs / n, dmaMs / n,
                                dmaMs > 0.0 && db > 0
                                        ? static_cast<double>(db) /
                                                  (dmaMs / 1000.0) / 1e9
                                        : 0.0);
                }
            }
        }
    }

    // ---- env-flag wiring through Glm5Engine ----
    if (!streamOnly) {
        setenv("TINYCODER_GLM_CUDA", "1", 1);
        Glm5Engine wired;
        const bool ok = wired.load(loader, cfg, &err) &&
                        wired.forward(tokens, &logitsCpu);
        unsetenv("TINYCODER_GLM_CUDA");
        if (!ok) {
            std::fprintf(stderr, "FAIL: TINYCODER_GLM_CUDA=1 path: %s\n", err.c_str());
            ++failures;
        } else if (!wired.usingCuda()) {
            std::fprintf(stderr, "FAIL: TINYCODER_GLM_CUDA=1 did not select CUDA\n");
            ++failures;
        } else {
            double maxAbs = 0.0;
            for (size_t i = 0; i < logitsCpu.size(); ++i) {
                const double d = std::fabs(static_cast<double>(logitsCpu[i]) -
                                           static_cast<double>(logitsGpu[i]));
                if (d > maxAbs) maxAbs = d;
            }
            std::printf("env flag: TINYCODER_GLM_CUDA=1 selected the CUDA backend, "
                        "max |dlogit| vs direct API = %.3g\n",
                        maxAbs);
            if (maxAbs > 0.0) {
                std::fprintf(stderr, "FAIL: env-selected path differs from the API\n");
                ++failures;
            }
        }
    }

    // ---- state persistence across forward() calls ----
    // The KDA conv/recurrent state and the MLA latent cache live on the device
    // and must carry over exactly as the CPU engine's do.  Split the token list
    // into two forward() calls and compare the second call's logits.
    if (!streamOnly && doCpu && tokens.size() > 1) {
        if (!gpu) {
            std::fprintf(stderr, "FAIL: GPU engine missing for state persistence check\n");
            ++failures;
        } else {
            Glm5Engine cpu2;
            std::string err2;
            if (cpu2.load(loader, cfg, &err2)) {
                std::vector<int32_t> first{tokens[0]};
                std::vector<int32_t> rest(tokens.begin() + 1, tokens.end());
                std::vector<float> a, b, ga, gb;
                gpu->reset();
                const bool okCpu = cpu2.forward(first, &a) && cpu2.forward(rest, &b);
                const bool okGpu = gpu->forward(first, &ga) && gpu->forward(rest, &gb);
                if (!okCpu || !okGpu) {
                    std::fprintf(stderr, "FAIL: two-call state check could not run\n");
                    ++failures;
                } else {
                    double maxAbs = 0.0;
                    for (size_t i = 0; i < b.size(); ++i)
                        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(b[i]) -
                                                            static_cast<double>(gb[i])));
                    std::printf("two-call state: max |dlogit| = %.3g\n", maxAbs);
                    if (!(maxAbs < tol)) {
                        std::fprintf(stderr,
                                     "FAIL: state did not persist across forward() calls\n");
                        ++failures;
                    }
                }
            }
        }
    }

    // ---- timing: one token at a time, both paths, fresh state ----
    if (doTiming) {
        const uint32_t limit = cfg.maxSeqLen ? cfg.maxSeqLen : 128u;
        if (timingTokens > static_cast<int>(limit)) timingTokens = static_cast<int>(limit);
        if (timingTokens < 8) timingTokens = 8;
        const std::vector<int32_t> stream(tokens.begin(), tokens.end());

        if (doCpu) {
            Glm5Engine cpu;
            if (cpu.load(loader, cfg, &err)) {
                cpu.reset();
                for (int i = 0; i < 2; ++i) cpu.forward({stream[i % stream.size()]}, nullptr);
                cpu.reset();
                const auto a = std::chrono::steady_clock::now();
                bool ok = true;
                for (int i = 0; i < timingTokens; ++i) {
                    if (!cpu.forward({stream[i % stream.size()]}, nullptr)) {
                        ok = false;
                        break;
                    }
                }
                const auto b = std::chrono::steady_clock::now();
                if (ok) {
                    const double s = std::chrono::duration<double>(b - a).count();
                    std::printf("cpu decode: %d tokens in %.3f s = %.1f tok/s\n",
                                timingTokens, s, timingTokens / s);
                }
            }
        }

        if (!streamOnly) {
            gpu->reset();
            for (int i = 0; i < 2; ++i)
                gpu->forward({stream[i % stream.size()]}, nullptr);
            gpu->reset();
            const auto a = std::chrono::steady_clock::now();
            bool ok = true;
            for (int i = 0; i < timingTokens; ++i) {
                if (!gpu->forward({stream[i % stream.size()]}, nullptr)) {
                    ok = false;
                    break;
                }
            }
            const auto b = std::chrono::steady_clock::now();
            if (ok) {
                const double s = std::chrono::duration<double>(b - a).count();
                std::printf("gpu decode: %d tokens in %.3f s = %.1f tok/s\n",
                            timingTokens, s, timingTokens / s);
            }
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("ALL GLM5 CUDA PARITY CHECKS PASSED\n");
    return 0;
}
