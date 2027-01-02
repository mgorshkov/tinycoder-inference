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

// cpu_batch_parity.cpp
//
// Numeric gate for the CPU batch GEMM entry point
// (`detail::quantizedMatMulVecBatchSIMD`, reached by prefill through
// `matMulVecBatchQuantized`) on REAL GGUF weights.  For every (type, rows,
// cols) shape and every requested sequence length it compares
// out[s*rows + r] against an fp64 dot over the engine's own dequantized row.
//
// Why this exists: the Q4_K/Q6_K batch kernels are about to be rewritten for
// throughput, and the whole-model text gate cannot say which shape broke.  This
// probe names the shape and the sequence length.  It is CPU-only on purpose:
// the CPU prefill path must be verifiable in a `-DENABLE_CUDA=OFF` tree.
//
// Every sequence length matters: the kernels have a separate seqLen==1 path
// (row-contiguous) and a seqLen>1 weight-stationary tile path, so a probe at one
// length verifies one path.  Default 1,8,16,64.
//
// Usage:
//   cmake --build build-cpu --target cpu_batch_parity -j 20
//   ./build-cpu/unit_tests/cpu_batch_parity <model.gguf> [--seqlen 1,8,16,64]
//       [--tolerance 1e-4] [--max-shapes 12] [--threads 36] [--verbose]
//
// Exit 0 only when every probed shape stays inside tolerance.  Run with
// --tolerance 1e-9 to prove the gate has teeth: the Q4_K/Q8_0 arms quantize the
// activation to Q8_K/Q8_0, so they must fail there.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "GGMLDequantize.hpp"
#include "SIMDMatMulVecInternal.hpp"
#include "GGUFLoader.hpp"
#include "ModelInternal.hpp"
#include "ThreadPool.hpp"
#include "MulMatPlan.hpp"

namespace {

    const char *typeName(uint32_t t) {
        switch (t) {
            case 8:
                return "Q8_0";
            case 11:
                return "Q3_K";
            case 12:
                return "Q4_K";
            case 13:
                return "Q5_K";
            case 14:
                return "Q6_K";
            default:
                return "?";
        }
    }

    std::vector<uint32_t> parseInts(const std::string &s) {
        std::vector<uint32_t> out;
        size_t p = 0;
        while (p < s.size()) {
            size_t q = s.find(',', p);
            if (q == std::string::npos) q = s.size();
            out.push_back(static_cast<uint32_t>(std::atoi(s.substr(p, q - p).c_str())));
            p = q + 1;
        }
        return out;
    }

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> [--seqlen 1,8,16,64] [--tolerance 1e-4] "
                     "[--max-shapes 12] [--threads 36] [--verbose]\n",
                     argv[0]);
        return 2;
    }
    std::string path = argv[1];
    std::vector<uint32_t> seqlens{1, 8, 16, 64};
    double tolerance = 1e-4;
    uint32_t maxShapes = 12;
    uint32_t threads = 36;
    bool verbose = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--seqlen") seqlens = parseInts(next());
        else if (a == "--tolerance")
            tolerance = std::atof(next().c_str());
        else if (a == "--max-shapes")
            maxShapes = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--threads")
            threads = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--verbose")
            verbose = true;
        else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    tinycoder::GGUFLoader loader;
    if (!loader.load(path)) {
        std::fprintf(stderr, "failed to load %s\n", path.c_str());
        return 2;
    }
    tinycoder::ThreadPool::current().initialize(threads);

    struct Shape {
        uint32_t type, rows, cols;
        std::string name;
    };
    std::vector<Shape> shapes;
    std::set<std::tuple<uint32_t, uint32_t, uint32_t>> seen;
    for (const auto &rec: loader.tensorRecords()) {
        if (rec.shape.size() < 2) continue;
        const uint32_t type = rec.type;
        if (type != 8 && type != 11 && type != 12 && type != 13 && type != 14) continue;
        const uint32_t cols = rec.shape[0];
        const uint32_t rows = rec.shape[1];
        const uint32_t bs = tinycoder::ggmlBlockSize(type);
        if (cols == 0 || rows < 16 || (cols % bs) != 0) continue;
        // Keep the probe short: one shape per (type, rows, cols), and skip the
        // giant embedding tables (the LM head is measured by its own path).
        uint64_t macs = static_cast<uint64_t>(rows) * cols * seqlens.back();
        if (macs > 2ull * 1000 * 1000 * 1000) continue;
        if (!seen.insert({type, rows, cols}).second) continue;
        shapes.push_back({type, rows, cols, rec.name});
        if (shapes.size() >= maxShapes) break;
    }
    if (shapes.empty()) {
        std::fprintf(stderr, "no probe-able (type, rows, cols) shapes found\n");
        return 1;
    }

    bool failed = false;
    std::printf("%-6s %7s %7s %4s %12s %12s %12s\n", "type", "rows", "cols", "seq",
                "rel_rms", "max_abs", "verdict");
    for (const auto &sh: shapes) {
        const uint8_t *W = loader.getTensor(sh.name);
        if (W == nullptr) continue;
        const uint32_t bs = tinycoder::ggmlBlockSize(sh.type);
        const uint32_t ts = tinycoder::ggmlTypeSize(sh.type);
        const uint32_t bpr = (sh.cols + bs - 1) / bs;
        const uint64_t rowBytes = static_cast<uint64_t>(bpr) * ts;

        // Activations that the 8-bit quantiser represents EXACTLY: every
        // block has a value of magnitude 127 at scale 1/128, so d = 1/128 is a
        // power of two and round(x/d) recovers the integer.  Then the reference
        // (exact x) and the kernel differ only by the weight decode and the
        // accumulation order, which is what this gate is for; arbitrary floats
        // would bury a structural defect under ~3e-3 of activation noise.
        const uint32_t maxSeq = *std::max_element(seqlens.begin(), seqlens.end());
        std::vector<float> x(static_cast<size_t>(maxSeq) * sh.cols);
        for (uint32_t s = 0; s < maxSeq; ++s) {
            for (uint32_t b = 0; b < sh.cols / bs; ++b) {
                for (uint32_t j = 0; j < bs; ++j) {
                    int qv = static_cast<int>((j * 37u + b * 11u + s * 5u) % 255u) - 127;
                    if (j == 0) qv = 127;
                    if (j == 1) qv = -127;
                    x[static_cast<size_t>(s) * sh.cols + b * bs + j] =
                            static_cast<float>(qv) * (1.0f / 128.0f);
                }
            }
        }
        std::vector<float> got(static_cast<size_t>(maxSeq) * sh.rows);

        bool ranAny = false;
        for (uint32_t seq: seqlens) {
            std::fill(got.begin(), got.end(), 0.0f);
            if (!tinycoder::detail::quantizedMatMulVecBatchSIMD(
                        sh.type, W, x.data(), seq, sh.rows, sh.cols, got.data())) {
                std::fprintf(stderr, "  %s %ux%u seq=%u: no vector kernel (skipped)\n",
                             typeName(sh.type), sh.rows, sh.cols, seq);
                continue;
            }
            ranAny = true;
            // Reference: fp64 dot over the engine's own dequantized row, on a
            // spread of sampled rows (the kernel still computed all of them).
            const uint32_t nSample = std::min<uint32_t>(16, sh.rows);
            // Relative RMS, not max per-element relative error: a dot can be
            // near zero through cancellation, and the activation quantisation
            // error (~1e-4 absolute) then looks like order 1.  sum(err^2) /
            // sum(ref^2) measures the error against the shape's own scale and
            // still catches a structural defect (wrong stride/scale -> order 1).
            double sumErr2 = 0.0, sumRef2 = 0.0, maxAbs = 0.0;
            uint32_t worstRow = 0, worstS = 0;
            std::vector<float> block(bs);
            for (uint32_t k = 0; k < nSample; ++k) {
                const uint32_t r = (sh.rows <= nSample)
                                           ? k
                                           : static_cast<uint32_t>(
                                                     (static_cast<uint64_t>(k) *
                                                      (sh.rows - 1)) /
                                                     (nSample - 1));
                const uint8_t *row = W + static_cast<uint64_t>(r) * rowBytes;
                std::vector<float> wrow(sh.cols);
                for (uint32_t b = 0; b < bpr; ++b) {
                    tinycoder::GGMLDequantize::dequantizeBlock(
                            sh.type, row + static_cast<uint64_t>(b) * ts,
                            wrow.data() + static_cast<uint64_t>(b) * bs, bs);
                }
                for (uint32_t s = 0; s < seq; ++s) {
                    double ref = 0.0;
                    for (uint32_t i = 0; i < sh.cols; ++i)
                        ref += static_cast<double>(wrow[i]) *
                               static_cast<double>(x[static_cast<size_t>(s) * sh.cols + i]);
                    const double v = got[static_cast<size_t>(s) * sh.rows + r];
                    const double err = std::fabs(ref - v);
                    sumErr2 += err * err;
                    sumRef2 += ref * ref;
                    if (err > maxAbs) {
                        maxAbs = err;
                        worstRow = r;
                        worstS = s;
                    }
                }
            }
            const double relRms = std::sqrt(sumErr2 / std::max(1e-30, sumRef2));
            const bool ok = relRms <= tolerance;
            if (!ok) failed = true;
            std::printf("%-6s %7u %7u %4u %12.3e %12.3e %12s\n", typeName(sh.type),
                        sh.rows, sh.cols, seq, relRms, maxAbs,
                        ok ? "PASS" : "FAIL");
            if (verbose || !ok) {
                std::printf("  tensor=%s maxAbs row=%u seq=%u\n", sh.name.c_str(),
                            worstRow, worstS);
            }
        }
        // x8 arm: llama-compatible 8-row x 4-token GEMM over repacked weights.
        if (sh.type == tinycoder::GGML_TYPE_Q4_K && (sh.rows % 8) == 0 &&
            (sh.cols % 256) == 0) {
            const uint32_t seq = 4;
            const uint32_t blocks = sh.cols / 256;
            std::vector<tinycoder::Q8KBlock> q8(static_cast<size_t>(seq) * blocks);
            for (uint32_t s = 0; s < seq; ++s) {
                tinycoder::GGMLDequantize::quantizeQ8K(
                        x.data() + static_cast<size_t>(s) * sh.cols, sh.cols,
                        q8.data() + static_cast<size_t>(s) * blocks);
            }
            auto x8 = tinycoder::repackQ4Kx8(W, sh.rows, sh.cols);
            std::vector<uint8_t> q8x4(
                    static_cast<size_t>(blocks) * sizeof(tinycoder::BlockQ8Kx4));
            tinycoder::packQ8Kx4(q8.data(), seq, blocks, q8x4.data());
            std::vector<float> gotX8(static_cast<size_t>(seq) * sh.rows);
            tinycoder::gemmQ4Kx8Generic(x8.data(), q8x4.data(), seq, sh.rows,
                                        sh.cols, gotX8.data());
            const uint32_t nSample = std::min<uint32_t>(8, sh.rows);
            double sumErr2 = 0.0, sumRef2 = 0.0, maxAbs = 0.0;
            std::vector<float> block(bs);
            for (uint32_t k = 0; k < nSample; ++k) {
                const uint32_t r = (sh.rows <= nSample)
                                           ? k
                                           : static_cast<uint32_t>(
                                                     (static_cast<uint64_t>(k) *
                                                      (sh.rows - 1)) /
                                                     (nSample - 1));
                const uint8_t *row = W + static_cast<uint64_t>(r) * rowBytes;
                std::vector<float> wrow(sh.cols);
                for (uint32_t b = 0; b < bpr; ++b) {
                    tinycoder::GGMLDequantize::dequantizeBlock(
                            sh.type, row + static_cast<uint64_t>(b) * ts,
                            wrow.data() + static_cast<uint64_t>(b) * bs, bs);
                }
                for (uint32_t s = 0; s < seq; ++s) {
                    double ref = 0.0;
                    for (uint32_t i = 0; i < sh.cols; ++i)
                        ref += static_cast<double>(wrow[i]) *
                               static_cast<double>(x[static_cast<size_t>(s) * sh.cols + i]);
                    const double v = gotX8[static_cast<size_t>(s) * sh.rows + r];
                    const double err = std::fabs(ref - v);
                    sumErr2 += err * err;
                    sumRef2 += ref * ref;
                    if (err > maxAbs) maxAbs = err;
                }
            }
            const double relRms = std::sqrt(sumErr2 / std::max(1e-30, sumRef2));
            const bool ok = relRms <= tolerance;
            if (!ok) failed = true;
            std::printf("%-6s %7u %7u %4u %12.3e %12.3e %12s\n", "Q4Kx8",
                        sh.rows, sh.cols, seq, relRms, maxAbs,
                        ok ? "PASS" : "FAIL");
        }
        // llama-compatible x8 arm through the ported AVX2 8x8 kernel (16 tokens).
        if (sh.type == tinycoder::GGML_TYPE_Q4_K && (sh.rows % 8) == 0 &&
            (sh.cols % 256) == 0 && maxSeq >= 16) {
            const uint32_t seq = 16;
            auto x8 = tinycoder::repackQ4Kx8(W, sh.rows, sh.cols);
            std::vector<float> got(static_cast<size_t>(seq) * sh.rows);
            if (!tinycoder::simd::matMulVecBatchQ4K_X8i_SIMD(
                        x8.data(), x.data(), seq, sh.rows, sh.cols, got.data())) {
                std::printf("Q4Kx8v: no kernel\n");
            } else {
                const uint32_t nSample = std::min<uint32_t>(8, sh.rows);
                double sumErr2 = 0.0, sumRef2 = 0.0, maxAbs = 0.0;
                std::vector<float> block(bs);
                for (uint32_t k = 0; k < nSample; ++k) {
                    const uint32_t r = (sh.rows <= nSample)
                                               ? k
                                               : static_cast<uint32_t>(
                                                         (static_cast<uint64_t>(k) *
                                                          (sh.rows - 1)) /
                                                         (nSample - 1));
                    const uint8_t *row = W + static_cast<uint64_t>(r) * rowBytes;
                    std::vector<float> wrow(sh.cols);
                    for (uint32_t b = 0; b < bpr; ++b) {
                        tinycoder::GGMLDequantize::dequantizeBlock(
                                sh.type, row + static_cast<uint64_t>(b) * ts,
                                wrow.data() + static_cast<uint64_t>(b) * bs, bs);
                    }
                    for (uint32_t s = 0; s < seq; ++s) {
                        double ref = 0.0;
                        for (uint32_t i = 0; i < sh.cols; ++i)
                            ref += static_cast<double>(wrow[i]) *
                                   static_cast<double>(x[static_cast<size_t>(s) * sh.cols + i]);
                        const double v = got[static_cast<size_t>(s) * sh.rows + r];
                        const double err = std::fabs(ref - v);
                        sumErr2 += err * err;
                        sumRef2 += ref * ref;
                        if (err > maxAbs) maxAbs = err;
                    }
                }
                const double relRms = std::sqrt(sumErr2 / std::max(1e-30, sumRef2));
                const bool ok = relRms <= tolerance;
                if (!ok) failed = true;
                std::printf("%-6s %7u %7u %4u %12.3e %12.3e %12s\n", "Q4Kx8v",
                            sh.rows, sh.cols, seq, relRms, maxAbs, ok ? "PASS" : "FAIL");
            }
        }

        // plan-executor arms (MulMatPlan): fail first, then pass by delegation.
        if ((sh.type == tinycoder::GGML_TYPE_Q4_K ||
             sh.type == tinycoder::GGML_TYPE_Q6_K) &&
            (sh.cols % 256) == 0 && maxSeq >= 8) {
            for (uint32_t seq: {8u, 16u, 20u}) {
                if (seq > maxSeq) continue;
                const auto plan = tinycoder::mulmat::makeMulMatPlan(
                        sh.type, sh.rows, sh.cols, seq);
                std::vector<float> got(static_cast<size_t>(seq) * sh.rows);
                if (!tinycoder::mulmat::runMulMat(plan, W, x.data(), got.data())) {
                    std::printf("%-6s: no plan path\n", "PLAN");
                    failed = true;
                    continue;
                }
                const uint32_t nSample = std::min<uint32_t>(8, sh.rows);
                double sumErr2 = 0.0, sumRef2 = 0.0, maxAbs = 0.0;
                for (uint32_t k = 0; k < nSample; ++k) {
                    const uint32_t r = (sh.rows <= nSample)
                                               ? k
                                               : static_cast<uint32_t>(
                                                         (static_cast<uint64_t>(k) *
                                                          (sh.rows - 1)) /
                                                         (nSample - 1));
                    const uint8_t *row = W + static_cast<uint64_t>(r) * rowBytes;
                    std::vector<float> wrow(sh.cols);
                    for (uint32_t b = 0; b < bpr; ++b) {
                        tinycoder::GGMLDequantize::dequantizeBlock(
                                sh.type, row + static_cast<uint64_t>(b) * ts,
                                wrow.data() + static_cast<uint64_t>(b) * bs, bs);
                    }
                    for (uint32_t s = 0; s < seq; ++s) {
                        double ref = 0.0;
                        for (uint32_t i = 0; i < sh.cols; ++i)
                            ref += static_cast<double>(wrow[i]) *
                                   static_cast<double>(
                                           x[static_cast<size_t>(s % maxSeq) * sh.cols + i]);
                        const double err = std::fabs(
                                ref - got[static_cast<size_t>(s) * sh.rows + r]);
                        sumErr2 += err * err;
                        sumRef2 += ref * ref;
                        if (err > maxAbs) maxAbs = err;
                    }
                }
                const double relRms = std::sqrt(sumErr2 / std::max(1e-30, sumRef2));
                const bool ok = relRms <= tolerance;
                if (!ok) failed = true;
                std::printf("%-6s %7u %7u %4u %12.3e %12.3e %12s\n", "PLAN",
                            sh.rows, sh.cols, seq, relRms, maxAbs,
                            ok ? "PASS" : "FAIL");
            }
        }
        if (!ranAny) {
            std::fprintf(stderr, "  %s %ux%u: no vector kernel at any seqlen\n",
                         typeName(sh.type), sh.rows, sh.cols);
        }
    }
    std::printf("%s (tolerance %.1e)\n", failed ? "FAILED" : "ALL CPU BATCH PARITY CHECKS PASSED",
                tolerance);
    return failed ? 1 : 0;
}
