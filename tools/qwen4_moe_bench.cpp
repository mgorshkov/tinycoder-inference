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

// qwen4_moe_bench.cpp
//
// Synthetic timing and correctness probe for the grouped MoE int8 GEMM used
// by Qwen4 prefill and small speculative verification batches.  It builds the
// Qwen4 expert shapes (256 experts; defaults top-8 of 512 tokens;
// QWEN4_MOE_BENCH_TOKENS and QWEN4_MOE_BENCH_TOPK set the batch and top-k),
// checks the compact non-empty tile schedule against the Cartesian gather
// schedule bit-for-bit, and times the Cartesian, raw compact and production
// selector schedules against a dense int8 GEMM on the same weight bytes.  The
// default route is skewed like the Qwen4 router; QWEN4_MOE_BENCH_UNIFORM=1
// selects the uniform control, QWEN4_MOE_BENCH_ONE=1 pins one expert, and
// QWEN4_MOE_BENCH_TOKENS=1 QWEN4_MOE_BENCH_TOPK=8 models the token batch.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "Int8Gemm.hpp"

namespace {

    constexpr uint32_t kExperts = 256;
    constexpr uint32_t kHidden = 2048;
    constexpr uint32_t kFf = 512;

    bool check(cudaError_t e, const char *what) {
        if (e == cudaSuccess) return true;
        std::fprintf(stderr, "[moe-bench] %s: %s\n", what,
                     cudaGetErrorString(e));
        return false;
    }

    double benchMoe(int type, void *w, const float *x, const int32_t *rowIds,
                    const int32_t *idsDst, const int32_t *bounds,
                    float *out, uint32_t rowsPer, uint32_t cols,
                    uint32_t mTotal, uint32_t maxRows,
                    uint32_t totalTokenTiles, int reps) {
        for (int i = 0; i < 2; ++i) {
            if (!tinycoder::gpu::int8GemmMoE(type, w, x, rowIds, idsDst,
                                             bounds, out, kExperts, rowsPer,
                                             cols, mTotal, maxRows, nullptr,
                                             totalTokenTiles))
                return -1.0;
        }
        check(cudaDeviceSynchronize(), "warm sync");
        cudaEvent_t a = nullptr, b = nullptr;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, nullptr);
        for (int i = 0; i < reps; ++i) {
            if (!tinycoder::gpu::int8GemmMoE(type, w, x, rowIds, idsDst,
                                             bounds, out, kExperts, rowsPer,
                                             cols, mTotal, maxRows, nullptr,
                                             totalTokenTiles))
                return -1.0;
        }
        cudaEventRecord(b, nullptr);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        return ms / static_cast<double>(reps);
    }

    double benchDense(int type, void *w, const float *x, float *out,
                      uint32_t rows, uint32_t cols, uint32_t m, int reps) {
        const uint32_t blocksPerRow = (cols + 255u) / 256u;
        for (int i = 0; i < 2; ++i) {
            if (!tinycoder::gpu::int8Gemm(type, w, x, out, m, rows, cols,
                                          blocksPerRow, nullptr))
                return -1.0;
        }
        check(cudaDeviceSynchronize(), "dense warm sync");
        cudaEvent_t a = nullptr, b = nullptr;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, nullptr);
        for (int i = 0; i < reps; ++i) {
            if (!tinycoder::gpu::int8Gemm(type, w, x, out, m, rows, cols,
                                          blocksPerRow, nullptr))
                return -1.0;
        }
        cudaEventRecord(b, nullptr);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        return ms / static_cast<double>(reps);
    }

    // Count elements whose raw bits differ between two output buffers. A
    // correct compact schedule computes each output tile exactly as the
    // Cartesian kernel does, so the bits must match; NaNs included.
    void compareMoe(const char *label, int type, void *w, const float *x,
                    const int32_t *rowIds, const int32_t *idsDst,
                    const int32_t *bounds, float *outA, float *outB,
                    uint32_t rowsPer, uint32_t cols, uint32_t mTotal,
                    uint32_t maxRows, uint32_t totalTokenTiles) {
        const size_t outBytes =
                static_cast<size_t>(mTotal) * rowsPer * sizeof(float);
        check(cudaMemset(outA, 0, outBytes), "clear A");
        check(cudaMemset(outB, 0, outBytes), "clear B");
        if (!tinycoder::gpu::int8GemmMoE(type, w, x, rowIds, idsDst, bounds,
                                         outA, kExperts, rowsPer, cols, mTotal,
                                         maxRows, nullptr, 0u))
            std::fprintf(stderr, "[moe-bench] %s Cartesian refused\n", label);
        if (!tinycoder::gpu::int8GemmMoE(type, w, x, rowIds, idsDst, bounds,
                                         outB, kExperts, rowsPer, cols, mTotal,
                                         maxRows, nullptr, totalTokenTiles))
            std::fprintf(stderr, "[moe-bench] %s compact refused\n", label);
        check(cudaDeviceSynchronize(), "compare sync");
        std::vector<uint32_t> a(mTotal * rowsPer), b(mTotal * rowsPer);
        check(cudaMemcpy(a.data(), outA, outBytes, cudaMemcpyDeviceToHost),
              "copy A");
        check(cudaMemcpy(b.data(), outB, outBytes, cudaMemcpyDeviceToHost),
              "copy B");
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i]) ++bad;
        std::printf("[moe-bench] %s compact-vs-Cartesian differing floats: "
                    "%zu / %zu\n",
                    label, bad, a.size());
    }

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    if (!tinycoder::gpu::int8GemmAvailable()) {
        std::fprintf(stderr, "[moe-bench] int8 tensor-core path unavailable\n");
        return 2;
    }
    uint32_t kTokens = 512u;
    uint32_t kTopK = 8u;
    if (const char *e = std::getenv("QWEN4_MOE_BENCH_TOKENS")) {
        const int v = std::atoi(e);
        if (v > 0) kTokens = static_cast<uint32_t>(v);
    }
    if (const char *e = std::getenv("QWEN4_MOE_BENCH_TOPK")) {
        const int v = std::atoi(e);
        if (v > 0) {
            kTopK = static_cast<uint32_t>(v);
            if (kTopK > kExperts) kTopK = kExperts;
        }
    }
    std::mt19937 rng(1234);
    std::vector<int32_t> tokExpert(kTokens * kTopK);
    const bool uniformRoute = [] {
        const char *e = std::getenv("QWEN4_MOE_BENCH_UNIFORM");
        return e != nullptr && e[0] == '1';
    }();
    if (uniformRoute) {
        for (uint32_t t = 0; t < kTokens; ++t) {
            // Sample K distinct experts per token, deterministically.
            std::vector<int32_t> ids(kExperts);
            for (uint32_t e = 0; e < kExperts; ++e)
                ids[e] = static_cast<int32_t>(e);
            std::shuffle(ids.begin(), ids.end(), rng);
            for (uint32_t r = 0; r < kTopK; ++r)
                tokExpert[t * kTopK + r] = ids[r];
        }
    } else {
        // Power-law expert popularity: hot experts take hundreds of rows and
        // most experts are empty, like the Qwen4 router.  Sample K distinct
        // experts per token without replacement.
        std::vector<double> weights(kExperts);
        for (uint32_t e = 0; e < kExperts; ++e)
            weights[e] = 1.0 / static_cast<double>(e + 1u);
        std::discrete_distribution<int32_t> pick(weights.begin(),
                                                 weights.end());
        for (uint32_t t = 0; t < kTokens; ++t) {
            std::vector<uint8_t> used(kExperts, 0);
            uint32_t got = 0;
            while (got < kTopK) {
                const int32_t e = pick(rng);
                if (used[static_cast<size_t>(e)] != 0) continue;
                used[static_cast<size_t>(e)] = 1;
                tokExpert[t * kTopK + got] = e;
                ++got;
            }
        }
    }
    if (const char *one = std::getenv("QWEN4_MOE_BENCH_ONE");
        one != nullptr && one[0] == '1') {
        std::fill(tokExpert.begin(), tokExpert.end(), 0);
    }
    std::vector<int32_t> start(kExperts + 1, 0);
    for (int32_t e: tokExpert) ++start[e + 1];
    for (uint32_t e = 0; e < kExperts; ++e) start[e + 1] += start[e];
    std::vector<int32_t> cursor(start.begin(), start.end());
    std::vector<int32_t> rowIds(kTokens * kTopK);
    std::vector<int32_t> idsDst(kTokens * kTopK);
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t r = 0; r < kTopK; ++r) {
            const int32_t e = tokExpert[t * kTopK + r];
            const int32_t pos = cursor[e]++;
            rowIds[pos] = static_cast<int32_t>(t);
            idsDst[pos] = static_cast<int32_t>(t * kTopK + r);
        }
    }
    uint32_t maxRows = 0;
    for (uint32_t e = 0; e < kExperts; ++e)
        maxRows = std::max(maxRows, static_cast<uint32_t>(start[e + 1] - start[e]));
    const uint32_t mTotal = kTokens * kTopK;

    int32_t *dRow = nullptr, *dDst = nullptr, *dBounds = nullptr;
    check(cudaMalloc(&dRow, rowIds.size() * sizeof(int32_t)), "malloc row");
    check(cudaMalloc(&dDst, idsDst.size() * sizeof(int32_t)), "malloc dst");
    check(cudaMalloc(&dBounds, start.size() * sizeof(int32_t)), "malloc bounds");
    check(cudaMemcpy(dRow, rowIds.data(), rowIds.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          "copy row");
    check(cudaMemcpy(dDst, idsDst.data(), idsDst.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          "copy dst");
    check(cudaMemcpy(dBounds, start.data(), start.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          "copy bounds");

    // Gate/up: IQ4_XS, [E, FF, H]; down: Q4_K, [E, H, FF].
    const size_t iqBytes =
            static_cast<size_t>(kExperts) * kFf * kHidden * 136u / 256u;
    const size_t q4Bytes =
            static_cast<size_t>(kExperts) * kHidden * kFf * 144u / 256u;
    void *dIq = nullptr, *dQ4 = nullptr;
    check(cudaMalloc(&dIq, iqBytes), "malloc iq");
    check(cudaMalloc(&dQ4, q4Bytes), "malloc q4");
    check(cudaMemset(dIq, 0, iqBytes), "memset iq");
    check(cudaMemset(dQ4, 0, q4Bytes), "memset q4");
    float *dX = nullptr, *dOut = nullptr;
    check(cudaMalloc(&dX, static_cast<size_t>(mTotal) * kHidden * sizeof(float)),
          "malloc x");
    check(cudaMemset(dX, 0, static_cast<size_t>(mTotal) * kHidden * sizeof(float)),
          "memset x");
    check(cudaMalloc(&dOut, static_cast<size_t>(mTotal) * kHidden * sizeof(float)),
          "malloc out");
    // Use non-zero weights and activations so an empty/lost tile cannot hide
    // behind a zero output.
    check(cudaMemset(dIq, 0x3c, iqBytes), "fill iq");
    check(cudaMemset(dQ4, 0x3c, q4Bytes), "fill q4");
    check(cudaMemset(dX, 0x3f,
                     static_cast<size_t>(mTotal) * kHidden * sizeof(float)),
          "fill x");
    float *dOutB = nullptr;
    check(cudaMalloc(&dOutB, static_cast<size_t>(mTotal) * kHidden * sizeof(float)),
          "malloc outB");
    float *dDenseOut = nullptr;
    check(cudaMalloc(&dDenseOut,
                     static_cast<size_t>(24) * kExperts * kHidden * sizeof(float)),
          "malloc denseOut");
    std::vector<int32_t> ident(mTotal);
    for (uint32_t i = 0; i < mTotal; ++i) ident[i] = static_cast<int32_t>(i);
    int32_t *dIdent = nullptr;
    check(cudaMalloc(&dIdent, ident.size() * sizeof(int32_t)), "malloc ident");
    check(cudaMemcpy(dIdent, ident.data(), ident.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          "copy ident");
    auto tilesFor = [&](uint32_t tileX) {
        uint32_t tiles = 0;
        for (uint32_t e = 0; e < kExperts; ++e)
            tiles += (static_cast<uint32_t>(start[e + 1] - start[e]) + tileX - 1u) /
                     tileX;
        return tiles;
    };
    compareMoe("gate/up", 23, dIq, dX, dRow, dIdent, dBounds, dOut, dOutB,
               kFf, kHidden, mTotal, maxRows, tilesFor(32u));
    compareMoe("down", 12, dQ4, dX, dRow, dDst, dBounds, dOut, dOutB, kHidden,
               kFf, mTotal, maxRows, tilesFor(64u));

    const int reps = 10;
    const uint32_t gateTiles = tilesFor(32u);
    const uint32_t downTiles = tilesFor(64u);
    const double gateCartMs = benchMoe(23, dIq, dX, dRow, dIdent, dBounds,
                                       dOut, kFf, kHidden, mTotal, maxRows, 0u,
                                       reps);
    const double gateCompactMs = benchMoe(23, dIq, dX, dRow, dIdent, dBounds,
                                          dOut, kFf, kHidden, mTotal, maxRows,
                                          gateTiles, reps);
    const double downCartMs = benchMoe(12, dQ4, dX, dRow, dDst, dBounds, dOut,
                                       kHidden, kFf, mTotal, maxRows, 0u, reps);
    const double downCompactMs = benchMoe(12, dQ4, dX, dRow, dDst, dBounds,
                                          dOut, kHidden, kFf, mTotal, maxRows,
                                          downTiles, reps);
    const uint32_t denseM = std::min<uint32_t>(24u, mTotal);
    double denseGateMs = -1.0;
    double denseDownMs = -1.0;
    if (denseM >= 8u) {
        denseGateMs = benchDense(23, dIq, dX, dDenseOut,
                                 kExperts * kFf, kHidden, denseM, reps);
        denseDownMs = benchDense(12, dQ4, dX, dDenseOut,
                                 kExperts * kHidden, kFf, denseM, reps);
    }
    const double gateNoGather = benchMoe(23, dIq, dX, nullptr, dDst, dBounds,
                                         dOut, kFf, kHidden, mTotal, maxRows,
                                         0u, reps);
    const double downNoGather = benchMoe(12, dQ4, dX, nullptr, dDst, dBounds,
                                         dOut, kHidden, kFf, mTotal, maxRows,
                                         0u, reps);
    const uint32_t selGateTiles = tinycoder::gpu::int8GemmMoECompactTiles(
            start.data(), kExperts, 32u, kTokens);
    const uint32_t selDownTiles = tinycoder::gpu::int8GemmMoECompactTiles(
            start.data(), kExperts, 64u, kTokens);
    const double gateSelectedMs = benchMoe(23, dIq, dX, dRow, dIdent, dBounds,
                                           dOut, kFf, kHidden, mTotal, maxRows,
                                           selGateTiles, reps);
    const double downSelectedMs = benchMoe(12, dQ4, dX, dRow, dDst, dBounds,
                                           dOut, kHidden, kFf, mTotal, maxRows,
                                           selDownTiles, reps);
    const uint32_t cartGateTiles =
            kExperts * ((maxRows + 31u) / 32u);
    const uint32_t cartDownTiles =
            kExperts * ((maxRows + 63u) / 64u);
    std::printf("[moe-bench] tokens=%u topK=%u maxExpertRows=%u mTotal=%u "
                "gateTiles=%u cartGateTiles=%u downTiles=%u cartDownTiles=%u\n",
                kTokens, kTopK, maxRows, mTotal, gateTiles, cartGateTiles,
                downTiles, cartDownTiles);
    std::printf("[moe-bench] no-gather gate/up %.3f ms, down %.3f ms\n",
                gateNoGather, downNoGather);
    std::printf("[moe-bench] selector gate selected=%u tiles, down "
                "selected=%u tiles\n",
                selGateTiles, selDownTiles);
    std::printf("[moe-bench] gate/up IQ4_XS gather Cartesian %.3f ms compact "
                "%.3f ms selected %.3f ms, dense m=%u %.3f ms\n",
                gateCartMs, gateCompactMs, gateSelectedMs, denseM, denseGateMs);
    std::printf("[moe-bench] down    Q4_K   gather Cartesian %.3f ms compact "
                "%.3f ms selected %.3f ms, dense m=%u %.3f ms\n",
                downCartMs, downCompactMs, downSelectedMs, denseM, denseDownMs);
    return 0;
}
