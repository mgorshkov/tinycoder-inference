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

// qwen4_batch_route_parity.cpp -- device grouping vs the host CSR reference.
//
// The host CSR builds the large-group and exact-tail arrays from the selected
// ids.  The device grouping must produce the same arrays and bounds in the same
// token/rank order.  This probe does not need a checkpoint: it generates ids,
// runs the host reference and the device pass, and compares the arrays.

#include "gpu/Qwen4Router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

    struct HostRef {
        std::vector<int32_t> largeTok, largeDst, largeBounds;
        std::vector<int32_t> tailTok, tailDst, tailBounds;
        std::vector<int32_t> tailOff, tailList;
    };

    HostRef reference(const std::vector<int32_t> &ids, uint32_t nTok, uint32_t k,
                      uint32_t nExp, uint32_t firstExp, uint32_t minRows) {
        const size_t n = static_cast<size_t>(nTok) * k;
        std::vector<uint32_t> start(static_cast<size_t>(nExp) + 1, 0);
        for (const int32_t id: ids) {
            if (id >= static_cast<int32_t>(firstExp) &&
                id < static_cast<int32_t>(firstExp + nExp)) {
                ++start[static_cast<size_t>(id - static_cast<int32_t>(firstExp)) +
                        1];
            }
        }
        for (uint32_t e = 0; e < nExp; ++e) start[e + 1] += start[e];
        std::vector<uint32_t> cursor = start;
        std::vector<std::pair<uint32_t, uint32_t>> items(n);
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id >= static_cast<int32_t>(firstExp) &&
                id < static_cast<int32_t>(firstExp + nExp)) {
                const uint32_t e =
                        static_cast<uint32_t>(id - static_cast<int32_t>(firstExp));
                items[cursor[e]++] = {static_cast<uint32_t>(i / k), i};
            }
        }
        HostRef ref;
        ref.largeBounds.assign(static_cast<size_t>(nExp) + 1, 0);
        ref.tailBounds.assign(static_cast<size_t>(nExp) + 1, 0);
        uint32_t largeTotal = 0, tailTotal = 0;
        for (uint32_t e = 0; e < nExp; ++e) {
            const uint32_t c = start[e + 1] - start[e];
            if (c >= minRows) {
                largeTotal += c;
                for (uint32_t j = 0; j < c; ++j) {
                    ref.largeTok.push_back(
                            static_cast<int32_t>(items[start[e] + j].first));
                    ref.largeDst.push_back(
                            static_cast<int32_t>(items[start[e] + j].second));
                }
            } else if (c > 0) {
                tailTotal += c;
                for (uint32_t j = 0; j < c; ++j) {
                    ref.tailTok.push_back(
                            static_cast<int32_t>(items[start[e] + j].first));
                    ref.tailDst.push_back(
                            static_cast<int32_t>(items[start[e] + j].second));
                }
            }
            ref.largeBounds[e + 1] = static_cast<int32_t>(largeTotal);
            ref.tailBounds[e + 1] = static_cast<int32_t>(tailTotal);
        }
        ref.tailOff.assign(static_cast<size_t>(nTok) + 1, 0);
        for (const int32_t ti: ref.tailTok) ++ref.tailOff[ti + 1];
        for (uint32_t ti = 0; ti < nTok; ++ti) ref.tailOff[ti + 1] += ref.tailOff[ti];
        ref.tailList.resize(ref.tailTok.size());
        std::vector<int32_t> tcursor(ref.tailOff.begin(), ref.tailOff.end() - 1);
        for (size_t i = 0; i < ref.tailTok.size(); ++i) {
            ref.tailList[tcursor[ref.tailTok[i]]++] = static_cast<int32_t>(i);
        }
        return ref;
    }

    int fails = 0;

    void checkShape(const char *name, uint32_t nTok, uint32_t k, uint32_t nExp,
                    uint32_t firstExp, uint32_t minRows, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<int32_t> ids(static_cast<size_t>(nTok) * k);
        for (auto &id: ids) {
            id = static_cast<int32_t>(firstExp + rng() % nExp);
        }
        const HostRef ref = reference(ids, nTok, k, nExp, firstExp, minRows);
        const size_t n = static_cast<size_t>(nTok) * k;
        const size_t boundsBytes = (static_cast<size_t>(nExp) + 1) * sizeof(int32_t);
        int32_t *dIds = nullptr, *dLargeTok = nullptr, *dLargeDst = nullptr;
        int32_t *dLargeBounds = nullptr, *dTailTok = nullptr, *dTailDst = nullptr;
        int32_t *dTailBounds = nullptr;
        int32_t *dTailOff = nullptr, *dTailList = nullptr, *dTailCursor = nullptr;
        uint32_t *dCounts = nullptr;
        cudaMalloc(&dIds, n * sizeof(int32_t));
        cudaMalloc(&dLargeTok, n * sizeof(int32_t));
        cudaMalloc(&dLargeDst, n * sizeof(int32_t));
        cudaMalloc(&dLargeBounds, boundsBytes);
        cudaMalloc(&dTailTok, n * sizeof(int32_t));
        cudaMalloc(&dTailDst, n * sizeof(int32_t));
        cudaMalloc(&dTailBounds, boundsBytes);
        cudaMalloc(&dTailOff, (static_cast<size_t>(nTok) + 1) * sizeof(int32_t));
        cudaMalloc(&dTailList, n * sizeof(int32_t));
        cudaMalloc(&dTailCursor, static_cast<size_t>(nTok) * sizeof(int32_t));
        cudaMalloc(&dCounts, static_cast<size_t>(nExp) * sizeof(uint32_t));
        cudaMemcpy(dIds, ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice);
        tinycoder::gpu::Qwen4MoeGroupDev g;
        g.ids = dIds;
        g.nTok = nTok;
        g.k = k;
        g.nExp = nExp;
        g.firstExp = firstExp;
        g.minRows = minRows;
        g.largeTok = dLargeTok;
        g.largeDst = dLargeDst;
        g.largeBounds = dLargeBounds;
        g.tailTok = dTailTok;
        g.tailDst = dTailDst;
        g.tailBounds = dTailBounds;
        g.tailOff = dTailOff;
        g.tailList = dTailList;
        g.tailCursor = dTailCursor;
        g.counts = dCounts;
        std::string err;
        const bool ok = tinycoder::gpu::qwen4MoeRouteGroupDev(g, err);
        std::vector<int32_t> rLargeTok(n), rLargeDst(n), rLargeBounds(nExp + 1);
        std::vector<int32_t> rTailTok(n), rTailDst(n), rTailBounds(nExp + 1);
        std::vector<int32_t> rTailOff(nTok + 1), rTailList(n);
        cudaMemcpy(rLargeTok.data(), dLargeTok, n * sizeof(int32_t),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(rLargeDst.data(), dLargeDst, n * sizeof(int32_t),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(rLargeBounds.data(), dLargeBounds, boundsBytes,
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(rTailTok.data(), dTailTok, n * sizeof(int32_t),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(rTailDst.data(), dTailDst, n * sizeof(int32_t),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(rTailBounds.data(), dTailBounds, boundsBytes,
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(rTailOff.data(), dTailOff,
                   (static_cast<size_t>(nTok) + 1) * sizeof(int32_t),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(rTailList.data(), dTailList, n * sizeof(int32_t),
                   cudaMemcpyDeviceToHost);
        bool pass = ok;
        if (!ok) std::fprintf(stderr, "device error: %s\n", err.c_str());
        if (pass) pass = rLargeBounds == ref.largeBounds &&
                         rTailBounds == ref.tailBounds;
        if (pass) {
            pass = rLargeTok.size() >= ref.largeTok.size() &&
                   std::equal(ref.largeTok.begin(), ref.largeTok.end(),
                              rLargeTok.begin()) &&
                   std::equal(ref.largeDst.begin(), ref.largeDst.end(),
                              rLargeDst.begin()) &&
                   std::equal(ref.tailTok.begin(), ref.tailTok.end(),
                              rTailTok.begin()) &&
                   std::equal(ref.tailDst.begin(), ref.tailDst.end(),
                              rTailDst.begin()) &&
                   rTailOff == ref.tailOff &&
                   std::equal(ref.tailList.begin(), ref.tailList.end(),
                              rTailList.begin());
        }
        if (!pass) ++fails;
        std::printf("[route] %-28s nTok=%u k=%u nExp=%u first=%u %s\n", name,
                    nTok, k, nExp, firstExp, pass ? "PASS" : "FAIL");
        cudaFree(dIds);
        cudaFree(dLargeTok);
        cudaFree(dLargeDst);
        cudaFree(dLargeBounds);
        cudaFree(dTailTok);
        cudaFree(dTailDst);
        cudaFree(dTailBounds);
        cudaFree(dTailOff);
        cudaFree(dTailList);
        cudaFree(dTailCursor);
        cudaFree(dCounts);
    }

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    checkShape("layer-split", 512, 8, 256, 0, 8, 1);
    checkShape("expert-split-low", 512, 8, 128, 0, 8, 2);
    checkShape("expert-split-high", 512, 8, 128, 128, 8, 3);
    checkShape("short-8", 8, 8, 256, 0, 8, 4);
    checkShape("single-token", 1, 8, 256, 0, 8, 5);
    std::printf("%s\n", fails == 0 ? "batch route grouping PASS" : "batch route grouping FAIL");
    return fails == 0 ? 0 : 1;
}
