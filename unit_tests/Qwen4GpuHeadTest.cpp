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

// GPU probe for the Stage 1 qwen4 shared LM head.  It is deliberately gated on
// TINYCODER_QWEN4_MODEL_PATH and a visible CUDA device so the ordinary CPU
// suite skips it; run it on the two-card box with the qwen4 checkpoint.
// Normal arms: head nRows=1 and nRows=2 vs the CPU Q6_K matMulVec.  The
// TINYCODER_INT8_Q6K=0 / TINYCODER_INT8_GEMM=0 arms expect nRows=1 to be
// Refused (the capability preflight) while nRows=2 still runs through
// gemmGrouped's per-token Q8_K fallback.  A TINYCODER_QWEN4_GPU_CACHE_MB
// below the head size expects Refused for both shapes.

#include <gtest/gtest.h>

#ifdef USE_CUDA

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "IModelLoader.hpp"
#include "Int8Gemm.hpp"
#include "Model.hpp"
#include "gpu/Qwen4Head.hpp"
#include "GPUCompute.hpp"

namespace {

    std::array<uint32_t, 5> topFive(const std::vector<float> &v) {
        std::vector<uint32_t> idx(v.size());
        std::iota(idx.begin(), idx.end(), 0u);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](uint32_t a, uint32_t b) { return v[a] > v[b]; });
        std::array<uint32_t, 5> out{};
        for (size_t i = 0; i < out.size(); ++i) out[i] = idx[i];
        return out;
    }

    // True when TINYCODER_QWEN4_GPU_CACHE_MB is smaller than the LM-head
    // matrix itself, so the head must return Refused rather than stream.  The
    // comparison is against the real head bytes, not a guessed threshold: a
    // budget between the head size and any round number would otherwise make
    // the test expect a refusal the head does not owe.
    bool tinyCacheBudget(const tinycoder::QuantizedMatrix &lm) {
        const char *e = std::getenv("TINYCODER_QWEN4_GPU_CACHE_MB");
        if (e == nullptr || e[0] == '\0') return false;
        const uint64_t bs = tinycoder::ggmlBlockSize(lm.type);
        const uint64_t ts = tinycoder::ggmlTypeSize(lm.type);
        if (bs == 0 || ts == 0) return false;
        const uint64_t rowBytes =
                ((static_cast<uint64_t>(lm.cols) + bs - 1) / bs) * ts;
        const uint64_t headBytes = static_cast<uint64_t>(lm.rows) * rowBytes;
        const uint64_t budget =
                static_cast<uint64_t>(std::atoll(e)) * 1024ull * 1024ull;
        return budget < headBytes;
    }

    void expectTop5Match(const std::vector<float> &cpu,
                         const std::vector<float> &gpu, uint32_t row,
                         uint32_t V) {
        const std::vector<float> c(cpu.begin() + row * V,
                                   cpu.begin() + (row + 1) * V);
        const std::vector<float> g(gpu.begin() + row * V,
                                   gpu.begin() + (row + 1) * V);
        const auto ct = topFive(c);
        const auto gt = topFive(g);
        EXPECT_EQ(ct[0], gt[0]) << "row " << row;
        for (size_t i = 0; i < ct.size(); ++i) {
            EXPECT_EQ(ct[i], gt[i]) << "row " << row << " top-5 rank " << i;
        }
        float maxAbs = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            maxAbs = std::max(maxAbs, std::fabs(c[i] - g[i]));
        }
        std::fprintf(stderr, "[qwen4-head] row=%u maxAbsDiff=%g\n", row,
                     maxAbs);
    }

    class Qwen4GpuHead : public ::testing::Test {
    protected:
        void SetUp() override {
            const char *path = std::getenv("TINYCODER_QWEN4_MODEL_PATH");
            if (path == nullptr || path[0] == '\0') {
                GTEST_SKIP() << "TINYCODER_QWEN4_MODEL_PATH is not set";
            }
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
                GTEST_SKIP() << "no visible CUDA device";
            }
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
            ASSERT_TRUE(model_.load(path, &loadErr_)) << loadErr_;
            lm_ = &model_.debugGetLMHead();
            ASSERT_FALSE(lm_->empty());
            ASSERT_GT(lm_->rows, 0u);
            ASSERT_GT(lm_->cols, 0u);
        }

        tinycoder::Model model_;
        std::string loadErr_;
        const tinycoder::QuantizedMatrix *lm_ = nullptr;
    };

}// namespace

TEST_F(Qwen4GpuHead, HostHeadMatchesCpuTop5) {
    const uint32_t H = lm_->cols;
    const uint32_t V = lm_->rows;
    std::vector<float> hidden(H);
    for (uint32_t i = 0; i < H; ++i) {
        hidden[i] = 0.001f * (static_cast<int>(i % 17u) - 8);
    }
    std::vector<float> cpuLogits(V);
    std::vector<float> gpuLogits(V);
    lm_->matMulVec(hidden.data(), cpuLogits.data());

    const auto st = model_.qwen4GpuLmHeadHost(hidden.data(), 1, gpuLogits.data(),
                                              loadErr_);
    if (!tinycoder::gpu::int8GemvQ6KUsable() || tinyCacheBudget(*lm_)) {
        EXPECT_EQ(st, tinycoder::gpu::Qwen4LmHeadStatus::Refused) << loadErr_;
        return;
    }
    ASSERT_EQ(st, tinycoder::gpu::Qwen4LmHeadStatus::Ok) << loadErr_;
    expectTop5Match(cpuLogits, gpuLogits, 0u, lm_->rows);
}

TEST_F(Qwen4GpuHead, HostHeadTwoRows) {
    const uint32_t H = lm_->cols;
    const uint32_t V = lm_->rows;
    std::vector<float> hidden(static_cast<size_t>(2) * H);
    for (uint32_t row = 0; row < 2; ++row) {
        for (uint32_t i = 0; i < H; ++i) {
            hidden[static_cast<size_t>(row) * H + i] =
                    0.001f * (static_cast<int>((i + row * 7u) % 17u) - 8);
        }
    }
    std::vector<float> cpuLogits(static_cast<size_t>(2) * V);
    std::vector<float> gpuLogits(static_cast<size_t>(2) * V);
    for (uint32_t row = 0; row < 2; ++row) {
        lm_->matMulVec(hidden.data() + static_cast<size_t>(row) * H,
                       cpuLogits.data() + static_cast<size_t>(row) * V);
    }

    const auto st = model_.qwen4GpuLmHeadHost(hidden.data(), 2, gpuLogits.data(),
                                              loadErr_);
    if (tinyCacheBudget(*lm_)) {
        EXPECT_EQ(st, tinycoder::gpu::Qwen4LmHeadStatus::Refused) << loadErr_;
        return;
    }
    ASSERT_EQ(st, tinycoder::gpu::Qwen4LmHeadStatus::Ok) << loadErr_;
    expectTop5Match(cpuLogits, gpuLogits, 0u, lm_->rows);
    expectTop5Match(cpuLogits, gpuLogits, 1u, lm_->rows);
}


TEST_F(Qwen4GpuHead, HostHeadBatchedRows) {
    const uint32_t H = lm_->cols;
    const uint32_t V = lm_->rows;
    for (uint32_t nRows: {3u, 4u, 7u, 8u}) {
        std::vector<float> hidden(static_cast<size_t>(nRows) * H);
        for (uint32_t row = 0; row < nRows; ++row) {
            for (uint32_t i = 0; i < H; ++i) {
                hidden[static_cast<size_t>(row) * H + i] =
                        0.001f * (static_cast<int>((i + row * 7u) % 17u) - 8);
            }
        }
        std::vector<float> cpuLogits(static_cast<size_t>(nRows) * V);
        std::vector<float> gpuLogits(static_cast<size_t>(nRows) * V);
        for (uint32_t row = 0; row < nRows; ++row) {
            lm_->matMulVec(hidden.data() + static_cast<size_t>(row) * H,
                           cpuLogits.data() + static_cast<size_t>(row) * V);
        }
        const auto st = model_.qwen4GpuLmHeadHost(
                hidden.data(), nRows, gpuLogits.data(), loadErr_);
        if (tinyCacheBudget(*lm_)) {
            EXPECT_EQ(st, tinycoder::gpu::Qwen4LmHeadStatus::Refused) << loadErr_;
            return;
        }
        ASSERT_EQ(st, tinycoder::gpu::Qwen4LmHeadStatus::Ok) << loadErr_
                                                             << " nRows=" << nRows;
        for (uint32_t row = 0; row < nRows; ++row) {
            expectTop5Match(cpuLogits, gpuLogits, row, V);
        }
    }
}

TEST_F(Qwen4GpuHead, TargetBatchHeadMatchesGemvStream) {
    const uint32_t H = lm_->cols;
    const uint32_t V = lm_->rows;
    const uint32_t bs = tinycoder::ggmlBlockSize(lm_->type);
    const uint32_t ts = tinycoder::ggmlTypeSize(lm_->type);
    const uint32_t rowBytes =
            static_cast<uint32_t>(((static_cast<uint64_t>(H) + bs - 1) / bs) * ts);
    const uint32_t nRows = 7;
    std::vector<float> hidden(static_cast<size_t>(nRows) * H);
    for (uint32_t row = 0; row < nRows; ++row) {
        for (uint32_t i = 0; i < H; ++i) {
            hidden[static_cast<size_t>(row) * H + i] =
                    0.001f * (static_cast<int>((i + row * 7u) % 17u) - 8);
        }
    }
    tinycoder::gpu::GPUModel gpu;
    std::string err;
    std::vector<float> stream(static_cast<size_t>(nRows) * V);
    for (uint32_t row = 0; row < nRows; ++row) {
        ASSERT_TRUE(gpu.gemvStream(lm_->type, lm_->data.data(), rowBytes, 0, V,
                                   H, hidden.data() + static_cast<size_t>(row) * H,
                                   stream.data() + static_cast<size_t>(row) * V,
                                   err))
                << err;
    }
    void *dx = nullptr;
    ASSERT_EQ(cudaMalloc(&dx, hidden.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dx, hidden.data(), hidden.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    std::vector<float> head(static_cast<size_t>(nRows) * V);
    const auto st = gpu.qwen4LmHeadDev(
            nRows, static_cast<const float *>(dx), lm_->type, lm_->data.data(),
            rowBytes, V, H, head.data(), err, /*q8kPath=*/false);
    cudaFree(dx);
    ASSERT_EQ(st, tinycoder::gpu::Qwen4LmHeadStatus::Ok) << err;
    float maxDiff = 0.0f;
    for (size_t i = 0; i < head.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(head[i] - stream[i]));
    }
    EXPECT_EQ(maxDiff, 0.0f);

    // The token head takes the same numeric route as gemvStream's Q8_1 GEMV.
    void *dx1 = nullptr;
    ASSERT_EQ(cudaMalloc(&dx1, static_cast<size_t>(H) * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dx1, hidden.data(),
                         static_cast<size_t>(H) * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    std::vector<float> head1(static_cast<size_t>(V));
    const auto st1 = gpu.qwen4LmHeadDev(
            1, static_cast<const float *>(dx1), lm_->type, lm_->data.data(),
            rowBytes, V, H, head1.data(), err, /*q8kPath=*/false);
    cudaFree(dx1);
    ASSERT_EQ(st1, tinycoder::gpu::Qwen4LmHeadStatus::Ok) << err;
    float maxDiff1 = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        maxDiff1 = std::max(maxDiff1, std::fabs(head1[i] - stream[i]));
    }
    EXPECT_EQ(maxDiff1, 0.0f);
}

#endif
