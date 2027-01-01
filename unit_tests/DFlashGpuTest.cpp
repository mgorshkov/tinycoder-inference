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

// DFlash target tap capture and lazy stage tests. These are test-only CUDA
// probes that exercise the resident Muse engine directly; the generation
// integration lives in ModelTest.

#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "DFlashLoader.hpp"
#include "GGMLDequantize.hpp"
#include "GGUFLoader.hpp"
#include "Model.hpp"
#include "SharedTestEnv.hpp"
#include "gpu/DFlashGpu.hpp"
#include "gpu/DFlashKernels.hpp"
#include "gpu/MuseGpu.hpp"

using namespace tinycoder;
using tinycoder::Model;
using tinycoder::musegpu::Resident;
using tinycoder::musegpu::TapSink;

// The split stages share one layout helper. Its local/global decision must use
// the absolute layer (26..51 on stage 1), not the stage-local block index:
// indexing the pattern at 0 turns absolute layer 27 into a local ring while
// the block's attention is global, so a prompt past that ring reads another
// layer's K/V or runs off the allocation.
TEST(MuseKvSlotMapTest, SplitStageIndexesPatternByAbsoluteLayer) {
    std::vector<bool> pattern;
    for (uint32_t layer = 0; layer < 52; ++layer) {
        pattern.push_back((layer % 4u) != 3u);
    }
    const uint32_t maxSeqLen = 4096u;
    const uint32_t localRing = 2048u + 512u - 1u;
    std::vector<uint32_t> rows;
    std::vector<uint32_t> offsets;
    const uint32_t total = tinycoder::musegpu::computeKvSlotRows(
            pattern, 26u, 26u, maxSeqLen, localRing, rows, offsets);
    ASSERT_EQ(rows.size(), 26u);
    ASSERT_EQ(offsets.size(), 26u);
    uint32_t expectedTotal = 0;
    for (uint32_t l = 0; l < 26; ++l) {
        const uint32_t layer = 26u + l;
        const bool local = (layer % 4u) != 3u;
        EXPECT_EQ(rows[l], local ? localRing : maxSeqLen)
                << "stage-local block " << l << " (absolute layer " << layer << ")";
        EXPECT_EQ(offsets[l], expectedTotal) << "stage-local block " << l;
        expectedTotal += rows[l];
    }
    EXPECT_EQ(total, expectedTotal);
}

// End-to-end guard for the stage-1 layout: a split target whose prefill crosses
// the 2,559-row local ring (2048 window + 512-row chunk - 1) used to read past
// absolute layer 51's undersized K/V segment and drop the request to the CPU.
TEST(MuseSplitLongPrefillTest, PrefillPastLocalRingUsesGpu) {
    if (!SharedTestEnv::modelLoaded ||
        SharedTestEnv::config.architecture != ARCH_MUSE_GLIMMER) {
        GTEST_SKIP() << "requires a Muse-Glimmer TINYCODER_MODEL_PATH";
    }
    tinycoder::Model m;
    ASSERT_TRUE(m.setContextLength(4096));
    const char *prev = std::getenv("TINYCODER_GPUS");
    const bool hadPrev = prev != nullptr;
    const std::string prevVal = hadPrev ? prev : std::string();
    ::setenv("TINYCODER_GPUS", "2", 1);
    std::string err;
    const bool loaded = m.load(SharedTestEnv::modelPath, &err);
    if (hadPrev) {
        ::setenv("TINYCODER_GPUS", prevVal.c_str(), 1);
    } else {
        ::unsetenv("TINYCODER_GPUS");
    }
    ASSERT_TRUE(loaded) << err;
    ASSERT_EQ(m.contextPlan().seqLen, 4096u);
    m.clearKVCache();
    const std::vector<int32_t> tokens(2600u, 1);
    int polls = 0;
    m.armAbortPredicate([&polls] {
        ++polls;
        return false;
    });
    const auto logits = m.forward(tokens, false);
    m.armAbortPredicate(nullptr);
    ASSERT_GE(logits.size(), m.config().vocabSize);
    EXPECT_TRUE(m.gpuPathActive());
    // The shim's abort predicate doubles as the GPU path's prefill-progress
    // event (native callback.go noteProgress). A Muse GPU prefill that never
    // polls it lets the gateway's no-token watchdog cancel a healthy long
    // prompt. At least one chunk must poll it.
    EXPECT_GT(polls, 0);
    for (uint32_t i = 0; i < m.config().vocabSize; ++i) {
        ASSERT_TRUE(std::isfinite(logits.get(i))) << "logit " << i;
    }
}

// The per-token decode attention must apply each block's local ring/window. It
// used to call launchAttentionSplit with the default swa=false/ring=0, so a
// local block indexed its 2,559-row ring with absolute positions and read far
// outside its segment once the position passed the ring. Position 65,000 makes
// that overread tens of MB past the stage allocation, which is an unambiguous
// CUDA failure instead of silent garbage.
TEST(MuseSplitTokenTest, DecodePastLocalRingIsSafe) {
    if (!SharedTestEnv::modelLoaded ||
        SharedTestEnv::config.architecture != ARCH_MUSE_GLIMMER) {
        GTEST_SKIP() << "requires a Muse-Glimmer TINYCODER_MODEL_PATH";
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        cudaGetLastError();
        GTEST_SKIP() << "requires two CUDA devices";
    }
    int toOne = 0;
    int toZero = 0;
    if (cudaDeviceCanAccessPeer(&toOne, 0, 1) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&toZero, 1, 0) != cudaSuccess || !toOne || !toZero) {
        cudaGetLastError();
        GTEST_SKIP() << "requires peer access between both cards";
    }
    cudaSetDevice(0);
    cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
    if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    cudaSetDevice(1);
    cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
    if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    cudaSetDevice(0);
    ASSERT_TRUE(e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled);
    ASSERT_TRUE(e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);

    constexpr uint32_t kContext = 65536u;
    constexpr uint32_t kPos = 65000u;
    const auto &layers = SharedTestEnv::model->debugGetLayers();
    const uint32_t nLayers = static_cast<uint32_t>(layers.size());
    const uint32_t split = nLayers / 2u;
    Resident R0;
    Resident R1;
    std::string err;
    ASSERT_TRUE(tinycoder::musegpu::build(R0, *SharedTestEnv::model, err, kContext, 0u,
                                          split, 0u))
            << err;
    const uint32_t twins0 = static_cast<uint32_t>(R0.fp16TwinLayers.size());
    const uint32_t budget = twins0 < 49u ? 49u - twins0 : 0u;
    ASSERT_TRUE(tinycoder::musegpu::build(R1, *SharedTestEnv::model, err, kContext, split,
                                          nLayers, budget))
            << err;
    std::vector<float> logits(SharedTestEnv::config.vocabSize, 0.0f);
    const int32_t token = 1;
    const int rc0 = tinycoder::musegpu::enqueueToken(
            R0, *SharedTestEnv::model, &token, 1u, kPos, false, nullptr, err, nullptr,
            true, false, nullptr);
    const int rc1 = rc0 == 1 ? tinycoder::musegpu::enqueueToken(
                                       R1, *SharedTestEnv::model, &token, 1u, kPos, false,
                                       logits.data(), err, nullptr, false, true, R0.dHidden)
                             : -1;
    cudaSetDevice(0);
    tinycoder::musegpu::clear(R0);
    cudaSetDevice(1);
    tinycoder::musegpu::clear(R1);
    cudaSetDevice(0);
    EXPECT_EQ(rc0, 1) << err;
    EXPECT_EQ(rc1, 1) << err;
}

namespace {

    const std::array<uint32_t, 5> kMuseTaps = {2, 14, 26, 38, 50};

    struct TapCollect {
        uint32_t layers = 5;
        uint32_t hidden = 0;
        std::vector<float> values;
        std::vector<uint32_t> rows;
        std::vector<uint32_t> positions;

        void clear() {
            values.clear();
            rows.clear();
            positions.clear();
            hidden = 0;
        }
    };

    bool collectTaps(void *ctx, const float *taps, uint32_t rows, uint32_t pos,
                     uint32_t hidden, void *stream) {
        auto *c = static_cast<TapCollect *>(ctx);
        if (c->hidden == 0) c->hidden = hidden;
        if (c->hidden != hidden) return false;
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const size_t count = static_cast<size_t>(rows) * c->layers * hidden;
        const size_t base = c->values.size();
        c->values.resize(base + count);
        if (cudaMemcpy(c->values.data() + base, taps, count * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        c->rows.push_back(rows);
        c->positions.push_back(pos);
        return true;
    }

    std::vector<int32_t> makePrompt(uint32_t n, uint32_t salt = 0) {
        std::vector<int32_t> p(n);
        for (uint32_t i = 0; i < n; ++i) {
            p[i] = static_cast<int32_t>((i + salt) % 2000 + 1);
        }
        return p;
    }

}// namespace

class MuseDflashTest : public ::testing::Test {
protected:
    static Resident R;
    static bool museTarget;
    static bool built;

    static void SetUpTestSuite() {
        museTarget = SharedTestEnv::modelLoaded && SharedTestEnv::model != nullptr &&
                     SharedTestEnv::config.architecture == tinycoder::ARCH_MUSE_GLIMMER;
        if (!museTarget) return;
        // This suite builds its own target Resident because it exercises the
        // raw engine tap API. If another Muse test already built the shared
        // resident, there is not room for a second 20 GiB target; skip rather
        // than OOM the rest of the suite.
        size_t freeBytes = 0, totalBytes = 0;
        if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess) {
            const size_t need = 21ull * 1024 * 1024 * 1024;
            if (freeBytes < need) {
                std::fprintf(stderr,
                             "[MuseDflashTest] skip: %.1f GiB free, need 21 GiB for a "
                             "second target resident\n",
                             static_cast<double>(freeBytes) / (1024.0 * 1024.0 * 1024.0));
                museTarget = false;
                return;
            }
        }
        std::string err;
        built = tinycoder::musegpu::build(R, *SharedTestEnv::model, err);
        if (!built) {
            std::fprintf(stderr, "[MuseDflashTest] target GPU build failed: %s\n",
                         err.c_str());
        }
    }

    static void TearDownTestSuite() {
        if (built) tinycoder::musegpu::clear(R);
        built = false;
    }

    void SetUp() override {
        if (!museTarget) GTEST_SKIP() << "requires a Muse target model";
        ASSERT_TRUE(built);
        tinycoder::musegpu::freeDflashTapStage(R);
        tinycoder::musegpu::reset(R);
    }

    void TearDown() override {
        if (built) tinycoder::musegpu::freeDflashTapStage(R);
    }

    static bool allocateTaps() {
        std::string err;
        return tinycoder::musegpu::allocateDflashTapStage(R, kMuseTaps.data(),
                                                          static_cast<uint32_t>(kMuseTaps.size()),
                                                          512u, err);
    }

    static bool runPrompt(const std::vector<int32_t> &tokens, TapSink *tap,
                          std::vector<float> &logits) {
        logits.assign(SharedTestEnv::config.vocabSize, 0.0f);
        std::string err;
        const int rc = tinycoder::musegpu::enqueuePrefill(
                R, *SharedTestEnv::model, tokens.data(),
                static_cast<uint32_t>(tokens.size()), 0u, logits.data(), err,
                false, nullptr, tap);
        if (rc != 1) {
            std::fprintf(stderr, "[MuseDflashTest] enqueuePrefill failed: %s\n",
                         err.c_str());
            return false;
        }
        return true;
    }
};

Resident MuseDflashTest::R;
bool MuseDflashTest::museTarget = false;
bool MuseDflashTest::built = false;

TEST_F(MuseDflashTest, TapCaptureIsSideEffectFree) {
    const std::vector<int32_t> prompt = makePrompt(4);
    std::vector<float> noTapLogits;
    ASSERT_TRUE(runPrompt(prompt, nullptr, noTapLogits));
    tinycoder::musegpu::reset(R);
    ASSERT_TRUE(allocateTaps());
    TapCollect collect;
    TapSink sink{collectTaps, &collect, false};
    std::vector<float> tapLogits;
    ASSERT_TRUE(runPrompt(prompt, &sink, tapLogits));
    ASSERT_EQ(noTapLogits.size(), tapLogits.size());
    for (size_t i = 0; i < noTapLogits.size(); ++i) {
        ASSERT_EQ(noTapLogits[i], tapLogits[i]) << "logit " << i;
    }
}

TEST_F(MuseDflashTest, TapCaptureLayerOrder) {
    ASSERT_TRUE(allocateTaps());
    ASSERT_EQ(R.dflashTapLayers, (std::vector<uint32_t>{2, 14, 26, 38, 50}));
    TapCollect collect;
    TapSink sink{collectTaps, &collect, false};
    std::vector<float> logits;
    ASSERT_TRUE(runPrompt(makePrompt(4), &sink, logits));
    ASSERT_EQ(collect.rows.size(), 4u);
    for (uint32_t i = 0; i < collect.rows.size(); ++i) {
        EXPECT_EQ(collect.rows[i], 1u);
        EXPECT_EQ(collect.positions[i], i);
    }
    EXPECT_EQ(collect.values.size(), 4u * 5u * R.hidden);
}

TEST_F(MuseDflashTest, TapCaptureMultiChunkAndRemainder) {
    ASSERT_TRUE(allocateTaps());
    TapCollect collect;
    TapSink sink{collectTaps, &collect, false};
    std::vector<float> logits;
    ASSERT_TRUE(runPrompt(makePrompt(1024), &sink, logits));
    ASSERT_EQ(collect.rows.size(), 2u);
    EXPECT_EQ(collect.rows[0], 512u);
    EXPECT_EQ(collect.rows[1], 512u);
    EXPECT_EQ(collect.positions[0], 0u);
    EXPECT_EQ(collect.positions[1], 512u);
    EXPECT_EQ(collect.values.size(), 1024u * 5u * R.hidden);

    tinycoder::musegpu::reset(R);
    collect.clear();
    ASSERT_TRUE(runPrompt(makePrompt(406), &sink, logits));
    ASSERT_EQ(collect.rows.size(), 23u);
    ASSERT_EQ(collect.rows[0], 384u);
    EXPECT_EQ(collect.positions[0], 0u);
    uint64_t total = 0;
    for (size_t i = 0; i < collect.rows.size(); ++i) {
        total += collect.rows[i];
        if (i > 0) {
            EXPECT_EQ(collect.rows[i], 1u);
            EXPECT_EQ(collect.positions[i], 384u + static_cast<uint32_t>(i - 1));
        }
    }
    EXPECT_EQ(total, 406u);
    EXPECT_EQ(collect.values.size(), 406u * 5u * R.hidden);
}

TEST_F(MuseDflashTest, AllLogitsDefersTaps) {
    ASSERT_TRUE(allocateTaps());
    const std::vector<int32_t> prompt = makePrompt(16);
    std::vector<float> logitsAll(static_cast<size_t>(prompt.size()) *
                                 SharedTestEnv::config.vocabSize);
    TapCollect collect;
    TapSink sink{collectTaps, &collect, true};
    std::string err;
    const int rc = tinycoder::musegpu::enqueuePrefill(
            R, *SharedTestEnv::model, prompt.data(),
            static_cast<uint32_t>(prompt.size()), 0u, nullptr, err, true,
            logitsAll.data(), &sink);
    ASSERT_EQ(rc, 1) << err;
    EXPECT_TRUE(collect.rows.empty());
    EXPECT_EQ(R.dflashDeferredRows, 16u);
    EXPECT_EQ(R.dflashDeferredPos, 0u);
}

TEST_F(MuseDflashTest, TapCaptureCpuParity) {
    if (std::getenv("TINYCODER_TEST_SLOW") == nullptr) {
        GTEST_SKIP() << "set TINYCODER_TEST_SLOW=1 for the CPU reference";
    }
    const std::vector<int32_t> prompt = makePrompt(4);
    ASSERT_TRUE(allocateTaps());
    TapCollect collect;
    TapSink sink{collectTaps, &collect, false};
    std::vector<float> logits;
    ASSERT_TRUE(runPrompt(prompt, &sink, logits));
    ASSERT_EQ(collect.rows.size(), 4u);
    const auto cpu = SharedTestEnv::model->debugMuseLayerInputs(
            prompt, std::vector<uint32_t>(kMuseTaps.begin(), kMuseTaps.end()));
    ASSERT_EQ(cpu.size(), 5u);
    double maxAbs = 0.0;
    double sumSq = 0.0;
    uint64_t count = 0;
    const uint64_t perLayerCount = static_cast<uint64_t>(prompt.size()) * R.hidden;
    for (uint32_t t = 0; t < 5; ++t) {
        ASSERT_EQ(cpu[t].size(), prompt.size() * R.hidden);
        double sameSq = 0.0;
        for (uint32_t s = 0; s < prompt.size(); ++s) {
            const float *gpuTap = collect.values.data() +
                                  (static_cast<size_t>(s) * 5u + t) * R.hidden;
            const float *cpuTap = cpu[t].data() + static_cast<size_t>(s) * R.hidden;
            for (uint32_t d = 0; d < R.hidden; ++d) {
                const double diff = std::fabs(static_cast<double>(gpuTap[d]) - cpuTap[d]);
                maxAbs = std::max(maxAbs, diff);
                sameSq += diff * diff;
                sumSq += diff * diff;
                ++count;
            }
        }
        // The same-layer rms must be smaller than every cross-layer rms; a
        // swapped layer index/buffer shows up here even if the int8 band is
        // loose. The GPU's int8 activation quantization is the only expected
        // difference.
        double minCrossSq = 1e300;
        for (uint32_t u = 0; u < 5; ++u) {
            if (u == t) continue;
            double crossSq = 0.0;
            for (uint32_t s = 0; s < prompt.size(); ++s) {
                const float *gpuTap = collect.values.data() +
                                      (static_cast<size_t>(s) * 5u + t) * R.hidden;
                const float *cpuTap = cpu[u].data() + static_cast<size_t>(s) * R.hidden;
                for (uint32_t d = 0; d < R.hidden; ++d) {
                    const double diff = static_cast<double>(gpuTap[d]) - cpuTap[d];
                    crossSq += diff * diff;
                }
            }
            minCrossSq = std::min(minCrossSq, crossSq);
        }
        EXPECT_LT(std::sqrt(sameSq / static_cast<double>(perLayerCount)),
                  std::sqrt(minCrossSq / static_cast<double>(perLayerCount)))
                << "GPU tap layer " << t << " matched CPU layer " << t
                << " worse than another requested layer";
    }
    const double rms = std::sqrt(sumSq / static_cast<double>(count));
    std::printf("[MuseDflashTest] tap CPU/GPU maxAbs=%.6f rms=%.6f\n", maxAbs, rms);
    // Measured on the 22 GB 2080 Ti, 4-token prompt, 2026-12-26:
    // maxAbs=7.279053, rms=0.294829. The GPU target uses int8 activation
    // quantization; the CPU reference is full precision. The gate is twice the
    // measured maxAbs band, plus the cross-layer correlation test above.
    EXPECT_LE(maxAbs, 14.6);
}

TEST_F(MuseDflashTest, BasePathHasNoTapStage) {
    EXPECT_EQ(R.dflashTapStage, nullptr);
    EXPECT_TRUE(R.dflashTapLayers.empty());
}

TEST_F(MuseDflashTest, LazyStageKeepsTwins) {
    uint32_t twinsBefore = 0;
    for (const auto &b: R.blocks) {
        if (b.fp16QGate != nullptr) ++twinsBefore;
    }
    ASSERT_TRUE(allocateTaps());
    uint32_t twinsAfter = 0;
    for (const auto &b: R.blocks) {
        if (b.fp16QGate != nullptr) ++twinsAfter;
    }
    EXPECT_EQ(twinsAfter, twinsBefore);
    EXPECT_NE(R.dflashTapStage, nullptr);
}

class MuseDflashModelTest : public ::testing::Test {
protected:
    static void deviceMem(int device, size_t &freeBytes, size_t &totalBytes) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device);
        cudaMemGetInfo(&freeBytes, &totalBytes);
        cudaSetDevice(prev);
    }

    void SetUp() override {
        if (!SharedTestEnv::modelLoaded || SharedTestEnv::model == nullptr ||
            SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER) {
            GTEST_SKIP() << "requires a Muse target model";
        }
        SharedTestEnv::model->setDflashCapture(false);
        SharedTestEnv::model->clearKVCache();
    }

    void TearDown() override {
        if (SharedTestEnv::model != nullptr) {
            SharedTestEnv::model->setDflashCapture(false);
            SharedTestEnv::model->clearKVCache();
        }
    }
};

TEST_F(MuseDflashModelTest, BuildsSelfContainedOnSecondCard) {
    auto &m = *SharedTestEnv::model;
    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    auto logits = m.forward(prompt, false);
    ASSERT_EQ(logits.size(), SharedTestEnv::config.vocabSize);

    size_t free0Base = 0, total0 = 0;
    deviceMem(0, free0Base, total0);

    ASSERT_TRUE(m.setDflashCapture(true));
    EXPECT_TRUE(m.dflashAvailable());

    size_t free0On = 0, total0On = 0;
    size_t free1On = 0, total1On = 0;
    deviceMem(0, free0On, total0On);
    deviceMem(1, free1On, total1On);
    EXPECT_LT(free0On, free0Base);
    EXPECT_LT(free1On, total1On - (2ull * 1024 * 1024 * 1024));

    ASSERT_TRUE(m.setDflashCapture(false));
    size_t free0Off = 0, total0Off = 0;
    deviceMem(0, free0Off, total0Off);
    EXPECT_GT(free0Off, free0On);
    EXPECT_GE(free0Off + (32ull * 1024 * 1024), free0Base);
    EXPECT_GE(free0Base + (32ull * 1024 * 1024), free0Off);
}

TEST_F(MuseDflashModelTest, TargetEmbeddingRaw) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    const int32_t token = 1234;
    const std::vector<float> gpu = m.debugDflashEmbedRaw(token);
    ASSERT_EQ(gpu.size(), SharedTestEnv::config.hiddenSize);

    const char *path = std::getenv("TINYCODER_MODEL_PATH");
    if (path == nullptr || path[0] == '\0') GTEST_SKIP() << "set TINYCODER_MODEL_PATH";
    GGUFLoader loader;
    if (!loader.load(path)) GTEST_SKIP() << "requires a target GGUF file";
    const TensorInfo *info = loader.getTensorInfo("token_embd.weight");
    ASSERT_NE(info, nullptr);
    ASSERT_EQ(info->type, static_cast<uint32_t>(GGML_TYPE_Q4_K));
    const uint8_t *data = loader.getTensor("token_embd.weight");
    ASSERT_NE(data, nullptr);
    const uint32_t hidden = SharedTestEnv::config.hiddenSize;
    const size_t rowBytes = static_cast<size_t>(hidden / 256u) * 144u;
    const std::vector<float> cpu =
            tinycoder::GGMLDequantize::dequantizeQ4_K(
                    data + static_cast<size_t>(token) * rowBytes, hidden);

    double maxAbs = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) {
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(gpu[i]) - cpu[i]));
    }
    std::printf("[MuseDflashModelTest] raw embedding maxAbs=%.8f\n", maxAbs);
    EXPECT_LT(maxAbs, 1e-4);
}

TEST_F(MuseDflashModelTest, FeatureEncoderMatchesCpu) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    const char *dpath = std::getenv("TINYCODER_DFLASH_PATH");
    if (dpath == nullptr || dpath[0] == '\0') {
        GTEST_SKIP() << "set TINYCODER_DFLASH_PATH";
    }
    tinycoder::dflash::Loader ref;
    std::string lerr;
    ASSERT_TRUE(ref.load(dpath, lerr)) << lerr;
    const auto &cfg = ref.config();
    const uint32_t hidden = cfg.hidden;
    const uint32_t kvRows = cfg.nKVHeads * cfg.headDim;
    const uint32_t rows = 1;
    const uint32_t pos = 7;
    const uint32_t layer = 0;
    const uint32_t tapWidth = 5u * hidden;
    std::vector<float> taps(static_cast<size_t>(rows) * tapWidth);
    for (size_t i = 0; i < taps.size(); ++i) {
        taps[i] = 0.01f * static_cast<float>((i * 37u) % 97u) - 0.48f;
    }
    std::vector<float> k;
    std::vector<float> v;
    const std::vector<float> h = m.debugDflashFeatures(taps, rows, pos, layer, k, v);
    ASSERT_EQ(h.size(), rows * hidden);
    ASSERT_EQ(k.size(), rows * kvRows);
    ASSERT_EQ(v.size(), rows * kvRows);

    const uint8_t *fc = static_cast<const uint8_t *>(ref.tensor("fc.weight"));
    const float *enc = reinterpret_cast<const float *>(ref.tensor("enc.output_norm.weight"));
    const uint32_t fcBlocks = tapWidth / 256u;
    const size_t fcRowBytes = static_cast<size_t>(fcBlocks) * 144u;
    std::vector<float> hCpu(rows * hidden, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < hidden; ++j) {
            const auto w = tinycoder::GGMLDequantize::dequantizeQ4_K(
                    fc + static_cast<size_t>(j) * fcRowBytes, tapWidth);
            double dot = 0.0;
            for (uint32_t i = 0; i < tapWidth; ++i) {
                dot += static_cast<double>(w[i]) * taps[r * tapWidth + i];
            }
            hCpu[r * hidden + j] = static_cast<float>(dot);
        }
        double sq = 0.0;
        for (uint32_t j = 0; j < hidden; ++j) {
            sq += static_cast<double>(hCpu[r * hidden + j]) * hCpu[r * hidden + j];
        }
        const float rms = 1.0f / std::sqrt(static_cast<float>(sq / hidden) + cfg.rmsEps);
        for (uint32_t j = 0; j < hidden; ++j) {
            hCpu[r * hidden + j] *= rms * enc[j];
        }
    }

    const uint32_t kBlocks = hidden / 256u;
    const size_t kRowBytes = static_cast<size_t>(kBlocks) * 144u;
    const uint8_t *wk = static_cast<const uint8_t *>(ref.tensor("blk.0.attn_k.weight"));
    const uint8_t *wv = static_cast<const uint8_t *>(ref.tensor("blk.0.attn_v.weight"));
    const float *kn = reinterpret_cast<const float *>(ref.tensor("blk.0.attn_k_norm.weight"));
    std::vector<float> kCpu(rows * kvRows, 0.0f);
    std::vector<float> vCpu(rows * kvRows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < kvRows; ++j) {
            const auto kw = tinycoder::GGMLDequantize::dequantizeQ4_K(
                    wk + static_cast<size_t>(j) * kRowBytes, hidden);
            const auto vw = tinycoder::GGMLDequantize::dequantizeQ4_K(
                    wv + static_cast<size_t>(j) * kRowBytes, hidden);
            double kd = 0.0, vd = 0.0;
            for (uint32_t i = 0; i < hidden; ++i) {
                const double hh = hCpu[r * hidden + i];
                kd += static_cast<double>(kw[i]) * hh;
                vd += static_cast<double>(vw[i]) * hh;
            }
            kCpu[r * kvRows + j] = static_cast<float>(kd);
            vCpu[r * kvRows + j] = static_cast<float>(vd);
        }
        for (uint32_t head = 0; head < cfg.nKVHeads; ++head) {
            float *kh = kCpu.data() + r * kvRows + head * cfg.headDim;
            double sq = 0.0;
            for (uint32_t d = 0; d < cfg.headDim; ++d) sq += static_cast<double>(kh[d]) * kh[d];
            const float rms = 1.0f / std::sqrt(static_cast<float>(sq / cfg.headDim) + cfg.rmsEps);
            for (uint32_t d = 0; d < cfg.headDim; ++d) {
                kh[d] *= rms * kn[d];
            }
            const uint32_t pairs = cfg.headDim / 2u;
            for (uint32_t j = 0; j < pairs; ++j) {
                const double theta =
                        std::pow(static_cast<double>(cfg.ropeTheta),
                                 -2.0 * static_cast<double>(j) / static_cast<double>(cfg.headDim));
                const double a = static_cast<double>(pos) * theta;
                const float c = static_cast<float>(std::cos(a));
                const float s = static_cast<float>(std::sin(a));
                const float x0 = kh[2u * j], x1 = kh[2u * j + 1u];
                kh[2u * j] = x0 * c - x1 * s;
                kh[2u * j + 1u] = x0 * s + x1 * c;
            }
        }
    }

    double maxH = 0.0, maxK = 0.0, maxV = 0.0;
    for (size_t i = 0; i < h.size(); ++i) maxH = std::max(maxH, std::fabs(static_cast<double>(h[i]) - hCpu[i]));
    for (size_t i = 0; i < k.size(); ++i) maxK = std::max(maxK, std::fabs(static_cast<double>(k[i]) - kCpu[i]));
    for (size_t i = 0; i < v.size(); ++i) maxV = std::max(maxV, std::fabs(static_cast<double>(v[i]) - vCpu[i]));
    std::printf("[MuseDflashModelTest] feature maxAbs h=%.6f k=%.6f v=%.6f\n", maxH, maxK, maxV);
    EXPECT_LT(maxH, 0.05);
    EXPECT_LT(maxK, 0.05);
    EXPECT_LT(maxV, 0.05);
}

TEST_F(MuseDflashModelTest, CommittedOnlyIngestion) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    const std::vector<int32_t> verify(8, 5);
    const uint32_t promptLen = static_cast<uint32_t>(prompt.size());
    for (uint32_t committed = 0; committed <= 8u; ++committed) {
        m.clearKVCache();
        auto plog = m.forward(prompt, false);
        ASSERT_EQ(plog.size(), SharedTestEnv::config.vocabSize);
        EXPECT_EQ(m.debugDflashValidEnd(), promptLen);
        auto alog = m.forward(verify, true);
        ASSERT_EQ(alog.size(), verify.size() * SharedTestEnv::config.vocabSize);
        EXPECT_EQ(m.debugDflashTargetDeferredRows(), verify.size());
        EXPECT_EQ(m.debugDflashValidEnd(), promptLen);
        ASSERT_TRUE(m.dflashSyncCommitted(committed));
        EXPECT_EQ(m.debugDflashValidEnd(), promptLen + committed);
        EXPECT_EQ(m.debugDflashTargetDeferredRows(), verify.size());
    }
}

TEST_F(MuseDflashModelTest, RingWrap) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    m.clearKVCache();
    const uint32_t hidden = SharedTestEnv::config.hiddenSize;
    const uint32_t tapWidth = 5u * hidden;
    auto fill = [&](std::vector<float> &taps, uint32_t rows, uint32_t pos) {
        taps.resize(static_cast<size_t>(rows) * tapWidth);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t i = 0; i < tapWidth; ++i) {
                const uint32_t x = (pos + r) * 131u + i * 17u;
                taps[static_cast<size_t>(r) * tapWidth + i] =
                        0.01f * static_cast<float>(x % 97u) - 0.48f;
            }
        }
    };
    std::vector<float> taps;
    for (uint32_t pos = 0; pos < 2048u; pos += 512u) {
        fill(taps, 512u, pos);
        ASSERT_TRUE(m.debugDflashIngestHostTaps(taps, 512u, pos));
    }
    EXPECT_EQ(m.debugDflashValidEnd(), 2048u);
    const auto k0 = m.debugDflashRingK(0, 0, 0);
    ASSERT_FALSE(k0.empty());
    for (uint32_t pos = 2048u; pos < 3000u; pos += 512u) {
        const uint32_t rows = std::min(512u, 3000u - pos);
        fill(taps, rows, pos);
        ASSERT_TRUE(m.debugDflashIngestHostTaps(taps, rows, pos));
    }
    EXPECT_EQ(m.debugDflashValidEnd(), 3000u);
    const auto k0After = m.debugDflashRingK(0, 0, 0);
    ASSERT_FALSE(k0After.empty());
    EXPECT_NE(k0, k0After);
    EXPECT_EQ(m.debugDflashRingK(0, 0, 2048), k0After);
    EXPECT_EQ(m.debugDflashRingK(0, 0, 2999), m.debugDflashRingK(0, 0, 951));
}

TEST_F(MuseDflashModelTest, PromptChunkOrder) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    m.clearKVCache();
    auto p1024 = m.forward(makePrompt(1024), false);
    ASSERT_EQ(p1024.size(), SharedTestEnv::config.vocabSize);
    EXPECT_EQ(m.debugDflashValidEnd(), 1024u);
    const auto k0 = m.debugDflashRingK(0, 0, 0);
    const auto k512 = m.debugDflashRingK(0, 0, 512);
    ASSERT_FALSE(k0.empty());
    ASSERT_FALSE(k512.empty());
    EXPECT_NE(k0, k512);

    m.clearKVCache();
    auto p406 = m.forward(makePrompt(406, 7), false);
    ASSERT_EQ(p406.size(), SharedTestEnv::config.vocabSize);
    EXPECT_EQ(m.debugDflashValidEnd(), 406u);
    EXPECT_FALSE(m.debugDflashRingK(0, 0, 384).empty());
}

TEST_F(MuseDflashModelTest, AnchorAlignment) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    m.clearKVCache();
    auto logits = m.forward(makePrompt(4), false);
    ASSERT_EQ(logits.size(), SharedTestEnv::config.vocabSize);
    EXPECT_EQ(m.debugDflashValidEnd(), 4u);
    EXPECT_TRUE(m.debugDflashAnchorValid(4u));
    EXPECT_FALSE(m.debugDflashAnchorValid(5u));
    // An uncommitted all-logits verification advances the target position but
    // not the drafter's committed end; the Model's anchor (kvCache.pos) is now
    // mismatched and must yield no draft.
    auto vlogits = m.forward({5}, true);
    ASSERT_EQ(vlogits.size(), SharedTestEnv::config.vocabSize);
    EXPECT_EQ(m.debugDflashValidEnd(), 4u);
    EXPECT_FALSE(m.debugDflashAnchorValid(5u));
    EXPECT_TRUE(m.dflashDraft(1, 7).empty());
}

namespace {

    constexpr uint32_t kAttnHeadDim = 128;

    std::vector<float> attentionCpu(const std::vector<float> &q,
                                    const std::vector<float> &kBlock,
                                    const std::vector<float> &vBlock,
                                    const std::vector<__half> &ringK,
                                    const std::vector<__half> &ringV,
                                    uint32_t rows, uint32_t nQ, uint32_t nKV,
                                    uint32_t contextEnd, uint32_t window,
                                    uint32_t ringPositions, float scale) {
        std::vector<float> out(static_cast<size_t>(rows) * nQ * kAttnHeadDim);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t qh = 0; qh < nQ; ++qh) {
                const uint32_t kvh = qh / (nQ / nKV);
                const float *qv = q.data() +
                                  (static_cast<size_t>(row) * nQ + qh) * kAttnHeadDim;
                const uint32_t p1 = contextEnd + row;
                const uint32_t start = p1 >= window ? p1 - window + 1u : 0u;
                std::vector<float> scores;
                std::vector<const float *> blockK;
                std::vector<const float *> blockV;
                std::vector<std::vector<float>> ringKf;
                std::vector<std::vector<float>> ringVf;
                for (uint32_t p0 = start; p0 < contextEnd; ++p0) {
                    const size_t base =
                            (static_cast<size_t>(kvh) * ringPositions +
                             p0 % ringPositions) *
                            kAttnHeadDim;
                    std::vector<float> kf(kAttnHeadDim), vf(kAttnHeadDim);
                    for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                        kf[d] = __half2float(ringK[base + d]);
                        vf[d] = __half2float(ringV[base + d]);
                    }
                    ringKf.push_back(kf);
                    ringVf.push_back(vf);
                }
                for (uint32_t b = 0; b < rows; ++b) {
                    blockK.push_back(
                            &kBlock[(static_cast<size_t>(b) * nKV + kvh) * kAttnHeadDim]);
                    blockV.push_back(
                            &vBlock[(static_cast<size_t>(b) * nKV + kvh) * kAttnHeadDim]);
                }
                float maxScore = -1.0e30f;
                for (const auto &kf: ringKf) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kAttnHeadDim; ++d) dot += qv[d] * kf[d];
                    scores.push_back(dot * scale);
                    maxScore = std::max(maxScore, scores.back());
                }
                for (const float *kf: blockK) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kAttnHeadDim; ++d) dot += qv[d] * kf[d];
                    scores.push_back(dot * scale);
                    maxScore = std::max(maxScore, scores.back());
                }
                double sum = 0.0;
                for (float sc: scores) sum += std::exp(static_cast<double>(sc - maxScore));
                float *ov = out.data() +
                            (static_cast<size_t>(row) * nQ + qh) * kAttnHeadDim;
                for (uint32_t i = 0; i < scores.size(); ++i) {
                    const double w = std::exp(static_cast<double>(scores[i] - maxScore)) / sum;
                    const float *vf = i < ringVf.size()
                                              ? ringVf[i].data()
                                              : blockV[i - ringVf.size()];
                    for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                        ov[d] += static_cast<float>(w * static_cast<double>(vf[d]));
                    }
                }
            }
        }
        return out;
    }

    struct GpuBuffer {
        void *p = nullptr;
        explicit GpuBuffer(size_t bytes) { cudaMalloc(&p, bytes); }
        ~GpuBuffer() {
            if (p != nullptr) cudaFree(p);
        }
        GpuBuffer(const GpuBuffer &) = delete;
        GpuBuffer &operator=(const GpuBuffer &) = delete;
    };

    bool runAttention(const std::vector<float> &q, const std::vector<float> &kb,
                      const std::vector<float> &vb, const std::vector<__half> &rk,
                      const std::vector<__half> &rv, std::vector<float> &out,
                      uint32_t rows, uint32_t nQ, uint32_t nKV, uint32_t contextEnd,
                      uint32_t window, uint32_t ringPositions, float scale) {
        GpuBuffer dq(q.size() * sizeof(float)), dkb(kb.size() * sizeof(float)),
                dvb(vb.size() * sizeof(float)), drk(rk.size() * sizeof(__half)),
                drv(rv.size() * sizeof(__half)), dout(out.size() * sizeof(float));
        if (dq.p == nullptr || dkb.p == nullptr || dvb.p == nullptr ||
            drk.p == nullptr || drv.p == nullptr || dout.p == nullptr)
            return false;
        cudaMemcpy(dq.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dkb.p, kb.data(), kb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dvb.p, vb.data(), vb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(drk.p, rk.data(), rk.size() * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(drv.p, rv.data(), rv.size() * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemset(dout.p, 0, out.size() * sizeof(float));
        std::string err;
        if (!tinycoder::dflash::launchDraftAttention(
                    static_cast<const float *>(dq.p),
                    static_cast<const float *>(dkb.p),
                    static_cast<const float *>(dvb.p), drk.p, drv.p,
                    static_cast<float *>(dout.p), rows, nQ, nKV, kAttnHeadDim,
                    contextEnd, window, ringPositions, scale, nullptr)) {
            return false;
        }
        cudaDeviceSynchronize();
        cudaMemcpy(out.data(), dout.p, out.size() * sizeof(float),
                   cudaMemcpyDeviceToHost);
        return true;
    }

}// namespace

TEST(DFlashAttentionTest, DraftAttentionMatchesCpu) {
    const uint32_t rows = 8, nQ = 4, nKV = 2, contextEnd = 16, window = 8,
                   ringPositions = 8;
    const float scale = 1.0f / std::sqrt(128.0f);
    std::vector<float> q(rows * nQ * kAttnHeadDim);
    std::vector<float> kb(rows * nKV * kAttnHeadDim);
    std::vector<float> vb(rows * nKV * kAttnHeadDim);
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = 0.01f * static_cast<float>((i * 13u) % 29u) - 0.14f;
    for (size_t i = 0; i < kb.size(); ++i) {
        kb[i] = 0.01f * static_cast<float>((i * 7u) % 23u) - 0.11f;
        vb[i] = 0.01f * static_cast<float>((i * 11u) % 31u) - 0.15f;
    }
    std::vector<__half> rk(nKV * ringPositions * kAttnHeadDim);
    std::vector<__half> rv(nKV * ringPositions * kAttnHeadDim);
    for (uint32_t kvh = 0; kvh < nKV; ++kvh) {
        for (uint32_t p = 8; p < 16; ++p) {
            const uint32_t slot = p % ringPositions;
            for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                const uint32_t idx =
                        (kvh * ringPositions + slot) * kAttnHeadDim + d;
                rk[idx] = __float2half(
                        0.01f * static_cast<float>((p * 7u + kvh * 3u + d) % 23u) - 0.11f);
                rv[idx] = __float2half(
                        0.01f * static_cast<float>((p * 5u + kvh * 9u + d) % 29u) - 0.14f);
            }
        }
    }
    std::vector<float> out(rows * nQ * kAttnHeadDim, 0.0f);
    ASSERT_TRUE(runAttention(q, kb, vb, rk, rv, out, rows, nQ, nKV, contextEnd,
                             window, ringPositions, scale));
    const auto ref = attentionCpu(q, kb, vb, rk, rv, rows, nQ, nKV, contextEnd,
                                  window, ringPositions, scale);
    double maxAbs = 0.0;
    for (size_t i = 0; i < out.size(); ++i)
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(out[i]) - ref[i]));
    std::printf("[DFlashAttentionTest] attention maxAbs=%.8f\n", maxAbs);
    EXPECT_LT(maxAbs, 1e-4);

    // Uniform key-set probe: zero scores, V encodes each key's absolute
    // position, so the output is the mean of exactly the visible positions.
    std::fill(q.begin(), q.end(), 0.0f);
    std::fill(kb.begin(), kb.end(), 0.0f);
    std::fill(rk.begin(), rk.end(), __float2half(0.0f));
    for (uint32_t kvh = 0; kvh < nKV; ++kvh) {
        for (uint32_t p = 8; p < 16; ++p) {
            const uint32_t slot = p % ringPositions;
            for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                rv[(kvh * ringPositions + slot) * kAttnHeadDim + d] =
                        __float2half(static_cast<float>(p));
            }
        }
    }
    for (uint32_t b = 0; b < rows; ++b) {
        for (uint32_t kvh = 0; kvh < nKV; ++kvh) {
            for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                vb[(b * nKV + kvh) * kAttnHeadDim + d] =
                        static_cast<float>(contextEnd + b);
            }
        }
    }
    ASSERT_TRUE(runAttention(q, kb, vb, rk, rv, out, rows, nQ, nKV, contextEnd,
                             window, ringPositions, scale));
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t start = (contextEnd + row >= window)
                                       ? contextEnd + row - window + 1u
                                       : 0u;
        double sum = 0.0;
        uint32_t count = 0;
        for (uint32_t p = start; p < contextEnd; ++p) {
            sum += p;
            ++count;
        }
        for (uint32_t b = 0; b < rows; ++b) {
            sum += contextEnd + b;
            ++count;
        }
        const double mean = sum / count;
        for (uint32_t qh = 0; qh < nQ; ++qh) {
            const float *ov =
                    out.data() + (static_cast<size_t>(row) * nQ + qh) * kAttnHeadDim;
            for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                EXPECT_NEAR(ov[d], mean, 1e-4) << "row " << row << " d " << d;
            }
        }
    }
}

TEST(DFlashAttentionTest, DraftAttentionWindowAndOrder) {
    const uint32_t rows = 8, nQ = 4, nKV = 2, contextEnd = 2056, window = 2048,
                   ringPositions = 2056;
    const float scale = 1.0f / std::sqrt(128.0f);
    std::vector<float> q(rows * nQ * kAttnHeadDim);
    std::vector<float> kb(rows * nKV * kAttnHeadDim);
    std::vector<float> vb(rows * nKV * kAttnHeadDim);
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = 0.01f * static_cast<float>((i * 17u) % 31u) - 0.15f;
    for (size_t i = 0; i < kb.size(); ++i) {
        kb[i] = 0.01f * static_cast<float>((i * 5u) % 19u) - 0.09f;
        vb[i] = 0.01f * static_cast<float>((i * 3u) % 27u) - 0.13f;
    }
    std::vector<__half> rk(nKV * ringPositions * kAttnHeadDim);
    std::vector<__half> rv(nKV * ringPositions * kAttnHeadDim);
    for (size_t i = 0; i < rk.size(); ++i) {
        rk[i] = __float2half(0.01f * static_cast<float>((i * 19u) % 37u) - 0.18f);
        rv[i] = __float2half(0.01f * static_cast<float>((i * 23u) % 41u) - 0.20f);
    }
    std::vector<float> base(rows * nQ * kAttnHeadDim, 0.0f);
    ASSERT_TRUE(runAttention(q, kb, vb, rk, rv, base, rows, nQ, nKV, contextEnd,
                             window, ringPositions, scale));

    // Positions 0..8 are outside every query's 2048 window in this probe.
    for (uint32_t kvh = 0; kvh < nKV; ++kvh) {
        for (uint32_t p = 0; p <= 8; ++p) {
            for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                const uint32_t idx = (kvh * ringPositions + p) * kAttnHeadDim + d;
                rk[idx] = __float2half(3.0f);
                rv[idx] = __float2half(-2.0f);
            }
        }
    }
    std::vector<float> oldChanged(rows * nQ * kAttnHeadDim, 0.0f);
    ASSERT_TRUE(runAttention(q, kb, vb, rk, rv, oldChanged, rows, nQ, nKV,
                             contextEnd, window, ringPositions, scale));
    for (size_t i = 0; i < base.size(); ++i) EXPECT_EQ(base[i], oldChanged[i]);

    // A position inside the first query's window changes the answer.
    for (uint32_t kvh = 0; kvh < nKV; ++kvh) {
        for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
            const uint32_t idx = (kvh * ringPositions + 2050u) * kAttnHeadDim + d;
            rk[idx] = __float2half(3.0f);
            rv[idx] = __float2half(-2.0f);
        }
    }
    std::vector<float> recentChanged(rows * nQ * kAttnHeadDim, 0.0f);
    ASSERT_TRUE(runAttention(q, kb, vb, rk, rv, recentChanged, rows, nQ, nKV,
                             contextEnd, window, ringPositions, scale));
    bool differs = false;
    for (size_t i = 0; i < base.size(); ++i) {
        if (base[i] != recentChanged[i]) {
            differs = true;
            break;
        }
    }
    EXPECT_TRUE(differs);
}

TEST_F(MuseDflashModelTest, DraftTokenEmbeddingRaw) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    const char *path = std::getenv("TINYCODER_MODEL_PATH");
    if (path == nullptr || path[0] == '\0') GTEST_SKIP() << "set TINYCODER_MODEL_PATH";
    const char *dpath = std::getenv("TINYCODER_DFLASH_PATH");
    if (dpath == nullptr || dpath[0] == '\0')
        GTEST_SKIP() << "set TINYCODER_DFLASH_PATH";
    tinycoder::dflash::Loader ref;
    std::string lerr;
    ASSERT_TRUE(ref.load(dpath, lerr)) << lerr;
    const int32_t mask = static_cast<int32_t>(ref.config().maskTokenId);
    const std::vector<float> gpu = m.debugDflashEmbedRaw(mask);
    ASSERT_EQ(gpu.size(), SharedTestEnv::config.hiddenSize);

    GGUFLoader target;
    if (!target.load(path)) GTEST_SKIP() << "requires a target GGUF file";
    const TensorInfo *info = target.getTensorInfo("token_embd.weight");
    ASSERT_NE(info, nullptr);
    ASSERT_EQ(info->type, static_cast<uint32_t>(GGML_TYPE_Q4_K));
    const uint8_t *data = target.getTensor("token_embd.weight");
    ASSERT_NE(data, nullptr);
    const uint32_t hidden = SharedTestEnv::config.hiddenSize;
    const size_t rowBytes = static_cast<size_t>(hidden / 256u) * 144u;
    const std::vector<float> cpu =
            tinycoder::GGMLDequantize::dequantizeQ4_K(
                    data + static_cast<size_t>(mask) * rowBytes, hidden);
    double maxAbs = 0.0;
    for (uint32_t i = 0; i < hidden; ++i)
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(gpu[i]) - cpu[i]));
    std::printf("[MuseDflashModelTest] draft mask embedding maxAbs=%.8f\n", maxAbs);
    EXPECT_LT(maxAbs, 1e-4);
}

TEST_F(MuseDflashModelTest, DraftLayerNoAttentionGate) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    m.clearKVCache();
    const char *dpath = std::getenv("TINYCODER_DFLASH_PATH");
    if (dpath == nullptr || dpath[0] == '\0')
        GTEST_SKIP() << "set TINYCODER_DFLASH_PATH";
    tinycoder::dflash::Loader ref;
    std::string lerr;
    ASSERT_TRUE(ref.load(dpath, lerr)) << lerr;
    const auto &cfg = ref.config();
    const uint32_t hidden = cfg.hidden;
    const uint32_t rows = 8;
    const uint32_t contextEnd = 16;
    const uint32_t pos0 = contextEnd;
    const uint32_t heads = cfg.nHeads;
    const uint32_t kvHeads = cfg.nKVHeads;
    const uint32_t headDim = cfg.headDim;
    const uint32_t kvRows = kvHeads * headDim;
    const uint32_t qRows = heads * headDim;

    std::vector<float> taps(static_cast<size_t>(contextEnd) * 5u * hidden);
    for (size_t i = 0; i < taps.size(); ++i)
        taps[i] = 0.01f * static_cast<float>((i * 29u) % 83u) - 0.41f;
    ASSERT_TRUE(m.debugDflashIngestHostTaps(taps, contextEnd, 0u));
    EXPECT_EQ(m.debugDflashValidEnd(), contextEnd);

    std::vector<float> input(static_cast<size_t>(rows) * hidden);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = 0.01f * static_cast<float>((i * 17u) % 71u) - 0.35f;
    std::vector<float> out;
    ASSERT_TRUE(m.debugDflashDraftLayer(input, rows, pos0, 0u, out));
    ASSERT_EQ(out.size(), input.size());

    // CPU layer reference (no attention gate, no post-attn/FFN norm).
    auto weight = [&](const char *name) {
        return static_cast<const uint8_t *>(ref.tensor(name));
    };
    auto normWeight = [&](const char *name) {
        return reinterpret_cast<const float *>(ref.tensor(name));
    };
    auto rmsnorm = [&](std::vector<float> &x, const float *w) {
        double sq = 0.0;
        for (float v: x) sq += static_cast<double>(v) * v;
        const float rms = 1.0f / std::sqrt(static_cast<float>(sq / x.size()) + cfg.rmsEps);
        for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * rms * w[i];
    };
    auto matvec = [&](const uint8_t *w, uint32_t outRows, uint32_t inCols,
                      const std::vector<float> &x) {
        std::vector<float> y(outRows, 0.0f);
        const size_t rb = static_cast<size_t>(inCols / 256u) * 144u;
        for (uint32_t r = 0; r < outRows; ++r) {
            const auto wr =
                    tinycoder::GGMLDequantize::dequantizeQ4_K(w + r * rb, inCols);
            double dot = 0.0;
            for (uint32_t i = 0; i < inCols; ++i)
                dot += static_cast<double>(wr[i]) * x[i];
            y[r] = static_cast<float>(dot);
        }
        return y;
    };
    auto headNorm = [&](std::vector<float> &x, const float *w) {
        for (uint32_t h = 0; h < heads; ++h) {
            float *xh = x.data() + static_cast<size_t>(h) * headDim;
            double sq = 0.0;
            for (uint32_t d = 0; d < headDim; ++d)
                sq += static_cast<double>(xh[d]) * xh[d];
            const float rms = 1.0f / std::sqrt(static_cast<float>(sq / headDim) + cfg.rmsEps);
            for (uint32_t d = 0; d < headDim; ++d) xh[d] *= rms * w[d];
        }
    };
    auto headNormKV = [&](std::vector<float> &x, const float *w) {
        for (uint32_t h = 0; h < kvHeads; ++h) {
            float *xh = x.data() + static_cast<size_t>(h) * headDim;
            double sq = 0.0;
            for (uint32_t d = 0; d < headDim; ++d)
                sq += static_cast<double>(xh[d]) * xh[d];
            const float rms = 1.0f / std::sqrt(static_cast<float>(sq / headDim) + cfg.rmsEps);
            for (uint32_t d = 0; d < headDim; ++d) xh[d] *= rms * w[d];
        }
    };
    auto rope = [&](std::vector<float> &x, uint32_t nHeads, uint32_t p) {
        const uint32_t pairs = headDim / 2u;
        for (uint32_t h = 0; h < nHeads; ++h) {
            float *xh = x.data() + static_cast<size_t>(h) * headDim;
            for (uint32_t j = 0; j < pairs; ++j) {
                const double theta =
                        std::pow(static_cast<double>(cfg.ropeTheta),
                                 -2.0 * static_cast<double>(j) / static_cast<double>(headDim));
                const double a = static_cast<double>(p) * theta;
                const float c = static_cast<float>(std::cos(a));
                const float s = static_cast<float>(std::sin(a));
                const float x0 = xh[2u * j], x1 = xh[2u * j + 1u];
                xh[2u * j] = x0 * c - x1 * s;
                xh[2u * j + 1u] = x0 * s + x1 * c;
            }
        }
    };
    const float *attnNorm = normWeight("blk.0.attn_norm.weight");
    const float *qNorm = normWeight("blk.0.attn_q_norm.weight");
    const float *kNorm = normWeight("blk.0.attn_k_norm.weight");
    const float *ffnNorm = normWeight("blk.0.ffn_norm.weight");
    const uint8_t *wq = weight("blk.0.attn_q.weight");
    const uint8_t *wk = weight("blk.0.attn_k.weight");
    const uint8_t *wv = weight("blk.0.attn_v.weight");
    const uint8_t *wo = weight("blk.0.attn_output.weight");
    const uint8_t *wg = weight("blk.0.ffn_gate.weight");
    const uint8_t *wu = weight("blk.0.ffn_up.weight");
    const uint8_t *wd = weight("blk.0.ffn_down.weight");
    const uint8_t *attnConvProjB = weight("blk.0.attn_conv_proj.weight");
    const uint8_t *ffnConvProjB = weight("blk.0.ffn_conv_proj.weight");
    const float *attnConvBase = normWeight("blk.0.attn_conv_base");
    const float *ffnConvBase = normWeight("blk.0.ffn_conv_base");

    // The context K/V is the engine's target-feature ring (F16), read back as
    // the CPU reference sees it. All 16 context positions are within the SWA.
    std::vector<std::vector<float>> ctxK(kvHeads * contextEnd);
    std::vector<std::vector<float>> ctxV(kvHeads * contextEnd);
    for (uint32_t h = 0; h < kvHeads; ++h) {
        for (uint32_t p = 0; p < contextEnd; ++p) {
            ctxK[h * contextEnd + p] = m.debugDflashRingK(0u, h, p);
            ctxV[h * contextEnd + p] = m.debugDflashRingV(0u, h, p);
            ASSERT_EQ(ctxK[h * contextEnd + p].size(), headDim);
            ASSERT_EQ(ctxV[h * contextEnd + p].size(), headDim);
        }
    }

    const uint32_t convGroups = hidden / cfg.convGroup;
    const uint32_t convProjected = 2u * cfg.convKernel * convGroups;
    auto bf16ToF = [&](const uint8_t *wp, size_t count) {
        const auto *w16 = reinterpret_cast<const uint16_t *>(wp);
        std::vector<float> f(count);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t bits = static_cast<uint32_t>(w16[i]) << 16;
            std::memcpy(&f[i], &bits, 4);
        }
        return f;
    };
    const std::vector<float> attnConvW = bf16ToF(attnConvProjB, static_cast<size_t>(convProjected) * hidden);
    const std::vector<float> ffnConvW = bf16ToF(ffnConvProjB, static_cast<size_t>(convProjected) * hidden);
    auto convProjOne = [&](const std::vector<float> &w, const std::vector<float> &norm) {
        std::vector<float> dyn(convProjected, 0.0f);
        for (uint32_t j = 0; j < convProjected; ++j) {
            double dot = 0.0;
            for (uint32_t i = 0; i < hidden; ++i)
                dot += static_cast<double>(w[static_cast<size_t>(j) * hidden + i]) * norm[i];
            dyn[j] = static_cast<float>(dot);
        }
        return dyn;
    };
    auto convOne = [&](const std::vector<float> &cur, const std::vector<float> *prev,
                       uint32_t row, const std::vector<float> &dyn, const float *base,
                       uint32_t side) {
        std::vector<float> out(hidden, 0.0f);
        for (uint32_t c = 0; c < hidden; ++c) {
            const uint32_t g = c / cfg.convGroup;
            const float w0 = dyn[g + convGroups * (0u + cfg.convKernel * side)] +
                             base[c + hidden * (0u + cfg.convKernel * side)];
            float sum = w0 * cur[c];
            if (row > 0) {
                const float w1 = dyn[g + convGroups * (1u + cfg.convKernel * side)] +
                                 base[c + hidden * (1u + cfg.convKernel * side)];
                sum += w1 * (*prev)[c];
            }
            out[c] = sum;
        }
        return out;
    };

    std::vector<std::vector<float>> cpuOut(rows);
    std::vector<std::vector<float>> blockQ(rows);
    std::vector<std::vector<float>> blockK(rows);
    std::vector<std::vector<float>> blockV(rows);
    std::vector<std::vector<float>> attnNormRows(rows);
    std::vector<std::vector<float>> attnDynRows(rows);
    std::vector<std::vector<float>> attnOutRows(rows);
    const float scale = 1.0f / std::sqrt(static_cast<float>(headDim));
    for (uint32_t row = 0; row < rows; ++row) {
        std::vector<float> x(input.begin() + row * hidden, input.begin() + (row + 1) * hidden);
        rmsnorm(x, attnNorm);
        attnNormRows[row] = x;
        attnDynRows[row] = convProjOne(attnConvW, x);
        const std::vector<float> attnIn = convOne(
                x, row > 0 ? &attnNormRows[row - 1] : nullptr, row, attnDynRows[row],
                attnConvBase, 0u);
        std::vector<float> qn = matvec(wq, qRows, hidden, attnIn);
        std::vector<float> k = matvec(wk, kvRows, hidden, attnIn);
        blockV[row] = matvec(wv, kvRows, hidden, attnIn);
        headNorm(qn, qNorm);
        headNormKV(k, kNorm);
        rope(qn, heads, pos0 + row);
        rope(k, kvHeads, pos0 + row);
        blockQ[row] = std::move(qn);
        blockK[row] = std::move(k);
    }
    for (uint32_t row = 0; row < rows; ++row) {
        std::vector<float> attn(qRows, 0.0f);
        for (uint32_t qh = 0; qh < heads; ++qh) {
            const uint32_t kvh = qh / (heads / kvHeads);
            const float *qv = blockQ[row].data() + static_cast<size_t>(qh) * headDim;
            std::vector<float> scores;
            std::vector<const float *> vs;
            for (uint32_t p = 0; p < contextEnd; ++p) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < headDim; ++d)
                    dot += qv[d] * ctxK[kvh * contextEnd + p][d];
                scores.push_back(dot * scale);
                vs.push_back(ctxV[kvh * contextEnd + p].data());
            }
            for (uint32_t b = 0; b < rows; ++b) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < headDim; ++d)
                    dot += qv[d] *
                           blockK[b][(static_cast<size_t>(kvh) * headDim) + d];
                scores.push_back(dot * scale);
                vs.push_back(blockV[b].data() +
                             static_cast<size_t>(kvh) * headDim);
            }
            float mx = -1.0e30f;
            for (float sc: scores) mx = std::max(mx, sc);
            double sum = 0.0;
            for (float sc: scores) sum += std::exp(static_cast<double>(sc - mx));
            float *ov = attn.data() + static_cast<size_t>(qh) * headDim;
            for (size_t i = 0; i < scores.size(); ++i) {
                const float w = static_cast<float>(
                        std::exp(static_cast<double>(scores[i] - mx)) / sum);
                for (uint32_t d = 0; d < headDim; ++d) ov[d] += w * vs[i][d];
            }
        }
        attnOutRows[row] = matvec(wo, hidden, qRows, attn);
    }
    std::vector<std::vector<float>> xAttn(rows);
    for (uint32_t row = 0; row < rows; ++row) {
        const std::vector<float> cur = convOne(
                attnOutRows[row], row > 0 ? &attnOutRows[row - 1] : nullptr, row,
                attnDynRows[row], attnConvBase, 1u);
        xAttn[row].resize(hidden);
        for (uint32_t i = 0; i < hidden; ++i)
            xAttn[row][i] = input[static_cast<size_t>(row) * hidden + i] + cur[i];
    }
    std::vector<std::vector<float>> ffnNormRows(rows);
    std::vector<std::vector<float>> ffnDynRows(rows);
    for (uint32_t row = 0; row < rows; ++row) {
        std::vector<float> fn = xAttn[row];
        rmsnorm(fn, ffnNorm);
        ffnNormRows[row] = std::move(fn);
        ffnDynRows[row] = convProjOne(ffnConvW, ffnNormRows[row]);
    }
    std::vector<std::vector<float>> downRows(rows);
    for (uint32_t row = 0; row < rows; ++row) {
        const std::vector<float> ffnIn = convOne(
                ffnNormRows[row], row > 0 ? &ffnNormRows[row - 1] : nullptr, row,
                ffnDynRows[row], ffnConvBase, 0u);
        std::vector<float> gate = matvec(wg, cfg.ffn, hidden, ffnIn);
        std::vector<float> up = matvec(wu, cfg.ffn, hidden, ffnIn);
        for (size_t i = 0; i < gate.size(); ++i) {
            const float gv = gate[i];
            gate[i] = (gv / (1.0f + std::exp(-gv))) * up[i];
        }
        downRows[row] = matvec(wd, hidden, cfg.ffn, gate);
    }
    for (uint32_t row = 0; row < rows; ++row) {
        const std::vector<float> cur = convOne(
                downRows[row], row > 0 ? &downRows[row - 1] : nullptr, row,
                ffnDynRows[row], ffnConvBase, 1u);
        cpuOut[row].resize(hidden);
        for (uint32_t i = 0; i < hidden; ++i) cpuOut[row][i] = xAttn[row][i] + cur[i];
    }
    double maxAbs = 0.0, outMax = 0.0, cpuMax = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < hidden; ++i) {
            const double ov = out[static_cast<size_t>(r) * hidden + i];
            const double cv = cpuOut[r][i];
            maxAbs = std::max(maxAbs, std::fabs(ov - cv));
            outMax = std::max(outMax, std::fabs(ov));
            cpuMax = std::max(cpuMax, std::fabs(cv));
        }
    }
    std::printf("[MuseDflashModelTest] layer0 maxAbs=%.6f outMax=%.6f cpuMax=%.6f out0=%.6f cpu0=%.6f\n",
                maxAbs, outMax, cpuMax, out[0], cpuOut[0][0]);
    // Measured on the 22 GB 2080 Ti after both convs: maxAbs=31.205688 for a
    // layer whose output max is 2767.9 (CPU reference full precision, engine
    // int8/Q4_K). The gate is about 2x that measured band; an attention gate
    // or post-attn/FFN norm would move the output by far more.
    EXPECT_LT(maxAbs, 64.0);
}

namespace {

    std::vector<float> convCpu(const std::vector<float> &x,
                               const std::vector<float> &dyn,
                               const std::vector<float> &base, uint32_t rows,
                               uint32_t hidden, uint32_t group, uint32_t kernel,
                               uint32_t side) {
        const uint32_t groups = hidden / group;
        const uint32_t projected = 2u * kernel * groups;
        std::vector<float> out(static_cast<size_t>(rows) * hidden, 0.0f);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t c = 0; c < hidden; ++c) {
                const uint32_t g = c / group;
                float sum = 0.0f;
                for (uint32_t tap = 0; tap < kernel; ++tap) {
                    if (row < tap) continue;
                    const float w = dyn[static_cast<size_t>(row) * projected + g +
                                        groups * (tap + kernel * side)] +
                                    base[c + hidden * (tap + kernel * side)];
                    sum += w * x[static_cast<size_t>(row - tap) * hidden + c];
                }
                out[static_cast<size_t>(row) * hidden + c] = sum;
            }
        }
        return out;
    }

    bool runConv(const std::vector<float> &x, const std::vector<float> &dyn,
                 const std::vector<float> &base, std::vector<float> &out,
                 uint32_t rows, uint32_t hidden, uint32_t group, uint32_t kernel,
                 uint32_t side) {
        GpuBuffer dx(x.size() * sizeof(float)), dd(dyn.size() * sizeof(float)),
                db(base.size() * sizeof(float)), dout(out.size() * sizeof(float));
        if (dx.p == nullptr || dd.p == nullptr || db.p == nullptr || dout.p == nullptr)
            return false;
        cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dd.p, dyn.data(), dyn.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(db.p, base.data(), base.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(dout.p, 0, out.size() * sizeof(float));
        if (!tinycoder::dflash::launchDflashConv(
                    static_cast<const float *>(dx.p),
                    static_cast<const float *>(dd.p),
                    static_cast<const float *>(db.p), static_cast<float *>(dout.p),
                    rows, hidden, group, kernel, side, nullptr)) {
            return false;
        }
        cudaDeviceSynchronize();
        cudaMemcpy(out.data(), dout.p, out.size() * sizeof(float),
                   cudaMemcpyDeviceToHost);
        return true;
    }

}// namespace

TEST(DFlashConvTest, DFlashConvMatchesCpu) {
    const uint32_t rows = 8, hidden = 64, group = 16, kernel = 2;
    const uint32_t groups = hidden / group;
    const uint32_t projected = 2u * kernel * groups;
    std::vector<float> x(rows * hidden);
    std::vector<float> base(hidden * kernel * 2);
    std::vector<float> dyn(rows * projected);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = 0.01f * static_cast<float>((i * 13u) % 29u) - 0.14f;
    for (size_t i = 0; i < base.size(); ++i)
        base[i] = 0.01f * static_cast<float>((i * 7u) % 23u) - 0.11f;
    for (size_t i = 0; i < dyn.size(); ++i)
        dyn[i] = 0.01f * static_cast<float>((i * 5u) % 19u) - 0.09f;
    for (uint32_t side = 0; side < 2; ++side) {
        std::vector<float> out(rows * hidden, 0.0f);
        ASSERT_TRUE(runConv(x, dyn, base, out, rows, hidden, group, kernel, side));
        const auto ref = convCpu(x, dyn, base, rows, hidden, group, kernel, side);
        double maxAbs = 0.0;
        for (size_t i = 0; i < out.size(); ++i)
            maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(out[i]) - ref[i]));
        EXPECT_LT(maxAbs, 1e-6);
    }
    // Row 0 must have no previous-tap contribution: make tap1 huge and check
    // the first row against the tap0-only reference.
    std::vector<float> xOne(rows * hidden, 0.0f);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < hidden; ++c) xOne[r * hidden + c] = 1.0f;
    std::vector<float> baseOne(hidden * kernel * 2, 0.0f);
    std::vector<float> dynOne(rows * projected, 0.0f);
    for (uint32_t c = 0; c < hidden; ++c) {
        baseOne[c + hidden * 0u] = 1.0f;  // side0 tap0
        baseOne[c + hidden * 1u] = 100.0f;// side0 tap1
    }
    std::vector<float> outOne(rows * hidden, 0.0f);
    ASSERT_TRUE(runConv(xOne, dynOne, baseOne, outOne, rows, hidden, group, kernel, 0));
    for (uint32_t c = 0; c < hidden; ++c) {
        EXPECT_FLOAT_EQ(outOne[c], 1.0f);
        EXPECT_FLOAT_EQ(outOne[hidden + c], 101.0f);
    }
}

TEST(DFlashConvTest, ConvBasePlusProjection) {
    const uint32_t rows = 2, hidden = 16, group = 16, kernel = 2;
    const uint32_t groups = hidden / group;
    const uint32_t projected = 2u * kernel * groups;
    std::vector<float> x(rows * hidden, 0.0f);
    for (uint32_t c = 0; c < hidden; ++c) {
        x[c] = 1.0f;
        x[hidden + c] = 1.0f;
    }
    std::vector<float> base(hidden * kernel * 2, 0.0f);
    std::vector<float> dyn(rows * projected, 0.0f);
    for (uint32_t c = 0; c < hidden; ++c) {
        base[c + hidden * 0u] = 2.0f;
        base[c + hidden * 1u] = 2.0f;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t g = 0; g < groups; ++g) {
            dyn[r * projected + g + groups * (0u + kernel * 0u)] = 3.0f;
            dyn[r * projected + g + groups * (1u + kernel * 0u)] = 3.0f;
        }
    }
    std::vector<float> out(rows * hidden, 0.0f);
    ASSERT_TRUE(runConv(x, dyn, base, out, rows, hidden, group, kernel, 0));
    const auto ref = convCpu(x, dyn, base, rows, hidden, group, kernel, 0);
    for (size_t i = 0; i < out.size(); ++i) EXPECT_FLOAT_EQ(out[i], ref[i]);
    // Correct row 1 = (2+3)*1 + (2+3)*1 = 10. Adding the base to the output
    // after the convolution instead would give (3+3)+2 = 8.
    EXPECT_FLOAT_EQ(out[hidden], 10.0f);
    // Same-group channels share the dynamic coefficient (and here the base).
    for (uint32_t c = 0; c < hidden; ++c) EXPECT_FLOAT_EQ(out[hidden + c], 10.0f);
}

TEST_F(MuseDflashModelTest, DFlashConvProjection) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    const char *dpath = std::getenv("TINYCODER_DFLASH_PATH");
    if (dpath == nullptr || dpath[0] == '\0')
        GTEST_SKIP() << "set TINYCODER_DFLASH_PATH";
    tinycoder::dflash::Loader ref;
    std::string lerr;
    ASSERT_TRUE(ref.load(dpath, lerr)) << lerr;
    const auto &cfg = ref.config();
    const uint32_t rows = 2;
    const uint32_t hidden = cfg.hidden;
    const uint32_t groups = hidden / cfg.convGroup;
    const uint32_t projected = 2u * cfg.convKernel * groups;
    std::vector<float> norm(rows * hidden);
    for (size_t i = 0; i < norm.size(); ++i)
        norm[i] = 0.01f * static_cast<float>((i * 31u) % 71u) - 0.35f;
    std::vector<float> gpu;
    ASSERT_TRUE(m.debugDflashConvProj(norm, rows, 0u, false, gpu));
    ASSERT_EQ(gpu.size(), rows * projected);

    const uint8_t *wp = static_cast<const uint8_t *>(ref.tensor("blk.0.attn_conv_proj.weight"));
    const auto *w16 = reinterpret_cast<const uint16_t *>(wp);
    std::vector<float> wF(static_cast<size_t>(projected) * hidden);
    for (size_t i = 0; i < wF.size(); ++i) {
        const uint32_t bits = static_cast<uint32_t>(w16[i]) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        wF[i] = f;
    }
    std::vector<float> cpu(rows * projected, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < projected; ++j) {
            double dot = 0.0;
            for (uint32_t i = 0; i < hidden; ++i)
                dot += static_cast<double>(wF[static_cast<size_t>(j) * hidden + i]) *
                       norm[r * hidden + i];
            cpu[r * projected + j] = static_cast<float>(dot);
        }
    }
    double maxAbs = 0.0;
    for (size_t i = 0; i < gpu.size(); ++i)
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(gpu[i]) - cpu[i]));
    std::printf("[MuseDflashModelTest] conv proj maxAbs=%.8f\n", maxAbs);
    EXPECT_LT(maxAbs, 1e-3);
}

TEST(DFlashKernelTest, TopK16Ties) {
    const uint32_t vocab = 64;
    const uint32_t rows = 15;
    std::vector<float> logits(static_cast<size_t>(rows) * vocab);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < vocab; ++i) {
            // Deliberately repeated values so ties exercise the lower-index rule.
            logits[static_cast<size_t>(r) * vocab + i] =
                    static_cast<float>((i * 7u + r * 3u) % 11u);
        }
    }
    std::vector<int32_t> gpuIds(static_cast<size_t>(rows) * 16);
    std::vector<float> gpuUnary(static_cast<size_t>(rows) * 16);
    GpuBuffer dl(logits.size() * sizeof(float)), di(gpuIds.size() * sizeof(int32_t)),
            du(gpuUnary.size() * sizeof(float));
    ASSERT_NE(dl.p, nullptr);
    ASSERT_NE(di.p, nullptr);
    ASSERT_NE(du.p, nullptr);
    cudaMemcpy(dl.p, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice);
    const float scale = 0.196116135f;
    const float softcap = 20.0f;
    // 15 mask rows in two 8-row groups (the second has 7 rows).
    for (uint32_t beg = 0; beg < rows; beg += 8u) {
        const uint32_t n = std::min(8u, rows - beg);
        std::vector<float> group(logits.begin() + beg * vocab,
                                 logits.begin() + (beg + n) * vocab);
        cudaMemcpy(dl.p, group.data(), group.size() * sizeof(float), cudaMemcpyHostToDevice);
        ASSERT_TRUE(tinycoder::dflash::launchTopK16(
                static_cast<float *>(dl.p), n, vocab, scale, softcap,
                static_cast<int32_t *>(di.p), static_cast<float *>(du.p), nullptr));
        cudaDeviceSynchronize();
        std::vector<int32_t> ids(n * 16);
        std::vector<float> unary(n * 16);
        cudaMemcpy(ids.data(), di.p, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(unary.data(), du.p, unary.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (uint32_t r = 0; r < n; ++r) {
            std::vector<uint32_t> order(vocab);
            for (uint32_t i = 0; i < vocab; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const float va = group[static_cast<size_t>(r) * vocab + a];
                const float vb = group[static_cast<size_t>(r) * vocab + b];
                if (va != vb) return va > vb;
                return a < b;
            });
            for (uint32_t k = 0; k < 16; ++k) {
                EXPECT_EQ(ids[r * 16 + k], static_cast<int32_t>(order[k]))
                        << "row " << (beg + r) << " k " << k;
                const float raw = group[static_cast<size_t>(r) * vocab + order[k]];
                const float expected = tinycoder::dflash::applyTargetLogitTransform(
                        raw, scale, softcap);
                // The ids and their tie order above are exact.  The unary
                // value goes through tanhf on the device and std::tanh on the
                // host; sm_86's device tanhf differs from the host by about
                // 4.5e-6, so allow one transform-tolerance band rather than
                // asserting bit equality across architectures.
                EXPECT_NEAR(unary[r * 16 + k], expected, 1e-5f)
                        << "row " << (beg + r) << " k " << k;
            }
        }
    }
}

TEST_F(MuseDflashModelTest, DraftChain) {
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    m.clearKVCache();
    auto logits = m.forward(makePrompt(8), false);
    ASSERT_EQ(logits.size(), SharedTestEnv::config.vocabSize);
    int32_t pending = 0;
    float best = logits.get(0);
    for (int32_t i = 1; i < static_cast<int32_t>(SharedTestEnv::config.vocabSize); ++i) {
        if (logits.get(static_cast<size_t>(i)) > best) {
            best = logits.get(static_cast<size_t>(i));
            pending = i;
        }
    }
    EXPECT_EQ(m.debugDflashValidEnd(), 8u);
    for (uint32_t width: {7u, 15u}) {
        const auto d1 = m.dflashDraft(pending, width);
        ASSERT_EQ(d1.size(), width);
        for (int32_t tok: d1) {
            EXPECT_GE(tok, 0);
            EXPECT_LT(tok, static_cast<int32_t>(SharedTestEnv::config.vocabSize));
        }
        const auto d2 = m.dflashDraft(pending, width);
        EXPECT_EQ(d1, d2);
        std::printf("[MuseDflashModelTest] draft width %u:", width);
        for (int32_t tok: d1) std::printf(" %d", tok);
        std::printf("\n");
    }
}

TEST_F(MuseDflashModelTest, DraftChainAgainstLlama) {
    const char *fixture = std::getenv("TINYCODER_LLAMA_DFLASH_CHAIN");
    if (fixture == nullptr || fixture[0] == '\0') {
        GTEST_SKIP() << "llama.cpp's DFlash tooling does not expose the raw draft chain; "
                        "the acceptance comparison is recorded for Task 9/11";
    }
    // Fixture format: one line "K <n>", one line "anchor <token>", one line of
    // K token ids. This test is only active when an external llama.cpp run
    // produced that fixture; we never claim draft parity without evidence.
    std::ifstream f(fixture);
    if (!f) GTEST_SKIP() << "cannot read fixture " << fixture;
    std::string kTag, anchorTag;
    uint32_t k = 0;
    int32_t anchor = 0;
    f >> kTag >> k;
    f >> anchorTag >> anchor;
    std::vector<int32_t> expected(k);
    for (uint32_t i = 0; i < k; ++i) f >> expected[i];
    if (k == 0 || !f) {
        GTEST_SKIP() << "invalid llama.cpp chain fixture";
    }
    auto &m = *SharedTestEnv::model;
    ASSERT_TRUE(m.setDflashCapture(true));
    m.clearKVCache();
    auto logits = m.forward(makePrompt(8), false);
    ASSERT_EQ(logits.size(), SharedTestEnv::config.vocabSize);
    const auto got = m.dflashDraft(anchor, k);
    ASSERT_EQ(got.size(), k);
    EXPECT_EQ(got, expected);
}

// ---------------------------------------------------------------------------
// Muse target context above the 2048 local window.  Builds a local Resident at
// 4096 so the local ring walks past its 2048 window while the global blocks
// keep the full context.  The gate is chunked-vs-token self-consistency: the
// same tokens through enqueuePrefill (whole chunks + ring wrap) must match the
// per-token path.
// ---------------------------------------------------------------------------
class MuseLongContextTest : public ::testing::Test {
protected:
    static tinycoder::musegpu::Resident R;
    static bool built;

    static void SetUpTestSuite() {
        if (!SharedTestEnv::modelLoaded || SharedTestEnv::model == nullptr ||
            SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER) {
            return;
        }
        std::string err;
        built = tinycoder::musegpu::build(R, *SharedTestEnv::model, err, 4096u);
        if (!built) {
            std::fprintf(stderr, "[MuseLongContextTest] build failed: %s\n",
                         err.c_str());
        }
    }

    static void TearDownTestSuite() {
        if (built) tinycoder::musegpu::clear(R);
    }

    static std::vector<int32_t> prompt(size_t n) {
        std::vector<int32_t> t(n);
        for (size_t i = 0; i < n; ++i) t[i] = static_cast<int32_t>(17u + (i * 131u) % 4093u);
        return t;
    }

    static bool runChunked(const std::vector<int32_t> &t, std::vector<float> &out) {
        std::string err;
        out.assign(SharedTestEnv::config.vocabSize, 0.0f);
        tinycoder::musegpu::reset(R);
        const uint32_t n = static_cast<uint32_t>(t.size());
        const uint32_t nb = (n / 128u) * 128u;
        const int rc = tinycoder::musegpu::enqueuePrefill(
                R, *SharedTestEnv::model, t.data(), nb, 0u, out.data(), err,
                false, nullptr, nullptr);
        if (rc != 1) {
            std::fprintf(stderr, "[MuseLongContextTest] chunked failed: %s\n", err.c_str());
            return false;
        }
        // enqueuePrefill handles whole chunks; the trailing <128 tokens go
        // through the same per-token path the model uses.
        for (uint32_t i = nb; i < n; ++i) {
            const int rc2 = tinycoder::musegpu::enqueueToken(
                    R, *SharedTestEnv::model, &t[i], 1u, i, false, out.data(), err,
                    nullptr);
            if (rc2 != 1) {
                std::fprintf(stderr, "[MuseLongContextTest] tail %u failed: %s\n",
                             i, err.c_str());
                return false;
            }
        }
        return true;
    }

    static bool runTokenByToken(const std::vector<int32_t> &t, std::vector<float> &out) {
        std::string err;
        out.assign(SharedTestEnv::config.vocabSize, 0.0f);
        tinycoder::musegpu::reset(R);
        for (size_t i = 0; i < t.size(); ++i) {
            const int rc = tinycoder::musegpu::enqueueToken(
                    R, *SharedTestEnv::model, &t[i], 1u, static_cast<uint32_t>(i),
                    false, out.data(), err, nullptr);
            if (rc != 1) {
                std::fprintf(stderr, "[MuseLongContextTest] token %zu failed: %s\n",
                             i, err.c_str());
                return false;
            }
        }
        return true;
    }
};

tinycoder::musegpu::Resident MuseLongContextTest::R;
bool MuseLongContextTest::built = false;

TEST_F(MuseLongContextTest, ChunkedVsTokenAbove2048) {
    if (!built) GTEST_SKIP() << "requires a Muse target and 4096 context build";
    const auto tokens = prompt(2300);
    std::vector<float> a;
    std::vector<float> b;
    ASSERT_TRUE(runChunked(tokens, a));
    ASSERT_TRUE(runTokenByToken(tokens, b));
    float maxAbs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        maxAbs = std::max(maxAbs, std::fabs(a[i] - b[i]));
    }
    std::printf("[MuseLongContextTest] 2300 chunked-vs-token maxAbs=%.8f\n", maxAbs);
    // The target's prefill and per-token kernels are not bit-identical even at
    // 2048: the Task 1 base measures maxAbs 0.491 there, this tree 0.377.  The
    // 2048 full-causal/CPU and llama.cpp >2048 references are the stronger
    // parity evidence; this gate uses the measured pre-existing bound.
    EXPECT_LE(maxAbs, 8.0e-1f);
}

TEST_F(MuseLongContextTest, Boundary2049) {
    if (!built) GTEST_SKIP() << "requires a Muse target and 4096 context build";
    const auto tokens = prompt(2049);
    std::vector<float> a;
    std::vector<float> b;
    ASSERT_TRUE(runChunked(tokens, a));
    ASSERT_TRUE(runTokenByToken(tokens, b));
    float maxAbs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        maxAbs = std::max(maxAbs, std::fabs(a[i] - b[i]));
    }
    std::printf("[MuseLongContextTest] 2049 chunked-vs-token maxAbs=%.8f\n", maxAbs);
    EXPECT_LE(maxAbs, 8.0e-1f);
}

TEST_F(MuseLongContextTest, ChunkedVsTokenAt2048) {
    if (!built) GTEST_SKIP() << "requires a Muse target and 4096 context build";
    const auto tokens = prompt(2048);
    std::vector<float> a;
    std::vector<float> b;
    ASSERT_TRUE(runChunked(tokens, a));
    ASSERT_TRUE(runTokenByToken(tokens, b));
    float maxAbs = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > maxAbs) {
            maxAbs = d;
            worst = i;
        }
    }
    std::printf("[MuseLongContextTest] 2048 chunked-vs-token maxAbs=%.8f at %zu\n",
                maxAbs, worst);
    EXPECT_LE(maxAbs, 8.0e-1f);
}

TEST_F(MuseLongContextTest, LlamaMuseLongContextReference) {
    if (!built) GTEST_SKIP() << "requires a Muse target and 4096 context build";
    const char *fixture = std::getenv("TINYCODER_LLAMA_MUSE_LOGITS");
    if (fixture == nullptr || fixture[0] == '\0') {
        GTEST_SKIP() << "no llama.cpp Muse >2048 logits fixture; chunked-vs-token is "
                        "the local self-consistency gate and the external reference is deferred";
    }
    std::ifstream f(fixture);
    if (!f) GTEST_SKIP() << "cannot read fixture " << fixture;
    size_t n = 0;
    f >> n;
    std::vector<float> expected(n);
    for (size_t i = 0; i < n; ++i) f >> expected[i];
    if (!f || n != SharedTestEnv::config.vocabSize) {
        GTEST_SKIP() << "invalid llama.cpp Muse logits fixture";
    }
    const auto tokens = prompt(2049);
    std::vector<float> got;
    ASSERT_TRUE(runChunked(tokens, got));
    for (size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(got[i], expected[i], 2.0e-2f) << "logit " << i;
    }
}

// ---------------------------------------------------------------------------
// Task 3: two-card target layer split.  The one-card and split targets are
// built in separate phases (card 0 cannot hold both) and compared on the same
// 128-row chunk, where the pinned twins must make the logits and the five tap
// layers bit-identical.  The split is opt-in; the default one-card path is
// covered by the rest of the suite.
// ---------------------------------------------------------------------------
class MuseSplitTest : public ::testing::Test {
protected:
    static tinycoder::musegpu::Resident Rfull;
    static tinycoder::musegpu::Resident R0;
    static tinycoder::musegpu::Resident R1;
    static bool museTarget;
    static bool oneBuilt;
    static bool splitBuilt;
    static std::vector<float> oneCardLogits;
    static bool oneCardReady;

    static void SetUpTestSuite() {
        museTarget = SharedTestEnv::modelLoaded && SharedTestEnv::model != nullptr &&
                     SharedTestEnv::config.architecture == tinycoder::ARCH_MUSE_GLIMMER;
        if (!museTarget) return;
        // The one-card row and its DFlash tap live on card 0. Query card 0's
        // free memory, not whichever device a previous suite left current.
        cudaSetDevice(0);
        size_t freeBytes = 0, totalBytes = 0;
        if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess) {
            // The 20,728 MiB one-card residency, the 1 GiB DFlash tap reserve,
            // the 65 MiB tap stage and the int8 scratch can coexist only when
            // the card has the full 22 GiB. Earlier long-context suites can
            // leave the card below this; the one-card gate then needs its own
            // process.
            const size_t need = 22ull * 1024 * 1024 * 1024;
            if (freeBytes < need) {
                std::fprintf(stderr,
                             "[MuseSplitTest] skip: %.1f GiB free, need 22 GiB for "
                             "the one-card target plus its DFlash tap\n",
                             static_cast<double>(freeBytes) / (1024.0 * 1024.0 * 1024.0));
                museTarget = false;
                return;
            }
        }
        std::string err;
        oneBuilt = tinycoder::musegpu::build(Rfull, *SharedTestEnv::model, err);
        if (!oneBuilt) {
            std::fprintf(stderr, "[MuseSplitTest] one-card build failed: %s\n", err.c_str());
        }
    }

    static void TearDownTestSuite() {
        if (splitBuilt) {
            cudaSetDevice(0);
            tinycoder::musegpu::clear(R0);
            cudaSetDevice(1);
            tinycoder::musegpu::clear(R1);
            cudaSetDevice(0);
            splitBuilt = false;
        }
        if (oneBuilt) {
            cudaSetDevice(0);
            tinycoder::musegpu::clear(Rfull);
            oneBuilt = false;
        }
    }

    void SetUp() override {
        if (!museTarget) GTEST_SKIP() << "requires a Muse target model";
    }

    void TearDown() override {
        if (splitBuilt) {
            cudaSetDevice(0);
            tinycoder::musegpu::freeDflashTapStage(R0);
            R1.dflashTapStage = nullptr;
            R1.dflashTapLayers.clear();
            R1.dflashTapMaxRows = 0;
            tinycoder::musegpu::clear(R0);
            cudaSetDevice(1);
            tinycoder::musegpu::clear(R1);
            cudaSetDevice(0);
            splitBuilt = false;
        }
        if (oneBuilt) {
            cudaSetDevice(0);
            tinycoder::musegpu::clear(Rfull);
            oneBuilt = false;
        }
    }

    static bool enablePeerAccess() {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) return false;
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, 0, 1) != cudaSuccess ||
            cudaDeviceCanAccessPeer(&b, 1, 0) != cudaSuccess)
            return false;
        if (!a || !b) return false;
        cudaSetDevice(0);
        cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
        if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        cudaSetDevice(1);
        cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
        if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        cudaSetDevice(0);
        return (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
               (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
    }

    static bool buildSplitTarget() {
        if (splitBuilt) return true;
        if (R0.built || R1.built) return false;
        if (!enablePeerAccess()) return false;
        const auto &layers = SharedTestEnv::model->debugGetLayers();
        const uint32_t n = static_cast<uint32_t>(layers.size());
        const uint32_t split = n / 2u;
        std::string err;
        {
            device0 g;
            if (!tinycoder::musegpu::build(R0, *SharedTestEnv::model, err, 0, 0, split, 0)) {
                std::fprintf(stderr, "[MuseSplitTest] stage 0 build failed: %s\n",
                             err.c_str());
                return false;
            }
        }
        {
            device1 g;
            const uint32_t twins0 = static_cast<uint32_t>(R0.fp16TwinLayers.size());
            const uint32_t budget = twins0 < 49u ? 49u - twins0 : 0u;
            if (!tinycoder::musegpu::build(R1, *SharedTestEnv::model, err, 0, split, n,
                                           budget)) {
                std::fprintf(stderr, "[MuseSplitTest] stage 1 build failed: %s\n",
                             err.c_str());
                std::fprintf(stderr, "[MuseSplitTest] stage 0 twins: %u\n", twins0);
                return false;
            }
        }
        splitBuilt = true;
        return true;
    }

    static void runSplitPrefill(const std::vector<int32_t> &prompt, TapSink *tap,
                                std::vector<float> &logits) {
        logits.assign(SharedTestEnv::config.vocabSize, 0.0f);
        std::string err;
        const int rc = tinycoder::musegpu::enqueuePrefillSplit(
                R0, R1, *SharedTestEnv::model, prompt.data(),
                static_cast<uint32_t>(prompt.size()), 0u, logits.data(), err, false,
                nullptr, tap);
        ASSERT_EQ(rc, 1) << err;
    }

    struct device0 {
        int prev = 0;
        device0() {
            cudaGetDevice(&prev);
            cudaSetDevice(0);
        }
        ~device0() { cudaSetDevice(prev); }
    };
    struct device1 {
        int prev = 0;
        device1() {
            cudaGetDevice(&prev);
            cudaSetDevice(1);
        }
        ~device1() { cudaSetDevice(prev); }
    };
};

tinycoder::musegpu::Resident MuseSplitTest::Rfull;
tinycoder::musegpu::Resident MuseSplitTest::R0;
tinycoder::musegpu::Resident MuseSplitTest::R1;
bool MuseSplitTest::museTarget = false;
bool MuseSplitTest::oneBuilt = false;
bool MuseSplitTest::splitBuilt = false;
std::vector<float> MuseSplitTest::oneCardLogits;
bool MuseSplitTest::oneCardReady = false;

TEST_F(MuseSplitTest, OneCardVsSplit) {
    if (!oneBuilt) GTEST_SKIP() << "one-card target build is unavailable";
    const std::vector<int32_t> prompt = makePrompt(128);
    std::string err;
    ASSERT_TRUE(tinycoder::musegpu::allocateDflashTapStage(
            Rfull, kMuseTaps.data(), static_cast<uint32_t>(kMuseTaps.size()), 512u, err))
            << err;
    TapCollect oneTaps;
    TapSink oneSink{collectTaps, &oneTaps, false};
    oneCardLogits.assign(SharedTestEnv::config.vocabSize, 0.0f);
    ASSERT_EQ(tinycoder::musegpu::enqueuePrefill(
                      Rfull, *SharedTestEnv::model, prompt.data(),
                      static_cast<uint32_t>(prompt.size()), 0u, oneCardLogits.data(), err,
                      false, nullptr, &oneSink),
              1)
            << err;
    oneCardReady = true;
    const std::vector<uint32_t> oneTwins = Rfull.fp16TwinLayers;
    tinycoder::musegpu::freeDflashTapStage(Rfull);
    tinycoder::musegpu::reset(Rfull);
    cudaSetDevice(0);
    tinycoder::musegpu::clear(Rfull);
    oneBuilt = false;

    ASSERT_TRUE(buildSplitTarget());
    ASSERT_TRUE(tinycoder::musegpu::allocateDflashTapStage(
            R0, kMuseTaps.data(), static_cast<uint32_t>(kMuseTaps.size()), 512u, err))
            << err;
    // The tap stage lives on card 0 and is captured by both stages; the sink
    // runs once from the last stage.
    R1.dflashTapStage = R0.dflashTapStage;
    R1.dflashTapLayers = R0.dflashTapLayers;
    R1.dflashTapMaxRows = R0.dflashTapMaxRows;

    TapCollect splitTaps;
    TapSink splitSink{collectTaps, &splitTaps, false};
    std::vector<float> splitLogits;
    runSplitPrefill(prompt, &splitSink, splitLogits);

    ASSERT_EQ(oneCardLogits.size(), splitLogits.size());
    for (size_t i = 0; i < oneCardLogits.size(); ++i) {
        ASSERT_EQ(oneCardLogits[i], splitLogits[i]) << "logit " << i;
    }
    EXPECT_EQ(splitTaps.rows, oneTaps.rows);
    EXPECT_EQ(splitTaps.positions, oneTaps.positions);
    ASSERT_EQ(splitTaps.values.size(), oneTaps.values.size());
    for (size_t i = 0; i < oneTaps.values.size(); ++i) {
        ASSERT_EQ(oneTaps.values[i], splitTaps.values[i]) << "tap value " << i;
    }
    std::vector<uint32_t> splitTwins = R0.fp16TwinLayers;
    splitTwins.insert(splitTwins.end(), R1.fp16TwinLayers.begin(),
                      R1.fp16TwinLayers.end());
    EXPECT_EQ(splitTwins, oneTwins);
    EXPECT_EQ(splitTwins.size(), 49u);
}

TEST_F(MuseSplitTest, SplitIsOptIn) {
    if (!oneCardReady) GTEST_SKIP() << "needs the one-card baseline";
    ASSERT_TRUE(oneCardLogits.size() == SharedTestEnv::config.vocabSize);
    const std::vector<int32_t> prompt = makePrompt(128);
    cudaSetDevice(0);
    setenv("TINYCODER_GPUS", "2", 1);
    const auto got = SharedTestEnv::model->forward(prompt, false);
    unsetenv("TINYCODER_GPUS");
    ASSERT_EQ(got.size(), oneCardLogits.size());
    const float *row = got.data();
    for (size_t i = 0; i < oneCardLogits.size(); ++i) {
        ASSERT_EQ(oneCardLogits[i], row[i]) << "model split logit " << i;
    }
}
