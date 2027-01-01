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

// Compile-time contract for the qwen4 token device-front entry points.  The
// runtime gates are the qwen4 text/parity scripts; this test makes a missing
// or renamed device-only signature a build failure instead of a silent host
// fallback.

#include <gtest/gtest.h>

#ifdef USE_CUDA

#include "GPUCompute.hpp"
#include "Model.hpp"
#include "../src/cpp/core/Qwen4Peer.hpp"
#include "gpu/Qwen4Head.hpp"
#include "gpu/Qwen4Attn.hpp"
#include "gpu/Qwen4GdnState.hpp"
#include "gpu/Qwen4Runtime.hpp"
#include "gpu/Qwen4MoeShape.hpp"
#include "gpu/Qwen4Router.hpp"
#include "gpu/Qwen4Shexp.hpp"

#include <cstdlib>
#include <string>
#include <type_traits>

namespace {
    using namespace tinycoder;

    using BetaAlphaDev = float *(gpu::GPUModel::*) (uint32_t, uint32_t,
                                                    std::string &);
    using BetaDecayDev = bool (gpu::GPUModel::*)(
            uint32_t, uint32_t, const float *, const float *, const float *,
            std::string &, const float *&, const float *&, uint32_t);
    using MoeDecodeDev = bool (gpu::GPUModel::*)(
            uint32_t, const uint8_t *, uint32_t, uint32_t, uint32_t,
            const uint8_t *, uint32_t, uint32_t, uint32_t, const uint8_t *,
            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
            const int32_t *, uint32_t, const float *, const float *,
            std::string &);
    using MoeReady = bool (gpu::GPUModel::*)(
            uint32_t, const uint8_t *, uint32_t, uint32_t, uint32_t,
            const uint8_t *, uint32_t, uint32_t, uint32_t, const uint8_t *,
            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, std::string &);
    using ShexpDownDev = bool (gpu::GPUModel::*)(
            uint32_t, uint32_t, uint32_t, const uint8_t *, uint32_t, uint32_t,
            uint32_t, const float *, const float *, std::string &,
            const float *, const float *);
    using ShexpGateInp = float *(gpu::GPUModel::*) (uint32_t, std::string &);
    using Router = bool (*)(uint32_t, uint32_t, uint32_t, uint32_t,
                            const float *, const float *, uint32_t *, float *,
                            float *, std::string &, const int32_t **,
                            const float **);
    using ShexpBatch = bool (*)(gpu::GPUModel *, uint32_t, uint32_t, uint32_t,
                                uint32_t, const uint8_t *, uint32_t, uint32_t,
                                const uint8_t *, uint32_t, uint32_t,
                                const uint8_t *, uint32_t, const float *,
                                const float *, float *, float *, std::string &,
                                const float *, bool);
    using AttnFull = bool (*)(
            gpu::GPUModel *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
            float, uint32_t, uint32_t, uint32_t, uint32_t,
            const QuantizedMatrix *, const QuantizedMatrix *,
            const QuantizedMatrix *, const float *, const float *,
            const float *, float *, float *, std::string &, const uint32_t *,
            bool);
    using AttnSync = bool (*)(uint32_t, uint32_t, uint32_t, float *, float *,
                              std::string &);
    using FrontEpoch = uint64_t (gpu::GPUModel::*)() const;
    using GdnConvIn = bool (*)(uint32_t, uint32_t &, std::string &);
    using GdnSetConvIn = bool (*)(uint32_t, uint32_t, std::string &);
    using GdnCurrent = bool (*)(uint32_t, bool &, std::string &);
    using GdnInvalidateAll = void (*)();
    using GdnInvalidateLayer = void (*)(uint32_t);
    using TokenRuntimeReset = void (*)();
    using TokenRuntimePoison = void (*)();
    using TokenRuntimePoisoned = bool (*)();
    using GpuHeadMarkPrepared = void (*)();
    using GpuHeadPrepared = bool (*)();

    using Qwen4LmHead = gpu::Qwen4LmHeadStatus (gpu::GPUModel::*)(
            uint32_t, const float *, uint32_t, const uint8_t *, uint32_t,
            uint32_t, uint32_t, float *, std::string &, bool);
    using Qwen4LmHeadHost = gpu::Qwen4LmHeadStatus (gpu::GPUModel::*)(
            uint32_t, const float *, uint32_t, const uint8_t *, uint32_t,
            uint32_t, uint32_t, float *, std::string &);
    using Qwen4GraphScratchSignature = uint64_t (gpu::GPUModel::*)() const;
    using Qwen4HeadRelease = void (gpu::GPUModel::*)();
    using ModelQwen4LmHead = gpu::Qwen4LmHeadStatus (tinycoder::Model::*)(
            const float *, uint32_t, float *, std::string &);
    using Qwen4HeadRequested = bool (tinycoder::Model::*)() const;
}// namespace

TEST(Qwen4GpuHeadPolicy, EnvAndGate) {
    using tinycoder::gpu::qwen4GpuHeadEnvEnabled;
    using tinycoder::gpu::qwen4GpuHeadUsable;
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled(nullptr));
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled(""));
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled("0"));
    EXPECT_TRUE(qwen4GpuHeadEnvEnabled("1"));
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled("2"));
    EXPECT_FALSE(qwen4GpuHeadUsable(false, true, false, false, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, false, false, false, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, true, true, false, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, true, false, true, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, true, false, false, false));
    EXPECT_TRUE(qwen4GpuHeadUsable(true, true, false, false, true));
}

TEST(Qwen4GpuHeadPolicy, PreparedPoisonRowsAndSignature) {
    using namespace tinycoder::gpu;
    qwen4TokenRuntimeReset();
    EXPECT_FALSE(qwen4GpuHeadPrepared());
    EXPECT_FALSE(qwen4TokenRuntimePoisoned());
    qwen4GpuHeadMarkPrepared();
    EXPECT_TRUE(qwen4GpuHeadPrepared());
    qwen4TokenRuntimeReset();
    EXPECT_FALSE(qwen4GpuHeadPrepared());
    qwen4TokenRuntimePoison();
    EXPECT_TRUE(qwen4TokenRuntimePoisoned());
    qwen4TokenRuntimeReset();
    EXPECT_FALSE(qwen4TokenRuntimePoisoned());

    const auto all = qwen4GpuHeadRows(true, 4u);
    EXPECT_EQ(all.count, 4u);
    EXPECT_EQ(all.firstRow, 0u);
    const auto last = qwen4GpuHeadRows(false, 4u);
    EXPECT_EQ(last.count, 1u);
    EXPECT_EQ(last.firstRow, 3u);

    const void *p1 = reinterpret_cast<const void *>(uintptr_t(0x1000));
    const void *p2 = reinterpret_cast<const void *>(uintptr_t(0x2000));
    const void *p3 = reinterpret_cast<const void *>(uintptr_t(0x3000));
    EXPECT_NE(qwen4ScratchSignatureMix({p1, p2}),
              qwen4ScratchSignatureMix({p1, p3}));
}

TEST(Qwen4TokenFrontApi, GpuHeadSignaturesExist) {
    static_assert(std::is_enum_v<gpu::Qwen4LmHeadStatus>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4LmHeadDev),
                                 Qwen4LmHead>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4LmHeadHost),
                                 Qwen4LmHeadHost>);
    static_assert(
            std::is_same_v<decltype(&gpu::GPUModel::qwen4GraphScratchSignature),
                           Qwen4GraphScratchSignature>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4HeadRelease),
                                 Qwen4HeadRelease>);
    static_assert(
            std::is_same_v<decltype(&tinycoder::Model::qwen4GpuLmHeadDev),
                           ModelQwen4LmHead>);
    static_assert(
            std::is_same_v<decltype(&tinycoder::Model::qwen4GpuLmHeadHost),
                           ModelQwen4LmHead>);
    static_assert(
            std::is_same_v<decltype(&tinycoder::Model::qwen4GpuHeadRequested),
                           Qwen4HeadRequested>);
    SUCCEED();
}

TEST(Qwen4LayerRange, TwoCardsKeepTheEstablishedSplit) {
    EXPECT_EQ(tinycoder::qwen4LayerRange(0u, 2u, 41u),
              (std::pair<uint32_t, uint32_t>{0u, 22u}));
    EXPECT_EQ(tinycoder::qwen4LayerRange(1u, 2u, 41u),
              (std::pair<uint32_t, uint32_t>{22u, 40u}));
}

TEST(Qwen4LayerRange, ThreeCardsDistributeTheTrunkContiguously) {
    EXPECT_EQ(tinycoder::qwen4LayerRange(0u, 3u, 41u),
              (std::pair<uint32_t, uint32_t>{0u, 13u}));
    EXPECT_EQ(tinycoder::qwen4LayerRange(1u, 3u, 41u),
              (std::pair<uint32_t, uint32_t>{13u, 26u}));
    EXPECT_EQ(tinycoder::qwen4LayerRange(2u, 3u, 41u),
              (std::pair<uint32_t, uint32_t>{26u, 40u}));
}

TEST(Qwen4LayerRange, OneCardOwnsEveryTrunkLayer) {
    EXPECT_EQ(tinycoder::qwen4LayerRange(0u, 1u, 41u),
              (std::pair<uint32_t, uint32_t>{0u, 40u}));
    EXPECT_EQ(tinycoder::qwen4LayerRange(1u, 1u, 41u),
              (std::pair<uint32_t, uint32_t>{40u, 40u}));
}

TEST(Qwen4CardRequest, ParsesDefaultAsAllCardsAndRejectsGarbage) {
    using tinycoder::qwen4ParseCardRequest;
    EXPECT_TRUE(qwen4ParseCardRequest(nullptr).valid);
    EXPECT_EQ(qwen4ParseCardRequest(nullptr).cards, 0u);
    EXPECT_EQ(qwen4ParseCardRequest("").cards, 0u);
    EXPECT_EQ(qwen4ParseCardRequest("0").cards, 0u);
    EXPECT_EQ(qwen4ParseCardRequest("1").cards, 1u);
    EXPECT_EQ(qwen4ParseCardRequest("2").cards, 2u);
    EXPECT_EQ(qwen4ParseCardRequest("12").cards, 12u);
    EXPECT_FALSE(qwen4ParseCardRequest("abc").valid);
    EXPECT_FALSE(qwen4ParseCardRequest("2x").valid);
    EXPECT_FALSE(qwen4ParseCardRequest("-1").valid);
}

TEST(Qwen4PeerEnabled, InvalidGpuEnvReportsErrorInsteadOfExiting) {
    const char *previous = std::getenv("TINYCODER_GPUS");
    const bool hadPrevious = previous != nullptr;
    const std::string saved = hadPrevious ? previous : "";
    struct RestoreEnv {
        bool had = false;
        std::string value;
        ~RestoreEnv() {
            if (had) ::setenv("TINYCODER_GPUS", value.c_str(), 1);
            else
                ::unsetenv("TINYCODER_GPUS");
        }
    } restore{hadPrevious, saved};

    ::setenv("TINYCODER_GPUS", "not-a-card-count", 1);
    std::string error;
    EXPECT_FALSE(tinycoder::Qwen4Peer::instance().enabled(&error));
    EXPECT_NE(error.find("TINYCODER_GPUS"), std::string::npos);
    EXPECT_NE(error.find("not-a-card-count"), std::string::npos);
}

TEST(Qwen4CardRequest, ResolvesAutoToEveryDetectedCard) {
    using tinycoder::qwen4ResolveCardPlan;
    const tinycoder::Qwen4CardRequest automatic{true, 0u};
    auto plan = qwen4ResolveCardPlan(automatic, 0u);
    EXPECT_FALSE(plan.usePeers);
    EXPECT_EQ(plan.cards, 1u);
    plan = qwen4ResolveCardPlan(automatic, 1u);
    EXPECT_FALSE(plan.usePeers);
    EXPECT_EQ(plan.cards, 1u);
    plan = qwen4ResolveCardPlan(automatic, 2u);
    EXPECT_TRUE(plan.usePeers);
    EXPECT_EQ(plan.cards, 2u);
    plan = qwen4ResolveCardPlan(automatic, 4u);
    EXPECT_TRUE(plan.usePeers);
    EXPECT_EQ(plan.cards, 4u);

    const tinycoder::Qwen4CardRequest single{true, 1u};
    plan = qwen4ResolveCardPlan(single, 4u);
    EXPECT_FALSE(plan.usePeers);
    EXPECT_EQ(plan.cards, 1u);

    const tinycoder::Qwen4CardRequest two{true, 2u};
    plan = qwen4ResolveCardPlan(two, 1u);
    EXPECT_FALSE(plan.usePeers);
    EXPECT_TRUE(plan.insufficient);
    plan = qwen4ResolveCardPlan(two, 2u);
    EXPECT_TRUE(plan.usePeers);
    EXPECT_EQ(plan.cards, 2u);
    EXPECT_FALSE(plan.insufficient);
}

TEST(Qwen4SplitPolicy, LayerSplitIsTheDefaultForTwoOrMoreCards) {
    using tinycoder::qwen4ResolveSplitPolicy;
    EXPECT_FALSE(qwen4ResolveSplitPolicy(false, 2u, nullptr, nullptr).layerSplit);
    EXPECT_FALSE(qwen4ResolveSplitPolicy(true, 1u, nullptr, nullptr).layerSplit);
    EXPECT_TRUE(qwen4ResolveSplitPolicy(true, 2u, nullptr, nullptr).layerSplit);
    EXPECT_TRUE(qwen4ResolveSplitPolicy(true, 3u, nullptr, nullptr).layerSplit);
    EXPECT_TRUE(qwen4ResolveSplitPolicy(true, 3u, "0", "1").layerSplit);
    EXPECT_FALSE(qwen4ResolveSplitPolicy(true, 2u, nullptr, "1").layerSplit);
    EXPECT_FALSE(qwen4ResolveSplitPolicy(true, 2u, "0", nullptr).layerSplit);
    EXPECT_TRUE(qwen4ResolveSplitPolicy(true, 2u, "1", nullptr).layerSplit);
}

TEST(Qwen4MoeCacheKeys, DownMatrixUsesFfNotHidden) {
    constexpr auto cols = tinycoder::gpu::qwen4MoeCacheKeyCols(2048u, 512u);
    EXPECT_EQ(cols.gate, 2048u);
    EXPECT_EQ(cols.up, 2048u);
    EXPECT_EQ(cols.down, 512u);
}

TEST(Qwen4TokenFrontApi, GraphAttentionAndFrontEpochSignaturesExist) {
    static_assert(std::is_same_v<decltype(&gpu::qwen4AttnFull), AttnFull>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4AttnSyncHostKv), AttnSync>);
    static_assert(
            std::is_same_v<decltype(&gpu::GPUModel::qwen4FrontEpoch),
                           FrontEpoch>);
    static_assert(
            std::is_same_v<decltype(&gpu::qwen4GdnStateConvIn), GdnConvIn>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4GdnStateSetConvIn),
                                 GdnSetConvIn>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4GdnStateCurrent),
                                 GdnCurrent>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4GdnInvalidateHostState),
                                 GdnInvalidateAll>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4GdnInvalidateHostLayer),
                                 GdnInvalidateLayer>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4TokenRuntimeReset),
                                 TokenRuntimeReset>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4TokenRuntimePoison),
                                 TokenRuntimePoison>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4TokenRuntimePoisoned),
                                 TokenRuntimePoisoned>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4GpuHeadMarkPrepared),
                                 GpuHeadMarkPrepared>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4GpuHeadPrepared),
                                 GpuHeadPrepared>);
    SUCCEED();
}

TEST(Qwen4TokenFrontApi, DeviceFrontSignaturesExist) {
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4GdnBetaAlphaDev),
                                 BetaAlphaDev>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4GdnBetaDecayDev),
                                 BetaDecayDev>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4MoeDecodeDev),
                                 MoeDecodeDev>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4MoeDecodeDevReady),
                                 MoeReady>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4ShexpDownDev),
                                 ShexpDownDev>);
    static_assert(std::is_same_v<decltype(&gpu::GPUModel::qwen4ShexpGateInpDev),
                                 ShexpGateInp>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4MoeRouter), Router>);
    static_assert(std::is_same_v<decltype(&gpu::qwen4ShexpBatch), ShexpBatch>);
    SUCCEED();
}

#endif
