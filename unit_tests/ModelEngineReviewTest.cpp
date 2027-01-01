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

#include <gtest/gtest.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "GGUFLoader.hpp"
#include "Glm5Engine.hpp"
#include "Model.hpp"
#include "ModelConfig.hpp"
#include "SharedTestEnv.hpp"

namespace tinycoder {

    // Test-only access to Model internals and the small fault-injection seams.
    class ModelReviewTest {
    public:
        static void setArchitecture(Model &model, const std::string &arch) {
            model.config_.architecture = arch;
        }
        static void setChatTemplate(Model &model, const std::string &tmpl) {
            model.config_.chatTemplate = tmpl;
        }
        static void setVocabulary(Model &model, uint32_t vocab) {
            model.config_.vocabSize = vocab;
        }
        static int32_t sample(Model &model, const std::vector<float> &values,
                              const InferenceParams &params) {
            const tinycoder::Array<float> logits(values);
            return model.sampleToken(logits, params);
        }
        static tinycoder::Array<float> sampleDistribution(
                Model &model, const std::vector<float> &values,
                const InferenceParams &params) {
            const tinycoder::Array<float> logits(values);
            return model.applySamplingParams(logits, params);
        }
        static bool rngInitialized(const Model &model) {
            return model.rngInitialized_;
        }
        static void setForwardFault(Model &model, int fault) {
            model.forwardFaultForTest_ = fault;
        }
        static void forceSampleToken(Model &model, int32_t token) {
            model.forcedSampleTokenForTest_ = token;
        }
    };

}// namespace tinycoder

using tinycoder::GenerateStopReason;
using tinycoder::InferenceParams;
using tinycoder::Model;
using tinycoder::ModelReviewTest;

TEST(ModelEngineReview, TemperatureZeroIsDeterministicArgmax) {
    Model model;
    ModelReviewTest::setVocabulary(model, 4);
    const std::vector<float> logits{0.1f, 0.9f, 0.9f, 0.2f};

    InferenceParams params;
    params.temperature = 0.0f;
    params.seed = 0;
    // Ties resolve to the lowest token index, and no RNG state is touched.
    EXPECT_EQ(ModelReviewTest::sample(model, logits, params), 1);
    EXPECT_FALSE(ModelReviewTest::rngInitialized(model));

    params.temperature = -1.0f;
    EXPECT_EQ(ModelReviewTest::sample(model, logits, params), 1);
    EXPECT_FALSE(ModelReviewTest::rngInitialized(model));

    const auto probs =
            ModelReviewTest::sampleDistribution(model, logits, params);
    ASSERT_EQ(probs.size(), 4u);
    EXPECT_FLOAT_EQ(probs[0], 0.0f);
    EXPECT_FLOAT_EQ(probs[1], 1.0f);
    EXPECT_FLOAT_EQ(probs[2], 0.0f);
    EXPECT_FLOAT_EQ(probs[3], 0.0f);
}

TEST(ModelEngineReview, RenderedPromptBodyNotLoggedByDefault) {
    constexpr const char *kMarker = "TC_LOG_CHECK_42";
    // The default must not leak even when the caller's environment is clean;
    // restore any pre-existing value after the test.
    const char *previousDbg = std::getenv("TINYCODER_PROMPT_DBG");
    const bool hadPreviousDbg = previousDbg != nullptr;
    const std::string savedDbg = hadPreviousDbg ? previousDbg : "";
    struct RestoreDbgEnv {
        bool had = false;
        std::string value;
        ~RestoreDbgEnv() {
            if (had) ::setenv("TINYCODER_PROMPT_DBG", value.c_str(), 1);
            else
                ::unsetenv("TINYCODER_PROMPT_DBG");
        }
    } restoreDbg{hadPreviousDbg, savedDbg};
    ::unsetenv("TINYCODER_PROMPT_DBG");

    for (const char *arch: {tinycoder::ARCH_QWEN2, tinycoder::ARCH_GLM5_NEXT}) {
        Model model;
        ModelReviewTest::setArchitecture(model, arch);
        ModelReviewTest::setChatTemplate(model, "{{ messages }}");

        testing::internal::CaptureStdout();
        testing::internal::CaptureStderr();
        const std::string prompt =
                model.formatChat({{"user", kMarker}}, true);
        const std::string out = testing::internal::GetCapturedStdout();
        const std::string err = testing::internal::GetCapturedStderr();

        EXPECT_NE(prompt.find(kMarker), std::string::npos);
        EXPECT_EQ(out.find(kMarker), std::string::npos) << arch;
        EXPECT_EQ(err.find(kMarker), std::string::npos) << arch;
        // The length metric remains available at the default log level.
        EXPECT_NE(out.find("Rendered prompt ("), std::string::npos) << arch;
    }
}

TEST(ModelEngineReview, Glm5LoadRejectsInvalidParameters) {
    tinycoder::GGUFLoader loader;
    tinycoder::ModelConfig cfg;
    cfg.numLayers = 4;
    cfg.nextnPredictLayers = 4;
    tinycoder::Glm5Engine engine;
    std::string error;
    EXPECT_FALSE(engine.load(loader, cfg, &error));
    EXPECT_NE(error.find("numLayers"), std::string::npos);

    cfg.nextnPredictLayers = 0;
    cfg.glmKvHeads.clear();
    error.clear();
    EXPECT_FALSE(engine.load(loader, cfg, &error));
    EXPECT_NE(error.find("glmKvHeads"), std::string::npos);
}

TEST(ModelEngineReview, DeepSeek2RolesRejectedInsteadOfCollapsed) {
    Model model;
    ModelReviewTest::setArchitecture(model, tinycoder::ARCH_DEEPSEEK2);

    // A single plain user turn keeps the -p behaviour the checkpoint answers.
    EXPECT_EQ(model.formatChat({{"user", "hello"}}, true), "hello");

    // Other roles and multi-message role-bearing dialogs are rejected, so two
    // different role assignments can never silently become the same prompt.
    EXPECT_THROW(model.formatChat({{"system", "hello"}}, true),
                 std::invalid_argument);
    EXPECT_THROW(model.formatChat({{"user", "a"}, {"assistant", "b"}}, true),
                 std::invalid_argument);
    EXPECT_THROW(model.formatChat({{"user", "a"}, {"user", "b"}}, true),
                 std::invalid_argument);
}

class ModelGenerateStatusTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (SharedTestEnv::model == nullptr || !SharedTestEnv::modelLoaded) {
            GTEST_SKIP() << "Model not loaded: "
                         << (SharedTestEnv::loadError.empty()
                                     ? std::string("no model path")
                                     : SharedTestEnv::loadError);
        }
        model_ = SharedTestEnv::model;
        ModelReviewTest::setForwardFault(*model_, 0);
        ModelReviewTest::forceSampleToken(*model_, -1);
    }

    void TearDown() override {
        if (model_ != nullptr) {
            ModelReviewTest::setForwardFault(*model_, 0);
            ModelReviewTest::forceSampleToken(*model_, -1);
            model_->armAbortPredicate(nullptr);
        }
    }

    Model *model_ = nullptr;
};

TEST_F(ModelGenerateStatusTest, AbortReportsCancelled) {
    model_->armAbortPredicate([] { return true; });
    InferenceParams params;
    params.maxTokens = 4;
    params.temperature = 0.0f;
    const auto out = model_->generate("Hello", params, {});
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(model_->lastGenerateStatus(), GenerateStopReason::Cancelled);
}

TEST_F(ModelGenerateStatusTest, EmptyForwardIsAnError) {
    ModelReviewTest::setForwardFault(*model_, 1);
    InferenceParams params;
    params.maxTokens = 4;
    params.temperature = 0.0f;
    const auto out = model_->generate("Hello", params, {});
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(model_->lastGenerateStatus(), GenerateStopReason::Error);
    EXPECT_NE(model_->lastGenerateError().find("injected"), std::string::npos);
}

TEST_F(ModelGenerateStatusTest, IncompleteForwardIsAnError) {
    ModelReviewTest::setForwardFault(*model_, 2);
    InferenceParams params;
    params.maxTokens = 4;
    params.temperature = 0.0f;
    const auto out = model_->generate("Hello", params, {});
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(model_->lastGenerateStatus(), GenerateStopReason::Error);
    EXPECT_NE(model_->lastGenerateError().find("injected"), std::string::npos);
}

TEST_F(ModelGenerateStatusTest, FirstTokenEogEmitsNothingAndNoCallback) {
    ModelReviewTest::forceSampleToken(*model_, model_->tokenizer().eosTokenId());
    int callbacks = 0;
    InferenceParams params;
    params.maxTokens = 4;
    params.temperature = 0.0f;
    const auto out = model_->generate(
            "Hello", params, [&](int32_t, const std::string &) {
                ++callbacks;
                return true;
            });
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(callbacks, 0);
    EXPECT_EQ(model_->lastGenerateStatus(), GenerateStopReason::EndOfText);
}

TEST(ModelEngineReview, RequestedThreadsSurviveLoaderConfig) {
    if (SharedTestEnv::modelPath.empty() || SharedTestEnv::model == nullptr) {
        GTEST_SKIP() << "no model path from the shared test environment";
    }
    // TINYCODER_NTHREADS intentionally overrides the model request.
    if (std::getenv("TINYCODER_NTHREADS") != nullptr) {
        GTEST_SKIP() << "TINYCODER_NTHREADS overrides the requested thread count";
    }
    Model model;
    ASSERT_TRUE(model.setThreadCount(3));
    ASSERT_TRUE(model.setContextLength(1024));
    std::string error;
    if (!model.load(SharedTestEnv::modelPath, &error)) {
        // A second resident copy of a large checkpoint (e.g. the 9 GB qwen3)
        // cannot fit next to the shared model on a 22 GB card; only that
        // capacity failure takes the CPU fallback, so any other load defect
        // still fails the test.  The thread configuration is a loader/host
        // property, so check it on a CPU load; the GPU-resident question tests
        // cover the device path.
        const bool capacity =
                error.find("cannot grant a context window") != std::string::npos;
        ASSERT_TRUE(capacity) << "unexpected load failure: " << error;
        struct GpuOff {
            bool had = false;
            std::string old;
            GpuOff() {
                const char *e = std::getenv("TINYCODER_GPU");
                had = e != nullptr;
                old = e ? e : "";
                setenv("TINYCODER_GPU", "0", 1);
            }
            ~GpuOff() {
                if (had)
                    setenv("TINYCODER_GPU", old.c_str(), 1);
                else
                    unsetenv("TINYCODER_GPU");
            }
        } gpuOff;
        Model cpuModel;
        ASSERT_TRUE(cpuModel.setThreadCount(3));
        ASSERT_TRUE(cpuModel.setContextLength(1024));
        std::string cpuError;
        ASSERT_TRUE(cpuModel.load(SharedTestEnv::modelPath, &cpuError)) << cpuError;
        EXPECT_EQ(cpuModel.threadCount(), 3u);
        EXPECT_EQ(cpuModel.config().nThreads, 3u);
        EXPECT_FALSE(cpuModel.setThreadCount(5));
        return;
    }
    EXPECT_EQ(model.threadCount(), 3u);
    EXPECT_EQ(model.config().nThreads, 3u);
    EXPECT_FALSE(model.setThreadCount(5));
}

TEST_F(ModelGenerateStatusTest, MaxTokensIsReported) {
    const int32_t eos = model_->tokenizer().eosTokenId();
    int32_t nonEog = 1;
    if (model_->tokenizer().isEogToken(nonEog)) {
        nonEog = (eos == 2) ? 3 : 2;
    }
    ASSERT_FALSE(model_->tokenizer().isEogToken(nonEog));
    ModelReviewTest::forceSampleToken(*model_, nonEog);
    InferenceParams params;
    params.maxTokens = 1;
    params.temperature = 0.0f;
    const auto out = model_->generate(
            "Hello", params, [](int32_t, const std::string &) { return true; });
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(model_->lastGenerateStatus(), GenerateStopReason::MaxTokens);
}
