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

// The production Muse-Glimmer prompt is longer than 2,048 tokens and runs on the
// 26/26 split.  These tests exercise that split, past the local 2,048 ring, and
// assert both the numerical parity and the over-512-token factual answer.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "Model.hpp"
#include "SharedTestEnv.hpp"

namespace {

    class ScopedEnv {
    public:
        explicit ScopedEnv(const char *name)
            : name_(name), had_(std::getenv(name) != nullptr),
              old_(had_ ? std::getenv(name) : "") {}
        ~ScopedEnv() {
            if (had_)
                ::setenv(name_.c_str(), old_.c_str(), 1);
            else
                ::unsetenv(name_.c_str());
        }
        void set(const char *value) { ::setenv(name_.c_str(), value, 1); }
        void unset() { ::unsetenv(name_.c_str()); }

    private:
        std::string name_;
        bool had_ = false;
        std::string old_;
    };

    class MuseSplitTestBase : public ::testing::Test {
    protected:
        void SetUp() override {
            if (!SharedTestEnv::modelLoaded ||
                SharedTestEnv::config.architecture != tinycoder::ARCH_MUSE_GLIMMER) {
                GTEST_SKIP() << "requires a Muse-Glimmer TINYCODER_MODEL_PATH";
            }
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
                cudaGetLastError();
                GTEST_SKIP() << "requires two CUDA devices for the 26/26 split";
            }
        }

        static bool loadSplitContext(tinycoder::Model &m, uint32_t context, std::string &err) {
            if (!m.setContextLength(context)) {
                err = "setContextLength failed";
                return false;
            }
            const char *prev = std::getenv("TINYCODER_GPUS");
            const bool had = prev != nullptr;
            const std::string old = had ? prev : std::string();
            ::setenv("TINYCODER_GPUS", "2", 1);
            const bool loaded = m.load(SharedTestEnv::modelPath, &err);
            if (had)
                ::setenv("TINYCODER_GPUS", old.c_str(), 1);
            else
                ::unsetenv("TINYCODER_GPUS");
            return loaded;
        }

        static bool loadSplit(tinycoder::Model &m, std::string &err) {
            return loadSplitContext(m, 4096u, err);
        }

        static std::vector<uint32_t> top5(const tinycoder::Array<float> &logits) {
            std::vector<std::pair<float, uint32_t>> ranked;
            ranked.reserve(logits.size());
            for (size_t i = 0; i < logits.size(); ++i)
                ranked.emplace_back(logits.get(i), static_cast<uint32_t>(i));
            std::sort(ranked.begin(), ranked.end(),
                      [](const auto &a, const auto &b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
            std::vector<uint32_t> out;
            for (size_t i = 0; i < 5u && i < ranked.size(); ++i) out.push_back(ranked[i].second);
            return out;
        }
    };

    class MuseLongPrefillTest : public MuseSplitTestBase {};

    class MuseLongPrefillGate : public MuseSplitTestBase {};

    TEST_F(MuseLongPrefillTest, SplitRingParityUsesTensorCore) {
        ScopedEnv gem("TINYCODER_MUSE_ATTN_GEMM");
        gem.unset();
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplit(m, err)) << err;
        ASSERT_EQ(m.contextPlan().seqLen, 4096u);
        const std::vector<int32_t> tokens(2600u, 1);

        const auto beforeA = m.debugMuseAttentionChunks();
        auto logitsA = m.forward(tokens, false);
        const auto afterA = m.debugMuseAttentionChunks();
        ASSERT_GE(logitsA.size(), m.config().vocabSize);

        const uint64_t gemmA = afterA.first - beforeA.first;
        const uint64_t fmaA = afterA.second - beforeA.second;
        EXPECT_EQ(gemmA, 260u) << "5 prompt chunks x 52 layers";
        EXPECT_EQ(fmaA, 0u);

        m.clearKVCache();
        const auto beforeB = m.debugMuseAttentionChunks();
        gem.set("0");
        auto logitsB = m.forward(tokens, false);
        const auto afterB = m.debugMuseAttentionChunks();
        gem.unset();
        ASSERT_GE(logitsB.size(), m.config().vocabSize);
        const uint64_t gemmB = afterB.first - beforeB.first;
        const uint64_t fmaB = afterB.second - beforeB.second;
        EXPECT_EQ(gemmB, 52u) << "first chunk x 52 layers still uses the existing path";
        EXPECT_EQ(fmaB, 208u) << "4 later chunks x 52 layers take the kill switch";

        float maxAbs = 0.0f;
        bool finite = true;
        const size_t n = m.config().vocabSize;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(logitsA.get(i)) || !std::isfinite(logitsB.get(i)))
                finite = false;
            maxAbs = std::max(maxAbs, std::fabs(logitsA.get(i) - logitsB.get(i)));
        }
        EXPECT_TRUE(finite) << "split parity produced a non-finite logit";
        std::printf("[MuseLongPrefillTest] split/ring maxAbs=%.8f "
                    "gemm=%llu fma=%llu\n",
                    static_cast<double>(maxAbs),
                    static_cast<unsigned long long>(gemmA),
                    static_cast<unsigned long long>(fmaA));
        EXPECT_LE(maxAbs, 8.0e-1f);
        const auto topA = top5(logitsA);
        const auto topB = top5(logitsB);
        for (size_t i = 0; i < topA.size() && i < topB.size(); ++i) {
            std::printf("[MuseLongPrefillTest] top%zu a=%u(%.6f) b=%u(%.6f)\n", i,
                        topA[i], static_cast<double>(logitsA.get(topA[i])), topB[i],
                        static_cast<double>(logitsB.get(topB[i])));
        }
        EXPECT_EQ(topA[0], topB[0]);
        m.clearKVCache();
    }

    TEST_F(MuseLongPrefillTest, SplitPipelinePreservesLogits) {
        ScopedEnv pipe("TINYCODER_MUSE_SPLIT_PIPELINE");
        pipe.set("1");
        // The cublas attention GEMM is not bit-reproducible across two runs on
        // this box (two sequential runs differ by maxAbs ~0.50).  This test
        // isolates the scheduler with the deterministic FMA attention and
        // int8 Q+gate paths; the default path is covered by the text gate and
        // the existing maxAbs 0.8/top-1 gates.
        ScopedEnv attn("TINYCODER_MUSE_ATTN_GEMM");
        attn.set("0");
        ScopedEnv f16("TINYCODER_MUSE_FP16");
        f16.set("0");
        // 128-token chunks keep the first chunk below the 256-token materialized
        // attention threshold, so both arms stay on the deterministic FMA path
        // and the scheduler can be compared bit-for-bit.
        ScopedEnv chunk("TINYCODER_MUSE_CHUNK");
        chunk.set("128");
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplit(m, err)) << err;
        const std::vector<int32_t> tokens(2600u, 1);

        m.clearKVCache();
        const auto before = m.debugMuseSplitPipelineChunks();
        const uint64_t headBefore = m.debugMuseHeadCalls();
        auto logitsPipe = m.forward(tokens, false);
        const auto after = m.debugMuseSplitPipelineChunks();
        const uint64_t headAfter = m.debugMuseHeadCalls();
        ASSERT_GE(logitsPipe.size(), m.config().vocabSize);
        EXPECT_EQ(after.first - before.first, 20u);
        EXPECT_EQ(after.second - before.second, 0u);
        EXPECT_EQ(headAfter - headBefore, 1u) << "one LM head for the prompt tail";

        m.clearKVCache();
        const auto beforeSeq = m.debugMuseSplitPipelineChunks();
        const uint64_t headBeforeSeq = m.debugMuseHeadCalls();
        pipe.set("0");
        auto logitsSeq = m.forward(tokens, false);
        pipe.unset();
        const auto afterSeq = m.debugMuseSplitPipelineChunks();
        const uint64_t headAfterSeq = m.debugMuseHeadCalls();
        ASSERT_GE(logitsSeq.size(), m.config().vocabSize);
        EXPECT_EQ(afterSeq.first - beforeSeq.first, 0u);
        EXPECT_EQ(afterSeq.second - beforeSeq.second, 20u);
        EXPECT_EQ(headAfterSeq - headBeforeSeq, 1u) << "one LM head for the prompt tail";

        bool identical = true;
        bool finite = true;
        float maxAbs = 0.0f;
        size_t diffCount = 0;
        for (size_t i = 0; i < m.config().vocabSize; ++i) {
            if (!std::isfinite(logitsPipe.get(i)) || !std::isfinite(logitsSeq.get(i)))
                finite = false;
            if (logitsPipe.get(i) != logitsSeq.get(i)) {
                identical = false;
                ++diffCount;
            }
            maxAbs = std::max(maxAbs, std::fabs(logitsPipe.get(i) - logitsSeq.get(i)));
        }
        std::printf("[MuseLongPrefillTest] pipeline diff=%zu maxAbs=%.8f\n", diffCount,
                    static_cast<double>(maxAbs));
        EXPECT_TRUE(finite);
        EXPECT_TRUE(identical);
        m.clearKVCache();
    }

    TEST_F(MuseLongPrefillTest, SplitPipelineNoTailUsesFinalChunk) {
        ScopedEnv pipe("TINYCODER_MUSE_SPLIT_PIPELINE");
        pipe.set("1");
        // Keep the default attention GEMM and the fp16 Q+gate twins: this arm
        // covers the production attention path and the final R1 chunk that
        // owns the logits when the prompt ends exactly on a chunk boundary.
        ScopedEnv gem("TINYCODER_MUSE_ATTN_GEMM");
        gem.unset();
        ScopedEnv f16("TINYCODER_MUSE_FP16");
        f16.unset();
        ScopedEnv chunk("TINYCODER_MUSE_CHUNK");
        chunk.set("128");
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplit(m, err)) << err;
        const std::vector<int32_t> tokens(2048u, 1);

        m.clearKVCache();
        const auto before = m.debugMuseSplitPipelineChunks();
        const uint64_t headBefore = m.debugMuseHeadCalls();
        auto logitsPipe = m.forward(tokens, false);
        const auto after = m.debugMuseSplitPipelineChunks();
        const uint64_t headAfter = m.debugMuseHeadCalls();
        ASSERT_GE(logitsPipe.size(), m.config().vocabSize);
        EXPECT_EQ(after.first - before.first, 16u);
        EXPECT_EQ(after.second - before.second, 0u);
        EXPECT_EQ(headAfter - headBefore, 1u) << "no-tail prompt head once";

        m.clearKVCache();
        const auto beforeSeq = m.debugMuseSplitPipelineChunks();
        const uint64_t headBeforeSeq = m.debugMuseHeadCalls();
        pipe.set("0");
        auto logitsSeq = m.forward(tokens, false);
        const auto afterSeq = m.debugMuseSplitPipelineChunks();
        const uint64_t headAfterSeq = m.debugMuseHeadCalls();
        ASSERT_GE(logitsSeq.size(), m.config().vocabSize);
        EXPECT_EQ(afterSeq.first - beforeSeq.first, 0u);
        EXPECT_EQ(afterSeq.second - beforeSeq.second, 16u);
        EXPECT_EQ(headAfterSeq - headBeforeSeq, 1u) << "no-tail prompt head once";

        bool finite = true;
        float maxAbs = 0.0f;
        for (size_t i = 0; i < m.config().vocabSize; ++i) {
            if (!std::isfinite(logitsPipe.get(i)) || !std::isfinite(logitsSeq.get(i)))
                finite = false;
            maxAbs = std::max(maxAbs, std::fabs(logitsPipe.get(i) - logitsSeq.get(i)));
        }
        std::printf("[MuseLongPrefillTest] no-tail pipeline maxAbs=%.8f\n",
                    static_cast<double>(maxAbs));
        EXPECT_TRUE(finite);
        EXPECT_LE(maxAbs, 8.0e-1f);
        const auto topA = top5(logitsPipe);
        const auto topB = top5(logitsSeq);
        EXPECT_EQ(topA[0], topB[0]);
        m.clearKVCache();
    }

    TEST_F(MuseLongPrefillGate, AnswersOverChunk) {
        ScopedEnv gem("TINYCODER_MUSE_ATTN_GEMM");
        gem.unset();
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplit(m, err)) << err;
        ASSERT_EQ(m.contextPlan().seqLen, 4096u);

        std::string context;
        while (m.tokenizer().encode(context).size() < 2600u)
            context += "France is a country in Western Europe. Its capital city is Paris. ";
        const std::string prompt = m.formatChat(
                {{"system", "You are TinyCoder, an AI coding assistant. Be concise."},
                 {"user", context +
                                  "\nQuestion: What is the capital of France? Answer in "
                                  "one short sentence."}},
                true);
        ASSERT_GE(m.tokenizer().encode(prompt).size(), 2600u);

        m.clearKVCache();
        const auto before = m.debugMuseAttentionChunks();
        tinycoder::InferenceParams params;
        params.maxTokens = 64;
        params.temperature = 0.0f;
        params.seed = 42;
        std::string output;
        m.generate(prompt, params,
                   [&](int32_t, const std::string &text) {
                       output += text;
                       return true;
                   });
        const auto after = m.debugMuseAttentionChunks();
        const uint64_t gemm = after.first - before.first;
        const uint64_t fma = after.second - before.second;
        std::printf("[MuseLongPrefillGate] gemm=%llu fma=%llu output=%s\n",
                    static_cast<unsigned long long>(gemm),
                    static_cast<unsigned long long>(fma), output.c_str());
        EXPECT_NE(output.find("Paris"), std::string::npos) << output;
        EXPECT_GT(gemm, 2u);
        EXPECT_EQ(fma, 0u);
        m.clearKVCache();
    }


    // The reporter's acceptance case: the production 10,800-token prompt (21
    // chunks + a 48-token tail) must invoke the LM head once, not 69 times.
    // The 4,096-context split tests are a separate shape; this uses the
    // production 262,144 context that the 10.8k benchmark measures.
    TEST_F(MuseLongPrefillTest, HeadCallsOnlyAtFinalPosition10k) {
        ScopedEnv pipe("TINYCODER_MUSE_SPLIT_PIPELINE");
        pipe.set("0");
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplitContext(m, 262144u, err)) << err;
        // Use a production-like chat/text prompt.  The all-token-id-1 fixture
        // used by the shorter tests hangs independently on this split (a
        // separate pre-existing issue), so it cannot be the acceptance shape.
        std::string context;
        while (m.tokenizer().encode(context).size() < 10800u)
            context += "France is a country in Western Europe. Its capital city is Paris. ";
        const std::string prompt = m.formatChat(
                {{"system", "You are TinyCoder, an AI coding assistant. Be concise."},
                 {"user", context + "\nQuestion: What is the capital of France?"}},
                true);
        std::vector<int32_t> tokens = m.tokenizer().encode(prompt);
        ASSERT_GE(tokens.size(), 10800u);
        tokens.resize(10800u);

        m.clearKVCache();
        const uint64_t before = m.debugMuseHeadCalls();
        auto logits = m.forward(tokens, false);
        const uint64_t after = m.debugMuseHeadCalls();
        ASSERT_GE(logits.size(), m.config().vocabSize);
        EXPECT_EQ(after - before, 1u) << "10,800 prompt must run the LM head once, not per chunk/tail token";

        // The next token must continue at the right KV position and invoke the
        // head once per decode step.
        const uint64_t nextBefore = m.debugMuseHeadCalls();
        auto next = m.forward(std::vector<int32_t>{1}, false);
        const uint64_t nextAfter = m.debugMuseHeadCalls();
        ASSERT_GE(next.size(), m.config().vocabSize);
        EXPECT_EQ(nextAfter - nextBefore, 1u);
        m.clearKVCache();
    }


    // The decode stage profiler must record on the resident stream even when
    // only TINYCODER_MUSE_PROF is set (it disables the graph by itself).  The
    // old condition coupled the profiler start to TINYCODER_MUSE_NOGRAPH and
    // left all decode marks on the default stream, reporting ~0 ms.
    TEST_F(MuseLongPrefillTest, DecodeProfilerUsesResidentStream) {
        ScopedEnv prof("TINYCODER_MUSE_PROF");
        prof.set("1");
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplit(m, err)) << err;
        const std::vector<int32_t> tokens(2600u, 1);
        m.clearKVCache();
        auto prefill = m.forward(tokens, false);
        ASSERT_GE(prefill.size(), m.config().vocabSize);

        testing::internal::CaptureStderr();
        auto next = m.forward(std::vector<int32_t>{1}, false);
        const std::string output = testing::internal::GetCapturedStderr();
        ASSERT_GE(next.size(), m.config().vocabSize);
        ASSERT_NE(output.find("[museprof] gpu total"), std::string::npos) << output;
        double total = 0.0;
        const size_t pos = output.find("[museprof] gpu total ");
        ASSERT_NE(pos, std::string::npos);
        ASSERT_EQ(std::sscanf(output.c_str() + pos, "[museprof] gpu total %lf ms",
                              &total),
                  1);
        EXPECT_GT(total, 0.0) << "decode profiler marks landed on the default stream";
        m.clearKVCache();
    }


    // A repeated prompt prefix must reuse the resident KV instead of clearing
    // it.  The second generation's prefill processes only the suffix and still
    // answers the question.
    TEST_F(MuseLongPrefillTest, RepeatedPromptReusesKVPrefix) {
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplit(m, err)) << err;
        std::string context;
        while (m.tokenizer().encode(context).size() < 2600u)
            context += "France is a country in Western Europe. Its capital city is Paris. ";
        const std::string prompt = m.formatChat(
                {{"user", context +
                                  "\nQuestion: What is the capital of France? Answer in one short sentence."}},
                true);
        ASSERT_GE(m.tokenizer().encode(prompt).size(), 2600u);
        tinycoder::InferenceParams params;
        params.maxTokens = 1;
        params.temperature = 0.0f;
        params.seed = 42;
        std::string first;
        m.generate(prompt, params, [&](int32_t, const std::string &t) {
            first += t;
            return true;
        });
        const uint64_t head1 = m.debugMuseHeadCalls();
        const std::string prompt2 =
                prompt + "\nQuestion: Which country is Paris in? Answer in one short sentence.";
        std::string second;
        m.generate(prompt2, params, [&](int32_t, const std::string &t) {
            second += t;
            return true;
        });
        const uint64_t head2 = m.debugMuseHeadCalls();
        ASSERT_FALSE(first.empty());
        ASSERT_FALSE(second.empty());
        // The second prefill should not re-read the 2,600-token prefix: only
        // its suffix goes through the LM head plus the one generated token.
        EXPECT_LE(head2 - head1, 3u) << "prefix was not reused; heads=" << (head2 - head1);
        m.clearKVCache();
    }

}// namespace
