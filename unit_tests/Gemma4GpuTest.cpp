/*
 ⚡ TinyCoder AI

 Copyright (c) 2026 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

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

#include "gpu/Gemma4Gpu.hpp"
#include "Model.hpp"

#include <cstdlib>
#include <string>

// Gate for the gemma4 resident GPU path (Nemotron-3.5-Bolt).
//
// Task 1 covers only the weight upload: every tensor the decode path needs must
// reach the device once, both block classes (SWA 2048-wide and full 4096-wide
// attn_q) must be present, and a build that cannot fit must fail cleanly rather
// than half-allocate or abort -- the forward relies on a false return to fall
// back to the CPU path.
namespace {
    const char *kModelEnv = "TINYCODER_GEMMA4_TEST_MODEL";

    std::string modelPath() {
        const char *p = std::getenv(kModelEnv);
        return p != nullptr ? std::string(p) : std::string();
    }
}// namespace

TEST(Gemma4GpuTest, BuildsFromCheckpoint) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";

    // Load host-side only: this test measures our own upload, and the model's own
    // device offload would allocate a second copy that cannot fit beside it.
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    EXPECT_EQ(model.config().architecture, tinycoder::ARCH_GEMMA4);

    tinycoder::gemma4gpu::Resident R;
    std::string err;
    ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;

    // The dense weights are ~2.5 GiB (the 3.0 GB per-layer token table is
    // deliberately not uploaded) plus the KV cache.
    const size_t bytes = tinycoder::gemma4gpu::deviceBytes(R);
    EXPECT_GT(bytes, size_t{2} << 30);
    EXPECT_LT(bytes, size_t{4} << 30);

    // Both block classes must be resident: SWA block 0 has a 2048-row attn_q,
    // full block 5 has 4096.  A build that uploaded one class would pass the
    // byte-range check above and fail here.
    EXPECT_TRUE(tinycoder::gemma4gpu::hasBlockWeights(R, 0));
    EXPECT_TRUE(tinycoder::gemma4gpu::hasBlockWeights(R, 5));
    EXPECT_TRUE(tinycoder::gemma4gpu::hasBlockWeights(R, 41));
    EXPECT_EQ(tinycoder::gemma4gpu::blockAttnRows(R, 0), 2048u);
    EXPECT_EQ(tinycoder::gemma4gpu::blockAttnRows(R, 5), 4096u);

    tinycoder::gemma4gpu::clear(R);
    EXPECT_EQ(tinycoder::gemma4gpu::deviceBytes(R), 0u);
}

TEST(Gemma4GpuTest, RefusesWhenItCannotFit) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";

    // Load host-side only: this test measures our own upload, and the model's own
    // device offload would allocate a second copy that cannot fit beside it.
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;

    // 1M positions of f16 KV for 24 slots x 2 heads x 512 is ~48 GiB, so this
    // must be refused by the allocator, not attempted.
    tinycoder::gemma4gpu::Resident R;
    std::string err;
    EXPECT_FALSE(tinycoder::gemma4gpu::build(R, model, err, /*maxSeqLen=*/1000000u));
    EXPECT_FALSE(err.empty());
    // Refusal must leave the path usable for a smaller request afterwards.
    EXPECT_TRUE(tinycoder::gemma4gpu::available());
    tinycoder::gemma4gpu::clear(R);
}
