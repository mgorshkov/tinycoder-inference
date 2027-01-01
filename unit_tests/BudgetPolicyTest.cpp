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

// BudgetPolicyTest.cpp -- the resident-cache cap the qwen4 GPU path picks for a
// card, from its total and free VRAM alone.
//
// The 22 GB cards in this box used to land in the 10-24 GB band and get a flat
// 7 GiB, leaving half the card idle; the 11 GB reference card must keep its
// 7 GiB or every published 2080 Ti row moves without being re-measured.  These
// tests pin both halves of that decision, and the small-card bands the 5060
// and the constrained cards rely on.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>

#include "gpu/Qwen4Budget.hpp"

namespace {
    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
}

TEST(Qwen4BudgetPolicy, TwentyTwoGigCardUsesMostOfTheCard) {
    // 22 GB card, 19 GiB free after the front: cap must exceed the old 7 GiB
    // and must leave more than 3 GiB of headroom.
    const uint64_t cap = tinycoder::gpu::qwen4ResidentCacheBudget(22 * kGiB, 19 * kGiB);
    EXPECT_GT(cap, 12 * kGiB);
    EXPECT_LT(cap, 19 * kGiB - 3 * kGiB);
}

TEST(Qwen4BudgetPolicy, ElevenGigCardKeepsSevenGiB) {
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(11 * kGiB, 9 * kGiB), 7 * kGiB);
}

TEST(Qwen4BudgetPolicy, EightGigCardsThatReportUnderEightGiB) {
    // cudaMemGetInfo total on real 8 GB cards (reporter values): an RTX 3070
    // reports 7858 MiB (7.675 GiB) and an RTX 5060 reports 8151 MiB (7.96 GiB).
    // Both must land in the 8 GB band and get the measured 3 GiB budget.
    constexpr uint64_t mib = 1024ull * 1024ull;
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(7858 * mib, 7 * kGiB),
              3 * kGiB);
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(8151 * mib, 7 * kGiB),
              3 * kGiB);
}

TEST(Qwen4BudgetPolicy, EightGigBandStartsAtSevenPointFiveGiB) {
    constexpr uint64_t mib = 1024ull * 1024ull;
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(7680 * mib, 7 * kGiB),
              3 * kGiB);
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(7679 * mib, 6 * kGiB),
              2 * kGiB);
}

TEST(Qwen4BudgetPolicy, SmallCardsUseTheConstrictedBands) {
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(9 * kGiB, 8 * kGiB),
              3 * kGiB);
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(6 * kGiB, 5 * kGiB),
              2 * kGiB);
}

TEST(Qwen4BudgetPolicy, TwentyOnePointFiveGiBIsInTheNewBand) {
    // Above the 20 GiB floor, still below the 22.5 GiB ceiling: 19 - 4.5 GiB.
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(21 * kGiB + kGiB / 2, 19 * kGiB),
              14 * kGiB + kGiB / 2);
}

TEST(Qwen4BudgetPolicy, TwentyTwoPointFiveGiBKeepsSevenGiB) {
    // The ceiling is exclusive so a 24 GB card under-reporting after reserved
    // memory cannot be captured by the modded-22 GB band.
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(22 * kGiB + kGiB / 2, 20 * kGiB),
              7 * kGiB);
}

TEST(Qwen4BudgetPolicy, LowBudgetUsesPerSliceExpertCache) {
    // 3 and 7 GiB budgets cannot hold a full expert set; a 22 GB card's
    // ~16 GiB budget holds its half set for the two-card rows.  The env knob
    // overrides both directions for the A/B.
    unsetenv("TINYCODER_QWEN4_FULL_EXPS");
    EXPECT_FALSE(tinycoder::gpu::qwen4CacheWholeExpertMatrices(3 * kGiB));
    EXPECT_FALSE(tinycoder::gpu::qwen4CacheWholeExpertMatrices(7 * kGiB));
    EXPECT_TRUE(tinycoder::gpu::qwen4CacheWholeExpertMatrices(16 * kGiB));
    EXPECT_TRUE(tinycoder::gpu::qwen4CacheWholeExpertMatrices(17 * kGiB));
    setenv("TINYCODER_QWEN4_FULL_EXPS", "0", 1);
    EXPECT_FALSE(tinycoder::gpu::qwen4CacheWholeExpertMatrices(17 * kGiB));
    setenv("TINYCODER_QWEN4_FULL_EXPS", "1", 1);
    EXPECT_TRUE(tinycoder::gpu::qwen4CacheWholeExpertMatrices(3 * kGiB));
    unsetenv("TINYCODER_QWEN4_FULL_EXPS");
}

TEST(Qwen4BudgetPolicy, TwentyFourGiBIsTheDatacenterBranch) {
    // min(free - 2.5 GiB, total - 4 GiB) = min(17.5, 20) GiB.
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(24 * kGiB, 20 * kGiB),
              17 * kGiB + kGiB / 2);
}
