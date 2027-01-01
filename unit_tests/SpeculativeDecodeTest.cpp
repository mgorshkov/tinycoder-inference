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

// SpeculativeDecodeTest.cpp - unit tests for the N-gram / suffix-lookup
// drafter (speculative decoding).  Pure function; needs no model or GPU.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "SpeculativeDecode.hpp"

namespace spec = tinycoder::spec;

namespace {

    using tinycoder::spec::DraftConfig;
    using tinycoder::spec::draftConfigFromEnv;
    using tinycoder::spec::Drafter;
    using tinycoder::spec::ngramDraft;

    std::string getEnvOrEmpty(const char *name) {
        const char *v = std::getenv(name);
        return v != nullptr ? std::string(v) : std::string();
    }

    void setEnvOrUnset(const char *name, const std::string &value) {
        if (value.empty()) {
            ::unsetenv(name);
        } else {
            ::setenv(name, value.c_str(), 1);
        }
    }

}// namespace

TEST(SpeculativeDecodeTest, EmptyHistoryProducesNoDraft) {
    EXPECT_TRUE(ngramDraft({}, 4, 3, 5).empty());
}

TEST(SpeculativeDecodeTest, NoNgramMatchProducesNoDraft) {
    // Every 3..5 token suffix occurs only once.
    const std::vector<int32_t> history = {10, 20, 30, 40, 50};
    EXPECT_TRUE(ngramDraft(history, 4, 3, 5).empty());
}

TEST(SpeculativeDecodeTest, ProposesTokensFollowingEarlierSuffixOccurrence) {
    // Suffix [1,2,3] last occurred at index 0, followed by [4,5,1,2].
    const std::vector<int32_t> history = {1, 2, 3, 4, 5, 1, 2, 3};
    const std::vector<int32_t> want = {4, 5, 1, 2};
    EXPECT_EQ(ngramDraft(history, 4, 3, 5), want);
}

TEST(SpeculativeDecodeTest, RespectsMaxDraftLength) {
    const std::vector<int32_t> history = {1, 2, 3, 4, 5, 1, 2, 3};
    EXPECT_EQ(ngramDraft(history, 1, 3, 5), (std::vector<int32_t>{4}));
    EXPECT_EQ(ngramDraft(history, 2, 3, 5), (std::vector<int32_t>{4, 5}));
    EXPECT_TRUE(ngramDraft(history, 0, 3, 5).empty());
}

TEST(SpeculativeDecodeTest, RequiresAtLeastMinMatchTokens) {
    // Suffix length 3 occurs once only; length 2 (7,8) repeats.
    const std::vector<int32_t> history = {7, 8, 9, 7, 8};
    EXPECT_TRUE(ngramDraft(history, 4, 3, 5).empty());
    EXPECT_EQ(ngramDraft(history, 4, 2, 5), (std::vector<int32_t>{9, 7, 8}));
}

TEST(SpeculativeDecodeTest, MostRecentOccurrenceWins) {
    // The 3-gram [1,2,3] occurs twice before the suffix; the last one
    // (index 4, followed by 42) must win over the earlier one (followed by 99).
    const std::vector<int32_t> history = {1, 2, 3, 99, 1, 2, 3, 42, 1, 2, 3};
    const std::vector<int32_t> got = ngramDraft(history, 2, 3, 3);
    ASSERT_GE(got.size(), 2u);
    EXPECT_EQ(got[0], 42);
    EXPECT_EQ(got[1], 1);
}

TEST(SpeculativeDecodeTest, LongestSuffixMatchWins) {
    // Suffix [1,2,3,4] occurred at index 0 (continues 55,9,...);
    // suffix [2,3,4] also occurred later at index 6 (continues 66,1,...).
    // The longest match (4 tokens) must win.
    const std::vector<int32_t> history = {1, 2, 3, 4, 55, 9, 2, 3, 4,
                                          66, 1, 2, 3, 4};
    const std::vector<int32_t> got = ngramDraft(history, 2, 3, 5);
    ASSERT_GE(got.size(), 2u);
    EXPECT_EQ(got[0], 55);
    EXPECT_EQ(got[1], 9);
}

TEST(SpeculativeDecodeTest, RepeatingTokenGetsFullDraftFromEarlierOverlap) {
    // A greedy loop that degenerates into one repeated token leaves the most
    // recent overlap ending at history.size()-1 (only ONE following token).
    // The drafter must prefer the earlier occurrence that has a full draft.
    const std::vector<int32_t> history = {5, 5, 5, 5, 5, 5, 5, 5};
    EXPECT_EQ(ngramDraft(history, 3, 3, 5), (std::vector<int32_t>{5, 5, 5}));
    EXPECT_EQ(ngramDraft(history, 6, 3, 5), (std::vector<int32_t>{5, 5, 5}));
}

TEST(SpeculativeDecodeTest, ProposalsNeverReadPastHistory) {
    // The matched occurrence ends at most one token before the suffix start,
    // so only tokens already present in history are ever proposed.
    const std::vector<int32_t> history = {5, 1, 2, 3};
    const std::vector<int32_t> got = ngramDraft(history, 8, 2, 5);
    // Suffix [2,3] last occurred nowhere earlier; suffix [1,2,3]? only once;
    // with minMatch=2 the suffix [2,3]... history starts 5,1,2,3 so no match.
    EXPECT_TRUE(got.empty());
}

TEST(SpeculativeDecodeTest, ConfigFromEnvDefaultsAndOverrides) {
    const std::string oldSpec = getEnvOrEmpty("TINYCODER_SPEC");
    const std::string oldK = getEnvOrEmpty("TINYCODER_SPEC_K");
    const std::string oldMin = getEnvOrEmpty("TINYCODER_SPEC_MIN_N");
    const std::string oldMax = getEnvOrEmpty("TINYCODER_SPEC_MAX_N");
    ::unsetenv("TINYCODER_SPEC");
    ::unsetenv("TINYCODER_SPEC_K");
    ::unsetenv("TINYCODER_SPEC_MIN_N");
    ::unsetenv("TINYCODER_SPEC_MAX_N");

    {
        const auto c = draftConfigFromEnv();
        EXPECT_TRUE(c.enabled);
        EXPECT_FALSE(c.explicitlyEnabled);
        EXPECT_EQ(c.maxDraft, 6u);
        EXPECT_EQ(c.minMatch, 3u);
        EXPECT_EQ(c.maxMatch, 5u);
    }
    ::setenv("TINYCODER_SPEC", "0", 1);
    ::setenv("TINYCODER_SPEC_K", "4", 1);
    ::setenv("TINYCODER_SPEC_MIN_N", "2", 1);
    ::setenv("TINYCODER_SPEC_MAX_N", "4", 1);
    {
        const auto c = draftConfigFromEnv();
        EXPECT_FALSE(c.enabled);
        EXPECT_FALSE(c.explicitlyEnabled);
        EXPECT_EQ(c.maxDraft, 4u);
        EXPECT_EQ(c.minMatch, 2u);
        EXPECT_EQ(c.maxMatch, 4u);
    }
    ::setenv("TINYCODER_SPEC", "1", 1);
    {
        const auto c = draftConfigFromEnv();
        EXPECT_TRUE(c.enabled);
        EXPECT_TRUE(c.explicitlyEnabled);
    }
    ::setenv("TINYCODER_SPEC", "0", 1);
    // maxMatch below minMatch is repaired upwards.
    ::setenv("TINYCODER_SPEC_MIN_N", "5", 1);
    ::setenv("TINYCODER_SPEC_MAX_N", "2", 1);
    {
        const auto c = draftConfigFromEnv();
        EXPECT_EQ(c.minMatch, 5u);
        EXPECT_EQ(c.maxMatch, 5u);
    }

    setEnvOrUnset("TINYCODER_SPEC", oldSpec);
    setEnvOrUnset("TINYCODER_SPEC_K", oldK);
    setEnvOrUnset("TINYCODER_SPEC_MIN_N", oldMin);
    setEnvOrUnset("TINYCODER_SPEC_MAX_N", oldMax);
}

TEST(SpeculativeDecodeTest, ConfigFromEnvHonoursApiDefaultsAndDrafterKnob) {
    const std::string oldDrafter = getEnvOrEmpty("TINYCODER_SPEC_DRAFTER");
    const std::string oldK = getEnvOrEmpty("TINYCODER_SPEC_K");
    ::unsetenv("TINYCODER_SPEC_DRAFTER");
    ::unsetenv("TINYCODER_SPEC_K");

    DraftConfig api;
    api.enabled = false;
    api.maxDraft = 3;
    api.minMatch = 2;
    api.maxMatch = 4;
    api.drafter = Drafter::Mtp;
    {
        const auto c = draftConfigFromEnv(&api);
        EXPECT_FALSE(c.enabled);
        EXPECT_EQ(c.maxDraft, 3u);
        EXPECT_EQ(c.minMatch, 2u);
        EXPECT_EQ(c.maxMatch, 4u);
        EXPECT_EQ(c.drafter, Drafter::Mtp);
    }
    // Third argument is the overwrite flag, not a length.
    ::setenv("TINYCODER_SPEC_DRAFTER", "ngram", 1);//-V666
    ::setenv("TINYCODER_SPEC_K", "5", 1);
    {
        const auto c = draftConfigFromEnv(&api);
        EXPECT_FALSE(c.enabled);
        EXPECT_EQ(c.maxDraft, 5u);
        EXPECT_EQ(c.drafter, Drafter::Ngram);
    }
    ::setenv("TINYCODER_SPEC_DRAFTER", "auto", 1);//-V666
    {
        const auto c = draftConfigFromEnv(&api);
        EXPECT_EQ(c.drafter, Drafter::Auto);
    }

    setEnvOrUnset("TINYCODER_SPEC_DRAFTER", oldDrafter);
    setEnvOrUnset("TINYCODER_SPEC_K", oldK);
}

TEST(SpeculativeDecodeTest, DflashConfigParsesKAndDrafter) {
    const std::string oldDrafter = getEnvOrEmpty("TINYCODER_SPEC_DRAFTER");
    const std::string oldDflashK = getEnvOrEmpty("TINYCODER_DFLASH_K");
    ::unsetenv("TINYCODER_DFLASH_K");
    ::setenv("TINYCODER_SPEC_DRAFTER", "dflash", 1);
    EXPECT_EQ(spec::draftConfigFromEnv().drafter, spec::Drafter::Dflash);
    EXPECT_EQ(spec::draftConfigFromEnv().dflashMaxDraft, 7u);
    ::setenv("TINYCODER_DFLASH_K", "15", 1);
    EXPECT_EQ(spec::draftConfigFromEnv().dflashMaxDraft, 15u);
    ::setenv("TINYCODER_DFLASH_K", "99", 1);
    EXPECT_EQ(spec::draftConfigFromEnv().dflashMaxDraft, 15u);
    setEnvOrUnset("TINYCODER_SPEC_DRAFTER", oldDrafter);
    setEnvOrUnset("TINYCODER_DFLASH_K", oldDflashK);
}

TEST(SpeculativeDecodeTest, DflashBackendSelection) {
    spec::DraftConfig cfg;
    cfg.enabled = true;

    cfg.drafter = spec::Drafter::Auto;
    auto s = spec::selectDraftBackend(cfg, true, true, true, false);
    EXPECT_TRUE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_FALSE(s.useMtp);
    EXPECT_TRUE(s.allowNgram);

    s = spec::selectDraftBackend(cfg, true, true, false, false);
    EXPECT_TRUE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_TRUE(s.allowNgram);

    s = spec::selectDraftBackend(cfg, true, false, false, false);
    EXPECT_FALSE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_TRUE(s.allowNgram);

    cfg.explicitlyEnabled = true;
    s = spec::selectDraftBackend(cfg, true, false, false, false);
    EXPECT_TRUE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_TRUE(s.allowNgram);
    cfg.explicitlyEnabled = false;

    cfg.drafter = spec::Drafter::Dflash;
    s = spec::selectDraftBackend(cfg, true, false, true, false);
    EXPECT_TRUE(s.specOn);
    EXPECT_TRUE(s.useDflash);
    EXPECT_FALSE(s.useMtp);
    EXPECT_FALSE(s.allowNgram);

    s = spec::selectDraftBackend(cfg, true, true, false, false);
    EXPECT_FALSE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_FALSE(s.allowNgram);

    cfg.drafter = spec::Drafter::Ngram;
    s = spec::selectDraftBackend(cfg, true, true, true, false);
    EXPECT_TRUE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_TRUE(s.allowNgram);

    cfg.drafter = spec::Drafter::Mtp;
    s = spec::selectDraftBackend(cfg, true, false, false, true);
    EXPECT_TRUE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_TRUE(s.useMtp);
    EXPECT_FALSE(s.allowNgram);

    cfg.enabled = false;
    s = spec::selectDraftBackend(cfg, true, true, true, true);
    EXPECT_FALSE(s.specOn);
    EXPECT_FALSE(s.useDflash);
    EXPECT_FALSE(s.useMtp);
    EXPECT_FALSE(s.allowNgram);

    cfg.enabled = true;
    cfg.drafter = spec::Drafter::Auto;
    s = spec::selectDraftBackend(cfg, false, true, true, true);
    EXPECT_FALSE(s.specOn);
}

TEST(SpeculativeDecodeTest, CommittedRowsForStopped) {
    EXPECT_EQ(spec::committedRowsAfterVerify(false, false, 3, 5), 6u);
    EXPECT_EQ(spec::committedRowsAfterVerify(true, false, 3, 5), 4u);
    EXPECT_EQ(spec::committedRowsAfterVerify(false, true, 3, 5), 4u);
    EXPECT_EQ(spec::committedRowsAfterVerify(true, true, 3, 5), 4u);
}
