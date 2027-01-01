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

// SpeculativeDecode.cpp - N-gram / suffix-lookup drafter (PLD) and its config.

#include "SpeculativeDecode.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace tinycoder::spec {

    DraftConfig draftConfigFromEnv(const DraftConfig *defaults) {
        DraftConfig c = defaults != nullptr ? *defaults : DraftConfig{};
        if (const char *e = std::getenv("TINYCODER_SPEC")) {
            c.enabled = !(e[0] == '0' || e[0] == '\0');
            if (c.enabled) c.explicitlyEnabled = true;
        }
        if (const char *e = std::getenv("TINYCODER_SPEC_K")) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 32) c.maxDraft = static_cast<uint32_t>(v);
        }
        if (const char *e = std::getenv("TINYCODER_SPEC_MIN_N")) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 64) c.minMatch = static_cast<uint32_t>(v);
        }
        if (const char *e = std::getenv("TINYCODER_SPEC_MAX_N")) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 64) c.maxMatch = static_cast<uint32_t>(v);
        }
        if (const char *e = std::getenv("TINYCODER_SPEC_DRAFTER")) {
            const std::string d(e);
            if (d == "ngram" || d == "1") {
                c.drafter = Drafter::Ngram;
            } else if (d == "mtp" || d == "2") {
                c.drafter = Drafter::Mtp;
            } else if (d == "dflash" || d == "3") {
                c.drafter = Drafter::Dflash;
            } else if (d == "auto" || d == "0" || d.empty()) {
                c.drafter = Drafter::Auto;
            }
        }
        if (const char *e = std::getenv("TINYCODER_DFLASH_K")) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1) c.dflashMaxDraft = static_cast<uint32_t>(std::min<long>(v, 15));
        }
        if (c.maxMatch < c.minMatch) c.maxMatch = c.minMatch;
        return c;
    }

    DraftSelection selectDraftBackend(const DraftConfig &cfg,
                                      bool speculativeSupported,
                                      bool speculativeDefaultEnabled,
                                      bool dflashAvailable,
                                      bool mtpAvailable) {
        DraftSelection s;
        if (!cfg.enabled || !speculativeSupported) return s;
        switch (cfg.drafter) {
            case Drafter::Dflash:
                s.useDflash = dflashAvailable;
                s.allowNgram = false;
                s.specOn = dflashAvailable;
                break;
            case Drafter::Ngram:
                s.allowNgram = true;
                s.specOn = cfg.explicitlyEnabled || speculativeDefaultEnabled;
                break;
            case Drafter::Mtp:
                s.useMtp = mtpAvailable;
                s.allowNgram = false;
                s.specOn = true;
                break;
            case Drafter::Auto:
            default:
                // DFlash is explicit-only: its measured decode is slower than
                // the n-gram drafter on Muse at the published protocol. Auto
                // therefore keeps the zero-cost n-gram path.
                s.allowNgram = true;
                s.specOn = cfg.explicitlyEnabled || speculativeDefaultEnabled;
                break;
        }
        return s;
    }

    size_t committedRowsAfterVerify(bool rejected, bool stopped, size_t accepted,
                                    size_t drafts) {
        return (rejected || stopped) ? accepted + 1 : drafts + 1;
    }

    std::vector<int32_t> ngramDraft(const std::vector<int32_t> &history,
                                    uint32_t maxDraft, uint32_t minMatch,
                                    uint32_t maxMatch) {
        std::vector<int32_t> out;
        const size_t n = history.size();
        if (maxDraft == 0 || minMatch == 0 || n < minMatch) return out;
        const size_t hi = std::min<size_t>(maxMatch, n);
        // Longest suffix first: a longer match is a stronger signal and wins
        // over shorter ones (which may point at a different continuation).
        for (size_t m = hi; m >= minMatch; --m) {
            if (m > n) continue;
            const size_t patStart = n - m;
            // Walk matches of this length from the most recent backwards and
            // keep the first one that yields a full draft.  A match that
            // starts right before the suffix has only one following token
            // (the repeating-token case: "391 391 391 391 ..." would propose a
            // single token when the most recent overlap ends at n-1); an
            // earlier occurrence of the same n-gram has more continuation to
            // offer, so prefer the match with the longest available continuation
            // and keep the most recent one on ties.
            size_t bestP = std::string::npos;
            size_t bestAvail = 0;
            for (size_t p = patStart; p > 0;) {
                --p;
                bool eq = true;
                for (size_t i = 0; i < m; ++i) {
                    if (history[p + i] != history[patStart + i]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq) continue;
                // p + m <= patStart + m - 1 = n - 1, so at least one
                // following token exists.
                const size_t avail = n - (p + m);
                if (avail > bestAvail) {
                    bestAvail = avail;
                    bestP = p;
                    if (bestAvail >= maxDraft) break;
                }
            }
            if (bestP != std::string::npos) {
                const size_t from = bestP + m;
                const size_t take = std::min<size_t>(
                        {static_cast<size_t>(maxDraft), bestAvail});
                out.assign(history.begin() + static_cast<std::ptrdiff_t>(from),
                           history.begin() + static_cast<std::ptrdiff_t>(from + take));
                return out;
            }
        }
        return out;
    }

}// namespace tinycoder::spec
