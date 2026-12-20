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

// Qwen4Budget.hpp -- how much VRAM the qwen4 GPU path may keep as its resident
// whole-matrix cache, from the card's total and free memory alone.
//
// The qwen4 path caches whole matrices (and whole expert matrices) on the
// device up to a budget.  That budget used to be a flat 7 GiB for every card
// between 10 and 24 GB, which left half of a 22 GB card idle.  The 22 GB
// modded cards in this box report 21.48 GiB and now size the cache to the card;
// every other band is unchanged: 10-22.5 GiB keeps 7 GiB (the 11 GB reference
// rows), 22.5-24 GiB keeps 7 GiB too (a 24 GB card can report slightly under
// 24 GiB after reserved memory and must not move), and >= 24 GiB keeps the
// datacenter formula.  The numbers are policy, not physics: the CACHE_MB=19000
// run showed that 19 GB of cache is too much -- the forward OOM'd mid-run --
// so the 4.5 GiB headroom here leaves the ~15.5 GiB cap this policy uses.

#pragma once

#include <algorithm>
#include <cstdint>

namespace tinycoder::gpu {

    /// @brief Resident-cache cap in bytes for a card with `totalBytes` of VRAM
    ///        and `freeBytes` currently free.
    inline uint64_t qwen4ResidentCacheBudget(uint64_t totalBytes, uint64_t freeBytes) {
        constexpr uint64_t gib = 1024ull * 1024ull * 1024ull;
        if (totalBytes >= 24ull * gib) {
            // Datacenter and 24 GB cards: as much as is free, minus headroom.
            const uint64_t headroom = 2560ull * 1024ull * 1024ull;
            const uint64_t avail = freeBytes > headroom ? freeBytes - headroom : 0;
            const uint64_t cap = totalBytes > 4ull * gib ? totalBytes - 4ull * gib : 0;
            return std::min(avail, cap);
        }
        if (totalBytes >= 20ull * gib && totalBytes < 22ull * gib + gib / 2) {
            // 22 GB modded cards (21.48 GiB reported) are the only cards in
            // this band.  CACHE_MB=19000 showed 19 GB of cache is too much --
            // the forward OOM'd mid-run -- so keep 4.5 GiB back: the cap this
            // policy uses is ~15.5 GiB.  The band stops below 22.5 GiB so a
            // 24 GB card reporting slightly under 24 GiB keeps its 7 GiB.
            const uint64_t headroom = 4608ull * 1024ull * 1024ull;
            const uint64_t avail = freeBytes > headroom ? freeBytes - headroom : 0;
            const uint64_t cap = totalBytes > 6ull * gib ? totalBytes - 6ull * gib : 0;
            return std::min(avail, cap);
        }
        // 10 GiB up to 22.5 GiB: the 11 GB reference cards and the 22.5-24 GiB
        // band that must not move with a 24 GB card's reserved memory.
        if (totalBytes >= 10ull * gib) return 7168ull * 1024ull * 1024ull;
        if (totalBytes >= 8ull * gib) return 4096ull * 1024ull * 1024ull;
        return 3072ull * 1024ull * 1024ull;
    }

}// namespace tinycoder::gpu
