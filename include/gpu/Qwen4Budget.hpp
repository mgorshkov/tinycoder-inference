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
// device up to a budget.  Bands:
//   * >= 24 GiB: free minus 2.5 GiB headroom, capped at total minus 4 GiB.
//   * [20, 22.5) GiB: the 22 GB modded cards; free minus 4.5 GiB, capped at
//     total minus 6 GiB (the CACHE_MB=19000 run OOM'd mid-run, so 19 GB is too
//     much).
//   * [10, 20) GiB and [22.5, 24) GiB: 7 GiB (the 11 GB reference rows; a
//     24 GB card can report slightly under 24 GiB after reserved memory).
//   * [7.5, 10) GiB: 3 GiB for 8 GB cards.  `cudaMemGetInfo` total is below
//      8 GiB on real 8 GB cards because reserved memory is excluded: an RTX
//      3070 reports 7858 MiB and an RTX 5060 reports 8151 MiB.  The band
//      therefore starts at 7680 MiB (7.5 GiB).  The budget is 3 GiB, not 4:
//      on the 3070, explicit 3072 MiB measured tg128 9.14 +/- 0.29 with
//      6143 MiB resident, against 8.66 +/- 0.97 (repeat 8.80 +/- 0.76, range
//      7.4..10.1) and 7021 MiB resident for 4000 MiB, and the adaptive 3072
//      run measured 9.34 +/- 0.09.  7168 MiB still OOM'd on that card.
//   * below 7.5 GiB: 2 GiB for very constrained cards.
// These numbers are policy, not physics; every published row's card is in the
// 7 GiB or datacenter bands.

#pragma once

#include <algorithm>
#include <cstdint>

namespace tinycoder::gpu {

    /// @brief Resident-cache cap in bytes for a card with `totalBytes` of VRAM
    ///        and `freeBytes` currently free.
    inline uint64_t qwen4ResidentCacheBudget(uint64_t totalBytes, uint64_t freeBytes) {
        constexpr uint64_t gib = 1024ull * 1024ull * 1024ull;
        constexpr uint64_t mib = 1024ull * 1024ull;
        if (totalBytes >= 24ull * gib) {
            // Datacenter and 24 GB cards: as much as is free, minus headroom.
            const uint64_t headroom = 2560ull * mib;
            const uint64_t avail = freeBytes > headroom ? freeBytes - headroom : 0;
            const uint64_t cap = totalBytes > 4ull * gib ? totalBytes - 4ull * gib : 0;
            return std::min(avail, cap);
        }
        if (totalBytes >= 20ull * gib && totalBytes < 22ull * gib + gib / 2) {
            // 22 GB modded cards (21.48 GiB reported) are the only cards in
            // this band.  Keep 4.5 GiB back: the cap this policy uses is
            // ~15.5 GiB.  The band stops below 22.5 GiB so a 24 GB card
            // reporting slightly under 24 GiB keeps its 7 GiB.
            const uint64_t headroom = 4608ull * mib;
            const uint64_t avail = freeBytes > headroom ? freeBytes - headroom : 0;
            const uint64_t cap = totalBytes > 6ull * gib ? totalBytes - 6ull * gib : 0;
            return std::min(avail, cap);
        }
        // 10 GiB up to 22.5 GiB: the 11 GB reference cards and the 22.5-24 GiB
        // band that must not move with a 24 GB card's reserved memory.
        if (totalBytes >= 10ull * gib) return 7168ull * mib;
        if (totalBytes >= 7680ull * mib) return 3072ull * mib;
        return 2048ull * mib;
    }

}// namespace tinycoder::gpu
