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

// ModelForwardQwen4BatchBetaAlpha.hpp -- the Qwen4 GDN beta/alpha prefill
// projection.  The two-card path uses the padded 128-row Q8_0 copy so the
// existing int8 tensor-core GEMM accepts the shape; the first 64 rows of each
// 128-row output are the beta/alpha values.  The token path keeps the original
// 64-row tensor and int8Gemv.
#pragma once

auto qwen4PrefillBetaAlpha = [&]() -> bool {
    if (peerReady && peerCards == 2u && nTok > 64u) {
        return bmmDev(w.qwen4SsmBetaAlphaPad, mixAll.data(), mixDevPtr,
                      betaAlphaPadAll.data(), nTok, gerr);
    }
    return bmmDev(w.qwen4SsmBetaAlpha, mixAll.data(), mixDevPtr,
                  betaAlphaAll.data(), nTok, gerr);
};
auto qwen4BetaAlphaRow = [&](uint32_t ti) -> const float * {
    if (peerReady && peerCards == 2u && nTok > 64u)
        return betaAlphaPadAll.data() + static_cast<size_t>(ti) * 4 * nVHeads;
    return betaAlphaAll.data() + static_cast<size_t>(ti) * 2 * nVHeads;
};
