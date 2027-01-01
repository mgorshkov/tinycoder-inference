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

#pragma once

/*
 * TinyCoder -- qwen4exp token decode, token embedding and device-front init
 *
 * The token-embedding and token-front setup split out of
 * ModelForwardQwen4.cpp at the token-loop section boundary for the 2,000-line
 * rule.  It is included inside forwardQwen4's token loop, so the token loop
 * locals remain in scope.
 */
// ---- token embedding, broadcast over the hc streams ----
if (tok < 0 ||
    tok >= static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
    std::cerr << "[TinyCoder] qwen4exp: token " << tok
              << " outside the embedding table" << std::endl;
    return tinycoder::Array<float>{};
}
const auto embRow = quantizedEmbeddings_.getRow(tok);
for (uint32_t s = 0; s < hc; ++s) {
    std::memcpy(res.data() + static_cast<size_t>(s) * H,
                embRow.data(), H * sizeof(float));
}
#ifdef USE_CUDA
tokenDevFront = false;
if (useGpu && tokenFrontWanted && !qw4Trace && qw4Dump.empty()) {
    std::string ferr;
    if (qwen4GpuModel()->qwen4FrontResInit(
                1, hc, H, hcLR, res.data(), ferr)) {
        tokenDevFront = true;
    } else {
        static bool reportedTokenFront = false;
        if (!reportedTokenFront) {
            reportedTokenFront = true;
            std::fprintf(stderr,
                         "[qwen4] token device front init "
                         "failed, using host hcMix: %s\n",
                         ferr.c_str());
        }
    }
}
#endif
if (!qw4Dump.empty()) {
    std::memcpy(qw4DumpInit.data() + ti * hcDim, res.data(),
                hcDim * sizeof(float));
}
if (qw4Trace) std::fprintf(stderr, "[qw4] tok=%d pos=%zu emb ok\n", tok, pos);
