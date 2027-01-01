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
 * TinyCoder -- qwen4exp batch expert split, full-expert reference check
 *
 * The debug-only right-hand-side check split out of
 * ModelForwardQwen4BatchLayers.hpp at the expert-split section boundary for
 * the 2,000-line rule.  It runs the full expert matrices with the original
 * router ids and compares the result with the split sum; the surrounding
 * batch locals remain in scope.
 */
// Debug check (TINYCODER_QWEN4_EP_CHECK=1): the split
// sum must equal the single-card loop over the full
// matrices with the original ids.  Once per process.
static const bool epCheck =
        std::getenv("TINYCODER_QWEN4_EP_CHECK") != nullptr;
if (epCheck && (layer % 8u) == 0u) {
    {
        std::vector<float> accRef(
                static_cast<size_t>(N) * H, 0.0f);
        std::vector<uint32_t> refTok(N, 0);
        std::vector<float> refWgt(N, 0.0f);
        std::string refErr;
        bool refOk = qwen4GpuModel()->qwen4MoeAccReset(
                static_cast<uint32_t>(N), H, refErr);
        for (uint32_t e = 0; e < E && refOk; ++e) {
            const uint32_t b = start[e],
                           en = start[e + 1];
            const uint32_t m = en - b;
            if (m == 0) continue;
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t ti =
                        items[b + i].first;
                const uint32_t r =
                        items[b + i].second;
                refTok[i] = ti;
                refWgt[i] = tokWeight[ti * K + r];
                if (devMix == nullptr) {
                    std::memcpy(
                            groupX.data() +
                                    static_cast<size_t>(i) *
                                            H,
                            mixAll.data() +
                                    static_cast<size_t>(ti) *
                                            H,
                            H * sizeof(float));
                }
            }
            if (!qwen4GpuModel()->qwen4MoeExpert(
                        w.ffnGateExps.type,
                        w.ffnGateExps.data.data(),
                        w.ffnUpExps.data.data(),
                        gateRowBytes,
                        w.ffnGateExps.cols, e, FF,
                        w.ffnDownExpsMoe.type,
                        w.ffnDownExpsMoe.data.data(),
                        downRowBytes,
                        w.ffnDownExpsMoe.cols, H, m,
                        devMix != nullptr ? nullptr
                                          : groupX.data(),
                        devMix, refTok.data(),
                        refWgt.data(),
                        w.ffnGateExps.rows,
                        w.ffnUpExps.rows,
                        w.ffnDownExpsMoe.rows, false,
                        refErr)) {
                refOk = false;
                break;
            }
        }
        if (refOk &&
            !qwen4GpuModel()->qwen4MoeAccDownload(
                    accRef.data(),
                    static_cast<uint32_t>(N), H,
                    refErr)) {
            refOk = false;
        }
        if (refOk) {
            float maxAbs = 0.0f;
            for (size_t i = 0;
                 i < static_cast<size_t>(N) * H; ++i) {
                const float d =
                        std::fabs(moeAccAll[i] -
                                  accRef[i]);
                if (d > maxAbs) maxAbs = d;
            }
            std::fprintf(
                    stderr,
                    "[qwen4] ep: batch full-result "
                    "check layer=%u maxAbsDiff=%.3e\n",
                    static_cast<unsigned>(layer),
                    static_cast<double>(maxAbs));
            if (std::getenv(
                        "TINYCODER_QWEN4_ACC_DUMP") !=
                nullptr) {
                size_t mi = 0;
                float md = 0.0f;
                for (size_t i = 0; i <
                                   static_cast<size_t>(N) *
                                           H;
                     ++i) {
                    const float d = std::fabs(
                            moeAccAll[i] - accRef[i]);
                    if (d > md) {
                        md = d;
                        mi = i;
                    }
                }
                std::fprintf(
                        stderr,
                        "[qwen4] ep: acc layer=%u "
                        "max tok=%zu col=%u "
                        "grouped=%.7f ref=%.7f\n",
                        static_cast<unsigned>(layer),
                        mi / H, static_cast<unsigned>(mi % H),
                        static_cast<double>(moeAccAll[mi]),
                        static_cast<double>(accRef[mi]));
                std::fprintf(stderr,
                             "[qwen4] ep: acc-prefix "
                             "layer=%u g=",
                             static_cast<unsigned>(layer));
                for (size_t i = 0; i < 4; ++i)
                    std::fprintf(stderr, " %.7f",
                                 static_cast<double>(
                                         moeAccAll[i]));
                std::fprintf(stderr, " r=");
                for (size_t i = 0; i < 4; ++i)
                    std::fprintf(stderr, " %.7f",
                                 static_cast<double>(
                                         accRef[i]));
                std::fprintf(stderr, "\n");
            }
        } else {
            std::fprintf(stderr,
                         "[qwen4] ep: batch reference "
                         "failed: %s\n",
                         refErr.c_str());
        }
    }
}