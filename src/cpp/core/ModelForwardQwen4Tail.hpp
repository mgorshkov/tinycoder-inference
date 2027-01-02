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
 * TinyCoder -- qwen4exp forward completion tail
 *
 * The final activation dump, KV position advance, layer-split skip report and
 * two-card forward proof split out of ModelForwardQwen4.cpp at the tail for
 * the 2,000-line rule.  It is included inside forwardQwen4 just before it
 * returns, so the function locals remain in scope.
 */
if (qw4DumpDir != nullptr && qw4DumpDir[0] != '\0') {
    auto writeFile = [&](const std::string &name, const std::vector<float> &v) {
        const std::string path = std::string(qw4DumpDir) + "/" + name + ".bin";
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    writeFile("hc_init", qw4DumpInit);
    for (uint32_t l = 0; l + 1 < nLayer; ++l) {
        writeFile("l_last-" + std::to_string(l), qw4Dump[l]);
    }
    writeFile("result_norm", qw4DumpHead);
}

kvCache_.pos += tokens.size();
#ifdef USE_CUDA
if (tokenPeerReady && tokenSplitPolicy.layerSplit && !tokenLayerSplit) {
    static bool layerSplitSkipLogged = false;
    if (!layerSplitSkipLogged) {
        layerSplitSkipLogged = true;
        std::fprintf(stderr,
                     "[qwen4] ep: layer split skipped (nLayer=%u, cards=%u); "
                     "layers use single-card fallback\n",
                     nLayer, tokenPeerCards);
    }
}
// A configured split that was skipped or fell back joined no peer job, so
// comparing the completed-job count across this forward is what proves the
// peer path actually did work here.  Every earlier exit in forwardQwen4
// refuses the forward, so this success return is the only place that may
// claim a completed two-card forward.
if (useGpu && tokenPeerReady &&
    Qwen4Peer::instance().completedPeerJobs() > qwen4PeerJobsBefore) {
    static bool proofLogged = false;
    if (!proofLogged) {
        proofLogged = true;
        std::fprintf(stderr, "[qwen4] two-card forward complete: %u cards\n",
                     tokenPeerCards);
    }
}
#endif
return logits;
