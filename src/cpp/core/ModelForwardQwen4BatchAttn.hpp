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
 * TinyCoder -- qwen4exp layer-major batched prefill (full-attention section)
 *
 * The full-attention else-branch body of the per-layer loop in
 * ModelForwardQwen4BatchLayers.hpp.  Split out at the section boundary for the
 * 2,000-line rule; it is included from that file inside the layer's else block,
 * so the surrounding locals remain in scope.  The fragment's final brace closes
 * the else block.
 */

// Full device attention: Q/K/V projections, Q/K norm + RoPE,
// KV-cache store and the gated grouped-query attention.  The host
// KV cache is updated from the device cache for the token decode.
bool attnFull = false;
if (devFront && qw4Dump.empty() && headDim == 256u &&
    q4AttnSlots > 0u) {
    const uint32_t attnMaxSeq = c.maxSeqLen;
    const uint32_t attnSlot = hostKvSlot(layer);
    const uint32_t attnRowFloats = nKVHeads * headDim;
    const uint32_t attnPos0 =
            static_cast<uint32_t>(kvCache_.pos);
    float *attnKCache =
            kvCache_.k.data() +
            static_cast<size_t>(attnSlot) * attnMaxSeq *
                    attnRowFloats;
    float *attnVCache =
            kvCache_.v.data() +
            static_cast<size_t>(attnSlot) * attnMaxSeq *
                    attnRowFloats;
    const uint32_t attnNdim =
            config_.ropeDimensionCount > 0u
                    ? config_.ropeDimensionCount
                    : 64u;
    const auto fAttnDevT = std::chrono::steady_clock::now();
    std::string attnErr;
    attnFull = gpu::qwen4AttnFull(
            qwen4GpuModel(), nTok, nHeads, nKVHeads, headDim,
            attnNdim, static_cast<float>(config_.ropeTheta),
            attnMaxSeq, attnSlot, q4AttnSlots, attnPos0,
            &w.attnQ, &w.attnK, &w.attnV, mixDevPtr,
            w.attnQNorm.data(), w.attnKNorm.data(), attnKCache,
            attnVCache, attnErr);
    if (!attnFull) {
        static bool reportedAttnFull = false;
        if (!reportedAttnFull) {
            reportedAttnFull = true;
            std::fprintf(stderr,
                         "[qwen4] full device attention "
                         "unavailable, using host path: %s\n",
                         attnErr.c_str());
        }
    }
    if (attnFull) {
        if (!bmmDevOut(w.attnO, nullptr, gpu::qwen4AttnOutDev(),
                       qwen4GpuModel()
                               ->qwen4FrontBlockDevPtr(),
                       nTok, gerr)) {
            std::fprintf(stderr,
                         "[qwen4] batched attn_output failed: "
                         "%s\n",
                         gerr.c_str());
            return false;
        }
        blockOnDevice = true;
        if (gpuProf) {
            fAttnLoopMs +=
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() -
                            fAttnDevT)
                            .count();
        }
    }
}
if (!attnFull) {
    // ---- full attention with the Q+gated projection ----
    const size_t qgStride =
            static_cast<size_t>(nHeads) * 2 * headDim;
    if (!bmmDev(w.attnQ, mixAll.data(), mixDevPtr,
                qgAll.data(), nTok, gerr) ||
        !bmmDev(w.attnK, mixAll.data(), mixDevPtr,
                kAll.data(), nTok, gerr) ||
        !bmmDev(w.attnV, mixAll.data(), mixDevPtr,
                vAll.data(), nTok, gerr)) {
        std::fprintf(stderr,
                     "[qwen4] batched attention projection "
                     "failed: %s\n",
                     gerr.c_str());
        return false;
    }
    // Q is compacted out of the interleaved [q | gate]
    // rows so the whole prompt's RoPE is one call.
    ThreadPool::current().parallelFor(0, nTok, [&](uint32_t ti) {
        const float *qgRow =
                qgAll.data() +
                static_cast<size_t>(ti) * qgStride;
        float *qDst = qAll.data() +
                      static_cast<size_t>(ti) * nHeads *
                              headDim;
        for (uint32_t h = 0; h < nHeads; ++h) {
            rmsNormSIMD(
                    qgRow + static_cast<size_t>(h) * 2 *
                                    headDim,
                    qDst + static_cast<size_t>(h) *
                                    headDim,
                    w.attnQNorm.data(), headDim);
        }
        float *kDst = kAll.data() +
                      static_cast<size_t>(ti) * nKVHeads *
                              headDim;
        for (uint32_t h = 0; h < nKVHeads; ++h) {
            rmsNormSIMD(kDst + static_cast<size_t>(h) *
                                        headDim,
                        kDst + static_cast<size_t>(h) *
                                        headDim,
                        w.attnKNorm.data(), headDim);
        }
    });
    const uint32_t pos0 = static_cast<uint32_t>(kvCache_.pos);
    if (config_.headDim == headDim) {
        applyMRoPE(qAll.data(), kAll.data(), nTok, nTok,
                   nHeads, nKVHeads, pos0);
    } else {
        for (uint32_t ti = 0; ti < nTok; ++ti) {
            applyMRoPE(qAll.data() +
                               static_cast<size_t>(ti) *
                                       nHeads * headDim,
                       kAll.data() +
                               static_cast<size_t>(ti) *
                                       nKVHeads * headDim,
                       1, 1, nHeads, nKVHeads,
                       pos0 + ti);
        }
    }
    const uint32_t maxSeq = c.maxSeqLen;
    const uint32_t kvSlot = hostKvSlot(layer);
    float *kCache = kvCache_.k.data() +
                    static_cast<size_t>(kvSlot) *
                            maxSeq * nKVHeads * headDim;
    float *vCache = kvCache_.v.data() +
                    static_cast<size_t>(kvSlot) *
                            maxSeq * nKVHeads * headDim;
    std::memcpy(kCache + static_cast<size_t>(pos0) *
                                 nKVHeads * headDim,
                kAll.data(),
                static_cast<size_t>(nTok) * nKVHeads *
                        headDim * sizeof(float));
    std::memcpy(vCache + static_cast<size_t>(pos0) *
                                 nKVHeads * headDim,
                vAll.data(),
                static_cast<size_t>(nTok) * nKVHeads *
                        headDim * sizeof(float));
    gpu::qwen4AttnInvalidateKv(kvSlot);

    const auto fAttnT = std::chrono::steady_clock::now();
    // Full-attention prefill on the device: upload the normed/RoPE'd
    // compact Q and the host K/V rows for this layer, run the
    // grouped-query attention kernel and return the ungated output.
    // The host loop below stays as the fallback (and for debug dumps).
    bool attnGpu = false;
    if (devFront && qw4Dump.empty() && headDim == 256u &&
        q4AttnSlots > 0u) {
        std::string aerr;
        attnGpu = gpu::qwen4AttnPrefill(
                nTok, nHeads, nKVHeads, headDim, kvSlot, q4AttnSlots,
                maxSeq, pos0, qAll.data(), kCache, vCache,
                attnOutAll.data(), aerr);
        if (!attnGpu) {
            static bool reportedAttn = false;
            if (!reportedAttn) {
                reportedAttn = true;
                std::fprintf(stderr,
                             "[qwen4] GPU attention unavailable, "
                             "using host loop: %s\n",
                             aerr.c_str());
            }
        }
    }
    if (attnGpu) {
        ThreadPool::current().parallelFor(
                0, nTok * nHeads, [&](uint32_t task) {
                    const uint32_t ti = task / nHeads;
                    const uint32_t qHead = task % nHeads;
                    float *out =
                            attnOutAll.data() +
                            (static_cast<size_t>(ti) * nHeads +
                             qHead) *
                                    headDim;
                    const float *gate =
                            qgAll.data() +
                            (static_cast<size_t>(ti) * nHeads +
                             qHead) *
                                    2 * headDim +
                            headDim;
                    for (uint32_t d = 0; d < headDim; ++d)
                        out[d] *= qw4Sigmoid(gate[d]);
                });
    } else {
        // Group the query heads that share a KV head: the K/V
        // row is read once per token per KV group and reused
        // across the nGroups query heads (8 on qwen4exp),
        // cutting the KV-cache read traffic 8x while keeping
        // each head's score/softmax/accumulate order identical
        // to attnHeadStep.
        const float attnLog2E = 1.4426950408889634f;
        ThreadPool::current().parallelFor(
                0, nTok * nKVHeads, [&](uint32_t task) {
                    const uint32_t ti = task / nKVHeads;
                    const uint32_t g = task % nKVHeads;
                    const uint32_t cacheLen = pos0 + ti + 1;
                    float mArr[32], lArr[32], pArr[32],
                            scoreArr[32];
                    for (uint32_t h = 0; h < nGroups; ++h) {
                        const uint32_t qHead =
                                g * nGroups + h;
                        float *acc =
                                attnAccAll.data() +
                                (static_cast<size_t>(ti) *
                                         nHeads +
                                 qHead) *
                                        headDim;
                        for (uint32_t d = 0; d < headDim; ++d)
                            acc[d] = 0.0f;
                        mArr[h] =
                                -std::numeric_limits<float>::
                                        infinity();
                        lArr[h] = 0.0f;
                    }
                    for (uint32_t cs = 0; cs < cacheLen;
                         ++cs) {
                        const float *kPtr =
                                kCache +
                                (static_cast<size_t>(cs) *
                                         nKVHeads +
                                 g) *
                                        headDim;
                        for (uint32_t h = 0; h < nGroups;
                             ++h) {
                            const uint32_t qHead =
                                    g * nGroups + h;
                            const float *qPtr =
                                    qAll.data() +
                                    (static_cast<size_t>(ti) *
                                             nHeads +
                                     qHead) *
                                            headDim;
                            scoreArr[h] =
                                    dotProductFMA(
                                            qPtr, kPtr,
                                            headDim) *
                                    kqScale;
                        }
                        for (uint32_t h = 0; h < nGroups;
                             ++h) {
                            const uint32_t qHead =
                                    g * nGroups + h;
                            float *acc =
                                    attnAccAll.data() +
                                    (static_cast<size_t>(ti) *
                                             nHeads +
                                     qHead) *
                                            headDim;
                            const float score = scoreArr[h];
                            float m = mArr[h];
                            if (score > m) {
                                const float mNew = score;
                                const float a = std::exp2f(
                                        (m - mNew) *
                                        attnLog2E);
                                for (uint32_t d = 0;
                                     d < headDim; ++d)
                                    acc[d] *= a;
                                lArr[h] *= a;
                                m = mNew;
                                mArr[h] = mNew;
                            }
                            const float p = std::exp2f(
                                    (score - m) * attnLog2E);
                            lArr[h] += p;
                            pArr[h] = p;
                        }
                        const float *vPtr =
                                vCache +
                                (static_cast<size_t>(cs) *
                                         nKVHeads +
                                 g) *
                                        headDim;
                        for (uint32_t h = 0; h < nGroups;
                             ++h) {
                            const uint32_t qHead =
                                    g * nGroups + h;
                            float *acc =
                                    attnAccAll.data() +
                                    (static_cast<size_t>(ti) *
                                             nHeads +
                                     qHead) *
                                            headDim;
                            accumulateFMA(acc, vPtr, pArr[h],
                                          headDim);
                        }
                    }
                    for (uint32_t h = 0; h < nGroups; ++h) {
                        const uint32_t qHead = g * nGroups + h;
                        const float *acc =
                                attnAccAll.data() +
                                (static_cast<size_t>(ti) *
                                         nHeads +
                                 qHead) *
                                        headDim;
                        float *out =
                                attnOutAll.data() +
                                (static_cast<size_t>(ti) *
                                         nHeads +
                                 qHead) *
                                        headDim;
                        const float inv = 1.0f / lArr[h];
                        for (uint32_t d = 0; d < headDim; ++d)
                            out[d] = acc[d] * inv;
                        const float *gate =
                                qgAll.data() +
                                static_cast<size_t>(ti) *
                                        qgStride +
                                static_cast<size_t>(qHead) * 2 *
                                        headDim +
                                headDim;
                        for (uint32_t d = 0; d < headDim; ++d)
                            out[d] *= qw4Sigmoid(gate[d]);
                    }
                });
    }
    if (gpuProf) {
        fAttnLoopMs +=
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() -
                        fAttnT)
                        .count();
    }
    if (devFront && qw4Dump.empty()) {
        if (!bmmDevOut(w.attnO, attnOutAll.data(), nullptr,
                       qwen4GpuModel()
                               ->qwen4FrontBlockDevPtr(),
                       nTok, gerr)) {
            std::fprintf(stderr,
                         "[qwen4] batched attn_output failed: "
                         "%s\n",
                         gerr.c_str());
            return false;
        }
        blockOnDevice = true;
    } else if (!bmm(w.attnO, attnOutAll.data(),
                    blockOutAll.data(), nTok, gerr)) {
        std::fprintf(stderr,
                     "[qwen4] batched attn_output failed: "
                     "%s\n",
                     gerr.c_str());
        return false;
    }
}
}
