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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace tinycoder::dflash {

    class Loader;

    /// Device-side source of the target model's read-only tensors. The DFlash
    /// engine copies the target token embedding and LM head to its own card so
    /// the drafter never reads target weights through this pointer after build.
    struct TargetSource {
        uint32_t hidden = 0, vocab = 0, nLayers = 0;
        const void *lmHead = nullptr;
        uint32_t lmHeadType = 0, lmHeadRows = 0;
        const void *tokenEmbd = nullptr;
        uint32_t tokenEmbdRows = 0;
        float logitScale = 1.0f, softcap = 0.0f;
        int targetDevice = 0;///< token embedding and tap stage device (0)
        int lmHeadDevice = 0;///< LM head device; the split target keeps it on card 1
    };

    /// Self-contained DFlash-2 drafter. The implementation lives in
    /// DFlashGpu.cu; callers only hold the handle and call the functions below.
    class Drafter {
    public:
        Drafter();
        ~Drafter();
        Drafter(Drafter &&) noexcept;
        Drafter &operator=(Drafter &&) noexcept;
        Drafter(const Drafter &) = delete;
        Drafter &operator=(const Drafter &) = delete;

        struct Impl;

        std::unique_ptr<Impl> impl;
    };

    /// Build the drafter on the second card. The target token embedding and LM
    /// head are copied over the peer link; a target layer-input tap stage is
    /// owned by the target engine and allocated separately. Returns false and
    /// leaves the target's fp16 twins untouched on any failure.
    bool build(Drafter &D, const Loader &loader, const TargetSource &src, std::string &err);
    void clear(Drafter &D);
    void reset(Drafter &D);

    /// Ingest target layer-input taps. `sourceStream` is the target stream on
    /// which the tap stage was filled. Implemented in the feature tasks.
    bool ingestTargetRows(Drafter &D, const float *taps, uint32_t rows, uint32_t pos,
                          void *sourceStream, std::string &err);

    /// Propose the deterministic selector-chain draft block. Implemented in the
    /// selector task.
    std::vector<int32_t> draft(Drafter &D, int32_t pendingToken, uint32_t anchorPos,
                               uint32_t maxDraft, std::string &err);

    /// The one-card/no-P2P policy helper. The second and third booleans are
    /// the two peer-enable directions (target->drafter, drafter->target).
    inline bool placementUsable(bool twoDevices, bool peerTargetToDrafter,
                                bool peerDrafterToTarget) {
        return twoDevices && peerTargetToDrafter && peerDrafterToTarget;
    }

    /// Target output transform used by the DFlash selector logits: the target
    /// logit scale followed by the target tanh softcap.
    inline float applyTargetLogitTransform(float logit, float logitScale,
                                           float softcap) {
        if (logitScale != 0.0f) logit *= logitScale;
        if (softcap > 0.0f) logit = softcap * std::tanh(logit / softcap);
        return logit;
    }

    inline float dflashBf16ToFloat(uint16_t bits) {
        const uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    /// Deterministic greedy selector walk on host. candidates/unary/hproj are
    /// per mask position (positions 1..n_draft). predecessor/successor are the
    /// pinned BF16 tables [vocab][rank]. The walk starts with the anchor as the
    /// predecessor token, chooses the candidate with the highest
    /// unary + successor[c] . (predecessor[p] * hproj), breaks ties by the
    /// lower candidate index and uses the chosen candidate's token as the next
    /// predecessor (the candidate index is the predecessor index in the
    /// reference's pairwise matrix).
    struct SelectorWalkResult {
        std::vector<int32_t> tokens;
        std::vector<uint32_t> candidateIndices;
        std::vector<float> scores;
    };

    inline SelectorWalkResult selectorWalk(
            int32_t anchorToken,
            const std::vector<std::vector<int32_t>> &candidates,
            const std::vector<std::vector<float>> &unary,
            const std::vector<std::vector<float>> &hproj,
            const uint16_t *predecessor, const uint16_t *successor,
            uint32_t rank, uint32_t topK) {
        SelectorWalkResult result;
        const size_t positions = candidates.size();
        if (unary.size() != positions || hproj.size() != positions ||
            predecessor == nullptr || successor == nullptr || rank == 0 ||
            topK == 0) {
            return result;
        }
        int32_t predToken = anchorToken;
        for (size_t pos = 0; pos < positions; ++pos) {
            if (candidates[pos].size() != topK || unary[pos].size() != topK ||
                hproj[pos].size() != rank) {
                result.tokens.clear();
                result.candidateIndices.clear();
                result.scores.clear();
                return result;
            }
            const uint16_t *predRow =
                    predecessor + static_cast<size_t>(predToken) * rank;
            uint32_t best = 0;
            double bestScore = -1.0e300;
            for (uint32_t c = 0; c < topK; ++c) {
                const int32_t cand = candidates[pos][c];
                const uint16_t *succRow =
                        successor + static_cast<size_t>(cand) * rank;
                double transition = 0.0;
                for (uint32_t r = 0; r < rank; ++r) {
                    const double p = dflashBf16ToFloat(predRow[r]);
                    const double h = hproj[pos][r];
                    const double s = dflashBf16ToFloat(succRow[r]);
                    transition += s * (p * h);
                }
                const double score = static_cast<double>(unary[pos][c]) + transition;
                if (score > bestScore || (score == bestScore && c < best)) {
                    bestScore = score;
                    best = c;
                }
            }
            const int32_t chosen = candidates[pos][best];
            result.tokens.push_back(chosen);
            result.candidateIndices.push_back(best);
            result.scores.push_back(static_cast<float>(bestScore));
            predToken = chosen;
        }
        return result;
    }

    /// Device bytes owned by the drafter. Test/diagnostic helper.
    size_t deviceBytes(const Drafter &D);

    /// Dequantize one target token-embedding row through the raw (no input
    /// norm) kernel. Test/diagnostic helper; used to verify the target copy.
    bool debugEmbedRaw(Drafter &D, int32_t token, std::vector<float> &out,
                       std::string &err);

    /// Test/diagnostic feature-encoder probe: returns the normalized target
    /// feature h and one layer's target-feature K (after K norm + RoPE) and V.
    bool debugTargetFeatures(Drafter &D, const float *hostTaps, uint32_t rows,
                             uint32_t pos, uint32_t layer, std::vector<float> &h,
                             std::vector<float> &k, std::vector<float> &v,
                             std::string &err);

    /// Test/diagnostic: ingest host-side synthetic target taps through the same
    /// encoder/ring path, advancing validEnd only if pos matches it.
    bool debugIngestHost(Drafter &D, const float *hostTaps, uint32_t rows,
                         uint32_t pos, std::string &err);

    uint32_t debugValidEnd(const Drafter &D);
    bool debugAnchorValid(const Drafter &D, uint32_t anchorPos);
    std::vector<float> debugRingK(const Drafter &D, uint32_t layer, uint32_t head,
                                  uint32_t pos);
    std::vector<float> debugRingV(const Drafter &D, uint32_t layer, uint32_t head,
                                  uint32_t pos);

    /// Test/diagnostic single DFlash layer through the GPU layer path. The
    /// target feature ring must hold contextEnd == pos0 positions.
    bool debugDraftLayer(Drafter &D, const float *hostHidden, uint32_t rows,
                         uint32_t pos0, uint32_t layer, std::vector<float> &out,
                         std::string &err);

    /// Test/diagnostic: run one module's conv projection on host norm rows.
    bool debugDflashConvProj(Drafter &D, const float *hostNorm, uint32_t rows,
                             uint32_t layer, bool ffn, std::vector<float> &out,
                             std::string &err);

}// namespace tinycoder::dflash
