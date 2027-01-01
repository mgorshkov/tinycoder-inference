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

#include "Model.hpp"

#include "ModelInternal.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace tinycoder {

    // Internal helpers shared with the other Model translation units (profiler
    // and FP16/Q8_K batch mat-mul helpers) live in tinycoder::detail. Importing
    // them here lets the original unqualified call sites keep working verbatim.
    using namespace detail;

    void Model::rmsNormInPlace(const float *x, float *out, const float *weight,
                               uint32_t n, float eps) const {
        // Delegate to SIMD-accelerated rmsNormSIMD
        (void) eps;
        rmsNormSIMD(x, out, weight, n);
    }

    // -----------------------------------------------------------------------
    // Prism Hadamard-fold activation transform.
    //
    // A folded weight was stored as W_folded = W @ (H S P), so feeding it the
    // transformed activation H S P x reproduces the primal projection output:
    //   y = W_folded @ (H S P x) = W @ x.
    // The transform runs on the small activation vector (never the weight), so
    // the PQ2_0 weights stay compressed in RAM/VRAM. The result is written to
    // this thread's scratch pool, which is safe because call sites are
    // single-threaded per invocation (and each thread owns its pool).
    // -----------------------------------------------------------------------
    const float *Model::applyPrismTransform(const float *x, uint32_t cols,
                                            bool gdnPerm) const {
        // Not a folded model, or the width carries no transform: identity.
        if (!prismFold_ || prismBlockSize_ == 0) {
            return x;
        }
        const float *signs = signFor(cols);
        if (!gdnPerm && signs == nullptr) {
            return x;
        }

        // GDN value-head geometry (ssm_out only): the fold groups the value
        // feature axis, so the activation is permuted to that order first.
        uint32_t headV = 0, nk = 0, rep = 0;
        if (gdnPerm && prismGdnVGrouped_) {
            const uint32_t nVHeads = config_.ssmTimeStepRank;
            nk = config_.ssmGroupCount;
            if (nk > 0 && nVHeads % nk == 0 && cols % nVHeads == 0) {
                headV = cols / nVHeads;
                rep = nVHeads / nk;
            }
        }

        ScratchPool &sp = scratchPool();
        sp.prismAct.resize(cols);
        float *dst = sp.prismAct.data();
        std::memcpy(dst, x, cols * sizeof(float));
        prism::applyFoldForward(dst, cols, prismBlockSize_, signs, headV, nk, rep);
        return dst;
    }

    void Model::ensureRoPETables(uint32_t neededPos) {
        uint32_t headDim = config_.headDim;
        float theta = config_.ropeTheta;
        uint32_t pairs = headDim / 2;

        // Rebuild if the model's geometry changed (new model load).
        if (ropeHeadDim_ != headDim ||
            std::memcmp(&ropeTheta_, &theta, sizeof(float)) != 0) {
            ropeHeadDim_ = headDim;
            ropeTheta_ = theta;
            ropePairs_ = pairs;
            ropeTablePos_ = 0;
            ropeCosTable_.clear();
            ropeSinTable_.clear();
        }

        if (neededPos <= ropeTablePos_) {
            return;
        }
        uint32_t oldRows = ropeTablePos_;
        ropeCosTable_.resize(static_cast<size_t>(neededPos) * pairs);
        ropeSinTable_.resize(static_cast<size_t>(neededPos) * pairs);

        // freq[d2] = theta^(-2*d2/headDim) = 1/pow(theta, 2*d2/headDim)
        // headDim/2 pairs; Gemma4 checkpoints reach 256 pairs (headDim 512),
        // which overflowed the old 128-entry buffer.
        std::vector<float> freq(pairs);
        for (uint32_t d2 = 0; d2 < pairs; ++d2) {
            freq[d2] = 1.0f / std::pow(theta,
                                       static_cast<float>(2 * d2) /
                                               static_cast<float>(headDim));
            // Proportional RoPE (gemma4): ggml multiplies the inverse frequency
            // by freq_factors[pair], so the angle becomes
            // pos * theta^(-2d/dim) * factor.
            // Proportional RoPE applies to the full-attention layers only; the
            // table is sized for their head width (n_embd_head/2).  Applying it
            // to the narrower SWA blocks multiplied the wrong factors into the
            // first half of their frequencies.
            if (pairs == ropeFreqs.size()) {
                freq[d2] *= ropeFreqs[d2];
            }
        }
        for (uint32_t p = oldRows; p < neededPos; ++p) {
            for (uint32_t d2 = 0; d2 < pairs; ++d2) {
                float angle = static_cast<float>(p) * freq[d2];
                ropeCosTable_[static_cast<size_t>(p) * pairs + d2] =
                        std::cos(angle);
                ropeSinTable_[static_cast<size_t>(p) * pairs + d2] =
                        std::sin(angle);
            }
        }
        ropeTablePos_ = neededPos;
    }

    void Model::applyRoPE(float *q, float *k, uint32_t qSeqLen, uint32_t kSeqLen,
                          uint32_t qHeads, uint32_t kHeads, uint32_t pos,
                          bool rotateK, bool interleaved) {
        uint32_t headDim = config_.headDim;
        uint32_t pairs = headDim / 2;
        uint32_t neededPos = pos + std::max(qSeqLen, kSeqLen);
        ensureRoPETables(neededPos);

        // The previous interleaved pairing (head[2j], head[2j+1]) is the WRONG
        // transform for the NEOX RoPE that Qwen models are trained with — it is
        // identity at pos 0 so single-token dumps never caught it, but every
        // pos>0 Q/K projection was rotated incorrectly, corrupting multi-token
        // attention (garbage generations on all qwen2 sample questions).
        for (uint32_t s = 0; s < qSeqLen; ++s) {
            uint32_t p = pos + s;
            const float *cosRow = ropeCosTable_.data() +
                                  static_cast<size_t>(p) * pairs;
            const float *sinRow = ropeSinTable_.data() +
                                  static_cast<size_t>(p) * pairs;
            for (uint32_t h = 0; h < qHeads; ++h) {
                float *head = q + (static_cast<size_t>(s) * qHeads + h) * headDim;
                for (uint32_t j = 0; j < pairs; ++j) {
                    const float c = cosRow[j];
                    const float sn = sinRow[j];
                    const uint32_t i0 = interleaved ? 2u * j : j;
                    const uint32_t i1 = interleaved ? 2u * j + 1u : j + pairs;
                    const float x0 = head[i0];
                    const float x1 = head[i1];
                    head[i0] = x0 * c - x1 * sn;
                    head[i1] = x0 * sn + x1 * c;
                }
            }
        }

        // Apply to K (skipped when rotateK == false; the caller fuses the K
        // rotation into the KV-cache store via storeKVWithRoPE, P3).
        if (!rotateK) {
            return;
        }
        for (uint32_t s = 0; s < kSeqLen; ++s) {
            uint32_t p = pos + s;
            const float *cosRow = ropeCosTable_.data() +
                                  static_cast<size_t>(p) * pairs;
            const float *sinRow = ropeSinTable_.data() +
                                  static_cast<size_t>(p) * pairs;
            for (uint32_t h = 0; h < kHeads; ++h) {
                float *head = k + (static_cast<size_t>(s) * kHeads + h) * headDim;
                for (uint32_t j = 0; j < pairs; ++j) {
                    const float c = cosRow[j];
                    const float sn = sinRow[j];
                    const uint32_t i0 = interleaved ? 2u * j : j;
                    const uint32_t i1 = interleaved ? 2u * j + 1u : j + pairs;
                    const float x0 = head[i0];
                    const float x1 = head[i1];
                    head[i0] = x0 * c - x1 * sn;
                    head[i1] = x0 * sn + x1 * c;
                }
            }
        }
    }

    void Model::storeKVWithRoPE(const float *kSrc, const float *vSrc, float *kDst,
                                float *vDst, uint32_t seqLen, uint32_t cachePos,
                                uint32_t kHeads) {
        uint32_t headDim = config_.headDim;
        uint32_t pairs = headDim / 2;
        uint32_t kvSize = kHeads * headDim;
        for (uint32_t s = 0; s < seqLen; ++s) {
            uint32_t p = cachePos + s;
            const float *cosRow = ropeCosTable_.data() +
                                  static_cast<size_t>(p) * pairs;
            const float *sinRow = ropeSinTable_.data() +
                                  static_cast<size_t>(p) * pairs;
            const float *ks = kSrc + static_cast<size_t>(s) * kvSize;
            const float *vs = vSrc + static_cast<size_t>(s) * kvSize;
            float *kd = kDst + (static_cast<size_t>(cachePos) + s) * kvSize;
            float *vd = vDst + (static_cast<size_t>(cachePos) + s) * kvSize;
            // (Interleaved (2j,2j+1) was wrong for pos>0.)
            for (uint32_t h = 0; h < kHeads; ++h) {
                const float *kh = ks + static_cast<size_t>(h) * headDim;
                float *kdh = kd + static_cast<size_t>(h) * headDim;
                for (uint32_t j = 0; j < pairs; ++j) {
                    float c = cosRow[j];
                    float sn = sinRow[j];
                    float x0 = kh[j];
                    float x1 = kh[j + pairs];
                    kdh[j] = x0 * c - x1 * sn;
                    kdh[j + pairs] = x0 * sn + x1 * c;
                }
            }
            std::memcpy(vd, vs, kvSize * sizeof(float));
        }
    }

    void Model::attentionFused(const float *q, const float *kCache,
                               const float *vCache, float *output, uint32_t seqLen,
                               uint32_t cachePos, uint32_t /*cacheLen*/,
                               uint32_t layerIdx) {
        ScopedProfile sp("attentionFused");
        // FlashAttention-style fused kernel (P0 in plans/prefill_optimization_plan.md).
        //
        // Replaces the previous three-pass double-precision attention (score to
        // softmax to weighted sum over the full K/V cache, with materialized
        // localScores[] / probs[] arrays and scalar std::exp) with a single fused
        // pass using the online (rescaled) softmax. Key wins:
        //   1. One pass over K/V per query: the score matrix / probs array are
        //      never materialized.
        //   2. Online softmax maintains running max `m` and sum `l`, rescaling the
        //      accumulated output only when a new max is found.
        //   3. FP32 accumulation everywhere (was FP64), with the dominant o*v
        //      accumulation vectorized via the dispatched accumulateFMA() kernel.
        //   4. exp2f() for the softmax probabilities (log2e-scaled), avoiding the
        //      scalar std::exp call per cache slot.
        //
        // The causal mask is handled by bounding the cache loop to csEnd =
        // cachePos + s (this query token's own cache position), so no explicit
        // -inf masking is needed.
        uint32_t nHeads = config_.numAttentionHeads;
        uint32_t nKVHeads = config_.numKVHeads;
        uint32_t headDim = config_.headDim;
        uint32_t nGroups = nHeads / nKVHeads;

        // Gemma4 sets self.scaling = 1.0: the reference pins
        // hparams.f_attention_scale = 1.0f for this architecture ("no
        // pre-attn scaling"), so the 1/sqrt(headDim) used by every other
        // family is wrong here and makes the softmax 16x too sharp.
        float invSqrtHeadDim =
                config_.architecture == ARCH_GEMMA4
                        ? 1.0f
                        : 1.0f / std::sqrt(static_cast<float>(headDim));
        constexpr float LOG2E = 1.4426950408889634f;
        // Fixed stack max for headDim.  Gemma4 checkpoints such as
        // Nemotron-3.5-Bolt use 512 (and 256 for their SWA blocks), so the old
        // 128 silently overflowed `o[]` and aborted the process with a stack
        // smash on the first forward.
        constexpr uint32_t MAX_HEAD_DIM = 512;
        // Cache positions per block processed before the next rescale. Blocking
        // amortises the (rare) rescale of the o accumulator across several
        // positions and improves cache reuse of K/V.
        constexpr uint32_t BLOCK = 32;

        // One task per (token, query head).  The range used to be (token, KV
        // head); at decode that is `1 x nKVHeads` tasks, and for a model with
        // few KV heads (Nemotron-3.5-Bolt: 2) it is no longer than the thread
        // count, which parallelFor takes as the signal to run the whole range
        // on the calling thread.  The cache walk then ran on ONE thread, with
        // every query head of the group in series: 33 ms of a 125 ms token at a
        // 512-token context, growing with the context.  The per-head loop
        // below is unchanged and `g = qHead / nGroups` is the same KV head the
        // old `qHead = g * nGroups + h` produced, so every head's result is
        // bit-identical.
        auto headTask = [&](uint32_t s, uint32_t qHead) {
            const uint32_t g = qHead / nGroups;
            // Causal mask: this query token can attend to cache positions
            // up to (cachePos + s): its own position in the cache.
            uint32_t csEnd = cachePos + s;// inclusive end position

            // Sliding-window bound (gemma4 only, e.g. Nemotron-3.5-Bolt: window
            // 512, declared in the checkpoint).  A SWA layer's query at absolute
            // position cachePos+s may only attend to the last `window` cache
            // positions, so positions below firstAllowed are dropped.  Without
            // this the SWA layers saw the whole history, which is wrong for the
            // checkpoint (32 of 42 blocks declare a window) and makes the cache
            // walk grow with the context on layers that should be O(window).
            // The loop starts at 0, so csEnd only ever shrinks; the window
            // cannot make the range empty because the query's own position is
            // always inside it.  Only gemma4 declares swaPattern; every other
            // architecture is untouched.
            // TINYCODER_SWA=0 turns the bound off for an A/B on one binary;
            // unset or any other value keeps it on (the shipped behaviour).
            static const bool swaBound = [] {
                const char *e = std::getenv("TINYCODER_SWA");
                return !e || e[0] != '0';
            }();
            if (swaBound &&
                (config_.architecture == ARCH_GEMMA4 ||
                 config_.architecture == ARCH_MUSE_GLIMMER) &&
                layerIdx < config_.swaPattern.size() &&
                config_.swaPattern[layerIdx] && config_.slidingWindow > 0) {
                const uint32_t firstAllowed = cachePos + s + 1 - config_.slidingWindow;
                csEnd = std::min(csEnd, firstAllowed);
            }

            {
                const float *qPtr =
                        q + (s * nHeads * headDim + qHead * headDim);

                // FlashAttention online-softmax accumulators.
                float o[MAX_HEAD_DIM];
                for (uint32_t d = 0; d < headDim; ++d) {
                    o[d] = 0.0f;
                }
                float m = -std::numeric_limits<float>::infinity();
                float l = 0.0f;

                uint32_t cs = 0;
                // Blocked main loop.
                for (; cs + BLOCK <= csEnd + 1; cs += BLOCK) {
                    float scores[BLOCK];
                    for (uint32_t b = 0; b < BLOCK; ++b) {
                        const float *kPtr = kCache +
                                            ((cs + b) * nKVHeads * headDim +
                                             g * headDim);
                        scores[b] =
                                dotProductFMA(qPtr, kPtr, headDim) *
                                invSqrtHeadDim;
                    }
                    // Block-local max, then rescale accumulated output/sum.
                    float blockMax = scores[0];
                    for (uint32_t b = 1; b < BLOCK; ++b) {
                        blockMax = std::max(blockMax, scores[b]);
                    }
                    float mNew = std::max(m, blockMax);
                    float alpha = std::exp2f((m - mNew) * LOG2E);
                    if (alpha < 1.0f) {
                        // o = o * alpha, implemented as o += (alpha - 1) * o
                        accumulateFMA(o, o, alpha - 1.0f, headDim);
                    }
                    l *= alpha;
                    for (uint32_t b = 0; b < BLOCK; ++b) {
                        const float *vPtr = vCache +
                                            ((cs + b) * nKVHeads * headDim +
                                             g * headDim);
                        float p = std::exp2f((scores[b] - mNew) * LOG2E);
                        l += p;
                        // o += p * v (vectorized via dispatched accumulateFMA)
                        accumulateFMA(o, vPtr, p, headDim);
                    }
                    m = mNew;
                }
                // Scalar tail (partial block / final positions).
                for (; cs <= csEnd; ++cs) {
                    const float *kPtr = kCache +
                                        (cs * nKVHeads * headDim +
                                         g * headDim);
                    float score = dotProductFMA(qPtr, kPtr, headDim) *
                                  invSqrtHeadDim;
                    if (score > m) {
                        float mNew = score;
                        float alpha = std::exp2f((m - mNew) * LOG2E);
                        if (alpha < 1.0f) {
                            accumulateFMA(o, o, alpha - 1.0f, headDim);
                        }
                        l *= alpha;
                        m = mNew;
                    }
                    const float *vPtr = vCache +
                                        (cs * nKVHeads * headDim +
                                         g * headDim);
                    float p = std::exp2f((score - m) * LOG2E);
                    l += p;
                    accumulateFMA(o, vPtr, p, headDim);
                }

                float invL = 1.0f / l;
                float *outPtr =
                        output + (s * nHeads * headDim + qHead * headDim);
                for (uint32_t d = 0; d < headDim; ++d) {
                    outPtr[d] = o[d] * invL;
                }
            }
        };
        const uint64_t total = static_cast<uint64_t>(seqLen) * nHeads;
        auto flatTask = [headTask, nHeads](uint32_t flatIdx) {
            headTask(flatIdx / nHeads, flatIdx % nHeads);
        };
        // Fewer tasks than threads is the decode case: spread them over the
        // pool instead of letting the serial shortcut take them.
        if (total <= ThreadPool::current().numThreads()) {
            ThreadPool::current().parallelForChunks(static_cast<uint32_t>(total), flatTask);
        } else {
            ThreadPool::current().parallelFor(0, static_cast<uint32_t>(total), flatTask);
        }
    }

    void Model::siluInPlace(float *x, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = x[i] / (1.0f + std::exp(-x[i]));
        }
    }

    void Model::swiGLUInPlace(float *x, const float *y, uint32_t n) {
        // x = silu(x) * y, stored in-place in x
        for (uint32_t i = 0; i < n; ++i) {
            float siluVal = x[i] / (1.0f + std::exp(-x[i]));
            x[i] = siluVal * y[i];
        }
    }

    void Model::geluInPlace(float *x, uint32_t n) const {
        // GeLU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        // SIMD exp/tanh: the scalar loop called std::tanh once per element and
        // was a large share of the Gemma4 prefill (6.9M calls per pp16).
        geluSIMD(x, n);
    }

    void Model::softcapInPlace(float *x, uint32_t n, float cap) {
        // tanh(x / cap) * cap
        if (cap > 0.0f) {
            float invCap = 1.0f / cap;
            for (uint32_t i = 0; i < n; ++i) {
                x[i] = std::tanh(x[i] * invCap) * cap;
            }
        }
    }

    void Model::applyQKNorms(float *q, float *k, uint32_t seqLen,
                             uint32_t qHeads, uint32_t kHeads,
                             const float *qNorm, const float *kNorm, float eps) {
        // Per-head RMSNorm applied to Q and K before RoPE.
        // q layout: [seqLen, qHeads, headDim]
        // k layout: [seqLen, kHeads, headDim]
        // qNorm/kNorm: [headDim] (shared across all heads)
        uint32_t headDim = config_.headDim;
        for (uint32_t s = 0; s < seqLen; ++s) {
            for (uint32_t h = 0; h < qHeads; ++h) {
                float *qHead = q + (s * qHeads + h) * headDim;
                rmsNormInPlace(qHead, qHead, qNorm, headDim, eps);
            }
            for (uint32_t h = 0; h < kHeads; ++h) {
                float *kHead = k + (s * kHeads + h) * headDim;
                rmsNormInPlace(kHead, kHead, kNorm, headDim, eps);
            }
        }
    }

}// namespace tinycoder
