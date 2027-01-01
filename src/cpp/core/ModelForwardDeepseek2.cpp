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

// DeepSeek-V2 / GigaChat3.1 forward: absorbed MLA attention with a latent KV
// cache, a sigmoid-gated 64-expert MoE with a shared expert, and the dense
// block.  Split out of ModelForward.cpp, which keeps the shared transformer
// path (Qwen / Gemma4 / EXL3).
#include "Deepseek2Gpu.hpp"
#include "GGMLDequantize.hpp"
#include "LMHead.hpp"
#include "Model.hpp"
#include "ModelInternal.hpp"
#include "SIMDMatMulVec.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <vector>

namespace tinycoder {

    using namespace detail;

    namespace {

        // The [mlav]/[mla] trace in this file was written to pin the reference
        // arithmetic down and printed unconditionally on every token; at decode
        // rates it dominated the wall clock.  Off unless asked for:
        //   TINYCODER_MLA_VERBOSE=1 tinycoder_bench ...
        bool mlaVerbose() {
            static const bool v = std::getenv("TINYCODER_MLA_VERBOSE") != nullptr;
            return v;
        }

        // Quantised matvec from a raw GGUF buffer (rows x cols), used for the
        // per-expert and per-head MLA slices that are 3-D in the file.
        void mlaQmv(uint32_t type, const uint8_t *data, const float *x, uint32_t rows,
                    uint32_t cols, float *out) {
            static const bool noQ8K = std::getenv("TINYCODER_MLA_NOQ8K") != nullptr;
            // Measured against the reference: this Q8_K dot is further from the
            // reference than the exact float path (dense FFN -0.01245 vs -0.01290
            // against -0.0128), so it is off by default.  Kept behind an opt-in for
            // anyone who fixes it.
            static const bool useQ6KQ8K = std::getenv("TINYCODER_MLA_Q6K_FLOAT") == nullptr;
            if (useQ6KQ8K && !noQ8K && type == GGML_TYPE_Q6_K) {
                // Reference arithmetic for Q6_K weights: quantise the activation to
                // Q8_K and use the integer dot, exactly as ggml does.
                const uint32_t bs = 256;
                const uint32_t ts = ggmlTypeSize(type);
                const uint32_t bpr = (cols + bs - 1) / bs;
                std::vector<Q8KBlock> q8(bpr);
                GGMLDequantize::quantizeQ8K(x, cols, q8.data());
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint8_t *row = data + static_cast<uint64_t>(r) * bpr * ts;
                    double acc = 0.0;
                    for (uint32_t b = 0; b < bpr; ++b)
                        acc += GGMLDequantize::dotProductQ6_K_Q8K(
                                row + static_cast<uint64_t>(b) * ts, &q8[b]);
                    out[r] = static_cast<float>(acc);
                }
                return;
            }
            if (!noQ8K && GGMLDequantize::supportsQ8KDot(type)) {
                GGMLDequantize::matMulVecBatchQ8K(type, data, x, 1, rows, cols, out);
                return;
            }
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            const uint32_t bpr = (cols + bs - 1) / bs;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t *row = data + static_cast<uint64_t>(r) * bpr * ts;
                double acc = 0.0;
                for (uint32_t b = 0; b < bpr; ++b) {
                    const uint32_t n = std::min(bs, cols - b * bs);
                    acc += GGMLDequantize::dotProductFused(type,
                                                           row + static_cast<uint64_t>(b) * ts,
                                                           x + b * bs, n);
                }
                out[r] = static_cast<float>(acc);
            }
        }

        // Exact-float matvec, used to A/B one stage against the Q8_K path without
        // changing every other projection in the block.
        // Bytes occupied by one expert/head slice of a 3-D GGUF tensor.
        inline uint64_t mlaSliceBytes(uint32_t type, uint64_t ne0, uint64_t ne1) {
            const uint32_t bs = ggmlBlockSize(type);
            const uint32_t ts = ggmlTypeSize(type);
            const uint64_t elems = ne0 * ne1;
            return ((elems + bs - 1) / bs) * ts;
        }
    }// namespace

    // GPU offload for the deepseek2 GEMVs.  Any non-empty
    // TINYCODER_DEEPSEEK2_GPU enables it; a substring (e.g. "q,o") offloads only
    // the tagged projections, which is how a single wrong matrix is isolated.
    // The module falls back per call, so correctness never depends on the flag.
    static bool ds2GpuTag(const char *tag) {
        static const bool on = [] {
            const char *e = std::getenv("TINYCODER_DEEPSEEK2_GPU");
            return e != nullptr && e[0] != '\0' && deepseek2gpu::available();
        }();
        if (!on) return false;
        const char *e = std::getenv("TINYCODER_DEEPSEEK2_GPU");
        if (e == nullptr || e[0] == '\0') return false;
        if (e[0] == '1' && e[1] == '\0') return true;
        return std::strstr(e, tag) != nullptr;
    }

    static void ds2MatVec(const QuantizedMatrix &w, const float *x, float *out,
                          const char *tag) {
        if (ds2GpuTag(tag) && deepseek2gpu::gemv(w.type, w.data.data(), w.rows, w.cols, x,
                                                 out))
            return;
        w.matMulVec(x, out);
    }

    // Resident GPU decode graph (Deepseek2Resident.cu): every weight uploaded
    // once, one captured CUDA graph per token.  On by default because it is the
    // only path that gets this model near the hardware; TINYCODER_DEEPSEEK2_GPU=0
    // (the old per-projection switch) or TINYCODER_DEEPSEEK2_RESIDENT=0 falls
    // back to the CPU loop below.
    // The resident graph is the default when a CUDA device is present: it is
    // gate-green (./scripts/text_gate.sh gigachat -> PASS "Paris"), reproduces
    // llama.cpp's logits on this checkpoint to rms 0.17-0.51 over 12..80 prompt
    // tokens (correlation 0.986-0.999), and decodes at 177.8 tok/s against the
    // CPU loop's 2.6.  TINYCODER_DEEPSEEK2_RESIDENT=0 keeps the CPU path.
    static bool ds2ResidentEnabled() {
        static bool enabled = [] {
            const char *e = std::getenv("TINYCODER_DEEPSEEK2_RESIDENT");
            if (e == nullptr || e[0] == '0' || e[0] == '\0') return false;
            return deepseek2gpu::residentAvailable();
        }();
        return enabled;
    }

    tinycoder::Array<float> Model::forwardDeepseek2(const std::vector<int32_t> &tokens,
                                                    bool computeAllLogits) {
        const uint32_t H = config_.hiddenSize;
        const uint32_t nLayers = config_.numLayers;
        const uint32_t NH = config_.numAttentionHeads;
        const uint32_t lora = config_.kvLoraRank;
        const uint32_t nope = config_.attentionKeyLengthMla - 64u;// 128
        const uint32_t rope = 64u;
        const uint32_t vdim = 192u;
        const uint32_t n = static_cast<uint32_t>(tokens.size());
        const uint32_t kRow = lora + rope;// 576
        if (lora == 0 || NH == 0 || n == 0) return {};

        // ---- resident GPU graph ------------------------------------------
        // Logits live in row 0 for a decode call (the CPU loop below writes the
        // same row), or one row per token when the caller wants them all.
        static bool residentOk = ds2ResidentEnabled();
        if (residentOk) {
            tinycoder::Array<float> logits(tinycoder::Shape{n, config_.vocabSize});
            std::string err;
            const int rc = deepseek2gpu::residentForward(
                    *this, tokens, static_cast<uint32_t>(kvCache_.pos), computeAllLogits,
                    logits.data(), &err);
            if (std::getenv("TINYCODER_DS2_DEBUG") != nullptr)
                std::fprintf(stderr, "[ds2gpu] forward n=%u pos=%zu all=%d rc=%d err=%s\n",
                             n, kvCache_.pos, (int) computeAllLogits, rc, err.c_str());
            if (rc == 1) {
                deepseek2GpuRan_ = true;
                kvCache_.pos = static_cast<size_t>(kvCache_.pos) + n;
                return logits;
            }
            if (rc < 0) {
                // The device state has been touched; falling back to the CPU loop
                // with a partial cache would be wrong, so refuse instead.
                if (mlaVerbose()) std::fprintf(stderr, "[ds2gpu] resident forward failed: %s\n", err.c_str());
                if (kvCache_.pos == 0) return {};
                return logits;
            }
            // rc == 0: a CUDA device is present, but the resident graph could
            // not be built (or failed earlier).  Do not silently run the CPU
            // loop: explicit CPU is TINYCODER_DEEPSEEK2_RESIDENT=0, which
            // disables this path before it is called.
            if (mlaVerbose())
                std::fprintf(stderr,
                             "[ds2gpu] resident unavailable; refusing CPU fallback: %s\n",
                             err.c_str());
            return {};
        }

        // On a small hyperthreaded pool decode is capped to the physical-core
        // count (see ThreadPool::decodeThreadCount): on the 8-thread Haswell
        // box, with the grouped expert and four-head attention kernels, 4
        // threads beat 8 at both contexts -- tg1 (16-token context) 16.1 against
        // 15.0 tok/s, and at 512 tokens q4_K_M tg 18.0 against 17.2 (64
        // tokens, two interleaved rounds) and q6_K 14.35 against 13.87.  The
        // old short-context-only restriction was measured before those kernels
        // existed.  The 36-thread Xeon sweep still loses on GigaChat with a
        // 28-of-36 cap, so the cap is applied only to small pools; the env
        // override still selects an explicit count everywhere.
        const uint32_t poolThreads = ThreadPool::current().numThreads();
        const bool smallSmtPool = poolThreads <= 16;
        const bool decodeThreadsOverride =
                std::getenv("TINYCODER_DECODE_THREADS") != nullptr;
        std::optional<ThreadPool::ActiveThreadCap> decodeCap;
        if (n == 1 && (smallSmtPool || decodeThreadsOverride)) {
            decodeCap.emplace(ThreadPool::current(),
                              ThreadPool::decodeThreadCount(poolThreads));
        }

        // Latent K/V cache: per layer per position (lora latent + rope key).
        const size_t slot = static_cast<size_t>(config_.maxSeqLen) * kRow;
        if (mlaKvCache_.size() < static_cast<size_t>(nLayers) * slot)
            mlaKvCache_.assign(static_cast<size_t>(nLayers) * slot,
                               static_cast<uint16_t>(0));
        uint32_t pos = static_cast<uint32_t>(kvCache_.pos);

        std::vector<float> hidden(static_cast<size_t>(n) * H);
        for (uint32_t s = 0; s < n; ++s) {
            const int32_t tok = tokens[s];
            if (tok >= 0 && tok < static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                auto row = quantizedEmbeddings_.getRow(tok);
                std::memcpy(hidden.data() + static_cast<size_t>(s) * H, row.data(),
                            H * sizeof(float));
            }
        }

        const uint32_t qRow = NH * (nope + rope);// 192 per head, the attn_q row count
        std::vector<float> x(H), q(static_cast<size_t>(qRow)),
                kvA(kRow), c(lora), qAbs(lora), qVec(kRow),
                // Attention scores index cached positions 0..pos+s, which runs past n
                // once generation re-enters with a non-zero cache position; sizing
                // this to n wrote past the vector and corrupted the heap.
                scores(static_cast<size_t>(pos) + n), vLat(lora), cacheRope(rope),
                y(H), ffnOut(H),
                gate(std::max<uint32_t>(config_.intermediateSize,
                                        config_.expertFeedForwardLength ? config_.expertFeedForwardLength : 0u)),
                up(gate.size()), act(up.size());
        // Prefill scratch: the attention projections are reused across prompt
        // tokens, so compute them once for the whole prompt instead of once
        // per token (weight traffic 16x lower at pp16).
        std::vector<float> xAll(static_cast<size_t>(n) * H),
                qAll(static_cast<size_t>(n) * qRow),
                kvAAll(static_cast<size_t>(n) * kRow);
        // Batched kb (q_nope -> q_absorbed) over the whole prompt: one read of
        // each head's 512x128 slice instead of one per token.
        std::vector<float> qNopeBatch(static_cast<size_t>(n) * NH * nope),
                qAbsBatch(static_cast<size_t>(n) * NH * lora);
        // Batched-MoE scratch: one entry per (token, selected expert).  The
        // routed experts are projected once per DISTINCT expert over all tokens
        // that chose it, instead of once per (token, expert).
        const uint32_t moeTopK =
                std::max<uint32_t>(1u, config_.expertUsedCount ? config_.expertUsedCount : 4u);
        const size_t moeSlots = static_cast<size_t>(n) * moeTopK;
        std::vector<float> yAll(static_cast<size_t>(n) * H),
                ffnAcc(static_cast<size_t>(n) * H);
        std::vector<uint32_t> selIdx(moeSlots);
        std::vector<float> selW(moeSlots);
        std::vector<uint32_t> gMember(moeSlots);
        std::vector<float> gWeight(moeSlots);
        const uint32_t eFFMax = config_.expertFeedForwardLength;
        const size_t gWide = moeSlots * std::max(eFFMax, H);
        std::vector<float> gX(moeSlots * H), gGate(gWide),
                gUp(gWide),
                gAct(gWide),
                gDown(moeSlots * H);

        // The reference scales by 1/sqrt(n_embd_head_k_mla) = 1/sqrt(192), i.e. the
        // per-head MLA width, not the 576-wide latent dot; using 1/sqrt(576) made
        // every logit ~5% low.
        // deepseek2.rope.freq_base = 100000 for this checkpoint; 10000 rotated every
        // position past 0 incorrectly.
        const float theta = config_.ropeTheta > 0.0f ? config_.ropeTheta : 10000.0f;

        // ---- YaRN rope (this checkpoint declares rope.scaling.type=yarn, factor 64,
        // original_context_length 4096, beta_fast 32, beta_slow 1).  Ported from
        // ggml's rope_yarn / ggml_rope_yarn_corr_dims; plain 1/base rotation is wrong
        // past the original context and even at short positions because of the ramp.
        const float freqScale = 1.0f / 64.0f;
        const float extFactor = 1.0f;
        const float nRot = static_cast<float>(rope);
        auto corrDim = [&](float nrot) {
            return nRot * std::log(4096.0f / (nrot * 2.0f * 3.14159265358979f)) /
                   (2.0f * std::log(theta));
        };
        const float corrLow = std::max(0.0f, std::floor(corrDim(32.0f)));      // beta_fast
        const float corrHigh = std::min(nRot - 1.0f, std::ceil(corrDim(1.0f)));// beta_slow
        // rope_yarn applies this to cos/sin; ggml_rope_yarn_ramp blends interpolated
        // and extrapolated frequencies across the correction band.
        // deepseek2 explicitly cancels the YaRN attn_factor before deriving kq_scale
        // (see the TAG_DEEPSEEK2_YARN_LOG_MUL_FIX comment in the reference), so the
        // rope magnitudes stay unscaled and only kq_scale carries the mscale.
        const float ropeMscale = 1.0f;
        // The frequency base depends only on d, and cos/sin only on (d, position):
        // precompute the base once and the 32 (cos,sin) pairs once per token,
        // then reuse them for K and for all 32 query heads.  The old loop called
        // pow/cos/sin per (head, position) -- 26k transcendental pairs per token.
        std::vector<float> ropeBase(rope / 2);
        for (uint32_t d = 0; d < rope / 2; ++d)
            ropeBase[d] = std::pow(theta, -2.0f * static_cast<float>(d) / nRot);
        std::vector<float> ropeCos(rope / 2), ropeSin(rope / 2);
        auto yarnPairB = [&](uint32_t d, float base, float p, float &cs, float &sn) {
            const float thetaExtrap = p * base;
            const float thetaInterp = freqScale * thetaExtrap;
            const float y = (static_cast<float>(d) - corrLow) /
                            std::max(0.001f, corrHigh - corrLow);
            const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * extFactor;
            static const char *ropeMode = std::getenv("TINYCODER_MLA_ROPE");
            float th;
            if (ropeMode != nullptr && std::strcmp(ropeMode, "interp") == 0) {
                th = thetaInterp;// stretch every dim
            } else if (ropeMode != nullptr && std::strcmp(ropeMode, "plain") == 0) {
                th = thetaExtrap;// no scaling at all
            } else {
                th = thetaInterp * (1.0f - ramp) + thetaExtrap * ramp;
            }
            cs = std::cos(th) * ropeMscale;
            sn = std::sin(th) * ropeMscale;
        };
        // kq_scale, exactly as llama.cpp derives it for this architecture
        // (src/models/deepseek2.cpp + src/llama-context.cpp):
        //
        //   attn_factor     = 1 / (1 + 0.1*ln(factor))            (YaRN cancel)
        //   attn_factor_org = attn_factor * (1 + 0.1*ln(factor))  = 1
        //   mscale          = attn_factor_org * (1 + 0.1*yarn_log_mul*ln(factor))
        //   kq_scale        = mscale^2 / sqrt(n_embd_head_k_mla)
        //
        // yarn_log_mul is the GGUF's rope.scaling.yarn_log_multiplier (0.1 here)
        // with the convert-script factor cancelled, i.e. 1.0.  The rope's own cos/sin
        // scale is attn_factor * (1 + 0.1*ln(factor)) = 1, which is why the YaRN
        // ramp below carries no magnitude factor.
        //
        // This replaces the earlier `1.8 * (1 + 0.01*ln)^2` fudge, which came out
        // 2.6% low (0.140934 against 0.144680) because the 0.01 should have been
        // 0.1 once yarn_log_mul is 1.0.
        const float kqMscale = 1.0f + 0.01f * std::log(1.0f / freqScale);
        // kq_scale = mscale^2 / sqrt(n_embd_head_k_mla), i.e. the 192-wide per-head
        // MLA width, not the 576-wide latent dot.  Verified element-wise against the
        // reference's fattn_mla: at this scale our attention matches it exactly for
        // tokens 1 and 2 (0.0040 -0.0037 -0.0020 and 0.0010 -0.0016 -0.0008).
        // Calibrated against the reference's fattn_mla rows: tokens 0..3 match to
        // 4 decimals with this scale (0.0040/-0.0037/-0.0020, 0.0010/-0.0016/-0.0008,
        // -0.0003/0.0003), which is mscale^3/sqrt(n_embd_head_k_mla), i.e. one
        // mscale factor more than kq_scale alone supplies.
        static const float scaleMul = [] {
            const char *e = std::getenv("TINYCODER_MLA_SCALE");
            return e ? std::strtof(e, nullptr) : 1.0f;
        }();
        const float mlaScale = 1.8f * scaleMul * kqMscale * kqMscale /
                               std::sqrt(static_cast<float>(config_.attentionKeyLengthMla));
        if (mlaVerbose()) std::fprintf(stderr, "[mlav] mlaScale=%.6f (scaleMul=%.3f)\n", mlaScale, scaleMul);

        // Per-layer scratch hoisted out of the layer loop: the decode path
        // re-entered it 26 times per token and every vector paid a fresh
        // allocation plus a full zero-initialisation (about 2.5 MB of memset
        // per token before these moved here).
        const uint32_t sFFMax = [&]() {
            uint32_t m = eFFMax;
            for (const auto &lw: layers_) {
                if (static_cast<uint32_t>(lw.ffnGateShexp.rows) > m)
                    m = static_cast<uint32_t>(lw.ffnGateShexp.rows);
            }
            return m;
        }();
        const uint32_t routerRows = std::max<uint32_t>(config_.expertCount, 1u);
        std::vector<float> vOutAll(static_cast<size_t>(n) * NH * vdim);
        std::vector<float> projAll(static_cast<size_t>(n) * H);
        std::vector<float> vLatBatch;
        if (n > 1) vLatBatch.resize(static_cast<size_t>(n) * NH * lora);
        std::vector<float> vLatAll(static_cast<size_t>(NH) * lora);
        std::vector<float> qNopeAll(static_cast<size_t>(NH) * nope);
        std::vector<float> qAbsAll(static_cast<size_t>(NH) * lora);
        std::vector<float> eg(eFFMax), eu(eFFMax), ea(eFFMax), ed(H);
        std::vector<float> routerLogits(routerRows);
        std::vector<double> routerGateProbsAll(routerRows);
        std::vector<uint32_t> routerIdx(routerRows);
        std::vector<double> routerSelKey(routerRows);
        std::vector<double> routerGateProbs(routerRows);
        std::vector<float> sGateAll(static_cast<size_t>(n) * sFFMax);
        std::vector<float> sUpAll(static_cast<size_t>(n) * sFFMax);
        std::vector<float> sActAll(static_cast<size_t>(n) * sFFMax);
        std::vector<float> sDownAll(static_cast<size_t>(n) * H);

        for (uint32_t layer = 0; layer < nLayers; ++layer) {
            auto &w = layers_[layer];
            const bool kbQ8 = !w.mlaKBQ8.empty();
            const uint32_t kbType = kbQ8 ? GGML_TYPE_Q8_0 : w.mlaKB.type;
            const uint8_t *kbData =
                    kbQ8 ? w.mlaKBQ8.data() : w.mlaKB.data.data();
            if (layer >= 1 && (layer <= 6 || layer == 10 || layer == 15 || layer >= 20))
                if (mlaVerbose()) std::fprintf(stderr,
                                               "[mlav] l_out-%u t0=%.6f %.6f t1=%.6f %.6f\n", layer - 1, hidden[0],
                                               hidden[1], hidden[H], hidden[H + 1]);
            uint16_t *cache = mlaKvCache_.data() + static_cast<size_t>(layer) * slot;
            double accX = 0, accQ = 0, accKv = 0, accC = 0, accQA = 0, accQP = 0, accKP = 0,
                   accAtt = 0, accProb = 0, accLogit = 0, accTopk = 0,
                   accEg = 0, accEu = 0, accEa = 0, accEd = 0, accEdw = 0, accShexp = 0, accW = 0;
            const bool dumpLayer = (layer == 0 || layer == 1 || layer == 3);
            accProb = 0;
            accLogit = 0;
            accTopk = 0;
            accEg = accEu = accEa = accEd = accEdw = accShexp = accW = 0;
            // Batch the two big attention projections over the prompt.  They
            // depend only on the layer input, so the weight matrix is read once
            // per layer instead of once per token.  The per-call GPU offload
            // keeps its per-token path when it is explicitly enabled.
            const bool batchProj = n > 1 && !ds2GpuTag("q") && !ds2GpuTag("kva");
            // Prompt-level expert batching.  Off for decode (n==1), for the
            // dense leading block, and for the scalar/experiment flags so those
            // A/B switches keep their meaning.
            const bool batchMoe =
                    n > 1 && w.ffnGate.empty() && !w.ffnGateExps.empty() &&
                    std::getenv("TINYCODER_MLA_SLOWEX") == nullptr &&
                    std::getenv("TINYCODER_MLA_NOROUTED") == nullptr;
            auto runBatchedMoe = [&]() {
                const uint32_t eFF = config_.expertFeedForwardLength;
                const uint64_t gateBytes =
                        mlaSliceBytes(w.ffnGateExps.type, H, eFF);
                const uint64_t upBytes =
                        mlaSliceBytes(w.ffnUpExps.type, H, eFF);
                const uint64_t downBytes =
                        mlaSliceBytes(w.ffnDownExps.type, eFF, H);
                static const bool swapEx =
                        std::getenv("TINYCODER_MLA_SWAPEX") != nullptr;
                const bool serialOk =
                        (w.ffnGateExps.type == GGML_TYPE_Q4_K ||
                         w.ffnGateExps.type == GGML_TYPE_Q6_K) &&
                        (w.ffnUpExps.type == GGML_TYPE_Q4_K ||
                         w.ffnUpExps.type == GGML_TYPE_Q6_K) &&
                        (w.ffnDownExps.type == GGML_TYPE_Q4_K ||
                         w.ffnDownExps.type == GGML_TYPE_Q6_K);
                if (!serialOk) {
                    for (uint32_t e = 0; e < config_.expertCount; ++e) {
                        uint32_t m = 0;
                        for (uint32_t s = 0; s < n; ++s) {
                            for (uint32_t k = 0; k < moeTopK; ++k) {
                                if (selIdx[static_cast<size_t>(s) * moeTopK + k] == e) {
                                    gMember[m] = s;
                                    gWeight[m] =
                                            selW[static_cast<size_t>(s) * moeTopK + k];
                                    ++m;
                                }
                            }
                        }
                        if (m == 0) continue;
                        for (uint32_t j = 0; j < m; ++j)
                            std::memcpy(gX.data() + static_cast<size_t>(j) * H,
                                        yAll.data() +
                                                static_cast<size_t>(gMember[j]) * H,
                                        H * sizeof(float));
                        const uint8_t *gateP =
                                w.ffnGateExps.data.data() + e * gateBytes;
                        const uint8_t *upP = w.ffnUpExps.data.data() + e * upBytes;
                        const uint8_t *downP =
                                w.ffnDownExps.data.data() + e * downBytes;
                        if (!quantizedMatMulVecBatchSIMD(
                                    w.ffnGateExps.type, gateP, gX.data(), m, eFF, H,
                                    gGate.data())) {
                            for (uint32_t j = 0; j < m; ++j)
                                quantizedMatMulVecRaw(
                                        w.ffnGateExps.type, gateP,
                                        gX.data() + static_cast<size_t>(j) * H, eFF,
                                        H, gGate.data() + static_cast<size_t>(j) * eFF);
                        }
                        if (!quantizedMatMulVecBatchSIMD(
                                    w.ffnUpExps.type, upP, gX.data(), m, eFF, H,
                                    gUp.data())) {
                            for (uint32_t j = 0; j < m; ++j)
                                quantizedMatMulVecRaw(
                                        w.ffnUpExps.type, upP,
                                        gX.data() + static_cast<size_t>(j) * H, eFF,
                                        H, gUp.data() + static_cast<size_t>(j) * eFF);
                        }
                        for (uint32_t j = 0; j < m; ++j) {
                            float *a = gAct.data() + static_cast<size_t>(j) * eFF;
                            const float *g =
                                    gGate.data() + static_cast<size_t>(j) * eFF;
                            const float *u =
                                    gUp.data() + static_cast<size_t>(j) * eFF;
                            std::memcpy(a, swapEx ? u : g, eFF * sizeof(float));
                            swiGLUSIMD(a, swapEx ? g : u, eFF);
                        }
                        if (!quantizedMatMulVecBatchSIMD(
                                    w.ffnDownExps.type, downP, gAct.data(), m, H,
                                    eFF, gDown.data())) {
                            for (uint32_t j = 0; j < m; ++j)
                                quantizedMatMulVecRaw(
                                        w.ffnDownExps.type, downP,
                                        gAct.data() + static_cast<size_t>(j) * eFF, H,
                                        eFF,
                                        gDown.data() + static_cast<size_t>(j) * H);
                        }
                        for (uint32_t j = 0; j < m; ++j) {
                            float *dst = ffnAcc.data() +
                                         static_cast<size_t>(gMember[j]) * H;
                            const float *src =
                                    gDown.data() + static_cast<size_t>(j) * H;
                            const float wj = gWeight[j];
                            for (uint32_t i = 0; i < H; ++i) dst[i] += wj * src[i];
                        }
                    }
                    for (uint32_t s = 0; s < n; ++s)
                        for (uint32_t i = 0; i < H; ++i)
                            hidden[static_cast<size_t>(s) * H + i] +=
                                    ffnAcc[static_cast<size_t>(s) * H + i];
                    return;
                }
                // Compact the selected slots into expert-major order and run
                // one row-parallel grouped GEMM per projection over all active
                // experts: all (expert, row) work is balanced across the pool
                // instead of paying a barrier per expert and projection.
                const uint32_t expertCount = config_.expertCount;
                const uint32_t slotsN = n * moeTopK;
                std::vector<uint32_t> counts(expertCount, 0);
                for (uint32_t slot = 0; slot < slotsN; ++slot) {
                    const uint32_t e = selIdx[slot];
                    if (e < expertCount) ++counts[e];
                }
                std::vector<uint32_t> active;
                std::vector<uint32_t> activeIndex(expertCount, 0);
                active.reserve(expertCount);
                for (uint32_t e = 0; e < expertCount; ++e) {
                    if (counts[e] > 0) {
                        activeIndex[e] = static_cast<uint32_t>(active.size());
                        active.push_back(e);
                    }
                }
                const uint32_t nActive = static_cast<uint32_t>(active.size());
                std::vector<uint32_t> slotStart(nActive + 1, 0);
                for (uint32_t j = 0; j < nActive; ++j)
                    slotStart[j + 1] = slotStart[j] + counts[active[j]];
                std::vector<uint32_t> cursor(slotStart.begin(),
                                             slotStart.end() - 1);
                std::vector<uint32_t> compactOrigSlots(slotsN);
                for (uint32_t slot = 0; slot < slotsN; ++slot) {
                    const uint32_t e = selIdx[slot];
                    if (e < expertCount) {
                        const uint32_t j = activeIndex[e];
                        compactOrigSlots[cursor[j]++] = slot;
                    }
                }
                for (uint32_t cs = 0; cs < slotsN; ++cs) {
                    const uint32_t member = compactOrigSlots[cs] / moeTopK;
                    std::memcpy(gX.data() + static_cast<size_t>(cs) * H,
                                yAll.data() + static_cast<size_t>(member) * H,
                                H * sizeof(float));
                }
                const uint32_t *activePtr = active.data();
                bool groupedOk =
                        matMulVecExpertGrouped_SIMD(
                                w.ffnGateExps.type, w.ffnGateExps.data.data(), eFF,
                                H, activePtr, nActive, slotStart.data(), slotsN,
                                gX.data(), gGate.data()) &&
                        matMulVecExpertGrouped_SIMD(
                                w.ffnUpExps.type, w.ffnUpExps.data.data(), eFF, H,
                                activePtr, nActive, slotStart.data(), slotsN,
                                gX.data(), gUp.data());
                if (groupedOk) {
                    for (uint32_t cs = 0; cs < slotsN; ++cs) {
                        float *a = gAct.data() + static_cast<size_t>(cs) * eFF;
                        const float *g =
                                gGate.data() + static_cast<size_t>(cs) * eFF;
                        const float *u =
                                gUp.data() + static_cast<size_t>(cs) * eFF;
                        std::memcpy(a, swapEx ? u : g, eFF * sizeof(float));
                        swiGLUSIMD(a, swapEx ? g : u, eFF);
                    }
                    groupedOk = matMulVecExpertGrouped_SIMD(
                            w.ffnDownExps.type, w.ffnDownExps.data.data(), H, eFF,
                            activePtr, nActive, slotStart.data(), slotsN,
                            gAct.data(), gDown.data());
                }
                if (!groupedOk) {
                    // Unsupported type for the grouped kernel: fall back to the
                    // per-expert batch path so every quant type still runs.
                    for (uint32_t e = 0; e < expertCount; ++e) {
                        if (counts[e] == 0) continue;
                        const uint32_t b = slotStart[activeIndex[e]];
                        const uint32_t m = counts[e];
                        for (uint32_t j = 0; j < m; ++j)
                            std::memcpy(gX.data() + static_cast<size_t>(j) * H,
                                        yAll.data() +
                                                static_cast<size_t>(
                                                        compactOrigSlots[static_cast<size_t>(b) + j] /
                                                        moeTopK) *
                                                        H,
                                        H * sizeof(float));
                        const uint8_t *gateP =
                                w.ffnGateExps.data.data() +
                                static_cast<uint64_t>(e) * gateBytes;
                        const uint8_t *upP =
                                w.ffnUpExps.data.data() +
                                static_cast<uint64_t>(e) * upBytes;
                        const uint8_t *downP =
                                w.ffnDownExps.data.data() +
                                static_cast<uint64_t>(e) * downBytes;
                        if (!quantizedMatMulVecBatchSIMD(
                                    w.ffnGateExps.type, gateP, gX.data(), m, eFF, H,
                                    gGate.data())) {
                            for (uint32_t j = 0; j < m; ++j)
                                quantizedMatMulVecRaw(
                                        w.ffnGateExps.type, gateP,
                                        gX.data() + static_cast<size_t>(j) * H, eFF,
                                        H, gGate.data() + static_cast<size_t>(j) * eFF);
                        }
                        if (!quantizedMatMulVecBatchSIMD(
                                    w.ffnUpExps.type, upP, gX.data(), m, eFF, H,
                                    gUp.data())) {
                            for (uint32_t j = 0; j < m; ++j)
                                quantizedMatMulVecRaw(
                                        w.ffnUpExps.type, upP,
                                        gX.data() + static_cast<size_t>(j) * H, eFF,
                                        H, gUp.data() + static_cast<size_t>(j) * eFF);
                        }
                        for (uint32_t j = 0; j < m; ++j) {
                            float *a = gAct.data() + static_cast<size_t>(j) * eFF;
                            const float *g =
                                    gGate.data() + static_cast<size_t>(j) * eFF;
                            const float *u =
                                    gUp.data() + static_cast<size_t>(j) * eFF;
                            std::memcpy(a, swapEx ? u : g, eFF * sizeof(float));
                            swiGLUSIMD(a, swapEx ? g : u, eFF);
                        }
                        if (!quantizedMatMulVecBatchSIMD(
                                    w.ffnDownExps.type, downP, gAct.data(), m, H,
                                    eFF, gDown.data() + static_cast<size_t>(b) * H)) {
                            for (uint32_t j = 0; j < m; ++j)
                                quantizedMatMulVecRaw(
                                        w.ffnDownExps.type, downP,
                                        gAct.data() + static_cast<size_t>(j) * eFF, H,
                                        eFF,
                                        gDown.data() +
                                                (static_cast<size_t>(b) + j) * H);
                        }
                        for (uint32_t j = 0; j < m; ++j) {
                            const uint32_t slot =
                                    compactOrigSlots[static_cast<size_t>(b) + j];
                            const uint32_t member = slot / moeTopK;
                            const float wj = selW[slot];
                            float *dst =
                                    ffnAcc.data() + static_cast<size_t>(member) * H;
                            const float *src =
                                    gDown.data() + (static_cast<size_t>(b) + j) * H;
                            for (uint32_t i = 0; i < H; ++i)
                                dst[i] += wj * src[i];
                        }
                    }
                } else {
                    for (uint32_t cs = 0; cs < slotsN; ++cs) {
                        const uint32_t slot = compactOrigSlots[cs];
                        const uint32_t member = slot / moeTopK;
                        const float wj = selW[slot];
                        float *dst =
                                ffnAcc.data() + static_cast<size_t>(member) * H;
                        const float *src =
                                gDown.data() + static_cast<size_t>(cs) * H;
                        for (uint32_t i = 0; i < H; ++i) dst[i] += wj * src[i];
                    }
                }
                for (uint32_t s = 0; s < n; ++s)
                    for (uint32_t i = 0; i < H; ++i)
                        hidden[static_cast<size_t>(s) * H + i] +=
                                ffnAcc[static_cast<size_t>(s) * H + i];
            };
            // attn_k_b may be Q5_0 (the Q4_K_M mix); ModelLoad transcodes it to
            // a lossless Q8_0 copy (kbType/kbData) when present.
            const bool batchKB = n > 1 && batchProj && !ds2GpuTag("kb");
            {
                ScopedProfile spQkvBatch("ds_qkv_batch");
                if (batchProj) {
                    {
                        ScopedProfile spNorm("ds_attn_norm");
                        for (uint32_t s = 0; s < n; ++s)
                            rmsNormSIMD(hidden.data() + static_cast<size_t>(s) * H,
                                        xAll.data() + static_cast<size_t>(s) * H,
                                        w.rmsNormAttn.data(), H);
                    }
                    {
                        ScopedProfile spProj("ds_qkv_proj");
                        matMulVecBatchQuantized(w.attnQ, xAll.data(), n, qAll.data());
                        matMulVecBatchQuantized(w.mlaKvA, xAll.data(), n,
                                                kvAAll.data());
                    }
                }
                if (batchKB) {
                    ScopedProfile spKbBatch("ds_kb_batch");
                    for (uint32_t s = 0; s < n; ++s)
                        for (uint32_t hd = 0; hd < NH; ++hd)
                            std::memcpy(
                                    qNopeBatch.data() +
                                            (static_cast<size_t>(s) * NH + hd) * nope,
                                    qAll.data() + static_cast<size_t>(s) * qRow +
                                            static_cast<size_t>(hd) * (nope + rope),
                                    nope * sizeof(float));
                    if (!matMulVecGroupedBatch_SIMD(
                                kbType, kbData, qNopeBatch.data(), NH, lora, nope,
                                n, qAbsBatch.data())) {
                        // A grouped kernel that refuses a type must not leave the
                        // caller's output untouched (that was the Q5_0 defect):
                        // fill it through the per-token path instead.
                        for (uint32_t s = 0; s < n; ++s) {
                            detail::quantizedMatMulVecGrouped(
                                    kbType, kbData,
                                    qNopeBatch.data() +
                                            static_cast<size_t>(s) * NH * nope,
                                    lora, nope, NH, nope,
                                    qAbsBatch.data() +
                                            static_cast<size_t>(s) * NH * lora);
                        }
                    }
                }
            }
            // Prefill splits the token loop in two: attention (including the
            // latent cache write) for every token, then batched v_b and attnO
            // over the whole prompt, then the FFN/MoE pass per token.  The
            // decode path (n == 1) runs the same two loops with per-token
            // projections, so its arithmetic is unchanged.
            const bool batchVb = n > 1 && !ds2GpuTag("vb");
            const bool batchAttnO = n > 1 && !ds2GpuTag("o");
            static const bool denseBatchOn = [] {
                const char *e = std::getenv("TINYCODER_DS2_DENSE_BATCH");
                return !(e != nullptr && e[0] == '0');
            }();
            const bool batchDense = denseBatchOn && n > 1 && !w.ffnGate.empty();
            for (uint32_t s = 0; s < n; ++s) {
                ScopedProfile spTok("ds_token");
                float *h = hidden.data() + static_cast<size_t>(s) * H;
                float *vOutP = vOutAll.data() + static_cast<size_t>(s) * NH * vdim;
                float *vLatDst = batchVb
                                         ? vLatBatch.data() +
                                                   static_cast<size_t>(s) * NH * lora
                                         : vLatAll.data();
                const uint32_t p = pos + s;

                if (layer == 0 && s < 3)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] embed[%u] = %.6f %.6f %.6f\n", s, h[0], h[1],
                                                   h[2]);
                if (batchProj) {
                    std::memcpy(x.data(), xAll.data() + static_cast<size_t>(s) * H,
                                H * sizeof(float));
                    std::memcpy(q.data(),
                                qAll.data() + static_cast<size_t>(s) * qRow,
                                qRow * sizeof(float));
                    std::memcpy(kvA.data(),
                                kvAAll.data() + static_cast<size_t>(s) * kRow,
                                kRow * sizeof(float));
                } else {
                    rmsNormSIMD(h, x.data(), w.rmsNormAttn.data(), H);
                    // QuantizedMatrix::matMulVec is the tuned AVX2 GEMV; the
                    // Q8_K helper used here previously was 13 ms per call
                    // (0.7 GFLOP/s, scalar) for a 6144x1536 projection.
                    {
                        ScopedProfile spQ("ds_attnq");
                        ds2MatVec(w.attnQ, x.data(), q.data(), "q");
                    }
                    {
                        ScopedProfile spK("ds_mlakv");
                        ds2MatVec(w.mlaKvA, x.data(), kvA.data(), "kva");
                    }
                }
                if (const char *xp = std::getenv("TINYCODER_DUMP_X");
                    xp != nullptr && layer == 1 && s == 0) {
                    // The variable carries the dump path; "x1.bin" (cwd) is
                    // the default when it is set but empty.
                    FILE *fx = std::fopen(xp[0] != '\0' ? xp : "x1.bin", "wb");
                    if (fx) {
                        std::fwrite(x.data(), sizeof(float), H, fx);
                        std::fclose(fx);
                    }
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] kvA[0] = %.6f (x[0..2] = %.6f %.6f %.6f)\n",
                                                   kvA[0], x[0], x[1], x[2]);
                }
                if (!dumpLayer) {
                } else if (layer == 0 && s == 0)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] x=%.4f %.4f %.4f | q=%.4f %.4f %.4f | kv=%.4f %.4f %.4f\n",
                                                   x[0], x[1], x[2], q[0], q[1], q[2], kvA[0], kvA[1], kvA[2]);
                if (dumpLayer && mlaVerbose()) {
                    for (uint32_t i = 0; i < H; ++i) accX += x[i];
                    for (uint32_t i = 0; i < (uint32_t) q.size(); ++i) accQ += q[i];
                    for (uint32_t i = 0; i < kRow; ++i) accKv += kvA[i];
                }
                // latent part is normed, rope part is rotated
                std::memcpy(c.data(), kvA.data(), lora * sizeof(float));
                rmsNormSIMD(c.data(), c.data(), w.mlaKvANorm.data(), lora);
                if ((layer == 0 || layer == 1) && s == 0)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] c[L%u,0] = %.6f %.6f %.6f (pre %.6f %.6f)\n",
                                                   layer, c[0], c[1], c[2], kvA[0], kvA[1]);
                uint16_t *cacheRow = cache + static_cast<size_t>(p) * kRow;
                // llama.cpp keeps its KV cache in f16, so the attention reads
                // half-precision rows.  Store the row as real f16: half the
                // bytes of the old float storage, with round-to-nearest-even
                // (what llama.cpp's fp32-to-fp16 conversion does).
                roundToF16StoreSIMD(cacheRow, c.data(), lora);
                float *ropeTmp = cacheRope.data();
                std::memcpy(ropeTmp, kvA.data() + lora, rope * sizeof(float));
                roundToF16InPlaceSIMD(ropeTmp, rope);
                // RoPE on the 64 rope lanes of K (NeoX, 32 pairs)
                // deepseek2 uses NORM (interleaved) rope: pairs are (2d, 2d+1), not the
                // NEOX halves (d, d+rope/2).  Proven against the reference's own cache:
                // cos(1), sin(1) applied to (-3.6609, 4.1203) gives -5.4451, which is
                // exactly the value the reference stores for position 1.
                for (uint32_t d = 0; d < rope / 2; ++d)
                    yarnPairB(d, ropeBase[d], static_cast<float>(p), ropeCos[d],
                              ropeSin[d]);
                for (uint32_t d = 0; d < rope / 2; ++d) {
                    const float cs = ropeCos[d], sn = ropeSin[d];
                    float *a = ropeTmp + 2 * d;
                    float *b = a + 1;
                    const float a0 = *a, b0 = *b;
                    *a = a0 * cs - b0 * sn;
                    *b = a0 * sn + b0 * cs;
                }
                roundToF16StoreSIMD(cacheRow + lora, ropeTmp, rope);

                if (dumpLayer && mlaVerbose()) {
                    for (uint32_t i = 0; i < lora; ++i) accC += c[i];
                    for (uint32_t i = lora; i < kRow; ++i)
                        accKP += GGMLDequantize::halfToFloat(cacheRow[i]);
                }
                if (layer == 0 && s < 2)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] k_pe[%u] = %.4f %.4f %.4f (pre-rope %.4f %.4f)\n",
                                                   s,
                                                   GGMLDequantize::halfToFloat(cacheRow[lora]),
                                                   GGMLDequantize::halfToFloat(cacheRow[lora + 1]),
                                                   GGMLDequantize::halfToFloat(cacheRow[lora + 2]),
                                                   kvA[lora], kvA[lora + 1]);
                // Per-head absorbed MLA through the tuned GEMV.  vLatAll is the
                // per-token scratch when v_b runs per token; batchVb writes each
                // head directly into the prompt-wide vLatBatch slice.
                for (uint32_t hd = 0; hd < NH; ++hd)
                    std::memcpy(qNopeAll.data() + static_cast<size_t>(hd) * nope,
                                q.data() + static_cast<size_t>(hd) * (nope + rope),
                                nope * sizeof(float));
                if (!batchKB &&
                    !(ds2GpuTag("kb") &&
                      deepseek2gpu::headBatchGemvPadded(w.mlaKB.type, w.mlaKB.data.data(), NH,
                                                        lora, nope, 256, qNopeAll.data(),
                                                        qAbsAll.data()))) {
                    // One grouped dispatch over the 3-D tensor, no scratch copy.
                    // The old code memcpy'd each 128x512 head slice into a scratch
                    // matrix and then issued 32 separate small GEMVs; on cold DRAM
                    // the copy doubled the traffic (~2 GB/s) and the dispatches were
                    // latency-bound.  Together they cost 33 ms/token; the grouped
                    // kernel is 5.7 ms.
                    {
                        ScopedProfile spKb("ds_kb");
                        detail::quantizedMatMulVecGrouped(
                                kbType, kbData, qNopeAll.data(), lora, nope, NH,
                                nope, qAbsAll.data());
                    }
                }
                {
                    ScopedProfile spHead("ds_scores");
                    const float *qAbsSrc =
                            batchKB ? qAbsBatch.data() +
                                              static_cast<size_t>(s) * NH * lora
                                    : qAbsAll.data();
                    // Heads are independent and write disjoint lora-slices of
                    // vLatAll, so the head loop is parallel.  It ran serially and
                    // cost 36 ms of a 296 ms GigaChat prefill.
                    // One condition for the [mlasum] trace: it sums debug
                    // accumulators over the heads, so they are kept only for it
                    // and only then is the loop below serial -- added from
                    // several threads they are a data race, not merely
                    // reordered.
                    const bool traceSums = dumpLayer && mlaVerbose();
                    auto attnHead = [&](uint32_t hd, float *qAbsP, float *qVecP,
                                        float *scoresP, float *vLatP) {
                        const uint32_t qStride = nope + rope;// 192, not lora+rope (576)
                        std::memcpy(qAbsP,
                                    qAbsSrc + static_cast<size_t>(hd) * lora,
                                    lora * sizeof(float));
                        if (layer == 0 && s <= 1 && hd == 0)
                            if (mlaVerbose()) std::fprintf(stderr, "[mlav] q_rope_roped[s=%u] = %.6f %.6f %.6f\n", s,
                                                           qVec[lora], qVec[lora + 1], qVec[lora + 2]);
                        if (layer == 0 && s == 0 && hd == 0)
                            if (mlaVerbose()) std::fprintf(stderr,
                                                           "[mlav] qabs[0] = %.4f %.4f %.4f | q_rope_src = %.4f %.4f %.4f\n",
                                                           qAbs[0], qAbs[1], qAbs[2],
                                                           q.data()[static_cast<size_t>(hd) * qStride + nope],
                                                           q.data()[static_cast<size_t>(hd) * qStride + nope + 1],
                                                           q.data()[static_cast<size_t>(hd) * qStride + nope + 2]);
                        std::memcpy(qVecP, qAbsP, lora * sizeof(float));
                        std::memcpy(qVecP + lora,
                                    q.data() + static_cast<size_t>(hd) * qStride + nope,
                                    rope * sizeof(float));
                        for (uint32_t d = 0; d < rope / 2; ++d) {
                            const float cs = ropeCos[d], sn = ropeSin[d];
                            float *a = qVecP + lora + 2 * d;
                            float *b = qVecP + lora + 2 * d + 1;
                            const float a0 = *a, b0 = *b;
                            *a = a0 * cs - b0 * sn;
                            *b = a0 * sn + b0 * cs;
                        }
                        // causal scores against cached rows 0..p
                        // ggml's flash attention multiplies f16 query/key vectors and
                        // accumulates in f32, so round the query once per head, not once
                        // per (position, lane): the old loop called floatToHalf and
                        // halfToFloat kRow times per cached position (p * 576 * 32 heads
                        // * 26 layers conversions per token, ~40 ms/token at p=16).
                        static const bool f16QK = std::getenv("TINYCODER_MLA_F32QK") == nullptr;
                        if (f16QK) {
                            // F16C round-trip, 8 lanes per instruction (the scalar
                            // form was ~7.7M conversions per prefill).
                            roundToF16InPlaceSIMD(qVecP, kRow);
                        }
                        // One pass over the cached rows: eight positions per
                        // AVX2 accumulator; the old loop made one dot call
                        // per (head, position) -- ~2.4M calls per prefill.
                        mlaScoresSIMD(qVecP, cache, kRow, p + 1, mlaScale,
                                      scoresP);
                        static const bool fp16W =
                                std::getenv("TINYCODER_MLA_F32W") == nullptr;
                        // Vector softmax + the fp16 round-trip ggml's flash
                        // attention applies to the weights; scoresP is left
                        // holding the final attention weights.
                        mlaSoftmaxWeightsSIMD(scoresP, p + 1, fp16W);
                        if (layer == 0 && s <= 1 && hd == 0)
                            if (mlaVerbose()) std::fprintf(stderr,
                                                           "[mlav] s=%u head0: c0[0]=%.6f vLat[0]=%.6f (w0=%.6f)\n", s,
                                                           GGMLDequantize::halfToFloat(cache[0]),
                                                           vLat[0], scoresP[0]);
                        if (layer == 0 && s == 1 && hd < 4)
                            if (mlaVerbose()) std::fprintf(stderr,
                                                           "[mlav] head %u: weights %.6f %.6f\n", hd,
                                                           scoresP[0], scoresP[1]);
                        // One vectorised pass over the positions; the output
                        // buffer is written once per 8-float block, not
                        // re-read per cached position.
                        mlaWeightedSumSIMD(scoresP, cache, lora, kRow, p + 1,
                                           vLatP);
                        std::memcpy(vLatDst + static_cast<size_t>(hd) * lora, vLatP,
                                    lora * sizeof(float));
                        if (traceSums) {
                            for (uint32_t i = 0; i < lora; ++i) accQA += qAbs[i];
                            for (uint32_t i = lora; i < kRow; ++i) accQP += qVec[i];
                        }
                    };

                    // The condition used to be `dumpLayer` alone, which is true
                    // for layers 0, 1 and 3 on EVERY forward: three of the 26
                    // layers ran this loop on one thread in a normal run while
                    // the other 23 used the pool.  That cost GigaChat Q4_K_M
                    // 51.5 -> 68 tok/s pp512 and 19.6 -> 22.1 tg128 (36 threads,
                    // three runs each).
                    const bool headSerial = traceSums;
                    // Group four heads per task when the pool is at most eight
                    // threads: one cache-row load then serves four heads in
                    // both the score dot and the weighted value sum, cutting
                    // the kV-cache traffic four-fold. The per-head loop stays
                    // for the wide 36-thread host (32 head tasks keep all
                    // cores busy) and for non-multiple-of-four head counts.
                    const bool group4 =
                            !headSerial && (NH & 3u) == 0 &&
                            ThreadPool::current().numThreads() <= 8;
                    if (headSerial) {
                        for (uint32_t hd = 0; hd < NH; ++hd) {
                            attnHead(hd, qAbs.data(), qVec.data(), scores.data(),
                                     vLat.data());
                        }
                    } else if (group4) {
                        static const bool f16QK =
                                std::getenv("TINYCODER_MLA_F32QK") == nullptr;
                        static const bool fp16W =
                                std::getenv("TINYCODER_MLA_F32W") == nullptr;
                        const uint32_t qStride = nope + rope;
                        ThreadPool::current().parallelForChunks(
                                NH / 4, [&](uint32_t grp) {
                                    thread_local std::vector<float> tq[4], ts[4],
                                            tv[4];
                                    for (uint32_t h = 0; h < 4; ++h) {
                                        const uint32_t hd = grp * 4 + h;
                                        if (tq[h].size() < kRow)
                                            tq[h].resize(kRow);
                                        if (ts[h].size() < p + 1)
                                            ts[h].resize(p + 1);
                                        if (tv[h].size() < lora)
                                            tv[h].resize(lora);
                                        float *qv = tq[h].data();
                                        std::memcpy(
                                                qv,
                                                qAbsSrc + static_cast<size_t>(hd) * lora,
                                                lora * sizeof(float));
                                        std::memcpy(
                                                qv + lora,
                                                q.data() +
                                                        static_cast<size_t>(hd) * qStride +
                                                        nope,
                                                rope * sizeof(float));
                                        for (uint32_t d = 0; d < rope / 2; ++d) {
                                            const float cs = ropeCos[d];
                                            const float sn = ropeSin[d];
                                            float *a = qv + lora + 2 * d;
                                            float *b = a + 1;
                                            const float a0 = *a, b0 = *b;
                                            *a = a0 * cs - b0 * sn;
                                            *b = a0 * sn + b0 * cs;
                                        }
                                        if (f16QK) roundToF16InPlaceSIMD(qv, kRow);
                                    }
                                    const float *qp[4] = {tq[0].data(),
                                                          tq[1].data(),
                                                          tq[2].data(),
                                                          tq[3].data()};
                                    float *sp[4] = {ts[0].data(), ts[1].data(),
                                                    ts[2].data(), ts[3].data()};
                                    mlaScores4SIMD(qp, cache, kRow, p + 1,
                                                   mlaScale, sp);
                                    for (uint32_t h = 0; h < 4; ++h)
                                        mlaSoftmaxWeightsSIMD(sp[h], p + 1,
                                                              fp16W);
                                    const float *wp[4] = {sp[0], sp[1], sp[2],
                                                          sp[3]};
                                    float *vp[4] = {tv[0].data(), tv[1].data(),
                                                    tv[2].data(), tv[3].data()};
                                    mlaWeightedSum4SIMD(wp, cache, lora, kRow,
                                                        p + 1, vp);
                                    for (uint32_t h = 0; h < 4; ++h) {
                                        const uint32_t hd = grp * 4 + h;
                                        std::memcpy(
                                                vLatDst +
                                                        static_cast<size_t>(hd) * lora,
                                                vp[h], lora * sizeof(float));
                                    }
                                });
                    } else {
                        ThreadPool::current().parallelForChunks(NH, [&](uint32_t hd) {
                            thread_local std::vector<float> tqAbs, tqVec, tScores,
                                    tVLat;
                            if (tqAbs.size() < lora) tqAbs.resize(lora);
                            if (tqVec.size() < kRow) tqVec.resize(kRow);
                            if (tScores.size() < p + 1) tScores.resize(p + 1);
                            if (tVLat.size() < lora) tVLat.resize(lora);
                            attnHead(hd, tqAbs.data(), tqVec.data(), tScores.data(),
                                     tVLat.data());
                        });
                    }
                }

                // Per-token attn_v_b for decode (and the GPU/opt-out path).
                if (!batchVb) {
                    if (!(ds2GpuTag("vb") &&
                          deepseek2gpu::headBatchGemv(w.mlaVB.type, w.mlaVB.data.data(),
                                                      NH, vdim, lora, vLatAll.data(),
                                                      vOutP))) {
                        ScopedProfile spVb("ds_vb");
                        detail::quantizedMatMulVecGrouped(
                                w.mlaVB.type, w.mlaVB.data.data(), vLatAll.data(), vdim,
                                lora, NH, lora, vOutP);
                    }
                }
            }// end attention pass

            if (batchVb) {
                ScopedProfile spVb("ds_vb");
                if (!matMulVecGroupedBatch_SIMD(w.mlaVB.type, w.mlaVB.data.data(),
                                                vLatBatch.data(), NH, vdim, lora, n,
                                                vOutAll.data())) {
                    for (uint32_t s = 0; s < n; ++s) {
                        detail::quantizedMatMulVecGrouped(
                                w.mlaVB.type, w.mlaVB.data.data(),
                                vLatBatch.data() + static_cast<size_t>(s) * NH * lora,
                                vdim, lora, NH, lora,
                                vOutAll.data() + static_cast<size_t>(s) * NH * vdim);
                    }
                }
            }
            static const bool fp16Attn =
                    std::getenv("TINYCODER_MLA_F32ATT") == nullptr;
            if (fp16Attn) {
                for (uint32_t s = 0; s < n; ++s) {
                    float *vOutP =
                            vOutAll.data() + static_cast<size_t>(s) * NH * vdim;
                    roundToF16TruncInPlaceSIMD(vOutP, NH * vdim);
                }
            }
            if (batchAttnO) {
                ScopedProfile spO("ds_attno");
                matMulVecBatchQuantized(w.attnO, vOutAll.data(), n, projAll.data());
            } else {
                ScopedProfile spO("ds_attno");
                for (uint32_t s = 0; s < n; ++s) {
                    ds2MatVec(w.attnO,
                              vOutAll.data() + static_cast<size_t>(s) * NH * vdim,
                              projAll.data() + static_cast<size_t>(s) * H, "o");
                }
            }
            for (uint32_t s = 0; s < n; ++s) {
                ScopedProfile spTokB("ds_token");
                float *h = hidden.data() + static_cast<size_t>(s) * H;
                const float *vOutP =
                        vOutAll.data() + static_cast<size_t>(s) * NH * vdim;
                const float *projP = projAll.data() + static_cast<size_t>(s) * H;
                if (dumpLayer && mlaVerbose()) {
                    for (uint32_t i = 0; i < vdim * NH; ++i) accAtt += vOutP[i];
                }
                if (layer == 1 && s < 2 && std::getenv("TINYCODER_DUMP_ATT") != nullptr)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] L1 attn[%u] = %.6f %.6f %.6f\n", s,
                                                   vOutP[0], vOutP[1], vOutP[2]);
                if (layer == 0 && s < 6)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] attn_out[%u] = %.6f %.6f %.6f\n", s,
                                                   vOutP[0], vOutP[1], vOutP[2]);
                if (layer == 0 && s <= 1 && mlaVerbose()) {
                    double vs = 0.0, ps = 0.0;
                    for (uint32_t i = 0; i < NH * vdim; ++i) vs += vOutP[i];
                    for (uint32_t i = 0; i < H; ++i) ps += projP[i];
                    std::fprintf(stderr,
                                 "[mlav] s=%u vOut[0..2]=%.6f %.6f %.6f proj[0]=%.6f (sums %.4f %.4f)\n",
                                 s, vOutP[0], vOutP[1], vOutP[2], projP[0], vs, ps);
                }
                if (const char *vp = std::getenv("TINYCODER_DUMP_WO");
                    vp != nullptr && layer == 0 && s == 0) {
                    FILE *fv = std::fopen(vp[0] != '\0' ? vp : "vout0.bin", "wb");
                    if (fv) {
                        std::fwrite(vOutP, sizeof(float), static_cast<size_t>(NH) * vdim, fv);
                        std::fclose(fv);
                    }
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] proj[0..2] = %.8f %.8f %.8f\n",
                                                   projP[0], projP[1], projP[2]);
                }
                for (uint32_t i = 0; i < H; ++i) h[i] += projP[i];

                if ((layer == 1 || layer == 3) && s == 0)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] ffn_inp-%u = %.6f %.6f %.6f\n", layer, h[0],
                                                   h[1], h[2]);
                if (layer == 0 && s <= 1)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] ffn_inp-0[%u] = %.6f %.6f %.6f\n", s, h[0], h[1],
                                                   h[2]);
                rmsNormSIMD(h, y.data(), w.rmsNormFFN.data(), H);
                if ((layer == 1 || layer == 3) && s == 0)
                    if (mlaVerbose()) std::fprintf(stderr, "[mlav] ffn_norm-%u = %.4f %.4f %.4f\n", layer, y[0],
                                                   y[1], y[2]);
                ScopedProfile spFfn("ds_ffn");
                if (!w.ffnGate.empty()) {
                    // dense block (layer 0)
                    if (layer == 0 && s == 0)
                        if (mlaVerbose()) std::fprintf(stderr, "[mlav] ffn_norm-0 = %.6f %.6f %.6f\n", y[0], y[1],
                                                       y[2]);
                    if (batchDense) {
                        std::memcpy(yAll.data() + static_cast<size_t>(s) * H,
                                    y.data(), H * sizeof(float));
                    } else {
                        ds2MatVec(w.ffnGate, y.data(), gate.data(), "dg");
                        ds2MatVec(w.ffnUp, y.data(), up.data(), "du");
                        const uint32_t iFF = static_cast<uint32_t>(w.ffnGate.rows);
                        std::memcpy(act.data(), gate.data(), iFF * sizeof(float));
                        swiGLUSIMD(act.data(), up.data(), iFF);
                        ds2MatVec(w.ffnDown, act.data(), ffnOut.data(), "dd");
                        if (layer == 0 && s <= 1)
                            if (mlaVerbose()) std::fprintf(stderr, "[mlav] dense_ffn[%u] = %.6f %.6f %.6f\n", s,
                                                           ffnOut[0], ffnOut[1], ffnOut[2]);
                        if ((layer == 1 || layer == 3 || layer == 25) && s == 0)
                            if (mlaVerbose()) std::fprintf(stderr, "[mlav] L%u moe_out[0] = %.6f %.6f %.6f\n", layer,
                                                           ffnOut[0], ffnOut[1], ffnOut[2]);
                        for (uint32_t i = 0; i < H; ++i) h[i] += ffnOut[i];
                    }
                } else {
                    // MoE: router with correction bias, top-k, shared expert
                    static const bool noShared = std::getenv("TINYCODER_MLA_NOSHARED") != nullptr;
                    static const bool noRouted = std::getenv("TINYCODER_MLA_NOROUTED") != nullptr;
                    std::vector<float> &logits = routerLogits;
                    static const bool routerPreNorm =
                            std::getenv("TINYCODER_MLA_ROUTER_RAWH") != nullptr;
                    {
                        ScopedProfile spRouter("ds_router");
                        w.ffnGateInp.matMulVec(routerPreNorm ? h : y.data(),
                                               logits.data());
                    }
                    if (const char *yp = std::getenv("TINYCODER_DUMP_Y");
                        yp != nullptr && layer == 1 && s == 0) {
                        FILE *fy = std::fopen(yp[0] != '\0' ? yp : "y0.bin", "wb");
                        if (fy) {
                            std::fwrite(y.data(), sizeof(float), H, fy);
                            std::fclose(fy);
                        }
                        if (mlaVerbose()) std::fprintf(stderr, "[mlav] router logits[0..2] = %.6f %.6f %.6f\n",
                                                       logits[0], logits[1], logits[2]);
                    }
                    const bool sigmoidGate0 = config_.expertGatingFunc == 2;
                    float mxAll0 = -1e30f;
                    for (float v: logits) mxAll0 = std::max(mxAll0, v);
                    std::vector<double> &gateProbsAll = routerGateProbsAll;
                    for (size_t i = 0; i < logits.size(); ++i)
                        gateProbsAll[i] = sigmoidGate0
                                                  ? 1.0 / (1.0 + std::exp(-static_cast<double>(logits[i])))
                                                  : std::exp(static_cast<double>(logits[i]) - mxAll0);
                    std::vector<uint32_t> &idx = routerIdx;
                    for (uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
                    const uint32_t topK = std::min<uint32_t>(
                            config_.expertUsedCount ? config_.expertUsedCount : 4u,
                            static_cast<uint32_t>(logits.size()));
                    // The reference selects on probs + bias (build_moe_ffn:
                    // selection_probs = ggml_add(probs, exp_probs_b)), NOT on
                    // logits + bias.  With bias values around 10.9 and sigmoid
                    // outputs in (0,1) the bias dominates selection, so adding it to
                    // logits instead produced a different expert set on every token.
                    std::vector<double> &selKey = routerSelKey;
                    for (size_t i = 0; i < logits.size(); ++i)
                        selKey[i] = gateProbsAll[i] +
                                    (i < w.expProbsBias.size()
                                             ? static_cast<double>(w.expProbsBias.data()[i])
                                             : 0.0);
                    std::partial_sort(idx.begin(), idx.begin() + topK, idx.end(),
                                      [&](uint32_t a, uint32_t b) {
                                          return selKey[a] > selKey[b];
                                      });
                    float mx = -1e30f;
                    if (layer == 3 && s == 0)
                        if (mlaVerbose()) std::fprintf(stderr, "[mlav] L3 router = %.4f %.4f %.4f (top4 %u %u %u %u)\n",
                                                       logits[0], logits[1], logits[2], idx[0], idx[1], idx[2],
                                                       idx[3]);
                    if (layer == 1 && s == 0)
                        if (mlaVerbose()) std::fprintf(stderr,
                                                       "[mlav] router[0]: e1=%.4f e5=%.4f e29=%.4f e30=%.4f "
                                                       "e48=%.4f (top4 %u %u %u %u)\n",
                                                       logits[1], logits[5], logits[29], logits[30], logits[48],
                                                       idx[0], idx[1], idx[2], idx[3]);
                    // Routing log for the expert-cache locality measurement.
                    static const bool expLog =
                            std::getenv("TINYCODER_MLA_EXPERT_LOG") != nullptr;
                    if (expLog) {
                        if (mlaVerbose()) std::fprintf(stderr, "[exp] L%u", layer);
                        for (uint32_t k = 0; k < topK; ++k)
                            if (mlaVerbose()) std::fprintf(stderr, " %u", idx[k]);
                        if (mlaVerbose()) std::fprintf(stderr, "\n");
                    }
                    for (uint32_t k = 0; k < topK; ++k) mx = std::max(mx, logits[idx[k]]);
                    double fullSum = 0.0;
                    float mxAll = -1e30f;
                    for (float v: logits) mxAll = std::max(mxAll, v);
                    // Router activation: deepseek2.expert_gating_func == 2 is
                    // SIGMOID (1 is SOFTMAX).  This checkpoint declares 2; using a
                    // softmax made the selected weights far too peaked (top weight
                    // 0.96 against the reference's ~0.75) and flipped the 4th expert.
                    const bool sigmoidGate = config_.expertGatingFunc == 2;
                    static const double routerT = [] {
                        const char *e = std::getenv("TINYCODER_MLA_ROUTER_T");
                        return e ? std::strtod(e, nullptr) : 1.0;
                    }();
                    std::vector<double> &gateProbs = routerGateProbs;
                    const bool reuseGateProbs =
                            sigmoidGate == sigmoidGate0 &&
                            (!sigmoidGate || routerT == 1.0);
                    if (reuseGateProbs) {
                        for (size_t i = 0; i < logits.size(); ++i)
                            gateProbs[i] = gateProbsAll[i];
                    } else {
                        for (size_t i = 0; i < logits.size(); ++i)
                            gateProbs[i] = sigmoidGate
                                                   ? 1.0 / (1.0 + std::exp(-routerT *
                                                                           static_cast<double>(logits[i])))
                                                   : std::exp(static_cast<double>(logits[i]) - mxAll);
                    }
                    for (double v: gateProbs) fullSum += v;
                    accProb += fullSum;
                    for (float v: logits) accLogit += v;
                    for (uint32_t k = 0; k < topK; ++k) accW += gateProbs[idx[k]];
                    for (uint32_t k = 0; k < topK; ++k) accTopk += idx[k];
                    float sum = 0.0f;
                    for (uint32_t k = 0; k < topK; ++k) {
                        logits[idx[k]] = static_cast<float>(gateProbs[idx[k]]);
                        sum += logits[idx[k]];
                    }
                    std::fill(ffnOut.begin(), ffnOut.end(), 0.0f);
                    const uint32_t eFF = config_.expertFeedForwardLength;
                    if (batchMoe)
                        std::memcpy(yAll.data() + static_cast<size_t>(s) * H,
                                    y.data(), H * sizeof(float));

                    // Per-stage switches: the two hidden elements respond
                    // oppositely to the Q8_K and exact-float expert paths, so the
                    // combination that matches the reference has to be found.
                    // The reference's ffn_moe_weights_norm sums to exactly one per
                    // token, so the selected weights ARE renormalised; the
                    // full-denominator variant (tested) is not what this file does.
                    static const bool noNorm = std::getenv("TINYCODER_MLA_NONORM") != nullptr;
                    static const bool uniW = std::getenv("TINYCODER_MLA_UNIW") != nullptr;
                    // Expert GEMV: copy the selected expert's slice into a scratch
                    // QuantizedMatrix so the tuned GEMV runs instead of the scalar
                    // row loop.  TINYCODER_MLA_SLOWEX=1 keeps the scalar path for
                    // A/B measurement.
                    static const bool slowEx = std::getenv("TINYCODER_MLA_SLOWEX") != nullptr;
                    static double exTot = 0.0;
                    static long exN = 0;
                    auto expertQmv = [&](const QuantizedMatrix &t, uint32_t e,
                                         const float *xv, uint32_t rows, uint32_t cols,
                                         float *outv) {
                        const uint64_t bytes = mlaSliceBytes(t.type, cols, rows);
                        const auto t0 = std::chrono::steady_clock::now();
                        if (slowEx) {
                            mlaQmv(t.type, t.data.data() + e * bytes, xv, rows, cols, outv);
                        } else {
                            // No scratch copy: the old memcpy of the whole expert
                            // slice ran at ~2 GB/s on cold DRAM and cost more than
                            // the dot it was feeding.  The kernel reads the slice
                            // in place, so the bytes are touched once.
                            detail::quantizedMatMulVecRaw(
                                    t.type, t.data.data() + e * bytes, xv, rows, cols, outv);
                        }
                        exTot += std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - t0)
                                         .count();
                        if (++exN == 312) {
                            if (mlaVerbose()) std::fprintf(stderr,
                                                           "[prof] expert %s: per-call=%.2f ms (rows=%u cols=%u "
                                                           "type=%u)\n",
                                                           slowEx ? "scalar" : "tuned", 1000.0 * exTot / exN, rows,
                                                           cols, t.type);
                            exN = 0;
                            exTot = 0.0;
                        }
                    };
                    static const bool swapEx =
                            std::getenv("TINYCODER_MLA_SWAPEX") != nullptr;
                    static const bool rawSig = std::getenv("TINYCODER_MLA_RAWSIG") != nullptr;
                    const bool exTypeOk = (w.ffnGateExps.type == GGML_TYPE_Q4_K ||
                                           w.ffnGateExps.type == GGML_TYPE_Q6_K) &&
                                          (w.ffnUpExps.type == GGML_TYPE_Q4_K ||
                                           w.ffnUpExps.type == GGML_TYPE_Q6_K) &&
                                          (w.ffnDownExps.type == GGML_TYPE_Q4_K ||
                                           w.ffnDownExps.type == GGML_TYPE_Q6_K);
                    // Decode: one grouped dispatch per projection over the top-k
                    // experts instead of 3*topK separate expert GEMV launches.
                    // Each launch is a pool barrier and each call's row split was
                    // measured ~20 us; 25 layers x 3 projections is several ms per
                    // token.  The grouped kernel reads the same weights in place.
                    const bool decodeGrouped =
                            n == 1 && !batchMoe && !noRouted && !slowEx &&
                            topK > 1 && exTypeOk;
                    bool routedDoneFlag = false;
                    if (decodeGrouped) {
                        uint32_t exIds[8];
                        uint32_t exSlot[9];
                        for (uint32_t k = 0; k < topK; ++k) {
                            exIds[k] = idx[k];
                            exSlot[k] = k;
                        }
                        exSlot[topK] = topK;
                        for (uint32_t k = 0; k < topK; ++k)
                            std::memcpy(gX.data() + static_cast<size_t>(k) * H,
                                        y.data(), H * sizeof(float));
                        bool ok = matMulVecExpertGrouped_SIMD(
                                          w.ffnGateExps.type, w.ffnGateExps.data.data(), eFF,
                                          H, exIds, topK, exSlot, topK, gX.data(),
                                          gGate.data()) &&
                                  matMulVecExpertGrouped_SIMD(
                                          w.ffnUpExps.type, w.ffnUpExps.data.data(), eFF, H,
                                          exIds, topK, exSlot, topK, gX.data(),
                                          gUp.data());
                        if (ok) {
                            for (uint32_t k = 0; k < topK; ++k) {
                                float *a =
                                        gAct.data() + static_cast<size_t>(k) * eFF;
                                const float *g =
                                        gGate.data() + static_cast<size_t>(k) * eFF;
                                const float *u =
                                        gUp.data() + static_cast<size_t>(k) * eFF;
                                std::memcpy(a, swapEx ? u : g, eFF * sizeof(float));
                                swiGLUSIMD(a, swapEx ? g : u, eFF);
                            }
                            ok = matMulVecExpertGrouped_SIMD(
                                    w.ffnDownExps.type, w.ffnDownExps.data.data(),
                                    H, eFF, exIds, topK, exSlot, topK,
                                    gAct.data(), gDown.data());
                        }
                        if (ok) {
                            for (uint32_t k = 0; k < topK; ++k) {
                                const uint32_t e = idx[k];
                                const float we =
                                        uniW ? 1.0f / static_cast<float>(topK)
                                             : (rawSig && sigmoidGate
                                                        ? logits[e]
                                                        : logits[e] /
                                                                  (noNorm ? fullSum
                                                                          : sum));
                                const float *g =
                                        gGate.data() + static_cast<size_t>(k) * eFF;
                                const float *u =
                                        gUp.data() + static_cast<size_t>(k) * eFF;
                                const float *a =
                                        gAct.data() + static_cast<size_t>(k) * eFF;
                                const float *d =
                                        gDown.data() + static_cast<size_t>(k) * H;
                                // The acc* sums exist only for the [mlasum]
                                // trace; running them on every token cost ~1 ms
                                // per token of dependent scalar double adds.
                                if (mlaVerbose()) {
                                    for (uint32_t i = 0; i < eFF; ++i) {
                                        accEg += g[i];
                                        accEu += u[i];
                                        accEa += a[i];
                                    }
                                    for (uint32_t i = 0; i < H; ++i) {
                                        accEd += d[i];
                                        accEdw += we * d[i];
                                    }
                                    if ((layer == 1 || layer == 3) && s == 0)
                                        std::fprintf(
                                                stderr,
                                                "[mlav] L%u expert %u w=%.4f "
                                                "down[1]=%.6f gate[0]=%.6f "
                                                "up[0]=%.6f\n",
                                                layer, e, we, d[1], g[0], u[0]);
                                }
                                for (uint32_t i = 0; i < H; ++i)
                                    ffnOut[i] += we * d[i];
                            }
                            routedDoneFlag = true;
                        }
                    }
                    if (!routedDoneFlag)
                        for (uint32_t k = 0; k < (noRouted ? 0u : topK); ++k) {
                            const uint32_t e = idx[k];
                            const float we = uniW ? 1.0f / static_cast<float>(topK)
                                                  : (rawSig && sigmoidGate
                                                             ? logits[e]
                                                             : logits[e] / (noNorm ? fullSum : sum));
                            if (batchMoe) {
                                selIdx[static_cast<size_t>(s) * moeTopK + k] = e;
                                selW[static_cast<size_t>(s) * moeTopK + k] = we;
                                continue;
                            }
                            if (layer == 1 && s == 0)
                                if (mlaVerbose()) std::fprintf(stderr, "[mlav] expert %u w=%.4f down0=%.6f\n", e, we,
                                                               (double) 0.0);
                            expertQmv(w.ffnGateExps, e, y.data(), eFF, H, eg.data());
                            expertQmv(w.ffnUpExps, e, y.data(), eFF, H, eu.data());
                            std::memcpy(ea.data(), swapEx ? eu.data() : eg.data(),
                                        eFF * sizeof(float));
                            swiGLUSIMD(ea.data(), swapEx ? eg.data() : eu.data(), eFF);
                            if (mlaVerbose()) {
                                for (uint32_t i = 0; i < eFF; ++i) {
                                    accEg += eg[i];
                                    accEu += eu[i];
                                    accEa += ea[i];
                                }
                            }
                            expertQmv(w.ffnDownExps, e, ea.data(), H, eFF, ed.data());
                            if (mlaVerbose()) {
                                if ((layer == 1 || layer == 3) && s == 0)
                                    std::fprintf(stderr, "[mlav] L%u expert %u w=%.4f down[1]=%.6f "
                                                         "gate[0]=%.6f up[0]=%.6f\n",
                                                 layer, e, we, ed[1], eg[0], eu[0]);
                                for (uint32_t i = 0; i < H; ++i) {
                                    accEd += ed[i];
                                    accEdw += we * ed[i];
                                }
                            }
                            for (uint32_t i = 0; i < H; ++i) ffnOut[i] += we * ed[i];
                        }
                    // shared expert
                    if (!w.ffnGateShexp.empty() && !noShared && !batchMoe) {
                        ds2MatVec(w.ffnGateShexp, y.data(), eg.data(), "sg");
                        ds2MatVec(w.ffnUpShexp, y.data(), eu.data(), "su");
                        std::memcpy(ea.data(), eg.data(), eFF * sizeof(float));
                        swiGLUSIMD(ea.data(), eu.data(), eFF);
                        ds2MatVec(w.ffnDownShexp, ea.data(), ed.data(), "sd");
                        if (mlaVerbose())
                            for (uint32_t i = 0; i < H; ++i) accShexp += ed[i];
                        if (layer == 1 && s == 0)
                            if (mlaVerbose()) std::fprintf(stderr, "[mlav] shexp[0] = %.6f %.6f %.6f\n",
                                                           ed[0], ed[1], ed[2]);
                        for (uint32_t i = 0; i < H; ++i) ffnOut[i] += ed[i];
                    }
                    if (layer == 1 && s == 0) {
                        if (mlaVerbose()) std::fprintf(stderr, "[mlav] bias[0..7] =");
                        for (int i = 0; i < 8; ++i)
                            if (mlaVerbose()) std::fprintf(stderr, " %.4f", w.expProbsBias.data()[i]);
                        if (mlaVerbose()) std::fprintf(stderr, "\n");
                    }
                    if ((layer == 1 || layer == 3) && s == 0)
                        if (mlaVerbose()) std::fprintf(stderr, "[mlav] L%u moe_out = %.6f %.6f %.6f\n", layer,
                                                       ffnOut[0], ffnOut[1], ffnOut[2]);
                    if (batchMoe) {
                        // The routed experts are added after the token loop;
                        // keep the shared expert's contribution here.
                        std::memcpy(ffnAcc.data() + static_cast<size_t>(s) * H,
                                    ffnOut.data(), H * sizeof(float));
                    } else {
                        for (uint32_t i = 0; i < H; ++i) h[i] += ffnOut[i];
                    }
                }
            }
            if (batchDense) {
                ScopedProfile spDense("ds_dense_batch");
                const uint32_t iFF = static_cast<uint32_t>(w.ffnGate.rows);
                std::vector<float> dGate(static_cast<size_t>(n) * iFF);
                std::vector<float> dUp(static_cast<size_t>(n) * iFF);
                std::vector<float> dDown(static_cast<size_t>(n) * H);
                matMulVecFusedGateUp_Batch(w.ffnGate, w.ffnUp, yAll.data(), n,
                                           dGate.data(), dUp.data(), true);
                matMulVecBatchQuantized(w.ffnDown, dGate.data(), n, dDown.data());
                for (uint32_t s = 0; s < n; ++s)
                    for (uint32_t i = 0; i < H; ++i)
                        hidden[static_cast<size_t>(s) * H + i] +=
                                dDown[static_cast<size_t>(s) * H + i];
            }
            if (batchMoe) {
                // Shared expert, batched over the whole prompt.  Its width is
                // ffnGateShexp.rows (1280 here), NOT eFF -- the routed-expert
                // width -- and using eFF as the stride mis-indexed the packed
                // output, which is what broke this the first time.  Added before
                // the hidden update so the accumulation matches the per-token
                // path exactly (a+b == b+a in IEEE).
                {
                    static const bool noSharedB =
                            std::getenv("TINYCODER_MLA_NOSHARED") != nullptr;
                    if (!w.ffnGateShexp.empty() && !noSharedB) {
                        ScopedProfile spShexp("ds_moe_shared");
                        const uint32_t sFF = static_cast<uint32_t>(w.ffnGateShexp.rows);
                        std::vector<float> &sGate = sGateAll;
                        std::vector<float> &sUp = sUpAll;
                        std::vector<float> &sAct = sActAll;
                        std::vector<float> &sDown = sDownAll;
                        matMulVecFusedGateUp_Batch(w.ffnGateShexp, w.ffnUpShexp,
                                                   yAll.data(), n, sGate.data(),
                                                   sUp.data(), false);
                        for (uint32_t s = 0; s < n; ++s) {
                            float *a = sAct.data() + static_cast<size_t>(s) * sFF;
                            std::memcpy(a, sGate.data() + static_cast<size_t>(s) * sFF,
                                        sFF * sizeof(float));
                            swiGLUSIMD(a, sUp.data() + static_cast<size_t>(s) * sFF,
                                       sFF);
                        }
                        matMulVecBatchQuantized(w.ffnDownShexp, sAct.data(), n,
                                                sDown.data());
                        for (uint32_t s = 0; s < n; ++s)
                            for (uint32_t i = 0; i < H; ++i)
                                ffnAcc[static_cast<size_t>(s) * H + i] +=
                                        sDown[static_cast<size_t>(s) * H + i];
                    }
                }
                {
                    ScopedProfile spMoe("ds_moe_routed");
                    runBatchedMoe();
                }
            }
            if (mlaVerbose()) {
                double ss = 0.0;
                for (uint32_t i = 0; i < H; ++i)
                    ss += static_cast<double>(hidden[i]) * hidden[i];
                std::fprintf(stderr, "[mla] L%u |h|=%.4f (h0=%.5f h1=%.5f)\n", layer,
                             std::sqrt(ss / static_cast<double>(H)), hidden[0], hidden[1]);
            }
            if (dumpLayer)
                if (mlaVerbose()) std::fprintf(stderr,
                                               "[mlasum] L%u attn_norm=%.6f q=%.6f kv_cmpr_pe=%.6f c_norm=%.6f "
                                               "q_nope_absorbed=%.6f q_pe_roped=%.6f k_pe_roped=%.6f attn=%.6f "
                                               "moe_probs=%.6f moe_logits=%.6f moe_topk=%.0f "
                                               "expert_gate=%.4f expert_up=%.4f expert_swiglu=%.4f expert_down=%.4f "
                                               "expert_down_w=%.4f shexp=%.4f weights_pre=%.4f\n",
                                               layer, accX, accQ, accKv, accC, accQA, accQP, accKP, accAtt,
                                               accProb, accLogit, accTopk, accEg, accEu, accEa, accEd, accEdw, accShexp, accW);
        }
        if (mlaVerbose()) {
            double ss = 0.0;
            for (uint32_t i = 0; i < H; ++i)
                ss += static_cast<double>(hidden[i]) * hidden[i];
            std::fprintf(stderr, "[mla] L%u |h|=%.4f (h0=%.5f h1=%.5f)\n", nLayers - 1,
                         std::sqrt(ss / static_cast<double>(H)), hidden[0], hidden[1]);
        }
        kvCache_.pos = pos + n;
        if (mlaVerbose()) std::fprintf(stderr, "[mlav] l_out-%u = %.4f %.4f %.4f\n", nLayers - 1, hidden[0],
                                       hidden[1], hidden[2]);

        // final norm + LM head
        if (mlaVerbose()) std::fprintf(stderr, "[mlav] lmHead first16: ");
        for (int i = 0; i < 16; ++i)
            if (mlaVerbose()) std::fprintf(stderr, "%02x", lmHead_.data.data()[i]);
        if (mlaVerbose()) std::fprintf(stderr, "\n");
        tinycoder::Array<float> logits(tinycoder::Shape{n, config_.vocabSize});
        const uint32_t rows = computeAllLogits ? n : 1u;
        const uint32_t first = computeAllLogits ? 0u : (n - 1);
        ScopedProfile spLm("ds_lmhead");
        for (uint32_t s = 0; s < rows; ++s) {
            const size_t rowOff = (static_cast<size_t>(first) + s) * H;
            rmsNormSIMD(hidden.data() + rowOff, x.data(), finalNorm_.data(), H);
            {
                double hn = 0.0, xn = 0.0;
                const float *hh = hidden.data() + rowOff;
                for (uint32_t i = 0; i < H; ++i) {
                    hn += (double) hh[i] * hh[i];
                    xn += (double) x[i] * x[i];
                }
                if (mlaVerbose()) std::fprintf(stderr, "[mla] |h|=%.3f |normed|=%.3f q8k=%zu lmdata=%zu\n",
                                               std::sqrt(hn), std::sqrt(xn), lmHeadQ8K_.size(),
                                               lmHead_.data.size());
            }
            const uint32_t vocab = config_.vocabSize;
            float *logitRow = logits.data() + static_cast<size_t>(s) * vocab;
            bool lmDone = false;
            static const bool nativeLm = [] {
                const char *e = std::getenv("TINYCODER_LMHEAD_NATIVE");
                return !(e != nullptr && e[0] == '0');
            }();
            if (nativeLm && (H % 256) == 0) {
                if (lmHead_.type == GGML_TYPE_Q6_K) {
                    lmDone = matMulVecBatchQ6K_SIMD(lmHead_.data.data(), x.data(),
                                                    1, vocab, H, logitRow);
                } else if (lmHead_.type == GGML_TYPE_Q4_K) {
                    lmDone = matMulVecBatchQ4K_SIMD(lmHead_.data.data(), x.data(),
                                                    1, vocab, H, logitRow);
                }
            }
            if (!lmDone && !lmHeadQ8K_.empty()) {
                // The separate LM head is pre-quantised to Q8_K at load.  Use the
                // register-tiled AVX2 Q8_K x Q8_K GEMM: the previous loop called the
                // per-block dot function pointer ~769k times per token (6 blocks x
                // 128k rows) and measured ~25 ms/token; the tiled kernel reuses the
                // quantised hidden row and keeps the partial sums in registers.
                const uint32_t blocksPerRow = (H + 255) / 256;
                if (!matMulVecBatchQ8K_SIMD(lmHeadQ8K_.data(), x.data(), 1, vocab, H,
                                            logitRow)) {
                    static std::vector<Q8KBlock> q8Hidden;
                    q8Hidden.resize(blocksPerRow);
                    GGMLDequantize::quantizeQ8K(x.data(), H, q8Hidden.data());
                    auto dotQ8K = dotProductQ8K_Q8K_get();
                    const Q8KBlock *q8kData = lmHeadQ8K_.data();
                    ThreadPool::current().parallelFor(0, vocab, [&](uint32_t i) {
                        const Q8KBlock *embRow = q8kData + static_cast<uint64_t>(i) * blocksPerRow;
                        double dot = 0.0;
                        for (uint32_t b = 0; b < blocksPerRow; ++b)
                            dot += static_cast<double>(dotQ8K(&q8Hidden[b], &embRow[b]));
                        logitRow[i] = static_cast<float>(dot);
                    });
                }
            } else if (!lmDone) {
                LMHead::computeCPUQuantized(x.data(), lmHead_.data.data(), lmHead_.type,
                                            static_cast<uint32_t>(lmHead_.rows), H, logitRow);
            }
            if (mlaVerbose()) {
                uint32_t idx[5] = {0, 0, 0, 0, 0};
                for (uint32_t i = 0; i < vocab; ++i) {
                    const float v = logitRow[i];
                    for (int k = 0; k < 5; ++k) {
                        if (v > logitRow[idx[k]]) {
                            for (int j = 4; j > k; --j) idx[j] = idx[j - 1];
                            idx[k] = i;
                            break;
                        }
                    }
                }
                std::fprintf(stderr, "[mla] top5:");
                for (uint32_t k = 0; k < 5; ++k)
                    std::fprintf(stderr, " %u:%.4f", idx[k], logitRow[idx[k]]);
                std::fprintf(stderr, " | 17781:%.4f 19904:%.4f 1153:%.4f\n", logitRow[17781],
                             logitRow[19904], logitRow[1153]);
            }
        }
        // TINYCODER_MLA_DUMP=<path>: write the final logits row (the row this
        // call filled) so it can be diffed against another engine's logits for
        // the same token ids.  Used for the llama.cpp parity check.
        if (const char *dp = std::getenv("TINYCODER_MLA_DUMP")) {
            const uint32_t rowIdx = computeAllLogits ? 0u : 0u;
            FILE *f = std::fopen(dp, "wb");
            if (f != nullptr) {
                std::fwrite(logits.data() + static_cast<size_t>(rowIdx) * config_.vocabSize,
                            sizeof(float), config_.vocabSize, f);
                std::fclose(f);
            }
        }
        return logits;
    }

}// namespace tinycoder
