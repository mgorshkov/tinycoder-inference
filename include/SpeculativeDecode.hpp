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

// SpeculativeDecode.hpp - drafters for speculative decoding.
//
// The default drafter is N-gram / suffix lookup (prompt lookup decoding, PLD):
// it proposes a continuation from the most recent previous occurrence of the
// current token suffix.  It needs no extra VRAM, no draft model and no extra
// forward pass, and behaves identically on the CPU (AVX2/AVX-512/AMX) and CUDA
// paths — the whole point is that the verification forward reuses the existing
// multi-token prefill kernels of every architecture.
//
// The verification driver lives in Model::generate() (and the greedy decode
// loop of tinycoder_bench): it feeds [pending, draft...] in one batched forward
// with computeAllLogits=true, accepts the longest matching prefix, samples the
// correction token from the first rejected row, and rolls the KV cache back
// with Model::truncateKVCache(posBefore + 1 + accepted) when drafts were
// rejected.
//
// Scope of the first implementation: full-attention models (qwen2, gemma4).
// Hybrid linear-attention models (qwen35 / qwen35moe / qwen4exp) carry a
// Gated-Delta-Net + conv recurrent state that is not recoverable from a cache
// position; they report speculativeSupported() == false until a recurrent-state
// snapshot is wired (see Model::speculativeSupported()).

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tinycoder::spec {

    /// Which drafter backend to use.
    ///   Auto  - DFlash-2 when the official drafter is loaded, otherwise the
    ///           zero-cost N-gram suffix lookup. DFlash still falls back to
    ///           N-gram if it returns no draft.
    ///   Ngram - N-gram suffix lookup (prompt lookup decoding) only.
    ///   Mtp   - native MTP head (nextn.*) only, explicit opt-in. Empty draft
    ///           when unavailable, so the caller takes a single-token step.
    ///   Dflash- DFlash-2 drafter on the second card; no N-gram fallback for
    ///           an explicit request that cannot load.
    enum class Drafter : uint8_t { Auto = 0,
                                   Ngram = 1,
                                   Mtp = 2,
                                   Dflash = 3 };

    /// Speculative decoding parameters.  The caller can pass them through
    /// InferenceParams::speculative (the engine/bridge API); env knobs
    /// override them so a run can still be A/B'd without recompiling:
    ///   TINYCODER_SPEC=0              disable (default: enabled)
    ///   TINYCODER_SPEC_K=N            max draft tokens per step (default 6)
    ///   TINYCODER_SPEC_MIN_N=N        shortest suffix n-gram (default 3)
    ///   TINYCODER_SPEC_MAX_N=N        longest suffix n-gram (default 5)
    ///   TINYCODER_SPEC_DRAFTER=...    auto | ngram | mtp | dflash (default: auto)
    ///   TINYCODER_DFLASH_K=N          DFlash draft width, 1..15 (default 7)
    struct DraftConfig {
        bool enabled = true;
        uint32_t maxDraft = 6;
        uint32_t dflashMaxDraft = 7;
        uint32_t minMatch = 3;
        uint32_t maxMatch = 5;
        Drafter drafter = Drafter::Auto;
        /// True when the caller/test explicitly opted in (TINYCODER_SPEC set,
        /// or an API caller setting this field).  Architectures whose
        /// canonical verification path is slower than single-token decode
        /// (qwen35 / qwen35moe / deepseek2) stay off under the default unless
        /// this is set (or enabled is turned off, which disables them).
        bool explicitlyEnabled = false;
    };

    /// Parse the TINYCODER_SPEC* environment variables into a DraftConfig.
    /// When `defaults` is non-null, its values are used for any knob the
    /// environment does not override (so API callers keep control unless a
    /// test env var is explicitly set).
    DraftConfig draftConfigFromEnv(const DraftConfig *defaults = nullptr);

    /// Resolved backend flags for one generation. Kept pure so the generation
    /// loop and the benchmark use the same fallback policy.
    struct DraftSelection {
        bool specOn = false;
        bool useDflash = false;
        bool useMtp = false;
        bool allowNgram = false;
    };

    /// Resolve the backend flags from the config and the capabilities that are
    /// actually available. Auto prefers DFlash (with N-gram fallback); an
    /// explicit DFlash request with no DFlash is off rather than silently
    /// switching drafters.
    DraftSelection selectDraftBackend(const DraftConfig &cfg,
                                      bool speculativeSupported,
                                      bool speculativeDefaultEnabled,
                                      bool dflashAvailable,
                                      bool mtpAvailable);

    /// Number of target rows committed after a verification step. A stopped
    /// (EOG/callback) or rejected step commits the anchor plus accepted drafts;
    /// the all-accepted step also commits the bonus row.
    size_t committedRowsAfterVerify(bool rejected, bool stopped,
                                    size_t accepted, size_t drafts);

    /// Propose up to maxDraft tokens that follow the current history.
    ///
    /// Looks for the most recent earlier occurrence of the current token
    /// suffix — longest suffix n-gram first (between minMatch and maxMatch
    /// tokens) — and returns the tokens that followed that occurrence.  Returns
    /// an empty vector when no suffix of at least minMatch tokens occurred
    /// earlier in the history (the caller then performs a normal single-token
    /// step, so there is no speculative overhead beyond the lookup).
    std::vector<int32_t> ngramDraft(const std::vector<int32_t> &history,
                                    uint32_t maxDraft, uint32_t minMatch,
                                    uint32_t maxMatch);

}// namespace tinycoder::spec
