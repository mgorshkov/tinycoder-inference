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

#include <cstdint>
#include <vector>

namespace tinycoder::spec {

    /// Speculative decoding parameters.  Read from the environment by
    /// draftConfigFromEnv() so a run can be A/B'd without recompiling:
    ///   TINYCODER_SPEC=0          disable (default: enabled)
    ///   TINYCODER_SPEC_K=N        max draft tokens per step (default 6)
    ///   TINYCODER_SPEC_MIN_N=N    shortest suffix n-gram (default 3)
    ///   TINYCODER_SPEC_MAX_N=N    longest suffix n-gram (default 5)
    struct DraftConfig {
        bool enabled = true;
        uint32_t maxDraft = 6;
        uint32_t minMatch = 3;
        uint32_t maxMatch = 5;
    };

    /// Parse the TINYCODER_SPEC* environment variables into a DraftConfig.
    DraftConfig draftConfigFromEnv();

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
