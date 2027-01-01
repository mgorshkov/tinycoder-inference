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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "SpeculativeDecode.hpp"

namespace tinycoder {

    /// @brief Supported model architecture identifiers (from GGUF
    /// `general.architecture`).
    static constexpr const char *ARCH_QWEN2 = "qwen2";
    // Dense Qwen3 (NVIDIA Nemotron-Cascade-14B-Thinking): the qwen2 graph plus
    // a per-head RMSNorm on Q and K before RoPE (`attn_q_norm`/`attn_k_norm`)
    // and no Q/K/V biases.  `general.architecture = qwen3`.
    static constexpr const char *ARCH_QWEN3 = "qwen3";
    static constexpr const char *ARCH_GEMMA4 = "gemma4";
    static constexpr const char *ARCH_QWEN35MOE = "qwen35moe";
    static constexpr const char *ARCH_QWEN35 = "qwen35";
    // Inkling-2-Mini looped MoE.  Two on-disk layouts exist for the same
    // tensors: the llama.cpp mainline `inkling2_loop` layout (24 physical
    // blocks, loop.start/end/count, per-layer loop_msg_query) and the Unsloth
    // expanded layout (`inkling2`, block_count = 48 logical cache slots, only
    // 24 physical block tensors, loop.core_start/core_end, global
    // loop_res_query / loop_kv_res_query rows).  Both are accepted.
    static constexpr const char *ARCH_INKLING2 = "inkling2";
    static constexpr const char *ARCH_INKLING2_LOOP = "inkling2_loop";
    // DeepSeek-V2 style MLA attention (GigaChat3.1): recognised so the loader
    // can name what is missing instead of reporting an unknown architecture.
    static constexpr const char *ARCH_DEEPSEEK2 = "deepseek2";
    // GLM-5.3-Flash: 45 text blocks, 34 KDA linear-attention + 11 MLA/sparse-
    // attention blocks, mHC hyper-connections and a 288-expert MoE.  The GGUF
    // `general.architecture` is "glm5-next".  Loaded and validated today; the
    // forward pass is the next milestone, so it deliberately stays out of
    // isSupportedArchitecture() until that lands.
    static constexpr const char *ARCH_GLM5_NEXT = "glm5-next";
    // Qwen4-35B-A3B (`general.architecture = "qwen4exp"`): 41 blocks of which
    // 31 are gated-delta-net recurrent blocks and 10 (plus the MTP block) are
    // full attention with a QSA compressed/pooled key cache; every block is a
    // 256-expert MoE (top-8) with a shared expert, the residual stream is four
    // hyper-connection streams mixed through a 256-wide low rank, and block 1
    // carries the per-layer n-gram embedding (PLE) tables.  Recognised from the
    // start so the loader can bind and validate the checkpoint while the
    // forward pass is implemented; see docs/specs/2026-12-11-qwen4-35b-a3b.md.
    static constexpr const char *ARCH_QWEN4EXP = "qwen4exp";
    // Muse-Glimmer-1.5-30B-INT4 (`general.architecture = "muse-glimmer"`):
    // 52 dense blocks in a 3-local + 1-global pattern, 32 Q heads / 2 KV
    // heads, head_dim 128, hidden 6656, FFN 19968.  Local blocks use RoPE
    // (theta 500k) and a 2048-token window; global blocks are NoPE.  Attention
    // has an output gate and the head applies an output multiplier plus a
    // tanh softcap.  The first milestone is text-only, single card, 2048
    // context (the local window, so full attention is exact there).
    static constexpr const char *ARCH_MUSE_GLIMMER = "muse-glimmer";
    // NVIDIA-Nemotron-Labs Dory2.0-4B (`general.architecture = "dory2"`):
    // 52 physical blocks in a per-block pattern of gated-delta-product mixer
    // ('M'), MLP ('-') and full-attention ('*') blocks.  Blocks [0, nInput)
    // run once, the next nRecurrent blocks are re-run loopCount times with
    // shared weights, and the trailing blocks run once; the loop carries
    // conditioning vectors and an nGPT-style state blend.
    static constexpr const char *ARCH_DORY2 = "dory2";

    /// @brief Check if an architecture string is supported.
    inline bool isSupportedArchitecture(const std::string &arch) {
        return arch == ARCH_QWEN2 ||
               arch == ARCH_QWEN3 ||
               arch == ARCH_GEMMA4 ||
               arch == ARCH_QWEN35MOE ||
               arch == ARCH_QWEN35 ||
               arch == ARCH_INKLING2 ||
               arch == ARCH_INKLING2_LOOP ||
               arch == ARCH_DEEPSEEK2 ||
               // Recognised so Model::load can name the tool path instead of
               // reporting an unknown architecture; the Model forward is not
               // implemented yet (see MODELS.md, `glm5-next`).
               arch == ARCH_GLM5_NEXT ||
               // Loader first: binds and validates the checkpoint; the forward
               // pass is the next milestone (see the design doc).
               arch == ARCH_QWEN4EXP ||
               arch == ARCH_MUSE_GLIMMER ||
               arch == ARCH_DORY2;
    }

    /// @brief Check if a model name is in the supported list.
    inline bool isSupportedModel(const std::string &name) {
        // Qwen2 models
        if (name == "Qwen2.5 Coder 0.5B" ||
            name == "Qwen2.5 Coder 1.5B" ||
            name == "Qwen2.5 Coder 1.5B Instruct" ||
            name == "Qwen2.5 Coder 1.5B Instruct GGUF" ||
            name == "Qwen2.5 Coder 7B Instruct")
            return true;
        // Gemma4 models
        if (name == "Gemma4 Coding Merged Fp16" ||
            name == "Gemma-4 26B-A4B IT (smart Q4_0, QAT-lossless)")
            return true;
        // Qwen35MoE models
        if (name == "Safetensors" ||
            name == "Qwen3.6 35B A3B Claude 4.7 Opus Reasoning Distilled" ||
            name == "Qwen3.6-35B-A3B")
            return true;
        // Qwen35 (dense) models — Qwen3.8 series and the Ornith-1.5 dense
        // GDN hybrid (Ornith-1.5-9B, GGUF general.architecture = "qwen35").
        if (name == "Qwen3.8-27B" ||
            name == "Qwen3.8-27B-UD" ||
            name == "Ornith 1.5 9B")
            return true;
        // Qwen4-35B-A3B (qwen4exp, Unsloth UD-IQ4_XS).  The name is only a
        // load-time warning: listing it removes the misleading "not in known
        // list" line from every reporter run.
        if (name == "Qwen4-35B-A3B" ||
            name == "Qwen4-35B-A3B-UD" ||
            name.find("Qwen4-35B-A3B") != std::string::npos)
            return true;
        // Inkling-2-Mini (looped MoE)
        if (name == "Inkling-2-Mini" ||
            name == "Inkling 2 Mini" ||
            name.find("Inkling") != std::string::npos)
            return true;
        // Muse-Glimmer-1.5-30B (official INT4 / Q4_K GGUF)
        if (name == "Muse-Glimmer-1.5-30B" ||
            name == "Muse-Glimmer-1.5-30B-INT4" ||
            name.find("Muse-Glimmer") != std::string::npos)
            return true;
        // NVIDIA-Nemotron-Labs Dory2.0-4B (looped GDP hybrid)
        if (name == "Dory2.0-4B" ||
            name.find("Dory") != std::string::npos)
            return true;
        // NVIDIA Nemotron-Cascade-14B-Thinking (dense Qwen3); the GGUF
        // general.name is "Nemotron Cascade 14B Thinking".
        if (name.find("Nemotron-Cascade") != std::string::npos ||
            name.find("Nemotron Cascade") != std::string::npos)
            return true;
        return false;
    }

    struct ModelConfig {
        std::string modelPath;    ///< Path to the GGUF file
        std::string tokenizerPath;///< Path to the tokenizer (optional, can be
                                  ///< embedded in GGUF)
        std::string architecture; ///< Model architecture (e.g., "qwen2", "gemma4", "qwen35moe")
        std::string modelName;    ///< Model name (e.g., "Qwen2.5 Coder 1.5B")
        std::string chatTemplate; ///< Jinja chat template from GGUF metadata (tokenizer.chat_template)

        // Architecture parameters (from model metadata)
        uint32_t vocabSize = 151936;     // Qwen2.5-Coder tokenizer vocab size
        uint32_t hiddenSize = 1536;      // 0.5B: 1024, 1.5B: 1536, 7B: 3584
        uint32_t intermediateSize = 8960;// 0.5B: 4096, 1.5B: 8960, 7B: 18944
        uint32_t numLayers = 28;         // 0.5B: 24, 1.5B: 28, 7B: 28
        uint32_t numAttentionHeads = 12; // 0.5B: 16, 1.5B: 12, 7B: 28
        uint32_t numKVHeads = 2;         // 0.5B: 4, 1.5B: 2, 7B: 4 (GQA)
        /// Context window.  0 = auto: Model::load grants 2048 (today's
        /// default) unless memory cannot hold it, and reports the
        /// memory-derived maximum.  Set it with Model::setContextLength
        /// before load, or it arrives through tc_engine_load's max_seq_len.
        uint32_t maxSeqLen = 0;
        float ropeTheta = 1000000.0f;
        // Gemma4 declares a second base for its sliding-window blocks
        // (rope.freq_base_swa).  Using one base for both makes the 35 SWA
        // blocks rotate at the wrong frequencies -- the whole model is then
        // correct except for the answer.
        float ropeThetaSwa = 0.0f;
        float ropeThetaForLayer(uint32_t layer) const {
            if (ropeThetaSwa <= 0.0f) return ropeTheta;
            const bool swa = layer < swaPattern.size() && swaPattern[layer];
            return swa ? ropeThetaSwa : ropeTheta;
        }
        uint32_t headDim = 128;// hiddenSize / numAttentionHeads

        // Gemma4-specific parameters
        float finalLogitSoftcapping = 0.0f;// 0 = disabled
        // Head pre-scale before the softcap (Muse-Glimmer writes it as
        // `logit_scale`: logits = cap * tanh(logit_scale * raw / cap)).
        // 1.0 = no pre-scale.
        float outputMultiplier = 1.0f;
        // Epsilon of the post-attention / post-FFN sandwich norms.  0 = use
        // the pre-norm epsilon.  Muse-Glimmer uses 1e-8 for the post norms and
        // 1e-5 for the pre norms.
        float postNormEpsilon = 0.0f;
        // Muse-Glimmer: a local (sliding) block carries RoPE; a global block is
        // NoPE.  swaPattern is true for the local blocks.
        bool museRopeForLayer(uint32_t layer) const {
            return layer < swaPattern.size() ? swaPattern[layer] : true;
        }
        uint32_t expertCount = 0;// 0 = dense (non-MoE)
        // DeepSeek router activation: 0 unset, 1 softmax, 2 sigmoid.  GigaChat3.1
        // declares expert_gating_func = 2; using softmax made the selected
        // weights far too peaked (top weight 0.96 against the reference's ~0.75).
        uint32_t expertGatingFunc = 0;
        uint32_t expertUsedCount = 0;        // top-k experts per token
        uint32_t expertFeedForwardLength = 0;// per-expert FFN size
        uint32_t ropeDimensionCount = 0;     // 0 = use headDim

        // Qwen35MoE-specific parameters
        uint32_t fullAttentionInterval = 0;// 0 = all layers use attention
        uint32_t ssmInnerSize = 0;
        uint32_t ssmStateSize = 0;
        uint32_t ssmConvKernel = 0;
        uint32_t ssmGroupCount = 0;
        uint32_t ssmTimeStepRank = 0;
        uint32_t expertSharedFeedForwardLength = 0;
        // Gemma4 shared-KV: blocks at or after this index read another block's
        // K/V instead of computing their own (Nemotron-3.5-Bolt: 18), and the
        // per-block full/SWA pattern selects which source they read.
        uint32_t nLayerKvFromStart = 0;
        std::vector<bool> swaPattern;
        // Gemma4 variants can give SWA blocks a narrower head than full blocks
        // (Nemotron-3.5-Bolt: 512 full, 256 SWA).  Zero means "same as headDim".
        uint32_t attentionKeyLengthSwa = 0;
        // DeepSeek-V2 MLA: per-head latent width and the low-rank KV dimension.
        uint32_t attentionKeyLengthMla = 0;
        uint32_t kvLoraRank = 0;
        uint32_t attentionValueLengthSwa = 0;
        uint32_t headDimForLayer(uint32_t layer) const {
            if (attentionKeyLengthSwa == 0 || attentionKeyLength == 0)
                return headDim;
            const bool swa = layer < swaPattern.size() && swaPattern[layer];
            return swa ? attentionKeyLengthSwa : attentionKeyLength;
        }
        uint32_t nextnPredictLayers = 0;

        // Qwen35 (dense) specific parameters
        // (ropeDimensionCount is declared above in the Gemma4 group and reused
        //  here as n_rot — number of rotated dims per head, 0 = use headDim)
        uint32_t attentionKeyLength = 0;                 // 0 = derived from headDim (full-attn heads)
        uint32_t attentionValueLength = 0;               // 0 = derived from headDim
        uint32_t ropeDimensionSections[4] = {0, 0, 0, 0};// MRoPE sections (t,h,w,e)

        // ---- Inkling-2-Mini (looped MoE) ----
        // numLayers is always the number of PHYSICAL blocks (24).  The loop
        // re-runs blocks [loopStart, loopEnd) loopCount times; every pass owns
        // its own KV cache and short-convolution state, so the cache has
        // numKvSlots rows = physical + (loopCount-1)*(loopEnd-loopStart).
        uint32_t numPhysicalLayers = 0;// 0 = same as numLayers
        uint32_t numKvSlots = 0;       // 0 = same as numLayers
        uint32_t loopStart = 0;
        uint32_t loopEnd = 0;
        uint32_t loopCount = 0;///< Inkling `<arch>.loop.count` / Dory `<arch>.num_loops`
        uint32_t loopGateRank = 0;
        uint32_t attnResBlockSize = 0;            // depth-attention block size (6)
        uint32_t relativeLength = 0;              // learned relative-bias features (16)
        uint32_t relativeExtent = 0;              // max relative distance (1024)
        uint32_t shortconvLCache = 0;             // causal depthwise conv taps (4)
        uint32_t slidingWindow = 0;               // SWA window (1024)
        uint32_t vocabSizeUnpadded = 0;           // LM head rows actually used (200058)
        std::vector<uint8_t> slidingWindowPattern;// per physical layer; empty = all full
        float qkClip = 0.0f;                      // per-head L2 clip threshold (22.627)
        float relativeClip = 0.0f;                // relative-bias feature clip (8.0)
        float logScaleFloor = 0.0f;               // log-scaled positions floor (8192)
        float logScaleAlpha = 0.0f;               // log-scaled positions alpha (0.1)
        float situBeta = 0.0f;                    // SITU gate beta (4.0)
        float situLinearBeta = 0.0f;              // SITU up beta (25.0)
        float expertWeightsScale = 0.0f;          // router weight scale after norm (8.0)
        bool inklingExpandedLayout = false;       // Unsloth 48-slot layout

        // ---- NVIDIA-Nemotron-Labs Dory2.0-4B (dory2) ----
        // numLayers stays the number of PHYSICAL blocks (52).  The graph runs
        // nInputLayers blocks, loopCount passes over nRecurrentLayers shared
        // blocks, then nOutputLayers blocks; layerPattern has one character per
        // physical block ('M' gated delta product, '*' full attention, '-' MLP).
        uint32_t nInputLayers = 0;
        uint32_t nRecurrentLayers = 0;
        uint32_t nOutputLayers = 0;
        std::string layerPattern;
        uint32_t loopCondHiddenSize = 0; // loop_conditioning.hidden_size (256)
        uint32_t loopCondMaxLoops = 0;   // loop_conditioning.max_loops (4)
        uint32_t loopAdapterRank = 0;    // per-block adapter rank (256, 0 = none)
        bool loopInputMixing = false;    // loop_input_mixing
        uint32_t ssmHouseholderCount = 0;// gated delta product householders (3)
        bool doryLastLoopKv = false;     // recurrent_kv_cache_mode == last_loop
        bool doryKvModeValid = true;     // false when the mode string is unknown
        // loopCount itself is declared with the Inkling fields above; both
        // architectures read `<arch>.num_loops` into it.

        /// @brief Whether the physical block is inside the repeated band.
        bool doryIsRecurrentBlock(uint32_t p) const {
            return p >= nInputLayers && p < nInputLayers + nRecurrentLayers;
        }
        /// @brief Number of virtual (executed) layers: input + loops*recurrent
        /// + output.  124 for the shipped checkpoint at four loops.
        uint32_t doryVirtualLayerCount() const {
            return nInputLayers + nRecurrentLayers * loopCount + nOutputLayers;
        }
        /// @brief Physical block behind a virtual layer index.
        uint32_t doryPhysicalLayer(uint32_t il) const {
            if (il < nInputLayers) return il;
            const uint32_t recEnd = nInputLayers + nRecurrentLayers * loopCount;
            if (il < recEnd) {
                return nInputLayers + (il - nInputLayers) % nRecurrentLayers;
            }
            return nInputLayers + nRecurrentLayers +
                   (il - recEnd);
        }
        /// @brief Loop-conditioning index a virtual layer reads, or -1 for the
        /// input band (which carries no conditioning).  The output band uses the
        /// final loop's condition.
        int32_t doryLoopCondition(uint32_t il) const {
            if (il < nInputLayers) return -1;
            const uint32_t recEnd = nInputLayers + nRecurrentLayers * loopCount;
            if (il < recEnd) {
                return static_cast<int32_t>((il - nInputLayers) / nRecurrentLayers);
            }
            return static_cast<int32_t>(loopCount ? loopCount - 1 : 0);
        }
        /// @brief Mixer kind of a virtual layer ('M', '*' or '-').
        char doryLayerKind(uint32_t il) const {
            const uint32_t p = doryPhysicalLayer(il);
            return p < layerPattern.size() ? layerPattern[p] : '-';
        }
        /// @brief K/V slot of a virtual attention layer.  With per_loop every
        /// virtual attention occurrence has its own slot; with last_loop the
        /// recurrent band's occurrences share the physical block's slot.
        uint32_t doryAttentionSlot(uint32_t il) const {
            uint32_t slot = 0;
            const uint32_t n = doryVirtualLayerCount();
            const uint32_t last = il < n ? il : n;
            for (uint32_t i = 0; i <= last && i < n; ++i) {
                const uint32_t p = doryPhysicalLayer(i);
                if (p >= layerPattern.size() || layerPattern[p] != '*') continue;
                if (doryLastLoopKv && doryIsRecurrentBlock(p)) {
                    bool first = true;
                    for (uint32_t j = 0; j < i; ++j) {
                        if (doryPhysicalLayer(j) == p) {
                            first = false;
                            break;
                        }
                    }
                    if (first) ++slot;
                } else {
                    ++slot;
                }
                if (i == il) return slot ? slot - 1 : 0;
            }
            return slot ? slot - 1 : 0;
        }
        uint32_t doryAttentionSlotCount() const {
            const uint32_t n = doryVirtualLayerCount();
            uint32_t slot = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t p = doryPhysicalLayer(i);
                if (p >= layerPattern.size() || layerPattern[p] != '*') continue;
                if (doryLastLoopKv && doryIsRecurrentBlock(p)) {
                    bool first = true;
                    for (uint32_t j = 0; j < i; ++j) {
                        if (doryPhysicalLayer(j) == p) {
                            first = false;
                            break;
                        }
                    }
                    if (first) ++slot;
                } else {
                    ++slot;
                }
            }
            return slot;
        }
        /// @brief Recurrent-state slot of a virtual gated-delta-product layer.
        /// Every virtual occurrence keeps its own state, regardless of the K/V
        /// cache mode.
        uint32_t doryGdpSlot(uint32_t il) const {
            uint32_t slot = 0;
            const uint32_t n = doryVirtualLayerCount();
            const uint32_t last = il < n ? il : n;
            for (uint32_t i = 0; i <= last && i < n; ++i) {
                const uint32_t p = doryPhysicalLayer(i);
                if (p < layerPattern.size() && layerPattern[p] == 'M') {
                    if (i == il) return slot;
                    ++slot;
                }
            }
            return slot;
        }
        uint32_t doryGdpSlotCount() const {
            const uint32_t n = doryVirtualLayerCount();
            uint32_t slot = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t p = doryPhysicalLayer(i);
                if (p < layerPattern.size() && layerPattern[p] == 'M') ++slot;
            }
            return slot;
        }

        // ---- GLM-5.3-Flash (glm5-next) ----
        // The GGUF head_count_kv is a per-block array: 0 marks a KDA linear-
        // attention block, 1 marks an MLA + sparse-attention block.  The text
        // decoder is blocks [0, numLayers - nextnPredictLayers); block 45 is
        // the MTP head and is not executed for plain generation.
        std::vector<uint8_t> glmKvHeads;
        uint32_t qLoraRank = 0;              // 1536
        uint32_t attentionValueLengthMla = 0;// 256
        uint32_t kdaHeadDim = 0;             // 128
        float kdaGateLowerBound = 0.0f;      // -5.0
        uint32_t indexerHeadCount = 0;       // 32
        uint32_t indexerKeyLength = 0;       // 128
        uint32_t indexerTopK = 0;            // 2048
        uint32_t indexerKpool = 0;           // 4
        float layerNormEpsilon = 1e-5f;      // attention.layer_norm_epsilon (indexer key norm)
        uint32_t hcCount = 0;                // 4 residual streams
        uint32_t hcSinkhornIters = 0;        // 20
        float hcEpsilon = 0.0f;              // 1e-6
        uint32_t leadingDenseBlocks = 0;     // 3
        uint32_t expertSharedCount = 0;      // 1
        bool expertWeightsNorm = false;      // true (norm_topk_prob)
        std::vector<float> swigluClampExp;   // per block, 10.0
        std::vector<float> swigluClampShexp; // per block, 10.0

        // ---- Qwen4-35B-A3B (qwen4exp) ----
        // The recurrent/attention split is stored explicitly by the converter
        // as a per-block BOOL array (`attention.recurrent_layers`), not derived
        // from an interval: 31 recurrent blocks and 10 full-attention ones,
        // with block 40 (the MTP head) always full attention.
        std::vector<uint8_t> qwen4RecurrentLayers;
        // QSA compressed attention: per-block pool ratio for the key/value
        // stream (0 = no compression, 4 = one pooled key per four tokens).
        std::vector<uint32_t> qwen4CompressRatios;
        // Hyper-connection residual streams: the hidden state between blocks is
        // `hcCount` parallel streams of `hiddenSize`, mixed through a low-rank
        // (`hcLowRank`) projection at each block boundary.
        uint32_t hcLowRank = 0;// 256
        // Per-layer embedding (PLE) tables: an n-gram hash table per (block,
        // head) with a short convolution, injected into the PLE block's input.
        uint32_t perLayerInputDim = 0;            // embedding_length_per_layer_input, 128
        uint32_t pleLayer = 0;                    // ple.layers[0], 1
        uint32_t pleNgramSize = 0;                // 3
        uint32_t pleHeadsPerNgram = 0;            // 8
        uint32_t pleConvKernel = 0;               // 4
        uint32_t pleEosTokenId = 0;               // 248044
        uint32_t pleImageTokenId = 0;             // 248056
        std::vector<uint64_t> pleLayerMultipliers;// raw converter values (UINT64)
        std::vector<uint32_t> pleHeadOffsets;
        std::vector<uint32_t> pleHeadVocabSizes;

        /// @brief Whether a qwen4exp block is a gated-delta-net recurrent block.
        /// The MTP block is always full attention.  Falls back to the
        /// `full_attention_interval` rule when the converter did not store the
        /// explicit mask.
        bool qwen4Recurrent(uint32_t layer) const {
            if (layer >= numLayers) return false;
            if (layer + 1 == numLayers) return false;// MTP block
            if (!qwen4RecurrentLayers.empty() &&
                layer < qwen4RecurrentLayers.size()) {
                return qwen4RecurrentLayers[layer] != 0;
            }
            const uint32_t interval =
                    fullAttentionInterval > 0 ? fullAttentionInterval : 4;
            return (layer + 1) % interval != 0;
        }


        // ---- Gated-delta-net q/k -> value-head pairing order ----
        // The gated delta net has nKHeads (ssmGroupCount) key/query heads and
        // nVHeads (ssmTimeStepRank) value heads, nVHeads a multiple of nKHeads;
        // every value head reads one key head.  Two on-disk layouts disagree
        // about WHICH:
        //   grouped (HF / exllamav3 / Prism): value head hv reads key head
        //     hv / (nVHeads / nKHeads)   -- `repeat_interleave`.
        //   tiled (llama.cpp GGUF converter — `_reorder_v_heads` in
        //     conversion/qwen.py): the converter permutes every V-side tensor
        //     (v, z, alpha, beta, A_log, dt_bias, out_proj rows) into tiled
        //     order so a plain broadcast suffices, and value head hv then reads
        //     key head hv % nKHeads.
        // Picking the wrong one pairs 30 of 32 heads with the wrong value head
        // on Ornith-1.5-9B (measured: layer-0 branch output 23 % low, logits 2x
        // flat, generation becomes token salad inside <think>).
        bool gdnVHeadsTiled = false;

        // ---- Prism Hadamard-fold (Ternary-Bonsai-2-27B PQ2_0) ----
        // When prismFold is set, the model's linear weights were stored folded
        // with a per-input-dimension normalized Walsh-Hadamard rotation (plus an
        // optional sign flip), and the activation fed to every folded matmul
        // must be transformed the same way; the token embedding table is stored
        // latent and restored with the inverse transform. See
        // include/PrismHadamard.hpp and GGUFLoader::PrismMetadata.
        bool prismFold = false;       // prism.hadamard.version present
        uint32_t prismBlockSize = 0;  // Hadamard block size (1024)
        bool prismGdnVGrouped = false;// ssm_out needs the tiled→grouped perm

        // Runtime
        // CPU worker threads for this model's own pool; 0 = auto (inherit the
        // already-initialized process pool, else all logical CPUs). Set by the
        // loader/frontend (tc_engine_load) and by bench --threads.
        uint32_t nThreads = 0;

        /// @brief Estimate total memory needed to load this model.
        /// @param contextTokens Token window to charge the K/V cache for; 0
        ///        means "auto", the 2048 default.  This must be the window the
        ///        engine will grant, not `maxSeqLen`: that field is the
        ///        checkpoint's *advertised* limit (1,048,576 tokens for
        ///        Inkling-2-Mini), and charging the cache at that size reported
        ///        a 197 GB estimate for a model loaded with 2048.
        /// @return Estimated memory in bytes
        uint64_t estimatedMemoryBytes(uint32_t contextTokens = 2048) const {
            // Quantized weights: use a rough estimate based on hidden size and layers
            // For a typical transformer: ~2 * hiddenSize * intermediateSize * numLayers * bytes_per_weight
            // This is a rough estimate; actual size depends on quantization type
            uint64_t weightBytes = 700ULL * 1024 * 1024;// ~700 MB default

            // Token embeddings
            uint64_t numEmbedElements = static_cast<uint64_t>(vocabSize) * hiddenSize;
            uint64_t numEmbedBlocks = (numEmbedElements + 255) / 256;
            uint64_t embedBytes = numEmbedBlocks * 170;

            // KV cache (F32) for the granted window, capped by what the
            // checkpoint can serve.
            uint64_t seqLen = contextTokens ? contextTokens : 2048u;
            if (maxSeqLen != 0) seqLen = std::min<uint64_t>(seqLen, maxSeqLen);
            uint64_t kvCacheBytes = static_cast<uint64_t>(numLayers) * seqLen *
                                    numKVHeads * headDim * sizeof(float) * 2;

            // Norms (F32)
            uint64_t normBytes =
                    (static_cast<uint64_t>(numLayers) + 1) * hiddenSize * sizeof(float);

            // Activations (F32, temporary buffers during forward pass)
            uint64_t activationBytes =
                    static_cast<uint64_t>(hiddenSize) * sizeof(float) * 20;

            return weightBytes + embedBytes + kvCacheBytes + normBytes +
                   activationBytes;
        }
    };

    /// @brief Inference parameters for text generation.
    struct InferenceParams {
        int32_t maxTokens = 2048;  // Max tokens to generate
        float temperature = 0.7f;  // Sampling temperature
        float topP = 0.9f;         // Nucleus sampling threshold
        float topK = 40.0f;        // Top-K sampling
        float repeatPenalty = 1.1f;// Repetition penalty
        int32_t repeatLastN = 64;  // Number of tokens to consider for penalty
        float presencePenalty = 0.0f;
        float frequencyPenalty = 0.0f;
        uint32_t seed = 0;// 0 = random
        // Speculative decoding configuration (engine/bridge API).  The
        // TINYCODER_SPEC* environment variables, when set, override these for
        // A/B testing.
        spec::DraftConfig speculative;
    };

}// namespace tinycoder
