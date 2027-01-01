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

#include "Tokenizer.hpp"
#include "SafetensorsReader.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <regex>
#include <sstream>

namespace tinycoder {

    // Qwen2 pre-tokenization regex pattern
    // Qwen2 uses a modified GPT-2 pattern where underscores are kept
    // attached to the following word (e.g., "_start" stays as one token).
    // Uses POSIX character classes [[:alpha:]] and [[:digit:]] instead of
    // Unicode \p{L} and \p{N} because GCC's std::regex doesn't support
    // Unicode character classes.
    // The key difference from GPT-2: underscore (_) is treated as part of
    // a word (included in the alpha class via [[:alpha:]_]).
    static const std::string QWEN2_PATTERN =
            R"('s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]_]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]_]+|\s+(?!\S)|\s+)";

    // Gemma4 pre-tokenization regex pattern (SentencePiece-style)
    // Gemma4 uses a SentencePiece tokenizer with the standard unigram pattern.
    // The pattern is similar to GPT-2 but without the underscore-in-word behavior.
    static const std::string GEMMA4_PATTERN =
            R"('s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]]+|\s+(?!\S)|\s+)";

    // Mistral/Pixtral pre-tokenization (tokenizer.ggml.pre = "pixtral", the Dory2
    // checkpoint's BPE): digits group in threes and a single leading non-word
    // character joins the following word, unlike the Gemma4 pattern.  On
    // ordinary prose the two agree, but a digit run tokenizes differently --
    // "2048" is one token under Pixtral and three under Gemma4 -- which changes
    // the prompt the model sees.
    static const std::string PIXTRAL_PATTERN =
            R"([^\r\n[:alpha:][:digit:]]?[[:alpha:]]+|[[:digit:]]{1,3}| ?[^\s[:alpha:][:digit:]]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

    void Tokenizer::configureForArchitecture(const std::string &architecture) {
        dory2Specials_ = (architecture == "dory2");
        qwen3ThinkSpecials_ = (architecture == "qwen3");
        if (architecture == "gemma4") {
            // Gemma4 uses SentencePiece tokenizer
            // BOS=2 (<bos>), EOS=1 (<eos>), PAD=0 (<pad>)
            bosTokenId_ = 2;
            eosTokenId_ = 1;
            padTokenId_ = 0;
            imStartId_ = -1;// Not used for Gemma4
            imEndId_ = -1;  // Not used for Gemma4
            pretokenizeRegex_ = GEMMA4_PATTERN;
            usesSentencePieceMarker_ = true;

            // Gemma4 special tokens for encode()
            specialTokenTexts_ = {
                    {"<bos>", 2},
                    {"<eos>", 1},
                    {"<pad>", 0},
                    {"<unk>", 3},
            };
        } else if (architecture == "muse-glimmer") {
            // GPT-2 / Llama-4 BPE: plain GPT-2 pre-tokenization (underscore is
            // not part of the alpha class).  The real ids come from the GGUF
            // metadata or tokenizer.json; these are only pre-load placeholders.
            bosTokenId_ = -1;
            eosTokenId_ = -1;
            padTokenId_ = -1;
            imStartId_ = -1;
            imEndId_ = -1;
            pretokenizeRegex_ = GEMMA4_PATTERN;
            specialTokenTexts_.clear();
        } else if (architecture == "qwen35moe" ||
                   architecture == "qwen35" ||
                   architecture == "qwen3" ||
                   architecture == "dory2") {
            // Qwen35MoE / Qwen35 (Qwen3.8 dense) use tiktoken-style BPE.
            // WARNING: Qwen3.8-family GGUFs store the special tokens at the END
            // of the vocabulary (e.g. Qwen3.8-27B-UD: <|endoftext|>=248044,
            // <|im_start|>=248045, <|im_end|>=248046, pad=248055), NOT at the
            // Qwen2-era IDs 151643/151644/151645. Hardcoding the Qwen2 IDs here
            // makes every <|im_start|>/<|im_end|> in a chat prompt encode to
            // byte-garbage tokens. The authoritative IDs are therefore looked up
            // from the ACTUAL vocabulary strings after loadFromGGUF populates it
            // (see loadFromGGUF); the values here are only pre-GGUF placeholders.
            bosTokenId_ = -1;
            eosTokenId_ = -1;
            padTokenId_ = -1;
            imStartId_ = -1;// <|im_start|> (resolved from vocab)
            imEndId_ = -1;  // <|im_end|>   (resolved from vocab)
            pretokenizeRegex_ = QWEN2_PATTERN;

            // Intentionally EMPTY: specialTokenTexts_ is derived from the real
            // vocabulary (reverseVocab_) in loadFromGGUF, so <|im_start|> maps to
            // whatever ID this GGUF actually uses (248045 for Qwen3.8-27B-UD).
            specialTokenTexts_.clear();
        } else {
            // Qwen2 default (tiktoken-style BPE)
            bosTokenId_ = 151643;
            eosTokenId_ = 151643;
            padTokenId_ = 151643;
            imStartId_ = 151644;
            imEndId_ = 151645;
            pretokenizeRegex_ = QWEN2_PATTERN;

            // Qwen2 special tokens for encode()
            specialTokenTexts_ = {
                    {"<|endoftext|>", 151643},
                    {"<|im_start|>", 151644},
                    {"<|im_end|>", 151645},
                    {"<|fim_prefix|>", 151659},
                    {"<|fim_middle|>", 151660},
                    {"<|fim_suffix|>", 151661},
                    {"<|repo_name|>", 151662},
                    {"<|file_sep|>", 151663},
                    {"<|im_extra_id_0|>", 151664},
            };
        }

        // Update special tokens set
        specialTokens_.clear();
        specialTokens_.insert(bosTokenId_);
        specialTokens_.insert(eosTokenId_);
        specialTokens_.insert(padTokenId_);
        if (imStartId_ >= 0) specialTokens_.insert(imStartId_);
        if (imEndId_ >= 0) specialTokens_.insert(imEndId_);
    }

    bool Tokenizer::loadFromGGUF(const std::string &ggufPath) {
        // Load tokenizer data embedded in the GGUF file.
        // Supports both tiktoken-style (Qwen2, Qwen35MoE) and
        // SentencePiece-style (Gemma4) tokenizers.
        //
        // Tiktoken-style stores:
        // - tokenizer.model: "gpt2"
        // - tokenizer.tokens: array of token strings
        // - tokenizer.scores: array of token scores (log probabilities)
        // - tokenizer.merges: NOT present in tiktoken-style tokenizers
        //
        // SentencePiece-style stores:
        // - tokenizer.model: "gemma4" or "sentencepiece"
        // - tokenizer.tokens: array of token strings
        // - tokenizer.scores: array of token scores
        // - tokenizer.merges: array of merge strings
        //
        // Tiktoken does NOT use explicit merge strings. Instead, it uses
        // token scores for greedy BPE merging: adjacent tokens whose
        // concatenation exists in the vocabulary are merged in order of
        // highest score.

        std::ifstream file(ggufPath, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "[TinyCoder] Failed to open GGUF for tokenizer: " << ggufPath
                      << std::endl;
            return false;
        }

        // Read GGUF header to find metadata
        uint32_t magic;
        file.read(reinterpret_cast<char *>(&magic), sizeof(uint32_t));

        uint32_t version;
        file.read(reinterpret_cast<char *>(&version), sizeof(uint32_t));

        uint64_t tensorCount;
        file.read(reinterpret_cast<char *>(&tensorCount), sizeof(uint64_t));

        uint64_t metadataKVCount;
        file.read(reinterpret_cast<char *>(&metadataKVCount), sizeof(uint64_t));

        // Scan metadata for tokenizer data
        bool foundTokens = false;
        bool foundScores = false;
        bool foundMerges = false;
        std::vector<std::string> tokenStrings;
        std::vector<float> tokenScores;
        std::vector<std::string> mergeStrings;

        for (uint64_t i = 0; i < metadataKVCount; ++i) {
            // Read key
            uint64_t keyLen;
            file.read(reinterpret_cast<char *>(&keyLen), sizeof(uint64_t));
            std::string key(keyLen, '\0');
            file.read(key.data(), keyLen);

            // Read value type
            uint32_t valueType;
            file.read(reinterpret_cast<char *>(&valueType), sizeof(uint32_t));

            if (key == "tokenizer.ggml.tokens") {
                // Array of strings
                uint32_t arrayType;
                file.read(reinterpret_cast<char *>(&arrayType), sizeof(uint32_t));
                uint64_t arrayLen;
                file.read(reinterpret_cast<char *>(&arrayLen), sizeof(uint64_t));

                tokenStrings.reserve(arrayLen);
                for (uint64_t j = 0; j < arrayLen; ++j) {
                    uint64_t strLen;
                    file.read(reinterpret_cast<char *>(&strLen), sizeof(uint64_t));
                    std::string token(strLen, '\0');
                    file.read(token.data(), strLen);
                    tokenStrings.push_back(token);
                }
                foundTokens = true;
            } else if (key == "tokenizer.ggml.scores") {
                // Array of floats (log probabilities for tiktoken-style merging)
                uint32_t arrayType;
                file.read(reinterpret_cast<char *>(&arrayType), sizeof(uint32_t));
                uint64_t arrayLen;
                file.read(reinterpret_cast<char *>(&arrayLen), sizeof(uint64_t));

                tokenScores.reserve(arrayLen);
                for (uint64_t j = 0; j < arrayLen; ++j) {
                    float score;
                    file.read(reinterpret_cast<char *>(&score), sizeof(float));
                    tokenScores.push_back(score);
                }
                foundScores = true;
            } else if (key == "tokenizer.ggml.merges") {
                // SentencePiece-style tokenizers use explicit merge strings.
                // Tiktoken-style tokenizers don't use explicit merges.
                uint32_t arrayType;
                file.read(reinterpret_cast<char *>(&arrayType), sizeof(uint32_t));
                uint64_t arrayLen;
                file.read(reinterpret_cast<char *>(&arrayLen), sizeof(uint64_t));

                mergeStrings.reserve(arrayLen);
                for (uint64_t j = 0; j < arrayLen; ++j) {
                    uint64_t strLen;
                    file.read(reinterpret_cast<char *>(&strLen), sizeof(uint64_t));
                    std::string merge(strLen, '\0');
                    file.read(merge.data(), strLen);
                    mergeStrings.push_back(merge);
                }
                foundMerges = true;
            } else if (key == "tokenizer.ggml.model") {
                // String value
                uint64_t strLen;
                file.read(reinterpret_cast<char *>(&strLen), sizeof(uint64_t));
                std::string modelType(strLen, '\0');
                file.read(modelType.data(), strLen);
                // Expected: "gpt2" for BPE tokenizer, "gemma4" or "sentencepiece" for SentencePiece
            } else if (key == "tokenizer.ggml.pre") {
                // The pre-tokenizer this checkpoint was trained with.  It decides
                // how the text is split before BPE, and the wrong one changes the
                // token stream for every prompt: "gigachat" (GigaChat3.1) is the
                // plain GPT-2 pattern, where `_` is NOT part of a word, so
                // "_start" is "_" + "start".  The Qwen2 pattern (underscore in the
                // alpha class) produced 75 tokens for a prompt llama.cpp
                // tokenizes to 79, i.e. a different prompt.
                uint64_t strLen;
                file.read(reinterpret_cast<char *>(&strLen), sizeof(uint64_t));
                std::string pre(strLen, '\0');
                file.read(pre.data(), strLen);
                tokenizerPre_ = pre;
            } else if (key == "tokenizer.ggml.bos_token_id") {
                // Read BOS token ID (UINT32 or INT32 — different GGUF writers
                // use different scalar types for the same key)
                uint32_t bosId;
                file.read(reinterpret_cast<char *>(&bosId), sizeof(uint32_t));
                bosTokenId_ = static_cast<int32_t>(bosId);
            } else if (key == "tokenizer.ggml.eos_token_id") {
                // Read EOS token ID (UINT32 or INT32)
                uint32_t eosId;
                file.read(reinterpret_cast<char *>(&eosId), sizeof(uint32_t));
                eosTokenId_ = static_cast<int32_t>(eosId);
            } else if (key == "tokenizer.ggml.padding_token_id") {
                // Read PAD token ID (UINT32 or INT32)
                uint32_t padId;
                file.read(reinterpret_cast<char *>(&padId), sizeof(uint32_t));
                padTokenId_ = static_cast<int32_t>(padId);
            } else if (key == "tokenizer.ggml.token_type") {
                // Array of INT32 (or UINT32): per-token type classification.
                // type 3 = CONTROL special tokens (the authoritative EOG set,
                // e.g. <|endoftext|>/<|im_end|> in Qwen3.8 vocabs).
                uint32_t arrType;
                file.read(reinterpret_cast<char *>(&arrType), sizeof(uint32_t));
                uint64_t arrLen;
                file.read(reinterpret_cast<char *>(&arrLen), sizeof(uint64_t));
                tokenTypes_.resize(static_cast<size_t>(arrLen));
                if (arrType == 5 || arrType == 4) {// INT32 / UINT32
                    for (uint64_t j = 0; j < arrLen; ++j) {
                        int32_t tv;
                        file.read(reinterpret_cast<char *>(&tv), sizeof(int32_t));
                        tokenTypes_[static_cast<size_t>(j)] = tv;
                    }
                } else {
                    // Unexpected element type — skip.
                    tokenTypes_.clear();
                    uint64_t elemBytes = (arrType == 8) ? 8// string: cannot skip fixed
                                                        : 4;
                    if (arrType == 8) {
                        for (uint64_t j = 0; j < arrLen; ++j) {
                            uint64_t l;
                            file.read(reinterpret_cast<char *>(&l), sizeof(uint64_t));
                            file.seekg(static_cast<std::streamoff>(l), std::ios::cur);
                        }
                    } else {
                        file.seekg(static_cast<std::streamoff>(arrLen * elemBytes), std::ios::cur);
                    }
                }
            } else {
                // Skip unknown metadata values
                switch (valueType) {
                    case 0:
                    case 1:
                    case 7:
                        file.seekg(1, std::ios::cur);
                        break;// UINT8, INT8, BOOL
                    case 2:
                    case 3:
                        file.seekg(2, std::ios::cur);
                        break;// UINT16, INT16
                    case 4:
                    case 5:
                    case 6:
                        file.seekg(4, std::ios::cur);
                        break;// UINT32, INT32, FLOAT32
                    case 8: { // STRING
                        uint64_t strLen;
                        file.read(reinterpret_cast<char *>(&strLen), sizeof(uint64_t));
                        file.seekg(strLen, std::ios::cur);
                        break;
                    }
                    case 9: {// ARRAY
                        uint32_t arrType;
                        file.read(reinterpret_cast<char *>(&arrType), sizeof(uint32_t));
                        uint64_t arrLen;
                        file.read(reinterpret_cast<char *>(&arrLen), sizeof(uint64_t));
                        // Skip elements based on type
                        // GGUF value types: 0=UINT8, 1=INT8, 2=UINT16, 3=INT16,
                        // 4=UINT32, 5=INT32, 6=FLOAT32, 7=BOOL, 8=STRING,
                        // 9=ARRAY, 10=UINT64, 11=INT64, 12=FLOAT64
                        if (arrType == 8) {
                            // String array: each element has a length prefix
                            for (uint64_t j = 0; j < arrLen; ++j) {
                                uint64_t elemLen;
                                file.read(reinterpret_cast<char *>(&elemLen), sizeof(uint64_t));
                                file.seekg(elemLen, std::ios::cur);
                            }
                        } else if (arrType == 0 || arrType == 1 || arrType == 7) {
                            // UINT8, INT8, BOOL: 1 byte each
                            file.seekg(static_cast<std::streamoff>(arrLen), std::ios::cur);
                        } else if (arrType == 2 || arrType == 3) {
                            // UINT16, INT16: 2 bytes each
                            file.seekg(static_cast<std::streamoff>(arrLen * 2), std::ios::cur);
                        } else if (arrType == 4 || arrType == 5 || arrType == 6) {
                            // UINT32, INT32, FLOAT32: 4 bytes each
                            file.seekg(static_cast<std::streamoff>(arrLen * 4), std::ios::cur);
                        } else if (arrType == 10 || arrType == 11 || arrType == 12) {
                            // UINT64, INT64, FLOAT64: 8 bytes each
                            file.seekg(static_cast<std::streamoff>(arrLen * 8), std::ios::cur);
                        } else {
                            // Unknown array type, skip by reading element size
                            // (shouldn't happen with standard GGUF files)
                            for (uint64_t j = 0; j < arrLen; ++j) {
                                uint64_t elemLen;
                                file.read(reinterpret_cast<char *>(&elemLen), sizeof(uint64_t));
                                file.seekg(elemLen, std::ios::cur);
                            }
                        }
                        break;
                    }
                    case 10:
                    case 11:
                    case 12:
                        file.seekg(8, std::ios::cur);
                        break;// UINT64, INT64, FLOAT64
                    default:
                        break;
                }
            }
        }

        file.close();

        if (!foundTokens || tokenStrings.empty()) {
            std::cerr << "[TinyCoder] No tokenizer data found in GGUF file"
                      << std::endl;
            return false;
        }

        // Build vocabulary and scores
        for (size_t i = 0; i < tokenStrings.size(); ++i) {
            int32_t id = static_cast<int32_t>(i);
            vocab_[id] = tokenStrings[i];
            reverseVocab_[tokenStrings[i]] = id;

            if (foundScores && i < tokenScores.size()) {
                scores_[id] = tokenScores[i];
            } else {
                // Default score: byte tokens (0-255) get a neutral score,
                // merged tokens get decreasing scores based on position
                if (id < 256) {
                    scores_[id] = 0.0f;
                } else {
                    // Higher token IDs = later merges = lower priority
                    scores_[id] = -static_cast<float>(id);
                }
            }
        }

        // Build byte-to-token-ID mapping for tiktoken-style byte encoding
        buildByteToTokenId();

        // ---- Derive the authoritative special-token IDs from the ACTUAL
        // vocabulary and token_type, not from architecture hardcodes.
        // Qwen3.8-family GGUFs place <|endoftext|>/<|im_start|>/<|im_end|> at the
        // END of the vocab (e.g. 248044/248045/248046 in Qwen3.8-27B-UD), which
        // differs from the Qwen2-era defaults 151643/151644/151645. Hardcoding
        // the Qwen2 IDs made every chat-prompt <|im_start|> encode to byte
        // garbage -> garbage embeddings -> garbage generation.
        auto findTokenId = [&](const std::string &text) -> int32_t {
            auto it = reverseVocab_.find(text);
            return it != reverseVocab_.end() ? it->second : -1;
        };
        auto setSpecial = [&](const char *text, int32_t &target) {
            int32_t id = findTokenId(text);
            if (id >= 0) {
                target = id;
            }
        };

        // Pre-tokenizer pattern from tokenizer.ggml.pre.  Anything in the
        // Qwen family keeps the underscore-in-word pattern; the plain GPT-2
        // pattern ("gigachat", "gpt-2", "jina*", ...) does not.
        if (!tokenizerPre_.empty()) {
            const bool qwenFamily = tokenizerPre_.rfind("qwen", 0) == 0;
            if (tokenizerPre_ == "pixtral") {
                pretokenizeRegex_ = PIXTRAL_PATTERN;
            } else {
                pretokenizeRegex_ = qwenFamily ? QWEN2_PATTERN : GEMMA4_PATTERN;
            }
        }

        // Special-token TEXT->ID mappings used by encode().  REBUILT from the
        // real vocabulary, unconditionally: configureForArchitecture() leaves
        // Qwen2-era placeholder ids (151643-151645) behind, and a checkpoint
        // whose vocabulary does not contain those tokens (GigaChat3.1 has 128256
        // tokens and no <|im_start|>) then encodes every chat marker to an id past
        // the embedding table.  The forward silently zeroes such a row, so the
        // prompt "looks fine" and is not -- this made the GigaChat text gate
        // measure a prompt llama.cpp never saw.  Keep only mappings this
        // vocabulary actually contains, exactly as the HF-tokenizer path does.
        if (!vocab_.empty()) {
            specialTokenTexts_.clear();
            const char *qwenSpecials[] = {
                    "<|endoftext|>",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<|fim_prefix|>",
                    "<|fim_middle|>",
                    "<|fim_suffix|>",
                    "<|repo_name|>",
                    "<|file_sep|>",
                    // Inkling-2-Mini message framing.  Without these the
                    // template's <|message_user|> etc. are BPE-encoded into
                    // ordinary sub-tokens and the model sees no turn markers
                    // at all (measured: it echoed the question and never
                    // answered).
                    "<|message_user|>",
                    "<|message_model|>",
                    "<|message_system|>",
                    "<|message_tool|>",
                    "<|content_text|>",
                    "<|content_thinking|>",
                    "<|content_image|>",
                    "<|content_invoke_tool_json|>",
                    "<|end_message|>",
                    "<|content_model_end_sampling|>",
                    // Muse-Glimmer 1.5 role/channel framing (the GGUF
                    // tokenizer pre-tokenizer is "inkling2"/GPT-2 style).
                    // Without these the template's <|start|>/<|message|>/
                    // <|eot|> markers are BPE-split and the model never sees
                    // a turn structure.
                    "<|begin_of_text|>",
                    "<|end_of_text|>",
                    "<|eom|>",
                    "<|eot|>",
                    "<|finetune_right_pad|>",
                    "<|start|>",
                    "<|message|>",
                    "<|image_start|>",
                    "<|image_end|>",
                    "<|vid_start|>",
                    "<|vid_end|>",
                    "<|vid_frame_separator|>",
                    "<|image|>",
                    "<|video|>",
                    "<|patch|>",
            };
            for (const char *sp: qwenSpecials) {
                int32_t id = findTokenId(sp);
                if (id >= 0) {
                    specialTokenTexts_.emplace_back(sp, id);
                }
            }
            // Dory2's reasoning template spells these markers literally and the
            // vocabulary holds each as one token; every other family keeps the
            // pre-existing BPE behaviour, which the gates were measured with.
            if (dory2Specials_) {
                for (const char *sp: {"<think>", "</think>", "<tool_call>",
                                      "</tool_call>", "<tool_response>",
                                      "</tool_response>"}) {
                    int32_t id = findTokenId(sp);
                    if (id >= 0) specialTokenTexts_.emplace_back(sp, id);
                }
            }
            // Qwen3 (Nemotron-Cascade) reasoning markers are USER_DEFINED
            // tokens in its vocabulary; the engine otherwise BPE-splits
            // them and the prompt differs from llama.cpp's.
            if (qwen3ThinkSpecials_) {
                for (const char *sp: {"<think>", "</think>"}) {
                    int32_t id = findTokenId(sp);
                    if (id >= 0) specialTokenTexts_.emplace_back(sp, id);
                }
            }
            // Update imStart/imEnd from the real IDs; -1 when this vocabulary
            // has no such token, so nothing downstream can emit the placeholder.
            setSpecial("<|im_start|>", imStartId_);
            setSpecial("<|im_end|>", imEndId_);
            if (findTokenId("<|im_start|>") < 0) imStartId_ = -1;
            if (findTokenId("<|im_end|>") < 0) imEndId_ = -1;
        }

        // Derive a conservative EOG set. The explicit eos_token_id (from
        // tokenizer.ggml.eos_token_id, e.g. <|im_end|>=248046) is authoritative.
        // We also terminate on <|endoftext|> / <|im_end|> even if the writer did
        // not mark them CONTROL. We deliberately do NOT treat every CONTROL token
        // (27 in Qwen3.8-27B-UD, e.g. <|vision_start|>, <|fim_prefix|>) as EOG —
        // that would stop generation on a sampled vision/audio marker.
        eogTokens_.clear();
        if (eosTokenId_ >= 0) {
            eogTokens_.insert(eosTokenId_);
        }
        int32_t endText = findTokenId("<|endoftext|>");
        if (endText >= 0) {
            eogTokens_.insert(endText);
        }
        int32_t imEnd = findTokenId("<|im_end|>");
        if (imEnd >= 0) {
            eogTokens_.insert(imEnd);
        }
        // Muse-Glimmer ends a reply on <|eot|> (200008) or <|end_of_text|>
        // (200001); <|eom|> ends a message inside a multi-message turn and must
        // not stop generation.
        int32_t museEot = findTokenId("<|eot|>");
        if (museEot >= 0) eogTokens_.insert(museEot);
        int32_t museEnd = findTokenId("<|end_of_text|>");
        if (museEnd >= 0) eogTokens_.insert(museEnd);

        // Set up special tokens
        specialTokens_.insert(bosTokenId_);
        specialTokens_.insert(eosTokenId_);
        specialTokens_.insert(padTokenId_);
        for (const auto &p: specialTokenTexts_) {
            specialTokens_.insert(p.second);
        }
        for (int32_t eog: eogTokens_) {
            specialTokens_.insert(eog);
        }

        std::cout << "[TinyCoder] Tokenizer loaded: " << vocab_.size() << " tokens, "
                  << scores_.size() << " scores, "
                  << (foundMerges ? mergeStrings.size() : 0) << " merges, "
                  << "bos=" << bosTokenId_ << " eos=" << eosTokenId_
                  << " pad=" << padTokenId_ << " eog={";
        bool first = true;
        for (int32_t e: eogTokens_) {
            if (!first) std::cout << ",";
            std::cout << e;
            first = false;
        }
        std::cout << "}" << std::endl;

        return true;
    }

    bool Tokenizer::loadFromHFTokenizer(const std::string &tokenizerJsonPath,
                                        const std::string &architecture) {
        // Parse a Hugging Face tokenizer.json (the format EXL3 / safetensors
        // checkpoints ship).  The model section is a ByteLevel BPE:
        //   model.vocab  : { "<unicode token>": id }
        //   model.merges : [ [left, right], ... ]  (priority order, possibly the
        //                  legacy "left right" string form)
        // and root.added_tokens carries the special tokens (<|im_end|>, ...).
        std::ifstream file(tokenizerJsonPath, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "[TinyCoder] Failed to open tokenizer.json: "
                      << tokenizerJsonPath << std::endl;
            return false;
        }
        std::stringstream buf;
        buf << file.rdbuf();
        file.close();
        const std::string text = buf.str();

        JsonValue root;
        std::string err;
        if (!JsonValue::parse(text, root, &err)) {
            std::cerr << "[TinyCoder] tokenizer.json parse error: " << err << std::endl;
            return false;
        }

        const JsonValue *model = root.find("model");
        if (model == nullptr) {
            std::cerr << "[TinyCoder] tokenizer.json has no model section" << std::endl;
            return false;
        }
        const JsonValue *vocabObj = model->find("vocab");
        const JsonValue *mergesArr = model->find("merges");

        // bytes_to_unicode() code point for a raw byte (GPT-2 / tiktoken).
        auto bytesToUnicode = [](int b) -> int {
            const bool good = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                              (b >= 174 && b <= 255);
            int n = 0;
            if (!good) {
                for (int x = 0; x < b; ++x) {
                    const bool gx = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) ||
                                    (x >= 174 && x <= 255);
                    if (!gx) ++n;
                }
            }
            return good ? b : 256 + n;
        };
        auto utf8Encode = [](int cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s += static_cast<char>(cp);
            } else if (cp < 0x800) {
                s += static_cast<char>(0xC0 | (cp >> 6));
                s += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
                s += static_cast<char>(0xE0 | (cp >> 12));
                s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                s += static_cast<char>(0x80 | (cp & 0x3F));
            }
            return s;
        };

        // Reset all state (the loader is reused across Model instances).
        vocab_.clear();
        reverseVocab_.clear();
        scores_.clear();
        mergeRank_.clear();
        tokenIdToByte_.clear();
        bpeCache_.clear();
        useMergeRank_ = false;

        // ---- Vocabulary (token string -> id) ----
        if (vocabObj != nullptr) {
            for (const auto &kv: vocabObj->members) {
                const int32_t id = static_cast<int32_t>(kv.second.asU64());
                vocab_[id] = kv.first;
                reverseVocab_[kv.first] = id;
            }
        }
        // added_tokens (special markers) may be absent from model.vocab.
        const JsonValue *added = root.find("added_tokens");
        if (added != nullptr && added->type == JsonValue::Type::Array) {
            for (const auto &tok: added->array) {
                const JsonValue *content = tok.find("content");
                const JsonValue *id = tok.find("id");
                if (content == nullptr || id == nullptr) continue;
                const int32_t tid = static_cast<int32_t>(id->asU64());
                if (vocab_.find(tid) == vocab_.end()) {
                    vocab_[tid] = content->str;
                }
                reverseVocab_[content->str] = tid;
            }
        }
        if (vocab_.empty()) {
            std::cerr << "[TinyCoder] tokenizer.json has an empty vocabulary"
                      << std::endl;
            return false;
        }

        // ---- Byte-level initial symbols ----
        for (int b = 0; b < 256; ++b) {
            const std::string u = utf8Encode(bytesToUnicode(b));
            auto it = reverseVocab_.find(u);
            if (it != reverseVocab_.end()) {
                byteToTokenId_[b] = it->second;
                tokenIdToByte_[it->second] = static_cast<uint8_t>(b);
            } else {
                byteToTokenId_[b] = b;
                tokenIdToByte_[b] = static_cast<uint8_t>(b);
            }
        }

        // ---- Merge ranks: the HF format gives an explicit priority order ----
        if (mergesArr != nullptr && mergesArr->type == JsonValue::Type::Array) {
            for (size_t r = 0; r < mergesArr->array.size(); ++r) {
                const JsonValue &m = mergesArr->array[r];
                std::string left, right;
                if (m.type == JsonValue::Type::String) {
                    const size_t sp = m.str.find(' ');
                    if (sp == std::string::npos) continue;
                    left = m.str.substr(0, sp);
                    right = m.str.substr(sp + 1);
                } else if (m.type == JsonValue::Type::Array && m.array.size() == 2) {
                    left = m.array[0].str;
                    right = m.array[1].str;
                } else {
                    continue;
                }
                auto li = reverseVocab_.find(left);
                auto ri = reverseVocab_.find(right);
                if (li == reverseVocab_.end() || ri == reverseVocab_.end()) continue;
                const uint64_t key =
                        (static_cast<uint64_t>(static_cast<uint32_t>(li->second)) << 32) |
                        static_cast<uint32_t>(ri->second);
                // First occurrence wins (the list is priority-ordered).
                mergeRank_.emplace(key, static_cast<uint32_t>(r));
            }
            useMergeRank_ = !mergeRank_.empty();
        }

        // Architecture defaults (pre-tokenization regex, special-token sockets).
        configureForArchitecture(architecture);

        // Resolve the architecture's special-token IDs from the REAL vocabulary
        // (the same post-processing loadFromGGUF performs), so chat framing and
        // EOG termination match the generated continuation.  Qwen3.5 places the
        // specials at the END of the vocab (248044/248045/248046 here).
        specialTokenTexts_.clear();
        auto findId = [&](const std::string &t) -> int32_t {
            auto it = reverseVocab_.find(t);
            return it != reverseVocab_.end() ? it->second : -1;
        };
        const char *specials[] = {
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
                "<|fim_prefix|>",
                "<|fim_middle|>",
                "<|fim_suffix|>",
                "<|repo_name|>",
                "<|file_sep|>",
                // Muse-Glimmer 1.5 channel framing
                "<|begin_of_text|>",
                "<|end_of_text|>",
                "<|eom|>",
                "<|eot|>",
                "<|finetune_right_pad|>",
                "<|start|>",
                "<|message|>",
                "<|image_start|>",
                "<|image_end|>",
                "<|vid_start|>",
                "<|vid_end|>",
                "<|vid_frame_separator|>",
                "<|image|>",
                "<|video|>",
                "<|patch|>",
        };
        for (const char *sp: specials) {
            const int32_t id = findId(sp);
            if (id >= 0) {
                specialTokenTexts_.emplace_back(sp, id);
            }
        }
        const int32_t endText = findId("<|endoftext|>");
        const int32_t imStart = findId("<|im_start|>");
        const int32_t imEnd = findId("<|im_end|>");
        if (endText >= 0) {
            eosTokenId_ = endText;
        }
        // Muse-Glimmer's real BOS/EOS/PAD ids live only in added_tokens (the
        // generic <|endoftext|> marker does not exist there).
        const int32_t museBos = findId("<|begin_of_text|>");
        const int32_t museEos = findId("<|end_of_text|>");
        const int32_t musePad = findId("<|finetune_right_pad|>");
        const int32_t museEot = findId("<|eot|>");
        if (museBos >= 0) bosTokenId_ = museBos;
        if (museEos >= 0) eosTokenId_ = museEos;
        if (musePad >= 0) padTokenId_ = musePad;
        if (imStart >= 0) {
            imStartId_ = imStart;
        }
        if (imEnd >= 0) {
            imEndId_ = imEnd;
        }
        // Qwen3.5 uses <|endoftext|> as BOS/PAD (see generation_config.json).
        if (bosTokenId_ < 0 && endText >= 0) {
            bosTokenId_ = endText;
        }
        if (padTokenId_ < 0 && endText >= 0) {
            padTokenId_ = endText;
        }

        eogTokens_.clear();
        if (eosTokenId_ >= 0) eogTokens_.insert(eosTokenId_);
        if (endText >= 0) eogTokens_.insert(endText);
        if (imEnd >= 0) eogTokens_.insert(imEnd);
        if (museEot >= 0) eogTokens_.insert(museEot);

        specialTokens_.clear();
        if (bosTokenId_ >= 0) specialTokens_.insert(bosTokenId_);
        if (eosTokenId_ >= 0) specialTokens_.insert(eosTokenId_);
        if (padTokenId_ >= 0) specialTokens_.insert(padTokenId_);
        for (const auto &p: specialTokenTexts_) specialTokens_.insert(p.second);
        for (int32_t e: eogTokens_) specialTokens_.insert(e);

        std::cout << "[TinyCoder] HF tokenizer loaded: " << vocab_.size()
                  << " tokens, " << mergeRank_.size() << " merges, bos=" << bosTokenId_
                  << " eos=" << eosTokenId_ << " pad=" << padTokenId_ << std::endl;
        return true;
    }

    bool Tokenizer::load(const std::string &vocabPath) {
        // Load from a tiktoken .tiktoken file or BPE .model file
        std::ifstream file(vocabPath);
        if (!file.is_open()) {
            std::cerr << "[TinyCoder] Failed to open vocab file: " << vocabPath
                      << std::endl;
            return false;
        }

        std::string line;
        while (std::getline(file, line)) {
            if (line.empty())
                continue;

            // Format: "token_string id" or "token_string id score"
            auto spacePos = line.find(' ');
            if (spacePos == std::string::npos)
                continue;

            std::string token = line.substr(0, spacePos);
            std::string rest = line.substr(spacePos + 1);

            auto spacePos2 = rest.find(' ');
            int32_t id;
            float score = 0.0f;
            if (spacePos2 != std::string::npos) {
                id = std::stoi(rest.substr(0, spacePos2));
                score = std::stof(rest.substr(spacePos2 + 1));
            } else {
                id = std::stoi(rest);
            }

            vocab_[id] = token;
            reverseVocab_[token] = id;
            scores_[id] = score;
        }

        file.close();

        // Build byte-to-token-ID mapping for tiktoken-style byte encoding
        buildByteToTokenId();

        // Set up special tokens
        specialTokens_.insert(bosTokenId_);
        specialTokens_.insert(eosTokenId_);
        specialTokens_.insert(padTokenId_);
        if (imStartId_ >= 0) specialTokens_.insert(imStartId_);
        if (imEndId_ >= 0) specialTokens_.insert(imEndId_);

        pretokenizeRegex_ = QWEN2_PATTERN;

        std::cout << "[TinyCoder] Tokenizer loaded: " << vocab_.size() << " tokens"
                  << std::endl;

        return true;
    }

    std::string Tokenizer::getTokenString(int32_t id) const {
        // Always return the vocabulary string for BPE merging.
        // The vocabulary stores bytes_to_unicode characters (e.g., U+0120 'Ġ'
        // for byte 0x20 ' '), and BPE merging needs to concatenate these
        // Unicode strings to check if the result exists in the vocabulary.
        auto it = vocab_.find(id);
        if (it != vocab_.end()) {
            return it->second;
        }
        return "";
    }

    void Tokenizer::buildByteToTokenId() {
        // Build the bytes_to_unicode() mapping from tiktoken.
        // This maps each byte (0-255) to a Unicode code point.
        // The mapping is:
        //   bytes 33-126 ('!' to '~') → same code points
        //   bytes 161-172 ('¡' to '¬') → same code points
        //   bytes 174-255 ('®' to 'ÿ') → same code points
        //   bytes 0-32 → code points 256-288
        //   bytes 127-160 → code points 289-322
        //   byte 173 → code point 323

        // First, determine which bytes map to themselves
        bool isGood[256] = {};
        for (int b = 33; b <= 126; b++) isGood[b] = true;
        for (int b = 161; b <= 172; b++) isGood[b] = true;
        for (int b = 174; b <= 255; b++) isGood[b] = true;

        // Build byte-to-unicode code point mapping
        int unicodeCP[256];
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (isGood[b]) {
                unicodeCP[b] = b;
            } else {
                unicodeCP[b] = 256 + n;
                n++;
            }
        }

        // For each byte, convert the Unicode code point to UTF-8 and look it up
        // in the reverse vocabulary to find the corresponding token ID.
        for (int b = 0; b < 256; b++) {
            int cp = unicodeCP[b];
            std::string utf8;
            if (cp < 128) {
                utf8 += static_cast<char>(cp);
            } else if (cp < 2048) {
                utf8 += static_cast<char>(0xC0 | (cp >> 6));
                utf8 += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
                utf8 += static_cast<char>(0xE0 | (cp >> 12));
                utf8 += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                utf8 += static_cast<char>(0x80 | (cp & 0x3F));
            }

            auto it = reverseVocab_.find(utf8);
            if (it != reverseVocab_.end()) {
                byteToTokenId_[b] = it->second;
                tokenIdToByte_[it->second] = static_cast<uint8_t>(b);
            } else {
                // Fallback: use raw byte value as token ID
                byteToTokenId_[b] = b;
                tokenIdToByte_[b] = static_cast<uint8_t>(b);
            }
        }
    }

    std::vector<std::string> Tokenizer::pretokenize(const std::string &text) const {
        // GPT-2 style pre-tokenization using the regex pattern.
        // The GPT-2 BPE tokenizer expects words to have a leading space
        // (except the first word in the text). For example, "Hello world"
        // should be pre-tokenized as ["Hello", " world"].
        //
        // The regex pattern matches:
        //   's|'t|'re|'ve|'m|'ll|'d          - contractions
        //   ?\p{L}+                           - words with optional leading space
        //   ?\p{N}+                           - numbers with optional leading space
        //   ?[^\s\p{L}\p{N}]+                 - punctuation with optional leading space
        //   \s+(?!\S)                         - trailing whitespace
        //   \s+                               - whitespace sequences
        //
        // We use std::regex to apply this pattern. This is slower than a manual
        // implementation but guarantees compatibility with the GPT-2 tokenizer.
        std::vector<std::string> tokens;

        if (text.empty()) {
            return tokens;
        }

        try {
            std::regex pattern(pretokenizeRegex_, std::regex::ECMAScript);
            std::sregex_iterator iter(text.begin(), text.end(), pattern);
            std::sregex_iterator end;

            for (; iter != end; ++iter) {
                tokens.push_back(iter->str());
            }
        } catch (const std::regex_error &e) {
            // Fallback to simple split if regex fails
            std::cerr << "[TinyCoder] Regex error in pretokenize: " << e.what()
                      << ", falling back to simple split" << std::endl;
            std::string current;
            for (size_t i = 0; i < text.size(); ++i) {
                char c = text[i];
                if (std::isalnum(static_cast<unsigned char>(c)) || c == '\'') {
                    current += c;
                } else {
                    if (!current.empty()) {
                        tokens.push_back(current);
                        current.clear();
                    }
                    if (!std::isspace(static_cast<unsigned char>(c))) {
                        tokens.push_back(std::string(1, c));
                    }
                }
            }
            if (!current.empty()) {
                tokens.push_back(current);
            }
        }

        return tokens;
    }

    std::vector<int32_t> Tokenizer::bpeEncode(const std::string &token) const {
        // Tiktoken-style BPE encoding using token scores.
        //
        // Unlike traditional BPE which uses explicit merge strings
        // (e.g., "a b" -> "ab"), tiktoken determines merges by checking
        // if the concatenation of two adjacent tokens exists in the
        // vocabulary. If it does, the pair can be merged. The algorithm
        // greedily merges the pair with the highest score at each step.
        //
        // This approach works because tiktoken stores all possible merged
        // tokens directly in the vocabulary, each with a score (log
        // probability). The scores guide the merging order: higher score
        // = more likely to be merged first.

        // Check cache first
        auto cacheIt = bpeCache_.find(token);
        if (cacheIt != bpeCache_.end()) {
            return cacheIt->second;
        }

        // Convert token to byte-level representation using the
        // bytes_to_unicode() mapping from tiktoken.
        // In tiktoken, each byte is mapped to a Unicode character via
        // bytes_to_unicode(), and the vocabulary stores those characters.
        // We use the pre-built byteToTokenId_ array to find the correct
        // token ID for each byte.
        std::vector<int32_t> symbols;
        if (usesSentencePieceMarker_) {
            // SentencePiece vocabularies are not byte-level: their base symbols
            // are UTF-8 characters, and the word-boundary marker U+2581 is one
            // symbol, not three bytes.  Splitting by byte here made every
            // "\u2581word" start from the three byte tokens E2 96 81, which
            // no merge rule can turn into "\u2581word" -- measured on
            // Nemotron-3.5-Bolt, where " is" came out as 245237 + 511 against
            // 563 in the reference.
            std::string spm;
            for (char c: token) {
                if (c == ' ') spm += "\xE2\x96\x81";
                else
                    spm += c;
            }
            for (size_t i = 0; i < spm.size();) {
                const unsigned char lead = static_cast<unsigned char>(spm[i]);
                size_t len = 1;
                if ((lead & 0xE0) == 0xC0) len = 2;
                else if ((lead & 0xF0) == 0xE0)
                    len = 3;
                else if ((lead & 0xF8) == 0xF0)
                    len = 4;
                if (i + len > spm.size()) len = 1;
                auto it = reverseVocab_.find(spm.substr(i, len));
                if (it != reverseVocab_.end()) {
                    symbols.push_back(it->second);
                } else {
                    for (size_t b = 0; b < len; ++b)
                        symbols.push_back(
                                byteToTokenId_[static_cast<unsigned char>(spm[i + b])]);
                }
                i += len;
            }
        } else {
            for (size_t i = 0; i < token.size(); ++i) {
                unsigned char c = static_cast<unsigned char>(token[i]);
                symbols.push_back(byteToTokenId_[c]);
            }
        }

        if (symbols.empty())
            return symbols;

        // Greedy merging.  Two selection rules:
        //  - HF tokenizer.json (useMergeRank_): the pair's rank in model.merges
        //    is the priority (lower merges first), the standard BPE rule.
        //  - tiktoken-style: merge the adjacent pair whose concatenation exists
        //    in the vocabulary with the highest score.
        while (symbols.size() > 1) {
            float bestScore = -std::numeric_limits<float>::infinity();
            uint32_t bestRank = std::numeric_limits<uint32_t>::max();
            size_t bestPos = 0;
            bool found = false;

            for (size_t i = 0; i < symbols.size() - 1; ++i) {
                if (useMergeRank_) {
                    const uint64_t key =
                            (static_cast<uint64_t>(static_cast<uint32_t>(symbols[i]))
                             << 32) |
                            static_cast<uint32_t>(symbols[i + 1]);
                    auto rankIt = mergeRank_.find(key);
                    if (rankIt != mergeRank_.end() && rankIt->second < bestRank) {
                        bestRank = rankIt->second;
                        bestPos = i;
                        found = true;
                    }
                    continue;
                }
                std::string merged =
                        getTokenString(symbols[i]) + getTokenString(symbols[i + 1]);
                auto revIt = reverseVocab_.find(merged);
                if (revIt != reverseVocab_.end()) {
                    int32_t mergedId = revIt->second;
                    auto scoreIt = scores_.find(mergedId);
                    float score = (scoreIt != scores_.end())
                                          ? scoreIt->second
                                          : -std::numeric_limits<float>::infinity();
                    if (score > bestScore) {
                        bestScore = score;
                        bestPos = i;
                        found = true;
                    }
                }
            }

            if (!found) {
                break;// No more merges possible
            }

            // Merge the best pair.  The merged id is keyed on the concatenated
            // token strings in both modes.
            std::string mergedStr =
                    getTokenString(symbols[bestPos]) + getTokenString(symbols[bestPos + 1]);
            int32_t mergedId = reverseVocab_.at(mergedStr);

            std::vector<int32_t> newSymbols;
            for (size_t i = 0; i < symbols.size(); ++i) {
                if (i == bestPos) {
                    newSymbols.push_back(mergedId);
                    i++;// Skip the second element of the pair
                } else {
                    newSymbols.push_back(symbols[i]);
                }
            }
            symbols = newSymbols;
        }

        // Cache the result
        bpeCache_[token] = symbols;

        return symbols;
    }

    std::vector<int32_t> Tokenizer::encode(const std::string &text) const {
        // ---- Scan for special tokens before BPE encoding ----
        // Special tokens like <|im_start|> (151644), <|im_end|> (151645),
        // <|endoftext|> (151643) must be emitted as single token IDs rather
        // than being BPE-encoded into sub-token pieces.
        //
        // The pretokenizer regex splits these into many pieces (<, |, im, etc.),
        // which would produce a completely different prompt structure than
        // what the model was trained on.
        //
        // We split the input text on special token boundaries, emit the
        // special token IDs directly, and BPE-encode only the regular text
        // segments in between.

        std::vector<int32_t> result;
        size_t pos = 0;

        while (pos < text.size()) {
            // Look for the nearest special token
            size_t bestMatch = std::string::npos;
            int32_t bestId = 0;
            size_t bestLen = 0;

            for (const auto &st: specialTokenTexts_) {
                size_t found = text.find(st.first, pos);
                if (found == pos) {
                    // Special token starts at current position
                    bestMatch = found;
                    bestId = st.second;
                    bestLen = st.first.size();
                    break;
                }
                if (found != std::string::npos && (bestMatch == std::string::npos || found < bestMatch)) {
                    bestMatch = found;
                    bestId = st.second;
                    bestLen = st.first.size();
                }
            }

            if (bestMatch == pos) {
                // Emit special token
                result.push_back(bestId);
                pos += bestLen;
            } else if (bestMatch != std::string::npos) {
                // Emit text up to the special token
                std::string segment = text.substr(pos, bestMatch - pos);
                auto pretokens = pretokenize(segment);
                for (const auto &pretoken: pretokens) {
                    auto revIt = reverseVocab_.find(pretoken);
                    if (revIt != reverseVocab_.end()) {
                        result.push_back(revIt->second);
                    } else {
                        auto bpeTokens = bpeEncode(pretoken);
                        result.insert(result.end(), bpeTokens.begin(), bpeTokens.end());
                    }
                }
                pos = bestMatch;
            } else {
                // No more special tokens - encode remaining text
                std::string segment = text.substr(pos);
                auto pretokens = pretokenize(segment);
                for (const auto &pretoken: pretokens) {
                    auto revIt = reverseVocab_.find(pretoken);
                    if (revIt != reverseVocab_.end()) {
                        result.push_back(revIt->second);
                    } else {
                        auto bpeTokens = bpeEncode(pretoken);
                        result.insert(result.end(), bpeTokens.begin(), bpeTokens.end());
                    }
                }
                break;
            }
        }

        return result;
    }

    std::string Tokenizer::decode(const std::vector<int32_t> &tokens) const {
        std::string result;
        for (int32_t token: tokens) {
            result += decodeToken(token);
        }
        return result;
    }

    std::string Tokenizer::decodeToken(int32_t token) const {
        // Check if this token ID maps to a single byte via bytes_to_unicode()
        auto byteIt = tokenIdToByte_.find(token);
        if (byteIt != tokenIdToByte_.end()) {
            return std::string(1, static_cast<char>(byteIt->second));
        }

        // Look up in vocabulary
        auto it = vocab_.find(token);
        if (it != vocab_.end()) {
            // Convert bytes_to_unicode characters back to raw bytes.
            // The vocabulary stores Unicode characters (e.g., U+0120 'Ġ' for
            // byte 0x20 ' '), but we need to return the raw bytes.
            const std::string &vocabStr = it->second;
            std::string result;
            for (size_t i = 0; i < vocabStr.size();) {
                unsigned char c = static_cast<unsigned char>(vocabStr[i]);
                // Decode UTF-8 character
                uint32_t cp;
                size_t len;
                if (c < 0x80) {
                    cp = c;
                    len = 1;
                } else if ((c & 0xE0) == 0xC0) {
                    cp = c & 0x1F;
                    len = 2;
                } else if ((c & 0xF0) == 0xE0) {
                    cp = c & 0x0F;
                    len = 3;
                } else {
                    cp = c & 0x07;
                    len = 4;
                }
                for (size_t j = 1; j < len && i + j < vocabStr.size(); ++j) {
                    cp = (cp << 6) | (static_cast<unsigned char>(vocabStr[i + j]) & 0x3F);
                }
                // Check if this code point is in the bytes_to_unicode range
                // (256-323). If so, convert back to the corresponding byte.
                if (cp >= 256 && cp <= 323) {
                    // Build the inverse bytes_to_unicode mapping
                    bool isGood[256] = {};
                    for (int b = 33; b <= 126; b++) isGood[b] = true;
                    for (int b = 161; b <= 172; b++) isGood[b] = true;
                    for (int b = 174; b <= 255; b++) isGood[b] = true;
                    int n = 0;
                    for (int b = 0; b < 256; b++) {
                        if (!isGood[b]) {
                            if (256 + n == static_cast<int>(cp)) {
                                result += static_cast<char>(b);
                                break;
                            }
                            n++;
                        }
                    }
                } else if (cp < 256) {
                    result += static_cast<char>(cp);
                } else {
                    // Not a bytes_to_unicode character, keep as-is
                    result.append(vocabStr.data() + i, len);
                }
                i += len;
            }
            return result;
        }

        return "";
    }

    bool Tokenizer::isSpecialToken(int32_t token) const {
        return specialTokens_.find(token) != specialTokens_.end();
    }

}// namespace tinycoder
