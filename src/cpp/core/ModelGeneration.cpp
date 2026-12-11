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

#include "ChatTemplateRenderer.hpp"
#include "Model.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace tinycoder {

    std::string Model::formatChat(
            const std::vector<std::pair<std::string, std::string>> &messages,
            bool addGenerationPrompt) const {
        // GLM-5.3-Flash (`glm5-next`) ships a ~10 KB Jinja template (tools,
        // images, reasoning blocks, macros).  The lightweight
        // ChatTemplateRenderer cannot evaluate it: it emits only the template's
        // literal "[gMASK]<sop>" prefix and drops every message, so the text
        // gate's question never reached the model and the gate could not answer
        // regardless of how fast prefill was.  Build the framing explicitly
        // with GLM's special tokens (all present in the tokenizer):
        //   [gMASK]<sop><|system|>Reasoning Effort: Max   <- template default
        //   <|system|>{system}<|user|>{user}<|assistant|>
        // The checkpoint answers the raw question ("What is the capital of
        // France?" -> " Paris"), and this framing was verified to produce
        // "... is Paris." on the real IQ2_XXS checkpoint.  The generation
        // prompt is a bare <|assistant|> rather than the template's
        // <|assistant|><think>: the 16-token gate budget must reach the answer,
        // and an open think block would spend it deliberating.
        if (config_.architecture == ARCH_GLM5_NEXT) {
            auto printPrompt = [](const std::string &s) {
                std::string escaped;
                for (char c: s) {
                    if (c == '\n') escaped += "\\n";
                    else if (c == '\r')
                        escaped += "\\r";
                    else if (c == '\t')
                        escaped += "\\t";
                    else
                        escaped += c;
                }
                std::cout << "[TinyCoder] Rendered prompt (" << s.size()
                          << " chars): \"" << escaped << "\"" << std::endl;
            };
            std::string result = "[gMASK]<sop><|system|>Reasoning Effort: Max";
            for (const auto &msg: messages) {
                if (msg.first == "system") {
                    result += "<|system|>" + msg.second;
                } else if (msg.first == "assistant") {
                    result += "<|assistant|>" + msg.second;
                } else if (msg.first == "tool") {
                    result += "<|observation|>" + msg.second;
                } else {
                    result += "<|user|>" + msg.second;
                }
            }
            if (addGenerationPrompt) result += "<|assistant|>";
            printPrompt(result);
            return result;
        }

        auto applyRefWrap = [&](std::string s) -> std::string {
            if (addGenerationPrompt &&
                (config_.architecture == ARCH_QWEN2 || config_.architecture == ARCH_QWEN35MOE ||
                 config_.architecture == ARCH_QWEN35)) {
                s = "<|im_start|>user\n$" + s + "<|im_end|>\n<|im_start|>assistant\n";
            }
            return s;
        };

        // Qwen35 (Qwen3.8) and Qwen35MoE (Qwen3-Omni hybrid) embed a large
        // multiturn/tool Jinja template (macros, namespaces, `~` concat,
        // raise_exception) that the lightweight ChatTemplateRenderer cannot
        // evaluate faithfully. Use the plain Qwen3-style <|im_start|> framing
        // instead of the mangled rendered output.
        //
        // This branch MUST stay above the `chatTemplate.empty()` fallback: the
        // EXL3 checkpoints carry no template at all (`chatTemplate` is empty),
        // so with the order reversed they fell into the generic fallback, which
        // calls applyRefWrap() and re-introduces exactly the wrap removed here.
        // Measured on qwen3.8-27B-exl3-1.60bpw: the wrapped prompt
        // ("<|im_start|>user\n$<system><|im_end|>\n...<|im_start|>assistant\n
        // <|im_end|>\n<|im_start|>assistant\n") made greedy decoding open a
        // code block and then collapse into repeated fence/python tokens
        // instead of answering the question.
        //
        // NOTE: the reference CLI "$" wrap is deliberately NOT applied here.
        // It was originally added for token-count parity with the reference CLI's
        // -p evaluation, but it produces a prompt the model cannot follow:
        // measured on Ornith-1.5-35B-A3B-Q8_0 (qwen35moe), the stray '$' plus
        // the duplicated <|im_start|>assistant header makes the model read the
        // ENTIRE prompt as a template placeholder (thinking: "The user has just
        // sent \"$user$\" ... no actual question") and reply with a
        // clarification request instead of the code. This is the same failure
        // mode documented for ARCH_QWEN2 below. Correct generation wins over
        // token-count parity with the reference CLI.
        // Inkling-2-Mini: <|message_*|><|content_text|>...<|end_message|>.
        // The template always emits a thinking-effort system turn before the
        // first non-system message; 0.9 is the checkpoint's default.
        if (config_.architecture == ARCH_INKLING2 ||
            config_.architecture == ARCH_INKLING2_LOOP) {
            std::string result =
                    "<|message_system|><|content_text|>Thinking effort level: "
                    "0.9<|end_message|>";
            for (const auto &msg: messages) {
                const std::string tok =
                        msg.first == "system"      ? "<|message_system|>"
                        : msg.first == "assistant" ? "<|message_model|>"
                        : msg.first == "tool"      ? "<|message_tool|>"
                                                   : "<|message_user|>";
                result += tok + "<|content_text|>" + msg.second +
                          "<|end_message|>";
            }
            if (addGenerationPrompt) {
                result += "<|message_model|>";
            }
            return result;
        }

        // Qwen4-35B-A3B (`qwen4exp`): the GGUF template is a Qwen3-style
        // <|im_start|>/<|im_end|> framing with macros, a "Reasoning effort is
        // set to X." system turn and a ' thinking' prefill.  The lightweight
        // renderer cannot evaluate it and emitted the template SOURCE as the
        // prompt (1069 chars of Jinja), so the gate's question never reached the
        // model.  Mirror the template's structure with reasoning effort "off",
        // which pre-fills an empty think block and asks for the answer directly
        // (the same reason the qwen35 branch prefills one).
        if (config_.architecture == ARCH_QWEN4EXP) {
            std::string result =
                    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
            for (const auto &msg: messages) {
                result += "<|im_start|>" + msg.first + "\n" + msg.second +
                          "<|im_end|>\n";
            }
            if (addGenerationPrompt) {
                result += "<|im_start|>assistant\n<think></think>";
            }
            return result;
        }

        if (config_.architecture == ARCH_QWEN35 || config_.architecture == ARCH_QWEN35MOE) {
            std::string result;
            for (const auto &msg: messages) {
                result += "<|im_start|>" + msg.first + "\n" + msg.second + "<|im_end|>\n";
            }
            if (addGenerationPrompt) {
                result += "<|im_start|>assistant\n";
                // Qwen3.5-family checkpoints are reasoning models: left to their
                // own devices they open a <think> block and, at the token budgets
                // used by the gates and the CLI, stop inside it before answering
                // (measured on Ornith-1.5-9B-Q4_K_M: output was the literal
                // string "<think>" and nothing else, while llama.cpp answers
                // "The capital of France is **Paris**" on the same file).
                // Pre-filling an empty think block is the documented way to ask
                // for the answer without the deliberation; the model then emits
                // its closing marker and answers directly.
                // TINYCODER_THINK_PREFILL=0 restores thinking-first behaviour.
                const char *tp = std::getenv("TINYCODER_THINK_PREFILL");
                if (tp == nullptr || tp[0] != '0') {
                    result += "<think>\n\n</think>\n\n";
                }
            }
            return result;
        }

        // GigaChat3.1 (deepseek2) carries a Jinja tool-rendering protocol that
        // this engine cannot evaluate; rendering it produced 290 characters of
        // raw macros and a nonsense continuation.  The reference CLI with -p
        // sends the prompt as plain text and the model answers it directly
        // ("The capital of France is Paris."), so do the same here.
        if (config_.architecture == ARCH_DEEPSEEK2) {
            std::string result;
            for (const auto &msg: messages) {
                if (!result.empty()) result += "\n";
                result += msg.second;
            }
            if (std::getenv("TINYCODER_PROMPT_DBG") != nullptr)
                std::fprintf(stderr, "[prompt] >>>%s<<<\n", result.c_str());
            return result;
        }

        // Gemma4-family checkpoints in this collection carry a 20 KB Jinja
        // template for a protocol this engine does not implement (`<|"|>`,
        // `<|think|>`, `<|channel>thought ... <channel|>`, `<turn|>`) and their
        // vocabulary has no `<start_of_turn>` / `<end_of_turn>` at all --
        // emitting those markers produced literal text, then unused tokens,
        // then an empty answer.  Send the question as plain text instead, which
        // is what the reference CLI's -p does and what the model actually
        // answers to: "The capital of France is **Paris**".
        if (config_.architecture == ARCH_GEMMA4) {
            // llama.cpp's built-in GEMMA template, which is the framing this
            // checkpoint answers to: "<start_of_turn>user\n<system+question>
            // <end_of_turn>\n<start_of_turn>model\n".  Gemma has no `system`
            // role, so the system text is merged into the first user turn.  The
            // markers are ordinary text in this vocabulary (they encode to 7
            // and 6 pieces), not special tokens.
            std::string systemText;
            std::string result;
            for (const auto &msg: messages) {
                if (msg.first == "system") {
                    systemText += msg.second;
                    continue;
                }
                const std::string role =
                        msg.first == "assistant" ? "model" : msg.first;
                result += "<start_of_turn>" + role + "\n";
                if (!systemText.empty() && role != "model") {
                    result += systemText + "\n\n";
                    systemText.clear();
                }
                result += msg.second + "<end_of_turn>\n";
            }
            if (addGenerationPrompt) result += "<start_of_turn>model\n";
            return result;
        }

        // If no chat template is available, fall back to architecture-specific default
        if (config_.chatTemplate.empty()) {
            if (config_.architecture == ARCH_GEMMA4) {
                // Gemma4 default: <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
                std::string result;
                for (const auto &msg: messages) {
                    result += "<start_of_turn>" + msg.first + "\n" + msg.second + "<end_of_turn>\n";
                }
                if (addGenerationPrompt) {
                    result += "<start_of_turn>model\n";
                }
                return result;
            } else {
                // Qwen2 / Qwen35MoE / Qwen35 default: <|im_start|>role\n...<|im_end|>\n
                std::string result;
                for (const auto &msg: messages) {
                    result += "<|im_start|>" + msg.first + "\n" + msg.second + "<|im_end|>\n";
                }
                if (addGenerationPrompt) {
                    result += "<|im_start|>assistant\n";
                }
                return applyRefWrap(result);
            }
        }

        // Qwen2 / Qwen2.5-series models (including Qwen2.5-Coder) ship a Jinja
        // chat template with constructs the lightweight renderer cannot
        // evaluate faithfully (macros, ~ concat, raise_exception, tool_calls).
        // It was added for token-count parity with the reference CLI's -p
        // evaluation, but it produces a prompt the model cannot follow (nested
        // user/system blocks, a stray '$', a duplicated assistant header) and
        // the sampled output degenerates into <|fim_suffix|> noise. Correct
        // generation wins.
        if (config_.architecture == ARCH_QWEN2) {
            std::string result;
            for (const auto &msg: messages) {
                result += "<|im_start|>" + msg.first + "\n" + msg.second + "<|im_end|>\n";
            }
            if (addGenerationPrompt) {
                result += "<|im_start|>assistant\n";
            }
            {
                std::string escaped;
                for (char c: result) {
                    if (c == '\n') escaped += "\\n";
                    else if (c == '\r')
                        escaped += "\\r";
                    else if (c == '\t')
                        escaped += "\\t";
                    else
                        escaped += c;
                }
                std::cout << "[TinyCoder] Rendered prompt (" << result.size()
                          << " chars): \"" << escaped << "\"" << std::endl;
            }
            return result;
        }

        // Use the dedicated Jinja template renderer
        std::string rendered = ChatTemplateRenderer::render(config_.chatTemplate, messages, addGenerationPrompt);
        rendered = applyRefWrap(rendered);
        // Print rendered prompt with escaped newlines for clarity
        {
            std::string escaped;
            for (char c: rendered) {
                if (c == '\n') escaped += "\\n";
                else if (c == '\r')
                    escaped += "\\r";
                else if (c == '\t')
                    escaped += "\\t";
                else
                    escaped += c;
            }
            std::cout << "[TinyCoder] Rendered prompt (" << rendered.size() << " chars): \"" << escaped << "\"" << std::endl;
        }
        return rendered;
    }

    void Model::armAbortPredicate(AbortPredicate pred) {
        abortPredicate_ = std::move(pred);
        aborted_ = false;
    }

    bool Model::abortRequested() const {
        if (aborted_) {
            return true;
        }
        if (abortPredicate_ && abortPredicate_()) {
            aborted_ = true;
            return true;
        }
        return false;
    }

    std::vector<int32_t>
    Model::generate(const std::string &prompt, const InferenceParams &params,
                    std::function<bool(int32_t, const std::string &)> callback) {
        if (!loaded_) {
            return {};
        }
        if (abortRequested()) {
            return {};
        }
        if (config_.architecture == ARCH_GLM5_NEXT) {
            return generateGlm5(prompt, params, callback);
        }

        // Clear KV cache to ensure a clean generation state
        clearKVCache();

        // Tokenize prompt
        auto tokens = tokenize(prompt);
        if (tokens.empty()) {
            return {};
        }


        if (tokens.size() > 10)
            std::cout << "...";
        std::cout << std::endl;

        // Prefill (process all prompt tokens at once). Only the last token's
        // logits are needed for sampling, so skip the expensive LM head for all
        // but the last token (the LM head reads the full vocabSize x hiddenSize
        // embedding matrix per token).
        auto tPrefill0 = std::chrono::high_resolution_clock::now();
        auto logits = forward(tokens, false);
        // A cooperative abort during prefill returns an uninitialized (but
        // correctly sized) logits array and leaves kvCache_.pos untouched;
        // bail out before sampling.
        if (abortRequested()) {
            return {};
        }
        // forward() refuses a request that does not fit the window (and a GPU
        // fault with no CPU fallback) by handing back an EMPTY array.  The
        // memcpy below would then read vocabSize floats from a null row: a ~1 MB
        // read at address 0, on the most common public entry point, for any
        // prompt longer than the window.  Name the refusal instead.
        if (logits.size() < static_cast<size_t>(config_.vocabSize)) {
            std::cerr << "[TinyCoder] generate: prompt refused (window "
                      << config_.maxSeqLen << " tokens, prompt " << tokens.size()
                      << ")" << std::endl;
            return {};
        }
        auto tPrefill1 = std::chrono::high_resolution_clock::now();
        auto prefillMs =
                std::chrono::duration_cast<std::chrono::milliseconds>(tPrefill1 - tPrefill0).count();

        // Get the last token's logits.
        // Shape normalization: the CPU engine returns the full [seqLen, vocabSize]
        // array (only the last row is populated when computeAllLogits==false, the
        // rest is uninitialized padding), but the GPU offload engine returns a
        // COMPACT [1, vocabSize] array holding ONLY the last token's row.  Both
        // carry the same vocabSize stride, so always copy from the semantic last
        // row: offset = (size - vocabSize) when the array holds every token row,
        // or 0 when it is already the single-row form.  Indexing lastIdx*vocabSize
        // unconditionally reads past the compact GPU buffer (out-of-bounds host
        // access -> segmentation fault).
        const float *lastRow = logits.size() <= config_.vocabSize
                                       ? logits.data()
                                       : logits.data() +
                                                 (logits.size() - config_.vocabSize);
        tinycoder::Array<float> lastLogits = tinycoder::Array<float>(tinycoder::Shape{config_.vocabSize});
        // memcpy instead of per-element virtual get()/set() (see §4.4).
        std::memcpy(lastLogits.data(), lastRow,
                    static_cast<size_t>(config_.vocabSize) * sizeof(float));

        std::vector<int32_t> penaltyHistory;
        penaltyHistory.reserve(tokens.size() + params.maxTokens);
        penaltyHistory.insert(penaltyHistory.end(), tokens.begin(), tokens.end());

        auto applyRepeatPenalty = [&](tinycoder::Array<float> &logitsArr) {
            if (params.repeatPenalty == 1.0f) {
                return;
            }
            float *logitsPtr = logitsArr.data();
            int32_t startPenalty = std::max(
                    0, static_cast<int32_t>(penaltyHistory.size()) - params.repeatLastN);
            for (int32_t p = startPenalty; p < static_cast<int32_t>(penaltyHistory.size());
                 ++p) {
                int32_t prevToken = penaltyHistory[p];
                float &logit = logitsPtr[prevToken];
                if (logit < 0) {
                    logit = logit * params.repeatPenalty;
                } else {
                    logit = logit / params.repeatPenalty;
                }
            }
        };

        applyRepeatPenalty(lastLogits);
        int32_t nextToken = sampleToken(lastLogits, params);
        std::string tokenText = tokenizer_.decodeToken(nextToken);
        penaltyHistory.push_back(nextToken);

        std::vector<int32_t> generated;
        generated.push_back(nextToken);

        if (!callback(nextToken, tokenText)) {
            return generated;
        }

        // Generate remaining tokens
        auto tGen0 = std::chrono::high_resolution_clock::now();
        // P0 (BENCHMARK_REPORT §5/P0): exact two-pass LM-head top-K pruning.
        // The repeat-penalty history (same window as the repeat-penalty filter
        // below) must always be candidates for exact logits so that pruning never
        // changes the post-penalty sampling distribution for penalized tokens.
        // Pruning only applies to the separate (non-tied) LM head single-token
        // path and only when topK is finite (>= 1).
        std::vector<int32_t> forceInclude;
        for (int32_t i = 1; i < params.maxTokens; ++i) {
            // Cooperative abort between decoded tokens (cheap; complements the
            // per-layer check inside forward()).
            if (abortRequested()) {
                break;
            }
            // A full window ends generation the way n_ctx does in the reference
            // engines: cleanly, with the tokens produced so far.  Without this,
            // the next forward() would be refused and its empty logits would be
            // read as a token id.
            if (kvCache_.pos + 1 > config_.maxSeqLen) {
                break;
            }
            // Forward pass for single token (P0 top-K pruning of the LM head).
            forceInclude.clear();
            if (params.repeatPenalty != 1.0f && !penaltyHistory.empty()) {
                int32_t startPenalty = std::max(
                        0, static_cast<int32_t>(penaltyHistory.size()) - params.repeatLastN);
                for (int32_t p = startPenalty; p < static_cast<int32_t>(penaltyHistory.size());
                     ++p) {
                    forceInclude.push_back(penaltyHistory[p]);
                }
            }
            tinycoder::Array<float> newLogits;
            if (params.topK > 0) {
                newLogits = forward({nextToken}, false, params.topK, &forceInclude);
            } else {
                newLogits = forward({nextToken});
            }

            // A refused forward (window full, GPU fault) returns an empty array;
            // cache-reading it as a token row would read from address 0.  Stop
            // generation cleanly with the tokens produced so far.
            if (newLogits.size() < static_cast<size_t>(config_.vocabSize)) {
                break;
            }
            // Get logits (memcpy instead of per-element virtual get()/set(), see §4.4)
            std::memcpy(lastLogits.data(), newLogits.data(),
                        static_cast<size_t>(config_.vocabSize) * sizeof(float));

            // Apply repetition penalty over the prompt-seeded history window
            // using raw pointer arithmetic instead of per element virtual
            // get()/set() dispatch (see §4.4 / §9.1).
            applyRepeatPenalty(lastLogits);

            nextToken = sampleToken(lastLogits, params);

            // Check for end of generation (multiple EOG tokens for Qwen2.5-Coder)
            if (tokenizer_.isEogToken(nextToken)) {
                break;
            }

            tokenText = tokenizer_.decodeToken(nextToken);
            generated.push_back(nextToken);
            penaltyHistory.push_back(nextToken);

            if (!callback(nextToken, tokenText)) {
                break;
            }
        }
        auto tGen1 = std::chrono::high_resolution_clock::now();
        auto genMs =
                std::chrono::duration_cast<std::chrono::milliseconds>(tGen1 - tGen0).count();

        std::cout << "[TinyCoder] Prefill: " << prefillMs << " ms (" << tokens.size()
                  << " prompt tokens, " << (tokens.size() / (prefillMs / 1000.0f))
                  << " tok/s)" << std::endl;
        std::cout << "[TinyCoder] Generation: " << genMs << " ms (" << generated.size()
                  << " tokens, " << (generated.size() / (genMs / 1000.0f)) << " tok/s)"
                  << std::endl;

        return generated;
    }

}// namespace tinycoder
