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

#include "ChatTemplateRenderer.hpp"
#include "Model.hpp"
#include "SpeculativeDecode.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tinycoder {

    namespace {

        /// Escape a rendered prompt for one-line diagnostic output.
        std::string escapePromptForLog(const std::string &s) {
            std::string escaped;
            escaped.reserve(s.size());
            for (char c: s) {
                if (c == '\n') escaped += "\\n";
                else if (c == '\r')
                    escaped += "\\r";
                else if (c == '\t')
                    escaped += "\\t";
                else
                    escaped += c;
            }
            return escaped;
        }

        /// Log only technical metadata by default.  The rendered prompt body is
        /// user content and must not be written to stdout (or stderr) unless the
        /// operator explicitly opts in with TINYCODER_PROMPT_DBG=1.
        void logRenderedPrompt(const std::string &prompt) {
            const char *dbg = std::getenv("TINYCODER_PROMPT_DBG");
            const bool body = dbg != nullptr && dbg[0] != '\0' && dbg[0] != '0';
            if (!body) {
                std::cout << "[TinyCoder] Rendered prompt (" << prompt.size()
                          << " chars)" << std::endl;
                return;
            }
            std::cerr << "[TinyCoder] Rendered prompt (" << prompt.size()
                      << " chars): \"" << escapePromptForLog(prompt) << "\""
                      << std::endl;
        }

        /// Keep DFlash target capture from leaking into later non-spec calls.
        struct DflashCaptureGuard {
            Model *model = nullptr;
            explicit DflashCaptureGuard(Model *m) : model(m) {}
            ~DflashCaptureGuard() {
                if (model != nullptr) model->setDflashCapture(false);
            }
            DflashCaptureGuard(const DflashCaptureGuard &) = delete;
            DflashCaptureGuard &operator=(const DflashCaptureGuard &) = delete;
        };

    }// namespace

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
            logRenderedPrompt(result);
            return result;
        }

        // Muse-Glimmer 1.5 uses a channel/recipient framing
        // (<|start|>role<|message|>...<|eot|>) with a reasoning-strength
        // system block.  The lightweight ChatTemplateRenderer cannot evaluate
        // the ~17 KB Jinja template, so build the same text framing directly.
        // Reasoning strength 8 (the template's "low") keeps the first answer
        // short enough for the text gate, and the generation prompt is the
        // template's bare <|start|>assistant.
        if (config_.architecture == ARCH_MUSE_GLIMMER) {
            std::string instructions;
            size_t first = 0;
            bool haveSystem = false;
            if (!messages.empty() &&
                (messages[0].first == "system" || messages[0].first == "developer")) {
                instructions = messages[0].second;
                first = 1;
                haveSystem = true;
            }
            std::string result = "<|begin_of_text|><|start|>system<|message|>";
            result += "You are an open source large language model trained by Meta "
                      "Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";
            if (haveSystem && !instructions.empty()) {
                result += "\n\n" + instructions;
            }
            result += "\n\nReasoning strength: 8.\n\n"
                      "# Valid recipients: \"self\", \"commentary\", \"user\".";
            for (size_t i = first; i < messages.size(); ++i) {
                const auto &msg = messages[i];
                if (msg.first == "assistant") {
                    result += "<|start|>assistant to=user<|message|>" + msg.second +
                              "<|eot|>";
                } else if (msg.first == "tool") {
                    result += "<|start|>tool<|message|>" + msg.second + "<|eot|>";
                } else {
                    result += "<|start|>user<|message|>" + msg.second + "<|eot|>";
                }
            }
            if (addGenerationPrompt) result += "<|start|>assistant";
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

        // Dory2.0's template is the same Qwen3-style framing with a different
        // empty-think spelling: its `enable_thinking=false` prompt ends in
        // "<think></think>" (no newline) instead of an empty think block.
        // The Jinja template also includes a medium-effort marker the
        // lightweight renderer cannot evaluate, so emit the framing directly.
        if (config_.architecture == ARCH_DORY2) {
            std::string result;
            for (const auto &msg: messages) {
                result += "<|im_start|>" + msg.first + "\n" + msg.second + "<|im_end|>\n";
            }
            if (addGenerationPrompt) {
                result += "<|im_start|>assistant\n<think></think>";
            }
            return result;
        }

        // GigaChat3.1 (deepseek2) carries a Jinja tool-rendering protocol that
        // this engine cannot evaluate; rendering it produced 290 characters of
        // raw macros and a nonsense continuation.  The reference CLI with -p
        // sends the prompt as plain text and the model answers it directly
        // ("The capital of France is Paris."), so a single plain user turn is
        // passed through unchanged.  Dropping role boundaries from a longer
        // dialog would make different conversations render to the same prompt,
        // so role-bearing multi-message dialogs are rejected explicitly; the
        // server surfaces the thrown error instead of silently generating from
        // a prompt that lost its roles.
        if (config_.architecture == ARCH_DEEPSEEK2) {
            if (messages.size() > 1 ||
                (messages.size() == 1 && messages.front().first != "user")) {
                throw std::invalid_argument(
                        "deepseek2 chat formatting does not support role-bearing "
                        "multi-message dialogs; send one plain user message");
            }
            std::string result = messages.empty() ? std::string()
                                                  : messages.front().second;
            logRenderedPrompt(result);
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

        // Qwen3 dense (NVIDIA Nemotron-Cascade-14B-Thinking): the model card's
        // ChatML template with /think on the last user turn and /no_think on
        // the history; its Jinja template carries namespaces and the tool
        // protocol, so the non-tool path is rendered directly.  The empty
        // think block is the engine's qwen35 mechanism for keeping the gate
        // and CLI inside their token budgets; TINYCODER_THINK_PREFILL=0
        // restores thinking-first.
        if (config_.architecture == ARCH_QWEN3) {
            const char *tp = std::getenv("TINYCODER_THINK_PREFILL");
            const bool noThink = (tp == nullptr || tp[0] != '0');
            size_t lastUser = messages.size();
            for (size_t i = messages.size(); i > 0; --i) {
                if (messages[i - 1].first == "user") {
                    lastUser = i - 1;
                    break;
                }
            }
            std::string result;
            if (messages.empty() || messages.front().first != "system") {
                result += "<|im_start|>system\nYou are a helpful and harmless assistant.<|im_end|>\n";
            }
            for (size_t i = 0; i < messages.size(); ++i) {
                const auto &msg = messages[i];
                result += "<|im_start|>" + msg.first + "\n";
                if (msg.first == "assistant") {
                    const size_t close = msg.second.find("</think>");
                    if (close == std::string::npos) {
                        result += msg.second;
                    } else {
                        std::string reasoning = msg.second.substr(0, close);
                        const size_t open = reasoning.rfind("<think>");
                        if (open != std::string::npos) reasoning = reasoning.substr(open + 7);
                        while (!reasoning.empty() && reasoning.front() == '\n')
                            reasoning.erase(reasoning.begin());
                        while (!reasoning.empty() && reasoning.back() == '\n')
                            reasoning.pop_back();
                        std::string answer = msg.second.substr(close + 8);
                        while (!answer.empty() && answer.front() == '\n')
                            answer.erase(answer.begin());
                        result += "<think>\n" + reasoning + "\n</think>\n\n" + answer;
                    }
                } else if (msg.first == "user") {
                    result += msg.second;
                    if (i == lastUser) {
                        result += noThink ? " /no_think" : " /think";
                    } else {
                        result += " /no_think";
                    }
                } else if (msg.first == "system" && i != 0) {
                    result += msg.second + " /no_think";
                } else {
                    result += msg.second;
                }
                result += "<|im_end|>\n";
            }
            if (addGenerationPrompt) {
                result += "<|im_start|>assistant\n";
                if (noThink) result += "<think>\n\n</think>\n\n";
            }
            logRenderedPrompt(result);
            return result;
        }

        // If no chat template is available, fall back to architecture-specific default
        if (config_.chatTemplate.empty()) {
            // Gemma4 always returned above, so this is the Qwen2 /
            // Qwen35MoE / Qwen35 default: <|im_start|>role\n...<|im_end|>\n
            {
                std::string result;
                for (const auto &msg: messages) {
                    result += "<|im_start|>" + msg.first + "\n" + msg.second + "<|im_end|>\n";
                }
                if (addGenerationPrompt) {
                    result += "<|im_start|>assistant\n";
                }
                result = applyRefWrap(result);
                logRenderedPrompt(result);
                return result;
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
            logRenderedPrompt(result);
            return result;
        }

        // Use the dedicated Jinja template renderer
        std::string rendered = ChatTemplateRenderer::render(config_.chatTemplate, messages, addGenerationPrompt);
        rendered = applyRefWrap(rendered);
        logRenderedPrompt(rendered);
        return rendered;
    }

    void Model::setGenerateResult(GenerateStopReason reason, std::string error) {
        lastGenerateStatus_ = reason;
        lastGenerateError_ = std::move(error);
    }

    void Model::armAbortPredicate(AbortPredicate pred) {
        abortPredicate_ = std::move(pred);
        aborted_ = false;
        if (glm5_) {
            if (abortPredicate_) {
                glm5_->armAbortPredicate([this] { return abortRequested(); });
            } else {
                glm5_->armAbortPredicate(nullptr);
            }
        }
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
        lastGenerateError_.clear();
        if (!loaded_) {
            setGenerateResult(GenerateStopReason::Error, "model is not loaded");
            return {};
        }
        if (abortRequested()) {
            setGenerateResult(GenerateStopReason::Cancelled);
            return {};
        }
        if (config_.architecture == ARCH_GLM5_NEXT) {
            return generateGlm5(prompt, params, callback);
        }

        // A previous generation's capture must not leak into this one.
        setDflashCapture(false);
        DflashCaptureGuard dflashGuard(this);

        // Tokenize prompt before touching the KV cache: a repeated prompt can
        // reuse the resident prefix instead of clearing the whole cache.
        auto tokens = tokenize(prompt);
        if (tokens.empty()) {
            setGenerateResult(GenerateStopReason::Error,
                              "prompt tokenized to zero tokens");
            return {};
        }
        size_t kvReuse = 0;
        // Dory2's per-loop GDP/conv state is not part of the truncatable K/V
        // cache (the snapshot/replay path is speculative-only and Dory has no
        // speculation), so a shared prompt prefix cannot be truncated safely:
        // clear and re-prefill instead of continuing from stale recurrent state.
        if (config_.architecture != ARCH_DORY2 &&
            kvCache_.pos > 0 && !lastPromptTokens_.empty()) {
            const size_t limit = std::min({lastPromptTokens_.size(), tokens.size(),
                                           kvCache_.pos});
            while (kvReuse < limit && lastPromptTokens_[kvReuse] == tokens[kvReuse])
                ++kvReuse;
            // Only a proper, non-empty prefix is worth reusing; a full match
            // still needs a prefill forward to produce the last logits.
            if (kvReuse == 0 || kvReuse >= tokens.size()) {
                clearKVCache();
                kvReuse = 0;
            } else {
                truncateKVCache(kvReuse);
            }
        } else {
            clearKVCache();
        }
        lastPromptTokens_ = tokens;


        if (tokens.size() > 10)
            std::cout << "...";
        std::cout << std::endl;

        // Prefill (process all prompt tokens at once). Only the last token's
        // logits are needed for sampling, so skip the expensive LM head for all
        // but the last token (the LM head reads the full vocabSize x hiddenSize
        // embedding matrix per token).
        auto tPrefill0 = std::chrono::high_resolution_clock::now();
        const bool greedy = !(params.temperature > 0.0f);
        const spec::DraftConfig specCfg = spec::draftConfigFromEnv(&params.speculative);
        const bool dflashWanted =
                specCfg.enabled && specCfg.drafter == spec::Drafter::Dflash;
        bool dflashReady = false;
        if (dflashWanted) {
            dflashReady = setDflashCapture(true);
            if (!dflashReady) {
                const char *dbg = std::getenv("TINYCODER_MUSE_DEBUG");
                if (dbg != nullptr && dbg[0] != '\0')
                    std::cerr << "[spec] DFlash capture request failed" << std::endl;
            }
        } else {
            setDflashCapture(false);
        }
        const spec::DraftSelection selection = spec::selectDraftBackend(
                specCfg, speculativeSupported(), speculativeDefaultEnabled(),
                dflashReady, mtpAvailable());
        bool specOn = selection.specOn;
        const bool useDflash = selection.useDflash;
        bool useMtp = selection.useMtp;
        const bool allowNgram = selection.allowNgram;
        // The prompt prefill must happen after target capture is enabled.
        setMtpCapture(useMtp);
        auto logits = forward(std::vector<int32_t>(tokens.begin() + kvReuse, tokens.end()),
                              false);
        // A cooperative abort during prefill returns an uninitialized (but
        // correctly sized) logits array and leaves kvCache_.pos untouched;
        // bail out before sampling.
        if (abortRequested()) {
            setGenerateResult(GenerateStopReason::Cancelled);
            return {};
        }
        // forward() refuses a request that does not fit the window (and a GPU
        // fault with no CPU fallback) by handing back an EMPTY array.  The
        // memcpy below would then read vocabSize floats from a null row: a ~1 MB
        // read at address 0, on the most common public entry point, for any
        // prompt longer than the window.  Report the refusal with its reason.
        if (logits.size() < static_cast<size_t>(config_.vocabSize)) {
            if (contextFull_) {
                setGenerateResult(GenerateStopReason::ContextFull,
                                  "context full: " +
                                          std::to_string(tokens.size()) +
                                          " prompt tokens exceed the " +
                                          std::to_string(config_.maxSeqLen) +
                                          "-token window");
            } else {
                setGenerateResult(
                        GenerateStopReason::Error,
                        lastForwardError_.empty()
                                ? "prefill forward returned no logits for " +
                                          std::to_string(tokens.size()) +
                                          " prompt tokens"
                                : lastForwardError_);
            }
            return {};
        }
        // Native MTP drafter: seed its KV cache from the prompt hidden rows.
        if (specOn && useMtp) {
            (void) mtpSyncCommitted(tokens.size());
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

        // Exact "penalty differs from the default 1.0" test, without a float
        // equality comparison: the penalty is the identity at exactly 1.0.
        const bool repeatPenaltyActive =
                params.repeatPenalty < 1.0f || params.repeatPenalty > 1.0f;

        auto applyRepeatPenaltyTo = [&](tinycoder::Array<float> &logitsArr,
                                        const std::vector<int32_t> &history) {
            if (!repeatPenaltyActive) {
                return;
            }
            float *logitsPtr = logitsArr.data();
            int32_t startPenalty = std::max(
                    0, static_cast<int32_t>(history.size()) - params.repeatLastN);
            for (int32_t p = startPenalty; p < static_cast<int32_t>(history.size());
                 ++p) {
                int32_t prevToken = history[p];
                float &logit = logitsPtr[prevToken];
                if (logit < 0) {
                    logit = logit * params.repeatPenalty;
                } else {
                    logit = logit / params.repeatPenalty;
                }
            }
        };
        auto applyRepeatPenalty = [&](tinycoder::Array<float> &logitsArr) {
            applyRepeatPenaltyTo(logitsArr, penaltyHistory);
        };

        applyRepeatPenalty(lastLogits);
        int32_t nextToken = sampleToken(lastLogits, params);
        // The first sampled token is checked for EOG before any decode,
        // accounting or callback: an EOG first token must produce zero emitted
        // tokens and no callback call (the later tokens already do this).
        if (tokenizer_.isEogToken(nextToken)) {
            setGenerateResult(GenerateStopReason::EndOfText);
            return {};
        }
        std::string tokenText = tokenizer_.decodeToken(nextToken);
        penaltyHistory.push_back(nextToken);

        std::vector<int32_t> generated;
        generated.push_back(nextToken);

        if (callback && !callback(nextToken, tokenText)) {
            setGenerateResult(GenerateStopReason::Cancelled);
            return generated;
        }

        // ---- Speculative decoding (N-gram / suffix lookup drafter) ----
        // Each step drafts up to K tokens from the prompt + generated history,
        // verifies them with ONE multi-token forward (computeAllLogits=true),
        // keeps the accepted prefix, samples the correction/bonus token from
        // the first rejected (or final) logits row, and rolls the KV cache back
        // to the accepted prefix.  With no n-gram match the loop below is the
        // original single-token decode, unchanged.
        std::vector<int32_t> specHistory;
        if (specOn) {
            specHistory.reserve(tokens.size() + params.maxTokens + 1);
            specHistory.insert(specHistory.end(), tokens.begin(), tokens.end());
            specHistory.push_back(nextToken);
        }
        static thread_local std::uniform_real_distribution<float> specUniform(0.0f,
                                                                              1.0f);
        auto drawUniform = [&]() -> float { return specUniform(rng_); };

        // Generate remaining tokens
        auto tGen0 = std::chrono::high_resolution_clock::now();
        // P0 (BENCHMARK_REPORT §5/P0): exact two-pass LM-head top-K pruning.
        // The repeat-penalty history (same window as the repeat-penalty filter
        // below) must always be candidates for exact logits so that pruning never
        // changes the post-penalty sampling distribution for penalized tokens.
        // Pruning only applies to the separate (non-tied) LM head single-token
        // path and only when topK is finite (>= 1).
        std::vector<int32_t> forceInclude;
        int32_t emitted = 1;// generated tokens so far (the first came from prefill)
        GenerateStopReason stopReason = GenerateStopReason::MaxTokens;
        std::string stopError;
        auto requestStop = [&](GenerateStopReason reason, std::string error = {}) {
            stopReason = reason;
            stopError = std::move(error);
        };
        while (emitted < params.maxTokens) {
            // Cooperative abort between decoded tokens (cheap; complements the
            // per-layer check inside forward()).
            if (abortRequested()) {
                requestStop(GenerateStopReason::Cancelled);
                break;
            }
            // A full window ends generation the way n_ctx does in the reference
            // engines: cleanly, with the tokens produced so far.  Without this,
            // the next forward() would be refused and its empty logits would be
            // read as a token id.
            if (kvCache_.pos + 1 > config_.maxSeqLen) {
                requestStop(GenerateStopReason::ContextFull,
                            "context full: reached the " +
                                    std::to_string(config_.maxSeqLen) + "-token window");
                break;
            }

            // ---- draft (N-gram suffix lookup) ----
            std::vector<int32_t> draft;
            if (specOn) {
                const size_t windowRoom =
                        config_.maxSeqLen > kvCache_.pos
                                ? static_cast<size_t>(config_.maxSeqLen) - kvCache_.pos
                                : 0;
                const int32_t budgetLeft = params.maxTokens - emitted;
                uint32_t k = useDflash ? specCfg.dflashMaxDraft : specCfg.maxDraft;
                // A step emits and feeds at most K+1 tokens.
                if (budgetLeft <= 1) {
                    k = 0;
                } else if (static_cast<int32_t>(k) + 1 > budgetLeft) {
                    k = static_cast<uint32_t>(budgetLeft - 1);
                }
                if (static_cast<size_t>(k) + 1 > windowRoom) {
                    k = windowRoom > 0 ? static_cast<uint32_t>(windowRoom - 1) : 0;
                }
                if (k > 0) {
                    if (useDflash) {
                        draft = dflashDraft(nextToken, k);
                    } else if (useMtp && mtpAvailable()) {
                        draft = mtpDraft(nextToken, k);
                    }
                    if (draft.empty() && allowNgram) {
                        draft = spec::ngramDraft(specHistory, k, specCfg.minMatch,
                                                 specCfg.maxMatch);
                    }
                }
            }

            if (draft.empty()) {
                // Forward pass for single token (P0 top-K pruning of the LM head).
                forceInclude.clear();
                if (repeatPenaltyActive && !penaltyHistory.empty()) {
                    int32_t startPenalty = std::max(
                            0, static_cast<int32_t>(penaltyHistory.size()) -
                                       params.repeatLastN);
                    for (int32_t p = startPenalty;
                         p < static_cast<int32_t>(penaltyHistory.size()); ++p) {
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
                // cache-reading it as a token row would read from address 0.  Classify
                // the refusal instead of treating it as a clean token-budget stop.
                if (newLogits.size() < static_cast<size_t>(config_.vocabSize)) {
                    if (abortRequested()) {
                        requestStop(GenerateStopReason::Cancelled);
                    } else if (contextFull_) {
                        requestStop(GenerateStopReason::ContextFull,
                                    "context full: reached the " +
                                            std::to_string(config_.maxSeqLen) +
                                            "-token window");
                    } else {
                        requestStop(
                                GenerateStopReason::Error,
                                lastForwardError_.empty()
                                        ? "decode forward returned no logits for the next token"
                                        : lastForwardError_);
                    }
                    break;
                }
                // The pending token was fed and committed: keep the native
                // MTP KV cache aligned with the target prefix (MTP opt-in).
                if (specOn && useMtp) {
                    (void) mtpSyncCommitted(1);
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
                    requestStop(GenerateStopReason::EndOfText);
                    break;
                }

                tokenText = tokenizer_.decodeToken(nextToken);
                generated.push_back(nextToken);
                penaltyHistory.push_back(nextToken);
                if (specOn) specHistory.push_back(nextToken);
                ++emitted;

                if (callback && !callback(nextToken, tokenText)) {
                    requestStop(GenerateStopReason::Cancelled);
                    break;
                }
                continue;
            }

            // ---- verification pass over [pending, draft...] ----
            const size_t posBefore = kvCache_.pos;
            std::vector<int32_t> verifyTokens;
            verifyTokens.reserve(draft.size() + 1);
            verifyTokens.push_back(nextToken);
            verifyTokens.insert(verifyTokens.end(), draft.begin(), draft.end());
            // Hybrid recurrent models (qwen35/qwen35moe/qwen4exp) need a state
            // snapshot before the multi-token verification forward so a
            // rejected draft can be rolled back without replaying from 0.
            saveRecurrentSnapshot();
            tinycoder::Array<float> allLogits = forward(verifyTokens, true);
            const size_t vocab = config_.vocabSize;
            if (allLogits.size() < verifyTokens.size() * vocab) {
                // Verification refused (window full / GPU fault / abort).
                // forward() leaves the position untouched on refusal; report
                // the failure instead of quietly falling back.
                if (abortRequested()) {
                    requestStop(GenerateStopReason::Cancelled);
                } else if (contextFull_) {
                    requestStop(GenerateStopReason::ContextFull,
                                "context full: verification batch does not fit the " +
                                        std::to_string(config_.maxSeqLen) +
                                        "-token window");
                } else {
                    requestStop(GenerateStopReason::Error,
                                lastForwardError_.empty()
                                        ? "verification forward returned incomplete logits"
                                        : lastForwardError_);
                }
                truncateKVCache(posBefore);
                setDflashCapture(false);
                specOn = false;
                break;
            }

            // Verification walks the rows in order; workHistory tracks the
            // tokens generated up to each row for the repeat penalty.
            std::vector<int32_t> workHistory = penaltyHistory;
            const uint32_t drafts = static_cast<uint32_t>(draft.size());
            uint32_t accepted = 0;// draft tokens committed so far
            bool stopped = false;
            bool rejected = false;
            int32_t correction = -1;
            for (uint32_t j = 0; j < drafts; ++j) {
                const float *row =
                        allLogits.data() + static_cast<size_t>(j) * vocab;
                tinycoder::Array<float> rowLogits(tinycoder::Shape{vocab});
                std::memcpy(rowLogits.data(), row, vocab * sizeof(float));
                applyRepeatPenaltyTo(rowLogits, workHistory);
                if (greedy) {
                    // Exact greedy speculative verification: accept a draft
                    // token iff it equals this row's argmax, otherwise use the
                    // argmax as the correction.  No RNG draw is consumed.
                    const int32_t chosen = sampleToken(rowLogits, params);
                    const int32_t cand = draft[j];
                    if (chosen == cand) {
                        if (tokenizer_.isEogToken(cand)) {
                            requestStop(GenerateStopReason::EndOfText);
                            stopped = true;
                            break;
                        }
                        accepted = j + 1;
                        tokenText = tokenizer_.decodeToken(cand);
                        generated.push_back(cand);
                        penaltyHistory.push_back(cand);
                        workHistory.push_back(cand);
                        if (specOn) specHistory.push_back(cand);
                        ++emitted;
                        if (callback && !callback(cand, tokenText)) {
                            requestStop(GenerateStopReason::Cancelled);
                            stopped = true;
                            break;
                        }
                        continue;
                    }
                    correction = chosen;
                    rejected = true;
                    break;
                }
                tinycoder::Array<float> probs =
                        applySamplingParams(rowLogits, params);
                const int32_t cand = draft[j];
                const float pc = probs.data()[cand];
                // Deterministic drafter (point mass q(cand) = 1): accept with
                // probability min(1, p(cand)/1) = p(cand).  On rejection sample
                // the residual distribution p restricted to tokens != cand,
                // renormalized — exact speculative sampling, so the emitted
                // distribution matches the non-speculative sampler.
                if (drawUniform() < pc) {
                    if (tokenizer_.isEogToken(cand)) {
                        // Accepted EOG: normal decoding stops before emitting it.
                        requestStop(GenerateStopReason::EndOfText);
                        stopped = true;
                        break;
                    }
                    accepted = j + 1;
                    tokenText = tokenizer_.decodeToken(cand);
                    generated.push_back(cand);
                    penaltyHistory.push_back(cand);
                    workHistory.push_back(cand);
                    if (specOn) specHistory.push_back(cand);
                    ++emitted;
                    if (callback && !callback(cand, tokenText)) {
                        requestStop(GenerateStopReason::Cancelled);
                        stopped = true;
                        break;
                    }
                    continue;
                }
                const double remain = 1.0 - static_cast<double>(pc);
                int32_t chosen = -1;
                if (remain > 0.0) {
                    const double target =
                            static_cast<double>(drawUniform()) * remain;
                    double cum = 0.0;
                    for (size_t t = 0; t < vocab; ++t) {
                        if (static_cast<int32_t>(t) == cand) continue;
                        cum += static_cast<double>(probs.data()[t]);
                        if (cum > target) {
                            chosen = static_cast<int32_t>(t);
                            break;
                        }
                    }
                }
                if (chosen < 0) {
                    // Numerical fallback: argmax over the allowed tokens.
                    float best = -std::numeric_limits<float>::infinity();
                    for (size_t t = 0; t < vocab; ++t) {
                        if (static_cast<int32_t>(t) == cand) continue;
                        if (probs.data()[t] > best) {
                            best = probs.data()[t];
                            chosen = static_cast<int32_t>(t);
                        }
                    }
                }
                correction = chosen;
                rejected = true;
                break;
            }

            // The verification forward committed [pending, accepted drafts]
            // (accepted + 1 rows, or drafts + 1 when every draft was accepted).
            // Both DFlash target-feature ingestion and MTP bookkeeping happen
            // before truncateKVCache(), whose hybrid rollback replay overwrites
            // the captured hidden rows.
            const size_t committed =
                    spec::committedRowsAfterVerify(rejected, stopped, accepted, drafts);
            if (specOn && useDflash) {
                if (!dflashSyncCommitted(committed)) {
                    // Never let a stale DFlash context poison the next target
                    // step; fall back to the normal single-token path.
                    setDflashCapture(false);
                    specOn = false;
                }
            }
            if (specOn && useMtp) {
                (void) mtpSyncCommitted(committed);
            }

            if (stopped) {
                // EOG / callback stop: keep KV at the committed prefix.
                truncateKVCache(posBefore + 1 + accepted);
                break;
            }
            if (rejected) {
                // Keep [pending, accepted drafts); the rejected drafts are
                // dropped from the cache and the correction token is not fed.
                truncateKVCache(posBefore + 1 + accepted);
                nextToken = correction;
                if (tokenizer_.isEogToken(nextToken)) {
                    requestStop(GenerateStopReason::EndOfText);
                    break;
                }
                tokenText = tokenizer_.decodeToken(nextToken);
                generated.push_back(nextToken);
                penaltyHistory.push_back(nextToken);
                if (specOn) specHistory.push_back(nextToken);
                ++emitted;
                if (callback && !callback(nextToken, tokenText)) {
                    requestStop(GenerateStopReason::Cancelled);
                    break;
                }
                continue;
            }

            // All drafts accepted: sample the bonus token from the last row.
            {
                const float *row =
                        allLogits.data() + static_cast<size_t>(drafts) * vocab;
                tinycoder::Array<float> rowLogits(tinycoder::Shape{vocab});
                std::memcpy(rowLogits.data(), row, vocab * sizeof(float));
                applyRepeatPenaltyTo(rowLogits, workHistory);
                nextToken = sampleToken(rowLogits, params);
            }
            if (tokenizer_.isEogToken(nextToken)) {
                // Keep the accepted drafts (they are committed); the bonus token
                // is not fed and generation ends.
                requestStop(GenerateStopReason::EndOfText);
                truncateKVCache(posBefore + 1 + drafts);
                break;
            }
            tokenText = tokenizer_.decodeToken(nextToken);
            generated.push_back(nextToken);
            penaltyHistory.push_back(nextToken);
            if (specOn) specHistory.push_back(nextToken);
            ++emitted;
            // All drafts accepted: the cache already holds the committed
            // prefix (pending + drafts); the snapshot is no longer needed.
            clearRecurrentSnapshot();
            if (callback && !callback(nextToken, tokenText)) {
                requestStop(GenerateStopReason::Cancelled);
                truncateKVCache(posBefore + 1 + drafts);
                break;
            }
        }
        setGenerateResult(stopReason, stopError);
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
