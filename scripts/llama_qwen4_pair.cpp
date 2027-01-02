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

// llama_qwen4_pair.cpp — the llama.cpp half of the aligned Qwen4 pair.
//
// It consumes the same prompt-token file as tinycoder_bench --prompt-ids and
// uses the same greedy timing: the first argmax after the prompt and then
// n_gen single-token forwards, with the argmax inside the timed decode.  It is
// deliberately not part of the TinyCoder build; build it against the installed
// llama.cpp CUDA build.  The pair script runs this and tinycoder_bench
// alternately on the same prompt and context.
//
// Usage: llama_qwen4_pair <model.gguf> <prompt-ids.txt> <n_gen> [n_ctx]
//
// Output: pp<N> <tok/s>, tg<M> <tok/s>, tokens <ids...>

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

    constexpr int kThreads = 36;
    constexpr int kMinCtx = 1024;
    constexpr int kBatch = 2048;
    constexpr int kUbatch = 512;

    double nowMs() {
        return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
    }

    int32_t argmax(const float *v, int n) {
        int32_t best = 0;
        float bestVal = v[0];
        for (int i = 1; i < n; ++i) {
            if (v[i] > bestVal) {
                bestVal = v[i];
                best = i;
            }
        }
        return best;
    }

    bool readPrompt(const char *path, int32_t vocab,
                    std::vector<int32_t> &out) {
        std::ifstream f(path);
        if (!f) {
            std::fprintf(stderr, "cannot read prompt file: %s\n", path);
            return false;
        }
        int64_t t = 0;
        while (f >> t) {
            if (t < 0 || t >= vocab) {
                std::fprintf(stderr, "prompt token %lld outside the vocab\n",
                             static_cast<long long>(t));
                return false;
            }
            out.push_back(static_cast<int32_t>(t));
        }
        if (out.empty()) {
            std::fprintf(stderr, "empty prompt file: %s\n", path);
            return false;
        }
        return true;
    }

    struct PassResult {
        double prefillMs = 0.0;
        double decodeMs = 0.0;
        std::vector<int32_t> tokens;
    };

    bool runPass(llama_context *ctx, const std::vector<int32_t> &prompt,
                 int nGen, int vocab, PassResult &result) {
        llama_batch pb = llama_batch_init(
                static_cast<int32_t>(prompt.size()), 0, 1);
        for (size_t i = 0; i < prompt.size(); ++i) {
            pb.token[i] = prompt[i];
            pb.pos[i] = static_cast<int32_t>(i);
            pb.n_seq_id[i] = 1;
            pb.seq_id[i][0] = 0;
            pb.logits[i] = (i + 1 == prompt.size()) ? 1 : 0;
        }
        pb.n_tokens = static_cast<int32_t>(prompt.size());

        const double tPre0 = nowMs();
        if (llama_decode(ctx, pb) != 0) {
            llama_batch_free(pb);
            std::fprintf(stderr, "prompt decode failed\n");
            return false;
        }
        llama_synchronize(ctx);
        const double tPre1 = nowMs();
        const int32_t first = argmax(
                llama_get_logits_ith(ctx, static_cast<int32_t>(prompt.size()) - 1),
                vocab);
        llama_batch_free(pb);

        std::vector<int32_t> tokens;
        tokens.reserve(static_cast<size_t>(nGen) + 1);
        tokens.push_back(first);

        llama_batch db = llama_batch_init(1, 0, 1);
        int32_t tok = first;
        const double tDec0 = nowMs();
        for (int gen = 0; gen < nGen; ++gen) {
            db.n_tokens = 1;
            db.token[0] = tok;
            db.pos[0] = static_cast<int32_t>(prompt.size() + gen);
            db.n_seq_id[0] = 1;
            db.seq_id[0][0] = 0;
            db.logits[0] = 1;
            if (llama_decode(ctx, db) != 0) {
                llama_batch_free(db);
                std::fprintf(stderr, "decode failed at token %d\n", gen);
                return false;
            }
            llama_synchronize(ctx);
            tok = argmax(llama_get_logits_ith(ctx, 0), vocab);
            tokens.push_back(tok);
        }
        const double tDec1 = nowMs();
        llama_batch_free(db);

        result.prefillMs = tPre1 - tPre0;
        result.decodeMs = tDec1 - tDec0;
        result.tokens = std::move(tokens);
        return true;
    }

    // Keep the load-time layer map the two-card audit counts, plus errors; the
    // rest of llama's load log stays suppressed.
    void quietLog(enum ggml_log_level level, const char *text, void *) {
        if (text == nullptr) return;
        if (level == GGML_LOG_LEVEL_ERROR ||
            std::strstr(text, "assigned to device") != nullptr)
            std::fprintf(stderr, "%s", text);
    }

}// namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s model.gguf prompt-ids.txt n_gen [n_ctx]\n",
                     argv[0]);
        return 2;
    }
    const char *modelPath = argv[1];
    const char *promptPath = argv[2];
    const int nGen = std::atoi(argv[3]);
    const int requestedCtx = argc >= 5 ? std::atoi(argv[4]) : kMinCtx;
    if (nGen <= 0) {
        std::fprintf(stderr, "n_gen must be positive\n");
        return 2;
    }

    llama_backend_init();
    llama_log_set(quietLog, nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    llama_model *model = llama_model_load_from_file(modelPath, mp);
    if (model == nullptr) {
        std::fprintf(stderr, "model load failed\n");
        return 2;
    }
    const llama_vocab *vocabPtr = llama_model_get_vocab(model);
    const int vocab = llama_vocab_n_tokens(vocabPtr);
    std::vector<int32_t> prompt;
    if (!readPrompt(promptPath, vocab, prompt)) {
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }
    const int nCtx = std::max(
            std::max(kMinCtx, requestedCtx),
            static_cast<int>(prompt.size()) + nGen + 1);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(nCtx);
    cp.n_batch = kBatch;
    cp.n_ubatch = kUbatch;
    cp.n_threads = kThreads;
    cp.n_threads_batch = kThreads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.offload_kqv = true;
    cp.swa_full = false;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        std::fprintf(stderr, "context init failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }
    llama_set_n_threads(ctx, kThreads, kThreads);

    // One untimed warmup of the same prompt and decode, then a clean measured
    // pass.  This is the llama equivalent of the bench's cold warmup rep.
    PassResult warmup;
    if (!runPass(ctx, prompt, nGen, vocab, warmup)) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    PassResult measured;
    if (!runPass(ctx, prompt, nGen, vocab, measured)) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }

    const double pp = static_cast<double>(prompt.size()) /
                      (measured.prefillMs / 1000.0);
    const double tg = static_cast<double>(nGen) /
                      (measured.decodeMs / 1000.0);
    std::printf("pp%zu %.2f\n", prompt.size(), pp);
    std::printf("tg%d %.2f\n", nGen, tg);
    std::printf("tokens");
    for (const int32_t t: measured.tokens) std::printf(" %d", t);
    std::printf("\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
