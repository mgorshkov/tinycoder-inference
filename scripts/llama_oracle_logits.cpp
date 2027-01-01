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

// llama_oracle_logits.cpp — print llama.cpp's logits for explicit token ids.
//
// This is the oracle half of the glm5-next parity loop: it decodes the same
// token ids through llama.cpp's implementation of the architecture and prints
// every logit.  It is deliberately NOT part of the engine build; it links the
// llama.cpp checkout the comparison is run against.
//
// Build (from the tinycoder tree, with LLAMA_SRC pointing at the checkout):
//
//   LLAMA_SRC=~/git/llama.cpp
//   g++ -O2 -std=c++17 -Wno-deprecated-declarations \
//       -I $LLAMA_SRC/include -I $LLAMA_SRC/ggml/include \
//       scripts/llama_oracle_logits.cpp \
//       -L $LLAMA_SRC/build/bin -lllama -lggml -lggml-base -lggml-cpu \
//       -Wl,-rpath,$LLAMA_SRC/build/bin -o /tmp/llama_oracle_logits
//
// Run:
//   /tmp/llama_oracle_logits /tmp/tiny-glm5.gguf 3 4 5
//
// stdout is "logits N" followed by "id value" per vocabulary entry; the top-5
// goes to stderr.

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.gguf tok [tok...]\n", argv[0]);
        return 2;
    }
    std::vector<int32_t> toks;
    std::string text;
    if (argc >= 4 && std::strcmp(argv[2], "--tokenize") == 0) {
        text = argv[3];
    } else {
        for (int i = 2; i < argc; ++i) toks.push_back(std::atoi(argv[i]));
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) {
        std::fprintf(stderr, "load failed\n");
        return 2;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 4;
    llama_context *ctx = llama_init_from_model(m, cp);
    if (!ctx) {
        std::fprintf(stderr, "ctx failed\n");
        return 2;
    }

    const llama_vocab *vocab = llama_model_get_vocab(m);
    if (!text.empty()) {
        int n = -llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                nullptr, 0, true, true);
        if (n <= 0) {
            std::fprintf(stderr, "tokenize failed\n");
            return 2;
        }
        std::vector<llama_token> tmp(n);
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           tmp.data(), n, true, true);
        if (n <= 0) {
            std::fprintf(stderr, "tokenize failed\n");
            return 2;
        }
        std::printf("tokens %d\n", n);
        for (int i = 0; i < n; ++i) {
            std::printf("%d ", tmp[i]);
            toks.push_back(tmp[i]);
        }
        std::printf("\n");
        std::fprintf(stderr, "tokenized:");
        for (int i = 0; i < n; ++i) {
            char piece[64] = {0};
            int pl = llama_token_to_piece(vocab, tmp[i], piece, sizeof(piece), 0, true);
            if (pl > 0) std::fprintf(stderr, "[%d:%.*s]", tmp[i], pl, piece);
        }
        std::fprintf(stderr, "\n");
    }
    llama_batch b = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i];
        b.pos[i] = static_cast<int32_t>(i);
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
    }
    b.n_tokens = static_cast<int32_t>(toks.size());
    if (llama_decode(ctx, b) != 0) {
        std::fprintf(stderr, "decode failed\n");
        return 2;
    }

    const float *lg = llama_get_logits_ith(ctx, static_cast<int32_t>(toks.size()) - 1);
    const int nv = llama_vocab_n_tokens(vocab);
    std::printf("logits %d\n", nv);
    for (int i = 0; i < nv; ++i) std::printf("%d %.9g\n", i, lg[i]);

    std::vector<int> idx(nv);
    for (int i = 0; i < nv; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int a, int b) { return lg[a] > lg[b]; });
    std::fprintf(stderr, "top5:");
    for (int i = 0; i < 5 && i < nv; ++i) std::fprintf(stderr, " %d(%.6f)", idx[i], lg[idx[i]]);
    std::fprintf(stderr, "\n");

    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
