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

// ModelGlm5.cpp
//
// Model-side wrapper around the verified Glm5Engine reference forward.  The
// math is the same code as tools/glm5_forward_probe.cpp; keep the two in step
// until the probe becomes a thin CLI over this engine.
//
// Scope today: text-only, CPU, <=2048-token contexts.  Attention is the k-pool
// sparse indexer path (lightning-indexer scoring, top-k pool selection and the
// tail mask) for every MLA layer; the MTP block and vision are ignored.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "GGMLDequantize.hpp"
#include "Glm5Engine.hpp"
#include "Glm5Gpu.hpp"
#include "Model.hpp"
#include "SIMDMatMulVec.hpp"
#include "Tokenizer.hpp"

namespace tinycoder {

    namespace {

        // A weight tensor as it sits in the GGUF: raw block data plus the row
        // geometry needed to dequantize one row at a time.  Rows are dequantized
        // on demand, never materialised, so a 102 GB checkpoint stays file-backed.
        struct W {
            const uint8_t *p = nullptr;
            int rows = 0;
            int cols = 0;
            uint32_t type = GGML_TYPE_F32;

            size_t rowBytes() const {
                const uint32_t bs = ggmlBlockSize(type);
                return static_cast<size_t>(cols / bs) * ggmlTypeSize(type);
            }
            W slice(int idx, int r, int c) const {
                return W{p + static_cast<size_t>(idx) * rows * rowBytes(), r, c, type};
            }
        };

        struct Layer {
            bool kda = false;
            bool dense = false;

            float *attn_norm = nullptr;
            float *ffn_norm = nullptr;
            W hc_attn_fn, hc_ffn_fn;
            float *hc_attn_base = nullptr, *hc_attn_scale = nullptr;
            float *hc_ffn_base = nullptr, *hc_ffn_scale = nullptr;

            // KDA
            W wq, wk, wv, wo, f_a, f_b, g_a, g_b, beta;
            const float *conv_q = nullptr, *conv_k = nullptr, *conv_v = nullptr;
            float *ssm_a = nullptr, *dt_bias = nullptr, *o_norm = nullptr;

            // MLA (noPE)
            W q_a, q_b, kv_a, k_b, v_b;
            float *q_a_norm = nullptr, *kv_a_norm = nullptr;

            // k-pool indexer: per-token query/key/pool gate, the lightning-indexer
            // head weights and the position bias added to the pool gate.
            W idx_q_b, idx_k, idx_gate, idx_proj;
            float *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;
            float *idx_ape = nullptr;

            // dense FFN
            W ffn_gate, ffn_up, ffn_down;

            // MoE
            W gate_inp;
            float *exp_bias = nullptr;
            W shexp_gate, shexp_up, shexp_down;
            W exps_gate, exps_up, exps_down;

            std::vector<float> conv_state[3];
            std::vector<float> rec_state;
            std::vector<std::vector<float>> kv;
            // Per-token indexer key (Normalised) and pool gate, and the pooled key
            // of every completed pool.  A pool is kpool consecutive tokens starting
            // at the sequence's first token, mirroring llama.cpp's kpool layout.
            std::vector<std::vector<float>> idx_keys, idx_gates;
            std::vector<std::vector<float>> pool_k;
        };

        struct Glm5 {
            const GGUFLoader *loader = nullptr;
            uint32_t n_embd = 0, n_layer = 0, n_head = 0, head_dim = 0, d_inner = 0;
            uint32_t hc = 0, hc_mix = 0;
            uint32_t q_lora = 0, kv_lora = 0, qk_nope = 0, v_head = 0;
            uint32_t n_ff = 0, n_exp = 0, n_exp_used = 0, ff_exp = 0;
            uint32_t vocab = 0, dense_lead = 0;
            uint32_t idx_heads = 0, idx_dim = 0, idx_kpool = 0, idx_top_k = 0;
            float rms_eps = 1e-5f;
            float norm_eps = 1e-5f;
            float hc_eps = 1e-6f;
            uint32_t hc_iters = 20;
            float kda_lower = -5.0f;
            float exp_scale = 1.0f;
            bool exp_norm = true;
            std::vector<float> clamp_exp, clamp_shexp;
            W tok_embd;
            float *out_norm = nullptr;
            W out;
            std::vector<Layer> layers;
        };

        // Thrown by the tensor lookup helpers and caught at the top of
        // Glm5Engine::load(), which converts it to a false return plus the
        // descriptive error.  The previous helpers called std::exit(2), so a
        // truncated or mismatched checkpoint terminated the host process
        // instead of failing the model load.
        struct Glm5LoadError : std::runtime_error {
            explicit Glm5LoadError(const std::string &message)
                : std::runtime_error(message) {}
        };

        float *vec(const GGUFLoader &l, const std::string &name, uint32_t n) {
            const TensorInfo *ti = l.getTensorInfo(name);
            if (!ti) {
                throw Glm5LoadError("glm5-next: missing tensor '" + name +
                                    "' (required F32 vector of length " +
                                    std::to_string(n) + ")");
            }
            if (ti->type != GGML_TYPE_F32) {
                throw Glm5LoadError("glm5-next: tensor '" + name +
                                    "' has unsupported type " +
                                    std::to_string(ti->type) + ", expected F32");
            }
            if (ti->shape.empty() || ti->shape[0] != n) {
                throw Glm5LoadError(
                        "glm5-next: tensor '" + name + "' shape mismatch: got " +
                        std::to_string(ti->shape.empty() ? size_t{0} : ti->shape[0]) +
                        ", expected " + std::to_string(n));
            }
            const float *p = reinterpret_cast<const float *>(l.getTensor(name));
            if (p == nullptr) {
                throw Glm5LoadError("glm5-next: tensor '" + name +
                                    "' has no readable data");
            }
            return const_cast<float *>(p);
        }

        const float *rawF32(const GGUFLoader &l, const std::string &name, size_t n) {
            const TensorInfo *ti = l.getTensorInfo(name);
            if (!ti) {
                throw Glm5LoadError("glm5-next: missing tensor '" + name +
                                    "' (required F32 tensor of " +
                                    std::to_string(n) + " elements)");
            }
            if (ti->type != GGML_TYPE_F32) {
                throw Glm5LoadError("glm5-next: tensor '" + name +
                                    "' has unsupported type " +
                                    std::to_string(ti->type) + ", expected F32");
            }
            size_t elems = 1;
            for (auto d: ti->shape) elems *= d;
            if (elems != n) {
                throw Glm5LoadError("glm5-next: tensor '" + name +
                                    "' shape mismatch: got " +
                                    std::to_string(elems) + " elements, expected " +
                                    std::to_string(n));
            }
            const float *p = reinterpret_cast<const float *>(l.getTensor(name));
            if (p == nullptr) {
                throw Glm5LoadError("glm5-next: tensor '" + name +
                                    "' has no readable data");
            }
            return p;
        }

        W weight(const GGUFLoader &l, const std::string &name, int rows, int cols) {
            const TensorInfo *ti = l.getTensorInfo(name);
            if (!ti) {
                throw Glm5LoadError("glm5-next: missing tensor '" + name + "'");
            }
            if (ti->shape.empty()) {
                throw Glm5LoadError("glm5-next: tensor '" + name +
                                    "' has an empty shape");
            }
            W w;
            w.cols = static_cast<int>(ti->shape[0]);
            w.rows = ti->shape.size() > 1 ? static_cast<int>(ti->shape[1]) : 1;
            w.p = reinterpret_cast<const uint8_t *>(l.getTensor(name));
            w.type = ti->type;
            if (w.p == nullptr) {
                throw Glm5LoadError("glm5-next: tensor '" + name +
                                    "' has no readable data");
            }
            if ((rows && w.rows != rows) || (cols && w.cols != cols)) {
                throw Glm5LoadError(
                        "glm5-next: tensor '" + name + "' shape mismatch: got [" +
                        std::to_string(w.rows) + "," + std::to_string(w.cols) +
                        "], expected [" + std::to_string(rows) + "," +
                        std::to_string(cols) + "]");
            }
            return w;
        }

        inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

        void dequantRow(const W &w, int r, float *out) {
            const uint32_t bs = ggmlBlockSize(w.type);
            const uint32_t ts = ggmlTypeSize(w.type);
            const uint8_t *row = w.p + static_cast<size_t>(r) * w.rowBytes();
            if (w.type == GGML_TYPE_F32) {
                std::memcpy(out, row, sizeof(float) * w.cols);
                return;
            }
            float buf[256];
            for (int c = 0; c < w.cols; c += bs) {
                GGMLDequantize::dequantizeBlock(w.type, row + static_cast<size_t>(c / bs) * ts,
                                                buf, bs);
                const int n = std::min<int>(bs, w.cols - c);
                std::memcpy(out + c, buf, sizeof(float) * n);
            }
        }

        float dotRow(const W &w, int r, const float *x) {
            const uint32_t bs = ggmlBlockSize(w.type);
            const uint32_t ts = ggmlTypeSize(w.type);
            const uint8_t *row = w.p + static_cast<size_t>(r) * w.rowBytes();
            if (w.type == GGML_TYPE_F32) {
                const float *fp = reinterpret_cast<const float *>(row);
                float s = 0.0f;
                for (int c = 0; c < w.cols; ++c) s += fp[c] * x[c];
                return s;
            }
            // Fused block dot where the engine has a float-activation kernel: no
            // dequantised row is materialised and the kernel is vectorised.
            auto fused = [&](const uint8_t *blk, const float *xb) -> float {
                switch (w.type) {
                    case GGML_TYPE_Q4_K:
                        return GGMLDequantize::dotProductQ4_K(blk, xb);
                    case GGML_TYPE_Q5_K:
                        return GGMLDequantize::dotProductQ5_K(blk, xb);
                    case GGML_TYPE_Q6_K:
                        return GGMLDequantize::dotProductQ6_K(blk, xb);
                    case GGML_TYPE_Q8_0:
                        return GGMLDequantize::dotProductQ8_0(blk, xb);
                    case GGML_TYPE_Q8_K:
                        return GGMLDequantize::dotProductQ8_K(blk, xb);
                    case GGML_TYPE_IQ2_XXS:
                        return GGMLDequantize::dotProductIQ2_XXS(blk, xb);
                    case GGML_TYPE_IQ4_XS:
                        return GGMLDequantize::dotProductIQ4_XS(blk, xb);
                    default:
                        return 0.0f;
                }
            };
            const bool hasFused =
                    w.type == GGML_TYPE_Q4_K || w.type == GGML_TYPE_Q5_K ||
                    w.type == GGML_TYPE_Q6_K || w.type == GGML_TYPE_Q8_0 ||
                    w.type == GGML_TYPE_Q8_K || w.type == GGML_TYPE_IQ2_XXS ||
                    w.type == GGML_TYPE_IQ4_XS;
            if (hasFused && std::getenv("GLM5_NO_FUSED") == nullptr) {
                float acc = 0.0f;
                for (int c = 0; c < w.cols; c += bs) {
                    acc += fused(row + static_cast<size_t>(c / bs) * ts, x + c);
                }
                return acc;
            }
            float buf[256];
            float acc = 0.0f;
            for (int c = 0; c < w.cols; c += bs) {
                GGMLDequantize::dequantizeBlock(w.type, row + static_cast<size_t>(c / bs) * ts,
                                                buf, bs);
                const int n = std::min<int>(bs, w.cols - c);
                for (int i = 0; i < n; ++i) acc += buf[i] * x[c + i];
            }
            return acc;
        }

        void matvec(const W &w, const float *x, float *y) {
            // Rows are independent and dotRow is read-only; the layer loop is
            // stateful and stays serial.
#pragma omp parallel for schedule(static) if (w.rows >= 64)
            for (int r = 0; r < w.rows; ++r) y[r] = dotRow(w, r, x);
        }

        // y[t][r] = dot(W row r, x[t]) for every prompt token t.  Each row is
        // dequantised once into a thread-local buffer and then dotted with all
        // `nt` token vectors, so the read plus the dequantisation are paid once
        // per prompt instead of once per token.  The dot itself is the engine's
        // SIMD float kernel (runtime-dispatched AVX2/AVX-512).  Output is
        // row-major [t][rows], contiguous.
        void matmulBatch(const W &w, const std::vector<const float *> &x, float *y,
                         int nt) {
            if (nt <= 0) return;
#pragma omp parallel if (w.rows >= 64)
            {
                std::vector<float> row(static_cast<size_t>(w.cols));
#pragma omp for schedule(static)
                for (int r = 0; r < w.rows; ++r) {
                    dequantRow(w, r, row.data());
                    for (int t = 0; t < nt; ++t)
                        y[static_cast<size_t>(t) * w.rows + r] =
                                dotProductFMA(x[t], row.data(),
                                              static_cast<uint32_t>(w.cols));
                }
            }
        }

        // y = x / sqrt(mean(x^2) + eps), then * w when w != nullptr.
        void rmsnorm(const float *x, const float *w, int n, float eps, float *y) {
            double ss = 0.0;
            for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
            const float inv = 1.0f / std::sqrt(float(ss) / n + eps);
            for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
        }

        // llama.cpp build_gdn_l2_norm: rms_norm(x, eps/n) * 1/sqrt(n).
        void l2norm(const float *x, int n, float eps, float *y) {
            double ss = 0.0;
            for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
            const float inv = 1.0f / std::sqrt(float(ss) + eps);
            for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
        }

        // ggml_norm: mean/variance over n, then * weight + bias.  This is
        // LLM_NORM, which is what the indexer key uses (not an RMS norm).
        void layerNorm(const float *x, const float *w, const float *b, int n,
                       float eps, float *y) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += x[i];
            const float mean = float(sum / n);
            double var = 0.0;
            for (int i = 0; i < n; ++i) {
                const double d = double(x[i]) - mean;
                var += d * d;
            }
            const float scale = 1.0f / std::sqrt(float(var / n) + eps);
            for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * scale * w[i] + b[i];
        }

        // llama.cpp's pool count: max(64, pad(n_pool + 1, 64)), the last padded
        // pool is always unused.  n_top_pool = min(n_pool, top_k / kpool).
        uint32_t kpoolPad(uint32_t n_pool) {
            return std::max<uint32_t>(64u, (n_pool + 1u + 63u) / 64u * 64u);
        }

        void swigluClamp(const float *gate, const float *up, int n, float limit, float *y) {
            for (int i = 0; i < n; ++i) {
                const float g = std::min(gate[i], limit);
                const float u = std::max(-limit, std::min(up[i], limit));
                y[i] = (g * sigmoid(g)) * u;
            }
        }

        void swigluPlain(const float *gate, const float *up, int n, float *y) {
            for (int i = 0; i < n; ++i) y[i] = (gate[i] * sigmoid(gate[i])) * up[i];
        }

        // Hyper-connection pre, scalar half: turns the hc_mix projection outputs
        // into cur (n_embd), post (hc) and comb (hc*hc).  Split out so prefill can
        // batch the projection over the prompt and still run this identical code
        // per token.
        void hcPreFromMixes(const Glm5 &g, const float *x, const float *mixes,
                            const float *scale, const float *base,
                            std::vector<float> &cur, std::vector<float> &post,
                            std::vector<float> &comb) {
            const int n = g.n_embd, hc = g.hc;
            std::vector<float> pre(hc);
            post.assign(hc, 0.0f);
            for (int h = 0; h < hc; ++h) pre[h] = sigmoid(mixes[h] * scale[0] + base[h]) + 1e-6f;
            for (int h = 0; h < hc; ++h) post[h] = 2.0f * sigmoid(mixes[hc + h] * scale[1] + base[hc + h]);

            comb.assign(hc * hc, 0.0f);
            for (int dst = 0; dst < hc; ++dst)
                for (int src = 0; src < hc; ++src)
                    comb[dst + hc * src] = mixes[2 * hc + dst + hc * src] * scale[2] + base[2 * hc + dst + hc * src];

            // softmax over dst, per src
            for (int src = 0; src < hc; ++src) {
                float m = -INFINITY;
                for (int dst = 0; dst < hc; ++dst) m = std::max(m, comb[dst + hc * src]);
                float s = 0.0f;
                for (int dst = 0; dst < hc; ++dst) {
                    comb[dst + hc * src] = std::exp(comb[dst + hc * src] - m);
                    s += comb[dst + hc * src];
                }
                for (int dst = 0; dst < hc; ++dst) comb[dst + hc * src] = comb[dst + hc * src] / s + g.hc_eps;
            }

            auto normRowsOverSrc = [&] {
                for (int dst = 0; dst < hc; ++dst) {
                    float s = 0.0f;
                    for (int src = 0; src < hc; ++src) s += comb[dst + hc * src];
                    s += g.hc_eps;
                    for (int src = 0; src < hc; ++src) comb[dst + hc * src] /= s;
                }
            };
            auto normColsOverDst = [&] {
                for (int src = 0; src < hc; ++src) {
                    float s = 0.0f;
                    for (int dst = 0; dst < hc; ++dst) s += comb[dst + hc * src];
                    s += g.hc_eps;
                    for (int dst = 0; dst < hc; ++dst) comb[dst + hc * src] /= s;
                }
            };
            normRowsOverSrc();
            for (uint32_t it = 1; it < g.hc_iters; ++it) {
                normColsOverDst();
                normRowsOverSrc();
            }

            cur.assign(n, 0.0f);
            for (int h = 0; h < hc; ++h)
                for (int i = 0; i < n; ++i) cur[i] += pre[h] * x[h * n + i];
        }

        // Hyper-connection pre, single token.
        void hcPre(const Glm5 &g, const float *x,
                   const W &fn, const float *scale, const float *base,
                   std::vector<float> &cur, std::vector<float> &post,
                   std::vector<float> &comb) {
            const int n = g.n_embd, hc = g.hc, mix = g.hc_mix;
            std::vector<float> flat(n * hc), fv(n * hc);
            for (int h = 0; h < hc; ++h)
                std::memcpy(flat.data() + h * n, x + h * n, sizeof(float) * n);
            rmsnorm(flat.data(), nullptr, n * hc, g.rms_eps, fv.data());
            std::vector<float> mixes(mix);
            matvec(fn, fv.data(), mixes.data());
            hcPreFromMixes(g, x, mixes.data(), scale, base, cur, post, comb);
        }

        // Hyper-connection pre over the whole prompt: one batched projection, then
        // the same scalar half per token.
        void hcPreBatch(const Glm5 &g, const std::vector<std::vector<float>> &xs,
                        const W &fn, const float *scale, const float *base,
                        std::vector<std::vector<float>> &curs,
                        std::vector<std::vector<float>> &posts,
                        std::vector<std::vector<float>> &combs, int nt) {
            const int n = g.n_embd, hc = g.hc, mix = g.hc_mix;
            std::vector<std::vector<float>> fv(nt, std::vector<float>(n * hc));
            std::vector<const float *> xp(nt);
            for (int t = 0; t < nt; ++t) {
                rmsnorm(xs[t].data(), nullptr, n * hc, g.rms_eps, fv[t].data());
                xp[t] = fv[t].data();
            }
            std::vector<float> mixes(static_cast<size_t>(nt) * mix);
            matmulBatch(fn, xp, mixes.data(), nt);
            for (int t = 0; t < nt; ++t)
                hcPreFromMixes(g, xs[t].data(),
                               mixes.data() + static_cast<size_t>(t) * mix, scale,
                               base, curs[t], posts[t], combs[t]);
        }

        void hcPost(const Glm5 &g, const float *cur, const float *residual,
                    const std::vector<float> &post, const std::vector<float> &comb,
                    float *out) {
            const int n = g.n_embd, hc = g.hc;
            for (int dst = 0; dst < hc; ++dst) {
                float *o = out + dst * n;
                for (int i = 0; i < n; ++i) o[i] = cur[i] * post[dst];
                for (int src = 0; src < hc; ++src) {
                    const float c = comb[dst + hc * src];
                    const float *r = residual + src * n;
                    for (int i = 0; i < n; ++i) o[i] += c * r[i];
                }
            }
        }

        void kdaToken(Glm5 &g, Layer &L, const float *q, const float *k,
                      const float *v, const float *fb, const float *g2,
                      const float *beta_raw, float *gated) {
            const int nh = g.n_head, hd = g.head_dim, di = g.d_inner;
            std::vector<float> qc(di), kc(di), vc(di);

            auto conv = [&](const float *in, std::vector<float> &dst,
                            std::vector<float> &st, const float *w) {
                // st holds the last d_conv-1 = 3 inputs, channel-major [3][di].
                std::vector<float> buf(di * 4);
                for (int c = 0; c < di; ++c) {
                    buf[0 * di + c] = st[0 * di + c];
                    buf[1 * di + c] = st[1 * di + c];
                    buf[2 * di + c] = st[2 * di + c];
                    buf[3 * di + c] = in[c];
                    st[0 * di + c] = st[1 * di + c];
                    st[1 * di + c] = st[2 * di + c];
                    st[2 * di + c] = in[c];
                }
                // conv weights are [4,1,d_inner]: index = tap + 4*channel.
                for (int c = 0; c < di; ++c) {
                    float s = 0.0f;
                    for (int t = 0; t < 4; ++t) s += w[c * 4 + t] * buf[t * di + c];
                    dst[c] = s * sigmoid(s);
                }
            };
            conv(q, qc, L.conv_state[0], L.conv_q);
            conv(k, kc, L.conv_state[1], L.conv_k);
            conv(v, vc, L.conv_state[2], L.conv_v);

            std::vector<float> qn(di), kn(di);
            for (int h = 0; h < nh; ++h) {
                l2norm(qc.data() + h * hd, hd, 1e-6f, qn.data() + h * hd);
                l2norm(kc.data() + h * hd, hd, 1e-6f, kn.data() + h * hd);
            }

            std::vector<float> g1(di);
            for (int i = 0; i < di; ++i) g1[i] = fb[i] + L.dt_bias[i];
            for (int h = 0; h < nh; ++h) {
                const float A = L.ssm_a[h];
                for (int i = 0; i < hd; ++i) {
                    const int idx = h * hd + i;
                    const float gv = g1[idx] * A;
                    g1[idx] = g.kda_lower * sigmoid(-gv);
                }
            }

            std::vector<float> beta(nh);
            for (int h = 0; h < nh; ++h) beta[h] = sigmoid(beta_raw[h]);

            const float attn_scale = 1.0f / std::sqrt(float(hd));
            std::vector<float> outv(di);
            for (int h = 0; h < nh; ++h) {
                float *S = L.rec_state.data() + static_cast<size_t>(h) * hd * hd;
                const float *gh = g1.data() + h * hd;
                const float *qh = qn.data() + h * hd;
                const float *kh = kn.data() + h * hd;
                const float *vh = vc.data() + h * hd;
                std::vector<float> delta(hd);
                for (int i = 0; i < hd; ++i) delta[i] = std::exp(gh[i]);
                for (int j = 0; j < hd; ++j) {
                    float *row = S + static_cast<size_t>(j) * hd;
                    for (int i = 0; i < hd; ++i) row[i] *= delta[i];
                }
                for (int j = 0; j < hd; ++j) {
                    const float *row = S + static_cast<size_t>(j) * hd;
                    float s = 0.0f;
                    for (int i = 0; i < hd; ++i) s += row[i] * kh[i];
                    delta[j] = (vh[j] - s) * beta[h];
                }
                for (int j = 0; j < hd; ++j) {
                    float *row = S + static_cast<size_t>(j) * hd;
                    for (int i = 0; i < hd; ++i) row[i] += kh[i] * delta[j];
                }
                for (int j = 0; j < hd; ++j) {
                    const float *row = S + static_cast<size_t>(j) * hd;
                    float s = 0.0f;
                    for (int i = 0; i < hd; ++i) s += row[i] * qh[i];
                    outv[h * hd + j] = s * attn_scale;
                }
            }

            // output RMS norm per head, then sigmoid(g2)
            std::vector<float> normed(di);
            for (int h = 0; h < nh; ++h) {
                float ss = 0.0f;
                for (int i = 0; i < hd; ++i) ss += outv[h * hd + i] * outv[h * hd + i];
                const float inv = 1.0f / std::sqrt(ss / hd + g.rms_eps);
                for (int i = 0; i < hd; ++i)
                    normed[h * hd + i] = outv[h * hd + i] * inv * L.o_norm[i];
            }
            for (int i = 0; i < di; ++i) gated[i] = normed[i] * sigmoid(g2[i]);
        }

        void kdaLayer(Glm5 &g, Layer &L, const float *x, float *out) {
            const int nh = g.n_head, hd = g.head_dim, di = g.d_inner;
            std::vector<float> q(di), k(di), v(di);
            matvec(L.wq, x, q.data());
            matvec(L.wk, x, k.data());
            matvec(L.wv, x, v.data());

            std::vector<float> fa(hd), fb(di), g2(di);
            matvec(L.f_a, x, fa.data());
            matvec(L.f_b, fa.data(), fb.data());
            matvec(L.g_a, x, fa.data());
            matvec(L.g_b, fa.data(), g2.data());
            std::vector<float> beta(nh);
            matvec(L.beta, x, beta.data());
            std::vector<float> gated(di);
            kdaToken(g, L, q.data(), k.data(), v.data(), fb.data(), g2.data(),
                     beta.data(), gated.data());
            matvec(L.wo, gated.data(), out);
        }

        // Batched KDA layer: every linear projection over all prompt tokens, then
        // the conv/recurrence cores in token order.
        void kdaLayerBatch(Glm5 &g, Layer &L,
                           const std::vector<std::vector<float>> &xs,
                           std::vector<std::vector<float>> &outs, int nt) {
            const int n = g.n_embd, nh = g.n_head, hd = g.head_dim, di = g.d_inner;
            std::vector<const float *> xp(nt);
            for (int t = 0; t < nt; ++t) xp[t] = xs[t].data();

            std::vector<float> q(static_cast<size_t>(nt) * di);
            std::vector<float> k(static_cast<size_t>(nt) * di);
            std::vector<float> v(static_cast<size_t>(nt) * di);
            matmulBatch(L.wq, xp, q.data(), nt);
            matmulBatch(L.wk, xp, k.data(), nt);
            matmulBatch(L.wv, xp, v.data(), nt);

            // f_a -> f_b and g_a -> g_b are two chained projections; each stage is
            // one batched pass.  fa is reused for g_a after f_b has consumed it,
            // exactly as the single-token path does.
            std::vector<float> fa(static_cast<size_t>(nt) * hd);
            std::vector<float> fb(static_cast<size_t>(nt) * di);
            std::vector<float> g2(static_cast<size_t>(nt) * di);
            std::vector<const float *> fap(nt);
            matmulBatch(L.f_a, xp, fa.data(), nt);
            for (int t = 0; t < nt; ++t) fap[t] = fa.data() + static_cast<size_t>(t) * hd;
            matmulBatch(L.f_b, fap, fb.data(), nt);
            matmulBatch(L.g_a, xp, fa.data(), nt);
            for (int t = 0; t < nt; ++t) fap[t] = fa.data() + static_cast<size_t>(t) * hd;
            matmulBatch(L.g_b, fap, g2.data(), nt);
            std::vector<float> beta(static_cast<size_t>(nt) * nh);
            matmulBatch(L.beta, xp, beta.data(), nt);

            std::vector<float> gated(static_cast<size_t>(nt) * di);
            for (int t = 0; t < nt; ++t)
                kdaToken(g, L, q.data() + static_cast<size_t>(t) * di,
                         k.data() + static_cast<size_t>(t) * di,
                         v.data() + static_cast<size_t>(t) * di,
                         fb.data() + static_cast<size_t>(t) * di,
                         g2.data() + static_cast<size_t>(t) * di,
                         beta.data() + static_cast<size_t>(t) * nh,
                         gated.data() + static_cast<size_t>(t) * di);

            std::vector<const float *> gp(nt);
            for (int t = 0; t < nt; ++t) gp[t] = gated.data() + static_cast<size_t>(t) * di;
            std::vector<float> outv(static_cast<size_t>(nt) * n);
            matmulBatch(L.wo, gp, outv.data(), nt);
            for (int t = 0; t < nt; ++t)
                outs[t].assign(outv.begin() + static_cast<size_t>(t) * n,
                               outv.begin() + (static_cast<size_t>(t) + 1) * n);
        }

        // Pool the keys of the kpool tokens that end at `pos` (the pool's last
        // member).  llama.cpp: logits = pool_gate + ape, softmax over the pool axis
        // per indexer dimension, then the softmax-weighted sum of the member keys.
        void poolKey(Glm5 &g, Layer &L, int pos) {
            const int dim = static_cast<int>(g.idx_dim), kpool = static_cast<int>(g.idx_kpool);
            std::vector<float> pooled(dim, 0.0f);
            std::vector<float> probs(kpool);
            for (int d = 0; d < dim; ++d) {
                float m = -INFINITY;
                for (int j = 0; j < kpool; ++j) {
                    const int t = pos - kpool + 1 + j;
                    probs[j] = L.idx_gates[t][d] + L.idx_ape[d + dim * j];
                    m = std::max(m, probs[j]);
                }
                float z = 0.0f;
                for (int j = 0; j < kpool; ++j) {
                    probs[j] = std::exp(probs[j] - m);
                    z += probs[j];
                }
                float acc = 0.0f;
                for (int j = 0; j < kpool; ++j) {
                    const int t = pos - kpool + 1 + j;
                    acc += (probs[j] / z) * L.idx_keys[t][d];
                }
                pooled[d] = acc;
            }
            L.pool_k.push_back(std::move(pooled));
        }

        void mlaToken(Glm5 &g, Layer &L, const float *q, const float *iq,
                      const float *ik, const float *ig, const float *w,
                      const float *kvn, float *vv) {
            const int nh = g.n_head, qk = g.qk_nope, vl = g.kv_lora, vh = g.v_head;
            const int idx_heads = static_cast<int>(g.idx_heads);
            const int idx_dim = static_cast<int>(g.idx_dim);
            const int kpool = static_cast<int>(g.idx_kpool);
            L.kv.emplace_back(kvn, kvn + vl);
            L.idx_keys.emplace_back(ik, ik + idx_dim);
            L.idx_gates.emplace_back(ig, ig + idx_dim);

            const int T = static_cast<int>(L.kv.size());
            const int pos = T - 1;

            // The token that lands on a pool boundary completes its pool.
            if ((pos + 1) % kpool == 0) poolKey(g, L, pos);

            // ---- sparse pool selection (llama.cpp build_kpool_select) ----
            // Every complete pool ends at or before this token, so all of them are
            // visible; earlier (incomplete) pool slots are the -INFINITY padding.
            const int nv = static_cast<int>(L.pool_k.size());
            const uint32_t n_pool = kpoolPad(static_cast<uint32_t>(nv));
            const int n_top_pool = static_cast<int>(
                    std::min<uint32_t>(n_pool, g.idx_top_k / g.idx_kpool));

            std::vector<float> wl(idx_heads);
            std::memcpy(wl.data(), w, sizeof(float) * idx_heads);
            const float wscale = 1.0f / std::sqrt(float(idx_dim * idx_heads));
            for (int h = 0; h < idx_heads; ++h) wl[h] *= wscale;

            // Lightning indexer: sum over heads of relu(iq . pooled) * weight.
            std::vector<float> score(n_pool, -INFINITY);
            for (int j = 0; j < nv; ++j) {
                float s = 0.0f;
                for (int h = 0; h < idx_heads; ++h) {
                    const float *qh = iq + static_cast<size_t>(h) * idx_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_dim; ++d) dot += qh[d] * L.pool_k[j][d];
                    s += std::max(dot, 0.0f) * wl[h];
                }
                score[j] = s;
            }
            // Same comparator/selection as ggml_top_k; padded and invisible pools
            // carry -INFINITY and are dropped by the mask, as in fused_top_k_mask.
            std::vector<int> order(n_pool);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + n_top_pool, order.end(),
                              [&](int a, int b) { return score[a] > score[b]; });

            std::vector<char> visible(T, 0);
            for (int k = 0; k < n_top_pool; ++k) {
                const int j = order[k];
                if (!(score[j] > -INFINITY)) continue;
                for (int m = 0; m < kpool; ++m) visible[static_cast<size_t>(j) * kpool + m] = 1;
            }
            // Incomplete tail: the last (pos + 1) % kpool tokens, current one first.
            const int n_tail = (pos + 1) % kpool;
            for (int k = 0; k < n_tail; ++k) visible[pos - k] = 1;

            std::vector<float> attn(nh * vl);
            const float scale = 1.0f / std::sqrt(float(qk));
            for (int h = 0; h < nh; ++h) {
                std::vector<float> qa(vl);
                const W kh = L.k_b.slice(h, vl, qk);
                std::vector<float> krow(qk);
                for (int r = 0; r < vl; ++r) {
                    dequantRow(kh, r, krow.data());
                    float s = 0.0f;
                    for (int d = 0; d < qk; ++d) s += krow[d] * q[d + qk * h];
                    qa[r] = s;
                }
                std::vector<float> scores(T, 0.0f);
                float m = -INFINITY;
                for (int t = 0; t < T; ++t) {
                    if (!visible[t]) continue;
                    float s = 0.0f;
                    for (int k = 0; k < vl; ++k) s += qa[k] * L.kv[t][k];
                    scores[t] = s * scale;
                    m = std::max(m, scores[t]);
                }
                float z = 0.0f;
                for (int t = 0; t < T; ++t) {
                    if (!visible[t]) continue;
                    scores[t] = std::exp(scores[t] - m);
                    z += scores[t];
                }
                for (int k = 0; k < vl; ++k) {
                    float a = 0.0f;
                    for (int t = 0; t < T; ++t) {
                        if (!visible[t]) continue;
                        a += scores[t] * L.kv[t][k];
                    }
                    attn[h * vl + k] = a / z;
                }
            }
            std::vector<float> vrow(vl);
            for (int h = 0; h < nh; ++h) {
                const W vbh = L.v_b.slice(h, vh, vl);
                for (int v = 0; v < vh; ++v) {
                    dequantRow(vbh, v, vrow.data());
                    float s = 0.0f;
                    for (int k = 0; k < vl; ++k) s += vrow[k] * attn[h * vl + k];
                    vv[h * vh + v] = s;
                }
            }
        }

        void mlaLayer(Glm5 &g, Layer &L, const float *x, float *out) {
            const int nh = g.n_head, qk = g.qk_nope, vl = g.kv_lora, vh = g.v_head;
            const int idx_heads = static_cast<int>(g.idx_heads);
            const int idx_dim = static_cast<int>(g.idx_dim);
            std::vector<float> qr(g.q_lora), qrn(g.q_lora), q(nh * qk);
            matvec(L.q_a, x, qr.data());
            rmsnorm(qr.data(), L.q_a_norm, g.q_lora, g.rms_eps, qrn.data());
            matvec(L.q_b, qrn.data(), q.data());

            // Indexer per-token query: [idx_heads, idx_dim] from wq_b * qr.
            std::vector<float> iq(static_cast<size_t>(idx_heads) * idx_dim);
            matvec(L.idx_q_b, qrn.data(), iq.data());

            // Indexer key = LayerNorm(attn_k * x, k_norm weight + bias); pool gate
            // = compressor_gate * x.  Both are cached per token, like llama.cpp's
            // key | gate | pooled indexer row.
            std::vector<float> ik_raw(idx_dim), ik(idx_dim), ig(idx_dim);
            matvec(L.idx_k, x, ik_raw.data());
            layerNorm(ik_raw.data(), L.idx_k_norm, L.idx_k_norm_b, idx_dim, g.norm_eps,
                      ik.data());
            matvec(L.idx_gate, x, ig.data());

            std::vector<float> kvl(vl), kvn(vl);
            matvec(L.kv_a, x, kvl.data());
            rmsnorm(kvl.data(), L.kv_a_norm, vl, g.rms_eps, kvn.data());

            std::vector<float> w(idx_heads);
            matvec(L.idx_proj, x, w.data());

            std::vector<float> vv(nh * vh);
            mlaToken(g, L, q.data(), iq.data(), ik.data(), ig.data(), w.data(),
                     kvn.data(), vv.data());
            matvec(L.wo, vv.data(), out);
        }

        // Batched MLA layer: q_a/q_b, the indexer projections and kv_a run over
        // all prompt tokens; the cache/pool/attention core stays in token order.
        void mlaLayerBatch(Glm5 &g, Layer &L,
                           const std::vector<std::vector<float>> &xs,
                           std::vector<std::vector<float>> &outs, int nt) {
            const int n = g.n_embd, nh = g.n_head, qk = g.qk_nope, vl = g.kv_lora;
            const int vh = g.v_head, ql = g.q_lora;
            const int idx_heads = static_cast<int>(g.idx_heads);
            const int idx_dim = static_cast<int>(g.idx_dim);
            std::vector<const float *> xp(nt);
            for (int t = 0; t < nt; ++t) xp[t] = xs[t].data();

            std::vector<float> qr(static_cast<size_t>(nt) * ql);
            std::vector<float> qrn(static_cast<size_t>(nt) * ql);
            std::vector<float> q(static_cast<size_t>(nt) * nh * qk);
            matmulBatch(L.q_a, xp, qr.data(), nt);
            for (int t = 0; t < nt; ++t)
                rmsnorm(qr.data() + static_cast<size_t>(t) * ql, L.q_a_norm, ql,
                        g.rms_eps, qrn.data() + static_cast<size_t>(t) * ql);
            std::vector<const float *> qp(nt);
            for (int t = 0; t < nt; ++t) qp[t] = qrn.data() + static_cast<size_t>(t) * ql;
            matmulBatch(L.q_b, qp, q.data(), nt);

            std::vector<float> iq(static_cast<size_t>(nt) * idx_heads * idx_dim);
            matmulBatch(L.idx_q_b, qp, iq.data(), nt);

            std::vector<float> ik_raw(static_cast<size_t>(nt) * idx_dim);
            std::vector<float> ik(static_cast<size_t>(nt) * idx_dim);
            std::vector<float> ig(static_cast<size_t>(nt) * idx_dim);
            matmulBatch(L.idx_k, xp, ik_raw.data(), nt);
            matmulBatch(L.idx_gate, xp, ig.data(), nt);
            for (int t = 0; t < nt; ++t)
                layerNorm(ik_raw.data() + static_cast<size_t>(t) * idx_dim,
                          L.idx_k_norm, L.idx_k_norm_b, idx_dim, g.norm_eps,
                          ik.data() + static_cast<size_t>(t) * idx_dim);

            std::vector<float> kvl(static_cast<size_t>(nt) * vl);
            std::vector<float> kvn(static_cast<size_t>(nt) * vl);
            matmulBatch(L.kv_a, xp, kvl.data(), nt);
            for (int t = 0; t < nt; ++t)
                rmsnorm(kvl.data() + static_cast<size_t>(t) * vl, L.kv_a_norm, vl,
                        g.rms_eps, kvn.data() + static_cast<size_t>(t) * vl);

            std::vector<float> w(static_cast<size_t>(nt) * idx_heads);
            matmulBatch(L.idx_proj, xp, w.data(), nt);

            std::vector<float> vv(static_cast<size_t>(nt) * nh * vh);
            for (int t = 0; t < nt; ++t)
                mlaToken(g, L, q.data() + static_cast<size_t>(t) * nh * qk,
                         iq.data() + static_cast<size_t>(t) * idx_heads * idx_dim,
                         ik.data() + static_cast<size_t>(t) * idx_dim,
                         ig.data() + static_cast<size_t>(t) * idx_dim,
                         w.data() + static_cast<size_t>(t) * idx_heads,
                         kvn.data() + static_cast<size_t>(t) * vl,
                         vv.data() + static_cast<size_t>(t) * nh * vh);

            std::vector<const float *> vp(nt);
            for (int t = 0; t < nt; ++t) vp[t] = vv.data() + static_cast<size_t>(t) * nh * vh;
            std::vector<float> outv(static_cast<size_t>(nt) * n);
            matmulBatch(L.wo, vp, outv.data(), nt);
            for (int t = 0; t < nt; ++t)
                outs[t].assign(outv.begin() + static_cast<size_t>(t) * n,
                               outv.begin() + (static_cast<size_t>(t) + 1) * n);
        }

        void denseFfn(const Glm5 &g, const Layer &L, const float *x, float *out) {
            std::vector<float> gate(g.n_ff), up(g.n_ff);
            matvec(L.ffn_gate, x, gate.data());
            matvec(L.ffn_up, x, up.data());
            std::vector<float> act(g.n_ff);
            swigluPlain(gate.data(), up.data(), g.n_ff, act.data());
            matvec(L.ffn_down, act.data(), out);
        }

        void moeFfn(const Glm5 &g, const Layer &L, const float *x, int il, float *out) {
            std::vector<float> logits(g.n_exp);
            matvec(L.gate_inp, x, logits.data());
            std::vector<float> p(g.n_exp), sel(g.n_exp);
            for (uint32_t e = 0; e < g.n_exp; ++e) {
                p[e] = sigmoid(logits[e]);
                sel[e] = p[e] + L.exp_bias[e];
            }
            std::vector<int> idx(g.n_exp);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + g.n_exp_used, idx.end(),
                              [&](int a, int b) { return sel[a] > sel[b]; });
            float wsum = 0.0f;
            for (uint32_t k = 0; k < g.n_exp_used; ++k) wsum += p[idx[k]];
            if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
            std::vector<float> w(g.n_exp_used);
            for (uint32_t k = 0; k < g.n_exp_used; ++k) w[k] = p[idx[k]] / wsum * g.exp_scale;

            const float limit = il < (int) g.clamp_exp.size() ? g.clamp_exp[il] : 10.0f;
            std::fill(out, out + g.n_embd, 0.0f);
            std::vector<float> gate(g.ff_exp), up(g.ff_exp), act(g.ff_exp), y(g.n_embd);
            for (uint32_t k = 0; k < g.n_exp_used; ++k) {
                const int e = idx[k];
                const W wg = L.exps_gate.slice(e, g.ff_exp, g.n_embd);
                const W wu = L.exps_up.slice(e, g.ff_exp, g.n_embd);
                const W wd = L.exps_down.slice(e, g.n_embd, g.ff_exp);
                matvec(wg, x, gate.data());
                matvec(wu, x, up.data());
                swigluClamp(gate.data(), up.data(), g.ff_exp, limit, act.data());
                matvec(wd, act.data(), y.data());
                for (uint32_t i = 0; i < g.n_embd; ++i) out[i] += w[k] * y[i];
            }

            const float slim = il < (int) g.clamp_shexp.size() ? g.clamp_shexp[il] : 10.0f;
            std::vector<float> sg(g.ff_exp), su(g.ff_exp), sact(g.ff_exp), sy(g.n_embd);
            matvec(L.shexp_gate, x, sg.data());
            matvec(L.shexp_up, x, su.data());
            swigluClamp(sg.data(), su.data(), g.ff_exp, slim, sact.data());
            matvec(L.shexp_down, sact.data(), sy.data());
            for (uint32_t i = 0; i < g.n_embd; ++i) out[i] += sy[i];
        }

        void denseFfnBatch(const Glm5 &g, const Layer &L,
                           const std::vector<std::vector<float>> &xs,
                           std::vector<std::vector<float>> &outs, int nt) {
            const int n = g.n_embd, ff = g.n_ff;
            std::vector<const float *> xp(nt);
            for (int t = 0; t < nt; ++t) xp[t] = xs[t].data();
            std::vector<float> gate(static_cast<size_t>(nt) * ff);
            std::vector<float> up(static_cast<size_t>(nt) * ff);
            std::vector<float> act(static_cast<size_t>(nt) * ff);
            matmulBatch(L.ffn_gate, xp, gate.data(), nt);
            matmulBatch(L.ffn_up, xp, up.data(), nt);
            std::vector<const float *> ap(nt);
            for (int t = 0; t < nt; ++t) {
                swigluPlain(gate.data() + static_cast<size_t>(t) * ff,
                            up.data() + static_cast<size_t>(t) * ff, ff,
                            act.data() + static_cast<size_t>(t) * ff);
                ap[t] = act.data() + static_cast<size_t>(t) * ff;
            }
            std::vector<float> outv(static_cast<size_t>(nt) * n);
            matmulBatch(L.ffn_down, ap, outv.data(), nt);
            for (int t = 0; t < nt; ++t)
                outs[t].assign(outv.begin() + static_cast<size_t>(t) * n,
                               outv.begin() + (static_cast<size_t>(t) + 1) * n);
        }

        // Batched MoE: the shared expert runs over the whole prompt.  The routed
        // experts differ per token, so tokens are grouped by selected expert and
        // each expert's three rows are read and dequantised once for its group.
        // Contributions are summed per token in expert-id order; that reorders the
        // eight expert additions relative to the ranked order the per-token path
        // uses, which changes only the last bits of the sum.
        void moeFfnBatch(const Glm5 &g, const Layer &L,
                         const std::vector<std::vector<float>> &xs, int il,
                         std::vector<std::vector<float>> &outs, int nt) {
            const int n = g.n_embd, ff = g.ff_exp;
            std::vector<const float *> xp(nt);
            for (int t = 0; t < nt; ++t) xp[t] = xs[t].data();
            std::vector<float> logits(static_cast<size_t>(nt) * g.n_exp);
            matmulBatch(L.gate_inp, xp, logits.data(), nt);

            std::vector<std::vector<int>> sel(nt);
            std::vector<std::vector<float>> wts(nt);
            for (int t = 0; t < nt; ++t) {
                const float *lg = logits.data() + static_cast<size_t>(t) * g.n_exp;
                std::vector<float> p(g.n_exp), s(g.n_exp);
                for (uint32_t e = 0; e < g.n_exp; ++e) {
                    p[e] = sigmoid(lg[e]);
                    s[e] = p[e] + L.exp_bias[e];
                }
                std::vector<int> idx(g.n_exp);
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + g.n_exp_used, idx.end(),
                                  [&](int a, int b) { return s[a] > s[b]; });
                float wsum = 0.0f;
                for (uint32_t k = 0; k < g.n_exp_used; ++k) wsum += p[idx[k]];
                if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
                sel[t].assign(idx.begin(), idx.begin() + g.n_exp_used);
                wts[t].resize(g.n_exp_used);
                for (uint32_t k = 0; k < g.n_exp_used; ++k)
                    wts[t][k] = p[idx[k]] / wsum * g.exp_scale;
            }

            // Shared expert: identical for every token, one batched pass.
            const float slim = il < (int) g.clamp_shexp.size() ? g.clamp_shexp[il] : 10.0f;
            std::vector<float> sg(static_cast<size_t>(nt) * ff);
            std::vector<float> su(static_cast<size_t>(nt) * ff);
            std::vector<float> sact(static_cast<size_t>(nt) * ff);
            std::vector<float> sy(static_cast<size_t>(nt) * n);
            matmulBatch(L.shexp_gate, xp, sg.data(), nt);
            matmulBatch(L.shexp_up, xp, su.data(), nt);
            std::vector<const float *> sap(nt);
            for (int t = 0; t < nt; ++t) {
                swigluClamp(sg.data() + static_cast<size_t>(t) * ff,
                            su.data() + static_cast<size_t>(t) * ff, ff, slim,
                            sact.data() + static_cast<size_t>(t) * ff);
                sap[t] = sact.data() + static_cast<size_t>(t) * ff;
            }
            matmulBatch(L.shexp_down, sap, sy.data(), nt);

            // Routed experts, grouped by expert.
            const float limit = il < (int) g.clamp_exp.size() ? g.clamp_exp[il] : 10.0f;
            std::vector<std::vector<std::pair<int, int>>> group(g.n_exp);
            for (int t = 0; t < nt; ++t)
                for (uint32_t k = 0; k < g.n_exp_used; ++k)
                    group[sel[t][k]].push_back({t, static_cast<int>(k)});
            std::vector<std::vector<float>> acc(nt, std::vector<float>(n, 0.0f));
            for (uint32_t e = 0; e < g.n_exp; ++e) {
                if (group[e].empty()) continue;
                const int G = static_cast<int>(group[e].size());
                const W wg = L.exps_gate.slice(e, ff, n);
                const W wu = L.exps_up.slice(e, ff, n);
                const W wd = L.exps_down.slice(e, n, ff);
                std::vector<const float *> gx(G);
                for (int i = 0; i < G; ++i) gx[i] = xs[group[e][i].first].data();
                std::vector<float> gate(static_cast<size_t>(G) * ff);
                std::vector<float> up(static_cast<size_t>(G) * ff);
                std::vector<float> act(static_cast<size_t>(G) * ff);
                std::vector<float> y(static_cast<size_t>(G) * n);
                matmulBatch(wg, gx, gate.data(), G);
                matmulBatch(wu, gx, up.data(), G);
                std::vector<const float *> ap(G);
                for (int i = 0; i < G; ++i) {
                    swigluClamp(gate.data() + static_cast<size_t>(i) * ff,
                                up.data() + static_cast<size_t>(i) * ff, ff, limit,
                                act.data() + static_cast<size_t>(i) * ff);
                    ap[i] = act.data() + static_cast<size_t>(i) * ff;
                }
                matmulBatch(wd, ap, y.data(), G);
                for (int i = 0; i < G; ++i) {
                    const int t = group[e][i].first;
                    const int k = group[e][i].second;
                    const float wk = wts[t][k];
                    for (int j = 0; j < n; ++j)
                        acc[t][j] += wk * y[static_cast<size_t>(i) * n + j];
                }
            }
            for (int t = 0; t < nt; ++t)
                for (int i = 0; i < n; ++i)
                    outs[t][i] = acc[t][i] + sy[static_cast<size_t>(t) * n + i];
        }

        // Batched prefill: run the prompt layer by layer.  Every linear projection
        // is a matmulBatch over the whole prompt (each weight row read and
        // dequantised once); the KDA conv/recurrent state, the MLA latent cache and
        // the k-pool indexer advance through the same per-token cores runToken
        // uses, in token order, so decode afterwards starts from identical state.
        bool prefill(Glm5 &g, const std::vector<uint32_t> &tokens,
                     std::vector<float> &logits,
                     const std::function<bool()> &abort) {
            if (abort && abort()) return false;
            const int n = g.n_embd, hc = g.hc, nt = static_cast<int>(tokens.size());
            std::vector<std::vector<float>> inpL(nt, std::vector<float>(size_t(n) * hc));
            for (int t = 0; t < nt; ++t) {
                std::vector<float> x(n);
                dequantRow(g.tok_embd, static_cast<int>(tokens[t]), x.data());
                for (int h = 0; h < hc; ++h)
                    std::memcpy(inpL[t].data() + h * n, x.data(), sizeof(float) * n);
            }

            const bool trace = std::getenv("GLM5_TRACE") != nullptr;
            std::vector<std::vector<float>> next(nt, std::vector<float>(size_t(n) * hc));
            for (uint32_t il = 0; il < g.n_layer; ++il) {
                if (abort && abort()) return false;
                if (trace) std::fprintf(stderr, "[probe] prefill layer %u/%u\n", il, g.n_layer);
                Layer &L = g.layers[il];
                for (int block = 0; block < 2; ++block) {
                    if (abort && abort()) return false;
                    const bool attn = block == 0;
                    const W &fn = attn ? L.hc_attn_fn : L.hc_ffn_fn;
                    const float *scale = attn ? L.hc_attn_scale : L.hc_ffn_scale;
                    const float *base = attn ? L.hc_attn_base : L.hc_ffn_base;
                    const float *normW = attn ? L.attn_norm : L.ffn_norm;
                    std::vector<std::vector<float>> curs(nt, std::vector<float>(n));
                    std::vector<std::vector<float>> posts(nt), combs(nt);
                    hcPreBatch(g, inpL, fn, scale, base, curs, posts, combs, nt);
                    std::vector<std::vector<float>> normed(nt, std::vector<float>(n));
                    for (int t = 0; t < nt; ++t)
                        rmsnorm(curs[t].data(), normW, n, g.rms_eps, normed[t].data());
                    std::vector<std::vector<float>> blkOut(nt, std::vector<float>(n));
                    if (attn) {
                        if (L.kda) kdaLayerBatch(g, L, normed, blkOut, nt);
                        else
                            mlaLayerBatch(g, L, normed, blkOut, nt);
                    } else {
                        if (L.dense) denseFfnBatch(g, L, normed, blkOut, nt);
                        else
                            moeFfnBatch(g, L, normed, static_cast<int>(il), blkOut, nt);
                    }
                    for (int t = 0; t < nt; ++t)
                        hcPost(g, blkOut[t].data(), inpL[t].data(), posts[t], combs[t],
                               next[t].data());
                    inpL.swap(next);
                }
            }

            // hc_mean over streams for the last token, final norm, lm_head.
            const std::vector<float> &last = inpL[nt - 1];
            std::vector<float> mean(n, 0.0f);
            for (int h = 0; h < hc; ++h)
                for (int i = 0; i < n; ++i) mean[i] += last[h * n + i] / hc;
            std::vector<float> hn(n);
            rmsnorm(mean.data(), g.out_norm, n, g.rms_eps, hn.data());
            logits.assign(g.vocab, 0.0f);
            matvec(g.out, hn.data(), logits.data());
            return true;
        }

        bool runToken(Glm5 &g, uint32_t tok, std::vector<float> &logits,
                      const std::function<bool()> &abort) {
            if (abort && abort()) return false;
            const int n = g.n_embd, hc = g.hc;
            std::vector<float> x(n);
            dequantRow(g.tok_embd, static_cast<int>(tok), x.data());

            std::vector<float> inpL(n * hc);
            for (int h = 0; h < hc; ++h) std::memcpy(inpL.data() + h * n, x.data(), sizeof(float) * n);

            const bool trace = std::getenv("GLM5_TRACE") != nullptr;
            std::vector<float> cur, post, comb, tmp(n * hc);
            if (trace) std::fprintf(stderr, "[probe] token %u\n", tok);
            for (uint32_t il = 0; il < g.n_layer; ++il) {
                if (abort && abort()) return false;
                if (trace) std::fprintf(stderr, "[probe] layer %u/%u\n", il, g.n_layer);
                Layer &L = g.layers[il];
                std::vector<float> residual = inpL;

                hcPre(g, inpL.data(), L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base,
                      cur, post, comb);
                std::vector<float> normed(n);
                rmsnorm(cur.data(), L.attn_norm, n, g.rms_eps, normed.data());
                std::vector<float> attnOut(n);
                if (abort && abort()) return false;
                if (L.kda) kdaLayer(g, L, normed.data(), attnOut.data());
                else
                    mlaLayer(g, L, normed.data(), attnOut.data());
                hcPost(g, attnOut.data(), residual.data(), post, comb, inpL.data());
                if (abort && abort()) return false;

                residual = inpL;
                hcPre(g, inpL.data(), L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base,
                      cur, post, comb);
                rmsnorm(cur.data(), L.ffn_norm, n, g.rms_eps, normed.data());
                std::vector<float> ffnOut(n);
                if (L.dense) denseFfn(g, L, normed.data(), ffnOut.data());
                else
                    moeFfn(g, L, normed.data(), static_cast<int>(il), ffnOut.data());
                hcPost(g, ffnOut.data(), residual.data(), post, comb, inpL.data());
            }

            // hc_mean over streams, final norm, lm_head
            std::vector<float> mean(n, 0.0f);
            for (int h = 0; h < hc; ++h)
                for (int i = 0; i < n; ++i) mean[i] += inpL[h * n + i] / hc;
            std::vector<float> hn(n);
            rmsnorm(mean.data(), g.out_norm, n, g.rms_eps, hn.data());
            logits.assign(g.vocab, 0.0f);
            matvec(g.out, hn.data(), logits.data());
            return true;
        }

    }// namespace

    struct Glm5Engine::Impl {
        Glm5 g;
        bool built = false;
        std::vector<float> logits;
        // CUDA backend (TINYCODER_GLM_CUDA=1).  Null on the default CPU path.
        std::unique_ptr<glm5gpu::Engine> gpu;
        // Cooperative cancellation predicate supplied by Model (or a probe).
        std::function<bool()> abort;
    };

    Glm5Engine::Glm5Engine() = default;
    Glm5Engine::~Glm5Engine() = default;

    bool Glm5Engine::load(GGUFLoader &loader, const ModelConfig &c, std::string *error) {
        // Build into a local Impl and publish it only on success: a refused
        // load leaves no half-initialized engine behind, and the local
        // unique_ptr's destructor releases everything that was built.
        auto impl = std::make_unique<Impl>();
        Glm5 &g = impl->g;
        if (c.numLayers <= c.nextnPredictLayers) {
            if (error)
                *error = "glm5-next: invalid parameter numLayers=" +
                         std::to_string(c.numLayers) +
                         " nextnPredictLayers=" +
                         std::to_string(c.nextnPredictLayers);
            return false;
        }
        const uint32_t textLayers = c.numLayers - c.nextnPredictLayers;
        if (c.glmKvHeads.size() < textLayers) {
            if (error)
                *error = "glm5-next: parameter glmKvHeads has " +
                         std::to_string(c.glmKvHeads.size()) +
                         " entries, expected at least " +
                         std::to_string(textLayers);
            return false;
        }
        try {
            g.loader = &loader;
            g.n_embd = c.hiddenSize;
            g.n_layer = textLayers;
            g.n_head = c.numAttentionHeads;
            g.head_dim = c.kdaHeadDim;
            g.d_inner = g.n_head * g.head_dim;
            g.hc = c.hcCount;
            g.hc_mix = (2 + g.hc) * g.hc;
            g.q_lora = c.qLoraRank;
            g.kv_lora = c.kvLoraRank;
            g.qk_nope = c.attentionKeyLengthMla;
            g.v_head = c.attentionValueLengthMla;
            g.n_ff = c.intermediateSize;
            g.n_exp = c.expertCount;
            g.n_exp_used = c.expertUsedCount;
            g.ff_exp = c.expertFeedForwardLength;
            g.vocab = c.vocabSize;
            g.dense_lead = c.leadingDenseBlocks;
            g.rms_eps = 1e-5f;
            g.norm_eps = c.layerNormEpsilon;
            g.idx_heads = c.indexerHeadCount;
            g.idx_dim = c.indexerKeyLength;
            g.idx_kpool = c.indexerKpool;
            g.idx_top_k = c.indexerTopK;
            g.hc_eps = c.hcEpsilon;
            g.hc_iters = c.hcSinkhornIters;
            g.kda_lower = c.kdaGateLowerBound;
            g.exp_scale = c.expertWeightsScale;
            g.exp_norm = c.expertWeightsNorm;
            g.clamp_exp = c.swigluClampExp;
            g.clamp_shexp = c.swigluClampShexp;
            g.tok_embd = weight(loader, "token_embd.weight", 0, g.n_embd);
            g.out_norm = vec(loader, "output_norm.weight", g.n_embd);
            g.out = weight(loader, "output.weight", 0, g.n_embd);
            g.layers.resize(g.n_layer);

            for (uint32_t il = 0; il < g.n_layer; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                Layer &L = g.layers[il];
                L.kda = c.glmKvHeads[il] == 0;
                L.dense = il < g.dense_lead;
                L.attn_norm = vec(loader, p + "attn_norm.weight", g.n_embd);
                L.ffn_norm = vec(loader, p + "ffn_norm.weight", g.n_embd);
                L.hc_attn_fn = weight(loader, p + "hc_attn_fn.weight", g.hc_mix, g.hc * g.n_embd);
                L.hc_attn_base = vec(loader, p + "hc_attn_base.weight", g.hc_mix);
                L.hc_attn_scale = vec(loader, p + "hc_attn_scale.weight", 3);
                L.hc_ffn_fn = weight(loader, p + "hc_ffn_fn.weight", g.hc_mix, g.hc * g.n_embd);
                L.hc_ffn_base = vec(loader, p + "hc_ffn_base.weight", g.hc_mix);
                L.hc_ffn_scale = vec(loader, p + "hc_ffn_scale.weight", 3);

                if (L.kda) {
                    L.wq = weight(loader, p + "attn_q.weight", g.d_inner, g.n_embd);
                    L.wk = weight(loader, p + "attn_k.weight", g.d_inner, g.n_embd);
                    L.wv = weight(loader, p + "attn_v.weight", g.d_inner, g.n_embd);
                    L.wo = weight(loader, p + "attn_output.weight", g.n_embd, g.d_inner);
                    L.conv_q = rawF32(loader, p + "ssm_conv1d_q.weight", size_t(4) * g.d_inner);
                    L.conv_k = rawF32(loader, p + "ssm_conv1d_k.weight", size_t(4) * g.d_inner);
                    L.conv_v = rawF32(loader, p + "ssm_conv1d_v.weight", size_t(4) * g.d_inner);
                    L.f_a = weight(loader, p + "ssm_f_a.weight", g.head_dim, g.n_embd);
                    L.f_b = weight(loader, p + "ssm_f_b.weight", g.d_inner, g.head_dim);
                    L.g_a = weight(loader, p + "ssm_g_a.weight", g.head_dim, g.n_embd);
                    L.g_b = weight(loader, p + "ssm_g_b.weight", g.d_inner, g.head_dim);
                    L.beta = weight(loader, p + "ssm_beta.weight", g.n_head, g.n_embd);
                    L.ssm_a = vec(loader, p + "ssm_a", g.n_head);
                    L.dt_bias = vec(loader, p + "ssm_dt.bias", g.d_inner);
                    L.o_norm = vec(loader, p + "ssm_norm.weight", g.head_dim);
                    for (int i = 0; i < 3; ++i) L.conv_state[i].assign(3 * g.d_inner, 0.0f);
                    L.rec_state.assign(size_t(g.n_head) * g.head_dim * g.head_dim, 0.0f);
                } else {
                    L.q_a = weight(loader, p + "attn_q_a.weight", g.q_lora, g.n_embd);
                    L.q_a_norm = vec(loader, p + "attn_q_a_norm.weight", g.q_lora);
                    L.q_b = weight(loader, p + "attn_q_b.weight", g.n_head * g.qk_nope, g.q_lora);
                    L.kv_a = weight(loader, p + "attn_kv_a_mqa.weight", g.kv_lora, g.n_embd);
                    L.kv_a_norm = vec(loader, p + "attn_kv_a_norm.weight", g.kv_lora);
                    L.k_b = weight(loader, p + "attn_k_b.weight", 0, 0);
                    L.v_b = weight(loader, p + "attn_v_b.weight", 0, 0);
                    L.wo = weight(loader, p + "attn_output.weight", g.n_embd, g.n_head * g.v_head);
                    L.idx_q_b = weight(loader, p + "indexer.attn_q_b.weight",
                                       g.idx_heads * g.idx_dim, g.q_lora);
                    L.idx_k = weight(loader, p + "indexer.attn_k.weight", g.idx_dim, g.n_embd);
                    L.idx_gate = weight(loader, p + "indexer_compressor_gate.weight",
                                        g.idx_dim, g.n_embd);
                    L.idx_proj = weight(loader, p + "indexer.proj.weight", g.idx_heads, g.n_embd);
                    L.idx_k_norm = vec(loader, p + "indexer.k_norm.weight", g.idx_dim);
                    L.idx_k_norm_b = vec(loader, p + "indexer.k_norm.bias", g.idx_dim);
                    L.idx_ape = const_cast<float *>(rawF32(
                            loader, p + "indexer_compressor_ape.weight",
                            size_t(g.idx_dim) * g.idx_kpool));
                }

                if (L.dense) {
                    L.ffn_gate = weight(loader, p + "ffn_gate.weight", g.n_ff, g.n_embd);
                    L.ffn_up = weight(loader, p + "ffn_up.weight", g.n_ff, g.n_embd);
                    L.ffn_down = weight(loader, p + "ffn_down.weight", g.n_embd, g.n_ff);
                } else {
                    L.gate_inp = weight(loader, p + "ffn_gate_inp.weight", g.n_exp, g.n_embd);
                    L.exp_bias = vec(loader, p + "exp_probs_b.bias", g.n_exp);
                    L.exps_gate = weight(loader, p + "ffn_gate_exps.weight", 0, 0);
                    L.exps_up = weight(loader, p + "ffn_up_exps.weight", 0, 0);
                    L.exps_down = weight(loader, p + "ffn_down_exps.weight", 0, 0);
                    L.shexp_gate = weight(loader, p + "ffn_gate_shexp.weight", g.ff_exp, g.n_embd);
                    L.shexp_up = weight(loader, p + "ffn_up_shexp.weight", g.ff_exp, g.n_embd);
                    L.shexp_down = weight(loader, p + "ffn_down_shexp.weight", g.n_embd, g.ff_exp);
                }
            }

            // CUDA backend: opt-in with TINYCODER_GLM_CUDA=1.  The CPU map above is
            // still built -- it is only pointers into the mmap and it is the
            // reference the GPU parity probe compares against -- but forward()
            // dispatches to the device path.  A GPU load failure is fatal on
            // purpose: silently running the CPU path under a GPU flag would make a
            // measurement a lie.
            const char *glmCuda = std::getenv("TINYCODER_GLM_CUDA");
            if (glmCuda && glmCuda[0] != '\0' && glmCuda[0] != '0') {
                if (!glm5gpu::available()) {
                    if (error)
                        *error = "TINYCODER_GLM_CUDA=1 but this build/box has no CUDA device";
                    return false;
                }
                auto gpu = std::make_unique<glm5gpu::Engine>();
                std::string gpuErr;
                if (!gpu->load(loader, c, &gpuErr)) {
                    if (error)
                        *error = gpuErr.empty() ? "glm5 CUDA backend failed to load"
                                                : gpuErr;
                    return false;
                }
                std::fprintf(stderr,
                             "[TinyCoder] glm5-next: CUDA backend resident, %.1f MB "
                             "weights + %.1f MB state/scratch\n",
                             static_cast<double>(gpu->weightBytes()) / (1024.0 * 1024.0),
                             static_cast<double>(gpu->stateBytes()) / (1024.0 * 1024.0));
                impl->gpu = std::move(gpu);
            }
        } catch (const Glm5LoadError &e) {
            if (error) *error = e.what();
            return false;
        } catch (const std::exception &e) {
            if (error)
                *error = std::string("glm5-next: load failed: ") + e.what();
            return false;
        }

        impl->built = true;
        impl->abort = abortPredicate_;
        if (impl->gpu) impl->gpu->armAbortPredicate(impl->abort);
        impl_ = std::move(impl);
        (void) error;
        return true;
    }

    void Glm5Engine::armAbortPredicate(std::function<bool()> pred) {
        abortPredicate_ = std::move(pred);
        if (!impl_) return;
        impl_->abort = abortPredicate_;
        if (impl_->gpu) impl_->gpu->armAbortPredicate(impl_->abort);
    }

    bool Glm5Engine::forward(const std::vector<int32_t> &tokens,
                             std::vector<float> *lastLogits) {
        return forward(tokens, lastLogits, nullptr);
    }

    bool Glm5Engine::forward(const std::vector<int32_t> &tokens,
                             std::vector<float> *lastLogits,
                             std::string *error) {
        auto fail = [&](const std::string &message) {
            if (error) *error = message;
            return false;
        };
        if (!impl_ || !impl_->built) return fail("glm5-next: engine is not loaded");
        for (int32_t tok: tokens) {
            if (tok < 0 || tok >= static_cast<int32_t>(impl_->g.vocab)) {
                return fail("glm5-next: token id " + std::to_string(tok) +
                            " is outside the vocabulary [0, " +
                            std::to_string(impl_->g.vocab) + ")");
            }
        }
        auto aborted = [&] {
            return static_cast<bool>(impl_->abort) && impl_->abort();
        };
        // Check before any state is touched: a cancelled prompt must not reach
        // the first token (or allocate/advance the recurrent state).
        if (aborted()) {
            reset();
            return fail("cancelled");
        }
        // A prompt is one batched layer-by-layer prefill; a single token (decode)
        // keeps the exact per-token path.  GLM5_NO_BATCH=1 forces the old
        // token-at-a-time prompt loop for A/B.
        if (impl_->gpu) {
            // The CUDA backend is per-token decode order internally, so a prompt
            // and a decode token take the same path and share the same state.
            impl_->gpu->armAbortPredicate(impl_->abort);
            if (!impl_->gpu->forward(tokens, &impl_->logits, error)) {
                if (aborted()) {
                    reset();
                    if (error) *error = "cancelled";
                } else if (error && error->empty()) {
                    *error = "glm5-next: CUDA forward failed";
                }
                return false;
            }
            if (lastLogits) *lastLogits = impl_->logits;
            return true;
        }
        if (tokens.size() > 1 && std::getenv("GLM5_NO_BATCH") == nullptr) {
            std::vector<uint32_t> prompt(tokens.begin(), tokens.end());
            if (!prefill(impl_->g, prompt, impl_->logits, impl_->abort)) {
                reset();
                return fail("cancelled");
            }
        } else {
            for (int32_t tok: tokens) {
                if (!runToken(impl_->g, static_cast<uint32_t>(tok), impl_->logits,
                              impl_->abort)) {
                    reset();
                    return fail("cancelled");
                }
            }
        }
        if (lastLogits) *lastLogits = impl_->logits;
        return true;
    }

    void Glm5Engine::reset() {
        if (!impl_) return;
        if (impl_->gpu) impl_->gpu->reset();
        for (auto &L: impl_->g.layers) {
            for (auto &st: L.conv_state) std::fill(st.begin(), st.end(), 0.0f);
            std::fill(L.rec_state.begin(), L.rec_state.end(), 0.0f);
            L.kv.clear();
            L.idx_keys.clear();
            L.idx_gates.clear();
            L.pool_k.clear();
        }
    }

    uint32_t Glm5Engine::vocabSize() const {
        return impl_ ? impl_->g.vocab : 0;
    }

    bool Glm5Engine::usingCuda() const {
        return impl_ && impl_->gpu != nullptr;
    }

    tinycoder::Array<float> Model::forwardGlm5(const std::vector<int32_t> &tokens,
                                               bool computeAllLogits) {
        if (!glm5_ || tokens.empty()) return tinycoder::Array<float>{};
        // Keep the engine to the checkpoint's context window.  The sparse
        // indexer is implemented, so this is a capacity guard only.
        if (kvCache_.pos + tokens.size() > config_.maxSeqLen) {
            std::fprintf(stderr,
                         "[TinyCoder] glm5-next: %llu cached + %zu new > %llu-token "
                         "context window\n",
                         static_cast<unsigned long long>(kvCache_.pos), tokens.size(),
                         static_cast<unsigned long long>(config_.maxSeqLen));
            contextFull_ = true;
            return tinycoder::Array<float>{};
        }
        const uint32_t vocab = config_.vocabSize;
        auto out = tinycoder::Array<float>(static_cast<std::size_t>(tokens.size()) * vocab);
        std::vector<float> last;
        auto failEngine = [&](const std::string &message) {
            if (abortRequested()) {
                // The engine already reset its partial prefill state on abort;
                // drop the host-side position so the next session starts clean.
                glm5_->reset();
                kvCache_.pos = 0;
                return tinycoder::Array<float>{};
            }
            setForwardError(message.empty() ? "glm5-next: forward failed" : message);
            return tinycoder::Array<float>{};
        };
        if (!computeAllLogits && tokens.size() > 1) {
            // Prefill: one batched layer-by-layer pass over the prompt; only the
            // last token's logits are needed to start generation.
            std::string err;
            if (!glm5_->forward(tokens, &last, &err)) return failEngine(err);
            std::memcpy(out.data() + (tokens.size() - 1) * vocab, last.data(),
                        static_cast<std::size_t>(vocab) * sizeof(float));
        } else {
            // Diagnostic path (computeAllLogits) and single-token decode keep the
            // per-token loop, which produces every position's logits.
            for (size_t i = 0; i < tokens.size(); ++i) {
                std::string err;
                if (!glm5_->forward({tokens[i]}, &last, &err)) return failEngine(err);
                if (computeAllLogits || i + 1 == tokens.size()) {
                    std::memcpy(out.data() + i * vocab, last.data(),
                                static_cast<std::size_t>(vocab) * sizeof(float));
                }
            }
        }
        kvCache_.pos += static_cast<uint32_t>(tokens.size());
        contextFull_ = false;
        return out;
    }

    std::vector<int32_t> Model::generateGlm5(
            const std::string &prompt, const InferenceParams &params,
            std::function<bool(int32_t, const std::string &)> callback) {
        clearKVCache();
        auto tokens = tokenize(prompt);
        if (tokens.empty()) {
            setGenerateResult(GenerateStopReason::Error,
                              "prompt tokenized to zero tokens");
            return {};
        }
        auto logits = forward(tokens, false);
        if (logits.size() < config_.vocabSize) {
            if (abortRequested()) {
                setGenerateResult(GenerateStopReason::Cancelled);
            } else if (contextFull_) {
                setGenerateResult(GenerateStopReason::ContextFull,
                                  "context full: " + std::to_string(tokens.size()) +
                                          " prompt tokens exceed the " +
                                          std::to_string(config_.maxSeqLen) +
                                          "-token window");
            } else {
                setGenerateResult(GenerateStopReason::Error,
                                  lastForwardError_.empty()
                                          ? "glm5-next prefill returned no logits"
                                          : lastForwardError_);
            }
            return {};
        }

        const uint32_t vocab = config_.vocabSize;
        tinycoder::Array<float> last(vocab);
        std::memcpy(last.data(), logits.data() + logits.size() - vocab,
                    static_cast<std::size_t>(vocab) * sizeof(float));

        std::vector<int32_t> generated;
        for (int i = 0; i < params.maxTokens; ++i) {
            if (abortRequested()) {
                setGenerateResult(GenerateStopReason::Cancelled);
                return generated;
            }
            const int32_t next = sampleToken(last, params);
            if (tokenizer_.isEogToken(next)) {
                setGenerateResult(GenerateStopReason::EndOfText);
                return generated;
            }
            const std::string text = tokenizer_.decodeToken(next);
            generated.push_back(next);
            if (callback && !callback(next, text)) {
                setGenerateResult(GenerateStopReason::Cancelled);
                return generated;
            }
            if (abortRequested()) {
                setGenerateResult(GenerateStopReason::Cancelled);
                return generated;
            }
            if (kvCache_.pos + 1 > config_.maxSeqLen) {
                setGenerateResult(GenerateStopReason::ContextFull,
                                  "context full: reached the " +
                                          std::to_string(config_.maxSeqLen) +
                                          "-token window");
                return generated;
            }
            auto nl = forward({next}, false);
            if (nl.size() < vocab) {
                if (abortRequested()) {
                    setGenerateResult(GenerateStopReason::Cancelled);
                } else if (contextFull_) {
                    setGenerateResult(GenerateStopReason::ContextFull,
                                      "context full: reached the " +
                                              std::to_string(config_.maxSeqLen) +
                                              "-token window");
                } else {
                    setGenerateResult(GenerateStopReason::Error,
                                      lastForwardError_.empty()
                                              ? "glm5-next decode returned no logits"
                                              : lastForwardError_);
                }
                return generated;
            }
            std::memcpy(last.data(), nl.data(),
                        static_cast<std::size_t>(vocab) * sizeof(float));
        }
        setGenerateResult(GenerateStopReason::MaxTokens);
        return generated;
    }

}// namespace tinycoder
