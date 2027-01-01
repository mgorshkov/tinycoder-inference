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

#include "gpu/MuseVisionGpu.hpp"
#include "MuseVisionCpuOps.hpp"

#include "IModelLoader.hpp"
#include "ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace tinycoder::musevision {
    namespace {
        float f16(const uint8_t *p) {
            const uint32_t h = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
            const uint32_t sign = (h >> 15) & 1u;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            const uint32_t man = h & 0x3FFu;
            float v = 0.0f;
            if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
            else if (exp != 31)
                v = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
            return sign ? -v : v;
        }

        std::vector<float> toF32(const MuseVisionWeight &w, uint32_t N, uint32_t K) {
            std::vector<float> out(static_cast<size_t>(N) * K, 0.0f);
            if (w.type == tinycoder::GGML_TYPE_F32) {
                if (w.bytes.size() >= static_cast<size_t>(N) * K * 4)
                    std::memcpy(out.data(), w.bytes.data(), static_cast<size_t>(N) * K * 4);
                return out;
            }
            if (w.type == tinycoder::GGML_TYPE_BF16) {
                const auto *src = reinterpret_cast<const uint16_t *>(w.bytes.data());
                for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) {
                    const uint32_t u = static_cast<uint32_t>(src[i]) << 16;
                    std::memcpy(&out[i], &u, 4);
                }
                return out;
            }
            const size_t blocks = static_cast<size_t>(N) * K / 32;
            if (w.type == tinycoder::GGML_TYPE_Q4_1) {
                for (size_t b = 0; b < blocks; ++b) {
                    const uint8_t *p = w.bytes.data() + b * 20;
                    const float d = f16(p);
                    const float m = f16(p + 2);
                    for (size_t j = 0; j < 16; ++j) {
                        out[b * 32 + j] = d * static_cast<float>(p[4 + j] & 0x0F) + m;
                        out[b * 32 + 16 + j] = d * static_cast<float>(p[4 + j] >> 4) + m;
                    }
                }
                return out;
            }
            if (w.type == tinycoder::GGML_TYPE_Q8_0) {
                for (size_t b = 0; b < blocks; ++b) {
                    const uint8_t *p = w.bytes.data() + b * 34;
                    const float d = f16(p);
                    const auto *q = reinterpret_cast<const int8_t *>(p + 2);
                    for (size_t j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(q[j]);
                }
                return out;
            }
            return out;
        }

        template<typename Fn>
        void parallelFor(uint32_t n, uint32_t minPerThread, Fn fn);

        std::vector<float> linear(const std::vector<float> &x, const std::vector<float> &w,
                                  const std::vector<float> &bias, uint32_t n, uint32_t in,
                                  uint32_t outN) {
            std::vector<float> y(static_cast<size_t>(n) * outN, 0.0f);
            auto work = [&](uint32_t b, uint32_t e) {
                // Tile the output rows so the y working set stays cache
                // resident while each weight row is read once per token
                // chunk; same per-element summation order.
                constexpr uint32_t kOTile = 32;
                for (uint32_t o0 = 0; o0 < outN; o0 += kOTile) {
                    const uint32_t o1 = std::min(outN, o0 + kOTile);
                    for (uint32_t i = b; i < e; ++i)
                        for (uint32_t o = o0; o < o1; ++o)
                            y[static_cast<size_t>(i) * outN + o] =
                                    bias.empty() ? 0.0f : bias[o];
                    for (uint32_t k = 0; k < in; ++k) {
                        for (uint32_t o = o0; o < o1; ++o) {
                            const float wk = w[static_cast<size_t>(o) * in + k];
                            for (uint32_t i = b; i < e; ++i)
                                y[static_cast<size_t>(i) * outN + o] +=
                                        x[static_cast<size_t>(i) * in + k] * wk;
                        }
                    }
                }
            };
            parallelFor(n, 16, work);
            return y;
        }


        template<typename Fn>
        void parallelFor(uint32_t n, uint32_t minPerThread, Fn fn) {
            if (n == 0) return;
            // Use the engine's pool: its workers are pinned to distinct CPUs,
            // while std::threads spawned from the main thread would inherit the
            // main thread's single-CPU affinity (ThreadPool pins the main thread).
            auto &pool = tinycoder::ThreadPool::current();
            const uint32_t p = static_cast<uint32_t>(std::max<size_t>(1, pool.numThreads()));
            const uint32_t nt = std::max(
                    1u, std::min<uint32_t>(p, n / std::max(1u, minPerThread)));
            if (nt <= 1) {
                fn(0u, n);
                return;
            }
            const uint32_t chunk = (n + nt - 1) / nt;
            pool.parallelForChunks(nt, [&](uint32_t c) {
                const uint32_t b = c * chunk;
                const uint32_t e = std::min(n, b + chunk);
                if (b < e) fn(b, e);
            });
        }

        std::vector<float> layerNorm(const std::vector<float> &x, const std::vector<float> &w,
                                     const std::vector<float> &b, uint32_t n, uint32_t c,
                                     float eps) {
            std::vector<float> y(static_cast<size_t>(n) * c);
            parallelFor(n, 16, [&](uint32_t ib, uint32_t ie) {
                for (uint32_t i = ib; i < ie; ++i) {
                    const float *xr = x.data() + static_cast<size_t>(i) * c;
                    double mean = 0.0;
                    for (uint32_t k = 0; k < c; ++k) mean += xr[k];
                    mean /= c;
                    double var = 0.0;
                    for (uint32_t k = 0; k < c; ++k) var += (xr[k] - mean) * (xr[k] - mean);
                    var /= c;
                    const double inv = 1.0 / std::sqrt(var + eps);
                    for (uint32_t k = 0; k < c; ++k)
                        y[static_cast<size_t>(i) * c + k] =
                                static_cast<float>((xr[k] - mean) * inv * w[k] + b[k]);
                }
            });
            return y;
        }

        float gelu(float x) {
            return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
        }

        // Debug-only stage dump matching the reference dumper: int32 nd, int64 ne[],
        // int32 type (0 = f32), then floats. Gated by TINYCODER_MUSE_DUMP=<dir>.
        void dumpStage(const char *name, const std::vector<float> &data, uint32_t rows,
                       uint32_t cols) {
            const char *dir = std::getenv("TINYCODER_MUSE_DUMP");
            if (dir == nullptr) return;
            const std::string path = std::string(dir) + "/" + name + ".f32";
            std::FILE *f = std::fopen(path.c_str(), "wb");
            if (f == nullptr) return;
            const int32_t nd = 3;
            const int64_t ne[3] = {static_cast<int64_t>(cols), static_cast<int64_t>(rows), 1};
            const int32_t ty = 0;
            std::fwrite(&nd, 4, 1, f);
            std::fwrite(ne, 8, 3, f);
            std::fwrite(&ty, 4, 1, f);
            std::fwrite(data.data(), 4, data.size(), f);
            std::fclose(f);
        }

        void rope2d(std::vector<float> &v, const std::vector<int> &px, const std::vector<int> &py,
                    uint32_t n, uint32_t heads, uint32_t headDim, double theta) {
            const uint32_t half = headDim / 2;
            const uint32_t pairs = half / 2;
            parallelFor(n, 16, [&](uint32_t tb, uint32_t te) {
                for (uint32_t t = tb; t < te; ++t)
                    for (uint32_t h = 0; h < heads; ++h) {
                        float *hp = v.data() + (static_cast<size_t>(t) * heads + h) * headDim;
                        for (uint32_t i = 0; i < pairs; ++i) {
                            const double freq = 1.0 / std::pow(theta, 2.0 * i / half);
                            const double ax = px[t] * freq;
                            const double ay = py[t] * freq;
                            const float cx = static_cast<float>(std::cos(ax));
                            const float sx = static_cast<float>(std::sin(ax));
                            const float cy = static_cast<float>(std::cos(ay));
                            const float sy = static_cast<float>(std::sin(ay));
                            const float x0 = hp[2 * i];
                            const float x1 = hp[2 * i + 1];
                            hp[2 * i] = x0 * cx - x1 * sx;
                            hp[2 * i + 1] = x1 * cx + x0 * sx;
                            const float y0 = hp[half + 2 * i];
                            const float y1 = hp[half + 2 * i + 1];
                            hp[half + 2 * i] = y0 * cy - y1 * sy;
                            hp[half + 2 * i + 1] = y1 * cy + y0 * sy;
                        }
                    }
            });
        }

        float dot(const float *a, const float *b, uint32_t k) {
            float s = 0.0f;
            for (uint32_t i = 0; i < k; ++i) s += a[i] * b[i];
            return s;
        }
    }// namespace

    bool encodeVisionCpu(const MuseVisionConfig &config,
                         const std::vector<MuseVisionWeight> &weights,
                         const std::vector<float> &patches, uint32_t gridWidth,
                         uint32_t gridHeight, std::vector<float> &features, std::string &err) {
        err.clear();
        features.clear();
        if (gridWidth == 0 || gridHeight == 0 || weights.empty()) {
            err = "vision: invalid CPU reference input";
            return false;
        }
        try {
            std::unordered_map<std::string, const MuseVisionWeight *> byName;
            for (const auto &w: weights) byName[w.name] = &w;
            std::unordered_map<std::string, std::vector<float>> cache;
            auto weight = [&](const std::string &name, uint32_t N,
                              uint32_t K) -> const std::vector<float> & {
                auto it = cache.find(name);
                if (it != cache.end()) return it->second;
                const MuseVisionWeight &w = *byName.at(name);
                const size_t elems = static_cast<size_t>(N) * K;
                const size_t need =
                        w.type == tinycoder::GGML_TYPE_F32    ? elems * 4
                        : w.type == tinycoder::GGML_TYPE_BF16 ? elems * 2
                        : w.type == tinycoder::GGML_TYPE_Q4_1 ? elems / 32 * 20
                        : w.type == tinycoder::GGML_TYPE_Q8_0 ? elems / 32 * 34
                                                              : 0;
                if (need == 0 || w.bytes.size() < need)
                    throw std::runtime_error(name + " has " +
                                             std::to_string(w.bytes.size()) +
                                             " bytes, expected " + std::to_string(need));
                it = cache.emplace(name, toF32(w, N, K)).first;
                return it->second;
            };
            auto biasOf = [&](const std::string &name, uint32_t N) -> std::vector<float> {
                return weight(name, N, 1);
            };
            const uint32_t n = gridWidth * gridHeight;
            const uint32_t D = config.embeddingLength;
            const uint32_t p = config.patchSize;
            const uint32_t T = config.patchTemporal;
            const uint32_t inter = config.feedForwardLength;
            const uint32_t heads = config.headCount;
            const uint32_t hd = config.headDim;
            const uint32_t win = config.windowSide;
            const uint32_t blocksX = gridWidth / std::max(1u, win);
            const uint32_t inPatch = 3u * p * p;
            if (T != 2u) {
                err = "vision: CPU reference expects patchTemporal 2";
                return false;
            }
            if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                std::fprintf(stderr, "[vis] hw=%u\n",
                             std::thread::hardware_concurrency());
            auto tp0 = std::chrono::steady_clock::now();
            auto stamp = [&](const char *what) {
                if (std::getenv("TINYCODER_MUSE_DEBUG") == nullptr) return;
                const auto now = std::chrono::steady_clock::now();
                std::fprintf(stderr, "[vis] %s: %.1f ms\n", what,
                             std::chrono::duration<double, std::milli>(now - tp0).count());
                tp0 = now;
            };

            // patch embed (temporal Conv3d: sum of the two frame projections)
            std::vector<float> x(static_cast<size_t>(n) * D, 0.0f);
            const uint32_t spatial = gridHeight * gridWidth;
            // Resolve (and dequantize) both patch weights before the parallel
            // region: the weight cache is not thread-safe.
            const auto &pw0 = weight("v.patch_embd.weight", D, inPatch);
            const auto &pw1 = weight("v.patch_embd.weight.1", D, inPatch);
            parallelFor(spatial, 8, [&](uint32_t sb, uint32_t se) {
                for (uint32_t s = sb; s < se; ++s) {
                    float *xo = x.data() + static_cast<size_t>(s) * D;
                    const float *pp0 = patches.data() + static_cast<size_t>(s) * inPatch;
                    const float *pp1 = patches.data() +
                                       (static_cast<size_t>(spatial) + s) * inPatch;
                    for (uint32_t o = 0; o < D; ++o) {
                        xo[o] += dot(pw0.data() + o * inPatch, pp0, inPatch) +
                                 dot(pw1.data() + o * inPatch, pp1, inPatch);
                    }
                }
            });
            stamp("patch");
            // bilinear-resized learned position table (32x32)
            const uint32_t posSide = static_cast<uint32_t>(std::lround(std::sqrt(
                    static_cast<double>(config.maxPosition))));
            const auto &pe = weight("v.position_embd.weight", config.maxPosition, D);
            for (uint32_t y = 0; y < gridHeight; ++y)
                for (uint32_t xx = 0; xx < gridWidth; ++xx) {
                    const float sx = (xx + 0.5f) * posSide / gridWidth - 0.5f;
                    const float sy = (y + 0.5f) * posSide / gridHeight - 0.5f;
                    const int x0 = static_cast<int>(std::floor(sx));
                    const int y0 = static_cast<int>(std::floor(sy));
                    const float fx = sx - x0;
                    const float fy = sy - y0;
                    const int x1 = std::min<int>(std::max<int>(x0 + 1, 0), posSide - 1);
                    const int y1 = std::min<int>(std::max<int>(y0 + 1, 0), posSide - 1);
                    const int cx0 = std::min<int>(std::max<int>(x0, 0), posSide - 1);
                    const int cy0 = std::min<int>(std::max<int>(y0, 0), posSide - 1);
                    const float *p00 = pe.data() + (static_cast<size_t>(cy0) * posSide + cx0) * D;
                    const float *p10 = pe.data() + (static_cast<size_t>(cy0) * posSide + x1) * D;
                    const float *p01 = pe.data() + (static_cast<size_t>(y1) * posSide + cx0) * D;
                    const float *p11 = pe.data() + (static_cast<size_t>(y1) * posSide + x1) * D;
                    float *dst = x.data() + (static_cast<size_t>(y) * gridWidth + xx) * D;
                    for (uint32_t k = 0; k < D; ++k)
                        dst[k] += (p00[k] * (1 - fx) + p10[k] * fx) * (1 - fy) +
                                  (p01[k] * (1 - fx) + p11[k] * fx) * fy;
                }
            dumpStage("after_posemb", x, n, D);
            x = layerNorm(x, weight("v.pre_ln.weight", D, 1), weight("v.pre_ln.bias", D, 1), n, D,
                          config.layerNormEps);
            stamp("position+ln_pre");

            std::vector<int> posW(n), posH(n);
            for (uint32_t y = 0; y < gridHeight; ++y)
                for (uint32_t xx = 0; xx < gridWidth; ++xx) {
                    const uint32_t i = y * gridWidth + xx;
                    posW[i] = static_cast<int>(xx) + 1;
                    posH[i] = static_cast<int>(y) + 1;
                }
            std::vector<uint32_t> blockOf(n);
            for (uint32_t y = 0; y < gridHeight; ++y)
                for (uint32_t xx = 0; xx < gridWidth; ++xx)
                    blockOf[y * gridWidth + xx] = (y / win) * blocksX + (xx / win);

            const float eps = config.layerNormEps;
            const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            const double theta = static_cast<double>(config.ropeTheta);
            for (uint32_t l = 0; l < config.blockCount; ++l) {
                stamp(("layer " + std::to_string(l)).c_str());
                const bool full = config.isFullLayer(l);
                const std::string blk = "v.blk." + std::to_string(l) + ".";
                const auto ln1 = layerNorm(x, weight(blk + "ln1.weight", D, 1),
                                           weight(blk + "ln1.bias", D, 1), n, D, eps);
                auto q = linear(ln1, weight(blk + "attn_q.weight", D, D),
                                biasOf(blk + "attn_q.bias", D), n, D, D);
                auto k = linear(ln1, weight(blk + "attn_k.weight", D, D),
                                biasOf(blk + "attn_k.bias", D), n, D, D);
                const auto v = linear(ln1, weight(blk + "attn_v.weight", D, D),
                                      biasOf(blk + "attn_v.bias", D), n, D, D);
                rope2d(q, posW, posH, n, heads, hd, theta);
                rope2d(k, posW, posH, n, heads, hd, theta);
                stamp("  qkv+rope");

                std::vector<float> att(static_cast<size_t>(n) * D, 0.0f);
                auto attWork = [&](uint32_t hb, uint32_t he) {
                    std::vector<float> scores(n);
                    for (uint32_t h = hb; h < he; ++h) {
                        for (uint32_t i = 0; i < n; ++i) {
                            const float *qi = q.data() + static_cast<size_t>(i) * D + h * hd;
                            float mx = -1.0e30f;
                            for (uint32_t j = 0; j < n; ++j) {
                                if (!full && blockOf[i] != blockOf[j]) {
                                    scores[j] = -1.0e30f;
                                    continue;
                                }
                                const float *kj = k.data() + static_cast<size_t>(j) * D + h * hd;
                                scores[j] = dot(qi, kj, hd) * scale;
                                mx = std::max(mx, scores[j]);
                            }
                            double sum = 0.0;
                            for (uint32_t j = 0; j < n; ++j) {
                                scores[j] = std::exp(scores[j] - mx);
                                sum += scores[j];
                            }
                            const float inv = static_cast<float>(1.0 / sum);
                            for (uint32_t j = 0; j < n; ++j) scores[j] *= inv;
                            for (uint32_t j = 0; j < n; ++j) {
                                const float wgt = scores[j];
                                const float *vj = v.data() + static_cast<size_t>(j) * D + h * hd;
                                float *ai = att.data() + static_cast<size_t>(i) * D + h * hd;
                                for (uint32_t d = 0; d < hd; ++d) ai[d] += wgt * vj[d];
                            }
                        }
                    }
                };
                parallelFor(heads, 1, attWork);
                stamp("  attn");
                const auto out = linear(att, weight(blk + "attn_out.weight", D, D),
                                        biasOf(blk + "attn_out.bias", D), n, D, D);
                for (size_t i = 0; i < x.size(); ++i) x[i] += out[i];
                stamp("  out");

                const auto ln2 = layerNorm(x, weight(blk + "ln2.weight", D, 1),
                                           weight(blk + "ln2.bias", D, 1), n, D, eps);
                auto up = linear(ln2, weight(blk + "ffn_up.weight", inter, D),
                                 biasOf(blk + "ffn_up.bias", inter), n, D, inter);
                stamp("  ffn_up");
                parallelFor(static_cast<uint32_t>(up.size()), 65536,
                            [&](uint32_t b, uint32_t e) {
                                for (uint32_t i = b; i < e; ++i) up[i] = gelu(up[i]);
                            });
                stamp("  gelu");
                const auto down = linear(up, weight(blk + "ffn_down.weight", D, inter),
                                         biasOf(blk + "ffn_down.bias", D), n, inter, D);
                stamp("  ffn_down");
                for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
            }
            stamp("blocks");
            x = layerNorm(x, weight("v.post_ln.weight", D, 1), weight("v.post_ln.bias", D, 1), n, D,
                          eps);
            dumpStage("after_inv_perm", x, n, D);
            stamp("ln_post");

            // 2x2 pixel-shuffle merge
            const uint32_t ow = gridWidth / 2;
            const uint32_t oh = gridHeight / 2;
            const uint32_t nTok = ow * oh;
            std::vector<float> merged(static_cast<size_t>(nTok) * 4 * D);
            for (uint32_t oy = 0; oy < oh; ++oy)
                for (uint32_t ox = 0; ox < ow; ++ox) {
                    // Reference encoder_out is [d][s] order: index 4*d + s.
                    const size_t base = (static_cast<size_t>(oy) * ow + ox) * 4 * D;
                    for (uint32_t qq = 0; qq < 4; ++qq) {
                        const uint32_t iy = oy * 2 + qq / 2;
                        const uint32_t ix = ox * 2 + qq % 2;
                        const float *src = x.data() + (static_cast<size_t>(iy) * gridWidth + ix) * D;
                        float *dst = merged.data() + base;
                        for (uint32_t d = 0; d < D; ++d) dst[d * 4 + qq] = src[d];
                    }
                }
            dumpStage("encoder_out", merged, nTok, 4 * D);
            stamp("merge");
            const uint32_t mid0 = static_cast<uint32_t>(byName.at("mm.0.weight")->shape[1]);
            const uint32_t mid1 = static_cast<uint32_t>(byName.at("mm.1.weight")->shape[1]);
            const uint32_t outDim = static_cast<uint32_t>(byName.at("mm.2.weight")->shape[1]);
            auto u = linear(merged, weight("mm.0.weight", mid0, 4 * D), {}, nTok, 4 * D, mid0);
            parallelFor(static_cast<uint32_t>(u.size()), 65536, [&](uint32_t b, uint32_t e) {
                for (uint32_t i = b; i < e; ++i) u[i] = gelu(u[i]);
            });
            u = linear(u, weight("mm.1.weight", mid1, mid0), {}, nTok, mid0, mid1);
            parallelFor(static_cast<uint32_t>(u.size()), 65536, [&](uint32_t b, uint32_t e) {
                for (uint32_t i = b; i < e; ++i) u[i] = gelu(u[i]);
            });
            features = linear(u, weight("mm.2.weight", outDim, mid1), {}, nTok, mid1, outDim);
            dumpStage("projected", features, nTok, outDim);
            stamp("adapter");
            return true;
        } catch (const std::exception &e) {
            err = std::string("vision: CPU reference missing weight: ") + e.what();
            return false;
        }
    }
    std::vector<float> visionWeightF32(const MuseVisionWeight &w, uint32_t N, uint32_t K) {
        return toF32(w, N, K);
    }

    std::vector<float> visionLayerNorm(const std::vector<float> &x, const std::vector<float> &w,
                                       const std::vector<float> &b, uint32_t n, uint32_t c,
                                       float eps) {
        return layerNorm(x, w, b, n, c, eps);
    }

    void visionRope2d(std::vector<float> &v, const std::vector<int> &px,
                      const std::vector<int> &py, uint32_t n, uint32_t heads,
                      uint32_t headDim, double theta) {
        rope2d(v, px, py, n, heads, headDim, theta);
    }

    void visionGeluInPlace(std::vector<float> &x) {
        parallelFor(static_cast<uint32_t>(x.size()), 65536, [&](uint32_t b, uint32_t e) {
            for (uint32_t i = b; i < e; ++i) x[i] = gelu(x[i]);
        });
    }

    std::vector<float> visionAttention(const std::vector<float> &q,
                                       const std::vector<float> &k,
                                       const std::vector<float> &v, uint32_t n, uint32_t heads,
                                       uint32_t hd, bool full,
                                       const std::vector<uint32_t> &blockOf,
                                       const std::vector<uint32_t> &allKeys,
                                       const std::vector<std::vector<uint32_t>> &blockKeys) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const uint32_t chunks = 4;
        std::vector<float> att(static_cast<size_t>(n) * heads * hd, 0.0f);
        auto attTask = [&](uint32_t tb, uint32_t te) {
            std::vector<float> scores(n);
            for (uint32_t task = tb; task < te; ++task) {
                const uint32_t h = task / chunks;
                const uint32_t qb = task % chunks;
                const uint32_t i0 = qb * n / chunks;
                const uint32_t i1 = (qb + 1) * n / chunks;
                for (uint32_t i = i0; i < i1; ++i) {
                    const std::vector<uint32_t> &ks = full ? allKeys : blockKeys[blockOf[i]];
                    const float *qi = q.data() + static_cast<size_t>(i) * heads * hd + h * hd;
                    float mx = -1.0e30f;
                    for (size_t kk = 0; kk < ks.size(); ++kk) {
                        const float *kj =
                                k.data() + static_cast<size_t>(ks[kk]) * heads * hd + h * hd;
                        scores[kk] = dot(qi, kj, hd) * scale;
                        mx = std::max(mx, scores[kk]);
                    }
                    double sum = 0.0;
                    for (size_t kk = 0; kk < ks.size(); ++kk) {
                        scores[kk] = std::exp(scores[kk] - mx);
                        sum += scores[kk];
                    }
                    const float inv = static_cast<float>(1.0 / sum);
                    float *ai = att.data() + static_cast<size_t>(i) * heads * hd + h * hd;
                    for (size_t kk = 0; kk < ks.size(); ++kk) {
                        const float wgt = scores[kk] * inv;
                        const float *vj =
                                v.data() + static_cast<size_t>(ks[kk]) * heads * hd + h * hd;
                        for (uint32_t d = 0; d < hd; ++d) ai[d] += wgt * vj[d];
                    }
                }
            }
        };
        parallelFor(heads * chunks, 1, attTask);
        return att;
    }

    bool visionTowerInput(const MuseVisionConfig &config, const VisionWeightLookup &weight,
                          const std::vector<float> &patches, uint32_t gridWidth,
                          uint32_t gridHeight, std::vector<float> &x, std::string &err) {
        err.clear();
        const uint32_t n = gridWidth * gridHeight;
        const uint32_t D = config.embeddingLength;
        const uint32_t p = config.patchSize;
        const uint32_t T = config.patchTemporal;
        const uint32_t inPatch = 3u * p * p;
        const uint32_t spatial = gridHeight * gridWidth;
        if (T != 2u) {
            err = "vision: CPU reference expects patchTemporal 2";
            return false;
        }
        if (patches.size() < static_cast<size_t>(spatial) * 2u * inPatch) {
            err = "vision: patch buffer too small";
            return false;
        }
        x.assign(static_cast<size_t>(n) * D, 0.0f);
        const auto &pw0 = weight("v.patch_embd.weight", D, inPatch);
        const auto &pw1 = weight("v.patch_embd.weight.1", D, inPatch);
        parallelFor(spatial, 8, [&](uint32_t sb, uint32_t se) {
            for (uint32_t s = sb; s < se; ++s) {
                float *xo = x.data() + static_cast<size_t>(s) * D;
                const float *pp0 = patches.data() + static_cast<size_t>(s) * inPatch;
                const float *pp1 =
                        patches.data() + (static_cast<size_t>(spatial) + s) * inPatch;
                for (uint32_t o = 0; o < D; ++o) {
                    xo[o] += dot(pw0.data() + o * inPatch, pp0, inPatch) +
                             dot(pw1.data() + o * inPatch, pp1, inPatch);
                }
            }
        });
        const uint32_t posSide = static_cast<uint32_t>(std::lround(
                std::sqrt(static_cast<double>(config.maxPosition))));
        const auto &pe = weight("v.position_embd.weight", config.maxPosition, D);
        for (uint32_t y = 0; y < gridHeight; ++y)
            for (uint32_t xx = 0; xx < gridWidth; ++xx) {
                const float sx = (xx + 0.5f) * posSide / gridWidth - 0.5f;
                const float sy = (y + 0.5f) * posSide / gridHeight - 0.5f;
                const int x0 = static_cast<int>(std::floor(sx));
                const int y0 = static_cast<int>(std::floor(sy));
                const float fx = sx - x0;
                const float fy = sy - y0;
                const int x1 = std::min<int>(std::max<int>(x0 + 1, 0), posSide - 1);
                const int y1 = std::min<int>(std::max<int>(y0 + 1, 0), posSide - 1);
                const int cx0 = std::min<int>(std::max<int>(x0, 0), posSide - 1);
                const int cy0 = std::min<int>(std::max<int>(y0, 0), posSide - 1);
                const float *p00 = pe.data() + (static_cast<size_t>(cy0) * posSide + cx0) * D;
                const float *p10 = pe.data() + (static_cast<size_t>(cy0) * posSide + x1) * D;
                const float *p01 = pe.data() + (static_cast<size_t>(y1) * posSide + cx0) * D;
                const float *p11 = pe.data() + (static_cast<size_t>(y1) * posSide + x1) * D;
                float *dst = x.data() + (static_cast<size_t>(y) * gridWidth + xx) * D;
                for (uint32_t k = 0; k < D; ++k)
                    dst[k] += (p00[k] * (1 - fx) + p10[k] * fx) * (1 - fy) +
                              (p01[k] * (1 - fx) + p11[k] * fx) * fy;
            }
        dumpStage("after_posemb", x, n, D);
        x = layerNorm(x, weight("v.pre_ln.weight", D, 1), weight("v.pre_ln.bias", D, 1), n, D,
                      config.layerNormEps);
        return true;
    }

}// namespace tinycoder::musevision
