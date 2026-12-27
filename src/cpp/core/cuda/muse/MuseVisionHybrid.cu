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

// Muse vision hybrid encoder: the large projection GEMMs run on the device via
// launchQGemm (Q4_1/Q8_0 int8 stream-k, BF16), while layer norm, 2D RoPE,
// GELU, attention and the 2x2 merge run on the CPU reference helpers. The
// per-layer activations stay on the host, so the device is used only for the
// FLOP-dominant projections.

#include "MuseVisionCpuOps.hpp"

#include "GPUComputeInternal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace tinycoder::musevision {

    namespace {
        struct DeviceWeights {
            std::unordered_map<std::string, void *> map;
            ~DeviceWeights() {
                for (auto &kv: map) cudaFree(kv.second);
            }
        };

        size_t weightBytes(const MuseVisionWeight &w) {
            if (!w.bytes.empty()) return w.bytes.size();
            size_t elems = 1;
            for (uint32_t d: w.shape) elems *= d;
            if (w.type == 0) return elems * 4;
            if (w.type == 30) return elems * 2;
            if (w.type == 3) return elems / 32 * 20;
            if (w.type == 8) return elems / 32 * 34;
            return 0;
        }
    }// namespace

    bool encodeVisionHybrid(const MuseVisionConfig &config,
                            const std::vector<MuseVisionWeight> &weights,
                            const std::vector<float> &patches, uint32_t gridWidth,
                            uint32_t gridHeight, std::vector<float> &features,
                            std::string &err) {
        err.clear();
        features.clear();
        if (gridWidth == 0 || gridHeight == 0 || weights.empty()) {
            err = "vision: invalid hybrid input";
            return false;
        }
        std::unordered_map<std::string, const MuseVisionWeight *> byName;
        for (const auto &w: weights) byName[w.name] = &w;
        std::unordered_map<std::string, std::vector<float>> f32cache;
        VisionWeightLookup lookup = [&](const std::string &name, uint32_t N,
                                        uint32_t K) -> const std::vector<float> & {
            auto it = f32cache.find(name);
            if (it != f32cache.end()) return it->second;
            return f32cache.emplace(name, visionWeightF32(*byName.at(name), N, K)).first->second;
        };
        DeviceWeights dev;
        auto upload = [&](const std::string &name) -> void * {
            auto it = dev.map.find(name);
            if (it != dev.map.end()) return it->second;
            const MuseVisionWeight &w = *byName.at(name);
            const size_t bytes = weightBytes(w);
            if (bytes == 0) return nullptr;
            void *d = nullptr;
            if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
            if (cudaMemcpy(d, w.bytes.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(d);
                return nullptr;
            }
            dev.map[name] = d;
            return d;
        };
        // out[n][outN] = in[n][in] @ W^T (+ bias); W is a raw GGUF weight.
        auto gemm = [&](const std::string &wname, const std::vector<float> &inX, uint32_t n,
                        uint32_t in, uint32_t outN,
                        const std::vector<float> *bias) -> std::vector<float> {
            const MuseVisionWeight &w = *byName.at(wname);
            void *dw = upload(wname);
            if (dw == nullptr) {
                err = "vision: device weight upload failed for " + wname;
                return {};
            }
            float *dx = nullptr;
            float *dy = nullptr;
            if (cudaMalloc(&dx, static_cast<size_t>(n) * in * 4) != cudaSuccess) {
                err = "vision: device input allocation failed";
                return {};
            }
            if (cudaMalloc(&dy, static_cast<size_t>(n) * outN * 4) != cudaSuccess) {
                cudaFree(dx);
                err = "vision: device output allocation failed";
                return {};
            }
            if (cudaMemcpy(dx, inX.data(), static_cast<size_t>(n) * in * 4,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(dx);
                cudaFree(dy);
                err = "vision: device input upload failed";
                return {};
            }
            uint32_t blocks = 0;
            uint32_t rowBytes = 0;
            if (w.type == 3) {
                blocks = in / 32;
                rowBytes = blocks * 20;
            } else if (w.type == 8) {
                blocks = in / 32;
                rowBytes = blocks * 34;
            } else if (w.type == 30) {
                blocks = 0;
                rowBytes = in * 2;
            }
            const bool ok = tinycoder::gpu::launchQGemm(
                    static_cast<int>(w.type), dw, dx, dy, n, outN, in, rowBytes, blocks,
                    nullptr, 0);
            const cudaError_t syncErr = cudaDeviceSynchronize();
            std::vector<float> y(static_cast<size_t>(n) * outN, 0.0f);
            if (ok && syncErr == cudaSuccess) {
                cudaMemcpy(y.data(), dy, static_cast<size_t>(n) * outN * 4,
                           cudaMemcpyDeviceToHost);
            }
            cudaFree(dx);
            cudaFree(dy);
            if (!ok || syncErr != cudaSuccess) {
                err = "vision: device GEMM failed for " + wname;
                return {};
            }
            if (bias != nullptr && !bias->empty()) {
                for (uint32_t i = 0; i < n; ++i) {
                    float *row = y.data() + static_cast<size_t>(i) * outN;
                    for (uint32_t o = 0; o < outN; ++o) row[o] += (*bias)[o];
                }
            }
            return y;
        };

        std::vector<float> x;
        if (!visionTowerInput(config, lookup, patches, gridWidth, gridHeight, x, err))
            return false;
        const uint32_t n = gridWidth * gridHeight;
        const uint32_t D = config.embeddingLength;
        const uint32_t inter = config.feedForwardLength;
        const uint32_t heads = config.headCount;
        const uint32_t hd = config.headDim;
        const uint32_t win = config.windowSide;
        const uint32_t blocksX = gridWidth / std::max(1u, win);
        std::vector<int> posW(n), posH(n);
        std::vector<uint32_t> blockOf(n);
        std::vector<uint32_t> allKeys(n);
        for (uint32_t i = 0; i < n; ++i) allKeys[i] = i;
        std::vector<std::vector<uint32_t>> blockKeys((gridHeight / win) * blocksX);
        for (uint32_t y = 0; y < gridHeight; ++y)
            for (uint32_t xx = 0; xx < gridWidth; ++xx) {
                const uint32_t i = y * gridWidth + xx;
                posW[i] = static_cast<int>(xx) + 1;
                posH[i] = static_cast<int>(y) + 1;
                blockOf[i] = (y / win) * blocksX + (xx / win);
                blockKeys[blockOf[i]].push_back(i);
            }
        const float eps = config.layerNormEps;
        const double theta = config.ropeTheta;
        const bool dbg = std::getenv("TINYCODER_MUSE_DEBUG") != nullptr;
        for (uint32_t l = 0; l < config.blockCount; ++l) {
            const auto lt0 = std::chrono::steady_clock::now();
            const bool full = config.isFullLayer(l);
            const std::string blk = "v.blk." + std::to_string(l) + ".";
            const auto ln1 = visionLayerNorm(x, lookup(blk + "ln1.weight", D, 1),
                                             lookup(blk + "ln1.bias", D, 1), n, D, eps);
            auto q = gemm(blk + "attn_q.weight", ln1, n, D, D, &lookup(blk + "attn_q.bias", D, 1));
            if (q.empty()) return false;
            auto k = gemm(blk + "attn_k.weight", ln1, n, D, D, &lookup(blk + "attn_k.bias", D, 1));
            if (k.empty()) return false;
            auto v = gemm(blk + "attn_v.weight", ln1, n, D, D, &lookup(blk + "attn_v.bias", D, 1));
            if (v.empty()) return false;
            visionRope2d(q, posW, posH, n, heads, hd, theta);
            visionRope2d(k, posW, posH, n, heads, hd, theta);
            const auto at0 = std::chrono::steady_clock::now();
            const auto att = visionAttention(q, k, v, n, heads, hd, full, blockOf, allKeys,
                                             blockKeys);
            const double attnMs = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - at0)
                                          .count();
            const auto out = gemm(blk + "attn_out.weight", att, n, D, D,
                                  &lookup(blk + "attn_out.bias", D, 1));
            if (out.empty()) return false;
            for (size_t i = 0; i < x.size(); ++i) x[i] += out[i];
            const auto ln2 = visionLayerNorm(x, lookup(blk + "ln2.weight", D, 1),
                                             lookup(blk + "ln2.bias", D, 1), n, D, eps);
            auto up = gemm(blk + "ffn_up.weight", ln2, n, D, inter,
                           &lookup(blk + "ffn_up.bias", inter, 1));
            if (up.empty()) return false;
            visionGeluInPlace(up);
            const auto down = gemm(blk + "ffn_down.weight", up, n, inter, D,
                                   &lookup(blk + "ffn_down.bias", D, 1));
            if (down.empty()) return false;
            for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
            if (dbg && (l < 4 || l + 1 == config.blockCount)) {
                const double total = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - lt0)
                                             .count();
                std::fprintf(stderr, "[vis-h] layer %u: %.0f ms attn=%.0f ms\n", l,
                             total, attnMs);
            }
        }
        x = visionLayerNorm(x, lookup("v.post_ln.weight", D, 1),
                            lookup("v.post_ln.bias", D, 1), n, D, eps);
        const uint32_t ow = gridWidth / 2;
        const uint32_t oh = gridHeight / 2;
        const uint32_t nTok = ow * oh;
        std::vector<float> merged(static_cast<size_t>(nTok) * 4 * D);
        for (uint32_t oy = 0; oy < oh; ++oy)
            for (uint32_t ox = 0; ox < ow; ++ox)
                for (uint32_t qq = 0; qq < 4; ++qq) {
                    const uint32_t iy = oy * 2 + qq / 2;
                    const uint32_t ix = ox * 2 + qq % 2;
                    const float *src =
                            x.data() + (static_cast<size_t>(iy) * gridWidth + ix) * D;
                    float *dst = merged.data() +
                                 ((static_cast<size_t>(oy) * ow + ox) * 4 + qq) * D;
                    std::copy(src, src + D, dst);
                }
        const uint32_t mid0 = static_cast<uint32_t>(byName.at("mm.0.weight")->shape[1]);
        const uint32_t mid1 = static_cast<uint32_t>(byName.at("mm.1.weight")->shape[1]);
        const uint32_t outDim = static_cast<uint32_t>(byName.at("mm.2.weight")->shape[1]);
        auto u = gemm("mm.0.weight", merged, nTok, 4 * D, mid0, nullptr);
        if (u.empty()) return false;
        visionGeluInPlace(u);
        u = gemm("mm.1.weight", u, nTok, mid0, mid1, nullptr);
        if (u.empty()) return false;
        visionGeluInPlace(u);
        features = gemm("mm.2.weight", u, nTok, mid1, outDim, nullptr);
        return !features.empty();
    }

}// namespace tinycoder::musevision
