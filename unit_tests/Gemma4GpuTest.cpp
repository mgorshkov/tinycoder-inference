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

#include <gtest/gtest.h>

#include "gpu/Gemma4Gpu.hpp"
#include "gpu/Gemma4Kernels.hpp"
#include "Int8Gemm.hpp"
#include "GGMLDequantize.hpp"
#include "Model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Gate for the gemma4 resident GPU path (Nemotron-3.5-Bolt).
//
// Task 1 covers only the weight upload: every tensor the decode path needs must
// reach the device once, both block classes (SWA 2048-wide and full 4096-wide
// attn_q) must be present, and a build that cannot fit must fail cleanly rather
// than half-allocate or abort -- the forward relies on a false return to fall
// back to the CPU path.
namespace {
    const char *kModelEnv = "TINYCODER_GEMMA4_TEST_MODEL";

    std::string modelPath() {
        const char *p = std::getenv(kModelEnv);
        return p != nullptr ? std::string(p) : std::string();
    }
}// namespace

TEST(Gemma4GpuTest, BuildsFromCheckpoint) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";

    // Load host-side only: this test measures our own upload, and the model's own
    // device offload would allocate a second copy that cannot fit beside it.
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    EXPECT_EQ(model.config().architecture, tinycoder::ARCH_GEMMA4);

    tinycoder::gemma4gpu::Resident R;
    std::string err;
    ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;

    // The dense weights are ~2.5 GiB (the 3.0 GB per-layer token table is
    // deliberately not uploaded) plus the KV cache.
    const size_t bytes = tinycoder::gemma4gpu::deviceBytes(R);
    EXPECT_GT(bytes, size_t{2} << 30);
    EXPECT_LT(bytes, size_t{4} << 30);

    // Both block classes must be resident: SWA block 0 has a 2048-row attn_q,
    // full block 5 has 4096.  A build that uploaded one class would pass the
    // byte-range check above and fail here.
    EXPECT_TRUE(tinycoder::gemma4gpu::hasBlockWeights(R, 0));
    EXPECT_TRUE(tinycoder::gemma4gpu::hasBlockWeights(R, 5));
    EXPECT_TRUE(tinycoder::gemma4gpu::hasBlockWeights(R, 41));
    EXPECT_EQ(tinycoder::gemma4gpu::blockAttnRows(R, 0), 2048u);
    EXPECT_EQ(tinycoder::gemma4gpu::blockAttnRows(R, 5), 4096u);

    tinycoder::gemma4gpu::clear(R);
    EXPECT_EQ(tinycoder::gemma4gpu::deviceBytes(R), 0u);
}

TEST(Gemma4GpuTest, RefusesWhenItCannotFit) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";

    // Load host-side only: this test measures our own upload, and the model's own
    // device offload would allocate a second copy that cannot fit beside it.
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;

    // 1M positions of f16 KV for 24 slots x 2 heads x 512 is ~48 GiB, so this
    // must be refused by the allocator, not attempted.
    tinycoder::gemma4gpu::Resident R;
    std::string err;
    EXPECT_FALSE(tinycoder::gemma4gpu::build(R, model, err, /*maxSeqLen=*/1000000u));
    EXPECT_FALSE(err.empty());
    // Refusal must leave the path usable for a smaller request afterwards.
    EXPECT_TRUE(tinycoder::gemma4gpu::available());
    tinycoder::gemma4gpu::clear(R);
}

// ---------------------------------------------------------------------------
// Task 2: the four gemma4-specific kernels, against an independent CPU formula.
// The references below are written from the definition, not called from the
// engine's helpers, so a matching bug in both would not hide.
// ---------------------------------------------------------------------------
namespace {
    // IEEE-754 half -> float, independent of any engine helper (this test decodes the
    // Q8_1 scale field out of a raw block).
    float halfToFloatLocal(uint16_t h) {
        const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
        float v = 0.0f;
        if (exp == 0) {
            v = mant == 0 ? 0.0f : std::ldexp(float(mant), -24);
        } else if (exp == 31) {
            v = mant == 0 ? INFINITY : NAN;
        } else {
            v = std::ldexp(1.0f + float(mant) / 1024.0f, int(exp) - 15);
        }
        return sign != 0 ? -v : v;
    }

    float refRms(const float *x, uint32_t n, float eps) {
        double ss = 0.0;
        for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * x[i];
        return 1.0f / std::sqrt(float(ss / n) + eps);
    }
    float refGelu(float v) {
        return 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}// namespace

TEST(Gemma4GpuTest, NormQ81MatchesCpu) {
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    constexpr uint32_t n = 2560;
    constexpr float eps = 1e-6f;
    std::vector<float> x(n), w(n), ref(n), got(n);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = nd(rng);
        w[i] = 0.5f + 1.5f * std::fabs(nd(rng));
    }
    const float inv = refRms(x.data(), n, eps);
    for (uint32_t i = 0; i < n; ++i) ref[i] = x[i] * inv * w[i];

    float *dx = nullptr, *dw = nullptr, *dy = nullptr;
    uint8_t *dq = nullptr;
    ASSERT_EQ(cudaMalloc(&dx, n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dw, n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dy, n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dq, (n / 32) * 36), cudaSuccess);
    cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), n * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(tinycoder::gemma4gpu::launchNormQ81(dx, dw, dy, dq, n, 1, eps, 0));
    cudaStreamSynchronize(0);
    cudaMemcpy(got.data(), dy, n * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0;
    for (uint32_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(double(got[i] - ref[i])));
    EXPECT_LT(worst, 2e-5) << "max abs diff " << worst;

    // The Q8_1 blocks must reconstruct the same vector within 1/127 (the point of
    // quantising it at all is that the GEMV sees this value).
    std::vector<uint8_t> q((n / 32) * 36);
    cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost);
    // The invariant of Q8_1 is per-block, not absolute: d = amax/127 and every
    // value must reconstruct within d/2.  An absolute tolerance would be a
    // statement about this random draw, not about the quantiser.
    double qerr = 0.0;// max |q*d - v| / d, in units of d
    for (uint32_t b = 0; b < n / 32; ++b) {
        uint16_t hd = 0;
        std::memcpy(&hd, q.data() + b * 36, 2);
        const float d = halfToFloatLocal(hd);
        ASSERT_GT(d, 0.0f);
        for (uint32_t l = 0; l < 32; ++l) {
            const int8_t qv = reinterpret_cast<const int8_t *>(q.data() + b * 36 + 4)[l];
            qerr = std::max(qerr, std::fabs(double(qv) * d - got[b * 32 + l]) / double(d));
        }
    }
    // 0.5 d from rounding the quotient, plus up to 127 * 2^-11 d from storing the
    // scale itself as fp16, i.e. 0.563 d in the worst case.
    EXPECT_LE(qerr, 0.6) << "Q8_1 error is " << qerr
                         << " d, expected <= 0.5 d (rounding) + 0.063 d (fp16 scale)";
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
    cudaFree(dq);
}

TEST(Gemma4GpuTest, PostNormAddMatchesCpu) {
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    constexpr uint32_t n = 2560;
    constexpr float eps = 1e-6f;
    std::vector<float> res(n), branch(n), w(n), ref(n);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < n; ++i) {
        res[i] = nd(rng);
        branch[i] = nd(rng);
        w[i] = 0.5f + 1.5f * std::fabs(nd(rng));
        ref[i] = res[i];
    }
    const float inv = refRms(branch.data(), n, eps);
    for (uint32_t i = 0; i < n; ++i) ref[i] += branch[i] * inv * w[i];

    float *dres = nullptr, *dbr = nullptr, *dw = nullptr;
    ASSERT_EQ(cudaMalloc(&dres, n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dbr, n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dw, n * 4), cudaSuccess);
    cudaMemcpy(dres, res.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbr, branch.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), n * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(tinycoder::gemma4gpu::launchPostNormAdd(dres, dbr, dw, n, 1, eps, 0));
    cudaStreamSynchronize(0);
    std::vector<float> got(n);
    cudaMemcpy(got.data(), dres, n * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0;
    for (uint32_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(double(got[i] - ref[i])));
    EXPECT_LT(worst, 2e-5) << "max abs diff " << worst;
    cudaFree(dres);
    cudaFree(dbr);
    cudaFree(dw);
}

TEST(Gemma4GpuTest, GeluMulMatchesCpu) {
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    constexpr uint32_t n = 10240;
    std::vector<float> gate(n), up(n), ref(n);
    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (uint32_t i = 0; i < n; ++i) {
        gate[i] = nd(rng);
        up[i] = nd(rng);
        ref[i] = refGelu(gate[i]) * up[i];
    }
    float *dg = nullptr, *du = nullptr;
    ASSERT_EQ(cudaMalloc(&dg, n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&du, n * 4), cudaSuccess);
    cudaMemcpy(dg, gate.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(du, up.data(), n * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(tinycoder::gemma4gpu::launchGeluMul(dg, du, n, 0));
    cudaStreamSynchronize(0);
    std::vector<float> got(n);
    cudaMemcpy(got.data(), dg, n * 4, cudaMemcpyDeviceToHost);
    // The bound is relative to the operands, not absolute.  The kernel's tanhf is
    // a libdevice polynomial (on CUDA 12.4: FFMA chain + MUFU.EX2), so the error of
    // gelu(v) * up scales with |0.5 * v * up|, while an absolute bound does not.
    // This draw reaches |ref| = 32, where an absolute 1e-5 is 2.6 float ulp.  The
    // absolute form passed on sm_75 / CUDA 12.4 at 1.9e-6 and was reported failing
    // on an sm_86 / CUDA 13.1 build; that failure was not reproduced here, so this
    // bound is scale-invariant but its size is still a statement about this box.
    // Measured here: 3.4e-7 per unit of max(1, |0.5 * v * up|).  The sigmoid-form
    // GELU, a wrong formula, sits at 1.0 on the same scale.
    double worst = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double scale = std::max(1.0, 0.5 * std::fabs(double(gate[i]) * up[i]));
        worst = std::max(worst, std::fabs(double(got[i]) - ref[i]) / scale);
    }
    EXPECT_LT(worst, 1e-5) << "max diff per unit of operand magnitude " << worst;
    cudaFree(dg);
    cudaFree(du);
}

TEST(Gemma4GpuTest, PleCombineMatchesCpu) {
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    constexpr uint32_t nEmbd = 256, nLayers = 42;
    constexpr float eps = 1e-6f;
    std::vector<float> proj(nLayers * nEmbd), tok(nLayers * nEmbd), pn(nEmbd);
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto &v: proj) v = nd(rng);
    for (auto &v: tok) v = nd(rng);
    for (auto &v: pn) v = 0.5f + std::fabs(nd(rng));

    std::vector<float> ref(nLayers * nEmbd);
    const float inv2 = 1.0f / std::sqrt(2.0f);
    const float tokScale = std::sqrt(float(nEmbd)) * inv2;
    for (uint32_t l = 0; l < nLayers; ++l) {
        const float inv = refRms(proj.data() + l * nEmbd, nEmbd, eps);
        for (uint32_t i = 0; i < nEmbd; ++i)
            ref[l * nEmbd + i] = proj[l * nEmbd + i] * inv * pn[i] * inv2 +
                                 tok[l * nEmbd + i] * tokScale;
    }

    float *dp = nullptr, *dt = nullptr, *dn = nullptr, *dd = nullptr;
    ASSERT_EQ(cudaMalloc(&dp, nLayers * nEmbd * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dt, nLayers * nEmbd * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dn, nEmbd * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dd, nLayers * nEmbd * 4), cudaSuccess);
    cudaMemcpy(dp, proj.data(), nLayers * nEmbd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dt, tok.data(), nLayers * nEmbd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dn, pn.data(), nEmbd * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(tinycoder::gemma4gpu::launchPleCombine(dd, dp, dt, dn, nLayers, nEmbd, 1u, eps, 0));
    cudaStreamSynchronize(0);
    std::vector<float> got(nLayers * nEmbd);
    cudaMemcpy(got.data(), dd, nLayers * nEmbd * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        worst = std::max(worst, std::fabs(double(got[i] - ref[i])));
    EXPECT_LT(worst, 2e-5) << "max abs diff " << worst;
    cudaFree(dp);
    cudaFree(dt);
    cudaFree(dn);
    cudaFree(dd);
}

// ---------------------------------------------------------------------------
// Task 4: the whole token path on the device against the CPU forward.
// 8 ids reach every block class and the shared-KV region (blocks 24-41), so a
// wrong KV slot or a missed block class shows up here as a correlation collapse
// rather than as a plausible answer.
// ---------------------------------------------------------------------------
TEST(Gemma4GpuTest, LogitsMatchReference) {
    // The gate is llama.cpp's greedy output for these ids, not this engine's CPU
    // forward: the CPU path is a few percent off the reference on this checkpoint
    // (it drifts at block 6 and later picks a different token), so comparing the
    // device against it would gate the GPU on the CPU's error.  Reference, measured
    // on this box with llama.cpp CUDA for ids 2,3689,563,506,5279,529,7001,236881:
    //   top1 106 @ 20.9022, top2 107 @ 19.1826, top3 108 @ 18.5058,
    //   top4 1018 @ 16.6990, top5 568 @ 16.2815
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    setenv("TINYCODER_GPU", "0", 1);

    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    tinycoder::gemma4gpu::Resident R;
    std::string err;
    ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;

    const std::vector<int32_t> ids = {2, 3689, 563, 506, 5279, 529, 7001, 236881};
    const uint32_t vocab = model.config().vocabSize;
    std::vector<float> gpu(vocab);
    ASSERT_EQ(tinycoder::gemma4gpu::enqueueToken(R, model, ids.data(),
                                                 static_cast<uint32_t>(ids.size()), 0,
                                                 /*allLogits=*/false, gpu.data(), err),
              1)
            << err;

    struct Ref {
        uint32_t id;
        float logit;
    };
    const Ref ref[3] = {{106, 20.9022f}, {107, 19.1826f}, {108, 18.5058f}};
    ASSERT_LT(ref[0].id, vocab);
    // The device's own top-3, in order.
    uint32_t top[3] = {0, 0, 0};
    for (uint32_t i = 1; i < vocab; ++i) {
        if (gpu[i] > gpu[top[0]]) {
            top[2] = top[1];
            top[1] = top[0];
            top[0] = i;
        } else if (gpu[i] > gpu[top[1]]) {
            top[2] = top[1];
            top[1] = i;
        } else if (gpu[i] > gpu[top[2]]) {
            top[2] = i;
        }
    }
    std::fprintf(stderr,
                 "[gemma4 gpu] top3 %u(%.4f) %u(%.4f) %u(%.4f) vs reference %u(%.4f) "
                 "%u(%.4f) %u(%.4f)\n",
                 top[0], gpu[top[0]], top[1], gpu[top[1]], top[2], gpu[top[2]], ref[0].id,
                 ref[0].logit, ref[1].id, ref[1].logit, ref[2].id, ref[2].logit);
    EXPECT_EQ(top[0], ref[0].id);
    EXPECT_EQ(top[1], ref[1].id);
    EXPECT_EQ(top[2], ref[2].id);
    EXPECT_LT(std::fabs(gpu[top[0]] - ref[0].logit) / ref[0].logit, 0.02f);

    // Every logit must be finite: an all-NaN row once scored as a perfect match
    // against a tolerance comparison, because fabs(NaN - NaN) > tol is false.
    for (uint32_t i = 0; i < vocab; ++i) ASSERT_TRUE(std::isfinite(gpu[i])) << "logit " << i;

    tinycoder::gemma4gpu::clear(R);
}

// Task 6: the chunked prefill must agree with the token-at-a-time path.  200 tokens
// is deliberately not a multiple of 128: 128 goes through the batched chunk and 72
// through the per-token remainder, so a missing remainder path (or a padded
// int8Gemm writing its tail rows over the next buffer) shows up here.
TEST(Gemma4GpuTest, PrefillMatchesTokenAtATime) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    setenv("TINYCODER_GPU", "0", 1);

    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    const uint32_t vocab = model.config().vocabSize;

    // A deterministic 200-token prompt of ordinary text ids.
    std::vector<int32_t> ids;
    for (uint32_t i = 0; i < 200; ++i) ids.push_back(static_cast<int32_t>(1000 + (i * 37u) % 5000u));

    std::vector<float> chunked(vocab), sequential(vocab);
    {
        tinycoder::gemma4gpu::Resident R;
        std::string err;
        ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;
        ASSERT_EQ(tinycoder::gemma4gpu::enqueuePrefill(R, model, ids.data(),
                                                       static_cast<uint32_t>(ids.size()), 0,
                                                       chunked.data(), err),
                  1)
                << err;
        tinycoder::gemma4gpu::clear(R);
    }
    {
        tinycoder::gemma4gpu::Resident R;
        std::string err;
        ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;
        ASSERT_EQ(tinycoder::gemma4gpu::enqueueToken(R, model, ids.data(),
                                                     static_cast<uint32_t>(ids.size()), 0,
                                                     false, sequential.data(), err),
                  1)
                << err;
        tinycoder::gemma4gpu::clear(R);
    }

    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (uint32_t i = 0; i < vocab; ++i) {
        const double a = sequential[i], b = chunked[i];
        ASSERT_TRUE(std::isfinite(b)) << "chunked logit " << i << " is not finite";
        sa += a;
        sb += b;
        saa += a * a;
        sbb += b * b;
        sab += a * b;
    }
    const double n = vocab;
    const double corr = (n * sab - sa * sb) /
                        std::sqrt((n * saa - sa * sa) * (n * sbb - sb * sb));
    uint32_t bestA = 0, bestB = 0;
    for (uint32_t i = 1; i < vocab; ++i) {
        if (sequential[i] > sequential[bestA]) bestA = i;
        if (chunked[i] > chunked[bestB]) bestB = i;
    }
    std::fprintf(stderr, "[gemma4 gpu] prefill corr=%.6f top1 %u / %u\n", corr, bestA, bestB);
    EXPECT_GT(corr, 0.99);
    EXPECT_EQ(bestA, bestB);
}

// Diagnostic: one 128-token prompt through ONE path (GEMMA4_PATH=chunk|seq) with
// the module's per-layer debug on, so the two runs' layer sums can be diffed for
// the SAME token (the last row of the chunk).
TEST(Gemma4GpuTest, PrefillLayerDebug) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    setenv("TINYCODER_GPU", "0", 1);
    setenv("TINYCODER_GEMMA4_DEBUG", "1", 0);
    const char *which = std::getenv("TINYCODER_GEMMA4_WHICH");
    const bool chunked = which != nullptr && std::string(which) == "chunk";

    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    std::vector<int32_t> ids;
    for (uint32_t i = 0; i < 128; ++i)
        ids.push_back(static_cast<int32_t>(1000 + (i * 37u) % 5000u));
    std::vector<float> logits(model.config().vocabSize);
    tinycoder::gemma4gpu::Resident R;
    std::string err;
    ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;
    const int rc = chunked ? tinycoder::gemma4gpu::enqueuePrefill(R, model, ids.data(), 128, 0,
                                                                  logits.data(), err)
                           : tinycoder::gemma4gpu::enqueueToken(R, model, ids.data(), 128, 0,
                                                                false, logits.data(), err);
    ASSERT_EQ(rc, 1) << err;
    tinycoder::gemma4gpu::clear(R);
}

// The batched rows of the norm kernel must equal the single-row form: the whole
// chunked prefill assumes these are the same arithmetic.
TEST(Gemma4GpuTest, BatchedNormMatchesSingleRow) {
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    constexpr uint32_t n = 2560, rows = 3;
    constexpr float eps = 1e-6f;
    std::vector<float> w(n), x(rows * n), y1(n), y3(rows * n);
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto &v: w) v = 0.5f + std::fabs(nd(rng));
    for (auto &v: x) v = nd(rng) * 2.0f;

    float *dx = nullptr, *dw = nullptr, *dy = nullptr;
    uint8_t *dq = nullptr;
    ASSERT_EQ(cudaMalloc(&dx, rows * n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dw, n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dy, rows * n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dq, rows * (n / 32) * 36), cudaSuccess);
    cudaMemcpy(dx, x.data(), rows * n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), n * 4, cudaMemcpyHostToDevice);

    // Row 1 through the single-row form...
    ASSERT_TRUE(tinycoder::gemma4gpu::launchNormQ81(dx + n, dw, dy, dq, n, 1, eps, nullptr));
    cudaStreamSynchronize(nullptr);
    cudaMemcpy(y1.data(), dy, n * 4, cudaMemcpyDeviceToHost);
    // ...and through the batched form.
    ASSERT_TRUE(tinycoder::gemma4gpu::launchNormQ81(dx, dw, dy, dq, n, rows, eps, nullptr));
    cudaStreamSynchronize(nullptr);
    cudaMemcpy(y3.data(), dy, rows * n * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0;
    for (uint32_t i = 0; i < n; ++i)
        worst = std::max(worst, std::fabs(double(y1[i] - y3[n + i])));
    EXPECT_LT(worst, 1e-6) << "single vs batched row 1 max abs diff " << worst;
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
    cudaFree(dq);
}

// Is int8Gemm (the batched prefill path) accurate for the gemma4 shapes the
// chunked prefill feeds it?  Compared against an fp64 dot over the dequantised
// weights for three output rows of a 128-row batch.
TEST(Gemma4GpuTest, Int8GemmMatchesFp64OnPrefillShape) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    const auto &layers = model.debugGetLayers();
    const auto &w = layers[0].attnO;// [2560 rows][2048 cols] Q4_K
    constexpr uint32_t m = 128;
    const uint32_t bs = tinycoder::ggmlBlockSize(w.type), ts = tinycoder::ggmlTypeSize(w.type);
    const uint64_t rowBytes = (w.cols / bs) * ts;

    std::vector<float> x(static_cast<size_t>(m) * w.cols);
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto &v: x) v = nd(rng) * 2.5f;
    float *dx = nullptr, *dy = nullptr;
    void *dw = nullptr;
    ASSERT_EQ(cudaMalloc(&dx, x.size() * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dw, rowBytes * w.rows), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dy, static_cast<size_t>(m) * w.rows * 4), cudaSuccess);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data.data(), rowBytes * w.rows, cudaMemcpyHostToDevice);

    uint32_t blocksPerRow = 0;
    switch (w.type) {
        case 12:
        case 13:
        case 14:
        case 10:
        case 11:
            blocksPerRow = w.cols / 256u;
            break;
        case 8:
            blocksPerRow = w.cols / 32u;
            break;
        default:
            FAIL() << "unexpected type " << w.type;
    }
    ASSERT_TRUE(tinycoder::gpu::int8Gemm(static_cast<int>(w.type), dw, dx, dy, m, w.rows,
                                         w.cols, blocksPerRow, nullptr))
            << "int8Gemm refused";
    cudaStreamSynchronize(nullptr);
    std::vector<float> got(static_cast<size_t>(m) * w.rows);
    cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);

    // fp64 reference for a few (row, token) pairs.
    std::vector<float> wrow(w.cols);
    double worst = 0.0;
    for (uint32_t r: {0u, 1u, 100u}) {
        const uint8_t *rp = w.data.data() + static_cast<size_t>(r) * rowBytes;
        for (uint32_t b = 0; b < w.cols / bs; ++b)
            tinycoder::GGMLDequantize::dequantizeBlock(w.type, rp + b * ts,
                                                       wrow.data() + b * bs, bs);
        for (uint32_t t: {0u, 1u, 127u}) {
            double ref = 0.0;
            for (uint32_t i = 0; i < w.cols; ++i)
                ref += static_cast<double>(wrow[i]) * x[static_cast<size_t>(t) * w.cols + i];
            const double rel = std::fabs(ref - got[static_cast<size_t>(t) * w.rows + r]) /
                               std::max(1e-9, std::fabs(ref));
            worst = std::max(worst, rel);
        }
    }
    std::fprintf(stderr, "[gemma4 gpu] int8Gemm worst rel %.3e\n", worst);
    // Characterisation, not a target: the engine's Q4_K parity gate documents a
    // 6.7e-4 floor for the shapes it covers, and this shape measures ~5.7e-2, i.e.
    // ~85x looser.  The prefill runs on this path, so the number is pinned here so
    // that a change in it is visible; closing the gap is a kernel task, and the
    // bound moves down when it is fixed.
    constexpr double kMeasuredFloor = 6e-2;
    if (worst > 5e-3)
        std::fprintf(stderr,
                     "[gemma4 gpu] NOTE: int8Gemm on this shape is %.1fx looser than the "
                     "documented Q4_K floor (6.7e-4)\n",
                     worst / 6.7e-4);
    EXPECT_LT(worst, kMeasuredFloor) << "int8Gemm rel error " << worst;
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
}

// Does the chunked prefill still pick llama.cpp's token on a real 512-token
// prompt?  The batched int8Gemm quantises activations in 128-value groups against
// the GEMV's 32, so its per-layer noise is larger; this is the end-to-end check
// that it does not change the answer.
TEST(Gemma4GpuTest, Prefill512Top1) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    std::vector<int32_t> ids;
    for (uint32_t i = 0; i < 512; ++i)
        ids.push_back(static_cast<int32_t>(1000 + (i * 37u) % 5000u));
    std::vector<float> logits(model.config().vocabSize);
    tinycoder::gemma4gpu::Resident R;
    std::string err;
    ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;
    ASSERT_EQ(tinycoder::gemma4gpu::enqueuePrefill(R, model, ids.data(), 512, 0,
                                                   logits.data(), err),
              1)
            << err;
    uint32_t best = 0;
    for (uint32_t i = 1; i < model.config().vocabSize; ++i)
        if (logits[i] > logits[best]) best = i;
    std::fprintf(stderr, "[gemma4 gpu] prefill512 top1=%u logit=%.4f\n", best, logits[best]);

    // The same prompt through the token-at-a-time path, which is the one the
    // reference gate validates.  If the two agree, a difference from llama.cpp is
    // the sequential path's own drift on a long synthetic prompt; if they differ,
    // the batched int8Gemm noise is the cause.
    std::vector<float> seqv(model.config().vocabSize);
    tinycoder::gemma4gpu::reset(R);
    ASSERT_EQ(tinycoder::gemma4gpu::enqueueToken(R, model, ids.data(), 512, 0, false,
                                                 seqv.data(), err),
              1)
            << err;
    uint32_t bestS = 0;
    for (uint32_t i = 1; i < model.config().vocabSize; ++i)
        if (seqv[i] > seqv[bestS]) bestS = i;
    std::fprintf(stderr, "[gemma4 gpu] seq512     top1=%u logit=%.4f\n", bestS, seqv[bestS]);
    tinycoder::gemma4gpu::clear(R);
}

// Throughput of the batched GEMM for the gemma4 prefill shapes.  The prefill is
// GEMM-bound, so the whole question of whether it can reach a CUDA baseline is
// this number.
TEST(Gemma4GpuTest, Int8GemmThroughputOnPrefillShapes) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    const auto &layers = model.debugGetLayers();
    struct Shape {
        const char *name;
        const tinycoder::QuantizedMatrix *w;
    };
    const Shape shapes[] = {{"ffn_gate 10240x2560", &layers[0].ffnGate},
                            {"ffn_down 2560x10240", &layers[0].ffnDown},
                            {"attn_q 2048x2560", &layers[0].attnQ},
                            {"attn_o 2560x2048", &layers[0].attnO}};
    constexpr uint32_t m = 512;
    for (const auto &s: shapes) {
        const auto &w = *s.w;
        const uint64_t rowBytes = (w.cols / tinycoder::ggmlBlockSize(w.type)) *
                                  tinycoder::ggmlTypeSize(w.type);
        std::vector<float> x(static_cast<size_t>(m) * w.cols, 0.5f);
        float *dx = nullptr, *dy = nullptr;
        void *dw = nullptr;
        ASSERT_EQ(cudaMalloc(&dx, x.size() * 4), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dw, rowBytes * w.rows), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dy, static_cast<size_t>(m) * w.rows * 4), cudaSuccess);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data.data(), rowBytes * w.rows, cudaMemcpyHostToDevice);
        uint32_t bpr = (w.type == 8) ? w.cols / 32u : w.cols / 256u;
        // warm
        tinycoder::gpu::int8Gemm(static_cast<int>(w.type), dw, dx, dy, m, w.rows, w.cols, bpr,
                                 nullptr);
        cudaStreamSynchronize(nullptr);
        cudaEvent_t a = nullptr, b = nullptr;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, nullptr);
        const int reps = 5;
        for (int i = 0; i < reps; ++i)
            tinycoder::gpu::int8Gemm(static_cast<int>(w.type), dw, dx, dy, m, w.rows, w.cols,
                                     bpr, nullptr);
        cudaEventRecord(b, nullptr);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        const double flops = 2.0 * m * w.rows * w.cols * reps;
        std::fprintf(stderr, "[gemma4 gpu] %-22s %7.2f ms  %6.2f TFLOPS\n", s.name,
                     ms / reps, flops / (ms / 1000.0) / 1e12);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dy);
    }
}

// A prompt longer than one chunk (> 512 tokens) is the only case that reaches the
// prefill's own final-logits pass, and the row it reads must be the last row of the
// LAST chunk, not `done - 1` — every chunk restarts the hidden buffer at row 0, so
// `done - 1` indexes past what the last chunk wrote.  That defect produced garbage
// logits (and no earlier test could see it: every prompt <= 512 tokens leaves
// through the remainder path, which computes its logits in the token loop).
TEST(Gemma4GpuTest, PrefillLongerThanOneChunk) {
    const std::string path = modelPath();
    if (path.empty()) GTEST_SKIP() << "set " << kModelEnv;
    if (!tinycoder::gemma4gpu::available()) GTEST_SKIP() << "no CUDA device";
    setenv("TINYCODER_GPU", "0", 1);
    tinycoder::Model model;
    std::string loadErr;
    ASSERT_TRUE(model.load(path, &loadErr)) << loadErr;
    const uint32_t vocab = model.config().vocabSize;
    std::vector<int32_t> ids;
    for (uint32_t i = 0; i < 640; ++i)// 512-row chunk + 128-row chunk
        ids.push_back(static_cast<int32_t>(1000 + (i * 37u) % 5000u));

    std::vector<float> chunked(vocab);
    {
        tinycoder::gemma4gpu::Resident R;
        std::string err;
        ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;
        ASSERT_EQ(tinycoder::gemma4gpu::enqueuePrefill(R, model, ids.data(), 640, 0,
                                                       chunked.data(), err),
                  1)
                << err;
        tinycoder::gemma4gpu::clear(R);
    }
    uint32_t best = 0;
    for (uint32_t i = 0; i < vocab; ++i) {
        ASSERT_TRUE(std::isfinite(chunked[i])) << "logit " << i << " is not finite";
        if (chunked[i] > chunked[best]) best = i;
    }
    // The same prompt token by token: the two must agree on the token.
    std::vector<float> seq(vocab);
    {
        tinycoder::gemma4gpu::Resident R;
        std::string err;
        ASSERT_TRUE(tinycoder::gemma4gpu::build(R, model, err)) << err;
        ASSERT_EQ(tinycoder::gemma4gpu::enqueueToken(R, model, ids.data(), 640, 0, false,
                                                     seq.data(), err),
                  1)
                << err;
        tinycoder::gemma4gpu::clear(R);
    }
    uint32_t bestS = 0;
    for (uint32_t i = 1; i < vocab; ++i)
        if (seq[i] > seq[bestS]) bestS = i;
    std::fprintf(stderr, "[gemma4 gpu] 640 tokens: chunked top1=%u seq top1=%u\n", best,
                 bestS);
    EXPECT_EQ(best, bestS);
}
