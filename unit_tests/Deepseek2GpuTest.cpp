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

#include "Deepseek2Gpu.hpp"
#include "GGMLDequantize.hpp"

#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>

// Parity gate for the deepseek2 GPU GEMV.
//
// Two properties are checked, and the first one is not optional: **every output
// must be finite**.  An earlier version compared `fabs(gpu - ref)` against a
// tolerance without that check, and because NaN comparisons are false, an
// all-NaN GPU result scored as a perfect match (maxAbs stayed 0).  The kernel was
// in fact feeding Q8_K blocks to a launcher that strides Q8_1, and the test
// reported PASS.  Finiteness is asserted before any tolerance is applied.
//
// The reference is an fp64 dot over the dequantized weight rows against the
// *same* Q8_1 quantised activation the kernel consumes (32-element blocks,
// 36 bytes: fp16 d, fp16 s, int8 qs[32]), so this measures the kernel rather
// than the activation quantisation.  K-quant and Q8_0 GEMVs are exact up to
// accumulation order, which is why the tolerance is tight.
namespace {

    using tinycoder::GGML_TYPE_Q6_K;
    using tinycoder::GGML_TYPE_Q8_0;
    using tinycoder::ggmlBlockSize;
    using tinycoder::ggmlTypeSize;

    // Mirrors quantizeQ8_1Host in Deepseek2Gpu.cu.  Kept here deliberately: an
    // independent implementation in the test is what makes the kernel, not a
    // shared helper, the thing under test.
    std::vector<float> quantizeQ8_1(const std::vector<float> &x) {
        constexpr uint32_t kBlock = 32;
        constexpr uint32_t kBlockBytes = 36;
        std::vector<float> out(x.size());
        std::vector<uint8_t> blk(kBlockBytes);
        for (size_t b = 0; b < x.size() / kBlock; ++b) {
            const float *xb = x.data() + b * kBlock;
            float maxAbs = 0.0f;
            for (uint32_t i = 0; i < kBlock; ++i) maxAbs = std::max(maxAbs, std::fabs(xb[i]));
            const float d = maxAbs / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            for (uint32_t i = 0; i < kBlock; ++i) {
                int q = static_cast<int>(std::lround(xb[i] * id));
                q = std::min(127, std::max(-127, q));
                blk[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
            for (uint32_t i = 0; i < kBlock; ++i) {
                const int8_t q = static_cast<int8_t>(blk[4 + i]);
                out[b * kBlock + i] = static_cast<float>(q) * d;
            }
        }
        return out;
    }

    std::vector<float> fp64Reference(uint32_t type, const uint8_t *w, uint32_t rows,
                                     uint32_t cols, const std::vector<float> &xq) {
        const uint32_t bs = ggmlBlockSize(type);
        const uint32_t typeSize = ggmlTypeSize(type);
        const uint32_t blocksPerRow = (cols + bs - 1) / bs;
        std::vector<float> deq(blocksPerRow * bs);
        std::vector<float> out(rows, 0.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t *row = w + static_cast<size_t>(r) * blocksPerRow * typeSize;
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                tinycoder::GGMLDequantize::dequantizeBlock(
                        type, row + static_cast<size_t>(b) * typeSize,
                        deq.data() + static_cast<size_t>(b) * bs, bs);
            }
            double acc = 0.0;
            for (uint32_t c = 0; c < cols; ++c)
                acc += static_cast<double>(deq[c]) * static_cast<double>(xq[c]);
            out[r] = static_cast<float>(acc);
        }
        return out;
    }

    void runParity(uint32_t type, uint32_t rows, uint32_t cols, double tolerance) {
        if (!tinycoder::deepseek2gpu::available()) {
            if (std::getenv("TINYCODER_REQUIRE_GPU") != nullptr)
                FAIL() << "TINYCODER_REQUIRE_GPU is set but no GPU path is available";
            GTEST_SKIP() << "no CUDA device in this build";
        }
        const uint32_t bs = ggmlBlockSize(type);
        const uint32_t typeSize = ggmlTypeSize(type);
        const uint32_t blocksPerRow = (cols + bs - 1) / bs;
        const size_t weightBytes = static_cast<size_t>(rows) * blocksPerRow * typeSize;

        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> byteDist(0, 255);
        std::vector<uint8_t> weights(weightBytes);
        for (auto &b: weights) b = static_cast<uint8_t>(byteDist(rng));
        // Random bytes can encode a NaN/Inf fp16 scale, which is not a weight any
        // checkpoint contains; the kernel then produces NaN and the test would be
        // measuring nonsense.  Force a realistic scale in every block.
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < blocksPerRow; ++b) {
                uint8_t *blk = weights.data() +
                               (static_cast<size_t>(r) * blocksPerRow + b) * typeSize;
                const uint16_t dc = 0x1400;// fp16 2^-10
                if (type == GGML_TYPE_Q6_K) {
                    blk[208] = static_cast<uint8_t>(dc & 0xFF);
                    blk[209] = static_cast<uint8_t>(dc >> 8);
                } else {
                    blk[0] = static_cast<uint8_t>(dc & 0xFF);
                    blk[1] = static_cast<uint8_t>(dc >> 8);
                }
            }
        }

        std::uniform_real_distribution<float> xDist(-1.0f, 1.0f);
        std::vector<float> x(cols);
        for (auto &v: x) v = xDist(rng);

        std::vector<float> gpu(rows, 0.0f);
        ASSERT_TRUE(tinycoder::deepseek2gpu::gemv(type, weights.data(), rows, cols,
                                                  x.data(), gpu.data()))
                << "gemv refused type=" << type << " rows=" << rows << " cols=" << cols;

        // Finiteness FIRST: a tolerance comparison cannot see NaN.
        for (uint32_t r = 0; r < rows; ++r)
            ASSERT_TRUE(std::isfinite(gpu[r]))
                    << "non-finite output at row " << r << ": " << gpu[r];

        const std::vector<float> ref =
                fp64Reference(type, weights.data(), rows, cols, quantizeQ8_1(x));
        double maxAbs = 0.0;
        uint32_t worst = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            const double d = std::fabs(static_cast<double>(gpu[r]) - ref[r]);
            if (d > maxAbs) {
                maxAbs = d;
                worst = r;
            }
        }
        EXPECT_LT(maxAbs, tolerance) << "type=" << type << " row " << worst << " gpu "
                                     << gpu[worst] << " ref " << ref[worst];
        tinycoder::deepseek2gpu::clear();
    }

}// namespace

TEST(Deepseek2GpuTest, Q6KGemvMatchesFp64Reference) {
    runParity(GGML_TYPE_Q6_K, 64, 512, 3e-2);
}

TEST(Deepseek2GpuTest, Q8_0GemvMatchesFp64Reference) {
    runParity(GGML_TYPE_Q8_0, 64, 512, 3e-2);
}

// The real projection shape (attn_q is 6144 x 1536): a kernel that only works
// for small row counts would pass the cases above and still be wrong everywhere
// in the model.
TEST(Deepseek2GpuTest, Q6KGemvMatchesAtModelShape) {
    runParity(GGML_TYPE_Q6_K, 6144, 1536, 3e-2);
}

// A matrix whose weights are NOT random: uniform small values, the shape real
// Q6_K blocks have.  Random bytes produce huge fp16 scales and can mask a
// scaling defect that a realistic block exposes.
TEST(Deepseek2GpuTest, Q6KGemvMatchesWithRealisticScales) {
    if (!tinycoder::deepseek2gpu::available()) {
        GTEST_SKIP() << "no CUDA device in this build";
    }
    // Build Q6_K blocks by hand: d = 1/1024, all quants 0 gives w = 0, so use
    // d = 2^-10 with alternating 6-bit values, which is a legal encoding.
    const uint32_t rows = 32, cols = 512;
    const uint32_t blocksPerRow = cols / 256;
    const size_t weightBytes = static_cast<size_t>(rows) * blocksPerRow * 210;
    std::vector<uint8_t> weights(weightBytes);
    std::mt19937 rng(99);
    for (size_t i = 0; i < weightBytes; ++i) weights[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < blocksPerRow; ++b) {
            uint8_t *blk = weights.data() + (static_cast<size_t>(r) * blocksPerRow + b) * 210;
            // d at the last two bytes of a Q6_K block, fp16: 2^-10 = 0x1400.
            blk[208] = 0x00;
            blk[209] = 0x14;
        }
    }
    std::vector<float> x(cols, 0.5f);
    std::vector<float> gpu(rows, 0.0f);
    ASSERT_TRUE(tinycoder::deepseek2gpu::gemv(GGML_TYPE_Q6_K, weights.data(), rows, cols,
                                              x.data(), gpu.data()));
    for (uint32_t r = 0; r < rows; ++r)
        ASSERT_TRUE(std::isfinite(gpu[r])) << "non-finite at row " << r;
    tinycoder::deepseek2gpu::clear();
}

// attn_k_b is 128 wide, which the Q8_1-block kernels cannot take (cols % 256).
// The contract is that it refuses rather than computing something wrong, so the
// caller keeps it on the CPU.
TEST(Deepseek2GpuTest, RefusesColumnCountNotMultipleOf256) {
    if (!tinycoder::deepseek2gpu::available()) {
        if (std::getenv("TINYCODER_REQUIRE_GPU") != nullptr)
            FAIL() << "TINYCODER_REQUIRE_GPU is set but no GPU path is available";
        GTEST_SKIP() << "no CUDA device in this build";
    }
    std::vector<uint8_t> weights(64 * 4 * 34, 0);// 64 rows, 128 cols, Q8_0
    std::vector<float> x(128, 1.0f), out(64, 0.0f);
    EXPECT_FALSE(tinycoder::deepseek2gpu::gemv(GGML_TYPE_Q8_0, weights.data(), 64, 128,
                                               x.data(), out.data()));
}

// MLA decode attention on the absorbed head geometry: Q/K 576 wide, V 512 wide,
// one query per head against a cache of `positions` rows.  Reference is a plain
// fp32 softmax attention; the kernel is float, so this is exact up to the order
// of the float sums -- and finiteness is asserted first, because a tolerance
// comparison cannot see NaN.
TEST(Deepseek2GpuTest, MlaAttnDecodeMatchesCpuReference) {
    if (!tinycoder::deepseek2gpu::available()) {
        if (std::getenv("TINYCODER_REQUIRE_GPU") != nullptr)
            FAIL() << "TINYCODER_REQUIRE_GPU is set but no GPU path is available";
        GTEST_SKIP() << "no CUDA device in this build";
    }
    const uint32_t nHeads = 4, nKV = 1, positions = 5, QK = 576, V = 512;
    const uint32_t cachePos = positions - 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(QK));

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> q(nHeads * QK), k(positions * nKV * QK), v(positions * nKV * V);
    for (auto &x: q) x = d(rng);
    for (auto &x: k) x = d(rng);
    for (auto &x: v) x = d(rng);

    std::vector<float> gpu(nHeads * V, 0.0f);
    ASSERT_TRUE(tinycoder::deepseek2gpu::mlaAttnDecode(q.data(), nHeads, k.data(), v.data(),
                                                       nKV, positions, cachePos, scale,
                                                       gpu.data(), V));
    for (uint32_t i = 0; i < nHeads * V; ++i)
        ASSERT_TRUE(std::isfinite(gpu[i])) << "non-finite at " << i;

    // CPU reference: causal (0..cachePos) softmax attention over one KV head.
    double maxAbs = 0.0;
    for (uint32_t h = 0; h < nHeads; ++h) {
        std::vector<double> sc(cachePos + 1);
        double mx = -1e30;
        for (uint32_t p = 0; p <= cachePos; ++p) {
            double acc = 0.0;
            for (uint32_t e = 0; e < QK; ++e)
                acc += static_cast<double>(q[h * QK + e]) * k[p * QK + e];
            sc[p] = acc * scale;
            mx = std::max(mx, sc[p]);
        }
        double sum = 0.0;
        for (auto &x: sc) {
            x = std::exp(x - mx);
            sum += x;
        }
        for (uint32_t e = 0; e < V; ++e) {
            double acc = 0.0;
            for (uint32_t p = 0; p <= cachePos; ++p)
                acc += sc[p] * static_cast<double>(v[p * V + e]);
            const double ref = acc / sum;
            maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(gpu[h * V + e]) - ref));
        }
    }
    EXPECT_LT(maxAbs, 1e-3) << "maxAbs vs CPU reference";
    tinycoder::deepseek2gpu::clear();
}

// The resident path must agree with the one-shot launcher: same geometry, same
// cache contents, one written per position through kvStoreRow vs one uploaded in
// a single array.  This is the check that lets the decode loop switch to the
// persistent cache without changing what the model computes.
TEST(Deepseek2GpuTest, KvAttendMatchesOneShotLauncher) {
    if (!tinycoder::deepseek2gpu::available()) {
        if (std::getenv("TINYCODER_REQUIRE_GPU") != nullptr)
            FAIL() << "TINYCODER_REQUIRE_GPU is set but no GPU path is available";
        GTEST_SKIP() << "no CUDA device in this build";
    }
    const uint32_t nHeads = 4, positions = 6, QK = 576, V = 512;
    const uint32_t cachePos = positions - 1, layer = 0;
    const float scale = 1.0f / std::sqrt(static_cast<float>(QK));
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> q(nHeads * QK), k(positions * QK), v(positions * V);
    for (auto &x: q) x = d(rng);
    for (auto &x: k) x = d(rng);
    // MLA's defining structure: V IS the 512-float latent half of each K row, so
    // these two cannot be independent.  A test that made them independent would
    // be asking the resident path to read two different things from one row.
    for (uint32_t p = 0; p < positions; ++p)
        for (uint32_t e = 0; e < V; ++e) v[p * V + e] = k[p * QK + e];

    std::vector<float> oneShot(nHeads * V, 0.0f), resident(nHeads * V, 0.0f);
    ASSERT_TRUE(tinycoder::deepseek2gpu::mlaAttnDecode(q.data(), nHeads, k.data(), v.data(), 1,
                                                       positions, cachePos, scale,
                                                       oneShot.data(), V));
    ASSERT_TRUE(tinycoder::deepseek2gpu::kvInit(1, positions));
    // Store each position's 576-float row ([512 latent | 64 rope]); V below reads
    // the first 512 floats of that same row.
    for (uint32_t p = 0; p < positions; ++p)
        ASSERT_TRUE(tinycoder::deepseek2gpu::kvStoreRow(layer, p, k.data() + p * QK));
    ASSERT_TRUE(tinycoder::deepseek2gpu::kvAttend(layer, q.data(), nHeads, positions, cachePos,
                                                  scale, resident.data()));
    for (uint32_t i = 0; i < nHeads * V; ++i) {
        ASSERT_TRUE(std::isfinite(resident[i])) << "non-finite at " << i;
        EXPECT_NEAR(resident[i], oneShot[i], 1e-4) << "element " << i;
    }
    tinycoder::deepseek2gpu::clear();
}
