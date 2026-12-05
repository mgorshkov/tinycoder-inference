#include <gtest/gtest.h>

#include "Deepseek2Gpu.hpp"
#include "GGMLDequantize.hpp"

#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>

// Parity gate for the deepseek2 GPU GEMV.
//
// The reference is an fp64 dot over the dequantized rows of the *same* matrix,
// so this measures the GPU kernel, not the quantisation.  Random bytes are a
// valid Q6_K / Q8_0 matrix (every bit pattern dequantizes), which is what makes
// this test independent of any checkpoint.
//
// Q6_K and Q8_0 land at 3e-8..1.3e-7 on the existing decode-GEMV probe (they are
// exact up to accumulation order), so the tolerance here is tight on purpose; a
// Q6_K shape drifting to 1e-4 is a regression a loose gate would still pass.
namespace {

    using tinycoder::GGML_TYPE_Q6_K;
    using tinycoder::GGML_TYPE_Q8_0;
    using tinycoder::ggmlBlockSize;
    using tinycoder::ggmlTypeSize;

    std::vector<float> fp64Reference(uint32_t type, const uint8_t *w, uint32_t rows,
                                     uint32_t cols, const std::vector<float> &x) {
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
                acc += static_cast<double>(deq[c]) * static_cast<double>(x[c]);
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
        const size_t weightBytes =
                static_cast<size_t>(rows) * blocksPerRow * typeSize;

        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> byteDist(0, 255);
        std::vector<uint8_t> weights(weightBytes);
        for (auto &b: weights) b = static_cast<uint8_t>(byteDist(rng));

        std::uniform_real_distribution<float> xDist(-1.0f, 1.0f);
        std::vector<float> x(cols);
        for (auto &v: x) v = xDist(rng);

        ASSERT_TRUE(tinycoder::deepseek2gpu::available());
        std::vector<float> gpu(rows, 0.0f);
        ASSERT_TRUE(tinycoder::deepseek2gpu::gemv(type, weights.data(), rows, cols,
                                                  x.data(), gpu.data()))
                << "gemv refused type=" << type << " rows=" << rows << " cols=" << cols;

        const std::vector<float> ref = fp64Reference(type, weights.data(), rows, cols, x);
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
    runParity(GGML_TYPE_Q6_K, 64, 512, 2e-4);
}

TEST(Deepseek2GpuTest, Q8_0GemvMatchesFp64Reference) {
    runParity(GGML_TYPE_Q8_0, 64, 512, 2e-4);
}

// The real projection shape (attn_q is 6144 x 1536): a kernel that only works
// for small row counts would pass the 64-row cases above and still be wrong
// everywhere in the model.
TEST(Deepseek2GpuTest, Q6KGemvMatchesAtModelShape) {
    runParity(GGML_TYPE_Q6_K, 6144, 1536, 2e-4);
}

// attn_k_b is 128 wide, which is the one shape the Q8_1-block kernels cannot
// take (cols % 256 != 0).  The contract is that it refuses rather than
// computing something wrong, so the caller keeps it on the CPU.
TEST(Deepseek2GpuTest, RefusesColumnCountNotMultipleOf256) {
    if (!tinycoder::deepseek2gpu::available()) {
        if (std::getenv("TINYCODER_REQUIRE_GPU") != nullptr)
            FAIL() << "TINYCODER_REQUIRE_GPU is set but no GPU path is available";
        GTEST_SKIP() << "no CUDA device in this build";
    }
    std::vector<uint8_t> weights(64 * 2 * 34, 0);// 64 rows, 128 cols, Q8_0
    std::vector<float> x(128, 1.0f), out(64, 0.0f);
    EXPECT_FALSE(tinycoder::deepseek2gpu::gemv(GGML_TYPE_Q8_0, weights.data(), 64, 128,
                                               x.data(), out.data()));
}
