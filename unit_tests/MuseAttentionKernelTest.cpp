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

// Synthetic parity for the block-wise tensor-core Muse attention launcher.
// The FMA warp attention is the reference here: it is the path the text gates
// already exercise.  The test needs no checkpoint, only a CUDA device.

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "gpu/MuseGpu.hpp"
#include "gpu/MuseKernels.hpp"

namespace {

    constexpr uint32_t kHeads = 32u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kRows = 64u;
    constexpr uint32_t kKeyBlock = 512u;
    constexpr uint32_t kQLen = kHeads * kHeadDim;
    constexpr uint32_t kRowStride = kKvHeads * kHeadDim;
    constexpr uint32_t kMaxCacheRows = 4096u;

    float pattern(int64_t x) {
        return static_cast<float>((x * 37 + 11) % 101 - 50) * 0.01f;
    }

    class MuseAttentionKernelTest : public ::testing::Test {
    protected:
        void SetUp() override {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
                cudaGetLastError();
                GTEST_SKIP() << "requires a CUDA device";
            }
            const size_t qBytes = static_cast<size_t>(kRows) * kQLen * sizeof(float);
            const size_t q2Bytes = static_cast<size_t>(kRows) * 2u * kQLen * sizeof(float);
            const size_t q16Bytes = static_cast<size_t>(kRows) * kQLen * sizeof(__half);
            const size_t mlBytes = static_cast<size_t>(kHeads) * kRows * sizeof(float);
            const size_t scoreBytes =
                    static_cast<size_t>(kHeads) * kRows * kKeyBlock * sizeof(float);
            const size_t p16Bytes =
                    static_cast<size_t>(kHeads) * kRows * kKeyBlock * sizeof(__half);
            const size_t blockBytes =
                    static_cast<size_t>(kKeyBlock) * kRowStride * sizeof(__half);
            const size_t cacheBytes =
                    static_cast<size_t>(kMaxCacheRows) * kRowStride * sizeof(__half);
            ASSERT_EQ(cudaMalloc(&q_, qBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&q2_, q2Bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&outFma_, qBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&outOnline_, qBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&outStrided_, qBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&oAcc_, qBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&mRow_, mlBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&lRow_, mlBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&q16_, q16Bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&scores_, scoreBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&p16_, p16Bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&kBlock_, blockBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&vBlock_, blockBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&kCache_, cacheBytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&vCache_, cacheBytes), cudaSuccess);
            ASSERT_EQ(cublasCreate(&handle_), CUBLAS_STATUS_SUCCESS);
        }

        void TearDown() override {
            if (handle_ != nullptr) cublasDestroy(handle_);
            freeIf(q_);
            freeIf(q2_);
            freeIf(outFma_);
            freeIf(outOnline_);
            freeIf(outStrided_);
            freeIf(oAcc_);
            freeIf(mRow_);
            freeIf(lRow_);
            freeIf(q16_);
            freeIf(scores_);
            freeIf(p16_);
            freeIf(kBlock_);
            freeIf(vBlock_);
            freeIf(kCache_);
            freeIf(vCache_);
        }

        void uploadQ() {
            std::vector<float> host(static_cast<size_t>(kRows) * kQLen);
            for (uint32_t r = 0; r < kRows; ++r) {
                for (uint32_t c = 0; c < kQLen; ++c) {
                    host[static_cast<size_t>(r) * kQLen + c] =
                            pattern(static_cast<int64_t>(r) * 73 + c * 11);
                }
            }
            ASSERT_EQ(cudaMemcpy(q_, host.data(),
                                 host.size() * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }

        void uploadQ2() {
            std::vector<float> host(static_cast<size_t>(kRows) * 2u * kQLen, 0.0f);
            for (uint32_t r = 0; r < kRows; ++r) {
                for (uint32_t c = 0; c < kQLen; ++c) {
                    host[static_cast<size_t>(r) * 2u * kQLen + c] =
                            pattern(static_cast<int64_t>(r) * 73 + c * 11);
                }
            }
            ASSERT_EQ(cudaMemcpy(q2_, host.data(),
                                 host.size() * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }

        void uploadKV(uint32_t pos, bool swa, uint32_t ring) {
            const uint32_t cacheRows = swa ? ring : pos + kRows;
            std::vector<__half> kHost(static_cast<size_t>(cacheRows) * kRowStride);
            std::vector<__half> vHost(static_cast<size_t>(cacheRows) * kRowStride);
            if (swa) {
                for (uint32_t p = 0; p < pos + kRows; ++p) {
                    const uint32_t slot = p % ring;
                    for (uint32_t e = 0; e < kRowStride; ++e) {
                        kHost[static_cast<size_t>(slot) * kRowStride + e] =
                                __float2half(pattern(static_cast<int64_t>(p) * 131 +
                                                     static_cast<int64_t>(e) * 17));
                        vHost[static_cast<size_t>(slot) * kRowStride + e] =
                                __float2half(pattern(static_cast<int64_t>(p) * 197 +
                                                     static_cast<int64_t>(e) * 23 + 5));
                    }
                }
            } else {
                for (uint32_t p = 0; p < cacheRows; ++p) {
                    for (uint32_t e = 0; e < kRowStride; ++e) {
                        kHost[static_cast<size_t>(p) * kRowStride + e] =
                                __float2half(pattern(static_cast<int64_t>(p) * 131 +
                                                     static_cast<int64_t>(e) * 17));
                        vHost[static_cast<size_t>(p) * kRowStride + e] =
                                __float2half(pattern(static_cast<int64_t>(p) * 197 +
                                                     static_cast<int64_t>(e) * 23 + 5));
                    }
                }
            }
            ASSERT_EQ(cudaMemcpy(kCache_, kHost.data(),
                                 kHost.size() * sizeof(__half), cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(vCache_, vHost.data(),
                                 vHost.size() * sizeof(__half), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }

        void compareOutputs(float *a, float *b, const char *label) {
            const size_t n = static_cast<size_t>(kRows) * kQLen;
            std::vector<float> hostA(n), hostB(n);
            ASSERT_EQ(cudaMemcpy(hostA.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(hostB.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            float maxAbs = 0.0f;
            bool finite = true;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(hostA[i]) || !std::isfinite(hostB[i]))
                    finite = false;
                const float d = std::fabs(hostA[i] - hostB[i]);
                if (d > maxAbs) maxAbs = d;
            }
            std::printf("[MuseAttentionKernelTest] %s maxAbs=%.6f\n", label,
                        static_cast<double>(maxAbs));
            EXPECT_TRUE(finite) << label << " produced a non-finite output";
            EXPECT_LE(maxAbs, 1.0e-2f) << label << " maxAbs=" << maxAbs;
        }

        void runCompare(bool swa, uint32_t pos, uint32_t window, uint32_t ring) {
            const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
            uploadQ();
            uploadKV(pos, swa, ring);
            ASSERT_TRUE(tinycoder::musegpu::launchAttention(
                    q_, kCache_, vCache_, outFma_, kHeads, kKvHeads, kHeadDim, kRowStride,
                    pos, kRows, scale, nullptr, swa, window, ring));
            ASSERT_TRUE(tinycoder::musegpu::launchAttentionGemmOnline(
                    q_, kCache_, vCache_, outOnline_, outOnline_, mRow_, lRow_, q16_, scores_,
                    p16_, kBlock_, vBlock_, handle_, kHeads, kKvHeads, kHeadDim,
                    kRowStride, pos, kRows, scale, nullptr, 0u, swa, window, ring,
                    kKeyBlock));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            compareOutputs(outFma_, outOnline_, swa ? "local ring" : "global");
        }

        float *q_ = nullptr;
        float *q2_ = nullptr;
        float *outFma_ = nullptr;
        float *outOnline_ = nullptr;
        float *outStrided_ = nullptr;
        float *oAcc_ = nullptr;
        float *mRow_ = nullptr;
        float *lRow_ = nullptr;
        void *q16_ = nullptr;
        void *scores_ = nullptr;
        void *p16_ = nullptr;
        void *kBlock_ = nullptr;
        void *vBlock_ = nullptr;
        void *kCache_ = nullptr;
        void *vCache_ = nullptr;
        cublasHandle_t handle_ = nullptr;

    private:
        template<typename T>
        static void freeIf(T *&p) {
            if (p != nullptr) {
                cudaFree(p);
                p = nullptr;
            }
        }
    };

    TEST_F(MuseAttentionKernelTest, OnlineGemmMatchesFmaGlobal) {
        runCompare(false, 1024u, 0u, 0u);
    }

    TEST_F(MuseAttentionKernelTest, OnlineGemmMatchesFmaLocalRing) {
        runCompare(true, 4096u, 2048u, 2559u);
    }

    TEST_F(MuseAttentionKernelTest, OnlineGemmHonorsQStride) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        uploadQ();
        uploadQ2();
        uploadKV(1024u, false, 0u);
        ASSERT_TRUE(tinycoder::musegpu::launchAttentionGemmOnline(
                q_, kCache_, vCache_, outOnline_, outOnline_, mRow_, lRow_, q16_, scores_,
                p16_, kBlock_, vBlock_, handle_, kHeads, kKvHeads, kHeadDim, kRowStride,
                1024u, kRows, scale, nullptr, 0u, false, 0u, 0u, kKeyBlock));
        ASSERT_TRUE(tinycoder::musegpu::launchAttentionGemmOnline(
                q2_, kCache_, vCache_, outStrided_, outStrided_, mRow_, lRow_, q16_, scores_,
                p16_, kBlock_, vBlock_, handle_, kHeads, kKvHeads, kHeadDim, kRowStride,
                1024u, kRows, scale, nullptr, 2u * kQLen, false, 0u, 0u, kKeyBlock));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        compareOutputs(outOnline_, outStrided_, "qStride");
    }


    TEST(MuseResidentScratchTest, ClearFreesAttnScratch) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            cudaGetLastError();
            GTEST_SKIP() << "requires a CUDA device";
        }
        ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
        size_t before = 0, total = 0;
        ASSERT_EQ(cudaMemGetInfo(&before, &total), cudaSuccess);
        tinycoder::musegpu::Resident R;
        const size_t bytes = 64u * 1024u;
        ASSERT_EQ(cudaMalloc(&R.attnM, bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&R.attnL, bytes), cudaSuccess);
        tinycoder::musegpu::clear(R);
        size_t after = 0;
        ASSERT_EQ(cudaMemGetInfo(&after, &total), cudaSuccess);
        constexpr size_t tolerance = 4u * 1024u;
        EXPECT_GE(after + tolerance, before)
                << "attnM/attnL were not returned to the device allocator: before="
                << before << " after=" << after;
    }

}// namespace
