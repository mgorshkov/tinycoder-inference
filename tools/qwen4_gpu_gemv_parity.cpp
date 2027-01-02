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
#include "TinyCoderVersion.hpp"

// qwen4_gpu_gemv_parity.cpp
//
// First GPU milestone for the Qwen4-35B-A3B (`qwen4exp`) checkpoint: prove that
// the device decode GEMV reproduces the CPU GEMV on THIS model's real matrices,
// for every quant type the block actually uses (Q6_K hc up-projections, Q8_0
// attention/ssm projections, Q5_K fused qkv+gate, Q4_K expert down, IQ4_XS
// expert gate/up, F32 router).
//
// It stages one matrix at a time through GPUModel::gemvHostParity (upload,
// launchQGemv, copy back) and compares against an fp64 dot over the DEQUANTIZED
// weights.  The CPU SIMD kernel is deliberately not the reference: it quantizes
// activations to Q8_K while the device int8 GEMV quantizes to Q8_1, so a
// CPU-vs-device comparison folds two activation-quantisation schemes together
// (measured: 3.9e-3 on Q5_K) and cannot tell a kernel defect from that
// difference.  Types with no device GEMV are reported as GAP, not as a pass.
//
// The GPU error against the exact dot is therefore expected to be ~1e-3: it is
// the activation quantisation, identical in kind to the CPU path's.
//
// Build: cmake --build build --target qwen4_gpu_gemv_parity
// Run:   ./build/qwen4_gpu_gemv_parity <part-1.gguf>
// Exit 0 only when every supported tensor is within tolerance.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "GGMLDequantize.hpp"
#include "GGUFLoader.hpp"
#include "GPUCompute.hpp"
#include "Int8Gemm.hpp"
#include "Model.hpp"

#include "../src/cpp/core/Qwen4BetaAlphaPad.hpp"

using namespace tinycoder;

namespace {

    struct Case {
        const char *name;
        float tolerance;// relRMS gate for this tensor
    };

    // One representative per (tensor role, quant type) in the qwen4exp block.
    const Case kCases[] = {
            {"blk.0.hc_attn_up.weight", 6e-3f},         // Q6_K  8192x256
            {"blk.0.hc_attn_down_inject.weight", 6e-3f},// Q8_0  260x8192
            {"blk.0.hc_ffn_up.weight", 6e-3f},          // Q6_K
            {"blk.0.attn_qkv_gate.weight", 6e-3f},      // Q5_K  12288x2048
            {"blk.0.ssm_beta_alpha.weight", 6e-3f},     // Q8_0  64x2048
            {"blk.0.ssm_out.weight", 6e-3f},            // Q8_0  2048x4096
            {"blk.0.ffn_gate_inp.weight", 1e-5f},       // F32   256x2048
            {"blk.0.ffn_gate_exps.weight", 6e-3f},      // IQ4_XS 131072x2048
            {"blk.0.ffn_down_exps.weight", 6e-3f},      // Q4_K  524288x512
            {"blk.11.attn_q.weight", 6e-3f},            // Q8_0  8192x2048
            {"blk.11.attn_output.weight", 6e-3f},       // Q8_0  2048x4096
            {"blk.1.ple_key.weight", 1e-4f},            // BF16  8192x2048 (gap today)
    };

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <part-1.gguf> [--gathered-only]\n", argv[0]);
        return 2;
    }
    GGUFLoader loader;
    if (!loader.load(argv[1])) {
        std::fprintf(stderr, "[qwen4-gpu] load failed\n");
        return 2;
    }

    gpu::GPUModel gpu;
    int verified = 0;
    int failed = 0;
    int gaps = 0;
    const bool gatheredOnly =
            argc > 2 && std::strcmp(argv[2], "--gathered-only") == 0;
    if (argc > 2 && std::strcmp(argv[2], "--moe-decode-parity") == 0) {
        // Compare the fused host-id decode path with whole matrices resident
        // against the same call when only per-slice entries fit.  The latter
        // is the low-budget RTX 3070/11 GB single-card path; both must produce
        // the same output (same kernels, identity rank ids over packed slices).
        const TensorInfo *gRaw = loader.getTensorInfo("blk.0.ffn_gate_exps.weight");
        if (gRaw == nullptr) {
            std::printf("[qwen4-gpu] SKIP  moe-decode (expert tensors absent)\n");
            return 0;
        }
        const TensorInfo gInfo = *gRaw;
        const TensorInfo *uRaw = loader.getTensorInfo("blk.0.ffn_up_exps.weight");
        if (uRaw == nullptr) {
            std::printf("[qwen4-gpu] SKIP  moe-decode (expert tensors absent)\n");
            return 0;
        }
        const TensorInfo uInfo = *uRaw;
        const TensorInfo *dRaw = loader.getTensorInfo("blk.0.ffn_down_exps.weight");
        if (dRaw == nullptr) {
            std::printf("[qwen4-gpu] SKIP  moe-decode (expert tensors absent)\n");
            return 0;
        }
        const TensorInfo dInfo = *dRaw;
        if (gInfo.shape.size() < 3 || uInfo.shape.size() < 3 ||
            dInfo.shape.size() < 3) {
            std::printf("[qwen4-gpu] SKIP  moe-decode (expert tensors absent)\n");
            return 0;
        }
        const uint32_t cols = gInfo.shape[0];
        const uint32_t ff = gInfo.shape[1];
        const uint32_t hidden = dInfo.shape[1];
        const uint32_t gateRows = gInfo.shape[1] * gInfo.shape[2];
        const uint32_t upRows = uInfo.shape[1] * uInfo.shape[2];
        const uint32_t downRows = dInfo.shape[1] * dInfo.shape[2];
        const uint8_t *gateW = loader.getTensor("blk.0.ffn_gate_exps.weight");
        const uint8_t *upW = loader.getTensor("blk.0.ffn_up_exps.weight");
        const uint8_t *downW = loader.getTensor("blk.0.ffn_down_exps.weight");
        auto rowBytesOf = [](const TensorInfo *info) -> uint32_t {
            const uint32_t bs = ggmlBlockSize(info->type);
            const uint32_t ts = ggmlTypeSize(info->type);
            if (bs == 0u || ts == 0u) return 0u;
            return static_cast<uint32_t>(
                    ((static_cast<uint64_t>(info->shape[0]) + bs - 1u) / bs) * ts);
        };
        const uint32_t gateRowBytes = rowBytesOf(&gInfo);
        const uint32_t upRowBytes = rowBytesOf(&uInfo);
        const uint32_t downRowBytes = rowBytesOf(&dInfo);
        if (cols == 0 || ff == 0 || hidden == 0 || cols != hidden ||
            gInfo.type != uInfo.type || gateRowBytes == 0 ||
            upRowBytes == 0 || downRowBytes == 0) {
            std::printf("[qwen4-gpu] SKIP  moe-decode (shape mismatch: "
                        "gate %llux%llux%llu type %u, up %llux%llux%llu type %u, "
                        "down %llux%llux%llu type %u)\n",
                        static_cast<unsigned long long>(gInfo.shape[0]),
                        static_cast<unsigned long long>(gInfo.shape[1]),
                        static_cast<unsigned long long>(gInfo.shape[2]),
                        gInfo.type,
                        static_cast<unsigned long long>(uInfo.shape[0]),
                        static_cast<unsigned long long>(uInfo.shape[1]),
                        static_cast<unsigned long long>(uInfo.shape[2]),
                        uInfo.type,
                        static_cast<unsigned long long>(dInfo.shape[0]),
                        static_cast<unsigned long long>(dInfo.shape[1]),
                        static_cast<unsigned long long>(dInfo.shape[2]),
                        dInfo.type);
            return 0;
        }
        constexpr uint32_t K = 8;
        const uint32_t experts[K] = {0u, 1u, 2u, 3u, 17u, 63u, 128u,
                                     gInfo.shape[2] > 255u ? 255u
                                                           : gInfo.shape[2] - 1u};
        std::vector<float> weights(K);
        for (uint32_t r = 0; r < K; ++r)
            weights[r] = 1.0f / static_cast<float>(K);
        std::vector<float> x(cols);
        for (uint32_t i = 0; i < cols; ++i) {
            x[i] = std::sin(0.01f * static_cast<float>(i)) +
                   0.5f * std::cos(0.003f * static_cast<float>(i));
        }
        std::vector<float> full(hidden, 0.0f), packed(hidden, 0.0f);
        setenv("TINYCODER_QWEN4_GPU_CACHE_MB", "4096", 1);
        setenv("TINYCODER_QWEN4_FULL_EXPS", "1", 1);
        std::string err;
        const bool fullOk = gpu.qwen4MoeDecode(
                gInfo.type, gateW, gateRowBytes, gateRows, uInfo.type, upW,
                upRowBytes, upRows, dInfo.type, downW, downRowBytes, downRows,
                cols, ff, hidden, experts, K, weights.data(), x.data(),
                full.data(), err);
        if (!fullOk) {
            std::printf("[qwen4-gpu] FAIL  moe-decode full: %s\n", err.c_str());
            return 1;
        }
        setenv("TINYCODER_QWEN4_FULL_EXPS", "0", 1);
        bool packedOk =
                gpu.qwen4MoeDecode(gInfo.type, gateW, gateRowBytes, gateRows,
                                   uInfo.type, upW, upRowBytes, upRows,
                                   dInfo.type, downW, downRowBytes, downRows,
                                   cols, ff, hidden, experts, K,
                                   weights.data(), x.data(), packed.data(), err);
        if (packedOk) {
            // A second call exercises the per-slice cache hits inserted by the
            // first call instead of the host-staging branch.
            std::fill(packed.begin(), packed.end(), 0.0f);
            packedOk = gpu.qwen4MoeDecode(
                    gInfo.type, gateW, gateRowBytes, gateRows, uInfo.type,
                    upW, upRowBytes, upRows, dInfo.type, downW, downRowBytes,
                    downRows, cols, ff, hidden, experts, K, weights.data(),
                    x.data(), packed.data(), err);
        }
        if (!packedOk) {
            std::printf("[qwen4-gpu] FAIL  moe-decode packed: %s\n", err.c_str());
            return 1;
        }
        float maxAbs = 0.0f;
        for (uint32_t i = 0; i < hidden; ++i)
            maxAbs = std::max(maxAbs, std::fabs(full[i] - packed[i]));
        const bool ok = maxAbs <= 1e-6f;
        std::printf("[qwen4-gpu] %-5s moe-decode packed-vs-full maxAbsDiff=%.3e "
                    "gate=%ux%u down=%ux%u\n",
                    ok ? "PASS" : "FAIL", maxAbs, gateRows, cols, downRows, ff);
        return ok ? 0 : 1;
    }

    for (const Case &c: kCases) {
        if (gatheredOnly) break;
        const TensorInfo *info = loader.getTensorInfo(c.name);
        if (info == nullptr) {
            std::printf("[qwen4-gpu] SKIP  %-38s (tensor absent)\n", c.name);
            ++gaps;
            continue;
        }
        const uint8_t *w = loader.getTensor(c.name);
        uint32_t rows = info->shape.size() >= 2 ? info->shape[1] : 1;
        const uint32_t cols = info->shape.empty() ? 1 : info->shape[0];
        if (info->shape.size() >= 3) rows *= info->shape[2];

        // Deterministic activation, O(1) like a real hidden state row.
        std::vector<float> x(cols);
        for (uint32_t i = 0; i < cols; ++i) {
            x[i] = std::sin(0.01f * static_cast<float>(i)) +
                   0.5f * std::cos(0.003f * static_cast<float>(i));
        }

        // CPU reference through the same entry point the CPU forward uses.
        QuantizedMatrix m;
        m.rows = rows;
        m.cols = cols;
        m.type = info->type;
        const uint64_t blocksPerRow =
                (static_cast<uint64_t>(cols) + ggmlBlockSize(info->type) - 1) /
                ggmlBlockSize(info->type);
        m.data.setExternal(w, static_cast<size_t>(blocksPerRow * rows *
                                                  ggmlTypeSize(info->type)));
        // CPU SIMD kernel result, printed beside the device number: both
        // quantise activations (Q8_K on the CPU, Q8_1/Q8_K on the device), so
        // their distance to the fp64 dot is the honest noise floor of the
        // comparison.
        std::vector<float> cpu(rows, 0.0f);
        m.matMulVec(x.data(), cpu.data());

        // fp64 reference over the dequantized rows.
        std::vector<double> ref(rows, 0.0);
        {
            const uint32_t blockSize = ggmlBlockSize(info->type);
            const uint32_t typeSize = ggmlTypeSize(info->type);
            const uint64_t blocksPerRow2 =
                    (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
            std::vector<float> row(cols);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t *rowPtr =
                        w + static_cast<size_t>(r) * blocksPerRow2 * typeSize;
                for (uint64_t b = 0; b < blocksPerRow2; ++b) {
                    GGMLDequantize::dequantizeBlock(info->type,
                                                    rowPtr + b * typeSize,
                                                    row.data() + b * blockSize,
                                                    blockSize);
                }
                double acc = 0.0;
                for (uint32_t i = 0; i < cols; ++i) {
                    acc += static_cast<double>(row[i]) * x[i];
                }
                ref[r] = acc;
            }
        }

        const uint32_t deviceType = info->type;
        const uint8_t *deviceW = w;

        std::vector<float> dev(rows, 0.0f);
        std::string err;
        if (!gpu.gemvHostParity(deviceType, deviceW, rows, cols, x.data(),
                                dev.data(), err)) {
            // A type the device dispatcher does not implement is a gap to
            // report, not a silent pass.
            std::printf("[qwen4-gpu] GAP   %-38s type=%u %s\n", c.name,
                        deviceType, err.c_str());
            ++gaps;
            continue;
        }

        double num = 0.0;
        double den = 0.0;
        float maxAbs = 0.0f;
        for (uint32_t i = 0; i < rows; ++i) {
            const double d = static_cast<double>(dev[i]) - ref[i];
            num += d * d;
            den += ref[i] * ref[i];
            maxAbs = std::max(maxAbs, static_cast<float>(std::fabs(d)));
        }
        const double relRms = std::sqrt(num / std::max(den, 1e-30));
        double cnum = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            const double d = static_cast<double>(cpu[i]) - ref[i];
            cnum += d * d;
        }
        const double cpuRelRms = std::sqrt(cnum / std::max(den, 1e-30));
        const bool ok = relRms <= c.tolerance;
        std::printf("[qwen4-gpu] %-5s %-38s type=%2u %6ux%-6u devRelRMS=%.3e "
                    "cpuRelRMS=%.3e maxAbs=%.3e (gate %.1e)\n",
                    ok ? "PASS" : "FAIL", c.name, info->type, rows, cols, relRms,
                    cpuRelRms, maxAbs, c.tolerance);
        if (ok) {
            ++verified;
        } else {
            ++failed;
        }
    }

    // The gathered IQ4_XS expert path has several layouts: resident fast path
    // (whole matrix cached), per-slice cache, mixed cache/scratch, and the
    // 4-rows-per-warp all-scratch path.  The per-matrix loop above only reaches
    // the resident path.  The cache budget selected by the caller picks one
    // per-slice layout; compare every row against the fp64 reference and the
    // per-slice generic kernel, so a wrong slice/row mapping cannot pass.
    auto checkGathered = [&](const char *name) -> bool {
        const TensorInfo *info = loader.getTensorInfo(name);
        if (info == nullptr || info->type != GGML_TYPE_IQ4_XS ||
            info->shape.size() < 3) {
            return true;
        }
        const uint32_t cols = info->shape[0];
        const uint32_t sliceRows = info->shape[1];
        const uint32_t totalSlices = info->shape[2];
        const uint32_t rows = sliceRows * totalSlices;
        const uint32_t blockSize = ggmlBlockSize(info->type);
        const uint32_t typeSize = ggmlTypeSize(info->type);
        if (blockSize == 0 || typeSize == 0 || sliceRows == 0 ||
            (sliceRows % 4u) != 0u) {
            return true;
        }
        const uint64_t blocksPerRow =
                (static_cast<uint64_t>(cols) + blockSize - 1) / blockSize;
        const uint64_t rowBytes = blocksPerRow * typeSize;
        const uint64_t sliceBytes = rowBytes * sliceRows;

        constexpr uint32_t kN = 8;
        const uint32_t experts[kN] = {0u, 1u, 2u, 3u, 17u, 63u, 128u,
                                      totalSlices > 255u ? 255u : totalSlices - 1u};
        const uint8_t *w = loader.getTensor(name);
        const uint8_t *slices[kN] = {};
        for (uint32_t s = 0; s < kN; ++s) {
            if (experts[s] >= totalSlices) return true;
            slices[s] = w + static_cast<uint64_t>(experts[s]) * sliceBytes;
        }

        std::vector<float> x(cols);
        for (uint32_t i = 0; i < cols; ++i) {
            x[i] = std::sin(0.01f * static_cast<float>(i)) +
                   0.5f * std::cos(0.003f * static_cast<float>(i));
        }
        std::vector<float> got(static_cast<size_t>(sliceRows) * kN, 0.0f);
        std::string err;
        if (!gpu.gemvGathered(info->type, slices, sliceRows, kN,
                              static_cast<uint32_t>(rowBytes), cols, x.data(),
                              got.data(), err, 0, w, rows)) {
            std::printf("[qwen4-gpu] FAIL  gathered %-31s %s\n", name,
                        err.c_str());
            return false;
        }

        std::vector<double> ref(got.size(), 0.0);
        std::vector<float> row(cols);
        for (uint32_t s = 0; s < kN; ++s) {
            for (uint32_t r = 0; r < sliceRows; ++r) {
                const uint8_t *rowPtr = slices[s] +
                                        static_cast<uint64_t>(r) * rowBytes;
                for (uint64_t b = 0; b < blocksPerRow; ++b) {
                    GGMLDequantize::dequantizeBlock(
                            info->type, rowPtr + b * typeSize,
                            row.data() + b * blockSize, blockSize);
                }
                double acc = 0.0;
                for (uint32_t i = 0; i < cols; ++i) {
                    acc += static_cast<double>(row[i]) * x[i];
                }
                ref[static_cast<size_t>(s) * sliceRows + r] = acc;
            }
        }
        double num = 0.0, den = 0.0;
        float maxAbs = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = static_cast<double>(got[i]) - ref[i];
            num += d * d;
            den += ref[i] * ref[i];
            maxAbs = std::max(maxAbs, static_cast<float>(std::fabs(d)));
        }
        const double relRms = std::sqrt(num / std::max(den, 1e-30));

        // Per-slice generic kernel: the old fallback.  With the 4-warp path
        // enabled both must match bit-for-bit (same Q8_K quantisation and
        // dot/reduction order); with TINYCODER_QWEN4_IQ4XS_4W=0 this compares
        // the old path with itself.
        std::vector<float> host(static_cast<size_t>(sliceRows) * kN, 0.0f);
        bool hostOk = true;
        for (uint32_t s = 0; s < kN && hostOk; ++s) {
            std::string herr;
            hostOk = gpu.gemvHostParity(info->type, slices[s], sliceRows, cols,
                                        x.data(),
                                        host.data() +
                                                static_cast<size_t>(s) * sliceRows,
                                        herr);
            if (!hostOk) err = herr;
        }
        float hostDiff = 0.0f;
        if (hostOk) {
            for (size_t i = 0; i < got.size(); ++i) {
                hostDiff = std::max(hostDiff, std::fabs(got[i] - host[i]));
            }
        }
        const bool ok = relRms <= 6e-3 && hostOk && hostDiff <= 1e-5f;
        std::printf("[qwen4-gpu] %-5s gathered %-31s %6ux%-6u relRMS=%.3e "
                    "maxAbs=%.3e hostDiff=%.3e%s\n",
                    ok ? "PASS" : "FAIL", name, sliceRows * kN, cols, relRms,
                    maxAbs, hostDiff, hostOk ? "" : " (host parity failed)");
        if (ok) {
            ++verified;
        } else {
            ++failed;
        }
        return ok;
    };
    checkGathered("blk.0.ffn_gate_exps.weight");
    checkGathered("blk.0.ffn_up_exps.weight");
    // The two-card prefill pads the 64-row Q8_0 ssm_beta_alpha to 128 rows so
    // the int8 tensor-core GEMM accepts it.  Compare that padded path against
    // the per-token int8Gemv fallback it replaces, on the first 64 rows.
    {
        const TensorInfo *info =
                loader.getTensorInfo("blk.0.ssm_beta_alpha.weight");
        if (info == nullptr) {
            std::printf("[qwen4-gpu] SKIP  ssm_beta_alpha_padded_q8_0 (tensor absent)\n");
            ++gaps;
        } else {
            const uint8_t *w = loader.getTensor("blk.0.ssm_beta_alpha.weight");
            const uint32_t rows =
                    info->shape.size() >= 2 ? info->shape[1] : 1;
            const uint32_t cols = info->shape.empty() ? 1 : info->shape[0];
            const uint32_t bs = ggmlBlockSize(info->type);
            const uint32_t ts = ggmlTypeSize(info->type);
            const uint64_t bpr =
                    (static_cast<uint64_t>(cols) + bs - 1) / bs;
            QuantizedMatrix m;
            m.rows = rows;
            m.cols = cols;
            m.type = info->type;
            m.data.setExternal(w, static_cast<size_t>(bpr * rows * ts));
            const QuantizedMatrix pad = qwen4BuildBetaAlphaPad(m, 128u);

            constexpr uint32_t mTokens = 512;
            std::vector<float> x8(static_cast<size_t>(mTokens) * cols);
            for (uint32_t t = 0; t < mTokens; ++t) {
                for (uint32_t i = 0; i < cols; ++i) {
                    x8[static_cast<size_t>(t) * cols + i] =
                            std::sin(0.01f * static_cast<float>(i)) +
                            0.5f * std::cos(0.003f * static_cast<float>(i));
                }
            }
            std::vector<float> oldOut(static_cast<size_t>(mTokens) * rows);
            std::vector<float> newOut(static_cast<size_t>(mTokens) * 128u);
            std::string oldErr;
            std::string newErr;
            const bool oldOk = gpu.gemmGrouped(
                    static_cast<uint32_t>(info->type), w,
                    static_cast<uint32_t>(bpr * ts), 0u, rows, cols, mTokens,
                    x8.data(), oldOut.data(), oldErr);
            gpu::int8GemmSetQ8Enabled(true);
            const bool newOk = gpu.gemmGrouped(
                    static_cast<uint32_t>(info->type), pad.data.data(),
                    static_cast<uint32_t>(bpr * ts), 0u, 128u, cols, mTokens,
                    x8.data(), newOut.data(), newErr);
            if (!oldOk || !newOk) {
                std::printf("[qwen4-gpu] FAIL  ssm_beta_alpha_padded_q8_0 "
                            "oldOk=%d newOk=%d\n",
                            oldOk ? 1 : 0, newOk ? 1 : 0);
                std::fprintf(stderr, "[qwen4-gpu] oldErr=%s newErr=%s\n",
                             oldErr.c_str(), newErr.c_str());
                ++failed;
            } else {
                double num = 0.0, den = 0.0;
                for (uint32_t t = 0; t < mTokens; ++t) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        const double oldV = oldOut[static_cast<size_t>(t) * rows + r];
                        const double newV = newOut[static_cast<size_t>(t) * 128u + r];
                        const double d = newV - oldV;
                        num += d * d;
                        den += oldV * oldV;
                    }
                }
                const double relRms = std::sqrt(num / std::max(den, 1e-30));
                const bool ok = relRms <= 6e-3;
                std::printf("[qwen4-gpu] %-5s ssm_beta_alpha_padded_q8_0 "
                            "rows=%u cols=%u old-vs-new relRMS=%.3e (gate 6.0e-03)\n",
                            ok ? "PASS" : "FAIL", rows, cols, relRms);
                if (ok) {
                    ++verified;
                } else {
                    ++failed;
                }
            }
        }
    }

    std::printf("[qwen4-gpu] %d verified, %d failed, %d gaps\n", verified, failed,
                gaps);
    return (failed == 0 && verified > 0) ? 0 : 1;
}
