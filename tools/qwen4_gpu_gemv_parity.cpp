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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "GGMLDequantize.hpp"
#include "GGUFLoader.hpp"
#include "GPUCompute.hpp"
#include "Model.hpp"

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
            {"blk.1.ple_key.weight", 6e-3f},            // BF16  8192x2048 (gap today)
    };

}// namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <part-1.gguf>\n", argv[0]);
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

    for (const Case &c: kCases) {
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

        // Types the device dispatcher does not implement: report, do not
        // pretend.  launchQGemv has no BF16/F16 case, and a fallthrough there
        // computes garbage rather than failing.
        if (info->type == GGML_TYPE_BF16 || info->type == GGML_TYPE_F16) {
            std::printf("[qwen4-gpu] GAP   %-38s type=%u (no device GEMV)\n",
                        c.name, info->type);
            ++gaps;
            continue;
        }

        std::vector<float> dev(rows, 0.0f);
        std::string err;
        if (!gpu.gemvHostParity(info->type, w, rows, cols, x.data(), dev.data(),
                                err)) {
            // A type the device dispatcher does not implement is a gap to
            // report, not a silent pass.
            std::printf("[qwen4-gpu] GAP   %-38s type=%u %s\n", c.name,
                        info->type, err.c_str());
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

    std::printf("[qwen4-gpu] %d verified, %d failed, %d gaps\n", verified, failed,
                gaps);
    return (failed == 0 && verified > 0) ? 0 : 1;
}
