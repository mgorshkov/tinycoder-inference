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

#pragma once

#include "Model.hpp"
#include "SIMDMatMulVec.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Internal helpers shared between the Model translation units (the Model.cpp
// refactor split it into ModelLoad / ModelPrimitives / ModelMoE / ModelDebug /
// ModelForward / ModelForwardDebug / ModelSampling / ModelGeneration).
//
// Two groups live here:
//   1. The temporary prefill profiler (P2 investigation), gated by the
//      TINYCODER_PROFILE env var; prints accumulated wall time per named stage
//      at process exit. Diagnostic aid only.
//   2. The FP16 / Q8_K batch mat-mul helpers that were previously in an
//      anonymous namespace inside Model.cpp. They are shared by the main
//      forward pass, the debug forwards and the token-by-token forward, so they
//      now live in the tinycoder::detail namespace with external linkage.
//
// All declarations here are model-internal; do not use them outside Model*.cpp.
// ============================================================================

namespace tinycoder::detail {

    /// @brief Whether a qwen35 layer is a recurrent (gated-delta-net) layer.
    //
    // excluding the MTP block) are recurrent. The MTP block (layer >= n_layer)
    // is always full-attention.
    inline bool isQwen35RecurrentLayer(const ModelConfig &cfg, uint32_t layer) {
        if (cfg.architecture != ARCH_QWEN35 &&
            cfg.architecture != ARCH_QWEN35MOE) {
            return false;
        }
        uint32_t nLayer = cfg.numLayers - cfg.nextnPredictLayers;
        if (layer >= nLayer) return false;// MTP block: full attention
        uint32_t interval = cfg.fullAttentionInterval > 0 ? cfg.fullAttentionInterval : 4;
        return (layer + 1) % interval != 0;
    }

    /// @brief Key/query head read by gated-delta-net value head `hv`.
    ///
    /// `cfg.gdnVHeadsTiled` selects the on-disk V-head layout: llama.cpp's GGUF
    /// converter permutes the V side into tiled order (`hv % nKHeads`), while
    /// HF / exllamav3 / Prism weights are grouped
    /// (`hv / (nVHeads / nKHeads)`, i.e. `repeat_interleave`).  Both the CPU and
    /// the CUDA GDN paths must route through this so the answer is decided in
    /// one place.  See ModelConfig.hpp.
    inline uint32_t gdnKeyHeadForValueHead(const ModelConfig &cfg, uint32_t hv) {
        const uint32_t nK = cfg.ssmGroupCount;
        const uint32_t nV = cfg.ssmTimeStepRank;
        if (nK == 0u) return 0u;
        if (cfg.gdnVHeadsTiled) return hv % nK;
        const uint32_t ng = nV / nK;
        return ng > 0u ? hv / ng : hv;
    }


    // ---------------------------------------------------------------------
    // Temporary prefill profiler (P2 investigation). Gated by TINYCODER_PROFILE
    // env var; prints accumulated wall time per named stage at process exit.
    // This is a diagnostic aid only and is removed after the bottleneck is
    // identified.
    // ---------------------------------------------------------------------
    struct StageProfile {
        std::chrono::steady_clock::duration total{};
        uint64_t calls = 0;
    };
    inline std::mutex g_profileMutex;
    inline std::unordered_map<std::string, StageProfile> g_profile;
    inline bool g_profileEnabled = [] {
        const char *e = std::getenv("TINYCODER_PROFILE");
        return e != nullptr && e[0] != '\0';
    }();

    class ScopedProfile {
    public:
        explicit ScopedProfile(const char *tag) : tag_(tag) {
            if (g_profileEnabled) start_ = std::chrono::steady_clock::now();
        }
        ~ScopedProfile() {
            if (!g_profileEnabled) return;
            auto now = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lk(g_profileMutex);
            auto &p = g_profile[tag_];
            p.total += now - start_;
            ++p.calls;
        }

    private:
        const char *tag_;
        std::chrono::steady_clock::time_point start_;
    };
    struct ProfileDumper {
        ~ProfileDumper() {
            if (!g_profileEnabled) return;
            std::lock_guard<std::mutex> lk(g_profileMutex);
            std::cout << "\n=== FORWARD PROFILE (ms) ===\n";
            if (g_profile.empty()) {
                // Explained rather than left blank: on the GPU path the host
                // stages are not where the time goes, and the event-based
                // timings ([phase] lines) are recorded only by the MoE prefix
                // walk, so a dense model legitimately reports nothing here.
                // Saying so beats an empty block that looks like a bug.
                std::cout << "  (no host-side stages recorded; on the GPU path "
                             "the event-based [phase] lines carry the timings, "
                             "and the dense forward does not record them -- use "
                             "the per-projection [gemm] log and "
                             "unit_tests/int8_gemm_probe instead)\n";
            }
            for (auto &kv: g_profile) {
                double ms = std::chrono::duration_cast<std::chrono::microseconds>(kv.second.total).count() / 1000.0;
                std::cout << "  " << kv.first << ": " << ms << " ms  (" << kv.second.calls << " calls)\n";
            }
            std::cout << "=============================\n";
        }
    };
    inline ProfileDumper g_profileDumper;

    // ---------------------------------------------------------------------
    // FP16 / Q8_K batched mat-mul helpers (moved verbatim from Model.cpp's
    // anonymous namespace; only the `static` qualifier was removed so they can
    // be shared across translation units).
    // ---------------------------------------------------------------------

    /// @brief Print min/max/mean and the first 8 elements of a vector (debug aid).
    void dumpVecStats(const float *v, uint32_t n, const std::string &label);

    /// @brief Matrix-vector multiply with FP16-stored weights (return-value version).
    ///        Computes y_j = sum_i x[i] * W_f16[j][i] for j in [0, rows).
    tinycoder::Array<float> deqMatMulVecF16(const uint16_t *W_f16, const float *x,
                                            uint32_t rows, uint32_t cols);

    /// @brief Matrix-vector multiply with FP16-stored weights (out-parameter version).
    void deqMatMulVecF16(const uint16_t *W_f16, const float *x,
                         uint32_t rows, uint32_t cols, float *out);

    /// @brief Fused QKV matrix-vector multiply.
    void matMulVecFusedQKV(const QuantizedMatrix &qMat, const QuantizedMatrix &kMat,
                           const QuantizedMatrix &vMat, const float *x,
                           float *qOut, float *kOut, float *vOut);

    /// @brief Batched matrix-matrix multiply with FP16-stored weights (prefill path).
    void deqMatMulVecF16_Batch(const uint16_t *W_f16, const float *X,
                               uint32_t seqLen, uint32_t rows, uint32_t cols,
                               float *out);

    /// @brief Register-tiled Q8_K batch GEMM (P4 prefill path).
    void matMulVecBatchQ8K(const Q8KBlock *W_q8k, const float *X,
                           uint32_t seqLen, uint32_t rows, uint32_t cols,
                           float *out);

    /// @brief Batched quantized matrix-matrix multiply (prefill path).
    void matMulVecBatchQuantized(const QuantizedMatrix &W, const float *X,
                                 uint32_t seqLen, float *out);

    /// @brief Batch dispatch into the register-tiled AVX2 int8 kernels.
    /// Returns false when the type/shape has no vector kernel, so the caller
    /// can keep its scalar reference path.
    bool quantizedMatMulVecBatchSIMD(uint32_t type, const uint8_t *data,
                                     const float *X, uint32_t seqLen,
                                     uint32_t rows, uint32_t cols, float *out);

    /// @brief Single-token GEMV over a raw GGUF row slice, without a copy.
    void quantizedMatMulVecRaw(uint32_t type, const uint8_t *data, const float *x,
                               uint32_t rows, uint32_t cols, float *out);

    /// @brief Grouped GEMV over a 3-D quantized tensor: one dispatch for all
    /// groups, each with its own activation row.  `out[g*rowsPer + r] =
    /// dot(W[g][r], X + g*xStride)`.  Falls back to per-group raw GEMVs when
    /// the type has no vector kernel.
    void quantizedMatMulVecGrouped(uint32_t type, const uint8_t *W, const float *X,
                                   uint32_t rowsPer, uint32_t cols, uint32_t nGroups,
                                   uint32_t xStride, float *out,
                                   const uint32_t *groupIdx = nullptr);

    /// @brief Batched fused gate+up matrix-matrix multiply (optionally fused SwiGLU).
    void matMulVecFusedGateUp_Batch(const QuantizedMatrix &gate,
                                    const QuantizedMatrix &up, const float *X,
                                    uint32_t seqLen, float *gateOut, float *upOut,
                                    bool applySwish);

}// namespace tinycoder::detail
