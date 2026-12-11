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

/*
 * TinyCoder CUDA GPU offload engine -- cuBLAS GEMM helpers
 * 
 * gemmF32Cublas / gemmQ8Cublas / gemmExl3Batch: the prefill GEMM entry
 * points that choose between int8 tensor cores, a cuBLAS fp16 twin and a
 * streaming dequant.
 *
 * Part of the CUDA offload engine split out of the former GPUCompute.cu.
 * The shared kernels/device helpers live in GPUComputeInternal.hpp
 * (anonymous namespace, so each translation unit gets its own
 * internal-linkage copy).  This file is one section of that split:
 * helpers (cuBLAS GEMMs), the qwen35moe prefix, the dense forward,
 * the CUDA-graph lifecycle, and the streamed GEMV path.
 */

#ifdef USE_CUDA

#include "EXL3Kernels.hpp"
#include "GPUComputeInternal.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tinycoder::gpu {
    bool GPUModel::gemmF32Cublas(const DeviceMatrix &m, const float *x,
                                 float *y, uint32_t seqLen, std::string &errMsg) {
        if (m.q == nullptr || m.rows == 0 || m.cols == 0 || seqLen == 0)
            return false;
        cublasSetStream(g_cublas, g_stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasSgemm(
                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(m.rows),
                static_cast<int>(seqLen), static_cast<int>(m.cols), &alpha,
                static_cast<const float *>(m.q), static_cast<int>(m.cols), x,
                static_cast<int>(m.cols), &beta, y, static_cast<int>(m.rows));
        if (st != CUBLAS_STATUS_SUCCESS) {
            errMsg = "cublasSgemm F32 prefill failed";
            return false;
        }
        return true;
    }

    bool GPUModel::gemmQ8Cublas(const DeviceMatrix &m, const float *x,
                                float *y, uint32_t seqLen, std::string &errMsg) {
        if (m.q == nullptr || m.rows == 0 || m.cols == 0 || seqLen == 0)
            return false;
        const size_t xBytes = static_cast<size_t>(seqLen) * m.cols * sizeof(__half);
        if (cublasX16_ == nullptr || cublasX16Bytes_ < xBytes) {
            if (cublasX16_) cudaFree(cublasX16_);
            cublasX16_ = nullptr;
            cublasX16Bytes_ = 0;
            if (cudaMalloc(&cublasX16_, xBytes) != cudaSuccess) return false;
            cublasX16Bytes_ = xBytes;
        }
        kF32ToF16<<<(seqLen * m.cols + 511u) / 512u, 256, 0, g_stream>>>(
                x, reinterpret_cast<__half2 *>(cublasX16_),
                static_cast<int>((seqLen * m.cols) / 2u));
        void *wF = nullptr;
        if (!dequantMatrixF16(m, &wF, errMsg)) return false;
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(m.rows), static_cast<int>(seqLen),
                static_cast<int>(m.cols), &alpha, wF, CUDA_R_16F,
                static_cast<int>(m.cols), cublasX16_, CUDA_R_16F,
                static_cast<int>(m.cols), &beta, y, CUDA_R_32F,
                static_cast<int>(m.rows), CUDA_R_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            errMsg = "cublasGemmEx Q8 prefill failed";
            return false;
        }
        return true;
    }

    bool GPUModel::gemmExl3Batch(const DeviceMatrix &m, const float *x,
                                 float *y, uint32_t seqLen,
                                 std::string &errMsg, const float *siluMul) {
        // EXPERIMENTAL, DEFAULT OFF.  This path measured 339 tok/s on the 27B
        // (58x the per-token GEMV) but its output does not match the validated
        // fused-GEMV reference (max abs diff ~50 on a mean magnitude of ~2), so
        // it is NOT enabled: a fast-but-wrong projection would corrupt every
        // token.  The decode/GEMM plumbing is kept behind this flag for
        // whoever picks the algebra back up.
        // Default ON since 2026-11-12: 600.6 tok/s vs 5.8 for the per-token GEMV on
        // the 27B (pp512), logits matching the fused path to 0.001.  Fail-safe: any
        // launch error disables the path for the rest of the process and falls back
        // to the validated GEMV, so a bad geometry costs speed, never correctness.
        static bool exl3BatchOn = [] {
            const char *e = std::getenv("TINYCODER_EXL3_BATCH");
            return e == nullptr || e[0] != '0';
        }();
        if (!exl3BatchOn) return false;
        uint32_t k = 0, n = 0;
        if (m.q == nullptr || seqLen == 0 || m.rows == 0)
            return false;
        if (!exl3gpu::linearGeometry(m.q, k, n)) return false;
        if (n != m.rows || (n & 127u) != 0 || (k & 127u) != 0) return false;
        const uint64_t wBytes = static_cast<uint64_t>(k) * n * 2u;
        if (exl3F16_ == nullptr || exl3F16Bytes_ < wBytes) {
            if (exl3F16_) cudaFree(exl3F16_);
            exl3F16_ = nullptr;
            exl3F16Bytes_ = 0;
            if (cudaMalloc(&exl3F16_, static_cast<size_t>(wBytes)) != cudaSuccess)
                return false;
            exl3F16Bytes_ = wBytes;
        }
        // RAW is the DEFAULT: profile showed 96% of the batch path is materialisation,
        // and RAW moves both Hadamards off the weights (5.3 GB) onto the activations
        // (seq x k and seq x n), removing two full read+write passes over [k][n].
        // Verified correct: logits match the fused path to 0.001 (16.667089 vs
        // 16.665943, same top-1 id).  TINYCODER_EXL3_RAW=0 restores the materialised
        // variant, which is kept as the correctness oracle.
        static const bool exl3Raw = [] {
            const char *e = std::getenv("TINYCODER_EXL3_RAW");
            return e == nullptr || e[0] != '0';
        }();
        // Profiling (item 1): how much of the batch path is materialisation?
        static double tMat = 0, tGemm = 0;
        static uint64_t nMat = 0;
        static const bool prof = std::getenv("TINYCODER_EXL3_PROF") != nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
        if (prof) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            cudaEventCreate(&ev2);
            cudaEventRecord(ev0, g_stream);
        }
        // Fused decode+WMMA: the trellis feeds the MMA directly, so nothing is
        // materialised and no cuBLAS GEMM is issued.  The input Hadamard stays on
        // the activations and the output Hadamard runs on y afterwards.
        static const bool exl3Fused = [] {
            const char *e = std::getenv("TINYCODER_EXL3_FUSED");
            return e != nullptr && e[0] != '0';
        }();
        if (exl3Fused && exl3Raw && (k & 127u) == 0 && (n & 127u) == 0) {
            // The fused-MMA route has its own activation handling; a fused
            // silu request must fall back rather than be silently ignored.
            if (siluMul != nullptr) return false;
            const float *su = nullptr, *sv = nullptr;
            exl3gpu::linearSides(m.q, su, sv);
            const size_t xb = static_cast<size_t>(seqLen) * k * sizeof(__half);
            if (cublasX16_ == nullptr || cublasX16Bytes_ < xb) {
                if (cublasX16_) cudaFree(cublasX16_);
                cublasX16_ = nullptr;
                cublasX16Bytes_ = 0;
                if (cudaMalloc(&cublasX16_, xb) != cudaSuccess) return false;
                cublasX16Bytes_ = xb;
            }
            kExl3FwhtToF16<4><<<dim3(((k >> 7) + 3u) / 4u, seqLen), 128, 0, g_stream>>>(
                    x, reinterpret_cast<__half *>(cublasX16_), su, k);
            if (!exl3gpu::gemmFusedRawLaunch(m.q, cublasX16_, y, seqLen, g_stream, errMsg))
                return false;
            kExl3FwhtF32<4><<<dim3(((n >> 7) + 3u) / 4u, seqLen), 128, 0, g_stream>>>(
                    y, sv, n);
            return true;
        }
        // ---- Four-phase attribution (TINYCODER_EXL3_PHASE=1) --------------
        // Five CUDA events per projection, never synchronised on the measuring
        // path: the sum is taken once at exit.  The older TINYCODER_EXL3_PROF
        // syncs inside every projection (and records its second event after
        // the input Hadamard), so it (a) stalls the pipeline and (b) cannot
        // attribute the output transform at all.  This one can.
        struct Exl3PhaseProf {
            std::vector<cudaEvent_t> ev;
            uint64_t skip = 0, next = 0;
            bool on = false;
            ~Exl3PhaseProf() {
                if (!on || ev.size() < 5) return;
                cudaDeviceSynchronize();
                double t[4] = {0, 0, 0, 0};
                uint64_t n = 0;
                for (size_t i = 0; i + 5 <= ev.size(); i += 5) {
                    if (i / 5 < skip) continue;
                    for (int p = 0; p < 4; ++p) {
                        float d = 0.0f;
                        if (cudaEventElapsedTime(&d, ev[i + p], ev[i + p + 1]) !=
                            cudaSuccess)
                            d = 0.0f;
                        t[p] += d;
                    }
                    ++n;
                }
                if (n == 0) return;
                const double tot = t[0] + t[1] + t[2] + t[3];
                std::fprintf(
                        stderr,
                        "[exl3phase] %llu projections | materialise %.1f ms (%.1f%%) | "
                        "wht_to_f16 %.1f ms (%.1f%%) | cublas %.1f ms (%.1f%%) | "
                        "wht_f32 %.1f ms (%.1f%%) | sum %.1f ms | per proj %.3f ms\n",
                        (unsigned long long) n, t[0], 100.0 * t[0] / (tot + 1e-9), t[1],
                        100.0 * t[1] / (tot + 1e-9), t[2], 100.0 * t[2] / (tot + 1e-9),
                        t[3], 100.0 * t[3] / (tot + 1e-9), tot, tot / (double) n);
            }
            // Returns 5 events for this call (ring, grown in blocks of 512).
            cudaEvent_t *acquire() {
                if (next + 5 > ev.size()) {
                    for (int i = 0; i < 512; ++i) {
                        cudaEvent_t e = nullptr;
                        cudaEventCreate(&e);
                        ev.push_back(e);
                    }
                }
                cudaEvent_t *p = &ev[next];
                next += 5;
                return p;
            }
        };
        static Exl3PhaseProf phaseProf = [] {
            Exl3PhaseProf p;
            const char *e = std::getenv("TINYCODER_EXL3_PHASE");
            p.on = e != nullptr && e[0] != '0';
            if (const char *s = std::getenv("TINYCODER_EXL3_PHASE_SKIP"))
                p.skip = std::strtoull(s, nullptr, 10);
            return p;
        }();
        cudaEvent_t *phaseEv = phaseProf.on ? phaseProf.acquire() : nullptr;
        auto phaseTick = [&](int p) {
            if (phaseEv) cudaEventRecord(phaseEv[p], g_stream);
        };
        phaseTick(0);
        // A/B switch for the two Hadamard transport implementations: the
        // legacy shared-memory kernel (bit-identical reference) or the warp
        // shuffle one.  Measurement only.
        // Bit 0 = legacy input transform (Hk), bit 1 = legacy output
        // transform (Hn), bit 2 = legacy path forced serial (no overlap
        // stream).  A/B only; 0 is the shipped configuration.
        static const int whtLegacy = [] {
            const char *e = std::getenv("TINYCODER_WHT_LEGACY");
            return e ? std::atoi(e) : 0;
        }();

        // ---- Pipelined weight decode -------------------------------------
        // Decoding and the cuBLAS GEMM both ran on g_stream, so prefill paid
        // mat + gemm.  Decoding on a second stream lets the NEXT matrix's decode
        // overlap the PREVIOUS matrix's GEMM (one-call lookahead), making the
        // cost max(mat, gemm) instead of the sum.  Double-buffered so the GEMM
        // never reads a buffer being rewritten.
        static cudaStream_t sMat = nullptr;
        static cudaEvent_t eMat = nullptr;
        static void *matBuf[2] = {nullptr, nullptr};
        static size_t matBufBytes[2] = {0, 0};
        static int matCur = 0;
        static cudaEvent_t eUse[2] = {nullptr, nullptr};
        static bool bufUsed[2] = {false, false};
        if (sMat == nullptr) {
            if (cudaStreamCreateWithFlags(&sMat, cudaStreamNonBlocking) != cudaSuccess)
                return false;
            if (cudaEventCreateWithFlags(&eMat, cudaEventDisableTiming) != cudaSuccess)
                return false;
            for (int i = 0; i < 2; ++i)
                if (cudaEventCreateWithFlags(&eUse[i], cudaEventDisableTiming) !=
                    cudaSuccess)
                    return false;
        }
        void *wBuf = static_cast<void *>(exl3F16_);
        int pipeBuf = -1;
        const float *suh = nullptr, *svh = nullptr;
        if (exl3Raw) {
            // Raw trellis decode (no weight-side Hadamard) + activation-side
            // Hadamard: W^T x = Dsv Hn What^T Hk Dsu x.
            // Default OFF: measured 643.3 -> 649.3 pp512, i.e. inside noise.  The
            // decode writes 5.3 GB of fp16 per forward and the GEMM reads the same
            // 5.3 GB, so both are DRAM-bound and overlapping them cannot beat the
            // bandwidth ceiling.  Kept (correct: logits 16.667089) for a future
            // fused kernel that removes the fp16 round trip entirely.
            static const bool pipeOn = [] {
                const char *e = std::getenv("TINYCODER_EXL3_PIPE");
                return e != nullptr && e[0] != '0';
            }();
            if (pipeOn && exl3gpu::rawFastPath(m.q)) {
                const int b = matCur;
                if (matBuf[b] == nullptr || matBufBytes[b] < wBytes) {
                    if (matBuf[b]) cudaFree(matBuf[b]);
                    matBuf[b] = nullptr;
                    matBufBytes[b] = 0;
                    if (cudaMalloc(&matBuf[b], static_cast<size_t>(wBytes)) != cudaSuccess)
                        return false;
                    matBufBytes[b] = wBytes;
                }
                // The decode must not overwrite a buffer that a GEMM two calls
                // back may still be reading: wait on that buffer's own event,
                // not on g_stream (which would serialise the pipeline away).
                if (bufUsed[b]) cudaStreamWaitEvent(sMat, eUse[b], 0);
                if (!exl3gpu::materializeRawF16(m.q, matBuf[b], sMat, errMsg))
                    return false;
                cudaEventRecord(eMat, sMat);
                cudaStreamWaitEvent(g_stream, eMat, 0);
                wBuf = matBuf[b];
                bufUsed[b] = true;
                pipeBuf = b;
                matCur ^= 1;
            } else if (!exl3gpu::materializeRawF16(m.q, exl3F16_, g_stream, errMsg)) {
                return false;
            }
            (void) exl3gpu::linearSides(m.q, suh, svh);
        } else {
            if (!exl3gpu::materializeF16(m.q, exl3F16_, g_stream, errMsg))
                return false;
        }
        phaseTick(1);// materialise (trellis -> fp16 weight) complete
        const size_t xBytes = static_cast<size_t>(seqLen) * k * sizeof(__half);
        if (cublasX16_ == nullptr || cublasX16Bytes_ < xBytes) {
            if (cublasX16_) cudaFree(cublasX16_);
            cublasX16_ = nullptr;
            cublasX16Bytes_ = 0;
            if (cudaMalloc(&cublasX16_, xBytes) != cudaSuccess) return false;
            cublasX16Bytes_ = xBytes;
        }
        // The input Hadamard reads x and writes cublasX16_; it does not touch
        // the weight being decoded, so it can run CONCURRENTLY with the
        // (bandwidth-bound) materialisation on its own stream.  Serial they
        // cost 45 ms + 114 ms per prefill; overlapped the pair is one 67 GB
        // streaming pass, i.e. ~114 ms.  The transform must not overwrite
        // cublasX16_ while the PREVIOUS projection's GEMM still reads it, hence
        // the evXFree handshake below (recorded after each GEMM).  TINYCODER_
        // EXL3_XOVL=0 restores the serial launch.
        static const bool xOvl = [] {
            const char *e = std::getenv("TINYCODER_EXL3_XOVL");
            return e == nullptr || e[0] != '0';
        }();
        static cudaStream_t sWht = nullptr;
        static cudaEvent_t evIn = nullptr, evXReady = nullptr;
        if (xOvl && sWht == nullptr) {
            if (cudaStreamCreateWithFlags(&sWht, cudaStreamNonBlocking) != cudaSuccess)
                sWht = nullptr;
            else if (cudaEventCreateWithFlags(&evIn, cudaEventDisableTiming) !=
                             cudaSuccess ||
                     cudaEventCreateWithFlags(&evXReady, cudaEventDisableTiming) !=
                             cudaSuccess) {
                cudaStreamDestroy(sWht);
                sWht = nullptr;
            }
        }
        // A fused-activation request is honoured only by the non-legacy RAW
        // input Hadamard below; anything else declines here, before the
        // transform reads x, so the caller's fallback (plain kSiluMul + a
        // fresh projection) is always correct.
        if (siluMul != nullptr && (!exl3Raw || (whtLegacy & 1) != 0)) return false;
        if (exl3Raw) {
            if ((k & 127u) != 0) return false;
            const dim3 wg(((k >> 7) + 3u) / 4u, seqLen);
            if (xOvl && sWht != nullptr) {
                // evIn captures EVERYTHING enqueued on g_stream so far -- in
                // particular the kernel that produced x and the previous
                // projection's GEMM still reading cublasX16_.  Waiting on it
                // (rather than on a "GEMM done" event alone) is what makes the
                // transform safe: x is written by the norm/attention that ran
                // after the previous projection returned.  The transform then
                // overlaps only the materialisation, which was enqueued before
                // this point and does not touch either buffer.
                cudaEventRecord(evIn, g_stream);
                cudaStreamWaitEvent(sWht, evIn, 0);
                if (whtLegacy & 1)
                    kExl3FwhtToF16Legacy<<<dim3(k / 128u, seqLen), 128, 0, sWht>>>(
                            x, reinterpret_cast<__half *>(cublasX16_), suh, k);
                else
                    kExl3FwhtToF16<4><<<wg, 128, 0, sWht>>>(
                            x, reinterpret_cast<__half *>(cublasX16_), suh, k,
                            siluMul);
                cudaEventRecord(evXReady, sWht);
                cudaStreamWaitEvent(g_stream, evXReady, 0);
            } else if (whtLegacy & 1) {
                kExl3FwhtToF16Legacy<<<dim3(k / 128u, seqLen), 128, 0, g_stream>>>(
                        x, reinterpret_cast<__half *>(cublasX16_), suh, k);
            } else {
                kExl3FwhtToF16<4><<<wg, 128, 0, g_stream>>>(
                        x, reinterpret_cast<__half *>(cublasX16_), suh, k,
                        siluMul);
            }
        } else {
            kF32ToF16<<<(seqLen * k + 511u) / 512u, 256, 0, g_stream>>>(
                    x, reinterpret_cast<__half2 *>(cublasX16_),
                    static_cast<int>((static_cast<size_t>(seqLen) * k) / 2u));
        }
        if (prof) cudaEventRecord(ev1, g_stream);
        phaseTick(2);// input Hadamard / cast to fp16 complete
        float alpha = 1.0f, beta = 0.0f;
        // raw: exl3F16_ is [k][n] row-major == column-major (n x k), lda = n,
        // so OP_N applies it directly as What^T.  Transposed: [n][k] row-major
        // is the classic OP_T form used by gemmQ8Cublas.
        // BOTH variants hand cuBLAS a [k][n] row-major buffer, which is an
        // (n x k) column-major operand with lda = n consumed via OP_N.
        static const int opSel = [] {
            const char *e = std::getenv("TINYCODER_EXL3_OP");
            return e ? std::atoi(e) : 0;
        }();
        const cublasOperation_t opA = opSel == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
        const int lda = static_cast<int>(opSel == 1 ? k : n);
        // GEMM is 74% of the batch path, so the cuBLAS configuration is the only
        // tweak-sized lever left.  Selected mode also decides the accumulate type.
        static const int gemmMode = [] {
            const char *e = std::getenv("TINYCODER_EXL3_GEMM");
            return e ? std::atoi(e) : 0;
        }();
        const cublasGemmAlgo_t algo = gemmMode == 1 ? CUBLAS_GEMM_DEFAULT
                                                    : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        // fp16 ACCUMULATE IS DEAD ON THIS CARD, not slow: with CUDA 12.4 on
        // sm_75, cublasGemmEx/cublasHgemm with computeType 16F return
        // CUBLAS_STATUS_SUCCESS and launch NO KERNEL AT ALL (verified with
        // nvprof: zero GPU activities; tools/exl3_gemm_acc_probe.cu reproduces
        // it).  That is also what the "mode 2 hung for 10 minutes" note in the
        // ledger really was: y was never written, the fail-safe disabled the
        // batch path and every token fell back to the per-token GEMV.  Mode 2
        // therefore maps to the fp32-accumulate path.
        const cudaDataType_t accType = CUDA_R_32F;
        // --- cublasLt with a per-shape autotune ---------------------------
        // cublasGemmEx picks turing_s1688gemm_fp16_256x128 for EVERY shape.
        // On the 27B's shapes that tile quantises badly (n=5120 with seq=512
        // is 80 blocks on 108 SMs = 0.74 waves) and it measured 1.25x slower
        // than cublasLt's tile-20/stages-0 candidate for ffn_down, 1.03-1.08x
        // slower elsewhere (sustained runs, tools/exl3_gemm_lt_probe.cu).
        // Candidates are timed ONCE per (k,n,seqLen) on the real buffers and
        // cached: ~6 shapes x 6 candidates x 2 iterations of the cold first
        // prefill, ~200 ms, never on a measured run.
        // ON by default since the logits gate was re-baselined (2026-11-14).
        // A different cuBLAS kernel sums k in a different order, so the top-1
        // LOGIT moves by ~1e-3 absolute (5e-5 relative) on the 27B.  That is an
        // accumulation-order artefact, not a modelling change: the top-1 id
        // (198) and the whole top-5 ordering are identical, and it is the id
        // and the ordering that gate this path, not the logit value.  Measured
        // 423.2 vs 438.8 ms of GEMM per 512-token prefill (per-projection
        // attribution, TINYCODER_EXL3_PHASE=1), i.e. ~16 ms of prefill,
        // 685.2 -> 701.4 pp512.
        //   TINYCODER_EXL3_LT=0  -> the old exact-order cublasGemmEx path (the
        //   bit-exact 19.308743 oracle, and the escape hatch if a future
        //   numeric question needs the pre-rebaseline ordering).
        static const bool ltOn = [] {
            const char *e = std::getenv("TINYCODER_EXL3_LT");
            return e == nullptr || e[0] != '0';
        }();
        struct LtPlan {
            uint32_t k = 0, n = 0, seq = 0;
            cublasLtMatmulDesc_t op = nullptr;
            cublasLtMatrixLayout_t A = nullptr, B = nullptr, C = nullptr;
            cublasLtMatmulAlgo_t algo{};
            bool ready = false;
        };
        static std::vector<LtPlan> ltPlans;
        static cublasLtHandle_t ltH = nullptr;
        static void *ltWs = nullptr;
        static const size_t ltWsBytes = 64u << 20;
        cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
        bool ltUsed = false;
        if (ltOn && opSel == 0) {
            if (ltH == nullptr) {
                if (cublasLtCreate(&ltH) != CUBLAS_STATUS_SUCCESS) {
                    ltH = nullptr;
                } else if (cudaMalloc(&ltWs, ltWsBytes) != cudaSuccess) {
                    cublasLtDestroy(ltH);
                    ltH = nullptr;
                }
            }
            if (ltH != nullptr) {
                LtPlan *plan = nullptr;
                for (auto &p: ltPlans)
                    if (p.k == k && p.n == n && p.seq == seqLen) {
                        plan = &p;
                        break;
                    }
                if (plan == nullptr) {
                    ltPlans.push_back(LtPlan{});
                    plan = &ltPlans.back();
                    plan->k = k;
                    plan->n = n;
                    plan->seq = seqLen;
                }
                if (plan->op == nullptr) {
                    cublasOperation_t opN = CUBLAS_OP_N;
                    if (cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F,
                                                 CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulDescSetAttribute(plan->op,
                                                       CUBLASLT_MATMUL_DESC_TRANSA, &opN,
                                                       sizeof(opN));
                        cublasLtMatmulDescSetAttribute(plan->op,
                                                       CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                                       sizeof(opN));
                        cublasLtMatrixLayoutCreate(&plan->A, CUDA_R_16F,
                                                   static_cast<int>(n),
                                                   static_cast<int>(k),
                                                   static_cast<int>(n));
                        cublasLtMatrixLayoutCreate(&plan->B, CUDA_R_16F,
                                                   static_cast<int>(k),
                                                   static_cast<int>(seqLen),
                                                   static_cast<int>(k));
                        cublasLtMatrixLayoutCreate(&plan->C, CUDA_R_32F,
                                                   static_cast<int>(n),
                                                   static_cast<int>(seqLen),
                                                   static_cast<int>(n));
                    }
                }
                if (plan->op != nullptr && plan->A != nullptr &&
                    plan->B != nullptr && plan->C != nullptr) {
                    if (!plan->ready) {
                        cublasLtMatmulPreference_t pref = nullptr;
                        cublasLtMatmulHeuristicResult_t hr[16];
                        int got = 0;
                        if (cublasLtMatmulPreferenceCreate(&pref) ==
                            CUBLAS_STATUS_SUCCESS) {
                            cublasLtMatmulPreferenceSetAttribute(
                                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                    &ltWsBytes, sizeof(ltWsBytes));
                            cublasLtMatmulAlgoGetHeuristic(
                                    ltH, plan->op, plan->A, plan->B, plan->C, plan->C,
                                    pref, 16, hr, &got);
                            cublasLtMatmulPreferenceDestroy(pref);
                        }
                        // Candidates are timed and the fastest is kept.  Note
                        // what that costs: the heuristic can return a different
                        // near-equal candidate in a different process (its
                        // ranking depends on runtime state), and a different
                        // candidate is a different k-accumulation order, so the
                        // top-1 LOGIT is not reproducible run to run -- observed
                        // 19.308840 / 19.309187 / 19.309734 on one binary with
                        // id=198 and the same top-5 in every case.  Pinning by
                        // (tile,stages) is NOT a fix: tile=20/stages=0 is
                        // returned TWICE per shape here with identical
                        // attributes and 35% apart in time (2.538 vs 3.426 ms on
                        // k=17408 n=5120), so a first-match pin lands on the
                        // slow duplicate.  Gate on the id and the ordering.
                        static const bool ltDbg = [] {
                            const char *e = std::getenv("TINYCODER_EXL3_LT_DBG");
                            return e != nullptr && e[0] == '1';
                        }();
                        float bestMs = 1.0e30f;
                        int bestI = -1;
                        cudaEvent_t ta = nullptr, tb = nullptr;
                        cudaEventCreate(&ta);
                        cudaEventCreate(&tb);
                        for (int i = 0; i < got; ++i) {
                            if (hr[i].state != CUBLAS_STATUS_SUCCESS) continue;
                            // two iterations; y is overwritten by the real GEMM
                            cudaEventRecord(ta, g_stream);
                            for (int r = 0; r < 2; ++r)
                                cublasLtMatmul(ltH, plan->op, &alpha, wBuf, plan->A,
                                               cublasX16_, plan->B, &beta, y, plan->C,
                                               y, plan->C, &hr[i].algo, ltWs,
                                               ltWsBytes, g_stream);
                            cudaEventRecord(tb, g_stream);
                            cudaEventSynchronize(tb);
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, ta, tb);
                            if (ms < bestMs) {
                                bestMs = ms;
                                bestI = i;
                            }
                        }
                        cudaEventDestroy(ta);
                        cudaEventDestroy(tb);
                        if (bestI >= 0) {
                            plan->algo = hr[bestI].algo;
                            plan->ready = true;
                            if (ltDbg) {
                                uint32_t tile = 0xffffffffu, stages = 0xffffffffu;
                                size_t wr = 0;
                                cublasLtMatmulAlgoConfigGetAttribute(
                                        &plan->algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                        &tile, sizeof(tile), &wr);
                                cublasLtMatmulAlgoConfigGetAttribute(
                                        &plan->algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                        &stages, sizeof(stages), &wr);
                                std::fprintf(stderr,
                                             "[exl3lt] k=%u n=%u seq=%u -> tile=%u "
                                             "stages=%u  %.3f ms  (%d candidates)\n",
                                             k, n, seqLen, tile, stages, bestMs,
                                             got);
                            }
                        }
                    }
                    if (plan->ready) {
                        st = cublasLtMatmul(ltH, plan->op, &alpha, wBuf, plan->A,
                                            cublasX16_, plan->B, &beta, y, plan->C, y,
                                            plan->C, &plan->algo, ltWs, ltWsBytes,
                                            g_stream);
                        ltUsed = st == CUBLAS_STATUS_SUCCESS;
                    }
                }
            }
        }
        if (!ltUsed) {
            st = cublasGemmEx(
                    g_cublas, opA, CUBLAS_OP_N, static_cast<int>(n),
                    static_cast<int>(seqLen), static_cast<int>(k), &alpha, wBuf,
                    CUDA_R_16F, lda, cublasX16_, CUDA_R_16F,
                    static_cast<int>(k), &beta, y, CUDA_R_32F, static_cast<int>(n),
                    accType, algo);
        }
        if (st != CUBLAS_STATUS_SUCCESS) {
            exl3BatchOn = false;
            errMsg = "cublasGemmEx EXL3 prefill failed";
            return false;
        }
        // The GEMM is enqueued; release this buffer only when it completes.
        if (pipeBuf >= 0) cudaEventRecord(eUse[pipeBuf], g_stream);
        phaseTick(3);// cuBLAS GEMM enqueued (its time is measured by the events)
        {
            const cudaError_t ePost = cudaPeekAtLastError();
            if (ePost != cudaSuccess) {
                exl3BatchOn = false;
                errMsg = std::string("EXL3 batch: ") + cudaGetErrorString(ePost);
                return false;
            }
        }
        static const bool exl3Dbg = [] {
            const char *e = std::getenv("TINYCODER_EXL3_DBG");
            return e != nullptr && e[0] == '1';
        }();
        if (exl3Dbg) {
            cudaStreamSynchronize(g_stream);
            float hx[4], hw[4], hy[4];
            __half hwh[4];
            cudaMemcpy(hx, x, sizeof(hx), cudaMemcpyDeviceToHost);
            cudaMemcpy(hwh, wBuf, sizeof(hwh), cudaMemcpyDeviceToHost);
            cudaMemcpy(hy, y, sizeof(hy), cudaMemcpyDeviceToHost);
            for (int i = 0; i < 4; ++i) hw[i] = __half2float(hwh[i]);
            std::fprintf(stderr, "[exl3dbg] k=%u n=%u seq=%u | x %g %g %g %g | W %g %g %g %g | y %g %g %g %g\n",
                         k, n, seqLen, hx[0], hx[1], hx[2], hx[3],
                         hw[0], hw[1], hw[2], hw[3], hy[0], hy[1], hy[2], hy[3]);
        }
        if (prof) {
            cudaEventRecord(ev2, g_stream);
            cudaEventSynchronize(ev2);
            float m0 = 0, m1 = 0;
            cudaEventElapsedTime(&m0, ev0, ev1);
            cudaEventElapsedTime(&m1, ev1, ev2);
            tMat += m0;
            tGemm += m1;
            ++nMat;
            if ((nMat % 64u) == 0u) {
                std::fprintf(stderr,
                             "[exl3prof] %llu calls  materialise %.1f ms  gemm %.1f ms  "
                             "-> %.0f%% materialise\n",
                             (unsigned long long) nMat, tMat, tGemm,
                             100.0 * tMat / (tMat + tGemm + 1e-9));
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaEventDestroy(ev2);
        }
        // Output-side Hadamard: y = Dsv Hn y (in place, per token).
        if (exl3Raw) {
            if ((n & 127u) != 0) return false;
            if (whtLegacy & 2)
                kExl3FwhtF32Legacy<<<dim3(n / 128u, seqLen), 128, 0, g_stream>>>(y, svh, n);
            else
                kExl3FwhtF32<4><<<dim3(((n >> 7) + 3u) / 4u, seqLen), 128, 0, g_stream>>>(
                        y, svh, n);
        }
        phaseTick(4);// output Hadamard complete
        return true;
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
