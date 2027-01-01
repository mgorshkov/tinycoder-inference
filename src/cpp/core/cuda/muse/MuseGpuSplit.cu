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

// Two-card Muse-Glimmer split scheduling (token, prompt chunk and pipeline).

#include "gpu/MuseGpu.hpp"
#include "Model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <string>

namespace tinycoder::musegpu {

    namespace {
        int splitTokenOne(Resident &R0, Resident &R1, const Model &m,
                          const int32_t *tokens, uint32_t n, uint32_t pos,
                          bool allLogits, float *logits, std::string &err,
                          const TapSink *tap) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaEvent_t copyDone = nullptr;
            cudaSetDevice(1);
            if (cudaEventCreateWithFlags(&copyDone, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(prev);
                return err = "split token handoff event", -1;
            }
            auto cleanup = [&]() {
                cudaSetDevice(1);
                cudaEventDestroy(copyDone);
                cudaSetDevice(prev);
            };
            TapSink firstTap;
            const TapSink *tap0 = nullptr;
            if (tap != nullptr) {
                firstTap = *tap;
                firstTap.captureOnly = true;
                tap0 = &firstTap;
            }
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t p = pos + t;
                // The tail's LM head belongs to the final token only (all rows
                // for an all-logits verification batch).
                const bool headNow = allLogits || t + 1u == n;
                cudaSetDevice(0);
                int rc = enqueueToken(R0, m, tokens + t, 1u, p, false, nullptr, err,
                                      tap0, true, false, nullptr);
                if (rc != 1) {
                    cleanup();
                    return rc;
                }
                cudaSetDevice(1);
                rc = enqueueToken(R1, m, tokens + t, 1u, p, allLogits,
                                  allLogits ? logits + static_cast<size_t>(t) * R1.vocab
                                            : logits,
                                  err, tap, false, headNow, R0.dHidden, &copyDone);
                if (rc != 1) {
                    cleanup();
                    return rc;
                }
                // The R0 hidden buffer cannot be reused until this card has
                // read it.  Wait the copy, not the R1 layers, so they overlap
                // the next token.
                if (cudaEventSynchronize(copyDone) != cudaSuccess) {
                    cudaGetLastError();
                    cleanup();
                    return err = "split token handoff wait", -1;
                }
            }
            cleanup();
            return 1;
        }
    }// namespace

    int enqueueTokenSplit(Resident &R0, Resident &R1, const Model &m,
                          const int32_t *tokens, uint32_t n, uint32_t pos,
                          bool allLogits, float *logits, std::string &err,
                          const TapSink *tap) {
        if (!R0.built || !R1.built) {
            err = "split stage not built";
            return 0;
        }
        if (R0.layerBase != 0 || R0.layerEnd != R1.layerBase ||
            R1.layerEnd != R1.modelLayers) {
            err = "split layers are not contiguous";
            return -1;
        }
        return splitTokenOne(R0, R1, m, tokens, n, pos, allLogits, logits, err, tap);
    }

    namespace {
        bool splitPipelineEnabled() {
            const char *e = std::getenv("TINYCODER_MUSE_SPLIT_PIPELINE");
            return e != nullptr && e[0] == '1';
        }

        int prefillSplitPipeline(Resident &R0, Resident &R1, const Model &m,
                                 const int32_t *tokens, uint32_t n, uint32_t pos,
                                 float *logitsLast, uint32_t chunkCap,
                                 std::string &err) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaEvent_t hiddenReady = nullptr;
            cudaEvent_t copyDone = nullptr;
            auto cleanup = [&]() {
                if (hiddenReady != nullptr) {
                    cudaSetDevice(0);
                    cudaEventDestroy(hiddenReady);
                    hiddenReady = nullptr;
                }
                if (copyDone != nullptr) {
                    cudaSetDevice(1);
                    cudaEventDestroy(copyDone);
                    copyDone = nullptr;
                }
                cudaSetDevice(prev);
            };
            cudaSetDevice(0);
            if (cudaEventCreateWithFlags(&hiddenReady, cudaEventDisableTiming) !=
                cudaSuccess) {
                cudaGetLastError();
                cleanup();
                return err = "split pipeline event", -1;
            }
            cudaSetDevice(1);
            if (cudaEventCreateWithFlags(&copyDone, cudaEventDisableTiming) !=
                cudaSuccess) {
                cudaGetLastError();
                cleanup();
                return err = "split pipeline event", -1;
            }
            uint32_t done = 0;
            while (done < n) {
                if (m.abortRequested()) {
                    cleanup();
                    return err = "aborted", -1;
                }
                const uint32_t m32 =
                        std::min<uint32_t>(chunkCap, ((n - done) / 128u) * 128u);
                if (m32 < 128u) break;
                const uint32_t p0 = pos + done;
                const bool finalChunk = done + m32 >= n;
                cudaSetDevice(0);
                int rc = enqueuePrefill(R0, m, tokens + done, m32, p0, nullptr, err,
                                        false, nullptr, nullptr, true, false, nullptr,
                                        nullptr);
                if (rc != 1) {
                    cleanup();
                    return rc;
                }
                if (cudaEventRecord(hiddenReady,
                                    static_cast<cudaStream_t>(R0.stream)) != cudaSuccess) {
                    cudaGetLastError();
                    cleanup();
                    return err = "split pipeline event", -1;
                }
                // The peer copy is a cross-device read.  The device-side event
                // wait did not reliably order it here; the host waits for the
                // stage-0 hidden and for the stage-1 copy, not for the stage-1
                // layer work, so the two cards still overlap.
                if (cudaEventSynchronize(hiddenReady) != cudaSuccess) {
                    cudaGetLastError();
                    cleanup();
                    return err = "split pipeline wait", -1;
                }
                cudaSetDevice(1);
                rc = enqueuePrefill(
                        R1, m, tokens + done, m32, p0, finalChunk ? logitsLast : nullptr,
                        err, false, nullptr, nullptr, false, finalChunk, R0.bHidden,
                        &copyDone);
                if (rc != 1) {
                    cleanup();
                    return rc;
                }
                if (cudaEventSynchronize(copyDone) != cudaSuccess) {
                    cudaGetLastError();
                    cleanup();
                    return err = "split pipeline wait", -1;
                }
                R0.splitPipelineChunks++;
                done += m32;
            }
            if (done < n) {
                int rc = splitTokenOne(R0, R1, m, tokens + done, n - done, pos + done,
                                       false, logitsLast, err, nullptr);
                cleanup();
                return rc;
            }
            cleanup();
            return 1;
        }
    }// namespace

    int enqueuePrefillSplit(Resident &R0, Resident &R1, const Model &m,
                            const int32_t *tokens, uint32_t n, uint32_t pos,
                            float *logitsLast, std::string &err, bool allLogits,
                            float *logitsAll, const TapSink *tap) {
        if (!R0.built || !R1.built) {
            err = "split stage not built";
            return 0;
        }
        if (R0.layerBase != 0 || R0.layerEnd != R1.layerBase ||
            R1.layerEnd != R1.modelLayers) {
            err = "split layers are not contiguous";
            return -1;
        }
        const uint32_t chunkCap = [] {
            const char *e = std::getenv("TINYCODER_MUSE_CHUNK");
            const uint32_t v = e != nullptr ? static_cast<uint32_t>(std::atoi(e)) : 0u;
            return (v >= 128u && v <= Resident::mMax) ? v : Resident::mMax;
        }();
        if (!allLogits && tap == nullptr && n >= 128u && splitPipelineEnabled())
            return prefillSplitPipeline(R0, R1, m, tokens, n, pos, logitsLast, chunkCap,
                                        err);
        TapSink firstTap;
        const TapSink *tap0 = nullptr;
        if (tap != nullptr) {
            firstTap = *tap;
            firstTap.captureOnly = true;
            tap0 = &firstTap;
        }
        int prev = 0;
        cudaGetDevice(&prev);
        auto cleanup = [&]() { cudaSetDevice(prev); };
        uint32_t done = 0;
        while (done < n) {
            if (m.abortRequested()) {
                cleanup();
                return err = "aborted", -1;
            }
            uint32_t m32 = 0;
            if (allLogits)
                m32 = std::min<uint32_t>(8u, n - done);
            else {
                m32 = std::min<uint32_t>(chunkCap, ((n - done) / 128u) * 128u);
                if (m32 < 128u) break;
            }
            if (m32 == 0) break;
            const uint32_t p0 = pos + done;
            const bool finalChunk = done + m32 == n;
            cudaSetDevice(0);
            int rc = enqueuePrefill(R0, m, tokens + done, m32, p0, nullptr, err,
                                    allLogits, nullptr, tap0, true, false, nullptr);
            if (rc != 1) {
                cleanup();
                return rc;
            }
            // The first stage's layers are still in flight on card 0's stream;
            // the peer copy that hands the hidden to card 1 must see them done.
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(R0.stream)) != cudaSuccess) {
                cudaGetLastError();
                cleanup();
                return err = "split stage 0 sync", -1;
            }
            cudaSetDevice(1);
            // The LM head and final norm belong to the final position only;
            // all-logits verification still needs every 8-row batch's head.
            rc = enqueuePrefill(
                    R1, m, tokens + done, m32, p0, finalChunk ? logitsLast : nullptr, err,
                    allLogits,
                    allLogits ? logitsAll + static_cast<size_t>(done) * R1.vocab
                              : nullptr,
                    tap, false, finalChunk || allLogits, R0.bHidden, nullptr);
            if (rc != 1) {
                cleanup();
                return rc;
            }
            // The default sequential path waits for the R1 stream before the
            // next R0 chunk.  The per-device scratch (g_yq/g_mvq) needed by a
            // pipelined overlap is a separate change (review item 03.02); until
            // then do not overlap the two cards here.
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(R1.stream)) != cudaSuccess) {
                cudaGetLastError();
                cleanup();
                return err = "split handoff wait", -1;
            }
            R0.splitSequentialChunks++;
            done += m32;
        }
        cleanup();
        cudaSetDevice(prev);
        if (done < n) {
            return allLogits
                           ? splitTokenOne(R0, R1, m, tokens + done, n - done, pos + done,
                                           true,
                                           logitsAll + static_cast<size_t>(done) * R1.vocab,
                                           err, tap)
                           : splitTokenOne(R0, R1, m, tokens + done, n - done, pos + done,
                                           false, logitsLast, err, tap);
        }
        return 1;
    }

}// namespace tinycoder::musegpu
