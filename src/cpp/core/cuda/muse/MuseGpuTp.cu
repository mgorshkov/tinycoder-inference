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

// Two-card Muse-Glimmer tensor-parallel support.

#include "MuseGpuTp.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <thread>
#include <utility>

namespace tinycoder::musegpu {

    namespace {
        __global__ void kMuseTpAdd(float *__restrict__ own, const float *__restrict__ peer,
                                   size_t n) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) own[i] += peer[i];
        }
    }// namespace

    int allReduceTwoCards(float *branch0, float *scratch0, float *branch1, float *scratch1,
                          size_t count, void *stream0, void *stream1, std::string &err,
                          void *waitBranch0, void *waitBranch1) {
        if (branch0 == nullptr || scratch0 == nullptr || branch1 == nullptr ||
            scratch1 == nullptr || stream0 == nullptr || stream1 == nullptr || count == 0) {
            err = "all-reduce arguments";
            return 0;
        }
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            cudaGetLastError();
            err = "all-reduce device query";
            return -1;
        }
        const cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
        const cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
        const cudaEvent_t ready0 = static_cast<cudaEvent_t>(waitBranch0);
        const cudaEvent_t ready1 = static_cast<cudaEvent_t>(waitBranch1);
        cudaEvent_t copied0 = nullptr;
        cudaEvent_t copied1 = nullptr;
        auto cleanup = [&]() {
            cudaSetDevice(0);
            if (copied0 != nullptr) cudaEventDestroy(copied0);
            cudaSetDevice(1);
            if (copied1 != nullptr) cudaEventDestroy(copied1);
            cudaSetDevice(prev);
        };
        cudaSetDevice(0);
        if (cudaEventCreateWithFlags(&copied0, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cleanup();
            err = "all-reduce event";
            return -1;
        }
        cudaSetDevice(1);
        if (cudaEventCreateWithFlags(&copied1, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cleanup();
            err = "all-reduce event";
            return -1;
        }
        const size_t bytes = count * sizeof(float);
        cudaSetDevice(0);
        if ((ready1 != nullptr && cudaStreamWaitEvent(s0, ready1, 0) != cudaSuccess) ||
            cudaMemcpyPeerAsync(scratch0, 0, branch1, 1, bytes, s0) != cudaSuccess ||
            cudaEventRecord(copied0, s0) != cudaSuccess) {
            cudaGetLastError();
            cleanup();
            err = "all-reduce peer copy";
            return -1;
        }
        cudaSetDevice(1);
        if ((ready0 != nullptr && cudaStreamWaitEvent(s1, ready0, 0) != cudaSuccess) ||
            cudaMemcpyPeerAsync(scratch1, 1, branch0, 0, bytes, s1) != cudaSuccess ||
            cudaEventRecord(copied1, s1) != cudaSuccess) {
            cudaGetLastError();
            cleanup();
            err = "all-reduce peer copy";
            return -1;
        }
        // Both copies must finish before either sum overwrites a branch: the
        // second copy is the one that reads the branch the first sum changes.
        // Order that with cross-stream event waits instead of draining the host.
        // The wait is enqueued after the branch events are recorded, so the
        // host can queue later layers without waiting for the GPU.
        cudaSetDevice(0);
        if (cudaStreamWaitEvent(s0, copied1, 0) != cudaSuccess) {
            cudaGetLastError();
            cleanup();
            err = "all-reduce copy wait";
            return -1;
        }
        cudaSetDevice(1);
        if (cudaStreamWaitEvent(s1, copied0, 0) != cudaSuccess) {
            cudaGetLastError();
            cleanup();
            err = "all-reduce copy wait";
            return -1;
        }
        constexpr unsigned int kThreads = 256;
        const size_t blocks = (count + kThreads - 1u) / kThreads;
        cudaSetDevice(0);
        kMuseTpAdd<<<static_cast<unsigned int>(blocks), kThreads, 0, s0>>>(branch0, scratch0,
                                                                           count);
        if (cudaGetLastError() != cudaSuccess) {
            cleanup();
            err = "all-reduce sum";
            return -1;
        }
        cudaSetDevice(1);
        kMuseTpAdd<<<static_cast<unsigned int>(blocks), kThreads, 0, s1>>>(branch1, scratch1,
                                                                           count);
        if (cudaGetLastError() != cudaSuccess) {
            cleanup();
            err = "all-reduce sum";
            return -1;
        }
        cleanup();
        return 1;
    }

    bool buildTp(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen,
                 uint32_t rank) {
        if (rank > 1u) {
            err = "tensor-parallel rank out of range";
            return false;
        }
        return build(R, m, err, maxSeqLen, 0, 0, 0, static_cast<int>(rank));
    }

    void TpPeer::barrier() {
        std::unique_lock lock(mutex);
        const uint32_t gen = generation;
        if (++arrived == 2u) {
            arrived = 0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lock, [&] { return generation != gen || failed; });
        }
    }

    void TpPeer::abort(std::string why) {
        std::lock_guard lock(mutex);
        if (!failed) failure = std::move(why);
        failed = true;
        cv.notify_all();
    }

    bool TpPeer::check(std::string &err) {
        std::lock_guard lock(mutex);
        if (!failed) return false;
        err = failure;
        return true;
    }

    bool tpAllReduceBranch(Resident &R, uint32_t rows, std::string &err, bool decode) {
        auto *peer = static_cast<TpPeer *>(R.tpPeer);
        if (peer == nullptr) return true;
        float *own = decode ? R.dBranch : R.bBranch;
        if (R.tpRank < 0 || R.tpRank > 1 || rows == 0 || own == nullptr ||
            R.bTpScratch == nullptr || R.hidden == 0) {
            err = "TP all-reduce state";
            peer->abort(err);
            return false;
        }
        if (peer->check(err)) return false;
        cudaStream_t st = static_cast<cudaStream_t>(R.stream);
        // Record readiness but do not wait for it on the host.  The barrier only
        // orders the two ranks' submissions; the peer copies wait on these
        // branch events and the sums wait on the copies with stream waits.  A
        // stream wait captures the record present when it is enqueued, so the
        // event can be re-recorded by later layers while this host runs ahead.
        if (cudaEventRecord(peer->branchEvent[R.tpRank], st) != cudaSuccess) {
            cudaGetLastError();
            err = "TP branch event";
            peer->abort(err);
            return false;
        }
        peer->barrier();
        if (peer->check(err)) return false;
        if (R.tpRank == 0) {
            Resident &other = *peer->r[1];
            float *otherBranch = decode ? other.dBranch : other.bBranch;
            if (allReduceTwoCards(own, R.bTpScratch, otherBranch, other.bTpScratch,
                                  static_cast<size_t>(rows) * R.hidden, R.stream, other.stream,
                                  err, peer->branchEvent[0], peer->branchEvent[1]) != 1) {
                peer->abort(err);
                return false;
            }
        }
        peer->barrier();
        return !peer->check(err);
    }

    namespace {
        template<typename RankFn>
        int runTpPair(Resident &R0, Resident &R1, const char *what, std::string &err,
                      RankFn &&rankFn) {
            int prev = 0;
            cudaGetDevice(&prev);
            TpPeer peer;
            peer.r[0] = &R0;
            peer.r[1] = &R1;
            cudaSetDevice(0);
            cudaError_t e =
                    cudaEventCreateWithFlags(&peer.branchEvent[0], cudaEventDisableTiming);
            if (e == cudaSuccess) {
                cudaSetDevice(1);
                e = cudaEventCreateWithFlags(&peer.branchEvent[1], cudaEventDisableTiming);
            }
            if (e != cudaSuccess) {
                cudaGetLastError();
                if (peer.branchEvent[0] != nullptr) {
                    cudaSetDevice(0);
                    cudaEventDestroy(peer.branchEvent[0]);
                }
                if (peer.branchEvent[1] != nullptr) {
                    cudaSetDevice(1);
                    cudaEventDestroy(peer.branchEvent[1]);
                }
                cudaSetDevice(prev);
                err = "TP event";
                return -1;
            }
            R0.tpPeer = &peer;
            R1.tpPeer = &peer;
            std::string err0;
            std::string err1;
            std::thread t0([&] {
                cudaSetDevice(0);
                const int rc = rankFn(0, err0);
                if (rc != 1)
                    peer.abort(err0.empty() ? std::string(what) + " rank 0" : err0);
            });
            std::thread t1([&] {
                cudaSetDevice(1);
                const int rc = rankFn(1, err1);
                if (rc != 1)
                    peer.abort(err1.empty() ? std::string(what) + " rank 1" : err1);
            });
            t0.join();
            t1.join();
            R0.tpPeer = nullptr;
            R1.tpPeer = nullptr;
            cudaSetDevice(0);
            cudaEventDestroy(peer.branchEvent[0]);
            cudaSetDevice(1);
            cudaEventDestroy(peer.branchEvent[1]);
            cudaSetDevice(prev);
            std::string perr;
            if (peer.check(perr)) {
                err = perr;
                return -1;
            }
            if (!err0.empty() || !err1.empty()) {
                err = !err0.empty() ? err0 : err1;
                return -1;
            }
            ++R0.tpChunks;
            return 1;
        }
    }// namespace

    int enqueuePrefillTp(Resident &R0, Resident &R1, const Model &m, const int32_t *tokens,
                         uint32_t n, uint32_t pos, float *logitsLast, std::string &err) {
        if (!R0.built || !R1.built) {
            err = "TP resident not built";
            return 0;
        }
        if (R0.tpRank != 0 || R1.tpRank != 1 || R0.hidden != R1.hidden ||
            R0.vocab != R1.vocab || R0.vocab == 0 || logitsLast == nullptr ||
            tokens == nullptr || n == 0) {
            err = "TP prefill arguments";
            return -1;
        }
        if (R0.tpPeer != nullptr || R1.tpPeer != nullptr) {
            err = "TP prefill already running";
            return -1;
        }
        if (!R0.mediaRows.empty() || !R1.mediaRows.empty() ||
            !R0.mediaPositions.empty() || !R1.mediaPositions.empty()) {
            err = "TP prefill refuses media rows";
            return -1;
        }
        return runTpPair(R0, R1, "TP prefill", err, [&](int rank, std::string &e) {
            Resident &R = rank == 0 ? R0 : R1;
            float *out = rank == 0 ? logitsLast : logitsLast + R0.vocab;
            return enqueuePrefill(R, m, tokens, n, pos, out, e, false, nullptr, nullptr,
                                  true, true, nullptr, nullptr);
        });
    }

    int enqueueTokenTp(Resident &R0, Resident &R1, const Model &m, const int32_t *tokens,
                       uint32_t n, uint32_t pos, float *logits, std::string &err) {
        if (!R0.built || !R1.built) {
            err = "TP resident not built";
            return 0;
        }
        if (R0.tpRank != 0 || R1.tpRank != 1 || R0.hidden != R1.hidden ||
            R0.vocab != R1.vocab || R0.vocab == 0 || logits == nullptr ||
            tokens == nullptr || n == 0) {
            err = "TP token arguments";
            return -1;
        }
        if (R0.tpPeer != nullptr || R1.tpPeer != nullptr) {
            err = "TP token already running";
            return -1;
        }
        if (!R0.mediaRows.empty() || !R1.mediaRows.empty() ||
            !R0.mediaPositions.empty() || !R1.mediaPositions.empty()) {
            err = "TP token refuses media rows";
            return -1;
        }
        return runTpPair(R0, R1, "TP token", err, [&](int rank, std::string &e) {
            Resident &R = rank == 0 ? R0 : R1;
            float *out = rank == 0 ? logits : logits + R0.vocab;
            return enqueueToken(R, m, tokens, n, pos, false, out, e, nullptr, true, true,
                                nullptr, nullptr);
        });
    }

}// namespace tinycoder::musegpu
