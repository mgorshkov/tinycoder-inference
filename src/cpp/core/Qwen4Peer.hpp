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

#ifdef USE_CUDA

#include <cuda_runtime.h>

#include "GPUCompute.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tinycoder {
    class ThreadPool;

    /// @brief TINYCODER_GPUS request: cards == 0 means "use every detected
    /// card", 1 means single-card, N > 1 means exactly N cards.  An invalid
    /// string is reported so the caller can refuse rather than guess.
    struct Qwen4CardRequest {
        bool valid = false;
        uint32_t cards = 0;
    };

    /// @brief Resolved request against the device count: how many workers to
    /// start and whether the requested card count exceeded the detected one.
    struct Qwen4CardPlan {
        bool usePeers = false;
        uint32_t cards = 1;
        bool insufficient = false;
    };

    Qwen4CardRequest qwen4ParseCardRequest(const char *value);
    Qwen4CardPlan qwen4ResolveCardPlan(const Qwen4CardRequest &request,
                                       uint32_t devices);

    /// @brief Resolve llama.cpp-style split policy.  With more than one peer
    /// card the layer split is the default; the legacy two-card expert split
    /// stays available through TINYCODER_QWEN4_EXPERT_SPLIT=1 or
    /// TINYCODER_QWEN4_LAYER_SPLIT=0.  Three or more cards always use the layer
    /// split because the expert split is only defined for two cards.  Setting
    /// both TINYCODER_QWEN4_LAYER_SPLIT=1 and TINYCODER_QWEN4_EXPERT_SPLIT=1
    /// selects the combined layer+expert split (layerSplit and expertSplit);
    /// its execution is added incrementally and is not the default.
    struct Qwen4SplitPolicy {
        bool layerSplit = false;
        bool expertSplit = false;
    };

    Qwen4SplitPolicy qwen4ResolveSplitPolicy(bool peerReady, uint32_t cards,
                                             const char *layerSplitEnv,
                                             const char *expertSplitEnv);

    class Qwen4Peer {
    public:
        static Qwen4Peer &instance() {
            static Qwen4Peer *peer = new Qwen4Peer();
            return *peer;
        }

        /// @brief Initialize the requested peer workers.  TINYCODER_GPUS=0
        /// (also unset or empty) uses every detected card; 1 keeps the
        /// single-card path; N starts workers for devices 1..N-1.  The main
        /// thread keeps device 0.
        bool enabled();
        /// @brief Error-returning variant: an invalid TINYCODER_GPUS value is
        /// reported through `error` instead of terminating the process.
        bool enabled(std::string *error);

        /// @brief Total cards in the split (1 when no peer is active).
        uint32_t cardCount() const { return cards_; }

        /// @brief The GPUModel owned by a peer card (card >= 1).  The no-argument
        /// form is card 1, retained for the two-card expert-split callers.
        gpu::GPUModel *model(uint32_t card);
        gpu::GPUModel *model() { return model(1u); }

        /// @brief The calling thread's card in the split (0 = main/card 0,
        /// 1.. = the peer workers).  Used by the combined split to choose the
        /// reciprocal peer (card 0) on a peer worker.
        static uint32_t currentCard();

        /// @brief Register the card-0 model and stream so a peer worker can
        /// run the reciprocal expert half on card 0.  Set by the card-0 main
        /// before the layer-split peer work; read by the peer workers.
        void setMain(gpu::GPUModel *model, cudaStream_t stream) {
            mainModel_.store(model, std::memory_order_release);
            mainStream_.store(stream, std::memory_order_release);
        }
        gpu::GPUModel *mainModel() const {
            return mainModel_.load(std::memory_order_acquire);
        }
        cudaStream_t mainStream() const {
            return mainStream_.load(std::memory_order_acquire);
        }

        /// @brief Queue one job on a peer card.  Pair with join(card).  The
        /// no-card forms target card 1 (the two-card expert split).
        void post(uint32_t card, const std::function<void()> &fn);
        void post(const std::function<void()> &fn) { post(1u, fn); }
        void join(uint32_t card);
        void join() { join(1u); }

        /// @brief Number of peer jobs joined successfully since process start.
        /// A forward snapshots this before its work and claims a two-card
        /// completion only when the count increased during that forward.
        uint64_t completedPeerJobs() const {
            return completedPeerJobs_.load(std::memory_order_acquire);
        }

        /// @brief Bind a model's thread pool on every peer worker so the
        /// card-0 and peer kernels use the same pool.
        void setPool(ThreadPool *pool) { pool_.store(pool); }

        /// @brief Per-card event used to order the device-to-device residual
        /// handoff between layer stages.  Card 0's event is created on the
        /// main device; each peer's event is created on its own device.
        cudaEvent_t event(uint32_t card) const;

        /// @brief True when every card can access every other card's memory
        /// and the per-card handoff events exist.  When false the layer split
        /// falls back to the host residual mirror.
        bool p2pAvailable() const { return p2p_.load(); }

    private:
        enum class State { Unknown,
                           Ready,
                           Disabled };

        struct Worker {
            uint32_t card = 0;
            std::mutex m;
            std::condition_variable cv;
            std::condition_variable doneCv;
            std::condition_variable readyCv;
            std::thread thread;
            std::function<void()> job;
            std::exception_ptr jobError;
            gpu::GPUModel *model = nullptr;
            cudaEvent_t event = nullptr;
            bool hasJob = false;
            bool done = false;
            bool ready = false;
            bool ok = false;
        };

        void workerLoop(Worker *worker, uint32_t card);
        void enablePeerAccess(uint32_t card, uint32_t cards);

        std::vector<std::unique_ptr<Worker>> workers_;
        std::atomic<ThreadPool *> pool_{nullptr};
        std::atomic<bool> p2p_{false};
        cudaEvent_t mainEvent_ = nullptr;
        std::atomic<gpu::GPUModel *> mainModel_{nullptr};
        std::atomic<cudaStream_t> mainStream_{nullptr};
        std::atomic<uint64_t> completedPeerJobs_{0};
        uint32_t cards_ = 1;
        State state_ = State::Unknown;
    };

    /// @brief True when the split is active.  TINYCODER_GPUS=0 (also unset or
    /// empty) auto-selects every detected card; N > 1 selects N cards; 1 keeps
    /// the single-card path.  A requested count above the detected count stays
    /// single-card.
    bool qwen4PeerEnabled();
    /// @brief Error-returning variant for an invalid TINYCODER_GPUS value.
    bool qwen4PeerEnabled(std::string *error);

    /// @brief Set the calling thread's qwen4 front GPUModel (each peer worker
    /// sets its own card's model; the main thread keeps the card-0 singleton).
    void qwen4SetGpuModel(gpu::GPUModel *model);

    /// @brief Contiguous [start, end) layer range owned by card `card` out of
    /// `cards` cards.  Layer nLayer-1 is the MTP head and is never in a range.
    /// Two cards preserve the established 22/18 split; other card counts
    /// distribute the trunk layers evenly and contiguously.
    std::pair<uint32_t, uint32_t> qwen4LayerRange(uint32_t card, uint32_t cards,
                                                  uint32_t nLayer);
}// namespace tinycoder

#endif// USE_CUDA
