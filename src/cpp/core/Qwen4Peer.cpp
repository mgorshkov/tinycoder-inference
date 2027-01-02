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

#include "Qwen4Peer.hpp"
#include "ThreadPool.hpp"

#ifdef USE_CUDA

#include <cerrno>
#include <cstdlib>
#include <limits>

namespace tinycoder {
    Qwen4CardRequest qwen4ParseCardRequest(const char *value) {
        if (value == nullptr || value[0] == '\0') return {true, 0u};
        for (const char *p = value; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') return {false, 0u};
        }
        errno = 0;
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (errno != 0 || end == value || *end != '\0' ||
            parsed > std::numeric_limits<uint32_t>::max()) {
            return {false, 0u};
        }
        return {true, static_cast<uint32_t>(parsed)};
    }

    Qwen4CardPlan qwen4ResolveCardPlan(const Qwen4CardRequest &request,
                                       uint32_t devices) {
        Qwen4CardPlan plan;
        if (!request.valid || request.cards == 1u) return plan;
        if (request.cards == 0u) {
            if (devices > 1u) {
                plan.usePeers = true;
                plan.cards = devices;
            }
            return plan;
        }
        if (devices < request.cards) {
            plan.insufficient = true;
            return plan;
        }
        plan.usePeers = true;
        plan.cards = request.cards;
        return plan;
    }

    void Qwen4Peer::enablePeerAccess(uint32_t card, uint32_t cards) {
        for (uint32_t other = 0u; other < cards; ++other) {
            if (other == card) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, static_cast<int>(card),
                                        static_cast<int>(other)) !=
                        cudaSuccess ||
                can == 0) {
                p2p_.store(false);
                continue;
            }
            cudaError_t e = cudaDeviceEnablePeerAccess(
                    static_cast<int>(other), 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                e = cudaSuccess;
            }
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                p2p_.store(false);
            }
        }
    }

    cudaEvent_t Qwen4Peer::event(uint32_t card) const {
        if (card == 0u) return mainEvent_;
        if (card > workers_.size()) return nullptr;
        return workers_[card - 1u]->event;
    }

    Qwen4SplitPolicy qwen4ResolveSplitPolicy(bool peerReady, uint32_t cards,
                                             const char *layerSplitEnv,
                                             const char *expertSplitEnv) {
        Qwen4SplitPolicy policy;
        if (!peerReady || cards <= 1u) return policy;
        if (cards > 2u) {
            policy.layerSplit = true;
            return policy;
        }
        const bool expertRequested =
                (expertSplitEnv != nullptr && expertSplitEnv[0] == '1' &&
                 expertSplitEnv[1] == '\0') ||
                (layerSplitEnv != nullptr && layerSplitEnv[0] == '0' &&
                 layerSplitEnv[1] == '\0');
        const bool layerRequested =
                layerSplitEnv != nullptr && layerSplitEnv[0] == '1' &&
                layerSplitEnv[1] == '\0';
        policy.expertSplit = expertRequested;
        policy.layerSplit = layerRequested ? true : !expertRequested;
        return policy;
    }

    bool Qwen4Peer::enabled(std::string *error) {
        if (state_ != State::Unknown) return state_ == State::Ready;
        state_ = State::Disabled;
        const char *gpuEnv = std::getenv("TINYCODER_GPUS");
        const Qwen4CardRequest request = qwen4ParseCardRequest(gpuEnv);
        if (!request.valid) {
            const std::string message =
                    std::string("[qwen4] ep: TINYCODER_GPUS=") +
                    (gpuEnv != nullptr ? gpuEnv : "") +
                    " is invalid (expected 0 for all cards, 1, or N); "
                    "refusing to guess";
            std::fprintf(stderr, "%s\n", message.c_str());
            if (error) *error = message;
            // No worker was started and no state changed, so allow a corrected
            // environment to retry instead of latching the invalid value.
            state_ = State::Unknown;
            return false;
        }
        if (request.cards == 1u) return false;
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 0) {
            devices = 0;
        }
        const Qwen4CardPlan plan =
                qwen4ResolveCardPlan(request, static_cast<uint32_t>(devices));
        if (!plan.usePeers) {
            if (plan.insufficient) {
                std::fprintf(stderr,
                             "[qwen4] ep: TINYCODER_GPUS=%u needs %u devices, "
                             "found %d; staying single-card\n",
                             request.cards, request.cards, devices);
            }
            return false;
        }
        const uint32_t requested = plan.cards;
        p2p_.store(true);
        cards_ = requested;
        workers_.reserve(static_cast<size_t>(requested - 1u));
        for (uint32_t card = 1u; card < requested; ++card) {
            auto worker = std::make_unique<Worker>();
            worker->card = card;
            workers_.push_back(std::move(worker));
        }
        for (auto &worker: workers_) {
            Worker *w = worker.get();
            w->thread = std::thread([this, w] { workerLoop(w, w->card); });
        }
        bool allOk = true;
        for (auto &worker: workers_) {
            std::unique_lock<std::mutex> lk(worker->m);
            worker->readyCv.wait(lk, [&] { return worker->ready; });
            if (!worker->ok) allOk = false;
        }
        if (!allOk) {
            const std::string message =
                    "[qwen4] ep: a peer card could not be initialised; "
                    "staying single-card";
            std::fprintf(stderr, "%s\n", message.c_str());
            if (error) *error = message;
            cards_ = 1u;
            p2p_.store(false);
            return false;
        }
        if (cudaSetDevice(0) == cudaSuccess) {
            enablePeerAccess(0u, requested);
        } else {
            p2p_.store(false);
        }
        if (cudaEventCreateWithFlags(&mainEvent_, cudaEventDisableTiming) !=
            cudaSuccess) {
            mainEvent_ = nullptr;
            p2p_.store(false);
        }
        if (p2p_.load()) {
            std::fprintf(stderr,
                         "[qwen4] ep: P2P residual handoff enabled\n");
        } else {
            std::fprintf(stderr,
                         "[qwen4] ep: P2P unavailable, using the host residual "
                         "mirror\n");
        }
        cards_ = static_cast<uint32_t>(requested);
        state_ = State::Ready;
        std::fprintf(stderr,
                     "[qwen4] ep: %u-card split active (card 0 = device 0, "
                     "cards 1..%u = devices 1..%u)\n",
                     cards_, cards_ - 1u, cards_ - 1u);
        return true;
    }

    gpu::GPUModel *Qwen4Peer::model(uint32_t card) {
        if (card == 0u || card > workers_.size()) return nullptr;
        return workers_[card - 1u]->model;
    }

    void Qwen4Peer::post(uint32_t card, const std::function<void()> &fn) {
        if (card == 0u || card > workers_.size()) {
            std::fprintf(stderr,
                         "[qwen4] ep: post() for invalid card %u (%zu peers)\n",
                         card, workers_.size());
            std::abort();
        }
        Worker &w = *workers_[card - 1u];
        {
            std::lock_guard<std::mutex> lk(w.m);
            if (w.hasJob || w.done) {
                std::fprintf(stderr,
                             "[qwen4] ep: post() with a job in flight on card %u\n",
                             card);
                std::abort();
            }
            w.job = fn;
            w.hasJob = true;
            w.done = false;
        }
        w.cv.notify_all();
    }

    void Qwen4Peer::join(uint32_t card) {
        if (card == 0u || card > workers_.size()) {
            std::fprintf(stderr,
                         "[qwen4] ep: join() for invalid card %u (%zu peers)\n",
                         card, workers_.size());
            std::abort();
        }
        Worker &w = *workers_[card - 1u];
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(w.m);
            w.doneCv.wait(lk, [&] { return w.done; });
            err = w.jobError;
            w.jobError = nullptr;
            w.done = false;
        }
        if (err != nullptr) std::rethrow_exception(err);
        completedPeerJobs_.fetch_add(1, std::memory_order_acq_rel);
    }

    namespace {
        thread_local uint32_t gQwen4CurrentCard = 0;
    }

    uint32_t Qwen4Peer::currentCard() { return gQwen4CurrentCard; }

    void Qwen4Peer::workerLoop(Worker *worker, uint32_t card) {
        gQwen4CurrentCard = card;
        bool ok = cudaSetDevice(static_cast<int>(card)) == cudaSuccess;
        if (ok) ok = gpu::ensureThreadCuda();
        gpu::GPUModel *model = ok ? new gpu::GPUModel() : nullptr;
        if (ok) qwen4SetGpuModel(model);
        if (ok) {
            enablePeerAccess(card, cards_);
            if (cudaEventCreateWithFlags(&worker->event,
                                         cudaEventDisableTiming) !=
                cudaSuccess) {
                worker->event = nullptr;
                p2p_.store(false);
            }
        }
        {
            std::lock_guard<std::mutex> lk(worker->m);
            worker->model = model;
            worker->ok = ok;
            worker->ready = true;
        }
        worker->readyCv.notify_all();
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(worker->m);
                worker->cv.wait(lk, [&] { return worker->hasJob; });
                fn = std::move(worker->job);
                worker->hasJob = false;
            }
            std::exception_ptr err;
            ThreadPoolBinding poolBinding(pool_.load());
            try {
                fn();
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(worker->m);
                worker->jobError = err;
                worker->done = true;
            }
            worker->doneCv.notify_all();
        }
    }

    bool Qwen4Peer::enabled() {
        return enabled(nullptr);
    }

    bool qwen4PeerEnabled() {
        return Qwen4Peer::instance().enabled();
    }

    bool qwen4PeerEnabled(std::string *error) {
        return Qwen4Peer::instance().enabled(error);
    }

    std::pair<uint32_t, uint32_t> qwen4LayerRange(uint32_t card, uint32_t cards,
                                                  uint32_t nLayer) {
        const uint32_t total = nLayer > 1u ? nLayer - 1u : 0u;
        if (card >= cards) return {total, total};
        if (cards <= 1u) return card == 0u ? std::pair<uint32_t, uint32_t>{0u, total}
                                           : std::pair<uint32_t, uint32_t>{total, total};
        if (cards == 2u && total > 22u) {
            if (card == 0u) return {0u, 22u};
            return {22u, total};
        }
        if (cards > total) {
            return {card < total ? card : total,
                    card < total ? card + 1u : total};
        }
        const uint32_t start = card * total / cards;
        const uint32_t end = (card + 1u) * total / cards;
        return {start, end};
    }
}// namespace tinycoder

#endif// USE_CUDA
