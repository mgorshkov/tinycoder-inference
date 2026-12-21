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

#pragma once

#ifdef USE_CUDA

#include <cuda_runtime.h>

#include "GPUCompute.hpp"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

namespace tinycoder {
    class ThreadPool;

    class Qwen4Peer {
    public:
        static Qwen4Peer &instance() {
            static Qwen4Peer *peer = new Qwen4Peer();
            return *peer;
        }

        /// @brief True when the split is requested and both cards exist.
        bool enabled();

        gpu::GPUModel *model() { return peer_; }

        /// @brief Queue one job on card 1.  Pair with join(), and run
        ///        card 0's half between the two so the cards overlap.
        void post(const std::function<void()> &fn);

        /// @brief Wait for the posted job.  A throw in the job is
        ///        re-thrown here, after completion has been signalled, so
        ///        the caller never blocks on a failed job.
        void join();

        /// @brief Bind a model's thread pool on the peer worker so the
        ///        card-1 kernels run on the same pool as card 0.
        void setPool(ThreadPool *pool) { pool_.store(pool); }

    private:
        enum class State { Unknown,
                           Ready,
                           Disabled };

        void workerLoop();

        std::mutex m_;
        std::condition_variable cv_;
        std::condition_variable readyCv_;
        std::condition_variable doneCv_;
        std::thread worker_;
        std::function<void()> job_;
        std::exception_ptr jobError_;
        gpu::GPUModel *peer_ = nullptr;
        bool hasJob_ = false;
        bool done_ = false;
        bool ready_ = false;
        bool peerOk_ = false;
        State state_ = State::Unknown;
        std::atomic<ThreadPool *> pool_{nullptr};
    };

    /// @brief True when the expert split is requested (TINYCODER_GPUS=2) and
    ///        both cards are present.
    bool qwen4PeerEnabled();

    /// @brief Set the calling thread's qwen4 front GPUModel (the peer worker
    /// sets its own card-1 model; the main thread keeps the card-0 singleton).
    void qwen4SetGpuModel(gpu::GPUModel *model);
}// namespace tinycoder

#endif// USE_CUDA
