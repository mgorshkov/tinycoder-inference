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

#include "Qwen4Peer.hpp"
#include "ThreadPool.hpp"

#ifdef USE_CUDA

namespace tinycoder {
    bool Qwen4Peer::enabled() {
        if (state_ != State::Unknown) return state_ == State::Ready;
        state_ = State::Disabled;
        const char *e = std::getenv("TINYCODER_GPUS");
        // Only the exact strings "1" and "2" are meaningful.  A typo
        // (or a value another layer of the stack meant for something
        // else) must not silently select a card count, so anything else
        // is refused here rather than guessed at.
        if (e == nullptr || e[0] == '\0' ||
            (e[0] == '1' && e[1] == '\0')) {
            return false;
        }
        if (!(e[0] == '2' && e[1] == '\0')) {
            std::fprintf(stderr,
                         "[qwen4] ep: TINYCODER_GPUS=%s is invalid "
                         "(accepted: 1, 2); refusing to guess\n",
                         e);
            std::exit(2);
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
            std::fprintf(stderr,
                         "[qwen4] ep: TINYCODER_GPUS=2 needs two devices, "
                         "found %d; staying single-card\n",
                         devices);
            return false;
        }
        {
            std::unique_lock<std::mutex> lk(m_);
            worker_ = std::thread([this] { workerLoop(); });
            readyCv_.wait(lk, [this] { return ready_; });
        }
        if (!peerOk_) {
            std::fprintf(stderr,
                         "[qwen4] ep: card 1 could not be initialised; "
                         "staying single-card\n");
            return false;
        }
        state_ = State::Ready;
        std::fprintf(stderr,
                     "[qwen4] ep: expert split active on 2 devices "
                     "(card 1 = device 1)\n");
        return true;
    }

    void Qwen4Peer::post(const std::function<void()> &fn) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (hasJob_ || done_) {
                // The caller pairs post()/join(); a second job while
                // one is in flight would overwrite its slot.
                std::fprintf(stderr,
                             "[qwen4] ep: post() with a job in flight\n");
                std::abort();
            }
            job_ = fn;
            hasJob_ = true;
            done_ = false;
        }
        cv_.notify_all();
    }

    void Qwen4Peer::join() {
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(m_);
            doneCv_.wait(lk, [this] { return done_; });
            err = jobError_;
            jobError_ = nullptr;
            done_ = false;
        }
        if (err != nullptr) std::rethrow_exception(err);
    }

    void Qwen4Peer::workerLoop() {
        bool ok = cudaSetDevice(1) == cudaSuccess;
        // Each thread creates the stream and handle for the device it
        // selected; without this the GPUModel calls would see a null
        // stream (the legacy default stream, which crosses devices).
        if (ok) ok = gpu::ensureThreadCuda();
        gpu::GPUModel *model = ok ? new gpu::GPUModel() : nullptr;
        if (ok) qwen4SetGpuModel(model);
        {
            std::lock_guard<std::mutex> lk(m_);
            peer_ = model;
            peerOk_ = ok;
            ready_ = true;
        }
        readyCv_.notify_all();
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this] { return hasJob_; });
                fn = std::move(job_);
                hasJob_ = false;
            }
            // A throw in the job must still signal completion, or the
            // caller waits forever; carry it to join() instead.
            std::exception_ptr err;
            ThreadPoolBinding poolBinding(pool_.load());
            try {
                fn();
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                jobError_ = err;
                done_ = true;
            }
            doneCv_.notify_all();
        }
    }

    bool qwen4PeerEnabled() { return Qwen4Peer::instance().enabled(); }
}// namespace tinycoder

#endif// USE_CUDA
