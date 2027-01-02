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

// two_card_smoke.cpp -- prove that two devices can live in one process.
//
// The engine's CUDA stream, cuBLAS handle and init flag are `inline`
// variables in GPUComputeInternal.hpp, so every translation unit shares one
// instance.  They are also `thread_local`, because a stream belongs to the
// device the thread selected: a process-wide one would be driven from two
// cards at once and fail with an invalid argument on the second.
//
// One thread per visible device, each initialising the shared state and
// doing a 1 MiB pattern round-trip on its own stream.  It is the gate for
// the two-card work, not a benchmark.
//
// Build/run:
//   cmake --build build-release --target two_card_smoke -j 20
//   ./build-release/unit_tests/two_card_smoke

#include "GPUComputeInternal.hpp"

#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {
    constexpr size_t kBytes = size_t{1} << 20;// 1 MiB
    constexpr unsigned char kPattern = 0x5a;
    constexpr int kInitTimeoutSeconds = 30;

    struct DevResult {
        int device = -1;
        bool ok = false;
        cudaStream_t stream = nullptr;
        cublasHandle_t handle = nullptr;
        std::string error;
    };

    /// Everything a worker writes lives on the heap: the timeout path detaches
    /// a worker that still points at it, so stack storage would be a
    /// use-after-free on exactly the path the timeout makes safe.
    struct SmokeJob {
        std::promise<void> ready;
        DevResult first;
        DevResult second;
    };

    void runOne(int device, std::promise<void> *ready, DevResult *out) {
        out->device = device;
        // Release the controller on EVERY path.  The tool exists to report a
        // broken per-thread state, so a failed init must not hang the run: the
        // pre-fix version returned before signalling and waited forever.
        const auto release = [ready] {
            if (ready != nullptr) ready->set_value();
        };

        cudaError_t e = cudaSetDevice(device);
        if (e != cudaSuccess) {
            out->error = std::string("cudaSetDevice: ") + cudaGetErrorString(e);
            release();
            return;
        }
        if (!tinycoder::gpu::ensureCuda()) {
            out->error = "ensureCuda failed";
            release();
            return;
        }
        out->stream = tinycoder::gpu::g_stream;
        out->handle = tinycoder::gpu::g_cublas;
        release();

        void *dev = nullptr;
        e = cudaMalloc(&dev, kBytes);
        if (e != cudaSuccess) {
            out->error = std::string("cudaMalloc: ") + cudaGetErrorString(e);
            return;
        }
        e = cudaMemsetAsync(dev, kPattern, kBytes, out->stream);
        if (e != cudaSuccess) {
            out->error = std::string("cudaMemsetAsync: ") + cudaGetErrorString(e);
            cudaFree(dev);
            return;
        }
        e = cudaStreamSynchronize(out->stream);
        if (e != cudaSuccess) {
            out->error = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(e);
            cudaFree(dev);
            return;
        }
        std::vector<unsigned char> host(kBytes, 0);
        e = cudaMemcpy(host.data(), dev, kBytes, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            out->error = std::string("cudaMemcpy: ") + cudaGetErrorString(e);
            cudaFree(dev);
            return;
        }
        cudaFree(dev);
        for (unsigned char c: host) {
            if (c != kPattern) {
                out->error = "payload mismatch";
                return;
            }
        }
        out->ok = true;
    }

    /// A thread that never called ensureCuda must see no CUDA state, and
    /// GPUModel::upload must refuse that state by name: it is the boundary the
    /// two-card worker relies on, and a null stream would otherwise mean the
    /// legacy default stream (a cross-device ordering race, not a launch
    /// error).
    bool freshThreadIsRefused() {
        bool nullState = false;
        bool refused = false;
        std::string message;
        std::thread t([&] {
            nullState = tinycoder::gpu::g_stream == nullptr &&
                        tinycoder::gpu::g_cublas == nullptr;
            tinycoder::gpu::GPUModel model;
            tinycoder::gpu::ModelGeometry geom{};
            std::string err;
            refused = !model.upload({}, geom, nullptr, 0, 0, nullptr, 0, 0, err);
            message = err;
        });
        t.join();
        std::printf("fresh thread: g_stream=%s upload=%s (%s)\n",
                    nullState ? "null" : "NON-NULL",
                    refused ? "refused" : "ALLOWED", message.c_str());
        return nullState && refused &&
               message.find("no CUDA stream") != std::string::npos;
    }
}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    int devices = 0;
    const cudaError_t e = cudaGetDeviceCount(&devices);
    if (e != cudaSuccess || devices < 2) {
        std::printf("two-card smoke: need 2 visible GPUs, found %d%s%s\n", devices,
                    e == cudaSuccess ? "" : " (",
                    e == cudaSuccess ? "" : cudaGetErrorString(e));
        return 2;
    }

    // The promise and both results are heap-owned by a shared_ptr that every
    // worker holds: main may detach a wedged worker and return, and the worker
    // must still be able to set the promise / write its result into live
    // memory (a wedged one leaks the block by design).  get_future() runs
    // before the thread exists so the future can never miss a set_value().
    auto job = std::make_shared<SmokeJob>();
    std::future<void> init = job->ready.get_future();
    // Start device 0 first and wait until its init attempt has finished, so the
    // pre-change failure is deterministic: thread 1 then finds the init flag
    // already consumed and inherits thread 0's stream.  The wait is bounded:
    // a wedged init reports itself instead of hanging the gate.
    std::thread t0([job] { runOne(0, &job->ready, &job->first); });
    if (init.wait_for(std::chrono::seconds(kInitTimeoutSeconds)) !=
        std::future_status::ready) {
        std::printf("two-card smoke: FAIL (device 0 init did not finish in %d s)\n",
                    kInitTimeoutSeconds);
        t0.detach();
        job.reset();// the worker's reference keeps the block alive
        return 1;
    }
    std::thread t1([job] { runOne(1, nullptr, &job->second); });
    t0.join();
    t1.join();

    const bool fresh = freshThreadIsRefused();
    std::printf("device 0: stream=%p handle=%p %s%s\n",
                static_cast<void *>(job->first.stream),
                static_cast<void *>(job->first.handle),
                job->first.ok ? "ok" : "FAIL ",
                job->first.ok ? "" : job->first.error.c_str());
    std::printf("device 1: stream=%p handle=%p %s%s\n",
                static_cast<void *>(job->second.stream),
                static_cast<void *>(job->second.handle),
                job->second.ok ? "ok" : "FAIL ",
                job->second.ok ? "" : job->second.error.c_str());

    if (!job->first.ok || !job->second.ok) {
        std::printf("two-card smoke: FAIL (a device did not complete its round-trip)\n");
        return 1;
    }
    if (job->first.stream == job->second.stream) {
        std::printf("two-card smoke: FAIL (both devices share one stream)\n");
        return 1;
    }
    if (job->first.handle == job->second.handle) {
        std::printf("two-card smoke: FAIL (both devices share one cuBLAS handle)\n");
        return 1;
    }
    if (!fresh) {
        std::printf("two-card smoke: FAIL (an uninitialised thread was not refused)\n");
        return 1;
    }
    std::printf("two-card smoke: OK\n");
    return 0;
}
