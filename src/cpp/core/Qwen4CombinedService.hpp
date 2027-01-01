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

#include <condition_variable>
#include <cuda_runtime.h>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

/*
 * TinyCoder -- qwen4exp combined layer+expert split, card-0 low-expert service
 *
 * Card 1's layers run on card 1's worker, whose layer-split handoff leaves
 * card 0's main thread waiting.  For the combined split card 0 computes the
 * low expert half of those layers.  The card-1 worker posts the activation
 * and the device router ids/weights to card 0, and card 0's main thread
 * groups and runs the low half while the worker runs the high half.
 */
struct Q4CombinedCard0Service {
    std::mutex m;
    std::condition_variable cv;
    std::function<void()> job;
    bool hasJob = false;
    bool done = false;
    bool finished = false;
    std::exception_ptr error;
    std::string errorText;
    int32_t *idsDev = nullptr;
    float *wgtDev = nullptr;
    float *mixDev = nullptr;
    uint64_t idsBytes = 0;
    uint64_t wgtBytes = 0;
    uint64_t mixBytes = 0;
    std::vector<float> lowAcc;
    // Token decode low-expert request: the worker copies the activation and
    // the split router ids/weights to card 0's main thread.
    std::vector<float> tokenX;
    std::vector<uint32_t> tokenIds;
    std::vector<float> tokenWgt;

    Q4CombinedCard0Service() = default;
    Q4CombinedCard0Service(const Q4CombinedCard0Service &) = delete;
    Q4CombinedCard0Service &operator=(const Q4CombinedCard0Service &) = delete;
    ~Q4CombinedCard0Service() {
        if (idsDev != nullptr) cudaFree(idsDev);
        if (wgtDev != nullptr) cudaFree(wgtDev);
        if (mixDev != nullptr) cudaFree(mixDev);
    }
};

// Marks the card-1 layer-range job finished, on every exit path, so the card-0
// service loop can stop waiting for requests and join the worker.
struct Q4CombinedServiceFinish {
    Q4CombinedCard0Service *service = nullptr;

    ~Q4CombinedServiceFinish() {
        if (service == nullptr) return;
        {
            std::lock_guard<std::mutex> lk(service->m);
            service->finished = true;
        }
        service->cv.notify_all();
    }
};

// Runs the card-1 worker's low-expert requests on card 0 until the worker's
// layer-range job marks the service finished.
inline void q4ServeCombinedCard0(Q4CombinedCard0Service &svc) {
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> lk(svc.m);
            svc.cv.wait(lk, [&] { return svc.hasJob || svc.finished; });
            if (!svc.hasJob && svc.finished) break;
            job = std::move(svc.job);
            svc.hasJob = false;
        }
        svc.errorText.clear();
        try {
            job();
        } catch (const std::exception &ex) {
            svc.errorText = ex.what();
        } catch (...) {
            svc.errorText = "combined split: unknown card-0 service error";
        }
        {
            std::lock_guard<std::mutex> lk(svc.m);
            svc.done = true;
        }
        svc.cv.notify_all();
    }
}

#endif// USE_CUDA
