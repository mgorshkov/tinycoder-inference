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

// GpuFault.hpp -- process-wide latch for a dead CUDA compute path.
//
// Why this exists (issue #16): a kernel launch that fails because the binary
// has no code for the device (cudaErrorNoKernelImageForDevice) or because the
// driver rejected the embedded PTX (cudaErrorUnsupportedPtxVersion) is only a
// return code.  Call sites that check it take their fallback and clear the
// error; the forward still returned "true", the logits buffer kept whatever
// the previous token left there, and tinycoder_bench reported 2,922 tok/s on a
// 5.9 GB model on a 2080 Ti (1.7 TB/s implied against a 0.616 TB/s roof -- the
// run had executed no kernel at all).
//
// Two rules fix that:
//   1. Every site that sees a fatal launch error records it here (first one
//      wins) instead of only returning false.
//   2. A forward checks this latch before reporting success, so a dead GPU
//      path turns into a CPU fallback with a diagnostic instead of a number.
//
// Only *fatal* errors are latched.  cudaErrorMemoryAllocation is deliberately
// absent: several call sites handle a failed cudaMalloc by falling back to a
// smaller allocation or to the CPU, and that is not a dead device.  Handled
// allocation errors also sit in the runtime's last-error slot until someone
// reads it, so treating them as faults would abort healthy runs.

#pragma once

#if defined(USE_CUDA)

#include <cuda_runtime.h>

#include <mutex>
#include <string>

namespace tinycoder::gpu {

    struct CudaFaultState {
        cudaError_t code = cudaSuccess;
        const char *site = nullptr;
        unsigned long count = 0;
    };

    inline CudaFaultState &cudaFaultState() {
        static CudaFaultState s;
        return s;
    }

    inline std::mutex &cudaFaultMutex() {
        static std::mutex m;
        return m;
    }

    // True when the error means a launch did not run, or the device is gone.
    inline bool isFatalCudaError(cudaError_t e) {
        switch (e) {
            case cudaErrorInvalidDeviceFunction: // 98  no image for this device
            case cudaErrorNoKernelImageForDevice:// 209 no image for this device
            case cudaErrorUnsupportedPtxVersion: // 222 driver rejected the PTX
            // 500: "named symbol not found".  A device-linked fatbin (-rdc=true)
            // reports a missing image for the device this way rather than as 209;
            // it is how the arch-mismatch reproduction failed on the 2080 Ti.
            case cudaErrorSymbolNotFound:
            case cudaErrorInvalidConfiguration:// 9   launch shape cannot run
            case cudaErrorLaunchFailure:       // 719 kernel aborted
            case cudaErrorIllegalAddress:      // 700 fault while executing
            case cudaErrorDevicesUnavailable:  // 46
            case cudaErrorNoDevice:            // 100
            case cudaErrorInvalidDevice:       // 101
            case cudaErrorInitializationError: // 3
            case cudaErrorInsufficientDriver:  // 35
            case cudaErrorSystemNotReady:      // 47
            case cudaErrorSystemDriverMismatch:// 803
                return true;
            default:
                return false;
        }
    }

    inline void latchCudaFault(const char *site, cudaError_t e) {
        if (!isFatalCudaError(e)) return;
        std::lock_guard<std::mutex> lk(cudaFaultMutex());
        CudaFaultState &s = cudaFaultState();
        if (s.code == cudaSuccess) {
            s.code = e;
            s.site = site;
        }
        ++s.count;
    }

    // cudaGetLastError() + latch in one call, for launch sites that already test
    // their return value.  The return value keeps the caller's fallback behaviour;
    // the latch makes the fault survive that fallback.
    inline cudaError_t checkCudaLaunch(const char *site) {
        const cudaError_t e = cudaGetLastError();
        latchCudaFault(site, e);
        return e;
    }

    inline bool cudaFaulted() {
        std::lock_guard<std::mutex> lk(cudaFaultMutex());
        return cudaFaultState().code != cudaSuccess;
    }

    inline void clearCudaFault() {
        std::lock_guard<std::mutex> lk(cudaFaultMutex());
        cudaFaultState() = CudaFaultState{};
    }

    inline std::string cudaFaultText() {
        std::lock_guard<std::mutex> lk(cudaFaultMutex());
        const CudaFaultState &s = cudaFaultState();
        if (s.code == cudaSuccess) return {};
        std::string text = "CUDA compute fault at ";
        text += (s.site != nullptr) ? s.site : "unknown site";
        text += ": ";
        text += cudaGetErrorString(s.code);
        text += " (";
        text += std::to_string(static_cast<int>(s.code));
        text += ")";
        if (s.count > 1) {
            text += "; ";
            text += std::to_string(s.count);
            text += " fatal launch error(s) this run";
        }
        return text;
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
