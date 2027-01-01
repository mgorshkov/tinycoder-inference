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

// GpuSelfTest.cu -- one real kernel launch before the engine trusts the GPU.
//
// See GpuSelfTest.hpp for why.  The launch is deliberately trivial: its job is
// to force the driver to resolve the kernel's module (native SASS or PTX JIT)
// and to report the failure at upload time, with the device and build context
// attached, instead of letting the first forward discover it as an empty logits
// buffer.

#include "gpu/GpuSelfTest.hpp"

#include "gpu/GpuCaps.hpp"
#include "gpu/GpuFault.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace tinycoder::gpu {
    namespace {
        constexpr unsigned int kSelfTestExpected = 0x7E57C0DEu;

        __global__ void kGpuSelfTestKernel(unsigned int *out) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                *out = kSelfTestExpected;
            }
        }

#ifndef TINYCODER_CUDA_ARCHS
#define TINYCODER_CUDA_ARCHS "unknown"
#endif
        constexpr const char *kBuildArchs = TINYCODER_CUDA_ARCHS;

        std::string cudaVersionText(int v) {
            if (v <= 0) return "unknown";
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d.%d", v / 1000, (v % 1000) / 10);
            return buf;
        }

        std::string deviceArch(int major, int minor) {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "%d%d", major, minor);
            return buf;
        }

        // Highest architecture in the comma-separated build list ("75,80,86"
        // -> 86).  0 when the list is unknown (a hand-written nvcc build).
        int highestBuildArch() {
            int best = 0;
            const char *p = kBuildArchs;
            while (*p != '\0') {
                char *end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (end == p) break;
                if (v > best) best = static_cast<int>(v);
                p = end;
                while (*p == ',' || *p == ';' || *p == ' ') ++p;
            }
            return best;
        }

        struct SelfTestResult {
            bool ok = true;
            std::string err;
        };

        SelfTestResult runSelfTest() {
            SelfTestResult r;

            int dev = 0;
            const cudaError_t devErr = cudaGetDevice(&dev);
            cudaDeviceProp props{};
            const bool haveProps = devErr == cudaSuccess &&
                                   cudaGetDeviceProperties(&props, dev) ==
                                           cudaSuccess;

            int driverVer = 0, runtimeVer = 0;
            (void) cudaDriverGetVersion(&driverVer);
            (void) cudaRuntimeGetVersion(&runtimeVer);

            // Clear anything a previous probe left in the last-error slot so
            // the value below belongs to this launch.
            (void) cudaGetLastError();

            unsigned int *dOut = nullptr;
            cudaError_t e = cudaMalloc(&dOut, sizeof(unsigned int));
            if (e == cudaSuccess) {
                kGpuSelfTestKernel<<<1, 32>>>(dOut);
                // A launch with no image for the device (209) or a rejected PTX
                // JIT (222) is reported by cudaGetLastError, NOT by the
                // following synchronize -- the synchronize succeeds because the
                // launch never entered the stream.  Read the launch error first
                // so the diagnostic names the real cause.
                e = cudaGetLastError();
                if (e == cudaSuccess) e = cudaDeviceSynchronize();
                unsigned int got = 0;
                if (e == cudaSuccess) {
                    e = cudaMemcpy(&got, dOut, sizeof(got),
                                   cudaMemcpyDeviceToHost);
                }
                if (e == cudaSuccess && got != kSelfTestExpected) {
                    r.ok = false;
                    char buf[320];
                    std::snprintf(buf, sizeof(buf),
                                  "[gpu] CUDA kernel self-test FAILED: a kernel "
                                  "launched but wrote 0x%08x instead of "
                                  "0x%08x\n",
                                  got, kSelfTestExpected);
                    r.err = buf;
                    cudaFree(dOut);
                    latchCudaFault("kernel self-test (wrong result)",
                                   cudaErrorLaunchFailure);
                    return r;
                }
                cudaFree(dOut);
            }
            if (e == cudaSuccess) return r;

            r.ok = false;
            char head[512];
            std::snprintf(head, sizeof(head),
                          "[gpu] CUDA kernel self-test FAILED: %s (%d)\n",
                          cudaGetErrorString(e), static_cast<int>(e));
            r.err = head;
            if (haveProps) {
                char line[512];
                std::snprintf(line, sizeof(line),
                              "[gpu]   device  : %s (sm_%s)\n"
                              "[gpu]   driver  : CUDA %s; runtime this binary "
                              "was built with: CUDA %s\n"
                              "[gpu]   kernels : this binary carries "
                              "sm_%s\n",
                              props.name,
                              deviceArch(props.major, props.minor).c_str(),
                              cudaVersionText(driverVer).c_str(),
                              cudaVersionText(runtimeVer).c_str(), kBuildArchs);
                r.err += line;
            } else {
                char line[256];
                std::snprintf(line, sizeof(line),
                              "[gpu]   driver  : CUDA %s; runtime this binary "
                              "was built with: CUDA %s\n"
                              "[gpu]   kernels : this binary carries "
                              "sm_%s\n",
                              cudaVersionText(driverVer).c_str(),
                              cudaVersionText(runtimeVer).c_str(), kBuildArchs);
                r.err += line;
            }

            if (e == cudaErrorNoKernelImageForDevice ||
                e == cudaErrorInvalidDeviceFunction ||
                e == cudaErrorUnsupportedPtxVersion ||
                e == cudaErrorSymbolNotFound) {
                const int devCC = haveProps ? props.major * 10 + props.minor : 0;
                const int buildMax = highestBuildArch();
                if (devCC != 0 && buildMax != 0 && devCC < buildMax) {
                    r.err +=
                            "[gpu]   this binary carries code for a NEWER GPU "
                            "than this device; PTX compatibility never runs "
                            "backwards, so no kernel here can execute.\n";
                } else {
                    r.err +=
                            "[gpu]   this device is not covered by the kernel "
                            "images in this binary, and the driver could not "
                            "or would not JIT the embedded PTX.\n";
                }
                if (haveProps) {
                    // Name the toolkit this device actually needs.  The old
                    // line said "sm_120 needs CUDA >= 12.8" on every device,
                    // so an sm_89 card was told to install 12.8 for nothing and
                    // an sm_100 card was told nothing useful at all.
                    const int devCc = props.major * 100 + props.minor * 10;
                    const char *minToolkit =
                            tinycoder::gpu::tcArchMinToolkit(devCc);
                    const std::string need =
                            (minToolkit != nullptr && minToolkit[0] != '\0')
                                    ? std::string("this target needs CUDA >= ") +
                                              minToolkit
                                    : std::string("no documented toolkit floor");
                    char line[512];
                    std::snprintf(
                            line, sizeof(line),
                            "[gpu]   rebuild for this device: "
                            "./scripts/build.sh --arch %s "
                            "(-DCMAKE_CUDA_ARCHITECTURES=%s); %s\n",
                            deviceArch(props.major, props.minor).c_str(),
                            deviceArch(props.major, props.minor).c_str(),
                            need.c_str());
                    r.err += line;
                }
                r.err +=
                        "[gpu]   if the toolkit used for this build is newer "
                        "than the driver, update the driver (on WSL the Windows "
                        "driver provides CUDA) or rebuild with the toolkit the "
                        "driver supports\n";
            } else if (driverVer > 0 && runtimeVer > 0 &&
                       driverVer < runtimeVer) {
                r.err +=
                        "[gpu]   the driver is older than the CUDA runtime this "
                        "binary was built against, which is the usual cause of "
                        "a rejected PTX kernel\n";
            }
            r.err +=
                    "[gpu]   the GPU path is disabled for this run; the engine "
                    "will use the CPU (pass --gpu to make this fatal)\n";

            latchCudaFault("kernel self-test", e);
            return r;
        }
    }// namespace

    bool gpuKernelSelfTest(std::string &err) {
        // One attempt per process: the binary and the device cannot change
        // between uploads, and a repeated failing launch only adds noise.
        static const SelfTestResult result = runSelfTest();
        err = result.err;
        return result.ok;
    }

}// namespace tinycoder::gpu
