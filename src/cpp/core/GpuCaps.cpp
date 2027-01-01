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

// GpuCaps.cpp -- the one place that asks the driver what card this is.
//
// See GpuCaps.hpp for why.  The device-derived fields are read once and cached;
// TINYCODER_FAKE_CC replaces the compute capability (and therefore the static
// limits) while leaving the device fields real, which is what makes the routing
// matrix for A100/H100/B200 testable on the 2080 Ti this repo is developed on.

#include "gpu/GpuCaps.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>

#ifdef USE_CUDA
#include <cuda_runtime.h>

#include <cstring>
#endif

namespace tinycoder::gpu {
    namespace {
        struct Holder {
            GpuCaps caps;
            bool inited = false;
            std::mutex mutex;
        };

        Holder &holder() {
            static Holder h;
            return h;
        }

        /// Positive override, or -1 for "ask the device".  "0" and garbage both
        /// mean "ask the device": an accidental 0 must not turn into a card
        /// with no shared memory.  A value with no table row (86 rather than
        /// 860, the natural spelling of a build target) is refused for the same
        /// reason: it would silently fall back to the P100 row and disable the
        /// int8 paths.
        int fakeCc() {
            const char *e = std::getenv("TINYCODER_FAKE_CC");
            if (e == nullptr || e[0] == '\0') return -1;
            const int v = std::atoi(e);
            if (v <= 0) return -1;
            if (!gpuCapsForCc(v).valid) {
                std::fprintf(stderr,
                             "[gpu] TINYCODER_FAKE_CC=%d is not a compute capability "
                             "this table knows (write 750, 860, 900, 1000, ...); "
                             "ignored\n",
                             v);
                return -1;
            }
            return v;
        }

        GpuCaps probe() {
            GpuCaps c;
#ifdef USE_CUDA
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) return c;
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                       dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                       dev) != cudaSuccess) {
                return c;
            }
            // Encoding: major*100 + minor*10, i.e. 7.5 -> 750, 8.6 -> 860,
            // 10.0 -> 1000, 12.1 -> 1210.  The old `Int8Ctx` used
            // major*100 + minor (806 for sm_86), which is why this is stated
            // once, here, and every caller reads this record.
            c = gpuCapsForCc(major * 100 + minor * 10);
            int v = 0;
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) ==
                        cudaSuccess &&
                v > 0) {
                c.smCount = v;
            }
            // Prefer the device's own numbers over the table: the table exists
            // for archs that are not in the box, and a driver that disagrees
            // with it is describing the real part.
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                       dev) == cudaSuccess &&
                v > 0) {
                c.smemOptinPerBlock = v;
            }
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor,
                                       dev) == cudaSuccess &&
                v > 0) {
                c.smemPerSm = v;
            }
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxThreadsPerMultiProcessor, dev) ==
                        cudaSuccess &&
                v > 0) {
                c.threadsPerSm = v;
                c.warpsPerSm = v / 32;
            }
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxBlocksPerMultiprocessor, dev) ==
                        cudaSuccess &&
                v > 0) {
                c.blocksPerSmMax = v;
            }
            if (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) == cudaSuccess) {
                c.integrated = v != 0;
            }
            // There is no cudaDevAttr for "this is a MIG instance"; the device
            // name carries it ("NVIDIA A100-SXM4-40GB MIG 1g.5gb"), and the SM
            // count is already the slice's, so the name is the only signal the
            // budget code needs.
            cudaDeviceProp props{};
            if (cudaGetDeviceProperties(&props, dev) == cudaSuccess) {
                c.mig = std::strstr(props.name, "MIG") != nullptr;
            }
#endif
            return c;
        }
    }// namespace

    const GpuCaps &gpuCaps() noexcept {
        Holder &h = holder();
        std::lock_guard<std::mutex> guard(h.mutex);
        if (!h.inited) {
            h.caps = probe();
            const int fake = fakeCc();
            if (fake > 0) {
                const GpuCaps overridden = h.caps;
                h.caps = gpuCapsForCc(fake);
                h.caps.smCount = overridden.smCount;
                h.caps.integrated = overridden.integrated;
                h.caps.mig = overridden.mig;
                // Announced, not silent: a benchmark that describes a card that
                // is not in the box is the number nobody re-checks.
                std::fprintf(stderr,
                             "[gpu] TINYCODER_FAKE_CC=%d: dispatch sees sm_%d.%d "
                             "limits; the device is sm_%d.%d with %d SMs. Release "
                             "numbers from this run are NOT for this card.\n",
                             fake, fake / 100, (fake % 100) / 10,
                             overridden.cc / 100, (overridden.cc % 100) / 10,
                             overridden.smCount);
            }
            h.inited = true;
        }
        return h.caps;
    }

    void resetGpuCapsForTest() noexcept {
        Holder &h = holder();
        std::lock_guard<std::mutex> guard(h.mutex);
        h.inited = false;
    }

}// namespace tinycoder::gpu
