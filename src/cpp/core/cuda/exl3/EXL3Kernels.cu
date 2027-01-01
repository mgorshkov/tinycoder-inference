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

// EXL3 trellis decode + reconstruct + GEMV kernels (Turing / Ampere / Ada /
// Hopper / Blackwell; the reference target is the sm_75 RTX 2080 Ti, and the
// same code runs on 3090/4090 and newer GPUs via forward-compatible PTX).
// See include/EXL3Kernels.hpp for the design overview.  The kernel layer is
// deliberately kept off the Model (it includes only cuda_runtime,
// EXL3Kernels.hpp and GpuCaps.hpp) so it can be built and parity-tested
// against EXL3Codec.
//
// File layout, split at the 2,000-line rule.  The kernels live in the nine
// EXL3*.cuh fragments next to this file; this .cu keeps the upload, query and
// launch API and includes each fragment from inside its anonymous namespace, so
// the fragments open and close no namespace of their own and are not compiled
// standalone.  Everything stays in this one translation unit on purpose: the
// fragments share the __constant__ table c_perm, and an extern __constant__
// that crosses a translation-unit boundary without relocatable device code
// links and launches but reads back the wrong data.  A multi-TU split is a
// correctness change, not a file-layout change.

#include "EXL3Kernels.hpp"
#include "gpu/GpuCaps.hpp"

#ifdef USE_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace tinycoder::exl3gpu {

    namespace {

#include "EXL3Common.cuh"
#include "EXL3TileDecode.cuh"
#include "EXL3FusedGemm.cuh"
#include "EXL3Materialise.cuh"
    }// namespace

    bool available() { return initOnce(); }

    int64_t uploadLinear(const Exl3HostLinear &lin, std::string &err) {
        if (!initOnce()) {
            err = g_initErr;
            return -1;
        }
        if (lin.k == 0 || lin.n == 0 || (lin.k % 128u) != 0 || (lin.n % 128u) != 0) {
            err = "EXL3 linear dims must be nonzero multiples of 128";
            return -1;
        }
        const uint32_t K10 = lin.bitrate10;
        const bool frac = (K10 % 10u) != 0u;
        const uint32_t K = K10 / 10u;
        if (!frac && (K < 1u || K > 8u)) {
            err = "EXL3 bitrate must be in [1.0, 8.0]";
            return -1;
        }
        if (frac && K < 1u) {
            err = "EXL3 fractional bitrate below 1.5";
            return -1;
        }
        const uint32_t tilesK = lin.k / 16u;
        const uint32_t tilesN = lin.n / 16u;
        const uint32_t tileU16 = frac ? (16u * K + 8u) : (16u * K);
        const size_t packedBytes = static_cast<size_t>(tilesK) * tilesN * tileU16 *
                                   sizeof(uint16_t);

        Linear lin2{};
        lin2.d.k = lin.k;
        lin2.d.n = lin.n;
        lin2.d.tileU16 = tileU16;
        lin2.d.bitrate10 = K10;
        lin2.d.codebook = lin.codebook;
        lin2.d.frac = frac;

        if (!deviceAlloc(&lin2.d.packed, packedBytes, err)) return -1;
        cudaMemcpy(lin2.d.packed, lin.packed, packedBytes, cudaMemcpyHostToDevice);

        auto uploadSigns = [&](const float *f, const uint16_t *pk, uint32_t count,
                               float **dst) -> bool {
            if (f) {
                if (!deviceAlloc(dst, static_cast<size_t>(count) * sizeof(float), err))
                    return false;
                cudaMemcpy(*dst, f, static_cast<size_t>(count) * sizeof(float),
                           cudaMemcpyHostToDevice);
                return true;
            }
            if (pk) {
                if (!deviceAlloc(dst, static_cast<size_t>(count) * sizeof(float), err))
                    return false;
                const uint32_t words = (count + 15u) / 16u;
                uint16_t *tmp = nullptr;
                if (!deviceAlloc(&tmp, static_cast<size_t>(words) * sizeof(uint16_t), err)) {
                    return false;
                }
                cudaMemcpy(tmp, pk, static_cast<size_t>(words) * sizeof(uint16_t),
                           cudaMemcpyHostToDevice);
                const uint32_t threads = 256;
                const uint32_t blocks = (count + threads - 1u) / threads;
                expandSigns<<<blocks, threads, 0, stream()>>>(tmp, *dst, count);
                cudaStreamSynchronize(stream());
                cudaFree(tmp);
                return true;
            }
            *dst = nullptr;
            return true;
        };
        if (!uploadSigns(lin.suh, lin.suhPacked, lin.k, &lin2.d.suh)) return -1;
        if (!uploadSigns(lin.svh, lin.svhPacked, lin.n, &lin2.d.svh)) return -1;

        if (!deviceAlloc(&lin2.d.scratch,
                         static_cast<size_t>(lin.k) * lin.n * sizeof(float), err))
            return -1;
        if (!deviceAlloc(&lin2.wT, static_cast<size_t>(lin.n) * lin.k * sizeof(float), err))
            return -1;

        std::lock_guard<std::mutex> lk(g_mutex);
        const int64_t h = g_nextHandle++;
        g_linears.emplace(h, lin2);
        return h;
    }

    void releaseLinear(int64_t handle) {
        std::lock_guard<std::mutex> lk(g_mutex);
        auto it = g_linears.find(handle);
        if (it == g_linears.end()) return;
        Linear &lin = it->second;
        if (stream()) cudaStreamSynchronize(stream());
        cudaFree(lin.d.packed);
        cudaFree(lin.d.suh);
        cudaFree(lin.d.svh);
        cudaFree(lin.d.scratch);
        cudaFree(lin.wT);
        g_linears.erase(it);
    }

    namespace {
#include "EXL3Reconstruct.cuh"
    }// namespace

    bool reconstruct(int64_t handle, float *outHost, std::string &err) {
        if (!initOnce()) {
            err = g_initErr;
            return false;
        }
        std::lock_guard<std::mutex> lk(g_mutex);
        auto it = g_linears.find(handle);
        if (it == g_linears.end()) {
            err = "invalid EXL3 handle";
            return false;
        }
        Linear &lin = it->second;
        if (!ensureReconstructed(lin, err)) return false;
        const size_t bytes = static_cast<size_t>(lin.d.k) * lin.d.n * sizeof(float);
        cudaError_t e = cudaMemcpy(outHost, lin.d.scratch, bytes, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            err = std::string("EXL3 D2H: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool gemv(int64_t handle, const float *xHost, float *outHost, std::string &err) {
        if (!initOnce()) {
            err = g_initErr;
            return false;
        }
        std::lock_guard<std::mutex> lk(g_mutex);
        auto it = g_linears.find(handle);
        if (it == g_linears.end()) {
            err = "invalid EXL3 handle";
            return false;
        }
        Linear &lin = it->second;
        if (!ensureReconstructed(lin, err)) return false;
        const uint32_t k = lin.d.k, n = lin.d.n;

        float *dx = nullptr, *dy = nullptr;
        if (!deviceAlloc(&dx, static_cast<size_t>(k) * sizeof(float), err)) return false;
        if (!deviceAlloc(&dy, static_cast<size_t>(n) * sizeof(float), err)) {
            cudaFree(dx);
            return false;
        }
        bool ok = true;
        cudaError_t e = cudaMemcpy(dx, xHost, static_cast<size_t>(k) * sizeof(float),
                                   cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("EXL3 x H2D: ") + cudaGetErrorString(e);
            ok = false;
        } else {
            gemvF32<<<n, 256, 0, stream()>>>(dx, lin.wT, dy, n, k);
            // stream() is cudaStreamNonBlocking, so the synchronous D2H
            // cudaMemcpy (default stream) does NOT wait for the kernel; sync
            // explicitly or the copy races the GEMV and reads stale dy.
            e = cudaStreamSynchronize(stream());
            if (e != cudaSuccess) {
                err = std::string("EXL3 gemv sync: ") + cudaGetErrorString(e);
                ok = false;
            } else {
                e = cudaMemcpy(outHost, dy, static_cast<size_t>(n) * sizeof(float),
                               cudaMemcpyDeviceToHost);
                if (e != cudaSuccess) {
                    err = std::string("EXL3 y D2H: ") + cudaGetErrorString(e);
                    ok = false;
                }
            }
        }
        cudaFree(dx);
        cudaFree(dy);
        return ok;
    }

    // =======================================================================
    // Fused native GEMV (see include/EXL3Kernels.hpp)
    // =======================================================================

    namespace {
#include "EXL3GemvCommon.cuh"
#include "EXL3GemvFloat.cuh"
#include "EXL3GemvInt8.cuh"
#include "EXL3GemvLaunch.cuh"
    }// namespace

    bool uploadFusedLinear(const Exl3HostLinear &lin, Exl3FusedLinear &out,
                           std::string &err) {
        if (!initOnce()) {
            err = g_initErr;
            return false;
        }
        if (lin.packed == nullptr || lin.k == 0 || lin.n == 0) {
            err = "EXL3 fused upload: empty linear";
            return false;
        }
        if ((lin.k & 127u) != 0 || (lin.n & 127u) != 0) {
            err = "EXL3 fused upload: k/n must be 128-divisible";
            return false;
        }
        const bool frac = (lin.bitrate10 % 10u) != 0u;
        if (frac) {
            err = "EXL3 fused upload: half-integer bitrate unsupported";
            return false;
        }
        const uint32_t K = lin.bitrate10 / 10u;
        const uint32_t tileU16 = 16u * K;
        const uint64_t trellisBytes =
                static_cast<uint64_t>(lin.k / 16u) * (lin.n / 16u) * tileU16 *
                sizeof(uint16_t);
        void *dTrellis = nullptr;
        float *dSuh = nullptr, *dSvh = nullptr;
        if (cudaMalloc(&dTrellis, trellisBytes) != cudaSuccess) {
            err = "EXL3 fused upload: cudaMalloc(trellis) failed";
            return false;
        }
        if (cudaMemcpy(dTrellis, lin.packed, trellisBytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            cudaFree(dTrellis);
            err = "EXL3 fused upload: trellis H2D failed";
            return false;
        }
        auto uploadSigns = [&](const float *src, uint32_t count,
                               float **dst) -> bool {
            if (src == nullptr || count == 0) {
                *dst = nullptr;
                return true;
            }
            if (cudaMalloc(dst, static_cast<size_t>(count) * sizeof(float)) !=
                cudaSuccess) {
                return false;
            }
            if (cudaMemcpy(*dst, src, static_cast<size_t>(count) * sizeof(float),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(*dst);
                *dst = nullptr;
                return false;
            }
            return true;
        };
        if (!uploadSigns(lin.suh, lin.k, &dSuh) ||
            !uploadSigns(lin.svh, lin.n, &dSvh)) {
            cudaFree(dTrellis);
            if (dSuh) cudaFree(dSuh);
            if (dSvh) cudaFree(dSvh);
            err = "EXL3 fused upload: sign H2D failed";
            return false;
        }
        out = Exl3FusedLinear{};
        out.trellis = dTrellis;
        out.suh = dSuh;
        out.svh = dSvh;
        out.k = lin.k;
        out.n = lin.n;
        out.K = K;
        out.codebook = lin.codebook;
        out.frac = false;
        out.tileU16 = tileU16;
        registerFusedLinear(out);
        return true;
    }

    bool uploadFusedLinearDevice(const void *dTrellis, const float *dSuh,
                                 const float *dSvh, uint32_t k, uint32_t n,
                                 uint32_t bitrate10, int32_t codebook,
                                 Exl3FusedLinear &out, std::string &err) {
        if (!initOnce()) {
            err = g_initErr;
            return false;
        }
        if (dTrellis == nullptr || k == 0 || n == 0) {
            err = "EXL3 fused alias: empty linear";
            return false;
        }
        if ((k & 127u) != 0 || (n & 127u) != 0) {
            err = "EXL3 fused alias: k/n must be 128-divisible";
            return false;
        }
        if ((bitrate10 % 10u) != 0u) {
            err = "EXL3 fused alias: half-integer bitrate unsupported";
            return false;
        }
        const uint32_t K = bitrate10 / 10u;
        if (K == 0 || K > 8) {
            err = "EXL3 fused alias: bitrate out of range";
            return false;
        }
        out = Exl3FusedLinear{};
        out.trellis = dTrellis;
        out.suh = dSuh;
        out.svh = dSvh;
        out.k = k;
        out.n = n;
        out.K = K;
        out.codebook = codebook;
        out.frac = false;
        out.tileU16 = 16u * K;
        // Caller keeps ownership: releaseFusedLinear() must not free these.
        out.ownsBuffers = false;
        registerFusedLinear(out);
        return true;
    }

    namespace {
        // True when `p` is a device allocation.  A safetensors mmap pointer
        // (pageable host memory) makes cudaPointerGetAttributes fail and is
        // reported as NOT device memory, which is exactly the signal the
        // prefer-alias path needs: only alias what the GPU already owns.
        bool isDeviceMemory(const void *p) {
            if (p == nullptr) return false;
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
                // Consume the sticky error so a host pointer cannot abort a
                // later unrelated CUDA call.
                (void) cudaGetLastError();
                return false;
            }
            return attr.type == cudaMemoryTypeDevice;
        }
    }// namespace

    bool uploadFusedLinearPreferDevice(const Exl3HostLinear &lin,
                                       Exl3FusedLinear &out, bool &aliased,
                                       std::string &err) {
        aliased = false;
        // Alias only when EVERY byte the fused layer reads is already on the
        // device; otherwise the host-copy path is the only correct one.  The
        // signs are a few tens of KB, so requiring all three keeps ownership
        // a single boolean (all-or-nothing) instead of a per-pointer flag set.
        const bool trellisDev = isDeviceMemory(lin.packed);
        const bool signsDev =
                (lin.suh == nullptr || isDeviceMemory(lin.suh)) &&
                (lin.svh == nullptr || isDeviceMemory(lin.svh));
        if (trellisDev && signsDev) {
            if (!uploadFusedLinearDevice(lin.packed, lin.suh, lin.svh, lin.k,
                                         lin.n, lin.bitrate10, lin.codebook, out,
                                         err)) {
                return false;
            }
            aliased = true;
            return true;
        }
        if (trellisDev) {
            // A device trellis with host signs cannot take the copy path (a
            // HostToDevice memcpy from device memory is invalid), and it cannot
            // take the alias path without a per-pointer ownership flag.  Fail
            // loudly instead of uploading garbage.
            err = "EXL3 fused upload: device trellis with host sign vectors "
                  "must be registered via uploadFusedLinearDevice";
            return false;
        }
        return uploadFusedLinear(lin, out, err);
    }

    void releaseFusedLinear(Exl3FusedLinear &lin) {
        if (lin.trellis != nullptr) unregisterFusedLinear(lin.trellis);
        // Free only what uploadFusedLinear() allocated.  A linear registered by
        // uploadFusedLinearDevice() aliases caller-owned device memory; freeing
        // it here would be a double free against the owning per-layer buffer.
        if (lin.ownsBuffers) {
            if (lin.trellis != nullptr) cudaFree(const_cast<void *>(lin.trellis));
            if (lin.suh != nullptr) cudaFree(const_cast<float *>(lin.suh));
            if (lin.svh != nullptr) cudaFree(const_cast<float *>(lin.svh));
        }
        lin = Exl3FusedLinear{};
    }

    void registerFusedLinear(const Exl3FusedLinear &lin) {
        if (lin.trellis == nullptr || lin.k == 0 || lin.n == 0) return;
        std::lock_guard<std::mutex> lk(fusedRegistry().mx);
        fusedRegistry().map[lin.trellis] = lin;
    }

    void unregisterFusedLinear(const void *trellisDev) {
        std::lock_guard<std::mutex> lk(fusedRegistry().mx);
        fusedRegistry().map.erase(trellisDev);
    }

    void clearFusedLinears() {
        std::lock_guard<std::mutex> lk(fusedRegistry().mx);
        fusedRegistry().map.clear();
    }

    // ---- Batched prefill path -------------------------------------------
    // The fused GEMV re-reads the whole packed trellis for EVERY token, which
    // makes a 512-token prefill stream ~2.7 TB (5.3 GB x 512) and caps EXL3 at
    // 5.8 tok/s.  For a batch the trellis is instead decoded ONCE per matrix
    // into F16 (row-major [n][k], the layout the cuBLAS fp16 GEMM consumes as
    // its transposed operand), after which the usual tensor-core GEMM applies.
    // Decode traffic per prefill becomes 5.3 GB read + 54 GB F16 write + 54 GB
    // GEMM read instead of 2.7 TB.
    bool materializeF16Ex(const void *trellisDev, void *dstF16,
                          cudaStream_t stream, std::string &err, bool raw);

    namespace {
        __global__ void f32ToF16K(const float *__restrict__ in, __half *__restrict__ out,
                                  size_t n2) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n2) return;
            reinterpret_cast<__half2 *>(out)[i] =
                    __floats2half2_rn(in[2 * i], in[2 * i + 1]);
        }

        float *g_matScratch = nullptr;// [k][n] F32
        size_t g_matScratchFloats = 0;
        float *g_matScratchT = nullptr;// [n][k] F32
        size_t g_matScratchTFloats = 0;
    }// namespace

    namespace {
        template<int WARPS, int NT, int KC, bool DECODE_FIRST, int MLOOP = 1>
        cudaError_t launchFusedRaw(const uint16_t *trellis, const Exl3FusedLinear &lin,
                                   uint32_t tilesN, const __half *aF16, float *yDev,
                                   uint32_t seqLen, cudaStream_t stream) {
            constexpr uint32_t kRowsPerBlock = WARPS * MLOOP * 16u;
            const dim3 grid(lin.n / (NT * 16u),
                            (seqLen + kRowsPerBlock - 1u) / kRowsPerBlock);
            static const uint32_t dbgMode = [] {
                const char *e = std::getenv("TINYCODER_EXL3_DBGMODE");
                return e ? (uint32_t) std::atoi(e) : 0u;
            }();
            gemmFusedRawT<WARPS, NT, KC, DECODE_FIRST, MLOOP><<<grid, WARPS * 32, 0, stream>>>(
                    trellis, lin.K, lin.codebook, tilesN, lin.tileU16, aF16, yDev,
                    seqLen, lin.k, lin.n, dbgMode);
            return cudaGetLastError();
        }

        // Native-HMMA twin of launchFusedRaw.  Any geometry the tile shape
        // cannot cover exactly is rejected here rather than silently dropping
        // columns: the caller (gemmExl3Batch) treats a failure as "disable the
        // fused path and use materialise+cuBLAS", so a shape mismatch costs
        // speed and never correctness.
        template<int WARPS, int MLOOP, int NT, int KC, bool DECODE_FIRST, int AREAD,
                 bool HACC = false>
        cudaError_t launchFusedHmma(const uint16_t *trellis, const Exl3FusedLinear &lin,
                                    const __half *aF16, float *yDev,
                                    uint32_t seqLen, cudaStream_t stream) {
            if ((lin.n % (NT * 16u)) != 0u) return cudaErrorInvalidValue;
            constexpr uint32_t kRowsPerBlock = WARPS * MLOOP * 16u;
            const dim3 grid(lin.n / (NT * 16u),
                            (seqLen + kRowsPerBlock - 1u) / kRowsPerBlock);
            static const uint32_t dbgMode = [] {
                const char *e = std::getenv("TINYCODER_EXL3_DBGMODE");
                return e ? (uint32_t) std::atoi(e) : 0u;
            }();
            // Exact geometry -> drop every inner-loop guard (see gemmFusedHmmaT).
            const bool full = (seqLen % kRowsPerBlock) == 0u &&
                              (lin.k % (KC * 16u)) == 0u;
            auto launch = [&](auto tag) {
                constexpr bool F = decltype(tag)::value;
                gemmFusedHmmaT<WARPS, MLOOP, NT, KC, DECODE_FIRST, AREAD, F, HACC>
                        <<<grid, WARPS * 32, 0, stream>>>(
                                trellis, lin.K, lin.codebook, lin.n / 16u, lin.tileU16,
                                aF16, yDev, seqLen, lin.k, lin.n, dbgMode);
                return cudaGetLastError();
            };
            if (full) return launch(std::integral_constant<bool, true>{});
            return launch(std::integral_constant<bool, false>{});
        }
    }// namespace

    bool gemmFusedRawLaunch(const void *trellisDev, const void *aF16Dev, float *yDev,
                            uint32_t seqLen, cudaStream_t stream, std::string &err) {
        Exl3FusedLinear lin;
        {
            std::lock_guard<std::mutex> lk(fusedRegistry().mx);
            auto it = fusedRegistry().map.find(trellisDev);
            if (it == fusedRegistry().map.end()) {
                err = "EXL3 fused gemm: unregistered linear";
                return false;
            }
            lin = it->second;
        }
        if (lin.frac || lin.K > 3u || (lin.n % 16u) != 0 || (lin.k % 16u) != 0) {
            err = "EXL3 fused gemm: unsupported geometry";
            return false;
        }
        const uint32_t tilesN = lin.n / 16u;
        const uint16_t *trellis = static_cast<const uint16_t *>(trellisDev);
        const __half *aF16 = static_cast<const __half *>(aF16Dev);
        // WARPS = row tiles per block (16 rows each), NT = n tiles per warp (one
        // accumulator each, 16 columns), KC = k tiles per shared-memory chunk,
        // suffix a/b = decode-next-chunk-first vs MMA-first inside a pipeline stage.
        // TINYCODER_EXL3_TILE selects an alternative shape for measurement; the
        // default is the fastest measured configuration.
        static const char *cfgEnv = std::getenv("TINYCODER_EXL3_TILE");
        const std::string cfg = cfgEnv != nullptr ? std::string(cfgEnv) : std::string();
        cudaError_t le = cudaSuccess;
#define EXL3_FUSED_TRY(NAME, W, NT, KC, DF) EXL3_FUSED_TRY_(NAME, W, NT, KC, DF, 1)
#define EXL3_FUSED_TRYM(NAME, W, NT, KC, DF, ML) EXL3_FUSED_TRY_(NAME, W, NT, KC, DF, ML)
#define EXL3_FUSED_TRY_(NAME, W, NT, KC, DF, ML)                             \
    if (le == cudaSuccess && cfg == NAME)                                    \
    le = launchFusedRaw<W, NT, KC, DF, ML>(trellis, lin, tilesN, aF16, yDev, \
                                           seqLen, stream)
        EXL3_FUSED_TRY("w8n4k4a", 8, 4, 4, true);
        EXL3_FUSED_TRY("w8n4k4b", 8, 4, 4, false);
        EXL3_FUSED_TRY("w8n8k4a", 8, 8, 4, true);
        EXL3_FUSED_TRY("w8n8k4b", 8, 8, 4, false);
        EXL3_FUSED_TRY("w8n4k8a", 8, 4, 8, true);
        EXL3_FUSED_TRY("w8n4k2a", 8, 4, 2, true);
        EXL3_FUSED_TRY("w16n4k4a", 16, 4, 4, true);
        EXL3_FUSED_TRY("w16n8k4a", 16, 8, 4, true);
        EXL3_FUSED_TRYM("w8n4k4m2a", 8, 4, 4, true, 2);
        EXL3_FUSED_TRYM("w8n2k4m2a", 8, 2, 4, true, 2);
        EXL3_FUSED_TRY("w32n4k4a", 32, 4, 4, true);
        EXL3_FUSED_TRY("w4n4k4a", 4, 4, 4, true);
#undef EXL3_FUSED_TRY
        // Native mma.sync.m16n8k16 shapes (spec section 8): TINYCODER_EXL3_TILE=
        // hmma* selects these.  "hmma" is the tuned default of this family; the
        // rest are the measurement variants.  AREAD picks A from global
        // registers (0) or through shared memory + ldmatrix (1).
#define EXL3_HMMA_TRY(NAME, W, ML, NT, KC, AR)                              \
    if (le == cudaSuccess && cfg == NAME)                                   \
    le = launchFusedHmma<W, ML, NT, KC, true, AR>(trellis, lin, aF16, yDev, \
                                                  seqLen, stream)
        // One block covers rows(16*W*ML) x cols(16*NT).  With A read straight
        // from global, per-forward A traffic is inversely proportional to the
        // column span and trellis decode amplification inversely proportional to
        // the row span, so the shape is a trade between the two; measured
        // efficiencies (% of the same-session pure-HMMA peak, k=5120 n=10240
        // seq=512) are noted per shape.
        EXL3_HMMA_TRY("hmma", 8, 4, 2, 4, 0); // 512 x  32   33%
        EXL3_HMMA_TRY("hmmaA", 8, 2, 2, 4, 0);// 256 x  32   35%
        EXL3_HMMA_TRY("hmmaB", 8, 2, 4, 4, 0);// 256 x  64   51%  <- tuned default
        EXL3_HMMA_TRY("hmmaE", 8, 1, 8, 4, 0);// 128 x 128   45%
        EXL3_HMMA_TRY("hmmaF", 8, 2, 4, 8, 0);// 256 x  64   44%  (KC=8)
        EXL3_HMMA_TRY("hmmaS", 8, 2, 2, 4, 1);// 256 x  32, A via smem
        EXL3_HMMA_TRY("hmmaT", 8, 4, 2, 4, 1);// 512 x  32, A via smem
#undef EXL3_HMMA_TRY
        // fp16-accumulate variants (2x HMMA rate on sm_75).  The fp16 partials
        // cost MLOOP*NT*2*2 extra registers, so only the shapes whose fp32
        // masters already fit well under the 128-register/2-block budget are
        // instantiated here.
#define EXL3_HMMA_TRYH(NAME, W, ML, NT, KC)                                \
    if (le == cudaSuccess && cfg == NAME)                                  \
    le = launchFusedHmma<W, ML, NT, KC, true, 0, true>(trellis, lin, aF16, \
                                                       yDev, seqLen, stream)
        EXL3_HMMA_TRYH("hmmaH1", 8, 1, 4, 4);// 128 x 64, 32+16 acc regs
        EXL3_HMMA_TRYH("hmmaH2", 8, 2, 2, 4);// 256 x 32, 32+16 acc regs
        EXL3_HMMA_TRYH("hmmaH3", 8, 1, 8, 4);// 128 x128, 64+32 acc regs
#undef EXL3_HMMA_TRYH
        if (le == cudaSuccess && cfg.empty()) {
            // Default: the fastest measured shape, narrowed when n is too short
            // for the block's column span (n % 16 == 0 is guaranteed above).
            // The native mma.sync shapes beat their wmma predecessors on every
            // geometry measured (hmmaB 425 -> 504 pp512 after the exact-geometry
            // path), so they are the default of the fused family; the wmma
            // kernel stays as the narrow-n fallback that covers n % 16 == 0
            // without a 32-column block.
            if ((lin.n % 64u) == 0u)
                le = launchFusedHmma<8, 2, 4, 4, true, 0>(trellis, lin, aF16, yDev,
                                                          seqLen, stream);
            else if ((lin.n % 32u) == 0u)
                le = launchFusedHmma<8, 2, 2, 4, true, 0>(trellis, lin, aF16, yDev,
                                                          seqLen, stream);
            else
                le = launchFusedRaw<8, 1, 4, true>(trellis, lin, tilesN, aF16, yDev,
                                                   seqLen, stream);
        }
        if (le != cudaSuccess) {
            err = std::string("EXL3 fused gemm: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }

    bool materializeF16(const void *trellisDev, void *dstF16, cudaStream_t stream,
                        std::string &err) {
        return materializeF16Ex(trellisDev, dstF16, stream, err, false);
    }

    bool rawFastPath(const void *trellisDev) {
        Exl3FusedLinear lin;
        {
            std::lock_guard<std::mutex> lk(fusedRegistry().mx);
            auto it = fusedRegistry().map.find(trellisDev);
            if (it == fusedRegistry().map.end()) return false;
            lin = it->second;
        }
        return !lin.frac && lin.K <= 3u;
    }

    bool materializeRawF16(const void *trellisDev, void *dstF16,
                           cudaStream_t stream, std::string &err) {
        return materializeF16Ex(trellisDev, dstF16, stream, err, true);
    }

    bool materializeF16Ex(const void *trellisDev, void *dstF16, cudaStream_t stream,
                          std::string &err, bool raw) {
        if (!initOnce()) {
            err = g_initErr;
            return false;
        }
        Exl3FusedLinear lin;
        {
            std::lock_guard<std::mutex> lk(fusedRegistry().mx);
            auto it = fusedRegistry().map.find(trellisDev);
            if (it == fusedRegistry().map.end()) {
                err = "EXL3 materialize: unregistered linear";
                return false;
            }
            lin = it->second;
        }
        if ((lin.k & 127u) != 0 || (lin.n & 127u) != 0) {
            err = "EXL3 materialize: k/n must be 128-divisible";
            return false;
        }
        const size_t needF = static_cast<size_t>(lin.k) * lin.n;
        if (g_matScratchFloats < needF) {
            if (g_matScratch) cudaFree(g_matScratch);
            g_matScratch = nullptr;
            g_matScratchFloats = 0;
            if (cudaMalloc(&g_matScratch, needF * sizeof(float)) != cudaSuccess) {
                err = "EXL3 materialize: scratch alloc failed";
                return false;
            }
            g_matScratchFloats = needF;
        }
        if (g_matScratchTFloats < needF) {
            if (g_matScratchT) cudaFree(g_matScratchT);
            g_matScratchT = nullptr;
            g_matScratchTFloats = 0;
            if (cudaMalloc(&g_matScratchT, needF * sizeof(float)) != cudaSuccess) {
                err = "EXL3 materialize: transpose alloc failed";
                return false;
            }
            g_matScratchTFloats = needF;
        }
        const uint32_t tilesN = lin.n / 16u;
        const uint32_t nTiles = (lin.k / 16u) * tilesN;
        const uint16_t *trellis =
                static_cast<const uint16_t *>(const_cast<void *>(trellisDev));
        // raw: skip BOTH Hadamard passes over the weight; the caller applies
        // Hk to the activations and Hn to the output instead.
        if (raw && !lin.frac && lin.K <= 3u) {
            // Fused path: trellis -> fp16 directly, no F32 staging.
            // TILES_PER_WARP stays 1: batching 4 adjacent n-tiles per warp
            // (for 128-byte store runs) measured 283.2 ms against 114.2 ms for
            // one tile per warp -- the extra live fragments spill.
            const uint32_t fullBlocks = (nTiles + 7u) / 8u;
            if (lin.codebook == 2) {
                decodeTilesIntNativeH<1, 2><<<fullBlocks, 256, 0, stream>>>(
                        trellis, lin.K, tilesN, lin.tileU16,
                        static_cast<__half *>(dstF16), lin.n, nTiles);
            } else if (lin.codebook == 1) {
                decodeTilesIntNativeH<1, 1><<<fullBlocks, 256, 0, stream>>>(
                        trellis, lin.K, tilesN, lin.tileU16,
                        static_cast<__half *>(dstF16), lin.n, nTiles);
            } else {
                decodeTilesIntNativeH<1, 0><<<fullBlocks, 256, 0, stream>>>(
                        trellis, lin.K, tilesN, lin.tileU16,
                        static_cast<__half *>(dstF16), lin.n, nTiles);
            }
            const cudaError_t eh = cudaGetLastError();
            if (eh != cudaSuccess) {
                err = std::string("EXL3 materialize raw f16: ") + cudaGetErrorString(eh);
                return false;
            }
            return true;
        }
        if (lin.frac) {
            decodeTilesFrac<<<nTiles, 256, 0, stream>>>(
                    trellis, lin.K, tilesN, lin.tileU16, g_matScratch, lin.n);
        } else if (lin.K <= 3u) {
            decodeTilesIntNative<<<nTiles, 32, 0, stream>>>(
                    trellis, lin.K, lin.codebook, tilesN, lin.tileU16, g_matScratch, lin.n);
        } else {
            decodeTilesInt<<<nTiles, 256, 0, stream>>>(
                    trellis, lin.K, lin.codebook, tilesN, lin.tileU16,
                    g_matScratch, lin.n);
        }
        if (!raw) {
            leftH128<<<dim3(lin.k / 128u, (lin.n + 7u) / 8u), 128, 0, stream>>>(
                    lin.suh, g_matScratch, lin.k, lin.n);
            rightH128<<<dim3(lin.k, (lin.n + 127u) / 128u), 128, 0, stream>>>(
                    lin.svh, g_matScratch, lin.k, lin.n);
        }
        // No transpose: the decoded matrix is [k][n] row-major, which cuBLAS
        // reads directly as an (n x k) column-major operand with lda = n, so
        // CUBLAS_OP_N consumes it as-is.  The old path materialised a full
        // [n][k] F32 copy first, costing two extra 105 MB passes per matrix.
        const size_t npairs = needF / 2u;
        f32ToF16K<<<(npairs + 255u) / 256u, 256, 0, stream>>>(
                g_matScratch, static_cast<__half *>(dstF16), npairs);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("EXL3 materialize: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool linearSides(const void *trellisDev, const float *&suh, const float *&svh) {
        std::lock_guard<std::mutex> lk(fusedRegistry().mx);
        auto it = fusedRegistry().map.find(trellisDev);
        if (it == fusedRegistry().map.end()) return false;
        suh = it->second.suh;
        svh = it->second.svh;
        return true;
    }

    bool linearGeometry(const void *trellisDev, uint32_t &k, uint32_t &n) {
        std::lock_guard<std::mutex> lk(fusedRegistry().mx);
        auto it = fusedRegistry().map.find(trellisDev);
        if (it == fusedRegistry().map.end()) return false;
        k = it->second.k;
        n = it->second.n;
        return true;
    }

    // Diagnostic only (TINYCODER_EXL3_GEMV_COUNT=1): counts how many fused
    // decode GEMV calls the model actually issues and how many weight bytes
    // they move, so the kernel's share of decode time is measurable.
    struct GemvCounter {
        long long calls = 0;
        long long bytes = 0;
        ~GemvCounter() {
            if (std::getenv("TINYCODER_EXL3_GEMV_COUNT")) {
                std::fprintf(stderr, "[exl3 gemv] calls=%lld bytes=%lld (%.2f MB)\n",
                             calls, bytes, static_cast<double>(bytes) / 1e6);
            }
        }
    };
    inline GemvCounter &gemvCounter() {
        static GemvCounter c;
        return c;
    }

    // Diagnostic only (TINYCODER_EXL3_GEMV_TIME=1): GPU time spent inside
    // gemvFused, split into the trellis matvec and the out transform, per
    // (k,n) shape, plus the idle gap between consecutive gemv calls.  The
    // per-shape split is what says WHICH projections are below the
    // bandwidth the kernel reaches in isolation.
    struct GemvShape {
        uint32_t k = 0, n = 0, K = 0;
        long long calls = 0;
        double mvMs = 0.0, xfMs = 0.0;
    };
    struct GemvTimer {
        struct S {
            int shape;
            cudaEvent_t a, m, b;
        };
        std::vector<S> ev;
        std::vector<GemvShape> shapes;
        int shapeOf(uint32_t k, uint32_t n, uint32_t K) {
            for (size_t i = 0; i < shapes.size(); ++i)
                if (shapes[i].k == k && shapes[i].n == n)
                    return static_cast<int>(i);
            GemvShape s;
            s.k = k;
            s.n = n;
            s.K = K;
            shapes.push_back(s);
            return static_cast<int>(shapes.size() - 1);
        }
        ~GemvTimer() {
            if (!std::getenv("TINYCODER_EXL3_GEMV_TIME")) return;
            double mv = 0.0, xf = 0.0, gap = 0.0;
            size_t gapN = 0;
            for (size_t i = 0; i < ev.size(); ++i) {
                float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                cudaEventElapsedTime(&d1, ev[i].a, ev[i].m);
                cudaEventElapsedTime(&d2, ev[i].m, ev[i].b);
                GemvShape &s = shapes[static_cast<size_t>(ev[i].shape)];
                s.calls += 1;
                s.mvMs += d1;
                s.xfMs += d2;
                mv += d1;
                xf += d2;
                if (i + 1 < ev.size()) {
                    cudaEventElapsedTime(&d3, ev[i].b, ev[i + 1].a);
                    if (d3 > 0.0f && d3 < 5.0f) {
                        gap += d3;
                        ++gapN;
                    }
                }
            }
            std::fprintf(stderr,
                         "[exl3 gemv] gpu_ms=%.1f (matvec %.1f + xform %.1f) "
                         "calls=%zu avg_us=%.1f inter-call gap=%.1f ms "
                         "(%zu pairs)\n",
                         mv + xf, mv, xf, ev.size(),
                         1000.0 * (mv + xf) / static_cast<double>(ev.size() + 1),
                         gap, gapN);
            if (std::getenv("TINYCODER_EXL3_GEMV_TABLE")) {
                std::fprintf(stderr,
                             "[exl3 gemv] %-11s %-8s %8s %9s %9s %9s %8s\n",
                             "shape", "K", "calls", "mv_ms", "xf_ms",
                             "GB/s", "xf%");
                for (const GemvShape &s: shapes) {
                    const double bytes =
                            0.125 * s.k * static_cast<double>(s.n) * s.K * s.calls;
                    const double ms = s.mvMs + s.xfMs;
                    std::fprintf(stderr,
                                 "[exl3 gemv] %5ux%-5u %-8u %8lld %9.2f %9.2f "
                                 "%9.1f %7.1f\n",
                                 s.k, s.n, s.K, s.calls, s.mvMs, s.xfMs,
                                 ms > 0.0 ? bytes / (ms * 1e6) : 0.0,
                                 ms > 0.0 ? 100.0 * s.xfMs / ms : 0.0);
                }
            }
        }
    };
    inline GemvTimer &gemvTimer() {
        static GemvTimer t;
        return t;
    }
    inline bool gemvTimeOn() {
        static const bool on = std::getenv("TINYCODER_EXL3_GEMV_TIME") != nullptr;
        return on;
    }

    bool gemvFused(const void *trellisDev, const float *xDev, float *yDev,
                   cudaStream_t stream, std::string &err) {
        Exl3FusedLinear lin;
        {
            std::lock_guard<std::mutex> lk(fusedRegistry().mx);
            auto it = fusedRegistry().map.find(trellisDev);
            if (it == fusedRegistry().map.end()) {
                err = "EXL3 fused: unregistered linear";
                return false;
            }
            lin = it->second;
        }
        if (lin.frac) {
            err = "EXL3 fused: half-integer bitrate not supported";
            return false;
        }
        if ((lin.k & 127u) != 0 || (lin.n & 127u) != 0) {
            err = "EXL3 fused: k/n must be 128-divisible";
            return false;
        }
        {
            GemvCounter &gc = gemvCounter();
            gc.calls += 1;
            gc.bytes += static_cast<long long>(lin.k) * lin.n * lin.K / 8;
            if (std::getenv("TINYCODER_EXL3_GEMV_COUNT") && gc.calls <= 4) {
                std::fprintf(stderr, "[exl3 gemv] call %lld: k=%u n=%u K=%u\n",
                             gc.calls, lin.k, lin.n, lin.K);
            }
        }

        // TINYCODER_EXL3_GEMV selects the decode matvec.  Default is V2: it
        // reads each trellis tile as 96 contiguous bytes instead of a
        // per-column gather, keeps all 32 lanes on distinct columns, and
        // Hadamards the activation once per block instead of once per warp.
        // Measured 5.50 -> 14.28 tok/s at SPLIT=4 and 14.84 at SPLIT=8 on the
        // 1.60bpw checkpoint, with per-projection output bit-identical to the
        // old path.  V2 covers K<=3; K=4 (2.0bpw and above) takes the old
        // matvec.  TINYCODER_EXL3_GEMV=1 restores the old path byte-for-byte.
        static const int gemvVer = [] {
            const char *e = std::getenv("TINYCODER_EXL3_GEMV");
            return e ? std::atoi(e) : 3;
        }();
        const bool timing = gemvTimeOn();
        if (timing) {
            cudaEvent_t a = nullptr, m = nullptr, b = nullptr;
            cudaEventCreate(&a);
            cudaEventCreate(&m);
            cudaEventCreate(&b);
            cudaEventRecord(a, stream);
            gemvTimer().ev.push_back(
                    GemvTimer::S{gemvTimer().shapeOf(lin.k, lin.n, lin.K), a, m, b});
        }
        bool outDone = false;
        if (gemvVer >= 3 && lin.K >= 1 && lin.K <= 3) {
            const int vsplit = gemvSplitEnv();
            const int tt = gemvTtEnv();
            bool ok = false;
            // K=1 has its own kernel, and it decodes the same 16-bit codebook
            // WINDOW the general path does (see exl3GemvK1), so it is not
            // restricted to mul1: CB=2 takes the 3-instruction fold and CB=0/1
            // call decodeCode() per window.  An earlier version gated this on
            // codebook==2 because its LUT could only answer "code bit 0 or 1",
            // which is simply not what the codebook is fed.
            if (lin.K == 1 && gemvK1On()) {
                const int k1tt = gemvK1TtEnv();
                if (lin.codebook == 2) {
                    ok = launchGemvK1<2>(vsplit, k1tt, lin, xDev, yDev, stream, &outDone);
                } else if (lin.codebook == 1) {
                    ok = launchGemvK1<1>(vsplit, k1tt, lin, xDev, yDev, stream, &outDone);
                } else {
                    ok = launchGemvK1<0>(vsplit, k1tt, lin, xDev, yDev, stream, &outDone);
                }
            }
            if (!ok && lin.codebook == 2) {
                ok = launchGemvV3<2>(vsplit, tt, lin, xDev, yDev, stream, &outDone);
            } else if (!ok && lin.codebook == 1) {
                ok = launchGemvV3<1>(vsplit, tt, lin, xDev, yDev, stream, &outDone);
            } else if (!ok) {
                ok = launchGemvV3<0>(vsplit, tt, lin, xDev, yDev, stream, &outDone);
            }
            if (!ok) {
                if (lin.codebook == 2) {
                    launchGemvV2<2>(vsplit, lin, xDev, yDev, stream);
                } else if (lin.codebook == 1) {
                    launchGemvV2<1>(vsplit, lin, xDev, yDev, stream);
                } else {
                    launchGemvV2<0>(vsplit, lin, xDev, yDev, stream);
                }
            }
        } else if (gemvVer == 2 && lin.K >= 1 && lin.K <= 3) {
            const int vsplit = gemvSplitEnv();
            if (lin.codebook == 2) {
                launchGemvV2<2>(vsplit, lin, xDev, yDev, stream);
            } else if (lin.codebook == 1) {
                launchGemvV2<1>(vsplit, lin, xDev, yDev, stream);
            } else {
                launchGemvV2<0>(vsplit, lin, xDev, yDev, stream);
            }
        } else {
            int split = 8;
            while (split > 1 &&
                   (lin.k % (128u * static_cast<uint32_t>(split))) != 0) {
                split >>= 1;
            }
            if (lin.codebook == 2) {
                launchFusedSplit<2>(split, lin, xDev, yDev, stream);
            } else if (lin.codebook == 1) {
                launchFusedSplit<1>(split, lin, xDev, yDev, stream);
            } else {
                launchFusedSplit<0>(split, lin, xDev, yDev, stream);
            }
        }
        if (timing) {
            cudaEventRecord(gemvTimer().ev.back().m, stream);
        }
        if (!outDone) {
            exl3FusedOutTransform<<<lin.n / 128u, 32, 0, stream>>>(
                    yDev, lin.svh, yDev);
        }
        if (timing) {
            cudaEventRecord(gemvTimer().ev.back().b, stream);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("EXL3 fused launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    void shutdown() {
        clearFusedLinears();
        std::vector<int64_t> handles;
        {
            std::lock_guard<std::mutex> lk(g_mutex);
            for (auto &kv: g_linears) handles.push_back(kv.first);
        }
        for (int64_t h: handles) releaseLinear(h);
        if (stream()) {
            cudaStreamDestroy(stream());
            stream() = nullptr;
        }
    }

}// namespace tinycoder::exl3gpu

#endif// USE_CUDA
