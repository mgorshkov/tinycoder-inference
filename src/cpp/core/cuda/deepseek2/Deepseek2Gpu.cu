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

// GPU GEMV for the deepseek2 (GigaChat3.1 MLA + MoE) decode path.
//
// Reuses the engine's quantised GEMV launchers, which already cover Q6_K (every
// big matrix here) and Q8_0 (attn_k_b).  The activation is quantised to Q8_1 on
// the host (32-element blocks, the format those kernels read) and the `rows`
// floats come back per call, so the weight bytes stay on the device.
//
// Weight residency: the checkpoint is 8.17 GB on an 11 GB card, so the routed
// expert matrices cannot all be kept.  Matrices are cached by host pointer up to
// a byte budget; past it they are uploaded per call into a scratch buffer, which
// costs ~0.4 MB (~8 us at 616 GB/s) against a ~2 MB read — cheaper than
// evicting the shared matrices the next token needs again.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "Deepseek2Gpu.hpp"
// GPUComputeInternal.hpp is the only supported entry point: it includes
// gpu/GpuCommon.hpp and the GEMV launchers inside one anonymous namespace, which
// is what gives them a single shared stream.  Including gpu/GpuCommon.hpp
// directly fails because its entities expect that namespace and the globals
// declared above it.
#include "Int8Gemm.hpp"
#include "GPUComputeInternal.hpp"

namespace tinycoder::deepseek2gpu {

    namespace {

        // The checkpoint is 8.17 GB and a resident design needs all of it on the
        // card (11 GB here); the budget covers it with room for KV/scratch.
        constexpr size_t kCacheBudget = 9ull * 1024 * 1024 * 1024;// 9 GiB resident
        // The launchers read Q8_1 activation blocks: 36 bytes per 32 elements =
        // {fp16 d; fp16 s; int8 qs[32]}.  (Feeding Q8_K here yields NaN: the
        // kernel strides 32-element blocks through 292-byte-spaced data.)
        constexpr uint32_t kActBlock = 32;
        constexpr uint32_t kActBlockBytes = 36;

        // GGML type ids (ggml.h): 14 = Q6_K, 8 = Q8_0.
        constexpr uint32_t kTypeQ6K = 14;
        constexpr uint32_t kTypeQ8_0 = 8;

        struct Cached {
            void *dev = nullptr;
            size_t bytes = 0;
        };

        std::mutex g_mu;
        std::unordered_map<const void *, Cached> g_cache;
        size_t g_cachedBytes = 0;

        uint8_t *g_q81 = nullptr;
        size_t g_q81Bytes = 0;
        float *g_out = nullptr;
        size_t g_outBytes = 0;
        float *g_in = nullptr;// batched-GEMV activation buffer
        size_t g_inBytes = 0;
        float *g_outBatch = nullptr;// batched-GEMV output buffer
        size_t g_outBatchBytes = 0;
        int32_t *g_idx = nullptr;// head ids 0..n-1
        uint32_t g_idxCount = 0;
        void *g_scratch = nullptr;// upload target for uncached matrices
        size_t g_scratchBytes = 0;

        bool supportedType(uint32_t type, uint32_t &blockElems, uint32_t &blockBytes) {
            switch (type) {
                case kTypeQ6K:
                    blockElems = 256;
                    blockBytes = 210;
                    return true;
                case kTypeQ8_0:
                    blockElems = 32;
                    blockBytes = 34;
                    return true;
                default:
                    return false;
            }
        }

        // Host-side Q8_1 quantisation: d = maxAbs/127, qs = round(x/d) clamped
        // to +/-127, s = sum(qs)*d (the fp16 second field some kernels read).
        void quantizeQ8_1Host(const float *x, uint32_t n, uint8_t *out) {
            for (uint32_t b = 0; b < n / kActBlock; ++b) {
                const float *xb = x + static_cast<size_t>(b) * kActBlock;
                uint8_t *dst = out + static_cast<size_t>(b) * kActBlockBytes;
                float maxAbs = 0.0f;
                for (uint32_t i = 0; i < kActBlock; ++i)
                    maxAbs = std::max(maxAbs, std::fabs(xb[i]));
                const float d = maxAbs / 127.0f;
                const float id = d > 0.0f ? 1.0f / d : 0.0f;
                int8_t qs[kActBlock];
                int sum = 0;
                for (uint32_t i = 0; i < kActBlock; ++i) {
                    int q = static_cast<int>(std::lround(xb[i] * id));
                    q = std::min(127, std::max(-127, q));
                    qs[i] = static_cast<int8_t>(q);
                    sum += q;
                }
                const __half dh = __float2half_rn(d);
                const __half sh = __float2half_rn(static_cast<float>(sum) * d);
                std::memcpy(dst, &dh, 2);
                std::memcpy(dst + 2, &sh, 2);
                std::memcpy(dst + 4, qs, kActBlock);
            }
        }

        bool growFor(size_t bytes, size_t &have, auto **ptr) {
            if (*ptr != nullptr && have >= bytes) return true;
            if (*ptr != nullptr) cudaFree(*ptr);
            have = bytes;
            return cudaMalloc(reinterpret_cast<void **>(ptr), have) == cudaSuccess;
        }

        // The device copy of `hostWeights`, uploading once when there is budget.
        // Uncached matrices land in g_scratch (valid until the next call).
        void *deviceWeights(const void *hostWeights, size_t bytes, bool allowCache) {
            if (allowCache) {
                auto it = g_cache.find(hostWeights);
                if (it != g_cache.end()) return it->second.dev;
            }
            if (allowCache && g_cachedBytes + bytes <= kCacheBudget) {
                void *dev = nullptr;
                if (cudaMalloc(&dev, bytes) != cudaSuccess) return nullptr;
                if (cudaMemcpyAsync(dev, hostWeights, bytes, cudaMemcpyHostToDevice,
                                    ::tinycoder::gpu::g_stream) != cudaSuccess) {
                    cudaFree(dev);
                    return nullptr;
                }
                g_cache.emplace(hostWeights, Cached{dev, bytes});
                g_cachedBytes += bytes;
                return dev;
            }
            if (!growFor(bytes, g_scratchBytes, &g_scratch)) return nullptr;
            if (cudaMemcpyAsync(g_scratch, hostWeights, bytes, cudaMemcpyHostToDevice,
                                ::tinycoder::gpu::g_stream) != cudaSuccess)
                return nullptr;
            return g_scratch;
        }

    }// namespace

    // Compile-time proof that the MLA head geometry is instantiable: 576-wide
    // absorbed Q/K against a 512-wide latent V.  Taking the address forces the
    // instantiation (register pressure and the NV/NVV tilings) at build time.
    namespace {
        using MlaAttnKernel = void (*)(const float *, const float *, const float *,
                                       float *, uint32_t, uint32_t, uint32_t,
                                       const uint32_t *, float, uint32_t);
        [[maybe_unused]] MlaAttnKernel g_mlaAttnKernel =
                &::tinycoder::gpu::kWarpAttentionPos<576, float, 512>;
    }// namespace

    bool available() {
        static const bool ok = [] {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return false;
            return ::tinycoder::gpu::ensureCuda();
        }();
        return ok;
    }

    bool gemv(uint32_t type, const void *hostWeights, uint32_t rows, uint32_t cols,
              const float *hostX, float *hostOut) {
        if (!available() || hostWeights == nullptr || hostX == nullptr ||
            hostOut == nullptr || rows == 0 || cols == 0)
            return false;
        // The launchers read Q8_1 blocks over the whole row and require the
        // weight's k-block to divide the row; anything else is refused so the
        // caller keeps it on the CPU rather than getting a wrong answer.
        // int8Gemv would pad a 128-wide row to 512 and run, but that padded path
        // is not verified here; attn_k_b is the only such matrix and staying on
        // the CPU keeps the contract testable.
        if ((cols & 255u) != 0 || (cols % kActBlock) != 0) return false;

        uint32_t blockElems = 0, blockBytes = 0;
        if (!supportedType(type, blockElems, blockBytes)) return false;
        if (cols % blockElems != 0) return false;

        const size_t weightBytes =
                static_cast<size_t>(rows) * (cols / blockElems) * blockBytes;

        // Small matrices (the expert slices, which change every token) are
        // uploaded per call; the big shared projections are worth caching.
        const bool allowCache = weightBytes >= (1u << 20);

        std::lock_guard<std::mutex> lock(g_mu);
        void *devW = deviceWeights(hostWeights, weightBytes, allowCache);
        if (devW == nullptr) return false;

        // int8Gemv is the engine's tested decode GEMV: it quantises the
        // activation to block_q8_1 on the device and dispatches the per-type
        // kernel, and gemv_decode_parity verifies it to 3e-8 for K-quants.  The
        // hand-rolled launchQGemvQ81 call that preceded this fed it the wrong
        // activation layout and produced NaN on real weights.
        if (!::tinycoder::gpu::int8Gemv(type, devW, hostX, hostOut, 1, rows, cols,
                                        static_cast<void *>(::tinycoder::gpu::g_stream)))
            return false;
        return cudaStreamSynchronize(::tinycoder::gpu::g_stream) == cudaSuccess;
    }

    bool headBatchGemv(uint32_t type, const void *hostWeights, uint32_t nHeads,
                       uint32_t rows, uint32_t cols, const float *hostX, float *hostOut) {
        if (!available() || hostWeights == nullptr || hostX == nullptr ||
            hostOut == nullptr || nHeads == 0 || rows == 0 || cols == 0)
            return false;
        if ((cols & 255u) != 0) return false;
        uint32_t blockElems = 0, blockBytes = 0;
        if (!supportedType(type, blockElems, blockBytes)) return false;
        if (cols % blockElems != 0) return false;

        const size_t perHeadW = static_cast<size_t>(rows) * (cols / blockElems) * blockBytes;
        const size_t weightBytes = perHeadW * nHeads;
        const size_t inBytes = static_cast<size_t>(nHeads) * cols * sizeof(float);
        const size_t outBytes = static_cast<size_t>(nHeads) * rows * sizeof(float);

        std::lock_guard<std::mutex> lock(g_mu);
        void *devW = deviceWeights(hostWeights, weightBytes, true);
        if (devW == nullptr) return false;
        if (!growFor(inBytes, g_inBytes, reinterpret_cast<void **>(&g_in))) return false;
        if (!growFor(outBytes, g_outBatchBytes, reinterpret_cast<void **>(&g_outBatch)))
            return false;
        // Head ids 0..nHeads-1, uploaded once per size.
        if (g_idx == nullptr || g_idxCount < nHeads) {
            if (g_idx != nullptr) cudaFree(g_idx);
            g_idxCount = nHeads;
            if (cudaMalloc(reinterpret_cast<void **>(&g_idx), nHeads * sizeof(int32_t)) !=
                cudaSuccess) {
                g_idx = nullptr;
                g_idxCount = 0;
                return false;
            }
            std::vector<int32_t> ids(nHeads);
            for (uint32_t i = 0; i < nHeads; ++i) ids[i] = static_cast<int32_t>(i);
            if (cudaMemcpyAsync(g_idx, ids.data(), nHeads * sizeof(int32_t),
                                cudaMemcpyHostToDevice,
                                ::tinycoder::gpu::g_stream) != cudaSuccess)
                return false;
        }
        if (cudaMemcpyAsync(g_in, hostX, inBytes, cudaMemcpyHostToDevice,
                            ::tinycoder::gpu::g_stream) != cudaSuccess)
            return false;
        if (!::tinycoder::gpu::int8GemvExpert(type, devW, g_in, g_outBatch, rows, cols, g_idx,
                                              nHeads, cols,
                                              static_cast<void *>(::tinycoder::gpu::g_stream)))
            return false;
        if (cudaMemcpyAsync(hostOut, g_outBatch, outBytes, cudaMemcpyDeviceToHost,
                            ::tinycoder::gpu::g_stream) != cudaSuccess)
            return false;
        return cudaStreamSynchronize(::tinycoder::gpu::g_stream) == cudaSuccess;
    }

    // Same batching contract as headBatchGemv, but for a matrix whose column
    // count is below the Q8_1 block size (attn_k_b is 128 wide).  The weights are
    // padded to 256 columns with zero blocks -- a zero block contributes exactly
    // nothing to the dot -- and the activation is zero-extended to match, so the
    // result is identical while the batched kernel can run.
    bool headBatchGemvPadded(uint32_t type, const void *hostWeights, uint32_t nHeads,
                             uint32_t rows, uint32_t cols, uint32_t padCols,
                             const float *hostX, float *hostOut) {
        if (!available() || hostWeights == nullptr || hostX == nullptr ||
            hostOut == nullptr || nHeads == 0 || rows == 0 || cols == 0)
            return false;
        if ((padCols & 255u) != 0 || padCols < cols) return false;
        uint32_t blockElems = 0, blockBytes = 0;
        if (!supportedType(type, blockElems, blockBytes)) return false;
        if (cols % blockElems != 0 || padCols % blockElems != 0) return false;

        const uint32_t blocksPerRow = cols / blockElems;
        const uint32_t padBlocksPerRow = padCols / blockElems;
        const size_t srcHeadBytes = static_cast<size_t>(rows) * blocksPerRow * blockBytes;
        const size_t dstHeadBytes = static_cast<size_t>(rows) * padBlocksPerRow * blockBytes;
        const size_t weightBytes = dstHeadBytes * nHeads;

        std::lock_guard<std::mutex> lock(g_mu);
        // Padded weights are built once and cached by host pointer.
        auto it = g_cache.find(hostWeights);
        void *devW = nullptr;
        if (it != g_cache.end()) {
            devW = it->second.dev;
        } else {
            std::vector<uint8_t> padded(weightBytes, 0);
            for (uint32_t h = 0; h < nHeads; ++h)
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint8_t *src = static_cast<const uint8_t *>(hostWeights) +
                                         static_cast<size_t>(h) * srcHeadBytes +
                                         static_cast<size_t>(r) * blocksPerRow * blockBytes;
                    uint8_t *dst = padded.data() + static_cast<size_t>(h) * dstHeadBytes +
                                   static_cast<size_t>(r) * padBlocksPerRow * blockBytes;
                    std::memcpy(dst, src, blocksPerRow * blockBytes);
                }
            if (cudaMalloc(&devW, weightBytes) != cudaSuccess) return false;
            if (cudaMemcpyAsync(devW, padded.data(), weightBytes, cudaMemcpyHostToDevice,
                                ::tinycoder::gpu::g_stream) != cudaSuccess) {
                cudaFree(devW);
                return false;
            }
            g_cache.emplace(hostWeights, Cached{devW, weightBytes});
            g_cachedBytes += weightBytes;
        }

        const size_t inBytes = static_cast<size_t>(nHeads) * padCols * sizeof(float);
        const size_t outBytes = static_cast<size_t>(nHeads) * rows * sizeof(float);
        if (!growFor(inBytes, g_inBytes, reinterpret_cast<void **>(&g_in))) return false;
        if (!growFor(outBytes, g_outBatchBytes, reinterpret_cast<void **>(&g_outBatch)))
            return false;
        if (g_idx == nullptr || g_idxCount < nHeads) {
            if (g_idx != nullptr) cudaFree(g_idx);
            g_idxCount = nHeads;
            if (cudaMalloc(reinterpret_cast<void **>(&g_idx), nHeads * sizeof(int32_t)) !=
                cudaSuccess) {
                g_idx = nullptr;
                g_idxCount = 0;
                return false;
            }
            std::vector<int32_t> ids(nHeads);
            for (uint32_t i = 0; i < nHeads; ++i) ids[i] = static_cast<int32_t>(i);
            if (cudaMemcpyAsync(g_idx, ids.data(), nHeads * sizeof(int32_t),
                                cudaMemcpyHostToDevice,
                                ::tinycoder::gpu::g_stream) != cudaSuccess)
                return false;
        }

        // Zero-extend each head's activation to padCols.
        std::vector<float> paddedX(static_cast<size_t>(nHeads) * padCols, 0.0f);
        for (uint32_t h = 0; h < nHeads; ++h)
            std::memcpy(paddedX.data() + static_cast<size_t>(h) * padCols,
                        hostX + static_cast<size_t>(h) * cols, cols * sizeof(float));
        if (cudaMemcpyAsync(g_in, paddedX.data(), inBytes, cudaMemcpyHostToDevice,
                            ::tinycoder::gpu::g_stream) != cudaSuccess)
            return false;
        if (!::tinycoder::gpu::int8GemvExpert(type, devW, g_in, g_outBatch, rows, padCols,
                                              g_idx, nHeads, padCols,
                                              static_cast<void *>(::tinycoder::gpu::g_stream)))
            return false;
        if (cudaMemcpyAsync(hostOut, g_outBatch, outBytes, cudaMemcpyDeviceToHost,
                            ::tinycoder::gpu::g_stream) != cudaSuccess)
            return false;
        return cudaStreamSynchronize(::tinycoder::gpu::g_stream) == cudaSuccess;
    }

    // Routed-expert batch: `nUsed` experts of one tensor, `rowsPer` output rows
    // each.  `xStride` is 0 when every expert reads the same activation row
    // (gate/up) and `cols` when the rows are contiguous (down).  The whole
    // expert tensor is uploaded once on first use and kept resident.
    bool expertBatchGemv(uint32_t type, const void *hostWeights, uint32_t rowsPer,
                         uint32_t cols, const int32_t *hostIdx, uint32_t nUsed,
                         uint32_t xStride, const float *hostX, float *hostOut) {
        if (!available() || hostWeights == nullptr || hostIdx == nullptr ||
            hostX == nullptr || hostOut == nullptr || nUsed == 0 || rowsPer == 0 || cols == 0)
            return false;
        if (xStride != 0 && xStride != cols) return false;
        if ((cols & 255u) != 0) return false;
        uint32_t blockElems = 0, blockBytes = 0;
        if (!supportedType(type, blockElems, blockBytes)) return false;
        if (cols % blockElems != 0) return false;

        // The tensor holds all 64 experts; upload the whole thing (cached).
        constexpr uint32_t kExperts = 64;
        const size_t weightBytes =
                static_cast<size_t>(kExperts) * rowsPer * (cols / blockElems) * blockBytes;
        const size_t inFloats = xStride == 0 ? cols : static_cast<size_t>(nUsed) * cols;
        const size_t outBytes = static_cast<size_t>(nUsed) * rowsPer * sizeof(float);

        std::lock_guard<std::mutex> lock(g_mu);
        void *devW = deviceWeights(hostWeights, weightBytes, true);
        if (devW == nullptr) return false;
        const size_t inBytes = inFloats * sizeof(float);
        if (!growFor(inBytes, g_inBytes, reinterpret_cast<void **>(&g_in))) return false;
        if (!growFor(outBytes, g_outBatchBytes, reinterpret_cast<void **>(&g_outBatch)))
            return false;
        if (g_idx == nullptr || g_idxCount < nUsed) {
            if (g_idx != nullptr) cudaFree(g_idx);
            g_idxCount = nUsed;
            if (cudaMalloc(reinterpret_cast<void **>(&g_idx), nUsed * sizeof(int32_t)) !=
                cudaSuccess) {
                g_idx = nullptr;
                g_idxCount = 0;
                return false;
            }
        }
        if (cudaMemcpyAsync(g_in, hostX, inBytes, cudaMemcpyHostToDevice,
                            ::tinycoder::gpu::g_stream) != cudaSuccess)
            return false;
        if (cudaMemcpyAsync(g_idx, hostIdx, nUsed * sizeof(int32_t), cudaMemcpyHostToDevice,
                            ::tinycoder::gpu::g_stream) != cudaSuccess)
            return false;
        if (!::tinycoder::gpu::int8GemvExpert(type, devW, g_in, g_outBatch, rowsPer, cols,
                                              g_idx, nUsed, xStride,
                                              static_cast<void *>(::tinycoder::gpu::g_stream)))
            return false;
        if (cudaMemcpyAsync(hostOut, g_outBatch, outBytes, cudaMemcpyDeviceToHost,
                            ::tinycoder::gpu::g_stream) != cudaSuccess)
            return false;
        return cudaStreamSynchronize(::tinycoder::gpu::g_stream) == cudaSuccess;
    }

    bool mlaAttnDecode(const float *hostQ, uint32_t nHeads, const float *hostK,
                       const float *hostV, uint32_t nKVHeads, uint32_t positions,
                       uint32_t cachePos, float scale, float *hostOut,
                       uint32_t vStride) {
        if (!available() || hostQ == nullptr || hostK == nullptr || hostV == nullptr ||
            hostOut == nullptr || nHeads == 0 || nKVHeads == 0 || positions == 0)
            return false;
        constexpr uint32_t kQK = 576, kV = 512;
        const size_t qBytes = static_cast<size_t>(nHeads) * kQK * sizeof(float);
        const size_t kBytes = static_cast<size_t>(positions) * nKVHeads * kQK * sizeof(float);
        const size_t vBytes = static_cast<size_t>(positions) * nKVHeads * kV * sizeof(float);
        const size_t oBytes = static_cast<size_t>(nHeads) * kV * sizeof(float);
        std::lock_guard<std::mutex> lock(g_mu);
        if (!growFor(qBytes, g_inBytes, reinterpret_cast<void **>(&g_in))) return false;
        if (!growFor(oBytes, g_outBatchBytes, reinterpret_cast<void **>(&g_outBatch)))
            return false;
        float *dQ = g_in, *dOut = g_outBatch;
        float *dK = nullptr, *dV = nullptr;
        if (cudaMalloc(&dK, kBytes) != cudaSuccess) return false;
        if (cudaMalloc(&dV, vBytes) != cudaSuccess) {
            cudaFree(dK);
            return false;
        }
        uint32_t *dPos = nullptr;
        bool ok = cudaMalloc(&dPos, sizeof(uint32_t)) == cudaSuccess;
        auto st = ::tinycoder::gpu::g_stream;
        ok = ok && cudaMemcpyAsync(dQ, hostQ, qBytes, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             cudaMemcpyAsync(dK, hostK, kBytes, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             cudaMemcpyAsync(dV, hostV, vBytes, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             cudaMemcpyAsync(dPos, &cachePos, sizeof(uint32_t), cudaMemcpyHostToDevice, st) ==
                     cudaSuccess;
        if (ok) {
            constexpr uint32_t kWarps = 4;
            const dim3 grid(1, (nHeads + kWarps - 1) / kWarps);
            ::tinycoder::gpu::kWarpAttentionPos<kQK, float, kV>
                    <<<grid, dim3(32, kWarps), 0, st>>>(dQ, dK, dV, dOut, 1, nHeads, nKVHeads,
                                                        dPos, scale, vStride);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok)
            ok = cudaMemcpyAsync(hostOut, dOut, oBytes, cudaMemcpyDeviceToHost, st) ==
                 cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(st) == cudaSuccess;
        cudaFree(dK);
        cudaFree(dV);
        if (dPos != nullptr) cudaFree(dPos);
        return ok;
    }

    namespace {
        // Persistent latent KV: g_kvDev[layer] has maxPos rows of 576 floats.
        float *g_kv = nullptr;
        uint32_t g_kvLayers = 0, g_kvMaxPos = 0;
        uint32_t *g_kvPos = nullptr;// device scalar holding the causal end
        constexpr uint32_t kKvRow = 576;
    }// namespace

    bool kvInit(uint32_t layers, uint32_t maxPos) {
        if (!available() || layers == 0 || maxPos == 0) return false;
        std::lock_guard<std::mutex> lock(g_mu);
        if (g_kv != nullptr && g_kvLayers >= layers && g_kvMaxPos >= maxPos) return true;
        if (g_kv != nullptr) cudaFree(g_kv);
        g_kv = nullptr;
        g_kvLayers = g_kvMaxPos = 0;
        const size_t bytes = static_cast<size_t>(layers) * maxPos * kKvRow * sizeof(float);
        if (cudaMalloc(&g_kv, bytes) != cudaSuccess) return false;
        g_kvLayers = layers;
        g_kvMaxPos = maxPos;
        return true;
    }

    bool kvStoreRow(uint32_t layer, uint32_t pos, const float *hostRow) {
        if (!available() || g_kv == nullptr || layer >= g_kvLayers || pos >= g_kvMaxPos ||
            hostRow == nullptr)
            return false;
        float *dst = g_kv + (static_cast<size_t>(layer) * g_kvMaxPos + pos) * kKvRow;
        return cudaMemcpyAsync(dst, hostRow, kKvRow * sizeof(float), cudaMemcpyHostToDevice,
                               ::tinycoder::gpu::g_stream) == cudaSuccess;
    }

    bool kvAttend(uint32_t layer, const float *hostQ, uint32_t nHeads, uint32_t positions,
                  uint32_t cachePos, float scale, float *hostOut) {
        if (!available() || g_kv == nullptr || layer >= g_kvLayers || hostQ == nullptr ||
            hostOut == nullptr || nHeads == 0 || positions == 0)
            return false;
        constexpr uint32_t kQK = 576, kV = 512;
        const size_t qBytes = static_cast<size_t>(nHeads) * kQK * sizeof(float);
        const size_t oBytes = static_cast<size_t>(nHeads) * kV * sizeof(float);
        std::lock_guard<std::mutex> lock(g_mu);
        if (!growFor(qBytes, g_inBytes, reinterpret_cast<void **>(&g_in))) return false;
        if (!growFor(oBytes, g_outBatchBytes, reinterpret_cast<void **>(&g_outBatch)))
            return false;
        // Allocated once, not per call: a cudaMalloc/cudaFree pair per token is
        // itself a host round-trip, which this design exists to remove.
        if (g_kvPos == nullptr && cudaMalloc(&g_kvPos, sizeof(uint32_t)) != cudaSuccess)
            return false;
        uint32_t *dPos = g_kvPos;
        bool ok = true;
        auto st = ::tinycoder::gpu::g_stream;
        ok = ok && cudaMemcpyAsync(g_in, hostQ, qBytes, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             cudaMemcpyAsync(dPos, &cachePos, sizeof(uint32_t), cudaMemcpyHostToDevice, st) ==
                     cudaSuccess;
        if (ok) {
            // The cache row IS both K (576) and the V source (first 512 floats),
            // which is what vStride = 576 expresses.
            const float *kBase = g_kv + static_cast<size_t>(layer) * g_kvMaxPos * kKvRow;
            constexpr uint32_t kWarps = 4;
            const dim3 grid(1, (nHeads + kWarps - 1) / kWarps);
            ::tinycoder::gpu::kWarpAttentionPos<kQK, float, kV>
                    <<<grid, dim3(32, kWarps), 0, st>>>(g_in, kBase, kBase, g_outBatch, 1, nHeads,
                                                        1, dPos, scale, kKvRow);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok)
            ok = cudaMemcpyAsync(hostOut, g_outBatch, oBytes, cudaMemcpyDeviceToHost, st) ==
                 cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(st) == cudaSuccess;
        return ok;
    }

    bool kvAttendDev(uint32_t layer, const float *qDev, uint32_t nHeads, uint32_t positions,
                     uint32_t cachePos, float scale, float *outDev) {
        if (!available() || g_kv == nullptr || layer >= g_kvLayers || qDev == nullptr ||
            outDev == nullptr || nHeads == 0 || positions == 0)
            return false;
        constexpr uint32_t kQK = 576, kV = 512;
        if (g_kvPos == nullptr && cudaMalloc(&g_kvPos, sizeof(uint32_t)) != cudaSuccess)
            return false;
        auto st = ::tinycoder::gpu::g_stream;
        if (cudaMemcpyAsync(g_kvPos, &cachePos, sizeof(uint32_t), cudaMemcpyHostToDevice, st) !=
            cudaSuccess)
            return false;
        const float *kBase = g_kv + static_cast<size_t>(layer) * g_kvMaxPos * kKvRow;
        constexpr uint32_t kWarps = 4;
        const dim3 grid(1, (nHeads + kWarps - 1) / kWarps);
        ::tinycoder::gpu::kWarpAttentionPos<kQK, float, kV>
                <<<grid, dim3(32, kWarps), 0, st>>>(qDev, kBase, kBase, outDev, 1, nHeads, 1,
                                                    g_kvPos, scale, kKvRow);
        // No synchronisation: the caller keeps chaining on the same stream.
        return cudaGetLastError() == cudaSuccess;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(g_mu);
        for (auto &kv: g_cache) cudaFree(kv.second.dev);
        g_cache.clear();
        g_cachedBytes = 0;
        if (g_kvPos != nullptr) {
            cudaFree(g_kvPos);
            g_kvPos = nullptr;
        }
        if (g_kv != nullptr) {
            cudaFree(g_kv);
            g_kv = nullptr;
            g_kvLayers = g_kvMaxPos = 0;
        }
        if (g_scratch) cudaFree(g_scratch);
        g_scratch = nullptr;
        g_scratchBytes = 0;
    }

}// namespace tinycoder::deepseek2gpu
