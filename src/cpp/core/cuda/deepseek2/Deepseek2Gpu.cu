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

        constexpr size_t kCacheBudget = 2ull * 1024 * 1024 * 1024;// 2 GiB resident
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

    void clear() {
        std::lock_guard<std::mutex> lock(g_mu);
        for (auto &kv: g_cache) cudaFree(kv.second.dev);
        g_cache.clear();
        g_cachedBytes = 0;
        if (g_scratch) cudaFree(g_scratch);
        g_scratch = nullptr;
        g_scratchBytes = 0;
    }

}// namespace tinycoder::deepseek2gpu
