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

// -----------------------------------------------------------------------------
// GemmDispatch — host side of the int8 tensor-core prefill/decode GEMMs.
//
// The kernels in src/cpp/core/cuda/ implement
// int8 tensor-core `int8Matmul` implemented in this repository.
// On sm_75 the engine runs in **stream-k** mode: the
// grid is `nSM` blocks, each walks a slice of the (weight-row tile, token-tile,
// k-chunk) work, and the partial sums of tiles split across blocks are folded
// by `int8GemmFixup*`.  Stream-k is what the Turing numbers
// are measured with.
//
// This translation unit owns the device query, the Q8_1 activation scratch
// (144 B per 128 values, INT8 layout), the stream-k fixup buffer, and tile
// selection; the engine calls it through include/Int8Gemm.hpp only.
// -----------------------------------------------------------------------------
#ifdef USE_CUDA

#include "Int8Gemm.hpp"
#include "gpu/GpuCaps.hpp"
#include "gpu/GpuFault.hpp"

#include "QuantBlocks.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

extern "C" {
#define DECL_INT8_SK(N)                                                          \
    __global__ void int8GemmStreamKQ4KTile##N(                                   \
            const char *x, const int *y, float *dst, float *tmp_fixup,           \
            const int ncols_x, const int nrows_x, const int ncols_dst,           \
            const int stride_row_x, const int ncols_y, const int stride_col_dst, \
            const int ncols_max);                                                \
    __global__ void int8GemmStreamKQ5KTile##N(                                   \
            const char *x, const int *y, float *dst, float *tmp_fixup,           \
            const int ncols_x, const int nrows_x, const int ncols_dst,           \
            const int stride_row_x, const int ncols_y, const int stride_col_dst, \
            const int ncols_max);                                                \
    __global__ void int8GemmStreamKQ6KTile##N(                                   \
            const char *x, const int *y, float *dst, float *tmp_fixup,           \
            const int ncols_x, const int nrows_x, const int ncols_dst,           \
            const int stride_row_x, const int ncols_y, const int stride_col_dst, \
            const int ncols_max);                                                \
    __global__ void int8GemmStreamKQ80Tile##N(                                   \
            const char *x, const int *y, float *dst, float *tmp_fixup,           \
            const int ncols_x, const int nrows_x, const int ncols_dst,           \
            const int stride_row_x, const int ncols_y, const int stride_col_dst, \
            const int ncols_max);                                                \
    __global__ void int8GemmFixupQ4KTile##N(                                     \
            float *dst, const float *tmp_fixup, const int ncols_x,               \
            const int nrows_x, const int ncols_dst, const int stride_col_dst,    \
            const int ncols_max);                                                \
    __global__ void int8GemmFixupQ5KTile##N(                                     \
            float *dst, const float *tmp_fixup, const int ncols_x,               \
            const int nrows_x, const int ncols_dst, const int stride_col_dst,    \
            const int ncols_max);                                                \
    __global__ void int8GemmFixupQ6KTile##N(                                     \
            float *dst, const float *tmp_fixup, const int ncols_x,               \
            const int nrows_x, const int ncols_dst, const int stride_col_dst,    \
            const int ncols_max);                                                \
    __global__ void int8GemmStreamKPQ20Tile##N(                                  \
            const char *x, const int *y, float *dst, float *tmp_fixup,           \
            const int ncols_x, const int nrows_x, const int ncols_dst,           \
            const int stride_row_x, const int ncols_y, const int stride_col_dst, \
            const int ncols_max);                                                \
    __global__ void int8GemmStreamKPTQ10Tile##N(                                 \
            const char *x, const int *y, float *dst, float *tmp_fixup,           \
            const int ncols_x, const int nrows_x, const int ncols_dst,           \
            const int stride_row_x, const int ncols_y, const int stride_col_dst, \
            const int ncols_max);                                                \
    __global__ void int8GemmFixupPTQ10Tile##N(                                   \
            float *dst, const float *tmp_fixup, const int ncols_x,               \
            const int nrows_x, const int ncols_dst, const int stride_col_dst,    \
            const int ncols_max);                                                \
    __global__ void int8GemmFixupPQ20Tile##N(                                    \
            float *dst, const float *tmp_fixup, const int ncols_x,               \
            const int nrows_x, const int ncols_dst, const int stride_col_dst,    \
            const int ncols_max);                                                \
    __global__ void int8GemmFixupQ80Tile##N(                                     \
            float *dst, const float *tmp_fixup, const int ncols_x,               \
            const int nrows_x, const int ncols_dst, const int stride_col_dst,    \
            const int ncols_max);                                                \
    __global__ void int8GemmStreamKQ4_1Tile##N(                                  \
            const char *x, const int *y, float *dst, float *tmp_fixup,           \
            const int ncols_x, const int nrows_x, const int ncols_dst,           \
            const int stride_row_x, const int ncols_y, const int stride_col_dst, \
            const int ncols_max);                                                \
    __global__ void int8GemmFixupQ4_1Tile##N(                                    \
            float *dst, const float *tmp_fixup, const int ncols_x,               \
            const int nrows_x, const int ncols_dst, const int stride_col_dst,    \
            const int ncols_max);

DECL_INT8_SK(32)
DECL_INT8_SK(64)
DECL_INT8_SK(128)

__global__ void tcInt8Moe_Q80_x32(
        const unsigned long long x_addr, const int *__restrict__ y,
        const int32_t *__restrict__ ids_dst,
        const int32_t *__restrict__ expert_bounds,
        float *__restrict__ dst, const int ncols_x, const int nrows_x,
        const int ncols_dst, const int stride_row_x, const int ncols_y,
        const int stride_col_dst, const int n_experts,
        const int stride_channel_x, const int ncols_max);
__global__ void tcInt8Moe_Q4K_x32(
        const unsigned long long x_addr, const int *__restrict__ y,
        const int32_t *__restrict__ ids_dst,
        const int32_t *__restrict__ expert_bounds,
        float *__restrict__ dst, const int ncols_x, const int nrows_x,
        const int ncols_dst, const int stride_row_x, const int ncols_y,
        const int stride_col_dst, const int n_experts,
        const int stride_channel_x, const int ncols_max);
__global__ void tcInt8Moe_Q4K_x64(
        const unsigned long long x_addr, const int *__restrict__ y,
        const int32_t *__restrict__ ids_dst,
        const int32_t *__restrict__ expert_bounds,
        float *__restrict__ dst, const int ncols_x, const int nrows_x,
        const int ncols_dst, const int stride_row_x, const int ncols_y,
        const int stride_col_dst, const int n_experts,
        const int stride_channel_x, const int ncols_max);
__global__ void tcInt8Moe_IQ4XS_x32(
        const unsigned long long x_addr, const int *__restrict__ y,
        const int32_t *__restrict__ ids_dst,
        const int32_t *__restrict__ expert_bounds,
        float *__restrict__ dst, const int ncols_x, const int nrows_x,
        const int ncols_dst, const int stride_row_x, const int ncols_y,
        const int stride_col_dst, const int n_experts,
        const int stride_channel_x, const int ncols_max);
__global__ void tcInt8MoeCompact_Q80_x32(
        const char *x, const int *y, const int32_t *ids_dst,
        const int32_t *expert_bounds, float *dst, int ncols_x, int nrows_x,
        int stride_row_x, int ncols_y, int stride_col_dst, int n_experts,
        int stride_channel_x);
__global__ void tcInt8MoeCompact_Q4K_x64(
        const char *x, const int *y, const int32_t *ids_dst,
        const int32_t *expert_bounds, float *dst, int ncols_x, int nrows_x,
        int stride_row_x, int ncols_y, int stride_col_dst, int n_experts,
        int stride_channel_x);
__global__ void tcInt8MoeCompact_IQ4XS_x32(
        const char *x, const int *y, const int32_t *ids_dst,
        const int32_t *expert_bounds, float *dst, int ncols_x, int nrows_x,
        int stride_row_x, int ncols_y, int stride_col_dst, int n_experts,
        int stride_channel_x);

__global__ void int8GemmStreamKIQ2STile32(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ2STile64(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ2STile128(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ2XSTile32(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ2XSTile64(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ2XSTile128(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ3XXSTile32(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ3XXSTile64(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ3XXSTile128(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ3STile32(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ3STile64(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ3STile128(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmFixupIQ2STile32(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ2STile64(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ2STile128(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ2XSTile32(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ2XSTile64(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ2XSTile128(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ3XXSTile32(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ3XXSTile64(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ3XXSTile128(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ3STile32(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ3STile64(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ3STile128(float *, const float *, int, int, int, int, int);
__global__ void int8GemmStreamKIQ4XSTile32(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ4XSTile64(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmStreamKIQ4XSTile128(const char *, const int *, float *, float *, int, int, int, int, int, int, int);
__global__ void int8GemmFixupIQ4XSTile32(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ4XSTile64(float *, const float *, int, int, int, int, int);
__global__ void int8GemmFixupIQ4XSTile128(float *, const float *, int, int, int, int, int);

void int8QuantizeQ8Ds4(const void *x_f32, const int32_t *ids,
                       void *vy, int type_x, int64_t ne00,
                       int64_t s01, int64_t s02, int64_t s03,
                       int64_t ne0, int64_t ne1, int64_t ne2,
                       int64_t ne3, void *stream);
void int8QuantizeSiluQ8Ds4(const float *gate, const float *up, void *vy,
                           int64_t cols, int64_t rowStride, int64_t rows,
                           void *stream);
void int8QuantizeSigmoidQ8Ds4(const float *a, const float *gate, void *vy,
                              int64_t cols, int64_t gateStride, int64_t rows,
                              void *stream);
void int8QuantizeQ8D4(const void *x_f32, const int32_t *ids,
                      void *vy, int type_x, int64_t ne00,
                      int64_t s01, int64_t s02, int64_t s03,
                      int64_t ne0, int64_t ne1, int64_t ne2,
                      int64_t ne3, void *stream);// GEMV (decode/small-batch) launchers, Q8_1 plain layout.
void gemvLaunchQ2KF32Plain(const void *vx, const void *vy,
                           void *dst, int ncols_x, int nrows_x,
                           int stride_col_y, int stride_col_dst,
                           int b_size, void *stream);
void gemvLaunchQ3KF32Plain(const void *vx, const void *vy,
                           void *dst, int ncols_x, int nrows_x,
                           int stride_col_y, int stride_col_dst,
                           int b_size, void *stream);
void gemvLaunchQ4KF32Plain(const void *vx, const void *vy,
                           void *dst, int ncols_x, int nrows_x,
                           int stride_col_y, int stride_col_dst,
                           int b_size, void *stream);
void gemvLaunchQ5KF32Plain(const void *vx, const void *vy,
                           void *dst, int ncols_x, int nrows_x,
                           int stride_col_y, int stride_col_dst,
                           int b_size, void *stream);
void gemvLaunchIQ2XSF32Plain(const void *vx, const void *vy,
                             void *dst, int cols, int rows,
                             int strideY, int strideDst, int b,
                             void *stream);
void gemvLaunchIQ3SF32Plain(const void *vx, const void *vy,
                            void *dst, int cols, int rows,
                            int strideY, int strideDst, int b,
                            void *stream);
void gemvLaunchIQ2SF32Plain(const void *vx, const void *vy,
                            void *dst, int cols, int rows,
                            int strideY, int strideDst, int b,
                            void *stream);
void gemvLaunchIQ3XXSF32Plain(const void *vx, const void *vy,
                              void *dst, int cols, int rows,
                              int strideY, int strideDst, int b,
                              void *stream);
void gemvLaunchQ6KF32Plain(const void *vx, const void *vy,
                           void *dst, int ncols_x, int nrows_x,
                           int stride_col_y, int stride_col_dst,
                           int b_size, void *stream);
void gemvLaunchQ80F32Plain(const void *vx, const void *vy,
                           void *dst, int ncols_x, int nrows_x,
                           int stride_col_y, int stride_col_dst,
                           int b_size, void *stream);
void gemvLaunchQuantizeQ8F32(const void *x, void *vy, int kx,
                             int kx_padded, int num_rows,
                             void *stream);
// Expert-indexed Q8_1 GEMV: rowsPer*nUsed rows in one launch, weight rows
// reached through a device-side expert index (routed MoE, no host sync).
#define DECL_GEMV_EXPERT(tag)                                              \
    void gemvLaunchExpert##tag(const void *vx, const void *vy, void *dst,  \
                               int ncols_x, int nrows_x, int stride_col_y, \
                               const int *rowIdx, int rowsPer, void *stream);
DECL_GEMV_EXPERT(Q4K)
DECL_GEMV_EXPERT(Q5K)
DECL_GEMV_EXPERT(Q6K)
DECL_GEMV_EXPERT(Q80)
DECL_GEMV_EXPERT(IQ2S)
DECL_GEMV_EXPERT(IQ2XS)
DECL_GEMV_EXPERT(IQ3S)
DECL_GEMV_EXPERT(IQ3XXS)
DECL_GEMV_EXPERT(Q20)
// gemv/GemvExpertIq.cu: the same expert shape for the two i-quants the dense
// decode file does not carry.  They reuse gemm/QuantDot.cuh's vec_dots.
DECL_GEMV_EXPERT(IQ2XXS)
DECL_GEMV_EXPERT(IQ1S)
// Four-rows-per-warp variants of the same expert entries (decode gate/up):
// one warp per four rows, shared Q8_1 activation row, no stride_col_y.
#define DECL_GEMV_EXPERT4(tag)                                               \
    void gemvLaunchExpert4##tag(const void *vx, const void *vy, void *dst,   \
                                int ncols_x, int nrows_x, const int *rowIdx, \
                                int rowsPer, void *stream);
DECL_GEMV_EXPERT4(IQ2XXS)
DECL_GEMV_EXPERT4(IQ2XS)
DECL_GEMV_EXPERT4(IQ2S)
DECL_GEMV_EXPERT4(IQ1S)
}

namespace tinycoder::gpu {
    namespace {
        constexpr int kTypeQ4_1_ = 3;
        constexpr int kTypeQ4K_ = 12;
        constexpr int kTypeQ5K_ = 13;
        constexpr int kTypeQ6K_ = 14;
        constexpr int kTypeQ8_0_ = 8;
        constexpr int kTypePQ2_0_ = 142; // Prism PQ2_0 ternary
        constexpr int kTypePTQ1_0_ = 143;// Prism native ternary, 28 B/128
        constexpr int kTypeQ2K_ = 10;
        constexpr int kTypeQ3K_ = 11;
        constexpr int kTypeIQ2S_ = 22;
        constexpr int kTypeIQ2XS_ = 17;
        constexpr int kTypeIQ3S_ = 21;
        constexpr int kTypeIQ4XS_ = 23;
        constexpr int kTypeIQ3XXS_ = 18;
        constexpr int kTypeIQ2XXS_ = 16;
        constexpr int kTypeIQ1S_ = 19;

        struct Int8Ctx {
            bool ok = false;
            int cc = 0;
            int nsm = 0;
            int smpbo = 48 * 1024;
        };

        // One source of truth for "what card is this": gpu/GpuCaps.hpp.  The
        // device query, the per-arch limits and the routing policy all live
        // there so the policy can be unit-tested without the card; this struct
        // keeps the shape the ~40 call sites already use.
        // By value, built from the capability record on every call: the record
        // is the cache, and a second static here would go stale the moment
        // TINYCODER_FAKE_CC changes -- which is exactly what the arch-policy
        // test does.  A mutex-guarded read plus four field copies is nothing
        // next to a GEMM.
        Int8Ctx ctx() {
            const tinycoder::gpu::GpuCaps &caps = tinycoder::gpu::gpuCaps();
            Int8Ctx r;
            r.cc = caps.cc;
            r.nsm = caps.smCount;
            r.smpbo = caps.smemOptinPerBlock > 0 ? caps.smemOptinPerBlock
                                                 : 48 * 1024;
            r.ok = tinycoder::gpu::supportsInt8Mma(caps.cc);
            return r;
        }

        // thread_local: TINYCODER_GPUS=2 runs int8 work on card 1 from its own
        // thread, and a process-global scratch buffer belongs to whichever
        // device first allocated it (card 0).  One buffer per thread keeps each
        // card's kernel reading its own device memory.
        // Per DEVICE, not just per thread: the two-card Muse split can enqueue
        // both cards from one host thread, so one thread-local buffer would make
        // card 1's int8 GEMM read/write card 0's activation scratch.
        thread_local void *g_yq[16] = {};
        thread_local size_t g_yqBytes[16] = {};
        // The fixup scratch must be per DEVICE, not just per thread: the
        // two-card MUSe pipeline enqueues both stages from one host thread, so
        // one pointer would make the two cards' stream-k int8 GEMMs share the
        // first card's fixup buffer and race.
        thread_local void *g_fixup[16] = {};
        thread_local size_t g_fixupBytes[16] = {};
        int currentDevice() {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) {
                cudaGetLastError();
                return -1;
            }
            return (dev >= 0 && dev < 16) ? dev : -1;
        }

        bool ensure(void *&p, size_t &cap, size_t need) {
            if (cap >= need) return true;
            if (p != nullptr) {
                // The scratch is shared by asynchronous int8 GEMMs on this
                // thread.  Growing it while a previous GEMM still reads the
                // old buffer corrupts that GEMM; serialize the rare resize.
                (void) cudaDeviceSynchronize();
                cudaFree(p);
            }
            p = nullptr;
            cap = 0;
            if (cudaMalloc(&p, need) != cudaSuccess) {
                if (const char *dbg = std::getenv("TINYCODER_INT8_DBG"); dbg != nullptr) {
                    size_t fr = 0, tot = 0;
                    cudaMemGetInfo(&fr, &tot);
                    std::fprintf(stderr,
                                 "[int8] ensure(%zu B) failed: %s [%.0f MiB free]\n", need,
                                 cudaGetErrorString(cudaGetLastError()), fr / 1048576.0);
                }
                cudaGetLastError();
                p = nullptr;
                return false;
            }
            cap = need;
            return true;
        }

        // Shared-memory sizing for the K-quants:
        //   int8_tile_x_k = 84 ints for Q4_K/Q5_K, 76 for Q6_K;
        //   block_q8_1_int8 = 144 B per 128 activation values.
        size_t gemmSmemBytes(int tileX, int type) {
            // IQ3_S shares the IQ3_XXS/IQ8_0 activation-tile stride
            // (INT8_MMA_TILE_X_K_Q8_0); 76 ints/row covers it.
            const bool q8Tile = type == kTypeQ6K_ || type == kTypeQ8_0_ ||
                                type == kTypeIQ3XXS_ || type == kTypeIQ3S_ ||
                                type == kTypeIQ4XS_ ||
                                type == kTypePQ2_0_ || type == kTypePTQ1_0_;
            const size_t tileXK = q8Tile ? 76u : 84u;
            const size_t nbsIds = static_cast<size_t>(tileX) * sizeof(int);
            const size_t nbsX =
                    static_cast<size_t>(128) * tileXK * sizeof(int);
            const size_t nbsY = static_cast<size_t>(tileX) * 144u;
            const size_t pad = 8u * 32u * sizeof(int);
            return nbsIds + nbsX + ((nbsY + pad - 1u) / pad) * pad;
        }

        template<typename Fn>
        bool setSmemAttrImpl(Fn fn, int bytes) {
            if (bytes <= 48 * 1024) return true;
            return cudaFuncSetAttribute(
                           reinterpret_cast<const void *>(fn),
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           bytes) == cudaSuccess;
        }

        bool setSmemAttr(int tileX, int type) {
            const int bytes = static_cast<int>(gemmSmemBytes(tileX, type));
            if (type == kTypeQ4_1_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKQ4_1Tile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKQ4_1Tile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKQ4_1Tile32, bytes);
            }
            if (type == kTypeQ4K_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKQ4KTile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKQ4KTile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKQ4KTile32, bytes);
            }
            if (type == kTypeQ5K_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKQ5KTile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKQ5KTile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKQ5KTile32, bytes);
            }
            if (type == kTypeQ8_0_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKQ80Tile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKQ80Tile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKQ80Tile32, bytes);
            }
            if (type == kTypePQ2_0_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKPQ20Tile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKPQ20Tile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKPQ20Tile32, bytes);
            }
            if (type == kTypePTQ1_0_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKPTQ10Tile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKPTQ10Tile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKPTQ10Tile32, bytes);
            }
            if (type == kTypeIQ2S_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKIQ2STile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKIQ2STile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKIQ2STile32, bytes);
            }
            if (type == kTypeIQ2XS_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKIQ2XSTile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKIQ2XSTile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKIQ2XSTile32, bytes);
            }
            if (type == kTypeIQ3XXS_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKIQ3XXSTile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKIQ3XXSTile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKIQ3XXSTile32, bytes);
            }
            if (type == kTypeIQ3S_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKIQ3STile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKIQ3STile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKIQ3STile32, bytes);
            }
            if (type == kTypeIQ4XS_) {
                if (tileX == 128)
                    setSmemAttrImpl(int8GemmStreamKIQ4XSTile128, bytes);
                else if (tileX == 64)
                    setSmemAttrImpl(int8GemmStreamKIQ4XSTile64, bytes);
                else
                    setSmemAttrImpl(int8GemmStreamKIQ4XSTile32, bytes);
            }
            if (tileX == 128) return setSmemAttrImpl(int8GemmStreamKQ6KTile128, bytes);
            if (tileX == 64) return setSmemAttrImpl(int8GemmStreamKQ6KTile64, bytes);
            return setSmemAttrImpl(int8GemmStreamKQ6KTile32, bytes);
        }

        namespace {
            // ---------------------------------------------------------------------
            // Fallback accounting for the int8 GEMM.
            //
            // `int8Gemm` returning false means the caller silently runs the integer
            // `kQGemmKxQ8K` kernel instead: correct, several times slower on a
            // prefill, and invisible in every number the engine reports.  That is
            // how a missing Q6_K launch branch survived here -- the only symptom
            // was one stderr line per call, and nothing read it.
            //
            // Only the *unexpected* failures are reported: the early "not my shape"
            // returns (small batch, unaligned cols, unsupported type) are the
            // dispatch doing its job, and logging them would fire on every decode
            // step.  Each distinct (reason, type, shape) warns once; a single total
            // line is printed at exit so a benchmark cannot end without the reader
            // learning that some fraction of the prefill never reached the tensor
            // cores.
            struct Int8Fallback {
                const char *reason;
                int type;
                uint32_t rows, cols, seqLen;
            };
            std::mutex &fallbackMutex() {
                static std::mutex m;
                return m;
            }
            std::vector<Int8Fallback> &fallbackSeen() {
                static std::vector<Int8Fallback> v;
                return v;
            }
            unsigned long &fallbackCount() {
                static unsigned long n = 0;
                return n;
            }

            void printFallbackTotal() {
                const unsigned long n = fallbackCount();
                if (n == 0) return;
                std::fprintf(stderr,
                             "[int8] %lu int8-GEMM call(s) fell back to the integer kernel "
                             "(%zu distinct shape(s) reported above); prefill did not use the "
                             "tensor cores for those\n",
                             n, fallbackSeen().size());
            }

            void noteInt8Fallback(const char *reason, int type, uint32_t rows,
                                  uint32_t cols, uint32_t seqLen) {
                std::lock_guard<std::mutex> lock(fallbackMutex());
                ++fallbackCount();
                for (const auto &f: fallbackSeen()) {
                    if (f.reason == reason && f.type == type && f.rows == rows &&
                        f.cols == cols && f.seqLen == seqLen) {
                        return;
                    }
                }
                if (fallbackSeen().empty()) std::atexit(printFallbackTotal);
                fallbackSeen().push_back({reason, type, rows, cols, seqLen});
                std::fprintf(stderr,
                             "[int8] fallback: %s (type=%d k=%u n=%u m=%u) -- this shape now "
                             "runs the integer kernel, not the tensor cores\n",
                             reason, type, cols, rows, seqLen);
            }
        }// namespace

        // Q6_K on the int8 tensor path: on by default (it agrees with the fp64
        // reference on real weights to 3.4e-4, tools/int8_gemm_parity) and off
        // only to reproduce the old silent-fallback numbers.  The fallback is
        // kQGemmKxQ8K, which is correct but not tensor-core.
        //
        // The switch covers BOTH halves of the engine: the prefill
        // int8Gemm and the per-token int8Gemv (plus its expert variant).  An
        // escape hatch that only turned off the prefill would still run the
        // Q6_K decode GEMV, which is exactly the path a card report named as
        // broken (issue #16 follow-up); the card's receipt now probes both.
        bool q6kInt8Enabled() {
            static const bool on = [] {
                const char *e = std::getenv("TINYCODER_INT8_Q6K");
                return e == nullptr || e[0] != '0';
            }();
            return on;
        }

        bool launchSk(int tileX, int type, const void *w, const int *yq,
                      float *out, int k, int n, int m, int strideRowX,
                      float *fixup, int nblocks, int ntiles, cudaStream_t s) {
            const size_t smem = gemmSmemBytes(tileX, type);
            const dim3 block(32, 8, 1);
            const dim3 grid(nblocks, 1, 1);
            const char *wc = static_cast<const char *>(w);
            if (type == kTypeQ4_1_) {
                if (tileX == 128)
                    int8GemmStreamKQ4_1Tile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKQ4_1Tile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKQ4_1Tile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeQ4K_) {
                if (tileX == 128)
                    int8GemmStreamKQ4KTile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKQ4KTile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKQ4KTile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeQ5K_) {
                if (tileX == 128)
                    int8GemmStreamKQ5KTile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKQ5KTile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKQ5KTile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeQ6K_ && q6kInt8Enabled()) {
                // Q6_K was wired everywhere around this switch -- the extern
                // declarations, the dynamic-smem attribute, the fixup kernels, the
                // supported-type guard at int8Gemm() and even the q8-wide tile loader
                // selection -- but this branch was missing, so every Q6_K projection
                // fell through to `return false`, logged "launch failed" and silently
                // ran the integer kQGemmKxQ8K fallback instead.  Q6_K is attn_qkv,
                // ffn_down and output on every Q4_K_M checkpoint.
                if (tileX == 128)
                    int8GemmStreamKQ6KTile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKQ6KTile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKQ6KTile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeQ8_0_) {
                if (tileX == 128)
                    int8GemmStreamKQ80Tile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKQ80Tile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKQ80Tile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypePQ2_0_) {
                if (tileX == 128)
                    int8GemmStreamKPQ20Tile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKPQ20Tile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKPQ20Tile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypePTQ1_0_) {
                if (tileX == 128)
                    int8GemmStreamKPTQ10Tile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKPTQ10Tile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKPTQ10Tile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeIQ2S_) {
                if (tileX == 128)
                    int8GemmStreamKIQ2STile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKIQ2STile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKIQ2STile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeIQ2XS_) {
                if (tileX == 128)
                    int8GemmStreamKIQ2XSTile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKIQ2XSTile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKIQ2XSTile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeIQ3XXS_) {
                if (tileX == 128)
                    int8GemmStreamKIQ3XXSTile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKIQ3XXSTile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKIQ3XXSTile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeIQ3S_) {
                if (tileX == 128)
                    int8GemmStreamKIQ3STile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKIQ3STile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKIQ3STile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else if (type == kTypeIQ4XS_) {
                if (tileX == 128)
                    int8GemmStreamKIQ4XSTile128<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else if (tileX == 64)
                    int8GemmStreamKIQ4XSTile64<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
                else
                    int8GemmStreamKIQ4XSTile32<<<grid, block, smem, s>>>(
                            wc, yq, out, fixup, k, n, m, strideRowX, m, n, m);
            } else {
                // A type that passed int8Gemm's supported-type guard but has no
                // branch here is exactly the defect the Q6_K omission was: the
                // caller falls back and nothing says why.
                noteInt8Fallback("no launch branch for this type", type,
                                 static_cast<uint32_t>(n), static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(m));
                return false;
            }
            {
                const cudaError_t le = cudaGetLastError();
                if (le != cudaSuccess) {
                    latchCudaFault("int8 GEMM launch", le);
                    noteInt8Fallback("kernel launch error", type,
                                     static_cast<uint32_t>(n),
                                     static_cast<uint32_t>(k),
                                     static_cast<uint32_t>(m));
                    return false;
                }
            }
            if (ntiles % nblocks == 0) return true;
            // Fold the partial tiles stream-k split across blocks.
            const dim3 fblock(32, 8, 1);
            if (type == kTypeQ4K_) {
                if (tileX == 128)
                    int8GemmFixupQ4KTile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupQ4KTile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupQ4KTile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else if (type == kTypeQ5K_) {
                if (tileX == 128)
                    int8GemmFixupQ5KTile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupQ5KTile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupQ5KTile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else if (type == kTypeQ8_0_) {
                if (tileX == 128)
                    int8GemmFixupQ80Tile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupQ80Tile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupQ80Tile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else if (type == kTypeIQ2S_) {
                if (tileX == 128)
                    int8GemmFixupIQ2STile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupIQ2STile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupIQ2STile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else if (type == kTypeIQ2XS_) {
                if (tileX == 128)
                    int8GemmFixupIQ2XSTile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupIQ2XSTile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupIQ2XSTile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else if (type == kTypeIQ3XXS_) {
                if (tileX == 128)
                    int8GemmFixupIQ3XXSTile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupIQ3XXSTile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupIQ3XXSTile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else if (type == kTypeIQ3S_) {
                if (tileX == 128)
                    int8GemmFixupIQ3STile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupIQ3STile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupIQ3STile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else if (type == kTypeIQ4XS_) {
                if (tileX == 128)
                    int8GemmFixupIQ4XSTile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupIQ4XSTile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupIQ4XSTile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            } else {
                if (tileX == 128)
                    int8GemmFixupQ6KTile128<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else if (tileX == 64)
                    int8GemmFixupQ6KTile64<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
                else
                    int8GemmFixupQ6KTile32<<<grid, fblock, 0, s>>>(out, fixup, k, n, m, n, m);
            }
            return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
        }
    }// namespace

    bool int8GemmAvailable() {
        // The env switch caches (it cannot change under a run); the arch
        // answer must not, or a fake cc set after the first call is ignored.
        static const int mode = [] {
            const char *e = std::getenv("TINYCODER_INT8_GEMM");
            return (e != nullptr && e[0] != '\0' && e[0] == '0') ? 0 : 1;
        }();
        return mode != 0 && ctx().ok;
    }

    bool int8GemvQ6KUsable() {
        return int8GemmAvailable() && q6kInt8Enabled();
    }

    // -------------------------------------------------------------------------
    // Per-shape path selection: int8 MMA vs the cuBLAS fp16 twin.
    //
    // Measured with `tools/int8_gemm_probe --models <set> --compare`, which
    // times BOTH paths for one shape in the same process and at the same SM
    // clock (int8 = int8Gemm including its activation quantise; fp16 = the
    // cublasGemmEx the engine issues over the resident f16Twin plus the
    // kF32ToF16 convert).  Ratios are clock-invariant, so the readings below
    // (1,350 / 1,890 MHz) are usable on a 1,965 MHz run.
    //
    // fps512 = 512; ms = one layer's call.
    //
    //   type           rows     cols     int8      fp16     winner
    //   IQ3_XXS       18,944   3,584    1.724     1.777    int8  (+3%)
    //   IQ3_XXS        8,960   1,536    0.420     0.394    fp16  (+7%)
    //   IQ3_XXS        3,584   3,584    0.403     0.370    fp16  (+9%)
    //   IQ3_XXS          512   3,584    0.122     0.078    fp16  (+56%)
    //   IQ3_XXS        3,584  18,944    1.587     1.320    fp16  (+20%)
    //   IQ3_XXS        1,536   1,536    0.124     0.094    fp16  (+32%)
    //   IQ3_S          3,584   3,584    0.319     0.271    fp16  (+18%)
    //   IQ3_S          1,536   1,536    0.125     0.094    fp16  (+33%)
    //   IQ2_S          3,584   3,584    0.387     0.271    fp16  (+43%)
    //   IQ2_S          2,048   1,536    0.165     0.097    fp16  (+70%)
    //   IQ2_S          1,536   1,536    0.147     0.093    fp16  (+58%)
    //   Q4_K          18,944   3,584    1.389     1.288    fp16  (+8%)
    //   Q4_K           3,584  18,944    1.604     1.318    fp16  (+22%)
    //   Q4_K           3,584   3,584    0.341     0.271    fp16  (+26%)
    //   Q4_K             512   3,584    0.102     0.065    fp16  (+57%)
    //
    // The pattern is not "small shapes lose": the int8 kernel wins exactly one
    // cell, the 18,944-row IQ3_XXS gate/up, because at 3.06 bpw its DRAM traffic
    // is low enough for the MMA to be the limit, while every wider-block type
    // (Q4_K 4.5 bpw) and every narrower shape is faster on cuBLAS fp16.  That is
    // why the table is a table and not a rows threshold.
    //
    // Only shapes listed here answer "fp16"; anything else keeps int8, so a
    // checkpoint that was never measured (9B q4_k_m, 27B, MoE) behaves exactly
    // as before.  TINYCODER_INT8_GEMM_DISPATCH=0 restores int8 everywhere.
    //
    // NOTE (2026-11-16): adding the dense qwen35 9B's shapes here was tried and
    // reverted -- `int8_gemm_probe --models 9b --compare` does show cuBLAS fp16
    // winning all of them (Q4_K 12,288x4,096 +18%, Q4_K 4,096x4,096 +33%,
    // Q5_K 4,096x4,096 +34%, Q8_0 4,096x4,096 +50%), but the 9B's prefill never
    // reaches this table: forwardQwen35Prefix routes every projection through
    // `dequantMatrixF16` (persistent fp16 twins) and does not consult
    // int8GemmPreferred.  Measured end to end: pp512 2,560.6 -> 2,559.5 tok/s,
    // i.e. no change.  See the ledger for 2026-11-16.
    namespace {
        struct Int8ShapeVerdict {
            uint32_t type, rows, cols;
        };
        constexpr Int8ShapeVerdict kFp16FasterShapes[] = {
                // Measured on the Jetson Orin Nano (sm_87, 2026-11-30) with
                // `int8_gemm_probe --compare --models 7biq2xs`, the real
                // Qwen2.5-Coder-7B-Instruct-IQ2_S inventory.  int8 loses on the
                // small projections there by 1.6-2x (attn_q 5.16 vs 2.69 ms,
                // attn_k 0.91 vs 0.51, attn_v 0.97 vs 0.51, attn_o 4.98 vs
                // 3.06) and wins on the three big ones (gate/up/down).
                {kTypeIQ2XS_, 3584, 3584},
                {kTypeIQ2XS_, 512, 3584},
                {kTypeQ4K_, 512, 3584},
                {kTypeIQ3S_, 3584, 3584},
                {kTypeIQ3XXS_, 8960, 1536},
                {kTypeIQ3XXS_, 3584, 3584},
                {kTypeIQ3XXS_, 512, 3584},
                {kTypeIQ3XXS_, 3584, 18944},
                {kTypeIQ3XXS_, 1536, 1536},
                {kTypeIQ3S_, 3584, 3584},
                {kTypeIQ3S_, 1536, 1536},
                {kTypeIQ2S_, 3584, 3584},
                {kTypeIQ2S_, 2048, 1536},
                {kTypeIQ2S_, 1536, 1536},
                {kTypeQ4K_, 18944, 3584},
                {kTypeQ4K_, 3584, 18944},
                {kTypeQ4K_, 3584, 3584},
                {kTypeQ4K_, 512, 3584},
                // Q6_K, Ornith-9B attn_qkv and ffn_down: cuBLAS fp16 wins on
                // sm_75 by 2.3% (2080 Ti, pp512: 2 573 vs 2 508 tok/s with the
                // int8 branch forced on), which is exactly the hypothesis the
                // sm_86 Q6_K branch had to be tested against.
                {kTypeQ6K_, 8192, 4096},
                {kTypeQ6K_, 4096, 12288},
        };
        // Rows that flip to the other side on sm_86 only.  Measured on the RTX
        // 3090 (2026-12-01, int8_gemm_probe --compare, 1845 MHz): int8 is
        // faster on all three big Q4_K rows here, by 25-45% per shape, and
        // Qwen2.5-Coder-7B Q4_K_M prefill goes pp512 4 023 -> 5 325 (+32.4%)
        // on GPU1 and 3 530 -> 4 715 (+33.6%) on GPU0.  Rows are listed, not
        // thresholded: 512x3 584 stays fp16 on the 3090 as well (0.060 vs
        // 0.042 ms, the fixed per-call cost dominates there), and it is already
        // in the shared table above.  sm_87 (Orin) must NOT inherit this list:
        // there int8 loses on 3 584x3 584 (attn_q 5.16 vs 2.69 ms) and that is
        // what 9a70382 was about.
        constexpr Int8ShapeVerdict kSm86Int8FasterShapes[] = {
                {kTypeQ4K_, 18944, 3584},
                {kTypeQ4K_, 3584, 18944},
                {kTypeQ4K_, 3584, 3584},
        };
        // The table above was measured on the 68-SM 2080 Ti.  On sm_86 the
        // int8/fp16 balance is different for the IQ types: the 2026-11-29 3090
        // A/B (n-gen 32, threads 32) forced int8 for every table entry and
        // measured IQ3_XXS pp512 3922 -> 4900 (+25%) and IQ2_S 3366 -> 3444
        // (+2.3%); removing the fp16 twins alone gave +21% / -18%, so the win
        // is specifically the IQ shapes' fp16 choice, not "no fp16 anywhere".
        // The routing answers are the ones gpu/GpuCaps.hpp records as "what
        // this card said before the table existed" (iqQuantInt8 was `major ==
        // 8`, which includes Ada; twinSkip was cc in [800, 900)).  Reading them
        // from the table is what makes an A100/H100/B200 answer testable on the
        // 2080 Ti, and what keeps an unmeasured card on the status quo.
        bool isAmpere() { return tinycoder::gpu::archPolicyForCc(ctx().cc).iqQuantInt8; }

        bool isSm86() { return ctx().cc == 860; }

        bool isIqType(uint32_t type) {
            return type == kTypeIQ2S_ || type == kTypeIQ3XXS_ ||
                   type == kTypeIQ3S_ || type == kTypeIQ2XS_;
        }
    }// namespace

    namespace {
        bool g_q8GemmEnabled = true;
    }

    // Whether this device routes IQ2_XS through the int8 stream-k kernels.
    // Ampere and newer accept it; sm_75 refuses (int8 measured 2625 pp512
    // against 2784 for the fp16 fallback there) and falls back.  Kept in one
    // place because the uploader needs the same answer to decide whether a
    // matrix can go without its fp16 twin.
    bool iq2xsInt8Enabled() {
        static const int mode = [] {
            const char *e = std::getenv("TINYCODER_IQ2XS_INT8");
            if (e == nullptr) return -1;
            return e[0] == '0' ? 0 : 1;
        }();
        if (mode == 0) return false;
        if (mode > 0) return true;
        return tinycoder::gpu::archPolicyForCc(ctx().cc).iq2xsInt8;
    }

    /// True when int8Gemm() will actually accept this type on THIS device (arch
    /// and mode gates included), as opposed to merely being preferred by the
    /// shape table.

    bool int8GemmPreferred(uint32_t type, uint32_t rows, uint32_t cols) {
        // -1 = unset (arch-aware default), 0 = force int8 everywhere (the A/B
        // arm that found the sm_86 IQ win), 1 = force the sm_75 table even on
        // sm_86 (the old behaviour, kept for A/B).
        static const int mode = [] {
            const char *e = std::getenv("TINYCODER_INT8_GEMM_DISPATCH");
            if (e == nullptr) return -1;
            return e[0] == '0' ? 0 : 1;
        }();
        if (mode == 0) return true;
        // Order matters, and it is: explicit int8-faster measurements, then the
        // fp16-faster measurements, then the architecture default.
        //   * The two sm_86 int8 tables below are 3090 measurements; they must
        //     win over the generic fp16 table.
        //   * The fp16 table must be consulted BEFORE the "all i-quants are int8
        //     on Ampere" default: that shortcut used to run first, so on an Orin
        //     every i-quant shape went int8 even where the board's own probe says
        //     cuBLAS fp16 is faster (attn_o 2.38 vs 4.02 ms, measured there
        //     2026-12-01, 1.7x).
        if (mode < 0 && isAmpere() && isIqType(type)) {
            bool explicitInt8 = false;
            if (isSm86()) {
                for (const Int8ShapeVerdict &v: kSm86Int8FasterShapes) {
                    if (v.type == type && v.rows == rows && v.cols == cols) {
                        explicitInt8 = true;
                        break;
                    }
                }
            }
            if (!explicitInt8) {
                // The fp16 table is consulted for IQ shapes on Ampere because
                // the Orin (sm_87) measured cuBLAS winning on its small
                // i-quants.  sm_86 measured the opposite for the same shapes --
                // 7B iq3_xxs / iq2_s attn 3584x3584 are int8-faster on a 3090
                // (the 2026-11-29 A/B, +25% whole-model) -- so the table's IQ
                // verdict must not reach sm_86.  It only became visible when
                // a8bcbea started handing attention twins out first: with a
                // twin present the engine actually takes the fp16 path.
                if (isSm86()) return true;
                for (const Int8ShapeVerdict &v: kFp16FasterShapes) {
                    if (v.type == type && v.rows == rows && v.cols == cols) {
                        return false;
                    }
                }
                return true;
            }
        }
        if (mode < 0 && isSm86()) {
            for (const Int8ShapeVerdict &v: kSm86Int8FasterShapes)
                if (v.type == type && v.rows == rows && v.cols == cols) return true;
        }
        // Q6_K, the two shapes the 3090 measured (+7.3/+7.7%: 9B pp512
        // 3 598 -> 3 876 GPU0, 4 050 -> 4 347 GPU1).  Explicit rows, not
        // "all Q6_K": lm_head 248 320 x 4 096 and other checkpoints' Q6_K rows
        // were never measured.  sm_86 only -- sm_75 keeps the table verdict.
        constexpr Int8ShapeVerdict kInt8FasterOnSm86[] = {
                {kTypeQ6K_, 8192, 4096},
                {kTypeQ6K_, 4096, 12288},
        };
        if (mode < 0 && isSm86()) {
            for (const Int8ShapeVerdict &v: kInt8FasterOnSm86)
                if (v.type == type && v.rows == rows && v.cols == cols) return true;
        }
        for (const Int8ShapeVerdict &v: kFp16FasterShapes)
            if (v.type == type && v.rows == rows && v.cols == cols) return false;
        if (mode < 0 && isAmpere() && isIqType(type)) return true;
        return true;
    }

    void int8GemmSetQ8Enabled(bool enabled) { g_q8GemmEnabled = enabled; }


    // Types this file has stream-k kernels for.  Callers that allocate fp16
    // prefill twins must ask this, not int8GemmPreferred(): that predicate only
    // says which path is faster, and it answers "int8" for Q2_K/Q3_K, which
    // have no kernel here at all.
    // True on sm_86 only.  The twin skip it gates was measured there; on sm_75
    // stripping the FFN twins costs prefill (4B Q4_K_M 4 212 -> 3 891,
    // 7B iq2_s 2 766 -> 2 531 on the 2080 Ti, 2026-12-02).
    // ctx().cc is major*100 + minor*10 (860 for sm_86, 750 for sm_75); the old
    // major*100 + minor encoding made 806, and comparing it with 860 was never
    // true, which silently disabled the twin skip on every card: the 7B Q4_K
    // lost 3% (5 324 -> 5 166) and 8.7 GB of dead FFN twins came back (RTX
    // 3090, 2026-12-02).  Use the local predicate.
    bool int8GemmIsSm86() { return isSm86(); }

    // Architectures where an i-quant projection that routes to int8 must NOT hold
    // an fp16 twin.  This is every Ampere-or-newer part, not just sm_86: the
    // Orin Nano (sm_87) allocates the twins, never reads them (its FFN runs
    // int8) and the waste starved the attention matrices -- 24 unused twins,
    // 0.5 GB, on an 8 GB board, measured 2026-12-02.  sm_75 keeps its twins:
    // stripping them there costs prefill (7B iq2_s 2 766 -> 2 531).
    // The range is [800, 900) in this encoding (see GpuCaps.hpp), which is what
    // `major == 8` meant: Ampere proper, Orin, and Ada.
    // Ampere only: sm_90/sm_100/sm_120 were never measured, and this gates both
    // the twin skip and the attention-first budget order, so widening it would
    // ship an unmeasured behaviour to Hopper/Blackwell.
    bool int8GemmTwinSkipArch() {
        return tinycoder::gpu::archPolicyForCc(ctx().cc).twinSkip;
    }

    bool int8GemmTypeUsable(uint32_t type) {
        if (!int8GemmAvailable()) return false;
        // Arch / mode gates first: IQ2_XS is refused on sm_75 on purpose (int8
        // measured 2 625 pp512 there against 2 784 for the fp16 fallback) and
        // Q8_0 has a model-level A/B switch.  The uploader calls this same
        // function to decide whether a matrix can go without its fp16 twin, so
        // the routing decision and the GEMM cannot disagree.
        if (type == kTypeIQ2XS_) return iq2xsInt8Enabled();
        if (type == kTypeQ8_0_) return g_q8GemmEnabled;
        // IQ4_XS is handled by int8Gemm for the prefill path but deliberately
        // stays out of this predicate so the uploader's fp16-twin and decode
        // decisions are unchanged (int8Gemv has no IQ4_XS kernel).
        return type == kTypeQ4_1_ || type == kTypeQ4K_ || type == kTypeQ5K_ ||
               type == kTypeQ6K_ || type == kTypeQ8_0_ || type == kTypeIQ2S_ ||
               type == kTypeIQ3XXS_ ||
               type == kTypeIQ3S_ || type == kTypeIQ2XS_ ||
               type == kTypePQ2_0_ || type == kTypePTQ1_0_;
    }

    static bool int8GemmLaunch(int type, const void *w, const int *yq,
                               float *out, uint32_t seqLen, uint32_t rows,
                               uint32_t cols, uint32_t blocksPerRow,
                               void *stream, int forcedTileX = 0,
                               int forcedBlocks = 0) {
        const Int8Ctx &c = ctx();
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        int tileX = 128;
        if (seqLen < 64 || gemmSmemBytes(128, type) > static_cast<size_t>(c.smpbo))
            tileX = 64;
        if (const char *mx = std::getenv("TINYCODER_INT8_GEMM_X")) {
            const int v = std::atoi(mx);
            if (v == 32 || v == 64 || v == 128) tileX = v;
        }
        if (seqLen < 32 || gemmSmemBytes(64, type) > static_cast<size_t>(c.smpbo))
            tileX = 32;
        // Q8_0 underfilled shapes: 512x512 is only 16 tiles at tileX=128 on a
        // 68-SM card.  A smaller activation tile raises the block count without
        // the fill-grid fixup traffic; measured 818.2 vs 790.3 pp512 on the
        // Qwen4 dense at tileX=32 versus 128 (tileX=64 neutral).  The explicit
        // TINYCODER_INT8_GEMM_X override still wins.
        if (type == kTypeQ8_0_ &&
            std::getenv("TINYCODER_INT8_GEMM_X") == nullptr && tileX > 32) {
            const int nty = (static_cast<int>(rows) + 127) / 128;
            const int nt =
                    ((static_cast<int>(seqLen) + tileX - 1) / tileX) * nty;
            if (nt < c.nsm) tileX = 32;
        }
        if (forcedTileX == 32 || forcedTileX == 64 || forcedTileX == 128) {
            if (gemmSmemBytes(forcedTileX, type) <= static_cast<size_t>(c.smpbo))
                tileX = forcedTileX;
        }
        if (!setSmemAttr(tileX, type)) {
            noteInt8Fallback("cannot raise the dynamic-smem limit", type, rows, cols, seqLen);
            return false;
        }

        const int ntx = (static_cast<int>(seqLen) + tileX - 1) / tileX;
        const int nty = (static_cast<int>(rows) + 127) / 128;
        const int ntiles = ntx * nty;
        // Stream-k splits the tile space across `nblocks`.  The baseline uses one
        // block per SM; that is 8 warps/SM and can leave the memory system
        // under-driven for the 128-row tiles.  Tunable via
        // TINYCODER_INT8_GEMM_BLOCKS (1 = baseline behaviour).
        // Q8_0 wants one block per tile: stream-k splitting costs it the fixup
        // round-trip and measured 2,497 -> 2,828 pp512 (9B q8_0) when the block
        // count reaches ntiles.  The K-quant and IQ kernels are unaffected or
        // regress (iq3_xxs 2,745 -> 2,552), so this stays Q8_0-only.
        // PQ2_0 wants ONE block per SM: with the cheap byte_perm decode the
        // stream-k k-split only adds the fixup round-trip.  Measured pp512:
        // B=1 823.4, B=2 787.7, B=4 770.6, B=8 756.6, B=16 707.1, B=32 631.4.
        // (Q8_0 separately wants 8; the two types disagree.)
        int blocksPerSm = type == kTypeQ8_0_ ? 8 : 1;
        if (const char *bm = std::getenv("TINYCODER_INT8_GEMM_BLOCKS")) {
            const int v = std::atoi(bm);
            // Raised from 4: with blocksPerSm >= ceil(ntiles/nSM) the block count
            // reaches ntiles, so no tile is split and the stream-k fixup traffic
            // disappears (each block owns whole tiles).
            if (v >= 1 && v <= 64) blocksPerSm = v;
        }
        // Per-call hint (qwen3 FFN gate/up): the 17408x5120 Q4_K shapes
        // measured 3.5-5% faster at blocksPerSm=8 on sm_75, while the
        // 5120x17408 down projection loses at that count, so only the gate/up
        // calls pass it.  Explicit hint wins like the tile hint above.
        if (forcedBlocks >= 1 && forcedBlocks <= 64) blocksPerSm = forcedBlocks;
        const int nmax = c.nsm * blocksPerSm;
        // Stream-k may legitimately ask for MORE blocks than there are tiles:
        // the continuous k-block partition then splits a tile's k range across
        // blocks and `int8GemmFixup*` folds the partial sums.  Clamping to
        // `ntiles` instead leaves thin output matrices on a fraction of the
        // card: the 7B GQA k/v projections are 512 rows x 512 tokens = 4x4 =
        // 16 tiles, i.e. 16 of 68 SMs, measured at 12.95 TFLOPS against 55.1
        // for a shape that fills the grid.  `TINYCODER_INT8_GEMM_FILL=0`
        // restores the old clamp.
        // Q8_0 underfilled shapes (Ornith dense/experts: e.g. 512 rows x 512
        // tokens = 16 tiles on 82 SMs) measured 2,828 vs 2,497 pp512 when the
        // block count clamps to ntiles: filling the grid k-splits each tile
        // across hundreds of blocks and pays the fixup round-trip for a tiny
        // GEMM.  Keep the old fill-grid default for the other quant types
        // (where it was measured) and clamp Q8_0 to ntiles unless the env
        // explicitly overrides.
        static const int fillGridEnv = [] {
            const char *e = std::getenv("TINYCODER_INT8_GEMM_FILL");
            if (e == nullptr) return -1;
            return e[0] != '0' ? 1 : 0;
        }();
        const bool fillGrid = fillGridEnv >= 0
                                      ? (fillGridEnv != 0)
                                      : (type != kTypeQ8_0_);
        const bool underfilled = ntiles < nmax;
        int nblocks = !underfilled ? nmax : (fillGrid ? nmax : ntiles);
        static const int tpEnv = [] {
            const char *e = std::getenv("TINYCODER_INT8_GEMM_TP");
            if (e == nullptr) return -1;
            return (e[0] == '0') ? 0 : 1;
        }();
        const bool tpDefault =
                (type == kTypePQ2_0_ || type == kTypePTQ1_0_);
        const bool tpOn = tpEnv >= 0 ? (tpEnv != 0) : tpDefault;
        if (tpOn && ntiles >= nmax) nblocks = ntiles;
        const size_t fixBytes =
                static_cast<size_t>(nblocks) * tileX * 128u * sizeof(float);
        const int dev = currentDevice();
        if (dev < 0 || !ensure(g_fixup[dev], g_fixupBytes[dev], fixBytes)) return false;

        if (!launchSk(tileX, type, w, yq, out,
                      static_cast<int>(cols), static_cast<int>(rows),
                      static_cast<int>(seqLen), static_cast<int>(blocksPerRow),
                      static_cast<float *>(g_fixup[dev]), nblocks, ntiles, s)) {
            return false;
        }
        return true;
    }

    bool int8Gemm(int type, const void *w, const float *x, float *out,
                  uint32_t seqLen, uint32_t rows, uint32_t cols,
                  uint32_t blocksPerRow, void *stream, int blocksPerSm) {
        if (!int8GemmAvailable()) return false;
        if (std::getenv("TINYCODER_INT8_DBG") != nullptr)
            std::fprintf(stderr, "[int8] call type=%u k=%u n=%u m=%u\n", type,
                         cols, rows, seqLen);
        // IQ2_XS (the 7B `iq2_s` gate/up) has a loader and a trait, but its
        // stream-k kernels were never wired into this dispatch, so the type was
        // refused and those projections ran the fp16 fallback.  The int8 route
        // measured 2 625 pp512 on the 2080 Ti against 2 784 for the fallback,
        // so it stays off on sm_75; on Ampere it is the candidate for the 7B
        // `iq2_s` prefill gap and is on by default.  A/B:
        // TINYCODER_IQ2XS_INT8=0 forces the old fallback, =1 forces int8.
        // One gate for "would int8Gemm accept this type on THIS device":
        // supported-type list + per-arch IQ2_XS rule + the Q8_0 A/B switch.
        if (type != kTypeIQ4XS_ && !int8GemmTypeUsable(type)) return false;
        // Kept as an A/B switch only.  The "broken sm_75 Q80 tile loader"
        // (illegal access on Ornith-9B-Q8_0) was not a Q8_0 defect: it was the
        // partial-row-tile read refused a few lines below, and it hit whichever
        // type had a row count that was not a multiple of 128.
        if (type == kTypeQ8_0_ && !g_q8GemmEnabled) return false;
        if (type == kTypeQ6K_ && !q6kInt8Enabled()) {
            noteInt8Fallback("Q6_K int8 path disabled by TINYCODER_INT8_Q6K", type,
                             rows, cols, seqLen);
            return false;
        }
        if (seqLen < 8 || rows == 0 || cols == 0) {
            noteInt8Fallback("seqLen/rows/cols below the int8 floor", type, rows,
                             cols, seqLen);
            return false;
        }
        // The dense stream-k wrappers (GemmEntry.cu) instantiate
        // need_check=false: neither the tile loader nor the write-back clamps
        // its row index (i), because the checked variant is not compiled for
        // them.  A row count that is not a whole 128-row tile therefore reads
        // past the weight tensor and writes rows 48..127 over the NEXT token's
        // rows 0..79.  Reproduced on the reference box with the 48-row
        // ssm_alpha Q8_0 tensor (relRMS 1.0e3) and synthetically at n=48/127/129
        // Q6_K; n=128 is exact (tools/int8_gemm_shape_probe pins all four).
        // compute-sanitizer names the read: "128 bytes before the nearest
        // allocation" for n=48, i.e. past the end of the weight buffer.  Refuse
        // the shape instead of corrupting the output; the integer fallback is
        // correct, and the engine serves these small GDN alpha/beta maps from
        // int8Gemv, not from here.
        if ((rows & 127u) != 0u) {
            noteInt8Fallback("rows is not a multiple of the 128-row tile", type,
                             rows, cols, seqLen);
            return false;
        }
        // The activation quantizer packs one Q8_1 block per 32 values and writes
        // them in 128-value groups; a partial final group is simply not read by
        // the kernel (it loops k/qk weight blocks, i.e. floor(k/128) groups for
        // every type that reaches this point).  So K only has to be a multiple
        // of 128, not of 512: Inkling's 2304 = 18*128 and 1152 = 9*128 dense
        // projections are aligned, and their quantized rows are exactly
        // (cols/128)*144 bytes, which is what yBytes below allocates.
        // M (seqLen) is rounded up to a whole 128-row tile and the tail rows
        // are zeroed: the stream-k tile loader reads a full tile's Q8_1 rows,
        // so padding the scratch (cheap) keeps the loader branch-free.  A
        // per-row clamp used to live in int8MatmulProcessTile and cost ~4% on
        // the full-tile prefill.
        if ((cols & 127u) != 0u) {
            noteInt8Fallback("cols is not a multiple of 128", type, rows, cols,
                             seqLen);
            return false;
        }

        const Int8Ctx &c = ctx();
        const int dev = currentDevice();
        if (dev < 0) {
            noteInt8Fallback("no CUDA device for the int8 activation scratch", type, rows,
                             cols, seqLen);
            return false;
        }
        void *&yq = g_yq[dev];
        size_t &yqBytes = g_yqBytes[dev];
        const uint32_t yRowBytes = (cols / 128u) * 144u;
        const uint32_t paddedSeq = (seqLen + 127u) & ~127u;
        const size_t yBytes = static_cast<size_t>(paddedSeq) * yRowBytes;
        if (!ensure(yq, yqBytes, yBytes)) {
            noteInt8Fallback("cannot allocate the Q8_1 activation scratch", type,
                             rows, cols, seqLen);
            return false;
        }

        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        if (type == kTypeQ6K_ || type == kTypeQ8_0_ || type == kTypeIQ2S_ ||
            type == kTypeIQ2XS_ || type == kTypeIQ3XXS_ ||
            type == kTypeIQ3S_ || type == kTypeIQ4XS_ || type == kTypePQ2_0_ ||
            type == kTypePTQ1_0_) {
            int8QuantizeQ8D4(
                    x, nullptr, yq, type, static_cast<int64_t>(cols),
                    static_cast<int64_t>(cols), 0, 0, static_cast<int64_t>(cols),
                    static_cast<int64_t>(seqLen), 1, 1, static_cast<void *>(s));
        } else {
            int8QuantizeQ8Ds4(
                    x, nullptr, yq, type, static_cast<int64_t>(cols),
                    static_cast<int64_t>(cols), 0, 0, static_cast<int64_t>(cols),
                    static_cast<int64_t>(seqLen), 1, 1, static_cast<void *>(s));
        }
        const cudaError_t qerr = cudaGetLastError();
        if (qerr != cudaSuccess) {
            latchCudaFault("int8 activation quantize", qerr);
            if (const char *dbg = std::getenv("TINYCODER_INT8_DBG"); dbg != nullptr)
                std::fprintf(stderr,
                             "[int8] quantize launch error: %s (type=%u k=%u n=%u m=%u)\n",
                             cudaGetErrorString(qerr), type, cols, rows, seqLen);
            noteInt8Fallback("activation quantize launch failed", type, rows,
                             cols, seqLen);
            return false;
        }
        if (paddedSeq > seqLen) {
            // The quantizer wrote seqLen rows; the tile loader may read the
            // whole last tile.  Zeroing the tail keeps those reads
            // deterministic (their outputs are dropped by the write-back).
            const cudaError_t merr = cudaMemsetAsync(
                    static_cast<char *>(yq) +
                            static_cast<size_t>(seqLen) * yRowBytes,
                    0, static_cast<size_t>(paddedSeq - seqLen) * yRowBytes, s);
            if (merr != cudaSuccess) {
                noteInt8Fallback("cannot zero the padded activation tail", type,
                                 rows, cols, seqLen);
                return false;
            }
        }

        return int8GemmLaunch(type, w, static_cast<const int *>(yq), out,
                              seqLen, rows, cols, blocksPerRow, stream, 0,
                              blocksPerSm);
    }

    bool int8GemmQ8(int type, const void *w, const void *yq, float *out,
                    uint32_t seqLen, uint32_t rows, uint32_t cols,
                    uint32_t blocksPerRow, void *stream) {
        if (!int8GemmAvailable()) return false;
        if (type != kTypeIQ4XS_ && !int8GemmTypeUsable(type)) return false;
        if (type == kTypeQ8_0_ && !g_q8GemmEnabled) return false;
        if (type == kTypeQ6K_ && !q6kInt8Enabled()) return false;
        if (seqLen < 8 || rows == 0 || cols == 0 || yq == nullptr)
            return false;
        if ((rows & 127u) != 0u || (cols & 127u) != 0u) return false;
        return int8GemmLaunch(type, w, static_cast<const int *>(yq), out,
                              seqLen, rows, cols, blocksPerRow, stream);
    }

    bool int8GemmQ8TileX(int type, const void *w, const void *yq, float *out,
                         uint32_t seqLen, uint32_t rows, uint32_t cols,
                         uint32_t blocksPerRow, int tileX, void *stream) {
        if (!int8GemmAvailable()) return false;
        if (type != kTypeIQ4XS_ && !int8GemmTypeUsable(type)) return false;
        if (type == kTypeQ8_0_ && !g_q8GemmEnabled) return false;
        if (type == kTypeQ6K_ && !q6kInt8Enabled()) return false;
        if (seqLen < 8 || rows == 0 || cols == 0 || yq == nullptr) return false;
        if ((rows & 127u) != 0u || (cols & 127u) != 0u) return false;
        if (tileX != 32 && tileX != 64 && tileX != 128) return false;
        return int8GemmLaunch(type, w, static_cast<const int *>(yq), out,
                              seqLen, rows, cols, blocksPerRow, stream, tileX);
    }

    bool int8QuantizeSiluActivations(const float *gate, const float *up, void *yq,
                                     uint32_t rows, uint32_t cols,
                                     uint32_t rowStride, void *stream) {
        if (!int8GemmAvailable() || gate == nullptr || up == nullptr || yq == nullptr ||
            rows == 0 || cols == 0)
            return false;
        if ((rows & 127u) != 0u || (cols & 127u) != 0u) return false;
        if (rowStride == 0) rowStride = cols;
        if (rowStride < cols) return false;
        int8QuantizeSiluQ8Ds4(gate, up, yq, static_cast<int64_t>(cols),
                              static_cast<int64_t>(rowStride),
                              static_cast<int64_t>(rows), stream);
        return cudaGetLastError() == cudaSuccess;
    }

    bool int8QuantizeSigmoidActivations(const float *a, const float *gate,
                                        void *yq, uint32_t rows, uint32_t cols,
                                        uint32_t gateStride, void *stream) {
        if (!int8GemmAvailable() || a == nullptr || gate == nullptr || yq == nullptr ||
            rows == 0 || cols == 0)
            return false;
        if ((rows & 127u) != 0u || (cols & 127u) != 0u) return false;
        if (gateStride == 0) gateStride = cols;
        if (gateStride < cols) return false;
        int8QuantizeSigmoidQ8Ds4(a, gate, yq, static_cast<int64_t>(cols),
                                 static_cast<int64_t>(gateStride),
                                 static_cast<int64_t>(rows), stream);
        return cudaGetLastError() == cudaSuccess;
    }

    bool int8QuantizeActivations(int type, const float *x, void *yq,
                                 uint32_t rows, uint32_t cols, void *stream) {
        if (!int8GemmAvailable() || x == nullptr || yq == nullptr || rows == 0 ||
            cols == 0)
            return false;
        if ((rows & 127u) != 0u || (cols & 127u) != 0u) return false;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        if (type == kTypeQ6K_ || type == kTypeQ8_0_ || type == kTypeIQ2S_ ||
            type == kTypeIQ2XS_ || type == kTypeIQ3XXS_ ||
            type == kTypeIQ3S_ || type == kTypeIQ4XS_ ||
            type == kTypePQ2_0_ || type == kTypePTQ1_0_) {
            int8QuantizeQ8D4(x, nullptr, yq, type, static_cast<int64_t>(cols),
                             static_cast<int64_t>(cols), 0, 0,
                             static_cast<int64_t>(cols),
                             static_cast<int64_t>(rows), 1, 1,
                             static_cast<void *>(s));
        } else {
            int8QuantizeQ8Ds4(x, nullptr, yq, type, static_cast<int64_t>(cols),
                              static_cast<int64_t>(cols), 0, 0,
                              static_cast<int64_t>(cols),
                              static_cast<int64_t>(rows), 1, 1,
                              static_cast<void *>(s));
        }
        return cudaGetLastError() == cudaSuccess;
    }

    namespace {
        // Per device for the same reason as g_yq: the two-card split can have
        // both cards' GEMV scratch live from one host thread.
        thread_local void *g_mvq[16] = {};
        thread_local size_t g_mvqBytes[16] = {};

        void *mvqGet(size_t need) {
            const int dev = currentDevice();
            if (dev < 0 || !ensure(g_mvq[dev], g_mvqBytes[dev], need)) return nullptr;
            return g_mvq[dev];
        }
    }// namespace

    void int8GemvReserve(uint32_t cols, uint32_t seqLen) {
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const size_t need =
                static_cast<size_t>(seqLen) * (colsPadded / 32u) * 36u;
        (void) mvqGet(need);
    }

    extern "C" __global__ void gemvIQ3XXSF32Row4(
            const void *vx, const void *vy, float *dst, int ncols, int nrows,
            int strideY);

    extern "C" __global__ void gemvIQ2XSFusedGUF32PlainCuda1(
            const void *vg, const void *vu, const void *vy, float *gout,
            float *uout, int ncols, int nrows, int strideY);

    extern "C" __global__ void gemvIQ3XXSFusedGUF32PlainCuda1(
            const void *vg, const void *vu, const void *vy, float *gout,
            float *uout, int ncols, int nrows, int strideY);

    extern "C" __global__ void gemvQ4KFusedGUF32PlainCuda1(
            const void *vg, const void *vu, const void *vy, float *gout,
            float *uout, int ncols, int nrows, int strideY);

    extern "C" __global__ void gemvQ6KF32W8(
            const void *vx, const void *vy, float *dst, int ncols, int nrows,
            int strideY);

    bool int8GemvDualQ4K(const void *wg, const void *wu, const float *x,
                         float *gout, float *uout, uint32_t rows,
                         uint32_t cols, void *stream) {
        if (!int8GemmAvailable() || rows == 0 || (cols & 255u) != 0)
            return false;
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const size_t need = static_cast<size_t>(colsPadded / 32u) * 36u;
        void *const mvq = mvqGet(need);
        if (mvq == nullptr) return false;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        gemvLaunchQuantizeQ8F32(x, mvq, static_cast<int>(cols),
                                static_cast<int>(colsPadded), 1,
                                static_cast<void *>(s));
        gemvQ4KFusedGUF32PlainCuda1<<<dim3((rows + 3) / 4), dim3(32, 4), 0, s>>>(
                wg, wu, mvq, gout, uout, static_cast<int>(cols),
                static_cast<int>(rows), 0);
        return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
    }

    bool int8GemvDualIQ2XS(const void *wg, const void *wu, const float *x,
                           float *gout, float *uout, uint32_t rows,
                           uint32_t cols, void *stream) {
        if (!int8GemmAvailable() || rows == 0 || cols == 0 ||
            (cols & 255u) != 0)
            return false;
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const size_t need = static_cast<size_t>(colsPadded / 32u) * 36u;
        void *const mvq = mvqGet(need);
        if (mvq == nullptr) return false;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        gemvLaunchQuantizeQ8F32(x, mvq, static_cast<int>(cols),
                                static_cast<int>(colsPadded), 1,
                                static_cast<void *>(s));
        gemvIQ2XSFusedGUF32PlainCuda1<<<dim3((rows + 3) / 4), dim3(32, 4), 0, s>>>(
                wg, wu, mvq, gout, uout, static_cast<int>(cols),
                static_cast<int>(rows), 0);
        return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
    }

    bool int8GemvDualIQ3(const void *wg, const void *wu, const float *x,
                         float *gout, float *uout, uint32_t rows,
                         uint32_t cols, void *stream) {
        if (!int8GemmAvailable() || rows == 0 || cols == 0 ||
            (cols & 255u) != 0)
            return false;
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const size_t need = static_cast<size_t>(colsPadded / 32u) * 36u;
        void *const mvq = mvqGet(need);
        if (mvq == nullptr) return false;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        gemvLaunchQuantizeQ8F32(x, mvq, static_cast<int>(cols),
                                static_cast<int>(colsPadded), 1,
                                static_cast<void *>(s));
        gemvIQ3XXSFusedGUF32PlainCuda1<<<dim3((rows + 3) / 4), dim3(32, 4), 0, s>>>(
                wg, wu, mvq, gout, uout, static_cast<int>(cols),
                static_cast<int>(rows), 0);
        return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
    }

    bool int8GemvExpert(int type, const void *w, const float *x, float *out,
                        uint32_t rowsPer, uint32_t cols, const int32_t *idx,
                        uint32_t nUsed, uint32_t xStride, void *stream) {
        if (!int8GemmAvailable()) return false;
        if (rowsPer == 0 || cols == 0 || nUsed == 0 || idx == nullptr)
            return false;
        // xStride 0: every expert reads the same activation row (gate/up).
        // xStride == cols: the per-expert rows are contiguous (down).
        if (xStride != 0 && xStride != cols) return false;
        // Honour the Q6_K escape hatch on the expert path too: leaving it on
        // only in the GEMV made TINYCODER_INT8_Q6K=0 a prefill-only workaround.
        if (type == kTypeQ6K_ && !q6kInt8Enabled()) return false;
        const uint32_t rows = rowsPer * nUsed;
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const uint32_t quantRows = (xStride == 0) ? 1u : nUsed;
        const size_t need = static_cast<size_t>(quantRows) *
                            (colsPadded / 32u) * 36u;
        void *const mvq = mvqGet(need);
        if (mvq == nullptr) return false;

        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        gemvLaunchQuantizeQ8F32(x, mvq, static_cast<int>(cols),
                                static_cast<int>(colsPadded),
                                static_cast<int>(quantRows),
                                static_cast<void *>(s));
        if (checkCudaLaunch("int8 gemv launch") != cudaSuccess) return false;
        const int strideY =
                (xStride == 0) ? 0 : static_cast<int>(colsPadded / 32u);
        switch (type) {
            case kTypeQ4K_:
                gemvLaunchExpertQ4K(w, mvq, out, static_cast<int>(cols),
                                    static_cast<int>(rows), strideY, idx,
                                    static_cast<int>(rowsPer), s);
                break;
            case kTypeQ5K_:
                gemvLaunchExpertQ5K(w, mvq, out, static_cast<int>(cols),
                                    static_cast<int>(rows), strideY, idx,
                                    static_cast<int>(rowsPer), s);
                break;
            case kTypeQ6K_:
                gemvLaunchExpertQ6K(w, mvq, out, static_cast<int>(cols),
                                    static_cast<int>(rows), strideY, idx,
                                    static_cast<int>(rowsPer), s);
                break;
            case kTypeQ8_0_:
                gemvLaunchExpertQ80(w, mvq, out, static_cast<int>(cols),
                                    static_cast<int>(rows), strideY, idx,
                                    static_cast<int>(rowsPer), s);
                break;
            case kTypeIQ2XS_:
                gemvLaunchExpertIQ2XS(w, mvq, out, static_cast<int>(cols),
                                      static_cast<int>(rows), strideY, idx,
                                      static_cast<int>(rowsPer), s);
                break;
            case kTypeIQ2S_:
                gemvLaunchExpertIQ2S(w, mvq, out, static_cast<int>(cols),
                                     static_cast<int>(rows), strideY, idx,
                                     static_cast<int>(rowsPer), s);
                break;
            case kTypeIQ3S_:
                gemvLaunchExpertIQ3S(w, mvq, out, static_cast<int>(cols),
                                     static_cast<int>(rows), strideY, idx,
                                     static_cast<int>(rowsPer), s);
                break;
            case kTypeIQ3XXS_:
                gemvLaunchExpertIQ3XXS(w, mvq, out, static_cast<int>(cols),
                                       static_cast<int>(rows), strideY, idx,
                                       static_cast<int>(rowsPer), s);
                break;
            case 42:// Q2_0, the expert-down type on the IQ2_XXS checkpoint
                gemvLaunchExpertQ20(w, mvq, out, static_cast<int>(cols),
                                    static_cast<int>(rows), strideY, idx,
                                    static_cast<int>(rowsPer), s);
                break;
            // IQ2_XXS / IQ1_S: the routed gate/up experts of the Inkling
            // IQ2_XXS checkpoint.  Same expert index, same Q8_1 activation
            // buffer and same launch shape as the types above; only the
            // dot-product body differs (gemv/GemvExpertIq.cu).
            case kTypeIQ2XXS_:
                gemvLaunchExpertIQ2XXS(w, mvq, out, static_cast<int>(cols),
                                       static_cast<int>(rows), strideY, idx,
                                       static_cast<int>(rowsPer), s);
                break;
            case kTypeIQ1S_:
                gemvLaunchExpertIQ1S(w, mvq, out, static_cast<int>(cols),
                                     static_cast<int>(rows), strideY, idx,
                                     static_cast<int>(rowsPer), s);
                break;
            default:
                return false;
        }
        return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
    }

    // Gate/up counterpart of int8GemvExpert, four rows per warp.
    //
    // The one-row kernel launches one block per output row, so 18432 blocks per
    // gate/up call each re-read the same Q8_1 activation row through a
    // four-warp reduction.  This entry serves only the shared-activation shape
    // (every expert reads the same row), which is exactly gate/up; it quantizes
    // that row once with the same gemvLaunchQuantizeQ8F32 and launches the
    // 4-rows-per-warp kernel in gemv/GemvExpertIq.cu.  The prefill path keeps
    // calling int8GemvExpert, so its arithmetic is untouched.
    bool int8GemvExpert4(int type, const void *w, const float *x, float *out,
                         uint32_t rowsPer, uint32_t cols, const int32_t *idx,
                         uint32_t nUsed, void *stream) {
        if (!int8GemmAvailable()) return false;
        if (rowsPer == 0 || cols == 0 || nUsed == 0 || idx == nullptr)
            return false;
        if (type != kTypeIQ2XXS_ && type != kTypeIQ2XS_ &&
            type != kTypeIQ2S_ && type != kTypeIQ1S_)
            return false;
        // One quant block per 256 weights is what the kernel strides over.
        if ((cols & 255u) != 0u) return false;
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const size_t need = static_cast<size_t>(colsPadded / 32u) * 36u;
        void *const mvq = mvqGet(need);
        if (mvq == nullptr) return false;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        gemvLaunchQuantizeQ8F32(x, mvq, static_cast<int>(cols),
                                static_cast<int>(colsPadded), 1,
                                static_cast<void *>(s));
        if (checkCudaLaunch("int8 gemv launch") != cudaSuccess) return false;
        const int rows = static_cast<int>(rowsPer * nUsed);
        const int c = static_cast<int>(cols);
        const int rp = static_cast<int>(rowsPer);
        switch (type) {
            case kTypeIQ2XXS_:
                gemvLaunchExpert4IQ2XXS(w, mvq, out, c, rows, idx, rp, s);
                break;
            case kTypeIQ2XS_:
                gemvLaunchExpert4IQ2XS(w, mvq, out, c, rows, idx, rp, s);
                break;
            case kTypeIQ2S_:
                gemvLaunchExpert4IQ2S(w, mvq, out, c, rows, idx, rp, s);
                break;
            case kTypeIQ1S_:
                gemvLaunchExpert4IQ1S(w, mvq, out, c, rows, idx, rp, s);
                break;
            default:
                return false;
        }
        return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
    }

    // ---- pre-quantized activation variants -------------------------------
    //
    // The decode graph runs six projections over the same normalized hidden row
    // (q, kv_a, the routed gate/up and the shared expert's gate/up).  Each
    // int8Gemv call re-quantizes that row; these entries let the caller
    // quantize once and pay six launches instead of twelve.  Numerics are
    // identical: same kernel, same Q8_1 buffer layout.
    uint32_t int8GemvQuantRowBytes(uint32_t cols) {
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        return (colsPadded / 32u) * 36u;
    }

    void int8GemvQuantize(const float *x, void *q81, uint32_t cols, uint32_t rows,
                          void *stream) {
        if (!int8GemmAvailable() || x == nullptr || q81 == nullptr || cols == 0 ||
            rows == 0)
            return;
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        gemvLaunchQuantizeQ8F32(x, q81, static_cast<int>(cols),
                                static_cast<int>(colsPadded), static_cast<int>(rows),
                                stream);
    }

    bool int8GemvQ8(int type, const void *w, const void *q81, float *out,
                    uint32_t rows, uint32_t cols, void *stream) {
        if (!int8GemmAvailable() || w == nullptr || q81 == nullptr || rows == 0 ||
            cols == 0)
            return false;
        if (type != kTypeQ4K_ && type != kTypeQ5K_ && type != kTypeQ6K_ &&
            type != kTypeQ8_0_ && type != kTypeQ2K_ && type != kTypeQ3K_ &&
            type != kTypeIQ2S_ && type != kTypeIQ2XS_ && type != kTypeIQ3S_ &&
            type != kTypeIQ3XXS_)
            return false;
        if (type == kTypeQ6K_ && !q6kInt8Enabled()) return false;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        const int c = static_cast<int>(cols);
        const int r = static_cast<int>(rows);
        const int strideY = static_cast<int>(int8GemvQuantRowBytes(cols) / 36u);
        const int strideDst = r;
        switch (type) {
            case kTypeQ4K_:
                gemvLaunchQ4KF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeQ5K_:
                gemvLaunchQ5KF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeQ6K_:
                gemvLaunchQ6KF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeQ8_0_:
                gemvLaunchQ80F32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeQ2K_:
                gemvLaunchQ2KF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeQ3K_:
                gemvLaunchQ3KF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeIQ2S_:
                gemvLaunchIQ2SF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeIQ2XS_:
                gemvLaunchIQ2XSF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeIQ3S_:
                gemvLaunchIQ3SF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            case kTypeIQ3XXS_:
                gemvLaunchIQ3XXSF32Plain(w, q81, out, c, r, strideY, strideDst, 1, s);
                break;
            default:
                return false;
        }
        {
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[int8gemv] type=%d rows=%u cols=%u err=%s\n",
                             (int) type, rows, cols, cudaGetErrorString(e));
                return false;
            }
        }
        return true;
    }

    bool int8GemvExpertQ8(int type, const void *w, const void *q81, float *out,
                          uint32_t rowsPer, uint32_t cols, const int32_t *idx,
                          uint32_t nUsed, uint32_t xStride, void *stream) {
        if (!int8GemmAvailable() || w == nullptr || q81 == nullptr ||
            rowsPer == 0 || cols == 0 || nUsed == 0 || idx == nullptr)
            return false;
        if (xStride != 0 && xStride != cols) return false;
        if (type == kTypeQ6K_ && !q6kInt8Enabled()) return false;
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        const int strideY = (xStride == 0) ? 0 : static_cast<int>(colsPadded / 32u);
        const int rows = static_cast<int>(rowsPer * nUsed);
        const int c = static_cast<int>(cols);
        const int rp = static_cast<int>(rowsPer);
        switch (type) {
            case kTypeQ4K_:
                gemvLaunchExpertQ4K(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            case kTypeQ5K_:
                gemvLaunchExpertQ5K(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            case kTypeQ6K_:
                gemvLaunchExpertQ6K(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            case kTypeQ8_0_:
                gemvLaunchExpertQ80(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            case kTypeIQ2S_:
                gemvLaunchExpertIQ2S(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            case kTypeIQ2XS_:
                gemvLaunchExpertIQ2XS(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            case kTypeIQ3S_:
                gemvLaunchExpertIQ3S(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            case kTypeIQ3XXS_:
                gemvLaunchExpertIQ3XXS(w, q81, out, c, rows, strideY, idx, rp, s);
                break;
            default:
                return false;
        }
        return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
    }

    bool int8Gemv(int type, const void *w, const float *x, float *out,
                  uint32_t seqLen, uint32_t rows, uint32_t cols, void *stream) {
        if (!int8GemmAvailable()) return false;
        if (seqLen == 0 || seqLen > 8 || rows == 0 || cols == 0) return false;
        if (type != kTypeQ4K_ && type != kTypeQ5K_ && type != kTypeQ6K_ &&
            type != kTypeQ8_0_ && type != kTypeQ2K_ && type != kTypeQ3K_ &&
            type != kTypeIQ2S_ && type != kTypeIQ2XS_ &&
            type != kTypeIQ3S_ && type != kTypeIQ3XXS_)
            return false;
        // The Q6_K escape hatch must cover decode as well as prefill: a card
        // where the Q6_K MMA path faults on prefill (issue #16 follow-up,
        // sm_120) has no reason to trust the Q6_K GEMV, and the documented
        // TINYCODER_INT8_Q6K=0 workaround has to turn off both.
        if (type == kTypeQ6K_ && !q6kInt8Enabled()) return false;
        // block_q8_1 is 36 B per 32 values; rows are padded to 512 values.
        const uint32_t colsPadded = (cols + 511u) & ~511u;
        const size_t need = static_cast<size_t>(seqLen) * (colsPadded / 32u) * 36u;
        void *const mvq = mvqGet(need);
        if (mvq == nullptr) return false;

        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        gemvLaunchQuantizeQ8F32(x, mvq, static_cast<int>(cols),
                                static_cast<int>(colsPadded),
                                static_cast<int>(seqLen),
                                static_cast<void *>(s));
        if (checkCudaLaunch("int8 gemv launch") != cudaSuccess) return false;
        switch (type) {
            case kTypeQ4K_:
                gemvLaunchQ4KF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeQ5K_:
                gemvLaunchQ5KF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeQ6K_:
                gemvLaunchQ6KF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeIQ2XS_:
                gemvLaunchIQ2XSF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeIQ3S_:
                gemvLaunchIQ3SF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeIQ2S_:
                gemvLaunchIQ2SF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeIQ3XXS_:
                gemvLaunchIQ3XXSF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeQ2K_:
                gemvLaunchQ2KF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            case kTypeQ3K_:
                gemvLaunchQ3KF32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
            default:
                gemvLaunchQ80F32Plain(
                        w, mvq, out, static_cast<int>(cols),
                        static_cast<int>(rows), static_cast<int>(colsPadded / 32u),
                        static_cast<int>(rows), static_cast<int>(seqLen),
                        static_cast<void *>(s));
                break;
        }
        return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
    }

    uint32_t int8GemmMoECompactTiles(const int32_t *hostBounds,
                                     uint32_t nExperts, uint32_t tileX,
                                     uint32_t nTok) {
        // The compact schedule skips empty expert tiles, but its indirect
        // mapping costs more per tile than the Cartesian grid.  Use it only
        // when it removes at least (ratio-1)/ratio of the Cartesian tiles
        // (default 8: at least 7/8 fewer).  That keeps the sparse speculative
        // verification batches and one-expert routes fast while broad prompt
        // routes stay on the Cartesian grid.  The default was calibrated with
        // tools/qwen4_moe_bench on the power-law, uniform and one-expert
        // routes across nTok=1..512; the old nTok<64 cutoff hid the gain on
        // the 8-expert token batches.
        static const bool compactWanted = [] {
            const char *e = std::getenv("TINYCODER_QWEN4_COMPACT");
            return e == nullptr || e[0] == '\0' || e[0] != '0';
        }();
        static const uint32_t ratioDenom = [] {
            const char *e = std::getenv("TINYCODER_QWEN4_COMPACT_RATIO");
            if (e == nullptr || e[0] == '\0') return 8u;
            const int v = std::atoi(e);
            return v > 0 ? static_cast<uint32_t>(v) : 8u;
        }();
        if (!compactWanted || hostBounds == nullptr || nExperts == 0u ||
            tileX == 0u || nTok == 0u) {
            return 0u;
        }
        uint64_t tiles = 0u;
        uint32_t maxRows = 0u;
        for (uint32_t e = 0; e < nExperts; ++e) {
            const uint32_t count = static_cast<uint32_t>(
                    hostBounds[e + 1] - hostBounds[e]);
            tiles += (static_cast<uint64_t>(count) + tileX - 1u) / tileX;
            if (count > maxRows) maxRows = count;
        }
        if (tiles == 0u) return 0u;
        const uint64_t cartTiles =
                static_cast<uint64_t>(nExperts) *
                ((static_cast<uint64_t>(maxRows) + tileX - 1u) / tileX);
        if (tiles * ratioDenom > cartTiles) return 0u;
        return static_cast<uint32_t>(tiles);
    }

    bool int8GemmMoE(int type, const void *w, const float *x,
                     const int32_t *xRowIds, const int32_t *idsDst,
                     const int32_t *expertBounds, float *out,
                     uint32_t nExperts, uint32_t rowsPerExpert, uint32_t cols,
                     uint32_t mTotal, uint32_t maxExpertRows, void *stream,
                     uint32_t totalTokenTiles) {
        if (!int8GemmAvailable()) return false;
        if (type != kTypeQ8_0_ && type != kTypeQ4K_ &&
            type != kTypeIQ4XS_)
            return false;
        if (type == kTypeQ8_0_ && !g_q8GemmEnabled) return false;
        if (nExperts == 0 || rowsPerExpert == 0 || cols == 0 || mTotal == 0 ||
            maxExpertRows == 0)
            return false;
        // Whole k-tiles only: the Q8_0 / IQ4_XS / Q4_K loaders process
        // 256-value weight blocks, so the grouped path requires the same
        // columns multiple as the dense stream-k kernels.
        if ((cols & 255u) != 0u) return false;
        const Int8Ctx &c = ctx();
        const uint32_t tileX = type == kTypeQ4K_ ? 64u : 32u;
        const uint32_t tileY = c.cc >= 750 ? 128u : 64u;
        const uint32_t qk = type == kTypeQ8_0_ ? 32u : 256u;
        const uint32_t yRowBytes = (cols / 128u) * 144u;
        // Extra rows cover the MoE token-tile overread at the last expert.
        const size_t yBytes = static_cast<size_t>(mTotal) * yRowBytes +
                              static_cast<size_t>(128) * 144u;
        const int dev = currentDevice();
        if (dev < 0) return false;
        void *&yq = g_yq[dev];
        size_t &yqBytes = g_yqBytes[dev];
        if (!ensure(yq, yqBytes, yBytes)) return false;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        if (type == kTypeQ4K_) {
            int8QuantizeQ8Ds4(x, xRowIds, yq, type,
                              static_cast<int64_t>(cols),
                              static_cast<int64_t>(cols), 0, 0,
                              static_cast<int64_t>(cols),
                              static_cast<int64_t>(mTotal), 1, 1,
                              static_cast<void *>(s));
        } else {
            int8QuantizeQ8D4(x, xRowIds, yq, type,
                             static_cast<int64_t>(cols),
                             static_cast<int64_t>(cols), 0, 0,
                             static_cast<int64_t>(cols),
                             static_cast<int64_t>(mTotal), 1, 1,
                             static_cast<void *>(s));
        }
        if (cudaGetLastError() != cudaSuccess) return false;
        const size_t smem = gemmSmemBytes(tileX, type);
        const uint32_t nty = (rowsPerExpert + tileY - 1u) / tileY;
        if (totalTokenTiles > 0u && type != kTypeQ8_0_) {
            const dim3 grid(totalTokenTiles, nty, 1);
            const dim3 block(32, 8, 1);
            const int blocksPerRow = static_cast<int>(cols / qk);
            const int strideChannelX =
                    static_cast<int>(rowsPerExpert * blocksPerRow);
            const char *wc = static_cast<const char *>(w);
            if (type == kTypeQ4K_) {
                if (cudaFuncSetAttribute(
                            tcInt8MoeCompact_Q4K_x64,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(smem)) != cudaSuccess)
                    return false;
                tcInt8MoeCompact_Q4K_x64<<<grid, block, smem, s>>>(
                        wc, reinterpret_cast<const int *>(yq), idsDst,
                        expertBounds, out, static_cast<int>(cols),
                        static_cast<int>(rowsPerExpert), blocksPerRow,
                        static_cast<int>(mTotal),
                        static_cast<int>(rowsPerExpert),
                        static_cast<int>(nExperts), strideChannelX);
            } else if (type == kTypeIQ4XS_) {
                if (cudaFuncSetAttribute(
                            tcInt8MoeCompact_IQ4XS_x32,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(smem)) != cudaSuccess)
                    return false;
                tcInt8MoeCompact_IQ4XS_x32<<<grid, block, smem, s>>>(
                        wc, reinterpret_cast<const int *>(yq), idsDst,
                        expertBounds, out, static_cast<int>(cols),
                        static_cast<int>(rowsPerExpert), blocksPerRow,
                        static_cast<int>(mTotal),
                        static_cast<int>(rowsPerExpert),
                        static_cast<int>(nExperts), strideChannelX);
            } else {
                return false;
            }
            if (cudaGetLastError() != cudaSuccess) return false;
            return checkCudaLaunch("int8 gemm/gemv launch") == cudaSuccess;
        }
        const uint32_t ntx = (maxExpertRows + tileX - 1u) / tileX;
        const uint32_t gridBlocks = nExperts * ntx * nty;
        const int blocksPerRow = static_cast<int>(cols / qk);
        const int strideChannelX =
                static_cast<int>(rowsPerExpert * blocksPerRow);
        const dim3 grid(gridBlocks, 1, 1);
        const dim3 block(32, 8, 1);
        if (type == kTypeQ4K_) {
            if (cudaFuncSetAttribute(
                        tcInt8Moe_Q4K_x64,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem)) != cudaSuccess)
                return false;
            tcInt8Moe_Q4K_x64<<<grid, block, smem, s>>>(
                    reinterpret_cast<unsigned long long>(w),
                    reinterpret_cast<const int *>(yq), idsDst, expertBounds,
                    out, static_cast<int>(cols),
                    static_cast<int>(rowsPerExpert),
                    static_cast<int>(mTotal), blocksPerRow,
                    static_cast<int>(mTotal),
                    static_cast<int>(rowsPerExpert),
                    static_cast<int>(nExperts), strideChannelX,
                    static_cast<int>(maxExpertRows));
        } else if (type == kTypeIQ4XS_) {
            if (cudaFuncSetAttribute(
                        tcInt8Moe_IQ4XS_x32,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem)) != cudaSuccess)
                return false;
            tcInt8Moe_IQ4XS_x32<<<grid, block, smem, s>>>(
                    reinterpret_cast<unsigned long long>(w),
                    reinterpret_cast<const int *>(yq), idsDst, expertBounds,
                    out, static_cast<int>(cols),
                    static_cast<int>(rowsPerExpert),
                    static_cast<int>(mTotal), blocksPerRow,
                    static_cast<int>(mTotal),
                    static_cast<int>(rowsPerExpert),
                    static_cast<int>(nExperts), strideChannelX,
                    static_cast<int>(maxExpertRows));
        } else {
            if (cudaFuncSetAttribute(
                        tcInt8Moe_Q80_x32,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem)) != cudaSuccess)
                return false;
            tcInt8Moe_Q80_x32<<<grid, block, smem, s>>>(
                    reinterpret_cast<unsigned long long>(w),
                    reinterpret_cast<const int *>(yq), idsDst, expertBounds,
                    out, static_cast<int>(cols),
                    static_cast<int>(rowsPerExpert),
                    static_cast<int>(mTotal), blocksPerRow,
                    static_cast<int>(mTotal),
                    static_cast<int>(rowsPerExpert),
                    static_cast<int>(nExperts), strideChannelX,
                    static_cast<int>(maxExpertRows));
        }
        return cudaGetLastError() == cudaSuccess;
    }

}// namespace tinycoder::gpu

#endif// USE_CUDA
