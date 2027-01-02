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

// int8_q4k_stage_probe.cu — how much of the Q4_K prefill stage is the wait?
//
// The int8 prefill GEMM stages 128 rows x 2 Q4_K blocks (36 864 B) into a
// 57 344 B decoded tile, barriers, then runs the MMA.  Whether double
// buffering that stage can pay depends on one locally measurable number: what
// fraction of a stage's wall time is the stage.  If it is 15%, no pipeline
// rewrite recovers more than 15%.
//
// Arms (all one block per SM, 256 threads, 128-row x 128-col tile):
//   0 stage-only   load + decode, no MMA          (57 344 B smem)
//   1 mma-only     decoded tile resident, no traffic
//   2 sync k=256   today's kernel shape           (57 344 B)
//   3 sync k=128   halved stage, what a pipelined version would use (28 672 B)
//   4 dbuf k=128   two raw stages + cp.async      (28 672 + 2x18 432 = 65 536 B;
//                  fits sm_86's 99 KB opt-in, NOT sm_75's 64 KB -> skipped there)
//
// Build: cmake --build build --target int8_q4k_stage_probe -j 20
// Run:   ./build/unit_tests/int8_q4k_stage_probe

#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

    constexpr int kRows = 128;
    constexpr int kRaw256 = kRows * 2 * 144;// 36 864 B
    constexpr int kRaw128 = kRows * 1 * 144;// 18 432 B
    constexpr int kDec256 = kRows * 112 * 4;// 57 344 B
    constexpr int kDec128 = kRows * 56 * 4; // 28 672 B
    constexpr int kNmma256 = 128;           // per-warp logical m16n8k32 per stage
    constexpr int kNmma128 = 64;

    // One logical m16n8k32: one instruction on sm_80, four m8n8k16 on sm_75 (the
    // same MAC count, which is what the real kernel emits there).
    __device__ __forceinline__ void mmaLogical(int d[4], const int a[4], const int b[2]) {
#if __CUDA_ARCH__ >= 800
        asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(b[0]));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(d[2]), "+r"(d[3]) : "r"(a[1]), "r"(b[0]));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(b[1]));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(d[2]), "+r"(d[3]) : "r"(a[3]), "r"(b[1]));
#endif
    }

    // Q4_K decode is nibble splitting plus per-32 scale/min arithmetic, not a copy.
    __device__ __forceinline__ int decodeInt(int v) {
        return ((v & 0x0f0f0f0fu) * 3u) ^ ((v >> 4) & 0x0f0f0f0fu);
    }

    // MODE: 0 stage-only, 1 mma-only, 2 sync k=256, 3 sync k=128, 4 dbuf k=128.
    template<int MODE>
    __global__ void __launch_bounds__(256) stageKernel(const int *__restrict__ w,
                                                       int stages, unsigned *sink) {
        extern __shared__ int smem[];
        constexpr bool k128 = (MODE == 3 || MODE == 4 || MODE == 5 || MODE == 7);
        constexpr int decInts = (k128 ? kDec128 : kDec256) / 4;
        constexpr int rawInts = (k128 ? kRaw128 : kRaw256) / 4;
        constexpr int nmma = (k128 ? kNmma128 : kNmma256);
        int *tile = smem;
        int *rawA = smem + decInts;// mode 4 only
        int *rawB = rawA + rawInts;

        const int stride = gridDim.x;
        int d[4] = {0, 0, 0, 0};

        // mma-only needs a resident tile: fill it once.
        if (MODE == 1) {
            for (int i = threadIdx.x; i < decInts; i += blockDim.x) tile[i] = decodeInt(i);
            __syncthreads();
        }

        for (int s = 0; s < stages; ++s) {
            const int tileIdx = blockIdx.x + s * stride;
            const int *src = w + static_cast<size_t>(tileIdx % 1024) * rawInts;

            if (MODE == 0 || MODE == 2 || MODE == 3) {
                // Today's shape: read the 144 B blocks and decode straight into the
                // tile.  Vectorised like the real loader -- an int-by-int copy here
                // measures the copy loop, not the kernel (it ran at 3 GB/s/block,
                // a 3.5x slower stage than the kernel's own 706 GB/s probe).
                const int4 *src4 = reinterpret_cast<const int4 *>(src);
                int4 *tile4 = reinterpret_cast<int4 *>(tile);
                const int nvec = rawInts / 4;
                for (int i = threadIdx.x; i < nvec; i += blockDim.x)
                    tile4[i] = __ldg(src4 + i);
                __syncthreads();
            } else if (MODE == 4) {
                if (s == 0) {
                    for (int i = threadIdx.x; i < rawInts; i += blockDim.x) rawA[i] = src[i];
                    __pipeline_commit();
                }
                __pipeline_wait_prior(0);
                __syncthreads();
                // decode the completed raw stage while the next one is in flight
                const int *r = (s & 1) ? rawB : rawA;
                int *nx = (s & 1) ? rawA : rawB;
                const int *nsrc = w + static_cast<size_t>((tileIdx + stride) % 1024) * rawInts;
                // 16 B per copy.  The 4 B version measured -17.7% on the
                // 3090, which describes the copy width, not cp.async.  Both raw
                // buffers are 16 B aligned by construction (28 672 + n*18 432).
                const int nvecAsync = rawInts / 4;
                const int4 *nsrc4 = reinterpret_cast<const int4 *>(nsrc);
                int4 *nx4 = reinterpret_cast<int4 *>(nx);
                for (int i = threadIdx.x; i < nvecAsync; i += blockDim.x)
                    __pipeline_memcpy_async(nx4 + i, nsrc4 + i, 16);
                for (int i = threadIdx.x; i < rawInts; i += blockDim.x)
                    tile[i] = decodeInt(r[i]);
                for (int i = rawInts + threadIdx.x; i < decInts; i += blockDim.x)
                    tile[i] = tile[i % rawInts];
                __pipeline_commit();
                __syncthreads();
            } else if (MODE == 5 || MODE == 6 || MODE == 7) {
                // Fair sync baseline: the dbuf arm's work -- coalesced 16 B load
                // into a raw buffer, then decode + tail fill into the tile -- but
                // serialized.  The MODE 0/2/3 arms decode straight from global
                // and skip the tail, so they measured a ~40% lighter stage; the
                // reporter's 2026-12-01 stage-2 numbers were +31.6% for dbuf
                // against THIS baseline, not against them.
                const int4 *src4 = reinterpret_cast<const int4 *>(src);
                int4 *raw4 = reinterpret_cast<int4 *>(rawA);
                const int nvec = rawInts / 4;
                for (int i = threadIdx.x; i < nvec; i += blockDim.x) raw4[i] = __ldg(src4 + i);
                __syncthreads();
                for (int i = threadIdx.x; i < rawInts; i += blockDim.x)
                    tile[i] = decodeInt(rawA[i]);
                for (int i = rawInts + threadIdx.x; i < decInts; i += blockDim.x)
                    tile[i] = tile[i % rawInts];
                __syncthreads();
            }

            if (MODE != 0 && MODE != 7) {
                const int *tp = tile + ((threadIdx.x & 7) * 8);
                int a[4] = {tp[0], tp[1], tp[2], tp[3]};
                int b[2] = {tp[4], tp[5]};
                for (int q = 0; q < nmma; ++q) {
                    a[0] += q;
                    b[0] ^= q;
                    mmaLogical(d, a, b);
                }
                if (MODE != 1) __syncthreads();
            }
        }
        if (threadIdx.x == 0 && blockIdx.x == 0)
            sink[0] = static_cast<unsigned>(d[0] + d[1] + d[2] + d[3]);
    }

    int smCount() {
        int n = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n > 0 ? n : 68;
    }
    int ccMajor() {
        int m = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev);
        return m;
    }
    int ccMinor() {
        int n = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, dev);
        return n;
    }

    template<int MODE>
    double run(const char *name, const int *w, int stages, int iters, int smem, unsigned *sink) {
        void (*kern)(const int *, int, unsigned *) = stageKernel<MODE>;
        if (smem > 48 * 1024 &&
            cudaFuncSetAttribute(reinterpret_cast<const void *>(kern),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 smem) != cudaSuccess) {
            std::printf("%-14s SKIP: cannot opt in %d B smem (%s)\n", name, smem,
                        cudaGetErrorString(cudaGetLastError()));
            cudaGetLastError();
            return 0.0;
        }
        const int blocks = smCount();
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        kern<<<blocks, 256, smem>>>(w, stages, sink);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::printf("%-14s SKIP: %s\n", name, cudaGetErrorString(e));
            cudaGetLastError();
            return 0.0;
        }
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) kern<<<blocks, 256, smem>>>(w, stages, sink);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::printf("%-14s SKIP: %s\n", name, cudaGetErrorString(e));
            cudaGetLastError();
            return 0.0;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        const double perStage = (ms / iters) / stages;
        std::printf("%-14s %8.4f ms/stage\n", name, perStage);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        return perStage;
    }

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    const int stages = 256, iters = 20, bytes = 64 * 1024 * 1024;
    std::vector<int> host(bytes / 4);
    for (size_t i = 0; i < host.size(); ++i) host[i] = static_cast<int>(i * 2654435761u);
    int *w = nullptr;
    unsigned *sink = nullptr;
    if (cudaMalloc(&w, bytes) != cudaSuccess || cudaMalloc(&sink, 4) != cudaSuccess) {
        std::printf("cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(w, host.data(), bytes, cudaMemcpyHostToDevice);
    const int major = ccMajor();
    // Identify the card by PCI bus id, not by the CUDA ordinal: on a multi-GPU
    // box an ordinal-labelled run was attributed to the wrong card's clock, and
    // the two cards here differ by 16% in SM clock.  The bus id cannot be
    // confused between processes.
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    char pci[32] = {0};
    cudaGetDeviceProperties(&prop, dev);
    cudaDeviceGetPCIBusId(pci, sizeof(pci), dev);
    std::printf("device %s [%s] sm_%d%d, %d blocks (one per SM), %d stages x %d iters\n",
                prop.name, pci, major, ccMinor(), smCount(), stages, iters);

    const double st = run<0>("stage-only", w, stages, iters, kDec256, sink);
    const double mm = run<1>("mma-only", w, stages, iters, kDec256, sink);
    const double sy = run<2>("sync k=256", w, stages, iters, kDec256, sink);
    const double hf = run<3>("sync k=128", w, stages, iters, kDec128, sink);
    double db = 0.0;
    if (major >= 8) db = run<4>("dbuf k=128", w, stages, iters, kDec128 + 2 * kRaw128, sink);
    else
        std::printf("%-14s SKIP: needs sm_80+ (65 536 B smem > sm_75's 64 KB opt-in)\n", "dbuf k=128");

    if (sy > 0.0 && mm > 0.0 && st > 0.0) {
        const double share = (sy - mm) / sy;
        // Perfect overlap leaves max(stage, mma), not the sum.  The time cut and
        // the throughput gain differ by 1/(1-cut); quoting one as the other is
        // how "36%" and "147%" were both printed for the same stage.
        const double floorT = (st > mm) ? st : mm;
        const double cut = (sy - floorT) / sy;
        std::printf("\nsync k=256: stage-only %.4f, mma-only %.4f, sync %.4f\n", st, mm, sy);
        std::printf("staging share of the step: %.1f%%\n", 100.0 * share);
        std::printf("perfect overlap: %.4f -> %.4f = -%.1f%% time, +%.1f%% throughput\n", sy,
                    floorT, 100.0 * cut, 100.0 * (sy / floorT - 1.0));
    }
    if (db > 0.0 && hf > 0.0)
        std::printf("dbuf vs sync k=128: %.1f%% %s\n", 100.0 * (hf - db) / hf,
                    db < hf ? "faster" : "slower");
    const double s128d = run<5>("sync128raw+dec", w, stages, iters, kDec128 + kRaw128, sink);
    const double st128d = run<7>("stage128raw+dec", w, stages, iters, kDec128 + kRaw128, sink);
    if (db > 0.0 && s128d > 0.0)
        std::printf("dbuf vs sync128raw+decode (same work): %+.1f%% %s\n",
                    100.0 * (s128d - db) / s128d, db < s128d ? "faster" : "slower");
    if (s128d > 0.0 && st128d > 0.0 && mm > 0.0) {
        const double m128 = 0.5 * mm;
        const double floorT = st128d > m128 ? st128d : m128;
        std::printf("sync128raw: stage %.4f, mma %.4f -> perfect overlap %.4f (%.1f%% time cut)\n",
                    st128d, m128, floorT, 100.0 * (s128d - floorT) / s128d);
    }
    cudaFree(w);
    cudaFree(sink);
    return 0;
}
