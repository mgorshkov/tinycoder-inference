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

// mem_bw_peak.cu — the delivered device-memory bandwidth of the card in the box.
//
// A decode row's physics check divides by the memory roof, and the roof the
// engine reports is the fastest product on the compute capability
// (archMemoryRoofGbps in include/gpu/GpuCaps.hpp). That is a sound ceiling for
// the check but not a measurement of the card: on sm_120 it is the RTX PRO
// 6000's 1792 GB/s, which a smaller card on the same capability does not
// approach. This measures what the device actually delivers, so a receipt can
// pass the number to scripts/gpu_receipt.sh as TC_ROOF_GBPS and quote decode as
// a percentage of the real roof.
//
// The method is a device-to-device copy of a buffer much larger than L2, with
// read and write bytes both counted. It is the same quantity nvbandwidth's
// device_to_device_memcpy test reports, for machines without nvbandwidth. A
// copy is an upper bound for a kernel that also computes.
//
// Build/run:
//   nvcc -arch=sm_120 -O3 -o /tmp/mem_bw_peak tools/mem_bw_peak.cu && /tmp/mem_bw_peak
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace {

    // Default buffer: 1 GiB, far above any consumer L2 (96 MB on a 5090).
    constexpr size_t kDefaultBytes = size_t{1} << 30;
    constexpr int kTimedRuns = 5;

    void describe(const char *what, cudaError_t err) {
        std::printf("%s: %s\n", what, cudaGetErrorString(err));
    }

}// namespace

int main(int argc, char **argv) {
    size_t bytes = kDefaultBytes;
    if (argc > 1) {
        const long long mib = std::atoll(argv[1]);
        if (mib < 64 || mib > 65536) {
            std::printf("usage: %s [buffer MiB, 64..65536]\n", argv[0]);
            return 2;
        }
        bytes = static_cast<size_t>(mib) << 20;
    }

    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, 0) != cudaSuccess) {
        describe("cudaGetDeviceProperties", cudaGetLastError());
        return 1;
    }

    char *src = nullptr;
    char *dst = nullptr;
    cudaError_t err = cudaMalloc(&src, bytes);
    if (err != cudaSuccess) {
        describe("cudaMalloc(src)", err);
        return 1;
    }
    err = cudaMalloc(&dst, bytes);
    if (err != cudaSuccess) {
        describe("cudaMalloc(dst)", err);
        cudaFree(src);
        return 1;
    }
    // Only the copy is timed. The fill happens here, before the events exist,
    // so no kernel of this tool is ever inside a timed region.
    err = cudaMemset(src, 0x5a, bytes);
    if (err != cudaSuccess) {
        describe("cudaMemset(src)", err);
        cudaFree(src);
        cudaFree(dst);
        return 1;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm up: bring the clocks up and fault the destination in before timing.
    for (int i = 0; i < 3; ++i) {
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice);
    }
    cudaDeviceSynchronize();

    double bestGbps = 0.0;
    double sumGbps = 0.0;
    bool ok = true;
    for (int r = 0; r < kTimedRuns; ++r) {
        cudaEventRecord(start);
        err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess) {
            describe("cudaMemcpyAsync", err);
            ok = false;
            break;
        }
        cudaEventRecord(stop);
        err = cudaEventSynchronize(stop);
        if (err != cudaSuccess) {
            describe("cudaEventSynchronize", err);
            ok = false;
            break;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        // Every byte is read once and written once.
        const double gbps = (2.0 * static_cast<double>(bytes)) / (static_cast<double>(ms) * 1e6);
        if (gbps > bestGbps) bestGbps = gbps;
        sumGbps += gbps;
        std::printf("run %d: %.3f ms  %.1f GB/s\n", r + 1, static_cast<double>(ms), gbps);
    }

    if (ok) {
        std::printf("%s | %d SMs | %.0f MB buffer | d2d memcpy best %.1f GB/s, mean %.1f GB/s over %d runs\n",
                    props.name, props.multiProcessorCount,
                    static_cast<double>(bytes) / 1048576.0, bestGbps, sumGbps / kTimedRuns, kTimedRuns);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(src);
    cudaFree(dst);
    return ok ? 0 : 1;
}
