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

// CPU-only stubs for the Model gpu* API.
//
// The real definitions live in ModelGPU.cpp, which is wrapped whole in
// `#ifdef USE_CUDA`.  Consumers outside that guard -- tinycoder_bench
// (benchmarks/BenchMain.cpp asks gpuPathActive() before publishing a number)
// and the test binaries -- therefore failed to LINK in a CPU-only build with
//
//   undefined reference to `tinycoder::Model::gpuPathActive() const'
//
// (reported on a Jetson build with -DENABLE_CUDA=OFF, 2026-11-30).  These
// stubs keep the CPU build linkable and answer exactly what a build with no
// GPU can answer: no GPU layers, no active GPU path, nothing uploaded.
//
// This file is in the same `src/cpp/core/*.cpp` glob as ModelGPU.cpp, so one of
// the two definitions exists in every configuration.

#include "Model.hpp"

#ifndef USE_CUDA

namespace tinycoder {

    bool Model::gpuForward(const std::vector<int32_t> &tokens,
                           bool computeAllLogits, float *logitsOut,
                           std::string *errMsg) {
        (void) tokens;
        (void) computeAllLogits;
        (void) logitsOut;
        if (errMsg != nullptr) {
            *errMsg = "GPU support is not compiled in (CPU-only build)";
        }
        return false;
    }

    bool Model::gpuUploadIfEnabled(std::string *errMsg) {
        if (errMsg != nullptr) {
            *errMsg = "GPU support is not compiled in (CPU-only build)";
        }
        return false;
    }

    void Model::gpuClearKV() {}

    void Model::gpuTruncateKV(size_t newPos) { (void) newPos; }

    bool Model::gpuSnapshotRecurrent() { return true; }
    bool Model::gpuRestoreRecurrent() { return true; }

    bool Model::gpuLogitsCapOneRow() const { return false; }

    uint32_t Model::gpuNGpuLayers() const { return 0; }

    bool Model::gpuPathActive() const { return false; }

    bool Model::gpuCopyHiddenOut(float *hiddenOut, uint32_t seqLen,
                                 std::string *errMsg) {
        (void) hiddenOut;
        (void) seqLen;
        if (errMsg != nullptr) {
            *errMsg = "GPU support is not compiled in (CPU-only build)";
        }
        return false;
    }

    void Model::gpuShutdown() {}

}// namespace tinycoder

#endif// !USE_CUDA
