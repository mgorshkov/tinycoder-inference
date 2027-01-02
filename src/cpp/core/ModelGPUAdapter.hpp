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

#pragma once

#ifdef USE_CUDA

#include "GPUCompute.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace tinycoder {

    class Model;

    /// @brief GPU offload adapter: mirrors the Model weights to the device.
    /// Owns the FP16 twins and the tinycoder::gpu::GPUModel runtime.
    class ModelGPUAdapter {
    public:
        ModelGPUAdapter();
        ~ModelGPUAdapter();

        // Worker that assumes mtx_ is ALREADY held (no locking inside).
        bool ensureUploadedLocked(Model &m, std::string &err);

        bool forward(Model &m, const std::vector<int32_t> &tokens,
                     bool computeAllLogits, float *logitsOut, std::string &err);

        bool gpuPathActive();

        void buildResidentExpertPolicy(Model &m, std::string &err);

        bool copyHiddenOut(float *hiddenOut, uint32_t seqLen, std::string &err);

        void clearKVCache();

        void truncateKV(size_t newPos);

        bool snapshotRecurrent();

        bool restoreRecurrent();

        bool logitsCapOneRow();

        bool uploadIfEnabled(Model &m, std::string &err);

        void destroy();

        std::mutex mtx_;
        bool uploaded_ = false;
        // Latched once an upload attempt fails (e.g. model exceeds VRAM).  The
        // adapter then stays on the CPU path for the model's lifetime instead of
        // re-attempting the doomed upload on every fresh session.
        bool gpuUnavailable_ = false;
        // Set once the qwen35moe CPU-expert hybrid (--cpu-moe style) retry is
        // armed: the callback is registered on gpu_ and the expert matrices are
        // NOT uploaded.  Guards the retry from firing more than once.
        bool moeCpuEnabled_ = false;
        // Per-layer resident mask used at decode: only the static VRAM-resident
        // experts (the staged prefill slice is not valid at decode).  The
        // prefill mask lives in Model::moeResidentMask_ and covers staged +
        // static experts.
        std::vector<std::vector<uint64_t>> decodeMask_;
        // Set true after a forward completed on the GPU, false on any failed
        // or faulted one.  Read by Model::gpuPathActive()/tinycoder_bench.
        std::atomic<bool> gpuSessionOk_{false};
        gpu::GPUModel gpu_;
    };

}// namespace tinycoder

#endif// USE_CUDA
