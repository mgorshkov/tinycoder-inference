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

#include "Model.hpp"

#ifdef USE_CUDA

#include "ModelGPUAdapter.hpp"
#include "gpu/MuseGpu.hpp"

#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace tinycoder {

    using namespace gpu;

    // ---- Model::GPU integration hooks (implemented here) ----

    // Opaque ModelGPUState definition (declared in Model.hpp).
    struct Model::ModelGPUState {
        ModelGPUAdapter *adapter = nullptr;
        ~ModelGPUState() {
            delete adapter;
            adapter = nullptr;
        }
    };

    // (ModelGPUState's own destructor is defined in class above.)

    bool Model::gpuForward(const std::vector<int32_t> &tokens, bool computeAllLogits,
                           float *logitsOut, std::string *errMsg) {
        if (!gpuState_) gpuState_ = new ModelGPUState();
        if (!gpuState_->adapter) gpuState_->adapter = new ModelGPUAdapter();
        std::string err;
        bool ok = gpuState_->adapter->forward(*this, tokens, computeAllLogits,
                                              logitsOut, err);
        if (!ok && err.empty()) {
            // A bare `false` used to reach the caller as "forward fallback to
            // CPU (no detail)", which hides an out-of-memory or an unsupported
            // shape.  Ask CUDA what happened before the error state is cleared.
            cudaError_t last = cudaGetLastError();
            err = std::string("GPU forward failed: ") +
                  (last == cudaSuccess ? std::string("no CUDA error recorded")
                                       : std::string(cudaGetErrorString(last)));
        }
        // A refused window is reported to the caller as a distinct state: the
        // CPU path cannot hold the request either, so forward() must not treat
        // this like a GPU fault and fall back.
        if (gpuState_->adapter->gpu_.contextFull()) gpuContextFull_ = true;
        if (errMsg && !err.empty()) *errMsg = std::move(err);
        return ok;
    }

    bool Model::gpuUploadIfEnabled(std::string *errMsg) {
        if (!gpu::gpuEnabled()) return false;
        // Inkling never uploads through the dense engine: its whole GPU path is
        // the inkling2 full-device graph.  An eager dense upload here fails on
        // its tensors and leaves the session marked GPU-unavailable, which is
        // what made `--gpu` refuse a run the Inkling path had already computed
        // (it reported "compute path: CPU" over 1 657 tok/s).  Report success
        // and let the first forward take the Inkling branch.
        // Muse-Glimmer likewise uses its own resident engine (single-card or
        // the two-card split).  A dense upload would copy the whole 15.7 GB
        // checkpoint onto card 0 first; at the base window it succeeds and
        // then leaves too little VRAM for the resident engine, silently
        // forcing the model onto the CPU path.
        if (config_.architecture == ARCH_INKLING2 ||
            config_.architecture == ARCH_INKLING2_LOOP ||
            config_.architecture == ARCH_MUSE_GLIMMER)
            return true;
        if (!gpuState_) gpuState_ = new ModelGPUState();
        if (!gpuState_->adapter) gpuState_->adapter = new ModelGPUAdapter();
        std::string err;
        bool ok = gpuState_->adapter->uploadIfEnabled(*this, err);
        if (errMsg && !err.empty()) *errMsg = std::move(err);
        return ok;
    }

    void Model::gpuClearKV() {
        if (gpuState_ && gpuState_->adapter) {
            gpuState_->adapter->clearKVCache();
        }
    }

    void Model::gpuTruncateKV(size_t newPos) {
        if (gpuState_ && gpuState_->adapter) {
            gpuState_->adapter->truncateKV(newPos);
        }
    }

    bool Model::gpuSnapshotRecurrent() {
        if (!gpuState_ || !gpuState_->adapter) return true;
        return gpuState_->adapter->snapshotRecurrent();
    }

    bool Model::gpuRestoreRecurrent() {
        if (!gpuState_ || !gpuState_->adapter) return true;
        return gpuState_->adapter->restoreRecurrent();
    }

    bool Model::gpuLogitsCapOneRow() const {
        if (!gpuState_ || !gpuState_->adapter) return false;
        return gpuState_->adapter->logitsCapOneRow();
    }

    uint32_t Model::gpuNGpuLayers() const {
        if (!gpuState_ || !gpuState_->adapter) return 0;
        std::lock_guard<std::mutex> lk(gpuState_->adapter->mtx_);
        return gpuState_->adapter->gpu_.numGpuLayers();
    }

    bool Model::gpuPathActive() const {
        // Inkling runs its own full-device graph and never uploads through
        // GPUModel, so its activity is the only thing to report here.
        if (inklingGpuRan_) return true;
        if (deepseek2GpuRan_) return true;
        if (gemma4GpuRan_) return true;
        if (doryGpuRan_) return true;
        if (museGpuRan_) return true;
        if (qwen4GpuRan_) return true;
        if (!gpuState_ || !gpuState_->adapter) return false;
        return gpuState_->adapter->gpuPathActive();
    }

    bool Model::gpuCopyHiddenOut(float *hiddenOut, uint32_t seqLen,
                                 std::string *errMsg) {
        if (!gpuState_ || !gpuState_->adapter) return false;
        std::string err;
        bool ok = gpuState_->adapter->copyHiddenOut(hiddenOut, seqLen, err);
        if (errMsg && !err.empty()) *errMsg = std::move(err);
        return ok;
    }

    void Model::gpuShutdown() {
        // Muse-Glimmer's resident/split weights and DFlash drafter are
        // process-wide caches keyed by Model address. Drop them with the Model
        // so an unload frees the VRAM before another model is loaded.
        musegpu::release(*this);
        if (gpuState_) {
            delete gpuState_;
            gpuState_ = nullptr;
        }
    }

}// namespace tinycoder

#endif// USE_CUDA
