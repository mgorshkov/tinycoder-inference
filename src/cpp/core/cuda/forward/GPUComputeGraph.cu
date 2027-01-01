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

/*
 * TinyCoder CUDA GPU offload engine -- CUDA-graph decode and lifecycle
 *
 * Graph scratch, capture/replay of the decode graph, hidden-state copy out,
 * KV reset and destroy().
 *
 * Part of the CUDA offload engine split out of the former GPUCompute.cu.
 * The shared kernels/device helpers live in GPUComputeInternal.hpp
 * (anonymous namespace, so each translation unit gets its own
 * internal-linkage copy).  This file is one section of that split:
 * helpers (cuBLAS GEMMs), the qwen35moe prefix, the dense forward,
 * the CUDA-graph lifecycle, and the streamed GEMV path.
 */

#ifdef USE_CUDA

#include "EXL3Kernels.hpp"
#include "GPUComputeInternal.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tinycoder::gpu {
    bool GPUModel::ensureGraphScratch() {
        if (graphPos_ == nullptr) {
            cudaError_t e = cudaMalloc(&graphPos_, sizeof(uint32_t));
            if (e != cudaSuccess) return false;
        }
        // Force the q8k_ scratch to its decode size so NO cudaMalloc runs
        // during capture (launchQGemv grows q8k_ lazily).  Issue one eager
        // Q8_K-quantized GEMV for the LM head (the widest decode matrix).
        // The Q6_K launch path is the only decode user of q8k_ on this dense
        // model (kQuantizeQ8K + kQGemvQ6KxQ8K_4xW); on IQ models the Q8_K
        // int path also sizes q8k_ to blocksPerRow.  Force it here.
        const uint32_t lmCols = geom_.hiddenSize;
        const uint32_t lmBlocks = hostBlocksPerRow(lmHeadQ_ != nullptr
                                                           ? lmHeadType_
                                                           : embedType_,
                                                   lmCols);
        uint8_t *scratch = q8k_;
        uint64_t scratchBytes = q8kBytes_;
        const void *lmQ = lmHeadQ_ != nullptr ? lmHeadQ_ : embedQ_;
        // Warm the q8k_ buffer to its widest layout (Q8_K int path would
        // allocate blocksPerRow*kQ8K_STRIDE); the Q6_K launch reuses it.
        // Also sized for the IQ3_XXS four-rows-per-block GEMV, which reads a
        // 36-byte-block Q8_1 row of its INPUT activation: ffn_down's input is
        // intermediateSize wide (8,960 -> 10,080 B), far wider than the Q8_K
        // row above, and launchQGemv only takes that path when the row fits.
        const uint32_t widestAct =
                geom_.intermediateSize > lmCols ? geom_.intermediateSize : lmCols;
        uint64_t need = static_cast<uint64_t>(lmBlocks) * kQ8K_STRIDE;
        const uint64_t iq3Row = static_cast<uint64_t>(widestAct / 32u) * 36u;
        if (iq3Row > need) need = iq3Row;
        if (scratch == nullptr || scratchBytes < need) {
            if (scratch) cudaFree(scratch);
            scratch = nullptr;
            if (cudaMalloc(&scratch, need) != cudaSuccess) return false;
            scratchBytes = need;
        }
        q8k_ = scratch;
        q8kBytes_ = scratchBytes;
        // Touch the LM-head logits output buffer: the graph captures the
        // D2H cudaMemcpyAsync to `logitsOut`'s FINAL ADDRESS; the caller's
        // logitsOut pointer is stable across calls but the D2H target must
        // have been allocated.  We capture the D2H INTO scratch_.logits and
        // copy to the caller's buffer AFTER the graph returns (the caller's
        // pointer is not graph-capturable without a memcpy shim).
        return lmQ != nullptr;
    }

    bool GPUModel::instantiateGraph() {
        if (graphExec_ != nullptr) return true;
        if (graph_ == nullptr) return false;
        // TINYCODER_GRAPH_NODES=1 dumps the captured decode graph's node
        // census (count + per-kernel multiplicity).  This is the measurement
        // that decides whether cutting launches is worth anything: a node
        // costs ~2-3 us of launch+tail regardless of how much work it does.
        if (const char *dumpNodes = std::getenv("TINYCODER_GRAPH_NODES")) {
            if (dumpNodes[0] == '1') {
                size_t n = 0;
                cudaGraphGetNodes(static_cast<cudaGraph_t>(graph_), nullptr,
                                  &n);
                std::vector<cudaGraphNode_t> nodes(n);
                if (n != 0) {
                    cudaGraphGetNodes(static_cast<cudaGraph_t>(graph_),
                                      nodes.data(), &n);
                }
                std::fprintf(stderr, "[graph] total nodes = %zu\n", n);
                // Multiplicity per kernel name; sorted descending so the
                // biggest contributors print first.
                std::map<std::string, int> hist;
                for (size_t i = 0; i < n; ++i) {
                    cudaGraphNodeType t;
                    if (cudaGraphNodeGetType(nodes[i], &t) != cudaSuccess) {
                        continue;
                    }
                    if (t != cudaGraphNodeTypeKernel) {
                        hist[std::string("(") +
                             (t == cudaGraphNodeTypeMemcpy ? "memcpy" : t == cudaGraphNodeTypeMemset ? "memset"
                                                                : t == cudaGraphNodeTypeHost         ? "host"
                                                                                                     : "other") +
                             ")"]++;
                        continue;
                    }
                    cudaKernelNodeParams p{};
                    void *fn = nullptr;
                    if (cudaGraphKernelNodeGetParams(nodes[i], &p) !=
                                cudaSuccess ||
                        p.func == nullptr) {
                        hist["<unknown>"]++;
                        continue;
                    }
                    fn = reinterpret_cast<void *>(p.func);
                    // CUDA 12.4 has no cudaFuncAttributes::name; key the
                    // histogram on the function pointer, which is stable for
                    // the lifetime of the module and still separates kernels.
                    // The grid/block/shared triple is appended because the
                    // pointer alone does not say WHICH launch site produced
                    // the node, and identifying the launch site is the whole
                    // point of the census.
                    char key[96];
                    std::snprintf(key, sizeof(key),
                                  "@%p g(%u,%u,%u) b(%u,%u,%u) sm%u", fn,
                                  p.gridDim.x, p.gridDim.y, p.gridDim.z,
                                  p.blockDim.x, p.blockDim.y, p.blockDim.z,
                                  p.sharedMemBytes);
                    hist[key]++;
                }
                std::vector<std::pair<std::string, int>> v(hist.begin(),
                                                           hist.end());
                std::sort(v.begin(), v.end(),
                          [](const auto &a, const auto &b) {
                              return a.second != b.second ? a.second > b.second
                                                          : a.first < b.first;
                          });
                for (const auto &kv: v) {
                    std::fprintf(stderr, "[graph] %5d x %s\n", kv.second,
                                 kv.first.c_str());
                }
            }
        }
        cudaGraphExec_t rawExec = nullptr;
        cudaError_t e = cudaGraphInstantiate(&rawExec,
                                             static_cast<cudaGraph_t>(graph_),
                                             nullptr, nullptr, 0);
        graphExec_ = static_cast<void *>(rawExec);
        cudaGraphDestroy(static_cast<cudaGraph_t>(graph_));
        graph_ = nullptr;
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[gpu] cudaGraphInstantiate failed: %s\n",
                         cudaGetErrorString(e));
            graphExec_ = nullptr;
            return false;
        }
        graphBuilt_ = true;
        return true;
    }

    void GPUModel::destroyGraph() {
        // Teardown shared with ensureScratch() (scratch reallocation changes
        // the addresses the graph froze) and destroy().  graphPos_ is
        // deliberately kept: it is a tiny scratch-independent device scalar
        // reused across graph rebuilds.
        if (graphExec_) {
            cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graphExec_));
            graphExec_ = nullptr;
        }
        if (graph_) {
            cudaGraphDestroy(static_cast<cudaGraph_t>(graph_));
            graph_ = nullptr;
        }
        graphBuilt_ = false;
        graphCaptureActive_ = false;
        graphCaptureFailed_ = false;
    }

    // Capture the decode forward into a graph by running the eager body once
    // under cudaStreamBeginCapture.  The body (with graphCaptureActive_=true)
    // uses the device-pos kernel variants and skips host syncs; the graph is
    // then instantiated.  pos is the first token's position, written to
    // graphPos_ (blocking H2D) BEFORE capture begins so the recorded kernels
    // observe the right value on the capture run itself.  Returns true on
    // success; false (with graphCaptureFailed_) on any error so subsequent
    // forwards stay eager.
    bool GPUModel::captureDecodeGraph(uint32_t pos) {
        if (graphBuilt_ || graphCaptureFailed_) return graphBuilt_;
        // The int8-STORE decode branch quantises the new row at a position baked
        // into the kernel argument from the host (`kQ35QuantKV8 dstTokenBase=pos`
        // in GPUComputeMoE.cu).  A replayed graph would write row pos_capture
        // forever and never store the real last token: silently wrong decode,
        // not an error.  The mirror path avoids this with the device-pos
        // variants; the store path has no equivalent yet, so it stays eager.
        if (kvStoreI8_) {
            graphCaptureFailed_ = true;
            return false;
        }
        if (!ensureGraphScratch()) {
            graphCaptureFailed_ = true;
            return false;
        }
        graphPosHost_ = pos;
        cudaError_t e = cudaMemcpy(graphPos_, &graphPosHost_, sizeof(uint32_t),
                                   cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            graphCaptureFailed_ = true;
            return false;
        }
        if (cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed) !=
            cudaSuccess) {
            graphCaptureFailed_ = true;
            return false;
        }
        // Stream capture is now active: the body below (forward()'s decode
        // path) must use the device-pos kernel variants and skip host syncs.
        graphCaptureActive_ = true;
        // The eager body runs with the capture flag; it enqueues the kernels
        // (device-pos variants) and the LM head into scratch_.logits.  It must
        // NOT run any host cudaStreamSynchronize / blocking memcpy (capture
        // forbids them) -- forward() sees graphCaptureActive_ and skips the
        // sync points.  After forward() returns, the tail ends capture and
        // calls instantiateGraph().
        return true;
    }

    // Replay the captured decode graph.  The caller has already H2D'd the
    // tokens into s.tokens; this refreshes the device pos scalar, launches
    // the graph, syncs, and copies the logits from scratch_.logits to the
    // caller's buffer (the graph captured the LM head writing into
    // scratch_.logits -- the D2H target is frozen, and the caller's pointer
    // is not graph-capturable because it can change per call site).
    bool GPUModel::replayDecodeGraph(uint32_t pos, float *logitsOut,
                                     std::string &errMsg) {
        if (g_verbose) {
            std::fprintf(stderr, "[gpu] graph replay pos=%u\n", pos);
        }
        if (graphExec_ == nullptr) return false;
        graphPosHost_ = pos;
        cudaError_t e = cudaMemcpyAsync(graphPos_, &graphPosHost_,
                                        sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("GPU graph pos H2D: ") + cudaGetErrorString(e);
            return false;
        }
        e = cudaGraphLaunch(static_cast<cudaGraphExec_t>(graphExec_),
                            g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("GPU graph launch: ") + cudaGetErrorString(e);
            return false;
        }
        e = cudaStreamSynchronize(g_stream);
        if (e != cudaSuccess) {
            errMsg = std::string("GPU graph sync: ") + cudaGetErrorString(e);
            // A failed replay leaves the CUDA context with a STICKY async
            // error that poisons every subsequent launch/sync on this context:
            // without clearing it, the eager fallback path below fails
            // immediately with the same error and the whole token cascades to
            // the CPU path (whose KV cache lacks the GPU-owned prefix ->
            // garbage logits).  Consume the sticky error and drain the device
            // so the eager decode path can recompute THIS token correctly
            // against the (still valid) GPU KV cache.
            cudaGetLastError();
            cudaDeviceSynchronize();
            return false;
        }
        // Pinned staging (mirrors the eager path): a D2H into the caller's
        // PAGEABLE logits buffer runs the driver's slow staged path (~4 GB/s,
        // ~0.15 ms for the 0.6 MB decode copy); device->pinned + host memcpy
        // is ~2x faster.  TINYCODER_PINNED_D2H=0 opts out.
        const char *pdE = std::getenv("TINYCODER_PINNED_D2H");
        const bool usePinned = (pdE == nullptr || pdE[0] != '0');
        if (usePinned) {
            if (lmPinned_ == nullptr) {
                cudaError_t pe = cudaHostAlloc(
                        &lmPinned_,
                        static_cast<uint64_t>(geom_.vocabSize) * sizeof(float),
                        cudaHostAllocDefault);
                if (pe == cudaSuccess) {
                    lmPinnedFloats_ = geom_.vocabSize;
                } else {
                    lmPinned_ = nullptr;
                }
            }
            if (lmPinned_ != nullptr) {
                cudaMemcpy(lmPinned_, scratch_.logits,
                           geom_.vocabSize * sizeof(float),
                           cudaMemcpyDeviceToHost);
                std::memcpy(logitsOut, lmPinned_,
                            geom_.vocabSize * sizeof(float));
                return true;
            }
        }
        cudaMemcpy(logitsOut, scratch_.logits,
                   geom_.vocabSize * sizeof(float), cudaMemcpyDeviceToHost);
        return true;
    }

    bool GPUModel::copyHiddenOut(float *hiddenOut, uint32_t seqLen,
                                 std::string &errMsg) {
        if (!allocated_ || !scratchAlloc_) {
            errMsg = "GPU model not uploaded / no hidden state";
            return false;
        }
        if (seqLen > scratch_.seqCap) {
            errMsg = "copyHiddenOut: seqLen exceeds scratch capacity";
            return false;
        }
        cudaError_t e = cudaMemcpy(hiddenOut, scratch_.hidden,
                                   static_cast<size_t>(seqLen) * geom_.hiddenSize *
                                           sizeof(float),
                                   cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            errMsg = std::string("copyHiddenOut: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    void GPUModel::clearKVCache() {
        contextFull_ = false;
        if (!allocated_) return;
        uint32_t nGpu = geom_.numGpuLayers;
        // Zero only the slots actually allocated (qwen35/MoE skip the recurrent
        // layers; kvSlots_ == nGpu for the dense arch and <= nGpu otherwise).
        const uint64_t kvAllocBytes =
                static_cast<uint64_t>(kvSlots_) * kvLayerStride_;
        // int8-store sessions allocate no f32 cache; the int8 row counts below
        // are the whole reset (the next prefill re-quantizes from row 0).
        if (!kvStoreI8_) {
            cudaMemsetAsync(kvK_, 0, static_cast<size_t>(kvAllocBytes), g_stream);
            cudaMemsetAsync(kvV_, 0, static_cast<size_t>(kvAllocBytes), g_stream);
        }
        // Qwen35 / Qwen35MoE: also reset the persistent gated-delta-net + conv1d
        // state so a fresh session starts from an empty recurrent state (matches
        // the CPU kvCache_.q35ConvState / q35GdnState zeroing on clearKVCache).
        // The MoE arch shares the same recurrent block, so both must reset.
        if (geom_.architecture == 1 || geom_.architecture == 2) {
            const uint32_t q35KeyDim = geom_.ssmStateSize * geom_.ssmGroupCount;
            const uint32_t q35QkvDim = 2 * q35KeyDim + geom_.ssmInnerSize;
            const uint32_t q35HeadV =
                    geom_.ssmInnerSize / std::max(geom_.ssmTimeStepRank, 1u);
            uint64_t q35ConvBytes =
                    static_cast<uint64_t>(nGpu) * (geom_.ssmConvKernel - 1) *
                    q35QkvDim * sizeof(float);
            uint64_t q35GdnBytes =
                    static_cast<uint64_t>(nGpu) * geom_.ssmTimeStepRank * q35HeadV *
                    q35HeadV * sizeof(float);
            if (q35ConvBytes == 0) q35ConvBytes = 1;
            if (q35GdnBytes == 0) q35GdnBytes = 1;
            cudaMemsetAsync(q35ConvState_, 0,
                            static_cast<size_t>(q35ConvBytes), g_stream);
            cudaMemsetAsync(q35GdnState_, 0,
                            static_cast<size_t>(q35GdnBytes), g_stream);
        }
        kvPos_ = 0;
        // The f32 cache is now zero, so the decode-only int8 pool must be
        // rebuilt on the next decode for EVERY slot.  Without this reset a new
        // session inherited the previous one's int8 rows: rows the new prefill
        // wrote to the f32 cache were never converted, and the decode attended
        // the old conversation's tokens instead of the prompt (the
        // "answers the previous question" symptom).  The pool itself needs no
        // memset: the rebuild covers exactly rows [0, pos) and the decode
        // token writes its own row.
        std::fill(kv8Rows_.begin(), kv8Rows_.end(), 0u);
        cudaStreamSynchronize(g_stream);
    }

    bool GPUModel::snapshotRecurrent() {
        if (!allocated_ ||
            (geom_.architecture != 1 && geom_.architecture != 2) ||
            q35ConvState_ == nullptr || q35GdnState_ == nullptr) {
            return true;
        }
        if (q35ConvBytes_ == 0 || q35GdnBytes_ == 0) return false;
        if (q35ConvSnap_ == nullptr) {
            if (cudaMalloc(reinterpret_cast<void **>(&q35ConvSnap_), q35ConvBytes_) !=
                cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        if (q35GdnSnap_ == nullptr) {
            if (cudaMalloc(reinterpret_cast<void **>(&q35GdnSnap_), q35GdnBytes_) !=
                cudaSuccess) {
                cudaFree(q35ConvSnap_);
                q35ConvSnap_ = nullptr;
                cudaGetLastError();
                return false;
            }
        }
        if (cudaMemcpyAsync(q35ConvSnap_, q35ConvState_, q35ConvBytes_,
                            cudaMemcpyDeviceToDevice, g_stream) != cudaSuccess ||
            cudaMemcpyAsync(q35GdnSnap_, q35GdnState_, q35GdnBytes_,
                            cudaMemcpyDeviceToDevice, g_stream) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }

    bool GPUModel::restoreRecurrent() {
        if (!allocated_ ||
            (geom_.architecture != 1 && geom_.architecture != 2)) {
            return true;
        }
        if (q35ConvSnap_ == nullptr || q35GdnSnap_ == nullptr) return true;
        if (cudaMemcpyAsync(q35ConvState_, q35ConvSnap_, q35ConvBytes_,
                            cudaMemcpyDeviceToDevice, g_stream) != cudaSuccess ||
            cudaMemcpyAsync(q35GdnState_, q35GdnSnap_, q35GdnBytes_,
                            cudaMemcpyDeviceToDevice, g_stream) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }

    void GPUModel::destroy() {
        if (!allocated_) return;
        // CUDA-graph decode resources (TINYCODER_GPU_GRAPH).  destroyGraph()
        // tears down graphExec_/graph_ + capture state; graphPos_ is a
        // scratch-independent device scalar freed here (destroyGraph keeps it).
        destroyGraph();
        if (graphPos_) {
            cudaFree(graphPos_);
            graphPos_ = nullptr;
        }
        if (layers_) {
            uint32_t nGpu = geom_.numGpuLayers;
            for (uint32_t L = 0; L < nGpu; ++L) {
                DeviceLayer &l = layers_[L];
                auto freeMat = [](DeviceMatrix &m) {
                    if (m.type == GGML_TYPE_EXL3) {
                        // Owned by exl3Owned_ (released below via the fused
                        // module, which also unregisters the GEMV).
                        m.q = nullptr;
                        m.f16Twin = nullptr;
                        return;
                    }
                    cudaFree(m.q);
                    m.q = nullptr;
                    cudaFree(m.f16Twin);
                    m.f16Twin = nullptr;
                    m.f16TwinBytes = 0;
                    if (m.qBf16) {
                        cudaFree(m.qBf16);
                        m.qBf16 = nullptr;
                    }
                };
                auto freeF32 = [](float *&p) {
                    cudaFree(p);
                    p = nullptr;
                };
                freeMat(l.attnQ);
                freeMat(l.attnK);
                freeMat(l.attnV);
                freeMat(l.attnO);
                freeMat(l.ffnGate);
                freeMat(l.ffnUp);
                freeMat(l.ffnDown);
                freeMat(l.attnQKV);
                freeMat(l.attnGate);
                freeMat(l.ssmAlphaQ);
                freeMat(l.ssmBetaQ);
                freeMat(l.ssmOut);
                freeMat(l.ssmConv1d);
                // Qwen35MoE (qwen35moe) MoE FFN matrices.
                freeMat(l.ffnGateInpMoe);
                freeMat(l.ffnGateExps);
                freeMat(l.ffnUpExps);
                freeMat(l.ffnDownExpsMoe);
                freeMat(l.ffnGateShexp);
                freeMat(l.ffnUpShexp);
                freeMat(l.ffnDownShexp);
                freeMat(l.ffnGateInpShexp);
                freeF32(l.attnQBias);
                freeF32(l.attnKBias);
                freeF32(l.attnVBias);
                freeF32(l.rmsNormAttn);
                freeF32(l.rmsNormFFN);
                freeF32(l.ssmABroadcast);
                freeF32(l.ssmDtBiasFull);
                freeF32(l.ssmNorm);
                freeF32(l.attnQNorm);
                freeF32(l.attnKNorm);
                freeF32(l.postAttnNorm);
            }
            delete[] layers_;
            layers_ = nullptr;
        }
        // Native EXL3 buffers are owned by the fused module; release (and
        // unregister) them before the generic frees.  `ownsBuffers` is false
        // for a linear that aliases another owner's device memory, where
        // releaseFusedLinear() must only unregister.
        for (auto &o: exl3Owned_) {
            exl3gpu::Exl3FusedLinear fl;
            fl.trellis = o.trellis;
            fl.suh = static_cast<const float *>(o.suh);
            fl.svh = static_cast<const float *>(o.svh);
            fl.ownsBuffers = o.ownsBuffers;
            exl3gpu::releaseFusedLinear(fl);
        }
        exl3Owned_.clear();
        cudaFree(kvK_);
        cudaFree(kvV_);
        if (kvK8_) cudaFree(kvK8_);
        if (kvV8_) cudaFree(kvV8_);
        if (kvK8Scale_) cudaFree(kvK8Scale_);
        if (kvV8Scale_) cudaFree(kvV8Scale_);
        // The int8 pool is gone, so its per-slot row counts are meaningless.
        // upload() re-assigns them on a re-upload; clearing here keeps the
        // invariant local to the buffer's lifetime instead of resting on the
        // call order.
        kv8Rows_.clear();
        cudaFree(finalNorm_);
        cudaFree(embedQ_);
        if (lmHeadType_ != GGML_TYPE_EXL3) {
            cudaFree(lmHeadQ_);
        }
        cudaFree(ropeCos_);
        cudaFree(ropeSin_);
        cudaFree(mropeCos_);
        cudaFree(mropeSin_);
        cudaFree(q35ConvState_);
        cudaFree(q35GdnState_);
        if (q35ConvSnap_ != nullptr) cudaFree(q35ConvSnap_);
        if (q35GdnSnap_ != nullptr) cudaFree(q35GdnSnap_);
        q35ConvSnap_ = q35GdnSnap_ = nullptr;
        q35ConvBytes_ = q35GdnBytes_ = 0;
        kvK_ = kvV_ = nullptr;
        finalNorm_ = embedQ_ = nullptr;
        lmHeadQ_ = nullptr;
        ropeCos_ = ropeSin_ = nullptr;
        mropeCos_ = mropeSin_ = nullptr;
        q35ConvState_ = q35GdnState_ = nullptr;
        if (wF16_) {
            cudaFree(wF16_);
            wF16_ = nullptr;
        }
        wF16Bytes_ = 0;
        wF16SrcQ_ = nullptr;
        if (q8k_) {
            cudaFree(q8k_);
            q8k_ = nullptr;
        }
        q8kBytes_ = 0;
        if (q8kPrefill_) {
            cudaFree(q8kPrefill_);
            q8kPrefill_ = nullptr;
        }
        q8kPrefillBytes_ = 0;
        if (lmPinned_) {
            cudaFreeHost(lmPinned_);
            lmPinned_ = nullptr;
        }
        lmPinnedFloats_ = 0;
        if (q8kN_) {
            cudaFree(q8kN_);
            q8kN_ = nullptr;
        }
        q8kNBytes_ = 0;
        if (moeQ8kDownP_) {
            cudaFree(moeQ8kDownP_);
            moeQ8kDownP_ = nullptr;
        }
        moeQ8kDownPBytes_ = 0;
        if (moeRankWq_) {
            cudaFree(moeRankWq_);
            moeRankWq_ = nullptr;
        }
        moeRankWqBytes_ = 0;
        // CPU-expert hybrid handoff events (lazily created, freed at destroy).
        for (uint32_t i = 0; i < kMoeEventRing; ++i) {
            if (eNormReady[i]) {
                cudaEventDestroy(eNormReady[i]);
                eNormReady[i] = nullptr;
            }
            if (eCpuDone[i]) {
                cudaEventDestroy(eCpuDone[i]);
                eCpuDone[i] = nullptr;
            }
        }
        moeBufFlip_ = 0;
        // Unregister the pinned norm-mirror ranges BEFORE the vectors free
        // their storage (cudaHostUnregister on a freed pointer is UB).
        for (uint32_t pi = 0; pi < 2; ++pi) {
            if (moeNormPinned_[pi] != nullptr) {
                cudaHostUnregister(moeNormPinned_[pi]);
                moeNormPinned_[pi] = nullptr;
            }
        }
        moeNormHost_.clear();
        moeFfnOutHost_.clear();
        moeLogitsHost_.clear();
        moeRouterIdxHost_.clear();
        moeRouterWgtHost_.clear();
        expertCacheBuilt_ = false;
        expertType_ = 0;
        expertDownType_ = 0;
        expertCacheSets_ = kExpertCacheSetsDefault;
        // Per-layer expert cache arenas (hybrid qwen35moe mode).  Each layer
        // owns ONE contiguous arena anchored at ExpertSlot::gateQ (upQ/downQ
        // are interior pointers; only the anchor is freed).
        for (uint32_t L = 0; L < kExpertCacheLayers; ++L) {
            if (expertCache_[L].gateQ) {
                cudaFree(expertCache_[L].gateQ);
                expertCache_[L] = ExpertSlot();
            }
            for (uint32_t s2 = 0; s2 < kExpertCacheSets; ++s2) {
                expertCacheTag_[L][s2][0] = -1;
                expertCacheTag_[L][s2][1] = -1;
                expertCacheLru_[L][s2] = 0;
            }
            if (L == 0 && expertArena_) {
                cudaFree(expertArena_);
                expertArena_ = nullptr;
                expertArenaBytes_ = 0;
                expertArenaStamp_.clear();
            }
        }
        expertCacheLayerBytes_ = 0;
        // Free the pinned H2D staging ring (registered malloc'd pages +
        // per-buffer events).
        for (uint32_t b = 0; b < kExpertStageBufs; ++b) {
            if (expertStage_[b]) {
                cudaHostUnregister(expertStage_[b]);
                std::free(expertStage_[b]);
                expertStage_[b] = nullptr;
            }
            if (expertStageEv_[b]) {
                cudaEventDestroy(expertStageEv_[b]);
                expertStageEv_[b] = nullptr;
            }
        }
        expertStageBytes_ = 0;
        expertStageFlag_ = 0;
        // ---- Static resident-expert arenas (Option D) ----
        // moeResidentCount_/moeResidentIds_ may never have been sized (no
        // policy built); guard all indexing by the vector being non-empty.
        for (uint32_t L = 0; L < kResidentLayers; ++L) {
            if (residentArena_[L]) {
                cudaFree(residentArena_[L]);
                residentArena_[L] = nullptr;
            }
            residentArenaBytes_[L] = 0;
            // moeResidentCount_/moeResidentIds_ may be sized to numLayers
            // (setResidentPolicy) OR empty (gate rejected before sizing) —
            // never index them past their real size (out-of-bounds .clear()
            // here corrupted the heap when the Q8_0 gate disabled Option D).
            if (L < moeResidentCount_.size()) moeResidentCount_[L] = 0;
            if (L < moeResidentIds_.size()) moeResidentIds_[L].clear();
            // residentIdxMap_ is indexed by EXPERT ID (up to 256), not by
            // resident slot — reset all 256 entries.
            for (uint32_t i = 0; i < 256; ++i) {
                residentIdxMap_[L][i] = -1;
            }
            for (uint32_t i = 0; i < kResidentMaxExperts; ++i) {
                residentGateBase_[L][i] = nullptr;
                residentUpBase_[L][i] = nullptr;
                residentDownBase_[L][i] = nullptr;
            }
        }
        if (residentRankWq_) {
            cudaFree(residentRankWq_);
            if (residentJobXq_) cudaFree(residentJobXq_);
            if (residentJobTok_) cudaFree(residentJobTok_);
            if (residentJobGuP_) cudaFree(residentJobGuP_);
            if (residentJobGu2P_) cudaFree(residentJobGu2P_);
            if (residentJobDownP_) cudaFree(residentJobDownP_);
            if (q8kAll_) cudaFree(q8kAll_);
            for (uint32_t b = 0; b < kStageBufs; ++b) {
                if (stageArena_[b]) cudaFree(stageArena_[b]);
            }
            if (stageCopyStream_) cudaStreamDestroy(stageCopyStream_);
            if (stagePinned_) cudaFreeHost(stagePinned_);
            if (residentGatherX_) cudaFree(residentGatherX_);
            if (residentGuA_) cudaFree(residentGuA_);
            if (residentGuB_) cudaFree(residentGuB_);
            if (residentDownRow_) cudaFree(residentDownRow_);
            if (residentTokDev_) cudaFree(residentTokDev_);
            if (residentRankDev_) cudaFree(residentRankDev_);
            residentRankWq_ = nullptr;
        }
        residentRankWqBytes_ = 0;
        if (residentRankOf_) {
            cudaFree(residentRankOf_);
            residentRankOf_ = nullptr;
        }
        residentRankOfBytes_ = 0;
        if (residentWgt_) {
            cudaFree(residentWgt_);
            residentWgt_ = nullptr;
        }
        residentWgtBytes_ = 0;
        residentActive_ = false;
        residentMaskHost_.clear();
        for (void *p: moeDownPinned_) {
            if (p != nullptr) cudaHostUnregister(p);
        }
        moeDownPinned_.clear();
        moeDownPinnedBytes_.clear();
        if (moeDownTable2_) {
            cudaFree(moeDownTable2_);
            moeDownTable2_ = nullptr;
        }
        moeDownTable2Bytes_ = 0;
        if (moeStageTokDev_) cudaFree(moeStageTokDev_);
        moeStageTokDev_ = nullptr;
        moeStageTokBytes_ = 0;
        if (moeStageDstDev_) cudaFree(moeStageDstDev_);
        moeStageDstDev_ = nullptr;
        moeStageDstBytes_ = 0;
        if (moeStageBoundsDev_) cudaFree(moeStageBoundsDev_);
        moeStageBoundsDev_ = nullptr;
        moeStageBoundsBytes_ = 0;
        if (moeStageIdDev_) cudaFree(moeStageIdDev_);
        moeStageIdDev_ = nullptr;
        moeStageIdBytes_ = 0;
        if (staticArena_) cudaFree(staticArena_);
        staticArena_ = nullptr;
        staticArenaBytes_ = 0;
        staticExperts_ = 0;
        moeDownTableHost_.clear();
        residentMaxPerLayer_ = 0;
        residentRowBytesGate_ = 0;
        residentRowBytesDown_ = 0;
        clearGpuStreamCache();
        destroyScratch();
        allocated_ = false;
    }
}// namespace tinycoder::gpu

#endif// USE_CUDA
