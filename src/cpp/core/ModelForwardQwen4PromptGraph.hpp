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

/*
 * TinyCoder -- qwen4exp batch prefill, CUDA-graph layer range.
 *
 * Captures the card's layers after the PLE (the PLE itself updates the device
 * residual from the host embedding gather) and reuses the graph for prompts of
 * the same token count.  The device router/grouping paths use fixed upper
 * grids, so the graph re-reads the new routing each replay.  If a host sync
 * or allocation makes capture unsafe, the caller runs the range eagerly.
 */
#ifdef USE_CUDA
#include <cuda_runtime.h>

struct Q4PromptGraphState {
    cudaGraphExec_t exec = nullptr;
    const void *model = nullptr;
    uint32_t nTok = 0;
    uint32_t begin = 0;
    uint32_t end = 0;
    int captureFailures = 0;
    bool warmed = false;
};

inline thread_local Q4PromptGraphState gQ4PromptGraph;
inline thread_local bool gQ4PromptGraphCapturing = false;

inline void q4PromptGraphDrop() {
    if (gQ4PromptGraph.exec != nullptr) {
        cudaGraphExecDestroy(gQ4PromptGraph.exec);
        gQ4PromptGraph.exec = nullptr;
    }
}

template<typename RunLayer>
bool q4PromptGraphRun(const void *model, uint32_t nTok, uint32_t begin,
                      uint32_t end, RunLayer &&runLayer) {
    if (gQ4PromptGraph.exec != nullptr &&
        gQ4PromptGraph.model == model && gQ4PromptGraph.nTok == nTok &&
        gQ4PromptGraph.begin == begin && gQ4PromptGraph.end == end) {
        return cudaGraphLaunch(gQ4PromptGraph.exec, tinycoder::gpu::currentStream()) ==
               cudaSuccess;
    }
    const bool sameKey = gQ4PromptGraph.model == model &&
                         gQ4PromptGraph.nTok == nTok &&
                         gQ4PromptGraph.begin == begin &&
                         gQ4PromptGraph.end == end;
    if (!sameKey) {
        q4PromptGraphDrop();
        gQ4PromptGraph.model = model;
        gQ4PromptGraph.nTok = nTok;
        gQ4PromptGraph.begin = begin;
        gQ4PromptGraph.end = end;
        gQ4PromptGraph.captureFailures = 0;
        gQ4PromptGraph.warmed = false;
    }
    // The first prefill of a shape runs eager so every post-PLE layer's
    // weights, scratch and KV/GDN buffers are resident before capture.
    if (!gQ4PromptGraph.warmed) {
        gQ4PromptGraph.warmed = true;
        return false;
    }
    if (gQ4PromptGraph.captureFailures > 8) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(tinycoder::gpu::currentStream(),
                               cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        ++gQ4PromptGraph.captureFailures;
        return false;
    }
    bool ok = true;
    gQ4PromptGraphCapturing = true;
    for (uint32_t layer = begin; layer < end; ++layer) {
        if (!runLayer(layer)) {
            ok = false;
            break;
        }
    }
    gQ4PromptGraphCapturing = false;
    const cudaError_t ce = cudaStreamEndCapture(
            tinycoder::gpu::currentStream(), &graph);
    if (!ok || ce != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        ++gQ4PromptGraph.captureFailures;
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        ++gQ4PromptGraph.captureFailures;
        return false;
    }
    cudaGraphDestroy(graph);
    q4PromptGraphDrop();
    gQ4PromptGraph.exec = exec;
    gQ4PromptGraph.model = model;
    gQ4PromptGraph.nTok = nTok;
    gQ4PromptGraph.begin = begin;
    gQ4PromptGraph.end = end;
    gQ4PromptGraph.captureFailures = 0;
    return cudaGraphLaunch(exec, tinycoder::gpu::currentStream()) == cudaSuccess;
};
#endif
