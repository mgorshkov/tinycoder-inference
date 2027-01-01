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

// GPUComputeQwen4BatchRoute.cu -- device CSR/grouping for the Qwen4 batch MoE.
//
// The host CSR walked the router's selected ids, counted per expert and built
// the large-group and exact-tail arrays on the CPU.  The router already keeps
// its ids/weights on the device; this pass groups them there and leaves the
// host with only the launch.  The output order is token/rank within each
// expert and expert-major, exactly the host CSR's order, so the grouped and
// exact accumulation order does not change.

#include "gpu/Qwen4Router.hpp"

#ifdef USE_CUDA

#include "GPUComputeInternal.hpp"

#include <cuda_runtime.h>

#include <string>

namespace tinycoder::gpu {
    namespace {
        struct Q4BatchRouteState {
            int32_t *largeTok = nullptr, *largeDst = nullptr, *largeBounds = nullptr;
            int32_t *tailTok = nullptr, *tailDst = nullptr, *tailBounds = nullptr;
            int32_t *tailOff = nullptr, *tailList = nullptr, *tailCursor = nullptr;
            uint32_t *counts = nullptr;
            uint64_t capIndex = 0, capBounds = 0, capOff = 0, capCursor = 0;
            uint64_t capCounts = 0;
        };

        Q4BatchRouteState &q4BatchRouteState() {
            thread_local Q4BatchRouteState s;
            return s;
        }

        bool ensureRouteBuf(void *&p, uint64_t &cap, uint64_t need) {
            if (p != nullptr && cap >= need) return true;
            if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
            if (p != nullptr) cudaFree(p);
            p = nullptr;
            cap = 0;
            if (cudaMalloc(&p, need) != cudaSuccess) return false;
            cap = need;
            return true;
        }

        __global__ void kQ4GroupCount(const int32_t *ids, uint32_t n,
                                      uint32_t firstExp, uint32_t nExp,
                                      uint32_t *counts) {
            const uint32_t e = blockIdx.x;
            if (e >= nExp) return;
            __shared__ uint32_t s[256];
            uint32_t c = 0;
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                if (ids[i] == static_cast<int32_t>(firstExp + e)) ++c;
            }
            s[threadIdx.x] = c;
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t sum = 0;
                for (uint32_t j = 0; j < blockDim.x; ++j) sum += s[j];
                counts[e] = sum;
            }
        }

        __global__ void kQ4GroupBounds(const uint32_t *counts, uint32_t nExp,
                                       uint32_t minRows, int32_t *largeBounds,
                                       int32_t *tailBounds) {
            if (blockIdx.x != 0 || threadIdx.x != 0) return;
            int32_t l = 0, t = 0;
            largeBounds[0] = 0;
            tailBounds[0] = 0;
            for (uint32_t e = 0; e < nExp; ++e) {
                const uint32_t c = counts[e];
                if (c >= minRows) {
                    l += static_cast<int32_t>(c);
                } else if (c > 0u) {
                    t += static_cast<int32_t>(c);
                }
                largeBounds[e + 1] = l;
                tailBounds[e + 1] = t;
            }
        }

        __global__ void kQ4GroupTailTokenList(
                const int32_t *tailTok, const int32_t *tailBounds,
                uint32_t nExp, uint32_t nTok, int32_t *off, int32_t *list,
                int32_t *cursor) {
            if (blockIdx.x != 0 || threadIdx.x != 0) return;
            const int32_t total = tailBounds[nExp];
            for (uint32_t t = 0; t <= nTok; ++t) off[t] = 0;
            for (int32_t i = 0; i < total; ++i) {
                const int32_t ti = tailTok[i];
                if (ti >= 0 && ti < static_cast<int32_t>(nTok)) {
                    ++off[ti + 1];
                }
            }
            for (uint32_t t = 0; t < nTok; ++t) off[t + 1] += off[t];
            for (uint32_t t = 0; t < nTok; ++t) cursor[t] = off[t];
            for (int32_t i = 0; i < total; ++i) {
                const int32_t ti = tailTok[i];
                if (ti >= 0 && ti < static_cast<int32_t>(nTok)) {
                    list[cursor[ti]++] = i;
                }
            }
        }

        __global__ void kQ4GroupScatter(
                const int32_t *ids, const uint32_t *counts, uint32_t n,
                uint32_t k, uint32_t firstExp, uint32_t nExp, uint32_t minRows,
                const int32_t *largeBounds, const int32_t *tailBounds,
                int32_t *largeTok, int32_t *largeDst, int32_t *tailTok,
                int32_t *tailDst) {
            const uint32_t e = blockIdx.x;
            if (e >= nExp || threadIdx.x != 0) return;
            const uint32_t c = counts[e];
            if (c == 0u) return;
            const bool large = c >= minRows;
            const int32_t base = large ? largeBounds[e] : tailBounds[e];
            int32_t *tok = large ? largeTok : tailTok;
            int32_t *dst = large ? largeDst : tailDst;
            uint32_t j = 0;
            for (uint32_t i = 0; i < n; ++i) {
                if (ids[i] == static_cast<int32_t>(firstExp + e)) {
                    tok[base + j] = static_cast<int32_t>(i / k);
                    dst[base + j] = static_cast<int32_t>(i);
                    ++j;
                }
            }
        }
    }// namespace

    bool qwen4MoeRouteGroupDev(const Qwen4MoeGroupDev &g, std::string &errMsg) {
        if (g.ids == nullptr || g.counts == nullptr ||
            g.largeTok == nullptr || g.largeDst == nullptr ||
            g.largeBounds == nullptr || g.tailTok == nullptr ||
            g.tailDst == nullptr || g.tailBounds == nullptr ||
            g.nTok == 0u || g.k == 0u || g.nExp == 0u ||
            g.nExp > 256u || g.minRows == 0u) {
            errMsg = "qwen4MoeRouteGroupDev: unsupported geometry or null buffer";
            return false;
        }
        if (g_stream == nullptr && cudaStreamCreate(&g_stream) != cudaSuccess) {
            errMsg = "qwen4MoeRouteGroupDev: stream create failed";
            return false;
        }
        const uint32_t n = g.nTok * g.k;
        // The fixed-grid consumers size their activation scratch by nTok*k.
        // Rows outside the selected group keep token 0 so their quantize/gather
        // reads are in range; the bounds still exclude them from the work.
        cudaError_t ce = cudaMemsetAsync(g.largeTok, 0, static_cast<size_t>(n) * sizeof(int32_t),
                                         g_stream);
        if (ce == cudaSuccess) {
            ce = cudaMemsetAsync(g.tailTok, 0,
                                 static_cast<size_t>(n) * sizeof(int32_t), g_stream);
        }
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeRouteGroupDev: zero fill: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQ4GroupCount<<<g.nExp, 256, 0, g_stream>>>(
                g.ids, n, g.firstExp, g.nExp, g.counts);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeRouteGroupDev: count launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQ4GroupBounds<<<1, 1, 0, g_stream>>>(
                g.counts, g.nExp, g.minRows, g.largeBounds, g.tailBounds);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeRouteGroupDev: bounds launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        kQ4GroupScatter<<<g.nExp, 1, 0, g_stream>>>(
                g.ids, g.counts, n, g.k, g.firstExp, g.nExp, g.minRows,
                g.largeBounds, g.tailBounds, g.largeTok, g.largeDst,
                g.tailTok, g.tailDst);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeRouteGroupDev: scatter launch: ") +
                     cudaGetErrorString(ce);
            return false;
        }
        const bool wantTailMap =
                g.tailOff != nullptr || g.tailList != nullptr ||
                g.tailCursor != nullptr;
        if (wantTailMap) {
            if (g.tailOff == nullptr || g.tailList == nullptr ||
                g.tailCursor == nullptr) {
                errMsg = "qwen4MoeRouteGroupDev: incomplete tail token map";
                return false;
            }
            kQ4GroupTailTokenList<<<1, 1, 0, g_stream>>>(
                    g.tailTok, g.tailBounds, g.nExp, g.nTok, g.tailOff,
                    g.tailList, g.tailCursor);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeRouteGroupDev: tail map launch: ") +
                         cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }

    bool qwen4MoeRouteGroupDev(const int32_t *idsDev, uint32_t nTok, uint32_t k,
                               uint32_t nExp, uint32_t firstExp,
                               uint32_t minRows, Qwen4MoeGroupDev &out,
                               std::string &errMsg) {
        if (idsDev == nullptr || nTok == 0u || k == 0u || nExp == 0u) {
            errMsg = "qwen4MoeRouteGroupDev: null or empty route";
            return false;
        }
        Q4BatchRouteState &st = q4BatchRouteState();
        const uint64_t n = static_cast<uint64_t>(nTok) * k;
        const uint64_t indexBytes = n * sizeof(int32_t);
        const uint64_t boundsBytes =
                (static_cast<uint64_t>(nExp) + 1u) * sizeof(int32_t);
        const uint64_t offBytes = (static_cast<uint64_t>(nTok) + 1u) * sizeof(int32_t);
        const uint64_t cursorBytes = static_cast<uint64_t>(nTok) * sizeof(int32_t);
        const uint64_t countsBytes = static_cast<uint64_t>(nExp) * sizeof(uint32_t);
        if (!ensureRouteBuf(reinterpret_cast<void *&>(st.largeTok), st.capIndex, indexBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.largeDst), st.capIndex, indexBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.largeBounds), st.capBounds, boundsBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.tailTok), st.capIndex, indexBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.tailDst), st.capIndex, indexBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.tailBounds), st.capBounds, boundsBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.tailOff), st.capOff, offBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.tailList), st.capIndex, indexBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.tailCursor), st.capCursor, cursorBytes) ||
            !ensureRouteBuf(reinterpret_cast<void *&>(st.counts), st.capCounts, countsBytes)) {
            errMsg = "qwen4MoeRouteGroupDev: scratch allocation failed";
            return false;
        }
        out.ids = idsDev;
        out.nTok = nTok;
        out.k = k;
        out.nExp = nExp;
        out.firstExp = firstExp;
        out.minRows = minRows;
        out.largeTok = st.largeTok;
        out.largeDst = st.largeDst;
        out.largeBounds = st.largeBounds;
        out.tailTok = st.tailTok;
        out.tailDst = st.tailDst;
        out.tailBounds = st.tailBounds;
        out.tailOff = st.tailOff;
        out.tailList = st.tailList;
        out.tailCursor = st.tailCursor;
        out.counts = st.counts;
        return qwen4MoeRouteGroupDev(out, errMsg);
    }

    void qwen4BatchRouteRelease() {
        Q4BatchRouteState &st = q4BatchRouteState();
        if (g_stream != nullptr) cudaStreamSynchronize(g_stream);
        if (st.largeTok != nullptr) cudaFree(st.largeTok);
        if (st.largeDst != nullptr) cudaFree(st.largeDst);
        if (st.largeBounds != nullptr) cudaFree(st.largeBounds);
        if (st.tailTok != nullptr) cudaFree(st.tailTok);
        if (st.tailDst != nullptr) cudaFree(st.tailDst);
        if (st.tailBounds != nullptr) cudaFree(st.tailBounds);
        if (st.tailOff != nullptr) cudaFree(st.tailOff);
        if (st.tailList != nullptr) cudaFree(st.tailList);
        if (st.tailCursor != nullptr) cudaFree(st.tailCursor);
        if (st.counts != nullptr) cudaFree(st.counts);
        st = Q4BatchRouteState{};
    }

}// namespace tinycoder::gpu

#endif//USE_CUDA
