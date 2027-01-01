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

// GPUComputeQwen4MoeExact.cu -- exact grouped Q8_K MoE for small qwen4 groups.
//
// The grouped int8 path covers expert groups with at least 8 tokens.  Smaller
// groups stay on the per-expert kQGemmKxQ8K path because the int8 activation
// quantization moves the text-gate answer.  This translation unit runs every
// small group of one card in one grouped Q8_K pass: the same Q8_K activation
// quantization and the same per-block dot order as the per-expert kernel, but
// over the card's resident full expert matrices, with a grouped gather,
// SwiGLU and tail weighted sum.  It returns 1 when the full matrices do not
// fit, so the caller keeps the per-expert loop.

#include "GPUComputeInternal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace tinycoder::gpu {
    namespace {
        __global__ void kQwen4MoeGatherXGrouped(
                const float *__restrict__ mix,
                const int32_t *__restrict__ tok, float *__restrict__ out,
                uint32_t m, uint32_t hidden) {
            const uint32_t i = blockIdx.y;
            const float *src =
                    mix + static_cast<size_t>(tok[i]) * hidden;
            float *dst = out + static_cast<size_t>(i) * hidden;
            for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
                 j < hidden; j += blockDim.x * gridDim.x) {
                dst[j] = src[j];
            }
        }

        __global__ void kQwen4MoeSiluMulExact(
                const float *__restrict__ g, const float *__restrict__ u,
                float *__restrict__ out, uint32_t n) {
            for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += blockDim.x * gridDim.x) {
                const float gv = g[i];
                out[i] = (gv / (1.0f + expf(-gv))) * u[i];
            }
        }

        // Scatter the tail assignments in the per-expert order: each token's
        // assignments are listed in ascending expert order, so the accumulator
        // sees the same floating-point addition order as the per-expert loop.
        __global__ void kQwen4MoeTailScatter(
                const float *__restrict__ down,
                const float *__restrict__ wgt,
                const int32_t *__restrict__ dst,
                const int32_t *__restrict__ tokOff,
                const int32_t *__restrict__ tokList,
                float *__restrict__ acc, uint32_t nTok, uint32_t hidden) {
            const uint32_t ti = blockIdx.x;
            if (ti >= nTok) return;
            const uint32_t o0 = static_cast<uint32_t>(tokOff[ti]);
            const uint32_t o1 = static_cast<uint32_t>(tokOff[ti + 1u]);
            float *a = acc + static_cast<size_t>(ti) * hidden;
            for (uint32_t k = o0; k < o1; ++k) {
                const int32_t d = dst[tokList[k]];
                const float w = wgt[d];
                const float *src = down + static_cast<size_t>(d) * hidden;
                for (uint32_t j = threadIdx.x; j < hidden;
                     j += blockDim.x) {
                    a[j] += w * src[j];
                }
            }
        }

        __global__ void kQ4FillGroupIds(int32_t *ids, uint32_t n) {
            for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += blockDim.x * gridDim.x) {
                ids[i] = static_cast<int32_t>(i);
            }
        }

        // Grouped kQGemmKxQ8K: bound per expert, Q8_K activation rows already
        // gathered in expert order, output at the assignment row (or at
        // outDst[assignment] for the down projection into token*K+rank rows).
        template<int TYPE>
        __global__ void kQGemmKxQ8KGrouped(
                const uint8_t *__restrict__ w, const uint8_t *__restrict__ x,
                float *__restrict__ out, const int32_t *__restrict__ bounds,
                const int32_t *__restrict__ outDst,
                const int32_t *__restrict__ expertIds, uint32_t rows,
                uint32_t blocksPerRow, uint32_t rowBytes,
                uint32_t actStride) {
            // bounds are compact over the active tail experts; expertIds maps
            // the group back to the resident full matrix's expert row.
            const uint32_t group = blockIdx.z;
            const uint32_t expert = expertIds != nullptr
                                            ? static_cast<uint32_t>(
                                                      expertIds[group])
                                            : group;
            const uint32_t b0 = static_cast<uint32_t>(bounds[group]);
            const uint32_t b1 = static_cast<uint32_t>(bounds[group + 1u]);
            const uint32_t m = b1 - b0;
            const uint32_t rr = threadIdx.x >> 3u;
            const uint32_t Iid = threadIdx.x & 7u;
            const uint32_t tok = blockIdx.y * 4u + rr;
            const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows || tok >= m) return;
            const uint32_t aidx = b0 + tok;
            const uint8_t *rp =
                    w + (static_cast<uint64_t>(expert) * rows + row) *
                                rowBytes;
            const uint8_t *xt =
                    x + static_cast<uint64_t>(aidx) * actStride;
            constexpr uint32_t kBlkBytes =
                    (TYPE == kTypeQ4K)     ? kQ4K_BYTES
                    : (TYPE == kTypeQ5K)   ? kQ5K_BYTES
                    : (TYPE == kTypeIQ4XS) ? kIQ4XS_BYTES
                                           : kQ6K_BYTES;
            float sumf = 0.0f;
            uint32_t b = 0;
            for (; b + 4u <= blocksPerRow; b += 4u) {
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                kxQ8KBlockDot<TYPE, false, true>(
                        r0, rp + static_cast<uint64_t>(b + 0u) * kBlkBytes,
                        xt + static_cast<uint64_t>(b + 0u) * kQ8K_STRIDE, Iid);
                kxQ8KBlockDot<TYPE, false, true>(
                        r1, rp + static_cast<uint64_t>(b + 1u) * kBlkBytes,
                        xt + static_cast<uint64_t>(b + 1u) * kQ8K_STRIDE, Iid);
                kxQ8KBlockDot<TYPE, false, true>(
                        r2, rp + static_cast<uint64_t>(b + 2u) * kBlkBytes,
                        xt + static_cast<uint64_t>(b + 2u) * kQ8K_STRIDE, Iid);
                kxQ8KBlockDot<TYPE, false, true>(
                        r3, rp + static_cast<uint64_t>(b + 3u) * kBlkBytes,
                        xt + static_cast<uint64_t>(b + 3u) * kQ8K_STRIDE, Iid);
                if (TYPE == kTypeQ6K) {
                    sumf = r0 + sumf;
                    sumf = r1 + sumf;
                    sumf = r2 + sumf;
                    sumf = r3 + sumf;
                } else if (Iid == 0) {
                    sumf = r0 + sumf;
                    sumf = r1 + sumf;
                    sumf = r2 + sumf;
                    sumf = r3 + sumf;
                }
            }
            for (; b < blocksPerRow; ++b) {
                kxQ8KBlockDot<TYPE, false, true>(
                        sumf, rp + static_cast<uint64_t>(b) * kBlkBytes,
                        xt + static_cast<uint64_t>(b) * kQ8K_STRIDE, Iid);
            }
            const uint32_t o = outDst != nullptr
                                       ? static_cast<uint32_t>(outDst[aidx])
                                       : aidx;
            float *op = out + static_cast<uint64_t>(o) * rows + row;
            if (TYPE == kTypeQ4K || TYPE == kTypeQ5K ||
                TYPE == kTypeIQ4XS) {
                if (Iid == 0) *op = sumf;
            } else {
                const float p = sumf + __shfl_xor_sync(0xffffffffu, sumf, 4);
                const float q = p + __shfl_xor_sync(0xffffffffu, p, 1);
                const float r = q + __shfl_xor_sync(0xffffffffu, q, 2);
                if (Iid == 0) *op = r;
            }
        }
    }// namespace

    int GPUModel::qwen4MoeGroupedExact(
            uint32_t gateType, const uint8_t *gateW, uint32_t gateRowBytes,
            uint32_t upType, const uint8_t *upW, uint32_t upRowBytes,
            uint32_t downType, const uint8_t *downW, uint32_t downRowBytes,
            uint32_t nExperts, uint32_t ff, uint32_t hidden,
            const int32_t *hostTok, const int32_t *hostDst,
            const int32_t *hostBounds, const float *hostWgt, uint32_t mTotal,
            uint32_t maxRows, uint32_t nTok, uint32_t K, const float *mixDev,
            std::string &errMsg, const int32_t *devTok, const int32_t *devDst,
            const int32_t *devBounds, const int32_t *devTailOff,
            const int32_t *devTailList, const float *devWgt) {
        const bool devRoute = devTok != nullptr || devDst != nullptr ||
                              devBounds != nullptr || devTailOff != nullptr ||
                              devTailList != nullptr || devWgt != nullptr;
        if (devRoute && (devTok == nullptr || devDst == nullptr ||
                         devBounds == nullptr || devTailOff == nullptr ||
                         devTailList == nullptr || devWgt == nullptr)) {
            errMsg = "qwen4MoeGroupedExact: incomplete device route";
            return -1;
        }
        if (gateW == nullptr || upW == nullptr || downW == nullptr ||
            (!devRoute && (hostTok == nullptr || hostDst == nullptr ||
                           hostBounds == nullptr || hostWgt == nullptr)) ||
            mixDev == nullptr || nExperts == 0 ||
            ff == 0 || hidden == 0 || mTotal == 0 || maxRows == 0 ||
            nTok == 0 || K == 0 || gateRowBytes == 0 || upRowBytes == 0 ||
            downRowBytes == 0) {
            errMsg = "qwen4MoeGroupedExact: null buffer or empty shape";
            return -1;
        }
        if (moeAccDev_ == nullptr || moeAccTok_ != nTok ||
            moeAccH_ != hidden) {
            errMsg = "qwen4MoeGroupedExact: accumulator not reset";
            return -1;
        }
        if (g_stream == nullptr) {
            errMsg = "qwen4MoeGroupedExact: stream not created";
            return -1;
        }
        if (gateType != kTypeIQ4XS || upType != kTypeIQ4XS ||
            downType != kTypeQ4K || (ff % 256u) != 0u ||
            (hidden % 256u) != 0u) {
            return 1;
        }
        ensureStreamCacheBudget();
        auto resolveFull = [&](const uint8_t *hostW, uint32_t type,
                               uint32_t totalRows, uint32_t rowBytes,
                               uint32_t sliceRows,
                               uint32_t colsIn) -> StreamCacheEntry * {
            if (totalRows == 0 || sliceRows == 0 || rowBytes == 0 ||
                colsIn == 0 || (totalRows % sliceRows) != 0) {
                return nullptr;
            }
            const uint64_t fullBytes =
                    static_cast<uint64_t>(totalRows) * rowBytes;
            const uint64_t key =
                    streamCacheKey(hostW, type, 0, totalRows, colsIn);
            auto it = streamCache_.find(key);
            if (it != streamCache_.end() && it->second.bytes >= fullBytes) {
                it->second.lastUse = ++streamClock_;
                return &it->second;
            }
            if (streamCacheBytes_ + fullBytes > streamCacheBudget_) {
                return nullptr;
            }
            void *dev = nullptr;
            if (cudaMalloc(&dev, fullBytes) != cudaSuccess) return nullptr;
            StreamCacheEntry ent;
            ent.dev = dev;
            ent.bytes = fullBytes;
            ent.lastUse = ++streamClock_;
            const uint32_t totalSlices = totalRows / sliceRows;
            ent.valid.assign((totalSlices + 63u) / 64u, 0ull);
            ent.wholeExpert = true;
            auto ins = streamCache_.emplace(key, std::move(ent));
            streamCacheBytes_ += fullBytes;
            return &ins.first->second;
        };
        const uint32_t gateRows = nExperts * ff;
        const uint32_t upRows = nExperts * ff;
        const uint32_t downRows = nExperts * hidden;
        StreamCacheEntry *gEnt = resolveFull(gateW, gateType, gateRows,
                                             gateRowBytes, ff, hidden);
        StreamCacheEntry *uEnt = resolveFull(upW, upType, upRows, upRowBytes,
                                             ff, hidden);
        StreamCacheEntry *dEnt = resolveFull(downW, downType, downRows,
                                             downRowBytes, hidden, ff);
        if (gEnt == nullptr || uEnt == nullptr || dEnt == nullptr) {
            return 1;
        }
        auto ensureFull = [&](StreamCacheEntry *ent, const uint8_t *hostW,
                              uint32_t totalRows, uint32_t sliceRows,
                              uint32_t rowBytes) -> bool {
            const uint32_t totalSlices = totalRows / sliceRows;
            bool allValid = true;
            for (uint32_t s = 0; s < totalSlices; ++s) {
                if (!(ent->valid[s >> 6u] & (1ull << (s & 63u)))) {
                    allValid = false;
                    break;
                }
            }
            if (allValid) return true;
            const uint64_t fullBytes =
                    static_cast<uint64_t>(totalRows) * rowBytes;
            cudaError_t ce = cudaMemcpy(ent->dev, hostW, fullBytes,
                                        cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGroupedExact: resident upload: ") +
                         cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t s = 0; s < totalSlices; ++s) {
                ent->valid[s >> 6u] |= (1ull << (s & 63u));
            }
            return true;
        };
        if (!ensureFull(gEnt, gateW, gateRows, ff, gateRowBytes) ||
            !ensureFull(uEnt, upW, upRows, ff, upRowBytes) ||
            !ensureFull(dEnt, downW, downRows, hidden, downRowBytes)) {
            return -1;
        }
        // Only the experts with a non-empty tail group are part of the Q8_K
        // grid.  The compact bounds preserve the original expert order; the
        // active id list still addresses the full resident weight matrices.
        std::vector<int32_t> activeBounds;
        std::vector<int32_t> activeExperts;
        uint32_t activeCount = 0;
        if (devRoute) {
            activeCount = nExperts;
        } else {
            activeBounds.reserve(nExperts + 1u);
            activeExperts.reserve(nExperts);
            activeBounds.push_back(0);
            for (uint32_t e = 0; e < nExperts; ++e) {
                const int32_t b0 = hostBounds[e];
                const int32_t b1 = hostBounds[e + 1u];
                if (b1 > b0) {
                    activeExperts.push_back(static_cast<int32_t>(e));
                    activeBounds.push_back(b1);
                }
            }
            if (activeExperts.empty()) return 0;
            activeCount = static_cast<uint32_t>(activeExperts.size());
        }
        const uint64_t boundsBytes =
                (devRoute ? (static_cast<uint64_t>(nExperts) + 1u)
                          : activeBounds.size()) *
                sizeof(int32_t);
        const uint64_t expertBytes =
                (devRoute ? static_cast<uint64_t>(nExperts)
                          : activeExperts.size()) *
                sizeof(int32_t);

        auto ensureDev = [&](auto *&p, uint64_t &cap, uint64_t need) -> bool {
            if (p != nullptr && cap >= need) return true;
            if (cudaStreamSynchronize(g_stream) != cudaSuccess) return false;
            if (p != nullptr) cudaFree(p);
            p = nullptr;
            cap = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&p), need) !=
                cudaSuccess) {
                return false;
            }
            cap = need;
            return true;
        };
        const uint64_t idxBytes =
                static_cast<uint64_t>(mTotal) * sizeof(int32_t);
        const uint64_t wgtBytes =
                static_cast<uint64_t>(nTok) * K * sizeof(float);
        const uint64_t offBytes =
                static_cast<uint64_t>(nTok + 1u) * sizeof(int32_t);
        const uint64_t listBytes =
                static_cast<uint64_t>(mTotal) * sizeof(int32_t);
        const uint64_t guBytes =
                static_cast<uint64_t>(mTotal) * ff * sizeof(float);
        const uint64_t downBytes =
                static_cast<uint64_t>(nTok) * K * hidden * sizeof(float);
        if (!ensureDev(q4gTokDev_, q4gTokCap_, idxBytes) ||
            !ensureDev(q4gDstDev_, q4gDstCap_, idxBytes) ||
            !ensureDev(q4gBoundsDev_, q4gBoundsCap_, boundsBytes) ||
            !ensureDev(q4gExpertDev_, q4gExpertCap_, expertBytes) ||
            !ensureDev(q4gWgtDev_, q4gWgtCap_, wgtBytes) ||
            !ensureDev(q4gGuA_, q4gGuACap_, guBytes) ||
            !ensureDev(q4gGuB_, q4gGuBCap_, guBytes) ||
            !ensureDev(q4gAct_, q4gActCap_, guBytes) ||
            !ensureDev(q4gDown_, q4gDownCap_, downBytes) ||
            !ensureDev(q4gTailOffDev_, q4gTailOffCap_, offBytes) ||
            !ensureDev(q4gTailListDev_, q4gTailListCap_, listBytes)) {
            errMsg = "qwen4MoeGroupedExact: scratch allocation failed";
            return -1;
        }
        const uint32_t gBpr = hidden / 256u;
        const uint32_t dBpr = ff / 256u;
        const uint64_t q8kNeed =
                static_cast<uint64_t>(mTotal) * std::max(gBpr, dBpr) *
                kQ8K_STRIDE;
        if (q8kBatch_ == nullptr || q8kBatchBytes_ < q8kNeed) {
            cudaStreamSynchronize(g_stream);
            if (q8kBatch_ != nullptr) cudaFree(q8kBatch_);
            q8kBatch_ = nullptr;
            q8kBatchBytes_ = 0;
            cudaError_t ce = cudaMalloc(&q8kBatch_, q8kNeed);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGroupedExact: q8k allocation: ") +
                         cudaGetErrorString(ce);
                return -1;
            }
            q8kBatchBytes_ = q8kNeed;
        }

        cudaError_t ce = cudaSuccess;
        if (!devRoute) {
            std::vector<int32_t> hostOff(nTok + 1u, 0);
            for (uint32_t i = 0; i < mTotal; ++i) {
                ++hostOff[static_cast<size_t>(hostTok[i]) + 1u];
            }
            for (uint32_t ti = 0; ti < nTok; ++ti) {
                hostOff[ti + 1u] += hostOff[ti];
            }
            std::vector<int32_t> hostList(mTotal);
            std::vector<int32_t> cursor(hostOff.begin(), hostOff.end() - 1);
            for (uint32_t i = 0; i < mTotal; ++i) {
                const int32_t ti = hostTok[i];
                hostList[cursor[ti]++] = static_cast<int32_t>(i);
            }
            auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
            const uint64_t offTok = 0;
            const uint64_t offDst = align16(offTok + idxBytes);
            const uint64_t offBounds = align16(offDst + idxBytes);
            const uint64_t offWgt = align16(offBounds + boundsBytes);
            const uint64_t offOff = align16(offWgt + wgtBytes);
            const uint64_t offList = align16(offOff + offBytes);
            const uint64_t offExpert = align16(offList + listBytes);
            const uint64_t routeBytes = align16(offExpert + expertBytes);
            if (q4gRoutePinCap_ < routeBytes) {
                if (q4gRouteEvt_ != nullptr && q4gRouteBusy_) {
                    cudaEventSynchronize(q4gRouteEvt_);
                    q4gRouteBusy_ = false;
                }
                if (q4gRoutePin_ != nullptr) cudaFreeHost(q4gRoutePin_);
                q4gRoutePin_ = nullptr;
                q4gRoutePinCap_ = 0;
                cudaError_t ce = cudaHostAlloc(&q4gRoutePin_, routeBytes,
                                               cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeGroupedExact: cudaHostAlloc: ") +
                             cudaGetErrorString(ce);
                    return -1;
                }
                q4gRoutePinCap_ = routeBytes;
            }
            if (q4gRouteEvt_ == nullptr) {
                cudaError_t ce = cudaEventCreateWithFlags(
                        &q4gRouteEvt_, cudaEventDisableTiming);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeGroupedExact: event create: ") +
                             cudaGetErrorString(ce);
                    return -1;
                }
            }
            if (q4gRouteBusy_) {
                cudaError_t ce = cudaEventSynchronize(q4gRouteEvt_);
                if (ce != cudaSuccess) {
                    errMsg = std::string("qwen4MoeGroupedExact: route fence: ") +
                             cudaGetErrorString(ce);
                    return -1;
                }
                q4gRouteBusy_ = false;
            }
            uint8_t *pin = static_cast<uint8_t *>(q4gRoutePin_);
            std::memcpy(pin + offTok, hostTok, idxBytes);
            std::memcpy(pin + offDst, hostDst, idxBytes);
            std::memcpy(pin + offBounds, activeBounds.data(), boundsBytes);
            std::memcpy(pin + offWgt, hostWgt, wgtBytes);
            std::memcpy(pin + offOff, hostOff.data(), offBytes);
            std::memcpy(pin + offList, hostList.data(), listBytes);
            std::memcpy(pin + offExpert, activeExperts.data(), expertBytes);
            cudaError_t ce = cudaMemcpyAsync(q4gTokDev_, pin + offTok, idxBytes,
                                             cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gDstDev_, pin + offDst, idxBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gBoundsDev_, pin + offBounds, boundsBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gExpertDev_, pin + offExpert, expertBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gWgtDev_, pin + offWgt, wgtBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gTailOffDev_, pin + offOff, offBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(q4gTailListDev_, pin + offList, listBytes,
                                     cudaMemcpyHostToDevice, g_stream);
            if (ce == cudaSuccess) ce = cudaEventRecord(q4gRouteEvt_, g_stream);
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGroupedExact: route upload: ") +
                         cudaGetErrorString(ce);
                return -1;
            }
            q4gRouteBusy_ = true;
            q4gRouteBusy_ = true;
        } else {
            kQ4FillGroupIds<<<(nExperts + 255u) / 256u, 256, 0, g_stream>>>(
                    q4gExpertDev_, nExperts);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                errMsg = std::string("qwen4MoeGroupedExact: identity: ") +
                         cudaGetErrorString(ce);
                return -1;
            }
        }

        const int32_t *pTok = devRoute ? devTok : q4gTokDev_;
        const int32_t *pDst = devRoute ? devDst : q4gDstDev_;
        const int32_t *pBounds = devRoute ? devBounds : q4gBoundsDev_;
        const int32_t *pExpert = q4gExpertDev_;
        const int32_t *pTailOff = devRoute ? devTailOff : q4gTailOffDev_;
        const int32_t *pTailList = devRoute ? devTailList : q4gTailListDev_;
        const float *pWgt = devRoute ? devWgt : q4gWgtDev_;
        const uint32_t hiddenBlocks = (hidden + 255u) / 256u;
        kQwen4MoeGatherXGrouped<<<dim3(hiddenBlocks, mTotal), 256, 0,
                                  g_stream>>>(
                mixDev, pTok, q4gDown_, mTotal, hidden);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: gather: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        const uint32_t gStride = gBpr * kQ8K_STRIDE;
        kQuantizeQ8K_Batch<<<dim3(gBpr, mTotal), 256, 0, g_stream>>>(
                q4gDown_, q8kBatch_, hidden, mTotal, gStride);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: gate/up quantize: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        const dim3 guGrid((ff + 7u) / 8u, (maxRows + 3u) / 4u, activeCount);
        kQGemmKxQ8KGrouped<kTypeIQ4XS><<<guGrid, dim3(32u, 8u), 0,
                                         g_stream>>>(
                static_cast<const uint8_t *>(gEnt->dev), q8kBatch_, q4gGuA_,
                pBounds, nullptr, pExpert, ff, gBpr, gateRowBytes,
                gStride);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: gate grouped: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        kQGemmKxQ8KGrouped<kTypeIQ4XS><<<guGrid, dim3(32u, 8u), 0,
                                         g_stream>>>(
                static_cast<const uint8_t *>(uEnt->dev), q8kBatch_, q4gGuB_,
                pBounds, nullptr, pExpert, ff, gBpr, upRowBytes,
                gStride);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: up grouped: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        const uint32_t nAct = mTotal * ff;
        kQwen4MoeSiluMulExact<<<(nAct + 255u) / 256u, 256, 0, g_stream>>>(
                q4gGuA_, q4gGuB_, q4gAct_, nAct);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: silu: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        const uint32_t dStride = dBpr * kQ8K_STRIDE;
        kQuantizeQ8K_Batch<<<dim3(dBpr, mTotal), 256, 0, g_stream>>>(
                q4gAct_, q8kBatch_, ff, mTotal, dStride);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: down quantize: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        const dim3 downGrid((hidden + 7u) / 8u, (maxRows + 3u) / 4u,
                            activeCount);
        kQGemmKxQ8KGrouped<kTypeQ4K><<<downGrid, dim3(32u, 8u), 0,
                                       g_stream>>>(
                static_cast<const uint8_t *>(dEnt->dev), q8kBatch_, q4gDown_,
                pBounds, pDst, pExpert, hidden, dBpr,
                downRowBytes, dStride);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: down grouped: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        kQwen4MoeTailScatter<<<nTok, 256, 0, g_stream>>>(
                q4gDown_, pWgt, pDst, pTailOff, pTailList,
                static_cast<float *>(moeAccDev_), nTok,
                hidden);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            errMsg = std::string("qwen4MoeGroupedExact: tail scatter: ") +
                     cudaGetErrorString(ce);
            return -1;
        }
        return 0;
    }

}// namespace tinycoder::gpu
