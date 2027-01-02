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

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "DFlashLoader.hpp"
#include "MuseVisionImage.hpp"
#include "gpu/DFlashGpu.hpp"
#include "gpu/MuseGpu.hpp"
#include "gpu/MuseVisionGpu.hpp"

namespace tinycoder::musegpu {

    namespace {

        struct DeviceGuard {
            int prev = 0;
            explicit DeviceGuard(int device) {
                cudaGetDevice(&prev);
                cudaSetDevice(device);
            }
            ~DeviceGuard() { cudaSetDevice(prev); }
            DeviceGuard(const DeviceGuard &) = delete;
            DeviceGuard &operator=(const DeviceGuard &) = delete;
        };

        bool residentEnabled() {
            static const bool enabled = [] {
                // The global CPU switch (TINYCODER_GPU=0) must disable every
                // resident GPU path, not only the dense qwen2 adapter; the CPU
                // benchmark and the CPU text-gate row rely on it.
                const char *g = std::getenv("TINYCODER_GPU");
                if (g != nullptr && (g[0] == '0' || g[0] == '\0')) return false;
                const char *e = std::getenv("TINYCODER_MUSE_GPU");
                if (e != nullptr && (e[0] == '0' || e[0] == '\0')) return false;
                return available();
            }();
            return enabled;
        }

        Resident &targetResident() {
            static Resident R;
            return R;
        }

        const void *&targetOwner() {
            static const void *owner = nullptr;
            return owner;
        }

        struct SplitBridge {
            const Model *owner = nullptr;
            Resident R0;
            Resident R1;
            uint32_t split = 0;
            bool built = false;
        };

        SplitBridge &splitBridge() {
            static SplitBridge S;
            return S;
        }

        void clearSplit() {
            SplitBridge &S = splitBridge();
            if (!S.built) return;
            cudaSetDevice(0);
            clear(S.R0);
            cudaSetDevice(1);
            clear(S.R1);
            S.built = false;
            S.owner = nullptr;
            cudaSetDevice(0);
        }

        struct TpBridge {
            const Model *owner = nullptr;
            Resident R0;
            Resident R1;
            bool built = false;
        };

        TpBridge &tpBridge() {
            static TpBridge T;
            return T;
        }

        void clearTp() {
            TpBridge &T = tpBridge();
            if (!T.built) return;
            cudaSetDevice(0);
            clear(T.R0);
            cudaSetDevice(1);
            clear(T.R1);
            T.built = false;
            T.owner = nullptr;
            cudaSetDevice(0);
        }

        Resident &residentFor(const Model &m, bool &ok, std::string &err) {
            Resident &R = targetResident();
            const void *&owner = targetOwner();
            clearTp();
            if (owner != &m || !R.built) {
                if (R.built) clear(R);
                if (!build(R, m, err)) {
                    ok = false;
                    return R;
                }
                owner = &m;
            }
            ok = true;
            return R;
        }

        Resident *residentIfBuilt(const Model &m) {
            SplitBridge &S = splitBridge();
            if (S.owner == &m && S.built) return &S.R0;
            Resident &R = targetResident();
            if (targetOwner() == &m && R.built) return &R;
            return nullptr;
        }

        std::pair<uint64_t, uint64_t> attentionChunksFor(const Model &m) {
            SplitBridge &S = splitBridge();
            if (S.owner == &m && S.built) {
                return {S.R0.attnGemmChunks + S.R1.attnGemmChunks,
                        S.R0.attnFmaChunks + S.R1.attnFmaChunks};
            }
            Resident &R = targetResident();
            if (targetOwner() == &m && R.built)
                return {R.attnGemmChunks, R.attnFmaChunks};
            return {0, 0};
        }

        uint64_t headCallsFor(const Model &m) {
            TpBridge &T = tpBridge();
            if (T.owner == &m && T.built) return T.R0.headCalls;
            SplitBridge &S = splitBridge();
            if (S.owner == &m && S.built)
                return S.R0.headCalls + S.R1.headCalls;
            Resident &R = targetResident();
            if (targetOwner() == &m && R.built) return R.headCalls;
            return 0;
        }

        uint64_t tpChunksFor(const Model &m) {
            TpBridge &T = tpBridge();
            if (T.owner == &m && T.built) return T.R0.tpChunks;
            return 0;
        }

        std::pair<uint64_t, uint64_t> splitPipelineChunksFor(const Model &m) {
            SplitBridge &S = splitBridge();
            if (S.owner == &m && S.built) {
                return {S.R0.splitPipelineChunks + S.R1.splitPipelineChunks,
                        S.R0.splitSequentialChunks + S.R1.splitSequentialChunks};
            }
            Resident &R = targetResident();
            if (targetOwner() == &m && R.built)
                return {R.splitPipelineChunks, R.splitSequentialChunks};
            return {0, 0};
        }

        /// Enable both peer directions. The two booleans passed to
        /// placementUsable are the enable results, not just capability probes.
        bool enablePeers() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
                cudaGetLastError();
                return false;
            }
            int canTargetToDrafter = 0;
            int canDrafterToTarget = 0;
            if (cudaDeviceCanAccessPeer(&canTargetToDrafter, 0, 1) != cudaSuccess ||
                cudaDeviceCanAccessPeer(&canDrafterToTarget, 1, 0) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (canTargetToDrafter == 0 || canDrafterToTarget == 0) return false;
            cudaSetDevice(0);
            const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
            const bool targetToDrafter =
                    e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled;
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            cudaSetDevice(1);
            const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
            const bool drafterToTarget =
                    e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled;
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            cudaSetDevice(0);
            return dflash::placementUsable(count >= 2, targetToDrafter, drafterToTarget);
        }

        struct DFlashBridge {
            const Model *owner = nullptr;
            std::unique_ptr<dflash::Loader> loader;
            dflash::Drafter drafter;
            bool engineBuilt = false;
            bool captureActive = false;
            TapSink sink;
        };

        DFlashBridge &dflashBridge() {
            static DFlashBridge G;
            return G;
        }

        bool splitRequested(const Model &m) {
            const char *gpu = std::getenv("TINYCODER_GPUS");
            if (gpu != nullptr && gpu[0] == '1' && gpu[1] == '\0') return false;
            const bool gpu2 = gpu != nullptr && gpu[0] == '2' && gpu[1] == '\0';
            return gpu2 || m.config().maxSeqLen > 2048u;
        }

        /// @brief True when a split fallback must be reported even without
        /// TINYCODER_MUSE_DEBUG: the explicit two-card benchmark mode has to
        /// make a one-card fallback visible to the audit.
        bool splitFallbackVisible() {
            const char *gpu = std::getenv("TINYCODER_GPUS");
            if (gpu != nullptr && gpu[0] == '2' && gpu[1] == '\0') return true;
            return std::getenv("TINYCODER_MUSE_DEBUG") != nullptr;
        }

        bool tpRequested(const Model &m) {
            const char *e = std::getenv("TINYCODER_MUSE_TP");
            if (e == nullptr || e[0] != '1' || e[1] != '\0') return false;
            return splitRequested(m);
        }

        bool buildSplit(const Model &m, std::string &err) {
            SplitBridge &S = splitBridge();
            if (S.owner == &m && S.built) return true;
            if (S.built) clearSplit();
            clearTp();
            if (!enablePeers()) {
                err = "the two cards cannot peer";
                return false;
            }
            const auto &layers = m.debugGetLayers();
            if (layers.empty()) {
                err = "no layers";
                return false;
            }
            // The single-card target must not stay resident alongside the two
            // split stages: card 0 cannot hold the full target plus stage 0.
            Resident &single = targetResident();
            if (single.built) {
                cudaSetDevice(0);
                clear(single);
                targetOwner() = nullptr;
            }
            const uint32_t n = static_cast<uint32_t>(layers.size());
            const uint32_t split = n / 2u;
            {
                DeviceGuard g0(0);
                if (!build(S.R0, m, err, 0, 0, split, 0)) {
                    clear(S.R0);
                    return false;
                }
            }
            {
                DeviceGuard g1(1);
                const uint32_t twins0 = static_cast<uint32_t>(S.R0.fp16TwinLayers.size());
                const uint32_t budget = twins0 < 49u ? 49u - twins0 : 0u;
                if (!build(S.R1, m, err, 0, split, n, budget)) {
                    clear(S.R1);
                    cudaSetDevice(0);
                    clear(S.R0);
                    return false;
                }
            }
            S.owner = &m;
            S.split = split;
            S.built = true;
            cudaSetDevice(0);
            return true;
        }

        bool buildTpBridge(const Model &m, std::string &err) {
            TpBridge &T = tpBridge();
            if (T.owner == &m && T.built) return true;
            if (T.built) clearTp();
            clearSplit();
            if (!enablePeers()) {
                err = "the two cards cannot peer";
                return false;
            }
            const auto &layers = m.debugGetLayers();
            if (layers.empty()) {
                err = "no layers";
                return false;
            }
            Resident &single = targetResident();
            if (single.built) {
                cudaSetDevice(0);
                clear(single);
                targetOwner() = nullptr;
            }
            {
                DeviceGuard g0(0);
                if (!buildTp(T.R0, m, err, 0, 0)) {
                    clear(T.R0);
                    return false;
                }
            }
            {
                DeviceGuard g1(1);
                if (!buildTp(T.R1, m, err, 0, 1)) {
                    clear(T.R1);
                    cudaSetDevice(0);
                    clear(T.R0);
                    return false;
                }
            }
            T.owner = &m;
            T.built = true;
            cudaSetDevice(0);
            return true;
        }

        bool dflashSinkCallback(void *ctx, const float *taps, uint32_t rows,
                                uint32_t pos, uint32_t hidden, void *stream) {
            auto *G = static_cast<DFlashBridge *>(ctx);
            if (G == nullptr || !G->captureActive || !G->engineBuilt) return false;
            (void) hidden;
            std::string err;
            if (!dflash::ingestTargetRows(G->drafter, taps, rows, pos, stream, err))
                return false;
            // A normal prompt/single-token sink is not a deferred verification
            // batch: clear any stale deferred counters on the target.
            if (G->owner != nullptr) {
                if (Resident *R = residentIfBuilt(*G->owner)) {
                    R->dflashDeferredRows = 0;
                    R->dflashDeferredPos = 0;
                }
            }
            return true;
        }

        const TapSink *dflashTargetTapSink(const Model &m) {
            DFlashBridge &G = dflashBridge();
            if (!G.captureActive || G.owner != &m) return nullptr;
            Resident *R = residentIfBuilt(m);
            if (R == nullptr || R->dflashTapStage == nullptr) return nullptr;
            return &G.sink;
        }

        bool tpEligible(const Model &m, const std::vector<int32_t> &tokens,
                        bool computeAllLogits, const std::vector<float> *mediaRows,
                        const std::vector<int32_t> *mediaPositions) {
            if (!tpRequested(m) || computeAllLogits || tokens.empty()) return false;
            const char *drafter = std::getenv("TINYCODER_SPEC_DRAFTER");
            if (drafter != nullptr &&
                std::string(drafter) == "dflash")
                return false;
            // The n-gram/speculative verification batch is an all-logits
            // request on the ordered path; switching residents would lose the
            // prompt KV.  Keep the whole generation ordered while it is on
            // (the default); the TP prefill/decode runs with TINYCODER_SPEC=0.
            const char *spec = std::getenv("TINYCODER_SPEC");
            if (spec == nullptr || spec[0] != '0' || spec[1] != '\0') return false;
            if (dflashTargetTapSink(m) != nullptr) return false;
            if (mediaRows != nullptr && !mediaRows->empty()) return false;
            if (mediaPositions != nullptr && !mediaPositions->empty()) return false;
            return true;
        }

        dflash::TargetSource targetSource(const Resident &R) {
            dflash::TargetSource src;
            src.hidden = R.hidden;
            src.vocab = R.vocab;
            src.nLayers = R.nLayers;
            src.lmHead = R.lmHead;
            src.lmHeadType = R.lmHeadType;
            src.lmHeadRows = R.lmHeadRows;
            src.tokenEmbd = R.tokenEmbd;
            src.tokenEmbdRows = R.tokenEmbdRows;
            src.logitScale = R.logitScale;
            src.softcap = R.softcap;
            src.targetDevice = 0;
            return src;
        }

        dflash::TargetSource targetSourceSplit(const Resident &R0, const Resident &R1) {
            dflash::TargetSource src;
            src.hidden = R0.hidden;
            src.vocab = R0.vocab;
            src.nLayers = R0.modelLayers;
            src.lmHead = R1.lmHead;
            src.lmHeadType = R1.lmHeadType;
            src.lmHeadRows = R1.lmHeadRows;
            src.tokenEmbd = R0.tokenEmbd;
            src.tokenEmbdRows = R0.tokenEmbdRows;
            src.logitScale = R0.logitScale;
            src.softcap = R0.softcap;
            src.targetDevice = 0;
            src.lmHeadDevice = 1;
            return src;
        }

        bool dflashAvailableFor(const Model &m, const std::string &targetPath) {
            if (m.config().architecture != ARCH_MUSE_GLIMMER) return false;
            DFlashBridge &G = dflashBridge();
            if (G.engineBuilt && G.owner == &m) return true;
            std::string err;
            if (dflash::findDrafterPath(targetPath, err).empty()) return false;
            DeviceGuard guard(0);
            return enablePeers();
        }

        bool dflashSetCaptureFor(const Model &m, const std::string &targetPath, bool on,
                                 std::string &err) {
            err.clear();
            DFlashBridge &G = dflashBridge();
            if (!on) {
                if (G.owner == &m) {
                    if (Resident *R = residentIfBuilt(m)) {
                        DeviceGuard guard(0);
                        SplitBridge &S = splitBridge();
                        if (S.owner == &m && S.built) {
                            S.R1.dflashTapStage = nullptr;
                            S.R1.dflashTapLayers.clear();
                            S.R1.dflashTapMaxRows = 0;
                        }
                        freeDflashTapStage(*R);
                    }
                    G.captureActive = false;
                }
                return true;
            }
            if (m.config().architecture != ARCH_MUSE_GLIMMER) {
                err = "DFlash: target is not Muse-Glimmer";
                return false;
            }
            {
                DeviceGuard guard(0);
                const std::string path = dflash::findDrafterPath(targetPath, err);
                if (path.empty()) {
                    if (err.empty()) err = "DFlash: no drafter GGUF found";
                    if (G.owner == &m) {
                        if (Resident *R = residentIfBuilt(m)) {
                            freeDflashTapStage(*R);
                        }
                        G.captureActive = false;
                    }
                    return false;
                }
                if (G.owner != &m) {
                    if (G.engineBuilt) {
                        DeviceGuard guard1(1);
                        dflash::clear(G.drafter);
                        G.engineBuilt = false;
                    }
                    G.loader.reset();
                    G.captureActive = false;
                    G.owner = &m;
                }
                if (G.engineBuilt &&
                    (G.loader == nullptr || G.loader->path() != path)) {
                    DeviceGuard guard1(1);
                    dflash::clear(G.drafter);
                    G.engineBuilt = false;
                    G.loader.reset();
                }
                G.captureActive = false;
                if (splitRequested(m)) {
                    if (!buildSplit(m, err)) return false;
                } else {
                    bool ok = false;
                    residentFor(m, ok, err);
                    if (!ok) return false;
                }
                if (!enablePeers()) {
                    err = "DFlash: the two cards cannot peer";
                    return false;
                }
                if (!G.engineBuilt) {
                    G.loader = std::make_unique<dflash::Loader>();
                    if (!G.loader->load(path, err)) {
                        G.loader.reset();
                        return false;
                    }
                }
            }
            if (!G.engineBuilt) {
                DeviceGuard guard(0);
                bool ok = false;
                dflash::TargetSource src;
                if (splitRequested(m)) {
                    SplitBridge &S = splitBridge();
                    src = targetSourceSplit(S.R0, S.R1);
                } else {
                    Resident &R = residentFor(m, ok, err);
                    if (!ok) return false;
                    src = targetSource(R);
                }
                if (!dflash::build(G.drafter, *G.loader, src, err)) {
                    G.loader.reset();
                    return false;
                }
                G.engineBuilt = true;
            }
            {
                DeviceGuard guard(0);
                Resident *R = nullptr;
                SplitBridge *S = nullptr;
                if (splitRequested(m)) {
                    S = &splitBridge();
                    R = &S->R0;
                } else {
                    bool ok = false;
                    Resident &single = residentFor(m, ok, err);
                    if (!ok) return false;
                    R = &single;
                }
                const auto &cfg = G.loader->config();
                if (!allocateDflashTapStage(
                            *R, cfg.targetLayers.data(),
                            static_cast<uint32_t>(cfg.targetLayers.size()), 512u, err)) {
                    return false;
                }
                if (S != nullptr) {
                    S->R1.dflashTapStage = R->dflashTapStage;
                    S->R1.dflashTapLayers = R->dflashTapLayers;
                    S->R1.dflashTapMaxRows = R->dflashTapMaxRows;
                }
            }
            G.sink.fn = dflashSinkCallback;
            G.sink.ctx = &G;
            G.sink.captureOnly = false;
            G.captureActive = true;
            return true;
        }

        bool dflashSyncCommittedFor(const Model &m, size_t committed,
                                    std::string &err) {
            DFlashBridge &G = dflashBridge();
            if (!G.captureActive || G.owner != &m || !G.engineBuilt) {
                err = "DFlash: capture is not active";
                return false;
            }
            Resident *R = residentIfBuilt(m);
            if (R == nullptr) {
                err = "DFlash: target resident is not built";
                return false;
            }
            if (committed > R->dflashDeferredRows) {
                err = "DFlash: committed rows exceed the captured verification batch";
                return false;
            }
            if (committed > 0 &&
                !dflash::ingestTargetRows(G.drafter, R->dflashTapStage,
                                          static_cast<uint32_t>(committed),
                                          R->dflashDeferredPos, R->stream, err)) {
                return false;
            }
            // Deliberately keep the target deferred pointers/counter: the
            // target stage still holds the entire verification batch, and the
            // next target verification will overwrite it. Only the ring prefix
            // is committed.
            return true;
        }

        std::vector<int32_t> dflashDraftFor(const Model &m, int32_t pendingToken,
                                            uint32_t maxDraft, uint32_t anchorPos) {
            DFlashBridge &G = dflashBridge();
            if (!G.captureActive || G.owner != &m || !G.engineBuilt) return {};
            std::string err;
            return dflash::draft(G.drafter, pendingToken, anchorPos, maxDraft, err);
        }

        void dflashResetFor(const Model &m) {
            DFlashBridge &G = dflashBridge();
            if (G.owner != &m) return;
            if (G.engineBuilt) dflash::reset(G.drafter);
            if (Resident *R = residentIfBuilt(m)) {
                R->dflashDeferredRows = 0;
                R->dflashDeferredPos = 0;
            }
        }

        std::vector<float> dflashDebugEmbedRawFor(const Model &m, int32_t token) {
            std::vector<float> out;
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return out;
            std::string err;
            dflash::debugEmbedRaw(G.drafter, token, out, err);
            return out;
        }

        std::vector<float> dflashDebugFeaturesFor(const Model &m,
                                                  const std::vector<float> &taps,
                                                  uint32_t rows, uint32_t pos,
                                                  uint32_t layer, std::vector<float> &k,
                                                  std::vector<float> &v) {
            std::vector<float> h;
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return h;
            std::string err;
            dflash::debugTargetFeatures(G.drafter, taps.data(), rows, pos, layer, h, k,
                                        v, err);
            return h;
        }

        bool dflashDebugIngestHostFor(const Model &m, const std::vector<float> &taps,
                                      uint32_t rows, uint32_t pos) {
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return false;
            std::string err;
            return dflash::debugIngestHost(G.drafter, taps.data(), rows, pos, err);
        }

        size_t dflashDebugValidEndFor(const Model &m) {
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return 0;
            return dflash::debugValidEnd(G.drafter);
        }

        bool dflashDebugAnchorValidFor(const Model &m, uint32_t anchorPos) {
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return false;
            return dflash::debugAnchorValid(G.drafter, anchorPos);
        }

        std::vector<float> dflashDebugRingKFor(const Model &m, uint32_t layer,
                                               uint32_t head, uint32_t pos) {
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return {};
            return dflash::debugRingK(G.drafter, layer, head, pos);
        }

        size_t dflashDebugTargetDeferredRowsFor(const Model &m) {
            Resident *R = residentIfBuilt(m);
            return R == nullptr ? 0 : R->dflashDeferredRows;
        }

        std::vector<float> dflashDebugRingVFor(const Model &m, uint32_t layer,
                                               uint32_t head, uint32_t pos) {
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return {};
            return dflash::debugRingV(G.drafter, layer, head, pos);
        }

        bool dflashDebugDraftLayerFor(const Model &m, const std::vector<float> &hidden,
                                      uint32_t rows, uint32_t pos0, uint32_t layer,
                                      std::vector<float> &out) {
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return false;
            std::string err;
            return dflash::debugDraftLayer(G.drafter, hidden.data(), rows, pos0, layer,
                                           out, err);
        }

        bool dflashDebugConvProjFor(const Model &m, const std::vector<float> &norm,
                                    uint32_t rows, uint32_t layer, bool ffn,
                                    std::vector<float> &out) {
            DFlashBridge &G = dflashBridge();
            if (!G.engineBuilt || G.owner != &m) return false;
            std::string err;
            return dflash::debugDflashConvProj(G.drafter, norm.data(), rows, layer, ffn,
                                               out, err);
        }

    }// namespace

    void release(const Model &m) {
        DFlashBridge &G = dflashBridge();
        if (G.owner == &m) {
            if (G.engineBuilt) {
                DeviceGuard guard(1);
                dflash::clear(G.drafter);
            }
            G.loader.reset();
            G.engineBuilt = false;
            G.captureActive = false;
            G.sink = TapSink{};
            G.owner = nullptr;
        }
        SplitBridge &S = splitBridge();
        if (S.owner == &m) {
            if (S.built) clearSplit();
            else
                S.owner = nullptr;
        }
        TpBridge &T = tpBridge();
        if (T.owner == &m) {
            if (T.built) clearTp();
            else
                T.owner = nullptr;
        }
        if (targetOwner() == &m) {
            if (targetResident().built) {
                DeviceGuard guard(0);
                clear(targetResident());
            }
            targetOwner() = nullptr;
        }
    }

}// namespace tinycoder::musegpu

namespace tinycoder {

    tinycoder::Array<float> Model::forwardMuseGpu(
            const std::vector<int32_t> &tokens, bool computeAllLogits,
            const std::vector<float> *mediaRows,
            const std::vector<int32_t> *mediaPositions) {
        tinycoder::musegpu::DeviceGuard guard(0);
        if (!tinycoder::musegpu::residentEnabled()) return {};
        bool ok = false;
        std::string err;
        const bool tpWanted = tinycoder::musegpu::tpEligible(
                *this, tokens, computeAllLogits, mediaRows, mediaPositions);
        const bool tpHoldsPrefix = tinycoder::musegpu::tpBridge().built &&
                                   tinycoder::musegpu::tpBridge().owner == this;
        if (kvCache_.pos > 0 && tpWanted != tpHoldsPrefix) {
            // Each resident family has its own K/V store, so a request that
            // switches families cannot continue the old prefix. Reset the
            // position and recompute from the request's tokens.
            std::fprintf(stderr,
                         "[musegpu] resident switch at pos %zu resets the prompt prefix\n",
                         kvCache_.pos);
            kvCache_.pos = 0;
        }
        if (tpWanted) {
            if (tinycoder::musegpu::buildTpBridge(*this, err)) {
                auto &T = tinycoder::musegpu::tpBridge();
                tinycoder::Array<float> logits(
                        tinycoder::Shape{size_t{1}, config_.vocabSize});
                const uint32_t n = static_cast<uint32_t>(tokens.size());
                const uint32_t pos = static_cast<uint32_t>(kvCache_.pos);
                const int rc =
                        n > 1u ? tinycoder::musegpu::enqueuePrefillTp(
                                         T.R0, T.R1, *this, tokens.data(), n, pos,
                                         logits.data(), err)
                               : tinycoder::musegpu::enqueueTokenTp(
                                         T.R0, T.R1, *this, tokens.data(), n, pos,
                                         logits.data(), err);
                if (rc == 1) {
                    museGpuRan_ = true;
                    kvCache_.pos += tokens.size();
                    return logits;
                }
                if (abortRequested()) return {};
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                    std::fprintf(stderr, "[musegpu] TP failed, ordered fallback: %s\n",
                                 err.c_str());
            } else if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr) {
                std::fprintf(stderr, "[musegpu] TP build failed, ordered fallback: %s\n",
                             err.c_str());
            }
        }
        if (kvCache_.pos > 0 && tinycoder::musegpu::tpBridge().built &&
            tinycoder::musegpu::tpBridge().owner == this) {
            // The TP attempt failed (build or forward); the ordered fallback
            // starts with an empty K/V store and cannot continue the prefix.
            std::fprintf(stderr,
                         "[musegpu] TP fallback at pos %zu starts a fresh prefix\n",
                         kvCache_.pos);
            kvCache_.pos = 0;
        }
        if (tinycoder::musegpu::splitRequested(*this)) {
            if (tinycoder::musegpu::buildSplit(*this, err)) {
                auto &S = tinycoder::musegpu::splitBridge();
                const tinycoder::musegpu::TapSink *splitTap =
                        tinycoder::musegpu::dflashTargetTapSink(*this);
                if (mediaRows != nullptr && mediaPositions != nullptr) {
                    S.R0.mediaRows = *mediaRows;
                    S.R0.mediaPositions = *mediaPositions;
                }
                tinycoder::Array<float> logits(
                        tinycoder::Shape{computeAllLogits ? tokens.size() : size_t{1},
                                         config_.vocabSize});
                const int src =
                        (tokens.size() > 1 && !computeAllLogits)
                                ? tinycoder::musegpu::enqueuePrefillSplit(
                                          S.R0, S.R1, *this, tokens.data(),
                                          static_cast<uint32_t>(tokens.size()),
                                          static_cast<uint32_t>(kvCache_.pos), logits.data(),
                                          err, false, nullptr, splitTap)
                        : (tokens.size() > 1 && computeAllLogits)
                                ? tinycoder::musegpu::enqueuePrefillSplit(
                                          S.R0, S.R1, *this, tokens.data(),
                                          static_cast<uint32_t>(tokens.size()),
                                          static_cast<uint32_t>(kvCache_.pos), nullptr, err,
                                          true, logits.data(), splitTap)
                                : tinycoder::musegpu::enqueueTokenSplit(
                                          S.R0, S.R1, *this, tokens.data(),
                                          static_cast<uint32_t>(tokens.size()),
                                          static_cast<uint32_t>(kvCache_.pos),
                                          computeAllLogits, logits.data(), err, splitTap);
                S.R0.mediaRows.clear();
                S.R0.mediaPositions.clear();
                if (src == 1) {
                    static bool proofLogged = false;
                    if (!proofLogged) {
                        proofLogged = true;
                        std::fprintf(stderr,
                                     "[musegpu] two-card forward complete: "
                                     "card 0 layers [0,%u), card 1 layers [%u,%u)\n",
                                     S.split, S.split, S.R0.modelLayers);
                    }
                    museGpuRan_ = true;
                    kvCache_.pos += tokens.size();
                    return logits;
                }
                if (abortRequested()) return {};
                if (tinycoder::musegpu::splitFallbackVisible())
                    std::fprintf(stderr, "[musegpu] split failed, single-card fallback: %s\n",
                                 err.c_str());
            } else if (tinycoder::musegpu::splitFallbackVisible()) {
                std::fprintf(stderr, "[musegpu] split build failed, single-card fallback: %s\n",
                             err.c_str());
            }
        } else {
            tinycoder::musegpu::clearSplit();
        }
        auto &R = tinycoder::musegpu::residentFor(*this, ok, err);
        if (!ok) {
            if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                std::fprintf(stderr, "[musegpu] fallback to CPU: %s\n", err.c_str());
            return {};
        }
        const tinycoder::musegpu::TapSink *tap =
                tinycoder::musegpu::dflashTargetTapSink(*this);
        tinycoder::Array<float> logits(
                tinycoder::Shape{computeAllLogits ? tokens.size() : size_t{1}, config_.vocabSize});
        if (mediaRows != nullptr && mediaPositions != nullptr) {
            R.mediaRows = *mediaRows;
            R.mediaPositions = *mediaPositions;
        }
        const int rc =
                (tokens.size() > 1 && !computeAllLogits)
                        ? tinycoder::musegpu::enqueuePrefill(
                                  R, *this, tokens.data(),
                                  static_cast<uint32_t>(tokens.size()),
                                  static_cast<uint32_t>(kvCache_.pos), logits.data(), err,
                                  false, nullptr, tap)
                : (tokens.size() > 1 && computeAllLogits)
                        ? tinycoder::musegpu::enqueuePrefill(
                                  R, *this, tokens.data(),
                                  static_cast<uint32_t>(tokens.size()),
                                  static_cast<uint32_t>(kvCache_.pos), nullptr, err, true,
                                  logits.data(), tap)
                        : tinycoder::musegpu::enqueueToken(
                                  R, *this, tokens.data(),
                                  static_cast<uint32_t>(tokens.size()),
                                  static_cast<uint32_t>(kvCache_.pos), computeAllLogits,
                                  logits.data(), err, tap);
        R.mediaRows.clear();
        R.mediaPositions.clear();
        if (rc == 1) {
            museGpuRan_ = true;
            kvCache_.pos += tokens.size();
            return logits;
        }
        if (abortRequested()) return {};
        if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
            std::fprintf(stderr, "[musegpu] path failed: %s\n", err.c_str());
        return {};
    }

    tinycoder::Array<float> Model::forwardMedia(
            const std::vector<int32_t> &tokens,
            const std::vector<std::vector<uint8_t>> &images, uint32_t width, uint32_t height,
            bool computeAllLogits) {
        if (images.empty()) return forwardMuseGpu(tokens, computeAllLogits);
        std::string err;
        if (!mediaVision_) {
            auto vision = std::make_shared<musevision::MuseVisionGpu>();
            if (!musevision::MuseVisionGpu::build(modelPath_, *vision, err)) {
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                    std::fprintf(stderr, "[musegpu] vision build failed: %s\n", err.c_str());
                return {};
            }
            mediaVision_ = std::move(vision);
        }
        const auto &cfg = mediaVision_->config();
        std::vector<float> rows;
        std::vector<int32_t> positions;
        std::vector<float> patches;
        std::vector<uint32_t> imgTokens;
        uint32_t gw = 0;
        uint32_t gh = 0;
        for (const auto &img: images) {
            if (img.size() != static_cast<size_t>(width) * height * 3) {
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                    std::fprintf(stderr, "[musegpu] image size mismatch\n");
                return {};
            }
            if (!musevision::preprocessMuseImage(img.data(), width, height, cfg, patches, gw,
                                                 gh, imgTokens, err)) {
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                    std::fprintf(stderr, "[musegpu] image preprocess failed: %s\n", err.c_str());
                return {};
            }
            std::vector<float> feats;
            if (!mediaVision_->encodeImage(patches, gw, gh, feats, err)) {
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                    std::fprintf(stderr, "[musegpu] image encode failed: %s\n", err.c_str());
                return {};
            }
            rows.insert(rows.end(), feats.begin(), feats.end());
        }
        for (size_t i = 0; i < tokens.size(); ++i)
            if (static_cast<uint32_t>(tokens[i]) == cfg.imageTokenId)
                positions.push_back(static_cast<int32_t>(i));
        if (positions.size() * cfg.projectionDim != rows.size()) {
            if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                std::fprintf(stderr, "[musegpu] image token/feature mismatch: %zu tokens, %zu rows\n",
                             positions.size(), rows.size() / cfg.projectionDim);
            return {};
        }
        return forwardMuseGpu(tokens, computeAllLogits, &rows, &positions);
    }

    tinycoder::Array<float> Model::forwardVideo(
            const std::vector<int32_t> &tokens,
            const std::vector<std::vector<uint8_t>> &frames, uint32_t width, uint32_t height,
            bool computeAllLogits) {
        if (frames.empty()) return forwardMuseGpu(tokens, computeAllLogits);
        std::string err;
        if (!mediaVision_) {
            auto vision = std::make_shared<musevision::MuseVisionGpu>();
            if (!musevision::MuseVisionGpu::build(modelPath_, *vision, err)) {
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                    std::fprintf(stderr, "[musegpu] vision build failed: %s\n", err.c_str());
                return {};
            }
            mediaVision_ = std::move(vision);
        }
        const auto &cfg = mediaVision_->config();
        std::vector<float> patches;
        std::vector<uint32_t> vidTokens;
        std::vector<std::string> stamps;
        uint32_t gw = 0;
        uint32_t gh = 0;
        if (!musevision::preprocessMuseVideo(frames, width, height, cfg, patches, gw, gh,
                                             vidTokens, stamps, err)) {
            if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                std::fprintf(stderr, "[musegpu] video preprocess failed: %s\n", err.c_str());
            return {};
        }
        // preprocessMuseVideo lays the patches out as [groups][2][gh][gw][...];
        // encode each 2-frame group separately and concatenate its features.
        const size_t groups = stamps.size();
        const size_t perGroup = groups > 0 ? patches.size() / groups : patches.size();
        std::vector<float> feats;
        for (size_t g = 0; g < std::max<size_t>(1, groups); ++g) {
            const std::vector<float> sub(patches.begin() + g * perGroup,
                                         patches.begin() + (g + 1) * perGroup);
            std::vector<float> f;
            if (!mediaVision_->encodeImage(sub, gw, gh, f, err)) {
                if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                    std::fprintf(stderr, "[musegpu] video encode failed: %s\n", err.c_str());
                return {};
            }
            feats.insert(feats.end(), f.begin(), f.end());
        }
        std::vector<int32_t> positions;
        for (size_t i = 0; i < tokens.size(); ++i)
            if (static_cast<uint32_t>(tokens[i]) == cfg.videoTokenId)
                positions.push_back(static_cast<int32_t>(i));
        if (positions.size() * cfg.projectionDim != feats.size()) {
            if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                std::fprintf(stderr, "[musegpu] video token/feature mismatch: %zu tokens, %zu rows\n",
                             positions.size(), feats.size() / cfg.projectionDim);
            return {};
        }
        return forwardMuseGpu(tokens, computeAllLogits, &feats, &positions);
    }

    std::pair<uint64_t, uint64_t> Model::debugMuseAttentionChunks() const {
        return tinycoder::musegpu::attentionChunksFor(*this);
    }

    std::pair<uint64_t, uint64_t> Model::debugMuseSplitPipelineChunks() const {
        return tinycoder::musegpu::splitPipelineChunksFor(*this);
    }

    uint64_t Model::debugMuseHeadCalls() const {
        return tinycoder::musegpu::headCallsFor(*this);
    }

    uint64_t Model::debugMuseTpChunks() const {
        return tinycoder::musegpu::tpChunksFor(*this);
    }

    bool Model::dflashAvailable() const {
        return tinycoder::musegpu::dflashAvailableFor(*this, modelPath_);
    }

    bool Model::setDflashCapture(bool on) {
        std::string err;
        const bool ok =
                tinycoder::musegpu::dflashSetCaptureFor(*this, modelPath_, on, err);
        if (!ok && on) {
            const char *dbg = std::getenv("TINYCODER_MUSE_DEBUG");
            if (dbg != nullptr && dbg[0] != '\0')
                std::fprintf(stderr, "[musegpu] dflash capture failed: %s\n",
                             err.c_str());
        }
        return ok;
    }

    bool Model::dflashSyncCommitted(size_t committedRows) {
        std::string err;
        return tinycoder::musegpu::dflashSyncCommittedFor(*this, committedRows, err);
    }

    std::vector<int32_t> Model::dflashDraft(int32_t pendingToken, uint32_t maxDraft) {
        return tinycoder::musegpu::dflashDraftFor(
                *this, pendingToken, maxDraft, static_cast<uint32_t>(kvCache_.pos));
    }

    void Model::dflashReset() {
        tinycoder::musegpu::dflashResetFor(*this);
    }

    std::vector<float> Model::debugDflashEmbedRaw(int32_t token) {
        return tinycoder::musegpu::dflashDebugEmbedRawFor(*this, token);
    }

    std::vector<float> Model::debugDflashFeatures(const std::vector<float> &taps,
                                                  uint32_t rows, uint32_t pos,
                                                  uint32_t layer, std::vector<float> &k,
                                                  std::vector<float> &v) {
        return tinycoder::musegpu::dflashDebugFeaturesFor(*this, taps, rows, pos, layer,
                                                          k, v);
    }

    bool Model::debugDflashIngestHostTaps(const std::vector<float> &taps,
                                          uint32_t rows, uint32_t pos) {
        return tinycoder::musegpu::dflashDebugIngestHostFor(*this, taps, rows, pos);
    }

    size_t Model::debugDflashValidEnd() const {
        return tinycoder::musegpu::dflashDebugValidEndFor(*this);
    }

    bool Model::debugDflashAnchorValid(uint32_t anchorPos) const {
        return tinycoder::musegpu::dflashDebugAnchorValidFor(*this, anchorPos);
    }

    std::vector<float> Model::debugDflashRingK(uint32_t layer, uint32_t head,
                                               uint32_t pos) const {
        return tinycoder::musegpu::dflashDebugRingKFor(*this, layer, head, pos);
    }

    std::vector<float> Model::debugDflashRingV(uint32_t layer, uint32_t head,
                                               uint32_t pos) const {
        return tinycoder::musegpu::dflashDebugRingVFor(*this, layer, head, pos);
    }

    bool Model::debugDflashDraftLayer(const std::vector<float> &hidden, uint32_t rows,
                                      uint32_t pos0, uint32_t layer,
                                      std::vector<float> &out) {
        return tinycoder::musegpu::dflashDebugDraftLayerFor(*this, hidden, rows, pos0,
                                                            layer, out);
    }

    bool Model::debugDflashConvProj(const std::vector<float> &norm, uint32_t rows,
                                    uint32_t layer, bool ffn,
                                    std::vector<float> &out) {
        return tinycoder::musegpu::dflashDebugConvProjFor(*this, norm, rows, layer, ffn,
                                                          out);
    }

    size_t Model::debugDflashTargetDeferredRows() const {
        return tinycoder::musegpu::dflashDebugTargetDeferredRowsFor(*this);
    }

}// namespace tinycoder

#else

namespace tinycoder::musegpu {
    void release(const Model &) {}
}// namespace tinycoder::musegpu

namespace tinycoder {

    tinycoder::Array<float> Model::forwardMuseGpu(const std::vector<int32_t> &, bool,
                                                  const std::vector<float> *,
                                                  const std::vector<int32_t> *) {
        return {};
    }

    tinycoder::Array<float> Model::forwardMedia(
            const std::vector<int32_t> &, const std::vector<std::vector<uint8_t>> &,
            uint32_t, uint32_t, bool) {
        return {};
    }

    tinycoder::Array<float> Model::forwardVideo(
            const std::vector<int32_t> &, const std::vector<std::vector<uint8_t>> &,
            uint32_t, uint32_t, bool) {
        return {};
    }

    std::pair<uint64_t, uint64_t> Model::debugMuseAttentionChunks() const {
        return {0, 0};
    }

    std::pair<uint64_t, uint64_t> Model::debugMuseSplitPipelineChunks() const {
        return {0, 0};
    }

    uint64_t Model::debugMuseHeadCalls() const {
        return 0;
    }

    uint64_t Model::debugMuseTpChunks() const {
        return 0;
    }

    bool Model::dflashAvailable() const {
        return false;
    }

    bool Model::setDflashCapture(bool) {
        return false;
    }

    bool Model::dflashSyncCommitted(size_t) {
        return false;
    }

    std::vector<int32_t> Model::dflashDraft(int32_t, uint32_t) {
        return {};
    }

    void Model::dflashReset() {}

    std::vector<float> Model::debugDflashEmbedRaw(int32_t) {
        return {};
    }

    std::vector<float> Model::debugDflashFeatures(const std::vector<float> &,
                                                  uint32_t, uint32_t, uint32_t,
                                                  std::vector<float> &,
                                                  std::vector<float> &) {
        return {};
    }

    bool Model::debugDflashIngestHostTaps(const std::vector<float> &, uint32_t,
                                          uint32_t) {
        return false;
    }

    size_t Model::debugDflashValidEnd() const {
        return 0;
    }

    bool Model::debugDflashAnchorValid(uint32_t) const {
        return false;
    }

    std::vector<float> Model::debugDflashRingK(uint32_t, uint32_t, uint32_t) const {
        return {};
    }

    std::vector<float> Model::debugDflashRingV(uint32_t, uint32_t, uint32_t) const {
        return {};
    }

    bool Model::debugDflashDraftLayer(const std::vector<float> &, uint32_t, uint32_t,
                                      uint32_t, std::vector<float> &) {
        return false;
    }

    bool Model::debugDflashConvProj(const std::vector<float> &, uint32_t, uint32_t,
                                    bool, std::vector<float> &) {
        return false;
    }

    size_t Model::debugDflashTargetDeferredRows() const {
        return 0;
    }

}// namespace tinycoder

#endif
