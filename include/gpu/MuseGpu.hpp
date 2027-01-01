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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tinycoder {
    class Model;
}

namespace tinycoder::musegpu {

    /// Number of split-KV attention chunks used by the short-batch path.
    inline constexpr uint32_t kMuseSplitChunks = 48u;

    /// True when a CUDA device is present and TINYCODER_MUSE_GPU is not "0".
    bool available();

    /// Fill one target stage's K/V row layout. `swaPattern` is the model's
    /// per-layer local/global pattern and is indexed by the ABSOLUTE layer
    /// (`layerBase + stage-local index`): in a two-card split, stage 1 starts
    /// at layer 26, so its block 0 is not the model's layer 0.
    inline uint32_t computeKvSlotRows(const std::vector<bool> &swaPattern,
                                      uint32_t nLayers, uint32_t layerBase,
                                      uint32_t maxSeqLen, uint32_t localRing,
                                      std::vector<uint32_t> &slotRows,
                                      std::vector<uint32_t> &slotOffsets) {
        slotRows.assign(nLayers, 0);
        slotOffsets.assign(nLayers, 0);
        uint32_t total = 0;
        for (uint32_t l = 0; l < nLayers; ++l) {
            const uint32_t layer = layerBase + l;
            const bool swa = layer < swaPattern.size() && swaPattern[layer];
            slotRows[l] = swa ? localRing : maxSeqLen;
            slotOffsets[l] = total;
            total += slotRows[l];
        }
        return total;
    }

    /// Release the process-wide Muse GPU state owned by `m` (single-card or
    /// split target, DFlash drafter). Called from Model destruction when the
    /// server unloads a model, so its VRAM is not leaked into the next model.
    void release(const Model &m);

    /// One block's device-resident weights.  All Muse-Glimmer blocks have
    /// hidden 6656, 32 Q heads, 2 K/V heads and head_dim 128; the local/global
    /// split only changes whether RoPE is applied (and the attention window,
    /// which is the granted window today).
    struct DevBlock {
        const void *attnQ = nullptr;
        const void *attnK = nullptr;
        const void *attnV = nullptr;
        // attnK and attnV were uploaded contiguously (K rows then V rows), so
        // prefill can run one 2*kvRows GEMM and split the tiny result.
        bool kvShared = false;
        const void *attnO = nullptr;
        const void *attnGate = nullptr;
        // attnQ and attnGate were uploaded into one contiguous allocation
        // (Q rows followed by gate rows), so prefill can run one 2*qRows GEMM.
        bool qGateShared = false;
        // Optional resident fp16 twin of the combined Q+gate weight matrix,
        // used for the prefill cuBLAS GEMM when the card has VRAM to spare.
        void *fp16QGate = nullptr;
        const void *ffnGate = nullptr;
        const void *ffnUp = nullptr;
        const void *ffnDown = nullptr;
        // ffnGate and ffnUp were uploaded into one contiguous allocation
        // (gate rows followed by up rows), so prefill can run one 2*ffn GEMM.
        bool ffnGateUpShared = false;
        float *normAttn = nullptr;
        float *normPostAttn = nullptr;
        float *normFfn = nullptr;
        float *normPostFfn = nullptr;
        float *qNorm = nullptr;
        float *kNorm = nullptr;
        uint32_t attnRows = 0;
        uint32_t kvRows = 0;
        uint32_t headDim = 0;
        bool swa = false;// local (sliding-window) block: RoPE + window
    };

    /// Optional target-residual tap sink. The target engine captures the
    /// layer-input residuals for the configured tap layers; normal prefill and
    /// single-token paths call fn per batch. The all-logits verification path
    /// sets captureOnly and defers ingestion to the caller.
    struct TapSink {
        bool (*fn)(void *ctx, const float *taps, uint32_t rows, uint32_t pos,
                   uint32_t hidden, void *stream) = nullptr;
        void *ctx = nullptr;
        bool captureOnly = false;
    };

    /// Device state for the Muse-Glimmer text tower.
    struct Resident {
        bool built = false;
        uint32_t nLayers = 0;
        uint32_t hidden = 0;
        uint32_t nHeads = 0;
        uint32_t nKVHeads = 0;
        uint32_t headDimMax = 0;
        uint32_t vocab = 0;
        uint32_t ffn = 0;
        uint32_t nKvSlots = 0;///< total K/V rows (local rings + global windows)
        uint32_t maxSeqLen = 0;
        uint32_t localWindow = 0;             ///< Muse sliding-window length, 2048
        uint32_t localRing = 0;               ///< physical local ring (window + chunk - 1)
        std::vector<uint32_t> layerSlotRows;  ///< rows per layer
        std::vector<uint32_t> layerSlotOffset;///< row offset per layer
        uint32_t layerBase = 0;               ///< absolute first layer of this stage
        uint32_t layerEnd = 0;                ///< absolute end (exclusive)
        uint32_t modelLayers = 0;             ///< total model layers
        bool isFirstStage = true;             ///< owns token embedding
        bool isLastStage = true;              ///< owns final norm and LM head
        std::vector<uint32_t> fp16TwinLayers; ///< absolute layers with fp16 Q+gate
        float rmsEps = 1e-5f;
        float postEps = 1e-8f;
        float softcap = 0.0f;
        float logitScale = 1.0f;
        float attnScale = 1.0f;
        float ropeThetaSwa = 0.0f;
        uint32_t ropeDim = 0;
        std::vector<DevBlock> blocks;
        const void *lmHead = nullptr;
        uint32_t lmHeadType = 0;
        uint32_t lmHeadRows = 0;
        // Quantized token-embedding table (Q4_K) for the on-device gather.
        const void *tokenEmbd = nullptr;
        uint32_t tokenEmbdRows = 0;
        int32_t *dToken = nullptr;
        int32_t *dTokens = nullptr;
        // Vision feature rows (host) and their absolute token positions.
        std::vector<float> mediaRows;
        std::vector<int32_t> mediaPositions;
        // Materialised prefill attention: fp16 Q, fp32 scores, fp16 P.
        void *attnQ16 = nullptr;
        float *attnScores = nullptr;
        void *attnP16 = nullptr;
        void *cublasHandle = nullptr;
        // Block-wise long-prefill attention: per-row max/denominator.  The
        // running output reuses bAttnOut and the local block staging reuses
        // bK/bV (float buffers, read as fp16 after their own K/V is stored).
        float *attnM = nullptr;
        float *attnL = nullptr;
        // Prompt-prefill attention chunk counters (tensor-core vs FMA).
        uint64_t attnGemmChunks = 0;
        uint64_t attnFmaChunks = 0;
        // Two-card split prefill scheduling counters: chunks through the
        // two-stage pipeline vs the old sequential schedule.
        uint64_t splitPipelineChunks = 0;
        uint64_t splitSequentialChunks = 0;
        // LM-head invocations (one per final prompt position, not per chunk or
        // per tail token); the reporter's 10.8k acceptance counts this.
        uint64_t headCalls = 0;
        // C2 tensor-parallel mode: rank -1 is the one-card/C1 resident; ranks
        // 0/1 hold the half weights and share a peer barrier while the two
        // host threads run the layer loops in lockstep.
        int tpRank = -1;
        void *tpPeer = nullptr;
        float *bTpScratch = nullptr;
        uint64_t tpChunks = 0;
        // Prefill activation batch, Q8_1 DS4 layout, reused by every
        // projection that reads the same normalised hidden state.
        void *bActQ8 = nullptr;
        float *finalNorm = nullptr;
        void *kvK = nullptr;
        void *kvV = nullptr;
        // Full-attention (global) blocks are NoPE -> identity tables; local
        // blocks use the real RoPE table at theta 500k.
        float *cosFull = nullptr;
        float *sinFull = nullptr;
        float *cosSwa = nullptr;
        float *sinSwa = nullptr;
        float *dHidden = nullptr;
        float *dNorm = nullptr;
        float *dQ = nullptr;
        float *dK = nullptr;
        float *dV = nullptr;
        float *dBranch = nullptr;
        float *dGate = nullptr;
        float *dUp = nullptr;
        float *dLogits = nullptr;
        // [<=8][vocab]: batched verification head (one LM-head read per batch).
        float *dLogitsBatch = nullptr;
        float *dAttnOut = nullptr;
        float *dAttnGate = nullptr;
        float *dAttnPart = nullptr;
        uint8_t *dQ81 = nullptr;
        uint32_t *dPos = nullptr;
        // Chunked-prefill scratch, [mMax][*].
        static constexpr uint32_t mMax = 512;
        float *bHidden = nullptr;
        float *bNorm = nullptr;
        float *bBranch = nullptr;
        float *bQ = nullptr;
        float *bQGate = nullptr;
        void *bNormF16 = nullptr;
        float *bK = nullptr;
        float *bV = nullptr;
        float *bKV = nullptr;
        float *bGate = nullptr;
        float *bUp = nullptr;
        float *bGateUp = nullptr;
        float *bAttnOut = nullptr;
        float *bAttnGate = nullptr;
        void *stream = nullptr;
        void *decodeGraph = nullptr;
        void *decodeGraphExec = nullptr;
        bool decodeGraphTried = false;
        // True while cudaStreamBeginCapture is recording a decode graph; the
        // debug head counter must count the graph replay, not the capture.
        bool graphCapturing = false;
        // DFlash target-residual capture. The stage is allocated lazily by
        // allocateDflashTapStage() and is null on the base N-gram path.
        float *dflashTapStage = nullptr;
        std::vector<uint32_t> dflashTapLayers;
        uint32_t dflashTapMaxRows = 0;
        uint32_t dflashDeferredRows = 0;
        uint32_t dflashDeferredPos = 0;
        size_t bytes = 0;
    };

    /// Upload every weight once and allocate the K/V cache.  Idempotent.
    /// layerBegin/layerEnd select a layer range for the two-card split; the
    /// default is the whole model.  twinBudget caps the pinned fp16 Q+gate
    /// twins (0 = fit as many as the card allows).  tpRank >= 0 builds one
    /// rank's half-weight tensor-parallel resident instead of a layer range.
    bool build(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen = 0,
               uint32_t layerBegin = 0, uint32_t layerEnd = 0, uint32_t twinBudget = 0,
               int tpRank = -1);

    /// Build one rank's half-weight resident for the two-card tensor-parallel
    /// mode (rank 0 or 1).  Both cards run every layer and all-reduce the
    /// partial attention/FFN branches; the embedding is replicated and the LM
    /// head is vocabulary-row split.
    bool buildTp(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen,
                 uint32_t rank);

    /// Zero the K/V cache so a new conversation starts at position 0.
    void reset(Resident &R);

    /// Bytes held on the device (weights + cache + scratch).
    size_t deviceBytes(const Resident &R);

    /// One token through the whole network; leaves `logits` (vocab floats).
    /// Returns 1 on success, 0 when unavailable, -1 on a device error.
    int enqueueToken(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                     uint32_t pos, bool allLogits, float *logits, std::string &err,
                     const TapSink *tap = nullptr, bool firstStage = true,
                     bool lastStage = true, const float *hiddenIn = nullptr,
                     void *handoffCopied = nullptr);

    /// Prompt of any length: whole chunks on the device, the remainder through
    /// the per-token path.  Leaves the last token's logits in `logitsLast`.
    /// `handoffCopied` (a cudaEvent_t*) is recorded after a non-first stage's
    /// peer hidden copy; it is a void pointer so this header stays CUDA-free.
    int enqueuePrefill(Resident &R, const Model &m, const int32_t *tokens, uint32_t n,
                       uint32_t pos, float *logitsLast, std::string &err,
                       bool allLogits = false, float *logitsAll = nullptr,
                       const TapSink *tap = nullptr, bool firstStage = true,
                       bool lastStage = true, const float *hiddenIn = nullptr,
                       void *handoffCopied = nullptr);

    /// Two-card target split: stage 0 runs layers [0, split), stage 1 runs the
    /// rest.  The first stage leaves the hidden in its dHidden/bHidden; the
    /// second stage reads it through the peer link.  The first stage captures
    /// taps without sinking; the last stage sinks once so ingestion sees all
    /// tap layers in order.
    int enqueueTokenSplit(Resident &R0, Resident &R1, const Model &m,
                          const int32_t *tokens, uint32_t n, uint32_t pos,
                          bool allLogits, float *logits, std::string &err,
                          const TapSink *tap = nullptr);
    int enqueuePrefillSplit(Resident &R0, Resident &R1, const Model &m,
                            const int32_t *tokens, uint32_t n, uint32_t pos,
                            float *logitsLast, std::string &err, bool allLogits = false,
                            float *logitsAll = nullptr, const TapSink *tap = nullptr);

    /// C2 tensor-parallel prefill: both ranks run every layer, all-reducing
    /// the partial attention/FFN branches before each post-norm add.
    /// `logitsLast` is the full host vocabulary; rank r writes its vocabulary
    /// half.  All-logits, DFlash taps and media are refused; the engine mode
    /// guard keeps those on the ordered path.
    int enqueuePrefillTp(Resident &R0, Resident &R1, const Model &m,
                         const int32_t *tokens, uint32_t n, uint32_t pos,
                         float *logitsLast, std::string &err);

    /// C2 tensor-parallel decode: both ranks run the split weights for `n`
    /// tokens, all-reducing each rank's decode branch through the same
    /// two-thread lockstep as the prefill.  `logits` is the full host
    /// vocabulary; rank r writes its half.
    int enqueueTokenTp(Resident &R0, Resident &R1, const Model &m,
                       const int32_t *tokens, uint32_t n, uint32_t pos,
                       float *logits, std::string &err);

    /// Allocate the lazy target tap stage and configure the ascending target
    /// layer-input indices. Fails without changing the target's fp16 twins if
    /// the stage would infringe the safety reserve.
    bool allocateDflashTapStage(Resident &R, const uint32_t *layers, uint32_t layerCount,
                                uint32_t rows, std::string &err);
    void freeDflashTapStage(Resident &R);

    bool hasBlockWeights(const Resident &R, uint32_t layer);
    uint32_t blockAttnRows(const Resident &R, uint32_t layer);

    /// Two-card tensor-parallel all-reduce: each branch becomes own + peer.
    /// waitBranch0/waitBranch1 are optional CUDA events (passed as void * to
    /// keep this header CUDA-free) that must already be recorded: s0 waits
    /// waitBranch1 before its copy and s1 waits waitBranch0, because copy0 reads
    /// branch1 and copy1 reads branch0.  The copies are ordered against each
    /// other with cross-stream event waits, and the sums are enqueued on the
    /// branches' own streams.  The function returns after enqueueing and does
    /// not host-synchronize; the caller must not read a branch until those
    /// sums, and must keep the wait events alive until the waits complete.
    /// Without wait events the caller is responsible for both branches being
    /// ready.  Peer access must be enabled.  Returns 1 on success, 0 on bad
    /// arguments, -1 on a CUDA error.
    int allReduceTwoCards(float *branch0, float *scratch0, float *branch1, float *scratch1,
                          size_t count, void *stream0, void *stream1, std::string &err,
                          void *waitBranch0 = nullptr, void *waitBranch1 = nullptr);

    /// Release everything.
    void clear(Resident &R);

}// namespace tinycoder::musegpu
