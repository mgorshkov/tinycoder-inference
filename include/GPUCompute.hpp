/*
 ⚡ TinyCoder AI

 Copyright (c) 2026 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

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

#include <cstdint>
#include <functional>

#include "IModelLoader.hpp"
#include <string>
#include <unordered_map>
#include <vector>

#ifdef USE_CUDA

#include <cuda_runtime.h>

namespace tinycoder::gpu {

    /// @brief The calling thread's CUDA stream.  Streams are per thread (see
    ///        ensureThreadCuda), so a cross-device caller must call this from
    ///        the device that will execute the copy.
    cudaStream_t currentStream();

    /// @brief Maximum batch (tokens) the split-KV attention partials are
    /// sized for.  Decode uses 1 row; a speculative verification batch (the
    /// dense qwen2 path) can use up to this many rows so the same tiled
    /// split-KV kernel serves it instead of the serial warp attention (which
    /// measured ~0.23 ms/layer at a 512-token context for 2 tokens — the
    /// verification batch must not pay that O(context) serial scan per token).
    inline constexpr uint32_t kAttnSplitMaxSeq = 16u;

    /// @brief One quantized weight matrix uploaded to the device.
    //
    // There are NO persistent FP16 twins anymore: the cuBLAS tensor-core
    // batch-GEMM prefill path dequantizes ONE matrix per layer on-device into
    // the reusable wF16_ scratch (see dequantMatrixF16), which keeps 7B+ models
    // inside 11 GB of VRAM.
    struct DeviceMatrix {
        void *q = nullptr;        // raw quantized bytes (row-major block layout)
        uint32_t rows = 0;        // output rows
        uint32_t cols = 0;        // input columns
        uint32_t type = 0;        // GGML_TYPE_* enum
        uint32_t blocksPerRow = 0;// number of 256-elem blocks per row
        uint32_t rowBytes = 0;    // q row stride in bytes
        // Persistent fp16 twin (prefill fast path): NULL unless the uploader
        // decided a persistent fp16 copy of THIS matrix fits VRAM (small
        // dense models only — 1.5B q2_k is ~1.5x the quantized bytes, 7B+
        // models leave this NULL because the full twin set would OOM the
        // 11 GB card).  When set, dequantMatrixF16() returns it directly and
        // the per-layer streaming dequant kernel is skipped entirely.
        void *f16Twin = nullptr;
        uint64_t f16TwinBytes = 0;
        /// Optional packed BF16 copy of an F32 matrix (Bonsai ssm_alpha/beta:
        /// the GGUF source is BF16, so this is exact and halves decode traffic).
        void *qBf16 = nullptr;
        // ---- Native EXL3 trellis linear (type == GGML_TYPE_EXL3) ----
        // `q` then points at the packed trellis (not GGML blocks); the metadata
        // below is the host descriptor consumed by the adapter's upload.  The
        // device sign arrays are owned by GPUModel (see exl3Owned_).
        const Exl3LinearInfo *exl3 = nullptr;
        bool empty_ = false;
        bool hasQ() const { return q != nullptr; }
    };

    /// @brief Qwen2 dense LayerWeight block on the device (host pointers BEFORE
    /// upload: upload() copies them to device and keeps the descriptors).
    /// Qwen35 (dense gated-delta-net) recurrent layers reuse the quantized
    /// matrix fields for their extra tensors (attnQKV/attnGate/ssmAlphaQ/
    /// ssmBetaQ/ssmOut via attnQ/attnK/attnV/attnO slots when the arch needs
    /// them); full-attention layers use attnQ/attnK/attnV/attnO directly.
    struct DeviceLayer {
        DeviceMatrix attnQ, attnK, attnV, attnO;
        DeviceMatrix ffnGate, ffnUp, ffnDown;
        float *attnQBias = nullptr, *attnKBias = nullptr, *attnVBias = nullptr;
        float *rmsNormAttn = nullptr, *rmsNormFFN = nullptr;

        // Qwen35 recurrent-layer extras (dense qwen35: gated delta net).
        // attnQKV (recurrent fused Q|K|V), attnGate (z), ssmBetaQ, ssmAlphaQ,
        // ssmOut are quantized matrices; ssmConv1d is F32 [convKernel][channels];
        // ssmABroadcast/ssmDtBiasFull/ssmNorm are F32 vectors.
        DeviceMatrix attnQKV, attnGate;
        DeviceMatrix ssmAlphaQ, ssmBetaQ, ssmOut;
        DeviceMatrix ssmConv1d;        // F32 [convKernel][convChannels]
        float *ssmABroadcast = nullptr;// nVHeads
        float *ssmDtBiasFull = nullptr;// nVHeads
        float *ssmNorm = nullptr;      // [headV] (per-value-head norm weight)

        // Qwen35 full-attention-layer extras.
        float *attnQNorm = nullptr, *attnKNorm = nullptr;// headDim each
        float *postAttnNorm = nullptr;                   // hiddenSize (FFN norm input)

        // ---- Qwen35MoE (qwen35moe) MoE FFN tensors ----
        // ffnGateInpMoe: F32 [expertCount x hiddenSize] router (rows ==
        // expertCount, one output per expert).  expert rows are packed
        // contiguously: expert e of ffnGateExps/ffnUpExps spans rows
        // [e*expertFF, (e+1)*expertFF); of ffnDownExpsMoe rows
        // [e*hiddenSize, (e+1)*hiddenSize).
        DeviceMatrix ffnGateInpMoe;  // F32 router
        DeviceMatrix ffnGateExps;    // [expertCount*expertFF, hidden]
        DeviceMatrix ffnUpExps;      // [expertCount*expertFF, hidden]
        DeviceMatrix ffnDownExpsMoe; // [expertCount*hidden, expertFF]
        DeviceMatrix ffnGateShexp;   // shared-expert gate [hidden x sharedFF]
        DeviceMatrix ffnUpShexp;     // shared-expert up   [hidden x sharedFF]
        DeviceMatrix ffnDownShexp;   // shared-expert down [sharedFF x hidden]
        DeviceMatrix ffnGateInpShexp;// F32 shared-expert router [1 x hidden]
    };

    /// @brief Geometry + final norm shared by all kernels.
    struct ModelGeometry {
        uint32_t hiddenSize = 1536;
        uint32_t intermediateSize = 8960;
        uint32_t numLayers = 28;
        uint32_t numGpuLayers = 0;// 0 = offload all layers; >0 = offload only the
        uint32_t numAttentionHeads = 12;
        uint32_t numKVHeads = 2;
        uint32_t headDim = 128;
        uint32_t maxSeqLen = 2048;
        uint32_t vocabSize = 151936;
        float ropeTheta = 1000000.0f;
        uint32_t qwen2Bias = 1;          // Qwen2 has Q/K/V biases; Gemma4/Qwen35MoE don't
        const float *finalNorm = nullptr;// hiddenSize floats (host)
        uint32_t lmHeadTied = 1;         // 1: LM head == token embeddings (embedQ). 0: the
                                         // adapter uploads the separate output.weight matrix
                                         // as embedQ (rows == vocabSize).

        // ---- Qwen35 / Qwen35MoE (gated-delta-net hybrid) geometry ----
        uint32_t architecture = 0;      // 0=qwen2-style, 1=qwen35, 2=qwen35moe
        uint32_t attentionKeyLength = 0;// explicit per-head dim (256 for 27B); 0 = headDim
        uint32_t attentionValueLength = 0;
        uint32_t ropeDimensionCount = 0;// MRoPE n_rot (64); 0 = use headDim
        uint32_t ropeDimensionSections[4] = {0, 0, 0, 0};
        /// K/V in the int8 pool as the STORE (not a decode-only mirror): the
        /// prefill writes int8 + per-(token, kv-head) scales and both prefill
        /// and decode attend over the quantized rows.  Arch 1 only; the f32
        /// K/V buffers are not allocated in this mode.
        uint32_t kvStoreI8 = 0;
        /// 1 = the plan charged the decode-time int8 MIRROR on top of the f32
        /// store (rung 1).  0 means the granted window was charged for the f32
        /// store alone (rung 2), so the mirror must not be allocated: it costs
        /// 2*kvHeads*(headDim+4) bytes per token per slot, exactly the 25% the
        /// plan shed to fit the window.
        uint32_t kvMirror = 0;
        uint32_t fullAttentionInterval = 0;// 0 = all layers full-attention
        uint32_t ssmInnerSize = 0;         // dInner (6144)
        uint32_t ssmStateSize = 0;         // headK (128)
        uint32_t ssmGroupCount = 0;        // nKHeads (16)
        uint32_t ssmTimeStepRank = 0;      // nVHeads (48)
        uint32_t ssmConvKernel = 0;        // (4)
        uint32_t nextnPredictLayers = 0;   // MTP layers (1 for 27B; never executed on GPU)
        // 1 = GDN V-side tensors are in llama.cpp-converted tiled order, so
        // value head hv reads key head hv % ssmGroupCount.  0 = HF grouped
        // order (hv / (nVHeads/nKHeads)).  Mirrors ModelConfig::gdnVHeadsTiled.
        uint32_t gdnVHeadsTiled = 0;

        // ---- Qwen35MoE (qwen35moe) expert geometry ----
        // 0 rows = the layer has no MoE FFN (dense qwen35: ignore these).
        uint32_t expertCount = 0;    // total experts (256)
        uint32_t expertUsedCount = 0;// routed top-k (8)
        uint32_t expertFF = 0;       // per-expert feed-forward width (512)
        uint32_t expertSharedFF = 0; // shared-expert FF width (512)

        // ---- Prism Hadamard fold (Ternary-Bonsai-2-27B PQ2_0) ----
        // 1 = the linear weights are stored folded (W @ H S P); the driver
        // applies the forward activation transform (kPrismFold) before every
        // folded projection and the inverse transform to the latent token
        // embedding rows.  0 = plain model.
        uint32_t prismFold = 0;
        uint32_t prismBlock = 1024;// Hadamard block size (prism.hadamard.block_size)
    };

    /// @brief Host-side Prism sign vectors + geometry passed to upload().
    /// The PQ2_0 fold applies a per-input-width sign vector (5120 / 6144 /
    /// 17408 for Ternary-Bonsai-2-27B); each is the sign_widths slice of the
    /// model's prism.hadamard.sign_values.  Widths with no sign vector are left
    /// null (identity signs).
    struct PrismGPUConfig {
        bool enabled = false;
        uint32_t blockSize = 1024;
        bool gdnVGrouped = false;
        const float *signs5120 = nullptr;
        uint32_t n5120 = 0;
        const float *signs6144 = nullptr;
        uint32_t n6144 = 0;
        const float *signs17408 = nullptr;
        uint32_t n17408 = 0;
    };

    /// @brief GPU model runtime: owns device memory, hosts the persistent KV cache
    /// and drives a full forward pass (quantized GEMV generation or cuBLAS fp16
    /// GEMM prefill).
    class GPUModel {
    public:
        /// @brief Allocate device buffers and upload weights.
        /// @param layers Host layer weight descriptors (first geom.numGpuLayers of
        ///        them are uploaded; 0 in geom = all)
        /// @param geom Geometry + final norm
        /// @param embedQ Raw quantized token-embedding matrix (vocab x hidden)
        /// @param embedType GGML type of the embedding matrix
        /// @param embedRowBytes Byte stride of one embedding row
        /// @param lmHeadQ Raw quantized separate LM-head matrix (rows==vocabSize,
        ///        cols==hiddenSize); NULL when the LM head is tied to the embeddings
        /// @param lmHeadType GGML type of the separate LM head
        /// @param lmHeadRowBytes Byte stride of one separate-LM-head row
        /// @param errMsg Error message on failure
        bool upload(const std::vector<DeviceLayer> &layers, const ModelGeometry &geom,
                    const void *embedQ, uint32_t embedType, uint32_t embedRowBytes,
                    const void *lmHeadQ, uint32_t lmHeadType, uint32_t lmHeadRowBytes,
                    std::string &errMsg,
                    const Exl3LinearInfo *lmHeadExl3 = nullptr);
        /// @brief Same as upload(), plus the Prism Hadamard-fold sign vectors.
        /// When cfg.enabled, the driver applies the forward activation transform
        /// before every folded PQ2_0 projection and the inverse transform to the
        /// latent token-embedding rows.  The sign pointers are HOST pointers to
        /// model-lifetime storage; upload() copies them to the device.
        bool uploadWithPrism(const std::vector<DeviceLayer> &layers,
                             const ModelGeometry &geom, const void *embedQ,
                             uint32_t embedType, uint32_t embedRowBytes,
                             const void *lmHeadQ, uint32_t lmHeadType,
                             uint32_t lmHeadRowBytes, const PrismGPUConfig &prism,
                             std::string &errMsg,
                             const Exl3LinearInfo *lmHeadExl3 = nullptr);

        /// @brief Grouped-expert GPU MMQ for prefill.
        ///
        /// Streams one expert's gate/up/down slice to the device, batches all
        /// tokens routed to that expert through int8Gemm, then accumulates the
        /// weighted down rows into the host ffnOut.  The expert weights are
        /// host-resident, so this works even when the full expert set does not
        /// fit VRAM.  Returns false when a type/shape is not covered (caller
        /// falls back to the CPU grouped path).
        bool moeBatchExperts(const uint8_t *gate, uint32_t gateType,
                             uint32_t gateRowsPerExpert, const uint8_t *up,
                             uint32_t upType, uint32_t upRowsPerExpert,
                             const uint8_t *down, uint32_t downType,
                             uint32_t downRowsPerExpert, const float *normHost,
                             float *outHost, uint32_t seqLen, uint32_t hidden,
                             uint32_t expertFF, const int32_t *expertIdx,
                             const float *expertWgt, uint32_t expertsUsed,
                             uint32_t expertCount, std::string &errMsg);

        /// @brief Copy the current GPU-side hidden state (after the offloaded layer
        /// prefix) back to the host.  Used by the partial-offload path: the caller
        /// feeds this vector into the CPU Model::forward for the remaining layers.
        /// @param hiddenOut Host buffer (seqLen * hiddenSize floats)
        /// @param seqLen Number of tokens whose hidden state to copy
        bool copyHiddenOut(float *hiddenOut, uint32_t seqLen, std::string &errMsg);

        /// @brief Run one forward pass entirely on GPU.
        /// @param tokens Input token IDs
        /// @param computeAllLogits Compute logits for ALL tokens (prefill debug
        ///        path); otherwise only the last token's logits.
        /// @param logitsOut Host buffer for the result.  When computeAllLogits is
        ///        false: vocabSize floats.  Otherwise: seqLen*vocabSize floats.
        bool forward(const std::vector<int32_t> &tokens, bool computeAllLogits,
                     float *logitsOut, std::string &errMsg);

        /// @brief Zero the GPU KV cache and reset the cache position.
        void clearKVCache();

        /// @brief Rewind the device KV write position (speculative decoding
        /// rollback: the verification forward advanced it past the rejected
        /// draft tokens).  Only lowers the position; a larger value is ignored.
        void truncateKV(size_t newPos) {
            if (newPos <= kvPos_) kvPos_ = newPos;
        }

        /// @brief Snapshot / restore the persistent recurrent (qwen35 gated-
        /// delta-net + conv) device state for speculative rollback.  A no-op
        /// (returns true) on architectures without device recurrent state.
        bool snapshotRecurrent();
        bool restoreRecurrent();

        /// @brief True when the logits scratch holds ONE row only (VRAM pressure
        /// fallback): computeAllLogits over a multi-token batch then leaves
        /// rows 0..seqLen-2 unwritten.
        bool logitsCapOneRow() const { return logitsCapOneRow_; }

        /// @brief True when the last forward was refused for lack of window.
        bool contextFull() const { return contextFull_; }

        /// @brief Number of layers actually offloaded to the GPU (as resolved
        /// in upload() from geom.numGpuLayers, clamped to numLayers).
        uint32_t numGpuLayers() const { return geom_.numGpuLayers; }

        // The adapter registers ONE callback; the GPU driver dispatches on
        // expertCacheBuilt(): * cache built -> the callback runs the fp32
        // reference ROUTER (ffnGateInpMoe @ ffnNorm + softmax + top-k +
        // renormalize) into the public host mirrors
        // moeRouterIdxHost_/moeRouterWgtHost_; the per-expert FFNs run on the
        // GPU through the per-layer expert cache
        // (buildExpertCache/ensureExpertCached), so the host does ~µs of router
        // work and the GPU does the entire expert FFN at VRAM bandwidth (no
        // more ~32 MB/layer host-RAM streaming). * cache NOT built (device
        // allocation failure fallback) -> the callback runs the FULL routed
        // expert FFNs on the CPU into ffnOut (the old --cpu-moe path). The CPU
        // router is what keeps batch == single-token expert selection
        // bit-identical: the fp32 reference math (ffnGateInpMoe @ norm) is
        // identical for batch, decode and the pure-CPU path, so a borderline
        // expert cannot flip between prefills. @param layer GPU layer index [0,
        // numGpuLayers) @param ffnNorm post-attn RMSNorm input (seqLen *
        // hiddenSize floats, host) @param ffnOut routed-expert FFN output
        // (seqLen * hiddenSize floats, host; UNUSED when the expert cache is
        // built) @param seqLen number of tokens @return false aborts the
        // forward with an error
        using MoeCpuFn = std::function<bool(uint32_t layer, const float *ffnNorm,
                                            float *ffnOut, uint32_t seqLen)>;
        void setMoeCpuFn(MoeCpuFn fn) { moeCpuFn_ = std::move(fn); }
        bool moeOnCpu() const { return static_cast<bool>(moeCpuFn_); }
        // Split hybrid callback (staged/resident prefill): phase 0 = router
        // tables only (moeRouterIdxHost_/moeRouterWgtHost_), phase 1 =
        // non-resident expert FFNs into moeDownTableHost_[residentHostSlot_].
        // Splitting lets the driver enqueue the GPU resident experts between
        // the two phases so GPU and CPU expert work run concurrently.
        using MoeStageFn = std::function<bool(uint32_t layer, const float *ffnNorm,
                                              uint32_t seqLen, int phase)>;
        void setMoeStageFn(MoeStageFn fn) { moeStageFn_ = std::move(fn); }

        /// @brief True once the per-layer expert cache arenas exist (hybrid
        /// mode).  The driver uses this to pick the CPU-router + GPU-expert
        /// path over the full-CPU-expert fallback, and the adapter's callback
        /// uses it to decide which computation to run.
        bool expertCacheBuilt() const { return expertCacheBuilt_; }

        /// @brief Host mirror of the CPU router selection (hybrid + expert
        /// cache): per-(token, rank) expert ids + renormalized weights, written
        /// by the adapter's router-only callback and read back by the GPU
        /// driver to slice the cached expert matrices.  Grown on demand;
        /// indexed [seqLen * expertUsed].
        std::vector<int32_t> moeRouterIdxHost_;
        // GPU router scratch (TINYCODER_GPU_ROUTER): [seqLen*expertUsed]
        // int32 indices followed by float weights.
        void *moeRouterDev_ = nullptr;
        uint64_t moeRouterDevBytes_ = 0;
        std::vector<float> moeRouterWgtHost_;

        /// @brief Qwen35-specific forward (embed + offloaded layer prefix).
        /// Full offload (numGpuLayers == numLayers): also runs the final norm +
        /// LM head and writes logits into logitsOut (computeAllLogits semantics
        /// identical to forward()).  Partial offload: returns after the prefix
        /// and leaves the hidden state on the device for the caller to pick up
        /// with copyHiddenOut().
        bool forwardQwen35Prefix(const std::vector<int32_t> &tokens,
                                 bool computeAllLogits, float *logitsOut,
                                 std::string &errMsg);

        /// @brief Qwen35MoE-specific forward (embed + full offload).
        /// Identical semantics to forwardQwen35Prefix but the FFN is the routed
        /// MoE (softmax top-k experts + sigmoid-gated shared expert).  qwen35moe
        /// is full-offload only (the CPU has no partial-offload continuation for
        /// it), so this always runs the final norm + LM head.
        bool forwardQwen35MoePrefix(const std::vector<int32_t> &tokens,
                                    bool computeAllLogits, float *logitsOut,
                                    std::string &errMsg);

        /// @brief Build the per-layer expert LRU cache device arenas.
        ///
        /// Hybrid mode (moeCpuFn_ set) keeps the 256 per-expert matrices in host
        /// RAM and never calls uploadMat on them, so layers_[L].ffnGateExps.q
        /// stays NULL.  This method allocates the direct-mapped cache arenas
        /// (kExpertCacheWays experts per layer) and records the host slice
        /// geometry needed to H2D a single expert on a miss.  Called once from
        /// upload() AFTER the hybrid retry sets moeCpuFn_ — the cache is only
        /// used when moeCpuFn_ is set (full-GPU path uses the real uploads).
        /// @return false on a device allocation failure (caller stops decode).
        bool buildExpertCache(std::string &errMsg);

        /// @brief 2-way set-associative cache SET index for expert `e` (private
        /// helper).  Knuth multiply-high hash over the pow2 SET count (default
        /// 16 sets x 2 ways = 32 slots = same footprint as the old direct map,
        /// but a colliding hot pair coexists in the two ways).
        uint32_t expertCacheSet(uint32_t e);

        /// @brief Ensure expert `e` of layer `L` is resident in the device cache.
        /// H2Ds the WHOLE CONTIGUOUS slot on a miss (set-associative tag/LRU
        /// lookup, one pinned DMA per miss).  Used by the hybrid expert path
        /// before the per-expert GEMVs.
        /// @param downQOut [out] receives the slot's down-slice device base
        ///        (inside the contiguous [gate][up][down] slot range).
        /// @return gate-slice device base (up starts gateSlice bytes later) or
        ///         nullptr on failure.
        const uint8_t *ensureExpertCached(uint32_t L, uint32_t e,
                                          std::string &errMsg,
                                          const uint8_t **downQOut = nullptr);

        /// @brief Prefill expert residency: DIRECT-MAPPED full-layer arena.
        ///
        /// The 2-way cache above holds 64 slots per layer, but a 512-token
        /// prefill routes to essentially every expert of every layer (~250 of
        /// 256), so the 2-way sets thrash and each layer re-reads ~2.7x its
        /// distinct expert bytes (measured 51.2 GB moved for a 20.2 GB model at
        /// pp512).  This arena instead holds ALL experts of ONE layer at a time
        /// (expertCount * slotBytes, ~466 MB) so a layer fills each expert
        /// EXACTLY ONCE per pass; residency is tracked by an epoch stamp that
        /// beginExpertArenaEpoch() bumps per layer.  Byte traffic then equals
        /// the distinct expert bytes = what llama.cpp streams.
        const uint8_t *ensureExpertArenaCached(uint32_t L, uint32_t e,
                                               std::string &errMsg,
                                               const uint8_t **downQOut = nullptr);
        /// @brief Invalidate every arena slot (call once per layer pass).
        void beginExpertArenaEpoch();
        /// @brief g_stream must wait for expert e's arena fill (no-op if warm).
        void waitExpertArenaFill(uint32_t e);

        /// @brief Free all device resources.
        ~GPUModel();

        GPUModel() = default;
        GPUModel(const GPUModel &) = delete;
        GPUModel &operator=(const GPUModel &) = delete;

        /// @brief Debug: run the CUDA Q8_K quantization + integer GEMV kernels
        /// on ONE weight row and one activation vector, returning the row result.
        /// Only used by the GPU vs CPU parity diagnostics (GPUCpuCompareTest).
        /// @param type GGML_TYPE_* (IQ2_S / IQ3_XXS / IQ3_S, plus Q4_K and Q6_K
        ///        which dispatch to kQGemvKxQ8K)
        /// @param wRow Host pointer to ONE quantized weight row
        /// @param blocksPerRow Number of 256-element blocks in the row
        /// @param x Host activation vector (cols floats)
        /// @param cols Row width
        /// @return The Q8K GEMV row result (host float).
        float debugQ8KRow(uint32_t type, const uint8_t *wRow, uint32_t blocksPerRow,
                          const float *x, uint32_t cols);

        /// @brief Debug: run the CUDA Q8_0 integer GEMV kernels
        /// (kQuantizeQ8_0x32 + kQGemvQ8_0xQ8K) on ONE weight row and one
        /// activation vector, returning the row result.  Used by unit tests to
        /// verify the GPU Q8_0 integer path reproduces the CPU
        /// matMulVecBatchQ8_0_Q8K_AVX2 reference bit-for-bit (the qwen35moe
        /// trunk projections and experts all route through this exact path).
        /// @param wRow Host pointer to ONE quantized Q8_0 weight row
        /// @param blocksPerRow Number of 32-element blocks in the row
        /// @param x Host activation vector (cols floats)
        /// @param cols Row width
        /// @return The Q8_0 GEMV row result (host float).
        float debugQ8_0Row(const uint8_t *wRow, uint32_t blocksPerRow,
                           const float *x, uint32_t cols);

        /// @brief Debug: run the CUDA 32-wide legacy-block GEMV
        /// (kQGemvSmall32<Q5_0/Q8_0/IQ4_NL>) on ONE weight row and one
        /// activation vector, returning the scalar row result.  Used by unit
        /// tests to verify the GPU float dequant-dot path for the 32-wide
        /// legacy quant types reproduces the CPU reference.
        /// @param type GGML_TYPE_* (Q5_0 / Q8_0 / IQ4_NL)
        /// @param wRow Host pointer to ONE quantized weight row
        /// @param blocksPerRow Number of 32-element blocks in the row
        /// @param x Host activation vector (cols floats)
        /// @param cols Row width
        /// @return The GEMV row result (host float).
        float debugQGemvRow(uint32_t type, const uint8_t *wRow,
                            uint32_t blocksPerRow, const float *x,
                            uint32_t cols, uint32_t rowBytes);

        /// @brief Stream one row-slice of a host matrix through the device
        /// decode GEMV and copy the result back.
        ///
        /// This is the compute half of the CPU-orchestrated GPU path for a
        /// checkpoint larger than VRAM: whole matrices are cached on the device
        /// (up to a byte budget) and row slices -- MoE experts -- are streamed
        /// through a scratch buffer, so a 30 GB model can use an 11 GB card
        /// without a device graph.  Activations and control stay on the host.
        /// @param ggmlType GGML_TYPE_* of the matrix
        /// @param hostW Host base of the whole matrix
        /// @param rowBytes Byte stride of one weight row
        /// @param rowStart First row of the slice
        /// @param rows Number of rows in the slice (output length)
        /// @param cols Row width in weights (input length)
        /// @param hostX Activation, cols floats
        /// @param hostOut Receives rows floats
        /// @param errMsg Set when the call fails
        bool gemvStream(uint32_t ggmlType, const uint8_t *hostW, uint32_t rowBytes,
                        uint32_t rowStart, uint32_t rows, uint32_t cols,
                        const float *hostX, float *hostOut, std::string &errMsg);

        /// @brief Whole-matrix GEMV with the activation and output on device:
        /// `devX` (cols floats) and `devOut` (rows floats) are device pointers;
        /// the weight resolves through the same stream cache as gemvStream.  Uses
        /// the int8 tensor-core GEMV path (Q4_K/Q5_K/Q6_K/Q8_0).
        bool gemvDevice(uint32_t ggmlType, const uint8_t *hostW,
                        uint32_t rowBytes, uint32_t rows, uint32_t cols,
                        const float *devX, float *devOut, std::string &errMsg);

        /// @brief One activation against several whole matrices sharing it
        /// (decode qwen4exp: QKV, qkv_gate+beta/alpha, router+shared-expert
        /// gate/up).  All resident matrices are resolved from the stream cache,
        /// the activation is uploaded and quantized once, and the whole group
        /// returns through one download + sync.  A non-resident matrix falls
        /// back to gemvStream for that entry.
        struct GemvMultiDesc {
            uint32_t ggmlType = 0;
            const uint8_t *hostW = nullptr;
            uint32_t rowBytes = 0;
            uint32_t rows = 0;
            uint32_t cols = 0;
            float *hostOut = nullptr;
        };
        bool gemvMulti(const GemvMultiDesc *items, uint32_t count,
                       const float *hostX, std::string &errMsg);

        /// @brief Fused qwen4exp decode MoE expert pass on device: gate+up
        /// expert GEMVs (IQ4_XS, Q8_K), SwiGLU, down expert GEMV (Q4_K, Q8_1)
        /// and the weighted expert sum, all on resident full-matrix expert
        /// buffers, returning hostOut[hidden].  Returns false when the type
        /// combination or cache budget is not covered so the caller can fall
        /// back to the per-matrix gathered path.
        bool qwen4MoeDecode(uint32_t gateType, const uint8_t *gateW,
                            uint32_t gateRowBytes, uint32_t gateRows,
                            uint32_t upType, const uint8_t *upW,
                            uint32_t upRowBytes, uint32_t upRows,
                            uint32_t downType, const uint8_t *downW,
                            uint32_t downRowBytes, uint32_t downRows,
                            uint32_t cols, uint32_t ff, uint32_t hidden,
                            const uint32_t *expertIds, uint32_t K,
                            const float *expertWeights, const float *hostX,
                            float *hostOut, std::string &errMsg);

        /// @brief Gather N equal row slices into one staged buffer, run ONE
        /// GEMV over all of them, and copy the result back.
        ///
        /// The MoE routing produces 8 experts per token, each a contiguous
        /// 512-row block of the same matrix; running them as 8 GEMVs costs 8
        /// per-call staging latencies (~199 us each, measured).  Gathering the
        /// slices through the pinned buffer makes it one upload and one launch
        /// per matrix type, and the result is identical: every output row is
        /// still a dot of the same activation against its own weight row.
        /// @param ggmlType GGML_TYPE_* of the matrix
        /// @param slices Host base pointer of each slice (nSlices entries)
        /// @param sliceRows Rows per slice
        /// @param nSlices Number of slices
        /// @param rowBytes Byte stride of one weight row
        /// @param cols Row width in weights
        /// @param hostX Activation, cols floats (shared by every slice)
        /// @param hostOut Receives nSlices*sliceRows floats, slice by slice
        bool gemvGathered(uint32_t ggmlType, const uint8_t *const *slices,
                          uint32_t sliceRows, uint32_t nSlices, uint32_t rowBytes,
                          uint32_t cols, const float *hostX, float *hostOut,
                          std::string &errMsg,
                          uint32_t xSliceStrideFloats = 0,
                          const uint8_t *matrixBase = nullptr,
                          uint32_t matrixRows = 0);

        /// @brief Batched grouped GEMM: out[m][rows] = X[m][cols] @ W[rows][cols]^T
        /// with the weight slice staged/cached on the device.  One expert
        /// upload per (layer, expert), dotted against every token routed to it.
        /// When devX is non-null the activation rows are read directly from
        /// device memory (m*cols floats) instead of hostX, skipping the pinned
        /// H2D staging; hostX is then ignored and may be null.
        /// When devOut is non-null the result is written to that device buffer
        /// (m*rows floats) and the call stays asynchronous on g_stream: no
        /// pinned output mirror, no D2H copy and no stream sync; hostOut is
        /// then ignored and may be null.
        bool gemmGrouped(uint32_t ggmlType, const uint8_t *hostW, uint32_t rowBytes,
                         uint32_t rowStart, uint32_t rows, uint32_t cols,
                         uint32_t m, const float *hostX, float *hostOut,
                         std::string &errMsg, const float *devX = nullptr,
                         float *devOut = nullptr);

        /// @brief Reset the qwen4exp batched-MoE device accumulator
        /// (nTok x hidden floats) before a layer's expert loop; also pre-sizes
        /// the pinned download mirror.
        bool qwen4MoeAccReset(uint32_t nTok, uint32_t hidden, std::string &errMsg);

        /// @brief Fused batched-MoE expert on device (qwen4exp prefill).
        /// Stages the expert's gate+up and down weight slices plus the gathered
        /// activations in one pinned buffer, runs ONE grouped GEMM for
        /// [gate|up] (rows 0..ff-1 gate, ff..2*ff-1 up), applies SiLU(gate)*up
        /// on device, runs the down grouped GEMM on device and scatter-adds the
        /// weighted result into the device accumulator.  No per-expert download
        /// and no blocking sync: the two pinned staging slots are event-guarded
        /// so the host can stage expert e+1 while expert e is still running.
        bool qwen4MoeExpert(uint32_t gateType, const uint8_t *gateW,
                            const uint8_t *upW, uint32_t gateRowBytes,
                            uint32_t gateCols, uint32_t expertIdx, uint32_t ff,
                            uint32_t downType, const uint8_t *downW,
                            uint32_t downRowBytes, uint32_t downCols,
                            uint32_t hidden, uint32_t m, const float *hostX,
                            const float *devMix, const uint32_t *tokIdx,
                            const float *tokWeight, uint32_t gateRows,
                            uint32_t upRows, uint32_t downRows,
                            bool allowResident, std::string &errMsg);

        /// @brief Run every routed expert of one layer as a single grouped
        /// int8 MoE pass from the resident whole-matrix cache (qwen4exp
        /// prefill).  Returns 0 on success, 1 when the resident full matrices
        /// do not fit (caller keeps the per-expert loop) and -1 on a CUDA
        /// failure.
        int qwen4MoeGrouped(uint32_t gateType, const uint8_t *gateW,
                            uint32_t gateRowBytes, uint32_t upType,
                            const uint8_t *upW, uint32_t upRowBytes,
                            uint32_t downType, const uint8_t *downW,
                            uint32_t downRowBytes, uint32_t nExperts,
                            uint32_t ff, uint32_t hidden,
                            const int32_t *hostTok, const int32_t *hostDst,
                            const int32_t *hostBounds, const float *hostWgt,
                            uint32_t mTotal, uint32_t maxRows, uint32_t nTok,
                            uint32_t K, const float *mixDev,
                            std::string &errMsg);
        /// @brief Exact grouped Q8_K pass for groups below the int8 floor
        /// (returns 0 on success, 1 to keep the per-expert loop, -1 on error).
        int qwen4MoeGroupedExact(uint32_t gateType, const uint8_t *gateW,
                                 uint32_t gateRowBytes, uint32_t upType,
                                 const uint8_t *upW, uint32_t upRowBytes,
                                 uint32_t downType, const uint8_t *downW,
                                 uint32_t downRowBytes, uint32_t nExperts,
                                 uint32_t ff, uint32_t hidden,
                                 const int32_t *hostTok, const int32_t *hostDst,
                                 const int32_t *hostBounds, const float *hostWgt,
                                 uint32_t mTotal, uint32_t maxRows,
                                 uint32_t nTok, uint32_t K,
                                 const float *mixDev, std::string &errMsg);

        /// @brief Device pointer to the hc_mix output from the last
        /// qwen4HcMixBatchDev call (nullptr when the device front is off or
        /// not initialized for the current prompt).
        const float *qwen4HcMixDevPtr() const { return q4MixDev_; }

        /// @brief Copy the device MoE accumulator written by qwen4MoeExpert
        /// back to hostAcc[nTok][hidden] and wait for the queued expert work.
        bool qwen4MoeAccDownload(float *hostAcc, uint32_t nTok, uint32_t hidden,
                                 std::string &errMsg);

        /// @brief Device pointer to the MoE accumulator (qwen4MoeAccReset /
        /// qwen4MoeExpert / qwen4ShexpDownDev) so hc_combine can consume it
        /// without a D2H + H2D round trip.
        const float *qwen4MoeAccDevPtr() const {
            return static_cast<const float *>(moeAccDev_);
        }

        /// @brief Shared-experiment down projection kept on device and added
        /// (weighted by host-computed sg[nTok]) into the device MoE
        /// accumulator: acc[ti] += sg[ti] * (down W @ hostX[ti]).
        bool qwen4ShexpDownDev(uint32_t nTok, uint32_t hidden,
                               uint32_t downType, const uint8_t *downW,
                               uint32_t downRowBytes, uint32_t downRows,
                               uint32_t downCols, const float *hostX,
                               const float *hostSg, std::string &errMsg);

        /// @brief qwen4exp batched prefill front: allocate the device-resident
        /// front activation buffers for nTok tokens and upload the residual
        /// streams.  The residual, the hc_mix chain and hc_combine then stay on
        /// the device across layers; only the hc_mix output and block output
        /// cross the bus (no per-projection H2D/D2H round trip).
        bool qwen4FrontResInit(uint32_t nTok, uint32_t hc, uint32_t hidden,
                               uint32_t hcLR, const float *hostRes,
                               std::string &errMsg);

        /// @brief Download / upload the device residual streams (the PLE block
        /// still runs on the host, and debug dumps mirror the state).
        bool qwen4FrontResDownload(float *hostRes, std::string &errMsg);
        bool qwen4FrontResUpload(const float *hostRes, std::string &errMsg);

        /// @brief Device-side hc_mix over all prompt tokens: per-stream
        /// RMSNorm, down projection, scale+silu+inject split, up projection and
        /// the gated per-stream mean, all on g_stream with device inputs and
        /// outputs.  Copies mix/inject (and the layer-0 debug rows when the
        /// dump pointers are non-null) back to host; passing a null hostMix
        /// and hostInject keeps the result on device and skips the D2H sync.
        /// The norm gamma and both projections are cached on device across
        /// calls/layers.
        bool qwen4HcMixBatchDev(uint32_t nTok, uint32_t hc, uint32_t hidden,
                                uint32_t hcLR, const float *hostNormW,
                                uint32_t downType, const uint8_t *downW,
                                uint32_t downRowBytes, uint32_t downRows,
                                uint32_t downCols, uint32_t upType,
                                const uint8_t *upW, uint32_t upRowBytes,
                                uint32_t upRows, uint32_t upCols,
                                float *hostMix, float *hostInject,
                                float *hostXnDump, float *hostLoInjDump,
                                float *hostGateDump, std::string &errMsg);

        /// @brief Device-side hc_combine over the prompt:
        /// res[ti][s][i] += block[ti][i] * 2*sigmoid(inject[ti][s]).
        /// hostBlock is staged to device scratch; when hostBlock is null the
        /// block is already in q4BlockDev_ (written by gemmGrouped devOut) and
        /// the combine kernel runs without any H2D staging or sync.
        bool qwen4FrontCombine(uint32_t nTok, uint32_t hc, uint32_t hidden,
                               const float *hostBlock, std::string &errMsg,
                               const float *devBlock = nullptr);

        /// @brief Device pointer to the front block buffer (q4BlockDev_),
        /// used as the gemmGrouped devOut target for the ssm_out/attnO
        /// projections so the result can feed qwen4FrontCombine directly.
        float *qwen4FrontBlockDevPtr() const { return q4BlockDev_; }

        /// @brief Device-resident qwen4exp GDN projection buffer: allocate and
        /// return nTok*rows floats for the qkv_gate batched projection.
        float *qwen4GdnQkvDev(uint32_t nTok, uint32_t rows, std::string &errMsg);

        /// @brief Device-only qwen4exp GDN front: conv+silu, L2 norm of q/k/v,
        /// gated-delta-net recurrence and gated RMSNorm+sigmoid(z) gate all run
        /// on g_stream from the device qkvz projection, with only the small
        /// conv history, beta/decay, state and norm weight crossing the bus.
        /// hostConvState and hostState are updated in place; gatedDevOut points
        /// to the [nTok][nVHeads*headV] gated output kept on device for the
        /// ssm_out projection.
        bool qwen4GdnFrontDev(uint32_t nTok, uint32_t nVHeads, uint32_t nKHeads,
                              uint32_t headV, uint32_t convChannels,
                              uint32_t convKernel, const float *qkvzDev,
                              uint32_t qkvzStride, const float *hostConvW,
                              const float *hostConvState, float *hostConvStateOut,
                              const float *hostBeta, const float *hostDecay,
                              float *hostState, const float *hostNormW, float eps,
                              float *devState, const float *devConvState,
                              float *devConvStateOut, float *hostPin,
                              float *&gatedDevOut, std::string &errMsg);

        /// @brief qwen4exp batched-prefill GDN recurrence on device.
        /// Runs the gated-delta-net recurrence over the whole prompt for every
        /// value head (parallel over heads and state rows/channels, sequential
        /// over tokens) and applies the gated RMSNorm + sigmoid(z) gate, writing
        /// the [nTok][nVHeads*headV] gated output and the updated per-head
        /// state.  Host q/k/v and the gated output must be page-locked (the
        /// qwen4exp batched prefill allocates them with cudaHostAlloc) so they
        /// are copied directly; the strided z slices, beta/decay, state and
        /// norm weight are packed into one pinned staging buffer.  The kernels
        /// run on g_stream.  The input math and state layout
        /// (state[hv][j][i] = S[i][j]) match gdnHeadStep, with each dot
        /// accumulated as a double-double (two-float) pair so its rounding
        /// matches the CPU's double accumulator.
        bool qwen4GdnRecurrenceDev(uint32_t nTok, uint32_t nVHeads,
                                   uint32_t headV, const float *hostQ,
                                   const float *hostK, const float *hostV,
                                   const float *hostQkvz, uint32_t zStride,
                                   uint32_t zOffset, const float *hostBeta,
                                   const float *hostDecay, float *hostState,
                                   const float *hostNormW, float *hostGated,
                                   std::string &errMsg);

        /// @brief Release the streamed-matrix cache and scratch buffers.
        void clearGpuStreamCache();

        /// @brief Run ONE quantized GEMV through the device decode kernel with
        /// host-side staging and return the result.
        ///
        /// This is the parity harness for a new architecture: the same weight
        /// bytes, activation and shape the CPU GEMV uses go through
        /// launchQGemv, so a type/shape gap in the device kernels is visible
        /// before any device graph is written.  It allocates, copies and
        /// synchronises per call -- diagnostic only, never on the forward path.
        /// @param ggmlType GGML_TYPE_* of the matrix
        /// @param wHost Host pointer to the whole quantized matrix (rows x cols)
        /// @param rows Output rows (GGUF shape[1], times shape[2] for 3-D)
        /// @param cols Row width in weights (GGUF shape[0])
        /// @param xHost Activation, cols floats
        /// @param outHost Receives rows floats
        /// @param errMsg Set when the call fails
        /// @return true when the kernel ran and the copy back succeeded.
        bool gemvHostParity(uint32_t ggmlType, const uint8_t *wHost,
                            uint32_t rows, uint32_t cols, const float *xHost,
                            float *outHost, std::string &errMsg);

        /// @brief Debug: run ONE Q6_K row through kEmbedDequantQ6K (the
        /// token-embedding gather) and return the dequantised floats.
        /// Used to prove the embedding kernel a Q6_K `token_embd` exercises
        /// matches GGMLDequantize, so the model no longer needs the CPU path.
        /// @param row Host pointer to one Q6_K row (210 B per 256 values)
        /// @param cols Row width, a multiple of 256
        /// @param rowBytes cols/256 * 210
        /// @param out Host buffer receiving cols floats
        void debugEmbedQ6KRow(const uint8_t *row, uint32_t cols,
                              uint32_t rowBytes, float *out);

        /// @brief Debug: quantize x with kQuantizeQ8_0x32 and emit the
        /// per-block float contributions kQGemvQ8_0xQ8K would accumulate.
        /// Fills outBlk[0..blocksPerRow) (host) and outQuant[0..
        /// blocksPerRow*kQ8_0x32_STRIDE) (host, raw quantized block bytes).
        /// Used to bisect the GPU Q8_0 integer kernel against the CPU AVX2
        /// reference block-by-block.
        /// If outTrace is non-null (size >= 2*blocksPerRow+8), fills it with
        /// the kQGemvQ8_0xQ8KTrace output: outTrace[0..blocksPerRow) are the
        /// kernel's per-block cumulative sums, outTrace[blocksPerRow + g] the
        /// block-0 t[g] intermediates, outTrace[blocksPerRow+8] block-0 blk.
        void debugQ8_0Blocks(const uint8_t *wRow, uint32_t blocksPerRow,
                             const float *x, uint32_t cols,
                             float *outBlk, uint8_t *outQuant,
                             float *outTrace);

        /// @brief Debug: quantize x with kQuantizeQ8K (256-wide Q8_K blocks,
        /// kQ8K_STRIDE layout) and emit the per-block float contributions the
        /// Q4_K/Q6_K GEMVs would accumulate.
        /// Fills outQuant[0..blocksPerRow*kQ8K_STRIDE) (host, raw quantized
        /// block bytes) and outBlk[0..blocksPerRow) with a host-side recompute
        /// of the per-block contribution using the EXACT kQGemvKxQ8K float
        /// tree on those bytes (Q4_K: fma chain; Q6_K: per-lane offset +
        /// chunk FMAs, horizontal sum).  Used by the Q4K/Q6K kernel parity
        /// unit test to localize whether a divergence is in the activation
        /// quantizer (outQuant vs CPU quantizeQ8K) or the GEMV float tree
        /// (outBlk vs the CPU kernel's per-block tree on the same bytes).
        /// @param type GGML_TYPE_* (Q4_K or Q6_K only)
        void debugQ8KBlocks(uint32_t type, const uint8_t *wRow,
                            uint32_t blocksPerRow, const float *x,
                            uint32_t cols, float *outBlk, uint8_t *outQuant);

        // ---- Static resident-expert policy (Option D, PUBLIC) ----
        // The adapter (ModelGPU.cpp) computes the top-K most-used experts per
        // layer during the profiling phase and stores the policy HERE before
        // calling buildResidentArenas().  The GPU driver then:
        //   * buildResidentArenas(): allocates the per-layer arenas holding the
        //     resident experts' packed gate/up/down slices (permanent, no LRU);
        //   * runs the resident ranks on the GPU from those arenas;
        //   * the adapter's MoeCpuFn computes the ROUTER + the NON-resident
        //     ranks on the CPU into moeDownTableHost_, which the driver H2Ds as
        //     moeDownTable_ and accumulates rank-order (bit-exact reference).
        static constexpr uint32_t kResidentLayers = 128;
        // Max resident experts per layer (upper bound for the static policy;
        // the runtime budget is set by the adapter from free VRAM).
        static constexpr uint32_t kResidentMaxExperts = 256;
        // Per-layer resident policy: [layer] = vector of expert ids, sorted by
        // usage descending (the first residentMaxPerLayer_ are resident).
        std::vector<std::vector<uint32_t>> moeResidentIds_;
        // Per-layer resident bitmask (expert id -> bit), used by the adapter's
        // CPU callback (computeQwen35MoENonResident): [kResidentLayers] vectors
        // of uint64 words (maskWords = ceil(expertCount/64)).
        std::vector<std::vector<uint64_t>> residentMaskHost_;
        // Resolved per-layer resident count (0 = none).
        std::vector<uint32_t> moeResidentCount_;
        // Double-buffered HOST down table (rank-major [r*seqLen*H]) the CPU
        // callback fills for NON-resident ranks; H2D'd once per layer as the
        // device down table moeDownTable_.
        std::vector<std::vector<float>> moeDownTableHost_;
        // Pinned registrations for the two host down-table slots so the per-
        // layer H2D is truly asynchronous instead of a pageable host stall.
        std::vector<void *> moeDownPinned_;
        std::vector<size_t> moeDownPinnedBytes_;
        // Store the resident policy (adapter-side) + mark Option D active.
        void setResidentPolicy(std::vector<std::vector<uint32_t>> ids) {
            moeResidentIds_ = std::move(ids);
        }
        // Allocate the per-layer arenas + dispatch tables from the stored
        // policy + recorded hybrid geometry, then H2D the resident experts'
        // packed gate/up/down slices ONCE (public: the adapter calls this from
        // buildResidentExpertPolicy after setResidentPolicy).
        bool buildStagedArena(uint32_t expertsPerLayer, std::string &errMsg);
        bool buildStaticResidentArena(uint32_t expertsPerLayer,
                                      uint32_t expertStart, std::string &errMsg);
        void stageResidentExperts(uint32_t L);
        void stageWait(uint32_t L);
        void stageRelease(uint32_t L);
        bool stageActive() const { return stageExperts_ != 0; }
        bool buildResidentArenas(std::string &errMsg);
        // The adapter's callback reads the host norm/weight mirrors.
        std::vector<float> moeWgtHost_;
        // Set by the adapter at build time (whether to run Option D dispatch).
        bool residentEnabled_ = false;
        // Set by the driver right before invoking the MoE callback: the flip
        // slot (0/1) of moeDownTableHost_ the CPU callback must fill with the
        // NON-resident rank-major down table (Option D only; -1 = disabled).
        int32_t residentHostSlot_ = -1;
        // Per-resident-expert arena bytes from the recorded hybrid geometry
        // (gate/up [expertFF][H], down [H][expertFF]); 0 = geometry not ready.
        // The adapter uses this to budget free VRAM across the arenas.
        uint64_t residentPerExpertBytes() const {
            if (expertFF_ == 0 || expertHM_ == 0 || expertRowBytesGate_ == 0 ||
                expertRowBytesDown_ == 0)
                return 0;
            return 2ull * static_cast<uint64_t>(expertFF_) * expertRowBytesGate_ +
                   static_cast<uint64_t>(expertHM_) * expertRowBytesDown_;
        }

    private:
        // Grow-on-demand device scratch, sized for the current seqLen.
        // NOTE: fp16 scratch buffers are stored as uint16_t* (bit-compatible with
        // CUDA __half) so this header stays valid in host-only translation units;
        // the GPUCompute*.cu TUs cast them to __half*/__half2* at the use sites.
        struct DeviceScratch {
            int32_t *tokens = nullptr;
            float *hidden = nullptr;      // [seqLen][hidden]
            uint16_t *hiddenF16 = nullptr;// [seqLen][hidden] fp16 twin for prefill GEMMs
            // ---- Qwen35 recurrent-layer scratch ----
            // The dense projections (attnQKV/attnGate/ssmBetaQ/ssmAlphaQ +
            // ssm_out) are BATCHED over tokens ([seqLen][...]).  The conv1d +
            // gated-delta-net recurrence is inherently sequential, so the
            // conv/L2-norm/gdn kernels process ONE token at a time (per-token
            // pointers into the row-strided buffers) inside a host loop.
            float *qkv = nullptr;     // [seqLen][qkvDim] (2*keyDim + valueDim)
            float *q35z = nullptr;    // [seqLen][dInner]
            float *q35Beta = nullptr; // [seqLen][nVHeads]
            float *q35GateV = nullptr;// [seqLen][nVHeads]
            float *convIn = nullptr;  // [convKernel*convChannels] one token
            float *convOut = nullptr; // [convChannels] one token
            float *qN = nullptr;      // [headK*nVHeads] one token
            float *kN = nullptr;      // [headK*nVHeads] one token
            float *vN = nullptr;      // [headV*nVHeads] one token
            float *gdnOut = nullptr;  // [seqLen][headV*nVHeads] (batched ssm_out)
            float *q35Norm = nullptr; // [headV*nVHeads] one token
            // Qwen35 full-attention: fused Q+gate projection output
            // [seqLen][nHeads*2*headDim].  The gate half feeds kQ35SigmoidGate
            // and the Q half feeds the per-head Q RMSNorm + attention.
            float *q35QGate = nullptr;
            // Q8_K-quantized activation scratch for the decode (seqLen==1) GEMV
            // of the IQ2_S/IQ3_XXS/IQ3_S matrices. Layout per block (stride
            // kQ8K_STRIDE in GPUComputeInternal.hpp): int8 qs[256] + int16 bsums[16] +
            // float d.
            uint8_t *q8k = nullptr;// [blocksPerRow * kQ8K_STRIDE] Q8_K activation
            // [seqLen][hidden] RMSNorm output.  The norm results must NOT be
            // written back into `hidden`: `hidden` is the residual stream the
            // attention/FFN blocks add into (the CPU path norms into separate
            // attnNorm/ffnNorm buffers). Overwriting it with the normed vector
            // destroys the residual connections and produces garbage.
            float *norm = nullptr;
            float *q = nullptr;            // [seqLen][qHeads*headDim]
            float *k = nullptr;            // [seqLen][kHeads*headDim]
            float *v = nullptr;            // [seqLen][kHeads*headDim]
            float *attnOut = nullptr;      // [seqLen][qHeads*headDim]
            uint16_t *attnOutF16 = nullptr;// [seqLen][qHeads*headDim] fp16 twin
            float *attnProj = nullptr;     // [seqLen][hidden]
            float *gate = nullptr;         // [seqLen][intermediate]
            uint16_t *gateF16 = nullptr;   // [seqLen][intermediate] fp16 twin
            float *up = nullptr;           // [seqLen][intermediate]
            float *ffnOut = nullptr;       // [seqLen][hidden]
            // ---- Materialised prefill attention (dense qwen2, seqLen > 1) ----
            // Q/K/V as fp16 for the two tensor-core GEMMs, plus the score
            // matrix and its softmaxed fp16 twin.  The score matrix is seqLen^2
            // PER HEAD, so the buffers are capped at kAttnGemmMaxSeq tokens and
            // the warp kernel keeps the longer prefills.
            uint16_t *attnQ16 = nullptr; // [cap][qHeads*headDim]
            uint16_t *attnKV16 = nullptr;// 2 * [cap][kHeads*headDim] (K then V)
            float *attnScores = nullptr; // [qHeads][cap][cap]
            uint16_t *attnP16 = nullptr; // [qHeads][cap][cap]
            uint32_t attnGemmCap = 0;    // token cap the four buffers cover
            // ---- Qwen35MoE (qwen35moe) MoE FFN scratch ----
            // DOUBLE-BUFFERED DEVICE SNAPSHOT of s.norm for the CPU-expert
            // hybrid handoff.  The CPU callback must read the post-attn norm of
            // layer L, but s.norm is REUSED (overwritten) by layer L+1's
            // RMSNorm while the D2H copy is still in flight.  D2H-ing s.norm
            // directly would race: batch prefills (237 KB copy at seqLen=29)
            // lose the race almost every layer -> garbage router/expert input.
            // Instead g_stream copies s.norm -> moeNormSnap[buf] BEFORE any
            // L+1 work (ordered on g_stream), then g_stream2 D2Hs THAT buffer
            // (which g_stream never touches again).  One per double-buffer slot.
            float *moeNormSnap[2] = {nullptr, nullptr};
            float *moeLogits = nullptr;// [seqLen][expertCount] router logits
            int32_t *moeIdx = nullptr; // [seqLen][expertUsed] top-k expert ids
            float *moeWgt = nullptr;   // [seqLen][expertUsed] renormalized weights
            float *moeWsum = nullptr;  // [seqLen] clamped top-k prob sum
            // Per-expert batch outputs during the routed FFN.  expertFF is the
            // per-expert feed-forward width; sharedFF the shared-expert width.
            // Slab r (r in [0, expertUsed)) of the BATCHED buffers holds rank
            // r's gate/up product (expertFF) and down output (hidden).  The
            // distinct-slab layout (2026-09-14, decode fast path) breaks the
            // WAR-serialized rank loop: each rank's GEMVs write their OWN slab,
            // so all ranks' gate/up GEMVs run CONCURRENTLY (same q8kN_ act),
            // then all ranks' down GEMVs, then one batched accumulation.
            // The single-expert variants below remain for the prefill/fallback.
            float *moeGateUp = nullptr;   // [seqLen][expertFF] single expert
            float *moeGateUp2 = nullptr;  // [seqLen][expertFF] single expert
            float *moeDown = nullptr;     // [seqLen][hidden]   single expert
            float *moeExpertOut = nullptr;// [seqLen][hidden]   weighted accum
            float *moeGateUpP = nullptr;  // [expertUsed][expertFF] all ranks
            float *moeGateUp2P = nullptr; // [expertUsed][expertFF] all ranks
            float *moeDownP = nullptr;    // [expertUsed][hidden]   all ranks
            // Shared-expert buffers: gate sigmoid, SwiGLU product, down output.
            float *moeShexpGate = nullptr;   // [seqLen] sigmoid gate
            float *moeShexpGateUp = nullptr; // [seqLen][sharedFF] SwiGLU gate half
            float *moeShexpGateUp2 = nullptr;// [seqLen][sharedFF] SwiGLU up half
            float *moeShexpDown = nullptr;   // [seqLen][hidden]   shared-expert down
            float *logits = nullptr;         // [seqLen*vocab] (max of the two)
            uint32_t seqCap = 0;
        };

        // The routed expert GEMVs are the decode hot path and MUST NOT stream
        // ~32 MB/layer from host RAM every token (that pages on models larger
        // than the page cache and leaves the GPU idle). This cache holds the
        // RECENTLY-USED experts on the device so steady-state decode hits VRAM
        // bandwidth: direct-mapped by (layer, e % ways), each slot stores the 3
        // expert slices (ffnGateExps/ffnUpExps rows [e*expertFF,
        // (e+1)*expertFF), ffnDownExpsMoe rows [e*H, (e+1)*H)). Misses upload
        // the ~4 MB slices synchronously (once per expert); with stable routing
        // the hit rate saturates after the first token.
        struct ExpertSlot {
            // SLOT-MAJOR arena layout (2026-09-14): slot s owns the CONTIGUOUS
            // range [s*slotBytes, (s+1)*slotBytes) = [gate][up][down] (slotBytes
            // = 2*gateSlice + downSlice).  gateQ is the arena base; upQ/downQ
            // are slot-0 interior pointers kept for clarity (per-slot offsets
            // are re-derived in ensureExpertCached).  The contiguous layout makes
            // a cache miss ONE pinned-memory DMA copy instead of three scattered
            // pageable bounces (was ~2.4 GB/s effective; see moe block profile).
            uint8_t *gateQ = nullptr;// arena base; slot s gate at +s*slotBytes
            uint8_t *upQ = nullptr;  // slot-0 interior: arena + gateSlice
            uint8_t *downQ = nullptr;// slot-0 interior: arena + 2*gateSlice
            // Per-layer HOST pointers to this layer's FULL packed expert
            // matrices (hybrid mode keeps them off-device; the per-slot cache
            // H2Ds slices from THESE).  Every layer has its OWN
            // ffnGateExps/ffnUpExps/ffnDownExpsMoe host blob, so the H2D
            // source MUST be selected per layer: a single global
            // expertHostGate_ would feed EVERY layer's cache with the last
            // uploaded layer's weights (the root cause of the L0 routed-expert
            // divergence — L0 executed layer-39 expert bytes while the router/
            // shared expert/trunk used layer-0 data).
            bool hostPinned = false;// this layer's blobs are page-locked
            const uint8_t *hostGate = nullptr;
            const uint8_t *hostUp = nullptr;
            const uint8_t *hostDown = nullptr;
            // ---- Per-layer quant geometry (2026-09-17) ----
            // The GLOBALS below (expertType_ / expertRowBytesGate_ /
            // expertDownType_ / expertRowBytesDown_) are overwritten every
            // upload iteration and hold only the LAST layer's values.  The
            // Ornith Q4_K_M mix has PER-LAYER down-expert types (layers 0-4/7+
            // down=Q6_K 210 B/block, layers 5-6 down=Q4_K 144 B/block), so a
            // fixed global down stride feeds the wrong bytes into the fills /
            // GEMVs for the divergent layers -> NaN logits.  Record the real
            // per-layer type + rowBytes here and let every cache consumer
            // derive its geometry from THIS slot.
            uint32_t gateType = 0;    // expertType_ equivalent for this layer
            uint32_t gateRowBytes = 0;// expertRowBytesGate_ for this layer
            uint32_t downType = 0;    // expertDownType_ for this layer
            uint32_t downRowBytes = 0;// expertRowBytesDown_ for this layer
        };
        // 2-WAY SET-ASSOCIATIVE expert cache (2026-09-14) per layer:
        // kExpertCacheSets sets x kExpertCacheWays ways = 64 slots max — the
        // DEFAULT 16 sets x 2 ways = 32 slots is the SAME footprint as the old
        // 32-way direct map (~4.1 GB for 40 layers), but with a way-count of 2
        // so two experts that hash to the same set can COEXIST.  The direct
        // map thrashed: per token each layer routes ~8 experts, and ~2 of them
        // keep landing in the same slot -> the colliding pair evicted each
        // other EVERY token (~3.5 misses / layer / token sustained = the ~500
        // MB H2D / token / 225 ms PCIe floor).  A 2-way set lets a
        // repeatedly-colliding hot pair stay resident; the per-set LRU bit
        // evicts only the least-recently-used way on a genuine 3+ expert
        // conflict.
        static constexpr uint32_t kExpertCacheLayers = 128;// layers (40)
        static constexpr uint32_t kExpertCacheSets = 32;   // sets per layer (max)
        static constexpr uint32_t kExpertCacheWays = 2;    // ways per set
        static constexpr uint32_t kExpertCacheSlots =
                kExpertCacheSets * kExpertCacheWays;// 64 per layer
        // Runtime set count (env TINYCODER_MOE_WAYS = SETS, default 32; slots =
        // sets*2).  An A/B tool: more sets shrink conflicts (more VRAM), fewer
        // sets shrink VRAM (more conflicts).  32 sets = 64 slots ≈ 8.2 GB for
        // 40 layers — the tuned default (2026-09-26): measured +15-16% over 16
        // sets on the 11 GB card because the hybrid retry FREED the per-expert
        // weight upload, so the expert cache borrows that VRAM.  16 sets = 32
        // slots ≈ 4.1 GB was the pre-tune default; 24 sets = 48 slots ≈ 6.1 GB
        // is a middle ground for smaller cards.
        static constexpr uint32_t kExpertCacheSetsDefault = 32;
        uint32_t expertCacheSets_ = kExpertCacheSetsDefault;
        ExpertSlot expertCache_[kExpertCacheLayers];
        int32_t expertCacheTag_[kExpertCacheLayers][kExpertCacheSets]
                               [kExpertCacheWays];
        // Per-set LRU bit: 0 -> way0 is LRU, 1 -> way1 is LRU.  On a 2-way
        // conflict the LRU way is evicted and the bit flips (so the surviving
        // way becomes LRU next — the natural 2-way pseudo-LRU).
        uint8_t expertCacheLru_[kExpertCacheLayers][kExpertCacheSets] = {};
        uint64_t expertCacheLayerBytes_ = 0;// bytes per layer arena (0 = not built)
        // ---- Full-layer prefill arena (see ensureExpertArenaCached) ----
        uint8_t *expertArena_ = nullptr;
        uint64_t expertArenaBytes_ = 0;
        int64_t expertArenaEpoch_ = -1;
        std::vector<int64_t> expertArenaStamp_;// per expert id
        // Per-expert "fill finished" events: arena fills enqueue on g_stream2
        // (the copy engine) and each consumer waits on its own expert's event,
        // so DMA of later experts overlaps the GEMVs of earlier ones.
        std::vector<cudaEvent_t> expertArenaEv_;
        // Page-locked host ranges registered for direct H2D (no staging copy).
        std::vector<std::pair<void *, size_t>> expertPinnedRegions_;
        // ---- Grouped prefill scratch (see kQGemvKxQ8K_BatchGU_Multi) ----
        // Sized for seqLen*expertUsed (token,rank) pairs, grown on demand.
        float *moePreGateUp_ = nullptr;
        uint64_t moePreGateUpBytes_ = 0;
        float *moePreGateUp2_ = nullptr;
        uint64_t moePreGateUp2Bytes_ = 0;
        float *moePreDown_ = nullptr;
        uint64_t moePreDownBytes_ = 0;
        uint8_t *moePreDownQ8_ = nullptr;
        uint64_t moePreDownQ8Bytes_ = 0;
        uint8_t *moePreX8_ = nullptr;
        uint64_t moePreX8Bytes_ = 0;
        uint8_t *moePreWq_ = nullptr;
        uint64_t moePreWqBytes_ = 0;
        cudaEvent_t moePreEv_ = nullptr;
        // Trunk phase timing (TINYCODER_TRUNK_PROF): attention start/end.
        cudaEvent_t moeAttnEv_ = nullptr;
        cudaEvent_t moeAttnEvStart_ = nullptr;// "all grouped fills enqueued" fence
        float *moePreXg_ = nullptr;           // [pairs][H] gathered activations
        uint64_t moePreXgBytes_ = 0;
        float *moePreGu_ = nullptr;// [seqLen][2*expertFF] int8Gemm output
        uint64_t moePreGuBytes_ = 0;
        int32_t *moePreTok_ = nullptr;// [pairs] token index (expert-sorted)
        uint64_t moePreTokBytes_ = 0;
        int32_t *moePreRanked_ = nullptr;// [pairs] s*eu + r (rank-major slot)
        uint64_t moePreRankedBytes_ = 0;
        int32_t *moePreStart_ = nullptr;// [experts+1] expert-sorted pair offsets
        uint64_t moePreStartBytes_ = 0;
        // Pinned H2D staging ring (2026-09-14): a miss H2Ds ONE CONTIGUOUS
        // 3.3 MB slot.  The host pages of the packed expert matrices are
        // pageable, and a pageable cudaMemcpyAsync H2D quietly BLOCKS the host
        // AND runs at ~2.4 GB/s (driver-staged); pinning a ring of staging
        // buffers turns each miss into a fast host memcpy (fill) + a truly
        // async single DMA copy, keeping the host AHEAD of the copy engine so
        // PCIe 3.0 x16 stays saturated (~6+ GB/s) across the whole layer
        // sequence.  Ring depth 8 lets the host run ~8 misses (~26 MB) ahead.
        static constexpr uint32_t kExpertStageBufs = 8;
        static constexpr uint32_t kExpertStageLayers = 128;
        uint8_t *expertStage_[kExpertStageBufs] = {nullptr, nullptr};
        uint64_t expertStageBytes_ = 0;
        // Device-elapsed for the [moe fwd] stats line (TINYCODER_MOE_STATS=1):
        // eventStart_ records on g_stream right after the token H2D, eventEnd_
        // right before the final sync; cudaEventElapsedTime then splits the
        // wall total into host-side enqueue/fill time vs GPU device time.
        // Created lazily on the first stats forward (NULL until then).
        cudaEvent_t moeEvStart_ = nullptr;
        cudaEvent_t moeEvEnd_ = nullptr;
        // Per-buffer "previous DMA finished" event (lazily created): the host
        // must not refill stage[b] while stage[b]'s previous cudaMemcpyAsync
        // is still being drained by the copy engine (WAR on the pinned bytes).
        // cudaEventSynchronize before the fill — ~costless when the engine is
        // already past the event (the common case: the host is ahead).
        cudaEvent_t expertStageEv_[kExpertStageBufs] = {};
        // Ring index for the NEXT miss's staging buffer (round-robin, NOT the
        // old double-buffer parity — 8 buffers survive deep per-layer pipelines).
        uint32_t expertStageFlag_ = 0;
        // Host-side row geometry of the packed expert matrices (from the
        // layer's DeviceMatrix at upload time; used to slice rows).
        uint32_t expertFF_ = 0;
        uint32_t expertCount_ = 0;
        uint32_t expertUsed_ = 0;
        uint32_t expertHM_ = 0;// hidden size
        // Host pointers of the FULL packed expert matrices (hybrid mode keeps
        // them off-device; the cache H2Ds slices from these).
        const uint8_t *expertHostGate_ = nullptr;
        const uint8_t *expertHostUp_ = nullptr;
        const uint8_t *expertHostDown_ = nullptr;
        uint32_t expertRowBytesGate_ = 0;
        uint32_t expertRowBytesDown_ = 0;
        uint32_t expertType_ = 0;// Q8_0 for Ornith; recorded from ffnGateExps
        // Quant type of the DOWN expert matrix (ffnDownExpsMoe).  For the
        // Q4_K_M Ornith it is Q6_K (type 14) while the gate/up are Q4_K
        // (type 12); the resident fast path needs BOTH so each GEMV decodes
        // the correct block layout (Q4K 144 B/block vs Q6K 210 B/block).
        uint32_t expertDownType_ = 0;
        bool expertCacheBuilt_ = false;

        // ---- Static resident-expert arenas (Option D) ----
        // Public-API members of the resident split are declared ABOVE (the
        // public policy block): moeResidentIds_ / residentMaskHost_ /
        // moeResidentCount_ / moeDownTableHost_ / setResidentPolicy /
        // moeWgtHost_ / residentEnabled_.  The PRIVATE members here own the
        // DEVICE-side arenas + dispatch tables and the internal helpers.
        // Per-layer arena: contiguous [resident][gate][up][down] slices.
        uint8_t *residentArena_[kResidentLayers] = {};
        uint64_t residentArenaBytes_[kResidentLayers] = {};
        // Host row geometry of the resident slices (same as expert cache, but
        // for the fixed resident set).
        uint32_t residentRowBytesGate_ = 0;
        uint32_t residentRowBytesDown_ = 0;
        // Per-(layer, resident slot) device row bases into residentArena_[L]
        // (gate base [L][i], up base [L][i], down base [L][i]).
        const uint8_t *residentGateBase_[kResidentLayers][kResidentMaxExperts] = {};
        const uint8_t *residentUpBase_[kResidentLayers][kResidentMaxExperts] = {};
        const uint8_t *residentDownBase_[kResidentLayers][kResidentMaxExperts] = {};
        // Map EXPERT ID -> resident slot (per layer); -1 = not resident.
        // Indexed by expert id (0..255) — expert ids exceed kResidentMaxExperts,
        // so this must be sized by the expert count, not the resident budget.
        int32_t residentIdxMap_[kResidentLayers][256];
        uint32_t residentMaxPerLayer_ = 0;
        // Device down table (rank-major [r*seqLen*H]); H2D'd once per layer
        // from moeDownTableHost_ (the CPU callback's non-resident output).
        float *moeDownTable_ = nullptr;
        uint64_t moeDownTableBytes_ = 0;
        // Second device down table for the overlapped staged prefill path: the
        // GPU resident experts scatter into moeDownTable_, the CPU non-resident
        // experts fill moeDownTableHost_ which is H2D'd into moeDownTable2_;
        // the two are additive (each leaves the other's slots zero) and merged
        // before the rank-order accumulation.
        float *moeDownTable2_ = nullptr;
        uint64_t moeDownTable2Bytes_ = 0;
        // Device pointer tables for the batched GU/Down launches per layer
        // (rebuilt per layer from the resident slices).
        void **residentRankWq_ = nullptr;
        uint64_t residentRankWqBytes_ = 0;
        // Device flag per FULL rank (1 = resident, 0 = skip) consumed by
        // kQGemvQ8_0xQ8K_BatchDownResident: non-resident ranks must NOT
        // overwrite the CPU-filled slots of the combined down table.
        int32_t *residentRankOf_ = nullptr;
        uint64_t residentRankOfBytes_ = 0;
        // Batched PREFILL resident dispatch (2026-11-27): one launch per kernel
        // for the whole layer.  Jobs are (token, rank) pairs of resident
        // experts, so each job needs its own quantised activation row
        // (residentJobXq_), its own target token in the rank-major combined
        // table (residentJobTok_), and per-job gate/up/down scratch.
        void **residentJobXq_ = nullptr;
        uint64_t residentJobXqBytes_ = 0;
        uint32_t *residentJobTok_ = nullptr;
        uint64_t residentJobTokBytes_ = 0;
        float *residentJobGuP_ = nullptr;
        uint64_t residentJobGuPBytes_ = 0;
        float *residentJobGu2P_ = nullptr;
        uint64_t residentJobGu2PBytes_ = 0;
        uint8_t *residentJobDownP_ = nullptr;
        uint64_t residentJobDownPBytes_ = 0;
        uint8_t *q8kAll_ = nullptr;// [kTokBlock][gBlocks][stride]
        uint64_t q8kAllBytes_ = 0;
        // Tiled-GEMM resident prefill scratch: gathered token rows + the gate,
        // up and down results for ONE expert's token group, and the device
        // token/rank index arrays used by the gather and scatter kernels.
        float *residentGatherX_ = nullptr;
        uint64_t residentGatherXBytes_ = 0;
        float *residentGuA_ = nullptr;
        uint64_t residentGuABytes_ = 0;
        float *residentGuB_ = nullptr;
        uint64_t residentGuBBytes_ = 0;
        float *residentDownRow_ = nullptr;
        uint64_t residentDownRowBytes_ = 0;
        int32_t *residentTokDev_ = nullptr;
        uint64_t residentTokDevBytes_ = 0;
        int32_t *residentRankDev_ = nullptr;
        uint64_t residentRankDevBytes_ = 0;
        // ---- Staged resident split (route 2) ------------------------------
        // ONE arena reused by every layer (matrix-major: [gates][ups][downs])
        // instead of per-layer arenas, filled per layer by contiguous H2D
        // copies of the first stageExperts_ experts.  The CPU computes the
        // rest from DRAM at the same time, so the two streams run
        // concurrently, which is the whole point.
        // Double-buffered: layer L computes from arena[L%2] while layer L+1 is
        // copied into arena[(L+1)%2] on stageCopyStream_, so the PCIe transfer
        // overlaps GPU compute instead of following it.
        // Three buffers, not two: the per-layer copy (58 ms at f=0.68) is
        // longer than one layer's CPU+compute (65 ms), so a 2-deep pipeline
        // exposes ~25 ms of copy per layer.  Three stages let the copy for
        // L+2 be in flight while L computes.
        static constexpr uint32_t kStageBufs = 2;
        uint8_t *stageArena_[kStageBufs] = {nullptr, nullptr};
        uint64_t stageArenaBytes_ = 0;
        cudaStream_t stageCopyStream_ = nullptr;
        cudaEvent_t stageCopyDone_[kStageBufs] = {nullptr, nullptr};
        cudaEvent_t stageCompDone_[kStageBufs] = {nullptr, nullptr};
        uint32_t stageExperts_ = 0;
        // True when the staged arena is the matrix-major [gates][ups][downs]
        // layout of buildStagedArena (experts 0..stageExperts_-1 contiguous),
        // which the batched MoE int8 GEMM consumes directly.
        bool stageMatrixMajor_ = false;
        // Device input tables for the batched staged-MoE int8 GEMM.
        int32_t *moeStageTokDev_ = nullptr;// sorted pair -> token row in norm
        uint64_t moeStageTokBytes_ = 0;
        int32_t *moeStageDstDev_ = nullptr;// sorted pair -> rank-major row
        uint64_t moeStageDstBytes_ = 0;
        int32_t *moeStageBoundsDev_ = nullptr;// [S+1] expert row bounds
        uint64_t moeStageBoundsBytes_ = 0;
        int32_t *moeStageIdDev_ = nullptr;// identity ids for gate/up output
        uint64_t moeStageIdBytes_ = 0;
        // ---- Static resident VRAM expert set (uses the free VRAM above the
        // staged buffers).  Matrix-major per layer: [gates][ups][downs] for
        // experts expertStart_ .. expertStart_+staticExperts_-1.
        uint32_t staticExperts_ = 0;
        uint32_t staticExpertStart_ = 0;
        uint8_t *staticArena_ = nullptr;
        uint64_t staticArenaBytes_ = 0;
        uint8_t *staticGateBase_[kResidentLayers] = {};
        uint8_t *staticUpBase_[kResidentLayers] = {};
        uint8_t *staticDownBase_[kResidentLayers] = {};
        int32_t staticIdxMap_[kResidentLayers][256];
        // Pinned host mirror of every layer's staged slice, filled once at
        // load.  A cudaMemcpyAsync from PAGEABLE memory is not asynchronous
        // (the driver bounces it through a staging buffer and the call
        // serialises: measured 6.98 s for a 17 GB prefill copy against the
        // CPU's 1.8 s, i.e. no overlap).  From pinned memory the copy really
        // does overlap the CPU callback.
        uint8_t *stagePinned_ = nullptr;
        uint64_t stagePinnedBytes_ = 0;
        // Device mirror of the per-rank weights for resident ranks only
        // (write the full router table; the kernel indexes resident ranks).
        float *residentWgt_ = nullptr;
        uint64_t residentWgtBytes_ = 0;
        // True when at least one layer has resident experts (Option D active).
        bool residentActive_ = false;
        // Run the resident experts of layer L (decode fast path: seqLen==1).
        void scheduleResidentExperts(uint32_t L, float *downOut);
        // Run the resident experts of layer L (prefill path: seqLen>1).
        void scheduleResidentExpertsBatch(uint32_t L, float *downOut,
                                          uint32_t seqLen);

        bool allocated_ = false;
        DeviceLayer *layers_ = nullptr;// device-backed descriptors
        void *kvK_ = nullptr;          // [nGpuLayers][maxSeqLen*kHeads*headDim]
        void *kvV_ = nullptr;          // element type = fp32, or fp16 when kvHalf_
        // ---- fp16 KV cache (TINYCODER_KV16, dense arch, default ON 2026-10-01) ----
        // The O(context) decode attention + RoPE/KV-store DRAM traffic dominates
        // long-context decode (20.27 ms of the 24.99 ms layer loop at pp1024).
        // Storing K/V as fp16 halves that traffic.  Only the dense qwen2 path
        // (architecture == 0) uses it; qwen35 keeps fp32 (its GDN/full-attention
        // kernels index kvK_/kvV_ as float*).
        bool kvHalf_ = false;
        // Decode-only int8 KV (TINYCODER_KV8): F32 KV is kept for prefill; on
        // the first decode token it is converted to an int8 pool + per-head
        // scales, and decode reads the int8 pool.
        bool kv8_ = false;
        /// The int8 pool is the STORE: prefill quantizes into it and no f32 K/V
        /// buffer exists (TINYCODER_KV8 is decode-only and keeps f32 for
        /// prefill).  Set from ModelGeometry::kvStoreI8 at upload.
        bool kvStoreI8_ = false;
        // Rows present in the int8 pool, PER KV SLOT (kvSlots_ entries).
        //
        // This used to be a single bool ("kv8Ready_"), but the rebuild it
        // guards runs inside the per-layer loop, so the flag was set by the
        // first full-attention layer and every later layer skipped its own
        // rebuild.  Those layers then attended rows left over from whatever
        // generation ran before (or zeros), i.e. the model read a different
        // conversation than the prompt it was given.  A per-slot row count
        // keeps "rows 0..kv8Rows_[slot]-1 of the int8 pool match the f32
        // cache" true for every layer independently; see the rebuild in
        // forwardQwen35Prefix().
        std::vector<uint32_t> kv8Rows_;
        void *kvK8_ = nullptr;
        void *kvV8_ = nullptr;
        float *kvK8Scale_ = nullptr;
        float *kvV8Scale_ = nullptr;
        uint64_t kv8LayerStride_ = 0;
        uint64_t kv8ScaleStride_ = 0;
        // ---- KV-cache layer slotting ----
        // Dense architectures allocate ONE KV slot per offloaded layer
        // (kvLayerStride_ = maxSeqLen*kvHeads*headDim*elem, kvSlots_ = nGpu).
        // qwen35/qwen35moe allocate slots ONLY for the FULL-ATTENTION layers:
        // the recurrent gated-delta-net layers (the large majority — 48 of 64
        // on Bonsai-2-27B) never store K/V, so slotting them wasted ~3/4 of the
        // KV VRAM.  Layer L's slot index is floor(L / fullAttentionInterval)
        // (the full-attention layers occur at L ≡ interval-1 (mod interval)),
        // assigned in layer order; kvSlots_ is that count.  All KV indexing
        // goes through kvLayerOffset() so the allocation and every use site
        // stay in lockstep.
        uint64_t kvLayerStride_ = 0;// bytes per KV slot (K or V), 0 = not allocated
        uint32_t kvSlots_ = 0;      // number of KV slots actually allocated
        uint64_t kvLayerOffset(uint32_t L) const {
            uint32_t slot = L;
            if ((geom_.architecture == 1u || geom_.architecture == 2u) &&
                geom_.fullAttentionInterval > 0u) {
                slot = L / geom_.fullAttentionInterval;
            }
            return static_cast<uint64_t>(slot) * kvLayerStride_;
        }
        // When true the [seqCap][vocab] logits scratch could not fit and was
        // allocated for ONE token instead; the LM head then writes only the
        // last token's logits into s.logits (computeAllLogits is never
        // requested by the generation path, so this only affects the rare
        // full-set request, which falls back to a per-token loop there).
        bool logitsCapOneRow_ = false;
        // Qwen35 recurrent-state buffers: per GPU layer, conv state
        // [(convKernel-1) * convChannels] and gdn state [nVHeads*headV*headV]
        // (fp32; persistent across tokens, reset on clearKVCache).
        float *q35ConvState_ = nullptr;
        float *q35GdnState_ = nullptr;
        // Snapshot copies for speculative rollback (allocated lazily on the
        // first save so a run that never speculates pays no extra VRAM).
        float *q35ConvSnap_ = nullptr;
        float *q35GdnSnap_ = nullptr;
        size_t q35ConvBytes_ = 0;
        size_t q35GdnBytes_ = 0;
        // MRoPE cache [maxSeqLen][ropeDimensionCount/2] (qwen35 only; uploaded
        // from the CPU-side table so the GPU kernels need not recompute cos/sin).
        float *mropeCos_ = nullptr;
        float *mropeSin_ = nullptr;
        float *finalNorm_ = nullptr;// device [hidden]
        float *embedQ_ = nullptr;   // raw quantized token-embedding bytes
        float *lmHeadQ_ = nullptr;  // raw quantized separate LM head (nullable)
        float *ropeCos_ = nullptr;  // [maxSeqLen][headDim/2]
        float *ropeSin_ = nullptr;
        // Reusable FP16 dequant scratch for the prefill GEMM path.  Sized to the
        // LARGEST single weight matrix (one layer's largest matrix, streamed
        // per-layer), so 7B+ models fit in VRAM without ~14 GB of persistent
        // FP16 twins.
        void *wF16_ = nullptr;
        void *pipeBuf_[3] = {nullptr, nullptr, nullptr};
        uint64_t pipeBufBytes_[3] = {0, 0, 0};
        cudaEvent_t pipeEv_[3] = {nullptr, nullptr, nullptr};
        cudaEvent_t pipeDone_[3] = {nullptr, nullptr, nullptr};

        void *qkvCatOut_ = nullptr;
        uint64_t qkvCatOutBytes_ = 0;

        void *cublasX16_ = nullptr;
        uint64_t cublasX16Bytes_ = 0;
        uint64_t wF16Bytes_ = 0;
        const void *wF16SrcQ_ = nullptr;// matrix source whose dequant is in wF16_
        // Persistent per-matrix FP16 prefill twins (2026-09-29): when the VRAM
        // budget at upload allows (see upload()'s twinBytesRemaining_), each
        // uploaded matrix gets a one-time kDequantF16 twin (same kernel, same
        // bytes, bit-identical GEMM input).  dequantMatrixF16() then returns
        // the twin directly and the per-layer streaming dequant (+ its ~4x
        // DRAM traffic) is skipped during prefill.  Default ON for models that
        // fit; TINYCODER_PREFILL_TWINS=0 disables (streaming path).
        bool twinEnabled_ = false;
        uint64_t twinBytesRemaining_ = 0;
        uint64_t twinBytesAlloc_ = 0;
        uint32_t twinMatrices_ = 0;
        // Matrices not twinned because their projection runs int8.
        uint32_t twinSkippedInt8_ = 0;
        // Reusable Q8_K activation scratch for the decode GEMV of the IQ2_S /
        // IQ3_XXS / IQ3_S matrices AND the Q8_0 x Q8_32 integer GEMV
        // (kQuantizeQ8_0x32/kQGemvQ8_0xQ8K — bit-exact with the CPU's
        // matMulVecBatchQ8_0_Q8K_AVX2; the Q8_0 kernel reuses the same
        // caller-passed scratch, sized blocksPerRow * kQ8K_STRIDE which amply
        // covers its 64 B/block (kQ8_0x32_STRIDE) layout).  Grown on demand to
        // the largest blocksPerRow.
        // ---- CPU-orchestrated GPU path: resident matrix cache + scratch ----
        struct StreamCacheEntry {
            void *dev = nullptr;
            uint64_t bytes = 0;
            uint64_t lastUse = 0;
            // Uploaded-slice bitset for a whole-matrix resident expert buffer
            // (empty for ordinary whole-matrix entries).
            std::vector<uint64_t> valid;
        };
        std::unordered_map<uint64_t, StreamCacheEntry> streamCache_;
        uint64_t streamCacheBytes_ = 0;
        uint64_t streamCacheBudget_ = 0;
        uint64_t streamClock_ = 0;
        // Resident-weight cache helpers: one key scheme for whole matrices and
        // their row slices (so the decode path can cache MoE expert slices in
        // the same map as the prefill dense matrices), and a budget default
        // derived from the card's free VRAM (7 GiB cap on small cards, the
        // free VRAM minus headroom on >= 24 GiB cards).
        static uint64_t streamCacheKey(const uint8_t *hostW, uint32_t ggmlType,
                                       uint32_t rowStart, uint32_t rows,
                                       uint32_t cols);
        void ensureStreamCacheBudget();
        void *streamW_ = nullptr;
        uint64_t streamWCap_ = 0;
        void *streamX_ = nullptr;
        uint64_t streamXCap_ = 0;
        void *streamO_ = nullptr;
        uint64_t streamOCap_ = 0;
        // Pinned staging: a pageable H2D copy of the expert slices runs at
        // ~2.5 GB/s and was the decode bottleneck (640 MB/token); pinned
        // memory reaches the bus limit.
        void *streamPinW_ = nullptr;
        uint64_t streamPinWCap_ = 0;
        void *streamPinX_ = nullptr;
        uint64_t streamPinXCap_ = 0;
        float *streamPinO_ = nullptr;
        uint64_t streamPinOCap_ = 0;
        // The pinned weight/activation staging above is overwritten on the
        // host by the next streamed gemmGrouped call; this event fences the
        // in-flight H2D read before that reuse (a streamed call used to race
        // when the resident budget was too small to hold every dense matrix).
        cudaEvent_t streamPinEvt_ = nullptr;
        bool streamPinBusy_ = false;
        // Expert-indexed gathered GEMV scratch: device expert-id table and
        // Q8_1 activation buffer (the full-matrix fast path of gemvGathered).
        int *streamRowIdxDev_ = nullptr;
        uint64_t streamRowIdxCap_ = 0;
        int *streamRowIdxPin_ = nullptr;
        uint64_t streamRowIdxPinCap_ = 0;
        void *streamQ81_ = nullptr;
        uint64_t streamQ81Cap_ = 0;
        // Fused qwen4exp decode MoE scratch (gate/up/act/down/acc buffers and
        // expert-weight staging).
        float *streamMoeWgtDev_ = nullptr;
        uint64_t streamMoeWgtCap_ = 0;
        float *streamMoeWgtPin_ = nullptr;
        uint64_t streamMoeWgtPinCap_ = 0;
        float *q4DecGate_ = nullptr;
        uint64_t q4DecGateCap_ = 0;
        float *q4DecUp_ = nullptr;
        uint64_t q4DecUpCap_ = 0;
        float *q4DecAct_ = nullptr;
        uint64_t q4DecActCap_ = 0;
        float *q4DecDown_ = nullptr;
        uint64_t q4DecDownCap_ = 0;
        float *q4DecAcc_ = nullptr;
        uint64_t q4DecAccCap_ = 0;
        float *q4DecAccPin_ = nullptr;
        uint64_t q4DecAccPinCap_ = 0;
        // Batched grouped-GEMM (qwen4exp layer-major prefill MoE) Q8_K scratch.
        uint8_t *q8kBatch_ = nullptr;
        uint64_t q8kBatchBytes_ = 0;
        // qwen4exp fused batched-MoE device path: pinned and device staging
        // slots so H2D of expert e+1 (on moeCopyStream_) overlaps expert e's
        // kernels (on g_stream); activation scratch and the device accumulator
        // stay on g_stream; pinned download mirror for the end of the layer.
        // Eight slots let the host run several experts ahead of the GPU
        // instead of stalling on the copy event every second expert.
        static constexpr uint32_t kQwen4MoeSlots = 8;
        void *moePin_[kQwen4MoeSlots] = {};
        uint64_t moePinCap_[kQwen4MoeSlots] = {};
        void *moeStageDev_[kQwen4MoeSlots] = {};
        uint64_t moeStageDevCap_[kQwen4MoeSlots] = {};
        cudaStream_t moeCopyStream_ = nullptr;
        cudaEvent_t moeCopyDoneEvt_[kQwen4MoeSlots] = {};
        bool moeCopyDoneRec_[kQwen4MoeSlots] = {};
        cudaEvent_t moeKernelDoneEvt_[kQwen4MoeSlots] = {};
        bool moeKernelDoneRec_[kQwen4MoeSlots] = {};
        void *moeActDev_ = nullptr;
        uint64_t moeActDevCap_ = 0;
        void *moeAccDev_ = nullptr;
        uint64_t moeAccDevCap_ = 0;
        float *moeAccPin_ = nullptr;
        uint64_t moeAccPinCap_ = 0;
        uint32_t moeSlot_ = 0;
        uint32_t moeAccTok_ = 0;
        uint32_t moeAccH_ = 0;
        // qwen4exp grouped-MoE path: per-layer routing arrays, identity ids and
        // the expert-sorted gate/up/activation/down outputs.  q4gRoutePin_ is
        // fenced by q4gRouteEvt_ so the next layer cannot overwrite a routing
        // upload that is still in flight.
        int32_t *q4gTokDev_ = nullptr;
        uint64_t q4gTokCap_ = 0;
        int32_t *q4gDstDev_ = nullptr;
        uint64_t q4gDstCap_ = 0;
        int32_t *q4gBoundsDev_ = nullptr;
        uint64_t q4gBoundsCap_ = 0;
        float *q4gWgtDev_ = nullptr;
        uint64_t q4gWgtCap_ = 0;
        int32_t *q4gIdDev_ = nullptr;
        uint64_t q4gIdCap_ = 0;
        uint64_t q4gIdInitialized_ = 0;
        void *q4gRoutePin_ = nullptr;
        uint64_t q4gRoutePinCap_ = 0;
        cudaEvent_t q4gRouteEvt_ = nullptr;
        bool q4gRouteBusy_ = false;
        float *q4gGuA_ = nullptr;
        uint64_t q4gGuACap_ = 0;
        float *q4gGuB_ = nullptr;
        uint64_t q4gGuBCap_ = 0;
        float *q4gAct_ = nullptr;
        uint64_t q4gActCap_ = 0;
        float *q4gDown_ = nullptr;
        uint64_t q4gDownCap_ = 0;
        int32_t *q4gTailOffDev_ = nullptr;
        uint64_t q4gTailOffCap_ = 0;
        int32_t *q4gTailListDev_ = nullptr;
        uint64_t q4gTailListCap_ = 0;
        // qwen4exp batched-prefill device front: device-resident residual
        // streams, the hc_mix intermediates and the hc_combine scratch, plus
        // pinned staging for the only remaining host traffic.
        uint32_t q4FrontTok_ = 0;
        uint32_t q4FrontHc_ = 0;
        uint32_t q4FrontH_ = 0;
        uint32_t q4FrontHcLR_ = 0;
        float *q4ResDev_ = nullptr;
        float *q4XnDev_ = nullptr;
        float *q4LoInjDev_ = nullptr;
        uint64_t q4LoInjCapF_ = 0;
        float *q4LoDev_ = nullptr;
        float *q4GateDev_ = nullptr;
        float *q4MixDev_ = nullptr;
        float *q4InjectDev_ = nullptr;
        float *q4BlockDev_ = nullptr;
        float *q4NormDev_ = nullptr;
        void *q4StreamW_ = nullptr;
        uint64_t q4StreamWCap_ = 0;
        std::unordered_map<uint64_t, void *> q4PadW_;
        std::unordered_map<uint64_t, void *> q4NormW_;
        float *q4PinRes_ = nullptr;
        uint64_t q4PinResCap_ = 0;
        float *q4PinMix_ = nullptr;
        uint64_t q4PinMixCap_ = 0;
        float *q4PinInj_ = nullptr;
        uint64_t q4PinInjCap_ = 0;
        float *q4PinBlock_ = nullptr;
        uint64_t q4PinBlockCap_ = 0;
        float *q4PinNorm_ = nullptr;
        uint64_t q4PinNormCap_ = 0;
        // qwen4exp batched-prefill GPU GDN recurrence workspace: one pinned
        // input staging buffer and one pinned output mirror (gated output +
        // updated state), plus the device workspace holding the staged inputs,
        // the recurrence output and the gated output.
        float *q4GdnPinIn_ = nullptr;
        uint64_t q4GdnPinInCap_ = 0;
        float *q4GdnPinOut_ = nullptr;
        uint64_t q4GdnPinOutCap_ = 0;
        float *q4GdnDev_ = nullptr;
        uint64_t q4GdnDevCap_ = 0;
        // qwen4exp device-resident GDN front: qkv_gate output, one arena for
        // the conv/norm/recurrence/gated buffers, and the small pinned
        // input/output staging (beta/decay/conv history/norm/state).
        void *q4QkvDev_ = nullptr;
        uint64_t q4QkvDevCap_ = 0;
        void *q4GdnFrontDev_ = nullptr;
        uint64_t q4GdnFrontCap_ = 0;
        void *q4GdnFrontPinIn_ = nullptr;
        uint64_t q4GdnFrontPinInCap_ = 0;
        void *q4GdnFrontPinOut_ = nullptr;
        uint64_t q4GdnFrontPinOutCap_ = 0;
        std::unordered_map<uint64_t, void *> q4ConvW_;
        // Shared-expert device down output + sg upload for the fused
        // accumulator path.
        float *q4ShexpDev_ = nullptr;
        uint64_t q4ShexpDevCap_ = 0;
        float *q4ShexpSgDev_ = nullptr;
        uint64_t q4ShexpSgCap_ = 0;
        float *q4ShexpPin_ = nullptr;
        uint64_t q4ShexpPinCap_ = 0;

        uint8_t *q8k_ = nullptr;
        uint64_t q8kBytes_ = 0;
        // Batched-prefill Q8_K scratch for the dense-qwen35 GEMM
        // (launchQGemm / kQGemmKxQ8K): [seqLen][blocksPerRow] Q8_K blocks, so
        // one quantize covers the whole prompt and every weight block is read
        // once per 4-token group instead of once per token.  Separate from q8k_
        // (which is single-token-sized and reused mid-layer).  Grown on demand;
        // freed in destroy().
        uint8_t *q8kPrefill_ = nullptr;
        uint64_t q8kPrefillBytes_ = 0;
        // Pinned host staging for the logits D2H (2026-10-10): the caller's
        // logits buffer is pageable, so a direct async D2H runs through the
        // driver's slow staged path (~4 GB/s measured).  Device -> pinned
        // (~20 GB/s) + host memcpy is ~2x faster.  Grown on demand; freed in
        // destroy().
        float *lmPinned_ = nullptr;
        uint64_t lmPinnedFloats_ = 0;
        // Dedicated Q8_32-quantized activation scratch for the DECODE MoE
        // expert fast path: holds Q8(s.norm) for the WHOLE per-layer rank loop
        // (all 8 ranks' gate/up pre-GEMVs read it).  The general q8k_ cannot
        // be used for this: the per-rank down path RE-quantizes s.moeGateUp
        // into q8k_, which would clobber the norm's quantized copy while ranks
        // r+1..7 still need it — measured correctness regression 2026-09-13
        // (ranks 1-7 computed gate/up against rank 0's silu -> garbage MoE
        // output -> random per-token expert routing -> cache misses 180->236,
        // moeBlockMs 236.7->264.1 ms/token).  Sized (H/32)*kQ8_0x32_STRIDE
        // (~4 KB for Ornith H=2048), grown on demand.
        uint8_t *q8kN_ = nullptr;
        uint64_t q8kNBytes_ = 0;
        // Batched-decode MoE scratch (2026-09-14): the per-rank DOWN-activation
        // Q8_32 scratch (moeQ8kDownP_, [expertUsed][dBlocks*kQ8_0x32_STRIDE])
        // and the per-rank cache-base pointer table (moeRankWq_, [3*expertUsed]
        // void*: slot base of the gate / up / down slice per rank) consumed by
        // kQGemvQ8_0xQ8K_BatchGU / kQuantizeQ8_0x32_Batch /
        // kQGemvQ8_0xQ8K_BatchDown.  Allocated on the first batched decode,
        // freed at destroy().
        uint8_t *moeQ8kDownP_ = nullptr;
        uint64_t moeQ8kDownPBytes_ = 0;
        uint8_t *moeRankWq_ = nullptr;
        uint64_t moeRankWqBytes_ = 0;
        ModelGeometry geom_{};
        DeviceScratch scratch_{};
        uint32_t embedType_ = 0;
        uint32_t embedRowBytes_ = 0;
        uint32_t lmHeadType_ = 0;
        uint32_t lmHeadRowBytes_ = 0;
        // ---- Prism Hadamard fold device state (Ternary-Bonsai PQ2_0) ----
        // prismFold_ is set from ModelGeometry.prismFold; when set, gemvFolded()
        // transforms the activation before every folded PQ2_0 projection and
        // the embedding kernel restores the latent token-embedding rows.
        uint32_t prismBlock_ = 1024;
        bool prismGdnVGrouped_ = false;
        /// Native 28-byte PTQ1_0 weights on device (no load-time transcode).
        bool prismNativePTQ1_ = false;
        uint32_t prismHeadV_ = 0;   // dInner / nVHeads
        uint32_t prismNk_ = 0;      // nKHeads
        uint32_t prismRep_ = 0;     // nVHeads / nKHeads
        float *signs5120_ = nullptr;// device per-feature signs
        float *signs6144_ = nullptr;
        float *signs17408_ = nullptr;
        uint32_t nSigns5120_ = 0;
        uint32_t nSigns6144_ = 0;
        uint32_t nSigns17408_ = 0;
        // Device scratch for the folded activation H S P x (preallocated in
        // uploadWithPrism to the widest folded projection so no cudaMalloc
        // happens during forward / CUDA-graph capture).
        float *prismFoldBuf_ = nullptr;
        uint64_t prismFoldBufBytes_ = 0;
        // q8_1 activation scratch for the dp4a PQ2_0 decode GEMV (see
        // kPrismFoldToQ8 / kQGemvPQ2_0Q8T): the folded activation quantised to
        // int8[widest] with a float scale per 32 columns.  Same lifetime and
        // sizing rule as prismFoldBuf_ (allocated in uploadWithPrism, never
        // during forward).  Consumed immediately by the GEMV on the same
        // stream, so one buffer per model is enough.
        int8_t *prismXq_ = nullptr;
        // Piece-major natural-order copy of the same q8 bytes for the native
        // PTQ1_0 GEMV (group g, piece i, lane l at g*4096 + i*512 + l*16).
        int8_t *prismXqT_ = nullptr;
        // Bumped once per layer by the qwen35 decode loop; the fold+quantize
        // reuse cache in the projection path is keyed on it.
        uint32_t foldEpoch_ = 0;
        // Native PTQ1_0 decode: activation words shared by the producer kernel
        // (norm+fold+quantize) and the projection GEMV, plus the cache key that
        // says which activation they hold.
        int32_t *ptq1Words_ = nullptr;
        size_t ptq1WordBytes_ = 0;
        const float *foldCacheSrc_ = nullptr;
        uint32_t foldCacheCols_ = 0;
        uint32_t foldCacheEpoch_ = 0xFFFFFFFFu;
        bool foldCachePerm_ = false;
        bool foldCacheSilu_ = false;
        uint64_t prismXqTBytes_ = 0;
        float *prismXd_ = nullptr;
        uint64_t prismXqBytes_ = 0;
        // Host mirror of the MoE router's top-k expert selection (qwen35moe).
        // The per-expert GEMVs need the SELECTED expert ids per token; the GPU
        // router kernel writes moeIdx on the device, so the driver copies the
        // tiny [seqLen*expertUsed] int32 block back each layer (expertUsed <= 8
        // => <= 32 ints for a typical prefill).  Reused across layers (grows on
        // demand, never shrinks).
        std::vector<int32_t> moeIdxHost_;
        // NO LONGER USED by the hybrid: since the router runs on the CPU (fp32
        // ffnGateInpMoe @ norm, reference math), no raw logits cross the PCIe
        // bus.  This mirror is retired; only moeIdxHost_/moeWgtHost_ remain for
        // the FULL-GPU path's top-k selection D2H.
        std::vector<float> moeLogitsHost_;
        // Host mirror of the per-(token, rank) renormalized routing weights
        // (qwen35moe). The per-token MoE fallback needs the token's OWN weight
        // for the kAddScaled1 scaling; the same cudaMemcpyAsync that fills
        // moeIdxHost_ copies these bytes so the fallback never reads a device
        // pointer on the host (that would be undefined behavior). NOTE:
        // moeWgtHost_ itself is declared in the PUBLIC Option-D block.
        // Ping-pong: while the CPU computes layer L's experts into buffer A,
        // the GPU's g_stream2 copy engine streams layer L+1's norm into buffer
        // B, so the per-layer handoff needs no hard stream sync beyond the
        // ping-pong event pair. Grown on demand, reused across layers, freed
        // via the normal member lifetime.
        std::vector<std::vector<float>> moeNormHost_;  // [2][seqLen*H]
        std::vector<std::vector<float>> moeFfnOutHost_;// [2][seqLen*H]
        // Handoff event RINGS (created lazily on first hybrid forward), indexed
        // by layer modulo the ring size.  A ring (NOT a re-used ping-pong pair)
        // is REQUIRED: cudaEventRecord re-targets an event, so re-recording
        // `eNormReady[buf]` at layer L+2 while layer L's cudaStreamWaitEvent is
        // still pending on g_stream2 would silently re-point that wait at the
        // L+2 record — and by then s.norm was overwritten by layers L+1/L+2,
        // feeding the CPU callback garbage (non-deterministic batch output).
        // Ring size 16 covers the worst plausible in-flight depth (g_stream2 is
        // only as fast as its µs-scale copies while g_stream hammers 40 layers
        // of attention): a wait for index k is always enqueued before any
        // record of k + 16.
        // eNormReady[k]: g_stream finished the post-attn RMSNorm (s.norm) of
        //   layer k -> g_stream2 waits on it before its single D2H (norm).
        // eCpuDone[k]: CPU finished layer k's experts; g_stream2 recorded it
        //   AFTER the routed H2D -> g_stream waits on it before kAddScaled.
        static constexpr uint32_t kMoeEventRing = 16;
        cudaEvent_t eNormReady[kMoeEventRing] = {};
        cudaEvent_t eCpuDone[kMoeEventRing] = {};
        // Double-buffer flip state (0/1) for the norm/out host mirrors.
        uint32_t moeBufFlip_ = 0;
        // cudaHostRegister (pinned) ranges for the moeNormHost_ D2H mirrors
        // (2026-09-14: a pageable async-D2H is synchronous and serializes the
        // per-layer handoff).  Tracked so a grow or destroy can
        // cudaHostUnregister the OLD range BEFORE the vector reallocates /
        // frees it (unregistering a freed pointer is UB, and re-registering a
        // moved range leaves a stale mapping).  [2] mirrors the two
        // double-buffer slots; nullptr = that slot is not pinned.
        void *moeNormPinned_[2] = {nullptr, nullptr};
        // Native EXL3 buffers uploaded by the fused path (trellis + signs).
        // Owned here so destroy() can release them and the merged freeMat()
        // loops skip their device pointers.
        struct Exl3OwnedBuffer {
            void *trellis = nullptr;
            void *suh = nullptr;
            void *svh = nullptr;
            // False when the fused linear aliases another owner's device
            // memory (uploadFusedLinearDevice): destroy() must then only
            // unregister it, never cudaFree it.
            bool ownsBuffers = true;
        };
        std::vector<Exl3OwnedBuffer> exl3Owned_;

        // Optional CPU-expert callback (see setMoeCpuFn).  Null = full-GPU MoE
        // (all expert matrices uploaded).
        MoeCpuFn moeCpuFn_;
        MoeStageFn moeStageFn_;
        size_t kvPos_ = 0;
        /// Set when a forward was refused because kvPos_ + seqLen would exceed
        /// maxSeqLen; cleared on upload and by clearKVCache().
        bool contextFull_ = false;
        bool scratchAlloc_ = false;

        // ---- CUDA-graph decode acceleration (TINYCODER_GPU_GRAPH=1) ---- The
        // decode path (seqLen==1) launches ~15 tiny kernels per layer x 28
        // layers + LM head + H2D/D2H ~ every token. Captured graphs freeze
        // kernel arguments, so all position-dependent values (RoPE cos/sin
        // index, KV cache write offset, attention causal end) must be read from
        // DEVICE memory at kernel time: * s.tokens        -- updated via
        // cudaMemcpyAsync before replay * graphPos_       -- a device uint32
        // holding pos, updated via cudaMemcpyAsync before replay; kernels read
        // it through the graph-frozen pointer. The kernels kRoPEQ /
        // kStoreKVRope / kWarpAttention already accept `pos` as a plain value;
        // the graph variants below take a const uint32_t* instead. q8k_ /
        // scratch are pre-allocated and stable, so no cudaMalloc can occur
        // during replay (which would invalidate a captured graph).
        uint32_t *graphPos_ = nullptr;// device uint32 (updated per replay)
        uint32_t graphPosHost_ = 0;   // stable host staging for the async H2D
        void *graphExec_ = nullptr;   // cudaGraphExec_t (opaque; CUDA-free header)
        void *graph_ = nullptr;       // cudaGraph_t (opaque; CUDA-free header)
        bool graphBuilt_ = false;     // graphExec_ is valid for this model+geom
        // Capture the decode (seqLen==1) forward into a CUDA graph.
        // Falls back to the regular path on any capture error; the graph is
        // rebuilt automatically if the geometry (rows/blocks) changes (model
        // reload).  TINYCODER_GPU_GRAPH=0 disables it for the dense
        // qwen2/gemma-style path (architecture == 0); the qwen35 dense-hybrid
        // path records its own graph in GPUComputeMoE.cu
        // (replayQwen35DecodeGraph), gated by TINYCODER_Q35_GRAPH.  Both are
        // default ON and require full offload and !computeAllLogits.
        // Set while the decode forward is being RECORDED into graphExec_ (the
        // eager body runs once to record; during recording the body skips the
        // host cudaStreamSynchronize error-check points and uses the
        // kRoPEQPos/kStoreKVRopePos/kWarpAttentionPos variants).
        bool graphCaptureActive_ = false;
        // Set if a capture attempt failed: subsequent decode forwards go eager.
        bool graphCaptureFailed_ = false;
        // Pre-allocate the Graph-time decode buffers (q8k_ etc.) before the
        // first capture so no cudaMalloc happens during recording.
        bool ensureGraphScratch();
        // Instantiates graphExec_ from the current graph_ and cleans graph_.
        bool instantiateGraph();
        // Capture the decode (seqLen==1) forward into a CUDA graph.
        // Falls back to the regular path on any capture error; the graph is
        // rebuilt automatically if the geometry (rows/blocks) changes (model
        // reload).  TINYCODER_GPU_GRAPH=0 disables it for the dense
        // qwen2/gemma-style path (architecture == 0); the qwen35 dense-hybrid
        // path records its own graph in GPUComputeMoE.cu
        // (replayQwen35DecodeGraph), gated by TINYCODER_Q35_GRAPH.  Both are
        // default ON and require full offload and !computeAllLogits.  pos is the token's position; it is written to
        // graphPos_ (blocking H2D) BEFORE cudaStreamBeginCapture so the
        // recorded kernels see the right value at first launch.
        bool captureDecodeGraph(uint32_t pos);
        /// @brief Replay the captured dense-qwen35 decode graph (refreshes the
        ///        token + position device scalars, launches, copies logits).
        bool replayQwen35DecodeGraph(const std::vector<int32_t> &tokens,
                                     float *logitsOut, std::string &errMsg);
        // Replay the captured decode graph (which contains kernels only --
        // no memcpys / position values): the caller has already H2D'd the
        // tokens into s.tokens; this updates the graphPos_ device scalar,
        // cudaGraphLaunch, syncs, then D2H's the logits from scratch_.logits
        // into the caller's buffer.
        bool replayDecodeGraph(uint32_t pos, float *logitsOut,
                               std::string &errMsg);
        // Destroy the captured decode graph + capture state WITHOUT freeing
        // graphPos_ (which is scratch-independent and survives rebuilds).
        // A captured graph freezes the ADDRESSES of every kernel argument
        // (scratch buffers, KV cache, weights), so it MUST be torn down
        // whenever those addresses can change: scratch reallocation in
        // ensureScratch() is the one vector (replaying a graph over freed
        // scratch is an illegal memory access).  The next eligible decode
        // recaptures automatically (graphBuilt_/graphCaptureFailed_ reset).
        void destroyGraph();

        // ---- Split-KV decode attention (TINYCODER_ATTN_SPLIT) ----
        // The eager decode attention launches ONE warp per (token, q-head):
        // at batch==1 that is nHeads (=12) warps for the whole 68-SM GPU, each
        // scanning the full cachePos range, so decode attention is latency- not
        // bandwidth-bound and costs a hard O(context) wall (measured 0.76 ms @
        // pp16 -> 20.27 ms @ pp1024 over 28 layers = 81% of the layer loop at
        // 1K context, while the GEMVs stay flat at ~3.6 ms).  The split path
        // tiles the KV range into attnChunk_-sized windows and launches
        // nHeads*attnChunks_ warps, folding each window into a flash-attention
        // (m,l,acc) partial that a combine kernel merges.  Same online softmax
        // math, different reduction grouping; top-k logit identity preserved.
        // Device-resident, pointer-stable across CUDA-graph capture.
        //   partAcc: [seqLen][nHeads][attnChunks_][hd]      (hd = NV*32)
        //   partM/L: [seqLen][nHeads][attnChunks_]
        // TINYCODER_ATTN_SPLIT=0 disables; TINYCODER_ATTN_SPLIT_CHUNK overrides
        // the default 16-row window.
        //
        // CHUNK-SIZE DEFAULT (2026-10-10, measured, ADOPTED): 64 -> 16. At the
        // the reference benchmark pp512 protocol the 12 q-heads x 8 chunks of
        // the old 64-row window were only 96 warps on 68 SMs (~1.4 warps/SM),
        // leaving the attention latency-bound: kv/attn/rope grew 1.34 -> 1.57
        // ms/token from pp16 to pp1024 while every GEMV stayed flat. Sweeping
        // the window (pp512/tg32, reps 3): 128 -> 130.8, 64 -> 153.9, 32 ->
        // 168.1, 16 -> 173.1, 12 -> 172.6, 8 -> 170.5, 4 -> 159.4, 2 -> 128.1,
        // 1 -> 92.3 tok/s. 16 rows is the peak (peak warp count 12x32 = 384
        // warps = 5.6/SM) and wins UNIFORMLY over every context length measured
        // (tok/s, reps 3): pp16 171.7 -> 175.6, pp128 155.7 -> 174.7, pp512
        // 154.4 -> 173.1, pp1024 153.2 -> 170.9 -- i.e. Combine-kernel overhead
        // dominates below 16 rows (each extra chunk is another nHeads-wide
        // combine pass).
        float *attnPartialAcc_ = nullptr;
        float *attnPartialM_ = nullptr;
        float *attnPartialL_ = nullptr;
        uint32_t attnChunk_ = 16;// KV rows per split window (chunk size)
        uint32_t attnChunks_ = 0;// ceil(maxSeqLen / attnChunk_)

        bool ensureScratch(uint32_t seqLen, std::string &errMsg);
        void destroyScratch();
        void destroy();
        /// @brief Upload the MRoPE (multi-section RoPE) cos/sin cache used by the
        /// qwen35 full-attention layers. Mirrors Model::applyMRoPE's theta_scale.
        bool uploadMRoPECache(std::string &errMsg);
        /// @brief Dequantize ONE weight matrix (m.q, quantized blocks) into the
        /// reusable per-layer FP16 scratch (wF16_), growing it as needed.
        /// @param m Device-layout matrix descriptor
        /// @param outBuf Receives the (cached) fp16 scratch pointer.
        /// @brief Q8_0 prefill: dequantize the matrix to F16 and run a
        /// cuBLAS tensor-core GEMM for batch prefill.
        // Batched EXL3 prefill: decode the trellis to F16 ONCE per matrix and
        // run the fp16 tensor-core GEMM (the fused GEMV path is per-token, so a
        // 512-token prefill streams the trellis 512 times).
        // `siluMul`: optional second fp32 [seqLen][k] buffer; when non-null the
        // input Hadamard applies silu(x)*siluMul as it reads x (fused FFN
        // activation, bit-identical to a preceding kSiluMul).  Returns false
        // -- without touching anything -- if the fused route is unavailable.
        bool gemmExl3Batch(const DeviceMatrix &m, const float *x, float *y,
                           uint32_t seqLen, std::string &errMsg,
                           const float *siluMul = nullptr);
        void *exl3F16_ = nullptr;
        uint64_t exl3F16Bytes_ = 0;

        bool gemmQ8Cublas(const DeviceMatrix &m, const float *x, float *y,
                          uint32_t seqLen, std::string &errMsg);

        /// @brief Prism PQ2_0 (Bonsai) batched prefill: fold the whole activation
        /// batch into fp16 (signs + blockwise Hadamard, plus the GDN value-head
        /// permutation for ssm_out), expand the packed ternary weights into an
        /// fp16 twin ONCE per matrix (the ternary times an fp16 group scale is
        /// exact in fp16), then one fp16 tensor-core GEMM.  Without this the
        /// prefill takes the per-token GEMV loop and re-reads all 6.85 GB of
        /// packed weights for every prompt token (measured 16.8 pp512 against
        /// the reference runtime's 880 on the same file).
        /// Returns false without touching anything if the shape or a scratch
        /// allocation is unavailable; the caller then falls back to the
        /// validated per-token loop.
        bool gemmPQ2Cublas(const DeviceMatrix &m, const float *x, float *y,
                           uint32_t seqLen, bool gdnPerm, std::string &errMsg);
        void *pq2W16_ = nullptr;
        uint64_t pq2W16Bytes_ = 0;
        void *pq2X16_ = nullptr;
        uint64_t pq2X16Bytes_ = 0;
        /// @brief P1/P2 spike scratch: the packed ternary expanded to the GGML
        /// Q8_0 block layout (4x the packed size) and the folded activation
        /// batch in fp32, consumed by the engine's int8 tensor-core GEMM.
        void *pq2Wq8_ = nullptr;
        uint64_t pq2Wq8Bytes_ = 0;
        float *pq2Xf_ = nullptr;
        uint64_t pq2XfBytes_ = 0;
        /// Fused fold + Q8_1 D4 prefill activation scratch (paddedSeq rows).
        void *pq2Yq_ = nullptr;
        uint64_t pq2YqBytes_ = 0;
        bool ensurePQ2Yq(uint32_t cols, uint32_t seqLen);
        /// @brief Batched PQ2_0 prefill through the int8 tensor-core engine.
        /// Returns false (leaving `y` untouched) when the shape or a scratch
        /// allocation is unavailable, so the caller falls back to the fp16-twin
        /// cuBLAS path.
        /// @param preFolded the caller already folded this activation batch into
        ///        the fp32 scratch (pq2PreFold), so the fold is not repeated.
        bool gemmPQ2Int8(const DeviceMatrix &m, const float *x, float *y,
                         uint32_t seqLen, bool gdnPerm, std::string &errMsg,
                         bool preFolded = false,
                         const float *siluMul = nullptr);

        /// @brief F32 prefill GEMM via cuBLAS (ssm alpha/beta projections).
        bool gemmF32Cublas(const DeviceMatrix &m, const float *x, float *y,
                           uint32_t seqLen, std::string &errMsg);

        bool dequantMatrixF16Into(const DeviceMatrix &m, void *dst,
                                  void *stream, std::string &errMsg);

        bool dequantMatrixF16(const DeviceMatrix &m, void **outBuf,
                              std::string &errMsg);

        /// @brief Apply the Prism forward activation transform x' = H S P x into
        /// the per-thread device scratch (_prismFoldBuf).  No-op (returns x) when
        /// the model is not folded or the width carries no sign vector and no
        /// GDN permutation.  @param cols activation width (= weight cols).
        /// @param gdnPerm true for the ssm_out projection (applies the GDN
        ///        value-head permutation first).
        const float *prismFoldForward(const float *x, uint32_t cols, bool gdnPerm);

        /// @brief q8_1 quantised variant of prismFoldForward: same H S P
        /// transform, written to prismXq_ (int8) + prismXd_ (float per 32
        /// columns) instead of the fp32 scratch.  No-op if the model is not
        /// folded or the width is not a multiple of kPrismBlock-free 128.
        /// @param mul optional per-element multiplier applied as
        ///        silu(x[i])*mul[i] while folding (fuses kSiluMul into the
        ///        ffn_down fold).
        void prismFoldToQ8(const float *x, uint32_t cols, bool gdnPerm,
                           const float *mul = nullptr);

        /// @brief device sign vector matching a width (5120/6144/17408) or null.
        const float *prismSignsFor(uint32_t cols) const {
            if (cols == 5120 && signs5120_ != nullptr) return signs5120_;
            if (cols == 6144 && signs6144_ != nullptr) return signs6144_;
            if (cols == 17408 && signs17408_ != nullptr) return signs17408_;
            return nullptr;
        }
    };

    /// @brief Global GPU enable flag (default ON in CUDA builds; $TINYCODER_GPU=0
    /// disables the offload engine, forcing the CPU path).
    bool gpuEnabled();

    /// @brief Create this thread's CUDA stream and cuBLAS handle on the device
    ///        it has selected with `cudaSetDevice`.
    ///
    /// The stream and handle are `thread_local` (GPUComputeInternal.hpp), so a
    /// thread that never calls this has a null stream.  `GPUModel::upload` and
    /// `GPUModel::forward` refuse that state: a null stream is the legacy
    /// default stream, which silently orders kernels across devices instead of
    /// failing.  Call this once per thread, after its `cudaSetDevice`, before
    /// any GPUModel call.  Returns false when the CUDA runtime cannot be
    /// initialised on this thread.
    bool ensureThreadCuda();

}// namespace tinycoder::gpu

#endif// USE_CUDA
