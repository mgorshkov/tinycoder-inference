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
 * TinyCoder -- qwen4exp GPUModel member declarations
 *
 * This fragment is included inside the GPUModel class definition in
 * GPUCompute.hpp at the qwen4 section boundary, for the 2,000-line rule.  It
 * must remain a sequence of member declarations, with no namespace or access
 * specifier of its own.
 */
/// @brief True if allocating `bytes` more of per-slice expert cache leaves the
///        1 GiB device headroom.  Once the cap is reached the decode stops
///        adding slice entries and streams the misses instead of risking OOM.
bool qwen4SliceCacheHasRoom(uint64_t bytes);

/// @brief Whether the stream cache is allowed to hold whole expert matrices
///        (false below the low-budget policy line, where the decode uses
///        per-slice entries and packs the selected slices).  Graph capture
///        uses this to avoid freezing whole-expert pointers that the first
///        low-budget decode may evict.
bool qwen4WholeExpertCacheEnabled();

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
                    float *hostOut, std::string &errMsg,
                    const float *devX = nullptr,
                    float *devOut = nullptr,
                    const int32_t *devExpertIds = nullptr,
                    const float *devExpertWeights = nullptr);

/// @brief Device-input/device-output qwen4exp decode MoE: the activation,
/// selected ids/weights and accumulated output are already on the
/// device.  Requires the routed expert slices to be resident (the
/// batched prefill warms the same cache entries) and the accumulator to
/// have been reset with qwen4MoeAccReset(1, hidden, ...).
/// @brief Take (and reset) the accumulated GSM-front GPU milliseconds.
double qwen4GdnFrontGpuMsTake() {
    const double v = qwen4GdnFrontGpuMs_;
    qwen4GdnFrontGpuMs_ = 0.0;
    return v;
}
/// @brief Take (and reset) the accumulated attention GPU milliseconds.
double qwen4AttnGpuMsTake() {
    const double v = qwen4AttnGpuMs_;
    qwen4AttnGpuMs_ = 0.0;
    return v;
}
/// @brief Take (and reset) the dense GEMV GPU milliseconds.
double qwen4GemvGpuMsTake() {
    const double v = qwen4GemvGpuMs_;
    qwen4GemvGpuMs_ = 0.0;
    return v;
}
/// @brief Take (and reset) the shared-expert GEMV GPU milliseconds.
double qwen4GemvMultiGpuMsTake() {
    const double v = qwen4GemvMultiGpuMs_;
    qwen4GemvMultiGpuMs_ = 0.0;
    return v;
}
/// @brief Take (and reset) the hcMix GPU milliseconds.
double qwen4HcMixGpuMsTake() {
    const double v = qwen4HcMixGpuMs_;
    qwen4HcMixGpuMs_ = 0.0;
    return v;
}
/// @brief Take (and reset) the whole-token-layer-loop GPU milliseconds.
double qwen4TokenGpuMsTake() {
    const double v = qwen4TokenGpuMs_;
    qwen4TokenGpuMs_ = 0.0;
    return v;
}
/// @brief Start/end the whole-token GPU timing scope.
void qwen4TokenGpuBegin();
void qwen4TokenGpuEnd();
/// @brief Take (and reset) the GDN beta/decay GPU milliseconds.
double qwen4GdnBetaGpuMsTake() {
    const double v = qwen4GdnBetaGpuMs_;
    qwen4GdnBetaGpuMs_ = 0.0;
    return v;
}
/// @brief Take (and reset) the gemmGrouped GPU milliseconds.
double qwen4GemmGroupedGpuMsTake() {
    const double v = qwen4GemmGroupedGpuMs_;
    qwen4GemmGroupedGpuMs_ = 0.0;
    return v;
}
/// @brief Mutable accumulator for the whole-token GPU time.
double *qwen4TokenGpuMsRef() { return &qwen4TokenGpuMs_; }
/// @brief Accumulator pointer for the profiled full-attention GPU time.
double *qwen4AttnGpuMsPtr() { return &qwen4AttnGpuMs_; }
/// @brief Take (and reset) the accumulated GPU milliseconds of the
/// profiled qwen4 decode MoE pass (TINYCODER_QWEN4_GPU_PROF=1).
double qwen4MoeDecodeGpuMsTake() {
    const double v = qwen4MoeDecodeGpuMs_;
    qwen4MoeDecodeGpuMs_ = 0.0;
    return v;
}

bool qwen4MoeDecodeDev(uint32_t gateType, const uint8_t *gateW,
                       uint32_t gateRowBytes, uint32_t gateRows,
                       uint32_t upType, const uint8_t *upW,
                       uint32_t upRowBytes, uint32_t upRows,
                       uint32_t downType, const uint8_t *downW,
                       uint32_t downRowBytes, uint32_t downRows,
                       uint32_t cols, uint32_t ff, uint32_t hidden,
                       const int32_t *devExpertIds, uint32_t K,
                       const float *devExpertWeights, const float *devX,
                       std::string &errMsg);

/// @brief True when every routed expert slice of these three matrices
/// is already resident in the stream cache, so qwen4MoeDecodeDev can
/// launch without host-side staging.  Never allocates or uploads.
bool qwen4MoeDecodeDevReady(uint32_t gateType, const uint8_t *gateW,
                            uint32_t gateRowBytes, uint32_t gateRows,
                            uint32_t upType, const uint8_t *upW,
                            uint32_t upRowBytes, uint32_t upRows,
                            uint32_t downType, const uint8_t *downW,
                            uint32_t downRowBytes, uint32_t downRows,
                            uint32_t cols, uint32_t ff, uint32_t hidden,
                            std::string &errMsg);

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
                    std::string &errMsg,
                    const int32_t *devTok = nullptr,
                    const int32_t *devDst = nullptr,
                    const int32_t *devBounds = nullptr,
                    const float *devWgt = nullptr);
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
                         const float *mixDev, std::string &errMsg,
                         const int32_t *devTok = nullptr,
                         const int32_t *devDst = nullptr,
                         const int32_t *devBounds = nullptr,
                         const int32_t *devTailOff = nullptr,
                         const int32_t *devTailList = nullptr,
                         const float *devWgt = nullptr);

/// @brief Device pointer to the hc_mix output from the last
/// qwen4HcMixBatchDev call (nullptr when the device front is off or
/// not initialized for the current prompt).
const float *qwen4HcMixDevPtr() const { return q4MixDev_; }

/// @brief Shared qwen4 Q6_K LM head on device.  hostLogits receives
/// nRows*rows floats; the caller must provide the correct storage.  Returns
/// Refused for an unsupported type/shape or a matrix that cannot fit the
/// stream cache (the head does not use implicit whole-matrix streaming), and
/// Error for any CUDA operation that failed after the preflight.
/// @param q8kPath Use the Q8_K integer path (Q6_K weights against Q8_K
///        activations) instead of the target's int8 Q8_1 GEMV.  The MTP host
///        head uses Q8_K arithmetic, so its GPU counterpart passes true; the
///        target heads keep the default false so they reproduce gemvStream.
Qwen4LmHeadStatus qwen4LmHeadDev(uint32_t nRows, const float *devHidden,
                                 uint32_t type, const uint8_t *hostW,
                                 uint32_t rowBytes, uint32_t rows,
                                 uint32_t cols, float *hostLogits,
                                 std::string &errMsg, bool q8kPath = false);

/// @brief Same, taking the hidden row(s) from host memory.  Used by the MTP
/// CPU block, whose nextn head mixer still runs on the host.
Qwen4LmHeadStatus qwen4LmHeadHost(uint32_t nRows, const float *hostHidden,
                                  uint32_t type, const uint8_t *hostW,
                                  uint32_t rowBytes, uint32_t rows,
                                  uint32_t cols, float *hostLogits,
                                  std::string &errMsg);

/// @brief Read-only fingerprint of the shared scratch buffers whose pointers
/// the token CUDA graph captures.  The token graph compares it on every
/// launch; a change drops and re-warms the graph.
uint64_t qwen4GraphScratchSignature() const;

/// @brief Free the qwen4 LM-head staging buffers.  Called from the stream
/// cache cleanup; does not touch the stream-cache LM-head weight entry.
void qwen4HeadRelease();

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
                       const float *hostSg, std::string &errMsg,
                       const float *devX = nullptr,
                       const float *devGateInp = nullptr);

/// @brief Device scratch for the shared-expert gate input
/// (nTok floats), used by the token device-front FFN.
float *qwen4ShexpGateInpDev(uint32_t nTok, std::string &errMsg);

/// @brief qwen4exp front: allocate the device-resident front activation
/// buffers for nTok tokens and upload the residual streams.  A null hostRes
/// allocates only, which is what the P2P layer handoff uses before copying
/// the previous card's residual into this card.  The residual, the hc_mix
/// chain and hc_combine then stay on the device across layers; only the
/// hc_mix output and block output cross the bus (no per-projection round trip).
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

/// @brief Device pointer to the front residual streams (the P2P layer handoff
/// copies this buffer between cards; the caller supplies the shape bytes).
float *qwen4FrontResDevPtr() const { return q4ResDev_; }

/// @brief Generation of the front device buffers.  A token CUDA graph is
/// valid only while this value is unchanged; any front-buffer reallocation
/// invalidates the graph's frozen pointers.
uint64_t qwen4FrontEpoch() const { return q4FrontEpoch_; }

/// @brief Device-resident qwen4exp GDN projection buffer: allocate and
/// return nTok*rows floats for the qkv_gate batched projection.
float *qwen4GdnQkvDev(uint32_t nTok, uint32_t rows, std::string &errMsg);

/// @brief Device buffer for the GDN beta/alpha projection
/// (nTok * 2 * nVHeads floats).
float *qwen4GdnBetaAlphaDev(uint32_t nTok, uint32_t rows,
                            std::string &errMsg);

/// @brief Compute GDN beta = sigmoid(betaAlpha) and logDecay =
/// softplus(alpha + dtBias) * ssmA on the device into internal buffers.
/// Returns the device beta and logDecay pointers for qwen4GdnFrontDev.
bool qwen4GdnBetaDecayDev(uint32_t nTok, uint32_t nVHeads,
                          const float *betaAlphaDev,
                          const float *hostDtBias,
                          const float *hostSsmA, std::string &errMsg,
                          const float *&betaDev,
                          const float *&decayDev,
                          uint32_t betaAlphaStride = 0);

/// @brief Device-only qwen4exp GDN front: conv+silu, L2 norm of q/k/v,
/// gated-delta-net recurrence and gated RMSNorm+sigmoid(z) gate all run
/// on g_stream from the device qkvz projection, with only the small
/// conv history, beta/decay, state and norm weight crossing the bus.
/// hostConvState and hostState are updated in place; gatedDevOut points
/// to the [nTok][nVHeads*headV] gated output kept on device for the
/// ssm_out projection.  devBeta/devDecayLog replace the host beta/decay
/// uploads when the beta/decay kernel has already produced them on the
/// device (the token decode front).
bool qwen4GdnFrontDev(uint32_t nTok, uint32_t nVHeads, uint32_t nKHeads,
                      uint32_t headV, uint32_t convChannels,
                      uint32_t convKernel, const float *qkvzDev,
                      uint32_t qkvzStride, const float *hostConvW,
                      const float *hostConvState, float *hostConvStateOut,
                      const float *hostBeta, const float *hostDecay,
                      float *hostState, const float *hostNormW, float eps,
                      float *devState, const float *devConvState,
                      float *devConvStateOut, float *hostPin,
                      float *&gatedDevOut, std::string &errMsg,
                      const float *devBeta = nullptr,
                      const float *devDecayLog = nullptr);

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
