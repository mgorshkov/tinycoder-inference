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

// -----------------------------------------------------------------------------
// TinyCoder INT8/GEMV — int8 tensor-core prefill + decode GEMM dispatch.
//
// The kernels in src/cpp/core/cuda/ read the RAW GGUF quantized weights,
// so no pre-pack and no extra VRAM.  Activations are quantized once per
// (matrix, batch) to the Q8_1 layout consumed by mma.s8.m8n8k16.
//
// This header is the only entry point the engine needs: int8_dispatch.cu owns
// the activation scratch and the stream-k fixup buffer, queries the device
// once, and dispatches Q4_K / Q5_K / Q6_K / Q8_0 (prefill) and the small-batch
// GEMV types (decode).
// -----------------------------------------------------------------------------
#pragma once

#include <cstdint>

#ifdef USE_CUDA
namespace tinycoder::gpu {

    /// @brief True when INT8 is compiled in, the device is sm_75+, and
    ///        TINYCODER_INT8_GEMM is not disabled.
    bool int8GemmAvailable();

    /// @brief out[seqLen][rows] = x[seqLen][cols] @ W[rows][cols]^T using the
    ///        int8 tensor-core INT8 kernels.
    /// @param type        GGUF type id (8 (Q8_0), 12 (Q4_K), 13 (Q5_K), 14 (Q6_K)).
    /// @param w           raw quantized weight rows (rowBytes per row).
    /// @param x           fp32 activations, row-major [seqLen][cols].
    /// @param out         fp32 output, row-major [seqLen][rows].
    /// @param blocksPerRow cols / quant block size (256 for K-quants).
    /// @param stream      CUDA stream (void* to keep this header CUDA-free).
    /// @return false when the shape/type is unsupported or a launch failed; the
    ///         caller then falls back to the integer kQGemmKxQ8K kernel.
    ///
    /// @note rows must be a multiple of the 128-row tile, and the dense kernels
    ///       do not clamp a partial tile: a row count like 48 reads past the
    ///       weight tensor and writes over the next token's rows.  Such shapes
    ///       are refused (false) rather than computed.  SeqLen must be >= 8.
    bool int8Gemm(int type, const void *w, const float *x, float *out,
                  uint32_t seqLen, uint32_t rows, uint32_t cols,
                  uint32_t blocksPerRow, void *stream, int blocksPerSm = 0);

    /// @brief int8Gemm with the Q8_1 D4 activation already quantized into
    ///        `yq` (paddedSeq rows, `(cols/128)*144` bytes each, tail zeroed).
    bool int8GemmQ8(int type, const void *w, const void *yq, float *out,
                    uint32_t seqLen, uint32_t rows, uint32_t cols,
                    uint32_t blocksPerRow, void *stream);

    /// @brief int8GemmQ8 with an explicit arithmetic tile width (32/64/128).
    ///        The automatic dispatch chooses 128 at seqLen >= 64.  Muse-Glimmer
    ///        uses this to keep 128 for its combined Q+gate GEMM and 64 for the
    ///        small K+V projection, matching the whole-model A/B; the FFN shapes
    ///        use the 128 default.
    bool int8GemmQ8TileX(int type, const void *w, const void *yq, float *out,
                         uint32_t seqLen, uint32_t rows, uint32_t cols,
                         uint32_t blocksPerRow, int tileX, void *stream);

    /// @brief Quantize a prefill activation batch into the Q8_1 layout the
    ///        int8GemmQ8 caller must provide.  `rows` must be a whole number of
    ///        128-row tiles; the caller owns the destination buffer (rows *
    ///        ((cols/128)*144) bytes).  Q4_K-family types use the DS4 layout.
    bool int8QuantizeActivations(int type, const float *x, void *yq,
                                 uint32_t rows, uint32_t cols, void *stream);

    /// @brief Quantize silu(gate) * up into the Q8_1 DS4 layout in one pass.
    ///        Same contract as int8QuantizeActivations (rows multiple of 128,
    ///        cols multiple of 128).  Used to feed the FFN-down GEMM without
    ///        materialising the float SiLU activation.
    bool int8QuantizeSiluActivations(const float *gate, const float *up, void *yq,
                                     uint32_t rows, uint32_t cols, uint32_t rowStride,
                                     void *stream);

    /// @brief Quantize attn * sigmoid(gate) into the Q8_1 DS4 layout.
    bool int8QuantizeSigmoidActivations(const float *a, const float *gate, void *yq,
                                        uint32_t rows, uint32_t cols,
                                        uint32_t gateStride, void *stream);

    /// @brief True when the int8 MMA path is MEASURED faster than the
    ///        cuBLAS-fp16-twin path for this exact (type, rows, cols).
    ///
    /// The engine keeps an fp16 twin of each matrix and, for a projection whose
    /// shape fits, can call it instead; the two paths are not equally fast, and
    /// which one wins is a property of the shape, not of the quant type.  The
    /// table in GemmDispatch.cu lists the shapes where `tools/int8_gemm_probe
    /// --compare` measured fp16 winning; every shape NOT in the table answers
    /// true, i.e. the status quo (int8), so an unmeasured checkpoint cannot
    /// regress.  Callers must also require that the fp16 twin exists: without
    /// one the fp16 route dequantizes on every call, and on an Orin Nano that
    /// measured *slower* than int8 (339.3 against 345.2 tok/s).
    bool int8GemmIsSm86();

    /// @brief True where an int8-routed i-quant projection skips its fp16 twin.
    ///        Today that is the Ampere range [800, 900) (sm_80/86/87/89), from
    ///        gpu/GpuCaps.hpp's policy table; sm_75 and every unmeasured
    ///        datacenter part (sm_90/100/103/107/120/121) keep the twin.
    bool int8GemmTwinSkipArch();

    /// @brief True when int8Gemm() accepts this type on THIS device (arch and
    /// mode gates included), not merely that the shape table prefers int8.
    /// Used by the uploader to decide whether an fp16 twin can be skipped.
    bool int8GemmTypeUsable(uint32_t type);

    /// @brief True when the per-token Q6_K int8 GEMV is actually enabled: the
    /// int8 kernel is usable on this device and TINYCODER_INT8_Q6K is not
    /// "0".  int8Gemv refuses those gates before launching, so a caller that
    /// cannot fall back (the shared qwen4 head) preflights this and returns
    /// Refused instead of poisoning the qwen4 session.
    bool int8GemvQ6KUsable();

    bool int8GemmPreferred(uint32_t type, uint32_t rows, uint32_t cols);

    /// @brief Small-batch (1..8 tokens) quantized mat-vec (Q8_1 activations,
    ///        one warp per row). This is the decode path: the per-token weight
    ///        stream is the only wall.
    bool int8Gemv(int type, const void *w, const float *x, float *out,
                  uint32_t seqLen, uint32_t rows, uint32_t cols, void *stream);

    /// @brief Bytes of one Q8_1 activation row: `cols` padded to 512, 36 B per
    ///        32 values.  The buffer `int8GemvQuantize` writes and
    ///        `int8GemvQ8` / `int8GemvExpertQ8` read.
    uint32_t int8GemvQuantRowBytes(uint32_t cols);

    /// @brief Quantize `rows` activation rows to the Q8_1 layout the GEMV reads.
    ///        The decode path calls this ONCE per normalization site and then
    ///        every projection over that activation shares the result, instead
    ///        of each `int8Gemv` re-quantizing the same row.
    void int8GemvQuantize(const float *x, void *q81, uint32_t cols, uint32_t rows,
                          void *stream);

    /// @brief `int8Gemv` with the activation already quantized by
    ///        `int8GemvQuantize`.  Same kernel, same numerics; only the
    ///        quantization is hoisted out.
    bool int8GemvQ8(int type, const void *w, const void *q81, float *out,
                    uint32_t rows, uint32_t cols, void *stream);

    /// @brief `int8GemvExpert` with the activation already quantized.  `xStride`
    ///        keeps its meaning (0 = one shared row, `cols` = contiguous rows,
    ///        which requires `nUsed` quantized rows).
    bool int8GemvExpertQ8(int type, const void *w, const void *q81,
                          float *out, uint32_t rowsPer, uint32_t cols,
                          const int32_t *idx, uint32_t nUsed, uint32_t xStride,
                          void *stream);

    /// @brief Expert-indexed quantized mat-vec: rowsPer*nUsed output rows in one
    ///        launch, each expert's weight block reached through `idx` (a device
    ///        array of expert ids).  This is the routed-MoE decode path; the
    ///        routing decision never leaves the device.
    /// @param rowsPer  weight rows per expert (2*ff for gate/up, ff for down).
    /// @param xStride  per-expert activation stride in floats: 0 when every
    ///                 expert reads the same row (gate/up), `cols` when the
    ///                 rows are contiguous (down).  Other values are refused.
    /// @return false for unsupported types/strides; the caller falls back to
    ///         the float expert decoders.
    bool int8GemvExpert(int type, const void *w, const float *x, float *out,
                        uint32_t rowsPer, uint32_t cols, const int32_t *idx,
                        uint32_t nUsed, uint32_t xStride, void *stream);

    /// @brief Gate/up variant of int8GemvExpert: four output rows per warp over
    ///        one shared Q8_1 activation row.  Serves IQ2_XXS / IQ2_XS /
    ///        IQ2_S / IQ1_S only; the prefill path keeps the one-row kernel,
    ///        so this changes decode arithmetic only.
    bool int8GemvExpert4(int type, const void *w, const float *x, float *out,
                         uint32_t rowsPer, uint32_t cols, const int32_t *idx,
                         uint32_t nUsed, void *stream);

    /// @brief Pre-allocate the GEMV activation scratch (no launch).  Required
    ///        before a CUDA graph capture: cudaMalloc is not capturable.
    void int8GemvReserve(uint32_t cols, uint32_t seqLen);

    /// @brief Enable/disable the Q8_0 int8-MMA path at runtime.  Kept as an A/B
    ///        switch: the "illegal access on Ornith-9B-Q8_0" that motivated it
    ///        was the partial-row-tile defect now refused by int8Gemm (a 32-row
    ///        ssm_alpha tensor), not a Q8_0-specific one.  Set false only to
    ///        compare the Q8_0 int8 GEMM against its fallback.
    void int8GemmSetQ8Enabled(bool enabled);

    /// @brief Fused IQ3_XXS gate+up GEMV: one Q8_1 activation quantization, both
    /// row dots in one launch; gout receives silu(gate)*up.  Returns false for
    /// other types/shapes.
    bool int8GemvDualIQ3(const void *wg, const void *wu, const float *x,
                         float *gout, float *uout, uint32_t rows, uint32_t cols,
                         void *stream);

    /// @brief Fused IQ2_XS gate+up GEMV (one Q8_1 activation, both dots, SwiGLU).
    bool int8GemvDualIQ2XS(const void *wg, const void *wu, const float *x,
                           float *gout, float *uout, uint32_t rows, uint32_t cols,
                           void *stream);

    /// @brief Fused Q4_K gate+up GEMV (one Q8_1 activation, SwiGLU output).
    bool int8GemvDualQ4K(const void *wg, const void *wu, const float *x,
                         float *gout, float *uout, uint32_t rows, uint32_t cols,
                         void *stream);

    /// @brief Batched MoE int8 tensor-core GEMM (Q8_0 weights): one launch
    ///        computes every expert's rows for its own token group.
    /// @param w             contiguous experts [nExperts][rowsPerExpert][cols]
    /// @param x             fp32 activation matrix; if xRowIds != null rows are
    ///                      gathered via xRowIds[i], otherwise x rows are used
    ///                      contiguously (0..mTotal-1)
    /// @param xRowIds       device int32[mTotal] or null
    /// @param idsDst        device int32[mTotal] output row index per sorted
    ///                      activation row
    /// @param expertBounds  device int32[nExperts+1] cumulative row bounds
    /// @param out           output rows [*][rowsPerExpert]
    /// @param maxExpertRows largest group size (sizes the token tile grid)
    /// @return false for unsupported shape/type (caller falls back)
    bool int8GemmMoE(int type, const void *w, const float *x,
                     const int32_t *xRowIds, const int32_t *idsDst,
                     const int32_t *expertBounds, float *out,
                     uint32_t nExperts, uint32_t rowsPerExpert, uint32_t cols,
                     uint32_t mTotal, uint32_t maxExpertRows, void *stream,
                     uint32_t totalTokenTiles = 0);

    /// @brief Number of non-empty (expert, token-tile) pairs for the compact
    ///        MoE schedule, or 0 when the compact path is disabled for this
    ///        batch size.  The grid must cover these pairs and no empty
    ///        Cartesian tiles.
    uint32_t int8GemmMoECompactTiles(const int32_t *hostBounds,
                                     uint32_t nExperts, uint32_t tileX,
                                     uint32_t nTok);

}// namespace tinycoder::gpu
#endif
