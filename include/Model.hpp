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

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "TinyArray.hpp"

#include "AlignedVector.hpp"
#include "ContextPlan.hpp"
#include "GGMLDequantize.hpp"
#include "GGUFLoader.hpp"
#include "Glm5Engine.hpp"
#include "IModelLoader.hpp"
#include "ModelConfig.hpp"
#include "PrismHadamard.hpp"
#include "Tokenizer.hpp"
#include "gpu/Qwen4Head.hpp"

namespace tinycoder {

    namespace musevision {
        class MuseVisionGpu;
    }

    namespace gpu {
        class InklingGPU;
    }

    class ThreadPool;

    /// @brief Why Model::generate() stopped.  The generated-token vector is
    /// returned in every case, including a mid-stream Error, so callers can
    /// keep partial usage while reporting the terminal failure.
    enum class GenerateStopReason : int32_t {
        EndOfText = 0,  ///< an end-of-generation token was sampled
        MaxTokens = 1,  ///< params.maxTokens was reached
        Cancelled = 2,  ///< the abort predicate or token callback stopped it
        ContextFull = 3,///< the context window could not hold another token
        Error = 4       ///< forward/device failure; see lastGenerateError()
    };

    /// @brief Stores a quantized weight matrix and provides quantized matrix-vector
    /// multiplication. Weights are kept in their native GGML quantization format
    /// and dequantized on-the-fly during computation, saving significant memory
    /// compared to storing all weights as F32.
    struct QuantizedMatrix {
        AlignedVector<uint8_t> data;// Raw quantized data (64-byte aligned)
        uint32_t rows = 0;          // Number of rows (output dim)
        uint32_t cols = 0;          // Number of columns (input dim)
        uint32_t type = 0;          // GGML_TYPE_* enum

        // Prism Hadamard fold: true when this weight was stored folded (its
        // input dimension carries the H S transform). The activation fed to
        // matMulVec/matMulVecFusedGateUp must then be transformed by
        // Model::applyPrismTransform before the call. The weight itself stays in
        // its native PQ2_0 format (never expanded to F16).
        bool foldedWeight = false;

        // Native EXL3 trellis metadata (null for GGUF / F16 tensors).  The CPU
        // path uses `data` (materialized F16); the CUDA offload path uploads the
        // packed trellis + signs and runs the fused EXL3 GEMV instead.
        const Exl3LinearInfo *exl3 = nullptr;

        // Pre-packed Q2_K data (expanded 2-bit values to bytes 0-3).
        // Only populated for ffnGate and ffnUp when type == GGML_TYPE_Q2_K.
        // Eliminates bit extraction overhead in the SIMD kernel.
        AlignedVector<uint8_t> prepackedData;
        AlignedVector<uint8_t> dataX8;

        bool empty() const { return data.empty() && exl3 == nullptr; }

        /// @brief Compute y = x * W^T where W is this quantized matrix.
        /// Dequantizes the matrix and multiplies against x.
        /// @param x Input vector of size cols
        /// @return Output vector of size rows as tinycoder::Array<float>
        tinycoder::Array<float> matMulVec(const float *x) const;

        /// @brief Compute y = x * W^T where W is this quantized matrix.
        /// Out-parameter version that writes directly to a pre-allocated buffer,
        /// avoiding the heap allocation and memcpy of the return-value version.
        /// @param x Input vector of size cols
        /// @param out Output buffer of size rows (must be pre-allocated by caller)
        void matMulVec(const float *x, float *out) const;

        /// @brief Compute y = x * W^T for a contiguous range of rows.
        /// Used for expert sub-matrices in MoE architectures where multiple
        /// experts are stored in a single QuantizedMatrix.
        /// @param x Input vector of size cols
        /// @param rowStart Starting row index
        /// @param numRows Number of rows to compute
        /// @return Output vector of size numRows
        tinycoder::Array<float> matMulVecRows(const float *x, uint32_t rowStart, uint32_t numRows) const;

        /// @brief Compute y = x * W^T for a contiguous range of rows.
        /// Out-parameter version that writes directly to a pre-allocated buffer.
        /// @param x Input vector of size cols
        /// @param rowStart Starting row index
        /// @param numRows Number of rows to compute
        /// @param out Output buffer of size numRows (must be pre-allocated by caller)
        void matMulVecRows(const float *x, uint32_t rowStart, uint32_t numRows, float *out) const;

        /// @brief Fused gate+up matrix-vector multiply.
        ///
        /// Computes gate = x * this^T and up = x * other^T in a single pass over x.
        /// Both matrices must share the same dimensions (rows x cols) and the same
        /// quantized type. This reads x once instead of twice, halving the dominant
        /// memory traffic for the FFN gate+up projections.
        ///
        /// @param other The up matrix (same dims/type as this gate matrix)
        /// @param x     Input vector of size cols
        /// @param gateOut Output buffer for gate (size rows)
        /// @param upOut   Output buffer for up (size rows)
        /// @param applySwish When true, the SwiGLU activation
        ///                   gateOut[j] = silu(gateOut[j]) * upOut[j] is fused
        ///                   into the kernel epilogue (removes the separate
        ///                   swiGLUSIMD pass for single-token generation).
        void matMulVecFusedGateUp(const QuantizedMatrix &other, const float *x,
                                  float *gateOut, float *upOut,
                                  bool applySwish = false) const;
    };

    /// @brief Qwen2.5-Coder transformer model.
    ///
    /// Weights are stored in their native quantized format and dequantized
    /// on-the-fly during matrix-vector multiplication. This keeps memory
    /// usage close to the compressed file size (~637 MB) rather than the
    /// F32 dequantized size (~5.2 GB).
    ///
    /// Architecture: Qwen2.5-Coder (decoder-only transformer)
    /// - RoPE (Rotary Position Embedding)
    /// - GQA (Grouped Query Attention)
    /// - SwiGLU activation in FFN
    /// - Pre-norm with RMSNorm
    /// - Bias-free linear layers
    class Model {
    public:
        // ---- Public type aliases for debug access ----

        /// @brief Token embeddings stored quantized. Dequantized on-the-fly.
        struct QuantizedEmbedding {
            std::vector<uint8_t> data;// Raw quantized data
            uint32_t vocabSize = 0;
            uint32_t hiddenSize = 0;
            uint32_t type = 0;// GGML_TYPE_* enum

            // ---- Prism latent embedding (Ternary-Bonsai-2-27B PQ2_0) ----
            // When true, `data` holds a PQ2_0 table whose rows are stored
            // "latent" (folded): getRow/dotRow restore the primal basis with the
            // inverse transform (H then signs). Populated at load.
            bool isLatentPrism = false;
            uint32_t hadamardBlockSize = 0;
            std::vector<float> signs;// hiddenSize ±1 sign vector (per feature)

            bool empty() const { return data.empty(); }

            /// @brief Dequantize a single token embedding row.
            std::vector<float> getRow(uint32_t tokenId) const;

            /// @brief Compute dot product of a vector with a single embedding row
            /// (dequantized on-the-fly).
            float dotRow(const float *vec, uint32_t tokenId) const;
        };

        /// @brief Embedding table storage. Identical to QuantizedEmbedding; the
        /// synonym exists so the Prism-latent embedding table can be held in a
        /// separate member without duplicating the struct.
        using Embedding = QuantizedEmbedding;

        /// @brief Pre-dequantized embedding matrix for fast LM head computation.
        /// Stores the full float32 embedding matrix (vocabSize × hiddenSize) which
        /// eliminates per-token dequantization overhead.
        struct DequantizedEmbedding {
            std::vector<float> data;// Flattened [vocabSize * hiddenSize] in row-major order (F32)
            // FP16 copy of the same matrix. Halves memory bandwidth for the LM head
            // mat-vec (the largest single memory read per token). Since the source
            // embeddings are Q2_K (~2-bit), FP16 is lossless (see BENCHMARK_REPORT §7.2).
            std::vector<uint16_t> dataF16;// Flattened [vocabSize * hiddenSize] in row-major order (FP16)
            // Q8_K copy of the same matrix. Cuts memory bandwidth ~2× vs FP16 and
            // ~4× vs F32 for the LM head mat-vec. Each 256-element block stores 256
            // int8 values + a block scale (257 bytes vs 512 bytes for FP16). The
            // dot product uses _mm256_maddubs_epi16 int8 kernels.
            std::vector<Q8KBlock> dataQ8K;// Flattened [vocabSize * blocksPerRow] in row-major order (Q8_K)
            uint32_t vocabSize = 0;
            uint32_t hiddenSize = 0;

            bool empty() const { return data.empty(); }
        };

        /// @brief GPU adapter runtime state (opaque; defined in ModelGPU.cpp).
        struct ModelGPUState;

        /// @brief Allocate the host K/V cache lazily, for the layers the CPU
        /// will run ([firstCpuLayer, numLayers)) and only their full-attention
        /// layers.  Idempotent for the same first layer; refuses (with the
        /// numbers) when the CPU tail's f32 cache does not fit free host RAM.
        bool ensureHostKv(uint32_t firstCpuLayer);

        /// @brief Slot index of `layer` inside the allocated host K/V cache.
        /// Mirrors the device side (slot = layer / fullAttentionInterval), so a
        /// partially offloaded session cannot hand a CPU layer the wrong slot.
        uint32_t hostKvSlot(uint32_t layer) const;

        /// @brief DeepSeek-V2 MLA forward (absorbed form) used by deepseek2
        /// checkpoints such as GigaChat3.1.  Separate from forward() because the
        /// attention is a latent-space contraction rather than per-head K/V.
        tinycoder::Array<float> forwardDeepseek2(const std::vector<int32_t> &tokens,
                                                 bool computeAllLogits);
        std::vector<uint16_t> mlaKvCache_;///< per layer, position: f16 latent + rope

        // GLM-5.3-Flash (glm5-next) CPU reference path.
        tinycoder::Array<float> forwardGlm5(const std::vector<int32_t> &tokens,
                                            bool computeAllLogits);
        std::vector<int32_t> generateGlm5(
                const std::string &prompt, const InferenceParams &params,
                std::function<bool(int32_t, const std::string &)> callback);

        // Qwen4-35B-A3B (qwen4exp) CPU forward: hc stream residual, GDN /
        // full-attention blocks, QSA (dense within the granted window), PLE.
        tinycoder::Array<float> forwardQwen4(const std::vector<int32_t> &tokens,
                                             bool computeAllLogits);
        /// @brief Layer-major batched prefill for N > 1 prompt tokens (the
        /// useBatch branch of forwardQwen4).  `ctx` and `fns` are tuples of
        /// lvalue references to forwardQwen4's locals and helper lambdas; the
        /// definition is in ModelForwardQwen4Batch.hpp.  Returns false where
        /// forwardQwen4 must return an empty result early.
        template<class Ctx, class Fns>
        bool qwen4BatchPrefill(Ctx &&ctx, Fns &&fns);
        /// Token history for the PLE n-gram hash (the reference reads the
        /// predecessors from the K/V cells; the engine keeps them here).
        std::vector<int32_t> qwen4Tokens_;
        /// PLE depthwise-conv history: [(ple_conv_kernel-1)*dilation rows][hc*n_embd].
        std::vector<float> qwen4PleConvHist_;

        /// @brief Run a forward pass on the GPU (see GPUCompute.hpp).
        /// @param logitsOut Host buffer: vocabSize floats when computeAllLogits is
        ///        false, else seqLen*vocabSize.
        bool gpuForward(const std::vector<int32_t> &tokens, bool computeAllLogits,
                        float *logitsOut, std::string *errMsg = nullptr);

        /// @brief Upload model weights to the GPU (default enabled in CUDA
        /// builds; $TINYCODER_GPU=0 opts out).
        /// @return true if the GPU path is now active (weights uploaded).
        bool gpuUploadIfEnabled(std::string *errMsg = nullptr);

        /// @brief Clear the GPU KV cache (called by clearKVCache()).
        void gpuClearKV();

        /// @brief Number of layers the GPU owns (0 = none/full-CPU).  Used by
        /// the partial-offload continuation to know where the CPU starts.
        uint32_t gpuNGpuLayers() const;

        /// @brief True only after a forward actually completed on the GPU
        /// (upload succeeded, self-test passed, no fatal launch error).  A run
        /// that asked for --gpu must check this before publishing a number,
        /// otherwise a CPU fallback is reported as if it were a GPU result.
        bool gpuPathActive() const;

        /// @brief Copy the GPU hidden state (after the offloaded layer prefix)
        /// back to the host for the CPU continuation (partial offload).
        bool gpuCopyHiddenOut(float *hiddenOut, uint32_t seqLen,
                              std::string *errMsg = nullptr);

        /// @brief Tear down GPU resources (called by ~Model).
        void gpuShutdown();

        /// @brief Inkling-2-Mini (looped MoE) per-layer extras.
        /// Kept in one nested struct so the other architectures' layout and
        /// their loaders are untouched.  A physical block is shared by every
        /// loop pass that runs it; only the KV/conv state is per slot.
        struct InklingLayerWeights {
            // Attention extras
            QuantizedMatrix attnGate;    // hidden x (nHeads*headDim)
            QuantizedMatrix attnRel;     // hidden x (relativeLength*nHeads)
            QuantizedMatrix attnRelBias; // relativeLength x relativeExtent
            QuantizedMatrix attnSinkProj;// hidden x nHeads
            QuantizedMatrix attnKConv;   // shortconvLCache x kvDim (F32)
            QuantizedMatrix attnVConv;   // shortconvLCache x kvDim (F32)
            QuantizedMatrix attnPostConv;// shortconvLCache x hidden (F32)
            QuantizedMatrix ffnPostConv; // shortconvLCache x hidden (F32)
            // Full-attention layers only: input-dependent short-conv taps.
            QuantizedMatrix attnKConvProj;// hidden x (shortconvLCache*nKVHeads)
            QuantizedMatrix attnVConvProj;// hidden x (shortconvLCache*nKVHeads)
            // Loop controllers (core blocks only); rank x 2*hidden down,
            // hidden x rank gain/forget.
            QuantizedMatrix msgQuery;// hidden x 4 (q,k,v,ffn)
            QuantizedMatrix ctrlDown[4];
            QuantizedMatrix ctrlGain[4];
            QuantizedMatrix ctrlForget[4];
            tinycoder::Array<float> expertProbsBias;// expertCount (selection bias)
            // Per-expert output scales stored by the legacy/expanded layout
            // (llama.cpp applies them to each expert's gate_up and down result).
            tinycoder::Array<float> expertGateUpScale;// expertCount
            tinycoder::Array<float> expertDownScale;  // expertCount

            tinycoder::Array<float> attnQClip;   // nHeads*headDim
            tinycoder::Array<float> attnRelClip; // nHeads*relativeLength
            tinycoder::Array<float> attnQInpNorm;// hidden (full-attn layers)
            tinycoder::Array<float> attnKInpNorm;// hidden
            tinycoder::Array<float> attnVInpNorm;// hidden
            // Depth-attention queries: 1 (SWA) or 3 (full) x hidden; empty on
            // block 0.  ffnResQuery: hidden.
            tinycoder::Array<float> attnResQuery;
            tinycoder::Array<float> ffnResQuery;
        };

        /// @brief Per-layer weights (stored in native quantized format).
        struct LayerWeights {
            // ---- Common attention weights ----
            // ---- DeepSeek-V2 MLA (absorbed form) -----------------------------
            // attn_kv_a_mqa: hidden -> (kvLoraRank + rope), one 512+64 vector
            // per token; attn_k_b / attn_v_b are per-head 128->512 and 512->192
            // maps stored as 3-D GGUF tensors.
            QuantizedMatrix mlaKvA;              // hidden x (lora + rope)
            tinycoder::Array<float> mlaKvANorm;  // lora
            tinycoder::Array<float> expProbsBias;// expertCount (router bias)
            struct Mla3d {
                std::vector<uint8_t> data;
                uint32_t type = 0;
                uint32_t ne0 = 0, ne1 = 0, ne2 = 0;
                bool empty() const { return data.empty(); }
            };
            Mla3d mlaKB;// ne0=nope, ne1=lora, ne2=heads
            // Lossless Q5_0 -> Q8_0 transcode of mlaKB for the CPU dot kernels:
            // Q8_0 carries the same fp16 block scale and the centered 5-bit
            // weights as signed bytes, so the row dot skips the per-row bit
            // expansion.  Empty unless the source tensor is Q5_0; the GPU path
            // keeps reading mlaKB.
            std::vector<uint8_t> mlaKBQ8;
            Mla3d mlaVB;// ne0=lora, ne1=v,    ne2=heads

            QuantizedMatrix attnQ;// hiddenSize x (nHeads * headDim)
            QuantizedMatrix attnK;// hiddenSize x (nKVHeads * headDim)
            QuantizedMatrix attnV;// hiddenSize x (nKVHeads * headDim)
            QuantizedMatrix attnO;// (nHeads * headDim) x hiddenSize (quantized)

            // Dequantized FP16 copy of attnO (halves memory bandwidth vs F32)
            // 64-byte aligned for cache-friendly SIMD access.
            AlignedVector<uint16_t> attnO_deq_f16;// (nHeads * headDim) x hiddenSize (FP16)
            // Q8_K prepacked copy of attnO (row-major [rows x blocksPerRow]
            // Q8KBlock arrays). Used by the prefill Q8_K batch GEMM (P4) for the
            // large attnO matmul, replacing the FP16 path with an int8
            // _mm256_maddubs_epi16 kernel (32 MACs/instr vs 8 for FP16).
            std::vector<Q8KBlock> attnO_q8k;// rows x blocksPerRow

            // ---- Common FFN weights (SwiGLU) ----
            QuantizedMatrix ffnGate;// hiddenSize x intermediateSize
            QuantizedMatrix ffnUp;  // hiddenSize x intermediateSize
            QuantizedMatrix ffnDown;// intermediateSize x hiddenSize

            // Dequantized FP16 copy of ffnDown (halves memory bandwidth vs F32)
            // 64-byte aligned for cache-friendly SIMD access.
            AlignedVector<uint16_t> ffnDown_deq_f16;// intermediateSize x hiddenSize (FP16)
            // Q8_K prepacked copy of ffnDown (row-major [rows x blocksPerRow]
            // Q8KBlock arrays). Used by the prefill Q8_K batch GEMM (P4) for the
            // largest matmul (ffnDown), replacing the FP16 path.
            std::vector<Q8KBlock> ffnDown_q8k;// rows x blocksPerRow

            // ---- Common RMSNorm (F32) ----
            tinycoder::Array<float> rmsNormAttn;// hiddenSize
            tinycoder::Array<float> rmsNormFFN; // hiddenSize

            // ---- Qwen2-specific: Q, K, V biases (F32) ----
            tinycoder::Array<float> attnQBias;// nHeads * headDim
            tinycoder::Array<float> attnKBias;// nKVHeads * headDim
            tinycoder::Array<float> attnVBias;// nKVHeads * headDim

            // ---- Shared Q/K per-head norms + post norms ----
            // Used by Gemma4 (attn_q_norm/attn_k_norm, post_attention_norm/
            // post_ffw_norm, layer_output_scale) and Qwen35 full-attention
            // layers (attn_q_norm/attn_k_norm per-head RMSNorm before MRoPE,
            // post_attention_norm after the attention block).
            tinycoder::Array<float> attnQNorm;// headDim (QK RMSNorm before RoPE)
            tinycoder::Array<float> attnKNorm;// headDim (QK RMSNorm before RoPE)
            // Gemma4 per-layer input (Nemotron-3.5-Bolt): gate over the
            // per-layer embedding, its projection back to hidden, and a norm on
            // the projected slice.  All three are empty on checkpoints without
            // per-layer inputs.
            QuantizedMatrix perLayerInpGate;         // nEmbdPerLayer x hiddenSize
            QuantizedMatrix perLayerProj;            // hiddenSize x nEmbdPerLayer
            tinycoder::Array<float> perLayerPostNorm;// hiddenSize
            tinycoder::Array<float> postAttnNorm;    // hiddenSize (post-attention norm)
            tinycoder::Array<float> postFFWNorm;     // hiddenSize (post-FFN norm)
            tinycoder::Array<float> layerOutputScale;// 1 (per-layer scaling factor)

            // ---- Gemma4 MoE-specific: expert weights ----
            QuantizedMatrix ffnGateInp;          // hiddenSize x expertCount (router)
            QuantizedMatrix ffnGateUpExps;       // expertCount x (expertFF * 2) x hiddenSize (fused gate+up)
            QuantizedMatrix ffnDownExps;         // expertCount x hiddenSize x expertFF
            tinycoder::Array<float> preFFWNorm2; // hiddenSize (second pre-FFN norm)
            tinycoder::Array<float> postFFWNorm1;// hiddenSize (first post-FFN norm)
            tinycoder::Array<float> postFFWNorm2;// hiddenSize (second post-FFN norm)

            // ---- Qwen35MoE-specific: attention gate, QKV fused ----
            QuantizedMatrix attnQKV;             // hiddenSize x (nHeads + 2*nKVHeads) * headDim (fused QKV)
            QuantizedMatrix attnGate;            // hiddenSize x (nHeads * headDim) (attention gate)
            tinycoder::Array<float> attnQNormMoe;// headDim (Q norm for Qwen35MoE)
            tinycoder::Array<float> attnKNormMoe;// headDim (K norm for Qwen35MoE)

            // Q and K get per-head RMSNorm (attn_q_norm / attn_k_norm) before
            // MRoPE (using the shared attnQNorm/attnKNorm fields declared
            // above).

            // ---- Qwen35 (dense) specific: recurrent (gated delta net) layers ----
            // ssmConv1d is [ssmConvKernel, convChannels] where
            //   convChannels = 2*kHeadDim*nGroup + dInner; the existing ssmConv1d
            //   QuantizedMatrix is used as F32.
            // ssmOut projects [dInner] -> [hiddenSize]; ssm_beta/ssm_alpha are
            // [hiddenSize x nVHeads] (nVHeads = ssmTimeStepRank).
            tinycoder::Array<float> ssmABroadcast;// nVHeads (decay per value head, a = -exp(ssmA))
            tinycoder::Array<float> ssmDtBiasFull;// nVHeads (ssm_dt.bias, dense qwen35)
            // ssm_beta / ssm_alpha are [hiddenSize x nVHeads] matmuls (unlike
            // qwen35moe which stores them as 1D F32). nVHeads = ssmTimeStepRank.
            QuantizedMatrix ssmBetaQ; // hiddenSize x nVHeads
            QuantizedMatrix ssmAlphaQ;// hiddenSize x nVHeads

            // ---- Qwen35MoE: SSM (Mamba-style) ----
            QuantizedMatrix ssmConv1d;// ssmInnerSize x ssmConvKernel
            QuantizedMatrix ssmOut;   // ssmInnerSize x hiddenSize

            // ---- Dory2 loop conditioning (physical blocks p >= nInput) ----
            // Applied inside the block after its RMSNorm: h = h*(1+gamma(c)) +
            // beta(c), an optional low-rank adapter h += up((down(h))*gate(c)),
            // and the branch output is scaled by 1+gate(c) before the residual.
            QuantizedMatrix doryLoopGamma;// nCond -> hidden
            QuantizedMatrix doryLoopBeta;
            QuantizedMatrix doryLoopGate;
            QuantizedMatrix doryAdapterGate;          // nCond -> rank
            QuantizedMatrix doryAdapterUp;            // rank -> hidden
            QuantizedMatrix doryAdapterDown;          // hidden -> rank
            tinycoder::Array<float> doryLoopGammaBias;// hidden
            tinycoder::Array<float> doryLoopBetaBias;
            tinycoder::Array<float> doryLoopGateBias;
            tinycoder::Array<float> doryAdapterGateBias;// rank
            tinycoder::Array<float> ssmA;               // ssmInnerSize x ssmStateSize (log)
            tinycoder::Array<float> ssmDtBias;          // ssmInnerSize
            tinycoder::Array<float> ssmAlpha;           // ssmInnerSize
            tinycoder::Array<float> ssmBeta;            // ssmInnerSize
            tinycoder::Array<float> ssmNorm;            // ssmInnerSize

            // ---- Qwen35MoE: MoE FFN ----
            QuantizedMatrix ffnGateInpMoe;// hiddenSize x expertCount (router)
            // Empty when the GGUF stores separate gate/up tensors.
            QuantizedMatrix ffnGateUpExpsMoe;
            QuantizedMatrix ffnGateExps;    // expertCount x expertFF x hiddenSize
            QuantizedMatrix ffnUpExps;      // expertCount x expertFF x hiddenSize
            QuantizedMatrix ffnDownExpsMoe; // expertCount x hiddenSize x expertFF
            QuantizedMatrix ffnGateShexp;   // hiddenSize x sharedExpertFF (shared expert gate)
            QuantizedMatrix ffnUpShexp;     // hiddenSize x sharedExpertFF (shared expert up)
            QuantizedMatrix ffnDownShexp;   // sharedExpertFF x hiddenSize (shared expert down)
            QuantizedMatrix ffnGateInpShexp;// hiddenSize x 1 (shared expert router)

            // ---- Qwen35MoE: MTP (Multi-Token Prediction) ----
            QuantizedMatrix nextnEhProj;                // hiddenSize x hiddenSize (embedding head projection)
            tinycoder::Array<float> nextnEnorm;         // hiddenSize (embedding head norm)
            tinycoder::Array<float> nextnHnorm;         // hiddenSize (hidden norm)
            tinycoder::Array<float> nextnSharedHeadNorm;// hiddenSize (shared head norm)

            // ---- Qwen4-35B-A3B (qwen4exp) ----
            // The recurrent blocks store q, k, v and the gate in ONE quantized
            // matrix (qwen4exp.attn_qkv_gate: rows are q | k | v | gate) and
            // beta/alpha in one (ssm_beta_alpha: beta | alpha), unlike qwen35moe
            // which keeps them separate.  Sliced with matMulVecRows, never
            // copied: 12288 rows of IQ-family blocks is 25 MB per block.
            QuantizedMatrix qwen4AttnQKVGate;    // hiddenSize -> 12288
            QuantizedMatrix qwen4SsmBetaAlpha;   // hiddenSize -> 64 (32 beta + 32 alpha)
            QuantizedMatrix qwen4SsmBetaAlphaPad;// Q8_0 128 rows (64 real + 64 zero) for the two-card prefill
            // Hyper-connection mixes around attention and around the FFN.  The
            // residual stream is hcCount*hiddenSize wide.  `up` EXPANDS the
            // low-rank mix back into the streams (hcLowRank ->
            // hcCount*hiddenSize) and `down` COMPRESSES the streams into the
            // low-rank mix plus the per-stream terms (hcCount*hiddenSize ->
            // hcLowRank + hcCount).  The norm is over the whole
            // hcCount*hiddenSize row.
            QuantizedMatrix qwen4HcAttnUp;          // hcLowRank -> hcCount*hiddenSize
            QuantizedMatrix qwen4HcAttnDown;        // hcCount*hiddenSize -> (hcLowRank + hcCount)
            tinycoder::Array<float> qwen4HcAttnNorm;// hcCount*hiddenSize
            QuantizedMatrix qwen4HcFfnUp;
            QuantizedMatrix qwen4HcFfnDown;
            tinycoder::Array<float> qwen4HcFfnNorm;
            // QSA (compressed sparse attention) indexer, full-attention blocks
            // only: a 4-head query side and a single-head key side scoring
            // 4-token pools, of which top_k are attended.
            QuantizedMatrix qwen4IndexerQProj;        // hiddenSize -> indexerHeadCount*indexerKeyLength
            QuantizedMatrix qwen4IndexerKProj;        // hiddenSize -> indexerKeyLength
            tinycoder::Array<float> qwen4IndexerQNorm;// indexerKeyLength
            tinycoder::Array<float> qwen4IndexerKNorm;// indexerKeyLength
            // Per-layer embedding (PLE) block: n-gram tables and a short conv
            // over the injected stream.
            QuantizedMatrix qwen4PleKey;  // hiddenSize -> pleKeyWidth (8192)
            QuantizedMatrix qwen4PleValue;// hiddenSize -> hiddenSize
            // Q8_0 copies for the batched prefill int8 GEMM (the BF16 originals
            // stay for the token decode's kQGemvBF16 path).
            QuantizedMatrix qwen4PleKeyQ8;
            QuantizedMatrix qwen4PleValueQ8;
            QuantizedMatrix qwen4PleConv1d;// pleConvKernel x pleKeyWidth (F16 stored as-is)
            tinycoder::Array<float> qwen4PleNormConv;
            tinycoder::Array<float> qwen4PleNormKey;
            tinycoder::Array<float> qwen4PleNormQuery;
            // MTP block's own hyper-connection head (blk.40.nextn.hc_head_*).
            QuantizedMatrix qwen4NextnHcHeadUp;
            QuantizedMatrix qwen4NextnHcHeadDown;
            tinycoder::Array<float> qwen4NextnHcHeadNorm;

            // ---- Inkling-2-Mini extras (empty for other architectures) ----
            InklingLayerWeights inkling;
        };

        /// @brief Progress callback type for model loading.
        /// @param progress Progress from 0.0 to 1.0
        /// @param stage Description of the current loading stage
        using ProgressCallback = std::function<void(float progress, const std::string &stage)>;

        /// @brief Cooperative abort predicate. Returns true to request a stop.
        /// Polled inside forward()'s per-layer loop and generate()'s per-token
        /// loop, so a long generation can be interrupted without waiting for a
        /// token callback.
        using AbortPredicate = std::function<bool()>;

        Model();
        ~Model();

        /// @brief Request a context window before load() (0 = auto, 2048).
        ///
        /// The window the engine actually grants is the smaller of this
        /// request, the checkpoint's own trained limit, and what free VRAM/RAM
        /// can hold — see Model::load and Model::contextPlan.  Returns false
        /// once the model is loaded, because the cache is already sized.
        bool setContextLength(uint32_t tokens);

        /// @brief Request CPU worker threads before load() (0 = auto).
        /// Returns false once the model is loaded, because the pool is fixed.
        bool setThreadCount(uint32_t threads);

        /// @brief Worker threads in this model's pool (0 before load()).
        size_t threadCount() const;

        /// @brief The context window that was granted at load time.
        uint32_t contextLength() const { return config_.maxSeqLen; }

        /// @brief True once a call asked for more tokens than the window holds.
        /// The cache is left untouched and forward() returns an empty array;
        /// clearKVCache() resets it.
        bool contextFull() const { return contextFull_; }

        /// @brief The full decision behind the granted window (precision,
        /// memory-derived maximum, and the one-line reason that was printed).
        const detail::ContextPlan &contextPlan() const { return contextPlan_; }

        /// @brief Load model from a GGUF file.
        /// @param modelPath Path to the GGUF model file
        /// @param outError Optional pointer to a string that will receive a detailed
        /// error message on failure
        /// @param progressCb Optional progress callback
        /// @return true if loading succeeded
        bool load(const std::string &modelPath, std::string *outError = nullptr,
                  ProgressCallback progressCb = nullptr);

        /// @brief Check if model is loaded and ready.
        bool isLoaded() const { return loaded_; }

        /// @brief Get the model configuration.
        const ModelConfig &config() const { return config_; }

        /// @brief Get the tokenizer.
        Tokenizer &tokenizer() { return tokenizer_; }
        const Tokenizer &tokenizer() const { return tokenizer_; }

        /// @brief Run a forward pass through the transformer.
        /// @param tokens Input token IDs (batch_size x seq_len)
        /// @param computeAllLogits If true (default), compute the LM head for every
        ///        token. If false, only compute the LM head for the last token (the
        ///        other logit rows are left uninitialized). This is a prefill
        ///        optimization: the LM head reads the full vocabSize x hiddenSize
        ///        embedding matrix per token, so skipping it for all but the last
        ///        token avoids re-reading that large matrix seqLen times.
        /// @return Logits tensor (batch_size x seq_len x vocab_size)
        tinycoder::Array<float> forward(const std::vector<int32_t> &tokens,
                                        bool computeAllLogits = true);

        /// @brief Forward pass with P0 exact two-pass top-K pruning of the LM head.
        /// Computes logits exactly only for the top-K (plus forceInclude) candidate
        /// vocab rows; all other logit rows are set to the pruned sentinel. Only
        /// valid for a single token (seqLen == 1). Used by the single-token
        /// generation loop.
        /// @param tokens        Input token IDs (must be length 1).
        /// @param computeAllLogits Ignored in this overload (pruning implies a
        ///                          single last-token LM head computation).
        /// @param pruneTopK     Target top-K count; 0 or negative disables pruning.
        /// @param forceInclude  Token IDs that must always be candidates (repeat
        ///                      penalty history). May be null.
        /// @return Logits tensor (1 x 1 x vocabSize) with pruned rows set to
        ///         the pruned sentinel.
        tinycoder::Array<float> forward(const std::vector<int32_t> &tokens,
                                        bool computeAllLogits, int32_t pruneTopK,
                                        const std::vector<int32_t> *forceInclude = nullptr);

        /// @brief Generate text token by token.
        /// @param prompt Input prompt text
        /// @param params Generation parameters
        /// @param callback Called for each generated token with (token_id,
        /// token_text)
        /// @return Generated token IDs; inspect lastGenerateStatus() and
        /// lastGenerateError() for why generation stopped.  Partial tokens are
        /// returned even when a mid-stream forward/device error occurs.
        std::vector<int32_t>
        generate(const std::string &prompt, const InferenceParams &params,
                 std::function<bool(int32_t, const std::string &)> callback);

        /// @brief Why the most recent generate() call stopped.
        GenerateStopReason lastGenerateStatus() const { return lastGenerateStatus_; }

        /// @brief Descriptive error for the most recent generate() call
        /// (empty unless lastGenerateStatus() == GenerateStopReason::Error).
        const std::string &lastGenerateError() const { return lastGenerateError_; }

        /// @brief Descriptive error for the most recent forward() failure
        /// (empty when forward() succeeded or returned because of an abort or
        /// a full context window).
        const std::string &lastForwardError() const { return lastForwardError_; }

        /// @brief Arm (or clear, with nullptr) the cooperative abort predicate
        /// consulted between per-layer / per-token units of work.
        void armAbortPredicate(AbortPredicate pred);

        /// @brief True when the armed abort predicate reported cancellation.
        bool abortRequested() const;

        /// @brief Get the KV cache size (number of cached tokens).
        size_t kvCacheSize() const { return kvCache_.pos; }

        /// @brief Clear the KV cache.
        void clearKVCache();

        /// @brief Truncate the KV cache back to `newPos` cached tokens.
        ///
        /// Speculative decoding feeds the pending token plus a draft batch in
        /// one verification forward and then keeps only the accepted prefix;
        /// this rolls the cache back to that prefix.  Only valid on
        /// architectures where speculativeSupported() is true: stale rows past
        /// `newPos` are never read (attention reads only `pos + seqLen`) and
        /// are overwritten before use.  Hybrid recurrent architectures
        /// (qwen35/qwen35moe/qwen4exp) also restore their conv + gated-delta-
        /// net state and replay the committed tail through forward(); when a
        /// snapshot saved by saveRecurrentSnapshot() covers the rollback the
        /// replay starts at the snapshot instead of position 0.  Needs the CPU
        /// cache and the CUDA engine position (when the GPU owns the session)
        /// to be rewound together.
        void truncateKVCache(size_t newPos);

        /// @brief True when this architecture keeps recurrent state (conv +
        /// gated-delta-net / short-conv) that a KV-position rewind alone
        /// cannot restore.
        bool hasRecurrentState() const;

        /// @brief Snapshot the recurrent state at the current position before
        /// a speculative verification forward, so truncateKVCache() can roll
        /// back without replaying from position 0.  Cheap no-op on purely
        /// position-indexed architectures.
        void saveRecurrentSnapshot();

        /// @brief Drop any saved recurrent snapshot (verification finished and
        /// no rollback is needed).
        void clearRecurrentSnapshot();

        /// @brief True when speculative decoding is safe on the active path.
        ///
        /// Full-attention architectures (qwen2, gemma4) whose cache is purely
        /// position-indexed, plus hybrid linear-attention models (qwen35,
        /// qwen35moe) with a recurrent-state snapshot wired, and deepseek2
        /// whose MLA latent cache is position-indexed.  Also false when the
        /// CUDA dense path fell back to a one-row logits scratch
        /// (computeAllLogits over a batch could not fill every row).  Qwen4 is
        /// excluded on every path until its explicit speculative path passes
        /// the greedy parity test (it fails on the default, legacy and
        /// single-card paths even with the token CUDA graph disabled).
        bool speculativeSupported() const;

        /// @brief True when speculative decoding is on by default for this
        /// architecture (verified faster or neutral on its canonical path:
        /// qwen2, gemma4).  qwen35 / qwen35moe / deepseek2 support it
        /// (speculativeSupported() is true) but their multi-token verification
        /// path measured slower than single-token decode on the benchmark
        /// protocol, so they require an explicit opt-in.  Qwen4 is currently
        /// excluded: its speculative row is slower and its explicit path fails
        /// the greedy parity test on the default, legacy and single-card paths
        /// even with the token CUDA graph disabled.
        bool speculativeDefaultEnabled() const;

        /// @brief True when the checkpoint carries a native MTP head
        /// (nextn.* weights) and the current path captured the target hidden
        /// rows needed to drive it (qwen35 / qwen35moe / qwen4exp).
        bool mtpAvailable() const;

        /// @brief Reset the native MTP drafter's KV cache and pending hidden
        /// state (called from clearKVCache()).
        void mtpReset();

        /// @brief Enable target hidden-row capture for the native MTP drafter.
        /// Capture is off by default so the normal paths keep their exact
        /// numerics and pay no copy; the MTP opt-in turns it on.
        void setMtpCapture(bool on);

        /// @brief Feed the newly committed target tokens to the MTP block so
        /// its own KV cache matches the target prefix.  `newTokens` is the
        /// number of tokens from the last forward() that were committed;
        /// returns false when no hidden capture is available (the caller then
        /// keeps the N-gram drafter).
        bool mtpSyncCommitted(size_t newTokens);

        /// @brief Draft up to maxDraft tokens following `pendingToken` using
        /// the MTP head.  Returns an empty vector when the MTP head is not
        /// ready (caller falls back to the N-gram drafter).
        std::vector<int32_t> mtpDraft(int32_t pendingToken, uint32_t maxDraft);

        /// @brief True when the CUDA dense engine's logits scratch holds a
        /// single row only (VRAM pressure); a multi-row all-logits forward
        /// then cannot populate rows 0..seqLen-2.
        bool gpuLogitsCapOneRow() const;

        /// @brief Rewind the CUDA engine's KV write position.
        void gpuTruncateKV(size_t newPos);

        /// @brief Snapshot / restore the CUDA engine's recurrent (qwen35
        /// gated-delta-net + conv) state for speculative rollback.
        bool gpuSnapshotRecurrent();
        bool gpuRestoreRecurrent();

        /// @brief gemma4 resident GPU decode: empty when the device path is
        /// unavailable, the caller then runs the CPU loop.
        tinycoder::Array<float> forwardGemma4Gpu(const std::vector<int32_t> &tokens,
                                                 bool computeAllLogits);
        /// @brief Muse-Glimmer resident GPU forward (empty when unavailable).
        /// `mediaRows`/`mediaPositions` optionally override the token embeddings
        /// for the vision feature rows at those absolute positions.
        tinycoder::Array<float> forwardMuseGpu(
                const std::vector<int32_t> &tokens, bool computeAllLogits,
                const std::vector<float> *mediaRows = nullptr,
                const std::vector<int32_t> *mediaPositions = nullptr);

        /// @brief Muse image input: encode each raw RGB image, then forward the
        /// token stream with the vision features replacing the `imageTokenId`
        /// embedding rows. Requires CUDA and a Muse target checkpoint.
        tinycoder::Array<float> forwardMedia(
                const std::vector<int32_t> &tokens,
                const std::vector<std::vector<uint8_t>> &images, uint32_t width,
                uint32_t height, bool computeAllLogits);

        /// @brief Muse video input: caller supplies the 2 fps RGB frames and the
        /// token stream carrying the video special tokens; the frames are
        /// preprocessed, encoded, and their features replace the video-token
        /// embeddings. Requires CUDA and a Muse target checkpoint.
        tinycoder::Array<float> forwardVideo(
                const std::vector<int32_t> &tokens,
                const std::vector<std::vector<uint8_t>> &frames, uint32_t width,
                uint32_t height, bool computeAllLogits);

        /// @brief Debug: get dequantized embedding for a token.
        std::vector<float> debugGetEmbedding(int32_t tokenId) const {
            if (tokenId >= 0 &&
                tokenId < static_cast<int32_t>(quantizedEmbeddings_.vocabSize)) {
                return quantizedEmbeddings_.getRow(tokenId);
            }
            return {};
        }

        /// @brief Debug: get const reference to layer weights.
        const std::vector<LayerWeights> &debugGetLayers() const { return layers_; }

        /// @brief Debug: get the final RMSNorm weights (hiddenSize floats).
        const float *debugFinalNorm() const {
            return finalNorm_.empty() ? nullptr : finalNorm_.data();
        }

        /// @brief Debug: get the quantized separate LM head matrix (empty if tied).
        const QuantizedMatrix &debugGetLMHead() const { return lmHead_; }

        /// @brief Dory2's model-level loop-seam weights, for the resident GPU
        /// engine's build step (the per-block weights come from debugGetLayers).
        struct DoryGlobals {
            const QuantizedMatrix *condUp = nullptr;
            const QuantizedMatrix *condDown = nullptr;
            const QuantizedMatrix *entryGamma = nullptr;
            const QuantizedMatrix *entryBeta = nullptr;
            const QuantizedMatrix *exitGate = nullptr;
            const QuantizedMatrix *inputMix = nullptr;
            const QuantizedMatrix *stateUpdate = nullptr;
            const tinycoder::Array<float> *condUpBias = nullptr;
            const tinycoder::Array<float> *condDownBias = nullptr;
            const tinycoder::Array<float> *entryGammaBias = nullptr;
            const tinycoder::Array<float> *entryBetaBias = nullptr;
            const tinycoder::Array<float> *exitGateBias = nullptr;
            const tinycoder::Array<float> *inputMixBias = nullptr;
            const tinycoder::Array<float> *stateUpdateBias = nullptr;
            const tinycoder::Array<float> *entryNorm = nullptr;
            const tinycoder::Array<float> *stateAlpha = nullptr;
            bool lmHeadTied = false;
        };
        DoryGlobals doryGlobals() const {
            DoryGlobals g;
            g.condUp = &doryCondUp;
            g.condDown = &doryCondDown;
            g.entryGamma = &doryEntryGamma;
            g.entryBeta = &doryEntryBeta;
            g.exitGate = &doryExitGate;
            g.inputMix = &doryInputMix;
            g.stateUpdate = &doryStateUpdate;
            g.condUpBias = &doryCondUpBias;
            g.condDownBias = &doryCondDownBias;
            g.entryGammaBias = &doryEntryGammaBias;
            g.entryBetaBias = &doryEntryBetaBias;
            g.exitGateBias = &doryExitGateBias;
            g.inputMixBias = &doryInputMixBias;
            g.stateUpdateBias = &doryStateUpdateBias;
            g.entryNorm = &doryEntryNorm;
            g.stateAlpha = &doryStateAlpha;
            g.lmHeadTied = lmHeadTied_;
            return g;
        }

        /// @brief Shared qwen4 Q6_K LM head on the device.  The target token and
        /// verification-batch heads and the native MTP draft head use this.
        gpu::Qwen4LmHeadStatus qwen4GpuLmHeadDev(const float *devHidden,
                                                 uint32_t nRows,
                                                 float *hostLogits,
                                                 std::string &errMsg);
        gpu::Qwen4LmHeadStatus qwen4GpuLmHeadHost(const float *hostHidden,
                                                  uint32_t nRows,
                                                  float *hostLogits,
                                                  std::string &errMsg);
        /// @brief True when the Stage 1 GPU head is enabled and the qwen4 GPU
        /// path has run for this model.  The target call sites additionally
        /// require their own device front and no host dump/trace.
        bool qwen4GpuHeadRequested() const;

        /// @brief Debug: gemma4 per-layer-input tensors (empty when the
        /// checkpoint has no per-layer inputs).
        const QuantizedMatrix &debugPerLayerTokEmbd() const { return perLayerTokEmbd; }
        const QuantizedMatrix &debugPerLayerModelProj() const { return perLayerModelProj; }
        const float *debugPerLayerProjNorm(uint32_t *n = nullptr) const {
            if (perLayerProjNorm.empty()) return nullptr;
            if (n != nullptr) *n = static_cast<uint32_t>(perLayerProjNorm.size());
            return perLayerProjNorm.data();
        }

        /// @brief Debug: get const reference to quantized embeddings.
        const QuantizedEmbedding &debugGetEmbeddings() const {
            return quantizedEmbeddings_;
        }

        /// @brief Debug: run full forward pass with per-layer intermediate state
        /// dumps. Prints token embedding, after each layer's attention+residual,
        /// after each layer's FFN+residual, after final norm, and final logits.
        /// @param tokenId Input token ID
        /// @return Logits vector (size vocabSize)
        std::vector<float> debugForwardWithDumps(int32_t tokenId);

        /// @brief Debug: run forward pass and return both the final hidden state
        /// (after all layers + final RMSNorm) and the logits.
        /// @param tokenId Input token ID
        /// @return Pair of (hidden_state, logits), each a vector of floats
        std::pair<std::vector<float>, std::vector<float>>
        debugForwardWithHidden(int32_t tokenId);

        /// @brief Debug: run multi-token forward pass and return both the final
        /// hidden state (after all layers + final RMSNorm) and the logits for
        /// each token position.
        /// @param tokens Input token IDs
        /// @return Pair of (hidden_states, logits), each a vector of floats.
        ///         hidden_states has size seqLen * hiddenSize
        ///         logits has size seqLen * vocabSize
        std::pair<std::vector<float>, std::vector<float>>
        forwardWithHidden(const std::vector<int32_t> &tokens);

        /// @brief Debug: run multi-token forward pass and return only the final
        /// hidden state (after all layers + final RMSNorm), WITHOUT computing the
        /// expensive LM head. This is useful for comparing hidden states with
        /// @param tokens Input token IDs
        /// @return Hidden state vector of size seqLen * hiddenSize
        std::vector<float> forwardHiddenOnly(const std::vector<int32_t> &tokens);

        /// @brief Debug: run multi-token forward pass and return per-layer hidden
        /// states (after each layer's FFN residual, before final RMSNorm).
        /// @param tokens Input token IDs
        /// @return Vector of per-layer hidden states, each of size seqLen * hiddenSize.
        ///         Index 0 = after layer 0 FFN residual, ..., index nLayers-1 = after last layer FFN residual.
        std::vector<std::vector<float>>
        forwardWithPerLayerStates(const std::vector<int32_t> &tokens);

        /// @brief Debug: run the Muse CPU forward path and return the raw
        /// residual entering each requested layer for every token. This is a
        /// test-only reference for the GPU target taps; it forces the CPU path
        /// and leaves the model's K/V cache at the processed prompt.
        std::vector<std::vector<float>>
        debugMuseLayerInputs(const std::vector<int32_t> &tokens,
                             const std::vector<uint32_t> &layers);

        /// Debug: prompt-prefill attention chunk counts
        /// {tensor-core chunks, FMA chunks}, cumulative since the Resident
        /// build and summed across the two split stages. Decode and all-logits
        /// verification are not counted.
        std::pair<uint64_t, uint64_t> debugMuseAttentionChunks() const;

        /// Two-card split prefill chunk counters: {pipeline chunks, sequential
        /// chunks}, cumulative since the split Resident build. Tail tokens are
        /// not counted.
        std::pair<uint64_t, uint64_t> debugMuseSplitPipelineChunks() const;

        /// Number of Muse LM-head invocations since process start.  A prompt
        /// prefill must contribute one, regardless of its chunk/tail shape.
        uint64_t debugMuseHeadCalls() const;

        /// Number of C2 tensor-parallel prefill/decode entries since the TP
        /// bridge was built; zero when the mode is off or the ordered path ran.
        uint64_t debugMuseTpChunks() const;

        /// DFlash-2 drafter bridge on the second card. Available only for the
        /// Muse target; the no-CUDA build returns unavailable/false.
        bool dflashAvailable() const;
        bool setDflashCapture(bool on);
        bool dflashSyncCommitted(size_t committedRows);
        std::vector<int32_t> dflashDraft(int32_t pendingToken, uint32_t maxDraft);
        void dflashReset();
        /// Test-only raw target-embedding probe (no input norm).
        std::vector<float> debugDflashEmbedRaw(int32_t token);
        /// Test-only feature/ring probes for the target context.
        std::vector<float> debugDflashFeatures(const std::vector<float> &taps,
                                               uint32_t rows, uint32_t pos,
                                               uint32_t layer,
                                               std::vector<float> &k,
                                               std::vector<float> &v);
        bool debugDflashIngestHostTaps(const std::vector<float> &taps, uint32_t rows,
                                       uint32_t pos);
        size_t debugDflashValidEnd() const;
        bool debugDflashAnchorValid(uint32_t anchorPos) const;
        std::vector<float> debugDflashRingK(uint32_t layer, uint32_t head,
                                            uint32_t pos) const;
        std::vector<float> debugDflashRingV(uint32_t layer, uint32_t head,
                                            uint32_t pos) const;
        bool debugDflashDraftLayer(const std::vector<float> &hidden, uint32_t rows,
                                   uint32_t pos0, uint32_t layer,
                                   std::vector<float> &out);
        bool debugDflashConvProj(const std::vector<float> &norm, uint32_t rows,
                                 uint32_t layer, bool ffn,
                                 std::vector<float> &out);
        size_t debugDflashTargetDeferredRows() const;

        /// @brief Debug: run multi-token forward pass token-by-token. Processes tokens one at a time with KV
        /// cache, instead of batched prefill with causal masking. This isolates
        /// whether batched prefill is the source of divergence from the reference.
        /// @param tokens Input token IDs
        /// @return Pair of (per-layer hidden states for last token, logits for last token).
        ///         per-layer hidden states: vector of nLayers vectors, each of size hiddenSize.
        ///         logits: vector of size vocabSize.
        std::pair<std::vector<std::vector<float>>, std::vector<float>>
        forwardTokenByToken(const std::vector<int32_t> &tokens);

        /// @brief Debug: run qwen35 token-by-token (exactly the shared math of
        /// forward()) and snapshot the hidden state after EVERY layer for the
        /// LAST processed token. Used to localize where SIMD-vs-scalar drift
        /// first appears and to detect hidden-state norm pathologies (explosion
        /// / collapse) that indicate a shared-math bug rather than kernel noise.
        /// @param tokens Input token IDs
        /// @return per-layer hidden states (after each layer's FFN residual),
        ///         vector of nLayers vectors, each of size hiddenSize.
        ///         Obeys the TINYCODER_FORCE_SCALAR / setForceScalarForTest flag.
        std::vector<std::vector<float>>
        debugQwen35PerLayer(const std::vector<int32_t> &tokens);

        // Each entry is {name, values}: attn_norm, linear_attn_qkv_mixed, z,
        // beta_sigmoid, a_softplus, gate, conv_output_raw, conv_output_silu,
        // q_conv_predelta, k_conv_predelta, v_conv_predelta, attn_output,
        // final_output, linear_attn_out, attn_residual, attn_post_norm,
        // ffn_out, post_ffn.
        std::vector<std::pair<std::string, std::vector<float>>>
        debugQwen35Layer0Intm(const std::vector<int32_t> &tokens);

        // Uses the SAME math as forwardWithPerLayerStates (rpmsNormInPlace/
        // matMulVec/deqMatMulVecF16 + attentionFused). Entries: attn_norm-0,
        // Qcur-0, Kcur-0, Vcur-0, attn_out-0, attn_proj-0, ffn_inp-0,
        // ffn_norm-0, ffn_gate-0, ffn_up-0, ffn_silu-0, ffn_out-0, l_out-0.
        std::vector<std::pair<std::string, std::vector<float>>>
        debugQwen2Layer0Intm(const std::vector<int32_t> &tokens);

        /// @brief Estimate memory required to load the model from a GGUF file.
        /// @param modelPath Path to the GGUF file
        /// @return Estimated memory in bytes, or 0 if file cannot be read
        static uint64_t estimateMemory(const std::string &modelPath);

        /// @brief Sample next token from logits.
        int32_t sampleToken(const tinycoder::Array<float> &logits,
                            const InferenceParams &params);

        /// @brief Apply temperature and top-p (nucleus) filtering.
        tinycoder::Array<float> applySamplingParams(const tinycoder::Array<float> &logits,
                                                    const InferenceParams &params);

        /// @brief Build prefill tokens from prompt.
        std::vector<int32_t> tokenize(const std::string &prompt);

        /// @brief Text form of token ids (for probes and CLIs).
        std::string detokenize(const std::vector<int32_t> &tokens) const {
            return tokenizer_.decode(tokens);
        }

        /// @brief True if the token is an end-of-generation token.
        bool isEogToken(int32_t token) const { return tokenizer_.isEogToken(token); }

        /// @brief Format a chat prompt using the model's chat template.
        /// @param messages Vector of {role, content} pairs (e.g., {"user", "Hello"})
        /// @param addGenerationPrompt Whether to append the assistant prefix
        /// @return Formatted prompt string
        std::string formatChat(const std::vector<std::pair<std::string, std::string>> &messages,
                               bool addGenerationPrompt = true) const;

        /// @brief Compute MoE FFN for Gemma4 architecture.
        /// Routes tokens to top-k experts, computes expert FFN, and combines outputs.
        /// @param ffnNorm Input to the MoE FFN (seqLen x hiddenSize)
        /// @param ffnOut Output buffer (seqLen x hiddenSize)
        /// @param seqLen Number of tokens
        /// @param hiddenSize Hidden dimension
        /// @param intermediateSize FFN intermediate dimension (per-expert)
        /// @param w Layer weights containing MoE tensors
        void computeGemma4MoE(const float *ffnNorm, float *ffnOut,
                              uint32_t seqLen, uint32_t hiddenSize,
                              uint32_t intermediateSize,
                              const LayerWeights &w) const;

        /// @brief Compute MoE FFN for Qwen35MoE architecture.
        /// Routes tokens to top-k experts, computes expert FFN + shared expert, and combines outputs.
        /// @param ffnNorm Input to the MoE FFN (seqLen x hiddenSize)
        /// @param ffnOut Output buffer (seqLen x hiddenSize)
        /// @param seqLen Number of tokens
        /// @param hiddenSize Hidden dimension
        /// @param intermediateSize FFN intermediate dimension (per-expert)
        /// @param w Layer weights containing MoE tensors
        /// @param layer Layer index (used to record router usage into the
        ///        moeUsageCounts_ table during the Option-D profiling pass;
        ///        UINT32_MAX = profiling off for callers without a layer).
        void computeQwen35MoE(const float *ffnNorm, float *ffnOut,
                              uint32_t seqLen, uint32_t hiddenSize,
                              uint32_t intermediateSize,
                              const LayerWeights &w,
                              uint32_t layer = 0xFFFFFFFFu) const;

        /// @brief Compute the ROUTED top-k expert FFN for Qwen35MoE: CPU-side
        /// ROUTER (fp32 ffnGateInpMoe @ ffnNorm — reference math, bit-identical
        /// for batch AND single-token prefills) + softmax + top-k +
        /// renormalization + the 8 routed experts (NO shared expert — that
        /// runs on the GPU in the hybrid CPU-expert mode).
        /// The expert FFN parallelizes over (token, expert-rank) pairs via the
        /// ThreadPool so even single-token decode uses all 8 threads.
        /// @param ffnNorm Post-attn RMSNorm input (seqLen * hiddenSize)
        /// @param ffnOut output (seqLen * hiddenSize)
        /// @param seqLen number of tokens
        /// @param hiddenSize hidden dimension
        /// @param w Layer weights containing the expert tensors
        void computeQwen35MoEFromLogits(const float *ffnNorm, float *ffnOut,
                                        uint32_t seqLen, uint32_t hiddenSize,
                                        const LayerWeights &w) const;

        /// @brief CPU-side ROUTER ONLY for the qwen35moe hybrid: fp32
        /// ffnGateInpMoe @ ffnNorm + softmax + top-k + renormalization, writing
        /// the selected (expertIdx, weight) tables WITHOUT running the expert
        /// FFNs (those run on the GPU through the expert cache).  Bit-identical
        /// to computeQwen35MoEFromLogits' selection for the same norm.
        /// @param ffnNorm Post-attn RMSNorm input (seqLen * hiddenSize)
        /// @param seqLen number of tokens
        /// @param hiddenSize hidden dimension
        /// @param w Layer weights containing the router
        /// @param expertIdxOut [seqLen * expertUsed] selected expert ids
        /// @param expertWgtOut  [seqLen * expertUsed] renormalized weights
        void computeQwen35MoERouterOnly(const float *ffnNorm, uint32_t seqLen,
                                        uint32_t hiddenSize,
                                        const LayerWeights &w,
                                        int32_t *expertIdxOut,
                                        float *expertWgtOut) const;

        /// @brief Static-resident-expert split (Option D): compute ONLY the
        /// routed experts that are NOT resident on the GPU and write their
        /// UNWEIGHTED down vectors into the per-(token, rank) table
        /// downOut[token][rank][hidden].  Resident ranks are left ZERO — the
        /// GPU computes those from its static arenas into the SAME table, and
        /// the single accumulation pass (in exact CPU rank order) runs on the
        /// GPU, so the mixed contributions are bit-exact with the full-CPU
        /// reference.  The router tables (expertIdx/expertWgt) must already be
        /// computed by the caller.
        /// @param ffnNorm Post-attn RMSNorm input (seqLen * hiddenSize)
        /// @param downOut [seqLen * expertUsed * hiddenSize] per-rank down
        ///        table; resident rows left untouched (caller pre-zeroes)
        /// @param seqLen number of tokens
        /// @param hiddenSize hidden dimension
        /// @param w Layer weights containing the expert tensors
        /// @param expertIdx [seqLen * expertUsed] selected expert ids
        /// @param expertWgt [seqLen * expertUsed] renormalized weights
        /// @param residentMask  bitmask words over expertCount: bit e set ==
        ///        resident on GPU; maskWords = ceil(expertCount/64)
        void computeQwen35MoENonResident(const float *ffnNorm, float *downOut,
                                         uint32_t seqLen, uint32_t hiddenSize,
                                         const LayerWeights &w,
                                         const int32_t *expertIdx,
                                         const float *expertWgt,
                                         const uint64_t *residentMask,
                                         uint32_t maskWords) const;

        /// @brief Record expert usage for the static-resident profiling pass
        /// (Option D policy builder).  When enabled (TINYCODER_MOE_PROFILE=1),
        /// every routed expert selection adds to the per-expert counters.
        /// const: the counters are mutable (empty = profiling off), so this is
        /// callable from the const computeQwen35MoE path.
        void recordMoEUsage(uint32_t layer, const int32_t *expertIdx,
                            uint32_t seqLen) const;

    private:
        /// @brief Core forward implementation (dispatches by architecture);
        /// forward() wraps it to keep the recurrent-state token history in
        /// sync for hybrid architectures.
        tinycoder::Array<float> forwardImpl(const std::vector<int32_t> &tokens,
                                            bool computeAllLogits);

        // ---- Native MTP (multi-token prediction) drafter ----
        bool mtpHeadCandidate() const;
        uint32_t mtpLayerIndex() const;
        void mtpBeginCapture(uint32_t rows, uint32_t width);
        void mtpCaptureRows(const float *rows, uint32_t rowsCount, uint32_t width);
        void mtpStepQwen35(int32_t token, const float *hIn, size_t pos,
                           float *hOut, float *logitsOut, bool computeLogits);
        void mtpStepQwen4(int32_t token, const float *hIn, size_t pos,
                          float *hOut, float *logitsOut, bool computeLogits,
                          float *headMixOut = nullptr);
        void computeLmHeadRow(const float *hiddenRow, float *logitOut);
        /// @brief Record tokens accepted by a successful forward for the
        /// hybrid recurrent-state history used by truncateKVCache().
        void recordHybridHistory(const std::vector<int32_t> &tokens,
                                 size_t posBefore);
        /// @brief Zero KV + recurrent state (no RNG reset) for a full replay
        /// from position 0 in truncateKVCache().
        void resetHybridStateForReplay();

        // ---- Model weights (stored in native quantized format) ----

        // Persistent model-file loader (GGUFLoader for .gguf, EXL3Loader for an
        // EXL3/HF safetensors checkpoint) that owns the backing store for the
        // weight tensors. Must be declared BEFORE every weight field whose
        // AlignedVector buffers are set to EXTERNAL (non-owning) mode via
        // setExternal(): members are destroyed in reverse declaration order, so
        // this loader outlives all the QuantizedMatrix/QuantizedEmbedding
        // buffers that borrow pointers into its mmap, and the backing store is
        // only released after every borrowed buffer is gone.
        std::unique_ptr<IModelLoader> weightLoader_;
        std::unique_ptr<Glm5Engine> glm5_;

        QuantizedEmbedding quantizedEmbeddings_;
        std::vector<LayerWeights> layers_;

        // Final norm (F32)
        tinycoder::Array<float> finalNorm_;// hiddenSize

        // ---- Inkling-2-Mini (looped MoE) model-level extras ----
        tinycoder::Array<float> inklingTokNorm_;       // token_embd_norm (hidden)
        tinycoder::Array<float> inklingOutputResQuery_;// output_res_query (hidden)
        // Expanded (Unsloth) layout only: 2 queries per core block, grouped
        // globally as [block][2][hidden].  Empty on the mainline layout, which
        // stores a 4-row loop_msg_query on each core block.
        tinycoder::Array<float> inklingLoopResQuery_;  // [2*(loopEnd-loopStart), hidden]
        tinycoder::Array<float> inklingLoopKvResQuery_;// [2*(loopEnd-loopStart), hidden]
        // Short-convolution history per KV slot: active channels x (n_conv-1).
        std::vector<std::vector<float>> inklingConvState_;

        // ---- NVIDIA-Nemotron-Labs Dory2.0-4B loop-level weights ----
        // The loop seam and the per-loop conditioning share one 256-wide
        // conditioning vector: loopCondUp/Down build it, entry/exit mix the
        // state between passes, and each block's loop_gamma/beta/gate and
        // low-rank adapter apply it inside the block.
        QuantizedMatrix doryCondUp;    // 2*nCond -> nCond
        QuantizedMatrix doryCondDown;  // nCond -> nCond
        QuantizedMatrix doryEntryGamma;// nCond -> hidden
        QuantizedMatrix doryEntryBeta;
        QuantizedMatrix doryExitGate;
        QuantizedMatrix doryInputMix;
        QuantizedMatrix doryStateUpdate;// hidden -> hidden
        tinycoder::Array<float> doryCondUpBias;
        tinycoder::Array<float> doryCondDownBias;
        tinycoder::Array<float> doryEntryGammaBias;
        tinycoder::Array<float> doryEntryBetaBias;
        tinycoder::Array<float> doryExitGateBias;
        tinycoder::Array<float> doryInputMixBias;
        tinycoder::Array<float> doryStateUpdateBias;
        tinycoder::Array<float> doryEntryNorm; // hidden
        tinycoder::Array<float> doryStateAlpha;// hidden
        // Per virtual GDP occurrence: conv history [(kernel-1)*convChannels]
        // and the transposed delta state [nVHeads][sv][sk] (row j = S[:,j]).
        std::vector<std::vector<float>> doryConvState_;
        std::vector<std::vector<float>> doryGdnState_;
        // Loop conditioning is constant for a given loop count, so the
        // per-block gamma/beta/gate/adapter-gate vectors (and the seam vectors)
        // are computed once and reused for every token.  Without this cache the
        // 52 blocks' Q2_K conditioning matvecs ran on the scalar path once per
        // token per layer -- the dominant CPU decode cost.
        std::vector<float> doryCacheEntryGamma_;
        std::vector<float> doryCacheEntryBeta_;
        std::vector<float> doryCacheEntryMix_;
        std::vector<float> doryCacheExitGate_;
        std::vector<float> doryCacheLayerGamma_;
        std::vector<float> doryCacheLayerBeta_;
        std::vector<float> doryCacheLayerGate_;
        std::vector<float> doryCacheAdapterGate_;
        std::vector<float> doryCacheAlpha_;
        uint32_t doryCacheLoops_ = 0;
        bool doryCacheReady_ = false;
        /// Fill the condition caches for this model's loop count.
        bool buildDoryConditionCache();

        // LM head (quantized, or tied with embeddings)
        QuantizedMatrix lmHead_;
        bool lmHeadTied_ = true;

        // ---- Prism Hadamard-fold state (Ternary-Bonsai-2-27B PQ2_0) ----
        // When config_.prismFold is set the model's linear weights were stored
        // folded: W_folded = W @ (H S P). At inference the small activation fed
        // to each folded projection is transformed by applyPrismTransform
        // (P then S then H) so the untouched PQ2_0 weights still reproduce the
        // primal output y = W_folded @ (H S P x) = W x. The token-embedding
        // table is stored latent (rotated); its looked-up rows are restored with
        // the inverse transform (H then S) in QuantizedEmbedding::getRow. Sign
        // vectors are keyed by input width (5120/6144/17408); signFor() returns
        // nullptr for a width folded in identity sign mode.
        bool prismFold_ = false;
        uint32_t prismBlockSize_ = 0;
        bool prismGdnVGrouped_ = false;
        // Sign vectors keyed by input width. signFor() returns nullptr for
        // a width with no sign vector (folded in identity sign mode).
        std::unordered_map<uint32_t, std::vector<float>> prismSigns_;
        // Names of the folded weights (prism.hadamard.weight_names); used to set
        // QuantizedMatrix::foldedWeight at load.
        std::vector<std::string> prismWeightNames_;

        /// @brief Sign vector for an input width, or nullptr (identity mode).
        /// The Prism metadata provides exact per-width sign vectors for every
        /// folded width (5120 hidden, 6144 ssm inner, 17408 FFN intermediate).
        const float *signFor(uint32_t width) const {
            auto it = prismSigns_.find(width);
            return it == prismSigns_.end() || it->second.empty()
                           ? nullptr
                           : it->second.data();
        }

        // Plan §3: pre-quantized Q8_K copy of the separate (non-tied) LM head.
        // The LM head mat-vec is the largest single memory read per token
        // (vocabSize × hiddenSize); Q8_K stores 256 int8 values + a block scale
        // per 256-element block, and the dot products run through the
        // _mm256_maddubs_epi16 int8 kernels with the hidden vector quantized
        // once per token (reused across all vocab rows). Built at load time in
        // buildDequantizedEmbeddings() when the LM head is separate.
        // Layout: [row][blocksPerRow] with blocksPerRow = (hiddenSize+255)/256.
        std::vector<Q8KBlock> lmHeadQ8K_;

        // Pre-dequantized embedding matrix for fast LM head (populated during load)
        DequantizedEmbedding dequantizedEmbeddings_;

        // P0 (BENCHMARK_REPORT §5/P0) LM-head top-k pruning metadata. For a
        // separate (non-tied) LM head, per-16-element-subgroup dequantized
        // (min,max) bounds built at load time. K-quants store a per-16-element
        // scale, so per-16 bounds are tight (candidate set approximates top-K),
        // enabling the pruning pass to compute exact top-K candidates without
        // reading the full large LM head every token.
        // Layout: [row][blocksPerRow][SCG (=16)][min,max].
        std::vector<float> lmHeadBounds_;// [row][block][sub][min,max]
        uint32_t lmHeadBoundsBlocksPerRow_ = 0;
        uint32_t lmHeadBoundsSubgroupsPerBlock_ = 0;

        // P0 pruning scratch buffers (reused across forward() calls to avoid
        // per-token heap allocation for the 151,936-element vocab arrays).
        mutable std::vector<float> topKScratchBounds_;// per-vocab-row [lower,upper] (stride 2, size 2*vocabSize)
        mutable std::vector<float> topKScratchSort_;  // copy for nth_element (size vocabSize)
        mutable std::vector<uint32_t> topKCandidates_;// candidate vocab indices
        mutable std::vector<float> topKScratchSumPos_;// per-subgroup positive-sum of hidden
        mutable std::vector<float> topKScratchSumNeg_;// per-subgroup negative-sum of hidden
        mutable std::vector<float> topKScratchDotBuf_;// per candidate exact-dot scratch (size cols)

        // Sampling scratch (reused across tokens to avoid per-token heap
        // allocations for the 151,936-element vocab arrays; see
        // ModelSampling.cpp). The top-K/top-P pipelines in applySamplingParams
        // use this reused pair vector instead of allocating a fresh 1.2 MB
        // std::vector<std::pair<float,uint32_t>> on every sampling call.
        mutable std::vector<std::pair<float, uint32_t>> samplingTopPairs_;

        // One-shot P0 pruning request consumed by the next single-token forward().
        // Set by the 4-arg forward(...,pruneTopK) overload before delegating to the
        // core forward(); cleared afterward.
        int32_t pendingPruneTopK_ = 0;
        const std::vector<int32_t> *pendingForceInclude_ = nullptr;
        bool pendingPruneActive_ = false;

        // Cooperative cancellation: armed per tc_engine_generate call and
        // consulted inside forward()'s per-layer loop and generate()'s
        // per-token loop. aborted_ latches the first true result so the
        // predicate is not re-invoked (and stays true after generation ends).
        AbortPredicate abortPredicate_;
        mutable bool aborted_ = false;

        // Once P0 pruning is observed to be ineffective for this model/LM-head
        // (candidate set stays ~ the full vocab because the per-subgroup interval
        // [min,max] bounds are too loose to shrink it for K-quants), pruning is
        // disabled permanently so the 5-pass machinery stops adding per-token
        // overhead. See BENCHMARK_REPORT §7.5.
        mutable bool lmHeadPruneUseless_ = false;

        /// @brief Sentinel for pruned (non-candidate) logit rows.
        static constexpr float kPrunedLogitSentinel = -1e30f;

        // ---- Runtime state ----
        bool loaded_ = false;
        ModelConfig config_;
        std::string modelPath_;
        /// Set when a forward was refused because it would not fit the window.
        bool contextFull_ = false;
        /// Set when the *device* engine refused for the same reason; keeps the
        /// GPU->CPU fallback from retrying a request the window cannot hold.
        bool gpuContextFull_ = false;
        /// Caller's window request, kept across the loader overwrites of config_.
        uint32_t requestedSeqLen_ = 0;
        /// Caller's CPU thread request, kept across the loader overwrites too.
        uint32_t requestedThreads_ = 0;
        /// Last generate() outcome, readable through lastGenerateStatus/Error.
        GenerateStopReason lastGenerateStatus_ = GenerateStopReason::Error;
        std::string lastGenerateError_;
        /// Last forward() error, readable through lastForwardError().
        std::string lastForwardError_;
        // Test-only seams used by unit tests (ModelReviewTest): 0 means no
        // fault (1 = empty logits, 2 = truncated logits), and a negative forced
        // token disables the sampler override.  Both are inactive in normal use.
        int forwardFaultForTest_ = 0;
        int32_t forcedSampleTokenForTest_ = -1;
        /// How the granted window was decided; printed once at load.
        detail::ContextPlan contextPlan_{};
        Tokenizer tokenizer_;

        // Persistent 32-bit RNG for sampling (mt19937)
        std::mt19937 rng_;
        uint32_t rngSeed_ = 0;
        bool rngInitialized_ = false;

        // KV cache: [numLayers][2][maxSeqLen x numKVHeads x headDim]
        /// Host K/V allocation window: slots [hostKvBaseSlot_, +hostKvCount_)
        /// of the device-style slot map, i.e. the attention layers at or after
        /// hostKvFirst_.  Nothing is allocated until a CPU-path forward needs it.
        uint32_t hostKvFirst_ = 0;
        uint32_t hostKvBaseSlot_ = 0;
        uint32_t hostKvCount_ = 0;
        bool hostKvReady_ = false;

        struct KVCache {
            tinycoder::Array<float> k;// numLayers x maxSeqLen x numKVHeads x headDim
            tinycoder::Array<float> v;// numLayers x maxSeqLen x numKVHeads x headDim
            size_t pos = 0;           // Current write position

            // SSM state for Qwen35MoE architecture (per-layer)
            // convBuf: [numLayers][ssmConvKernel - 1] (past conv1d inputs)
            std::vector<std::vector<float>> ssmConvBuf;
            // ssmState: [numLayers][ssmInnerSize * ssmStateSize] (SSM hidden state)
            std::vector<std::vector<float>> ssmState;

            // ---- Qwen35 (dense, gated delta net) recurrent state ----
            // conv_state: [numLayers][(ssmConvKernel-1) * convChannels] where
            //   convChannels = 2*ssmStateSize*ssmGroupCount + ssmInnerSize
            std::vector<std::vector<float>> q35ConvState;
            // gdn_state: [numLayers][ssmInnerSize * (ssmInnerSize/nVHeads)] flattened
            //   gated-delta state — per value-head a square matrix of size
            //   headV = ssmInnerSize / ssmTimeStepRank (128x128 for Qwen3.8-27B).
            std::vector<std::vector<float>> q35GdnState;

            // Per-layer K/V cache widths. Zero for non-attention layers (the
            // qwen35 recurrent layers never touch the KV cache). The generic
            // qwen35 path allocates numKVHeads*headDim per row for every layer,
            // but a Prism (full-attention-every-layer) model lets recurrent
            // layers use zero width, shrinking the cache to the 64 attention
            // layers only. kvStrideK/L is the layer's slot stride in elements.
            std::vector<uint64_t> kvStrideK;
            std::vector<uint64_t> kvStrideV;
        };
        KVCache kvCache_;
        // Tokens whose KV is resident from the previous generate() prompt.
        // Used to reuse a common prompt prefix across server requests.
        std::vector<int32_t> lastPromptTokens_;

        // ---- Native MTP drafter state ----
        bool mtpInitialized_ = false;
        bool mtpCaptureRequested_ = false;
        size_t mtpPos_ = 0;
        std::vector<float> mtpPendingH_;
        std::vector<float> mtpKvK_;
        std::vector<float> mtpKvV_;
        uint32_t mtpKvHeads_ = 0;
        uint32_t mtpHeadDim_ = 0;
        uint32_t mtpHiddenWidth_ = 0;
        std::vector<int32_t> lastFwdTokens_;
        std::vector<float> lastFwdHidden_;
        uint32_t lastFwdHiddenWidth_ = 0;
        bool lastFwdHiddenValid_ = false;

        // ---- Hybrid recurrent-state snapshot (speculative rollback) ----
        // Tokens fed to the model so far, used to replay a prefix when no
        // snapshot covers a truncateKVCache() request.
        std::vector<int32_t> hybridHistory_;
        std::vector<std::vector<float>> recSnapConv_;
        std::vector<std::vector<float>> recSnapGdn_;
        std::vector<float> recSnapQwen4Ple_;
        size_t recSnapQwen4Tokens_ = 0;
        std::vector<std::vector<float>> recSnapInkling_;
        size_t recSnapPos_ = 0;
        bool recSnapValid_ = false;

        // Thread pool owned by this model (created in load() from
        // config_.nThreads). Model::forward binds it via
        // ThreadPool::bindCurrent so every kernel in this model's call tree
        // dispatches to this pool instead of the process-wide singleton. Without
        // it, two resident models in one process share dispatch state and cannot
        // both run. Empty until load(); kernels then fall back to the singleton.
        std::unique_ptr<ThreadPool> pool_;

        // ---- Static resident-expert profiling (Option D) ----
        // When TINYCODER_MOE_PROFILE=1 the CPU/GPU hybrid records per-layer
        // routed-expert usage counts here so the adapter can build the
        // static-resident policy (top-K most-used experts per layer).  Cleared
        // by the adapter once the policy is computed and the arenas uploaded.
        // [layers][expertCount] usage counters; empty when profiling is off.
        mutable std::vector<std::vector<uint64_t>> moeUsageCounts_;
        // Resolved resident policy: [layers] of bitmask over expertCount (bit e
        // set == expert e of layer L is permanently resident on the GPU).
        // Empty when no static-resident offload is active.
        std::vector<std::vector<uint64_t>> moeResidentMask_;

        // GPU offload runtime state (opaque).  Only alive when USE_CUDA and the
        // GPU is enabled (default ON; TINYCODER_GPU=0 opts out); the adapter is
        // created lazily on first use.
        // Gemma4 per-layer input tables (Nemotron-3.5-Bolt).  These belong to
        // the CPU forward and must exist in non-CUDA builds too -- placing them
        // inside the USE_CUDA block broke `-DENABLE_CUDA=OFF`.
        QuantizedMatrix perLayerTokEmbd;         // nEmbdPerLayer*numLayers x vocab
        QuantizedMatrix perLayerModelProj;       // nEmbdPerLayer*numLayers x hidden
        tinycoder::Array<float> perLayerProjNorm;// nEmbdPerLayer
        uint32_t nEmbdPerLayer = 0;
        // Qwen4-35B-A3B PLE table: per_layer_token_embd.weight is
        // [perLayerInputDim (128) x sum(head_vocab_sizes) (160,003,584)] and is
        // looked up by (head, n-gram value), not by token id like Gemma4's
        // per-layer inputs.  Kept quantized (IQ4_NL, ~2.3 GB).
        QuantizedMatrix qwen4PerLayerTokEmbd;
        // Head-side hyper-connection (output_hc_*): compresses the final
        // hcCount*hiddenSize stream set to hiddenSize before the LM head.
        QuantizedMatrix qwen4OutputHcUp;          // hcLowRank -> hcCount*hiddenSize
        QuantizedMatrix qwen4OutputHcDown;        // hcCount*hiddenSize -> hcLowRank
        tinycoder::Array<float> qwen4OutputHcNorm;// hcCount*hiddenSize
        // Gemma4 "proportional RoPE": an explicit per-pair frequency factor
        // table (rope_freqs.weight, n_embd_head/2 entries).  ggml multiplies its
        // inverse frequencies by these, so the engine must too -- ignoring them
        // gave the model sharp but meaningless logits.
        std::vector<float> ropeFreqs;
        ModelGPUState *gpuState_ = nullptr;
        // Set once the DeepSeek2 resident GPU graph has completed a forward.
        // That path does not touch the dense GPU adapter, so gpuPathActive()
        // has no other way to know the run is on the GPU -- the bench reported
        // "compute path: CPU" over a real GPU result and refused the numbers.
        bool deepseek2GpuRan_ = false;
        // Same for the gemma4 resident path (NVIDIA-Nemotron-3.5-Bolt): it also
        // bypasses the dense GPU adapter, so gpuPathActive() needs a flag.
        bool gemma4GpuRan_ = false;
        // Same for the Muse-Glimmer resident path.
        bool museGpuRan_ = false;
        // qwen4exp's streamed path: every GEMV runs on the device while the
        // control flow stays on the host.  Without this flag the bench labelled
        // such a run "compute path: CPU" and refused to publish it.
        bool qwen4GpuRan_ = false;
        bool doryGpuRan_ = false;
#ifdef USE_CUDA
        // Hybrid Inkling path: device-cached weights for the projections while
        // the CPU keeps the loop/conv/attention glue.  Null unless
        // TINYCODER_INKLING_GPU=1 and the device is usable.
        std::shared_ptr<gpu::InklingGPU> inklingGpu_;
        // Set once the full-device Inkling graph has completed a forward.  The
        // dense GPU model never uploads these weights, so gpuPathActive() has
        // no other way to know the run is on the GPU -- without this the bench
        // printed "compute path: CPU" over a 1 201 tok/s GPU result.
        bool inklingGpuRan_ = false;
#endif
        // Force the CPU path in forward() even when the GPU engine is enabled
        // and the session is eligible.  Set ONLY by the GPU adapter while it
        // runs the Option-D profiling pass (inside ensureUploadedLocked, with
        // the adapter mutex HELD): Model::forward must not route back into the
        // adapter (gpuForward -> adapter->forward would re-lock the mutex and
        // deadlock).  The latch is advisory-vs-session state, restored by the
        // adapter before it returns.
        bool forceCpuForward_ = false;
        // Test-only Muse layer-input capture for debugMuseLayerInputs().
        std::vector<uint32_t> debugMuseTapLayers_;
        std::vector<std::vector<float>> *debugMuseTapOut_ = nullptr;
        /// @brief Reset ONLY the CPU-side KV + recurrent state (pos, K/V, SSM,
        /// GDN conv/GDN state, RNG — the same body as clearKVCache()): NEVER
        /// touches the GPU engine (no gpuClearKV).  The GPU adapter's Option-D
        /// profiling pass calls this instead of clearKVCache() because the
        /// adapter mutex is held and gpuClearKV would re-enter the adapter
        /// (deadlock).  Must only be called by Model members and the adapter
        /// (friend).
        void resetCpuKVState();

        // Latch: this forward session is currently owned by the GPU engine
        // (GPU KV cache at kvPos_ is authoritative).  Set on the first
        // successful GPU forward of a session (kvCache_.pos == 0), cleared
        // by clearKVCache() and whenever a GPU forward fails (so the session
        // continues on the CPU from the CPU-side KV cache without divergence).
        bool gpuSessionActive_ = false;

        // ---- RoPE tables (P3: plans/prefill_optimization_plan.md) ----
        // Precomputed cos/sin(p * theta^{-2*d/headDim}) for each position p and
        // frequency pair d2 = d/2 in [0, headDim/2). Layout:
        //   ropeCosTable_[p * ropePairs_ + d2]  = cos(p * freq[d2])
        //   ropeSinTable_[p * ropePairs_ + d2]  = sin(p * freq[d2])
        // with freq[d2] = 1/pow(theta, 2*d2/headDim). Grown on demand so each
        // (position, pair) is computed once instead of recomputing std::cos/sin
        // for every (position, dim, head) in every forward pass (the previous
        // applyRoPE recomputed trig ~2M times per 40-token prefill). Rebuilt
        // automatically if headDim or ropeTheta changes (new model load).
        mutable std::vector<float> ropeCosTable_;
        mutable std::vector<float> ropeSinTable_;
        uint32_t ropeHeadDim_ = 0;
        float ropeTheta_ = 0.0f;
        uint32_t ropePairs_ = 0;   // headDim / 2
        uint32_t ropeTablePos_ = 0;// number of positions currently filled

        /// @brief Grow the RoPE cos/sin tables to cover positions [0, neededPos).
        void ensureRoPETables(uint32_t neededPos);

        // ---- Forward pass components ----

        /// @brief Reusable per-thread scratch buffers for the forward pass.
        ///
        /// Every forward() call previously allocated ~11 intermediate buffers
        /// (hidden, attnNorm, q, k, v, attnOut, attnProj, ffnNorm, gate, up,
        /// ffnOut) plus several SSM temporaries on the heap. Hoisting them here
        /// eliminates those per-token heap allocations. Buffers grow on demand
        /// and are retained across calls, so steady-state generation performs
        /// zero allocations for intermediate state.
        struct ScratchPool {
            // [seqLen, hiddenSize]
            std::vector<float> hidden;
            std::vector<float> attnNorm;
            std::vector<float> attnProj;
            std::vector<float> ffnNorm;
            std::vector<float> ffnOut;

            // [seqLen, nHeads, headDim]
            std::vector<float> q;
            std::vector<float> attnOut;

            // [seqLen, nKVHeads, headDim]
            std::vector<float> k;
            std::vector<float> v;

            // [seqLen, intermediateSize]
            std::vector<float> gate;
            std::vector<float> up;

            // SSM temporaries (Qwen35MoE)
            std::vector<float> ssmIn;
            std::vector<float> ssmConvOut;
            std::vector<float> ssmConvInput;
            std::vector<float> ssmOut;

            // ---- Qwen35 (dense gated delta net) temporaries ----
            // qkvMixed: [seqLen, 2*kHeadDim*nKHeads + dInner] (attn_qkv output)
            std::vector<float> q35QkvMixed;
            // z: [seqLen, dInner] (attn_gate output)
            std::vector<float> q35Z;
            // beta: [seqLen, nVHeads]; alpha: [seqLen, nVHeads]; gatePerHead: [seqLen, nVHeads]
            std::vector<float> q35Beta;
            std::vector<float> q35Alpha;
            std::vector<float> q35Gate;
            // conv input: [convKernel + seqLen - 1, convChannels]
            std::vector<float> q35ConvInput;
            // conv output: [seqLen, convChannels] (post-silu, split into q/k/v)
            std::vector<float> q35ConvOut;
            // q/k/v convolved: [seqLen, nKHeads * headK] / [seqLen, nVHeads * headV]
            std::vector<float> q35Q;
            std::vector<float> q35K;
            std::vector<float> q35V;
            // gated delta net state scratch: [nVHeads, headV, headV]
            std::vector<float> q35StateScratch;
            // attn_out per token: [nVHeads * headV]
            std::vector<float> q35AttnOut;
            // l2-normalized q/k temporaries (per head slice)
            std::vector<float> q35NormScratch;
            // gated rmsnorm output: [seqLen, dInner]
            std::vector<float> q35NormOut;
            std::vector<float> q35FinalOut;

            // ---- Prism Hadamard-fold temporaries ----
            // Transformed (folded-space) activation copy with the maximum input
            // width of any folded weight, reused per projection.
            std::vector<float> prismAct;
        };

        /// @brief Get the per-thread scratch pool for the calling thread.
        /// @return Reference to the calling thread's ScratchPool.
        ScratchPool &scratchPool() const;

        /// @brief Apply RMSNorm (optimized with direct pointer access).
        void rmsNormInPlace(const float *x, float *out, const float *weight,
                            uint32_t n, float eps = 1e-6f) const;

        /// @brief Apply RoPE (Rotary Position Embedding) with precomputed
        /// frequencies.
        /// @param rotateK When false, the K rotation is skipped entirely; the
        ///        caller fuses it into the KV-cache store via storeKVWithRoPE
        ///        (P3, eliminating the separate K-rotation pass and the K
        ///        memcpy for the prefill store).
        void applyRoPE(float *q, float *k, uint32_t qSeqLen, uint32_t kSeqLen,
                       uint32_t qHeads, uint32_t kHeads, uint32_t pos,
                       bool rotateK = true, bool interleaved = false);

        /// @brief Store K and V into the KV cache, fusing the RoPE rotation
        /// into the K write (P3). Reads the *unrotated* K from kSrc, applies the
        /// position-based rotation for cache positions [cachePos, cachePos+seqLen),
        /// and writes the rotated result directly to kDst; V is copied verbatim.
        /// Produces bit-identical cache values to the old applyRoPE(k)+memcpy.
        /// Requires the RoPE tables to already cover cachePos+seqLen (the Q
        /// rotation in applyRoPE guarantees this).
        void storeKVWithRoPE(const float *kSrc, const float *vSrc, float *kDst,
                             float *vDst, uint32_t seqLen, uint32_t cachePos,
                             uint32_t kHeads);

        /// @brief Compute attention scores and output (optimized, fused).
        /// @param cachePos The starting position in the cache for the current batch
        ///        (used for causal masking: query token s attends to positions
        ///        0..cachePos+s).
        void attentionFused(const float *q, const float *kCache, const float *vCache,
                            float *output, uint32_t seqLen, uint32_t cachePos,
                            uint32_t cacheLen, uint32_t layerIdx);

        /// @brief SwiGLU activation: silu(x) * y (in-place on x).
        void swiGLUInPlace(float *x, const float *y, uint32_t n);

        /// @brief SiLU (Sigmoid Linear Unit) activation in-place.
        void siluInPlace(float *x, uint32_t n);

        /// @brief GeLU (Gaussian Error Linear Unit) activation in-place.
        /// Used by Gemma4 architecture.
        void geluInPlace(float *x, uint32_t n) const;

        /// @brief Apply final logit softcapping: tanh(x / cap) * cap.
        /// Used by Gemma4 architecture.
        void softcapInPlace(float *x, uint32_t n, float cap);

        /// @brief Compute top-K-pruned logits for a single token's LM head
        /// (BENCHMARK_REPORT §5/P0), generic over the LM-head quantization type.
        ///
        /// Exact two-pass pruning: pass 1 computes provable per-row lower/upper
        /// logit bounds from the precomputed per-block (min,max) bounds (in
        /// `bounds`) and the input per-block positive/negative sums, so the
        /// candidate set is a superset of the true top-K. Pass 2 computes exact
        /// block-wise dot products (dequantize + FMA, matching the reference path)
        /// only for the candidates. Non-candidate rows are set to a large negative
        /// sentinel, preserving the exact top-K ordering and the sampled token.
        ///
        /// @param data        Raw quantized LM-head matrix (vocabSize x hiddenSize).
        /// @param type        GGML quantization type of `data`.
        /// @param bounds      Per-block dequantized (min,max): [row][block][min,max].
        /// @param blocksPerRow Number of 256-element blocks per vocab row.
        /// @param vocabSize   Number of vocab rows.
        /// @param hiddenSize  Hidden dimension size.
        /// @param hidden      Input hidden state vector (size hiddenSize).
        /// @param pruneTopK   Target top-K count (topK from InferenceParams).
        /// @param forceInclude Token IDs that must always be candidates (repeat
        ///                     penalty history). May be null.
        /// @param logitsOut   Output buffer (size vocabSize, pre-allocated).
        /// @return Number of candidates computed (for diagnostics).
        uint32_t computeLogitsTopK(const uint8_t *data, uint32_t type,
                                   const std::vector<float> &bounds,
                                   uint32_t blocksPerRow, uint32_t subgroupsPerBlock,
                                   uint32_t vocabSize, uint32_t hiddenSize,
                                   const float *hidden, int32_t pruneTopK,
                                   const std::vector<int32_t> *forceInclude,
                                   float *logitsOut);

        /// @brief Process one Qwen35 layer (dense gated delta net + full
        /// attention hybrid + MTP block). Implements the exact qwen35.cpp graph:
        ///   rmsNorm(attn_norm) -> (recurrent | full-attention) block
        ///   -> residual add -> rmsNorm(post_attention_norm) -> SwiGLU FFN
        ///   -> residual add (to the pre-post-norm tensor).
        /// Handles the fused Q+gate projection, per-head Q/K norms, MRoPE
        /// (sections-based, n_rot=64) and the gated delta net recurrence.
        void forwardQwen35Layer(uint32_t layer, float *hidden, float *attnNorm,
                                float *attnProj, float *q, float *k, float *v,
                                float *attnOut, float *gate, float *up,
                                float *ffnNorm, float *ffnOut, uint32_t seqLen,
                                uint32_t hiddenSize, uint32_t nHeads,
                                uint32_t nKVHeads, uint32_t headDim,
                                uint32_t intermediateSize);

        /// @brief Apply MRoPE (Multi-section RoPE) to Q/K for one head tensor of
        /// a full-attention qwen35 layer. Mirrors ggml_mrope_cache_init with
        /// sections [11,11,10,0], all theta bases equal (freq_base), and
        /// rotate_pairs(NEOX-style, n_dims=n_rot=64).
        void applyMRoPE(float *q, float *k, uint32_t qSeqLen, uint32_t kSeqLen,
                        uint32_t qHeads, uint32_t kHeads, uint32_t pos);

        // @brief Process one full-attention qwen35 layer: fused Q+G projection
        // (attn_q, first headDim of each 2*headDim head slice is Q, second is
        // the gate), shared per-head Q/K RMSNorm weights (attn_q_norm /
        // attn_k_norm, [headDim] applied to every head), MRoPE, attention
        // (kq_scale = 1/sqrt(headDim)), elementwise sigmoid(gate), attn_output
        // projection and residual add.
        void forwardQwen35FullAttention(uint32_t layer, const LayerWeights &w,
                                        float *hidden, float *attnNorm, float *q,
                                        float *k, float *v, float *attnOut,
                                        float *qGate, float *attnProj,
                                        uint32_t seqLen, uint32_t hiddenSize,
                                        uint32_t nHeads, uint32_t nKVHeads,
                                        uint32_t headDim);

        // @brief Process one recurrent (gated delta net) qwen35 layer:
        // attn_qkv, attn_gate (z), ssm_beta/ssm_alpha/ssm_dt/ssm_a
        // (gate/decay), conv1d with silu, L2-norm'ed q/k repeated over value
        // heads (contiguous groups, hv / (nVHeads/nKHeads)), the gated delta
        // net recurrence (per
        // value-head [headV, headV] state M stored transposed: M[j][i] =
        // S[i][j]), gated RMSNorm with silu(z), ssm_out projection and residual
        // add.
        void forwardQwen35Recurrent(uint32_t layer, const LayerWeights &w,
                                    float *hidden, float *attnNorm,
                                    float *attnProj, uint32_t seqLen,
                                    uint32_t hiddenSize);

        /// @brief Transform a primal activation `x` (width `cols`) into the
        /// folded basis in the thread-local scratch buffer `dst`: dst = H S x
        /// (preceded by the GDN value-head permutation P when `gdnPerm`, for
        /// ssm_out). Used as the input to a folded weight so that dot(dst,
        /// W_folded_row) reproduces the primal projection output. No-op (copy
        /// through) when `cols` has no sign vector or the model isn't folded.
        /// Returns `dst` (which holds `cols` floats).
        const float *applyPrismTransform(const float *x, uint32_t cols,
                                         bool gdnPerm) const;

        /// @brief Apply Q/K norms (per-head RMSNorm before RoPE).
        /// Used by Gemma4 and Qwen35MoE architectures.
        void applyQKNorms(float *q, float *k, uint32_t seqLen,
                          uint32_t qHeads, uint32_t kHeads,
                          const float *qNorm, const float *kNorm,
                          float eps = 1e-6f);

        /// @brief Record the terminal reason of a generate() call.
        void setGenerateResult(GenerateStopReason reason, std::string error = {});

        /// @brief Record a forward() failure message (also returned by
        /// lastForwardError()).
        void setForwardError(std::string message);

        /// @brief Load weights from the model file (stores in native quantized
        /// format). Format-neutral: the loader materializes GGUF-named tensors.
        bool loadWeights(IModelLoader &loader);

        /// @brief Initialize KV cache.
        bool initKVCache();

        /// @brief Inkling-2-Mini (looped MoE) CPU forward.
        /// Runs the prelude, every loop pass, the postlude and the LM head with
        /// token-at-a-time state (one KV slot per logical layer, plus a short
        /// convolution history per slot).  Returns [seqLen, vocab] logits, or
        /// [1, vocab] when computeAllLogits is false.
        tinycoder::Array<float> forwardDory2(const std::vector<int32_t> &tokens,
                                             bool computeAllLogits);
        /// @brief Resident Dory2 GPU forward (empty when unavailable; the CPU
        /// path above then runs).
        tinycoder::Array<float> forwardDory2Gpu(const std::vector<int32_t> &tokens,
                                                bool computeAllLogits);
        tinycoder::Array<float> forwardInkling(const std::vector<int32_t> &tokens,
                                               bool computeAllLogits);

        /// @brief Build pre-dequantized embedding matrix for fast LM head.
        /// Called after loadWeights() to avoid per-token dequantization overhead.
        bool buildDequantizedEmbeddings();

        /// Vision tower/encoder, built lazily on the first media call.
        std::shared_ptr<musevision::MuseVisionGpu> mediaVision_;
        // GPU offload adapter pokes the private weights/KV cache.
        friend class ModelGPUAdapter;
        // Inkling full-device decode graph: uploads the physical-layer
        // projections and reads the model-level Inkling tensors directly.
        friend class gpu::InklingGPU;

        // Make these methods public for unit tests
        friend class ParisQuestionTest;
        friend class DebugForwardTest;
        friend class ModelReviewTest;
    };

}// namespace tinycoder
