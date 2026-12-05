// Resident single-token graph for the deepseek2 (GigaChat3.1 MLA + MoE) decode
// path.
//
// The per-projection GPU offload in Deepseek2Gpu.cu is correct but was measured
// at 1.63 tok/s against llama.cpp's 174.8 on this card, because it issues ~20
// launches per layer and waits after each one, and because the 64-expert
// tensors (98 MB each) do not fit the cache budget and get re-uploaded.  This
// file is the rewrite the design doc
// (docs/specs/2026-12-05-deepseek2-resident-gpu-plan.md) calls for: every
// weight is uploaded once, the whole token runs on one stream with no host
// round-trip inside it, and the resulting kernel sequence is captured into a
// CUDA graph so a token costs one host launch.
//
// One token, per layer, entirely on the device:
//   rmsnorm -> q, kv_a GEMV -> latent-KV row (rmsnorm + fp16 round + interleaved
//   RoPE) -> k_b absorption (padded 256-wide expert-batch GEMV) -> per-head
//   [q_abs | rope(q_pe)] -> MLA attention over the resident latent cache ->
//   v_b -> attn_output -> residual -> rmsnorm -> router + top-k (device) ->
//   routed gate/up -> silu*mul -> routed down -> shared expert -> residual.
// The LM head runs on the device too (161 MB of weights the CPU path was
// reading every token); only the 128256 logits come back, once per token.
//
// Numerics mirror ModelForwardDeepseek2.cpp, including the fp16 rounding of the
// latent KV (llama.cpp keeps its cache in f16) and the router's
// sigmoid(probs + bias) selection, so the GPU logits track the CPU reference
// well enough for the same text gate.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "Deepseek2Gpu.hpp"
#include "Int8Gemm.hpp"
#include "GPUComputeInternal.hpp"
#include "gpu/Deepseek2Kernels.hpp"

// Host-only: the model whose layers are made resident.
#ifndef __CUDA_ARCH__
#include "Model.hpp"
#endif

namespace tinycoder::deepseek2gpu {

    // MLA decode attention: split-KV over positions, one warp per (head,
    // window), then the combine.  Two launches instead of one, but the single
    // -warp-per-head form was measured at 0.82 ms/token at 64 positions and
    // ~12 ms at 512, all of it latency on an idle GPU.
    namespace {
        // Windows per head.  Fixed at capture time (the token graph bakes the
        // grid), and each warp derives its own range from the device position,
        // so an empty window costs one block and writes l = 0.
        constexpr uint32_t kDs2AttnChunks = 32u;

        inline void launchMlaAttn(const float *q, const float *kv, float *out,
                                  float *partAcc, float *partL, float *partM,
                                  uint32_t nHeads, const uint32_t *dPos,
                                  float scale, cudaStream_t st) {
            constexpr uint32_t kWarps = 4;
            const dim3 gs(kDs2AttnChunks, (nHeads + kWarps - 1) / kWarps);
            ::tinycoder::gpu::kDs2MlaAttnSplit<<<gs, dim3(32, kWarps), 0, st>>>(
                    q, kv, partAcc, partL, partM, nHeads, dPos, scale,
                    kDs2AttnChunks, 576u);
            const dim3 gc((nHeads + kWarps - 1) / kWarps);
            ::tinycoder::gpu::kDs2MlaAttnCombine<<<gc, dim3(32, kWarps), 0, st>>>(
                    partAcc, partL, partM, out, nHeads, kDs2AttnChunks);
        }
    }// namespace

#ifndef __CUDA_ARCH__

    namespace {

        // The int8 GEMV entries (Int8Gemm.hpp) and the shared elementwise /
        // attention kernels (GPUComputeInternal.hpp) live in tinycoder::gpu; the
        // anonymous-namespace block in that header is a member of it, so a
        // using-directive is enough to call them unqualified here.
        using namespace ::tinycoder::gpu;

        constexpr uint32_t kQ6K = 14;
        constexpr uint32_t kQ8_0 = 8;
        constexpr uint32_t kRopeDim = 64;
        constexpr uint32_t kKvRow = 576;// 512 latent + 64 rope

        bool typeBlock(uint32_t type, uint32_t &elems, uint32_t &bytes) {
            switch (type) {
                case kQ6K:
                    elems = 256;
                    bytes = 210;
                    return true;
                case kQ8_0:
                    elems = 32;
                    bytes = 34;
                    return true;
                default:
                    return false;
            }
        }

        struct DevLayer {
            const void *attnQ = nullptr;         // points into attnQCat
            const void *kvA = nullptr;           // points into attnQCat
            const void *attnQCat = nullptr;      // [attn_q rows ; kv_a rows], same type/cols
            const void *gateUpShexpCat = nullptr;// [shexp gate ; shexp up]
            const void *gateUpDenseCat = nullptr;// [dense gate ; dense up]
            const void *kB = nullptr;            // fp16, zero-padded to 256 columns
            const void *vB = nullptr;            // fp16, 512 columns
            const void *attnO = nullptr;
            const void *gateExps = nullptr;
            const void *upExps = nullptr;
            const void *downExps = nullptr;
            const void *gateShexp = nullptr;
            const void *upShexp = nullptr;
            const void *downShexp = nullptr;
            const void *denseGate = nullptr;
            const void *denseUp = nullptr;
            const void *denseDown = nullptr;
            const float *router = nullptr;
            const float *normAttn = nullptr;
            const float *normFfn = nullptr;
            const float *normKvA = nullptr;
            const float *expBias = nullptr;
            float *kv = nullptr;// [maxPos][576] resident latent cache
            bool dense = false;
        };

        struct Resident {
            bool ready = false;
            bool failed = false;
            std::string err;

            // geometry
            uint32_t H = 0, nLayers = 0, NH = 0, lora = 0, nope = 0, vdim = 0;
            uint32_t nExp = 0, topK = 0, eFF = 0, vocab = 0, maxPos = 0;
            uint32_t denseFF = 0;
            float scale = 0.0f, eps = 1e-6f;

            cudaStream_t stream = nullptr;
            cudaStream_t cpStream = nullptr;
            std::vector<void *> owned;
            std::vector<DevLayer> layers;

            const float *finalNorm = nullptr;
            const void *lmHead = nullptr;
            uint32_t lmHeadType = 0;
            const uint8_t *lmHeadHost = nullptr;// host copy, for the LM-head self-check

            // scratch
            float *dHidden = nullptr;
            float *dXn = nullptr;
            float *dQCat = nullptr;// [q (attnQDim) ; kv_a (576)]
            float *dQ = nullptr;   // = dQCat (q lives at offset 0)
            uint8_t *dQ8X = nullptr;
            uint8_t *dQ8V = nullptr;
            uint8_t *dQ8Q = nullptr;
            uint8_t *dQ8E = nullptr;
            uint8_t *dQ8O = nullptr;
            uint8_t *dQ8D = nullptr;
            float *dGu = nullptr;
            float *dKvA = nullptr;
            float *dQAbs = nullptr;
            float *dQPad = nullptr;
            float *dQVec = nullptr;
            float *dAttn = nullptr;
            float *dPartAcc = nullptr;
            float *dPartL = nullptr;
            float *dPartM = nullptr;
            float *dVOut = nullptr;
            float *dProj = nullptr;
            float *dRouterLogits = nullptr;
            int32_t *dIdx = nullptr;
            float *dW = nullptr;
            float *dEg = nullptr;
            float *dEu = nullptr;
            float *dEd = nullptr;
            float *dSg = nullptr;
            float *dSu = nullptr;
            float *dSd = nullptr;
            float *dGate = nullptr;
            float *dUp = nullptr;
            float *dLogits = nullptr;
            int32_t *dHeadIdx = nullptr;
            std::vector<int32_t> headIds;
            float *dCosT = nullptr;
            float *dSinT = nullptr;
            uint32_t *dPos = nullptr;
            float *dEmb = nullptr;
            float *pinnedEmb = nullptr;

            // graph
            bool fusedNorm = false;// H == 1536 and the block mapping holds
            bool graphReady = false;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;

            void *alloc(size_t bytes) {
                void *p = nullptr;
                if (cudaMalloc(&p, bytes) != cudaSuccess) {
                    cudaGetLastError();
                    return nullptr;
                }
                owned.push_back(p);
                return p;
            }
            // Upload one host tensor to the device once.  Returns the device
            // pointer, or nullptr with `err` set.
            void *up(const void *host, size_t bytes, const char *what) {
                if (host == nullptr || bytes == 0) return nullptr;
                void *d = alloc(bytes);
                if (d == nullptr) {
                    err = std::string("cudaMalloc(") + what + ", " +
                          std::to_string(bytes) + " bytes) failed";
                    return nullptr;
                }
                const cudaError_t ce = cudaMemcpyAsync(d, host, bytes,
                                                       cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) {
                    cudaGetLastError();
                    err = std::string("upload(") + what + "): " + cudaGetErrorString(ce);
                    return nullptr;
                }
                return d;
            }
        };

        Resident *g_res = nullptr;

        // The YaRN rope table, ported from ModelForwardDeepseek2.cpp's yarnPair
        // (rope.scaling.type = yarn, factor 64, original 4096, beta 32/1).  The
        // blend between interpolated and extrapolated frequencies is what makes
        // short positions match the reference too, so it is not a long-context
        // nicety.
        void buildRopeTable(uint32_t maxPos, float theta, float freqScale,
                            float corrLow, float corrHigh, std::vector<float> &cosT,
                            std::vector<float> &sinT) {
            const uint32_t pairs = kRopeDim / 2u;
            const float nRot = static_cast<float>(kRopeDim);
            cosT.assign(static_cast<size_t>(maxPos) * pairs, 1.0f);
            sinT.assign(static_cast<size_t>(maxPos) * pairs, 0.0f);
            const char *ropeMode = std::getenv("TINYCODER_MLA_ROPE");
            for (uint32_t p = 0; p < maxPos; ++p) {
                for (uint32_t d = 0; d < pairs; ++d) {
                    const float base = std::pow(theta, -2.0f * static_cast<float>(d) / nRot);
                    const float thetaExtrap = static_cast<float>(p) * base;
                    const float thetaInterp = freqScale * thetaExtrap;
                    const float y = (static_cast<float>(d) - corrLow) /
                                    std::max(0.001f, corrHigh - corrLow);
                    const float ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
                    float th;
                    if (ropeMode != nullptr && std::strcmp(ropeMode, "interp") == 0) {
                        th = thetaInterp;
                    } else if (ropeMode != nullptr && std::strcmp(ropeMode, "plain") == 0) {
                        th = thetaExtrap;
                    } else {
                        th = thetaInterp * (1.0f - ramp) + thetaExtrap * ramp;
                    }
                    cosT[static_cast<size_t>(p) * pairs + d] = std::cos(th);
                    sinT[static_cast<size_t>(p) * pairs + d] = std::sin(th);
                }
            }
        }

        // Dequantize one 3-D per-head tensor to fp16 on the device, zero-padding
        // its columns to `padCols` so the vectorized kernel sees whole 256-wide
        // chunks.  Used for attn_k_b (128 -> 256) and attn_v_b (512, no padding).
        const void *uploadHeadsF16(Resident &R, const Model::LayerWeights::Mla3d &t,
                                   uint32_t padCols, const char *what) {
            const uint64_t elems = static_cast<uint64_t>(t.ne0) * t.ne1 * t.ne2;
            std::vector<float> f = GGMLDequantize::dequantize(t.type, t.data.data(), elems);
            if (f.size() != elems) {
                R.err = std::string("cannot dequantize ") + what;
                return nullptr;
            }
            std::vector<__half> h(static_cast<size_t>(t.ne1) * padCols * t.ne2,
                                  __float2half(0.0f));
            for (uint32_t e = 0; e < t.ne2; ++e)
                for (uint32_t r = 0; r < t.ne1; ++r)
                    for (uint32_t c = 0; c < t.ne0; ++c)
                        h[(static_cast<size_t>(e) * t.ne1 + r) * padCols + c] =
                                __float2half(f[(static_cast<size_t>(e) * t.ne1 + r) * t.ne0 + c]);
            return R.up(h.data(), h.size() * sizeof(__half), what);
        }

        // Zero-pad one 3-D per-head tensor to `padCols` columns.  attn_k_b is 128
        // wide and the int8 expert GEMV wants a 256-wide activation row; a zero
        // block contributes exactly nothing to the dot, so the result is
        // unchanged.  Only Q8_0 (32-weight blocks) can be padded from 128 without
        // splitting a block, which is what this checkpoint stores.
        const void *uploadPaddedHeads(Resident &R, const Model::LayerWeights::Mla3d &t,
                                      uint32_t padCols, const char *what) {
            uint32_t be = 0, bb = 0;
            if (!typeBlock(t.type, be, bb) || t.type != kQ8_0) {
                R.err = std::string("resident path needs a Q8_0 ") + what;
                return nullptr;
            }
            if (t.ne0 % be != 0 || padCols % be != 0 || t.ne0 > padCols) {
                R.err = std::string("cannot pad ") + what;
                return nullptr;
            }
            const uint32_t srcBlocks = t.ne0 / be;
            const uint32_t dstBlocks = padCols / be;
            const size_t srcHead = static_cast<size_t>(t.ne1) * srcBlocks * bb;
            const size_t dstHead = static_cast<size_t>(t.ne1) * dstBlocks * bb;
            std::vector<uint8_t> padded(dstHead * t.ne2, 0);
            for (uint32_t h = 0; h < t.ne2; ++h) {
                for (uint32_t r = 0; r < t.ne1; ++r) {
                    std::memcpy(padded.data() + static_cast<size_t>(h) * dstHead +
                                        static_cast<size_t>(r) * dstBlocks * bb,
                                t.data.data() + static_cast<size_t>(h) * srcHead +
                                        static_cast<size_t>(r) * srcBlocks * bb,
                                static_cast<size_t>(srcBlocks) * bb);
                }
            }
            return R.up(padded.data(), padded.size(), what);
        }

        // One device matrix holding `a` and `b` row blocks back to back, so the
        // pair costs one GEMV launch instead of two (and one activation read).
        // Same type and column count is the only requirement, which holds for
        // every gate/up pair and for attn_q + attn_kv_a in this checkpoint.
        const void *concat2(Resident &R, const QuantizedMatrix &a, const QuantizedMatrix &b,
                            const char *what) {
            if (a.data.empty() || b.data.empty()) return nullptr;
            if (a.type != b.type || a.cols != b.cols) {
                R.err = std::string("cannot concatenate ") + what + " (type/cols differ)";
                return nullptr;
            }
            std::vector<uint8_t> buf(a.data.size() + b.data.size());
            std::memcpy(buf.data(), a.data.data(), a.data.size());
            std::memcpy(buf.data() + a.data.size(), b.data.data(), b.data.size());
            return R.up(buf.data(), buf.size(), what);
        }

        bool build(Resident &R, const Model &m) {
            const ModelConfig &cfg = m.config();
            const auto &layers = m.debugGetLayers();
            if (layers.empty()) {
                R.err = "no layers";
                return false;
            }
            R.H = cfg.hiddenSize;
            R.nLayers = static_cast<uint32_t>(layers.size());
            R.NH = cfg.numAttentionHeads;
            R.nExp = cfg.expertCount;
            R.topK = cfg.expertUsedCount ? cfg.expertUsedCount : 4u;
            R.eFF = cfg.expertFeedForwardLength;
            R.vocab = cfg.vocabSize;
            R.maxPos = cfg.maxSeqLen;
            R.eps = 1e-6f;
            const auto &l0 = layers[0];
            R.lora = l0.mlaKB.ne1;
            R.nope = l0.mlaKB.ne0;
            R.vdim = l0.mlaVB.ne1;
            R.denseFF = l0.ffnGate.empty() ? 0u : l0.ffnGate.rows;
            if (R.denseFF == 0) R.denseFF = cfg.intermediateSize;
            if (R.H == 0 || R.nLayers == 0 || R.NH == 0 || R.lora == 0 || !R.maxPos) {
                R.err = "incomplete deepseek2 geometry";
                return false;
            }
            // The fused RMSNorm+Q8_1 kernel assumes 1024 threads over a
            // 1536-element row: thread t owns elements t and t+1024 and each warp
            // owns whole 32-element blocks.  Anything else keeps the two-launch
            // sequence.
            R.fusedNorm = (R.H == 1536u);
            // The latent KV row is [lora | 64 rope]; the per-head absorbed Q is
            // [lora | 64 rope] as well, built from q_abs (lora) and rope(q_pe).
            if (R.lora + kRopeDim != kKvRow || R.nope + kRopeDim != 192u) {
                R.err = "unexpected MLA geometry";
                return false;
            }
            // Attention scale, identical to the CPU reference (which calibrated
            // the 1.8 factor against the reference engine's fattn_mla rows).
            const float theta = cfg.ropeTheta > 0.0f ? cfg.ropeTheta : 10000.0f;
            const float freqScale = 1.0f / 64.0f;
            auto corrDim = [&](float nrot) {
                return static_cast<float>(kRopeDim) *
                       std::log(4096.0f / (nrot * 2.0f * 3.14159265358979f)) /
                       (2.0f * std::log(theta));
            };
            const float corrLow = std::max(0.0f, std::floor(corrDim(32.0f)));
            const float corrHigh = std::min(static_cast<float>(kRopeDim) - 1.0f,
                                            std::ceil(corrDim(1.0f)));
            // Same derivation as the CPU reference (and llama.cpp): the YaRN
            // cancel factor makes attn_factor_org 1, and yarn_log_mul is 1.0 after
            // the convert-script cancellation, so mscale = 1 + 0.1*ln(1/freq_scale).
            const float yarnLogMul = 1.0f;
            const float kqMscale = 1.0f + 0.1f * yarnLogMul * std::log(1.0f / freqScale);
            float scaleMul = 1.0f;
            if (const char *e = std::getenv("TINYCODER_MLA_SCALE"))
                scaleMul = std::strtof(e, nullptr);
            R.scale = scaleMul * kqMscale * kqMscale /
                      std::sqrt(static_cast<float>(R.nope + kRopeDim));

            cudaError_t ce = cudaStreamCreateWithFlags(&R.stream, cudaStreamNonBlocking);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                R.err = std::string("cudaStreamCreate: ") + cudaGetErrorString(ce);
                return false;
            }
            cudaStreamCreateWithFlags(&R.cpStream, cudaStreamNonBlocking);

            // The int8 GEMV's Q8_1 scratch is allocated lazily and cudaMalloc is
            // not capturable: reserve the worst shape before any capture.
            int8GemvReserve(6144u, 8u);

            const uint32_t padCols = 256u;
            R.layers.resize(R.nLayers);
            for (uint32_t i = 0; i < R.nLayers; ++i) {
                const auto &w = layers[i];
                DevLayer &d = R.layers[i];
                d.dense = !w.ffnGate.empty();
                auto mat = [&](const QuantizedMatrix &qm, const char *what) -> const void * {
                    if (qm.data.empty()) return nullptr;
                    return R.up(qm.data.data(), qm.data.size(), what);
                };
                auto arr = [&](const tinycoder::Array<float> &a,
                               const char *what) -> const float * {
                    if (a.empty()) return nullptr;
                    return static_cast<const float *>(
                            R.up(a.data(), a.size() * sizeof(float), what));
                };
                d.attnQCat = concat2(R, w.attnQ, w.mlaKvA, "attn_q+kv_a");
                d.attnQ = d.attnQCat;
                d.kvA = d.attnQCat != nullptr
                                ? static_cast<const uint8_t *>(d.attnQCat) +
                                          w.attnQ.data.size()
                                : nullptr;
                d.attnO = mat(w.attnO, "attn_o");
                d.kB = uploadHeadsF16(R, w.mlaKB, padCols, "attn_k_b");
                d.vB = uploadHeadsF16(R, w.mlaVB, R.lora, "attn_v_b");
                d.router = static_cast<const float *>(R.up(
                        w.ffnGateInp.data.data(), w.ffnGateInp.data.size(), "router"));
                d.normAttn = arr(w.rmsNormAttn, "attn_norm");
                d.normFfn = arr(w.rmsNormFFN, "ffn_norm");
                d.normKvA = arr(w.mlaKvANorm, "kv_a_norm");
                d.expBias = arr(w.expProbsBias, "exp_bias");
                if (d.attnQCat == nullptr || d.attnO == nullptr || d.kB == nullptr ||
                    d.vB == nullptr || d.normAttn == nullptr || d.normFfn == nullptr ||
                    d.normKvA == nullptr)
                    return false;
                if (d.dense) {
                    d.gateUpDenseCat = concat2(R, w.ffnGate, w.ffnUp, "ffn_gate+up");
                    d.denseGate = d.gateUpDenseCat;
                    d.denseUp = d.gateUpDenseCat != nullptr
                                        ? static_cast<const uint8_t *>(d.gateUpDenseCat) +
                                                  w.ffnGate.data.size()
                                        : nullptr;
                    d.denseDown = mat(w.ffnDown, "ffn_down");
                    if (d.gateUpDenseCat == nullptr || d.denseDown == nullptr)
                        return false;
                } else {
                    d.gateExps = mat(w.ffnGateExps, "ffn_gate_exps");
                    d.upExps = mat(w.ffnUpExps, "ffn_up_exps");
                    d.downExps = mat(w.ffnDownExps, "ffn_down_exps");
                    d.gateUpShexpCat = concat2(R, w.ffnGateShexp, w.ffnUpShexp,
                                               "ffn_gate_shexp+up");
                    d.downShexp = mat(w.ffnDownShexp, "ffn_down_shexp");
                    if (d.gateExps == nullptr || d.upExps == nullptr ||
                        d.downExps == nullptr || d.gateUpShexpCat == nullptr ||
                        d.downShexp == nullptr)
                        return false;
                }
                d.kv = static_cast<float *>(
                        R.alloc(static_cast<size_t>(R.maxPos) * kKvRow * sizeof(float)));
                if (d.kv == nullptr) {
                    R.err = "cudaMalloc(latent KV cache) failed";
                    return false;
                }
            }

            const auto &lm = m.debugGetLMHead();
            if (!lm.data.empty()) {
                R.lmHead = R.up(lm.data.data(), lm.data.size(), "lm_head");
                R.lmHeadType = lm.type;
                R.lmHeadHost = lm.data.data();
            } else {
                // Tied embeddings: the head is token_embd, which the loader keeps
                // quantised for the embedding lookup.
                const auto &emb = m.debugGetEmbeddings();
                R.lmHead = R.up(emb.data.data(), emb.data.size(), "lm_head(tied)");
                R.lmHeadType = emb.type;
            }
            if (R.lmHead == nullptr) return false;
            if (R.lmHeadType != kQ6K) {
                R.err = "resident path needs a Q6_K LM head";
                return false;
            }
            {
                const float *fn = m.debugFinalNorm();
                if (fn == nullptr) {
                    R.err = "missing final norm";
                    return false;
                }
                R.finalNorm = static_cast<const float *>(
                        R.up(fn, R.H * sizeof(float), "output_norm"));
                if (R.finalNorm == nullptr) return false;
            }

            // Scratch.
            auto fl = [&](uint32_t n) { return static_cast<float *>(R.alloc(n * sizeof(float))); };
            auto i32 = [&](uint32_t n) { return static_cast<int32_t *>(R.alloc(n * sizeof(int32_t))); };
            R.dHidden = fl(R.H);
            R.dXn = fl(R.H);
            R.dQCat = fl(R.NH * (R.nope + kRopeDim) + kKvRow);
            R.dQ = R.dQCat;
            R.dKvA = R.dQCat + R.NH * (R.nope + kRopeDim);
            R.dQAbs = fl(R.NH * R.lora);
            R.dQPad = fl(R.NH * padCols);
            R.dQVec = fl(R.NH * kKvRow);
            R.dAttn = fl(R.NH * R.lora);
            R.dPartAcc = fl(R.NH * kDs2AttnChunks * R.lora);
            R.dPartL = fl(R.NH * kDs2AttnChunks);
            R.dPartM = fl(R.NH * kDs2AttnChunks);
            R.dVOut = fl(R.NH * R.vdim);
            R.dProj = fl(R.H);
            R.dRouterLogits = fl(R.nExp ? R.nExp : 1u);
            R.dIdx = i32(R.topK);
            R.dW = fl(R.topK);
            R.dEg = fl(R.topK * R.eFF);
            R.dEu = fl(R.topK * R.eFF);
            R.dEd = fl(R.topK * R.H);
            R.dSg = fl(R.eFF);
            R.dSu = fl(R.eFF);
            R.dSd = fl(R.H);
            R.dGate = fl(std::max(R.denseFF, R.eFF));
            R.dUp = fl(std::max(R.denseFF, R.eFF));
            R.dGu = fl(2u * std::max(R.denseFF, R.eFF));
            // Q8_1 activation buffers, zeroed once: the fused quantizers write
            // only the real 32-element blocks and the tail up to colsPadded (the
            // 512-wide padding the GEMV strides over) must read as zero.
            auto q8 = [&](uint32_t cols, uint32_t rows) -> uint8_t * {
                const size_t bytes =
                        static_cast<size_t>(int8GemvQuantRowBytes(cols)) * rows;
                auto *p = static_cast<uint8_t *>(R.alloc(bytes));
                if (p != nullptr) cudaMemsetAsync(p, 0, bytes, R.stream);
                return p;
            };
            R.dQ8X = q8(R.H, 1);
            R.dQ8V = q8(R.lora, R.NH);
            R.dQ8Q = q8(padCols, R.NH);
            R.dQ8E = q8(R.eFF, R.topK);
            R.dQ8O = q8(R.NH * R.vdim, 1);
            R.dQ8D = q8(R.denseFF, 1);
            R.dLogits = fl(R.vocab);
            R.dHeadIdx = i32(R.NH);
            R.dPos = static_cast<uint32_t *>(R.alloc(sizeof(uint32_t)));
            R.dEmb = fl(R.H);
            if (R.dLogits == nullptr) {
                R.err = "LM head logits buffer allocation failed";
                return false;
            }
            if (R.dQ8X == nullptr || R.dQ8V == nullptr || R.dQ8Q == nullptr ||
                R.dQ8E == nullptr || R.dQ8O == nullptr || R.dQ8D == nullptr ||
                R.dGu == nullptr) {
                R.err = "Q8_1 activation buffer allocation failed";
                return false;
            }
            if (R.dHidden == nullptr || R.dXn == nullptr || R.dQ == nullptr ||
                R.dKvA == nullptr || R.dQAbs == nullptr || R.dQPad == nullptr ||
                R.dQVec == nullptr || R.dAttn == nullptr || R.dPartAcc == nullptr ||
                R.dPartL == nullptr || R.dPartM == nullptr || R.dVOut == nullptr ||
                R.dProj == nullptr || R.dRouterLogits == nullptr || R.dIdx == nullptr ||
                R.dW == nullptr || R.dEg == nullptr || R.dEu == nullptr ||
                R.dEd == nullptr || R.dSg == nullptr || R.dSu == nullptr ||
                R.dSd == nullptr || R.dGate == nullptr || R.dUp == nullptr ||
                R.dHeadIdx == nullptr || R.dPos == nullptr || R.dEmb == nullptr) {
                R.err = "scratch allocation failed";
                return false;
            }
            if (cudaMallocHost(reinterpret_cast<void **>(&R.pinnedEmb),
                               R.H * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                R.pinnedEmb = nullptr;
                R.err = "pinned embedding staging allocation failed";
                return false;
            }
            for (uint32_t h = 0; h < R.NH; ++h) R.headIds.push_back(static_cast<int32_t>(h));
            if (cudaMemcpyAsync(R.dHeadIdx, R.headIds.data(), R.NH * sizeof(int32_t),
                                cudaMemcpyHostToDevice, R.stream) != cudaSuccess) {
                cudaGetLastError();
                R.err = "head id upload failed";
                return false;
            }

            std::vector<float> cosH, sinH;
            buildRopeTable(R.maxPos, theta, freqScale, corrLow, corrHigh, cosH, sinH);
            R.dCosT = static_cast<float *>(
                    R.up(cosH.data(), cosH.size() * sizeof(float), "rope_cos"));
            R.dSinT = static_cast<float *>(
                    R.up(sinH.data(), sinH.size() * sizeof(float), "rope_sin"));
            if (R.dCosT == nullptr || R.dSinT == nullptr) return false;
            if (cudaStreamSynchronize(R.stream) != cudaSuccess) {
                cudaGetLastError();
                R.err = "weight upload stream failed";
                return false;
            }
            return true;
        }

        [[maybe_unused]] void traceNorm(const Resident &R, uint32_t layer, const char *what) {
            if (std::getenv("TINYCODER_MLA_VERBOSE") == nullptr) return;
            std::vector<float> h(R.H);
            if (cudaMemcpyAsync(h.data(), R.dHidden, R.H * sizeof(float),
                                cudaMemcpyDeviceToHost, R.stream) != cudaSuccess)
                return;
            if (cudaStreamSynchronize(R.stream) != cudaSuccess) return;
            double ss = 0.0;
            for (uint32_t i = 0; i < R.H; ++i) ss += static_cast<double>(h[i]) * h[i];
            std::fprintf(stderr, "[mla] L%u |h|=%.4f (h0=%.5f h1=%.5f)\n", layer,
                         std::sqrt(ss / static_cast<double>(R.H)), h[0], h[1]);
        }

        // Enqueue one token.  Every kernel reads the position from R.dPos, so this
        // body is identical in the direct and the captured form.
        //
        // The activation of each normalization site is quantized ONCE to Q8_1 and
        // the projections over it share that row (`int8GemvQ8`), and the
        // separately-stored gate/up pairs are concatenated on the device at
        // upload so they cost one launch instead of two.  Both are pure
        // orchestration changes: the kernels and their arithmetic are the ones
        // int8Gemv already dispatched.
        bool enqueueToken(Resident &R) {
            cudaStream_t st = R.stream;
            const uint32_t padCols = 256u;
            // Launch-failure attribution, off unless asked for: cudaGetLastError
            // per launch costs a driver call.
            static const bool dbg = std::getenv("TINYCODER_DS2_DEBUG") != nullptr;
            auto ck = [&](const char *what) {
                if (!dbg) return true;
                const cudaError_t e = cudaGetLastError();
                if (e == cudaSuccess) return true;
                std::fprintf(stderr, "[ds2gpu] launch %s failed: %s\n", what,
                             cudaGetErrorString(e));
                return false;
            };
            static const bool skipLm = std::getenv("TINYCODER_DS2_SKIP_LM") != nullptr;
            static const bool skipExp = std::getenv("TINYCODER_DS2_SKIP_EXPERTS") != nullptr;
            static const bool skipAttn = std::getenv("TINYCODER_DS2_SKIP_ATTN") != nullptr;
            static const bool skipDense = std::getenv("TINYCODER_DS2_SKIP_DENSE") != nullptr;
            static const bool skipNorm = std::getenv("TINYCODER_DS2_SKIP_NORM") != nullptr;
            static const std::string skipList = [] {
                const char *e = std::getenv("TINYCODER_DS2_SKIP");
                return std::string(e != nullptr ? e : "");
            }();
            auto skip = [&](const char *tag) {
                return skipList.find(tag) != std::string::npos;
            };
            static const int nodePad = [] {
                const char *e = std::getenv("TINYCODER_DS2_NODE_PAD");
                return e != nullptr ? std::atoi(e) : 0;
            }();
            auto gemv = [&](const void *w, const void *q8, float *out, uint32_t rows,
                            uint32_t cols, const char *what) {
                if (::tinycoder::gpu::int8GemvQ8(kQ6K, w, q8, out, rows, cols,
                                                 static_cast<void *>(st)))
                    return true;
                std::fprintf(stderr, "[ds2gpu] int8GemvQ8 refused %s rows=%u cols=%u\n",
                             what, rows, cols);
                return false;
            };
            auto gemvExp = [&](const void *w, const void *q8, float *out,
                               uint32_t rowsPer, uint32_t cols, uint32_t xStride) {
                if (::tinycoder::gpu::int8GemvExpertQ8(kQ6K, w, q8, out, rowsPer, cols,
                                                       R.dIdx, R.topK, xStride,
                                                       static_cast<void *>(st)))
                    return true;
                std::fprintf(stderr,
                             "[ds2gpu] int8GemvExpertQ8 refused rowsPer=%u cols=%u stride=%u\n",
                             rowsPer, cols, xStride);
                return false;
            };
            const uint32_t attnQDim = R.NH * (R.nope + kRopeDim);
            for (uint32_t layer = 0; layer < R.nLayers; ++layer) {
                const DevLayer &L = R.layers[layer];
                if (!skipNorm) {
                    if (R.fusedNorm) {
                        ::tinycoder::gpu::kDs2NormQ81<<<1, 1024, 1024 * sizeof(float), st>>>(
                                R.dHidden, R.dXn, L.normAttn, R.dQ8X, R.H, R.eps);
                    } else {
                        kRMSNormRow<<<1, 256, 256 * sizeof(float), st>>>(
                                R.dHidden, R.dXn, L.normAttn, R.H, 1, R.eps);
                        ::tinycoder::gpu::int8GemvQuantize(R.dXn, R.dQ8X, R.H, 1,
                                                           static_cast<void *>(st));
                    }
                }
                if (!skipDense && !skip("q") &&
                    !gemv(L.attnQCat, R.dQ8X, R.dQCat, attnQDim + R.lora + kRopeDim,
                          R.H, "attn_q+kv_a")) {
                    return false;
                }
                if (!skip("kvrow"))
                    kDs2KvRow<<<1, 256, 256 * sizeof(float), st>>>(
                            R.dKvA, L.normKvA, L.kv, kKvRow, R.lora, kRopeDim,
                            R.dCosT, R.dSinT, R.dPos, R.eps);
                if (!skipDense && !skip("kb")) {
                    // attn_k_b: [heads][512][128] fp16, columns padded to 256.
                    kDs2PadHeads<<<R.NH, 128, 0, st>>>(R.dQ, R.dQPad, R.NH,
                                                       R.nope + kRopeDim, R.nope,
                                                       padCols);
                    const dim3 gk(R.NH, (R.lora + 3u) / 4u);
                    ::tinycoder::gpu::kDs2HeadMatVecF16<<<gk, dim3(32, 4), 0, st>>>(
                            static_cast<const __half *>(L.kB), R.dQPad, R.dQAbs, R.NH,
                            R.lora, padCols, padCols);
                }
                kDs2PrepQ<<<R.NH, 128, 0, st>>>(R.dQAbs, R.dQ, R.nope + kRopeDim,
                                                R.dQVec, R.lora, R.nope, kRopeDim,
                                                R.dCosT, R.dSinT, R.dPos);
                if (!skipAttn)
                    launchMlaAttn(R.dQVec, L.kv, R.dAttn, R.dPartAcc, R.dPartL,
                                  R.dPartM, R.NH, R.dPos, R.scale, st);
                if (!skipDense && !skip("vb")) {
                    const dim3 gv(R.NH, (R.vdim + 3u) / 4u);
                    ::tinycoder::gpu::kDs2HeadMatVecF16<<<gv, dim3(32, 4), 0, st>>>(
                            static_cast<const __half *>(L.vB), R.dAttn, R.dVOut, R.NH,
                            R.vdim, R.lora, R.lora);
                    ::tinycoder::gpu::int8GemvQuantize(R.dVOut, R.dQ8O, R.NH * R.vdim,
                                                       1, static_cast<void *>(st));
                    if (!skip("attno") &&
                        !gemv(L.attnO, R.dQ8O, R.dProj, R.H, R.NH * R.vdim, "attn_o"))
                        return false;
                }
                kAddResidual<<<(R.H + 255u) / 256u, 256, 0, st>>>(R.dHidden, R.dProj, R.H);
                if (!skipNorm) {
                    if (R.fusedNorm) {
                        ::tinycoder::gpu::kDs2NormQ81<<<1, 1024, 1024 * sizeof(float), st>>>(
                                R.dHidden, R.dXn, L.normFfn, R.dQ8X, R.H, R.eps);
                    } else {
                        kRMSNormRow<<<1, 256, 256 * sizeof(float), st>>>(
                                R.dHidden, R.dXn, L.normFfn, R.H, 1, R.eps);
                        ::tinycoder::gpu::int8GemvQuantize(R.dXn, R.dQ8X, R.H, 1,
                                                           static_cast<void *>(st));
                    }
                }
                if (R.nExp != 0 && !L.dense) {
                    const uint32_t threads = 1024u;
                    kDs2RouterTopK<<<1, threads, 2u * R.nExp * sizeof(float), st>>>(
                            L.router, R.dXn, L.expBias, R.dRouterLogits, R.dIdx, R.dW,
                            R.H, R.nExp, R.topK);
                }
                if (!L.dense) {
                    if (!skipExp) {
                        if (!gemvExp(L.gateExps, R.dQ8X, R.dEg, R.eFF, R.H, 0))
                            return false;
                        if (!gemvExp(L.upExps, R.dQ8X, R.dEu, R.eFF, R.H, 0))
                            return false;
                        if (R.fusedNorm) {
                            const uint32_t total = R.topK * R.eFF;
                            ::tinycoder::gpu::kDs2SiluMulQ81<<<total / 32u, 32, 0, st>>>(
                                    R.dEg, R.dEu, R.dQ8E, R.eFF,
                                    (R.eFF + 511u) & ~511u, total);
                        } else {
                            kSiluMul<<<(R.topK * R.eFF + 255u) / 256u, 256, 0, st>>>(
                                    R.dEg, R.dEu, R.topK * R.eFF);
                            ::tinycoder::gpu::int8GemvQuantize(R.dEg, R.dQ8E, R.eFF,
                                                               R.topK,
                                                               static_cast<void *>(st));
                        }
                        if (!gemvExp(L.downExps, R.dQ8E, R.dEd, R.H, R.eFF, R.eFF))
                            return false;
                    }
                    if (!skipDense && !skip("shexp")) {
                        // [gate ; up] concatenated: one launch, one activation
                        // read, silu over the first eFF rows of the pair.
                        if (!gemv(L.gateUpShexpCat, R.dQ8X, R.dGu, 2u * R.eFF, R.H,
                                  "shexp gate+up"))
                            return false;
                        if (R.fusedNorm) {
                            ::tinycoder::gpu::kDs2SiluMulQ81<<<R.eFF / 32u, 32, 0, st>>>(
                                    R.dGu, R.dGu + R.eFF, R.dQ8E, R.eFF,
                                    (R.eFF + 511u) & ~511u, R.eFF);
                        } else {
                            kSiluMul<<<(R.eFF + 255u) / 256u, 256, 0, st>>>(
                                    R.dGu, R.dGu + R.eFF, R.eFF);
                            ::tinycoder::gpu::int8GemvQuantize(R.dGu, R.dQ8E, R.eFF, 1,
                                                               static_cast<void *>(st));
                        }
                        if (!gemv(L.downShexp, R.dQ8E, R.dSd, R.H, R.eFF, "shexp down"))
                            return false;
                    }
                    kDs2FfnFinish<<<(R.H + 255u) / 256u, 256, 0, st>>>(
                            R.dHidden, R.dEd, R.dW, R.topK, R.dSd, R.H);
                } else {
                    if (!gemv(L.gateUpDenseCat, R.dQ8X, R.dGu, 2u * R.denseFF, R.H,
                              "dense gate+up"))
                        return false;
                    if (R.fusedNorm) {
                        ::tinycoder::gpu::kDs2SiluMulQ81<<<R.denseFF / 32u, 32, 0, st>>>(
                                R.dGu, R.dGu + R.denseFF, R.dQ8D, R.denseFF,
                                (R.denseFF + 511u) & ~511u, R.denseFF);
                    } else {
                        kSiluMul<<<(R.denseFF + 255u) / 256u, 256, 0, st>>>(
                                R.dGu, R.dGu + R.denseFF, R.denseFF);
                        ::tinycoder::gpu::int8GemvQuantize(R.dGu, R.dQ8D, R.denseFF, 1,
                                                           static_cast<void *>(st));
                    }
                    if (!gemv(L.denseDown, R.dQ8D, R.dSd, R.H, R.denseFF, "ffn_down"))
                        return false;
                    kAddResidual<<<(R.H + 255u) / 256u, 256, 0, st>>>(R.dHidden, R.dSd, R.H);
                }
                // Layer-1 MoE parity dump, in the same shape the CPU reference
                // prints under TINYCODER_MLA_VERBOSE (gate[0], up[0], down[1]
                // and the expert weight per selected expert).
                static const bool dumpMo = std::getenv("TINYCODER_MLA_VERBOSE") != nullptr &&
                                           !R.graphReady;
                if (dumpMo && layer == 1) {
                    std::vector<float> eg(R.topK * R.eFF), eu(R.topK * R.eFF),
                            ed(R.topK * R.H), wv(R.topK);
                    std::vector<int32_t> ix(R.topK);
                    cudaStreamSynchronize(st);
                    cudaMemcpy(eg.data(), R.dEg, eg.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(eu.data(), R.dEu, eu.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ed.data(), R.dEd, ed.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(wv.data(), R.dW, R.topK * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ix.data(), R.dIdx, R.topK * 4, cudaMemcpyDeviceToHost);
                    for (uint32_t k = 0; k < R.topK; ++k)
                        std::fprintf(stderr,
                                     "[gpu-moe] L1 expert %d w=%.4f down[1]=%.6f "
                                     "gate[0]=%.6f up[0]=%.6f\n",
                                     ix[k], wv[k], ed[k * R.H + 1], eg[k * R.eFF],
                                     eu[k * R.eFF]);
                }
                for (int pd = 0; pd < nodePad; ++pd) kGraphPadNoop<<<1, 32, 0, st>>>();
                traceNorm(R, layer, "layer");
                if (!ck("layer")) return false;
            }
            if (!skipNorm) {
                if (R.fusedNorm) {
                    ::tinycoder::gpu::kDs2NormQ81<<<1, 1024, 1024 * sizeof(float), st>>>(
                            R.dHidden, R.dXn, R.finalNorm, R.dQ8X, R.H, R.eps);
                } else {
                    kRMSNormRow<<<1, 256, 256 * sizeof(float), st>>>(
                            R.dHidden, R.dXn, R.finalNorm, R.H, 1, R.eps);
                    ::tinycoder::gpu::int8GemvQuantize(R.dXn, R.dQ8X, R.H, 1,
                                                       static_cast<void *>(st));
                }
            }
            if (!skipLm && !gemv(R.lmHead, R.dQ8X, R.dLogits, R.vocab, R.H, "lm_head"))
                return false;
            // TINYCODER_DS2_LMCHECK=1: recompute the head on the host for the top
            // few rows and compare with what the device produced.  Isolates the
            // LM head from everything upstream.
            if (std::getenv("TINYCODER_DS2_LMCHECK") != nullptr) {
                std::vector<float> hn(R.H), lg(R.vocab);
                cudaStreamSynchronize(st);
                cudaMemcpy(hn.data(), R.dXn, hn.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(lg.data(), R.dLogits, lg.size() * 4, cudaMemcpyDeviceToHost);
                std::vector<uint32_t> top(R.vocab);
                for (uint32_t i = 0; i < R.vocab; ++i) top[i] = i;
                std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                                  [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
                if (R.lmHeadHost != nullptr && R.lmHeadType == kQ6K) {
                    for (uint32_t k = 0; k < 5; ++k) {
                        const uint32_t r = top[k];
                        std::vector<float> w = GGMLDequantize::dequantizeQ6_K(
                                R.lmHeadHost + static_cast<size_t>(r) * (R.H / 256) * 210,
                                R.H);
                        double acc = 0.0;
                        for (uint32_t i = 0; i < R.H; ++i)
                            acc += static_cast<double>(w[i]) * hn[i];
                        std::fprintf(stderr,
                                     "[lmcheck] row %u: gpu=%.5f host=%.5f\n", r, lg[r],
                                     acc);
                    }
                }
            }
            // TINYCODER_DS2_DUMP=<dir>: write the final normalized hidden row and
            // the logits, so the LM head can be checked in isolation against a
            // host dequantisation of the same checkpoint.
            if (const char *dd = std::getenv("TINYCODER_DS2_DUMP")) {
                std::vector<float> hn(R.H), lg(R.vocab);
                cudaStreamSynchronize(st);
                cudaMemcpy(hn.data(), R.dXn, hn.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(lg.data(), R.dLogits, lg.size() * 4, cudaMemcpyDeviceToHost);
                char path[512];
                std::snprintf(path, sizeof(path), "%s/hidden.f32", dd);
                if (FILE *f = std::fopen(path, "wb")) {
                    std::fwrite(hn.data(), 4, hn.size(), f);
                    std::fclose(f);
                }
                std::snprintf(path, sizeof(path), "%s/logits.f32", dd);
                if (FILE *f = std::fopen(path, "wb")) {
                    std::fwrite(lg.data(), 4, lg.size(), f);
                    std::fclose(f);
                }
                std::fprintf(stderr, "[ds2gpu] dumped hidden+logits to %s\n", dd);
            }
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess)
                std::fprintf(stderr, "[ds2gpu] token enqueue error: %s\n",
                             cudaGetErrorString(le));
            return le == cudaSuccess;
        }

        bool captureGraph(Resident &R) {
            if (cudaStreamSynchronize(R.stream) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            const uint32_t zero = 0;
            if (cudaMemcpyAsync(R.dPos, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice,
                                R.stream) != cudaSuccess ||
                cudaStreamSynchronize(R.stream) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (cudaStreamBeginCapture(R.cpStream, cudaStreamCaptureModeThreadLocal) !=
                cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            const cudaStream_t save = R.stream;
            R.stream = R.cpStream;
            const bool ok = enqueueToken(R);
            R.stream = save;
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(R.cpStream, &g);
            if (!ok || ce != cudaSuccess || g == nullptr) {
                if (g != nullptr) cudaGraphDestroy(g);
                cudaGetLastError();
                std::fprintf(stderr, "[ds2gpu] graph capture failed (%s); direct launches\n",
                             cudaGetErrorString(ce));
                return false;
            }
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, g, 0) != cudaSuccess || exec == nullptr) {
                cudaGraphDestroy(g);
                cudaGetLastError();
                std::fprintf(stderr, "[ds2gpu] graph instantiate failed; direct launches\n");
                return false;
            }
            R.graph = g;
            R.exec = exec;
            R.graphReady = true;
            return true;
        }

    }// namespace

    bool residentAvailable() {
        return available();
    }

    void residentReset() {
        Resident *R = g_res;
        if (R == nullptr) return;
        if (R->graph != nullptr) cudaGraphDestroy(R->graph);
        if (R->exec != nullptr) cudaGraphExecDestroy(R->exec);
        if (R->pinnedEmb != nullptr) cudaFreeHost(R->pinnedEmb);
        for (void *p: R->owned) cudaFree(p);
        if (R->stream != nullptr) cudaStreamDestroy(R->stream);
        if (R->cpStream != nullptr) cudaStreamDestroy(R->cpStream);
        delete R;
        g_res = nullptr;
    }

    int residentForward(const Model &model, const std::vector<int32_t> &tokens,
                        uint32_t startPos, bool computeAllLogits, float *logits,
                        std::string *outErr) {
        Resident *R = g_res;
        if (R == nullptr) {
            R = new Resident();
            g_res = R;
            if (!build(*R, model)) {
                R->failed = true;
                if (outErr != nullptr) *outErr = R->err;
                std::fprintf(stderr, "[ds2gpu] resident path unavailable: %s\n",
                             R->err.c_str());
                return 0;
            }
            R->ready = true;
            std::fprintf(stderr,
                         "[ds2gpu] resident weights uploaded (%u layers, kv %u x %u)\n",
                         R->nLayers, R->NH, R->lora);
        } else if (R->failed) {
            if (outErr != nullptr) *outErr = R->err;
            return 0;
        }
        if (tokens.empty()) return 0;
        if (R->graph == nullptr && !R->graphReady &&
            std::getenv("TINYCODER_DS2_NOGRAPH") == nullptr) {
            std::fprintf(stderr, "[ds2gpu] capturing token graph...\n");
            captureGraph(*R);
            std::fprintf(stderr, "[ds2gpu] capture %s\n",
                         R->graphReady ? "ready" : "unavailable");
        }
        const uint32_t n = static_cast<uint32_t>(tokens.size());
        if (R->maxPos != 0 && startPos + n > R->maxPos) {
            if (outErr != nullptr) *outErr = "context window exceeded";
            return -1;
        }
        static const bool dbgTok = std::getenv("TINYCODER_DS2_DEBUG") != nullptr;
        for (uint32_t si = 0; si < n; ++si) {
            if (dbgTok)
                std::fprintf(stderr, "[ds2gpu] token %u/%u pos=%u graph=%d\n", si + 1, n,
                             startPos + si, (int) R->graphReady);
            // The CPU reference skips an out-of-vocabulary id and leaves that
            // token's hidden row zeroed; the GPU path has to do the same or the
            // two paths disagree on any prompt carrying an id the checkpoint's
            // embedding table does not cover (the tokenizer can emit one).
            const int32_t tok = tokens[si];
            if (tok >= 0 && tok < static_cast<int32_t>(R->vocab)) {
                std::vector<float> row =
                        model.debugGetEmbeddings().getRow(static_cast<uint32_t>(tok));
                if (row.size() != R->H) {
                    if (outErr != nullptr) *outErr = "bad embedding row";
                    return -1;
                }
                std::memcpy(R->pinnedEmb, row.data(), R->H * sizeof(float));
            } else {
                std::memset(R->pinnedEmb, 0, R->H * sizeof(float));
            }
            const uint32_t pos = startPos + si;
            if (cudaMemcpyAsync(R->dEmb, R->pinnedEmb, R->H * sizeof(float),
                                cudaMemcpyHostToDevice, R->stream) != cudaSuccess ||
                cudaMemcpyAsync(R->dPos, &pos, sizeof(uint32_t), cudaMemcpyHostToDevice,
                                R->stream) != cudaSuccess ||
                cudaMemcpyAsync(R->dHidden, R->dEmb, R->H * sizeof(float),
                                cudaMemcpyDeviceToDevice, R->stream) != cudaSuccess) {
                cudaGetLastError();
                if (outErr != nullptr) *outErr = "token input copy failed";
                return -1;
            }
            if (R->graphReady) {
                if (cudaGraphLaunch(R->exec, R->stream) != cudaSuccess) {
                    cudaGetLastError();
                    if (outErr != nullptr) *outErr = "cudaGraphLaunch failed";
                    return -1;
                }
            } else if (!enqueueToken(*R)) {
                if (outErr != nullptr) *outErr = "kernel launch refused";
                return -1;
            }
            if (computeAllLogits || si + 1 == n) {
                float *dst = computeAllLogits ? logits + static_cast<size_t>(si) * R->vocab
                                              : logits;
                if (cudaMemcpyAsync(dst, R->dLogits, R->vocab * sizeof(float),
                                    cudaMemcpyDeviceToHost, R->stream) != cudaSuccess) {
                    cudaGetLastError();
                    if (outErr != nullptr) *outErr = "logits copy failed";
                    return -1;
                }
            }
        }
        const cudaError_t ce = cudaStreamSynchronize(R->stream);
        if (ce == cudaSuccess && std::getenv("TINYCODER_MLA_VERBOSE") != nullptr) {
            const float *row = logits;
            static const bool all = std::getenv("TINYCODER_MLA_LOGITS_ALL") != nullptr;
            if (all || !computeAllLogits) {
                std::vector<uint32_t> idx(R->vocab);
                for (uint32_t i = 0; i < R->vocab; ++i) idx[i] = i;
                std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                                  [&](uint32_t a, uint32_t b) { return row[a] > row[b]; });
                std::fprintf(stderr, "[mla] top5:");
                for (uint32_t k = 0; k < 5; ++k)
                    std::fprintf(stderr, " %u:%.4f", idx[k], row[idx[k]]);
                std::fprintf(stderr, " | 17781:%.4f 19904:%.4f 1153:%.4f\n", row[17781],
                             row[19904], row[1153]);
            }
        }
        if (ce != cudaSuccess) {
            cudaGetLastError();
            if (outErr != nullptr) *outErr = std::string("sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        return 1;
    }

#endif// __CUDA_ARCH__

}// namespace tinycoder::deepseek2gpu
