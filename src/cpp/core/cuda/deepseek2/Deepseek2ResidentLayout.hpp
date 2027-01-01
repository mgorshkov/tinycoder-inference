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

// Resident-set layout and upload helpers for Deepseek2Resident.cu.
//
// Split out of that file at the 2000-line rule, along the load boundary: the
// quant-type constants, the DevLayer / Resident structs, and the one-shot
// upload helpers (padded per-head copies, the Q5_0 -> Q8_0 re-encode of
// attn_k_b, the concatenated gate+up buffers) that build() calls once per
// model.  Nothing here runs per token; the token and chunk paths stay in
// Deepseek2Resident.cu.  This is a pure movement of the block that used to sit
// at the top of that file's host-only anonymous namespace, and it is included
// only from there, inside that file's `namespace tinycoder::deepseek2gpu {` and
// the anonymous namespace it opens: this header opens and closes no namespace
// of its own, so the names land in the caller's anonymous namespace and keep
// their internal linkage.  Included anywhere else the block would not compile,
// which is the intended guard.
#pragma once

constexpr uint32_t kQ6K = 14;

// int8Gemm's row tile for the chunk-wide projections.  The prefill's
// expert groups are ~chunk*topK/nExp rows (32 at chunk 512) and measure
// best at the 32-row tile, while the chunk-wide GEMMs (M = 512) want more;
// this is the "more", overridable for A/B.
const char *ds2XBig() {
    static const char *v = [] {
        const char *e = std::getenv("TINYCODER_DS2_XBIG");
        return (e != nullptr && std::atoi(e) > 0) ? e : "64";
    }();
    return v;
}
constexpr uint32_t kQ5_0 = 6;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kQ4K = 12;
constexpr uint32_t kQ5K = 13;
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

// Row-block bytes for the K-quant types the resident uploads; 0 for a
// type the int8 GEMV / GEMM dispatch cannot read.
uint32_t kQuantBlockBytes(uint32_t type) {
    switch (type) {
        case kQ4K:
            return 144u;
        case kQ5K:
            return 176u;
        case kQ6K:
            return 210u;
        default:
            return 0u;
    }
}

// Weight types the int8 GEMV / GEMM dispatch accepts.  attn_k_b is
// re-encoded to Q8_0 at upload, so every matrix reaching those calls
// must be one of these.
bool int8WeightTypeOK(uint32_t type) {
    return type == kQ4K || type == kQ5K || type == kQ6K || type == kQ8_0;
}

struct DevLayer {
    const void *attnQ = nullptr;         // points into attnQCat
    const void *kvA = nullptr;           // points into attnQCat
    const void *attnQCat = nullptr;      // [attn_q rows ; kv_a rows], same type/cols
    const void *gateUpShexpCat = nullptr;// [shexp gate ; shexp up]
    const void *gateUpDenseCat = nullptr;// [dense gate ; dense up]
    const void *kB = nullptr;            // fp16, zero-padded to 256 columns
    const void *vB = nullptr;            // fp16, 512 columns
    // Raw quantised copies of the same two matrices: the batched prefill
    // runs them through the grouped GEMV, which decodes Q8_0/Q6_K blocks
    // itself (the fp16 copies above are the decode path's).
    const void *kBq = nullptr;
    const void *vBq = nullptr;
    uint32_t kBqType = 0, vBqType = 0;
    uint32_t vBpType = 0;
    uint32_t attnQType = 0;
    uint32_t attnOType = 0;
    const void *vBp = nullptr;   // attn_v_b, rows padded 192 -> 256
    const void *attnOp = nullptr;// attn_output widened to 32*256 columns
    const void *attnO = nullptr;
    const void *gateExps = nullptr;
    const void *upExps = nullptr;
    const void *gateUpExpsCat = nullptr;
    const void *downExps = nullptr;
    const void *gateShexp = nullptr;
    const void *upShexp = nullptr;
    const void *downShexp = nullptr;
    const void *denseGate = nullptr;
    const void *denseUp = nullptr;
    const void *denseDown = nullptr;
    uint32_t denseDownCols = 0;// 512-aligned width actually uploaded
    uint32_t denseDownType = 0;// Q4_K after the d71958c requant, not Q6_K
    uint32_t gateUpDenseType = 0;
    uint32_t gateUpShexpType = 0;
    uint32_t downShexpType = 0;
    uint32_t gateExpsType = 0;
    uint32_t upExpsType = 0;
    uint32_t downExpsType = 0;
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
    // ---- batched prefill state -------------------------------------
    // Chunk of prompt tokens processed per pass.  256 keeps every
    // [m][...] buffer under ~150 MB and still amortises a whole layer's
    // weight read over 256 tokens instead of one.
    uint32_t chunk = 512;
    float *dX = nullptr;      // [chunk][H] residual stream
    float *dXnP = nullptr;    // [chunk][H] normalized
    float *dQKV = nullptr;    // [chunk][attnQDim + kvRow + pad]
    float *dQNopeT = nullptr; // [NH][chunk][nope]
    float *dQAbsT = nullptr;  // [NH][chunk][lora]
    float *dQVecP = nullptr;  // [chunk][NH][lora+rope]
    float *dAttnP = nullptr;  // [chunk][NH][lora]
    float *dAttnT = nullptr;  // [NH][chunk][lora]
    float *dVOutT = nullptr;  // [NH][chunk][vdim]
    float *dVOutP = nullptr;  // [chunk][NH*vdim]
    float *dProjP = nullptr;  // [chunk][H]
    float *dRouterP = nullptr;// [chunk][nExp]
    int32_t *dIdxP = nullptr; // [chunk][topK]
    float *dWP = nullptr;     // [chunk][topK]
    int32_t *dPairPos = nullptr, *dPairRow = nullptr;
    int32_t *dCounts = nullptr, *dOff = nullptr, *dCur = nullptr, *dTotal = nullptr;
    int32_t *dHeadOff = nullptr, *dHeadCnt = nullptr;
    float *dXg = nullptr;    // [chunk*topK][H]
    float *dGateP = nullptr; // [chunk*topK][eFF]
    float *dUpP = nullptr;   // [chunk*topK][eFF]
    float *dGuExpP = nullptr;// [chunk*topK][2*eFF]
    float *dActP = nullptr;  // [chunk*topK][eFF]
    float *dDownP = nullptr; // [chunk*topK][H]
    float *dGuP = nullptr;   // [chunk][max(2*eFF, 2*denseFF)]
    float *dEaP = nullptr;   // [chunk][eFF]
    float *dSdP = nullptr;   // [chunk][H]
    float *dDenseP = nullptr;// [chunk][denseFF]
    uint32_t prefillW = 0;   // rows of the q+kv_a concatenation
    bool fusedNorm = false;  // H == 1536 and the block mapping holds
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

// attn_v_b padded from 192 to 256 rows per head with zero K-quant row
// blocks, so the prefill can run it as a 128-row-tile GEMM; the padded
// rows decode to zeros (d = dmin = 0), and the paired attn_output copy
// below ignores them.  Q6_K and Q4_K share the 256-weight block size, so
// only the block byte width differs between the two checkpoints.
const void *uploadVBpadded(Resident &R, const Model::LayerWeights::Mla3d &t,
                           const char *what) {
    const uint32_t be = 256, srcRows = t.ne1, dstRows = 256u;
    const uint32_t bb = kQuantBlockBytes(t.type);
    if (bb == 0 || t.ne0 % be != 0) {
        R.err = std::string("prefill needs a K-quant ") + what;
        return nullptr;
    }
    const size_t rowBytes = static_cast<size_t>(t.ne0 / be) * bb;
    const size_t srcHead = static_cast<size_t>(srcRows) * rowBytes;
    const size_t dstHead = static_cast<size_t>(dstRows) * rowBytes;
    std::vector<uint8_t> out(dstHead * t.ne2, 0);
    for (uint32_t h = 0; h < t.ne2; ++h)
        std::memcpy(out.data() + static_cast<size_t>(h) * dstHead,
                    t.data.data() + static_cast<size_t>(h) * srcHead,
                    static_cast<size_t>(srcRows) * rowBytes);
    return R.up(out.data(), out.size(), what);
}

// Encode 32 floats into one ggml Q8_0 block (fp16 d + 32 int8 qs),
// the layout dequantizeQ8_0Block reads.
void encodeQ8_0Block(const float *x, uint8_t *out) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t hd = GGMLDequantize::floatToHalf(d);
    std::memcpy(out, &hd, sizeof(hd));
    for (uint32_t i = 0; i < 32; ++i) {
        int q = static_cast<int>(std::lrintf(x[i] * id));
        q = std::max(-127, std::min(127, q));
        out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

// Upload attn_k_b in the Q8_0 layout the per-head prefill GEMM runs.
// The Q6_K checkpoint stores it as Q8_0 already; q4_K_M stores Q5_0,
// which int8Gemm has no kernel for, so each 32-value Q5_0 block is
// dequantised and re-encoded as one Q8_0 block (same element order,
// finer grid).  `outType` is always kQ8_0 on success.
const void *uploadKBqQ8(Resident &R, const Model::LayerWeights::Mla3d &t,
                        const char *what, uint32_t &outType) {
    if (t.type == kQ8_0) {
        outType = kQ8_0;
        return R.up(t.data.data(), t.data.size(), what);
    }
    if (t.type != kQ5_0) {
        R.err = std::string("unsupported ") + what + " type " +
                std::to_string(t.type);
        return nullptr;
    }
    const uint64_t elems = static_cast<uint64_t>(t.ne0) * t.ne1 * t.ne2;
    if (elems % 32u != 0) {
        R.err = std::string("cannot requantize ") + what;
        return nullptr;
    }
    const size_t blocks = static_cast<size_t>(elems / 32u);
    std::vector<uint8_t> out(blocks * 34u);
    std::vector<float> buf(32);
    const uint8_t *src = t.data.data();
    for (size_t b = 0; b < blocks; ++b) {
        GGMLDequantize::dequantizeQ5_0Block(src + b * 22u, buf.data());
        encodeQ8_0Block(buf.data(), out.data() + b * 34u);
    }
    outType = kQ8_0;
    return R.up(out.data(), out.size(), what);
}

// attn_output widened to the padded per-head width: row (h*256 + r) is the
// original row (h*192 + r) for r < 192 and zero for the padding, so the
// wider GEMM's input columns line up with the padded attn_v_b output.
const void *uploadAttnOPadded(Resident &R, const QuantizedMatrix &wo,
                              uint32_t vdim, uint32_t padVdim,
                              const char *what) {
    const uint32_t be = 256, bb = 210;
    if (wo.type != kQ6K || wo.cols % be != 0) {
        R.err = std::string("prefill needs a Q6_K ") + what;
        return nullptr;
    }
    const uint32_t heads = wo.rows / vdim;
    const size_t rowBytes = static_cast<size_t>(wo.cols / be) * bb;
    const size_t srcRow = rowBytes;
    std::vector<uint8_t> out(static_cast<size_t>(heads) * padVdim * rowBytes, 0);
    for (uint32_t h = 0; h < heads; ++h)
        for (uint32_t r = 0; r < vdim; ++r)
            std::memcpy(out.data() + (static_cast<size_t>(h) * padVdim + r) * srcRow,
                        wo.data.data() +
                                (static_cast<size_t>(h) * vdim + r) * srcRow,
                        srcRow);
    return R.up(out.data(), out.size(), what);
}

// Zero-pad a 2-D K-quant matrix along its COLUMNS to `padCols` (a multiple
// of 256).  The dense ffn_down is 8960 wide, i.e. 17.5 x 512, and both the
// int8 GEMM (prefill) and the int8 GEMV (decode) require 512-aligned
// columns: the dense kernels carry no partial-tile clamp.  A zero weight
// block contributes exactly nothing to the dot, so the result is unchanged.
const void *uploadWideColsKQ(Resident &R, const QuantizedMatrix &qm,
                             uint32_t padCols, const char *what) {
    const uint32_t be = 256;
    const uint32_t bb = qm.type == kQ6K   ? 210u
                        : qm.type == kQ4K ? 144u
                                          : 0u;
    if (bb == 0 || qm.cols % be != 0 || padCols % be != 0 || padCols < qm.cols) {
        R.err = std::string("column widening needs an aligned K-quant: ") + what;
        return nullptr;
    }
    const size_t srcRow = static_cast<size_t>(qm.cols / be) * bb;
    const size_t dstRow = static_cast<size_t>(padCols / be) * bb;
    std::vector<uint8_t> out(static_cast<size_t>(qm.rows) * dstRow, 0);
    for (uint32_t r = 0; r < qm.rows; ++r)
        std::memcpy(out.data() + static_cast<size_t>(r) * dstRow,
                    qm.data.data() + static_cast<size_t>(r) * srcRow, srcRow);
    return R.up(out.data(), out.size(), what);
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

// q and kv_a are one GEMM in the prefill: 6144 + 576 rows are not a whole
// 128-row tile (int8Gemm's write-back has no partial-tile clamp), so the
// concatenation carries 64 zero rows to reach 6784 = 53*128.  A zero
// K-quant row block has d = 0 and decodes to zeros, so those rows contribute
// nothing.  The decode path keeps reading the first 6720 rows.
const void *concatQkv(Resident &R, const QuantizedMatrix &q,
                      const QuantizedMatrix &kv, uint32_t &rowsOut) {
    const uint32_t be = 256;
    const uint32_t bb = kQuantBlockBytes(q.type);
    if (bb == 0 || q.type != kv.type || q.cols != kv.cols ||
        (kv.cols % be) != 0) {
        R.err = "prefill needs matching K-quant attn_q/attn_kv_a with the same width";
        return nullptr;
    }
    const size_t rowBytes = static_cast<size_t>(kv.cols / be) * bb;
    const uint32_t totalRows = q.rows + kv.rows;
    const uint32_t padded = (totalRows + 127u) & ~127u;
    std::vector<uint8_t> buf(static_cast<size_t>(padded) * rowBytes, 0);
    std::memcpy(buf.data(), q.data.data(), q.data.size());
    std::memcpy(buf.data() + q.data.size(), kv.data.data(), kv.data.size());
    rowsOut = padded;
    return R.up(buf.data(), buf.size(), "attn_q+kv_a(padded)");
}
