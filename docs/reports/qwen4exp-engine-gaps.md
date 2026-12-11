# qwen4exp (Qwen4-35B-A3B) — engine-side inventory and gap list

Scope: read-only study of this tree at `qwen4-35b-a3b` (HEAD `75e3363`). No source file was
modified. Every claim below was read out of the tree or out of the real checkpoint at
`/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf` (31.6 GB, 912 tensors,
`general.architecture = qwen4exp`). Where the *meaning* of a tensor is inferred from its shape rather
than from this tree, it is marked **[shape-inferred]**; those must be confirmed against the reference
semantics the parallel agent is extracting.

## 0. Current state: what happens today

```
$ TINYCODER_PREFETCH=0 ./build-cpu/benchmarks/tinycoder_bench \
    --model .../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
[TinyCoder] Model loaded: 28 layers, 1536 hidden, 12 heads.        <- the Qwen2.5-Coder DEFAULTS
[TinyCoder] Unsupported model architecture: "qwen4exp". Supported architectures: qwen2, gemma4, qwen35moe, qwen35
```

Two separate facts, and the first is the one that misleads:

1. `GGUFLoader::parseArchKey` is invoked for a **hard-coded prefix list**
   (`src/cpp/core/GGUFLoader.cpp:926-933`) and `qwen4exp` is not in it, so **not one** numeric
   metadata key is read. `ModelConfig` keeps its constructed defaults
   (`include/ModelConfig.hpp:115-120`: 1536 hidden, 28 layers, 12 heads) while `architecture` and
   `modelName` *are* filled (`GGUFLoader.cpp:662-665`). The loader does not report this — the
   defaults are silently accepted and a "28 layer" model is announced. Any new architecture must add
   both a prefix to that list *and* a validation that reports missing keys instead of inheriting
   defaults.
2. The architecture gate rejects it (`src/cpp/core/ModelLoad.cpp:577-582`), which is at least loud.

### 0.1 Concurrent in-progress patch (read this before acting on "MISSING")

While this inventory was being written, a parallel patch appeared in the working tree
(`include/ModelConfig.hpp` +56, `include/Model.hpp` +38, `src/cpp/core/GGUFLoader.cpp` +153, all
uncommitted at the time of writing) which already implements **§1 and most of §2** under
`qwen4`-prefixed names: `ARCH_QWEN4EXP` + `isSupportedArchitecture`, `qwen4RecurrentLayers`,
`qwen4CompressRatios`, `hcLowRank`, `perLayerInputDim`, `ple*`, and the `parseArchKey("qwen4exp")`
arms for every key in §1 (including `attention.layer_norm_rms_epsilon`). Treat this report as the
inventory against `HEAD`; where a name below differs (e.g. `recurrentLayers` vs
`qwen4RecurrentLayers`, `pleLayers` vector vs a scalar `pleLayer`), the in-tree name wins. The
scalar `pleLayer` is adequate: the converter stores exactly one PLE block.

One concrete defect in that patch, visible in the diff: the hyper-connection field comments have the
matmul direction **inverted**. In GGUF order `[ne0, ne1] = [cols, rows]`, so
`hc_*_down_inject.weight` (8192, 260) is **8192 → 260** and `hc_*_up.weight` (256, 8192) is
**256 → 8192**; `output_hc_down.weight` (8192, 256) is **8192 → 256** and `output_hc_up.weight`
(256, 8192) is **256 → 8192**. The comments read "hcCount*hiddenSize -> hcLowRank" on the *up*
fields and "(hcLowRank + hcCount) -> hcCount*hiddenSize" on the *down* fields, i.e. reversed. The
loader is unaffected (`loadQuantized` takes rows/cols from the file, `ModelLoad.cpp:897-913`), but a
forward written from those comments will call the pair in the wrong order. The same trap applies to
`ssm_beta_alpha` (2048, 64 = 2048 → 64) and to my §2 entries, which are all written in
`cols → rows` order.

## 1. Config: metadata carried vs `ModelConfig` fields

Full key list read from the checkpoint header. "✓ reuse" means an existing `ModelConfig` field
already has the right meaning (the key still needs a `parseArchKey("qwen4exp")` arm, because the
loader only parses the eight known prefixes).

| qwen4exp key | value | existing field (`include/ModelConfig.hpp`) | verdict |
|---|---|---|---|
| `block_count` | 41 | `numLayers` :118 | ✓ reuse (41 includes the MTP block; `nextnPredictLayers` marks it, as for qwen35) |
| `context_length` | 1048576 | `maxSeqLen` :125 | ✓ reuse (the context planner caps it, `ModelLoad.cpp:461+`) |
| `embedding_length` | 2048 | `hiddenSize` :116 | ✓ reuse |
| `attention.head_count` | 16 | `numAttentionHeads` :119 | ✓ reuse |
| `attention.head_count_kv` | 2 | `numKVHeads` :120 | ✓ reuse (scalar path; the GLM array branch at `GGUFLoader.cpp:696-718` must not trigger) |
| `attention.key_length` | 256 | `attentionKeyLength` :181 | ✓ reuse, **but** `headDim` derivation must be extended: `ModelLoad.cpp:997-1006` lists only qwen35/qwen35moe/inkling/gemma4, so qwen4exp would get `headDim = 2048/16 = 128` instead of 256 |
| `attention.value_length` | 256 | `attentionValueLength` :182 | ✓ reuse |
| `attention.layer_norm_rms_epsilon` | 1e-6 | — | **MISSING**: the parsed key is `attention.layer_norm_epsilon` (`GGUFLoader.cpp:837`), a different name. The value equals the hard-coded `1e-6` in the qwen35 code (`ModelQwen35.cpp:416`), so it only matters for correctness-by-construction. Add `float rmsNormEpsilon = 1e-5f;` |
| `attention.recurrent_layers` | bool[41] | — | **MISSING** `std::vector<uint8_t> recurrentLayers;` (empty = derive from `fullAttentionInterval`, the qwen35 rule at `ModelInternal.hpp:62-71`) |
| `attention.compress_ratios` | uint32[41], 4 on the 10 full-attn text blocks + MTP | — | **MISSING** `std::vector<uint32_t> compressRatios;` (0 = dense attention). This is the QSA switch **and** the pool size |
| `attention.indexer.head_count` | 4 | `indexerHeadCount` :222 | ✓ reuse (field exists for glm5-next) |
| `attention.indexer.key_length` | 128 | `indexerKeyLength` :223 | ✓ reuse |
| `attention.indexer.top_k` | 2048 | `indexerTopK` :224 | ✓ reuse |
| `attention.indexer.kpool` | *absent* | `indexerKpool` :225 | ✓ derive: kpool = the single non-zero `compressRatios` value (4) |
| `rope.freq_base` | 1e7 | `ropeTheta` :126 | ✓ reuse |
| `rope.dimension_count` | 64 | `ropeDimensionCount` :148 | ✓ reuse |
| `rope.dimension_sections` | [11,11,10,0] | `ropeDimensionSections[4]` :183 | ✓ reuse |
| `ssm.conv_kernel` / `inner_size` / `state_size` / `group_count` / `time_step_rank` | 4 / 4096 / 128 / 16 / 32 | :152-156 | ✓ reuse, all five |
| `expert_count` / `expert_used_count` | 256 / 8 | :141,146 | ✓ reuse |
| `expert_feed_forward_length` / `expert_shared_feed_forward_length` | 512 / 512 | :147,157 | ✓ reuse |
| `full_attention_interval` | 4 | `fullAttentionInterval` :151 | ✓ reuse (fallback if `recurrent_layers` absent) |
| `hyper_connection.count` | 4 | `hcCount` :227 | ✓ reuse (same meaning, glm5-next field) |
| `hyper_connection.low_rank` | 256 | — | **MISSING** `uint32_t hcLowRank = 0;` |
| `nextn_predict_layers` | 1 | `nextnPredictLayers` :176 | ✓ reuse |
| `embedding_length_per_layer_input` | 128 | — | **MISSING** `uint32_t nEmbdPerLayerInput = 0;` (the Gemma4 per-layer width at `Model.hpp:997` is derived from a tensor, not from metadata) |
| `ple.layers` | [1] | — | **MISSING** `std::vector<uint32_t> pleLayers;` (only one PLE module is representable — the reference enforces the same, `qwen4exp.cpp:98-100`) |
| `ple.ngram_size` | 3 | — | **MISSING** `uint32_t pleNgramSize = 0;` |
| `ple.heads_per_ngram` | 8 | — | **MISSING** `uint32_t pleHeadsPerNgram = 0;` (`n_heads = (ngram-1)*per_gram = 16`) |
| `ple.conv_kernel` | 4 | — | **MISSING** `uint32_t pleConvKernel = 0;` |
| `ple.eos_token_id` / `ple.image_token_id` | 248044 / 248056 | — | **MISSING** `int32_t pleEosTokenId = -1; int32_t pleImageTokenId = -1;` |
| `ple.head_offsets` | uint64[16] | — | **MISSING** `std::vector<uint32_t> pleHeadOffsets;` (narrows to int32; the reference rejects ranges past `INT32_MAX`) |
| `ple.head_vocab_sizes` | uint64[16] | — | **MISSING** `std::vector<uint32_t> pleHeadVocabSizes;` |
| `ple.layer_multipliers` | int64[3] | — | **MISSING** `std::vector<uint64_t> pleLayerMultipliers;` (64-bit hash constants, used as `(uint64_t)tok * mult`) |
| `general.name` | Qwen4-35B-A3B | `modelName` :111 | ✓ reuse, but `isSupportedModel` (:75-104) does not list it (warning only) |

Array keys arrive from `GGUFLoader` as comma-joined strings (`GGUFLoader.cpp:603-604`), so the
`recurrent_layers` / `compress_ratios` / `ple.*` arms can follow the existing comma-splitting
pattern at `GGUFLoader.cpp:749-765`.

Two loader hazards that bite *after* the arch gate is opened:

* **Multi-part GGUF is unsupported.** `GGUFLoader` opens one `std::ifstream` and one
  `mmap` (`GGUFLoader.cpp:1113-1145`); `split.count = 2`, `split.no` and `split.tensors.count` are
  not read anywhere in the tree (`grep -rn "split\." src include` → nothing). Shard 1 holds 911
  tensors, shard 2 holds exactly one: `per_layer_token_embd.weight` (11.52 GB, IQ4_NL, 128 ×
  160003584). That tensor is read **on every forward** (block 1's PLE), so the model cannot run
  at all without multi-part support. Tensor offsets are per-file, so the fix is a per-shard
  `GGUFTensorInfo` + a base pointer per shard, not a concatenation.
* **The Gemma4 per-layer-input probe hijacks the PLE table.** `ModelLoad.cpp:1153-1168` fires on the
  mere presence of `per_layer_token_embd.weight`, loads it plus `per_layer_model_proj.weight` (absent
  here) and then hard-fails with "per-layer input tables are incomplete". qwen4exp's table has a
  different meaning (n-gram hash gather, not a per-layer token table) and must be excluded from that
  block by architecture.

## 2. Tensor binding table

912 tensors, 41 blocks. Block 40 is the MTP block (full attention + QSA + `nextn.*`, no `ssm.*`);
blocks 3,7,…,39 are the ten full-attention text blocks; the other 30 are GDN. Shapes are GGUF order
`[ne0, ne1, …]` = `[cols, rows, …]` for `QuantizedMatrix` (`ModelLoad.cpp:897-913`). "MISSING"
means no field of `Model::LayerWeights` (`include/Model.hpp:304-436`) or `Model` can hold it.

### 2.1 Per-block, all 41 blocks

| tensor | type / shape | existing field | verdict |
|---|---|---|---|
| `blk.N.ffn_gate_inp.weight` | F32 2048×256 | `ffnGateInpMoe` :417 | ✓ reuse. Note `loadQuantized` keeps it F32 and the batch SIMD path covers F32 (`QuantizedMatrix.cpp:156-163`) |
| `blk.N.ffn_gate_inp_shexp.weight` | F32 2048 (1 row) | `ffnGateInpShexp` :426 | ✓ reuse; a 1-D F32 tensor loads as rows=1 (`ModelLoad.cpp:906-909`) and `computeQwen35MoE` already does `matMulVec(input,&g)` (`ModelMoE.cpp:308-312`) |
| `blk.N.ffn_gate_exps.weight` | IQ4_XS 2048×512×256 | `ffnGateExps` :420 | ✓ reuse (flattens to 131072 rows, `ModelLoad.cpp:910-913`) |
| `blk.N.ffn_up_exps.weight` | IQ4_XS 2048×512×256 | `ffnUpExps` :421 | ✓ reuse |
| `blk.N.ffn_down_exps.weight` | Q4_K 512×2048×256 | `ffnDownExpsMoe` :422 | ✓ reuse |
| `blk.N.ffn_gate_shexp.weight` | Q8_0 2048×512 | `ffnGateShexp` :423 | ✓ reuse |
| `blk.N.ffn_up_shexp.weight` | Q8_0 2048×512 | `ffnUpShexp` :424 | ✓ reuse |
| `blk.N.ffn_down_shexp.weight` | Q8_0 512×2048 | `ffnDownShexp` :425 | ✓ reuse |
| `blk.N.hc_attn_norm.weight` | F32 8192 | — | **MISSING** `tinycoder::Array<float> hcAttnNorm;` (8192 floats = hc gamma **per stream**) |
| `blk.N.hc_attn_down_inject.weight` | Q8_0 8192×260 | — | **MISSING** `QuantizedMatrix hcAttnDownInject;` (260 = low_rank 256 + hc 4; the last 4 rows are the per-stream inject weights) |
| `blk.N.hc_attn_up.weight` | Q6_K 8192×256 | — | **MISSING** `QuantizedMatrix hcAttnUp;` (256 → 8192) |
| `blk.N.hc_ffn_norm.weight` | F32 8192 | — | **MISSING** `tinycoder::Array<float> hcFfnNorm;` |
| `blk.N.hc_ffn_down_inject.weight` | Q8_0 8192×260 | — | **MISSING** `QuantizedMatrix hcFfnDownInject;` |
| `blk.N.hc_ffn_up.weight` | Q6_K 8192×256 | — | **MISSING** `QuantizedMatrix hcFfnUp;` |
| `blk.N.attn_norm.weight` / `post_attention_norm.weight` / `ffn_norm.weight` | **absent** | `rmsNormAttn`/`postAttnNorm`/`rmsNormFFN` | must stay empty: the hyper-connection mixer *is* the norm. A loader copied from the qwen35 arm would leave them empty and the shared forward would dereference null |

There are no `ffn_gate_up_exps` (fused) tensors: the expert FFN is the **separate** gate/up layout,
so `computeQwen35MoE`'s non-fused branch (`ModelMoE.cpp:280-286`) is the one exercised.

### 2.2 GDN blocks (30: 0,1,2,4,…,38)

| tensor | type / shape | existing field | verdict |
|---|---|---|---|
| `blk.N.attn_qkv_gate.weight` | Q5_K 2048×12288 | `attnQKV` :385 | ✓ reuse the field; the semantics are **q(2048) \| k(2048) \| v(4096) \| z(4096)**, i.e. z is the *last* `ssm_dt_rank*ssm_d_state` rows (`qwen4exp.cpp:698-712`). qwen35 keeps z in `attnGate` :386 — either slice the fused matrix or keep the field unset; no new field needed |
| `blk.N.ssm_conv1d.weight` | F32 4×8192 | `ssmConv1d` :408 | ✓ reuse. Layout `[kernel][channel]` matches the qwen35 conv loop exactly (`ModelQwen35.cpp:479-491`) |
| `blk.N.ssm_a` | F32 32 | `ssmABroadcast` :400 | ✓ reuse (one decay per *value head*, same as qwen35) |
| `blk.N.ssm_dt.bias` | F32 32 | `ssmDtBiasFull` :401 | ✓ reuse |
| `blk.N.ssm_beta_alpha.weight` | Q8_0 2048×64 | `ssmBetaQ`/`ssmAlphaQ` :404-405 | **MISSING as a pair**: it is one fused `[hidden × 2*nVHeads]` matrix, beta in rows [0,32), alpha in [32,64). Proposed `QuantizedMatrix ssmBetaAlpha;` (2048×64) → one GEMV instead of two; `matMulVecRows(x, 0, 32, …)` / `(x, 32, 32, …)` also works and needs no new field (`Model.hpp:114`) |
| `blk.N.ssm_norm.weight` | F32 128 | `ssmNorm` :414 | ✓ reuse (per value head, over `headV = 128`) |
| `blk.N.ssm_out.weight` | Q8_0 4096×2048 | `ssmOut` :409 | ✓ reuse |
| `blk.N.attn_q.weight` … | **absent** | `attnQ`… | qwen35's recurrent branch keeps these empty; the shared full-attention code must not run on these blocks |

### 2.3 Full-attention blocks (10 text + block 40)

| tensor | type / shape | existing field | verdict |
|---|---|---|---|
| `blk.N.attn_q.weight` | Q8_0 2048×8192 | `attnQ` :322 | ✓ reuse: it is **Q+gate interleaved per head** (`[q(h) \| gate(h)]`, 2·headDim stride), which is exactly the layout `forwardQwen35FullAttention` already expects (`ModelQwen35.cpp:200-208`, `:227-231`, `:320-332`) |
| `blk.N.attn_k.weight` / `attn_v.weight` | Q8_0 2048×512 | `attnK`/`attnV` :323-324 | ✓ reuse (2 KV heads × 256) |
| `blk.N.attn_output.weight` | Q8_0 4096×2048 | `attnO` :325 | ✓ reuse |
| `blk.N.attn_q_norm.weight` / `attn_k_norm.weight` | F32 256 | `attnQNorm`/`attnKNorm` :363-364 | ✓ reuse |
| `blk.N.indexer.q_proj.weight` | **BF16** 2048×512 | — | **MISSING** `QuantizedMatrix idxQProj;`. BF16 has no SIMD or GPU kernel; load via `loadQuantizedBF16ToF32` (`ModelLoad.cpp:1026-1046`) into an F32 512×2048 matrix (4 MB) |
| `blk.N.indexer.k_proj.weight` | **BF16** 2048×128 | — | **MISSING** `QuantizedMatrix idxKProj;` (F32 128×2048, 1 MB) |
| `blk.N.indexer.q_norm.weight` / `k_norm.weight` | F32 128 | — | **MISSING** `tinycoder::Array<float> idxQNorm; idxKNorm;` (RMS, head_dim 128) |
| `blk.N.ple_key.weight` (block 1 only) | **BF16** 2048×8192 | — | **MISSING** `QuantizedMatrix pleKey;` — F32 is 67 MB/token of extra traffic vs 33 MB as BF16; acceptable for M5, and a BF16 dot can be added later |
| `blk.N.ple_value.weight` (block 1 only) | **BF16** 2048×2048 | — | **MISSING** `QuantizedMatrix pleValue;` (F32, 17 MB) |
| `blk.N.ple_conv1d.weight` (block 1 only) | **F16** 4×8192 | — | **MISSING** `QuantizedMatrix pleConv1d;`. The qwen35 conv loop reinterprets the buffer as `const float*` (`ModelQwen35.cpp:481`), so this tensor must be converted F16→F32 at load or given its own loop |
| `blk.N.ple_norm_key/query/conv.weight` (block 1 only) | F32 8192 | — | **MISSING** three `tinycoder::Array<float>` of 8192 |

### 2.4 MTP block (40) and global tensors

| tensor | type / shape | existing field | verdict |
|---|---|---|---|
| `blk.40.nextn.eh_proj.weight` | Q5_K 4096×2048 | `nextnEhProj` :429 | ✓ reuse (the reference applies it per hc stream: `[2*n_embd, n_embd]` over a `[2*n_embd, hc, T]` concat, so it yields `[n_embd, hc, T]`) |
| `blk.40.nextn.enorm.weight` / `hnorm.weight` | F32 2048 / 8192 | `nextnEnorm`/`nextnHnorm` :430-431 | ✓ reuse (hnorm is per stream → 8192) |
| `blk.40.nextn.hc_head_norm/down/up.weight` | F32 8192 / Q5_K 8192×256 / 256×8192 | — | **MISSING** `nextnHcHeadNorm` (Array<float> 8192), `nextnHcHeadDown`, `nextnHcHeadUp`. `nextnSharedHeadNorm` :432 does not exist in this checkpoint |
| `output_hc_norm.weight` | F32 8192 | — | **MISSING** (Model member) `Array<float> outputHcNorm;` |
| `output_hc_down.weight` | Q8_0 8192×256 | — | **MISSING** `QuantizedMatrix outputHcDown;` |
| `output_hc_up.weight` | Q8_0 256×8192 | — | **MISSING** `QuantizedMatrix outputHcUp;` |
| `output_norm.weight` | **absent** | `finalNorm_` | the final hyper-connection mixer replaces the output norm (`qwen4exp.cpp:535-545`). `ModelLoad.cpp:1209-1212` leaves `finalNorm_` empty; `ModelForward.cpp:1475-1479` then calls `rmsNormSIMD(…, nullptr, …)` |
| `output.weight` | Q6_K 2048×248320 | `lmHead_` (+ `lmHeadQ8K_`) | ✓ reuse, separate (untied) head, already handled generically (`ModelLoad.cpp:1172-1205`) |
| `token_embd.weight` | Q5_K 2048×248320 | `quantizedEmbeddings_` | ✓ reuse (Q5_K is in `supportedEmbeddingType`, `ModelGPU.cpp:143-155`) |
| `per_layer_token_embd.weight` | IQ4_NL 128×160003584 | `perLayerTokEmbd` :994 | ⚠ field shape fits (rows 160M < 2^32) and IQ4_NL rows are 32-element blocks, so `128 % 32 == 0` and `loadQuantized`'s byte math is correct — but see the loader hijack in §1, and the 11.5 GB table lives in shard 2 |

Zero-copy: `loadQuantized` adopts the mmap pointer (`ModelLoad.cpp:961-963`), so binding these adds no
RSS beyond the page cache.

## 3. Reuse map per compute step

| step | verdict | evidence / what is missing |
|---|---|---|
| **GDN (gated delta net)** | **reuse with one-line change** | `Model::forwardQwen35Recurrent` (`ModelQwen35.cpp:375-651`) already implements exactly this recurrence: `beta = sigmoid(ssm_beta·x)`, `alpha = softplus(ssm_alpha·x + dt)`, `gate = alpha * ssm_a`, decay `exp(gate)`, conv1d over `[q\|k\|v]` with `[kernel][channel]` weights, per-head L2-norm of q/k with the grouped/tiled V-head switch, the delta rule, and gated RMSNorm. Differences: (a) qwen4exp puts **z last inside `attn_qkv_gate`** instead of a separate `attn_gate` (lines 458-461 read `w.attnGate`); (b) the output gate is **sigmoid(z), not silu(z)** — the reference calls this "the one numerical difference from Qwen3.5's GDN" (`qwen4exp.cpp:594-601`, engine line 616); (c) beta/alpha come from one fused 64-wide GEMV. Geometry (headV 128, nVHeads 32, nKHeads 16, conv 4, channels 8192) is all `config_`-driven already. |
| **full attention (dense path)** | **reuse** | `forwardQwen35FullAttention` (`ModelQwen35.cpp:185-349`) is structurally identical: per-head Q RMSNorm out of the interleaved Q+gate projection, K RMSNorm, MRoPE, KV store, sigmoid(gate) epilogue, output projection. `headDim = 256` takes the generic online-softmax branch (line 263) — also what qwen4exp needs. `applyMRoPE` (`ModelQwen35.cpp:113-179`) is directly correct here: `ropeDimensionCount = 64` with sections [11,11,10,0] collapses to one position stream for text, and `rope.freq_base` enters only through `theta_scale`. |
| **QSA sparse attention** | **new (adapt the mask, reuse the attention body)** | Only the *selection* is new: indexer k_proj → per-token 128-d raw key; pooled key = **mean** of the `kpool` members, then RMSNorm, then RoPE at the first member's position; score = Σ over 4 heads of `relu(q·pooled)` × `1/sqrt(128)`; `top_k` over pools with budget `top_k/kpool = 512`, then the ≤ `kpool-1` tail cells. `ModelGlm5.cpp:618-741` is the nearest existing implementation but is **not** the same function: GLM's pooling is a softmax-weighted sum with `idx_gate`/`ape` tensors and the score uses learned per-head weights (`ModelGlm5.cpp:621-645`, `:672-688`), and it lives in a separate engine (`Glm5Engine`, `include/Glm5Engine.hpp:45-70`) with its own `Layer`/`W` types (`ModelGlm5.cpp:59-116`) — not callable from `Model`. The `partial_sort` comparator, the `n_top_pool = min(n_pool, top_k/kpool)` budget and the "tail is always visible" rule can be lifted verbatim. The masked attention itself can reuse the same online-softmax loop with an `visible[]` predicate. |
| **MoE top-k + routed experts** | **reuse** | `Model::computeQwen35MoE` (`ModelMoE.cpp:165-339`): softmax over all 256, `partial_sort` top-8, **renormalise** (lines 252-256) — matching the reference's `norm_w = true` argument, separate gate/up expert rows (`:280-286`), SwiGLU (`:289-293`), per-expert down (`:296-301`). No expert-count limit found in the CPU path; the GPU path already runs 256 experts for the 35B-A3B row. |
| **shared expert** | **reuse** | same function, `ModelMoE.cpp:305-328`: three Q8_0 matvecs plus the scalar sigmoid gate from the 1-row `ffn_gate_inp_shexp`, then `out += sigmoid(g)·down`. This is exactly the reference's `ffn_shexp * sigmoid(gate)` (llama.cpp `src/models/qwen4exp.cpp:1234-1257`). |
| **hyper-connection** | **new math; GLM5 not reusable** | `hcPreFromMixes` (`ModelGlm5.cpp:347-399`) is a different operator: it consumes 24 `mixes` (4 pre + 4 post + 16 comb), computes an hc×hc mixing matrix and Sinkhorn-normalises it for `hc_iters = 20` iterations with `hc_eps`. qwen4exp has **no hc×hc mixing matrix and no Sinkhorn**; it is a rank-256 bottleneck: `xn = rmsnorm(concat 4 streams) * gamma[4][2048]` → `down_inject` 8192→260 → `silu` on the first 256 rows (`lo`), `inject` = the last 4 rows → `up` 256→8192 → `gate`; `mixed = mean_h(xn_h * sigmoid(gate_h))`; combine `res_h += block_out * (2*sigmoid(inject_h))`. The **checkpoint layout does not match**: GLM5 has `hc_attn_fn` (one projection to 24 mixes) plus `hc_attn_base`/`hc_attn_scale` (`ModelGlm5.cpp:80-82`), qwen4exp has `hc_*_norm` (gamma `[n_embd, hc]`), `hc_*_down_inject` (8192×260) and `hc_*_up` (256×8192). So: **new** function (~60 lines), but it reuses `rmsNormSIMD` over `hc*hidden`, one `QuantizedMatrix::matMulVec` at 8192→260, one at 256→8192, and `siluSIMD`. |
| **PLE (n-gram hash embedding)** | **new** | Nothing in the tree hashes token n-grams. The Gemma4 per-layer input table (`Model.hpp:994-997`, `ModelLoad.cpp:1153-1168`) is a *learned* per-layer table, not an n-gram hash gather. Required: a host-side hash (no ggml op exists; the reference does it host-side for the same reason), a 16-row gather from an 11.5 GB IQ4_NL table, then `ple_key`/`ple_value` BF16 matvecs, a grouped RMSNorm, a per-stream dot → `sign·sqrt(|·|)` → sigmoid gate, a second grouped norm, and a **depthwise causal conv with dilation = ngram_size (3) and 9 cells of history** — the first dilated conv in the tree (the qwen35 conv is plain, `ModelQwen35.cpp:482-491`). |
| **MTP (next-token head)** | **new execution, fields mostly present** | The `nextn.*` tensors are *loaded* for qwen35/qwen35moe (`ModelLoad.cpp:1638-1642`, `:1687-1692`) and **never executed** — `grep nextnEhProj src/cpp/core` finds only the loader. The MTP block's own attention/MoE/hc are the same functions; what is new is the `[enorm(e) ; hnorm(h)]` concat → per-stream `eh_proj`, feeding `h_nextn` back, and `nextn.hc_head_*` as its own final mixer. Not needed for plain generation. |
| **final head** | **new mixer + reuse LM head** | `output_hc_*` mixer replaces the final norm; the LM head itself (`lmHead_`, Q6_K, ROW dispatch at `ModelForward.cpp:1761-1865`) is reused unchanged. `ModelForward.cpp:1475-1479` must be bypassed for this arch. |

### 3.1 Why this cannot be a branch in `ModelForward.cpp`

Every shared buffer, norm and residual in the common layer loop is `hiddenSize` wide:
`hiddenData` is `[seqLen, hiddenSize]` (`include/Model.hpp:1079`), the loop applies
`rmsNormSIMD(hidden, attnNorm, w.rmsNormAttn, hiddenSize)` then the attention then the FFN
(`ModelForward.cpp:587`, `:1023`, `:1047-1063`), and the tail applies `finalNorm_`
(`:1475-1479`). qwen4exp's residual is `[seqLen, hc*hiddenSize]` = 8192 wide, **there is no
per-block norm at all** (the mixer produces the token-mixer and FFN inputs), and the output norm is a
mixer too. The layer template is `mixer → attn/GDN → mixer → MoE → mixer`, not
`norm → attn → residual → norm → ffn → residual`.

The two established precedents for a whole-model forward are `forwardDeepseek2`
(`src/cpp/core/ModelForwardDeepseek2.cpp`, dispatched at `ModelForward.cpp:61-64`) and
`Glm5Engine` (`ModelLoad.cpp:661-673`). A qwen4exp forward should follow the deepseek2 shape: one
new translation unit, reusing the per-step kernels above, rather than ~10 new `if (arch == …)` arms
inside the shared loop. This is the single biggest structural gap (see §6).

## 4. CPU cost reality check

### 4.1 Quant coverage — nothing has to be written

| path | IQ4_XS | Q5_K/Q6_K/Q8_0/Q4_K | IQ4_NL | BF16 | F16 |
|---|---|---|---|---|---|
| CPU scalar fallback | ✓ `dotProductIQ4_XS` `include/GGMLDequantize.hpp:2934` | ✓ | ✓ | ✓ `dequantizeBlock` `:2551`-region | ✓ |
| CPU SIMD batch/GEMV | ✓ `matMulVecBatchIQ4XS_SIMD` dispatched at `src/cpp/core/QuantizedMatrix.cpp:212-213` | ✓ `:202-211`, Q8_0 at `:146-151` | ✓ `:214-215` | ✗ → convert to F32 at load | ✗ → convert |
| GPU decode GEMV | ✓ `launchQGemv` → `kQGemvKxQ8K<kTypeIQ4XS>` (`include/gpu/GpuGemvIQInt8.hpp:1037`, `:1185-1186`) | ✓ int8 GEMV fast path `:984-991` | ✓ | ✗ | ✗ |
| GPU prefill GEMM | ✓ `launchQGemm` `kQGemvKxQ8K` + `kQGemmKxQ8K<kTypeIQ4XS>` (`:801`, `:841`) | ✓ | ✓ | ✗ | ✗ |
| GPU dequant→F16 | ✓ `include/gpu/GpuGemmDispatch.hpp:288-291` | ✓ | ✓ | — | — |
| type-generic GPU GEMV (public API) | ✓ `inklingGemvAsync(23, …)` — `src/cpp/core/cuda/inkling/InklingGemv.cu:1696-1701`, declared `include/gpu/InklingGPU.hpp:42-47`; IQ4_XS decode at `InklingGemv.cu:324`, `:679` | ✓ | ✓ | (BF16 at `:30`) | — |

Caveats: `matMulVecBatchSIMD` requires `cols % 256 == 0` for K-quants and IQ4_XS
(`QuantizedMatrix.cpp:191-193`) and `cols % 32 == 0` for Q8_0 (`:146-149`) — qwen4exp's 2048/4096/
8192 all satisfy this, and the only odd matrix is `hc_*_down_inject` (8192 cols × **260 rows**), whose
row count is not 128-aligned, so the dense stream-k int8 GEMM will refuse it (the documented
`rows % 128` refusal, AGENTS.md §5b) and it lands on the GEMV path, which is correct at 2.1 M
weights. `per_layer_token_embd` needs a **gather**, not a matvec: `QuantizedEmbedding::getRow`
(`Model.hpp:171`) is the thing to generalise (it is a 2-D row gather from a quantized table), and
`128 % 32 == 0` for IQ4_NL, so per-row dequant is well defined.

### 4.2 `tools/gguf_type_census.cpp` — yes, it runs, and what it says

The tool only calls `GGUFLoader::loadMetadata()` (`tools/gguf_type_census.cpp:101-105`) — header
parsing, no tensor payload, no `Model` construction — so it **works on an unsupported architecture
today**; nothing in it consults `isSupportedArchitecture`. It prints
`model / arch / layers / hidden` (`:107-109`), a per-type tensor histogram (`:115-118`) and, with
`--names`, the first ~200 tensor names with their types (`:120-134`).

What that means in practice:

* On this checkpoint it would print `arch=qwen4exp | layers=41 | hidden=2048` — i.e. it is the only
  tool in the tree that already reports the *true* geometry, because it prints raw metadata rather
  than `ModelConfig`. That is exactly why it is the right place to extend for M1.
* Its type histogram is the one honest answer to "is every quant type covered": for this file it is
  `F32 335, Q8_0 302, Q6_K 81, IQ4_XS 80, Q5_K 48, Q4_K 40, BF16 24, F16 1, IQ4_NL 1` over
  shard 1 (911 tensors; shard 2 adds the single IQ4_NL PLE table, 912 total). Two of those
  (BF16, F16) have no SIMD/GPU matmul and drive the F32 conversion in §2.3.
* It reads **one shard only**, so it reports 911 tensors and never sees the 11.5 GB IQ4_NL PLE table;
  a `split.count` line in its header print (and a shard loop) is a two-line addition.
* It reports names and types but no *binding*, which is the number the M1 gate actually needs
  (`912/912 bound, 0 missing`). Extending this tool — or adding `tiny_logits_probe --bind` — is
  preferable to inventing a new one: the acceptance criterion for M1 is its output line, not a
  gtest that skips when the checkpoint is absent.

### 4.3 Bytes per token and whether 30 GB runs here

Box: 125 GB RAM (109 GB available), 72 threads (2× Xeon E5-2686 v4, 36 used by the benchmarks,
~60-100 GB/s practical), RTX 2080 Ti 11 GB sm_75. `nvidia-smi` currently fails
(`Failed to initialize NVML: Driver/library version mismatch`, 595.112), so no GPU number could be
re-measured in this session.

Decode traffic, 40 text blocks + head (bytes = weights actually read per token):

| item | per token |
|---|---|
| routed experts, 8 of 256: (2048×512 IQ4_XS ×2 + 512×2048 Q4_K) × 8 × 40 layers | 520 MB |
| shared expert (3 × Q8_0) × 40 | 134 MB |
| GDN blocks ×30: `attn_qkv_gate` Q5_K 17.3 + `ssm_out` Q8_0 8.9 + rest | 791 MB |
| full-attention blocks ×10: `attn_q` 17.8 + `attn_output` 8.9 + k/v 2.2 + indexer 2.6 | 316 MB |
| hyper-connections ×40: 2 × (Q6_K 8192×256 + Q8_0 8192×260) | 318 MB |
| PLE (block 1 only), BF16→F32 (42 MB if left BF16) | 84 MB |
| LM head Q6_K 2048×248320 | 417 MB |
| **total** | **≈ 2.6 GB/token** |

* Bandwidth-only bound: 2.6 GB ÷ 60-100 GB/s = **24-38 tok/s**.
* Calibration against the row that already exists on this box: the 34.4 GB
  `Ornith-1.5-35B-A3B q8_0` hybrid (experts split CPU/GPU, AGENTS "staged split") runs at
  **22.50 tok/s** decode (`benchmarks/gpu/BENCHMARKS-2080TI.md:27`, mechanism at `:39-60`) while
  streaming ~1.8 GB/token, i.e. **~40 GB/s effective**. The same efficiency on 2.6 GB/token is
  **≈16 tok/s**.
* Realistic expectation for a first working implementation: **5-10 tok/s** single-stream CPU,
  **10-16 tok/s** once the expert split/staging is wired. Prefill is a different problem: 512
  tokens × 2.6 GB is not a weight-bandwidth bound, it is the int8 GEMM (IQ4_XS/Q5_K/Q8_0 are all
  covered) plus, for the first time in this tree, a **sparse-attention selection cost of O(top_k) per
  layer per token** (512 pools × 4 heads × 128-d dots ≈ 262 k MAC/token/layer — negligible) and a
  9-cell dilated PLE conv (also negligible).
* Memory footprint is comfortable: 31.6 GB of file-backed pages in 109 GB of available RAM, so the
  adaptive prefetch at `GGUFLoader.cpp:1176-1230` will pull the whole section in (`mapLength <=
  3/4 * RAM` holds) and steady-state decode is page-cache resident. With the 2 shards this needs the
  multi-part loader first.
* The card cannot hold it (31.6 GB vs 11 GB), so only the hybrid path applies. Note the engine's
  current rule: `TINYCODER_NGL` is honoured for qwen35 only, and **qwen35moe forces full offload**
  (`ModelGPU.cpp:294-303`); the staged expert split used by the 35B-A3B row is a different mechanism
  (pinned host arena + per-layer stream copy, `TINYCODER_MOE_STAGE`). A qwen4exp path must opt into
  the same staged/partial machinery explicitly — it will not be inherited.
* Largest single avoidable cost: the 417 MB LM head per token. The engine already has P0 top-K
  pruning and a Q8_K copy of the head (`ModelForward.cpp:1761-1865`); with 248 320 vocab rows a
  pruned/cached head is worth ~15 % of all decode traffic.

## 5. Milestones (ordered, smallest verifiable step first)

**M0 — metadata.** Add `ARCH_QWEN4EXP` (`include/ModelConfig.hpp:37-72`), the prefix in
`GGUFLoader.cpp:926-933`, and the §1 keys (all except `ple.*` can be a mechanical copy of the
qwen35/glm5 arms). Also extend the `headDim` whitelist at `ModelLoad.cpp:997-1006`, or headDim comes
out 128 instead of 256 and every attention buffer is half-sized. *Verification, on the real
checkpoint, in one command:* the loader prints `41 layers, 2048 hidden, 16 heads` — today it prints
`28 layers, 1536 hidden, 12 heads` — and a new assertion rejects `compressRatios.size() != numLayers`
rather than continuing with defaults.

**M1 — multi-part GGUF + tensor binding, zero MISSING.** Per-shard mmap and per-shard tensor offsets
(§1), then the `LayerWeights`/`Model` fields of §2, plus `load()` shape assertions
(`rows/cols/type` against the metadata-derived geometry, not against a hard-coded table) and a
`--bind` dump. **This is the smallest independently verifiable step on the real checkpoint:**
`tinycoder_bench --model <qwen4> --bind` must print `912/912 tensors bound, 0 missing, 0 shape
mismatches` and exit 0, having loaded all 41 blocks — no forward pass needed, and it catches every
copy-paste error in the 60-odd tensor names before any math runs. Run it once per shard *and* once
for the pair to prove the PLE table is reachable.

**M2 — hyper-connection + one GDN block, single token, zero state.** New mixer function (§3) and the
GDN with `sigmoid(z)` and the fused qkvz slice. Verifiable without a full model: with an empty cache,
`t = 0` has zero recurrent state, so the GDN reduces to `conv1d(silu)(qkv)` → delta rule with
`S = 0` → `out = 0` → the block output is `ssm_out · 0 = 0`, and the mixer's combine becomes
`res_h += 0`. Assert the mixer alone against a hand-computed reference on a fixed 8192-vector, then
assert that block 0's output equals `x` (the identity a zero-state GDN must produce). This is a
strong, cheap gate that catches a wrong inject split, a wrong gamma layout, and a wrong `1/hc` scale.

**M3 — full attention + QSA on the 11 attention blocks.** Reuse `forwardQwen35FullAttention`; add the
indexer cache (raw key per cell, pooled key per pool, `n_pool = kpoolPad(...)`) and the mask. Gate:
the same 11 layers with `compressRatio = 0` forced must reproduce the dense path bit-for-bit (the
selection is the only difference), and with QSA on, the first `kpool` positions must select all
visible cells (nothing to drop yet) — so a short prompt is a free correctness check before long-context
behaviour is trusted.

**M4 — MoE + shared expert.** Bind and call `computeQwen35MoE` unchanged. Gate: per-expert output
against a fp64 reference on one token (the existing `int8_gemm_parity` / `gemv_decode_parity` pattern),
and top-8 membership stability across the CPU/GEMV paths.

**M5 — PLE.** Hash, gather, the six projections/norms, the dilated conv with 9 cells of history.
Gate: with an empty history (first 3 tokens) the conv must equal the sum of the tokens it can see;
the reference resets the window at EOS, which is a one-token test.

**M6 — final mixer + text gate.** Bypass `finalNorm_` (`ModelForward.cpp:1475-1479`), add the
`output_hc_*` mixer, and add a `formatChat` branch (`ModelGeneration.cpp:39+`) — the qwen4 template
requires a `Reasoning effort is set to X.` system line and its 10 KB Jinja body will not render
faithfully (the same failure documented for glm5-next at `ModelGeneration.cpp:44-58`). Then add the
shape to `AnswersQuestion`'s allow-list (`unit_tests/ModelTest.cpp:619-704`, one `isQwen4Exp` bool and
one `!isQwen4Exp` in the skip condition) **in the same change** as any benchmark row, per AGENTS.md.
Gate: `./scripts/text_gate.sh` PASS, then a benchmark row.

**M7 — MTP.** Optional; no generation path needs it, and the reference exposes it as a separate
draft graph. Leave `nextn.*` loaded-but-unused as for qwen35, with a log line saying so.

## 6. The single biggest structural gap

**The residual stream is `hc × n_embd` (4 × 2048 = 8192) and every per-layer RMSNorm is replaced by a
hyper-connection mixer, so no part of the `ModelForward.cpp` layer loop can be reused for a qwen4exp
layer.** The loop, the `ScratchPool`, the KV-cache slot arithmetic, the GPU adapter's layer
descriptors and the final-norm/LM-head tail are all written for `[seqLen, hiddenSize]` with a
`rmsNormAttn`/`rmsNormFFN` per block (`ModelForward.cpp:587`, `:1023`, `:1475-1479`;
`include/Model.hpp:1077-1109`). qwen4exp has no `attn_norm`, no `ffn_norm`, and no `output_norm`
tensor at all — the mixer produces both block inputs and the final hidden state. The consequence is
that this is not a "bind tensors and add an `if`" architecture: it needs a new whole-model forward
(a `ModelForwardQwen4.cpp` following the `forwardDeepseek2` precedent) plus, before that, a
**multi-part GGUF loader**, because the PLE table that blocks 1 of every forward reads lives entirely
in shard 2.

Everything else on the list is genuinely smaller than that: the GDN, full attention, MRoPE, MoE,
shared expert and LM head are reusable with a handful of lines each, and every quant type the
checkpoint uses (IQ4_XS, IQ4_NL, Q5_K, Q6_K, Q8_0, Q4_K) already has CPU SIMD, GPU decode GEMV and
GPU prefill GEMM coverage.
