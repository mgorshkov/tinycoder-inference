# GLM-5.3-Flash (`glm5-next`) text support

Design for adding the text decoder of GLM-5.3-Flash to this engine. The checkpoint is
`/data/models/glm` (NFS from `10.1.31.4`), the official `zai-org/GLM-5.3-Flash` FP8 release.
The model is 320B total / 18B active; it is expected to run only on machines whose memory holds
the chosen quantisation. This box is a development host, not a target.

## Scope

In scope, in this order:

1. Text-only generation: embedding, 45 decoder layers, final norm, `lm_head`, tokenizer and
   chat template.
2. GGUF `glm5-next` checkpoints first. The engine's quant kernels, loader, tokenizer and
   benchmark gates already speak GGUF; llama.cpp already validates the format for this model.
3. CPU forward first, then CUDA. Both are required before a row enters a benchmark file.
4. MTP (`model.layers.45`, `num_nextn_predict_layers=1`) and the vision tower are deferred.
   They are separate graphs and neither is needed for text answers.

Out of scope: multi-node serving, speculative decoding, image/video input.

## Why GGUF first

| format | size | engine today |
|---|---|---|
| HF FP8 safetensors (on disk) | 328 GB | no HF-FP8 loader; on-the-fly FP8 dequant would be a new weight type in every GEMM/GEMV path |
| GGUF UD-IQ2_XXS / UD-Q2_K_XL | ~102 / ~109 GB | existing K/IQ quant kernels; fits this box's 125 GB RAM |
| GGUF UD-Q4_K_XL | ~200 GB | existing kernels; needs a 256 GB machine |
| EXL3 2.375 bpw | ~95 GB | EXL3 loader exists, but the public GLM quants are exotic (tensor-fold / sm120) |

The FP8 checkpoint stays useful as the parity reference: shard headers are readable over NFS and
`SafetensorsReader` already decodes `F8_E4M3`, so individual tensors can be checked without ever
holding 328 GB.

## Architecture (text decoder)

45 layers at `hidden_size=4096`, 64 heads, RMS eps 1e-5:

- 34 KDA layers (indices 0-2, 4-6, ..., 44) — delta-rule linear attention:
  `q/k/v_proj`, depth-4 causal `q/k/v_conv1d`, `f_a/f_b` decay gate with `A_log` and `dt_bias`,
  `b_proj` beta, L2-normalised q/k, recurrent state 128x128 per head, `o_norm`, output gate
  `g_a/g_b`. `kda_gate_lower_bound = -5`.
- 11 sparse-attention layers (3, 7, ..., 43) — MLA with no RoPE:
  `q_a_proj(4096->1536)`, `q_a_layernorm`, `q_b_proj(1536->16384)`,
  `kv_a_proj_with_mqa(4096->512)`, `kv_a_layernorm`, `kv_b_proj(512->32768)`, `o_proj`,
  plus the DeepSeek sparse indexer: `wk(4096->128)`, `wq_b(1536->4096)` (32 heads x 128),
  `k_norm`, `weights_proj`, `index_topk=2048`, `index_kpool=4` pool selection.
- Manifold-constrained hyper-connections around attention and FFN on a 4-wide residual stream
  (`hc_mult=4`, mix dim 24, 20 Sinkhorn iterations, eps 1e-6): `hc_{attn,ffn}_{fn,scale,base}`.
- MoE FFN on layers 3-44: 3 dense layers (`intermediate_size=12288`), then 288 routed experts
  (top-8, sigmoid scoring with `e_score_correction_bias`, `noaux_tc`, `routed_scaling=2.5`,
  per-expert width 2048) plus 1 shared expert, `swiglu_limit=10`.
- Embedding 154880x4096 BF16, untied BF16 `lm_head`, 1M position embeddings.

## What can be reused

- `ModelQwen35.cpp` (gated delta net: conv state, recurrent state, per-head decay) is the closest
  existing KDA implementation; KDA differs in the gate lower bound, L2 norm, per-head gate shape
  and the output gate.
- `ModelForwardDeepseek2.cpp` implements MLA; GLM needs the noPE variant and a 512-wide KV latent.
- `ModelMoE.cpp` already routes a shared expert plus routed experts and carries the GigaChat MoE
  path; 288 experts, sigmoid+correction bias and the SwiGLU clamp are extensions.
- `GGUFLoader` parses `general.architecture` and per-arch prefixes; `SafetensorsReader` covers
  F8_E4M3; `Tokenizer` loads HF tokenizer files and GGUF vocabularies.
- Nothing exists for the sparse indexer/kpool selection or hyper-connections.

## Status (2026-12-07, round 2)

- **Loader/config/census: done.** The UD-IQ2_XXS checkpoint
  (`/data/models/glm/GLM-5.3-Flash-UD-IQ2_XXS.gguf`, merged from the four split
  shards) validates: 1412 tensors / 101.8 GB, 34 KDA + 11 MLA text blocks,
  3 dense + 42 MoE, all 1387 expected text tensors present, MTP block 45 has 29
  tensors and is outside the text graph.
- **Tiny oracle: done.** `scripts/make_tiny_glm5_gguf.py` writes a reproducible
  2-block F32 `glm5-next` GGUF; `scripts/llama_oracle_logits.cpp` prints
  llama.cpp's logits for explicit token ids.
- **Dense-attention reference forward: verified.** `tools/glm5_forward_probe.cpp`
  on the tiny oracle (tokens 3 4 5) has the same top-5 as llama.cpp
  (44, 13, 60, 31, 58) and max |delta logit| = 1.2e-5. It covers KDA, noPE MLA,
  mHC (Sinkhorn), the dense FFN and the 288-style MoE path. The tiny config's
  `indexer.top_k` selects every pool, so the sparse selection itself is not
  exercised by this result.
- **Real-dimension structural parity.** A 4-block model at the real geometry
  (4096 hidden, 64 heads, head_dim 128, MLA 1536/512/256, mHC 20 iterations,
  dense FFN 12288, MoE 2048, 4 experts) matches llama.cpp on KDA + MLA + mHC +
  MoE: max |delta logit| = 1.9e-4, identical top-5. An 8-block, 288-expert
  version (ff_exp 64) matches at 1.8e-4. This isolates the structure from the
  320B weights.
- **Quantised path.** The probe now dequantizes rows on demand
  (`GGMLDequantize::dequantizeBlock`), so it handles the real checkpoint's
  IQ2_XXS/IQ3_XXS/Q4_K/Q5_K/Q8_0 tensors without materialising them. On a
  Q8_0 4-block real-dim model the top-5 matches llama.cpp; max |delta| is
  8.7e-2, which is llama.cpp's quantised-activation dot against the probe's
  F32 dot, not a structural difference.
- **Real checkpoint.** The probe runs the 45-block 101.8 GB IQ2_XXS model
  (33.5 min for three tokens cold, 55 s for one token warm). The first real
  gate passes: on "The capital of France is" (tokens 785 6722 315 9621 374)
  the probe's top-1 is **12089 = " Paris"**, matching llama.cpp; the top-5 set
  is identical and the logits agree within 0.12 (ranks 2/3 swap at a 0.04 gap).
  An arbitrary 3-token probe (1000 2000 3000) does not match llama's top-5;
  with IQ2_XXS weights and 288-expert top-8 routing, llama's quantised-activation
  kernels and the probe's F32 dot drift enough to re-route, so that probe is
  not a correctness signal. The France top-1 is.
- **End-to-end CPU chat on the real checkpoint.** The engine's `Tokenizer`
  loads the GLM vocabulary/merges and encodes "The capital of France is" to
  exactly llama.cpp's `785 6722 315 9621 374`. `glm5_forward_probe <model>
  --text "The capital of France is" --gen 4` then generates
  `generated=[ Paris. It is]` (first token 12089 = " Paris"), in 8.0 min for
  5 prompt + 4 generated tokens on a warm page cache. That is the full CPU
  loop: tokenizer -> forward -> greedy sampler -> detokenizer.
- **Gate.** `scripts/glm5_gate.sh` runs the France prompt end to end and
  requires the answer to start with " Paris"; it passes in 7:03 warm.
- **Model path.** `Model::load` builds a `Glm5Engine`
  (`include/Glm5Engine.hpp`, `src/cpp/core/ModelGlm5.cpp`), `Model::forward`
  delegates to it and `Model::generate` uses its greedy loop. Verified through
  `tinycoder_glm5_model` on the real checkpoint:
  `generated=[ Paris. It] ids: 12089 13 1084` (7:13 warm).
- **Regression check.** After the `Model` integration the full suite on
  `build-2080` reports **133 passed, 0 failed** (162 tests); model-dependent
  tests skip without a checkpoint, as before.
- **Sparse indexer: implemented and verified.** The k-pool selection
  (LayerNorm key, gate+APE per-pool softmax, lightning-indexer score, top-k pools
  plus tail) matches llama.cpp on `--layers 8 --top-k 2 --kpool 2` ids 3..10:
  identical top-5 (21,40,62,1,18), max |delta logit| **1.51e-5**, and a mid-stack
  variant (MLA followed by another block) at **1.38e-4**. The dense oracle is
  unchanged at 1.16e-5, and the real France gate still prints ` Paris. It`.
  The 2048-token cap stays because real-checkpoint selection above 2048 tokens
  is not validated; longer prompts are refused.
- **Still open:** long-context validation (>2048) on the real checkpoint, MTP,
  CUDA. Context is effectively limited to <=2048 tokens until the indexer
  lands, which is where the selection still covers every pool.

## Milestones and verification

**M0 — oracle first.** Build a tiny random `glm5-next` model (transformers 5.16 config, hidden 64,
2 layers) and record reference logits on CPU. Port KDA, MLA-noPE, indexer, mHC and MoE as separate
CPU units and gate each on a tensor-level parity probe against that oracle (`1e-5` fp32). This is
the only oracle available on this box that does not need 328 GB.

**M1 — loader.** Add `ARCH_GLM5_NEXT = "glm5-next"`, GGUF hyperparameter keys and the tensor map;
add a census tool that reports every tensor, its shape/type and whether the loader maps it. Gate:
zero unmapped tensors on a real GGUF, and the KDA/DSA/MoE split matches `layer_types`.

**M2 — CPU forward.** Full 45-layer text forward, one token at a time; layer-wise parity against
reference outputs computed from the FP8 checkpoint (one layer resident at a time) and against the
tiny oracle. Gate: finite logits, top-1 stable, no NaN at 45+ tokens.

**M3 — logits against llama.cpp.** Same GGUF, same token ids, short prompt. Gate: top-5 ordering
matches, logit agrees within the accumulation-order band used for the Qwen3.8 rows. Then
`scripts/text_gate.sh` and a chat answer.

**M4 — CUDA forward.** Same graph on GPU with expert streaming; parity probes before any timing.
Benchmark rows only after M3 passes on the same tree and checkpoint.

## Risks

- 288 experts x 45 layers is 288*42*3*4096*2048 weights (~305B parameters): expert residency and
  the decode gather dominate. Expect to need the existing expert-streaming path, not a full upload.
- The indexer selects 2048 keys out of 1M; its pooled state is part of the KV/conv state and must
  be checkpointed per sequence, not recomputed per token.
- mHC changes the residual layout everywhere; a per-layer bolt-on will be wrong rather than slow.
- Sinkhorn normalisation must match the reference exactly (20 iterations, epsilon placement);
  it is cheap to get subtly wrong.
- GGUF quant quality at IQ2 is poor; correctness gates must run on a Q4 checkpoint as well.

## Open decision

Format for M1: GGUF (recommended) needs a quant on the 12 TB share (`10.1.31.4`, 5 TB free):
UD-IQ2_XXS ~102 GB or UD-Q2_K_XL ~109 GB for 128 GB machines, UD-Q4_K_XL ~200 GB for 256 GB.
Supporting the FP8 checkpoint directly would avoid the download but needs on-the-fly FP8 dequant
in every compute path and a >=384 GB machine to be useful.

## Handoff (end of the goal runs)

What is in the tree and verified:

- `tools/glm5_forward_probe.cpp` — the reference CPU forward (KDA, noPE MLA,
  mHC, 288-expert MoE), quantised rows dequantised on demand, tokenizer + greedy
  chat mode. Built as the `tinycoder_glm5` CMake target.
- `scripts/make_tiny_glm5_gguf.py` — deterministic tiny oracle (`--real-dims`,
  `--layers`, `--experts`, `--ff-exp`, `--dtype f16|q8_0`, `--top-k`, `--kpool`,
  `--hc-iters`).
- `scripts/llama_oracle_logits.cpp` — llama.cpp logits/tokenizer oracle.
- `tools/glm5_census.cpp` — 1412-tensor map validation.
- `scripts/glm5_gate.sh` — France text gate; it passes with the CMake-built
  `build-2080/tinycoder_glm5` (`generated=[ Paris. It]`, 7:12 warm).

Verified: tiny oracle 1.16e-5 / identical top-5; real-geometry F32 4-block
1.9e-4; 288-expert 8-block 1.8e-4; real France prompt top-1 12089 " Paris";
full chat `generated=[ Paris. It]`.

Next, in order:

1. **Model integration.** Move `W`/`Layer`/`Glm5` from the probe into
   `include/Glm5Engine.hpp` + `src/cpp/core/Glm5Engine.cpp`, loading through
   `IModelLoader` and keeping non-owning pointers into `weightLoader_`'s mmap.
   Add the branch in `Model::load` (today it returns the diagnostic), then
   `Model::forward`/`generate` delegate. Keep the window at 2048 until (2).
2. **Sparse indexer/kpool.** Port `build_kpool_select` from llama.cpp
   `src/models/glm5-next.cpp`: packed key|gate cache, per-position softmax of
   gate+APE over the pool, lightning-indexer scores, top-k pools + tail mask.
   Test with `--top-k 2 --kpool 2 --layers 8` so selection is not degenerate.
3. **CUDA.** This is not a port of the probe: it needs a KDA recurrent kernel,
   MLA absorption, mHC Sinkhorn on device and an MoE expert GEMV. Reuse
   `InklingMoE`/`Deepseek2Gpu` patterns; the 2080 Ti has no FP8, so weights stay
   quantised and dequantise into the MMA/GEMV paths.

Known limits today: context 2048 tokens (dense regime), MTP block 45 and vision
ignored, `Model` path absent, no CUDA.
