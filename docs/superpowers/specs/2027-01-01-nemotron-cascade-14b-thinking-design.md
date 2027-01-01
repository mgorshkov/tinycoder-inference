# Nemotron-Cascade-14B-Thinking (`qwen3` dense) support design

Date: 2027-01-01. Status: implemented and text-gated 2027-01-02; CPU and GPU
benchmark rows published. The outcome, the FFN residual regression found on the
way, and the local `/data` limitation are at the end.

## Intent

Add the official `nvidia/Nemotron-Cascade-14B-Thinking` checkpoint to
TinyCoder: it must load, answer the gated factual question, and be measurable
on this box (one 22 GB RTX 2080 Ti; the published row file is
`benchmarks/gpu/BENCHMARKS-2080TI.md`).

The checkpoint is Qwen3-14B-Base post-trained with Cascade RL and is
thinking-only. It is bf16 safetensors, 40 layers x 5120, 40 query / 8 KV heads
at head_dim 128, FFN 17408, vocab 151936, rope theta 1e6, rms epsilon 1e-6,
`torch_dtype` bf16. Its HF architecture is `Qwen3ForCausalLM`; a GGUF of it
says `general.architecture = qwen3`. The official snapshot (commit
`8aa18a07ea16c52261675f766ed2ea3ec80ea841`) is at
`/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking`.

## What the engine already has, and what is missing

- The engine loads GGUF and EXL3. The dense path is `qwen2` (biases, no QK
  norm) and `qwen35`/`qwen35moe` (gated-delta-net hybrid). There is no `qwen3`
  architecture: `GGUFLoader` only parses `qwen2.*` / `qwen35.*` keys, so a
  converted file would load with default geometry, and
  `isSupportedArchitecture("qwen3")` is false.
- Dense Qwen3 applies per-head RMSNorm to Q and K before RoPE
  (`attn_q_norm` / `attn_k_norm`, weights of `[head_dim]`). The CPU dense loop
  applies QK norms only for gemma4, qwen35moe and muse-glimmer; the resident
  CUDA dense loop has no QK norm at all. Aliasing `qwen3` onto `qwen2` would
  therefore produce silent garbage, not an answer.
- The chat template appends ` /no_think` to earlier user/system turns and
  ` /think` to the last user turn, then opens `<|im_start|>assistant`. The
  model is thinking-only, so it emits a `<think>` block at the start of the
  answer.
- The community Q4_K_M GGUF (`bartowski/nvidia_Nemotron-Cascade-14B-Thinking-GGUF`,
  9.00 GB) exists with `general.architecture = qwen3`; it is useful as a
  llama.cpp cross-check, not as the artefact we produce.

## Goals

- The `qwen3` architecture is accepted, loaded and answered on the CPU dense
  forward and the resident CUDA dense forward, including within the existing
  CUDA-graph decode path.
- A Q4_K_M GGUF is produced from the official bf16 by a runnable script kept
  in the repo, and its SHA-256 is recorded in the design doc. The script's
  output path is `/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`.
- The prompt follows the model card's ChatML framing and think markers, and
  the engine's think-prefill control (`TINYCODER_THINK_PREFILL`) works for
  this architecture as it does for qwen35: empty think block by default,
  `TINYCODER_THINK_PREFILL=0` restores thinking-first.
- `scripts/text_gate.sh` has an entry for the new checkpoint, the gate shape
  is in the unit-test allow-list, and the long-prompt gate passes.
- Canonical-protocol pp512/tg128 rows are measured against llama.cpp on the
  same GGUF and published, with the CPU row if the CPU path passes.
- Existing qwen2/qwen35 rows and the shared compute path are unchanged.

## Non-goals

- The template's tool-calling protocol (`<tools>`, `<tool_call>`). Only plain
  chat is needed for the gate and the benchmark; a user request for tools
  follows later.
- 11 GB fit or partial offload for the dense path (see Constraints).
- Visions, expert/MoE support, or other Qwen3 sizes; the architecture work is
  reachable from `qwen3`, but only this checkpoint is gated.
- Performance tuning beyond removing avoidable QK-norm launch overhead. The
  first milestone is a correct answer and a baseline row.

## Anti-goals

- Treating `qwen3` as an alias of `qwen2` without QK norms.
- Changing any `qwen2` / `qwen35` default or gate to make the new checkpoint
  look better; the QK norm must be selected by architecture.
- Publishing a benchmark row before the text gate passes on the same tree and
  the same checkpoint.

## Constraints

- sm_75. The box exposes two 22 GB RTX 2080 Ti cards (the 11 GB figure in
  AGENTS.md is older than the hardware); the published row is measured on one
  of these 22 GB cards, as the recent rows are. Fitting 11 GB is not a gate:
  the dense qwen2 path the design joins is full-upload-only (no partial
  offload or CPU tail) and its context planner has no f16/int8 KV rung, so an
  11 GB target would be a separate offload project. Q4_K_M is 9.0 GB, so a
  2,048-token window would fit an 11 GB card in size; that is left
  unverified.
  Q4_K_M's int8 GEMM path requires `cols % 512 == 0` and `seqLen >= 8`;
  5120, 17408 and 151936 satisfy the column and row shapes of the model.
- One GPU session at a time; the canonical protocol, three runs, spread
  included; gates before numbers.
- Build rules: core target rebuilt, warning-free clean build, canonical file
  header, one-line commit.

## Approaches

1. **A — GGUF Q4_K_M from the official bf16, plus a `qwen3` dense path
   (chosen).** Use a format the engine already reads. The official bf16 is
   the source of truth, the conversion is one llama.cpp pass, and the
   community GGUF provides an independent llama.cpp cross-check. The new code
   is the `qwen3` architecture in the loader and a QK norm on both dense
   forwards. Q4_K_M (9.0 GB) fits the 22 GB card the row is measured on.
2. **B — EXL3 at about 4 bpw via exllamav3.** Smaller at equal quality, but
   exllamav3's Qwen3 support and the engine's EXL3 dense path both need work,
   and the EXL3 format is not the one the row would otherwise use. No clear
   win over A for a first support milestone.
3. **C — CPU-only `qwen3` first.** Loader plus CPU QK norm and prompt would
   pass a gate sooner, but the GPU card is the point of the row, and the CUDA
   QK norm would be a second project on the same code.

## Design

### 1. Checkpoint

`scripts/convert_nemotron_cascade_gguf.sh` (new) takes the official snapshot
directory and writes the Q4_K_M GGUF. It provisions a throwaway venv with the
converter's CPU dependencies (torch, transformers, safetensors, gguf, numpy,
sentencepiece — the llama.cpp converter imports sentencepiece before its BPE
fallback), runs `~/git/llama.cpp/convert_hf_to_gguf.py --outtype f16` into a
temporary F16 GGUF, then
`~/git/llama.cpp/build/bin/llama-quantize <f16.gguf> <out.gguf> Q4_K_M 36`
and prints the SHA-256. The F16 intermediate is removed; the final file is
kept. The conversion command is a repository script, not a `/tmp` recipe,
because the published row must name a reproducible artefact.

Artefact: `Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`, 9,001,762,400 bytes,
SHA-256
`88f39d8644f8d971beb223bc7a2abfa4d85a8dbc3f7967d5afaca09d52b33754`.
It was written to
`/home/mike/models/nvidia/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf` because
`/data` went read-only (EROFS) while this work was running; the intended final
location is
`/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`.

### 2. Architecture

- `ARCH_QWEN3 = "qwen3"` in `include/ModelConfig.hpp`, accepted by
  `isSupportedArchitecture`, matched by `isSupportedModel` for
  "Nemotron-Cascade"/"Nemotron Cascade".
- `GGUFLoader`: parse `qwen3.*` keys (block_count, embedding_length,
  feed_forward_length, head counts, rope.freq_base, rms epsilon, context),
  and take `headDim` from `qwen3.attention.key_length` when present. Keep the
  existing qwen2/qwen35 branches untouched.
- `Tokenizer`: a `qwen3` branch with the Qwen2 pre-tokenization pattern. The
  Qwen3 vocabulary uses the Qwen2-era special ids (`<|endoftext|>` 151643,
  `<|im_start|>` 151644, `<|im_end|>` 151645); resolve them from the loaded
  GGUF vocabulary as the qwen35 branch does, so a GGUF with different ids
  still tokenizes its chat markers. The Qwen3 vocabulary carries `<think>` and
  `</think>` as USER_DEFINED tokens, not CONTROL; add them to the exact-match
  token strings for qwen3 (as dory2 does for its pair) without adding them to
  the EOG set, so the think markers tokenize as the single vocabulary tokens
  llama.cpp and the HF tokenizer use.
- `ModelLoad`: load the qwen3 dense layers with the qwen2 tensor names
  (`attn_q/k/v/output`, `ffn_gate/up/down`, `attn_norm`, `ffn_norm`) plus
  `attn_q_norm.weight` and `attn_k_norm.weight`. There are no Q/K/V biases;
  the existing qwen2 bias loads stay empty and the bias adds stay
  qwen2-only.

### 3. Forward

- CPU dense loop in `ModelForward.cpp`: apply `applyQKNorms` for qwen3 before
  RoPE, with the config's rms epsilon. No other change to the loop; the bias
  adds and the ref-wrap path stay architecture-gated.
- Resident CUDA dense path in `ModelGPU.cpp` / `GPUComputeForward.cu`: upload
  `attnQNorm` / `attnKNorm` for qwen3. The engine already has a per-row RMSNorm
  kernel (`kRMSNormRow` in `include/gpu/GpuElementwiseKernels.hpp`), so the
  norm is two launches — one over the Q rows (`seqLen * nHeads`) and one over
  the K rows (`seqLen * nKVHeads`), each with `n = headDim`, the head weight and
  the config epsilon — placed after the QKV projection and before the existing
  RoPE/KV-store, on the decode and prefill paths and inside the
  CUDA-graph-captured decode. No new kernel is needed. `qwen2Bias` stays 0 for
  qwen3.
- Add qwen3 to the dense offload dispatch and the position-indexed
  speculation support, alongside qwen2.

### 4. Prompt

A `qwen3` branch in `formatChat` follows the template's non-tool path:

- When the first message is not a system message, prepend the template's
  default `<|im_start|>system\nYou are a helpful and harmless assistant.<|im_end|>\n`.
  The gate and CLI supply their own system turn, so this is for callers that
  do not.
- Each message is `<|im_start|>role\ncontent<|im_end|>\n`. User turns before
  the last get ` /no_think` appended. Assistant history whose content contains
  `</think>` is re-emitted as `<think>\n...\n</think>\n\n` plus the answer,
  matching the template's reasoning-history wrap.
- The last user turn gets ` /think` in thinking mode and ` /no_think` in
  no-think mode, then the generation prompt `<|im_start|>assistant\n`.
  No-think mode additionally prefills the empty think block
  (`<think>\n\n</think>\n\n`), the engine's existing qwen35 mechanism; the
  marker follows the template, the prefill is the engine's addition to keep
  gate and CLI generations inside their budgets. `TINYCODER_THINK_PREFILL=0`
  selects thinking mode and drops the prefill.

The gate records which mode passes on this checkpoint; the measured default
is written back into this doc.

### 5. Verification

- Convert, record the file size and SHA-256.
- Token agreement and logits: run the same token ids through llama.cpp
  (`scripts/llama_oracle_logits.cpp`, built against `~/git/llama.cpp`) and
  the engine's `tiny_logits_probe`; require the same top-1 and top-5 ordering
  on both CPU and CUDA, and report the logit difference. The QK norm reuses the
  engine's existing RMSNorm kernels, so the whole-model llama.cpp comparison is
  the identity check for the norm; the suite covers the kernels themselves.
- Long-prompt (>=45 token) finite logits and the factual answer.
- `TINYCODER_MODEL_PATH=<gguf> ./build-release/unit_tests/tinycoder_test
  --gtest_filter='FullQuestions*'` with the new shape in the allow-list.
- `./scripts/text_gate.sh` entry passes; the qwen2 and qwen35 gates still pass
  (the shared dense path changed).
- Canonical protocol, three runs, on the 22 GB 2080 Ti; llama.cpp on the same
  GGUF, same prompt; CPU row if the CPU path answers. Add the rows to
  `benchmarks/gpu/BENCHMARKS-2080TI.md` (and the CPU table) only after the
  gate is green.

## What is left to the builder

- Choose whether the gate runs thinking-on or the empty-think prefill (the
  measured one goes in the table).
- Pick the QK-norm kernel launch geometry and whether to fuse it with the
  existing RoPE/store launch later.
- The absolute logit tolerance for the Q4_K_M comparison (the qwen2 7B rows
  used ~3e-3 for the int8 path; Q4_K_M's own quantisation is much larger, so
  compare top-k agreement and report the observed spread).
- Whether the final artefact ships a SHA-256 line in `MODELS.md` alongside the
  design doc.

## Outcome (2027-01-02)

Implemented. The CPU and CUDA dense paths both apply the qwen3 per-head Q/K
RMSNorm before RoPE (the existing `applyQKNorms`/`kRMSNormRow` kernels), the
prompt follows the model card, and `<think>`/`</think>` are single tokens for
qwen3.

- **Gates.** `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m"` passes both
  rows ("Paris"): the resident CUDA default and the CPU row with
  `TINYCODER_GPU=0 TINYCODER_NUMA=off`. The Qwen2.5 (1.5B q2_k/iq3_xxs,
  7B iq2_s/iq3_xxs), Qwen3.5-4B, Ornith-1.5-9B and Qwen3.8-27B EXL3 gates
  still pass.
- **Correctness.** On the gate's factual prompt (41 ids), the CPU and CUDA
  top-5 orders agree exactly (59604, 63593, 785, 334, 73594); top-1 logits are
  14.165 (CPU) and 13.967 (CUDA) against llama.cpp's 14.103. The top four ids
  match llama.cpp; the fifth is 73594 (engine) vs 49000 (llama.cpp), the Q4_K
  activation-quantisation plus the default `ffn_down` Q6_K->Q4_K load-time
  requant difference (`TINYCODER_REQUANT_DOWN`, default on; the file carries
  Q6_K for `ffn_down`, llama.cpp keeps it), not a defect. The CPU
  decode-vs-prefill chain agrees on all four probed tokens and the CUDA graph
  and eager decodes agree.
- **Suite.** With the checkpoint and `TINYCODER_GPU=0`: 327 tests, 0 failed.
  With the checkpoint on the GPU: 327 tests, 0 failed (the
  `RequestedThreadsSurviveLoaderConfig` test now retries on CPU when a second
  large copy does not fit next to the shared model).
- **Rows.** Canonical protocol, three alternating pairs, card 0 of the two-card
  22 GB 2080 Ti box (the same session fills the single-card row): pp512
  1,570.0 +/- 0.5 / tg128 128.67 +/- 0.07 against llama.cpp 1,567.0 +/- 0.7 /
  54.53 +/- 0.01 (prefill +0.2%, decode 2.36x). CPU pp16 37.2 +/- 1.6 / tg1
  4.43 +/- 0.29 against llama.cpp 36.2 +/- 3.9 / 4.29 +/- 0.15. The decode
  default is n-gram speculation; `TINYCODER_SPEC=0` gives tg128 52.76. The
  rows are in `benchmarks/gpu/BENCHMARKS-2080TI.md`,
  `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md` and
  `benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md`; the reproducible scripts
  are `scripts/nemotron_cascade_ab.sh` and `scripts/twocard_bench_all.sh`.
- **Prompt default.** The no-think default (empty-think prefill) passes the
  gate; `TINYCODER_THINK_PREFILL=0` selects thinking-first.

### FFN residual regression found while debugging

The first qwen3 CPU gate passed prefill but the decode chain diverged at layer
1: the hidden entering layer 1 differed although the layer-0 attention and
attnO outputs matched exactly. The decode FFN down projection wrote
`scratch.ffnOut` and then dropped it: commit 7678e82 replaced
`addSIMD(hPtr, downBuf)` with a comment claiming the shared post-FFN block adds
it, but that block covers gemma4 and muse only. Any dense decode whose FFN did
not take the fused Q2_K path therefore skipped its whole FFN. Restored the
residual in the decode fallback, guarded by `!museArch` (the post-FFN block
still adds for gemma4/muse). This is a pre-existing regression, not a qwen3
feature: Qwen2.5-7B IQ2_S's CPU decode answered "The France French   a" before
the fix and "The capital of France is Paris." after it; the 1.5B IQ3_XXS and
7B IQ2_S CPU text gates pass after the fix. The published Qwen2.5 CPU rows
predate commit 7678e82; a 7B IQ2_S re-measure after the fix reads pp16 ~9.8 /
tg1 1.52, faster than the published 2.8 / 1.26, so no published row is
regressed.

### Prefill optimization (2027-01-02)

The first two-card measurement was pp512 1,341.2 +/- 1.7 / tg128 129.50 +/-
0.11 against llama.cpp 1,568.0 +/- 2.4 / 54.58 +/- 0.00 (card 0, three pairs),
14.5% slower on prefill. The 512-token stage trace was QKV/rms 67.6 ms,
kv/attn/rope 30.1 ms, attnO 28.7 ms, gate/up 170.2 ms, down 80.4 ms, lmhead
1.2 ms. The int8 GEMM was the FFN bottleneck: `int8_gemm_probe --models qwen3
--compare --seqlen 512` measured the Qwen3 FFN shapes faster on cuBLAS fp16
(gate 2.017 vs 2.651 ms, up 1.590 vs 2.097, down 1.802 vs 2.001), while Q/O
5120x5120 were slightly fp16-faster and K/V 1024x5120 int8-faster. The dispatch
table had no Qwen3 FFN entries, so the engine chose int8 for shapes that were
fp16-faster.

Measured changes, on the same box (single runs unless stated; the final row is
the three-pair measurement):

1. QKV int8 prefill route, gated on `int8GemmPreferred` and
   `int8GemmTypeUsable` for all three of Q/K/V (the table's fp16 shapes keep
   the cuBLAS branch), with one-warp-per-head QK-norm blocks: 1,348.7 ->
   1,432.7 pp512 (QKV/rms 67.6 -> 43.0 ms). The QK-norm geometry was initially
   bundled with the QKV route at 128 threads; the one-warp (32-thread) step
   measured on its own later: 1,535.7 -> 1,548.7.
2. Qwen3 FFN fp16 twin preference through a `qwen3FfnFp16` geometry flag:
   1,432.7 -> 1,504.1. Skipping the dead attention twins and reserving only
   the one-row logits for the qwen3 twin budget (66 FFN twins = 22 of 40
   layers on the 22 GB card): 1,548.7 -> 1,554.2 -> 1,563.2.
3. Batched prefill attention: one `cublasGemmStridedBatchedEx` per KV-head
   group instead of one call per Q head (8 vs 40 calls for QK^T and PV):
   attention 30.4 -> 22.5 ms, 1,504.1 -> 1,535.7.
4. Qwen3 int8 FFN gate/up block hint 8 (down stays at its default 1): final
   three-pair 1,552.7 -> 1,570.0 (a single run measured 1,574.8). The probe
   measured gate/up 3.5-5% faster at 8 blocks/SM and the down projection ~25%
   slower there.

Falsified or reverted:

- Warp-per-row causal softmax (four rows per 128-thread block, warp shuffles):
  neutral/slightly worse in the same-session runs (~22.6 -> ~22.8 ms attention;
  pp512 ~1,563 -> ~1,560); reverted. The block-per-row softmax is memory-bound
  at this length on this card.
- One pointer-batched `cublasGemmBatchedEx` for all 40 Q heads: cuBLAS fell
  back to a non-tensor-core algorithm on sm_75 and crushed prefill (1,553 -> 22
  tok/s); reverted; the per-group strided batches stop at 8 calls.
- int8 tile X 64/32 and blocks/SM 2/4/8 on every projection: the probe showed
  no whole-model win (B=8 helps gate/up but the down loses ~25%); only the
  gate/up per-call hint is kept.
- The qwen3 `ffn_down` requant default stays on; the listed rows and the
  baseline run different runtime down weights, as the method paragraph says.

The shared per-KV-group attention batching also applies to the dense arch-0
Qwen2.5/Qwen3 prefill; the shape table keeps the Qwen2.5 QKV routes on their
measured fp16 shapes. The Qwen2.5 1.5B/7B, Qwen3.5-4B and Ornith-9B text gates
were re-run on the final tree and pass. All qwen3-specific changes are gated by
the qwen3 geometry flag. The qwen3 twin budget reserves one-row logits; the
full-sequence logits buffer is the existing allocate-if-it-fits debug path and
falls back to one row on this 22 GB configuration.

### Other notes

- `/data` was read-only (EROFS) for the whole implementation. The GGUF is at
  `/home/mike/models/nvidia/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`; the
  conversion script's default output remains
  `/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`.
- The converter venv needed `sentencepiece` (the converter imports it before
  its BPE fallback), and the prebuilt `llama-quantize` was stale and segfaulted
  on every input; rebuilding the target fixed it.
- No new QK-norm kernel: the existing `kRMSNormRow` (CUDA, launched one warp
  per head row after the optimization) and `applyQKNorms` (CPU) do the
  per-head norm. `int8_gemm_probe` has a `qwen3` shape preset for the FFN /
  attention shape comparison.
