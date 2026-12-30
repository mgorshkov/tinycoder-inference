# Muse-Glimmer DFlash-2 drafter

Status: implemented and measured, 2026-12-26 (the DFlash-2 path is correctness-gated but is a measured decode regression; see "Implementation status and measurements" below)

Current default (2026-12-30): `Drafter::Auto` now uses the zero-cost n-gram
drafter. DFlash-2 is explicit-only via `TINYCODER_SPEC_DRAFTER=dflash`; the
scope bullet below that says it was made automatic is historical. The
measurements in this document are unchanged. See the
[2026-12-30 long-context design](../superpowers/specs/2026-12-30-muse-long-context-performance-design.md).

This is the first project in the approved 1.1.0 scope for Muse-Glimmer 1.5 30B:
DFlash-2, then 1M context + multi-card, then the vision encoder, then the
CMake version bump to 1.1.0. This document covers DFlash-2 only.

Approved placement: **A, a self-contained DFlash-2 engine on card 1**. The
target stays on card 0 with its 49/52 fp16 Q+gate twins. The drafter and copies
of the target token embedding and LM head live on card 1. Target residual
taps and draft tokens cross the NVLink between the two 22 GB RTX 2080 Ti cards.

## Scope

- Load the official Q4_K DFlash-2 GGUF and run it as a speculative drafter for
  the Muse-Glimmer Q4_K GGUF and the packed INT4 target (the packed target is
  converted to Q4_K on load).
- Reuse the existing target verification, acceptance, residual sampling and
  position-only rollback. DFlash-2 is a deterministic draft chain; the existing
  point-mass acceptance therefore remains exact for greedy and sampled output.
- Make DFlash-2 the automatic Muse drafter when the drafter file is present and
  loads, with the existing N-gram drafter as the fallback. Keep
  `TINYCODER_SPEC=0` and an explicit N-gram selection as escape hatches.
- Add side-effect-free target residual capture at target layer inputs, a separate
  5-layer draft engine, and the selector/convolution math from the reference.
- Gate and benchmark it, including the two-card placement, and update the
  Muse-Glimmer benchmark/docs.

Not in scope: the 1M context work, the target multi-card split, the vision
encoder, CPU DFlash, a stochastic selector tree, or the DFlash-1 variant. The
version bump belongs to the end of the 1.1.0 scope.

## Current state

- Target: 52 layers, hidden 6656, 32 Q / 2 KV heads, head dim 128, local/global
  attention with 3 local + 1 global layers, 2048 local window. Current Muse
  context is capped at 2048 in `ModelLoad.cpp`.
- Target residency on one 22 GB card: 20,728 MiB with 49/52 fp16 Q+gate twins.
  The card has 21,999 MiB visible, so about 1,271 MiB is free.
- The Muse GPU engine has no target per-layer capture, no drafter engine, and no
  device selection. The generic speculative loop, target all-logits verification
  (8-row chunks), point-mass acceptance, and position-only target rollback are
  reusable. The target `Drafter` enum has N-gram and MTP only.
- The DFlash-2 file is
  `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` beside the main GGUF, 81 tensors,
  1,883,980,192 bytes (1.754 GiB). The target token embedding and output head are
  two 756,467,712-byte Q4_K tensors (0.705 GiB each).
- Both cards are RTX 2080 Ti 22 GB, sm_75, connected by NV2. The second card is
  idle for the target.

## DFlash-2 model contract

### Geometry and tensors

The official file is the DFlash-2 variant, selected by the presence of
`selector_hidden.weight`. It has 5 dense layers:

- hidden 6656, FFN 19968, SwiGLU, 32 Q / 8 KV heads, head dim 128,
  QK RMSNorm per head, RoPE theta 500000, all 5 layers SWA-2048, non-causal
  attention, no biases, no attention-output gate, no post-attn/FFN norms.
- final RMSNorm then the **target** LM head. There is no draft `output.weight`
  and no draft `token_embd.weight`; noise tokens use the target token embedding
  without the target's scaleless input norm.
- `dflash.block_size=16`, `conv_kernel_size=2`, `conv_group_size=16`,
  `selector_rank=256`, `selector_top_k=16`, `target_layers=[2,14,26,38,50]`,
  `mask_token_id=201818`, `layer_norm_rms_epsilon=1e-5`.
- A layer has `attn_norm`, `attn_q/k/v/output`, `attn_q_norm`, `attn_k_norm`,
  `ffn_norm`, `ffn_gate/up/down`, `attn_conv_base`, `attn_conv_proj`,
  `ffn_conv_base` and `ffn_conv_proj`.
- Top-level tensors: `fc` (Q4_K, 33280->6656), `enc.output_norm` (F32),
  `output_norm` (F32), `selector_hidden` (BF16, 6656->256),
  `selector_predecessor` and `selector_successor` (BF16, 256x202048).

The 36 Q4_K tensors are the matmuls. The conv projections and selector
projection are BF16; the two selector tables are BF16; the conv bases and norms
are F32. sm_75 has no native BF16 MMA. The first implementation converts the
BF16 *projection weights* to F32 (or F16 after parity) and keeps the selector
tables in pinned host memory as BF16, converting a gathered row to F32 for the
selector walk.

### Target taps and feature injection

`target_layers=[2,14,26,38,50]` in this checkpoint are **layer inputs**, not
layer outputs. The converter writes `target_layer_ids+1`; the target captures
the residual stream entering layers 2,14,26,38,50 before that layer's
normalization, which is the same as the output of target blocks
1,13,25,37,49 in the 0-based loop. The five taps are 5 x 6656 per target token,
concatenated in ascending `target_layers` order.

Feature injection is:

1. Optional `fc_norm` (absent here), then `fc`: 33280 -> 6656.
2. `enc.output_norm` RMSNorm. This is the feature vector `inp_g`.
3. For each of the five draft layers, `K = Wk * inp_g`, `V = Wv * inp_g`,
   reshape to `[8 KV heads, 128 dims, tokens]`, K norm, RoPE at the absolute
   target positions, and store in that draft layer's context K/V cache.

These are the draft's own K/V derived from target hidden states. The target's
attention K/V is not copied or shared. The target captures the target features
for every row a target batch processes (prompt prefill, verification batch,
single-token fallback), but the drafter ingests only the committed subset into
its 2048-position ring: every prompt row; for a verification batch, the anchor
plus the accepted draft rows; and the single-token fallback row. Rejected draft
rows are never ingested. The target's feature stage holds the processed rows
until acceptance. The only durable K/V is the target-feature K/V; the draft
block's query/block K/V is transient.

Block-boundary rule from the reference: the current block
`[anchor, MASK...]` uses the target token embedding, not target-feature K/V.
A position's target-feature K/V exists only after the target has processed that
position. Therefore the anchor is not target-feature-injected until after its
verification, and the final sampled target token is in neither K/V; it becomes
the next anchor.

### Draft block

For each speculative cycle, with `n_draft = min(n_max, 15)`:

- Input block: `[id_last, mask x n_draft]` at positions
  `pos0 .. pos0+n_draft`. `id_last` is the last sampled target token; the mask
  token is 201818. All block rows are non-output; one forward pass, no iterative
  unmasking.
- Five draft layers: attention norm, Q/K/V, per-head Q/K norm, RoPE,
  non-causal attention over the target-feature context K/V (SWA-2048) plus the
  transient block K/V, output projection, residual, FFN norm, SwiGLU, residual.
- Two dynamic 2-tap **causal** convolutions per layer, one around attention and
  one around FFN. Each has a static `conv_base` and a dynamic `conv_proj`
  projected from that module's pre-conv normalized hidden. The projection
  produces 2 sides x kernel 2 x 416 groups = 1664 coefficients. The convolution
  is depthwise over block positions (tap 0 current, tap 1 previous), with
  per-channel weights shared per group of 16. The weight is
  `dynamic_coefficient + static_base`; side 0 is applied at the module input
  and side 1 at its output, with the same dynamic coefficients reused.
- Final `output_norm`, then the target LM head at the mask rows. DFlash2 feeds
  those logits to the selector with the target's output transforms: the target's
  logit scale (0.196116135 for this checkpoint) and tanh softcap (20.0). The
  optional DFlash-specific logit-scale/softcap keys are absent, so the target
  settings apply. The final normed draft hidden, not the target hidden, feeds
  the selector.

The attention is non-causal over the block; the convolutions are causal across
block rows. The draft context K/V is the 2048-position target-feature ring;
the transient block K/V is never committed.

### Selector

For each mask position the target LM head, with the target's output transforms,
produces the top-16 candidates and unary logits. The selector is global:

- `hproj = selector_hidden * final_hidden` (rank 256), using the final normed
  draft hidden.
- For a predecessor candidate `p` and successor candidate `c`, the transition
  score is
  `selector_successor[c] . (selector_predecessor[p] * hproj)`.
- The candidate score is its target-transformed unary logit plus the transition
  score. The lattice semantics follow the DFlash-2 driver: start with the anchor
  as predecessor 0, then at each position choose the candidate with the highest
  score for the current predecessor, append it and use its candidate index as
  the next predecessor. A deterministic single-chain walk is used here; the
  target sampling still uses the target's normal head.

The optional post-selector softcap key is absent in this checkpoint. The
DFlash-2 file has no `d2t`, `fc_norm`, or hyper-connection metadata. DFlash-1
and any absent selector/conv metadata are rejected; the model falls back to
N-gram.

### Verification and cache rules

- Verification shape is `[anchor, draft...]`, exactly what the existing
  speculative loop already passes to `forward(..., computeAllLogits=true)`.
  Row 0 predicts draft 0, row n-1 predicts draft n-1, and row n is the bonus.
- Because the selector walk is deterministic, the proposal is a point mass. The
  existing exact point-mass acceptance is kept unchanged: accept a draft with
  probability `p(cand)`, on rejection sample from the residual restricted to
  other tokens. It is exact for greedy and sampled target output.
- The target produces the processed rows' target features. For a verification
  batch the drafter ingests only the anchor plus the accepted draft rows;
  rejected rows never enter the ring. The draft block's own K/V is not
  committed. After acceptance the target cache is trimmed to the committed
  prefix; the drafter ring contains exactly the committed rows, so no ring trim
  of rejected rows is needed. The final sampled target token is not committed
  and is the next anchor.
- The target's rollback for Muse is position-only. The drafter ring is
  position-indexed and receives only committed rows; the target stage is the
  only place rejected rows exist, and they are discarded after acceptance.
  There is no recurrent snapshot/replay on this path.
- The target prompt prefill processes chunks (the benchmark prompt is 512). The
  drafter context must be filled for every processed prompt row, retaining only
  the last 2048 committed target-feature positions. For prompts longer than
  2048, older target-feature positions roll out of the ring; this is independent
  of the later 1M target-context work.

## TinyCoder integration

### Devices and memory

- Card 0: the base target residency, including the 49/52 fp16 Q+gate twins,
  is unchanged on the non-DFlash path. A target tap stage of
  `5 * 512 * 6656 * 4` bytes = 65 MiB covers the largest prefill chunk;
  verification uses 1-2 MiB. The stage is allocated only when a DFlash drafter
  is selected, after the target build, so the base N-gram row pays nothing for
  it. It fits inside the target's ~1.27 GiB free margin; if it cannot be
  allocated without infringing the safety reserve, DFlash is disabled and the
  model stays on N-gram. The DFlash configuration's residency and fp16-twin
  count are measured and published separately from the base row.
- Card 1: the 1.754 GiB DFlash-2 file, plus a copy of the target token embedding
  (0.705 GiB) and output head (0.705 GiB), plus the 40 MiB draft context ring
  and scratch. Target feature taps and draft tokens are copied over the NVLink;
  target LM-head/embedding use is local to card 1. The selector tables (about
  197 MiB) stay in pinned host memory. Card 1 has ample free memory.
- `TINYCODER_DFLASH_PATH` selects the file. Otherwise the loader looks for one
  `dflash-*.gguf` in the target's directory; for the packed target folder it
  also looks in a sibling directory ending in `-GGUF`. If no file is found or
  the file is not a supported DFlash-2 file, the model uses the existing N-gram
  drafter.
- DFlash requires the GPU target. `TINYCODER_GPU=0` / the Muse GPU disable path
  falls back to no DFlash; the CPU forward remains the internal fallback.

### Target capture

- In the Muse GPU layer loop, capture the raw residual at the top of target
  layers 2,14,26,38,50, before that layer's attention normalization. Do not use
  the post-final-norm hidden or the MTP capture path.
- Capture for prompt prefill, all-logits verification, and the single-token
  fallback. Prompt prefill must report per chunk, because the engine currently
  processes chunks internally and the drafter context ring needs the rows at
  their absolute positions. Prompt and single-token rows are all committed and
  are ingested as they are captured. The all-logits verification path captures
  the rows across its 8-row chunks but does not ingest them; after acceptance
  the generation loop ingests the committed prefix.
- Add a DFlash-specific target capture API/flag. The capture is on only when a
  DFlash drafter is selected. The target's final sampled token is not a
  processed row and is not captured/injected.
- The single-token target path is CUDA-graph captured when enabled. When DFlash
  is active, either include the five tap copies in the capture or use the eager
  single-token path; most DFlash decode steps use verification, so the first
  implementation may disable only that target decode graph path and measure.
- The Muse all-logits verification path already loops 8-row chunks. `K=7` fits
  exactly: the drafter produces 8 rows (`anchor + 7 masks`) and the target
  verifies 8 rows. For `K=8..15` the target verifies two 8-row chunks, so no
  logits-scratch increase is needed; the target tap stage must accumulate all
  `K+1` rows (up to 16) across the chunks, and the drafter selector head processes
  the 15 mask rows in two 8-row groups. The default initial width is 7; the
  implementation supports up to 15 and chooses the default from measured
  acceptance and throughput.

### Drafter engine and loader

- Add a DFlash `dflash` architecture loader separate from the target `Model`.
  Preserve array metadata (notably `target_layers`) in the GGUF reader. Validate
  the DFlash-2 selector/conv metadata, the 5+6656 target geometry, the 33280
  feature width, and the target vocabulary/embedding availability. The drafter's
  tokenizer is ignored; the target tokenizer and mask id 201818 are used.
- The draft block matmuls are Q4_K with shapes compatible with the existing
  int8 Q8_1 GEMM (6656 / 19968 / 4096 / 1024 outputs and 6656 / 19968 inputs).
  Use the existing int8 path at batch 8 or 16, with GEMV for the 1-row fallback.
  The BF16 conv/selector projection weights are F32-converted for the first
  implementation; the selector tables stay BF16 in host memory and are gathered
  row-wise.
- The official drafter is W4A16 (F16 activations, no activation/KV
  quantization). TinyCoder's existing Q4_K path quantizes activations to Q8_1.
  The first implementation uses the existing int8 path for speed on sm_75;
  every draft is target-verified, so this can change acceptance and throughput
  but not the final text. After parity, A/B the W4A16-style F16-activation path
  and keep the faster/acceptable one. The target LM head helper must apply the
  target's logit scale and final softcap; the token-embedding helper must skip
  the target's scaleless input norm, because the draft uses the target embedding
  table without that norm.
- The draft context is a 5-layer, 8-KV-head, 128-dim, 2048-position ring (40 MiB
  at F16). The context features come from target taps through `fc` +
  `enc.output_norm`; each layer's `attn_k`/`attn_v` produces the target-feature
  K/V. The draft block's own K/V is transient.
- The selector head needs the target LM head with its output transforms and a
  top-16 operation. The target LM head copy is Q4_K; the selector uses the
  target-transformed logits. The top-k runs on card 1; the selector walk runs on
  the host over the candidate IDs, the hproj values, and the host selector
  tables. The final draft token IDs are copied to the target card for
  verification.

### Generation, configuration, fallback

- Add `Dflash` to the drafter selection. With `TINYCODER_SPEC_DRAFTER=auto` (or
  the existing default on Muse), use DFlash when the file is loaded and valid;
  otherwise use N-gram. `TINYCODER_SPEC=0` disables speculation. An explicit
  `ngram` selection must remain available for the base row.
- Add `TINYCODER_DFLASH_K` (default 7, clamped to 15) and
  `TINYCODER_DFLASH_PATH`. Keep `TINYCODER_SPEC_K` for the N-gram/MTP drafters so
  changing the DFlash default does not change their behaviour.
- After a target forward and acceptance, the generation loop ingests only the
  committed target rows into the drafter feature ring (anchor plus accepted
  drafts for verification; prompt rows/single-token rows were already ingested
  by the normal paths), trims the target cache to the committed prefix, and
  continues with the target's final token as the next anchor. The target stage
  may still contain rejected rows; they are never ingested. The MTP
  `mtpSyncCommitted` path is not reused; DFlash has its own capture and
  acceptance-time ingestion calls.
- The DFlash context ring is aligned with the target positions. For a
  verification batch, the committed target-feature rows (anchor + accepted
  drafts) are inserted after acceptance; the final sampled token is not in the
  ring.


## Implementation status and measurements

The DFlash-2 drafter is implemented for the Muse target: loader/config, target
layer-input taps, self-contained card-1 engine, target-feature encoder with
committed-only ring ingestion, five-layer draft transformer, grouped two-tap
convolutions, selector/target-head top-k, generation and benchmark integration,
K=7/K=15, and the two-card Muse text gate. Both official target folders and the
sibling DFlash GGUF are gated; the base Muse row is reproduced with
`TINYCODER_SPEC_DRAFTER=ngram`.

Measured on the reference 22 GB RTX 2080 Ti pair with the canonical Release
`pp512`/`tg128` protocol, three alternating base-vs-DFlash pairs (six n-gram
runs, three at each width):

- n-gram base: 877.2 +/- 9.7 pp512, 65.5 +/- 1.4 tg128.
- DFlash K=7: 876.1 +/- 8.3 pp512, 11.51 +/- 0.23 tg128.
- DFlash K=15: 867.8 +/- 2.1 pp512, 6.51 +/- 0.09 tg128.

Prefill is within the base spread (the target-feature capture adds no measurable
pp512 cost). Decode is a large regression: K=7 is 5.7x slower than the base and
K=15 is 10.1x slower. The tentative default remains K=7, and neither width beats
the base row. The path is therefore not a decode lever on this hardware as
implemented.

The dominant costs are the target verification and the target-feature/draft
path. In the canonical K=7 run the acceptance at the 512-token prompt is mostly
1/7 (produced 2) with ~160 ms/step; the target verification absorbs ~160 ms for
8 rows and ~320 ms for 16 rows, while the base target decodes 8/16 tokens in
~120/240 ms. At a short prompt the same draft chain accepts 7/7, so both the
long-context target-feature attention/ring and the target verification cost need
work before DFlash can pay for itself. The llama.cpp DFlash-2 comparison could
not be produced from the available build: the updated source exposes
`--spec-type draft-dflash2`, but the local `llama-cli` is a stale build and no
`llama-server` binary is present. The published llama.cpp base row (867.4
pp512 / 31.75 tg128) is the only numeric comparison; no DFlash baseline is
invented. The correctness gate, greedy parity, sampled Paris gate and
DFlash-active check all pass on both target folders.

## Correctness and verification

1. Loader tests: DFlash-2 metadata (target_layers array, block size, conv and
   selector parameters), tensor count/shapes/types, absent draft
   embedding/output, shared target vocabulary, and file discovery for both target
   folders.
2. Target-tap parity: compare the GPU target taps at layers 2,14,26,38,50 for a
   short prompt against a CPU reference of the same target weights. This catches
   capturing the wrong side of a layer, the wrong buffer, or a post-norm hidden.
3. Draft unit tests: grouped 2-tap causal convolution (static+dynamic weights,
   group 16, two sides) against a small explicit reference; selector walk against
   a hand-built candidate/transition lattice; feature encoder K/V injection and
   ring wrap with committed-only ingestion (rejected rows never enter and live
   entries are not evicted).
4. End-to-end greedy parity on Muse with the official target and drafter:
   `TINYCODER_SPEC=0` vs DFlash must produce the same token sequence. Existing
   `SpeculativeGenerateGreedyParity` must add a DFlash case. Forced-rejection and
   rollback tests must confirm the next draft context matches the accepted
   prefix and that rejected rows never overwrote live ring entries.
5. Sampled text gate must pass with DFlash enabled for both the GGUF and packed
   targets. The 512-token top-5 order and 406-token `"Probably Paris."` checks
   must be unchanged; the target's prompt logits must not move because tap
   capture is side-effect-free.
6. The GPU-only gate should exercise DFlash (not silently fall back to N-gram)
   for the Muse entries when the official drafter is discoverable. The gate
   script/tests need an assertion or log check for that.
7. Draft-quality check: compare the DFlash draft token chain and acceptance rate
   against llama.cpp's DFlash-2 on the same target/drafter for at least one
   prompt and draft width. If llama.cpp's tooling cannot expose the draft chain,
   record that limitation and use acceptance rate plus the target-verified
   output gate as the evidence. Do not claim draft parity without evidence.
8. Release build must be warning-free; the existing Release suite must pass.

## Benchmark plan

- Keep the existing Muse-Glimmer N-gram row as the base row. Add a DFlash-2 row
  that states the target+DFlash file, the two-card placement (target card 0,
  drafter card 1), and `TINYCODER_DFLASH_K`.
- Run the canonical Release `pp512`/`tg128`, three alternating pairs, spread
  included, and compare with the current row to quantify the prefill cost and
  decode gain. Sweep K=7 and K=15; the default is chosen from measured
  acceptance × throughput, not from a single sample.
- Benchmark llama.cpp with its own DFlash-2 support on the same target/drafter
  files and the same two-card hardware where possible. Record the exact command
  and draft width. If its tool cannot produce a comparable `pp512`/`tg128`
  protocol, keep the published base comparison and report the DFlash gain with
  the method difference stated explicitly; never invent a comparable baseline.
- Update the 22 GB 2080 Ti benchmark and the README/MODELS/ENVIRONMENT/design
  notes. Other GPU benchmark tables get a placeholder/note only where the
  hardware cannot run the target+drafter; no invented numbers.
- The gate must run on the same tree and checkpoints before any row is published.

## Non-goals and future levers

- No QEngine-style draft tree, branch verification, adaptive width, or
  probabilistic selector/q yet. The single deterministic chain is the first
  implementation; those are measured follow-ups.
- No `p_min`/`n_min` truncation initially; fixed-width draft blocks.
- No target 1M context or target multi-card split here. Those are the next two
  1.1.0 projects; they will revisit card 1 placement and the target feature-capture
  budget. The DFlash context itself remains a 2048-position ring.
- No vision/mmproj, CPU DFlash, DFlash-1, QEngine's HF INT4 assistant format, or
  quantization of the target/draft K/V beyond F16.
- The version bump to 1.1.0 is last.

## Implementation order (high level)

1. DFlash metadata/loader + target tap capture + feature encoder/injection; prove
   tap parity and file discovery.
2. Draft 5-layer engine (Q4_K matmuls, BF16 conversions, convolutions, non-causal
   attention) + target embedding without the scaleless input norm + target
   LM head with its output transforms + selector top-k and CPU walk.
3. Generation integration: DFlash drafter selection, context sync/trim, exact
   verification/acceptance/rollback, K=7 path, then K=15 extension.
4. Tests, GPU-only gate, benchmark sweep and llama.cpp DFlash comparison; update
   docs/rows. Version bump belongs to the end of the overall 1.1.0 scope.
