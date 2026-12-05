# GigaChat3.1 / Nemotron-3.5 support: state and remaining defect

Status: **both checkpoints work and are committed**, and `./scripts/text_gate.sh`
passes for all 14 checkpoints in it.

- **GigaChat3.1-10B-A1.8B** (deepseek2, MLA + 64-expert MoE): GPU, fully resident.
  `pp512 2,506` and `tg128 178.7` against llama.cpp's CUDA `2,491` / `174.54` on
  this box; row published in `benchmarks/gpu/BENCHMARKS-2080TI.md`. The batched
  prefill that closed the 13x gap is documented in
  `docs/specs/2026-12-05-deepseek2-resident-gpu-plan.md` sections 10-12. Warp
  timeline and per-stage costs are in the ledger.
- **NVIDIA-Nemotron-3.5-Bolt-E4B** (gemma4: per-layer input embeddings, per-block
  SWA/full head widths, shared-KV blocks, final-logit softcap): loads by default
  and answers "The capital of France is **Paris**." on the CPU path. Five
  structural defects were found against llama.cpp's gemma4 graph and fixed
  (rounds 109-111 below). It has **no GPU path**, so it has a gate entry but no
  benchmark row — a CPU number does not belong in a CUDA table.

Everything below is the investigation that got here, including the negative
results.

## The bug that made GigaChat work

`Model::forwardDeepseek2` indexed the query buffer, which is `nHeads x 192`,
with a stride of `lora + rope` = 576. Head 0 therefore read the right slice and
**every other head read another head's data or zeros**. Every layer comparison
up to round 71 sampled element 0 of token 0 — head 0's output and the one token
whose attention is a single position — so the model looked correct while being
entirely wrong for everything else. Fixing the stride to `nope + rope` made
`ffn_inp` and `l_out-3` for token 1 match the reference to 1-2% and the text
gate pass. Lesson: dump a quantity that must be non-zero (the roped query) and
sample a token that must mix positions (token 1), not element 0 of token 0.

## GigaChat3.1-10B-A1.8B (deepseek2, MLA + MoE)

Implemented in `Model::forwardDeepseek2`:

- absorbed MLA: `q = attn_q·x` (32 heads x 192), `kv_a = attn_kv_a_mqa·x`
  (512 latent + 64 rope), latent RMS norm, per-head `k_b`/`v_b` absorption,
  latent KV cache (576 floats/position/layer), RoPE on the 64 rope lanes.
- YaRN rope, matching ggml: `freq_scale = 1/64`, correction dims 8..19 from
  beta_fast 32 / beta_slow 1, and the `1 + 0.1·ln(1/freq_scale)` magnitude
  cancel. **The pairs are interleaved (2d, 2d+1), not NEOX halves** — proven by
  applying ggml's own cos/sin to the reference's pre-rope values.
- MoE: `expert_gating_func = 2` is **SIGMOID**, not softmax; selection is on
  **probs + bias**, not logits + bias; weights are renormalised over the
  selected set (`expert_weights_norm`). Each of those was wrong initially and
  each produced a distinct, measurable symptom.
- dense block 0 (SwiGLU, 8960), shared expert, f16 KV cache, Q6_K x Q8_K dot
  (agrees with exact float to 0.06% on real blocks).

Verified against `llama-eval-callback` dumps: embeddings, `attn_norm`, `q`,
`kv_cmpr_pe`, the latent, the absorbed query, the roped key, the router logits
(0.005 absolute at layer 3), the selected expert set (identical), the expert
weights (0.9547 on both) and the attention residual. `l_out-2` matches the
reference to 0.0006%.

**Remaining defect.** Layer 3's MoE is 1.37% high on element 1, which becomes a
constant +0.2% offset on the residual stream that never grows. Layer 25 then
cancels 66x in its attention, turning that offset into an order-one error and a
wrong token (`19904` ranks 7th instead of 1st). At layer 3 the only quantity
that disagrees is expert 15's down projection: 148.781 against the reference's
148.246 (0.36%) **with an input that matches**. Q8_K gives 148.781, exact float
gives 146.938 — the reference sits between them, so this is ggml kernel parity,
not a defect in the model wiring. Do not "fix" it by switching to float: that
degrades layer-3 element 0 from +0.14% to -2.9%.

The expert matvecs were also A/B'd stage by stage (`TINYCODER_MLA_EXPF_GATE`,
`_UP`, `_DOWN` route that stage through an exact-float dot instead of Q8_K).
Layer 3 brackets the reference from opposite sides per element and no
combination wins overall:

| expert path | l_out-3[0] (ref 44.3171) | l_out-3[1] (ref 251.6493) |
|---|---|---|
| all Q8_K | 44.379 (+0.14%) | 252.147 (+0.20%) |
| gate+up float | 44.204 (-0.26%) | 251.867 (+0.09%) |
| all float | 43.342 (-2.2%) | 251.507 (-0.06%) |

Deeper layers favour Q8_K (layer 19: 31.270/254.089 against 31.227/253.624,
versus 31.161/253.960 for float gate+up), so the defaults stay Q8_K.

**Important correction (round 69).** Every layer comparison above sampled
*element 0*, which is **token 0**. With causal masking token 0 always attends to a
single position, so its attention is scale-independent and the numbers looked
right however wrong the multi-token path was. Sampling **token 1** shows the
model diverges at the very first layer that has to mix two positions:

| layer (token 1) | ours | reference |
|---|---|---|
| `ffn_inp-0` | -0.004288 0.014483 -0.014039 | -0.0075 0.0149 -0.012 |
| `ffn_out-0` | 0.001925 -0.002733 -0.004556 | -0.0026 0.0043 0.001 |
| `l_out-0` | -0.002363 0.011750 | -0.0102 0.0193 |

The dense FFN output for token 1 has the **wrong sign on all three elements**
while token 0 matches to 2%. The attention residual for token 1 is 43% off on
element 0 whatever the attention scale (scanned 0.02x .. 8x), so this is not a
scale problem: our per-head mixing of positions 0 and 1 differs from the
reference, which is what a 21-token gate prompt depends on.

Round 70 narrowed it further: our token-1 attention output elements match the
reference (`0.0038 -0.0036 -0.0019` against `0.0040 -0.0037 -0.0020`) but the
*projected* attention contribution to element 0 is +0.0062 against the
reference's +0.0030, and it stays ~2x too large across 0.02x..8x scale. Since
only element 0 of head 0 was ever compared, the per-head position selection for
the other 31 heads is unverified and is where the remaining error lives: the
attention is a per-head argmax/mixing over positions 0..1, so a slightly
different score picks a different position and changes that head's output
completely. Comparing per-head attention weights for token 1 at layer 0 (not
token 0) is the concrete next step.

**The live contradiction (round 71).** For token 1 at layer 0 the per-head
weights are correct and peaked on position 0 (head 0: 0.9977/0.0023; head 2:
0.805/0.195) and the accumulation is verified (`vLat[0] = 0.004280` equals
`c0[0]`). With `wo` and the weights unchanged that must give the same attention
projection as token 0 (+0.000317), yet the measured projection is **+0.0062**,
20x larger. Token 0's own projection reproduces correctly, so the difference
appears only when `s > 0` despite identical inputs to `wo`.

That inconsistency is the single most valuable thing to chase next: it means
either the `vOut` buffer carries something other than the values just computed
for `s = 1`, or `wo` is being invoked with a different operand for that token.
Instrument `vOut` and `proj` for `s == 0` and `s == 1` in the same call and
compare element by element.

So the earlier "0.15% per layer, amplified by the last block" reading was an
artefact of measuring token 0 only. The real defect is **multi-token attention**,
present from block 0, and it should be the first thing the next session
investigates: compare per-head attention weights for token 1 at layer 0, not
token 0.

Finally, the element-wise percentages are misleading: on `blk.1.attn_kv_a_mqa`
row 0 our exact-float dot gives 0.270312 and our Q8_K dot 0.275328 — a 1.86%
*relative* difference on a value of 0.27 whose term sum is of order 30, i.e.
~0.005 absolute. Every "3% element error" in the tables above is that kind of
cancellation-amplified quantisation noise, not a wrong component. Both llama.cpp
and this engine are within noise of the exact value; they are simply not
bit-identical, and the network amplifies the difference.

Dead ends measured this session (do not retry without a new idea): raw sigmoid
weights (layer 3 collapses to 209.7), uniform expert weights, swapping
expert gate/up, router from the un-normalised hidden (NaN), router temperature
(overfits the single-token case), fp16 rope lanes / fp16 softmax weights
(no effect), `roundf` vs `lrintf` in the Q8_K quantiser (no effect), and the
attention scale, which is **inert** because the softmax is saturated.

## Nemotron-3.5-Bolt-E4B — where it stands (round 76-77)

Two real bugs were found and the second is committed (`5e41b71`):

1. the per-block head width now reaches the caller's locals (earlier rounds);
2. `per_layer_proj_norm` was applied **twice** — `rmsNormSIMD` already applies
   the weights and the code multiplied by them again, squaring order-8 weights.
   After the fix `per_layer_embd_out-0` = 13.545 against the reference's 14.279.

A fresh `llama-eval-callback` dump for `-p "The capital of France is"` gives the
current, unfixed picture at layer 0:

| node | ours | reference | ratio |
|---|---|---|---|
| `inp_scaled` | -59.49 | -90.44 | 0.66x |
| `attn_norm-0` | 1604.92 | 1033.24 | 1.55x |
| `Qcur-0` | -185.37 | -3583.14 | 0.052x |
| `Vcur-0` | 100.31 | 2860.38 | 0.035x |

**Measurement flaw found (round 80).** `tiny_logits_probe --ids-file` bypasses
`Model::tokenize`, so **BOS is not prepended** when ids are supplied directly,
while `llama-eval-callback -p` always includes it. Every Nemotron/LLM
layer comparison made with `--ids-file` therefore used 5 tokens against the
reference's 6, and the "1.55x attn_norm" and "27x small Q/V" figures are
artefacts of that. With the correct 6-token sequence (`2 818 5279 529 7001 563`;
Nemotron's BOS is id 2):

- Python, from the file, gives `inp_scaled` = -90.4419 (ref -90.4424) and
  `attn_norm` = 1033.2412 (ref 1033.2418) — essentially exact;
- the engine gives `attn_norm` = **1033.2412** too.

So layer 0's norm is exact and the earlier apparent discrepancies were a
tokenisation bug in the measurement harness. **Always include BOS in an
--ids-file for gemma4.** With the correct 6 tokens the logits are also
comparable in magnitude (ours 27.2 vs the reference's 28.2) although the token
still differs, so a real defect remains downstream of layer 0.

Two of those suspects are now eliminated (round 79): `blk.0.attn_norm.weight`
loads **exactly** (`mean=10.1318 rms=11.1152`, matching the file) and the
**Q8_0 embedding** matches an independent Python dequant element for element
(`inp_scaled[0..2] = 1.072183 -0.404597 -0.971034` on both). So the input and
the norm weights are right, and the surviving suspect for the 1.55x `attn_norm`
discrepancy is the RMS-norm arithmetic itself (`rmsNormSIMD` versus
`ggml_rms_norm`) — check whether the weights are applied once and whether the
mean is over `n_embd`.

`headDim` is correctly 256 for this SWA layer and both head 0 (`q[0] = -6.48`) and
head 1 (`q[headDim] = -3.46`) are populated, so it is not the GigaChat stride
bug. Note that a pure input-scale error would cancel inside the RMS norm, yet
`attn_norm` moves the opposite way to `inp_scaled` — so the **norm weights or
eps** are the next thing to check (compare the loaded `blk.N.attn_norm.weight`
RMS against the file), followed by the Q/V projection path, which is
`matMulVecBatchQuantized` on the generic path (no f16 copy).

## Nemotron-3.5-Bolt-E4B (gemma4, per-layer inputs, SWA/shared-KV)

Loads and runs on CPU; top-1 for "What is the capital of France?" is
`82368` = "يكي", i.e. not working. Beside the GigaChat work the tree also holds
the gemma4 fixes from earlier: `attention.key_length` honoured (heap corruption
otherwise), per-block head width reaching the caller's locals, YaRN rope base,
`sqrt(hidden)` embedding scale, single `layer_output_scale`, attention residual
order, **attention scale 1.0** (llama.cpp sets `f_attention_scale = 1.0`), and
the missing prefill FFN. Its refusal is env-gated as `TINYCODER_GEMMA4_ALLOW=1`
for experiments *only*; with the gate off it refuses, which is correct while it
does not answer.

## Regression check

`./scripts/text_gate.sh` was run against the tree with all of this work in it:
**all 12 benchmarked checkpoints PASS** (1.5B q2_k, 1.5B iq3_xxs, 7B iq3_xxs,
7B iq2_s, 4B q4_k_m, 9B q4_k_m, 35B-A3B, bonsai pq2_0, bonsai ptq1_0,
qwen3.8-27b exl3, inkling2 iq2_xxs, inkling2 q3_k_xl). The changes to
`GGMLDequantize`, `ModelForward`, `ModelLoad` and `ModelSampling` therefore do
not regress any model that currently works.

## Deepseek2 performance profile (round 81)

Baseline on this box, taken with llama.cpp CPU-only for the same checkpoint at 36
threads: **pp512 125.03 t/s, tg128 12.43 t/s**. This engine's deepseek2 decode
was **0.376 t/s**, i.e. ~33x slower.

Measured breakdown, by disabling stages and by timing a single projection:

| measurement | value |
|---|---|
| full forward, 6-token prefill | 11.7 s |
| with routed experts disabled | 6.7 s (**experts are 43%**) |
| with shared expert disabled | 11.1 s (shared is ~5%) |
| `attnQ` projection (6144x1536) | **13.0 ms/layer** = 0.7 GFLOP/s, scalar |

Root cause of the slow projections: the deepseek2 forward called the Q8_K helper
`mlaQmv`, which loops row-by-row with the scalar double-accumulate dot, instead
of `QuantizedMatrix::matMulVec`, which is the tuned AVX2 GEMV the dense models
use. Switching `attnQ`, `mlaKvA` and `attnO` to `matMulVec` (and the routed
experts to a scratch `QuantizedMatrix`) moved decode 0.376 -> 0.396 t/s with the
text gate still passing. The remaining cost is the per-head absorbed MLA
(`k_b` is Q8_0, `v_b` Q6_K, both still scalar) and the routed-expert matvecs.

## Rules that still apply

- Both new checkpoints are **refused by default**: deepseek2 unless
  `TINYCODER_DEEPSEEK2_ALLOW=1`, gemma4-with-per-layer-inputs unless
  `TINYCODER_GEMMA4_ALLOW=1`. The refusals name the reason, so neither can leak
  into a benchmark table while it does not answer.
- No commit until a checkpoint passes the gate on the committed tree.
- A row needs a passing `text_gate.sh` plus the shape on the allow-list in
  `unit_tests/ModelTest.cpp`; GigaChat's entry is already added there.
- `/tmp/wip-backup/` holds the last known-good copy of the nine modified files.

## GPU path for deepseek2: design (round 82-83)

The engine already has the kernels this needs. `launchQGemvQ81`
(`include/gpu/GpuGemvIQInt8.hpp`) dispatches a quantised GEMV for **Q4_K, Q5_K,
Q6_K, Q8_0**, Q2_K, Q3_K and the IQ types against a Q8_1-quantised activation.
GigaChat is Q6_K everywhere except `attn_k_b` (Q8_0), and every big matrix
satisfies its `cols % 256 == 0` requirement:

| matrix | shape | cols % 256 |
|---|---|---|
| attn_q | 6144 x 1536 | ok |
| attn_kv_a_mqa | 576 x 1536 | ok |
| attn_output | 1536 x 6144 | ok |
| expert gate/up | 1280 x 1536 | ok |
| expert down | 1536 x 1280 | ok |
| shared expert | 1280 x 1536 | ok |
| attn_v_b (per head) | 192 x 512 | ok |
| **attn_k_b (per head)** | 512 x **128** | **no — stays on CPU** |

Plan, in order of payoff:

1. A `Deepseek2Gpu` module that keeps persistent device copies of the big
   matrices (upload once, keyed by host pointer) and exposes a single
   `gemv(type, hostW, hostX, rows, cols, hostOut)`: quantise the activation to
   Q8_1 (256-element blocks), launch, copy the `rows` floats back.  Per-token
   traffic is then ~24 KB per projection instead of tens of MB of weights.
2. Wire it behind `TINYCODER_DEEPSEEK2_GPU=1` for `attn_q`, `attn_kv_a_mqa`,
   `attn_output`, the four routed experts and the shared expert — 17 calls per
   layer, 442 per token.
3. Keep the latent cache, softmax and the per-head `k_b` absorption on the CPU
   until the above is measured; the MLA attention kernel is the second step, not
   the first.
4. Verify with the text gate (it must still answer "Paris") and the logit probe
   against the CPU path, then measure with
   `tinycoder_bench --n-prompts 512 --n-gen 128 --threads 36 --gpu`.

CPU state at the time of writing: decode **1.966 t/s** (from 0.376 at the start
of the performance work, a 5.2x improvement), gate passing, committed `2e2dc1e`.

For a benchmark row, `benchmarks/gpu/BENCHMARKS-*.md` state that every row is a
**CUDA build** measured with `pp512`/`tg128`; a CPU-only number does not belong
in those tables, and only this box (RTX 2080 Ti) is available to measure on. So
the row should be added once the GPU path exists, not before.

## Round 89-95: performance work and the Nemotron hunt, with corrections

### Delivered
- deepseek2 decode: 0.376 -> ~2.58 t/s on the gated protocol (LM head now uses
  the Q6_K x Q8_K integer dot instead of the scalar dequantise dot; +28% on the
  gate, committed 5ee65b2). The `--n-gen 8` number did NOT move (4.23 t/s before
  and after) and that discrepancy is UNRESOLVED: an A/B (revert, measure,
  reapply) is still owed before the 28% is trusted.
- Opt-in GPU offload for the MLA projections (commits 3ac69f3, aa410ac, b3372d7):
  correct (gate passes), but **slower than CPU** (0.99 vs 2.01 t/s) because 442
  GEMV calls per token each end in cudaStreamSynchronize.
- Build warnings in the touched files: 8 -> 0 (commit 9df8599).

### Falsified, with measurements (do not retry)
- Q6_K is already routed to the AVX2 integer dot (`matMulVecBatchQ6K_Q8K_AVX2`);
  re-routing `supportsQ8KDot` did nothing because the dispatcher prefers the
  dedicated kernel. Reverted.
- NUMA: `--interleave=all` 4.25, `--cpunodebind=0 --membind=0` 4.23, default
  4.23 t/s. No effect.
- Allocator churn in `headQmv` (AlignedVector::resize reallocates on every size
  change, and k_b/v_b alternate): giving each size its own scratch changed
  nothing (4.23 -> 4.23). Reverted.
- Decode thread scaling: 1 thread 1.32 t/s, 18 threads 4.24, 36 threads 4.24 --
  flat past one socket. perf shows 84% of samples inside ThreadPool workers, so
  the workers are saturated; the bottleneck is not idle threads.

### Harness bugs that produced false conclusions (read this before trusting a probe)
1. `--ids-file` bypasses `tokenize`, so **BOS is not prepended**. Every layer
   comparison before this was fixed used 5 tokens against the reference's 6.
2. A Python row reader that consumed ONE value per Q8_0 *block* instead of 32
   printed "0 0 0" for the BOS embedding row and led to a false "the input is
   permuted" hypothesis. The correct value is -0.02790 (x50.6 = -1.4119) and it
   matches the engine exactly. **The permutation hypothesis is withdrawn.**
3. A tolerance comparison cannot see NaN: `fabs(NaN - NaN) > tol` is false, so an
   all-NaN GPU result scored as a perfect match. Parity tests must assert
   finiteness BEFORE any tolerance.

### Nemotron: what is verified vs what is wrong (round 95)
Verified correct: token sequence (2 818 5279 529 7001 563), BOS embedding row
element 0 (-0.02790), `attn_norm` sum 1033.2412 vs ref 1033.2418, matrix shapes
(attnQ 2048x2560 Q4_K, attnV 512x2560 Q6_K, headDim 256, 8 heads), and the
batched-vs-serial QKV path (both give the same result, so the batch GEMM is
exonerated).

Still wrong: `Qcur` = -132.85 against the reference's -3583.14 (~27x small), and
an independent Python computation of attn_q row 0 . attn_norm gives -50.05
against the reference's -50.90, i.e. Python agrees with the reference and our
engine does not. The defect is therefore inside our projection or the bytes it
reads -- not the token stream, the embedding, the norm, the shapes, or the batch
path. The next experiment is to compare our `attnNormData[0..N]` ELEMENT-WISE
against Python's xn (using a corrected reader), because the sum agreeing does not
prove the elements agree.

### Nemotron: defect localised to one function (round 97-98)

Proven inside the engine, not inferred:

- at the projection call site `attnNorm[0..2] = -8.374450 17.134180 11.870329`,
  identical to a Python computation validated against `attn_norm` sum 1033.2412;
- the engine's OWN manual dot (`dequantizeBlock` over all 2560 values of
  `attn_q` row 0, dotted with that same buffer) gives **-50.0548**, matching both
  Python (-50.0548) and the reference `Qcur` (-50.9006);
- `matMulVec` on the same matrix and the same buffer gives **-2.6244**.

Ratio across three independent rows is a constant **0.0524 = 1/19.07**, so the
defect is a single activation-scale error inside `QuantizedMatrix::matMulVec`
(the Q4_K SIMD GEMV), not a permutation, a token shift, a bad weight slice, or a
batch-GEMM layout issue. `1/19.07 = 0.05244`, and `2**4.25 = 19.03`, which points
at a dequantisation scale (`d`, an fp16 value) applied with the wrong exponent.

Next experiment: instrument the kernel's activation `iscale`/`d` for layer 0 and
compare it with `max|x|/127` for the real `attnNormData`. The manual dot above is
the reference the kernel must match.

Numeric nit for whoever writes the probe: a Q4_K block is **144 bytes**, Q6_K is
210. A probe that used 210 for a Q4_K tensor produced NaN and briefly looked like
a weight defect -- check `ggmlTypeSize(type)` rather than hardcoding.

### Correction (round 102): the factor is NOT constant

An earlier note here claimed the GEMV error was a single constant 1/19.07, based on
three adjacent rows. Measuring the ratio across **all 2048 output rows** of
`blk.0.attn_q` gives:

    ratio matMulVec / manual-dequant-dot over 2048 rows:
    min 0.03565   max 0.05719   mean 0.04460

So it is a **per-row scale error** (60% spread), not one global scalar. That rules
out the "single activation scale" family of explanations (including `iscale` vs
`d`) and points at the per-row / per-block `d` handling inside the Q4_K GEMV.

Also ruled out this round: the GPU offload path (`TINYCODER_GPU=0` gives the same
-2.624427) and the Q8_K activation quantiser (`q8[0].d = -0.352511`, exactly
-max/127 for the real max 44.77).

The in-engine reproduction still stands and is the tool to use: on the same buffer
and the same weights, `dequantizeBlock` + fp64 gives -50.0548 while every GEMV
path gives -2.6244.

### Round 103: every compute component is correct in isolation

Measured this round, on the same buffer and weights, in-engine:

| computation | value |
|---|---|
| `dotProductFused(Q4_K block)` summed over the row | -50.0548 (dequant dot: -50.0548, ratio 1.00000) |
| `w.attnQ.matMulVec(attnNormData, out)` (single token) | **-50.951** (ref -50.9006) |
| the forward's `qData[0]` after the prefill projection | **-2.6244** |

So the kernel, the fused dot, the dequantiser and the single-token GEMV are all
correct. The remaining suspect is the **buffer wiring** in the caller: which
buffer `matMulVecBatchQuantized(w.attnQ, attnNormData, seqLen, qData)` writes
versus which buffer the subsequent per-head loop and the rope read. Note the
buffer `qData` the probe read is the one *after* the QKV block, so a second write
to `qData` (or a write to a different alias) between the projection and the probe
would produce exactly this symptom.

Also corrected this round: the "constant 1/19.07" claim is false. Over all 2048
rows the ratio is min 0.03565, max 0.05719 (60% spread) -- a per-row error, which
is consistent with the projection result never being the intended one.

## GPU baseline measured (round 106) -- the target that was missing

Built llama.cpp with CUDA (`~/git/llama.cpp/build-cuda`, `-DGGML_CUDA=ON`) because
the default build there is **CPU-only** (`GGML_CUDA:BOOL=OFF`, `--list-devices`
reported none), which is why every earlier "meet the GPU baseline" discussion had
no number behind it. Same checkpoint, same protocol (`-p 512 -n 128`), RTX 2080 Ti:

| engine | backend | pp512 | tg128 |
|---|---|---|---|
| llama.cpp | CUDA | **2,520.6 t/s** | **174.8 t/s** |
| this engine | GPU offload (opt-in) | ~2.5 t/s | 0.99 t/s |
| this engine | CPU | 6.3 t/s | 2.58 t/s |

So the GPU target is 174.8 tok/s decode. We are **175x** away with the per-call
offload, and the CPU path is 68x away. The per-call design cannot close this: 442
GEMV calls per token, each ending in cudaStreamSynchronize, costs far more than
the kernels save. Meeting the baseline requires the resident-per-token design --
all MLA projections, the latent KV cache, attention and the MoE kept on device
with one synchronisation per token -- which is the substantial refactor that has
not been started.

For reference, llama.cpp's CPU baseline on the same box is pp512 125.03 /
tg128 12.43 with 36 threads, so its CUDA path is 20x its own CPU path on this
model.

### Why the GPU offload is 175x off, measured (round 107)

Counted from the code, not estimated: the deepseek2 GPU path issues **82 GEMV
calls per layer** (q, kvA, attnO; 4 routed experts x 3; 3 shared-expert; 32 heads
x 2 for the absorbed MLA), i.e. **2 132 per token**, and each one ends in
`cudaStreamSynchronize`. At ~0.5 ms per synchronisation that is 1.07 s/token,
which reproduces the measured 0.99 tok/s almost exactly. **The kernels are not the
problem; the synchronisations are, and 78% of them (64 of 82 per layer) are the
per-head absorbed MLA.**

The fix is to batch the per-head GEMVs, and the engine already has the API for
that shape: `int8GemvExpert(type, w, x, out, rowsPer, cols, idx, nUsed, xStride,
stream)` launches `rowsPer * nUsed` rows in one go, with `xStride = cols` for the
"contiguous per expert" case -- which is exactly 32 heads with their own 512-float
`vLat` rows.

- `attn_v_b`: Q6_K, `cols = lora = 512` (multiple of 256), `rowsPer = vdim = 192`,
  `xStride = 512`, `nUsed = 32` -> one launch instead of 32.
- `attn_k_b`: Q8_0, `cols = nope = 128`, which the `cols % 256 == 0` contract
  refuses; keep per-head (or pad) and batch only `v_b` first.

Batching `v_b` alone takes the per-layer count from 82 to 50 (2 132 -> 1 300 syncs
per token, ~1.5 tok/s); batching both would take it to 28 per layer (~2.6 tok/s,
i.e. CPU parity). Reaching llama.cpp's 174.8 tok/s needs the fully resident
single-sync-per-token design, which is a much larger change than either.

### First batching step landed (round 108)

`attn_v_b` now issues as ONE launch for all 32 heads via
`deepseek2gpu::headBatchGemv` (built on the engine's `int8GemvExpert`), instead of
32 synchronised calls. The head loop was split: pass 1 computes each head's `vLat`
into a contiguous buffer, then the batched GEMV fills `vOut`. The CPU path keeps a
per-head tuned GEMV over a single scratch matrix.

Measured, gate passing on both paths:

| GPU path | tg (gate, 64 tok) |
|---|---|
| before | 0.99 t/s |
| after `v_b` batching | **1.38 t/s** (+39%) |

Per-layer GEMV calls drop 82 -> 50 (the 32 `v_b` calls become 1), i.e. ~1 300
synchronisations per token instead of 2 132. Next: batch `attn_k_b` as well
(`cols = 128`, which the `cols % 256` contract refuses -- needs padding or a
dedicated kernel), which would take it to ~28 per layer. Reaching llama.cpp's
174.8 tok/s still requires the fully resident single-sync design.

### Second batching step: attn_k_b (round 109)

`attn_k_b` is 128 wide, below the 256-column Q8_1 block size, so the batched kernel
refuses it.  `headBatchGemvPadded` zero-pads each head's weights to 256 columns once
(a zero block contributes exactly nothing to the dot) and zero-extends the
activations, then runs the same `int8GemvExpert` launch for all 32 heads.

Measured, gate passing on both paths:

| GPU path | tg (gate, 64 tok) |
|---|---|
| baseline | 0.99 t/s |
| + v_b batched | 1.38 t/s |
| + k_b batched | **1.68 t/s** (+70% total) |

Per-layer GEMV calls: 82 -> 50 -> 19 (the 32+32 per-head calls are now 2 launches).
Remaining per layer: q, kvA, attnO, 12 routed-expert calls, 3 shared-expert -- 19 in
total, so ~500 synchronisations per token instead of 2 132.  The next batching
target is the routed experts (12 -> 2 with `int8GemvExpert`, `cols` 1536 and 1280 are
both already block-aligned, so no padding is needed).  llama.cpp's 174.8 tok/s still
requires the fully resident design.

### Expert-cache locality measured (round 110) -- it does not rescue the hybrid

`TINYCODER_MLA_EXPERT_LOG=1` records the four selected experts per layer per token.
Over a full generation (1 875 routing decisions, 25 MoE layers, ~75 tokens):

| LRU capacity per layer | device cost | hit rate |
|---|---|---|
| 8 experts | 1.0 GB | 35.3% |
| 12 | 1.4 GB | 45.6% |
| 16 | 1.9 GB | 52.3% |
| 24 | 2.9 GB | 65.1% |

Routing is close to uniform: **all 64 experts are used, and the top-8 cover only
17%** of selections. So a 2 GB cache hits about half the time.

That is a negative result for the plan I proposed: batching the routed experts
needs *all* of them resident to launch, which costs 8.0 GB on its own (16.2 GB with
the model -- the card has 11 GB). A partial cache does not help either, because the
bottleneck is the per-call **synchronisation**, not the 0.4 MB weight upload
(12 experts x 26 layers x 0.4 MB = 125 MB/token, ~12 ms at 10 GB/s, against a
~600 ms/token budget).

Conclusion: the per-call hybrid design has reached its limit at **1.68 tok/s**. Going
further needs the staged-expert machinery the engine already has for the Ornith-35B
hybrid (`buildStagedArena` / `stageResidentExperts`), or a fully resident design --
both are large pieces of work, not tuning.

### Correction that unblocks expert batching (round 111)

An earlier note said resident experts cost 8.0 GB **on top of** the 8.17 GB model
and therefore did not fit.  That was a double count: the expert tensors **are** the
bulk of the model's 8.17 GB.  Model-on-device = 8.17 GB, which fits an 11 GB card
with room for KV and scratch -- llama.cpp does exactly this on this card and reaches
174.8 tok/s.

Ceiling check, per token:

| | |
|---|---|
| traffic (4 routed experts + projections + shared) | 1.15 GB |
| at 616 GB/s, fully resident | 1.9 ms -> 537 tok/s ceiling |
| llama.cpp on this card | 174.8 tok/s |
| our hybrid today | 1.68 tok/s (19 syncs/layer, ~247 ms/token) |

So the gap really is synchronisation, not bandwidth, and a resident design has ~3x
headroom over the reference number.

Landed this round (compiles, gate still passes, nothing wired yet):
`deepseek2gpu::expertBatchGemv(type, w, rowsPer, cols, idx, nUsed, xStride, x, out)`
-- batches `nUsed` of the 64 experts in one `int8GemvExpert` launch, uploading the
whole expert tensor once (the residency budget is raised to 9 GiB to hold it).
`xStride = 0` for gate/up (shared activation row), `xStride = cols` for down.

Next: wire it -- gate/up for the 4 selected experts in one launch, per-expert
activation on the CPU, then down for the 4 in one launch (12 calls -> 2). That
takes the per-layer count from 19 to 9 and, with the syncs gone from the expert
path, should be the largest single step since the head batching.

### Increment A, step 1: MLA head geometry compiles (round 108)

`kWarpAttentionPos` took a single `HD` for Q, K and V.  MLA needs the absorbed
Q/K at 576 (512 latent + 64 rope) and V at 512, so a separate `HDV` template
parameter was added (defaulting to `HD`, so every existing instantiation is
byte-identical in behaviour):

    template<uint32_t HD, typename KVT, uint32_t HDV = HD>

`NV = HD/32` (18 for the score dot) and `NVV = HDV/32` (16 for the value
accumulation and the output stride) are independent, which is what the earlier
note got wrong when it called the 256 cap the blocker -- the real blocker was that
one parameter could not express two widths.

`kWarpAttentionPos<576, float, 512>` is now force-instantiated in
`Deepseek2Gpu.cu` (address taken at namespace scope), so the build proves the
tiling and register pressure are acceptable.  Build clean, 118 tests pass, gate
PASS ("Paris").  This is the first piece of increment A: the kernel exists for the
MLA geometry; it is not yet launched, and the device latent KV cache
(`kRoPEQStoreKV`) is not wired yet.

### Increment A: kernel done, and what wiring it alone is worth (round 109-111)

The MLA attention kernel is finished and proved:

- `kWarpAttentionPos<576, float, 512>` -- separate `HDV`, so the absorbed 576-wide
  Q/K and the 512-wide latent V coexist (`NV = 18` for scores, `NVV = 16` for
  values); `kWarpAttentionPos<576,float,512>` is force-instantiated so the build
  proves the tiling and register budget.
- A `vStride` parameter (default 0 = packed) lets V be read straight out of the
  576-wide latent row, so no second cache copy is needed.
- `deepseek2gpu::mlaAttnDecode(...)` launches it, and
  `Deepseek2GpuTest.MlaAttnDecodeMatchesCpuReference` verifies it against an fp32
  softmax reference on the real geometry (`maxAbs < 1e-3`, finiteness asserted
  first).

It is **not wired**, deliberately. Measured cost model: the CPU attention this
would replace is ~48 ms/token at 100 cached positions (32 heads x 576 x 100 x 2 x 26
layers of scalar work), while one GPU attention call adds one synchronisation
(~0.5 ms) plus a cache upload (~230 KB at p=100). So increment A alone is worth
roughly **8%**, and the real payoff only appears with increment B, when `qAbs`,
the attention result and `v_b`/`wv` stop crossing to the host between calls.

That is the ordering the goal already assumed; it is now quantified, so the next
session does not have to guess whether A-alone is worth the invasive loop split it
needs (the head loop must be restructured again to build all 32 x 576 queries before
the single attention call).

Today's numbers, unchanged: GPU 1.63 tok/s, CPU 2.58 tok/s, llama.cpp CUDA 174.8.

## Round 109: two structural defects found against llama.cpp's gemma4 source

Comparing our gemma4 layer against `src/models/gemma4.cpp` (not against guesses)
found two blocks the forward got wrong. Both are fixed and committed
(`2fb913b`); Nemotron still does not answer, so the refusal stays.

1. **The GeGLU down projection never ran for `seqLen == 1`.** The down projection
   sat under `if (architecture == ARCH_GEMMA4 && seqLen > 1)` on the theory that
   the single-token path fused it, which the *qwen2/SwiGLU* branch does — the
   gemma4 branch above only produces `gelu(gate) * up` and fuses nothing. So every
   decode token ran its FFN with no output at all. Measured before the fix, with
   `TINYCODER_SUM_DBG=1`: `[sum] ffn_out-0 = 0.000000` at one token, against
   `10.9`/`148.3` for the same layer's residual sum at six tokens. After the fix
   the one-token top-1 moved from 212662 to 47987.
2. **`ffn_post_norm` was applied weightless.** llama.cpp's graph is
   `build_norm(cur, ffn_post_norm, nullptr, LLM_NORM_RMS, -1)`, i.e.
   `ggml_rms_norm` then `ggml_mul` with that weight vector, exactly like
   `attn_post_norm` (which this engine already did weighted). An earlier note here
   read an eval-callback line with an empty weight argument and dropped the
   weights; that was a different tensor's line.

What is now verified as implemented and matching llama.cpp's graph: embedding
scale `sqrt(n_embd)`, per-head weighted Q/K RMS norms, per-head **weightless** V
RMS norm, per-layer head width (512 full / 256 SWA) and per-layer rope base,
shared-KV layers (`nLayerKvFromStart`, source = `start - (swa ? 2 : 1)`), the
per-layer input block (token table × `sqrt(n_embd_per_layer)/sqrt(2)` plus the
projected hidden, RMS, `1/sqrt(2)` norm weight), `layer_output_scale`, and the
final-logit softcap.

Still open, with the measurement that shows it: `--seq-gen` reports the two paths
AGREEING at the 6-token base prefill (`id=239032 logit=19.3233` both) and
DIFFERING at position 6 (`prefill id=623 logit=18.6847` against `seqdec id=568
logit=11.3877`). A causal model must produce the same logits for the same position
whichever way it got there, so one of the two paths is wrong at `seqLen > 1`.
The next experiment is `TINYCODER_DUMP_LAYERS`-style per-layer dumps of the
7-token prefill against the 6+1 chain, which localises the first diverging layer;
the batch-vs-single GEMV check (`TINYCODER_GEMM_DBG=1`) already exonerates the
projections at layers 0-2 (batch and single agree to 2%, the Q8_K quantisation
difference).

Reference logits for the fixed id sequence, from llama.cpp on this box
(`llama_ref` against the CUDA build, ids `2,818,5279,529,7001,563`): top-1
`7001` at `10.2383`, then `1390` `4.9252`, `7830` `4.5332`, `711` `4.5128`,
`506` `4.1466`. Ours is `239032` at `19.3233`, i.e. the distributions are still
unrelated, and the logit magnitude suggests the residual stream is a few times too
large -- worth checking the embedding scale and `layer_output_scale` against
llama.cpp's dumps next.

## Round 110: llama-eval-callback as the bisection tool, and three more gemma4 defects

`~/git/llama.cpp/examples/eval-callback` builds against the CUDA tree once
`-DLLAMA_BUILD_EXAMPLES=ON` is reconfigured, and it prints `name = ..., sum = ...`
for every tensor in the graph. That is the reference this model needed: our
`TINYCODER_SUM_DBG=1` tags were renamed to match its tensor names
(`inp_scaled`, `attn_norm-N`, `q-N`/`k-N`/`v-N`, `attn_post_norm-N`,
`ffn_post_norm-N`, `pe-N`, `plProj-N`, `l_out-N`), so a per-layer diff is one
`paste`. Three defects fell out of it, all fixed:

1. **The FFN residual was added twice.** In the `seqLen > 1` prefill branch the
   raw down-projection output was added to the hidden state, and the gemma4
   post-FFN block then added `norm(ffn_out)` again. Gemma4's residual is
   `norm(ffn_out) + hidden` only — the raw add is the qwen/SwiGLU convention.
   Measured at 8 tokens: `l_out-0` was `-87.1` against the reference's `1.367`,
   `l_out-1` `149` against `1032.6`, and `l_out-2` diverged to `-686748`.
   This is also why the batched and token-at-a-time paths disagreed: decode has
   no raw add, prefill had one.
2. **`attention.shared_kv_layers` was stored as the first shared index.** The key
   counts the TRAILING blocks that share another block's cache; llama.cpp
   computes `n_layer_kv_from_start = n_layer - n_kv_shared_layers` (`42 - 18 = 24`,
   not `18`). Six blocks (18..23) were reading layer 16/17's cache instead of
   their own.
3. **The K/V slot stride used the previous block's head width.** `maxHd` was
   captured at the top of the layer loop *before* `config_.headDim` was updated,
   so a 256-wide SWA block following a 512-wide block addressed its slot with a
   512 stride and read an empty row: the first shared-KV block's attention output
   was exactly zero (`[kvdbg] L24 ... nz=0/16384`). It is now captured once,
   before the loop, from the value the cache was allocated with.

After (1) the two paths agree at every step (`--seq-gen`: AGREE at positions 5, 6
and 7, where the pre-fix run differed from position 6 on), and the layer stack
tracks the reference much further: `l_out-1..5` within 0.01-0.6% (they were
5-1000% off), `l_out-0` within 9% on a value of 1.4. After (2) and (3), top-1
matches the reference at 3 prompt tokens (`506`) and is one id away at 1 token
(`236764` against `236782`).

Still open: from layer 6 the per-layer sums drift (5%, then 3-26%, then >500% by
layer 28) and the 6- and 8-token logits pick different tokens, so the model still
does not answer and the refusal stays. The drift is present at ONE token, where
attention is trivial, so it is not the attention kernel: the per-layer input block
is the leading suspect (`plProj-0` is `-1797` against the reference's `-1675`, a
7% difference, while its input `pe-0` matches to 0.003%). The next experiment is
the same per-tensor diff at one token, which isolates the PLE block from
everything positional.

## Round 111: Nemotron answers — the gate passes

`NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M` now loads without any env flag and answers
the gated question on the CPU reference path:

```
nemotron bolt e4b PASS (answers "Paris")
```

with the text gate entry in `scripts/text_gate.sh` and the shape added to
`AnswersQuestion`'s allow-list in `unit_tests/ModelTest.cpp` (which is what makes
the gate actually run instead of skipping), and the old `TINYCODER_GEMMA4_ALLOW`
refusal removed. Generation is "The capital of France is **Paris**."

How far the reconstruction now tracks llama.cpp, per-tensor via eval-callback at
ONE token (where attention is trivial): `l_out-1..6` within 0.1-1.3%,
`l_out-7..23` within 0.3-8%, `l_out-41` within 0.65%, `result_norm` within 0.97%
and the full logits vector's sum within 3.8%. The per-token drift that remains is
the CPU path's Q8_K activation quantisation (32-value blocks) against llama.cpp's
fp16/fp32 CUDA GEMMs, not a wiring defect: it is monotone across the stack and
does not grow with sequence length once the three structural bugs above are gone.

Note for anyone tempted to publish a row: this checkpoint has no GPU resident path
(the gemma4 forward is CPU-only), so a benchmark row would be a CPU number, and
`benchmarks/gpu/BENCHMARKS-*.md` requires CUDA. The gate entry earns the right to
load it and measure it; it does not earn a GPU row.
