# GigaChat3.1 / Nemotron-3.5 support: state and remaining defect

Status: **GigaChat3.1 works and is committed** (`3760a0a`, branch
`new-models-gigachat-nemotron`); it passes `scripts/text_gate.sh` and all 13
checkpoints in that script pass. **Nemotron-3.5-Bolt does not work** and is
still refused by default. No benchmark rows have been added for either: the
GigaChat forward is CPU-only and unoptimised (~0.4 tok/s decode, prefill of 512
would take hours), so it cannot produce a comparable `pp512`/`tg128` number yet.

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
