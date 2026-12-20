# Two-card RTX 2080 Ti (NVLink): Qwen4-35B-A3B expert split

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75, `TINYCODER_GPUS=2` opt-in.

Protocol: `tinycoder_bench --model <part1> --gpu --n-prompts 512 --n-gen 128
--reps 1 --threads 36`, default environment unless stated.

**The split runs on some default-path steps and not others.** Qwen4 defaults to
speculative decoding (`Model::speculativeDefaultEnabled()` is true for
`ARCH_QWEN4EXP`, `src/cpp/core/ModelLoad.cpp:2724`). On steps where no draft is
found the next token goes through `forward({nextToken})` (one token), which
takes the token-major path and runs the split. Drafted steps go through the
batched verification path, which splits when N <= 8 (the default cap) and
bypasses the split above that. Prefill (N > 8) is single-card either way: the
batched expert path stages every expert from host per call, so splitting it
regressed pp512 by ~17% and was gated off by batch size.

## Status: no row is published

The Qwen4 text gate fails on this tree. `scripts/text_gate.sh qwen4` returns
`qwen4-35b-a3b FAIL (Output: "")`; the model does not answer the factual
question. This is pre-existing and not caused by this branch: the same failure
is reproduced with `TINYCODER_SPEC=0`, with the old 7 GiB cache budget, and on
the Dec 16 single-card binary built before this work. Per the repository rule
(a throughput number only exists when the text gate passes on the same tree and
checkpoint), no pp512/tg128 row is recorded here until that gate is green.

**The failure is localized (2026-12-20) to the layer-major batched prefill
path.** The GPU batched path produces NaN logits on this checkpoint; the
token-major GPU path (`TINYCODER_QWEN4_BATCH=0`) and the CPU path
(`TINYCODER_QWEN4_GPU=0`) both answer the gate correctly. Running the gate
with `TINYCODER_QWEN4_BATCH=0` passes: "Paris is the capital of France **Paris**".
That is a diagnostic workaround with slower prefill, not a default: the fix
belongs in `ModelForwardQwen4Batch.hpp`, which is also over the 2,000-line rule
(2,033 lines) after the small-batch split and needs a section split when it is
fixed.

## What the two-card split does (TINYCODER_GPUS=2)

Routed experts are split by id at E/2: card 0 owns [0, E/2), card 1 owns
[E/2, E). Each layer posts card 1's half, runs card 0's half on the calling
thread, joins, and sums the two host partials. The dense front stays on card 0.
Small verification batches (N <= 8, `TINYCODER_QWEN4_BATCH_SPLIT_MAX`, 0
disables) split the same way on the batched path; prefill and the gathered
expert fallback stay single-card. `TINYCODER_GPUS=1` (or unset) is the original
path.

The peer card uploads no dense front: its experts are cached on demand in its
resident cache as the split calls reach them, so the design document's
"replicated front" line does not describe the implementation -- the peer holds
only what the expert calls have pulled in.

## Diagnostics (not benchmark results)

Measured with the gate failing, so these are engineering diagnostics only and
must not be quoted as rows:

- Expert stage: MoE stage wall 68.2 ms -> 21.8 ms in the profiled run (the 27
  gathered calls at 1.64 ms disappear once each card holds half the experts).
  This is not a steady-state per-token figure: the profile's `shown` counter
  counts split calls, not tokens, and the decode loop runs 40 layers per token
  (41 blocks minus the MTP block), so the calls it reports early (41-44) are
  token 2's first four layers, not layers 41-44 of one token. What it does show is that the two
  halves overlap -- the join wait is ~0, i.e. card 1's expert work hides behind
  card 0's.
- Whole-model check of the split sum against the single-card full-matrix
  result: maxAbsDiff 2.98e-08, rms 3.25e-09 (gate in
  `scripts/qwen4_two_card_parity.sh` at 1e-4); the batched arm checks every
  8th layer, all <= 5.96e-08.
- Default environment (speculative decoding on), canonical protocol, same
  session: GPUS=1 tg128 2.26 / pp512 116.2, GPUS=2 tg128 4.74 / pp512 116.2.
  The box drifts by 25-30% between sessions, so only this paired comparison
  is meaningful. Still not a row: the text gate fails.
- End-to-end tg64, `TINYCODER_SPEC=0`, short prompt: 6.16 -> 8.95 tok/s in one
  sample, but PLE host stalls move the next sample by -13%; no honest ratio.
- Prefill: flat, as expected (prefill stays single-card; only the small
  verification batches split).
- Gate localization (`tiny_logits_probe`, "What is the capital of France?"):
  default GPU batched path top1 `id=8 logit=nan`; token-major GPU
  (`TINYCODER_QWEN4_BATCH=0`) top1 `id=271 logit=19.23`; CPU
  (`TINYCODER_QWEN4_GPU=0`) top1 `id=271 logit=19.16`. Batch with
  `TINYCODER_QWEN4_FRONT_DEV=0` is finite but wrong (`id=12006, 3.72`), and
  with `TINYCODER_QWEN4_GDN_DEV=0` finite but wrong (`id=9444, 21.96`). A
  clean dump comparison (`--n-gen 0` so the decode step cannot overwrite the
  files) shows the batched prefill's layer-0 token-0 `mix_xn` matching the
  token-major value to 1.9e-6 and `mix_loinj` matching exactly, but `mix_gate`
  differing by 1.4% rms and `mix_mix` by 3.2% rms: the first divergence is the
  hc-mix up projection (Q6_K 8192x256, `bmm`/`launchQGemm` into the K256
  kernel) where the token path uses `gemvStream`. That difference then
  amplifies over the 40 trunk layers. The batched PLE key/value (BF16) also
  go through the batched BF16 GEMM.
- llama.cpp baseline on the same box and checkpoint (CUDA build `79513e8f`,
  both cards via `-ngl 99`, `-p 512 -n 128 -t 36 -r 1`, 56.38 B params,
  29.83 GiB): pp512 511.14, tg128 43.75. Not a TinyCoder row; recorded for
  comparison once the gate is green.
- `int8_gemm_parity` on this checkpoint: 30 verified, 18 skipped, 0 outside
  tolerance (Q8_0/Q5_K/Q6_K at m=8/64/128). The 9B text gate with
  `TINYCODER_INT8_GEMM=0` passes (integer QGemm fine for Q4_K); the parity
  tool does not exercise the integer QGemm at m<8, which the batch PLE
  projections hit.

## Why it cannot be published yet

- The Qwen4 chat path at HEAD does not answer the gate question; the single-card
  path is also nondeterministic across two identical processes (arm1a != arm1b).
  **End-to-end token equivalence is therefore unproven.** The script gates on a
  one-layer full-result check instead (`maxAbsDiff 2.98e-08`, threshold 1e-4):
  that catches a wrong expert row offset or a missed id rebase, but it is not a
  token-level result. The token gate is still in the script and re-engages
  automatically once the pre-existing nondeterminism is fixed.
- Both are pre-existing. The gate failure is localized to the batched prefill
  path (see "Status"); the token-major path is the working reference. Fixing
  the batch path is a separate task and the gate turns green with
  `TINYCODER_QWEN4_BATCH=0` in the meantime. The split is unaffected: it is
  gated off for batched sizes > 8, which is the size the gate prompt uses.

## Reproduce

```
# two-card parity (cross-card numerics, not a throughput row)
scripts/qwen4_two_card_parity.sh build-release

# profile (experts split / join)
TINYCODER_GPUS=2 TINYCODER_SPEC=0 TINYCODER_QWEN4_GPU_PROF=1 \
  build-release/benchmarks/tinycoder_bench --model <part1> --gpu \
  --prompt-text "..." --n-gen 8 --reps 1 --threads 36
```

## Review corrections (2026-12-20)

The whole-branch review found no Critical and three Important issues. This
section records how each was resolved above, plus the code minors fixed in the
same commit.

- Important: under the canonical default (speculative decoding default-on for
  `ARCH_QWEN4EXP`) the split runs only on no-draft steps; drafted verification
  batches take the batched path and bypass it, so every EP number here needs
  `TINYCODER_SPEC=0` until that path is split too. See the note under Protocol.
- Important: end-to-end token parity is unproven because the single-card path is
  nondeterministic across processes; the parity script gates on the one-layer
  full-result check, and its token gate re-engages automatically. See "Why it
  cannot be published yet".
- Important: the profile's `shown` counter counts split calls, not tokens, so
  the early calls are early token-2 layers, not one token's late layers. The
  "steady state" reading is withdrawn; only the overlap (join wait ~0) is kept.
  See "Diagnostics".
- Minor: `mdStageMs` / `mdEnqMs` / `mdWaitMs` / `mdCalls` are now `thread_local`
  so the two worker threads cannot race under `TINYCODER_QWEN4_GPU_PROF`.
- Minor: the stale "20-24 GB band" comment now says 20-22.5 GiB, matching the
  code and the 21999 MiB these cards report.
- Minor: the peer uploads no dense front; experts are cached on demand. See
  "What the two-card split does".
