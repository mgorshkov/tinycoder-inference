# Two-card RTX 2080 Ti (NVLink): Qwen4-35B-A3B expert split

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75, `TINYCODER_GPUS=2` opt-in.

Protocol: `tinycoder_bench --model <part1> --gpu --n-prompts 512 --n-gen 128
--reps 1 --threads 36`, default environment unless stated.

## Status: no row is published

The Qwen4 text gate fails on this tree. `scripts/text_gate.sh qwen4` returns
`qwen4-35b-a3b FAIL (Output: "")`; the model does not answer the factual
question. This is pre-existing and not caused by this branch: the same failure
is reproduced with `TINYCODER_SPEC=0`, with the old 7 GiB cache budget, and on
the Dec 16 single-card binary built before this work. Per the repository rule
(a throughput number only exists when the text gate passes on the same tree and
checkpoint), no pp512/tg128 row is recorded here until that gate is green.

## What the two-card split does (TINYCODER_GPUS=2)

Routed experts are split by id at E/2: card 0 owns [0, E/2), card 1 owns
[E/2, E). Each layer posts card 1's half, runs card 0's half on the calling
thread, joins, and sums the two host partials. The dense front stays on card 0.
Decode path only; the batched prefill path and the gathered expert fallback
stay single-card. `TINYCODER_GPUS=1` (or unset) is the original path.

## Diagnostics (not benchmark results)

Measured with the gate failing, so these are engineering diagnostics only and
must not be quoted as rows:

- Expert stage per decode token: MoE stage wall 68.2 ms -> 21.8 ms (the 27
  gathered calls at 1.64 ms disappear once each card holds half the experts;
  40 fused calls at ~20 ms). Concurrent halves, join wait ~0.
- Whole-model check of the split sum against the single-card full-matrix
  result: maxAbsDiff 2.98e-08, rms 3.25e-09 (gate in
  `scripts/qwen4_two_card_parity.sh` at 1e-4).
- End-to-end tg64, `TINYCODER_SPEC=0`, short prompt: 6.16 -> 8.95 tok/s in one
  sample, but PLE host stalls move the next sample by -13%; no honest ratio.
- Prefill: flat (decode-only split), as expected.

## Why it cannot be published yet

- The Qwen4 chat path at HEAD does not answer the gate question; the single-card
  path is also nondeterministic across two identical processes (arm1a != arm1b),
  which is why `scripts/qwen4_two_card_parity.sh` skips the token diff and gates
  on the cross-card full-result check instead.
- Both are pre-existing. Fixing them is a separate task; the split is ready for
  measurement the moment the gate is green.

## Reproduce

```
# two-card parity (cross-card numerics, not a throughput row)
scripts/qwen4_two_card_parity.sh build-release

# profile (experts split / join)
TINYCODER_GPUS=2 TINYCODER_SPEC=0 TINYCODER_QWEN4_GPU_PROF=1 \
  build-release/benchmarks/tinycoder_bench --model <part1> --gpu \
  --prompt-text "..." --n-gen 8 --reps 1 --threads 36
```
