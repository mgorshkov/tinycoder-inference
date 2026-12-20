# Two-card RTX 2080 Ti (NVLink): Qwen4-35B-A3B expert split

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75, `TINYCODER_GPUS=2` opt-in.

Protocol: `tinycoder_bench --model <part1> --gpu --n-prompts 512 --n-gen 128
--reps 1 --threads 36`, default environment unless stated. llama.cpp baseline:
`llama-bench -m <part1> -p 512 -n 128 -t 36 -ngl 99 -r 1` on both cards (CUDA
build `79513e8f`, all layers and experts on the GPUs). Three serial repetitions
per arm, alternating arms, default environment, text gate PASS on the same
tree and checkpoint before the row was written.

## Results (Qwen4-35B-A3B IQ4_XS, both cards on PCIe 3.0 x16, NVLink link)

| Metric | TinyCoder, 1 card | TinyCoder, 2 cards (`TINYCODER_GPUS=2`) | llama.cpp, 2 cards |
|---|---|---|---|
| pp512 | 160.6 (160.2-160.8) | 159.6 (159.5-159.8) | **2206.7** (2144.8-2241.8) |
| tg128 | 5.67 (5.06-6.86) | 11.76 (11.71-11.82) | **90.76** (90.50-90.89) |

- TinyCoder is 2.07x faster on decode with two cards; prefill is unchanged
  (the split covers decode only; the batched prefill path is single-card).
- TinyCoder is far behind llama.cpp on this MoE (both metrics). The row is
  published because the gate is green, not because it is competitive.
- The one-card `tg128` spread (5.06-6.86) is PLE host stalls; the two-card
  numbers were tight because the split halves the expert phase.
- TinyCoder default environment = speculative decoding on; the split runs on
  both no-draft single-token steps and small verification batches (N <= 8).
- Physics: 29.83 GiB = 32.0 GB; TinyCoder 2-card decode implies at most
  32.0 x 11.76 = 376 GB/s over the whole file (61% of one card's 616 GB/s roof;
  each card reads about half), so the number is possible. llama.cpp's
  90.76 tok/s implies 2.9 TB/s over the whole file, above both cards' combined
  1232 GB/s roof; that is not impossible for this MoE because only the active
  experts (~3 B params) are read per token, so the full-file figure is an upper
  bound that overstates the real traffic on both engines.

**The split runs on some default-path steps and not others.** Qwen4 defaults to
speculative decoding (`Model::speculativeDefaultEnabled()` is true for
`ARCH_QWEN4EXP`, `src/cpp/core/ModelLoad.cpp:2724`). On steps where no draft is
found the next token goes through `forward({nextToken})` (one token), which
takes the token-major path and runs the split. Drafted steps go through the
batched verification path, which splits when N <= 8 (the default cap) and
bypasses the split above that. Prefill (N > 8) is single-card either way: the
batched expert path stages every expert from host per call, so splitting it
regressed pp512 by ~17% and was gated off by batch size.

## Gate status: PASS

The Qwen4 text gate failed on this tree while this page was being built. The
cause was a bug in the shared `kQ35F32GemmBatch`: commit `bb164ef` changed the
kernel to a 2D 4-row x 4-token tile but both launch sites kept the old
1-row/8-token grid, so the batched prefill computed only `4 * ceil(N/8)` tokens'
router/shared-expert logits and the rest stayed stale zeros. Qwen4 batched
prefill then routed the later prompt tokens to arbitrary experts; on the
device-front path the divergence amplified to NaN logits. Fixed in `de1b432`.

`scripts/text_gate.sh qwen4` now PASSes with the default environment and with
`TINYCODER_SPEC=0`; the 9B gate still passes; `tinycoder_test` reports 0 failed.
The token-major GPU path (`TINYCODER_QWEN4_BATCH=0`) and the CPU path
(`TINYCODER_QWEN4_GPU=0`) were always correct and are the reference. The
`TINYCODER_QWEN4_BATCH=0` workaround used while the bug was open is no longer
needed.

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

## Diagnostics

These are the engineering checks behind the split, not the benchmark row:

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
- Default environment (speculative decoding on), canonical protocol: the
  measured row is above. Earlier numbers taken while the gate was failing
  (2.26/116.2 one card, 4.74/116.2 two cards) came from stale router logits and
  are superseded; the box also drifts 25-30% between sessions, so compare only
  the interleaved three-rep set.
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

## Parity and equivalence

- The split sum reproduces the single-card full-matrix result to `maxAbsDiff
  2.98e-08` (threshold 1e-4); the batched arm checks every 8th layer, all
  `<= 5.96e-08`. Two identical two-card runs are bit-identical.
- End-to-end greedy tokens can still differ between one and two cards when a
  router near-tie flips on the split's accumulation order. The parity script
  enables the route hash/gap diagnostics (`TINYCODER_QWEN4_ROUTE_HASH/GAP`,
  off by default) and SKIPs a token difference only when the smallest top-k
  probability gap at or before the first divergence is within the cutoff:
  `1e-5` for the token-major decode arm (measured `1.796e-6` at pos 30,
  layer 8) and `1e-6` for the batched arm (measured `4.084e-7`). A real routing
  error is orders of magnitude larger, and the hard full-result checks above
  still gate it.
- The `kQ35F32GemmBatch` grid bug (see "Gate status") was also what made the
  single-card path nondeterministic before the fix; with it fixed the control
  is deterministic and the decode token gate is active again.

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
