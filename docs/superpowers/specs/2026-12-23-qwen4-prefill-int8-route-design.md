# Qwen4 two-card prefill: tensor-core small Q8_0 projections and the route stage

2026-12-23. Draft for approval. The user chose R-A for the route half (audit
the route stage; Part 1 first) and the two-card 2080Ti row scope (gate).
Current branch `qwen4-compact-moe`, feature commit `dd52ae9`, local, no push.

Reviewer check (2026-12-23): the batch route is already on the device and the
245 ms route timer includes the device-router synchronization; the design was
corrected below.  The user's decisions: R-A (audit the route stage, Part 1
first; build the remaining host route only if the audit shows it is material,
otherwise make the front/GDN the next prefill lever) and the two-card 2080Ti
row scope (gate; leave the single-card 2080Ti and 3090 Qwen4 rows untouched).

## Intent and why

The Qwen4 2x2080Ti rows are currently 410.4/29.20 (default) and 411.5/33.23
(legacy) against llama.cpp 2,321.5/91.0 and 2,348.9/90.8.  The user picked
**the prefill tensor-core unblock plus the route stage** as the next lever
after considering the decode dense front / tensor-parallel front and native
MTP.  The prefill is the long pole (5.7x against 3.1x for decode), and two
concrete findings explain a large part of it:

1. The prefill runs 60 Q8_0 64-row projections through the integer fallback
   every time:

   ```
   [int8] fallback: rows is not a multiple of the 128-row tile
   (type=8 k=2048 n=64 m=512)
   [int8] 60 int8-GEMM call(s) fell back to the integer kernel
   ```

   The Qwen4 recurrent `ssm_beta_alpha` tensor is Q8_0 with
   `2 * ssmTimeStepRank = 64` rows.  The token decode path serves the same
   small GDN maps from `int8Gemv`; the prefill path goes through `int8Gemm`
   and is refused by the 128-row contract.  The synthetic int8 tensor path
   reaches about 16.5 TFLOPS on one 2080 Ti; the real prefill is about 2.5.
2. The prefill `route` stage takes 245 ms.  The batch path already runs the
   router logits, softmax and top-k on the device (`gpu::qwen4MoeRouter`);
   only the selected ids/weights download and the host CSR remain.  The
   `bgMsRoute` timer includes the device router's `cudaStreamSynchronize` and
   the queued front/GDN work, so the 245 ms is mostly GPU wait, not host
   softmax; the earlier Qwen4 design recorded the route timer moving
   141.9 -> 253.9 ms when GDN work moved to the device, and the device-router
   commit measured pp512 293.9 -> 296.9 (no row gain).  The remaining host CSR
   is small.  The route-stage audit and re-scope are pending the user's
   decision.

This design covers that chosen lever.  It is not the whole llama gap: the
decode dense front, the shared/expert GEMMs beyond the fallback, and native
MTP remain separate levers.

## Goals

1. Remove the 60 per-prefill Q8_0 64-row integer fallbacks without changing
   the int8 GEMM's accepted-shape contract for the K-quant shapes; use the
   existing Q8_0 tensor-core arithmetic and check it against the Q8_0 parity
   floor and the old GEMV fallback.
2. Audit the route stage to separate the device-router sync/queued GPU wait
   from the host CSR/ids/weights readback; only remove host route work if the
   audit shows it is material; if the wait is the front/GDN, re-scope the next
   prefill lever to that.
3. Publish the affected default and legacy rows only if the gates and the
   benchmark acceptance rule allow it.
4. Gate the Qwen4-specific work to the two-card layer-split and expert-split
   paths; leave the single-card 2080Ti and 3090 Qwen4 rows untouched.
4. Keep the Qwen4 text gates, two-card parity, int8 probes/parity, CPU suite and
   warning-free build green throughout.

## Non-goals

- The decode dense-front fusion/tensor-parallel front (the plan's Stage 2) and
  native MTP.  They are the next decode levers and are not designed here.
- Closing the llama gap in this change; the prefill and decode gaps need a
  sequence.
- Changing the model mathematics, the token GEMV path, the expert routing
  policy or the layer/expert split policy.
- Changing the int8 GEMM contract for Q6_K/Q4_K rows that are not whole
  128-row tiles.
- Adding new benchmark rows or changing how the published rows are measured.

## Constraints and facts

- The Qwen4 recurrent `ssm_beta_alpha` is Q8_0 with `2 *
  ssmTimeStepRank = 64` rows (`ModelLoad.cpp` checks the shape).  The prefill
  calls it 60 times; the decode uses `int8Gemv` for the same small GDN maps.
- `int8Gemm` refuses `(rows & 127) != 0` because the dense stream-k kernels
  have no partial-row clamp and would read/write past the 128-row tile
  (`GemmDispatch.cu`).  `tools/int8_gemm_shape_probe` pins n=48/127/129 as
  refused and n=128 as verified; `tools/int8_gemm_parity` pins the Q8_0
  accuracy.
- Row scope (user decision): the Qwen4-specific change is gated to the
  two-card layer-split and expert-split paths.  The single-card 2080Ti and
  3090 Qwen4 rows share the prefill and route code and are deliberately not
  changed; they are not part of this verification matrix.
- The batch prefill and speculative-verification route default to the device
  `qwen4MoeRouter` (logits/softmax/top-k on the device, ids/weights downloaded
  for the host CSR).  The host fallback (`routerLogitsAll` with host
  `exp`/`partial_sort`) is a control and is not bit-identical to the device
  path; the current batch default is the routing reference.  The token path has
  its own device router.
- `bgMsRoute` covers the router call through the CSR `items`
  (`ModelForwardQwen4BatchLayers.hpp`) and includes the device router's
  `cudaStreamSynchronize`; it therefore includes queued front/GDN work.  Splitting
  the timer is the first Part 2 task.
- Gates: Qwen4 default and legacy text gates, `scripts/qwen4_two_card_parity.sh`,
  `int8_gemm_parity`, `int8_gemm_shape_probe` (9 verified, 0 failed), the CPU
  suite, the clean all-target warning-free build, canonical three-run
  benchmarking with spreads, and the repository's acceptance rule that no
  published row may get slower.
- Repository rules: one-line feature commit (amended while unreleased), no
  push, English comments, canonical headers, source files at most 2,000 lines.

## Approaches

The top-level brainstorm offered:

- **A. Prefill tensor-core unblock + route** (chosen): attacks the 5.7x
  prefill gap; the 60 fallbacks and the 245 ms route are the strongest hard
  findings.
- B. Decode dense-front fusion / tensor-parallel front: attacks the 3.1x
  decode gap; the prefill stays.
- C. Native MTP: a decode multiplier; the MTP parity arm is still red and the
  prefill stays.

The user chose A.  Two independent parts sit inside it; Part 1 is
self-contained and goes first, Part 2 follows its profile.

### Part 1: small Q8_0 projections

- **T1 (chosen): Qwen4-specific padded Q8_0 weight and output for the prefill
  GDN.**  Keep an additional 128-row Q8_0 copy of each recurrent layer's
  `ssm_beta_alpha` (64 real rows plus 64 zero rows) next to the original
  64-row tensor.  The prefill grouped GDN calls `int8Gemm` with the padded
  weight and `rows=128`, writing a 128-row output; the GDN consumes rows
  0..63.  The token path keeps the original 64-row tensor and `int8Gemv`.
  The existing Q8_0 tensor-core kernel and the `rows % 128` contract stay
  unchanged; `int8_gemm_shape_probe` stays at 9 verified, and the Q8_0 parity
  is checked.  The cost is 2x compute on 60 tiny GEMMs, one 128-row output and
  about 8 MB of extra weight.
- **T2: central `int8Gemm` Q8_0 padding.**  More general, but it changes what
  `int8Gemm` accepts for Q8_0 and adds a probe/contract exception; rejected
  for this change.
- **T3: dedicated Q8_0 64-row kernel or per-row clamp.**  No 2x, but new kernel
  code and contract churn; the historical per-row clamp cost about 4% on the
  full prefill.  Rejected for this change.

### Part 2: route stage (re-scope pending the user)

The batch route is already on the device; the remaining host work is the
CSR/items build and the ids/weights readback.  The 245 ms route timer includes
the device router's stream synchronization and queued front/GDN work.

- **R-A (chosen): audit the route stage, then decide.**  Profile the sync
  wait against the host CSR/ids/weights.  Only if the host part is material,
  keep ids/weights device-resident and build the CSR on the device; if the
  wait is the queued front/GDN, record that and make the front/GDN the next
  prefill lever instead of spending this feature on the route.  The current
  batch default (device router) is the reference; the host fallback is a
  control.
- **R-B: deliver Part 1 only** and defer the route/front audit.
- **R-C: build device ids/CSR anyway**; likely small; not recommended.

R-A and the two-card gate are the user's decisions.  Part 1 is the deliverable
for this feature; the route audit is a measurement task that may find the next
lever (the front/GDN) rather than more route code.

The routing reference is the current batch default (device router), not the
host fallback.  The routing order, tie behaviour, ids/weights and route hashes
must match the current batch default; the host fallback remains the control.

## Verification and acceptance

- Part 1: the `[int8]` fallback line for `type=8 k=2048 n=64 m=512` disappears;
  `int8_gemm_parity` passes at the Q8_0 floor; a direct old-GEMV-vs-new
  comparison on the real `ssm_beta_alpha` passes at the existing 6e-3 guard
  (the old fallback is the per-token `int8Gemv`; Q8_0 has no integer-GEMM
  branch); `int8_gemm_shape_probe` still prints 9 verified, 0 failed; the
  default and legacy Qwen4 text gates and the two-card parity pass; the CPU
  suite has 0 failures; the clean Release build has no warnings; the canonical
  default and legacy rows are measured three times with spreads.  The benchmark
  file is updated only if the affected rows are not slower.  There is no
  bit-exactness claim against the old fallback.
- Part 2: the route profile is recorded before and after; the host CSR/readback
  is measured separately from the sync wait; the current batch default's route
  hashes/ids/weights match; the same gates and benchmark acceptance apply.
- Row scope: the implementation gates the Qwen4-specific prefill/route path to
  the two-card layer-split and expert-split paths.  The single-card 2080Ti and
  3090 Qwen4 rows keep the old fallback/route and are not re-measured or
  published in this change.
- The produced timings, including env-gated profile numbers, are labelled as
  such and recorded in the evidence ledger; only the canonical benchmark rows
  are published.

## What is left to the builder

- The exact prefill GDN call site, output buffer and device upload for the
  padded `ssm_beta_alpha`, the 60-call coverage, and the layer-lifetime memory;
  the token path must remain on the original tensor.
- The Q8_0 tensor path's fp64 parity and old-GEMV comparison gates; the
  measured fallback removal and prefill improvement.
- If R-A/R-C is chosen: the route profile method; the host CSR/readback split;
  the device ids/CSR kernels/arrays; the route-hash and near-tie parity; the
  compact-tile decision; the control arm and the speculative-verification
  decode path.
- The two-card gate at the Qwen4 prefill/route call site, so the single-card
  and 3090 Qwen4 rows retain the old path.
- The implementation plan and the feature commit: Part 1 first, then the route
  audit, one commit on the current branch amended as before, one-line message,
  no push; the design and plan documents go in the same commit.
- If the route audit shows the 245 ms is queued front/GDN work, the next
  prefill lever is the front/GDN, not the route.
- The remaining levers after this one: the decode dense front (the plan's
  Stage 2) and native MTP.  This design does not close the llama gap by
  itself.
