# Qwen4-35B-A3B low-budget expert cache: per-slice entries and a packed fused decode

**Date**: 2026-12-25
**Target**: the 8 GB RTX 3070 (3 GiB adaptive cache) and the 11 GB single-card
2080 Ti (7 GiB cache). The 22 GB cards keep whole-expert caching, so the
two-card rows and the 3090 path are unchanged.

## Problem

The Qwen4 GPU decode has two expert paths. The fast one (`qwen4MoeDecode`)
needs a layer's whole gate/up/down expert matrices resident and runs gate+up
(with the 4-rows-per-warp IQ4_XS kernel), SwiGLU, down and the weighted sum on
the device. When a whole matrix does not fit it falls back to host-orchestrated
`gemvGathered` calls, which synchronise once per matrix and compute the
SwiGLU/accumulation on the host.

On a low-budget card the cache filled with dense matrices and the first
layers' whole expert matrices during the first decoded layers. A probe of the
forced 3072 MiB run on a 22 GB 2080 Ti showed `streamCacheBytes_` at
3071/3072 MiB with 468 entries and **0 of the 24 selected slices resident** on
the sampled decoded tokens (one sample had 3). The decode then re-streamed
almost every selected expert slice through the slow path.

The reporter's RTX 3070 run at `dd5f9c1` (adaptive 3072 MiB) measured
pp512 418.7 / tg128 10.39 against llama.cpp's 685.69 / 41.07. That row is
recorded in `benchmarks/gpu/BENCHMARKS-3070.md`.

## Change

1. `include/gpu/Qwen4Budget.hpp`: `qwen4CacheWholeExpertMatrices(budget)`
   selects per-slice expert entries when the cache budget is below 12 GiB.
   That is the 3 GiB and 7 GiB bands; the ~16 GiB budget of a 22 GB card and
   the 24 GB card keep whole matrices. `TINYCODER_QWEN4_FULL_EXPS=0/1`
   overrides the decision for an A/B.
2. `GPUComputeQwen4Decode.cu`: the low-budget decode evicts the prefill's
   whole-expert entries once (after a device sync) and uses per-slice cache
   entries. `qwen4MoeDecode` packs the K selected slices for gate/up/down into
   a contiguous scratch buffer, filled from the per-slice cache where
   resident and from pinned host memory where not, and runs the same fused
   kernels with identity rank ids. This removes the `gemvGathered` fallback
   from the token path while keeping the fused arithmetic.
3. The full-matrix allocation in `qwen4MoeDecode` is all-or-nothing: a layer
   no longer allocates gate+up when the down matrix does not fit. Those
   partial entries could never be consumed and took budget from the slices.
4. `StreamCacheEntry::wholeExpert` marks a whole expert matrix so the
   low-budget decode can evict only those entries; dense matrices and
   per-slice entries are left alone. Prefill (`qwen4MoeGrouped` and
   `qwen4MoeGroupedExact`) still caches whole matrices for its layer-major
   grouped GEMMs; the decode evicts them when it starts. `gemvGathered` and
   `qwen4MoeExpert` also stop allocating whole experts on the low-budget
   policy.
5. `tools/qwen4_gpu_gemv_parity.cpp --moe-decode-parity` compares the
   whole-matrix and packed paths on the real `blk.0` expert tensors.
6. `ModelForwardQwen4BatchLayers.hpp` skips prompt-graph capture when
   `qwen4WholeExpertCacheEnabled()` is false, so a graph cannot freeze whole
   expert pointers that the first low-budget decode evicts. The token graph
   was already disabled when not all expert slices are resident.

## Measurements

All numbers below are on the box's two **22 GB RTX 2080 Ti** cards, with the
cache forced to the target budget and the canonical protocol
`--n-prompts 512 --n-gen 128 --threads 36 --gpu --reps 1`, three runs each.
They are **not** RTX 3070 measurements; they are the forced-budget proxy that
showed the policy, and the 3070 row still needs a session on the reporter's
card.

| Forced cache | `TINYCODER_QWEN4_FULL_EXPS` | pp512 (mean ± spread) | tg128 (mean ± spread) |
|---|---|---|---|
| 3072 MiB | 1 (whole experts) | 303.3 ± 0.7 | 3.78 ± 0.16 |
| 3072 MiB | 0 (per-slice) | 301.3 ± 0.7 | **8.75 ± 0.97** |
| 7168 MiB | 1 (whole experts) | 301.5 ± 0.7 | 7.46 ± 0.04 |
| 7168 MiB | 0 (per-slice) | 300.0 ± 0.3 | **25.78 ± 0.50** |

The 3072 and 7168 MiB prefill means differ by 0.7% and 0.5%; decode is 2.3x
and 3.5x faster with per-slice entries. The decode improvement is the accepted
side of the trade-off.

The forced-3072 A/B is the 3070-shaped one: the 22 GB card's own adaptive
budget is 15,857 MiB, so an unforced run stays on the whole-expert path.

### Correctness

- `CUDA_VISIBLE_DEVICES=1 TINYCODER_QWEN4_GPU_CACHE_MB=3072
  TEST_BIN=./build-release/unit_tests/tinycoder_test ./scripts/text_gate.sh
  <Qwen4 part 1>`: **PASS** (answers "Paris"), exercising the packed
  per-slice path. The default-budget gate on the same tree also passes.
- `./build-release/qwen4_gpu_gemv_parity <part 1> --moe-decode-parity`:
  **PASS**, packed vs full `maxAbsDiff=0.000e+00` on
  `blk.0.ffn_gate_exps`/`up`/`down`; the second packed call exercises the
  per-slice cache hits. The run reported `evicted 3 whole matrices (416 MiB)`.
- `./build-release/unit_tests/tinycoder_test --gtest_filter='Qwen4BudgetPolicy.*'`:
  9/9 passed, including the new `LowBudgetUsesPerSliceExpertCache`.
- `./scripts/qwen4_two_card_parity.sh build-release`: PASS; the 22 GB cards
  stay in the whole-expert band, so the two-card path is unchanged.

The clean Release build was warning-free (0 warnings/errors), and the unit
suite reported 208 tests, 177 passed, 31 skipped, 0 failed.

## Rejected / not done

- Keeping whole expert matrices during prefill and paying them back by
  eviction later is the shipped sequence; an earlier 8-token diagnostic that
  disabled whole matrices for prefill as well read prefill 279.2 against
  301.6 at 3072 MiB, so the decode seam is the one that evicts, not the
  prefill.
- A fixed 4 GiB threshold would put the 7 GiB 2080 Ti row back on the
  whole-expert path; the 12 GiB boundary separates the tested low bands from
  the 22 GB cards whose half expert set fits.
- No RTX 3070 number is claimed. The row in `BENCHMARKS-3070.md` remains the
  `dd5f9c1` reporter figure and needs a fresh run on that card.

## Files

- `include/gpu/Qwen4Budget.hpp`
- `include/GPUCompute.hpp`
- `src/cpp/core/cuda/forward/GPUComputeQwen4Decode.cu`
- `src/cpp/core/cuda/forward/GPUComputeStream.cu`
- `src/cpp/core/cuda/forward/GPUComputeQwen4MoeExact.cu`
- `src/cpp/core/ModelForwardQwen4BatchLayers.hpp`
- `include/GPUComputeQwen4.hpp`
- `tools/qwen4_gpu_gemv_parity.cpp`
- `unit_tests/BudgetPolicyTest.cpp`
- `unit_tests/DFlashGpuTest.cpp` (cross-architecture tanh tolerance)
- `scripts/qwen4_low_budget_cache_gate.sh` (policy tests, parity, 3072 MiB gate)
- `scripts/qwen4_low_budget_cache_ab.sh` (the forced-budget A/B table)
- `benchmarks/gpu/BENCHMARKS-3070.md` (provenance note and 1.1.0 update)
- `benchmarks/gpu/BENCHMARKS-2080TI.md` (provenance note)
- `ENVIRONMENT.md` (the `TINYCODER_QWEN4_FULL_EXPS` knob and headroom cap)

## 2026-12-28 RTX 3070 reporter follow-up (1.1.0)

The reporter reran the 3070 on the released `1.1.0` tree, same command
(`--n-prompts 512 --n-gen 128 --threads 16 --gpu`, reps 5):

- adaptive 3072 MiB, per-slice default: pp512 625–630 (first run 564), tg128
  15.68 / 17.84 / 15.99 (mean 16.50, half-range 1.08).
- `TINYCODER_QWEN4_FULL_EXPS=1` (whole-expert path on the same tree): pp512
  623.4, tg128 10.61 ± 0.10. Decode ×1.6 with prefill flat.
- text gate PASS; `scripts/qwen4_low_budget_cache_gate.sh` PASS (policy 9/9,
  packed-vs-full parity 0.0, 3072 MiB gate PASS); `CACHE=7168` still refused
  cleanly with exit 1.
- **Regression found:** `CACHE=4000` now failed with
  `fused moe decode unavailable: launch: out of memory`, forward refused, exit
  1. It worked on `dd5f9c1` because the whole-expert path did not fill the
  requested budget; the per-slice cache did, leaving only about 240 MiB on the
  7858 MiB card.
- The `1.1.0` build had 0 warnings, but CTest was red on
  `DFlashKernelTest.TopK16Ties` only (a ~4.5e-6 unary difference, unrelated to
  Qwen4).

### Headroom cap (fix for CACHE=4000)

`qwen4SliceCacheHasRoom()` now checks `cudaMemGetInfo` before a new per-slice
cache entry. It stops adding entries once allocating another slice would take
free device memory below `qwen4SliceCacheHeadroomBytes` (1 GiB, the same
headroom the budget warning uses), and logs once:

```
[qwen4] slice cache capped at <used> MiB of <budget> MiB budget:
keeping 1024 MiB device headroom
```

The adaptive 3072 MiB path ends above that headroom, so its decode fill is
unchanged. Explicit 4000 MiB (8 GB cards) and the 7168 MiB band on 11 GB cards
now stop at the headroom instead of running the device out of memory. The exact
8 GB failure was not reproducible on this box's 22 GB cards; the guard is
placed at the failure point the reporter identified, and the 3070 needs a retest
of `CACHE=4000` on the next reporter run.

### DFlash tolerance

`DFlashKernelTest.TopK16Ties` keeps the exact top-k id and tie-order checks but
compares the transformed unary value with `EXPECT_NEAR(..., 1e-5f)` instead of
`EXPECT_FLOAT_EQ`. The device uses `tanhf`; the host reference uses `std::tanh`,
and sm_86's device result differed by about 4.5e-6. The test passes on the
sm_75 box and the tolerance covers the reported sm_86 value; the Qwen4 work does
not touch the DFlash path.
