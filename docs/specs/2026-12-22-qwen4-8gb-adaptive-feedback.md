# Qwen4-35B-A3B on 8 GB cards: adaptive cache feedback

Reporter box: RTX 3070 8 GB desktop (sm_86, 46 SMs), AMD Ryzen 9 5950X
(16C/32T, 16 threads used), driver 620.73.04 (CUDA 13.5), toolkit 13.1.115.
`cudaMemGetInfo` reports total = 7,858 MiB (7.675 GiB).

## Reporter measurements (RTX 3070, `--n-prompts 512 --n-gen 128 --threads 16 --gpu`)

| Cache setting | pp512 | tg128 | Resident |
|---|---|---|---|
| adaptive (old threshold) | 411.3 | 9.34 ± 0.09 | 6,166 MiB |
| `CACHE=4000` | 406.4 | 8.66 ± 0.97 | 7,021 MiB |
| `CACHE=4000` repeat | 393.1 | 8.80 ± 0.76 (7.4..10.1) | — |
| `CACHE=3072` | 397.1 | 9.14 ± 0.29 | 6,143 MiB |
| `CACHE=7168` | OOM, then old SIGSEGV | — | — |

The old adaptive threshold compared against 8 GiB (`8 * 1024^3`), which real
8 GB cards never reach in `cudaMemGetInfo`: the 3070 reports 7,858 MiB and the
5060 reports 8,151 MiB. Both therefore fell through to the old 3 GiB branch by
accident on the 3070 (the 5060 header previously listed 8,151 MiB too). The
reporter also confirmed that the earlier 353.8 / 9.66 figures in
`benchmarks/gpu/BENCHMARKS-5060.md` were taken on this same RTX 3070, not on a
5060. That row has been moved to `benchmarks/gpu/BENCHMARKS-3070.md`; the 5060
page keeps only its own sm_120 session.

The reporter's text gate equivalent (`AnswersQuestion/1` and
`AnswersLongPrompt` with `TINYCODER_MODEL_PATH`) passed and answered "Paris".
`./scripts/text_gate.sh` itself exited 2 on that box because its hardcoded
`/data/models` paths were all missing; the script now accepts a local
checkpoint path (or `TINYCODER_MODEL_PATH`) and returns exit 1, not 2, for
selected rows whose files are missing.

## Changes

- `include/gpu/Qwen4Budget.hpp`: the 8 GB band starts at 7,680 MiB (7.5 GiB)
  and selects **3 GiB** (not 4 GiB). Below 7.5 GiB selects 2 GiB. The 10+ GiB
  reference band is unchanged (7 GiB).
- `include/gpu/Qwen4Budget.hpp` / `unit_tests/BudgetPolicyTest.cpp`: tests pin
  the real 7,858 MiB and 8,151 MiB totals, the 7,680/7,679 boundary and the
  constrained bands.
- `GPUComputeStream.cu`: logs the actual selected budget in MiB, with total and
  free VRAM; an explicit override that leaves under 1 GiB for activations
  prints the default it should use and the forward is refused cleanly.
- `benchmarks/BenchMain.cpp`: a decode forward refusal (empty logits after a
  GPU OOM) is reported and fails the row; it no longer dereferences the empty
  array inside `argmaxTop` and dies with SIGSEGV after "forward refused".
- `ModelForwardQwen4TokenGraph.hpp`: when the cache cannot hold a layer's
  expert slices, graph mode says so once and runs eager layers instead of
  printing a generic "capture failed" every run.
- `ModelForwardQwen4.cpp` / `GPUComputeStream.cu`: the budget log moved to
  first GPU use so it prints "7168 MiB (adaptive; total ... MiB, free ... MiB)"
  rather than the literal word "adaptive".
- `ModelConfig.hpp`: `Qwen4-35B-A3B` is in the known-name list, removing the
  harmless load warning.
- `scripts/text_gate.sh`: local checkpoint path / `TINYCODER_MODEL_PATH`
  support; missing selected rows fail instead of reporting "no checkpoint
  matched".
- `scripts/qwen4_3070_test.sh`: Test 3 (`CACHE=7168`) records a clean refusal
  and continues to the text gate instead of aborting under `set -e`.
- `GPUComputeQwen4Decode.cu`: streamed IQ4_XS expert slices use the
  4-rows-per-warp `kQwen4ExpertRowsQ8K4W` kernel in the per-slice cache,
  mixed cache/scratch and all-scratch layouts, not only the all-scratch one.
  `TINYCODER_QWEN4_IQ4XS_4W=0` restores the old generic per-slice kernel.

## Verification

- `./build-q4/unit_tests/tinycoder_test --gtest_filter='Qwen4BudgetPolicy.*'`:
  8/8 passed; CTest 1/1 passed.
- `tools/qwen4_gpu_gemv_parity <part-1.gguf>` on the 2080 Ti reference box:
  14 verified, 0 failed, 0 gaps. The gathered checks exercise IQ4_XS with cache
  budgets 0 (all scratch), 3 MiB (mixed), 5 MiB (per-slice cache) and 160 MiB
  (resident fast path): every layout has `hostDiff=0.000e+00` against the
  per-slice generic kernel and `relRMS` ≈ 3.2e-3 against the fp64 reference.
- Local text gate on the Qwen4 checkpoint (`TINYCODER_MODEL_PATH=...`) passed:
  answers "Paris".
- OOM probe (`TINYCODER_QWEN4_GPU_CACHE_MB=12500` on the 11 GB 2080 Ti)
  reproduced the reporter's failure chain (`gemvGathered` / `qwen4HcMixBatchDev`
  out of memory, "forward refused") and exited **1** with the decode-refusal
  message, not SIGSEGV.
- Adaptive log on the 2080 Ti: `Cache budget: 7168 MiB (adaptive; total 10820
  MiB, free 8612 MiB)`; token graph prints the explicit "disabled: layer 2
  expert slices are not all resident ... using eager layers" once.

## Follow-up (2026-12-25)

The low-budget expert cache was changed again: below a 12 GiB cache budget the
whole-expert matrices are replaced by per-slice entries and the token decode
packs the K selected slices into a contiguous scratch buffer to run the fused
kernels. Prefill keeps whole matrices and the first decode evicts them. The
forced-budget A/B, correctness gates and files are in
[2026-12-25-qwen4-low-budget-slice-cache.md](2026-12-25-qwen4-low-budget-slice-cache.md).
The RTX 3070 row is still the `dd5f9c1` reporter measurement; it has not been
remeasured on the new tree.
