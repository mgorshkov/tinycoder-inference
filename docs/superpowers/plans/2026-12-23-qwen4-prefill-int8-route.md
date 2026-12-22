# Qwen4 Prefill Q8_0 Fallback and Route Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the two-card Qwen4 prefill use the existing Q8_0 int8 tensor-core path for the 64-row `ssm_beta_alpha` projections, and audit the route stage with the current device router as the reference.

**Architecture:** Add a 128-row Q8_0 padded copy of each recurrent `ssm_beta_alpha` (64 real + 64 zero rows) and a two-card-gated prefill helper that calls the existing batched GEMM with rows=128 and reads the first 64 outputs; the token path stays on the original 64-row tensor. Move the route block into its own header and add split timers for the audit; do not add route code unless the audit shows the host CSR/readback is material.

**Tech Stack:** C++20, CUDA 12.4/sm_75, CMake, the repository's probes and bash gates.

**Spec:** `docs/superpowers/specs/2026-12-23-qwen4-prefill-int8-route-design.md`

## Global Constraints

- Two-card gate: the new prefill path runs only when `peerReady && peerCards == 2u`; the single-card 2080Ti and 3090 Qwen4 rows keep the old fallback/route and are not re-measured or published in this change; 3+ cards are excluded.
- The existing Q8_0 int8 kernel, the `rows % 128` contract and `int8_gemm_shape_probe` (9 verified, 0 failed) stay unchanged.
- There is no bit-exactness claim against the old fallback; the old path is the per-token `int8Gemv`. Acceptance is the Q8_0 tensor path's fp64 parity floor plus a direct old-GEMV-vs-new comparison at the existing 6e-3 guard, the text gates and the two-card parity.
- The token decode path keeps the original 64-row `qwen4SsmBetaAlpha` and `int8Gemv`; the padded copy is prefill-only.
- The routing reference is the current batch default (device `qwen4MoeRouter`), not the host fallback; the host fallback is the control. The route audit is a measurement first; only build remaining host route work if the host CSR/readback is material, otherwise the next prefill lever is the front/GDN.
- Verification: two-card default and legacy Qwen4 text gates, `scripts/qwen4_two_card_parity.sh`, `int8_gemm_parity`, `int8_gemm_shape_probe`, `git status` clean, CPU suite, clean all-target warning-free build, canonical three-run default/legacy rows with spreads, benchmark file only if the affected rows are not slower.
- One-line feature commit, amended to the branch's single commit, no push; no WIP commits. The design and plan documents go in the same commit. New files carry the canonical header; comments are English; source files stay at or below 2,000 lines.

## Review Focus

- The padded weight's rows 64-127 and the 128-row output: the host loop must read the first 64 values of each token at stride `4 * nVHeads`, and the token path must still use the original tensor. Covered by the new Q8_0 parity check, the text gates and the two-card parity.
- The two-card gate must not change the single-card 2080Ti or 3090 Qwen4 rows, and must include both two-card modes (layer split and legacy expert split). Covered by the gate code and the no-fallback script on both two-card arms.
- The Q8_0 old-GEMV-vs-new-tensor comparison must stay inside the 6e-3 guard on the real `ssm_beta_alpha`; the text gates can pass while the tensor arithmetic shifts. Covered by the `qwen4_gpu_gemv_parity` check.
- The route timer includes the device-router `cudaStreamSynchronize` and queued front/GDN work, so the audit must measure the host CSR/readback separately before deciding. Covered by the `TINYCODER_QWEN4_ROUTE_SPLIT` run.
- The benchmark and acceptance are for the two-card rows only; an env-gated profile number is not a published row. Covered by the final three-run measurement and the benchmark-file check.

---

### Task 1: Padded Q8_0 `ssm_beta_alpha` prefill path

**Files:**
- Create: `src/cpp/core/Qwen4BetaAlphaPad.hpp`
- Create: `src/cpp/core/ModelForwardQwen4BatchBetaAlpha.hpp`
- Create: `scripts/qwen4_q8_fallback_gate.sh`
- Modify: `include/Model.hpp:465` (add `qwen4SsmBetaAlphaPad` after `qwen4SsmBetaAlpha`)
- Modify: `src/cpp/core/ModelLoad.cpp` (include and build the pad after the `qwen4SsmBetaAlpha` load at ~1932)
- Modify: `src/cpp/core/ModelForwardQwen4Batch.hpp:131` (add `betaAlphaPadAll`)
- Modify: `src/cpp/core/ModelForwardQwen4BatchLayers.hpp` (GDN beta/alpha blocks at ~385-410 and ~480-560)
- Modify: `tools/qwen4_gpu_gemv_parity.cpp` (add the padded Q8_0 check)
- Test: `scripts/qwen4_q8_fallback_gate.sh`, `tools/qwen4_gpu_gemv_parity.cpp`

**Interfaces:**
- `QuantizedMatrix qwen4BuildBetaAlphaPad(const QuantizedMatrix &src, uint32_t paddedRows);` in `Qwen4BetaAlphaPad.hpp`: copies the real rows, resizes the data to `paddedRows` rows with zero bytes, and sets `pad.rows = paddedRows`.
- `QuantizedMatrix qwen4SsmBetaAlphaPad;` on the Qwen4 layer: Q8_0, 128 rows, 2048 cols.
- `std::vector<float> betaAlphaPadAll(N * 4 * nVHeads, 0.0f);` in the batch: the 128-row output (`4 * nVHeads == 128`).
- The two GDN prefill blocks call a `bmmDev` with the padded weight and `betaAlphaPadAll` when `peerReady && peerCards == 2u`, and read `betaAlphaRow(ti) = betaAlphaPadAll.data() + ti * 4 * nVHeads`; otherwise they keep the original weight, `betaAlphaAll`, and `ti * 2 * nVHeads`.
- The token path in `ModelForwardQwen4.cpp` keeps the original `qwen4SsmBetaAlpha`.

- [ ] **Step 1: Write the failing no-fallback script and run it.**

Create `scripts/qwen4_q8_fallback_gate.sh` with the canonical header, using the Qwen4 model and the two-card default:

```bash
#!/usr/bin/env bash
# Qwen4 two-card prefill must not fall back to the integer kernel for the
# 64-row Q8_0 ssm_beta_alpha projection.  This is a log check, not a
# comparable benchmark (the short --n-gen value is diagnostic only).
set -euo pipefail
MODEL="${TINYCODER_QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
run_arm() {
    local name="$1"; shift
    local log
    log="$(mktemp)"
    env "$@" ./build-release/benchmarks/tinycoder_bench --model "$MODEL" --gpu \
        --n-prompts 512 --n-gen 8 --reps 1 --threads 36 >"$log" 2>&1
    if grep -q 'rows is not a multiple of the 128-row tile (type=8 k=2048 n=64 m=512)' "$log"; then
        echo "FAIL: $name two-card prefill still falls back for ssm_beta_alpha" >&2
        rm -f "$log"
        exit 1
    fi
    rm -f "$log"
    echo "PASS: $name no ssm_beta_alpha Q8_0 fallback"
}
run_arm default
run_arm legacy TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0
```

Run it. Expected: FAIL on the default arm with the fallback line (the current tree prints 60 fallback calls); both arms must pass after Task 1.

- [ ] **Step 2: Add the pad builder, field and load.**

Create `Qwen4BetaAlphaPad.hpp` with the canonical header and an inline builder:

```cpp
#include <cstring>
#include "Model.hpp"
inline tinycoder::QuantizedMatrix qwen4BuildBetaAlphaPad(
        const tinycoder::QuantizedMatrix &src, uint32_t paddedRows) {
    auto pad = src;
    const uint32_t bs = ggmlBlockSize(src.type);
    const uint32_t ts = ggmlTypeSize(src.type);
    const uint64_t bpr = (static_cast<uint64_t>(src.cols) + bs - 1u) / bs;
    const uint64_t rowBytes = bpr * ts;
    const size_t oldBytes = static_cast<size_t>(src.rows) * rowBytes;
    pad.rows = paddedRows;
    pad.data.resize(static_cast<size_t>(paddedRows) * rowBytes, 0);
    std::memcpy(pad.data.data(), src.data.data(), oldBytes);
    return pad;
}
```

Add `QuantizedMatrix qwen4SsmBetaAlphaPad;` after `qwen4SsmBetaAlpha` in `include/Model.hpp`. In `ModelLoad.cpp`, include `Qwen4BetaAlphaPad.hpp` and after the `qwen4SsmBetaAlpha` load add:

```cpp
layers_[i].qwen4SsmBetaAlphaPad =
        qwen4BuildBetaAlphaPad(layers_[i].qwen4SsmBetaAlpha, 128u);
```

The model load already exceeds 2,000 lines; add only this call and the include, not new logic.

- [ ] **Step 3: Add the two-card prefill helper and the 128-row output buffer.**

Add `betaAlphaPadAll` next to `betaAlphaAll` in `ModelForwardQwen4Batch.hpp`. Create `ModelForwardQwen4BatchBetaAlpha.hpp` as an include-time block defining two lambdas in the layer loop (after `peerReady`, `peerCards`, `bmmDev`, `betaAlphaAll`, `betaAlphaPadAll`, `betaAll`, `gateVAll` are visible):

```cpp
auto qwen4PrefillBetaAlpha = [&]() -> bool {
    if (peerReady && peerCards == 2u) {
        return bmmDev(w.qwen4SsmBetaAlphaPad, mixAll.data(), mixDevPtr,
                      betaAlphaPadAll.data(), nTok, gerr);
    }
    return bmmDev(w.qwen4SsmBetaAlpha, mixAll.data(), mixDevPtr,
                  betaAlphaAll.data(), nTok, gerr);
};
auto qwen4BetaAlphaRow = [&](uint32_t ti) -> const float * {
    if (peerReady && peerCards == 2u)
        return betaAlphaPadAll.data() + static_cast<size_t>(ti) * 4 * nVHeads;
    return betaAlphaAll.data() + static_cast<size_t>(ti) * 2 * nVHeads;
};
```

Include the header once in the GDN section and replace the two `bmmDev(w.qwen4SsmBetaAlpha, ...)` calls with `qwen4PrefillBetaAlpha()` and the two `ba = betaAlphaAll.data() + ti * 2 * nVHeads` lines with `ba = qwen4BetaAlphaRow(ti)`. Leave the token path in `ModelForwardQwen4.cpp` unchanged. Move enough of the GDN block into the new header that `ModelForwardQwen4BatchLayers.hpp` stays at or below 2,000 lines (it is at 1,993).

- [ ] **Step 4: Add the Q8_0 padded parity check.**

In `tools/qwen4_gpu_gemv_parity.cpp`, add a check named `ssm_beta_alpha_padded_q8_0` that loads the first recurrent layer's `qwen4SsmBetaAlpha` and `qwen4SsmBetaAlphaPad`, runs the existing per-token `int8Gemv` on the original 64-row tensor and the `int8Gemm` on the padded 128-row tensor for the same activation rows, and asserts the first 64 outputs per token agree within the existing 6e-3 guard. This check must fail before the pad builder exists and pass after it.

- [ ] **Step 5: Run the task checks.**

Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_bench tinycoder_test qwen4_gpu_gemv_parity int8_gemm_shape_probe int8_gemm_parity -j 20
./build-release/qwen4_gpu_gemv_parity <model>
./scripts/qwen4_q8_fallback_gate.sh
./build-release/unit_tests/int8_gemm_shape_probe
./build-release/unit_tests/int8_gemm_parity <model>
```

Expected: the new Q8_0 check passes within 6e-3; the no-fallback script passes; the shape probe prints `9 verified, 0 failed`; the int8 parity passes. Then run the two-card Qwen4 text gate and parity; both must pass.

### Task 2: Route-stage audit (R-A)

**Files:**
- Create: `src/cpp/core/ModelForwardQwen4BatchRoute.hpp`
- Modify: `src/cpp/core/ModelForwardQwen4BatchLayers.hpp` (move the route block into the header and include it)
- Update: `.superpowers/sdd/2026-12-23-qwen4-prefill-weight-order/progress.md` (record the audit result)

**Interfaces:**
- The route block keeps the current device `qwen4MoeRouter`, host fallback control, host CSR and route-hash/gap diagnostics; no routing arithmetic changes.
- `TINYCODER_QWEN4_ROUTE_SPLIT=1` prints `[qwen4] route split layer=<n> router=<ms> csr=<ms>` where `router` is the current batch route call (including the device-router sync) and `csr` is the host CSR/items build.
- The current batch default (device router) remains the reference; the host fallback remains the control.

- [ ] **Step 1: Move the route block and add the split timers.**

Move the block starting at `bgT1` through the route-hash/gap diagnostics into `ModelForwardQwen4BatchRoute.hpp` and include it in the same scope. Add a `routeSplit` env flag and timers around the router call and the CSR build. The existing `bgMsRoute` measurement stays; the printed split is diagnostic only.

- [ ] **Step 2: Verify the pure movement.**

Run the two-card Qwen4 text gate, the two-card parity, and the route hash with `TINYCODER_QWEN4_ROUTE_HASH=1`; the route hash must match before and after the movement. Then run the two-card profile:

```bash
TINYCODER_QWEN4_GPU_PROF=1 TINYCODER_QWEN4_ROUTE_SPLIT=1 \
./build-release/benchmarks/tinycoder_bench --model <model> --gpu \
  --n-prompts 512 --n-gen 8 --reps 1 --threads 36
```

Record the per-layer router and CSR times. This is a profile, not a comparable benchmark.

- [ ] **Step 3: Decide and record.**

If the host CSR/readback is less than 5% of the route stage, do not implement device ids/CSR; record in the ledger that the route timer is dominated by the device-router sync/queued front/GDN and that the next prefill lever is the front/GDN. If the host CSR/readback is material, stop and report the numbers; the device ids/CSR build needs its own design/plan. Do not add route code in this plan beyond the audit instrumentation.

### Task 3: Final verification, two-card rows and one-line commit

**Files:**
- Modify: `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md` only if both two-card rows pass the acceptance rule
- Modify/commit: the design and plan documents, the Task 1/2 code and test files

**Interfaces:**
- The published rows are only the two-card default and legacy rows; the single-card 2080Ti and 3090 rows are untouched.
- The final commit is the branch's one feature commit, amended; no WIP commits; one line; no push.

- [ ] **Step 1: Run the two-card gates and probes.**

Run without env knobs except the legacy row's documented environment:

```bash
TEST_BIN=./build-release/unit_tests/tinycoder_test ./scripts/text_gate.sh qwen4-35b-a3b
TEST_BIN=./build-release/unit_tests/tinycoder_test TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0 ./scripts/text_gate.sh qwen4-35b-a3b
./scripts/qwen4_two_card_parity.sh build-release
./build-release/unit_tests/int8_gemm_shape_probe
./build-release/unit_tests/int8_gemm_parity <model>
./build-release/unit_tests/tinycoder_test
```

All must pass; the CPU suite must report 0 failed.

- [ ] **Step 2: Clean warning build.**

Run the AGENTS clean Release build into `/tmp/warn-build`; exit 0 and no `warning:`/`warning #` lines.

- [ ] **Step 3: Measure the two-card rows.**

Run the canonical protocol three times for the default and legacy rows after a warmup, serial, and compute the means and spreads. Compare against the published 410.4/29.20 and 411.5/33.23. Update the benchmark file only if both rows are not slower and the text gates pass.

- [ ] **Step 4: Commit.**

Amend the branch's single commit with the design, plan, code and tests. Use a one-line message naming the fallback removal and the measured two-card numbers; run `./scripts/check_commit_msg.sh` and `./scripts/check_headers.sh`; do not push.

## Self-Review

- Spec coverage: Part 1 is Task 1 (T1 pad/gate/acceptance/tests); the route audit is Task 2 (R-A; current batch reference; host control; decision); the two-card row scope is in Global Constraints and Task 3; the design/plan docs and the one-line commit are Task 3.
- Step scan: the first failing test is the no-fallback script; the Q8_0 parity check and the gates pin the arithmetic; the route audit measures rather than assumes; the final task measures and commits.
- Types/names: `qwen4BuildBetaAlphaPad`, `qwen4SsmBetaAlphaPad`, `betaAlphaPadAll`, `qwen4PrefillBetaAlpha`, `qwen4BetaAlphaRow`, `TINYCODER_QWEN4_ROUTE_SPLIT` are consistent across the tasks.
- Review Focus: the padded rows/stride, two-card gate, old-GEMV guard, route sync/host split and row acceptance each have a task/test.
- Proportion: the plan names files/signatures/tests and leaves implementation bodies to the builder.
