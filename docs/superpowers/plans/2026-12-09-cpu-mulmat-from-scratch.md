# Plan-based CPU mul_mat (Q4_K/Q6_K prefill) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the batched Q4_K/Q6_K prefill GEMMs with a plan-based executor whose microkernel unpacks a 16-row weight tile once into L1, and prove it by in-model same-window A/B.

**Architecture:** `MulMatPlan` (tile/partition/chunk rules) + `runMulMat` (one activation quantisation, `parallelForChunks`, dispatch) + tile-resident microkernels. The existing tile stays the fallback and parity reference until M4.

**Tech Stack:** C++20, AVX2/FMA, CMake `build-cpu`, `cpu_batch_parity`, `cpu_gemm_cold_bench` (diagnostic), env-gated A/B.

**Spec:** `docs/superpowers/specs/2026-12-09-cpu-mulmat-from-scratch-design.md`

## Global Constraints

- `TINYCODER_GPU=0 TINYCODER_NUMA=off`, 36 threads, CPU-only build.
- Gates: `cpu_batch_parity` ALL PASS, `tinycoder_test` 120/120, both text gates (prompt >16 tokens), warning-free fresh build, `check_headers.sh`, one-line commit.
- Everything behind `TINYCODER_MULMAT_PLAN`; seq==1 stays on the old path; all four affected benchmark rows re-measured at M4; none may regress.
- New files carry the project header; revert on a missed gate.

## Review Focus

- Tails: seq 20 (16+4) and rows not divisible by 16 must not read past the tile or take the wrong fallback.
- The early stop must measure the same matrix in the same window as the existing tile, or it proves nothing.
- The 16-row L1 buffer is thread-local and sized per call; a shape with cols > 4096 must still fit (spill to fallback, not stack overflow).
- Parity arms must fail before the kernels exist, then pass at 8/16/20.
- No family of shapes silently left on the fallback after M4: log the fallback reason once per shape.

---

### Task 1: Plan API + fallback + failing parity arms

**Files:** Create `include/MulMatPlan.hpp`, `src/cpp/core/mulmat/MulMatExec.cpp`; Modify `CMakeLists.txt` (glob `src/cpp/core/mulmat/*.cpp`), `tools/cpu_batch_parity.cpp` (Q4Kplan/Q6Kplan arms), `include/SIMDMatMulVecInternal.hpp` (declaration).

**Interfaces:** Produces `tinycoder::mulmat::MulMatPlan makeMulMatPlan(uint32_t type, uint32_t rows, uint32_t cols, uint32_t seq)`; `bool runMulMat(const MulMatPlan&, const uint8_t *W, const float *X, float *out)`; parity arms call `runMulMat`.

- [ ] **Step 1:** Write the parity arms first (`Q4Kplan` at seq 8/16/20, `Q6Kplan` at 8/16) against the fp64 reference; run and expect FAIL/undefined symbol.
- [ ] **Step 2:** Add `MulMatPlan` and `runMulMat` returning fallback: quantise nothing, call `detail::quantizedMatMulVecBatchSIMD`.
- [ ] **Step 3:** Build; run `cpu_batch_parity <nm.gguf> --seqlen 8,16 --max-shapes 2`; expect Q4Kplan/Q6Kplan PASS by delegation and ALL PASS.
- [ ] **Step 4:** Commit (amend).

### Task 2: Q4_K tile-resident microkernel (with early stop)

**Files:** Create `src/cpp/core/mulmat/Q4KTileMicro.cpp`; Modify `MulMatExec.cpp` (dispatch), `MulMatPlan.hpp` (rule), `ModelInternal.cpp` (env route + diag timers).

**Interfaces:** `bool q4kTileMicro(const MulMatPlan&, const uint8_t *W, const float *X, float *out)`; returns false for unsupported shapes.

- [ ] **Step 1:** Implement the per-tile L1 unpack (16 rows × cols int8) and the int32 block accumulate; route `runMulMat` Q4_K here when `rows%16==0 && cols%256==0`.
- [ ] **Step 2:** Parity: expect Q4Kplan PASS at 8/16/20.
- [ ] **Step 3 (early stop):** env `TINYCODER_MULMAT_PLAN=1` on gate/up; run 3 alternating runs tile/plan of `--n-prompts 16 --n-gen 0` with the diag timers; if the plan is not >=5% faster on the sum, stop and record — revert the microkernel, keep Task 1.
- [ ] **Step 4:** Full gate/up A/B (3 alternating runs, medians) must be >=5% faster in-model; parity PASS.
- [ ] **Step 5:** Commit (amend).

### Task 3: Q6_K tile-resident microkernel

**Files:** Create `src/cpp/core/mulmat/Q6KTileMicro.cpp`; Modify `MulMatExec.cpp`, `MulMatPlan.hpp`.

**Interfaces:** `bool q6kTileMicro(const MulMatPlan&, const uint8_t *W, const float *X, float *out)`.

- [ ] **Step 1:** Implement by adapting the Q6_K block expansion (16-value groups, int16 scales) to the tile-resident layout.
- [ ] **Step 2:** Parity Q6Kplan PASS at 8/16.
- [ ] **Step 3:** In-model A/B on `ffn_down` (diag timer), >=5% or revert.
- [ ] **Step 4:** Commit (amend).

### Task 4: Wire, re-measure, publish

**Files:** Modify `src/cpp/core/simd/SIMDMatMulVecBatch.cpp` (shape-gated route), `benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md`, `CMakeLists.txt` cleanup.

- [ ] **Step 1:** Route Q4_K/Q6_K at the shared batched entry when `seq>=8 && rows%16==0 && cols%256==0`; default on. Remove the env flag and unused code.
- [ ] **Step 2:** Run all gates; text gates with a >16-token prompt.
- [ ] **Step 3:** Re-measure Nemotron, GigaChat, Qwen3.5-4B, Ornith-9B (3 runs, canonical protocol). If any row is slower than the file, revert to the tile and record.
- [ ] **Step 4:** Update the benchmark file and commit message with the new numbers; verify `check_commit_msg.sh`.
