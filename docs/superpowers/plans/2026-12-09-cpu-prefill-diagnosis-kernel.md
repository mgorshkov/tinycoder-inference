# CPU prefill: x8 inversion diagnosis, then integer-accumulate kernel

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Explain why the x8 Q4_K kernel is +22% faster cold but slower in-model, then (only if explained) land an integer-accumulate Q4_K inner loop that beats the tile in-model.

**Architecture:** Phase A re-lands the env-gated x8 path as throwaway diagnostics and runs three arms (tile, x8, tile+1.5 GB dummy) in alternating processes. Phase B adds one new kernel file with int32 accumulation across a 256-block and one `int32->float` conversion per block, judged by the cold harness and a same-window in-model A/B.

**Tech Stack:** C++20, AVX2/FMA, CMake `build-cpu`, `perf`-free timing, env-gated experiments.

**Spec:** `docs/superpowers/specs/2026-12-09-cpu-prefill-diagnosis-kernel-design.md`

## Global Constraints

- CPU only, AVX2/FMA, 36 threads, `TINYCODER_GPU=0 TINYCODER_NUMA=off`.
- Gates: `cpu_batch_parity` ALL PASS, `tinycoder_test` 120/120, both text gates PASS, warning-free fresh build, `check_headers.sh` exit 0.
- Benchmark rows in `benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md` may not get slower.
- One-line commit message, amend while unreleased; new files carry the canonical header.
- Every experimental path env-gated, default off, removed or defaulted only after the A/B passes.

## Review Focus

- A diag run that silently falls back to the tile must not be read as an x8 result: the pointer-registration check prints the kernel actually used.
- Host drift (~25%) can fake a kernel difference: every comparison alternates orderings and uses medians of 3.
- The dummy arm must allocate but never read its buffer, or it measures a different effect.
- The new kernel must match the tile numerically (parity arm) before any speed claim.
- Removing the throwaway x8 wiring after the decision is part of the task, not cleanup left behind.

---

### Task 1: Re-land env-gated x8 diagnostics

**Files:** `include/Model.hpp` (add `AlignedVector<uint8_t> dataX8`), `include/SIMDMatMulVec.hpp` (declare `registerQ4KX8`/`lookupQ4KX8`), `src/cpp/core/simd/SIMDMatMulVecX8.cpp` (registry), `src/cpp/core/ModelLoad.cpp` (repack `ffnGate`/`ffnUp` under `TINYCODER_GATEUP_X8`, register), `src/cpp/core/simd/SIMDMatMulVecBatch.cpp` (dispatch branch), `src/cpp/core/ModelInternal.cpp` (fused route + pointer check under `TINYCODER_GATEUP_X8_DIAG`).

**Interfaces:** Produces `lookupQ4KX8(const uint8_t*) -> const uint8_t*`; env `TINYCODER_GATEUP_X8` selects x8 for gate/up prefill; default path unchanged.

- [ ] **Step 1:** Add the field, registry, loader repack (rows%8==0, cols%256==0) and dispatch branch exactly as in `docs/specs/2026-12-08-cpu-gigachat-nemotron-avx2.md` ("The gate/up kernel is not the gap" round).
- [ ] **Step 2:** Build: `cmake --build build-cpu --target tinycoder_core tinycoder_bench -j 20`; expect exit 0.
- [ ] **Step 3:** Run `TINYCODER_GATEUP_X8=1 TINYCODER_GATEUP_X8_DIAG=1 ... --n-gen 0` and confirm one `[x8diag] kernel=x8 rows=10240` line per layer/forward (no fallback lines).
- [ ] **Step 4:** Run with the env unset and confirm identical stage tags to baseline (default untouched).
- [ ] **Step 5:** Commit (amended into the feature commit).

### Task 2: Per-call diagnostic timing

**Files:** `src/cpp/core/ModelInternal.cpp`.

**Interfaces:** Under `TINYCODER_GATEUP_X8_DIAG`, each gate and up call prints `[x8diag] fwd=%u layer=%u kernel=%s ms=%.3f`.

- [ ] **Step 1:** Wrap the two batch calls in `std::chrono::steady_clock` timers (no `ScopedProfile`; its mutex perturbs) and print to stderr only when the env is set.
- [ ] **Step 2:** Build and run one prefill; expect 2 lines per layer per forward and total ms within 2% of the `matMulVecFusedGateUp_Batch` tag.
- [ ] **Step 3:** Commit (amend).

### Task 3: Dummy-allocation control arm

**Files:** `src/cpp/core/ModelLoad.cpp`.

**Interfaces:** `TINYCODER_GATEUP_DUMMY_MB` allocates that many MB once per gate/up matrix, writes one byte per page, and never reads it.

- [ ] **Step 1:** Add the allocation behind the env, sized to the repacked copies for the same matrices (measure the repack bytes and use the same value).
- [ ] **Step 2:** Build; run with `TINYCODER_GATEUP_DUMMY_MB=<size>` and confirm the tile path is used (no x8) and memory grows as expected.
- [ ] **Step 3:** Commit (amend).

### Task 4: Run the diagnosis experiment

**Files:** none (measurement); results appended to the spec doc.

- [ ] **Step 1:** Run the six arms alternating `A B C C B A` (A tile, B x8, C dummy), 3 runs each, command `TINYCODER_GPU=0 TINYCODER_NUMA=off [env] ./build-cpu/benchmarks/tinycoder_bench --model /data/models/nvidia/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf --n-prompts 16 --n-gen 0 --reps 1 --threads 36` with `TINYCODER_PROFILE=1`.
- [ ] **Step 2:** Collect the diag per-call medians and the stage tag per arm; compute medians and spreads.
- [ ] **Step 3:** Decide: if B > A and C > A by a similar amount -> memory pressure explains it; if B > A and C ~= A -> kernel/dispatch explains it; if A ~= B -> no inversion, close B.
- [ ] **Step 4:** Append the table and decision to the spec doc; commit (amend).

### Task 5: Remove the throwaway wiring

- [ ] **Step 1:** If phase B does not proceed, revert Task 1/2/3 files to their pre-task state and rebuild; verify baseline tags.
- [ ] **Step 2:** If phase B proceeds, keep only the minimal wiring needed for its A/B and remove the dummy arm.
- [ ] **Step 3:** Commit (amend).

### Task 6: Parity arm for the new kernel (TDD)

**Files:** `tools/cpu_batch_parity.cpp` (new arm `Q4Kint`), `src/cpp/core/simd/avx2/SIMDMatMulVecAVX2Int.cpp` (new kernel), `include/SIMDMatMulVecInternal.hpp` (declaration).

**Interfaces:** `matMulVecBatchQ4K_Int_AVX2(const uint8_t*, const float*, uint32_t seqLen, uint32_t rows, uint32_t cols, float*)`.

- [ ] **Step 1:** Add the parity arm calling the new kernel against the fp64 reference; run and expect a link error / FAIL (kernel absent).
- [ ] **Step 2:** Implement the kernel: int32 accumulation across the 8 sub-blocks of a 256-block, scale as int16 `madd`, min once in one lane, one `cvt` per block.
- [ ] **Step 3:** Run `./build-cpu/unit_tests/cpu_batch_parity <nm.gguf> --seqlen 1,8,16`; expect the Q4Kint arm PASS at <=1e-4.
- [ ] **Step 4:** Commit (amend).

### Task 7: Cold and in-model A/B (phase B go/no-go)

**Files:** `tools/cpu_gemm_cold_bench.cpp` (add an int arm), `src/cpp/core/simd/SIMDMatMulVecBatch.cpp` (env `TINYCODER_Q4K_INT` route).

- [ ] **Step 1:** Add the int arm to the cold bench; run 5 reps; require >=293 GMAC/s (x8) on `ffn_gate`.
- [ ] **Step 2:** Gate the in-model route behind `TINYCODER_Q4K_INT` for gate/up prefill only; build.
- [ ] **Step 3:** Run 3 alternating runs each with the env on/off; require the `matMulVecFusedGateUp_Batch` median >=5% lower with the env on.
- [ ] **Step 4:** If it passes, enable by default, run all gates, update `benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md` and the commit message; else revert and record the miss.
- [ ] **Step 5:** Commit (amend).
