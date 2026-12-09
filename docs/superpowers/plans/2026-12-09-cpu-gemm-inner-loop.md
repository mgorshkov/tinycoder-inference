# GEMM inner-loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Optimize the llama-style Q4_K x8 inner loop with counters until it beats the tile in-model, or prove it cannot.

**Architecture:** Instrument `q4kX8GemmRange` with perf, identify hot instructions/loads, change one codegen factor per A/B, keep only in-model wins.

**Tech Stack:** C++20 AVX2, `perf record/annotate/stat`, `cpu_gemm_cold_bench`, env-gated in-model A/B.

**Spec:** `docs/superpowers/specs/2026-12-09-cpu-gemm-inner-loop-design.md`

## Global Constraints

- AVX2/FMA, 36 threads, `TINYCODER_GPU=0 TINYCODER_NUMA=off`.
- Parity <=1e-4, suite 120/120, both text gates, warning-free build, one-line commits.
- One change per measurement; in-model same-window A/B (3 alternating runs, medians) is the gate; revert misses.

## Review Focus

- A counter win that does not move the in-model A/B is not a win.
- Changes must not raise LLC traffic: +49% is the current x8 deficit.
- Keep the tile as the fallback and the parity reference.

### Task 1: Instruction-level attribution

**Files:** none (measurement); results to the spec doc.

- [ ] Record `perf record -e cycles` on `cpu_gemm_cold_bench` (x8 arm) and on an x8 in-model run; annotate `q4kX8GemmRange`; write the hot-instruction table (cycles%, instructions%) into the spec.
- [ ] Compare LLC loads per weight byte for x8 vs tile; name the source of the +49%.

### Task 2: Loop-body changes (one at a time)

**Files:** `src/cpp/core/simd/avx2/SIMDMatMulVecAVX2X8.cpp`.

For each candidate: change, build, parity, 3 alternating in-model runs vs tile, counters; keep if the stage median drops >=3%.

- [ ] Unroll depth / `#pragma GCC unroll` on the 4-block inner loop.
- [ ] Remove redundant per-block loads (scales/min vectors, `vy` offsets recomputed).
- [ ] Store pressure: accumulate the 16 ymm for 4 a_ptrs and store once per block (llama's shape) vs current.
- [ ] Chunk size 16 vs 64 with the optimized body.

### Task 3: Decide

- [ ] If x8 gate/up <= 192 ms in-model: enable by default, run all gates, re-measure the four affected rows, update benchmarks/commit.
- [ ] Else: revert all loop changes, write the instruction-level impossibility note, keep the tile; close the project.
