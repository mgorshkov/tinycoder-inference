# CPU AVX2 Roadmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the remaining CPU prefill gap for GigaChat3.1 (deepseek2) and Nemotron-3.5 (gemma4) while preserving the decode parity already measured.

**Architecture:** A CPU-only batch-parity probe gates every kernel change. The Q4_K/Q6_K batch dot is rewritten to accumulate vector partial sums and horizontal-sum once per (row, token). GigaChat then batches its dense projections and groups prompt tokens by routed expert; its decode gets grouped expert GEMVs and a vectorized MLA value accumulation.

**Tech Stack:** C++20, AVX2/FMA/F16C via `SIMDMatMulVecAVX2.cpp`, the existing `ThreadPool`, GGUF mmap weights.

**Spec:** `docs/specs/2026-12-08-cpu-gigachat-nemotron-avx2.md`

## Global Constraints

- AVX2 only; `ENABLE_AVX512=OFF` on this host.
- Protocol: `TINYCODER_GPU=0 TINYCODER_NUMA=off --n-prompts 16 --n-gen 1 --reps 1 --threads 36`, CPU-only `build-cpu/`.
- No warnings on any target; every source file keeps the canonical header.
- Text gate must stay green: both checkpoints answer "Paris" on the CPU path.
- Benchmark tables: bold marks the faster engine only (AGENTS.md `### Bold means faster`).
- Compare engine and llama.cpp in the same window; four alternating runs, quote the spread.
- One local commit on `cpu-gigachat-nemotron-avx2`; amend while unreleased; one-line message.

## Review Focus

- Batch parity must be checked per sequence length (1, 8, 16, 64), not one length.
- A faster kernel that changes the accumulation order must keep the text gate green.
- GigaChat prefill batching must preserve the expert weights' normalisation and the MoE scatter.
- Grouped GEMV must handle `nGroups` that is not a multiple of the thread count.
- The CPU-only build must compile and run the probe without CUDA.

---

### Task 1: CPU batch parity probe

**Files:**
- Create: `tools/cpu_batch_parity.cpp`
- Modify: `unit_tests/CMakeLists.txt` (target outside the `if(ENABLE_CUDA)` block)
- Test: the tool itself, mutation-checked with `--tolerance 1e-9`

**Interfaces:**
- Consumes: `tinycoder::detail::quantizedMatMulVecBatchSIMD(type, data, X, seqLen, rows, cols, out)`.
- Produces: `cpu_batch_parity <model.gguf> [--seqlen 1,8,16,64] [--tolerance N] [--max-shapes N]`, exit 0 only when every probed shape passes.

- [ ] **Step 1: Write the probe.** Load a GGUF, pick tensors of Q4_K/Q5_K/Q6_K/Q8_0, build a deterministic `X` of the requested sequence lengths, call the batch entry point, and compare every `(s, row)` with an fp64 dot over the engine's own `dequantizeBlock`. Print `type/rows/cols/seq/max-rel` and gate each shape.
- [ ] **Step 2: Build and run against the current kernels.**
  Run: `cmake --build build-cpu --target cpu_batch_parity -j 20 && ./build-cpu/unit_tests/cpu_batch_parity <model> --seqlen 1,8,16,64`
  Expected: PASS, Q6_K max rel ~1e-6, Q4_K ~1e-3.
- [ ] **Step 3: Prove the gate has teeth.**
  Run with `--tolerance 1e-9`. Expected: FAIL and exit 1.
- [ ] **Step 4: Commit (amend).**

### Task 2: Q4_K batch-dot rewrite

**Files:**
- Modify: `src/cpp/core/SIMDMatMulVecAVX2.cpp` (`matMulVecBatchQ4K_Q8K_AVX2`, both seqLen==1 and seqLen>1 paths)
- Test: Task 1 probe must stay green; `tinycoder_test`; text gate.

**Interfaces:**
- Consumes: Task 1 probe.
- Produces: unchanged signatures; the seqLen>1 path keeps one `Vector256` accumulator per (row, token) and horizontal-sums once at store.

- [ ] **Step 1: Measure the baseline** with `cpu_batch_parity` (record GB/s and max rel).
- [ ] **Step 2: Rewrite the inner loop** so each 32-weight sub-block contributes `ds[i] * cvt(madd(maddubs(nv[i], x)))` plus the min term via one `madd_epi16` over the Q8K bsums, all accumulated into a vector; one horizontal sum per (row, token) at store.
- [ ] **Step 3: Re-run the probe** at all sequence lengths; same tolerances.
- [ ] **Step 4: Measure Nemotron pp16** in the same window as llama; expected 24 -> 50+.

### Task 3: GigaChat prefill batching

**Files:**
- Modify: `src/cpp/core/ModelForwardDeepseek2.cpp`
- Test: Task 1 gate unchanged; text gate "Paris"; logits vs pre-change tree.

- [ ] **Step 1: Batch** `attnQ`, `mlaKvA`, `attnO`, router, shared expert across prompt tokens.
- [ ] **Step 2: Group tokens by expert** and run one batched GEMV per distinct expert for gate/up/down; scatter weighted results.
- [ ] **Step 3: Gate + measure** pp16; expected 28.6 -> 45+.

### Task 4: GigaChat decode grouped experts and attention

**Files:**
- Modify: `src/cpp/core/ModelForwardDeepseek2.cpp`, `src/cpp/core/SIMDMatMulVecAVX2.cpp`
- Test: text gate; `TINYCODER_DUMP_TOKENS` before/after must agree at the table prompt.

- [ ] **Step 1: Group the four experts' gate/up** into one dispatch and down into one.
- [ ] **Step 2: Vectorize `vLat` accumulation** and cache YaRN cos/sin per position.
- [ ] **Step 3: Measure tg1**; expected 19.3 -> 23+.

### Task 5: Nemotron small wins

**Files:**
- Modify: `src/cpp/core/ModelForward.cpp`, `src/cpp/core/ModelLoad.cpp`
- Test: text gate; Task 1 probe.

- [ ] **Step 1: Fix the Q8_0 seqLen==1 head path** (or keep Q8_K; measure both).
- [ ] **Step 2: Keep `per_layer_model_proj` in BF16/F16** and dot without F32 conversion.
- [ ] **Step 3: Fuse QKV prefill** into one dispatch.

### Task 6: CPU-only test build

**Files:**
- Modify: `unit_tests/CMakeLists.txt`
- Test: `cmake -B build-cpu-check -DENABLE_CUDA=OFF && cmake --build --target tinycoder_test`.

- [ ] **Step 1: Exclude CUDA-only test sources** from a `-DENABLE_CUDA=OFF` tree (or guard them).
- [ ] **Step 2: Run the suite and the text gates from `build-cpu/`.**

### Task 7: Publish

- [ ] **Step 1: Measure** both rows four times alternating with llama in one quiet window.
- [ ] **Step 2: Update** `benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md` and the design doc; bold only the faster cells.
- [ ] **Step 3: Amend the commit** and run `check_commit_msg.sh`.
