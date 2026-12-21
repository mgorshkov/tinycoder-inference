# Qwen4 Two-Card EP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Qwen4-35B-A3B decode faster by splitting routed experts across the two 22 GB cards (expert parallel), with the link and the single-card path left honest and unregressed.

**Architecture:** Stage 0 fixes the residency budget and the bench's fake-number hole. Stage 1 keeps card 0 on the calling thread and gives card 1 a worker thread with its own `GPUModel`, uploads each card's half of the experts, and per layer runs the routed-expert work on both cards and sums the two outputs on the host. Decode only; prefill stays single-card.

**Tech Stack:** C++20, CUDA 12.4 (sm_75), CMake, gtest, the repo's `tinycoder_bench`/text-gate harness.

**Spec:** `docs/superpowers/specs/2026-12-20-qwen4-two-card-design.md`

## Global Constraints

- Every new `.cpp/.cu/.cuh/.hpp` starts with the canonical MIT header from `include/AlignedVector.hpp` (`./scripts/check_headers.sh` must pass).
- Build with the core target named explicitly, check the exit status, and require zero warnings: `cmake --build build-release --target tinycoder_core ... -j 20` and `grep -nE 'warning:|warning #'` finds nothing.
- Do not regress the single-card path: `TINYCODER_GPUS=1` must produce the same code path and the same numbers as before this change.
- All comments in English. No source file over 2,000 lines; split on section boundaries if a file grows past it.
- Commit messages are one English line, <=255 characters, no body. Do not push.
- Run GPU work serially; one process at a time. Benchmark protocol is `--n-prompts 512 --n-gen 128 --reps 1 --threads 36`, default environment unless a step says otherwise.
- A throughput row requires the text gate to pass on the same tree and checkpoint.

## Review Focus

- A card that is asked for an expert row range it does not own: the gathered/fused calls must refuse or read the right buffer, never silently read the other half's rows.
- A refused forward must produce no benchmark row; the 19 GB OOM printed `pp512 2752.7` and `-nan` decode with `physics ... ok`.
- The 11 GB card bands must keep 7 GiB, or the published 2080 Ti rows move without being re-measured.
- Threads: two `GPUModel`s must never share a stream, a cuBLAS handle, or a device context; a stream created on device 0 must not be used on device 1.
- Determinism: the EP host sum changes accumulation order; greedy tokens must stay identical to the single-card run.

---

### Task 1: Residency budget policy, unit-tested

**Files:**
- Create: `include/gpu/Qwen4Budget.hpp` (standalone: MIT header and `#pragma once`; `GpuCommon.hpp` is a fragment included inside an anonymous namespace and cannot be included directly)
- Modify: `src/cpp/core/cuda/forward/GPUComputeStream.cu:134-190` (include the new header; `ensureStreamCacheBudget` calls it)
- Test: `unit_tests/BudgetPolicyTest.cpp` (new), added to `TINYCODER_TEST_SOURCES` in `unit_tests/CMakeLists.txt`

**Interfaces:**
- Produces: `uint64_t qwen4ResidentCacheBudget(uint64_t totalBytes, uint64_t freeBytes)` in namespace `tinycoder::gpu`; returns the cache cap in bytes.
- Produces: test names `Qwen4BudgetPolicy.TwentyTwoGigCardUsesMostOfTheCard`, `Qwen4BudgetPolicy.ElevenGigCardKeepsSevenGiB`, `Qwen4BudgetPolicy.SmallCardsUnchanged`.

- [ ] **Step 1: Write the failing test**

```cpp
// unit_tests/BudgetPolicyTest.cpp (MIT header first)
#include <gtest/gtest.h>
#include "gpu/Qwen4Budget.hpp"

namespace {
constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
}

TEST(Qwen4BudgetPolicy, TwentyTwoGigCardUsesMostOfTheCard) {
    // 22 GB card, 19 GiB free after the front: cap must exceed the old 7 GiB
    // and must leave more than 3 GiB of headroom.
    const uint64_t cap = tinycoder::gpu::qwen4ResidentCacheBudget(22 * kGiB, 19 * kGiB);
    EXPECT_GT(cap, 12 * kGiB);
    EXPECT_LT(cap, 19 * kGiB - 3 * kGiB);
}

TEST(Qwen4BudgetPolicy, ElevenGigCardKeepsSevenGiB) {
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(11 * kGiB, 9 * kGiB), 7 * kGiB);
}

TEST(Qwen4BudgetPolicy, SmallCardsUnchanged) {
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(9 * kGiB, 8 * kGiB), 4 * kGiB);
    EXPECT_EQ(tinycoder::gpu::qwen4ResidentCacheBudget(6 * kGiB, 5 * kGiB), 3 * kGiB);
}
```

- [ ] **Step 2: Run it and confirm it fails to compile/link**

Run: `cmake --build build-release --target tinycoder_test -j 20 && ./build-release/unit_tests/tinycoder_test --gtest_filter='Qwen4BudgetPolicy.*'`
Expected: FAIL — `qwen4ResidentCacheBudget` is not a member of `tinycoder::gpu`.

- [ ] **Step 3: Implement the policy**

```cpp
// include/gpu/Qwen4Budget.hpp, namespace tinycoder::gpu
inline uint64_t qwen4ResidentCacheBudget(uint64_t totalBytes, uint64_t freeBytes) {
    constexpr uint64_t gib = 1024ull * 1024ull * 1024ull;
    if (totalBytes >= 24ull * gib) {
        const uint64_t headroom = 2560ull * 1024ull * 1024ull;
        const uint64_t avail = freeBytes > headroom ? freeBytes - headroom : 0;
        const uint64_t cap = totalBytes > 4ull * gib ? totalBytes - 4ull * gib : 0;
        return std::min(avail, cap);
    }
    if (totalBytes >= 20ull * gib) {
        // 22 GB cards: the front arenas need more than the 24 GB branch's
        // 2.5 GiB (CACHE_MB=19000 OOM'd mid-forward); keep 4.5 GiB back.
        const uint64_t headroom = 4608ull * 1024ull * 1024ull;
        const uint64_t avail = freeBytes > headroom ? freeBytes - headroom : 0;
        const uint64_t cap = totalBytes > 6ull * gib ? totalBytes - 6ull * gib : 0;
        return std::min(avail, cap);
    }
    if (totalBytes >= 10ull * gib) return 7168ull * 1024ull * 1024ull;
    if (totalBytes >= 8ull * gib) return 4096ull * 1024ull * 1024ull;
    return 3072ull * 1024ull * 1024ull;
}
```

Then `ensureStreamCacheBudget()` keeps the `TINYCODER_QWEN4_GPU_CACHE_MB` override first and otherwise sets `streamCacheBudget_ = qwen4ResidentCacheBudget(total, freeB)`.

- [ ] **Step 4: Run the test and the suite**

Run: `./build-release/unit_tests/tinycoder_test --gtest_filter='Qwen4BudgetPolicy.*'` then `./build-release/unit_tests/tinycoder_test`
Expected: 3 new tests pass; suite reports 0 failed.

- [ ] **Step 5: Commit**

```bash
git add include/gpu/Qwen4Budget.hpp src/cpp/core/cuda/forward/GPUComputeStream.cu unit_tests/BudgetPolicyTest.cpp unit_tests/CMakeLists.txt
git commit -m "gpu: 22 GB cards get a resident budget sized to the card, 7 GiB bands unchanged"
```

### Task 2: No benchmark number without a completed forward

**Files:**
- Create: `benchmarks/PhysicsCheck.hpp` (pure verdict, incl. NaN)
- Modify: `benchmarks/BenchMain.cpp:244-250` (refused rep must fail the run) and `:494-505` (use the header)
- Test: `unit_tests/BenchPhysicsTest.cpp` (new) added to `TINYCODER_TEST_SOURCES`

**Interfaces:**
- Produces: `int benchPhysicsVerdict(double implied, int ceiling, bool hardTwice)` in `tinycoder::bench`, returning 0 ok / 1 warn / 2 impossible, and 2 when `!std::isfinite(implied)`.
- Produces: a `RepResult` carrying `bool ok`; a refused rep sets `ok=false` and the run exits non-zero without printing pp/tg rows.

- [ ] **Step 1: Write the failing tests**

```cpp
// unit_tests/BenchPhysicsTest.cpp (MIT header first)
#include <gtest/gtest.h>
#include "../benchmarks/PhysicsCheck.hpp"

TEST(BenchPhysics, NanIsImpossible) {
    EXPECT_EQ(tinycoder::bench::benchPhysicsVerdict(std::nan(""), 616, false), 2);
}
TEST(BenchPhysics, UnderRoofIsOk) {
    EXPECT_EQ(tinycoder::bench::benchPhysicsVerdict(300.0, 616, false), 0);
}
TEST(BenchPhysics, AboveTwiceIsImpossible) {
    EXPECT_EQ(tinycoder::bench::benchPhysicsVerdict(1300.0, 616, true), 2);
}
```

- [ ] **Step 2: Run and confirm failure**

Run: `cmake --build build-release --target tinycoder_test -j 20`
Expected: FAIL — `benchmarks/PhysicsCheck.hpp` not found.

- [ ] **Step 3: Implement the header and wire it in**

Move the body of `physicsVerdict` into `benchmarks/PhysicsCheck.hpp` as `benchPhysicsVerdict`, with the existing WARN/IMPOSSIBLE thresholds, plus `if (!std::isfinite(implied)) return 2;` before the percentage. In `BenchMain.cpp`, replace the local function with a call to it. In the refusal branch, return `RepResult{0.0, 0, false}`; in the aggregation, if any rep of a row is `!ok`, print `[bench] row FAILED: forward refused`, skip the pp/tg rows for that checkpoint and set the process exit status to 1.

- [ ] **Step 4: Verify both paths on the real binary**

Run (must FAIL, no row printed):
```bash
./build-release/benchmarks/tinycoder_bench --model /data/models/qwen/qwen2.5/Qwen2.5-0.5B-Instruct-Q2_K.gguf --gpu --ctx 8 --n-prompts 512 --n-gen 8 --reps 1 --threads 36; echo "exit=$?"
```
Expected: `exit=1` and no line starting `tg1`/`pp512 |` — either a refused forward (the intended path) or a FATAL from `setContextLength(8)`; the point is that no throughput row appears.
Run (must still pass):
```bash
./build-release/benchmarks/tinycoder_bench --model /data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf --gpu --n-prompts 512 --n-gen 8 --reps 1 --threads 36 | tail -3
```
Expected: a `tg128 |` row and exit 0.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/PhysicsCheck.hpp benchmarks/BenchMain.cpp unit_tests/BenchPhysicsTest.cpp unit_tests/CMakeLists.txt
git commit -m "bench: a refused forward or NaN prints no row and fails the run"
```

### Task 3: Per-thread CUDA state and a two-card smoke tool

**Files:**
- Modify: `include/GPUComputeInternal.hpp:121-126` (`g_stream`, `g_stream2`, `g_cublas`, `g_cudaInit` -> `thread_local`; `ensureCuda` itself, defined in the fragment `gpu/GpuCommon.hpp` that this header includes, needs no change)
- Create: `unit_tests/two_card_smoke.cpp` and its target in `unit_tests/CMakeLists.txt`

**Interfaces:**
- Produces: tool `two_card_smoke`, exit 0 when two threads each own a device, stream, handle and a device allocation, and the streams differ; exit 2 with a message when fewer than two devices are visible.

- [ ] **Step 1: Write the tool**

It spawns one thread per visible device; each does `cudaSetDevice(i); if (!gpu::ensureCuda()) fail;` then records `gpu::g_stream`, `gpu::g_cublas`, allocates 1 MiB, writes a pattern with `cudaMemsetAsync` + `cudaStreamSynchronize`, reads it back, and prints `device i stream=<hex> ok`. The main thread joins both, asserts the two stream pointers differ and both threads reported ok, and prints `two-card smoke: OK` (or `FAIL: ...`, exit 1).

- [ ] **Step 2: Run it before the change**

Run: `cmake --build build-release --target two_card_smoke -j 20 && ./build-release/unit_tests/two_card_smoke`
Expected: FAIL — the second thread's `ensureCuda()` returns the first thread's stream (call_once), so either the streams match or the kernel fails with an invalid resource handle.

- [ ] **Step 3: Make the state thread_local**

Change the four declarations to `inline thread_local`, keeping the same names and types so the 862 call sites are untouched. `ensureCuda()` keeps its body; the `std::call_once` flag is now per thread, so each thread creates its own stream and handle after its own `cudaSetDevice`.

- [ ] **Step 4: Run the smoke tool and the existing suite**

Run: `./build-release/unit_tests/two_card_smoke` -> `two-card smoke: OK`.
Run: `./build-release/unit_tests/tinycoder_test` -> 0 failed, then `./build-release/benchmarks/tinycoder_bench --model /data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf --gpu --n-prompts 512 --n-gen 128 --reps 1 --threads 36 | tail -1` -> 9B row unchanged within spread.

- [ ] **Step 5: Commit**

```bash
git add include/GPUComputeInternal.hpp unit_tests/two_card_smoke.cpp unit_tests/CMakeLists.txt
git commit -m "gpu: per-thread stream and cuBLAS handle so two devices can share one process"
```

### Task 4: Peer model with half the experts, and the EP dispatch

**Files:**
- Modify: `src/cpp/core/ModelGPU.cpp:702` (upload a peer `GPUModel` with expert rows `[E/2,E)`)
- Modify: `src/cpp/core/ModelForwardQwen4.cpp:89` (peer accessor + worker), `:810-960` (per-layer expert split)
- Modify: `include/GPUCompute.hpp` (peer upload/entry points)
- Test: `scripts/qwen4_two_card_parity.sh` (new) and `scripts/text_gate.sh qwen4`

**Interfaces:**
- Consumes: Task 3's `thread_local` stream state.
- Produces: `GPUModel &qwen4PeerModel()` returning the card-1 instance; `bool qwen4PeerExperts(std::string &err)` that joins the worker after the card-1 expert job.
- Produces: env `TINYCODER_GPUS` (`0` default = all detected cards; `1` = today's single-card path; `2` = split).
- Produces: expert split at `E/2`; card-1 ids rebased by `-E/2`; card-1 device buffers hold rows `[E/2*FF, E*FF)` of gate/up and `[E/2*H, E*H)` of down.

- [ ] **Step 1: Write the parity script (fails today)**

`scripts/qwen4_two_card_parity.sh` runs the bench with `TINYCODER_DUMP_TOKENS=1`, once with `TINYCODER_GPUS=1` and once with `=2`, on the same 45+-token chat prompt, and diffs the token ids; it also checks both runs exit 0 and that the `=2` log contains `[qwen4] ep: split` (added in Step 3).

- [ ] **Step 2: Run it and confirm it fails**

Run: `scripts/qwen4_two_card_parity.sh` -> FAIL (no `TINYCODER_GPUS` support, no `ep: split` line).

- [ ] **Step 3: Implement the peer upload and the split**

On `TINYCODER_GPUS=2`: construct a second `GPUModel` on device 1 in a worker thread; build its `DeviceLayer` descriptors with the expert matrices pointing at `host + E/2*FF*rowBytes` and `rows = E/2`, everything else full; upload. Per layer, partition the top-k ids by owner, run card 0's subset inline, post card 1's subset (rebased ids) to the worker, join, and add card 1's `out[hidden]` into the accumulator. Print one `[qwen4] ep: split k0=%u k1=%u` line per token (rate-limited to the first and every 100th token) so the parity script can see it.

- [ ] **Step 4: Verify parity, gate and profile**

Run: `scripts/qwen4_two_card_parity.sh` -> PASS, identical token ids.
Run: `TEST_BIN=build-release/unit_tests/tinycoder_test scripts/text_gate.sh qwen4` -> PASS (answers Paris).
Run: `TINYCODER_GPUS=2 TINYCODER_QWEN4_GPU_PROF=1 ... --n-gen 8` -> the expert calls are split across two devices and `[qwen4] gpu gathered/moe-decode` totals drop against the `=1` arm.

- [ ] **Step 5: Commit**

```bash
git add include/GPUCompute.hpp src/cpp/core/ModelGPU.cpp src/cpp/core/ModelForwardQwen4.cpp scripts/qwen4_two_card_parity.sh
git commit -m "qwen4: split routed experts across two cards behind TINYCODER_GPUS=2, parity script green"
```

### Task 5: Measure and record

**Files:**
- Create: `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md`
- Modify: `unit_tests/ModelTest.cpp` allow-list if the row's shape is missing (the text gate treats a SKIP as a failure)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Text gate first**

Run: `TEST_BIN=build-release/unit_tests/tinycoder_test scripts/text_gate.sh qwen4` -> PASS.

- [ ] **Step 2: Three runs per arm, serial, canonical protocol**

Run the bench three times with `TINYCODER_GPUS=1` and three times with `=2` on Qwen4, default environment otherwise, and record pp512/tg128 with the spread. Use the card's own default budget (Task 1), not an env override; if an override is used, the row says so.

- [ ] **Step 3: Physics**

For decode, implied GB/s = resident bytes on the card that did the work x tg128; it must sit under 616 GB/s and be finite. For prefill, pass `--params-b` only if the bench supports it for this model, or state that prefill was not checked.

- [ ] **Step 4: Write the file**

Include: the protocol, the hardware (2x 2080 Ti 22 GB, NVLink 2x25.781 GB/s, 47.0 GB/s measured P2P), the table with the one-card baseline and the two-card row (bold on the faster cell per metric), and the explicit labels `decode only`, `expert split`, `link idle in Stage 1`. Repeat that the 11 GB rows are unaffected.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md
git commit -m "bench: Qwen4 two-card expert-split row on 2x2080 Ti NVLink"
```

## Self-review notes

- Task 4 is the only task whose failure mode is silent (wrong expert rows). The parity script compares greedy tokens, and Step 4 requires the `ep: split` line so a run that silently stayed single-card cannot pass.
- The 19 GB OOM is covered by Task 1's headroom and Task 2's refusal gate.
- Prefill is out of scope for Stage 1 by the design doc; Task 5's file says so.

### Task 6: Expert split on the batched path (prefill and speculative verification)

**Why:** the split lives in the token-major `moeFfn`, which runs only on single-token steps. Qwen4 defaults to speculative decoding for `ARCH_QWEN4EXP`: drafted verification batches go through the layer-major batched path (`ModelForwardQwen4Batch.hpp`) and bypass the split entirely, and pp512 does too. Under the default environment the two-card feature currently gains nothing.

**Files:**
- Modify: `src/cpp/core/ModelForwardQwen4Batch.hpp` (the `devExperts` expert loop, around the `qwen4MoeExpert` calls)
- Modify: `src/cpp/core/Qwen4Peer.hpp/.cpp` if a second accumulator needs an explicit peer entry point
- Test: extend `scripts/qwen4_two_card_parity.sh` with a prefill/batch arm that runs the same prompt with TINYCODER_GPUS=1 and =2 and compares the prefill logits (tolerance 1e-4)

**Interfaces:**
- Consumes: `Qwen4Peer::instance()` with `post()/join()`/`model()`, `GPUModel::qwen4MoeAccReset/Download`, `qwen4MoeExpert`, and the per-card expert split at E/2 from Task 4.
- Produces: batched expert loop run on both cards when `TINYCODER_GPUS=2` and the peer is ready; the two device accumulators are downloaded and summed on the host before the shared-expert/combine stage; split mode falls back to the existing host-accumulator path (`deviceAccum=false`) for that stage.

**Steps:**
- [ ] Extend the parity script with a prefill arm (first; it must fail today because the batched path is single-card).
- [ ] Implement: post card 1's half of the expert loop (ids >= E/2 rebased), run card 0's half inline, join, download both accumulators, sum into the host accumulator, force the host path for shexp/combine.
- [ ] Verify: parity script PASS, text gate unchanged (still failing pre-existing), profile shows batched expert calls on both cards, pp512 moves.
- [ ] Commit one line.
