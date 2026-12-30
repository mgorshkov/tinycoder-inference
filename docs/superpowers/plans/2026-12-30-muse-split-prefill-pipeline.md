# Muse-Glimmer split prefill pipeline implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Overlap the two 26-layer cards during Muse-Glimmer split prefill, preserving exact logits and keeping DFlash/all-logits verification sequential.

**Architecture:** `enqueuePrefillSplit` becomes an opt-in two-stage chunk pipeline. Stage 0 of chunk i+1 runs on card 0 while stage 1 of chunk i runs on card 1. The peer hidden copy is ordered with host event waits on the stage-0 hidden and stage-1 copy events; the stage-1 layers still overlap the next stage-0 chunk. Stage-1 intermediate chunks skip the final norm/LM head; the final chunk or the token tail computes the logits.

**Tech Stack:** C++20, CUDA 12.4, cuBLAS, NVLink peer access, GoogleTest, the Muse split benchmark.

**Spec:** `docs/superpowers/specs/2026-12-30-muse-split-prefill-pipeline-design.md`

## Global Constraints

- Exact logits: pipeline on vs `TINYCODER_MUSE_SPLIT_PIPELINE=0` must be bit-identical on the same model/prompt.
- No arithmetic, weight, layer-split, KV-layout or token-path changes.
- DFlash target taps (`tap != nullptr`) and all-logits verification (`allLogits == true`) always use the sequential path.
- The one-card 512/128 row is unchanged; the pipeline is split-prefill only.
- The Muse files touched here stay below 2,000 lines; `GemmDispatch.cu` was 2,048 on main and grows to 2,061 with the per-device fixup. Splitting its GEMV section is deferred as a separate refactor. New files carry the canonical header.
- No warnings on any target; run `./scripts/check_headers.sh`.
- One local feature commit on `muse-split-pipeline`; amend it at task boundaries; no push; one-line English message at most 255 characters.
- The A FFN-twin design is parked in a stash; do not mix its code into this branch.
- Every published number's method stays in the repo (`scripts/muse_long_bench.sh`, the tests); no README date-stamped history.

## Review Focus

- **Hidden-buffer race and shared int8 scratch.** R0 must not overwrite `bHidden` before R1 copies it; the pipeline uses host event waits on the stage-0 hidden and stage-1 copy events. The int8 GEMM fixup scratch must be per-device. The 128-token deterministic test has 20 chunks plus a 40-token tail; `SplitPipelineNoTailUsesFinalChunk` (2,048 tokens, default attention/fp16) covers the no-tail final R1 chunk and default path, and the text gate covers it end to end.
- **Final logits ownership.** Intermediate R1 chunks must not compute the final norm/LM head. The final chunk (no tail) or the token tail owns the logits; the 128-token deterministic test exercises the tail, and the existing 2,048-token chunked-vs-token gate exercises no-tail.
- **Sequential-only paths.** DFlash tap capture and all-logits verification must stay correct; run `MuseDflashGenerateTest.PromptOverChunkParity` and `ModelTest.SpeculativeGenerateGreedyParity`, plus the DFlash text-gate row.
- **Event failure and cleanup.** Host event synchronization failures must return an error and destroy the events. The host waits are on the hidden/copy events, not the stage-1 layers; the int8 fixup scratch must stay per-device.
- **Stage balance and acceptance.** The two 26-layer stages may not be equal; measure the 10.8k arm before/after and keep the pipeline only if the prefill is faster or equal. The decode and one-card row are not allowed to regress.

---

### Task 1: Move split helpers to MuseGpuSplit.cu (pure relocation)

**Files:**
- Create: `src/cpp/core/cuda/muse/MuseGpuSplit.cu`
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (remove the anonymous `splitTokenOne`, `enqueueTokenSplit`, `enqueuePrefillSplit`)
- Include: the design and plan files

**Interfaces:**
- Consumes: the public `enqueueToken`/`enqueuePrefill` declarations in `include/gpu/MuseGpu.hpp`; `TapSink`, `Resident`, `Model`.
- Produces: the same public `enqueueTokenSplit`/`enqueuePrefillSplit` signatures in the new TU.

- [ ] **Step 1: Move the three functions, unchanged.**

Create `MuseGpuSplit.cu` with the canonical header, include `gpu/MuseGpu.hpp`, `Model.hpp`, `<cuda_runtime.h>`, `<algorithm>`, `<cstdlib>`, `<string>`, and move `splitTokenOne`, `enqueueTokenSplit`, `enqueuePrefillSplit`. Remove them from `MuseGpu.cu`. Do not change behavior or signatures in this task.

- [ ] **Step 2: Build and run the existing split gates.**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongPrefillTest.SplitRingParityUsesTensorCore:MuseLongPrefillGate.AnswersOverChunk:MuseSplitTest.OneCardVsSplit:MuseSplitTest.SplitIsOptIn'
```

Expected: all pass with the same logits and attention counters. The two-card split's one-card parity is still 49 Q+gate twins (the A change is not this branch).

- [ ] **Step 3: Check the translation-unit size and headers.**

```bash
wc -l src/cpp/core/cuda/muse/MuseGpu.cu src/cpp/core/cuda/muse/MuseGpuSplit.cu
./scripts/check_headers.sh
```

Expected: both under 2,000 lines; header check exit 0.

- [ ] **Step 4: Create the single feature commit.**

The branch has no commit yet. Stage the move and the design/plan files and create one one-line feature commit (the final task replaces the message with measured numbers):

```bash
git add src/cpp/core/cuda/muse/MuseGpu.cu src/cpp/core/cuda/muse/MuseGpuSplit.cu \
        docs/superpowers/specs/2026-12-30-muse-split-prefill-pipeline-design.md \
        docs/superpowers/plans/2026-12-30-muse-split-prefill-pipeline.md
git commit -m "muse: overlap split prefill stages on both cards"
./scripts/check_commit_msg.sh
```

---

### Task 2: Pipeline parity test, then the two-stage pipeline

**Files:**
- Modify: `include/gpu/MuseGpu.hpp` (`Resident` counters; `enqueuePrefill` event parameter)
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (event record after the hidden copy)
- Modify: `src/cpp/core/cuda/muse/MuseGpuSplit.cu` (pipeline implementation; counters; env)
- Modify: `include/Model.hpp`, `src/cpp/core/ModelForwardMuse.cpp` (getter and no-CUDA stub)
- Modify: `src/cpp/core/cuda/gemm/GemmDispatch.cu` (per-device int8 fixup scratch)
- Modify: `unit_tests/MuseLongPrefillTest.cpp` (new pipeline parity test)

**Interfaces:**
- `void *handoffCopied = nullptr` is the last parameter of `musegpu::enqueuePrefill`; the .cu casts it to `cudaEvent_t *` and records it after the non-first-stage `cudaMemcpyAsync(R.bHidden, hiddenIn, ...)`.
- `Resident::splitPipelineChunks` and `Resident::splitSequentialChunks` are `uint64_t`, incremented once per chunk in the two `enqueuePrefillSplit` paths.
- `Model::debugMuseSplitPipelineChunks() const` returns `std::pair<uint64_t,uint64_t>` `{pipeline, sequential}`; no-CUDA stub `{0,0}`.
- `TINYCODER_MUSE_SPLIT_PIPELINE=0` restores the existing sequential path; unset means pipeline.
- `GemmDispatch.cu` keeps `g_fixup`/`g_fixupBytes` as thread_local arrays indexed by the current CUDA device; `g_yq` and `g_mvq` stay per-thread because the pipeline chunk path uses explicit-Q8 GEMM/GEMV and the automatic scratch is reached only by sequential paths.

- [ ] **Step 1: Write the failing pipeline parity test.**

Add this to `unit_tests/MuseLongPrefillTest.cpp`:

```cpp
    TEST_F(MuseLongPrefillTest, SplitPipelinePreservesLogits) {
        ScopedEnv pipe("TINYCODER_MUSE_SPLIT_PIPELINE");
        pipe.unset();
        // The cublas attention GEMM is not bit-reproducible across two runs on
        // this box (two sequential runs differ by maxAbs ~0.50).  This test
        // isolates the scheduler with the deterministic FMA attention and
        // int8 Q+gate paths; the default path is covered by the text gate and
        // the existing maxAbs 0.8/top-1 gates.
        ScopedEnv attn("TINYCODER_MUSE_ATTN_GEMM");
        attn.set("0");
        ScopedEnv f16("TINYCODER_MUSE_FP16");
        f16.set("0");
        // 128-token chunks keep the first chunk below the 256-token materialized
        // attention threshold, so both arms stay on the deterministic FMA path
        // and the scheduler can be compared bit-for-bit.
        ScopedEnv chunk("TINYCODER_MUSE_CHUNK");
        chunk.set("128");
        std::string err;
        tinycoder::Model m;
        ASSERT_TRUE(loadSplit(m, err)) << err;
        const std::vector<int32_t> tokens(2600u, 1);

        m.clearKVCache();
        const auto before = m.debugMuseSplitPipelineChunks();
        auto logitsPipe = m.forward(tokens, false);
        const auto after = m.debugMuseSplitPipelineChunks();
        ASSERT_GE(logitsPipe.size(), m.config().vocabSize);
        EXPECT_EQ(after.first - before.first, 20u);
        EXPECT_EQ(after.second - before.second, 0u);

        m.clearKVCache();
        const auto beforeSeq = m.debugMuseSplitPipelineChunks();
        pipe.set("0");
        auto logitsSeq = m.forward(tokens, false);
        pipe.unset();
        const auto afterSeq = m.debugMuseSplitPipelineChunks();
        ASSERT_GE(logitsSeq.size(), m.config().vocabSize);
        EXPECT_EQ(afterSeq.first - beforeSeq.first, 0u);
        EXPECT_EQ(afterSeq.second - beforeSeq.second, 20u);

        bool identical = true;
        bool finite = true;
        float maxAbs = 0.0f;
        size_t diffCount = 0;
        for (size_t i = 0; i < m.config().vocabSize; ++i) {
            if (!std::isfinite(logitsPipe.get(i)) || !std::isfinite(logitsSeq.get(i)))
                finite = false;
            if (logitsPipe.get(i) != logitsSeq.get(i)) {
                identical = false;
                ++diffCount;
            }
            maxAbs = std::max(maxAbs, std::fabs(logitsPipe.get(i) - logitsSeq.get(i)));
        }
        std::printf("[MuseLongPrefillTest] pipeline diff=%zu maxAbs=%.8f\n", diffCount,
                    static_cast<double>(maxAbs));
        EXPECT_TRUE(finite);
        EXPECT_TRUE(identical);
        m.clearKVCache();
    }
```

- [ ] **Step 2: Run it and confirm it fails because the pipeline/getter do not exist.**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test --gtest_filter='MuseLongPrefillTest.SplitPipelinePreservesLogits'
```

Expected before implementation: build failure for the missing getter (or, if the getter stub is present, the counter assertion fails because the default path is still sequential).

- [ ] **Step 3: Implement the host-event handoff, counters, getter and pipeline.**

- In `Resident`, add `uint64_t splitPipelineChunks = 0; uint64_t splitSequentialChunks = 0;`.
- In `enqueuePrefill`'s declaration and definition, add `void *handoffCopied = nullptr`. After the hidden copy, record it on `st` as a `cudaEvent_t *`; return an error if `cudaEventRecord` fails.
- In `MuseGpuSplit.cu`, add the env gate and the pipeline branch. The pipeline creates `hiddenReady` on card 0 and `copyDone` on card 1 with `cudaEventDisableTiming`. For each chunk:
  - stage 0: run R0 with `lastStage=false`; record `hiddenReady` on R0's stream; host `cudaEventSynchronize(hiddenReady)` so the stage-0 hidden is complete before the peer copy;
  - stage 1: run R1 with `firstStage=false`, `hiddenIn=R0.bHidden`, `lastStage=(done + m32 >= n)`, `logitsLast` only when that stage is final, and `handoffCopied=&copyDone`; host `cudaEventSynchronize(copyDone)` before the next stage-0 chunk.
  The host waits are on the stage-0 hidden and the stage-1 copy, not on the stage-1 layers; stage 1's layers still overlap the next stage 0.
- If a tail remains after the chunk loop, run `splitTokenOne`; the final R1 call with no tail owns the final logits, with a tail the tail owns them.
- In `GemmDispatch.cu`, make the stream-k fixup scratch per device (`thread_local` arrays indexed by the current CUDA device) and use the current device's fixup in `int8GemmLaunch`. The two cards run from one host thread in the pipeline, so the old single per-thread pointer let the two int8 GEMMs share card 0's fixup. Leave `g_yq`/`g_mvq` per-thread: the pipeline chunk path uses the explicit-Q8 entry points, the stage-1 final head/token tail uses `int8GemvQ8`, and the automatic `int8Gemm`/`int8Gemv` paths that use those scratch buffers are reached only by the sequential all-logits verification.
- Increment `R0.splitPipelineChunks` in the pipeline path and `R0.splitSequentialChunks` in the sequential path, per chunk. Tail tokens are not counted.
- Add the `Model::debugMuseSplitPipelineChunks()` getter in `ModelForwardMuse.cpp` and its no-CUDA stub in `include/Model.hpp`; sum the split R0/R1 counters.
- Destroy both events on every exit path (success and error) and restore the caller's device.

- [ ] **Step 4: Run the new test and the existing pipeline-sensitive gates.**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongPrefillTest.SplitPipelinePreservesLogits:MuseLongPrefillTest.SplitRingParityUsesTensorCore:MuseLongPrefillGate.AnswersOverChunk:MuseSplitTest.OneCardVsSplit:MuseSplitTest.SplitIsOptIn'
```

Expected: the pipeline test's two counter pairs are `20/0` and `0/20`; all vocab logits are bit-identical; the existing split gates still pass.

- [ ] **Step 5: Amend the single feature commit.**

```bash
git add include/gpu/MuseGpu.hpp include/Model.hpp src/cpp/core/ModelForwardMuse.cpp \
        src/cpp/core/cuda/muse/MuseGpu.cu src/cpp/core/cuda/muse/MuseGpuSplit.cu \
        src/cpp/core/cuda/gemm/GemmDispatch.cu unit_tests/MuseLongPrefillTest.cpp
git commit --amend --no-edit
./scripts/check_commit_msg.sh
```

---

### Task 3: Guard DFlash/verification, document the env, and measure

**Files:**
- Modify: `ENVIRONMENT.md` (`TINYCODER_MUSE_SPLIT_PIPELINE`)
- Modify: `README.md` (current-state Muse split method sentence; no date/changelog paragraph)
- Modify: `MODELS.md` (current-state split/prefill description)
- Modify: `unit_tests/DFlashGpuTest.cpp` (pin the one-card reference to card 0)
- Measure: `/tmp/pipeline_after.log` (not committed)

**Interfaces:**
- Consumes: the Task 2 env and pipeline.
- Produces: the documented, gated pipeline; the benchmark evidence for the final commit message.

- [ ] **Step 1: Write the env documentation.**

Add a row to `ENVIRONMENT.md`: `TINYCODER_MUSE_SPLIT_PIPELINE`: `1` opts into the two-stage 26/26 chunk pipeline; unset/`0` is the measured default and keeps the sequential schedule (10.8k 650.6 vs 646.7 tok/s). Explain that DFlash taps and all-logits verification stay sequential regardless. Add the current-state sentence to the README Muse paragraph without adding a date-stamped history paragraph.

- [ ] **Step 2: Run the full Muse guard set, the sequential-only guards, and the text gate.**

```bash
MUSE=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
TINYCODER_MODEL_PATH="$MUSE" ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongPrefillTest.*:MuseLongPrefillGate.*:MuseLongContextTest.*:MuseSplitTest.*:MuseSplitLongPrefillTest.*:MuseResidentScratchTest.*:MuseAttentionKernelTest.*'
TINYCODER_MODEL_PATH="$MUSE" ./build-release/unit_tests/tinycoder_test --gtest_filter='MuseDflashGenerateTest.PromptOverChunkParity'
TINYCODER_MODEL_PATH="$MUSE" ./build-release/unit_tests/tinycoder_test --gtest_filter='ModelTest.SpeculativeGenerateGreedyParity'
./build-release/unit_tests/int8_gemm_parity "$MUSE" --seqlen 1,8,64,128
./build-release/unit_tests/gemv_decode_parity "$MUSE"
./build-release/unit_tests/int8_gemm_shape_probe
./scripts/text_gate.sh muse
```

Expected: the long/split set passes including `MuseLongContextTest` (the no-tail 2048 case) and the opt-in pipeline parity test; the DFlash over-chunk test and speculative parity pass; the int8 GEMM parity is 15 verified / 9 skipped / 0 outside, the GEMV parity 6 / 0, and the shape probe 9 / 0; both text-gate rows pass.

- [ ] **Step 3: Measure before/after on the same box.**

```bash
TINYCODER_MUSE_SPLIT_PIPELINE=0 ./scripts/muse_long_bench.sh > /tmp/pipeline_off.log 2>&1
TINYCODER_MUSE_SPLIT_PIPELINE=1 ./scripts/muse_long_bench.sh > /tmp/pipeline_on.log 2>&1
```

Measured result: sequential 650.6 +/- 2.3 tok/s (16,599.2 ms) against pipeline 646.7 +/- 1.1 tok/s (16,700.4 ms); both cards were active (34% / 62%) at a mid-prefill sample. The pipeline loses 0.6%, so the default is sequential and `TINYCODER_MUSE_SPLIT_PIPELINE=1` is opt-in. The C1 chunk pipeline did not pay; C2 tensor parallelism is the next lever and needs a new design.

- [ ] **Step 4: Check the one-card row with alternating pairs if clocks moved.**

```bash
for i in 1 2 3; do
  ./build-release/benchmarks/tinycoder_bench \
    --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
    --n-prompts 512 --n-gen 128 --reps 1 --threads 36
done
```

Measured one-card: pp512 889.6 / 887.1 / 879.5, tg128 64.82 / 64.46 / 64.25 against the published 881.8 / 66.3. Prefill is within/above; decode is below, consistent with the box drift. The published row was not rewritten. The one-card reference in `MuseSplitTest` is pinned to card 0.

- [ ] **Step 5: Amend the feature commit with the docs.**

```bash
git add ENVIRONMENT.md README.md MODELS.md unit_tests/DFlashGpuTest.cpp
git commit --amend --no-edit
./scripts/check_commit_msg.sh
```

---

### Task 4: Final gates, final review, and handoff

**Files:**
- Modify: the feature commit message only (then no further source changes unless the review finds an Important issue).

- [ ] **Step 1: Run the full correctness set on the final tree.**

```bash
./scripts/text_gate.sh muse
./scripts/check_headers.sh
wc -l src/cpp/core/cuda/muse/MuseGpu.cu src/cpp/core/cuda/muse/MuseGpuSplit.cu
./build-release/unit_tests/tinycoder_test
./build-release/unit_tests/tiny_logits_probe \
  /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  "def hello():"
```

Expected: text gate passes; 304 headers canonical; the Muse files under 2,000 lines (GemmDispatch.cu is 2,061, pre-existing 2,048 plus the per-device fixup); full suite 0 failed; logits top-5 `72, 13266, 677, 1102, 220`.

- [ ] **Step 2: Clean warning-free Release build.**

```bash
rm -rf /tmp/warn-build
cmake -B /tmp/warn-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/warn-build -j 20 > /tmp/warn-build.log 2>&1 || { echo BUILD FAILED; exit 1; }
grep -nE 'warning:|warning #' /tmp/warn-build.log || echo 'no warnings'
```

- [ ] **Step 3: Replace the one-line commit message with the measured result.**

Use the measured negative result, e.g. `muse: per-device int8 fixup; opt-in split pipeline (10.8k 650.6->646.7 no gain)`, at most 255 characters, no body. Run `./scripts/check_commit_msg.sh`.

- [ ] **Step 4: Request the whole-branch review and act on Critical/Important findings.**

Use `superpowers:requesting-code-review` with the review package, the design/plan paths, the plan's Review Focus verbatim, and the ledger rulings. Fix Critical/Important with a TDD test; defer minors. Do not dispatch a re-review; record the fix tests and suite result.

- [ ] **Step 5: Finish.**

Use `superpowers:finishing-a-development-branch`; report the final commit, measured numbers, gates, review fixes, rulings and deferred minors. The service is currently stopped; tell the user it must be rebuilt/started against the new commit. Do not push.
