# Dense Qwen2/Qwen3 Two-Card Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the two-card layer pipeline for the five dense qwen2/qwen3 rows (`1.5B q2_k/iq3_xxs`, `7B iq2_s/iq3_xxs`, Cascade-14B), with a per-process two-card proof, no single-card fallback, and the existing benchmark protocol. Do not publish the page.

**Architecture:** Split the dense `GPUModel` forward into a stage that owns a contiguous layer range. Stage 0 runs the embedding and its layers and returns hidden state; stage 1 takes host hidden state, runs the remaining layers and the final norm/head, and returns logits. The two stages run on dedicated per-device worker threads and hand the activation over pinned host memory. `TINYCODER_GPUS=2` selects the pipeline for qwen2/qwen3 only. All other architectures remain on their existing path.

**Tech Stack:** C++20, CUDA, existing `GPUModel` kernels, existing audit parser and benchmark runner, CMake, Python `unittest`.

**Spec:** [2027-01-02-all-models-two-card-benchmark-design.md](../specs/2027-01-02-all-models-two-card-benchmark-design.md)

## Scope boundary

This plan covers only five rows: the four Qwen2.5 dense rows and the Cascade-14B qwen3
row. The qwen35/qwen35moe family (Qwen3.5-4B, Bonsai x2, Ornith-9B, Ornith-35B,
Qwen3.8-27B EXL3) gets its own plan because its recurrent layer pattern, native
EXL3/Prism weights and host-expert staging need different stage rules. Gemma4,
Deepseek2, Dory2 and Inkling remain for the resident/graph plan. The 20-row runner
already contains all of them; this plan makes only the five dense rows pass the
audit.

## Global Constraints

- Both engines on every row use both physical cards: `CUDA_VISIBLE_DEVICES=0,1`.
- TinyCoder's two-card mode is explicit: `TINYCODER_GPUS=2`.
- Every warmup and every measured pair is a separate process and must carry its own
  completed-forward proof.
- No silent single-card fallback under `TINYCODER_GPUS=2`. A stage failure fails the
  request; it must not continue on the CPU or card 0.
- Stage 0 and stage 1 run on dedicated host threads with distinct CUDA devices,
  streams and cuBLAS handles.
- The handoff carries the exact hidden state for every row, including all-logits
  verification batches.
- The pipeline preserves the row's existing speculation setting; all-logits batches
  and cache truncation must operate on both stages.
- Single-card paths, 11 GB pages, 3090 rows and the published benchmark page stay
  unchanged until the later measurement plan.
- Every new source file carries the canonical project header. Source files exceeding
  2,000 lines are split along dependency boundaries.
- Commit messages are one line, English, subject only. Do not push. Squash the
  task commits into the eventual feature commit.

## Review Focus

- A stage must not reuse the previous stage's KV position, hidden state or prefill
  length; a stale position would make a second request silently wrong.
- The split must keep the same per-layer arithmetic: stage 0 + stage 1 logits must
  match a one-card logits run on the same model before assuming speed.
- The qwen2/qwen3 decode graph and partial-offload paths must not be captured or
  invoked with the wrong layer count, embedding mode or head mode.
- A failed stage must not fall through to `Model`'s CPU fallback.
- All-logits verification and truncation must cover both KV caches.
- `ModelGPU.cpp` must stay below 2,000 lines; extract the adapter rather than grow it.

## File Structure

- `src/cpp/core/ModelGPUAdapter.hpp` — extracted `ModelGPUAdapter` declaration after the
  pure movement; stage range and stage forward additions.
- `src/cpp/core/ModelGPUAdapter.cpp` — extracted adapter implementation and its
  helpers.
- `src/cpp/core/ModelGPU.cpp` — keeps the model-level GPU state, upload/forward
  integration, and chooses the pipeline.
- `src/cpp/core/ModelGPUTwoCard.cpp` — new two-stage coordinator and its worker
  threads.
- `include/GPUCompute.hpp` — `StageSpec` and stage forward API on `GPUModel`.
- `src/cpp/core/cuda/forward/GPUComputeForward.cu` — dense stage hidden input,
  embedding/head flags and position.
- `include/Model.hpp` — pipeline state/lifecycle hooks.
- `scripts/twocard_audit.py` and `scripts/tests/test_twocard_audit.py` — generic
  pipeline proof pattern.
- `scripts/text_gate.sh` — audited `2card` entries for the five dense rows.

---

### Task 1: Extract `ModelGPUAdapter` into its own translation unit

**Files:**
- Create: `src/cpp/core/ModelGPUAdapter.hpp`
- Create: `src/cpp/core/ModelGPUAdapter.cpp`
- Modify: `src/cpp/core/ModelGPU.cpp`
- Modify: `CMakeLists.txt` or the core source list where `ModelGPU.cpp` is listed

**Interfaces:**
- Produces: the same `ModelGPUAdapter` class and helpers, now includable by a second
  translation unit.
- Consumes: the existing model/GPU headers.

- [ ] **Step 1: Move the adapter and its helper functions**

Move the `ModelGPUAdapter` class, its `typeBlockBytes`/`toDeviceMatrix`/Prism helpers and
any other file-local helpers it needs into `ModelGPUAdapter.cpp`. Put the class
declaration (or the minimal declaration the new coordinator needs) in
`ModelGPUAdapter.hpp`. Include the header from `ModelGPUAdapter.cpp` and
`ModelGPU.cpp`.

This is a pure movement: no arithmetic, algorithm or error text changes. Keep the
`Model` friendship and include set correct.

- [ ] **Step 2: Add the new translation unit to the build**

Add `ModelGPUAdapter.cpp` to the same target as `ModelGPU.cpp`. Check the target name
in the CMake source list before editing.

- [ ] **Step 3: Verify the movement**

Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_bench tiny_logits_probe -j 20 || { echo BUILD FAILED; exit 1; }
./build-release/unit_tests/tiny_logits_probe /data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf "def hello():"
wc -l src/cpp/core/ModelGPU.cpp
```

Expected: build exit 0; the probe still prints top-1 id/top-5 from the existing
gate; `ModelGPU.cpp` is below 2,000 lines. Run the unit suite and
`./scripts/check_headers.sh`.

- [ ] **Step 4: Commit**

```bash
git add src/cpp/core/ModelGPUAdapter.hpp src/cpp/core/ModelGPUAdapter.cpp src/cpp/core/ModelGPU.cpp CMakeLists.txt
git commit -m "gpu: extract the model GPU adapter"
```

For the CMake path, commit the actual file that lists `ModelGPU.cpp`; do not add an
unused file.

---

### Task 2: Teach the audit parser the generic pipeline proof

**Files:**
- Modify: `scripts/twocard_audit.py`
- Modify: `scripts/tests/test_twocard_audit.py`

**Interfaces:**
- Consumes: a line emitted by the new pipeline after a completed two-card forward.
- Produces: `--kind tinycoder` accepts `[pipeline] two-card forward complete: N cards, card 0 layers [A,B), card 1 layers [B,C)` with N >= 2, A=0, 0 < B < C, along with the existing Qwen4/Muse proofs.

- [ ] **Step 1: Add the failing fixtures**

Add tests for:
- `[pipeline] two-card forward complete: 2 cards, card 0 layers [0,14), card 1 layers [14,28)` passes.
- A one-card pipeline line (`1 cards`) fails.
- A line with an empty card-0 or card-1 range fails.
- A pipeline success followed by a fallback diagnostic fails.
- A build/setup line without a completed-forward line fails.

Use the same subprocess/CLI pattern as the existing audit tests.

- [ ] **Step 2: Run the tests and verify the pipeline cases fail**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_twocard_audit.py' -v`  
Expected: the new cases fail because the parser does not know the pipeline proof.

- [ ] **Step 3: Add the pattern and test**

Add:

```python
PIPELINE_FORWARD = re.compile(
    r"\[pipeline\] two-card forward complete: ([2-9]\d*) cards, "
    r"card 0 layers \[(\d+),(\d+)\), card 1 layers \[(\d+),(\d+)\)")
```

Parse the five integers and pass only when the card count is at least 2,
the first range starts at 0, and both ranges are non-empty and contiguous
(A < B < C). Reject malformed or empty ranges. Use the same no-fallback rule as
Qwen4/Muse. Keep the existing patterns intact.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_twocard_audit.py' -v`  
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/twocard_audit.py scripts/tests/test_twocard_audit.py
git commit -m "bench: audit the generic two-card pipeline proof"
```

---

### Task 3: Add the dense `GPUModel` stage API

**Files:**
- Modify: `include/GPUCompute.hpp`
- Modify: `src/cpp/core/cuda/forward/GPUComputeForward.cu`

**Interfaces:**
- Produces:
  ```cpp
  struct StageSpec {
      uint32_t firstLayer = 0;
      uint32_t layerCount = 0;
      bool runEmbedding = true;
      bool runHead = true;
      bool fromHidden = false;
  };
  bool GPUModel::forwardStage(const std::vector<int32_t> &tokens,
                              const float *hiddenIn, uint32_t position,
                              bool computeAllLogits, float *hiddenOut,
                              float *logitsOut, std::string &err);
  ```
- Produces: `GPUModel::upload` accepts a `StageSpec` (defaulting to the full current
  behavior), and `GPUModel::setKvPosition(uint32_t)`.

- [ ] **Step 1: Add the stage specification and API**

Add `StageSpec` to `include/GPUCompute.hpp`. Add an overload or a defaulted
`StageSpec` parameter to `upload` so the existing full-model call sites compile
unchanged. Add `forwardStage` and `setKvPosition`.

For the dense qwen2/qwen3 path (`geom_.architecture == 0`):

- `runEmbedding == false` and `fromHidden == true` copies `hiddenIn` into the GPU
  hidden buffer for all rows and skips the token-embedding gather.
- `runHead == false` returns after the stage's layers and leaves the hidden state
  for `copyHiddenOut`; it must not run the final norm or LM head.
- `runHead == true` with a full stage layer range runs the final norm and LM head.
- The stage position is the supplied `position`; the model's KV position advances
  only for the rows in this stage.
- Disable stage decode graph capture whenever `fromHidden` or `runHead == false` is
  set; eager dispatch is the correctness-first path.

- [ ] **Step 2: Verify the API compiles and the one-card path is unchanged**

This task has no isolated GPU probe: the stage API's first executable end-to-end
gate is the integrated probe in Task 5. The task gate is a clean compile plus the
existing one-card logits probe on both dense checkpoints, so the new defaulted
parameters cannot change the existing path.

Run:

```bash
cmake --build build-release --target tinycoder_core tiny_logits_probe -j 20 || { echo BUILD FAILED; exit 1; }
./build-release/unit_tests/tiny_logits_probe /data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf "def hello():"
```

Expected: build exit 0; the probe still prints top-1 id and top-5 from the one-card
gate. Do not claim the stage path works until Task 5's integrated probe.

- [ ] **Step 3: Commit**

```bash
git add include/GPUCompute.hpp src/cpp/core/cuda/forward/GPUComputeForward.cu
git commit -m "gpu: add dense two-card stage APIs"
```

---

### Task 4: Add stage ranges to `ModelGPUAdapter`

**Files:**
- Modify: `src/cpp/core/ModelGPUAdapter.hpp`
- Modify: `src/cpp/core/ModelGPUAdapter.cpp`

**Interfaces:**
- Consumes: Task 3's `StageSpec`, `forwardStage`, `setKvPosition`.
- Produces: `ModelGPUAdapter` can upload/run a contiguous layer range with the chosen
  embedding/head mode; its existing full upload remains the default.

- [ ] **Step 1: Parameterize the upload range**

Add a `StageSpec` to the adapter. Where it builds `deviceLayers` from `m.layers_`,
start at `firstLayer`, stop after `layerCount`, and set the `GPUModel` geometry's layer
count/partial mode from the placement. For stage 1, set the model geometry's layer
count to the stage count (the dense path has no cross-layer global pattern) and use
the stage's head. For stage 0, keep the full model layer count while uploading only
the prefix so `fullOffload` is false and the forward stops after the stage.

The stage upload must not run the full-model fit planner: the explicit range is the
plan. It must still reserve K/V, scratch and the LM-head copy on the stage that owns
the head. Stage 1 must upload the embedding table only as the tied/head source.

Do not let the extra free VRAM per stage change the per-layer kernel route. Compute
the one-card FP16-twin set first and give each stage exactly the twins for its layer
range; the Qwen3 Cascade row's 22-of-40 twin budget must remain the one-card budget,
not grow because the stage has more free memory. If a layer is not twinned on one
card, it must use the same int8 route on its stage. Stage 1 must also allocate the
full all-logits scratch rather than the one-row logits optimization, so the dense
rows' default speculative verification remains supported on both stages. The plan
must not claim speculation is preserved if either stage drops it.

- [ ] **Step 2: Add the stage forward**

Add `forwardStage` that calls `gpu_.forwardStage` with the stage hidden input and
position. Use the existing CUDA-fault latch and session status. A stage failure is a
failure, not a CPU fallback.

- [ ] **Step 3: Add `clear`/`truncate`/`setKvPosition` plumbing**

Expose the stage-local operations the coordinator needs: clear, truncate, set position
and copy the hidden result. The stage threads must own those operations.

- [ ] **Step 4: Verify there is no full-model path regression**

Build and run the existing one-card `tiny_logits_probe` on the 1.5B and 7B qwen2.5
checkpoints. The default path must remain unchanged. Run the unit suite.

- [ ] **Step 5: Commit**

```bash
git add src/cpp/core/ModelGPUAdapter.hpp src/cpp/core/ModelGPUAdapter.cpp
git commit -m "gpu: split adapter uploads into layer stages"
```

---

### Task 5: Add the two-stage coordinator and Model integration

**Files:**
- Create: `src/cpp/core/ModelGPUTwoCard.cpp`
- Modify: `include/Model.hpp`
- Modify: `src/cpp/core/ModelGPU.cpp`
- Modify: the core source list

**Interfaces:**
- Consumes: two `ModelGPUAdapter` stages, `StageSpec`, and the hidden host buffers.
- Produces: `TINYCODER_GPUS=2` on qwen2/qwen3 uses stage 0 then stage 1 for every
  forward; `Model::forward` receives the final logits. The pipeline owns both stage
  workers, both K/V states and the host handoff.

- [ ] **Step 1: Build the coordinator**

Create a coordinator that owns two adapters and one worker thread per card. Each
worker selects its device and creates its stream/cuBLAS context before upload. It
sends work to the workers, receives the stage status, and hands the host hidden
buffer from stage 0 to stage 1. The handoff copies `[rowCount, hiddenSize]` floats
exactly; prefill and decode use the same path.

The coordinator snapshots the stage positions for the request and advances them only
after both stages succeed. On any stage failure it leaves the request failed; it must
not run stage 1 on the CPU or card 0.

- [ ] **Step 2: Add Model lifecycle integration**

`Model::gpuUploadIfEnabled` builds the two stages when `TINYCODER_GPUS=2` and the
architecture is qwen2 or qwen3. `Model::gpuForward` routes to the coordinator.
`gpuClearKV`, `gpuTruncateKV` and any recurrent-state hooks operate on both stages.
`Model::forward` must not fall through to the existing CPU/one-card path after a
two-card stage failure.

Under `TINYCODER_GPUS=2`, an architecture that is not Qwen4, Muse, qwen2 or qwen3
must fail at load/upload/forward with a clear "two-card path not implemented for
this architecture" error. It must not continue on the existing single-card path;
Qwen4 and Muse keep their own two-card modes. This central refusal is what makes
the Plan 2 boundary fail closed instead of relying on the benchmark audit to catch
a one-card run later.

The coordinator emits exactly one proof line after its first completed two-card
forward, with the actual stage ranges:

```text
[pipeline] two-card forward complete: 2 cards, card 0 layers [0,K), card 1 layers [K,N)
```

The line is emitted after the stage-1 head result, not at upload. K and N come from
the coordinator's resolved split, and the parser's non-empty/contiguous-range checks
must accept it.

- [ ] **Step 3: Support all-logits and truncation**

A verification batch must run all rows through both stages and return all logits.
`truncateKV` must truncate both stage caches. A speculative draft rejection must
restore both positions and both caches. Disable only the stage decode graph, not the
speculation mechanism.

- [ ] **Step 4: Build and verify the integration**

Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_bench tiny_logits_probe -j 20 || { echo BUILD FAILED; exit 1; }
TINYCODER_GPUS=2 ./build-release/unit_tests/tiny_logits_probe /data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf "def hello():"
```

Expected: the probe reaches stage 1, prints the proof line, and produces the same
top-1/top-5 as the one-card gate. Then run the audit on the log. Repeat with a
one-card `CUDA_VISIBLE_DEVICES=0` and verify the auditor rejects it.

- [ ] **Step 5: Commit**

```bash
git add src/cpp/core/ModelGPUTwoCard.cpp include/Model.hpp src/cpp/core/ModelGPU.cpp CMakeLists.txt
git commit -m "gpu: run dense models as two layer stages"
```

---

### Task 6: Gate and enable the five dense rows

**Files:**
- Modify: `scripts/text_gate.sh`
- Modify: `scripts/twocard_bench_all.sh` (gate labels only if needed)
- Create: `.superpowers/sdd/2027-01-02-two-card-dense-pipeline/progress.md`

**Interfaces:**
- Consumes: the new pipeline proof and existing audit.
- Produces: audited `2card` gate entries for the five dense rows and a recorded
  verification boundary. The page is not updated.

- [ ] **Step 1: Add audited gates**

Add `2card` entries for:
- `qwen25-1.5b-q2k`
- `qwen25-1.5b-iq3xxs`
- `qwen25-7b-iq2s`
- `qwen25-7b-iq3xxs`
- `nemotron-cascade-14b`

Each uses `TINYCODER_GPUS=2` and a label containing `2card`. Update the runner's gate
filters only if a new label is required.

- [ ] **Step 2: Run parity and text gates**

For at least the 1.5B and 7B qwen2.5 rows and Cascade-14B, run:
- `tiny_logits_probe` with one card and with two cards; compare top-1/top-5 and
  finite long-prompt logits.
- a one-card/two-card greedy continuation comparison for the same prompt with
  `TINYCODER_DUMP_TOKENS=1`; they must emit the same token ids for at least 32
  generated tokens. A mismatch is a gate failure, not a report-only note.
- A speculative decode run with `TINYCODER_SPEC_DBG=1` must produce both an accepted
  (`acc > 0`) and a rejected (`acc < K`) proposal in at least one 32-token generation,
  proving both KV stages were truncated and then continued. If the chosen prompt
  never rejects, use a deterministic prompt/checkpoint pair from the existing
  speculative gates rather than claiming the rollback path ran.
- a >=45-token prompt.
- `./scripts/text_gate.sh '<2card label>'`.
- The existing unit suite and `two_card_smoke`.

- [ ] **Step 3: Run the harness smoke**

Run:

```bash
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh qwen25-1.5b-q2k
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh qwen25-7b-iq2s
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh nemotron-cascade-14b
```

Expected: exit 0 and a passing TinyCoder and llama audit for each. `PAIRS=0` is a
warmup-only smoke; do not publish numbers.

- [ ] **Step 4: Verify an unsupported architecture fails closed**

Run one non-dense row with `TINYCODER_GPUS=2` (for example `dory2-4b`) and verify
the load/forward fails with the clear two-card-not-implemented error, not a
single-card timing row. Record it; it is the Plan 2 boundary, not a regression.

- [ ] **Step 5: Record evidence**

Write the plan-scoped evidence with the one-card/two-card logits comparison,
gate results, smoke audits, and the explicit statement that the other 11 rows still
fail the two-card audit until later plans. Do not edit the page.

- [ ] **Step 6: Commit**

```bash
git add scripts/text_gate.sh scripts/twocard_bench_all.sh .superpowers/sdd/2027-01-02-two-card-dense-pipeline/progress.md
git commit -m "bench: gate the dense two-card rows"
```

---

## What is left to the builder

- Exact layer split point for each dense checkpoint; keep it deterministic and choose
  it from the model's layer count (the dense layers are uniform).
- The exact stage-specific geometry for stage 1 (full model layer count vs stage
  count) and the KV-slot mapping; the five dense rows have no per-layer attention
  pattern, but the logits probe must prove that.
- The worker-thread command protocol and how `Model`'s existing GPU mutex/state
  interacts with it. Do not hold the model mutex across a stage handoff.
- Whether the dense stage-1 LM head needs a separate embedding upload for tied heads;
  upload it on stage 1 only.
- Whether the existing qwen2/qwen3 decode graph can be retained per stage; default to
  graph-off if not, and state it in the next benchmark row.

## Out of scope

- qwen35/qwen35moe, EXL3 and Prism rows (next plan).
- Gemma4, Deepseek2, Dory2 and Inkling (resident/graph plan).
- The full five-row measurement and page update (final plan).
- Any change to the one-card engine default.
