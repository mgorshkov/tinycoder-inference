# Qwen4 GPU LM Head (Stage 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put the qwen4 Q6_K LM head on a device-in/out GPU path and share it across the target token head, the target verification-batch head and the native MTP draft head, so the native qwen4 drafter no longer runs its LM head on the CPU.

**Architecture:** Add a tri-state qwen4 LM-head API on the qwen4 GPUModel and Model, backed by the existing per-card stream cache and `gemvDevice`/`gemmGrouped`. The target heads keep their hc head mixers on device and use newly created device rows; the MTP CPU block returns its one `headMix` row for the same GPU head. The target token graph gains a scratch-pointer signature so head allocations cannot silently invalidate its frozen pointers.

**Tech Stack:** C++20, CUDA 12.4, sm_75, existing qwen4 GPUModel/stream cache, tinycoder_bench, bash measurement scripts.

**Spec:** `docs/superpowers/specs/2026-12-21-qwen4-gpu-native-mtp-design.md`

## Global Constraints

- This container has no `/dev/nvidia*`; CUDA cannot initialize. Implement, compile, run the CPU/policy tests and scripts' no-GPU checks here. GPU parity, text-gate records and benchmark numbers are run on the two-card box; never fabricate them.
- Target box: 2x RTX 2080 Ti 22 GB, sm_75. Qwen4 checkpoint: `/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`.
- The checkpoint LM head is Q6_K (`output.weight`, vocab 248320, hidden 2048). The MTP CPU fallback uses `computeLmHeadRow`'s Q8_K representation. The shared GPU head uses `lmHead_` Q6_K.
- Target token/batch heads already use GPU `gemvStream` with host staging; the target baseline is not a CPU head. The MTP CPU head is the genuinely CPU LM head.
- The shared head status is `Qwen4LmHeadStatus { Ok, Refused, Error }`. Only `Refused` falls back; `Error` is fail-closed and poisons the qwen4 token runtime. Target fallback is `mm`/`gemvStream`; MTP fallback is `computeLmHeadRow`.
- The LM-head matrix must be resident in the stream cache. If it cannot fit, return `Refused`; do not take `gemmGrouped`'s implicit whole-matrix streaming path.
- `TINYCODER_QWEN4_GPU_HEAD` is off by default in Stage 1 (`=1` enables it). Never flip the default before the two-card parity and head-on benchmark pass.
- Gate policy: the pre-existing qwen4 GPU batched-prefill text failure is out of scope. Stage 1 requires fixed-prompt head-off/on token parity and reports the text gate unchanged. Stage 1 measurements are diagnostic; no new published benchmark row until the batched-prefill failure is fixed separately.
- One feature is one local commit; no per-task commits and no push. A feature commit has a one-line English message. The branch is a new local branch `qwen4-gpu-lm-head` from the current `qwen4-two-card` HEAD; carry the approved design doc into it.
- No warnings on any build; every `.cpp`/`.cu` stays at or below 2,000 lines. `GPUComputeStream.cu` is already 1,985 lines: only add the head-release call there and implement the head in `GPUComputeQwen4Head.cu`. Split a file by section if a task would cross the limit.
- Canonical file header on every new source/header; `./scripts/check_headers.sh` must pass.
- Full CPU suite must have 0 failed after every task that changes code; record the counts. The final commit message must pass `./scripts/check_commit_msg.sh`.
- Runnable methods stay in the repo (`scripts/`), not `/tmp`.

## Review Focus

- A target head change that moves the target's baseline `gemvStream` tokens; head-off/on greedy tokens must match, and the target must not regress.
- A head allocation/reallocation after the target token graph is captured; the scratch signature must drop the graph instead of replaying stale pointers, and the graph must not recapture every token because of the head.
- The MTP CPU Q8_K head vs the shared GPU Q6_K head: final target-verified tokens must match; draft acceptance may differ and must be visible in the measurement.
- A cache-tight run: the LM head must be resident or `Refused`; never silently stream the LM head through the new path or hide a CUDA error as a budget refusal.
- The pre-existing qwen4 batched-prefill text failure: it must be recorded unchanged, not treated as a Stage 1 regression and not used to publish a row.
- Target batch head N-row vs last-row semantics (`computeAllLogits` false/true), and MTP capture before the head.
- `Error` handling: subsequent qwen4 forwards must refuse via the token-runtime poison, not continue over uncertain device state.

---

### Task 1: GPU head contract, policy helpers and buffer declarations

**Files:**
- Create: `include/gpu/Qwen4Head.hpp`
- Modify: `include/GPUCompute.hpp` (include the head header; add q4 head buffer members)
- Modify: `include/GPUComputeQwen4.hpp` (declare the GPUModel head methods, scratch signature and head release)
- Modify: `include/Model.hpp` (declare the public Model head methods and request gate)
- Modify: `unit_tests/Qwen4TokenFrontApiTest.cpp`
- Test: `unit_tests/Qwen4TokenFrontApiTest.cpp`

**Interfaces:**
- Produces:
  - `enum class Qwen4LmHeadStatus { Ok, Refused, Error };`
  - `bool qwen4GpuHeadEnvEnabled(const char *value);`
  - `bool qwen4GpuHeadUsable(bool requested, bool deviceFront, bool dump, bool trace, bool hasLmHead);`
  - `Qwen4LmHeadStatus GPUModel::qwen4LmHeadDev(uint32_t nRows, const float *devHidden, uint32_t type, const uint8_t *hostW, uint32_t rowBytes, uint32_t rows, uint32_t cols, float *hostLogits, std::string &errMsg);`
  - `Qwen4LmHeadStatus GPUModel::qwen4LmHeadHost(uint32_t nRows, const float *hostHidden, uint32_t type, const uint8_t *hostW, uint32_t rowBytes, uint32_t rows, uint32_t cols, float *hostLogits, std::string &errMsg);`
  - `uint64_t GPUModel::qwen4GraphScratchSignature() const;`
  - `void GPUModel::qwen4HeadRelease();`
  - `Qwen4LmHeadStatus Model::qwen4GpuLmHeadDev(const float *devHidden, uint32_t nRows, float *hostLogits, std::string &errMsg);`
  - `Qwen4LmHeadStatus Model::qwen4GpuLmHeadHost(const float *hostHidden, uint32_t nRows, float *hostLogits, std::string &errMsg);`
  - `bool Model::qwen4GpuHeadRequested() const;`

- [ ] **Step 1: Write the failing policy and API tests**

Add to `unit_tests/Qwen4TokenFrontApiTest.cpp` under `#ifdef USE_CUDA`;
include `Model.hpp` for the public Model method signatures:

```cpp
TEST(Qwen4GpuHeadPolicy, EnvAndGate) {
    using tinycoder::gpu::qwen4GpuHeadEnvEnabled;
    using tinycoder::gpu::qwen4GpuHeadUsable;
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled(nullptr));
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled(""));
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled("0"));
    EXPECT_TRUE(qwen4GpuHeadEnvEnabled("1"));
    EXPECT_FALSE(qwen4GpuHeadEnvEnabled("2"));
    EXPECT_FALSE(qwen4GpuHeadUsable(false, true, false, false, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, false, false, false, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, true, true, false, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, true, false, true, true));
    EXPECT_FALSE(qwen4GpuHeadUsable(true, true, false, false, false));
    EXPECT_TRUE(qwen4GpuHeadUsable(true, true, false, false, true));
}
```

Add compile-time signatures for the new GPUModel/Model methods and the status enum. Use aliases for the exact parameter lists above and `static_assert(std::is_same_v<decltype(&...), Alias>)`. The `Model` methods are public, so `decltype(&tinycoder::Model::qwen4GpuLmHeadDev)` is legal.

- [ ] **Step 2: Run the test to verify it fails**

Run: `./build-release/unit_tests/tinycoder_test --gtest_filter='Qwen4GpuHeadPolicy.*:Qwen4TokenFrontApi.*' --gtest_color=no`

Expected: compilation fails because `gpu/Qwen4Head.hpp` and the helper names do not exist. (If the test target was not rebuilt, build `tinycoder_core tinycoder_test` first.)

- [ ] **Step 3: Add the contract and declarations**

Create `include/gpu/Qwen4Head.hpp` with the canonical header and:

```cpp
namespace tinycoder::gpu {
    enum class Qwen4LmHeadStatus { Ok, Refused, Error };
    inline bool qwen4GpuHeadEnvEnabled(const char *value) {
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }
    inline bool qwen4GpuHeadUsable(bool requested, bool deviceFront,
                                   bool dump, bool trace, bool hasLmHead) {
        return requested && deviceFront && !dump && !trace && hasLmHead;
    }
}
```

Add the head buffer members to the qwen4 private member block in
`include/GPUCompute.hpp`:

```cpp
float *q4LmHeadX_ = nullptr;
uint64_t q4LmHeadXCap_ = 0;
float *q4LmHeadLogits_ = nullptr;
uint64_t q4LmHeadLogitsCap_ = 0;
```

Declare the GPUModel methods in `include/GPUComputeQwen4.hpp` exactly as in
the Interfaces block. Declare the Model methods in `include/Model.hpp` public
section exactly as in the Interfaces block. Include `gpu/Qwen4Head.hpp` where
the enum is visible. Do not implement the GPU head methods yet.

- [ ] **Step 4: Run the policy tests and CPU build**

Run: `cmake --build build-release --target tinycoder_core tinycoder_test -j 20` then the focused test above.
Expected: PASS for the policy tests; the compile-time aliases pass.

- [ ] **Step 5: Stage the contract**

Do not commit. `git add` the new/modified files. The feature is committed once in Task 6.

---

### Task 2: GPU Q6_K LM head implementation and head probe

**Files:**
- Create: `src/cpp/core/cuda/forward/GPUComputeQwen4Head.cu`
- Modify: `src/cpp/core/cuda/forward/GPUComputeStream.cu` (call `qwen4HeadRelease()` from the stream-cache cleanup)
- Modify: `src/cpp/core/ModelForwardQwen4.cpp` (define the Model head methods and `qwen4GpuHeadRequested`)
- Modify: `unit_tests/CMakeLists.txt` (add the probe test under `ENABLE_CUDA`; the root CMake globs the new `.cu` automatically)
- Create: `unit_tests/Qwen4GpuHeadTest.cpp`
- Modify: `unit_tests/Qwen4TokenFrontApiTest.cpp` only if a signature needs adjustment

**Interfaces:**
- Consumes: Task 1's enum/API and GPUModel members, `lmHead_`, `qwen4GpuModel()`.
- Produces: working `GPUModel::qwen4LmHeadDev/Host`, `qwen4GraphScratchSignature`, `qwen4HeadRelease`, and the Model wrappers.

- [ ] **Step 1: Write the GPU head probe test**

Create `unit_tests/Qwen4GpuHeadTest.cpp` with the canonical header. The test
is under `#ifdef USE_CUDA` and skips without `TINYCODER_QWEN4_MODEL_PATH` or
a CUDA device. Load the qwen4 model using the same loader pattern as
`unit_tests/ModelTest.cpp`; take `const QuantizedMatrix &lm = model.debugGetLMHead();`
and a deterministic hidden row of `lm.cols` floats (`0.001f * (i % 17 - 8)`).
Compute the CPU reference with `lm.matMulVec`, then call
`model.qwen4GpuLmHeadHost(hidden.data(), 1, gpuLogits.data(), err)`.

Assertions:
- status is `gpu::Qwen4LmHeadStatus::Ok`;
- the top-1 index equals the CPU top-1;
- the top-5 index order equals the CPU top-5;
- print the max absolute logit difference as a diagnostic, not a hard
  tolerance gate (the end-to-end greedy token gate is authoritative).

Add the test to `unit_tests/CMakeLists.txt` in the same list as
`Qwen4TokenFrontApiTest.cpp`.

- [ ] **Step 2: Run the probe to verify it fails**

On the two-card box:
`TINYCODER_QWEN4_MODEL_PATH=/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ./build/unit_tests/tinycoder_test --gtest_filter='Qwen4GpuHead.*' --gtest_color=no`
Expected before implementation: link error for the undefined Model methods or `Error`/`Refused` status. In this container there is no CUDA device, so the test skips; mark the GPU gate blocked.

- [ ] **Step 3: Implement the head and buffers**

Implement in `GPUComputeQwen4Head.cu`:

1. `qwen4LmHeadDev`: validate `nRows`, `devHidden`, `hostLogits`, type/shape;
   resolve the LM head matrix into the stream cache using the same key and
   whole-matrix residency check as `gemvDevice`; if it does not fit the cache
   budget, return `Refused` (no implicit streaming); if the cache allocation or
   upload fails, return `Error`. Ensure `q4LmHeadLogits_` has
   `nRows*rows` floats (`cudaMalloc` failure -> `Error`). For `nRows == 1` call
   `gemvDevice` with `devHidden` and `q4LmHeadLogits_`; for `nRows > 1` call
   `gemmGrouped` with `m = nRows`, `devX = devHidden`, `devOut = q4LmHeadLogits_`.
   Copy `nRows*rows` floats to `hostLogits` and synchronize; a copy/sync failure
   is `Error`. Return `Ok`.
2. `qwen4LmHeadHost`: ensure `q4LmHeadX_` has `nRows*cols` floats; upload
   `hostHidden`; call `qwen4LmHeadDev` with that device pointer.
3. `qwen4GraphScratchSignature`: hash the current values of the shared scratch
   pointers the token graph can capture, including `streamW_`, `streamX_`,
   `streamO_`, `streamPinW_`, `streamPinX_`, `streamPinO_`, `streamRowIdxDev_`,
   `streamQ81_`, `streamMoeWgtDev_`, `moeAccDev_`, `q4LoInjDev_`, `q4QkvDev_`,
   `q4GdnBetaAlphaDev_`, `q4GdnBetaDev_`, `q4GdnDecayDev_`, `q4GdnFrontDev_`,
   `q4ShexpDev_`, `q4ShexpSgDev_`, `q4ShexpPin_` and `q8k_`. Use a 64-bit mix;
   include the pointer values so a reallocation always changes it.
4. `qwen4HeadRelease`: free `q4LmHeadX_`/`q4LmHeadLogits_` and zero the
   capacities. Call it from the existing qwen4 cleanup in
   `GPUComputeStream.cu`; do not grow that file beyond 2,000 lines.

Define `Model::qwen4GpuLmHeadDev/Host` and `Model::qwen4GpuHeadRequested` in
`ModelForwardQwen4.cpp`. `qwen4GpuHeadRequested` returns
`qwen4GpuHeadEnvEnabled(std::getenv("TINYCODER_QWEN4_GPU_HEAD")) &&
qwen4GpuRan_ && !lmHead_.empty()`. The Model wrappers compute `rowBytes` from
`lmHead_`'s block size/type size and forward to `qwen4GpuModel()`. Do not gate
the direct head methods on `qwen4GpuHeadRequested`; the probe calls them
directly.

- [ ] **Step 4: Run the probe and the CPU checks**

On the two-card box: run the probe; expected PASS (status `Ok`, top-5 order
matched). Here: `cmake --build build-release --target tinycoder_core tinycoder_test -j 20`;
run the CPU suite; expected 0 failed. Record the probe as blocked here.

- [ ] **Step 5: Stage**

`git add` the new file/CMake edits/Model methods; no commit.

---

### Task 3: Target token head and the graph scratch guard

**Files:**
- Modify: `src/cpp/core/ModelForwardQwen4.cpp` (target token head)
- Create: `src/cpp/core/ModelForwardQwen4TokenHead.hpp` (move the token output head section here so `ModelForwardQwen4.cpp` stays under 2,000 lines)
- Modify: `src/cpp/core/ModelForwardQwen4TokenGraph.hpp` (graph scratch signature in the key)
- Create: `scripts/qwen4_gpu_head_parity.sh`
- Modify: `unit_tests/Qwen4TokenFrontApiTest.cpp` only if an API changes

**Interfaces:**
- Consumes: Task 2's head methods/status and `qwen4GraphScratchSignature`.
- Produces: target token head GPU path with Refused fallback, Error poison, and a token graph key that drops on scratch-signature change.

- [ ] **Step 1: Write the parity script and make it fail before the wiring**

Create `scripts/qwen4_gpu_head_parity.sh` with the canonical header comment.
It must refuse without a visible CUDA device. Use the fixed prompt from
`scripts/qwen4_two_card_parity.sh` (`PROMPT=...`, `N_GEN=16`) and run:

```bash
env TINYCODER_GPUS=0 TINYCODER_SPEC=0 TINYCODER_DUMP_TOKENS=1 \
  TINYCODER_QWEN4_GPU_HEAD=0 "$BENCH" --model "$MODEL" --gpu \
  --prompt-text "$PROMPT" --n-gen "$N_GEN" --reps 1 --threads 36
env TINYCODER_GPUS=0 TINYCODER_SPEC=0 TINYCODER_DUMP_TOKENS=1 \
  TINYCODER_QWEN4_GPU_HEAD=1 "$BENCH" --model "$MODEL" --gpu \
  --prompt-text "$PROMPT" --n-gen "$N_GEN" --reps 1 --threads 36
```

The head-off and head-on runs must both exit 0 and print the same `[tokens]`
line. The head-on log must contain the new path log (Task 3 code will emit
`[qwen4] gpu head: target token rows=1`); the head-off log must not.

Run here: `bash -n scripts/qwen4_gpu_head_parity.sh` and run it without a GPU;
expected: bash syntax OK and a clear "no visible CUDA device" failure. On the
two-card box before Task 3's wiring, run it: expected the head-on arm fails the
`gpu head` log check (env ignored). That is the failing test.

- [ ] **Step 2: Add the target token head path**

Move the existing token output head block into the new
`ModelForwardQwen4TokenHead.hpp` and include it at the same point in
`forwardQwen4`; make these changes there:

- Build `const bool gpuHead = qwen4GpuHeadUsable(
  qwen4GpuHeadRequested(), tokenDevFront, !qw4Dump.empty(), qw4Trace,
  !lmHead_.empty());`.
- When `gpuHead`, call the existing `hcMix` lambda with `needHost=false` (null
  host mix/inject pointers); the head mix is in `q4MixDev_` via
  `qwen4GpuModel()->qwen4HcMixDevPtr()`.
- Call `qwen4GpuLmHeadDev(qwen4HcMixDevPtr(), 1, row, err)` for each needed
  token row. On `Ok`, use the row and emit the one-time
  `[qwen4] gpu head: target token rows=1` log.
- On `Refused`: recompute `hcMix` with `needHost=true` into the existing
  `headMix` vector and run the existing `mm` row. No poison.
- On `Error`: leave the ordinary `gpuFailed` path and call
  `gpu::qwen4TokenRuntimePoison()` so later qwen4 forwards refuse.
- Keep the CPU path unchanged when `!gpuHead`; keep the MTP-capture residual
  download before the head.

- [ ] **Step 3: Add the graph scratch guard**

Add `q4GraphScratchSignature` to `Q4TokenGraphState` and to the
`runCardRange` key comparison, reading
`qwen4GpuModel()->qwen4GraphScratchSignature()`. Also add a prepared gate in
the qwen4 runtime (ModelForwardQwen4.cpp): `qwen4GpuHeadMarkPrepared()` /
`qwen4GpuHeadPrepared()`, reset by `qwen4TokenRuntimeReset` (which Model
construction and `clearKVCache` already call). When
`qwen4GpuHeadRequested()` is true, token graph capture is allowed only after
one successful GPU head read; the target token, target batch and MTP head
paths call the mark on `Ok`. The first decode token warms the layer range and
runs the head; the next token may capture. If the signature changes later, the
graph is dropped and re-warmed.

- [ ] **Step 4: Run the privileged and CPU checks**

On the two-card box: run `scripts/qwen4_gpu_head_parity.sh`; expected the spec0
head-off/on tokens match and the head-on log contains the target-token path.
Run the token graph capture log check (no per-token recapture). Here: build
`tinycoder_core tinycoder_test`; run the CPU suite; expected 0 failed. Record
the GPU parity as blocked.

- [ ] **Step 5: Stage**

`git add` the target head/graph changes and the parity script; no commit.

---

### Task 4: Target verification-batch and prompt-prefill head

**Files:**
- Modify: `src/cpp/core/ModelForwardQwen4BatchLayers.hpp` (batch output head)
- Modify: `src/cpp/core/ModelForwardQwen4.cpp` only if the last-row helper needs a shared wrapper
- Modify: `scripts/qwen4_gpu_head_parity.sh` (extend to the default N-gram arm)

**Interfaces:**
- Consumes: Task 2's GPU head and Task 3's graph guard.
- Produces: target batch head for `computeAllLogits=true` (N rows) and `false` (last row only), with Refused fallback and Error poison.

- [ ] **Step 1: Extend the parity script for the batch arm**

Add a default N-gram head-off/on pair (no `TINYCODER_SPEC=0`) on the fixed
prompt, with `TINYCODER_QWEN4_GPU_HEAD=0/1`. Require equal `[tokens]` and the
head-on log to contain `[qwen4] gpu head: target batch` with a row count.
Also run the canonical default N-gram benchmark once per arm and require the
head-on log to show the verification-batch path. Here: `bash -n` only.

- [ ] **Step 2: Add the batch head GPU path**

In `ModelForwardQwen4BatchLayers.hpp`'s output head:

- Compute `gpuHead` with `qwen4GpuHeadUsable(qwen4GpuHeadRequested(), devFront,
  !qw4Dump.empty(), qw4Trace, !lmHead_.empty())`.
- When `gpuHead`, call the existing `hcMixBatch` with `needHost=false` for the
  head weights. If `computeAllLogits` is true, call
  `qwen4GpuLmHeadDev(q4MixDev_, N, logits.data(), err)`; otherwise call it with
  `q4MixDev_ + (N-1)*H`, `nRows=1`, and the single output row. Emit the
  one-time `[qwen4] gpu head: target batch rows=<N>` log (last-row and N-row
  forms may log separately).
- On `Refused`, call `hcMixBatch` again with `needHost=true` and use the
  existing `mm` row loop. On `Error`, set `gpuFailed` and call
  `gpu::qwen4TokenRuntimePoison()`.
- Keep the MTP capture of `resAll` before the head and keep the batch path's
  existing token-graph drop.

- [ ] **Step 3: Run the GPU batch and CPU checks**

On the two-card box: run the extended parity script and the head-on default
N-gram benchmark arm; expected tokens equal, target-batch log present, no new
graph capture per token. Here: compile `tinycoder_core tinycoder_test`, run the
CPU suite; record the GPU gate blocked.

- [ ] **Step 4: Stage**

`git add` the batch head/script changes; no commit.

---

### Task 5: Native MTP head on the shared GPU path

**Files:**
- Modify: `include/Model.hpp` (`mtpStepQwen4` signature with optional `headMixOut`)
- Modify: `src/cpp/core/ModelMtp.cpp` (`mtpStepQwen4`, `mtpDraft`)
- Modify: `scripts/qwen4_gpu_head_parity.sh` (native MTP arm)

**Interfaces:**
- Consumes: Task 2's `Model::qwen4GpuLmHeadHost`, Task 3/4's target heads and graph guard.
- Produces: native MTP draft logits from the GPU Q6_K head with Q8_K CPU fallback, Refused fallback and Error poison.

- [ ] **Step 1: Extend the parity script for native MTP**

Add `TINYCODER_SPEC_DRAFTER=mtp` head-off/on arms on the fixed prompt, without
`TINYCODER_SPEC=0`. Require the final `[tokens]` to match, the head-on log to
contain `[qwen4] gpu head: mtp rows=1`, and record the spec acceptance/draft
counts for both arms (they may differ between Q8_K and Q6_K). Here: `bash -n`
only.

- [ ] **Step 2: Add the failing MTP test expectation**

On the two-card box, before the wiring, run the native MTP head-on arm:
expected the final tokens match head-off (the env is ignored) but the
`gpu head: mtp` log is absent. That is the failing test. Record it.

- [ ] **Step 3: Split the MTP headMix and call the GPU head**

- Add an optional `float *headMixOut = nullptr` to `Model::mtpStepQwen4`. When
  `computeLogits` is true, compute the nextn headMix as today; if
  `headMixOut != nullptr`, copy the H-float row there and skip
  `computeLmHeadRow`; otherwise keep the existing CPU logits call.
- In `Model::mtpDraft`'s qwen4 branch, when
  `qwen4GpuHeadRequested() && !lmHead_.empty()`, allocate a host headMix row,
  pass it to `mtpStepQwen4`, and call
  `qwen4GpuLmHeadHost(headMix.data(), 1, logits.data(), err)` before the
  existing CPU argmax. On `Ok`, emit the one-time
  `[qwen4] gpu head: mtp rows=1` log.
- On `Refused`, call the existing CPU `computeLmHeadRow` on that headMix. On
  `Error`, call `gpu::qwen4TokenRuntimePoison()` and stop drafting (do not
  silently use CPU).
- Leave qwen35 MTP and qwen4's `mtpSyncCommitted` path unchanged.

- [ ] **Step 4: Run the native MTP parity and CPU checks**

On the two-card box: run the native MTP head-off/on parity; expected equal final
tokens, MTP head log present, acceptance/draft counts recorded. Here: compile
`tinycoder_core tinycoder_test`; run the CPU suite; expected 0 failed; record the
GPU gate blocked.

- [ ] **Step 5: Stage**

`git add` the MTP/script changes; no commit.

---

### Task 6: Benchmark script, final verification and the single commit

**Files:**
- Create: `scripts/qwen4_native_mtp_bench.sh`
- Modify: `docs/superpowers/specs/2026-12-21-qwen4-gpu-native-mtp-design.md` (validation counts/status)
- Modify: `.superpowers/sdd/2026-12-21-qwen4-gpu-lm-head/progress.md` as the plan ledger
- Modify: `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md` only if a published row is authorized; Stage 1 does not authorize one

**Interfaces:**
- Consumes: all prior tasks and scripts.
- Produces: one runnable benchmark method, one final local feature commit, and the recorded GPU gate status.

- [ ] **Step 1: Write the benchmark script and its no-GPU test**

Create `scripts/qwen4_native_mtp_bench.sh` with the canonical header comment.
It must refuse without a visible CUDA device, run serially, and write its
results and environment to a directory. It runs the canonical command:

```bash
tinycoder_bench --model <qwen4 part1> --gpu --n-prompts 512 --n-gen 128 \
  --reps 1 --threads 36
```

It runs the parity script first and the six arms from the design (plain,
default N-gram, native MTP; each with head 0/1), three serial runs per arm,
recording the mean and spread, the commit, GPU/driver, `TINYCODER_GPUS`, cache
budget, graph capture counts and the pre-existing qwen4 text-gate record from
`scripts/text_gate.sh qwen4` with head 0/1. It must not write a new benchmark
row.

Test here: `bash -n scripts/qwen4_native_mtp_bench.sh` and run it without a
GPU; expected syntax OK and a clean "no visible CUDA device" failure.

- [ ] **Step 2: Run the CPU gates**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
./build-release/unit_tests/tinycoder_test --gtest_color=no
cmake --build build-warn -j 20
./scripts/check_headers.sh
```

Expected: CPU suite 0 failed, warning build 0 warnings, headers all pass.
Record the exact counts in the design doc and the plan ledger.

- [ ] **Step 3: Run the GPU gates on the two-card box, or record them blocked**

On the two-card box run `scripts/qwen4_gpu_head_parity.sh` and
`scripts/qwen4_native_mtp_bench.sh`; record head-off/on token parity, the
pre-existing text-gate outcome, graph capture counts and the three-run
measurement spread. Here, record them as blocked because `/dev/nvidia*` is
absent. Do not invent numbers.

- [ ] **Step 4: Update the docs and ledger**

Add the CPU verification counts and the GPU-gate status to the design doc.
Record the review-fix rulings and the CPU/GPU verification in the Stage 1
ledger. Do not modify a benchmark row; the design's diagnostic-only gate policy
applies.

- [ ] **Step 5: Create the single feature commit**

Work on the new local branch `qwen4-gpu-lm-head` from the current
`qwen4-two-card` HEAD. `git add` the approved design doc, this plan, the code,
tests, scripts and doc edits. The `.superpowers` ledger is a working record and
is not part of the commit. Create one local commit with a one-line English
message, e.g.:

```
qwen4: shared Q6_K GPU LM head for target and native MTP; GPU gates unrun
```

Do not push. Run `./scripts/check_commit_msg.sh HEAD`; expected OK.

---

## Self-review notes

- Spec coverage: Task 1 covers the status/helpers/API and buffers; Task 2 the
  device/host LM head and status/residency; Task 3 the target token head and
  token-graph scratch guard; Task 4 the target batch/prompt head; Task 5 the
  native MTP head; Task 6 the benchmark, gate record and commit.
- The design's "stream-scratch epoch" is implemented as a read-only pointer
  signature so no allocation site is missed and `GPUComputeStream.cu` stays
  under 2,000 lines.
- The GPU parity/benchmark steps are blocked in this container and are called
  out in Global Constraints; the CPU/policy/script checks are executable here.
