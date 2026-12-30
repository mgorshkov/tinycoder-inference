# Muse-Glimmer long-context performance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Muse-Glimmer's n-gram drafter the default generation path and move every prompt-prefill attention chunk onto the tensor cores, without changing speculative verification or decode.

**Architecture:** The drafter change is a selection fix: `Drafter::Auto` selects n-gram, and only an explicit `Drafter::Dflash` loads/captures the drafter. The prefill change keeps the existing first-chunk cuBLAS attention and adds a block-wise cuBLAS attention path with online softmax for `p0 > 0` prompt chunks. A new `MuseGpuAttention.cu` holds the attention launchers because `MuseGpu.cu` is already over the 2,000-line limit. Long prompt chunks get fp16 QK/PV tensor-core GEMMs, a 512-key block loop, a warp-per-row online-softmax update, and fp32 accumulation. The new path is prompt-prefill-only (`!allLogits`); speculative/DFlash verification and decode keep the existing FMA paths.

**Tech Stack:** C++20, CUDA 12.4, sm_75, cuBLAS fp16 GEMM with fp32 accumulate, GoogleTest, CMake. The OpenAI provider is not edited by this plan.

**Spec:** [2026-12-30-muse-long-context-performance-design.md](../specs/2026-12-30-muse-long-context-performance-design.md)

## Global Constraints

- New attention is for prompt prefill only: `!allLogits && p0 > 0 && rows >= 2`. All-logits speculative/DFlash verification (2–8 rows) and `rows == 1` decode keep the existing path.
- An eligible `!allLogits` prefill chunk at `p0 > 0` must not silently fall back to FMA. A failing tensor-core launch is an error. Ineligible shapes use the existing path.
- Keep the existing chunked-vs-token `maxAbs <= 0.8` bound in `MuseLongContextTest`. Do not replace it with a top-5 check. Compare top-1 as the additional parity check; the all-ones top-5 is near-tied and the long question gate covers text.
- The existing `p0 == 0` first-chunk path remains. The published one-card pp512 row must stay within its current spread.
- Local K/V is a 2,048-window ring of 2,559 rows (`window + mMax - 1`); global K/V is the granted window. The split is 26/26 across two cards, and the production long-prompt case is `--ctx 262144`.
- `TINYCODER_MUSE_ATTN_GEMM=0` is a diagnostic/A-B kill switch only. The shipped default is on and no production env knob is required.
- Every source file carries the canonical MIT header from `include/AlignedVector.hpp`; comments are English. No source file may exceed 2,000 lines. `MuseGpu.cu` is 2,065 lines before this plan and must be split.
- Build the named core target (`tinycoder_core`) and the tool/test target in the same command. A warning-free clean Release build is the gate.
- One GPU process at a time. Run the text gate before trusting a speed number. The canonical protocol is `--n-prompts 512 --n-gen 128 --reps 3 --threads 36`, one card. The production-shaped protocol is `--n-prompts 10800 --n-gen 128 --ctx 262144 --reps 3 --threads 36`.
- The branch keeps one feature commit. Amend that commit at every task boundary; do not add WIP commits. One-line English commit message, no body, at most 255 characters; do not push.
- Do not edit or deploy `/opt/tinycoder-openai` or systemd from this session. The service pins `fd6e346` and must be rebuilt against this branch separately.

## Review Focus

- **Split stage 1 and local-ring wrap.** A prompt past 2,559 tokens in the 26/26 split must read the correct ring slot for both stages. Task 4's split/ring parity and long question gate exercise this; the existing finite-logits test is not enough.
- **Speculative and DFlash verification parity.** All-logits verification batches must not enter the new path. Task 4 keeps and runs `ModelTest.SpeculativeGenerateGreedyParity` and `MuseDflashGenerateTest.PromptOverChunkParity`.
- **Silent fallback.** An eligible prefill chunk that cannot use tensor cores must fail loudly, and the gates must prove the tensor-core path actually ran. Task 4's per-Resident counters are asserted by the long-prefill tests.
- **Short tails.** The final 8–127 token batching was attempted and rejected: the 2,600-token parity maxAbs rose to 1.4–2.0 and top-1 swapped. The token path remains; verify the rejection is recorded and no partial-chunk batching code remains.
- **Combined Q+gate stride.** The later-chunk Q+gate extension passes a `qStride` into the online attention. Task 3's strided-Q test and Task 5's long-prefill parity cover it.

---

### Task 1: Make the n-gram drafter the Muse default

**Files:**
- Modify: `src/cpp/core/SpeculativeDecode.cpp` (`selectDraftBackend`, `Drafter::Auto` case)
- Modify: `src/cpp/core/ModelGeneration.cpp` (`dflashWanted` setup in `Model::generate`)
- Modify: `include/SpeculativeDecode.hpp` (Auto/Dflash comments)
- Modify: `unit_tests/SpeculativeDecodeTest.cpp` (`DflashBackendSelection`)
- Modify: `ENVIRONMENT.md`, `README.md`, `benchmarks/gpu/BENCHMARKS-2080TI.md`, `scripts/text_gate.sh` (current-state wording)
- Modify: `docs/specs/2026-12-26-muse-glimmer-dflash2.md` (current-default note)

**Interfaces:**
- Consumes: existing `selectDraftBackend` and `Drafter` enum.
- Produces: `Drafter::Auto` with no explicit DFlash selects n-gram; explicit `Drafter::Dflash` still resolves through `dflashAvailable`. `Model::generate` enables DFlash capture only for explicit DFlash.

- [ ] **Step 1: Pin the new default in the selection test**

In `SpeculativeDecodeTest.cpp`, change the first Auto+available assertion block to:

```cpp
cfg.drafter = spec::Drafter::Auto;
auto s = spec::selectDraftBackend(cfg, true, true, true, false);
EXPECT_TRUE(s.specOn);
EXPECT_FALSE(s.useDflash);
EXPECT_TRUE(s.allowNgram);
```

Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
./build-release/unit_tests/tinycoder_test \
  --gtest_filter='SpeculativeDecodeTest.DflashBackendSelection'
```

Expected: FAIL on `useDflash` still being true.

- [ ] **Step 2: Change the auto selection and the capture gate**

In `selectDraftBackend`, the `Drafter::Auto`/default case must not set `useDflash`; it sets `allowNgram = true` and `specOn = cfg.explicitlyEnabled || speculativeDefaultEnabled`. Leave the `Drafter::Dflash` branch unchanged so an explicit request still requires `dflashAvailable`.

In `Model::generate`, make the capture request explicit-only:

```cpp
const bool dflashWanted =
        specCfg.enabled && specCfg.drafter == spec::Drafter::Dflash;
```

- [ ] **Step 3: Update the current-state documentation**

- `include/SpeculativeDecode.hpp`: Auto is the zero-cost n-gram drafter; DFlash is explicit.
- `ENVIRONMENT.md` `TINYCODER_SPEC` and `TINYCODER_SPEC_DRAFTER` rows: remove DFlash from the Auto description; say `TINYCODER_SPEC_DRAFTER=dflash` selects it and keep the existing K=7/K=15 regression numbers.
- `README.md` Muse section: the base row is now the default; remove “auto-selected for Muse when the file is discoverable”; keep DFlash as correctness-gated and measured slower.
- `benchmarks/gpu/BENCHMARKS-2080TI.md` Muse row method: remove “would otherwise be DFlash-2”; say n-gram is the default and the DFlash row is the explicit path. Keep the DFlash commands and numbers.
- `scripts/text_gate.sh`: change the Muse DFlash gate messages from “DFlash active” to “DFlash explicit path available”; do not remove the gate.
- `docs/specs/2026-12-26-muse-glimmer-dflash2.md`: add a short current-default note pointing at this design; keep the historical K=7/K=15 results.

- [ ] **Step 4: Run the focused tests**

Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
./build-release/unit_tests/tinycoder_test \
  --gtest_filter='SpeculativeDecodeTest.*'
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseDflashGenerateTest.GreedyParity:ModelTest.SpeculativeGenerateGreedyParity'
```

Expected: `SpeculativeDecodeTest` passes; the explicit-D Flash parity tests pass, proving the explicit path still works.

- [ ] **Step 5: Amend the feature commit**

```bash
git add src/cpp/core/SpeculativeDecode.cpp src/cpp/core/ModelGeneration.cpp \
  include/SpeculativeDecode.hpp unit_tests/SpeculativeDecodeTest.cpp \
  ENVIRONMENT.md README.md benchmarks/gpu/BENCHMARKS-2080TI.md \
  scripts/text_gate.sh docs/specs/2026-12-26-muse-glimmer-dflash2.md
git commit --amend -m "fix: Muse auto drafter uses ngram; DFlash explicit only"
```

---

### Task 2: Move the Muse attention launchers out of MuseGpu.cu

**Files:**
- Create: `src/cpp/core/cuda/muse/MuseGpuAttention.cu` (canonical header, namespace `tinycoder::musegpu`)
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (remove those definitions)
- Modify: `include/gpu/MuseKernels.hpp` (remove the attention-only device kernel definitions; keep the host declarations)
- Modify: `include/gpu/MuseGpu.hpp` (share `kMuseSplitChunks`)

**Interfaces:**
- The host declarations in `include/gpu/MuseKernels.hpp` stay unchanged.
- The moved functions keep their exact names and signatures: `launchAttention`, `launchAttentionGemm`, `launchAttentionSplit`.
- `kMuseSplitChunks` becomes a namespace constant in `MuseGpu.hpp` so the resident scratch allocation and the attention kernels use one value.

- [ ] **Step 1: Move the launchers and their attention-only device kernels**

Create `MuseGpuAttention.cu` with the standard MIT header. It includes `gpu/MuseGpu.hpp`, `<cublas_v2.h>`, `<cuda_fp16.h>`, `<cuda_runtime.h>`, `<algorithm>`, `<cstddef>`, and `<cstdint>`; it does **not** include `MuseKernels.hpp`, because that header is compiled by both TUs and would duplicate every device kernel. Move the bodies of `launchAttention`, `launchAttentionGemm`, and `launchAttentionSplit` from `MuseGpu.cu` into this file without changing arithmetic, comments, or signatures. Move the attention-only device kernels with them: `kMuseAttention`, `kMuseAttentionSplit`, `kMuseAttentionCombine`, `kMuseAttnSoftmaxCausalWarp`, `kMuseF32ToF16`, `kMuseLog2E`, and the split-chunk constant. Keep `kMuseEmitQ81` in the shared header for the non-attention kernels and give the attention TU its own copy for `kMuseAttentionCombine`; share `kMuseSplitChunks` from `MuseGpu.hpp`. Leave the host declarations in `MuseKernels.hpp`.

- [ ] **Step 2: Verify the move and the line limit**

Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
wc -l src/cpp/core/cuda/muse/MuseGpu.cu src/cpp/core/cuda/muse/MuseGpuAttention.cu
```

Expected: build succeeds; `MuseGpu.cu` is below 2,000 lines.

- [ ] **Step 3: Run the existing Muse long-context tests**

Run:

```bash
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongContextTest.*:MuseSplitLongPrefillTest.*'
```

Expected: PASS. This is a pure move, so the numbers must be unchanged.

- [ ] **Step 4: Amend the feature commit**

```bash
git add src/cpp/core/cuda/muse/MuseGpu.cu src/cpp/core/cuda/muse/MuseGpuAttention.cu
git commit --amend -m "refactor: move Muse attention launchers into MuseGpuAttention.cu"
```

---

### Task 3: Add the block-wise tensor-core attention kernel

**Files:**
- Modify: `include/gpu/MuseKernels.hpp` (host launcher declaration only)
- Modify: `src/cpp/core/cuda/muse/MuseGpuAttention.cu` (online kernels and launcher implementation)
- Create: `unit_tests/MuseAttentionKernelTest.cpp`
- Modify: `unit_tests/CMakeLists.txt` (add the test under `ENABLE_CUDA`)

**Interfaces:**
- Produces a new header launcher used by Task 4:

```cpp
bool launchAttentionGemmOnline(
    const float *q, const void *kCache, const void *vCache, float *out,
    float *oAcc, float *mRow, float *lRow,
    void *q16, void *scores, void *p16, void *kBlock, void *vBlock,
    void *cublasHandle,
    uint32_t nHeads, uint32_t nKVHeads, uint32_t headDim,
    uint32_t rowStride, uint32_t pos, uint32_t rows, float scale,
    cudaStream_t st, uint32_t qStride, bool swa, uint32_t window,
    uint32_t ring, uint32_t keyBlock);
```

- Buffer layouts: `out`/`oAcc` are `[rows][nHeads*headDim]` fp32; `q16` is `[rows][nHeads*headDim]` fp16; `mRow`/`lRow` are `[nHeads][rows]` fp32; `scores` is `[nHeads][rows][keyBlock]` fp32; `p16` is the same shape fp16; `kBlock`/`vBlock` are `[keyBlock][rowStride]` fp16. `qStride==0` means contiguous `nHeads*headDim`.

- [ ] **Step 1: Write the synthetic parity test**

Create `MuseAttentionKernelTest.cpp` with the standard MIT header, GoogleTest, CUDA runtime/fp16 headers, and `gpu/MuseKernels.hpp`. Add these tests using `nHeads=32`, `nKVHeads=2`, `headDim=128`, `rows=64`, `keyBlock=512`:
- `OnlineGemmMatchesFmaGlobal`: `pos=1024`, `swa=false`, `window=0`, `ring=0`; compare `launchAttentionGemmOnline` against `launchAttention`.
- `OnlineGemmMatchesFmaLocalRing`: `pos=4096`, `swa=true`, `window=2048`, `ring=2559`; fill the ring by iterating absolute positions `0..pos+rows-1` and writing `slot = pos % ring`, so the latest positions overwrite, then compare the two launchers.
- `OnlineGemmHonorsQStride`: run the online launcher with a contiguous Q and with Q copied into a buffer with `qStride=2*nHeads*headDim`; compare the two online outputs.

Use deterministic Q/K/V data, allocate the scratch sizes above, synchronize, and call `GTEST_SKIP` when `cudaGetDeviceCount` reports no CUDA device. Assert:

```cpp
const float maxAbs = ...;  // max over the rows*qLen outputs
EXPECT_LE(maxAbs, 1.0e-2f) << "maxAbs=" << maxAbs;
```

The test will not compile/link until the launcher declaration and definition exist; that is the intended failing state. Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
./build-release/unit_tests/tinycoder_test --gtest_filter='MuseAttentionKernelTest.*'
```

Expected: build/link failure for the missing launcher.

- [ ] **Step 2: Implement the kernels and the launcher**

In `MuseKernels.hpp`, add only the host launcher declaration. In `MuseGpuAttention.cu`, add the online-softmax device kernels and implement the launcher (same reason as Task 2: the shared kernel header is compiled by multiple TUs):
- Convert Q to fp16 with the existing `kMuseF32ToF16` kernel and `qStride`.
- Initialize `oAcc` to zero, `mRow` to `-1e30f`, `lRow` to zero.
- Choose the key range: global starts at 0; local starts at `max(0, pos + 1 - window)` rounded down to a key-block boundary. The last key is `pos + rows - 1`.
- For each key block, read K/V directly for global layers, or gather `(kb + i) % ring` into `kBlock`/`vBlock` for local layers. Run the batched fp16 QK cuBLAS GEMM with the score layout `[head][query][key]` and key contiguous.
- Run a warp-per-`(head, row)` update: clamp the causal and sliding-window bounds, compute the block maximum and new row maximum, set `alpha = exp2((mOld-mNew)*log2e)`, scale the running output row by `alpha` before the PV GEMM, accumulate the new denominator, write fp16 `P` with masked keys zero, and update `mRow`/`lRow`.
- Run the batched fp16 PV cuBLAS GEMM with `beta=1`.
- Divide `oAcc` by `lRow` in a finalize kernel and write `out`.

- [ ] **Step 3: Run the kernel tests**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test -j 20
./build-release/unit_tests/tinycoder_test --gtest_filter='MuseAttentionKernelTest.*'
```

Expected: PASS and the printed `maxAbs` is at most `1.0e-2f`. If the local-ring test fails, check the ring gather and the per-row window mask before changing the tolerance.

- [ ] **Step 4: Amend the feature commit**

```bash
git add include/gpu/MuseKernels.hpp src/cpp/core/cuda/muse/MuseGpuAttention.cu \
  unit_tests/MuseAttentionKernelTest.cpp unit_tests/CMakeLists.txt
git commit --amend -m "feat: block-wise tensor-core Muse attention kernel"
```

---

### Task 4: Wire the tensor-core path into long prefill and gate it

**Files:**
- Modify: `include/gpu/MuseGpu.hpp` (online-attention scratch and counters)
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (allocate scratch, integrate in `enqueuePrefill`)
- Modify: `include/Model.hpp`, `src/cpp/core/ModelForwardMuse.cpp` (debug counter getter)
- Modify: `src/cpp/core/ModelGeneration.cpp` (diagnose a failed explicit DFlash capture request)
- Create: `unit_tests/MuseLongPrefillTest.cpp`
- Modify: `unit_tests/CMakeLists.txt` (add the test under `ENABLE_CUDA`)
- Modify: `unit_tests/DFlashGpuTest.cpp` (release the static `MuseLongContextTest` Resident at suite teardown so a later split test has VRAM)
- Modify: `scripts/text_gate.sh` (run the long question gate for Muse)

**Interfaces:**
- `std::pair<uint64_t, uint64_t> Model::debugMuseAttentionChunks() const` returns `{tensor_core_launches, fma_launches}` for prompt-prefill attention, one count per layer × prompt chunk, cumulative since the Resident build and summed across the split stages. It does not count decode or all-logits verification.
- New `Resident` fields: `float *attnM`, `float *attnL`; `uint64_t attnGemmChunks`, `uint64_t attnFmaChunks`. Allocate `attnM`/`attnL` for `nHeads*mMax` floats. The running output reuses `bAttnOut`, and the local K/V block staging reuses `bK`/`bV` after the current chunk is stored, so no separate running-output or staging allocation is made (the separate output was the 8 MiB that broke the explicit DFlash tap reserve).

- [ ] **Step 1: Write the split/ring and long-question tests**

Create `MuseLongPrefillTest.cpp` with the standard MIT header. Use the existing split-loading pattern from `MuseSplitLongPrefillTest`: `m.setContextLength(4096)`, set `TINYCODER_GPUS=2`, load `SharedTestEnv::modelPath`, and restore the environment. Add:

```cpp
TEST(MuseLongPrefillTest, SplitRingParityUsesTensorCore) {
    // tokens = 2600 copies of token id 1.
    // Run default; capture logits and debugMuseAttentionChunks counts.
    // clearKVCache(); set TINYCODER_MUSE_ATTN_GEMM=0; run; restore.
    // ASSERT_LE(maxAbs, 8.0e-1f); ASSERT_EQ(top1A, top1B);
    // EXPECT_EQ(defaultGemmDelta, 260u);  // 5 chunks x 52 layers before Task 6
    // EXPECT_EQ(defaultFmaDelta, 0u);
    // EXPECT_GT(killSwitchFmaDelta, 0u);
}
```

and:

```cpp
TEST(MuseLongPrefillGate, AnswersOverChunk) {
    // Build a repeated France context until the prompt is >2600 tokens.
    // formatChat the context plus "What is the capital of France?"
    // clearKVCache(); generate maxTokens=64 greedily; EXPECT_NE(output.find("Paris"), npos);
    // EXPECT_GT(gemmDelta, 2u); EXPECT_EQ(fmaDelta, 0u);
}
```

The gate test must run on the two-card split; a one-card or missing-model run skips.

- [ ] **Step 2: Add the counters, getter, allocation, and integration**

- Add the `Resident` fields and counters. Initialize them to zero.
- Allocate the online scratch in `build()` and add its bytes to `R.bytes`; fail the build cleanly if an allocation fails.
- Add `Model::debugMuseAttentionChunks()` and the helper that sums split `R0`/`R1` or the single Resident. Add the no-CUDA stub returning `{0, 0}`.
- In `enqueuePrefill`, define `onlineAttnEligible` as `!allLogits && p0 > 0 && m32 >= 2 && hd == 128` plus the scratch/cuBLAS availability and the `TINYCODER_MUSE_ATTN_GEMM` check. Keep the existing `p0 == 0` first-chunk path.
- For an eligible chunk, call `launchAttentionGemmOnline`; if it returns false, return an attention error. Do not fall back. Increment `attnGemmChunks` only for `!allLogits` prompt chunks.
- Increment `attnFmaChunks` only when a `!allLogits` prompt chunk takes the FMA path, including first-chunk fallback and the kill switch.
- Keep the `qGateCombined` restriction for `p0 == 0` in this task; Task 5 removes it.
- Keep the `TINYCODER_MUSE_DEBUG` diagnostics for a failed DFlash capture request and a tap-stage VRAM shortfall. The first explicit DFlash test failure was a VRAM shortfall of exactly 8 MiB; the diagnostic made it attributable.

- [ ] **Step 3: Build and run the new tests**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test tinycoder_bench -j 20
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongPrefillTest.*:MuseLongPrefillGate.*:MuseLongContextTest.*:MuseSplitLongPrefillTest.*'
```

Expected: PASS. The split parity test's default `gemmDelta` is 260; the long gate answers “Paris” and sees `gemmDelta > 2`, `fmaDelta == 0`.

- [ ] **Step 4: Run the verification-parity tests**

```bash
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='ModelTest.SpeculativeGenerateGreedyParity:MuseDflashGenerateTest.PromptOverChunkParity'
```

Expected: PASS. These are the all-logits verification guards; a failure means the new path leaked into verification.

- [ ] **Step 5: Add the long gate to text_gate.sh**

Inside the existing `if [[ "$label" == muse-glimmer* ]]` block, after the DFlash availability check, run `MuseLongPrefillGate.AnswersOverChunk` with `TINYCODER_MODEL_PATH`, the row's extra env, and `CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"`. Treat a SKIP as failure, a FAILED as failure, and PASSED as the row passing “long prefill answers”. Use the same timeout variable.

- [ ] **Step 6: Run the text gate**

```bash
./scripts/text_gate.sh muse
```

Expected: both Muse rows PASS, including the long prefill gate and the DFlash availability gate.

- [ ] **Step 7: Amend the feature commit**

```bash
git add include/gpu/MuseGpu.hpp src/cpp/core/cuda/muse/MuseGpu.cu include/Model.hpp \
  src/cpp/core/ModelForwardMuse.cpp unit_tests/MuseLongPrefillTest.cpp \
  unit_tests/CMakeLists.txt scripts/text_gate.sh
git commit --amend -m "feat: tensor-core Muse prefill attention for long prompts"
```

---

### Task 5: Use combined Q+gate and fp16 twins after the first chunk

**Files:**
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (`qGateCombinedEligible` and `useFp16Activation` conditions)

**Interfaces:**
- Consumes: `onlineAttnEligible` from Task 4 and the strided-Q support from Task 3.
- Produces: no API change.

- [ ] **Step 1: Save the Task 4 binary for the A/B comparison**

```bash
cp -p build-release/benchmarks/tinycoder_bench /tmp/tinycoder_bench_before_qgate
```

- [ ] **Step 2: Extend the combined-Q+gate eligibility**

Replace the `p0 == 0u && m32 >= 256u` restriction in `qGateCombinedEligible` with a condition that is true for the existing first chunk or for an eligible `p0 > 0` prompt chunk. Keep the `TINYCODER_MUSE_ATTN_GEMM=0` kill switch disqualifying the later-chunk combined path, because the FMA fallback cannot read the combined stride. `useFp16Activation` follows the same eligibility.

- [ ] **Step 3: Re-run parity and the long gate**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test tinycoder_bench -j 20
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongPrefillTest.*:ModelTest.SpeculativeGenerateGreedyParity'
./scripts/text_gate.sh muse
```

Expected: PASS. If parity or the answer fails, revert this task's eligibility change.

- [ ] **Step 4: Measure the stage and end-to-end effect**

Run both binaries with the long prompt and profile:

```bash
TINYCODER_SPEC_DRAFTER=ngram TINYCODER_MUSE_PROF=1 \
  /tmp/tinycoder_bench_before_qgate \
  --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --n-prompts 10800 --n-gen 1 --ctx 262144 --reps 1 --threads 36

TINYCODER_SPEC_DRAFTER=ngram TINYCODER_MUSE_PROF=1 \
  ./build-release/benchmarks/tinycoder_bench \
  --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --n-prompts 10800 --n-gen 1 --ctx 262144 --reps 1 --threads 36
```

Compare the `prefill 10800` line and the `qkv gate gemm` share. Keep the task only if the end-to-end 10.8k prefill is faster or equal and pp512 is unchanged; otherwise revert the eligibility change and record the negative result in the design doc.

- [ ] **Step 5: Amend the feature commit**

```bash
git add src/cpp/core/cuda/muse/MuseGpu.cu
git commit --amend -m "muse: use combined Q+gate and fp16 twins after chunk 0"
```

If the task is reverted, skip the amend and leave the branch at Task 4's code.

---

### Task 6: Batch the final partial prefill chunk

Execution outcome: **rejected**. The 2,600-token split parity maxAbs rose from
~0.4 to 1.4–2.0 and top-1 could swap; the existing 0.8 bound and the correctness
gate reject it. The loop change and the test assertion were reverted; the token
path remains. The steps below record the attempted experiment.

**Files:**
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (`enqueuePrefill` and `enqueuePrefillSplit` chunk-size loops)

**Interfaces:**
- No API change. The new rule is: round a chunk down to a multiple of 128 when it is at least 128; process a final remainder only when `m32 >= 8`; lower tails stay on the existing token path.

- [ ] **Step 1: Save the Task 5 binary and tighten the split parity assertion**

First save the Task 5 binary for the tail A/B:

```bash
cp -p build-release/benchmarks/tinycoder_bench /tmp/tinycoder_bench_before_tail
```

In `MuseLongPrefillTest.SplitRingParityUsesTensorCore`, change the default `gemmDelta` expectation from 260 to 312 (six chunks × 52 layers for a 2,600-token prompt).

Run:

```bash
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongPrefillTest.SplitRingParityUsesTensorCore'
```

Expected: FAIL with `gemmDelta` 260.

- [ ] **Step 2: Allow the partial final chunk in both loops**

In both loops, only in the non-`allLogits` branch, replace the rounding-and-break logic with:

```cpp
m32 = std::min<uint32_t>(chunkCap, n - done);
if (m32 >= 128u) m32 = (m32 / 128u) * 128u;
if (m32 < 8u) break;
```

Keep the `allLogits` branch (`m32 = std::min(8u, n - done)`) and its behavior unchanged. The generic `gemm` path and the new online attention path already handle an 8–127 row non-prequant chunk.

- [ ] **Step 3: Run the tests and the long gate**

```bash
cmake --build build-release --target tinycoder_core tinycoder_test tinycoder_bench -j 20
TINYCODER_MODEL_PATH=/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  ./build-release/unit_tests/tinycoder_test \
  --gtest_filter='MuseLongPrefillTest.*:MuseLongPrefillGate.*:MuseLongContextTest.*:MuseSplitLongPrefillTest.*'
./scripts/text_gate.sh muse
```

Expected: PASS; the split parity `gemmDelta` is 312, the long gate still answers “Paris”, and the 2,049-token case still passes.

- [ ] **Step 4: Measure the tail effect**

Compare `/tmp/tinycoder_bench_before_tail` with the new binary at 10,800 tokens (48-token tail) and at a prompt ending in a 1–7 token tail. Keep the `m32 >= 8` rule only if the 8–127 tail is faster or equal and the 1–7 path is unchanged. If not, revert both the loop change and the test assertion.

- [ ] **Step 5: Amend the feature commit**

```bash
git add src/cpp/core/cuda/muse/MuseGpu.cu \
  unit_tests/MuseLongPrefillTest.cpp
git commit --amend -m "muse: batch the final partial prefill chunk"
```

If the task is reverted, skip the amend.

---

### Task 7: Benchmark method, final measurements, docs, and full gates

**Files:**
- Create: `scripts/muse_long_bench.sh`
- Create: `scripts/muse_prefill_profile.py`
- Modify: `docs/superpowers/specs/2026-12-30-muse-long-context-performance-design.md` (status and measured result)
- Modify: `README.md` (Muse prefill current-state sentence)

- [ ] **Step 1: Add the runnable long-prompt benchmark method**

Create `scripts/muse_long_bench.sh` with `set -euo pipefail`. It must accept `BENCH`, `MUSE_GGUF`, `MUSE_LONG_PROMPTS`, `MUSE_LONG_GEN`, `MUSE_LONG_CTX`, `MUSE_LONG_REPS`, and `MUSE_LONG_THREADS` overrides and default to:

```bash
BENCH=${BENCH:-./build-release/benchmarks/tinycoder_bench}
MUSE_GGUF=${MUSE_GGUF:-/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
MUSE_LONG_PROMPTS=${MUSE_LONG_PROMPTS:-10800}
MUSE_LONG_GEN=${MUSE_LONG_GEN:-128}
MUSE_LONG_CTX=${MUSE_LONG_CTX:-262144}
MUSE_LONG_REPS=${MUSE_LONG_REPS:-3}
MUSE_LONG_THREADS=${MUSE_LONG_THREADS:-36}
exec "$BENCH" --model "$MUSE_GGUF" --n-prompts "$MUSE_LONG_PROMPTS" \
  --n-gen "$MUSE_LONG_GEN" --ctx "$MUSE_LONG_CTX" \
  --reps "$MUSE_LONG_REPS" --threads "$MUSE_LONG_THREADS"
```

Run the script from the repository root; `TINYCODER_SPEC_DRAFTER` is inherited for the drafter arm.

Also create `scripts/muse_prefill_profile.py`. It reads a `TINYCODER_MUSE_PROF` log, groups each `[museprof] gpu total` block, keeps blocks at or above `--min-ms` (default 50), can divide the sums with `--scale` (use 2 for a warmup+rep log), and prints the summed total, the `attention` milliseconds and percentage, and the remaining stage percentages. Run it with Python 3. Mark both scripts executable.

- [ ] **Step 2: Run the production-shaped measurements**

Run the default and fixed-ngram arms with the pre-change binary and the new binary. The pre-change binary is `/tmp/tinycoder_bench_before_muse_attn`; use it only as the before reference. Three measured reps each, one process at a time:

```bash
# Production default before (DFlash auto) and after (ngram default)
BENCH=/tmp/tinycoder_bench_before_muse_attn ./scripts/muse_long_bench.sh
./scripts/muse_long_bench.sh

# Fixed n-gram arm, which isolates the prefill change
TINYCODER_SPEC_DRAFTER=ngram BENCH=/tmp/tinycoder_bench_before_muse_attn \
  ./scripts/muse_long_bench.sh
TINYCODER_SPEC_DRAFTER=ngram ./scripts/muse_long_bench.sh
```

Then run the canonical one-card protocol three times before and after (the before binary with `TINYCODER_SPEC_DRAFTER=ngram` is the base-row reference):

```bash
TINYCODER_SPEC_DRAFTER=ngram /tmp/tinycoder_bench_before_muse_attn \
  --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --n-prompts 512 --n-gen 128 --reps 3 --threads 36
./build-release/benchmarks/tinycoder_bench \
  --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --n-prompts 512 --n-gen 128 --reps 3 --threads 36
```

Record the spread. The production prefill and generation must be faster or equal; the published pp512 row must be equal within its spread.

Then capture the final stage profile and aggregate it:

```bash
TINYCODER_SPEC_DRAFTER=ngram TINYCODER_MUSE_PROF=1 \
  ./build-release/benchmarks/tinycoder_bench \
  --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --n-prompts 10800 --n-gen 1 --ctx 262144 --reps 1 --threads 36 \
  > /tmp/muse_prof_after.log 2>&1
./scripts/muse_prefill_profile.py --scale 2 /tmp/muse_prof_after.log
```

Record the attention share. The baseline was 13.30 s of 26.33 s (50.5%).

- [ ] **Step 3: Run the correctness and build gates**

```bash
cmake --build build-release --target tinycoder_core tinycoder_bench tinycoder_test tiny_logits_probe -j 20
./scripts/text_gate.sh muse
./scripts/check_headers.sh
wc -l src/cpp/core/cuda/muse/MuseGpu.cu src/cpp/core/cuda/muse/MuseGpuAttention.cu
./build-release/unit_tests/tinycoder_test
./build-release/unit_tests/tiny_logits_probe \
  /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  "def hello():"
rm -rf /tmp/warn-build
cmake -B /tmp/warn-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/warn-build -j 20 > /tmp/warn-build.log 2>&1 || { echo BUILD FAILED; exit 1; }
grep -nE 'warning:|warning #' /tmp/warn-build.log || echo 'no warnings'
./scripts/check_commit_msg.sh
```

Expected: text gate exit 0; headers exit 0; `MuseGpu.cu` and `MuseGpuAttention.cu` are below 2,000 lines; CPU suite 0 failed; the logits probe prints the Muse top-5 order `72, 13266, 677, 1102, 220` for `"def hello():"`; clean build exits 0 with no warnings; commit-message check exit 0.

- [ ] **Step 4: Record the result and amend the feature commit**

Append an “Outcome” section to the design doc with: the production-shaped default and fixed-ngram before/after numbers with spread, the canonical pp512/tg128 before/after, the text-gate result, and the stage-profile attention share. Update the design's status to implemented. Update the README Muse paragraph so it says long prompt chunks use block-wise tensor-core attention rather than only the first chunk.

Amend the single feature commit with a one-line, body-free English message containing the measured numbers, for example:

```bash
git add scripts/muse_long_bench.sh scripts/muse_prefill_profile.py README.md \
  docs/superpowers/specs/2026-12-30-muse-long-context-performance-design.md \
  docs/superpowers/plans/2026-12-30-muse-long-context-performance.md
git commit --amend -m "muse: ngram default; tensor-core long prefill 28.1->16.8s, tg 8.2->25.2"
```

Replace the example numbers with the measured values. The message must be at most 255 characters, one line, and no body. Do not push. Then run `./scripts/check_commit_msg.sh` on the amended commit and confirm it exits 0; run `git status --short` and confirm the repository is clean.

- [ ] **Step 5: Report the handoff**

Report the final commit, the production-shaped and canonical numbers, and the gate results. State that the OpenAI provider pins `fd6e346` and must be rebuilt against this commit before the production service uses it; this session cannot write `/opt` or restart the service without root. Do not edit `/opt/tinycoder-openai` or the systemd unit.
