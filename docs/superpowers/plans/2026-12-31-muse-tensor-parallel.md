# Muse-Glimmer C2 Tensor-Parallel Prefill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an opt-in tensor-parallel Muse-Glimmer mode that runs every layer on both cards, all-reduces the attention/FFN branches, and beats the C1 sequential split prefill at 10,800 tokens without changing the one-card default.

**Architecture:** Each card builds a half-weight resident (`buildTp`): Q/gate/up split by output rows, K/V by head, O/down by input columns, LM head by vocabulary rows; the embedding, norms and token-embedding table are replicated. The existing `enqueuePrefill` and `enqueueToken` layer loops are kept, with an all-reduce hook inserted on the partial branch **before** the nonlinear post-norm add. Two host threads, one per card, run the layer loops in lockstep through a small barrier and one `allReduceTwoCards` call per attention O and FFN down; no layer kernel is rewritten. The head halves are written to the two halves of the host logits buffer.

**Tech Stack:** C++20, CUDA 12.4, sm_75, the existing Muse int8 GEMM/attention/RMSNorm kernels, two 22 GB RTX 2080 Ti cards, gtest.

**Spec:** `docs/superpowers/specs/2026-12-31-muse-tensor-parallel-design.md`

## Global Constraints

- Base branch `muse-tensor-parallel` is at the C1 commit `a17f0b0`; the per-device int8 fixup stays. C1's `TINYCODER_MUSE_SPLIT_PIPELINE` opt-in path and the one-card default are unchanged.
- The C2 mode is opt-in via `TINYCODER_MUSE_TP=1`; the TP decode now exists and the 10.8k prefill is measured faster than 650.6 tok/s, but the mode stays opt-in because the default n-gram/DFlash/all-logits/media requests use the ordered resident and TP runs only with `TINYCODER_SPEC=0`.
- Parity: the C2 cannot be bitwise equal to one-card execution (the O/down K reduction tree differs). Gate with the existing maxAbs 0.8/top-1 for the 2,600 tail and decode; the 256-token prefill's 1.408 is the accepted reduction-tree allowance (test maxAbs 1.5, a top-1 flip only within the same margin). Exact equality is required only between two C2 runs.
- DFlash target capture, all-logits verification and media/vision requests stay on the existing ordered one-card/26-26 path via a mode guard. The split LM head cannot feed them.
- The existing int8 contract is `rows % 128 == 0`, `cols % 128 == 0`, `seqLen >= 8`; the split 9,984 is valid (`9984 = 78*128`). The LM head uses `int8Gemv`, not `int8Gemm`, so its vocab-row split has no 128-row requirement.
- The all-reduce orders the two peer copies with cross-stream event waits: a copy waits for the peer branch's readiness event, each sum waits for the other card's copy before it overwrites a branch, and the host is not drained per all-reduce.
- Every source file starts with the canonical MIT header, the build is warning-free, and files stay under 2,000 lines. One-line English commit messages (<=255 chars), amended into the single C2 feature commit; do not push, do not request approval.
- One GPU session at a time; the service is currently stopped. Model tests need `TINYCODER_MODEL_PATH` and two CUDA devices; they must skip cleanly otherwise.

## Review Focus

- **Sub-128 tail.** A 10,800-token prompt is 84 chunks of 128 plus 48 tokens. The tail must run the TP token path on the split weights, not the C1 `splitTokenOne` (which assumes 26/26 layers). Test: Task 3's 2,600-token (2,600 = 20*128 + 40) parity.
- **Mode guard.** An all-logits or DFlash request in the C2 mode must not enter the TP path. Test: Task 4's `TpModeGuardKeepsAllLogitsAndDflashOnOrderedPath`.
- **Head gather.** Both vocabulary halves must be written; top-1 is over the full 202,048. A dropped half silently mis-ranks prompts whose winning token is in the other half. Test: Task 3's full-vocab top-1 parity.
- **Post-norm position.** The all-reduce must happen on the partial branch before the nonlinear post-norm add, not after the residual add. Test: Task 3's 0.8 parity (a wrong placement gives a large error).
- **Peer-copy order.** The peer copy must see the complete branch before the local sum overwrites it. Test: Task 1's exact sum and Task 3's C2-vs-C2 bit equality.

---

### Task 1: Two-card all-reduce primitive and exact sum parity

**Files:**
- Modify: `include/gpu/MuseGpu.hpp` (declare `allReduceTwoCards`)
- Create: `src/cpp/core/cuda/muse/MuseGpuTp.cu`
- Create: `unit_tests/MuseTensorParallelTest.cpp`
- Modify: `unit_tests/CMakeLists.txt` (append `MuseTensorParallelTest.cpp` to the `TINYCODER_USE_CUDA` test list)

**Interfaces:**
- Produces: `int allReduceTwoCards(float *branch0, float *scratch0, float *branch1, float *scratch1, size_t count, void *stream0, void *stream1, std::string &err);` in `tinycoder::musegpu`. On success each branch becomes `own + peer`; the sums are enqueued on the branch's own stream. The caller's streams must not have work reading the branches until the enqueued sums. Returns 1/0/-1.

- [x] **Step 1: Write the failing test.**

```cpp
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cmath>
#include <string>
#include <vector>
#include "gpu/MuseGpu.hpp"
#include "SharedTestEnv.hpp"

namespace {
constexpr uint32_t kHidden = 6656;
}

TEST(MuseTensorParallelTest, AllReduceTwoCardsMatchesSum) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        cudaGetLastError();
        GTEST_SKIP() << "requires two CUDA devices";
    }
    cudaSetDevice(0);
    cudaDeviceEnablePeerAccess(1, 0);
    cudaSetDevice(1);
    cudaDeviceEnablePeerAccess(0, 0);
    cudaGetLastError();

    for (size_t count : {size_t{512} * kHidden, size_t{3} * kHidden + 7}) {
        std::vector<float> h0(count), h1(count);
        for (size_t i = 0; i < count; ++i) {
            h0[i] = static_cast<float>(i % 97u) * 0.25f - 3.0f;
            h1[i] = static_cast<float>((i * 7u) % 89u) * 0.125f - 2.0f;
        }
        float *b0 = nullptr, *s0 = nullptr, *b1 = nullptr, *s1 = nullptr;
        cudaStream_t st0 = nullptr, st1 = nullptr;
        cudaSetDevice(0);
        ASSERT_EQ(cudaMalloc(&b0, count * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&s0, count * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaStreamCreate(&st0), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(b0, h0.data(), count * sizeof(float),
                                  cudaMemcpyHostToDevice, st0), cudaSuccess);
        cudaSetDevice(1);
        ASSERT_EQ(cudaMalloc(&b1, count * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&s1, count * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaStreamCreate(&st1), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(b1, h1.data(), count * sizeof(float),
                                  cudaMemcpyHostToDevice, st1), cudaSuccess);

        std::string err;
        ASSERT_EQ(tinycoder::musegpu::allReduceTwoCards(b0, s0, b1, s1, count, st0, st1, err),
                  1) << err;

        std::vector<float> got0(count), got1(count);
        cudaSetDevice(0);
        ASSERT_EQ(cudaMemcpyAsync(got0.data(), b0, count * sizeof(float),
                                  cudaMemcpyDeviceToHost, st0), cudaSuccess);
        cudaStreamSynchronize(st0);
        cudaSetDevice(1);
        ASSERT_EQ(cudaMemcpyAsync(got1.data(), b1, count * sizeof(float),
                                  cudaMemcpyDeviceToHost, st1), cudaSuccess);
        cudaStreamSynchronize(st1);
        for (size_t i = 0; i < count; ++i) {
            EXPECT_FLOAT_EQ(got0[i], h0[i] + h1[i]) << "card 0 index " << i;
            EXPECT_FLOAT_EQ(got1[i], h1[i] + h0[i]) << "card 1 index " << i;
        }
        cudaSetDevice(0);
        cudaFree(b0); cudaFree(s0); cudaStreamDestroy(st0);
        cudaSetDevice(1);
        cudaFree(b1); cudaFree(s1); cudaStreamDestroy(st1);
        cudaSetDevice(0);
    }
}
```

- [x] **Step 2: Run it and confirm the failure.** `cmake --build build --target tinycoder_core tinycoder_test -j 20 && ./build/unit_tests/tinycoder_test --gtest_filter='MuseTensorParallelTest.*'`; expected: a compile/link failure because `allReduceTwoCards` is not declared.

- [x] **Step 3: Implement the primitive.** In `MuseGpuTp.cu`, add a `kMuseTpAdd<<<grid, 256, 0, stream>>>(float *own, const float *peer, size_t n)` kernel. `allReduceTwoCards` validates non-null/count>0, creates one `cudaEventDisableTiming` event per card, enqueues `cudaMemcpyPeerAsync(scratch0, 0, branch1, 1, bytes, stream0)` and `cudaMemcpyPeerAsync(scratch1, 1, branch0, 0, bytes, stream1)`, records an event after each copy, orders the two copies against each other with cross-stream `cudaStreamWaitEvent`, then launches the two sums (`branch0 += scratch0` on stream0, `branch1 += scratch1` on stream1). The optional branch-ready events (passed as `void *`) gate the copies; the final implementation does not host-synchronize them. Restore the caller's current device, destroy the events, and set `err` on any failure. Return 0 on bad arguments, -1 on a CUDA error, 1 on success.

- [x] **Step 4: Run the test.** Expected: `MuseTensorParallelTest.AllReduceTwoCardsMatchesSum` passes with two devices; with fewer devices it skips.

- [x] **Step 5: Commit/amend the single C2 feature commit.** `git add include/gpu/MuseGpu.hpp src/cpp/core/cuda/muse/MuseGpuTp.cu unit_tests/MuseTensorParallelTest.cpp unit_tests/CMakeLists.txt && git commit -m "muse: tensor-parallel C2 (all-reduce; prefill in Task 3)"`. Later tasks amend this commit; Task 5 replaces the message with the measured result.

### Task 2: Half-weight tensor-parallel resident

**Files:**
- Modify: `include/gpu/MuseGpu.hpp` (`Resident` fields, `build` sixth parameter, `buildTp`)
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (`build` rank path, `Uploader::qmRange`/`qmPairRange`, `bTpScratch`, release)
- Modify: `src/cpp/core/cuda/muse/MuseGpuTp.cu` (`buildTp` wrapper)
- Modify: `unit_tests/MuseTensorParallelTest.cpp` (build test)

**Interfaces:**
- Consumes: `allReduceTwoCards` (Task 1).
- Produces: `bool build(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen = 0, uint32_t layerBegin = 0, uint32_t layerEnd = 0, uint32_t twinBudget = 0, int tpRank = -1);` and `bool buildTp(Resident &R, const Model &m, std::string &err, uint32_t maxSeqLen, uint32_t rank);`.
- Produces on `Resident`: `int tpRank = -1; void *tpPeer = nullptr; float *bTpScratch = nullptr; uint64_t tpChunks = 0;`.
- The `tpRank` resident has `nLayers == modelLayers`, `layerBase == 0`, `layerEnd == modelLayers`, `isFirstStage == true`, `isLastStage == true`, `nHeads == cfg.numAttentionHeads/2`, `nKVHeads == cfg.numKVHeads/2`, `ffn == w.ffnGate.rows/2`, `vocab == cfg.vocabSize/2`, `layerSlotRows.size() == modelLayers`, and `bTpScratch` allocated for `mMax * hidden` floats.

- [x] **Step 1: Write the failing build test.** Load the Muse checkpoint with `TINYCODER_GPUS=2` around `m.load` as `MuseLongPrefillTest` does, call `musegpu::release(m)`, then `buildTp(R0, m, err, 0, 0)` and `buildTp(R1, m, err, 0, 1)` under device guards 0 and 1. Assert `R0.built && R1.built`, the fields above, `hasBlockWeights(R0, l)` for every layer, `blockAttnRows(R0, l) == (cfg.numAttentionHeads/2)*cfg.headDim`, `R0.bTpScratch != nullptr`, and `R0.deviceBytes() + R1.deviceBytes() > 0`. Clear both. Skip for a non-Muse checkpoint or fewer than two devices.

- [ ] **Step 2: Run it and confirm failure.** Same build/run as Task 1; expected: compile/link failure for `buildTp`.

- [x] **Step 3: Implement the rank path in `build`.**

`build` rejects an unsupported TP config: `rank < 0 || rank > 1`, `cfg.numKVHeads != 2`, `cfg.numAttentionHeads % 2 != 0`, `cfg.vocabSize % 2 != 0`, `cfg.ffn % 2 != 0` (with `err`). For `tpRank >= 0` ignore `layerBegin`/`layerEnd`, force the full layer range, half `R.nHeads`/`R.nKVHeads`/`R.vocab`, set `R.ffn = layers[0].ffnGate.rows / 2`, set `R.tpRank`, allocate the `bTpScratch` (`mMax * R.hidden` floats, add to `R.bytes` and free in `releaseAll`). The existing K/V-cache, RoPE, scratch, attention, FFN, Q8 and fp16-twin allocations then size themselves from the halved fields.

Add `Uploader::qmRange(const QuantizedMatrix &q, uint32_t rowBegin, uint32_t rowCount, uint32_t colBegin, uint32_t colCount, const char *what)` returning the device pointer: copy the selected rows/columns of the raw quantized matrix, using `cudaMemcpy` for a full-width row range and `cudaMemcpy2D` with the source row pitch for a column range. Require whole quant blocks (`colBegin`/`colCount` aligned to the type's block columns), allocate `rowCount * sliceRowBytes`, and add to `R->bytes`. Add `qmPairRange` for two matrices so `qGateShared`/`kvShared`/`ffnGateUpShared` still hold one contiguous allocation.

In the per-layer upload, when `tpRank >= 0`:
- Q and gate: row slice `rank * (rows/2)`, `rows/2`, via `qmPairRange`; `b.attnRows = rows/2`.
- K and V: row slice `rank * (rows/2)`, `rows/2`; `b.kvRows = rows/2`.
- O: column slice `rank * (cols/2)`, `cols/2`; `b.attnO`.
- FFN gate/up: row slice `rank * (rows/2)`, `rows/2`; `b.ffnGate`/`b.ffnUp`.
- FFN down: column slice `rank * (cols/2)`, `cols/2`; `b.ffnDown`.
- Norms are replicated. The LM head is row-sliced `rank * (rows/2)`, `rows/2`; `R.lmHeadRows = rows/2`. The token embedding and final norm stay replicated. The fp16 twin dequant uses the half `2 * b.attnRows`.

- [x] **Step 4: Add the `buildTp` wrapper** (`buildTp` calls `build(..., tpRank = rank)`) and run the test. Expected: the two residents build, the shape assertions pass, and the existing one-card/C1 build tests still pass (default `tpRank = -1`).

- [x] **Step 5: Amend the C2 feature commit.**

### Task 3: Tensor-parallel prefill and tail with parity

**Files:**
- Create: `src/cpp/core/cuda/muse/MuseGpuTp.hpp` (internal `TpPeer`, `tpAllReduceBranch`)
- Modify: `include/gpu/MuseGpu.hpp` (`enqueuePrefillTp`, `enqueueTokenTp` declaration for Task 4; the `Resident.tpPeer` already declared)
- Modify: `src/cpp/core/cuda/muse/MuseGpu.cu` (all-reduce hooks in `enqueuePrefill` and `runDecodeTokenKernels`; bypass the decode CUDA graph when `tpPeer != nullptr`)
- Modify: `src/cpp/core/cuda/muse/MuseGpuTp.cu` (`TpPeer`, `tpAllReduceBranch`, `enqueuePrefillTp`)
- Modify: `unit_tests/MuseTensorParallelTest.cpp` (parity tests)

**Interfaces:**
- Consumes: `allReduceTwoCards`, `buildTp`, `R.bTpScratch`, `R.tpPeer`.
- Produces: `int enqueuePrefillTp(Resident &R0, Resident &R1, const Model &m, const int32_t *tokens, uint32_t n, uint32_t pos, float *logitsLast, std::string &err);`. `logitsLast` is the full host vocab; card 0 writes `[0, R0.vocab)` and card 1 writes `[R0.vocab, 2*R0.vocab)`. It refuses `allLogits`, taps and media (the engine guard owns those).
- Produces: `bool tpAllReduceBranch(Resident &R, uint32_t rows, std::string &err);` internal, called by both hook sites.

- [x] **Step 1: Write the failing parity tests.**

```cpp
TEST(MuseTensorParallelTest, TpPrefillMatchesOneCard) {
    // Load the same checkpoint twice: one-card (TINYCODER_GPUS=1) and the
    // two-card TP residents (buildTp).  Prompt: 256 tokens (no tail).
    // ASSERT top1(tpLogits) == top1(oneCardLogits)
    // EXPECT_LE(maxAbs(tpLogits, oneCardLogits), 0.8f)
    // Run the TP twice with TINYCODER_MUSE_ATTN_GEMM=0, FP16=0, CHUNK=128;
    // the two TP logits vectors must be bit-identical.
}

TEST(MuseTensorParallelTest, TpPrefillTailMatchesOneCard) {
    // Prompt: 2600 tokens (5 chunks of 512 + 40-token tail, past the 2048 ring).
    // Same 0.8/top-1 gate, plus the C2-vs-C2 exact run.
}
```

Use the `MuseSplitTestBase` environment pattern (skip unless the model is Muse-Glimmer and two devices exist), the `ScopedEnv` helper, and `SharedTestEnv`. The one-card baseline fits: the checkpoint is 14.6 GiB on a 22 GB card.

- [x] **Step 2: Run them and confirm failure.** Expected: no `enqueuePrefillTp`/`tpAllReduceBranch`.

- [x] **Step 3: Add the hook and the two-thread entry.**

`MuseGpuTp.hpp` declares `TpPeer` (two `Resident*`, a mutex/condvar barrier, an arrival generation, `failed` + `failure` string) with `barrier()`, `abort(std::string)`, and `check(std::string&)`. `tpAllReduceBranch(R, rows, err)`:
1. Records an event after the branch GEMM on `R.stream`, waits it, and calls `peer.barrier()`; both branches are now complete.
2. Rank 0 calls `allReduceTwoCards(R.bBranch, R.bTpScratch, peer.bBranch, peer.bTpScratch, rows * R.hidden, R.stream, peer.stream, err)`; rank 1 waits.
3. Both call `peer.barrier()`; the sums are enqueued before the next post-norm/add work on their streams. An abort from either thread wakes both barriers and returns an error.

Insert in `enqueuePrefill`:
- immediately after the attention O GEMM (`R.bBranch`) and **before** `launchPostNormAdd(R.bHidden, R.bBranch, b.normPostAttn, ...)`: `if (R.tpPeer != nullptr && !tpAllReduceBranch(R, m32, err)) return -1;`
- immediately after the FFN down GEMM and **before** `launchPostNormAdd(..., b.normPostFfn, ...)`: the same call.

Add the same two calls in `runDecodeTokenKernels`. In `enqueueToken`, when `R.tpPeer != nullptr`, bypass the decode graph (`decodeGraphTried`/`decodeGraphExec`) and run `runDecodeTokenKernels` directly.

`enqueuePrefillTp` validates `R0.built && R1.built`, `R0.tpRank == 0`, `R1.tpRank == 1`, `R0.vocab == R1.vocab`, then creates a `TpPeer`, sets both `tpPeer`, and starts two `std::thread`s. Thread `r` does `cudaSetDevice(r)` and calls `enqueuePrefill(Rr, m, tokens, n, pos, logitsLast + r * R0.vocab, err, false, nullptr, nullptr, true, true, nullptr, nullptr)`. A thread that returns != 1 calls `peer.abort(err)` so the other thread's barrier fails. After both join, clear `tpPeer`, increment `R0.tpChunks`, and return the first error or 1. The existing `enqueuePrefill` tail (`n % 128 != 0`) calls `enqueueToken`, which now runs the TP token path, so the 48-token tail is covered by construction.

- [x] **Step 4: Run the parity tests.** Expected: both tests pass; the 2,600 tail and decode keep the 0.8/top-1 gate, the 256 prefill sits at the accepted 1.408 reduction-tree allowance (test maxAbs 1.5), and the two TP runs are bit-identical. Also run the C1 tests (`--gtest_filter='MuseLongPrefillTest.*'`) to prove the hook is inert when `tpPeer == nullptr`.

- [x] **Step 5: Amend the C2 feature commit.**

### Task 4: Tensor-parallel decode, engine mode guard, and text gate

**Files:**
- Modify: `include/Model.hpp` (`debugMuseTpChunks`)
- Modify: `include/gpu/MuseGpu.hpp` (`enqueueTokenTp`; `tpChunks` already on `Resident`)
- Modify: `src/cpp/core/cuda/muse/MuseGpuTp.cu` (`enqueueTokenTp`)
- Modify: `src/cpp/core/ModelForwardMuse.cpp` (`TpBridge`, `tpEnabled`, `buildTpBridge`, `clearTp`, `tpEligible`, the prefill/decode dispatch, the accessor)
- Modify: `unit_tests/MuseTensorParallelTest.cpp` (decode parity, mode guard, text gate)

**Interfaces:**
- Produces: `int enqueueTokenTp(Resident &R0, Resident &R1, const Model &m, const int32_t *tokens, uint32_t n, uint32_t pos, float *logits, std::string &err);`.
- Produces: `std::uint64_t Model::debugMuseTpChunks() const;`.
- `TINYCODER_MUSE_TP=1` plus the existing two-card request (`TINYCODER_GPUS=2` or context > 2048) selects the TP bridge. `tpEligible` requires the mode, `!computeAllLogits`, no DFlash tap, no media rows, and a prefill or single-token request. Everything else falls through to the existing split/one-card path.

- [x] **Step 1: Write the failing decode and guard tests.**

```cpp
TEST(MuseTensorParallelTest, TpDecodeMatchesOneCard) {
    // Prompt prefill with 256 tokens, then one decode token at pos 256.
    // ASSERT top1(tp) == top1(oneCard); EXPECT_LE(maxAbs, 0.8f).
}

TEST(MuseTensorParallelTest, TpModeGuardKeepsAllLogitsAndDflashOnOrderedPath) {
    // With TINYCODER_MUSE_TP=1:
    //   m.forward(tokens, /*allLogits=*/true) returns correct logits for the
    //   batch, and m.debugMuseTpChunks() == 0 (the ordered 26/26 path ran).
    //   A DFlash target request (TINYCODER_SPEC_DRAFTER=dflash) also leaves
    //   the TP counter at 0.
}

TEST(MuseTensorParallelTest, TpTextGateAnswersQuestion) {
    // With TINYCODER_MUSE_TP=1, the factual prompt used by the Muse gate
    // produces an answer containing the expected keyword; the one-card text
    // gate (scripts/text_gate.sh muse) stays green on the same tree.
}
```

- [x] **Step 2: Run them and confirm failure.**

- [x] **Step 3: Implement the decode entry and engine wiring.**

`enqueueTokenTp` mirrors `enqueuePrefillTp` with two threads, each calling `enqueueToken` with `allLogits=false`, `firstStage=true`, `lastStage=true`, and its own `logits + r * R0.vocab`. The decode graph is bypassed by the `tpPeer` condition.

In `ModelForwardMuse.cpp`, add a `TpBridge { Resident R0, R1; const Model *owner; bool built; }` beside `splitBridge()`; `buildTpBridge` calls `enablePeers()`, clears the single/split residents, then `buildTp` for rank 0 and 1 (device guards), and stores the owner. `clearTp` releases both. `buildSplit` and the one-card build clear the TP bridge first; `musegpu::release(m)` clears it when it owns `m`. In `forwardMuseGpu`, compute `splitTap` once, decide `tpEligible`, and dispatch the prefill to `enqueuePrefillTp` and the single-token request to `enqueueTokenTp`; on TP build failure fall back to the existing ordered path with the same `err` diagnostics. Add `Model::debugMuseTpChunks()` returning `S.R0.tpChunks` (0 when no TP bridge).

- [x] **Step 4: Run the decode, guard and text tests, then the Muse gate.**

Command for the TP gate: `TINYCODER_MUSE_TP=1 TINYCODER_MODEL_PATH=/data/models/muse-glimmer/... ./build/unit_tests/tinycoder_test --gtest_filter='MuseTensorParallelTest.*'`. The one-card gate: `./scripts/text_gate.sh muse`. Expected: TP decode top-1 matches; all-logits/DFlash report 0 TP chunks; the factual answers are correct; the one-card gate stays green.

- [x] **Step 5: Amend the C2 feature commit.**

### Task 5: 10.8k measurement, default-regression gates, docs, final commit

**Files:**
- Modify: `docs/superpowers/specs/2026-12-31-muse-tensor-parallel-design.md` (outcome, final numbers)
- Modify: `docs/superpowers/plans/2026-12-31-muse-tensor-parallel.md` (check the boxes as tasks finish)
- Modify: `ENVIRONMENT.md`, `README.md` (`TINYCODER_MUSE_TP`; one current-state sentence; no date-stamped history)
- Create: `.superpowers/sdd/2026-12-31-muse-tensor-parallel/progress.md` (ledger: measurements, failed attempts, review rulings)

**Interfaces:**
- Consumes: the TP prefill/decode entry points and the mode guard.

- [x] **Step 1: Measure the 10.8k split prefill.** Run, with the service stopped and no other GPU process:
    - baseline (C2 off): `MUSE_LONG_PROMPTS=10800 MUSE_LONG_REPS=3 TINYCODER_SPEC=0 ./scripts/muse_long_bench.sh`
    - TP: `TINYCODER_MUSE_TP=1 MUSE_LONG_PROMPTS=10800 MUSE_LONG_REPS=3 TINYCODER_SPEC=0 ./scripts/muse_long_bench.sh`
    - three runs each, same `build-release`; report prefill tok/s and ms with the spread, and decode tok/s separately. Acceptance: TP prefill > 650.6 tok/s (the C1 baseline); the one-card default row is re-measured and unchanged/faster.

- [x] **Step 2: Run the final gates.** One-card `./scripts/text_gate.sh muse`; the C2 TP text gate from Task 4; `./build/unit_tests/tinycoder_test` (0 failed); `./build/unit_tests/exl3_gpu_parity` (0 FAIL, 10 SKIP); `./build/unit_tests/int8_gemm_parity` (sweep `--seqlen 1,8,64,128`); `./build/unit_tests/int8_gemm_shape_probe` (9 verified); `./scripts/check_headers.sh`; a clean warning-free build (`rm -rf /tmp/warn-build; cmake -B /tmp/warn-build -DCMAKE_BUILD_TYPE=Release; cmake --build /tmp/warn-build -j 20`); `./scripts/check_commit_msg.sh`.

- [x] **Step 3: Record the outcome.** If the TP wins, document `TINYCODER_MUSE_TP=1` (opt-in, prefill+decode, the DFlash/all-logits/media exception) and the measured numbers; update the C2 design status from draft to measured. If it does not beat 650.6, record the negative result and the profile that explains it, leave the default off, and do not claim a speedup.

- [x] **Step 4: Final amend.** Set the single C2 feature commit message to the measured result (one line, <=255 chars, no body), e.g. `muse: tensor-parallel C2 prefill (10.8k 650.6->X tok/s; opt-in TINYCODER_MUSE_TP=1)`; amend, do not push; run `./scripts/check_commit_msg.sh`.

- [x] **Step 5: Whole-branch review.** A fresh reviewer checks the C1+C2 branch diff, the TP parity evidence, the mode guard, the absent-default claim, and the negative-result recording before integration.

## Execution Note

The C2 is a new opt-in mode; the C1 per-device int8 fixup and the C1 pipeline branch stay as-is. The TP decode is required for production enablement; until Task 4 and the measured 10.8k win both exist, the C2 remains `TINYCODER_MUSE_TP=1` only. The execution method is Native (same as C1) unless the user chooses subagent-driven.
