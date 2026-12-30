# Muse-Glimmer two-stage split prefill pipeline

Date: 2026-12-30. Status: implemented as opt-in; measured default sequential.
Branch: `muse-split-pipeline` (local, no push).

## Intent

The 26/26 Muse-Glimmer split currently uses the two cards one at a time for
prefill. For every 512-token chunk, card 0 runs layers 0-25, the host
synchronizes card 0, then card 1 runs layers 26-51. The next chunk does not
start on card 0 until card 1 finishes and synchronizes, so the second card's
compute is idle while the first runs. The cards are NVLink-bonded (NV2, two
25.78 GB/s links, 51.6 GB/s aggregate), so the 13.6 MB hidden handoff between
stages is small compared with the GEMM work.

The selected next lever is **C: make both cards compute concurrently** for
split prefill. The specific C architecture recommended here is a two-stage
pipeline over prefill chunks: stage 0 of chunk i+1 overlaps stage 1 of chunk
i. It keeps the existing 26/26 layer split, weights, arithmetic and KV layout.
It does not implement the parked FFN-twin memory work (A).

## Evidence (same box, current tree)

- Baseline 10.8k split prefill: **651.7 +/- 3.0 tok/s** (16,572.7 ms mean).
- Current split code calls `cudaStreamSynchronize(R0.stream)` before every
  stage-1 call, and every stage-1 call computes final norm/logits and
  synchronizes again because it passes `lastStage=true`. The host therefore
  serializes the two stages and also pays the final-head work per chunk.
- `nvidia-smi topo -m`: GPU0-GPU1 = NV2; `nvidia-smi nvlink --status`: two
  25.781 GB/s links per card.
- A CUDA 12.4 probe confirmed both directions of `cudaStreamWaitEvent` accept
  events recorded on the other device (no error on record, wait or sync).
- Previous split parity is exact one-card-vs-split at 49 Q+gate twins. The
  pipeline does not change per-stage arithmetic, so that exact parity is
  expected to remain.

## Approaches

- **C1. Two-stage chunk pipeline (selected).** Keep layers 0-25 on card 0
  and 26-51 on card 1. Run stage 0 of chunk i+1 while stage 1 of chunk i is
  computing, passing the hidden through the existing peer copy with
  cross-device events. R1 intermediate chunks skip the final norm/LM head;
  the final chunk computes it once. This uses both cards' compute, preserves
  the exact arithmetic, and needs no weight/head/KV layout change.
- **C2. Tensor parallelism inside each layer.** Split each layer's
  projections across the cards and all-reduce per layer. It potentially uses
  both cards on every layer but requires new weight layouts, attention-head
  and KV splits, and per-layer communication. It is a larger rewrite and is
  not the first C step. If C1 is not enough, C2 remains the follow-on.
- **C3. Batch two requests on separate cards.** Uses both cards only when two
  requests arrive; not a single-request prefill fix. Not selected.

## Design

### Scheduling

- `enqueuePrefillSplit` keeps the existing sequential path for:
  `allLogits == true` (speculative verification), `tap != nullptr` (DFlash
  target capture), and when the opt-in is off (`TINYCODER_MUSE_SPLIT_PIPELINE`
  unset or `0`, the measured default). `TINYCODER_MUSE_SPLIT_PIPELINE=1`
  enables the pipeline for normal prefill; the final measurement did not
  justify making it the default.
- Normal chunked prefill uses the same chunk sizes and positions. For each
  chunk:
  1. Stage 0 runs on R0 with `lastStage=false` and no logits; record
     `hiddenReady` on R0's stream.
  2. The host synchronizes `hiddenReady`, then runs stage 1 on R1 with
     `firstStage=false`, `hiddenIn=R0.bHidden`, and
     `lastStage=(this is the final prompt chunk)`. Its hidden copy records
     `copyDone` on R1's stream; the host synchronizes `copyDone` only, not
     the stage-1 layers.
  3. The next stage-0 chunk is enqueued after that copy wait, so R0 cannot
     overwrite `bHidden` until R1 has copied it. The stage-1 layers continue
     to overlap the next stage-0 chunk.
- R1 intermediate chunks do not compute the final norm/LM head; the final R1
  chunk does it once. If a sub-128-token tail remains, the existing
  `splitTokenOne` tail path runs afterward and produces the final logits; the
  last chunked R1 call then uses `lastStage=false`.
- The token/decode path (`enqueueTokenSplit`) is unchanged. The pipeline is
  prompt prefill only.

### Hidden handoff

- Add an optional `void *handoffCopied = nullptr` to
  `musegpu::enqueuePrefill` (a void pointer keeps `MuseGpu.hpp` free of CUDA
  includes; the .cu casts it to `cudaEvent_t *`). After the existing
  `cudaMemcpyAsync(R.bHidden, hiddenIn, ...)` for a non-first stage, record
  that event on the stage-1 stream. One-card callers keep the default null.
- The split pipeline creates `hiddenReady` on card 0 and `copyDone` on card
  1 (`cudaEventDisableTiming`), host-synchronizes those two events, and
  destroys both after the chunk loop. A device-side `cudaStreamWaitEvent`
  across the two cards returned success but did not reliably order the peer
  hidden copy (the unsynchronized pipeline differed by maxAbs 1.91); the host
  waits on the hidden/copy events replaced it. The stage-1 layers are not
  waited, so they still overlap the next stage-0 chunk.
- The existing single hidden buffer is enough with the `copyDone` wait; no
  second buffer is needed. This keeps the change small. The pipeline depth is
  one chunk per stage.
- Errors from event create/record/wait or a stage call return `-1` with a
  split-pipeline error string; the events are destroyed. The existing
  sequential path remains available as the kill switch.

### Code placement and instrumentation

- Move `splitTokenOne`, `enqueueTokenSplit` and `enqueuePrefillSplit` out of
  `MuseGpu.cu` into a new host/CUDA file `src/cpp/core/cuda/muse/MuseGpuSplit.cu`
  so `MuseGpu.cu` stays below 2,000 lines and the pipeline has a focused file.
  The new file includes `gpu/MuseGpu.hpp` and `Model.hpp`, calls the public
  `enqueuePrefill`/`enqueueToken`, and does not include `MuseKernels.hpp`.
- Add `Model::debugMuseSplitPipelineChunks()` returning
  `std::pair<uint64_t, uint64_t>` `{pipeline chunks, sequential chunks}`
  (no-CUDA stub `{0,0}`), backed by per-Resident
  `splitPipelineChunks`/`splitSequentialChunks` counters on R0, so tests can
  prove the pipeline actually ran and the kill switch actually ran the old
  path. Each chunk increments exactly one of the two counters.
- Document `TINYCODER_MUSE_SPLIT_PIPELINE` in `ENVIRONMENT.md` (`1` opts
  into the pipeline; unset/0 is the measured default and keeps the sequential
  scheduling).

### Correctness

- Pipeline on (`=1`) vs `=0` on the same model and a 2,600-token prompt with
  128-token chunks must be **bit-identical** for all vocab logits, with the
  pipeline counter > 0 on `=1` and 0 on the sequential arm. The 2,600-token
  prompt has 20 chunks plus a 40-token tail, exercising the overlap, the
  tail, and the final R1 chunk. A 2,048-token prompt at 128-token chunks
  exercises the no-tail final R1 chunk and the default attention/fp16 path
  (maxAbs 0.8, top-1); the deterministic parity arm disables cublas attention
  because it is not repeatable across runs on this box (maxAbs ~0.50).
- Existing gates re-run on the final tree: one-card-vs-split exact
  `MuseSplitTest`, the 2,600-token attention parity, `MuseLongPrefillGate`
  answer, `MuseLongContextTest` maxAbs 0.8, `MuseDflashGenerateTest`
  over-chunk parity, `ModelTest.SpeculativeGenerateGreedyParity`, both
  `text_gate.sh muse` rows, the full unit suite, clean warning-free build,
  headers, and the logits probe.
- DFlash target capture and all-logits verification stay on the sequential
  path by construction; the pipeline is not allowed to reorder tap rows or
  verification batches.

### Measurement

- Measured 10.8k split: sequential default 650.6 +/- 2.3 tok/s (16,599.2 ms)
  against opt-in pipeline 646.7 +/- 1.1 tok/s (16,700.4 ms); both cards were
  active (34% / 62%) at a mid-prefill sample. The pipeline loses 0.6% and is
  opt-in only. The 10.8k split `tg128` was 24.35 +/- 0.42 (sequential) and
  24.62 +/- 0.49 (pipeline); the pipeline is prefill-only.
- One-card 512/128: pp512 889.6 / 887.1 / 879.5, tg128 64.82 / 64.46 /
  64.25 against the published 881.8 / 66.3. Prefill is within/above and
  decode below, consistent with the box drift; the published row was not
  rewritten. The decode path (`int8GemvQ8`) is not touched by this change;
  the one-card `g_fixup[0]` buffer matches the old card-0 single scratch.

## Non-goals

- Tensor parallelism (C2), FFN-twin memory fill (A), 1M default context,
  decode parallelism, and DFlash/verification pipelining.
- Changing the 26/26 layer split, weights, KV layout, or the exact arithmetic.

## What is left to the builder

- Fill the exact `enqueuePrefill` parameter order and the split-pipeline helper
  signatures in the plan.
- Decide whether the final R1 chunk with a tail should compute the final head
  (it should not; the tail path owns the final logits) and pin that in a test.
- Measure the stage-0/stage-1 balance and whether the pipeline gain is worth
  the extra event machinery; keep the kill switch if not.
- Re-run the exact split parity after the move of the split file.

## Implementation outcome (2026-12-30)

The two-stage pipeline is implemented. Two prerequisites were discovered
while making it correct; both are now part of the change:

- **Host event synchronization for the hidden handoff.** The device-side
  `cudaStreamWaitEvent` calls returned success but did not reliably order the
  peer hidden copy: the unsynchronized pipeline differed from the sequential
  path by maxAbs 1.91. The pipeline now records `hiddenReady` after stage 0
  and `copyDone` after the stage-1 hidden copy, and the host synchronizes
  those two events. It does not wait for the stage-1 layer work, so stage 0
  of the next chunk still overlaps stage 1 of the current chunk. The
  design's "no host synchronization" sentence is superseded by this.
- **Per-device int8 fixup scratch.** `GemmDispatch.cu`'s stream-k fixup
  buffer was `thread_local` per host thread, not per device. The split
  prefill enqueues both cards from one host thread, so concurrent stage-0
  and stage-1 int8 GEMMs shared card 0's fixup buffer. The fixup buffer is
  now indexed by the current CUDA device. `g_yq` and `g_mvq` remain
  per-thread: the Muse split chunk path uses the explicit-Q8 entry points
  (`int8GemmQ8TileX` / `int8GemmQ8`) and the stage-1 final head/token tail
  uses `int8GemvQ8`; the automatic `int8Gemm` / `int8Gemv` paths that use
  `g_yq` / `g_mvq` are reached only by the sequential all-logits verification.
  A future overlap that uses the automatic paths must make those per-device
  too. `GemmDispatch.cu` is 2,061 lines (2,048 on main); splitting its GEMV
  section is a separate refactor.

### Scheduler parity

`MuseLongPrefillTest.SplitPipelinePreservesLogits` uses
`TINYCODER_MUSE_CHUNK=128`, `TINYCODER_MUSE_ATTN_GEMM=0` and
`TINYCODER_MUSE_FP16=0`, so both arms run the deterministic FMA attention and
int8 projections: 20 chunks plus a 40-token tail, all 202,048 logits
bit-identical (maxAbs 0). The default cuBLAS attention is not repeatable
across two runs on this box -- two sequential default runs differed by
maxAbs 0.50, and `TINYCODER_MUSE_ATTN_GEMM=0` does not disable the p0==0
materialized path. The exact scheduler test therefore isolates scheduling.
`MuseLongPrefillTest.SplitPipelineNoTailUsesFinalChunk` covers the no-tail
final R1 chunk on the default attention/fp16 path (2,048 tokens, 16 chunks,
pipeline `=1` vs `=0`, maxAbs 0.8, top-1), and the text gate covers the
default path end to end.

### Final measurements and status (2026-12-30)

The 10.8k split measurement did not justify the pipeline: sequential
650.6 +/- 2.3 tok/s (16,599.2 ms) against pipeline 646.7 +/- 1.1 tok/s
(16,700.4 ms). Both cards were active during the pipeline arm (34% / 62%
at a mid-prefill sample), so the overlap is real, but the heavier stage is
the critical path and the host event waits add enough overhead to lose
0.6%. The pipeline is therefore **opt-in** (`TINYCODER_MUSE_SPLIT_PIPELINE=1`);
unset/0 is the measured default and the sequential schedule. The one-card
512/128 row was 889.6/887.1/879.5 pp512 and 64.82/64.46/64.25 tg128 against
the published 881.8/66.3; prefill is within/above, decode below, consistent
with the box's current clock drift, so the row was not rewritten. The
int8 GEMM parity on the Muse checkpoint was 15 verified / 9 skipped / 0
outside tolerance, the decode GEMV 6 / 0, and the shape probe 9 / 0. The
text gate passed both rows and the DFlash/speculative guards passed. The
one-card reference in `MuseSplitTest` is now built on card 0, and its
free-memory check queries card 0 before the build (20,728 MiB one-card
residency plus the 1 GiB tap reserve); the per-device int8 scratch had
exposed a test that left the current device on card 1.

The C1 chunk pipeline did not pay at this layer split. The per-device int8
fixup is retained as a correctness prerequisite for any same-thread
two-card int8 overlap. The next C lever is C2 tensor parallelism (split
each layer and all-reduce), which needs a new design; it is not in this
change.

### Final gates (Task 4)

- Full unit suite: 312 tests, 228 passed, 84 skipped, 0 failed (the default
  Qwen run skips the Muse-only tests; both pipeline tests are skips there).
- `./scripts/text_gate.sh muse`: both GGUF and packed rows pass (answers,
  DFlash explicit availability, long prefill).
- Headers: 304 source files canonical. `MuseGpu.cu` 1,837 lines,
  `MuseGpuSplit.cu` 280, `GemmDispatch.cu` 2,061 (pre-existing 2,048 plus
  the per-device fixup). Logits probe top-5 `72, 13266, 677, 1102, 220`.
- Final clean warning-free Release build: exit 0, no GCC or nvcc warnings.
- The Muse guard set was run in isolated gtest processes: long-context/ring,
  long-prefill, split, self-contained kernels, DFlash over-chunk parity,
  speculative parity, and the text gate all pass.

### Final review fixes (task 4)

- Critical: none.
- Important fixed in code/docs: added the no-tail/default-path pipeline
  test; corrected the card-0 free-memory check and threshold; corrected the
  spec's opt-in/host-event normative text; corrected the `g_mvq` rationale;
  tightened the out-of-range device fallback to fail rather than alias to
  card 0; recorded the decode evidence and the 10.8k `tg128` both arms.
- Important verified on the final tree: the no-tail/default-path test
  passes with maxAbs 0 (16 chunks); the full Muse guard runs in one process
  (15 tests: 12 passed, 3 skipped, 0 failed), with the one-card DFlash tap
  cleanly skipping because the card had 21.3 GiB free against the 22 GiB
  one-card + tap + scratch requirement; the DFlash/speculative guards and the
  pipeline-env text gate pass. The alternating one-card pairs (main/C1):
  pp512 886.9/880.4/878.1 vs 882.0/878.6/877.9 and tg128
  64.35/65.89/65.78 vs 64.19/65.76/64.01, equal within the box's pair
  spread; the published row was not rewritten. The 10.8k split `tg128` was
  24.35 +/- 0.42 (sequential) and 24.62 +/- 0.49 (pipeline); the decode path
  (`int8GemvQ8`) is not changed by this branch.
- Minor deferred: the pre-existing `GemmDispatch.cu` 2,061-line split
  (2,048 on main), the cached `TINYCODER_MUSE_CHUNK` static, and the
  DFlash/all-logits env=1 guard (the branch condition gates them by
  construction).
