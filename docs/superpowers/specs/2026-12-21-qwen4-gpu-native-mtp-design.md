# Qwen4 native MTP: staged GPU decode

Date: 2026-12-21

Status: Stage 1 implemented on the local branch `qwen4-gpu-lm-head`.  The
two-card GPU parity and measurement gates remain unrun (this container has no
CUDA device).  Stages 2 and 3 are outlined for later measurement-gated work.

## Intent

Qwen4-35B-A3B has a native MTP (`nextn`) block, and the tree already implements
it in `ModelMtp.cpp`. It is opt-in (`TINYCODER_SPEC_DRAFTER=mtp`) and runs on the
CPU. The last recorded Qwen4 performance in
`docs/specs/2026-12-18-speculative-decoding.md` is:

| Qwen4-35B-A3B UD-IQ4_XS | tg128 |
|---|---|
| `TINYCODER_SPEC=0` | 6.05 |
| default (N-gram) | 10.67 |
| native MTP (`TINYCODER_SPEC_DRAFTER=mtp`) | 2.12 vs 4.06 plain in the same window |

Those numbers predate the token device front, layer split/P2P and token CUDA
graph. The native MTP still loses because each draft step runs the whole MTP
block and the full LM head on the CPU. The goal of this work is to make the
native qwen4 drafter fast enough to be worth measuring and, if it wins, using it.

The user selected the staged path: first move the MTP CPU LM head to the GPU and
put the target's host-staged head on the same device-in/out path, then measure;
then move the MTP block to the GPU; then decide about the target Q5_K token FFN
and MTP graph.

## What exists today

- `Model::mtpStepQwen4` runs the qwen4 MTP block in host code: `eh_proj`, hc
  stream mixers, full attention, MoE, and the nextn hc head mixer. `mtpDraft`
  runs it autoregressively; `mtpSyncCommitted` advances its private KV cache
  from the target's captured hidden rows.
- The target token and batched verification heads call `mm`. On the GPU path
  `mmRows` calls `gemvStream`, a GPU GEMV with host activation/output staging
  and a sync; the target head is therefore already GPU-compute, but it still
  pays the host headMix staging, a per-row sync and a per-row loop on the
  verification batch. The target prompt prefill head computes only the last row.
- The native MTP head uses `computeLmHeadRow`, which prefers the CPU Q8_K
  `lmHeadQ8K_` copy (or CPU `lmHead_.matMulVec`). That is the genuinely CPU LM
  head on the qwen4exp path.
- The qwen4 GPUModel has `gemvDevice` (device input/output GEMV) and
  `gemmGrouped` (device input/output grouped GEMM) which already accept Q6_K
  LM-head shapes and resolve weights through the per-card stream cache.
- The checkpoint's MTP and trunk MoE experts are Q5_K. The qwen4 token device
  MoE fast paths (`qwen4MoeDecodeDev`/`qwen4MoeGrouped`) currently require
  IQ4_XS gate/up + Q4_K down, so the token path falls back to host MoE. The
  batched prefill has a per-expert Q5_K GPU fallback (`qwen4MoeExpert`).
- `qwen4HcMixBatchDev` already computes the hc mixer on device. The target token
  and batch head mixers currently request the host mirror.
- The target token layer-range CUDA graph freezes pointers into the qwen4 front
  buffers and the GPUModel stream scratch. The batch path drops that graph on
  every batch because batch scratch can move. The target head runs after the
  graph, so anything it allocates or reallocates can invalidate a live graph.

## Goals

- Put the qwen4 Q6_K LM head on a device-in/out path and make it the shared
  LM-head path for:
  - the target token head;
  - the target batched verification head (all rows or just the last row);
  - the native MTP draft head.
- Keep the target's final output token stream identical to the head-off target
  and to `TINYCODER_SPEC=0` on the fixed-prompt greedy parity check. The
  pre-existing qwen4 batched-prefill text-gate failure is reported; it is not
  the Stage 1 pass gate. The MTP draft proposals may differ in precision (the
  current MTP CPU head uses Q8_K, the shared GPU head uses the target's Q6_K
  `lmHead_`); the final target-verified output is the contract.
- Keep the target token CUDA graph valid; no per-token graph recapture because
  of the head.
- Make the path opt-in for Stage 1, with a kill switch, until the two-card
  head-off/on token parity and the head-on benchmark pass.
- Add a runnable benchmark script that measures the current baseline and
  head-on/off for plain, N-gram and native MTP on the two-card box.

## Non-goals for Stage 1

- Moving the qwen4 MTP block itself to the GPU (Stage 2).
- Enabling the target token Q5_K device FFN (Stage 3).
- CUDA-graphing the MTP draft step (later).
- Changing the default speculation policy or writing a new published benchmark
  row before the GPU parity and three-run measurement exist.
- Fixing the pre-existing qwen4 batched-prefill text-gate failure. It is
  reported; a new published row waits for a separate feature that fixes it.

## Anti-goals

- A silent CPU fallback that hides a real device error.
- A GPU head that changes greedy tokens or changes the pre-existing text-gate
  outcome; head-off/on token parity is the Stage 1 correctness gate.
- A head allocation that silently invalidates the target token graph.
- A benchmark number produced without head-off/on parity and the same-box
  baseline; a published row also needs the separate text-gate fix.

## Constraints

- No `/dev/nvidia*` device nodes in this container; CUDA cannot initialize here.
  The implementation and CPU suite can be verified here; the GPU parity,
  text gate and benchmark must run on the two-card box.
- Target hardware is 2x RTX 2080 Ti 22 GB, sm_75, CUDA 12.4.
- The Qwen4 LM head is Q6_K, vocab 248320, hidden 2048. The MTP block's experts
  are Q5_K; routing them on GPU is a Stage 2/3 prerequisite, not Stage 1.
- The target token graph key currently covers model/owner/range, front epoch and
  GDN generations. It does not yet cover stream scratch reallocation.
- One feature is one local commit; no push. The previous qwen4 feature is
  committed on `qwen4-two-card`.

## Approaches considered

1. **Staged, GPU LM head first (selected).** Move the MTP CPU LM head to the
   GPU and put the target's host-staged head on the same device-in/out path;
   measure head-off/on for spec0, N-gram and native MTP, then decide whether to
   move the MTP block and target Q5_K FFN.
2. **GPU MTP block + MTP LM head in one pass.** Move the nextn block, its Q5_K
   MoE, head mixer and LM head to the GPU; leave the target token head/MoE as
   is. This is a direct answer to the selected option but has more risk and does
   not first measure the largest single per-draft cost (the LM head).
3. **Full end-to-end qwen4 GPU decode.** Shared GPU LM head, target Q5_K token
   FFN, GPU MTP block and MTP graph. Largest scope; necessary for the full
   llama.cpp gap, but too large to approve without Stage 1 data.

Approach 1 is selected because the native MTP CPU head is roughly 509M MACs per
draft against roughly 110M for the whole MTP block (from the Qwen4 tensor
shapes). The target head is already a GPU `gemvStream` GEMV; Stage 1 replaces
its host staging and per-row verification loop with a device-in/out head and
batches the verification rows. The MTP head is the large CPU term, and the same
Q6_K weight is used by both the target and the drafter. Each later stage has a
natural measurement gate.

## Stage 1 design: shared GPU Q6_K LM head

### Scope

Stage 1 adds a single device LM-head path and uses it in four places:

1. target single-token head;
2. target verification-batch head (`computeAllLogits=true`, N rows);
3. target prompt-prefill head (last row only, N=1);
4. native MTP draft head (N=1).

The target token head must compute its hc head mixer on device (`needHost=false`)
and feed the resulting device row to the GPU LM head. The batch head does the
same for its head rows. The target already computes its `gemvStream` GEMV on
the GPU; the new head removes the host headMix upload, the per-head sync and
the per-row verification loop, and uses `gemmGrouped` for the N-row batch.

The MTP CPU block still computes the MTP block and its nextn hc head mixer on
the CPU; Stage 1 uploads that one `headMix` row and runs the LM-head GEMV on
the GPU. The existing target `mm`/`gemvStream` head and the MTP
`computeLmHeadRow` head remain the fallbacks and the path for dumps, traces and
unsupported LM-head types/shapes.

### GPU head API and buffers

Add to the qwen4 GPUModel area:

```cpp
enum class Qwen4LmHeadStatus { Ok, Refused, Error };

Qwen4LmHeadStatus qwen4LmHeadDev(uint32_t nRows, const float *devHidden,
                                 uint32_t type, const uint8_t *hostW,
                                 uint32_t rowBytes, uint32_t rows,
                                 uint32_t cols, float *hostLogits,
                                 std::string &errMsg);
Qwen4LmHeadStatus qwen4LmHeadHost(uint32_t nRows, const float *hostHidden,
                                  uint32_t type, const uint8_t *hostW,
                                  uint32_t rowBytes, uint32_t rows,
                                  uint32_t cols, float *hostLogits,
                                  std::string &errMsg);
uint64_t qwen4StreamScratchEpoch() const;
```

- `rows` is vocab and `cols` is hidden. `hostW`/`type`/`rowBytes` come from
  `lmHead_`; the Model wrapper computes `rowBytes` with the GGML block mapping.
- `qwen4LmHeadDev` resolves the weight through the stream cache. `nRows == 1`
  uses `gemvDevice` (device activation/output); `nRows > 1` uses `gemmGrouped`
  with `devX`/`devOut` and its `m == nRows` output layout. It ensures a device
  logits buffer of `nRows*rows` floats, downloads to `hostLogits` and syncs.
- `qwen4LmHeadHost` uploads `hostHidden` into a device input scratch and calls
  the device path. That is the MTP CPU-block entry point.
- Device buffers added to the qwen4 GPUModel members: `q4LmHeadX_` (host-input
  scratch), `q4LmHeadLogits_` (logits), with capacities. They are freed in the
  same cleanup as the other qwen4 device buffers.
- `qwen4StreamScratchEpoch` is a uint64 generation bumped whenever a shared
  streamed-GEMV/GEMM scratch buffer used by the token graph is allocated or
  reallocated (`streamX_`, `streamO_`, `streamW_`, the pinned staging buffers,
  `streamQ81_`, `q8k_`, and the row-index scratch). It is read by the token
  graph key; see the next section.

The Model wrapper (declared in `Model.hpp`, defined where `qwen4GpuModel()` is
available) is:

```cpp
Qwen4LmHeadStatus qwen4GpuLmHeadDev(const float *devHidden, uint32_t nRows,
                                    float *hostLogits,
                                    std::string &errMsg);
Qwen4LmHeadStatus qwen4GpuLmHeadHost(const float *hostHidden, uint32_t nRows,
                                     float *hostLogits,
                                     std::string &errMsg);
bool qwen4GpuHeadRequested() const;
```

It checks `!lmHead_.empty()`, the requested env, and the call into the qwen4
GPUModel. `qwen4GpuHeadRequested()` reads `TINYCODER_QWEN4_GPU_HEAD`; Stage 1
defaults it off. The model methods are not in `ModelMtp.cpp`'s anonymous
helpers; `ModelMtp.cpp` calls the same public Model methods.

### Target token head

Current path: token head hcMix with `needHost=true`, then `mm(lmHead_)`, which
on the GPU path is `gemvStream` with host staging and a sync. Stage 1:

- When the GPU head is requested and the target is on the device front (and no
  dump/trace), call the token head hcMix with `needHost=false`; the headMix is in
  `q4MixDev_`.
- Call `qwen4GpuLmHeadDev(q4MixDev_, 1, row, err)` for the row the caller
  needs.
- Keep the MTP-capture download of the pre-head residual in its current place.
- On a pre-launch GPU refusal (unsupported type/shape, LM head not resident or
  over budget), recompute the token head hcMix with `needHost=true` and use the
  existing target `mm`/`gemvStream` head. A real CUDA error is fail-closed
  (existing `gpuFailed` path), not a silent fallback.

### Target batch head

Current batch head calls `hcMixBatch(..., needHost=true)` and then `mm` per
required row (`gemvStream` with host staging on the GPU path). Stage 1:

- When requested and on the device front, call `hcMixBatch` with
  `needHost=false`. The head rows are in `q4MixDev_`.
- If `computeAllLogits` is true, call
  `qwen4GpuLmHeadDev(q4MixDev_, N, logits.data(), err)`.
- If `computeAllLogits` is false, call it with
  `q4MixDev_ + (N-1)*H`, `nRows=1`, and the single output row.
- Keep the MTP capture of the pre-head residual before this head work.
- On a pre-launch refusal, recompute the head hcMix with `needHost=true` and use
  the existing `mm` row loop.

The target prompt prefill uses the last-row form. The verification batch uses
the N-row form. The batch path already drops the token graph on every batch.

### Native MTP head

`mtpStepQwen4` currently computes the nextn hc head mixer and calls the CPU
`computeLmHeadRow` when `computeLogits` is true. Stage 1:

- Split that tail so `mtpStepQwen4` can return the `headMix` row when logits are
  requested; it does not call the CPU LM head when the GPU head is selected.
- In `mtpDraft`, when the GPU head is requested, call
  `Model::qwen4GpuLmHeadHost(headMix.data(), 1, logits.data(), err)` to produce
  the draft logits, then the existing CPU argmax. The CPU `computeLmHeadRow` is
  the fallback on a pre-launch refusal.
- `mtpSyncCommitted` continues to call the MTP block with `computeLogits=false`;
  it never runs the LM head.
- The MTP CPU block, its KV cache and its target-hidden sync are unchanged in
  Stage 1. A pre-launch refusal uses the CPU `computeLmHeadRow`; a real CUDA
  error is a device failure (reported/poisoned), not a silent CPU fallback.

The drafter's `setMtpCapture`/hidden capture path is unchanged.

### Precision and fallback contract

- The shared GPU head uses `lmHead_` Q6_K, the same matrix the target's current
  `mm`/`gemvStream` head uses. The MTP CPU fallback still uses `computeLmHeadRow`
  (Q8_K when `lmHeadQ8K_` is built). The GPU MTP head therefore may propose
  different draft tokens than the current CPU MTP head; the target verification
  is the correctness gate and the final output must match spec0. The benchmark
  reports the acceptance rate and draft count so a precision-driven proposal
  change is visible.
- Target fallback is the existing `mm`/`gemvStream` head (GPU compute with host
  staging), not a CPU head. MTP fallback is `computeLmHeadRow` (CPU Q8_K).
- The head API distinguishes pre-launch refusal from CUDA failure. Add
  `enum class Qwen4LmHeadStatus { Ok, Refused, Error }`. `Refused` covers an
  unsupported type/shape, a head matrix that is not resident and does not fit
  the stream-cache budget (including a head weight that would otherwise be
  implicitly streamed by `gemmGrouped`), or a head not yet prepared. `Error`
  covers `cudaMalloc`/`cudaMemcpy`/kernel-launch/CUDA failures, including a
  failure to allocate the logits or host-upload scratch.
- Only `Refused` falls back. The target sets `gpuFailed` on `Error`; the MTP
  reports the device error and does not silently continue. A logits/upload OOM
  is `Error`, not `Refused`.
- The head requires the LM-head matrix to be resident in the stream cache; it
  does not use the implicit whole-matrix streaming path. The head resolves or
  reserves the LM-head entry before launch and returns `Refused` if the budget
  cannot hold it. The existing target `mm` fallback may itself stream; that is
  the old path's behavior, not a new head contract.

### Token graph and stream scratch

The target token graph captures `gemvDevice`/`gemmGrouped` kernels that can read
the GPUModel's shared stream scratch (`streamQ81_`, `streamX_`, etc.). A GPU
head that allocates or grows one of those buffers after the graph is captured
would leave the graph pointing at a freed scratch buffer. Stage 1 must make this
impossible or detectable:

- Add `q4StreamScratchEpoch` to the GPUModel and bump it at every allocation or
  reallocation of a shared stream scratch buffer listed above.
- Add the epoch to the token graph key alongside the front epoch, model/owner,
  model generation and GDN generations. If it changes, the graph is dropped and
  must warm up again before capture.
- The GPU head first runs on the warmup token after the layer range; the token
  graph capture on the following token therefore happens after the head's
  scratch has been sized. If the head later grows a scratch buffer (for example
  a batch head with a larger N), the epoch guard drops the graph. The batch path
  also drops the graph on every batch.
- The token graph capture is gated on one successful GPU head read (or an
  explicit prepare call) when the GPU head is enabled. The GPU head's logits and
  host-upload buffers are not captured by the graph and may grow without
  invalidating it; only the streamed-GEMV/GEMM scratch needs the epoch guard.

The stream-cache weight entries themselves do not move when the LM-head entry is
inserted. The LM-head entry is resolved once and shared between target and MTP.
The stream-cache budget must be able to hold it; if it cannot, the GPU head
returns `Refused` before launch and the existing target `mm`/MTP CPU head is
used. The head does not take `gemmGrouped`'s implicit streaming path for the
LM-head matrix.

### Environment and defaults

- `TINYCODER_QWEN4_GPU_HEAD=0` (default in Stage 1) disables the GPU head; `=1`
  enables it. The benchmark script sets it per arm.
- After the two-card qwen4 token/text parity and the head-on benchmark pass, a
  follow-up can flip the default to on.
- The existing `TINYCODER_QWEN4_GRAPH`, `TINYCODER_SPEC`,
  `TINYCODER_SPEC_DRAFTER=mtp` and `TINYCODER_QWEN4_TOKEN_FRONT_DEV` switches
  keep their current meanings.
- `TINYCODER_QWEN4_GPU_CACHE_MB` remains the stream-cache budget knob.

### Measurement and gates

Add `scripts/qwen4_native_mtp_bench.sh` (method in the repo, not `/tmp`). It
must refuse to run without a visible CUDA device and must label every arm. It
runs on the two-card box, serially, with the canonical protocol:

```
tinycoder_bench --model <qwen4 part1> --gpu --n-prompts 512 --n-gen 128 \
  --reps 1 --threads 36
```

Arms (three serial runs each, report mean and spread):

| arm | env |
|---|---|
| plain | `TINYCODER_SPEC=0 TINYCODER_QWEN4_GPU_HEAD=0` |
| default N-gram | `TINYCODER_QWEN4_GPU_HEAD=0` |
| native MTP | `TINYCODER_SPEC_DRAFTER=mtp TINYCODER_QWEN4_GPU_HEAD=0` |
| plain + head | `TINYCODER_SPEC=0 TINYCODER_QWEN4_GPU_HEAD=1` |
| default + head | `TINYCODER_QWEN4_GPU_HEAD=1` |
| native MTP + head | `TINYCODER_SPEC_DRAFTER=mtp TINYCODER_QWEN4_GPU_HEAD=1` |

The script records the commit, GPU/driver, `TINYCODER_GPUS`, graph capture
counts and the configured cache budget. It runs a fixed-prompt greedy token dump
with head off/on and compares the token ids, and it runs
`scripts/text_gate.sh qwen4` with head off/on, recording the known
batched-prefill failure as a pre-existing condition. Stage 1 does not require
that text gate to pass; fixing the batched-prefill failure is separate work.

No new published row is written until that separate text-gate failure is fixed
and the three-run same-box measurement is available. Stage 1 numbers are
diagnostic.

Stage 1 success criteria:

- GPU head on/off produce identical greedy token ids on the fixed parity prompt.
- The qwen4 text gate's outcome is reported with head off/on; the pre-existing
  batched-prefill failure is unchanged, and a new failure is a regression.
- The head-on native MTP is faster than head-off native MTP; the target spec0
  and default N-gram rows improve or do not regress.
- The target token graph is not recaptured every token because of head
  allocations; graph capture counts are recorded.

### Files

- `include/gpu/Qwen4Head.hpp` (status enum, env and call-site helpers)
- `include/gpu/Qwen4Runtime.hpp` (shared GPU-head prepared gate)
- `include/Int8Gemm.hpp` and `src/cpp/core/cuda/gemm/GemmDispatch.cu`
  (`int8GemvQ6KUsable` capability preflight)
- `include/GPUCompute.hpp` (GPUModel head buffers; includes Qwen4Head)
- `include/GPUComputeQwen4.hpp` (GPU head API, scratch signature and release)
- `include/Model.hpp` (Model head wrappers, request gate, MTP headMix output)
- `src/cpp/core/cuda/forward/GPUComputeQwen4Head.cu` (Q6_K head, residency and
  status, scratch signature, cleanup)
- `src/cpp/core/cuda/forward/GPUComputeStream.cu` (head-buffer release from the
  stream-cache cleanup)
- `src/cpp/core/ModelForwardQwen4.cpp` (Model wrappers, target token-head
  include, graph state/key/prepared gate)
- `src/cpp/core/ModelForwardQwen4TokenHead.hpp` (moved token output head,
  device/Refused/Error paths)
- `src/cpp/core/ModelForwardQwen4BatchLayers.hpp` (target batch/prompt head)
- `src/cpp/core/ModelForwardQwen4TokenGraph.hpp` (scratch signature/prepared
  capture gate)
- `src/cpp/core/ModelMtp.cpp` (MTP headMix split and shared host head)
- `unit_tests/Qwen4GpuHeadTest.cpp` (GPU Q6_K head probe; skips without the
  qwen4 model path and a CUDA device)
- `unit_tests/Qwen4TokenFrontApiTest.cpp` (compile-time API and policy
  contract)
- `scripts/qwen4_gpu_head_parity.sh` (fixed-prompt head-off/on token parity)
- `scripts/qwen4_native_mtp_bench.sh` (six-arm canonical measurement; writes
  no benchmark row)
- design/plan docs; benchmark page only after the gate

### Stage 1 implementation notes

- The shared GPU head accepts `lmHead_` Q6_K only; other LM-head types return
  Refused and use the existing target/MTP fallback.  The nRows == 1 path also
  preflights `int8GemvQ6KUsable()` and returns Refused (not Error) when
  `TINYCODER_INT8_Q6K=0`, `TINYCODER_INT8_GEMM=0` or the device lacks the
  int8 engine; the nRows > 1 `gemmGrouped` path keeps its per-token Q8_K
  fallback.
- The stream-scratch epoch is implemented as
  `GPUModel::qwen4GraphScratchSignature()`, a read-only fingerprint of the
  scratch pointers the token graph can capture, stored in the graph key.  The
  first successful target-token head refreshes the stored signature only while
  no graph exec exists, so the next token can capture; a later head allocation
  stays detectable and drops the graph.
- `qwen4GpuHeadMarkPrepared()`/`qwen4GpuHeadPrepared()` gate the first token
  graph capture on the head's first settled decision: a successful read or a
  deterministic Refused (which allocates nothing).  A cache-tight run therefore
  keeps its token graph; `qwen4TokenRuntimeReset()` clears it.
- Refused logs its reason once per head site and Error logs every occurrence at
  the target token, target batch and MTP head sites; the target/MTP Error paths
  still poison the qwen4 runtime.
- The GPU head probe covers one-row and two-row host heads and the refusal arms
  (int8 disabled, cache budget below the head size); the CPU policy test covers
  the prepared/poison gates, batch row selection and the signature mix.
- The target token output head moved to `ModelForwardQwen4TokenHead.hpp`; the
  target batch head is in `ModelForwardQwen4BatchLayers.hpp`; both stay under
  the 2,000-line source rule.
- The new GPU branches are USE_CUDA-guarded; the CPU target/MTP path keeps the
  existing host `mm`/Q8_K head.  The pre-existing qwen4 token-runtime code
  remains as committed.

### Validation in this container

- Full CPU suite: **202 tests, 161 passed, 0 failed, 41 skipped**.
- Warning build: a fresh Release sm_75 configure/build reports **0 warnings**.
  The checked-in `build-warn` cache is stale (CUDA arch 52, empty toolkit) and
  was not used for the warning verdict.
- Canonical header check: **all 256 source files** carry the header.
- The GPU probe now covers nRows=1/2 and the `TINYCODER_INT8_Q6K=0`,
  `TINYCODER_INT8_GEMM=0` and tiny-cache refusal arms; the CPU policy tests
  cover the prepared/poison gate, batch row selection and signature
  sensitivity.  The GPU arms remain skipped here.
- GPU gates remain unrun: `/dev/nvidia*` is absent, so the Q6_K head probe
  skips, the parity and benchmark scripts refuse, and there is no numeric head
  parity, target head-off/on token parity, qwen4 text-gate head record, graph
  capture count or three-run measurement.  No benchmark row is written; the
  two-card run is the remaining Stage 1 gate.

## Stage 2 outline: MTP block on the GPU

After Stage 1 data:

- Add a dedicated MTP KV slot to the qwen4 attention state and keep the MTP KV
  cache on device (the CPU MTP KV cache remains the fallback).
- Load the MTP layer's dense and Q5_K expert weights on card 0's GPUModel.
- Add a GPU MTP step mirroring `mtpStepQwen4`: `eh_proj` prep, hcMix, attention,
  Q5_K per-expert MoE (the batched path already has `qwen4MoeExpert` for Q5_K;
  expose it for nTok=1), hc head mixer and the Stage 1 GPU LM head.
- Keep the target hidden handoff/committed-token sync in its current host form
  first; optimize the hidden round trip only after the block is correct.
- Reuse the stream-scratch epoch/token-graph guard; the MTP GPU step uses the
  same q4 front buffers and stream scratch as the target, so a target graph must
  be dropped or protected whenever the MTP step reallocates them.

This stage should be approved as a plan only after Stage 1's measurement says
the CPU MTP block is still the dominant drafter cost.

## Stage 3 outline: target Q5_K FFN and MTP graph

- Add a Q5_K per-expert device path for the target token FFN using the existing
  `qwen4MoeExpert`/router route, with the same readiness and fallback rules.
- Optionally graph the MTP draft step and eliminate host hidden round trips if
  Stage 2 shows launch overhead remains.
- Re-measure; this is the scope that also targets the target single-token
  decode, not just the drafter.

## What the Stage 1 implementation leaves

- Run the two-card GPU head probe, `scripts/qwen4_gpu_head_parity.sh` and
  `scripts/qwen4_native_mtp_bench.sh`; record head-off/on token parity, the
  pre-existing text-gate head record, graph capture counts and the three-run
  spread.
- Stage 2 (MTP block on the GPU) and Stage 3 (target Q5_K FFN and MTP graph)
  remain measurement-gated outlines.
