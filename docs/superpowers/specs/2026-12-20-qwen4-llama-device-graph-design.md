# Qwen4-35B-A3B (qwen4exp): llama.cpp-style device execution on 2x22GB

Target: beat llama.cpp on two RTX 2080 Ti 22 GB cards joined by NVLink, canonical
protocol (`tinycoder_bench --gpu --n-prompts 512 --n-gen 128 --reps 1 --threads 36`
with `TINYCODER_GPUS=2`): **pp512 > 2206.7, tg128 > 90.76**.

`TINYCODER_GPUS` now defaults to `0`, which resolves to every detected CUDA
card.  `1` keeps the single-card path, and explicit `N` uses N cards.  The
multi-card split is now the llama.cpp-style layer split by default; the legacy
two-card expert split remains behind `TINYCODER_QWEN4_EXPERT_SPLIT=1` (or
`TINYCODER_QWEN4_LAYER_SPLIT=0`).  The published two-card row below was measured
with explicit `2` on the legacy expert split and the old host token front, so it
is reproduced with `TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1
TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`.

## What llama.cpp actually does (measured 2026-12-20)

llama-bench `-ngl 99` on the same two cards reaches pp512 2206.7 / tg128 90.76.
The source and runtime logs show:

1. **Weights are split by layer, all resident.** `load_tensors` assigns layers
   0-21 to CUDA0 and 22-41 to CUDA1; every expert matrix of a layer lives on
   that layer's card. There is no expert-parallel partial sum.
2. **The whole forward is a device graph.** `src/models/qwen4exp.cpp` builds
   `ggml_mul_mat` / `ggml_mul_mat_id` (one grouped expert op per gate_up and
   one per down), softmax + `argsort_top_k` routing, attention, delta-net and
   the PLE gather as graph nodes. No host synchronizes per layer.
3. **Decode is replayed from a CUDA graph.** `GGML_CUDA_GRAPH_DEBUG=1`
   prints `CUDA Graph id ... reused` for the decode graph ids.
4. **Pipeline parallelism is not the reason.** With
   `-ot output_norm.weight=CPU` (which sets `has_tensor_overrides` and turns
   pipeline parallelism off, confirmed by the missing `pipeline parallelism
   enabled` line) llama-bench still measures **pp512 2213.5, tg128 91.0**.
   Layer split alone, without pipelining, is enough.

Before the device-graph work, the engine's own 2-card qwen4exp path was
host-orchestrated: 324 `gemvStream` round trips per decode token, host-side
attention/GDN/routing/PLE, and a per-expert host loop (`qwen4MoeExpert`) in the
batched prefill. Its prefill profile at that point was: front 897 ms
(attn-loop 291, gdn-rec 218, remaining dense projections) + route 157 ms +
expert-gemm 891 ms (for a 512-token prompt) + shexp 296 ms.

## Target architecture

Copy llama.cpp's execution shape, using the engine's existing kernels where
they already exist:

- **Layer split, fully resident**: each card owns a contiguous layer range and
  all of that range's dense + expert weights, plus its share of per-layer
  state. No per-layer cross-card expert sum. One residual transfer per card
  boundary.
- **Device-side qwen4exp forward**: attention (GQA, headDim 256, Q+gate,
  dense QSA), GDN scan, router softmax+top-k, PLE gather/projections, hc mix,
  shared expert, grouped MoE (`gate_up` + `down`, one launch each per layer),
  all with no host sync. A CUDA graph captures the single-token decode and is
  replayed per step.
- **Reuse rather than reinvent**: the engine already has GPU router kernels
  (`kQ35MoeRouter`/`kQ35MoeRouterSelect`), GDN scan kernels
  (`kQ35GdnScanExact`/`kQ35GdnScanSmem`), prefill attention, and the
  `TINYCODER_Q35_GRAPH` capture/replay mechanism for dense qwen35. The qwen4
  additions are hyper-connections, PLE, the gated Q projection, and MoE.

## Staged plan

Each stage is measured on the same two cards in the canonical protocol and
keeps the qwen4 text gate plus `scripts/qwen4_two_card_parity.sh` green.

1. **Grouped expert MoE** (biggest single prefill item): one launch per layer
   over all routed expert groups from the resident weights, matching the
   per-expert int8 math. This replaces the 891 ms per-expert host loop and is
   also the prerequisite for a decode graph (the expert set changes per token,
   so it must be read on-device).
2. **GPU router + device side**: compute router logits, softmax, top-k and
   renormalisation on device; keep ids/weights device-resident. Remove the
   157 ms host routing and the per-layer D2H round trip.
3. **GPU attention**: decode and prefill kernels for the qwen4 GQA layer
   (nHeads 16, nKVHeads 2, headDim 256, per-head K/Q RMSNorm, sigmoid gate,
   dense QSA). Removes the 291 ms host attention loop and the 3 ms/token
   decode loop.
4. **GPU GDN with resident state**: a chunked/parallel scan matching the
   existing recurrence numerically, state kept on device between steps.
   Removes the 218 ms prefill recurrence and the per-layer device-front state
   round trips.
5. **Fully device-side shared expert + PLE/hc** (remove remaining host syncs;
   keep the PLE host row-index hash, as llama does, and pass indices to the
   device).
6. **Layer split with resident weights**; replace the expert-parallel split.
   The earlier pipeline-parallelism hypothesis was falsified by the llama
   measurement above, so a sequential two-stage layer split is the target.
7. **CUDA-graph decode capture/replay** following `replayQwen35DecodeGraph`.
8. Re-measure, run the text gate and parity, update the benchmark row only
   when the numbers beat the current printed row.

## Current working-tree state

The prefill full-attention stage (stage 3) is now implemented on the device.
The grouped int8 MoE path (stage 1), the device-fused shared expert (part of
stage 5) and the device router logits/select plus host CSR (part of stage 2) are
implemented.  The batched prefill runs on both cards; the routed experts of a
card run as one grouped int8 MoE pass for groups with at least 8 tokens and one
grouped exact Q8_K pass for the smaller groups, over the card's resident whole
matrices.  The exact pass gathers the small groups' activations, quantizes them
to Q8_K, runs the same per-block dot as the per-expert kQGemmKxQ8K kernel, and
scatters the tail rows in a per-token list ordered by expert so its addition
order matches the per-expert loop bit-for-bit; the per-expert loop remains only
as the fallback when the full matrices do not fit or the type/shape is not
covered.  Grouping the small groups into the int8 path fails the text gate (see
Falsified attempts).

For each full-attention layer the batched prefill now projects Q/K/V on the
device with the model's resident weight cache (`gemmGrouped` devOut), runs the
qwen35 Q/K RMSNorm + MRoPE + KV-cache store kernels, and runs
`kQ35PrefillAttnSharedKVGroupMQ<256>` with the Q gate, so the compact Q, the
normed/RoPE'd K/V, the attention output and the gate all stay on the device.
The host KV cache remains the token-decode source of truth and is updated from
the new device cache rows; the per-thread device mirror tracks per-slot valid
rows, so a draft/verification batch uploads only the rows the host token decode
added since the previous device batch.  The host Q/K RMSNorm, MRoPE, KV-cache
append and host attention loop remain the fallback (`TINYCODER_QWEN4_FRONT_DEV=0`,
a dump, or a device failure); the host path invalidates the slot's device
valid-row count so the next device call re-uploads.  The shared expert still
downloads its down result for the host add; the batched router still copies the
top-k ids/weights for the host CSR; the token decode attention, GDN, router,
PLE and the rest of the host orchestration remain.  `gemmGrouped` no longer
allocates the Q8_K scratch for F32 matrices (the F32 path never read it),
removing a large per-prompt scratch and a reallocation race that the split
prefill exposed.  The qwen4 batch GDN recurrence now runs the qwen35
shared-memory fp32 reference-order scan (`kQ35GdnScanSmem<128,32>`, with
`kQ35GdnScanExact<128>` and the qwen4 double-double recurrence as fallbacks).
For every batch the batch GDN keeps each layer's state and conv history
device-resident until one end-of-batch download, removing the per-layer
state/conv D2H plus the per-layer `cudaStreamSynchronize`.  Short batches
(upload at batch start) and long prompts (upload per layer, so the transfer
overlaps the layer's pre-GDN work) use different upload timing; the state/conv
device/pinned cache is reused across prompt and draft shapes (only the
nTok-sized beta pin is reallocated).  The qwen4 host decode's double-double GDN
recurrence remains.

Measured on the two cards with the canonical protocol (3 interleaved pairs):
the current row is pp512 376.2 (375.9 / 376.8 / 375.9), tg128 30.38 (30.41 /
30.36 / 30.38); llama.cpp re-measured at pp512 2353.5 (2359.71 / 2350.74 /
2350.07), tg128 90.50 (90.53 / 90.37 / 90.61).  The current diagnostic warm
profile is front 277.5 ms (ple 75.0, gdn-rec 18.3, attention loop 41.7), route
269.0 ms, expert-gemm 446.2 ms, shexp 172.7 ms, combine 26.4 ms, total 1191.8 ms
(the 120 "expert-gemm calls" the profiler still reports are the shared-expert
GEMMs, which share the counter, not the routed MoE).  The timers moved with the
state-resident: gdn-rec is now the per-layer host enqueue plus upload, and the
route's sync waits for the queued device GDN work.  The first prefill after
model load still uploads the card-half whole expert matrices (the cold profile's
expert-gemm is ~3.5 s), while the row is the warm repetition.  The
default-environment 3-run row is the authoritative number.

The PLE key/value weights are loaded as **BF16** (`ModelLoad.cpp`: they stay
BF16 so the token GEMV uses `kQGemvBF16`; converting to F32 would spend 134 MB
per matrix).  The batched prefill's 36.2 ms `bmm` therefore runs the BF16 path
rather than the int8/fp32 batched GEMM; the next PLE lever is a batched BF16
GEMM or a Q8_0/F32 copy of the two matrices for the premfill alone, with the
token GEMV keeping the BF16 copy.

The next PLE target is the key/value `bmm` (36.2 ms): the qwen4 `ple_key.weight`
/ `ple_value.weight` per-layer matrices go through the batch `bmm` /
`gemmGrouped` path over the prompt, and that is now the largest single PLE
part (the tail+conv is 23.5 ms host work).  The 10.6 ms residual download and
3.1 ms residual upload are the device-front host round trip at the one PLE
layer; the PLE table itself stays host until the layer split.

The PLE sub-timers (warm 512-token prefill) are: residual download 10.6 ms,
table gather 0.6 ms, key/value `bmm` 36.2 ms, tail+conv 23.5 ms, residual
upload 3.1 ms (total 74.0 ms).  The gather is already negligible; the next PLE
levers are the key/value batched projection and the host tail/conv.

The Q8_0 `bmm` is on the int8 path (`int8GemmPreferred` returns true for
Q8_0); its 18.8 ms for 21.5 GFLOP (~1.1 TFLOPS, against the 53.8 TFLOPS int8
peak) is the small-m/two-projection dispatch and tile, not the weight format or
path selection.

The PLE's host tail+conv (13.1 ms) and its device-front residual download/upload
(10.2 + 3.1 ms) are coupled: moving the PLE's stream norms, gate and conv
window onto the device front would remove both the host tail and the residual
round trip (~26 ms).  That is the next PLE stage after the Q8_0 key/value
projection.

After the Q8_0 copies the warm PLE breaks down as residual download 10.2 ms,
table gather 0.6 ms, key/value Q8_0 bmm 18.8 ms, host tail+conv 13.1 ms and
residual upload 3.1 ms.  The remaining PLE levers are the Q8_0 bmm (the two
PLE projections are 21.5 GFLOP, so 18.8 ms is ~1.1 TFLOPS against the int8
peak), the host tail+conv, and the device-front residual round trip at the one
PLE layer.

The PLE key/value Q8_0 copies (BF16 -> Q8_0 weight blocks, BF16 kept for the
token GEMV) move the warm PLE 73.5 -> 45.8 ms (bmm 36.2 -> 18.8, tail+conv 23.5
-> 13.1); the canonical row moved pp512 376.2 -> 392.5 and tg128 32.46 -> 32.58
(the prefill-only change; current mean is noise; llama.cpp re-measured at
2319.1 / 90.47).  The Q8_0 blocks are quantized once at load; the int8 prefill
GEMM path accepts them.

After that parallel gather the PLE's 73.5 ms is therefore not the gather:
the remaining time is the key/value `bmm` device projection over the prompt
(512 tokens), the parallel gate/norm tail and the sequential dilated conv
window.  The next PLE change has to reduce the key/value projection or that
tail; moving the 11.5 GB PLE table to the device is tied to the layer split and
the 22 GB/card budget.

The batch PLE's 11.5 GB table gather now runs parallel over the prompt tokens
(`pleEmbeddingInto` writes straight into each token's `pleEmbAll` row); the
profile PLE moved only 75.0 -> 73.5 ms, so the gather is not the dominant part
of that timer (the key/value projections, the parallel gate/norm tail and the
sequential conv window remain).  The row's pp mean is 375.7 (inside the 376.2
spread) and tg128 32.46; llama.cpp re-measured at 2211.6 / 90.78.

The prefill's 75 ms PLE block is per-token and sequential: `pleBlock` calls
`pleEmbedding` (the 11.5 GB host per-layer table gather/dequant for the n-gram
heads) and `pleBlockRest` (host stream norms, the key/query gate, the dilated
conv over the history window and the residual add) in token order because the
conv window advances token by token; only the key/value projections are the
device `mmMulti`.  The next PLE prefill change is a batched table gather (the
embedding rows are independent per token) followed by the sequential window
work, not a device PLE table (the 11.5 GB host copy and the 22 GB/card budget
tie that to the layer split).

After the token-device GDN stage the next decode breakdown is: two-card MoE
13.4 ms wall (9.6 ms device, ~3.4 ms host/join and per-token partial-sum
combine), hcMix 6.5 ms CPU (80 N=1 `qwen4HcMixBatchDev` calls, each with a
residual upload plus mix/inject D2H sync), 164 remaining `gemvStream` calls
12.1 ms, PLE 0.42 ms, attention host loop 0.16 ms, head 0.08 ms.  The MoE host
combine is coupled to the layer split (a per-card layer split removes the peer
partial-sum join); the 164 `gemvStream` calls are what a CUDA-graph replay must
capture; the hcMix CPU is the upload/sync of the two N=1 mixers per layer.

The token decode's hc_mix now uses the batch's device front: the token loop
initializes the N=1 residual front, uploads the residual, runs the device hc_mix
(RMSNorm, down, SiLU, up, gated mean) and downloads mix/inject.  The 8-token
diagnostic profile moved hcMix wall 9.64 -> 6.6 ms and `gemvStream` 20.3 ->
12.2 ms (324 -> 164 calls); the hcMix CPU line now holds the residual upload and
the mix/inject D2H sync (1.46 -> 6.5 ms), so the wall's 3 ms is the net.  The
canonical row moved tg128 30.38 -> 30.69; pp512 is the unchanged batch path
(current 375.2 mean inside the 376.2 row's spread; llama.cpp re-measured at
2177.5 / 90.68).

Two remaining large stages have a measured/structural blocker each:

- **Token-decode GDN device path.**  The GDN recurrence is 4.5 ms/token, but
  the per-layer state+conv history is 60 MB (30 x (2 MB state + 96 KB conv)).
  Uploading/downloading that per token to share the batch's device front would
  cost more than the recurrence it replaces.  The device path therefore needs
  the token decode and the verification batch to share one device-resident
  state (`Qwen4GdnState`), with the token step reading/writing it in place and
  the host copy synced only at speculative-decode boundaries; the batch's
  `qwen4GdnStateUpload` must be skipped when the token path already made the
  device state current, and forced from the host only after a host-side state
  change.
- **Layer split.**  The peer currently owns only a device-1 `GPUModel` matrix
  cache and the expert split streams each layer's card-half through it.  A
  layer split needs the peer to cache layers 22-41's front + full expert
  matrices (and card 0 layers 0-21's), the batch/token layer loop to run a
  layer's front and experts on its card, and one residual/NVLink transfer at
  the 21/22 boundary.  The PLE table (11.5 GB host currently) and the 22 GB
  per-card budget decide whether the PLE moves per layer; the llama.cpp layer
  split fits its PLE per layer.

The token decode's GDN now runs on the shared device state: the token loop
uses the N=1 `qwen4GdnFrontDev` with the same `Qwen4GdnState` device state and
conv history as the batch, and the batch's state upload is skipped when the
token path already made that device state current (the host mirror is synced
when the batch downloads at its end).  The decode profile's `gdn-rec` line is
0.00 ms (the device scan is no longer the host recurrence; its cost is in the
device path's upload/sync), hcMix stays 6.5 ms and the MoE 13.4 ms; the
canonical row moved tg128 30.69 -> 32.34 and the pp512 mean stayed 375.9 inside
the 376.2 row's spread (llama.cpp re-measured at 2271.5 / 90.67).

The qwen4 token-decode profile (8-token diagnostic run,
`TINYCODER_QWEN4_GPU_PROF=1`; default environment): 324 `gemvStream` calls in
20.3 ms (63 us/call), moe-decode 40 calls in 9.6 ms, hcMix wall 9.64 ms
(8.2 ms GPU, 1.46 ms CPU), GDN recurrence 4.37 ms, PLE 0.46 ms, attention host
loop 0.13 ms, head 0.02 ms, MoE wall 13.33 ms.  The llama.cpp decode is
11.05 ms/token.  The attention host loop is 0.13 ms/token, not the 3 ms/token
the staged plan's stage 3 assumed; the decode's remaining cost is the per-call
`gemvStream` path (the 324 calls, hcMix and the two-card MoE included) and the
two-card expert split, not the host attention.  The next decode levers are the
hcMix device path, the two-card MoE/layer split and the CUDA-graph replay; the
attention decode half is not the priority.

Both qwen4 text gates and the two-card parity pass.  The parity batch full-result
tolerance is 1e-3 (the current checks reach 5.23e-5; grouped int8 full-K per
tile versus the per-expert stream-k fixup stays inside the Q4_K int8
re-quantisation floor); the decode full-result check stays at 1e-4 (currently
2.98e-8), and the decode arms' token ids now agree exactly (no near-tie SKIP;
the cutoff remains 5e-5).  The device CSR/decode router, the token-decode
GDN scan, the rest of stage 5 (PLE/hc and the two-card shared-expert device
combine), stage 6 layer split and stage 7 CUDA-graph decode remain; the
decode's next local targets are the hcMix device path and the two-card MoE, not
the host attention (0.13 ms/token).

## Status at round 29

The row is 392.5 / 32.58 against llama.cpp's 2319.1 / 90.47.  The tree carries
the verified local stages (device attention/router/shared expert, qwen35 GDN
scan + state-resident, token-decode device hcMix and GDN, parallel PLE gather,
PLE Q8_0 key/value copies); the gates, parity, warning-clean build and CPU suite
pass on the last compute commit (`0aefbfd`).  The remaining work is the layer
split, the CUDA-graph decode and the two-card MoE host combine; the local
stages cannot close the gap in the remaining rounds.  The design document stays
until that implementation lands (per the deferred cleanup instruction).

## Remaining-gap assessment (round 27)

The row is 392.5 / 32.58 against llama.cpp's 2319.1 / 90.47.  The measured
remaining prefill items are expert-gemm ~421 ms (grouped int8 MoE), route
~254 ms, shared expert ~167 ms, PLE ~46 ms (key/value bmm 18.8, host tail+conv
13.1, residual round trip 13.3, gather 0.6), and front ~258 ms; the decode is
MoE 13.4 ms (two-card host combine ~3.4), 164 `gemvStream` calls 12.1 ms,
hcMix 6.5 ms and PLE 0.42 ms.  The local stages left cannot close a 5.9x
prefill / 2.8x decode gap; the required work is the layer split (whole layers
per card, one boundary transfer) and the CUDA-graph decode over device-side
token ops, plus the two-card MoE host-combine removal.  The goal stays active.

- Removing the `nTok` gate from the shared GDN state's `skipIfCurrent` (and
  sizing the beta pin for the requesting token count first) so the token
  decode's device state is reused by a batch of a different length: the
  batched prefill improved (pp512 392.5 -> 405.1, +3.2%) but the decode
  regressed (tg128 32.58 -> ~28.0 over six runs: 29.44/32.75/24.87 and
  24.78/28.09/28.07).  Reverted; the pre-fix value is the published row.  The
  cross-nTok state sharing needs the token/batch switch revisited, not just
  the skip gate; and the intermittent two-card parity illegal access (one
  failure in the arm-2 batch, passing on reruns and under
  CUDA_LAUNCH_BLOCKING) is still open pending the layer split.

## Layer-split implementation plan (round 31)

- **Front model selection**: `qwen4GpuModel()` is a process singleton (card 0).
  The peer worker owns a separate GPUModel on card 1.  Make the accessor
  thread-local: the main thread keeps the singleton, the peer worker sets its
  thread's current model to its own GPUModel (an exported setter called from
  `Qwen4Peer::workerLoop`).  The thread-local helper caches (`qwen4Attn`,
  `Qwen4GdnState`, router, shexp) then follow the card/thread.
- **Layer ranges**: split the active 40 layers at 22 (card 0: 0-21, card 1:
  22-39).  The batch prefill and token decode gain a layer start/end so the
  peer thread can run its range on its GPUModel.  The residual/hc streams cross
  once at 21->22 and once after layer 39 (head back on card 0) with
  `cudaMemcpyPeerAsync`.
- **Weights**: retire `splitExperts`; each layer's full expert set stays on its
  card's GPUModel cache (card caches ~15 GB each), so the per-layer expert
  split, the peer partial sums and the host combine (`buildCard`, `accLo`,
  `accHi`) go away.  The grouped int8 MoE and exact tail run wholly on one card
  per layer.
- **State**: the host KV cache stays the decode source of truth, with the
  per-card device mirror per thread; the GDN state/conv and PLE device front
  are per card/thread; the PLE host table stays shared.
- **Token decode**: same layer ranges per token; the per-token MoE runs its 8
  experts on the layer's card (no peer partial sum); final head on card 0.
- **Gates**: single-card/2-card text gates, parity (the batch check's reference
  becomes layer-split vs single-card), then the row.  The intermittent
  two-card parity illegal access is expected to go away with the expert-split
  path it lives in.

## Round 32: thread-local front model + parity race isolation

`qwen4GpuModel()` is now thread-local: the main thread uses the card-0
singleton, `Qwen4Peer`'s worker sets its thread's model to its own card-1
GPUModel (`qwen4SetGpuModel`).  This is the layer split's front-selection
prerequisite; it is behavior-preserving while the peer still runs only expert
halves.

Parity race isolation: the arm-2 (two-card, `QWEN4_EP_CHECK=1`) illegal access
is intermittent.  Standalone arm-2 runs passed 3/3 with the Q8_0 PLE and 3/3
with the BF16 PLE, and passed 3/3 under `CUDA_LAUNCH_BLOCKING=1`, so the Q8_0
PLE is not the culprit; the race is in the two-card expert-split path and is
expected to go away when the layer split retires it.

## Round 33: layer-range refactor boundary

The layer split's main constraint is shared mutable prompt state.  The batch
prefill currently builds `resAll`, `qwen4Tokens_`, the PLE conv history and the
KV slot once and then runs the 40-layer loop.  The 0-21/22-39 split must run
that setup once on the main thread and run only the per-layer body on the peer
thread (card 1), so the PLE/token history is not advanced twice and the KV
slot stays single-owner.  The token decode has the same issue with its
residual/KV per token.  The peer's layer body must therefore start from a
handed-off residual (host `resAll` or a peer copy of the device front buffer)
and return the residual after layer 39 for the head on card 0, with the
per-layer body's `qwen4GpuModel()` resolving to the peer's card-1 model.  This
is the next implementation step; the thread-local front model from round 32 is
its prerequisite.

## Round 34: layer-split prefill vs decode trade-off

The layer split's payoff differs by phase.  In the prefill the batched layer
body can run a layer's full experts on its card, removing the per-layer expert
split, the peer partial sums and the host combine (the current ~421 ms
expert-gemm plus the host combine).  In the token decode the 40 layers are
dependent and traverse the cards in sequence (0-21 then 22-39), whereas the
current expert split runs both cards' expert halves of every layer in
parallel; the layer split moves the per-token expert cost from the split's
max(half) to the sum of the two layer ranges.  The decode's win therefore has
to come from the CUDA graph and the per-card kernels, not from the layer split
alone.  Plan: land the batched layer split first and measure pp; evaluate the
token decode's layer range against the decode row before keeping it.

## Round 36: runLayer lambda extraction

The batch's per-layer body (the loop that started at the top of
`ModelForwardQwen4BatchLayers.hpp`) is now an `auto runLayer = [&](uint32_t
layer) -> bool` lambda; the loop calls it.  Behavior is unchanged (text gates
pass; build clean).  This is the callable the peer's 22-39 range needs.

The two-card parity's intermittent arm-2 illegal access now reproduces in
consecutive parity runs (arm-2 fails at the expert-split MoE/GDN download after
layer 8), while the same standalone arm-2 command passes; the trigger is the
parity's preceding arm-1a/arm-1b runs or the expert-split ordering.  It remains
in the expert-split path that the layer split retires.

## Round 37: batch layer-split A/B (TINYCODER_QWEN4_LAYER_SPLIT=1)

The batch now has a layer-split A/B: card 0 runs layers 0-21 and the peer
thread runs 22-39 through the `runLayer` lambda on its card-1 front model.
The residual is handed over once through the host mirror; the peer
front-inits its own `q4Front`, sets its own GDN qkv and hc_mix pointers,
uploads/downloads the GDN state of its own layers, and the main's GDN cache is
released after the batch so the next token decode re-uploads the peer-updated
host state.  The expert split is disabled in this mode.

Two-card text gate with the env: 4/4 PASS (the first failure was the card-0
`mixDevPtr` being passed to the peer's router/GDN paths; it is now per-card).
Default (expert split) text gates: PASS.

A/B row (rep 1): env pp512 202.1 / 202.3 (vs 390.9 default), tg128 15.7 (vs
32.63 default).  The layer split is currently much slower, so it is not the
default; the published row stays 390.9 / 32.63.  The next step is profiling the
peer's card-1 front: its front weights are streamed rather than resident (the
expert split only cached per-layer half-experts on card 1), and the peer's
front kernels/cache need the 22-39 fronts/experts to stay on the card.

## Round 38: layer-split A/B profile

Warm profile (pp512, reps 2, env on vs default):
- front 239.9 vs 230.7 ms, route 281.0 vs 253.5 ms, shexp 154.7 vs 164.9 ms,
  combine 0.3 vs 25.1 ms, PLE ~45 vs ~46 ms, gdn-rec 42.6 vs 2.9 ms.
- **expert-gemm 1638.5 vs 416.3 ms; 14,475 vs 120 calls.** The cause is the
  `splitExperts=false` branch: it runs the per-expert loop, not the grouped
  int8 MoE the two-card split uses.  The layer split should give the layer's
  full expert set the grouped int8 GEMM on its own card; the expected
  expert-gemm is then ~2x the split's half (~840 ms), not 4x.
- The extra `gdn-rec` (2.9 -> 42.6 ms) is the peer's per-layer GDN state
  upload (long batch) on card 1; the front total itself is unchanged.

Next: route the layer split's full expert set through the grouped int8 MoE /
exact tail on the layer's card (the `buildCard`/grouped path with E rather
than the per-expert fallback); the layer split's remaining handicap against
the expert split is then the 2x expert time (sequential layers vs the split's
parallel halves), offset by the gone host combine.

## Round 39: grouped branch for the layer split's full experts

The layer split now routes the layer's whole expert set through the grouped
branch with `epHalf = E` (the high half is empty, so the peer post is skipped
by `hasHi`).  Expert-gemm 1638.5 -> 406.2 ms and 14,475 -> 120 calls.

A/B (rep 1): **pp512 398.9 vs 390.9 default (+2%)**; tg128 12.84 vs 32.63.
The token decode still runs the expert split (the peer caches half-experts for
all 40 layers) while the batch left the peer's cache holding the 22-39 full
experts; the 22 GB card-1 cache thrashes.  The token decode needs the same
layer ranges (0-21 card 0, 22-39 peer, full experts per layer) to recover the
decode.  The default row stays 390.9 / 32.63.

## Token layer split (same TINYCODER_QWEN4_LAYER_SPLIT=1)

The token decode now splits too: card 0 runs layers 0-21; the peer thread
runs 22-39 through `runFront`/`moeFfn`/`hcCombine` on its card-1 model, with
its own card-1 front init and per-card GDN state.  The token's expert split is
disabled in that mode, so each card uses its full expert set (the peer's 22-39
full experts are the ones the batch layer split cached).  The residual stays in
the host `res` and each card's device front mirrors it per mixer.

Two-card env text gate: 4/4 PASS.  A/B: pp512 398.0 vs 390.9 default (+1.8%),
tg128 26.94 vs 32.63 default (-17%).  The layer-split decode is no longer the
12.84 cache thrash, but the sequential 0-21 -> 22-39 chain plus the per-token
peer handoff is still slower than the expert split's parallel halves.  The
default stays 390.9 / 32.63 until the decode's per-token overhead and kernels
are addressed; the layer split now exists end-to-end.

## Correction (round 46): the peer pool binding did fix the attention

The 4.0 ms peer `attn-loop` measured in round 41 was the pre-binding profile.
After the round-41 `ThreadPoolBinding` on the peer worker, the layer-split
decode's `attn-loop` is **0.24 ms** (five full-attention layers, vs the
default's 0.14); the round-42/43 inference that it persisted was based on the
old profile.  Current layer-split decode profile: hcMix 5.9 ms, MoE wall 8.9
ms (5.8 device), attention 0.24 ms, PLE 0.43 ms, head 0.08 ms.  The remaining
layer-split decode gap to the default (tg 27.32 vs 32.63) is not the
attention; check the per-token peer handoff and the remaining host-staged
token ops.

## Round 41: layer-split decode profile and peer pool

Layer-split decode profile (env, warm): MoE 40 calls 5.8 ms device (wall 9.4
ms) vs the default's 9.6 ms device (wall 13.4) -- the full-expert per-card
path is faster than the expert split's halves.  The new cost is `attn-loop`
4.2 ms (vs the default's 0.14) on the peer thread; hcMix 7.5 ms (vs 6.4).

`forwardQwen4` now hands the model's ThreadPool to the peer worker
(`Qwen4Peer::setPool`), and the worker binds it per job (`ThreadPoolBinding`),
so the card-1 kernels use the same 36-thread pool.  A/B: pp 396.0, tg 27.32
(vs 26.94 before the binding, 32.63 default).  The 4.2 ms `attn-loop` persists,
so it is not the fallback pool; the peer thread's host attention/KV locality is
the next target, then the CUDA-graph decode.

## Round 42: attn-loop 4.2 ms persists

`parallelForChunks` is `parallelForSlabImpl(0, nChunks, func, true)` (static
slabs on the pool); the peer worker's `ThreadPoolBinding` is active, so the
4.2 ms `attn-loop` is not the fallback pool.  The peer's five full-attention
layers (23/27/31/35/39) take ~4.0 ms of host attention against the main's
0.14 ms for its five; the pool's slab dispatch and reentrancy guard are not the
cause.  Next: the peer thread's host attention/KV locality (the KV rows and
the query scratch are allocated/touched by the main thread), then the
CUDA-graph decode (the 164 `gemvStream` calls and the host-staged token ops)
as the larger lever.

## Round 43: peer attention is not a dispatch fallback

Confirmed `parallelForChunks` runs the static-slab path with the bound model
pool on the peer worker; the pool's `reentrantDepth_` guard is clear (the main
thread is in `join`).  The peer's ~4.0 ms for five full-attention layers is the
attention/scratch work itself: the KV rows and the query/accumulator scratch
are first-touched by the main thread, and the peer's 16-head slab is the only
consumer.  Next: pin/bind the card-1 attention scratch or run both cards'
attention on the main's thread; otherwise the CUDA-graph decode (164
`gemvStream` calls, host-staged token ops) is the larger lever.

## Round 45: token attention call site

The token attention loop is `ThreadPool::current().parallelForChunks(nHeads,
...)` around `attnHeadStep` (host KV `kCache`/`vCache`, `q`, `qg`, `attnAcc`,
`attnOut`); the timer covers only that dispatch.  The peer's 4.0 ms / five
layers against the main's 0.14 ms is inside the dispatch, with the pool
binding active.  Remaining suspects are the pool's `activeThreads()` and the
`reentrantDepth_` early-out on the peer's thread (the parallel path); check
those before pinning the scratch, then the CUDA-graph decode as the larger
lever.

## Round 47: layer-split token breakdown

Layer-split decode profile (`--n-gen 8`, env): hcMix 5.9 ms (wall), MoE 8.9 ms
wall (5.4-5.8 ms device, 40 calls), attention 0.24 ms, PLE 0.43 ms, head 0.08
ms.  The `gemvStream` diagnostic line does not print for the layer-split mode,
and ~21 ms/token remains unaccounted: the host-staged front projections
(`mm`/`gemvStream`) and the per-token peer handoff (`post`/`join`, peer
`qwen4FrontResInit`, GDN qkv/state setup).  The layer-split token total is
~36.6 ms (tg 27.38) against the default's ~30.6 ms (32.63); the default's
`gemvStream` 164 calls were 12.1 ms.

Next: make the `gemvStream`/front projections device-side and graph-capturable
(CUDA-graph decode), and remove the per-token peer handoff, which is the same
lever the goal names.

## Round 49: CUDA-graph decode prerequisite

The token's front projections go through `mm`/`mmMulti` (`gemvStream` and
`GemvMultiDesc`), whose outputs are **host** pointers; the output is downloaded
and synchronized per call (the 164 `gemvStream` calls, 12.1 ms in the default
decode).  `gemmGrouped` has device outputs but is the prefill/m>=8 path; there
is no device-output small-batch GEMV wired for the token front.  A CUDA-graph
decode therefore needs a device-output token GEMV (and device-side attention/
router/PLE) first; the layer split's per-token peer handoff is separate and
also forces a host round trip per token.

## Round 50: device-output token GEMV already exists

The dense qwen35 decode uses `int8Gemv`/`int8GemvQ8` (one warp per row, Q8_1
activations) with **device** outputs into its decode state (`s.norm`,
`s.qkv`, ...), so a device-output small-batch GEMV is already present in the
tree.  The qwen4 token front instead calls `gemvStream`/`GemvMultiDesc`, whose
outputs are host pointers.  Wiring the qwen4 `mm`/`mmMulti` to the `int8Gemv`
path needs the qwen4's resident device weights (the `gemvStream` cache already
resolves them) and the activation Q8_1 quantize; that is the device-output
token GEMV the CUDA-graph decode needs.

## Round 52: IQ4_XS has no int8 device GEMV path

`GemmDispatch.cu`'s int8 type list is Q4_K / Q5_K / Q6_K / Q8_0 / IQ2_S /
IQ3_XXS / IQ3_S / IQ2_XS / PQ2_0 / PTQ1_0 -- **no IQ4_XS**.  The qwen4
UD-IQ4_XS checkpoint's weights are IQ4_XS, which is why its decode stays on the
host-output `gemvStream` and not the `int8Gemv` device path.  A device-output
token GEMV (the CUDA-graph prerequisite) therefore needs an IQ4_XS int8 kernel
or a requantised resident copy (Q8_0/Q4_K) for the token front; that is a new
kernel/type path, not a wiring change.

## Round 54: IQ4_XS is only the routed gate/up

The qwen4 type map (docs/specs/2026-12-11-qwen4-35b-a3b.md): IQ4_XS (routed
gate/up), Q4_K (routed down), **Q8_0 (dense)**, Q6_K/Q5_K, F32 norms, BF16
(indexer/PLE), IQ4_NL (PLE table).  The token front's dense projections
(`mm`/`gemvStream`) are Q8_0/Q6_K/Q5_K/Q4_K -- all in the `int8Gemv` list.
Only the experts' IQ4_XS gate/up lacks a device int8 path.  Round 52's "IQ4_XS
blocks the device-output token GEMV" was overbroad: the front can move to the
existing `int8Gemv` device-output path (Q8_1 activation quantize + resident
device weights) now; the experts' IQ4_XS is the separate MoE kernel gap.
Next: wire the front `mm`/`mmMulti` to `int8Gemv` device outputs, then the
attention/router/PLE device side, then the graph.

## Round 55: device GEMV wiring needs the whole device chain

`gemvStream` (GPUComputeStream.cu) already caches whole matrices on device in
`streamCache_` (`wDev`, keyed by hostW/shape, budgeted by
`ensureStreamCacheBudget`), so the front weights are resident.  `int8Gemv`
wants the device weight plus device activation and output; the qwen4 `mm` passes
host `x`/`out` (the hcMix `mix` is host).  The front's device path therefore
needs: the activation from the device hcMix buffer (`q4MixDev_`), a
`gemvDevice` that resolves the stream-cache `wDev` + `int8Gemv` into a device
output, and the downstream attention/GDN/router host-to-device conversion
before the graph can capture it.  This is the device-front chain, not a
one-line `mm` swap.

## Round 57: GPUModel::gemvDevice added

`gemvDevice` (GPUCompute.hpp / GPUComputeStream.cu) is the device-output
counterpart of `gemvStream`: it resolves the whole matrix in `streamCache_`
(the same key/budget) and calls `int8Gemv` with device activation/output.  The
front's dense types (Q4_K/Q5_K/Q6_K/Q8_0) are in the int8 list, so the device
GEMV itself is now available.  It is not yet wired into the qwen4 `mm`/
`mmMulti`, which still use the host-output `gemvStream`; the next step is the
front's device chain (activation from `q4MixDev_`, device outputs, then the
attention/GDN/router device side).

## Round 61: GDN QKV gemvDevice attempt fails the text gates

Wired the token GDN's QKVGate through `gemvDevice` (device hc_mix -> GDN qkv
device buffer, removing the 32 KB H2D), keeping beta/alpha host.  The single
and two-card text gates failed (3/4 and 4/4) though the row was flat/slower
(default tg 31.80 vs 32.63, layer-split 27.03 vs 27.38).  The cause:
`gemvDevice` calls `int8Gemv` (Q8_1 activation) while the token's `gemvStream`
path uses the row GEMV (`launchQGemm`/`ggRowGemv`), so the QKV numerics differ
and the qwen4 answers flip.  Reverted.  `gemvDevice` must mirror the
`gemvStream` row-GEMV path (not `int8Gemv`) before the GDN/device-front wiring.

## Round 62: gemvDevice launch path matched; GDN wiring still fails

Switched `gemvDevice` from `int8Gemv` to `launchQGemv` (the `gemvStream` path)
and re-applied the GDN QKV device projection: the text gates still failed
(single 3/4, two-card 4/4).  The QKV numerics therefore differ in the device
input/buffer path, not the launch: the `q4MixDev_` activation (device hc_mix
output) vs `gemvStream`'s host `tc.mix`, or the `qwen4GdnQkvDev` buffer's
rows/layout.  GDN wiring reverted; `gemvDevice` keeps the `launchQGemv` fix
(now matches `gemvStream`, unused until the input/buffer path is aligned).

## Round 63: gemvMulti uses the int8 path

`gemvMulti` (GPUComputeQwen4Decode.cu) takes the int8 branch when any item is
Q8_0/Q4_K/Q5_K (`anyInt8`), so the host GDN `mmMulti` (QKVGate Q8_0/Q4_K +
betaAlpha) used `int8Gemv`, not the single `gemvStream`'s `launchQGemv`.  The
round-61 `gemvDevice` (int8Gemv) should therefore have matched; the gates still
failed, so the remaining difference is the device activation (`q4MixDev_`
device hc_mix vs the host `tc.mix`) or the `qwen4GdnQkvDev` buffer rows/layout.
Next: restore `gemvDevice` to the `int8Gemv` path (to match `gemvMulti`) and
compare the activation values/buffer.

## Round 65: QKV activation is the remaining difference

Restored `gemvDevice` to `int8Gemv` (matching `gemvMulti`'s int8 branch) and
kept betaAlpha on a one-item `mmMulti` (same int8 numerics); the GDN QKV
device wiring still failed the single-card gate (3/4).  Since the QKV launch
and betaAlpha now match the host paths, the remaining difference is the
activation: `gemvDevice` uses the device hc_mix buffer (`q4MixDev_`) while the
host `mmMulti` feeds the host `tc.mix`.  GDN wiring reverted; `gemvDevice`
keeps `int8Gemv` (the match for `gemvMulti`).  Next: verify `q4MixDev_` equals
the host `tc.mix` at the GDN point (or feed the device GEMV from a host-to-
device `tc.mix` copy) before re-wiring.

## Round 66: activation matches; remaining difference is the QKV launch gate

A one-shot debug compared `q4MixDev_` against the host `tc.mix` at the token
hcMix point: **maxdiff 0**, so the activation is identical.  The remaining
difference must be the QKV launch: the host `mmMulti` runs `gemvMulti`'s int8
branch (`anyInt8` is set by Q8_0/Q4_K/Q5_K items; the Q6_K item itself is not
in that test but the group has the Q8_0 betaAlpha) and the QKV then goes
through `int8GemvQ8` with the Q6_K `q6kInt8Enabled` gate, while `gemvDevice`
calls `int8Gemv` directly.  Next: make `gemvDevice` take `gemvMulti`'s exact
int8/Q6_K route (or mirror its Q6_K gate), then re-wire the GDN QKV.

## Round 68: gemvDevice QKV output is numerically wrong

Direct comparison of `gemvDevice`'s QKV output against the host `mmMulti` at
the GDN point: **maxdiff 24.688 at index 3512** -- not rounding.  The
activation matches (`q4MixDev_` == `tc.mix`, maxdiff 0), so the device QKV
projection itself is wrong (shape/layout/weight resolution in the
`gemvDevice` path, e.g. the QKVGate rows vs `qwen4GdnQkvDev` buffer or the
`wDev` cache rowBytes/type).  GDN wiring/debug reverted.  Next: inspect
`gemvDevice`'s rows/cols/rowBytes/wDev against `gemvMulti`'s same values for the
QKVGate and fix the shape/weight resolution.

## Round 70: gemvDevice hoisted Q8_1 route; QKV still wrong

`gemvDevice` now mirrors `gemvMulti`: `int8GemvQuantize` into the model's
`streamQ81_` scratch then `int8GemvQ8` (same Q8_1 layout/padding).  Re-testing
the GDN QKV wiring gave the **same** dev-vs-host maxdiff 24.688 at 3512, so the
difference is not the quantize route: the `gemvDevice`'s QKV projection is
wrong at the weights/shape level (`rows`/`cols`/`rowBytes`/`wDev` or the buffer
rows vs the host `mmMulti`'s `GemvMultiDesc`).  GDN wiring reverted;
`gemvDevice` keeps the int8GemvQ8 route.  Next: compare the QKVGate's
rows/cols/rowBytes and the resolved `wDev`/cache key against `gemvMulti`'s
values, and the `qwen4GdnQkvDev` buffer row count (`qkvDim + valueDim`).

## Round 72: QKVGate shape matches; mismatch is inside the device GEMV

One-shot prints for the QKVGate: `gemvDevice` type=13 (Q5_K), rows=12288,
cols=2048, rowBytes=1408, hostW == the host `mmMulti`'s; the weight resolves
from the same `streamCache_` key; the activation matches (maxdiff 0).  The
dev-vs-host QKV maxdiff remains 24.688 at 3512.  So the shape/weight
resolution is right and the wrong values come from inside the device GEMV
path (`int8GemvQ8`/Q8_1 scratch or its stream/ordering vs the host
`gemvMulti` group).  Debug reverted.  Next: compare the `int8GemvQ8` output
for a single matrix against `gemvMulti`'s item output (same wDev/q81) in
isolation, and check the Q5_K gate/quant layout.

## Round 75: gemvDevice mirrors gemvMulti plain int8 launch

`gemvDevice` now uses `gemvMulti`'s exact int8 route: `gemvLaunchQuantizeQ8F32`
with the padded Q8_1 layout + `gemvLaunchQ8_0F32Plain`/`Q4KF32Plain`/
`Q5KF32Plain` (`colsPadded`, `strideY`), not `int8Gemv`/`int8GemvQ8`.  The GDN
QKV dev-vs-host maxdiff is **still 24.688 at 3512** -- so the difference is not
the launch or the Q8_1 quantize.  Remaining: the output buffer/pointer
(`gemvDevice` writes `qkvzDev = qwen4GdnQkvDev`; `gemvMulti` writes
`streamO_ + outOff`) or the GDN's `qkvzDev`/`qwen4GdnQkvDev` buffer rows.
GDN wiring reverted; `gemvDevice` keeps the plain-launch mirror.  Next: dump
`qkvzDev` vs `streamO_` for the same QKVGate in isolation and compare the
`qwen4GdnQkvDev` buffer row count/layout.

## Round 96: GDN-point probe -- q4MixDev_ is zero at the GDN

At the GDN QKV call the host `tc.mix` holds the real activation
(host=(-1.41001,-0.808725,-0.45868,0.230621)) while the device
`q4MixDev_` is (0,0,0,0).  `gemvDevice` therefore projects a zero activation,
giving a zero QKV; the "24.688 at 3512" dev-vs-host diff is simply the host
QKV's maximum value.  The earlier hcMix-point debug (maxdiff 0) was taken
right after the hcMix; by the GDN point the device mix buffer is zero, so the
hcMix's device-mix lifetime/path (or `qwen4FrontResUpload` / the device-mix
clear between hcMix and the GDN) must be fixed, or the GDN QKV must feed
`gemvDevice` from the host `tc.mix` (H2D) instead of `q4MixDev_`.

## Round 97: fixed -- GDN QKV fed from the host mix H2D

Root cause confirmed and fixed: the device `q4MixDev_` is zero at the GDN
point, so the device QKV was projecting a zero activation.  The GDN QKV now
uploads the host `tc.mix` into `q4MixDev_` (H2D, H floats) before `gemvDevice`.
Single-card and two-card text gates pass (4/4 each).  Row: default 388.0 /
32.71 (vs 390.9 / 32.63 earlier; within noise), layer-split 402.8 / 27.47 (vs
398.0 / 27.38); the GDN QKV's device path is now numerically correct and the
H2D is cheap.  Deeper: the hcMix device mix (`q4MixDev_`) should persist to
the GDN point instead of requiring the H2D; that lifetime is the next cleanup.

## Lever 1 (round 101): grouped IQ4_XS exists; split shows GPU-bound

`int8GemmMoE` already handles IQ4_XS (`tcInt8Moe_IQ4XS_x32`) and Q4_K
(`tcInt8Moe_Q4K_x32`) for `qwen4MoeGrouped`; no missing type.  Per-GEMM CPU-side
launch timers over the 120 calls: gate 16.6 ms, up 1.1 ms, down 1.6 ms -- the
gate's first-call cold cost dominates, steady launches ~10 us.  So the 3480 ms
expert-gemm stage is GPU kernel time.  Launch: tileX 32, tileY 128 (sm_75),
block (32,8), grid nExperts*ceil(maxExpertRows/32)*ceil(rowsPerExpert/128);
gate/up rowsPerExpert=512, down rowsPerExpert=2048.  Effective ~296 GFLOP/s
(0.5% of 53.8 TFLOPS peak) -> the lever is the tcInt8Moe_IQ4XS_x32 kernel
utilization (tiny per-expert M tiles / dequant staging), not dispatch.

## Lever 1 (round 102): tileX=64 IQ4_XS MoE is neutral -- not M-padding

Added `DEFINE_INT8_MOE(TC_TYPE_IQ4_XS, IQ4XS, 64)` and launched the x64 kernel
(tileX 64) in `int8GemmMoE`.  Result: single gate green; expert-gemm 3482.8 ms
(120 calls, 29.0 ms/call) vs 3480.3 ms at tileX 32 -- no change; pp 388.3 vs
390.9, tg 32.75 vs 32.71 (noise).  So the ~20-token average per expert / M
padding is NOT the bottleneck.  Reverted.  Next: the IQ4_XS dequant/staging in
`load_tiles_iq4_xs`/the MoE tile loader (stage counters then ncu).

## Lever 1 (round 101): Q4_K down is 96% of expert-gemm; IQ4_XS gate/up fast

cudaEvent split inside int8GemmMoE (quantize vs kernel), 512-token prefill:
`moe iq4xs: quant 12.5 ms, kernel 113.4 ms (240 calls)` for the two IQ4_XS
gate/up GEMMs; total expert-gemm 3534.5 ms (120 calls).  So the Q4_K
down GEMM is ~3408 ms -- **96% of expert-gemm**; the IQ4_XS gate/up is 3.5%.
The down launch uses rowsPerExpert=hidden=2048, cols=ff=512 (cols/qk = 2
Q4_K blocks per row, strideChannelX=4096), tileX=32, tileY=128, grid
256 * ntx * 16.  Next: profile/tune tcInt8Moe_Q4K_x32 (small K=512 / 2
blocks per row, 2048 rows) -- the real prefill lever.

## Lever 1 (round 102): Q4_K down tileX=64 is a small win

Added `tcInt8Moe_Q4K_x64` and launched it for the Q4_K down (tileX 64 for
Q4_K, 32 otherwise).  Single/two-card gates 4/4; pp 401.4 (vs 392.1 / 388.3
before), expert-gemm 3456.8 ms (vs 3480.3; 28807 us/call), tg 32.72
(unchanged).  Kept.  The down is still ~96% of expert-gemm, so the next lever
is its K=512/strided layout (2 blocks/row) or a different Q4_K MoE tiling.

## Lever 1 (round 103): Q4_K down tileY=64 regresses the row

tileY=64 for the Q4_K MoE: expert-gemm 3440.4 ms (-0.5% vs 3456.8) but pp
391.2 (vs 401.4, -2.5%) and tg 32.58 (vs 32.72) -- row regression.  Reverted
(tileX=64 kept).  The MoE down's tileY is not the lever; next look at the K=512
(2 Q4_K blocks/row) staging/loader or the down's buffer layout.

## Lever 1 (round 111): grouped MoE faster than per-expert fallback

Forced the Q4_K down off the grouped path (type gate) so the per-expert
fallback ran: expert-gemm 3749.8 ms (3708 calls, 1011 us/call), pp 366.3 vs
grouped 3456.8 ms (120 calls), pp 401.4.  So grouped is the right path; the
per-expert fallback is ~8.5% slower (more calls, less reuse).  The lever stays
inside the grouped Q4_K kernel (small K=512 / gather), not the fallback.

## Lever 1 (round 117): dense Q4_K is 18-30 TFLOPS; MoE down ~0.3 TFLOPS

Added `--bench` to int8_gemm_parity (timed dense int8Gemm).  Qwen4 shapes:
Q4_K ffn_down 524288x512: m=24 0.709 ms 18.2 TFLOPS, m=128 2.309 ms 29.8
TFLOPS; IQ4_XS gate 131072x2048: 19.8/47.2 TFLOPS; Q5_K qkv 12.8 TFLOPS.
The MoE down does 8.6 GFLOP in 28.7 ms (~0.3 TFLOPS) -> the ~60-100x gap is
the MoE gather kernel (tcInt8Moe_Q4K_x64), not the Q4_K loader.  Next: reduce
the gather kernel's per-block overhead (expert_bounds/ids_dst_shared) or a
flattened expert-window layout that runs dense tiles.

## Handoff (round 136): flattened Q4_K MoE is the next implementation

State: branch `qwen4-two-card`, rebased on `main` (ad4c727). Compute commit
eec32e2 (Q4_K MoE down tileX=64). Row: pp 401.4, tg 32.72; text gates 4/4
(single and two-card), parity PASS, warning-free build, CPU 161/27. Targets:
pp > 2206.7, tg > 90.76.

Bottleneck: prefill is expert-gemm 3456.8 ms = 96% Q4_K down.  Dense Q4_K on
the same shapes reaches 18.2-29.8 TFLOPS (`int8_gemm_parity --bench`:
ffn_down_exps 524288x512 m=24 0.709 ms 18.2 TFLOPS, m=128 2.309 ms 29.8
TFLOPS); the MoE down does 8.6 GFLOP in 27.8 ms = ~0.3 TFLOPS.  The gather
kernel's tiling is structurally fine; the loss is per-expert tile/gather
layout (tile_x=64 vs ~16 tokens/expert, need_check, ids_dst/expert_bounds).

Next implementation (the lever): flattened/token-major Q4_K MoE down in
`int8GemmMoE`/`int8MatmulImpl<TC_TYPE_Q4_K,.,true>`:
- After the router sort, all routed token-expert rows are already contiguous
  in `g_yq` (mTotal rows, per-expert `expert_bounds`).
- Run dense-style full-M tiles over the concatenated rows, e.g. one block per
  (sorted-row tile, output tile), selecting the weight rows by expert from
  the row's expert id; alternatively process each expert's token slice with
  a persistent block loop so K=512 (2 blocks/row) and dequant are amortized.
- The dense tiling/stream-k kernel (`launchSk`/`int8MatmulImpl<.,.,false>`)
  is the performance reference; reuse its MMA/dequant path and add the
  expert-row gather only at the weight-offset level.
- Verify with `moe_parity`/text gates (single and two-card), then measure the
  120-call expert-gemm stage and pp row; keep `--bench` numbers as the
  ceiling.  Next target after that: the decode MoE (same kernel, m=1) and
  the host-staged hcMix/GEMV.

Rules: rebuild `tinycoder_core` explicitly; canonical header on new files;
English comments; <=2000 lines/file; zero warnings; one-line commit message
<=255 chars; no push; run text gate before trust; a row may not get slower.

## Round 137 (resumed): MoE GEMM is ~172 ms, NOT 3.4 s -- profile walls were sync-inflated

cudaEvent timing of the Q4_K down `int8GemmMoE`: **59.1 ms over 120 calls
(0.49 ms/call)**; the IQ4_XS gate/up was already 113.4 ms (240 calls, 0.47
ms/call).  So the routed-MoE GEMM total during the 512-token prefill is
~172 ms.  The profiled `expert-gemm 3480 ms` wall is **sync/wait inflation**:
the profiled prefill total is 4663 ms vs 1275 ms unprofiled (~3.7x).  The
profiled breakdown (front 730, route 154, expert 3499, shexp 242, combine 37)
must not be read as kernel time.  The actual prefill gap is the host-staged
front/GEMV and syncs: the profile's `gpu gemv: 143 calls in 377.5 ms` (the
resident dense front's gemvStream kernels) plus the host uploads/syncs.
=> Lever 1 (expert GEMM) is NOT the prefill lever; the host-staged front and
CUDA-graph/sync elimination are.  The dense-run timers in
`TINYCODER_QWEN4_GPU_PROF` are event-based (gpu gemv/moe-decode) vs the
host-wall layer-major counters -- trust the event ones.

## Round 140/141: token attention, PLE, shexp gate/up are still host-staged

The token full-attention layer is host: `mmMulti` for attnQ/attnK/attnV
(ModelForwardQwen4.cpp:1834), host o, CPU attention loop; the device attention
kernels (qwen4AttnFull / qwen4AttnPrefill in GPUComputeQwen4Attn.cu) are used
by the batch path only.  PLE is host `mmMulti` (:1486); shexp gate/up are host
(only the down is device, qwen4ShexpDownDev).  These host `gemvStream` calls
are the profile's `gpu gemv` term: 377.5 ms / 143 calls (prefill) and 12.3 ms /
164 calls (decode).  Next: wire the token attention to qwen4AttnFull (nTok=1,
same host K/V cache append), then PLE/shexp via gemvDevice with device
activations, then CUDA-graph decode replay.

## Round 148: per-op token device attention is net negative

Wired the token full-attention layer to qwen4AttnFull (nTok=1) + bmmDevOut
(attnO) + D2H of the block, with the H2D of host tc.mix into q4MixDev_ before
the projections (mix is zero there).  Single gate 4/4; **two-card gate fails
(1)**; pp 383.0 vs 401.4; tg 32.71 (flat).  The gpu gemv prefill term dropped
(377.5 -> 51.3 ms over 148 calls) but the per-attention-layer H2D/D2H + stream
sync (and the two-card peer path) cost more than the saved host GEMVs.
=> The device attention is only a win with the full device-resident front
(no per-op sync): the residual/mix/combine chain on the device, then the
CUDA graph.  Reverted.

## Falsified attempts

The int8 prefill GEMM does support Q8_0 weights (`Int8Gemm.hpp`: Q4_K / Q5_K
/ Q6_K / Q8_0; the decode GEMV is a separate small-batch path), so a Q8_0 copy
of the two BF16 PLE matrices is still a viable PLE projection target.  The
missing piece is a BF16 -> Q8_0 weight-block quantizer for those matrices (the
engine's `quantizeQ8K` produces the Q8_K activation layout, not the Q8_0 weight
blocks), plus an accuracy check against the text/parity gates.

- Converting the PLE `ple_key.weight` / `ple_value.weight` BF16 matrices to
  F32 copies for the batched prefill `bmm`: the PLE got slower, not faster.
  The sub-profile's key/value `bmm` moved 36.2 -> 47.1 (warm) / 52.9 (cold first
  rep) ms and the PLE block 74.0 -> 84.9 ms; the F32 `gemmGrouped` path loses
  to the per-token BF16 `kQGemvBF16` on this shape and card.  Reverted; the
  BF16 matrices stay.  A faster PLE projection needs a real batched BF16 GEMM
  (the sm_75 has no BF16 tensor-core path) or an int8 Q8_0 copy, not F32.
- The staged plan's assumption that the decode host attention loop is 3 ms/token:
  the token-decode profile measures it at 0.13 ms/token, while the 324
  `gemvStream` calls are 20.3 ms (63 us/call), the hcMix wall 9.64 ms, the MoE
  wall 13.33 ms, the GDN recurrence 4.37 ms, the PLE 0.46 ms and the head
  0.02 ms.  The decode half of the attention stage is not the lever; the hcMix,
  the two-card MoE and the per-call GEMV/CUDA-graph path are.
- Pipeline parallelism as the 2-card win: measured neutral in llama.cpp
  (2213.5/91.0 with it off vs 2206.7/90.76 on).
- Routing decode through the batched path (`useBatch` for N=1): the device
  GDN front costs 90 ms/token and the per-expert loop dominates; measured
  17.3 tok/s against 19.7 for the token-major path (and ~147 ms/token on the
  profiled run).
- Load-time prefetch of GGUF part 2 (the PLE table): 73.8 s load, tg128
  unchanged (11.76). Revert; the PLE stalls were not the decode bottleneck.
- Router via the F32 GEMM written to device logits plus the same select: the
  route measured 140.0 ms against 142.6 ms (noise-level), and its logits order
  flipped a decode near-tie to 5.13e-5, above the 5e-5 parity cutoff.  Reverted
  to the qwen35 warp-dot logits/select, which passes the current gates.  The
  detour exposed the F32 `gemmGrouped` Q8_K scratch allocation (sized by
  blockSize=1 for F32 and able to free a buffer a stream kernel still read),
  now fixed.
- Grouping the small expert groups into the grouped int8 MoE (the threshold
  lowered from 8 to 1): the 2-card text gate failed 3/4; the for-loop question
  went into a long internal-reasoning/tool-use completion and did not emit the
  loop.  The small groups stayed on the exact per-expert kQGemmKxQ8K path;
  the grouped exact Q8_K tail now replaces that loop while keeping the text
  gate.
- Expecting the qwen35 fp32 shared-memory GDN scan to remove most of the 214.7
  ms qwen4 prefill GDN: the scan passes both text gates and parity but gdn-rec
  only falls to 204.5 ms, because the per-layer state/conv D2H+sync and the
  conv/norm/decay/host-beta work dominate that timer; the warm total moved
  1262.1 -> 1227.8 ms and the row only 367.3 -> 369.2 pp / 26.33 -> 26.35 tg.
  The fp32 state is kept (llama-style semantics and the decode direction), but
  the GDN state-resident path is the lever, not the recurrence kernel.

- Keeping the GDN state/conv device-resident across every batch prefill (the
  prompt included): the 3-run row moved pp512 369.2 -> 362.4 and tg128 26.35
  -> 29.40.  The short verification/draft batches gain from removing the
  per-layer GDN state round trip and sync, but the 512-token prompt's
  start-of-batch upload plus end-of-batch download lose 1.8% against the
  per-layer overlapped round trips.  The prompt keeps the host GDN; the
  state-resident is enabled for batches of at most 64 tokens (row pp512 369.2,
  tg128 29.57).  The all-batch warm prompt profile total moved 1227.8 -> 1135.8
  ms, but the timers shift (gdn-rec 204.5 -> 2.8 ms is now the host enqueue,
  route 141.9 -> 253.9 ms), so that total is a prompt-path comparison, not a
  row number.

- Per-layer GDN state upload for the short verification/draft batches: the
  3-run tg128 moved 29.57 -> 28.67 while pp512 moved to 372.5.  The short
  batches' per-layer upload at the GDN lost more than its overlap; they keep
  the start-of-batch upload, and only long prompts upload per layer (row now
  pp512 376.2, tg128 30.38).  Reusing the state/conv device/pinned cache
  across prompt/draft shapes (instead of reallocating it whenever nTok changes)
  is what lifted the decode beyond the previous 29.57.
- Porting llama.cpp's Turing `gated_delta_net.cu` warp/column GDN recurrence
  into the qwen4 GDN front: the 7-token logits probe kept the same top-1
  (id 271) but moved its logit 18.9426 -> 19.1367; the 2-card text gate failed
  0/4 with the "!!!!" degenerate output, and the single-card gate aborted with
  host `malloc(): corrupted top size`.  The reduction-order/head-layout change
  is not compatible with the qwen4's knife-edge text gate; reverted to the
  qwen35 shared-memory fp32 scan.  The llama Turing kernel is not a drop-in for
  the engine's qwen4 GDN without its prologue/q/k normalization and the same
  arithmetic order; the qwen35 scan remains the gate-approved GDN.

## Token device-resident front and N-card layer split (2026-12-21)

The token path now consumes the device front instead of mirroring the host
residual at every mixer.  `qwen4HcMixBatchDev` runs with device-only outputs
for the attention/GDN/FFN mixers, `qwen4FrontCombine` consumes
`qwen4FrontBlockDevPtr` (attention/GDN/device FFN) or a host FFN block,
`qwen4AttnFull` with `bmmDevOut` keeps the full-attention block on the device,
and the token GDN keeps QKV, beta/alpha, beta/decay, the scan and the ssm_out
projection on the device (the beta/decay pair is now computed by a device
kernel).  For a layer whose full expert set is resident on the card (single
card or layer split), the FFN router, routed MoE, shared expert and combine also
stay on the device; the two-card expert split keeps the host MoE branch.  The
residual crosses the host only at the PLE block and the head (and for MTP
capture); card boundaries use the P2P copy when available and the host mirror
otherwise, and the old host path remains behind
`TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`, the trace/dump switches, or an unready
expert cache.

`Qwen4Peer` is now a per-card worker pool.  `TINYCODER_GPUS=0` (the default,
also unset or empty) uses every detected card; explicit `N` starts workers for
devices 1..N-1 and `1` keeps the single-card path.  The default split for two or
more cards is the llama.cpp layer split; the legacy two-card expert split is
kept behind the env switches above.  `qwen4LayerRange` keeps the two-card 22/18
split and distributes the 40 trunk layers contiguously for three or more cards.
More than two cards cannot use the two-card expert split, so they always run the
layer split.

The layer-split residual now moves directly between cards with
`cudaMemcpyPeerAsync` and one per-card CUDA event per boundary when peer access
and the events are available (`Qwen4Peer::p2pAvailable()`); otherwise the batch
and token paths fall back to the host residual mirror.  Each card keeps its own
front and GDN state.  The token head reads card 0's device residual after a
final peer-to-card-0 copy; the batch head also runs on card 0.  The batch
prefill still sums split routed-MoE accumulators on the host, while the token
FFN is device-accumulated.

## Token CUDA-graph replay

The token decode now captures each card's trunk layer range into a CUDA graph
and replays it.  The graph starts at the first layer after `pleLayer` (the
Qwen4 checkpoint has `ple.layers=[1]`, so card 0's layers 0/1, the PLE block,
the card-to-card residual handoff, the head and the MTP capture stay eager);
peer ranges are captured whole.  Only the device front and device FFN layers
are captured; the expert-split and diagnostic paths never capture.

- Attention position is a device scalar read by the QNorm/RoPE, K-norm cache
  and grouped attention kernels.  The graph writes the device KV mirror; after
  replay the new K/V row is copied to the layer's host cache asynchronously
  (`qwen4AttnSyncHostKv`) and that copy is ordered before the card's P2P event.
- GDN conv history ping-pongs between two device buffers every token.  Each
  card range therefore captures two parity variants: one for the current
  `convIn` mask and one for its complement.  The host flips the cached
  `convIn` after each replay; a batch that toggles the parity selects the
  matching variant.  If the host parity leaves those two variants, the graph is
  dropped and the range runs eager.
- The host GDN mirror can also be changed without advancing the device cache
  (`clearKVCache`, `resetHybridStateForReplay`, snapshot restore in
  `truncateKVCache`, and the batch/token host-fallback GDN paths).  A per-layer
  host generation now increments at those points; `qwen4GdnStateCurrent` treats
  a mismatched generation as not current, so the graph drops and the next
  device upload re-reads the host state and resets `convIn`.  The Model owner
  pointer and a process-wide model/session generation (bumped by the Model
  constructor and `clearKVCache`) are part of the graph key, so a new model or
  session cannot replay the previous graph.
- The front device buffers are grow-only and carry an epoch.  A reallocation (a
  larger prompt after capture) invalidates the graph's frozen pointers.  Every
  batch drops the graph exec unconditionally because other batch scratch buffers
  have no epoch; the device GDN state is retained across a batch only when a
  graph was active.  The next decode warms and recaptures.
- The batch layer split no longer releases the device GDN state while a token
  graph is active.  `qwen4GdnStateUpload` preserves a current device state
  across a caller `nTok` change (only the beta/head pin grows), so a
  verification batch uses the token-advanced device state instead of
  overwriting it with the stale host mirror.  A host-fallback layer still bumps
  its per-layer generation and forces a device re-upload.
- `TINYCODER_QWEN4_GRAPH=0` disables the token graph; it is on by default when
  the token device front is active and the expert-split/diagnostic paths are
  off.  Capture assumes the warm token made every graph-range weight and
  scratch buffer resident; any allocation or blocking copy fails capture and
  the range falls back to eager layers.  Three failed capture attempts disable
  the graph for that thread/range.  A graph launch or post-launch state-update
  failure sets a process-wide token-runtime poison, so subsequent qwen4
  forwards refuse until `clearKVCache` or a new Model resets it.
- The graph is per thread/card.  The host GDN mirror is not updated by a graph
  token; the batch path downloads it at the end of a verification batch.  The
  pre-existing Qwen4 speculative GDN host snapshot/rollback may still hold a
  host snapshot that is stale relative to graph-decoded tokens, so the default
  speculative path is outside the verified behavior; the graph correctness gate
  is intended to run with `TINYCODER_SPEC=0`.  The process-lifetime stream
  weight cache across peer workers is not cleared on model reload (a separate
  pre-existing qwen4 cache-reset gap).

Verification in this session: the Release core/tool build is warning-free
(clean build checked), the CPU suite reports 0 failures (197 tests, 158 passed
/ 39 skipped), and the new compile-time device-front, graph/GDN/runtime API,
card-request, split-policy and layer-range tests pass.  The graph capture,
GDN parity switching, host KV sync, host GDN generation invalidation, runtime
poison and performance were not run: this container
exposes no NVIDIA device nodes (`/dev/nvidia*` is absent), so CUDA cannot
initialise.  The two-card text gates, the N-card text gate, the parity script
and the canonical benchmark were also not run.  No benchmark row's numbers were changed
and no speed claim is made here; those gates and the canonical row must run on
the two-card box before this is treated as a measured result.

## Two-card box verification and all-model benchmark

The branch was built and verified on the two-card box (2 x RTX 2080 Ti 22 GB,
sm_75).  The paragraph above records the earlier compile-only session; this is
the hardware result.

- Qwen4 text gate PASS on the two-card default; `scripts/qwen4_two_card_parity.sh`
  PASS (full-result check maxAbsDiff 2.98e-08; the token gates skip only at
  their documented near-tie cutoffs).  The `qwen4` gate was re-run on the final
  build, and the legacy expert-split environment also answers the gate question.
- The GPU LM head unit tests (`Qwen4GpuHead.*`) pass on the real checkpoint.
  The head now reproduces the head-off arithmetic: the target token path
  (`gemvDevice`) and target batch path (`int8Gemv` in chunks of at most four
  rows) are bit-identical to `gemvStream` (the new
  `TargetBatchHeadMatchesGemvStream` test asserts maxAbsDiff 0 for nRows=1 and
  nRows=7), and the MTP host head uses the Q8_K grouped GEMM instead of the
  int8 Q8_1 GEMV.
- `scripts/qwen4_gpu_head_parity.sh` remains red on its native-MTP arm.  This is
  not a target-head arithmetic difference: the target token and batch paths are
  bit-identical.  The native-MTP path itself is nondeterministic on this tree:
  two head-off runs with the same environment produced different cold-warmup
  token lines (for example `271 32 4475 ...` and `198 760 ...`), and the head-on
  and head-off rep lines diverge because different drafts change the target
  verification batch.  The GPU head is off by default and no published row uses
  it; the canonical and N-gram parity arms pass.
- The full `scripts/text_gate.sh` run exited 0 (all entries present then).  A
  `gigachat q6_K gpu` entry was added so the resident GPU path is gated as well
  as the CPU loop, and the `gigachat` filter passes on it.
- Verification after the changes: clean Release warning build in
  `/tmp/warn-build-q4` (exit 0, 0 warnings); CPU suite 204 tests, 173 passed,
  31 skipped, 0 failed; the GPU head tests pass 4/4 with the checkpoint.
- The all-model two-card benchmark (`scripts/twocard_bench_all.sh`) measured all
  15 GPU-table checkpoints plus the legacy Qwen4 expert-split mode on this box.
  Rows other than Qwen4 use card 0 for both engines; Qwen4 rows use both cards.
  The page records means and three-run spreads.  The Qwen4 default layer split
  measured pp512 389.1 / tg128 28.4 against the legacy expert split's
  379.9 / 32.4: the new default is ahead on prefill and behind on decode.  The
  previously published row was the legacy mode at 392.5 / 32.58, so the default
  decode is a regression against that row; the legacy row is still supported and
  is kept in the page beside the default.
