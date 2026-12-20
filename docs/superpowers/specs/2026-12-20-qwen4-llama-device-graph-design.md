# Qwen4-35B-A3B (qwen4exp): llama.cpp-style device execution on 2x22GB

Target: beat llama.cpp on two RTX 2080 Ti 22 GB cards joined by NVLink, canonical
protocol (`tinycoder_bench --gpu --n-prompts 512 --n-gen 128 --reps 1 --threads 36`
with `TINYCODER_GPUS=2`): **pp512 > 2206.7, tg128 > 90.76**.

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
prefill exposed.

Measured on the two cards with the canonical protocol (3 interleaved pairs):
pp512 367.3 (369.2 / 366.7 / 366.1), tg128 26.33 (26.18 / 26.45 / 26.35);
llama.cpp re-measured at pp512 2315.9 (2354 / 2357 / 2237), tg128 90.60
(90.83 / 90.36 / 90.62).  The current diagnostic warm profile is front 472.7 ms
(ple 75.3, gdn-rec 214.7, attention loop 41.5), route 141.6 ms, expert-gemm
445.0 ms, shexp 175.8 ms, combine 27.1 ms, total 1262.1 ms; the 120 "expert-gemm
calls" the profiler still reports are the shared-expert GEMMs, which share
the counter, not the routed MoE (the per-expert routed loop is gone from the
measured path).  The exact grouped Q8_K tail moved expert-gemm 533.2 -> 445.0
ms and the row +6.9% pp / +3.9% tg; the first prefill after model load still
uploads the card-half whole expert matrices (the cold profile's expert-gemm is
~3.5 s), while the row is the warm repetition.  The default-environment 3-run
row is the authoritative number.

Both qwen4 text gates and the two-card parity pass.  The parity batch full-result
tolerance is 1e-3 (the current checks reach 5.69e-5; grouped int8 full-K per
tile versus the per-expert stream-k fixup stays inside the Q4_K int8
re-quantisation floor); the decode full-result check stays at 1e-4 (currently
2.98e-8), and the decode arms' token ids now agree exactly (no near-tie SKIP;
the cutoff remains 5e-5).  The rest of stage 2 (device CSR and the decode
router), the decode half of stage 3, stage 4 GDN scan, the rest of stage 5
(PLE/hc and the single-card shared-expert device path), stage 6 layer split and
stage 7 CUDA-graph decode remain.

## Falsified attempts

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
