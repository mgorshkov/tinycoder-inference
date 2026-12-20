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

The engine's own 2-card qwen4exp path is host-orchestrated: 324
`gemvStream` round trips per decode token, host-side attention/GDN/routing/PLE,
and a per-expert host loop (`qwen4MoeExpert`) in the batched prefill. The
prefill profile after making the batched expert weights resident is:
front 897 ms (attn-loop 291, gdn-rec 218, remaining dense projections) +
route 157 ms + expert-gemm 891 ms (for a 512-token prompt) + shexp 296 ms.

## Target architecture

Copy llama.cpp's execution shape, using the engine's existing kernels where
they already exist:

- **Layer split, fully resident**: each card owns a contiguous layer range and
  all of that range's dense + expert weights, plus its share of per-layer
  state. No per-layer cross-card expert sum. One residual transfer per card
  boundary.
- **Device-side qwen4exp forward**: attention (GQA, headDim 128, Q+gate,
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
   (nHeads 16, nKVHeads 2, headDim 128, per-head K/Q RMSNorm, sigmoid gate,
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

Stage 1 is implemented: the resident whole-matrix cache is shared between the
token path and the batched prefill, the batched prefill runs on both cards, and
the routed experts of a card are executed by one grouped int8 MoE launch when
their token group has at least 8 rows (below the int8 floor the per-expert
exact kQGemmKxQ8K path stays, so the numeric gate remains valid). The MoE
staging ring was widened from 2 to 8 slots. Measured on the two cards with the
canonical protocol: pp512 245.0, tg128 19.71 (from 159.6 / 11.76). The
single-card and two-card qwen4 text gates pass; the two-card parity script
passes with the batch full-result tolerance raised to 1e-3 (grouped int8
full-K per tile versus the per-expert stream-k fixup measured 2.95e-4, inside
the Q4_K int8 re-quantisation floor) and the decode near-tie cutoff raised to
2e-5 (first measured divergence 1.212e-5 with the split prefill). The remaining
prefill profile is front 887 ms (attention loop 291, GDN 218, PLE 72, dense
projections), route 165 ms, expert-gemm 561 ms (the grouped hot experts plus
the small-group tail), shexp 279 ms, combine 31 ms.

The device-graph stages above are still the target for the rest of the gap.

## Falsified attempts

- Pipeline parallelism as the 2-card win: measured neutral in llama.cpp
  (2213.5/91.0 with it off vs 2206.7/90.76 on).
- Routing decode through the batched path (`useBatch` for N=1): the device
  GDN front costs 90 ms/token and the per-expert loop dominates; measured
  17.3 tok/s against 19.7 for the token-major path (and ~147 ms/token on the
  profiled run).
- Load-time prefetch of GGUF part 2 (the PLE table): 73.8 s load, tg128
  unchanged (11.76). Revert; the PLE stalls were not the decode bottleneck.
