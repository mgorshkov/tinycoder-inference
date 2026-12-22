# Qwen4 two-card layer+expert split — design

## Goal
Keep the shipped two-card layer split (card 0 layers [0,22), card 1 layers
[22,40)) and additionally split every trunk layer's 256 experts across both
cards: card 0 owns experts [0,128), card 1 owns [128,256).  The mode is selected
explicitly (`TINYCODER_QWEN4_LAYER_SPLIT=1` and `TINYCODER_QWEN4_EXPERT_SPLIT=1`);
the shipped layer split and the legacy expert split stay unchanged.

## Ownership
- card 0: low experts of all 40 layers + non-expert weights of layers [0,22).
- card 1: high experts of all 40 layers + non-expert weights of layers [22,40).
This balances the expert memory (about half the expert set per card) and keeps
the non-expert layer split.

## Execution
- card 0's layers: card 0 runs the layer's non-expert part and the low experts;
  card 1's worker runs the high experts (the existing `splitExperts` peer path);
  card 0 sums the two accumulators.
- card 1's layers: card 1's worker runs the layer's non-expert part and the high
  experts; card 0 must run the low experts for those layers.  The layer-split
  handoff already leaves card 0's main waiting on the peer's layer range, so the
  reciprocal path is a card-0 service: the card-1 worker posts the layer's
  activation to card 0, card 0 runs its low-expert grouped GEMM on card 0's
  device, and returns the low accumulator; card 1 sums high+low.
- The activation/accumulator cross the cards with the existing P2P/event
  pattern; no per-layer host CSR and no host accumulator sum on the device path.
- The token decode keeps the layer ranges and the half-expert ownership:
  card 0's layers run the low half on card 0 and post the high half to the
  card-1 worker; card 1's layers run the high half on card 1's worker and the
  low half through the card-0 service.  The token CUDA graph stays off for this
  split (the per-layer peer handoff is not graph-capturable); the shipped layer
  split's graph path is unchanged.

## Routing
The device router/grouping is used for both cards' layers.  The card-0 route
group covers the low half and the card-1 worker groups its high half; the
card-1 layers' low half is grouped on card 0 from the same device router
ids/weights.  The host CSR and exact-tail host sync remain forbidden on the
combined path; a shape the device consumer cannot take fails closed.  The
token decode keeps the legacy per-token host router and splits the routed
experts across the two cards through the half-expert buffers; neither path
builds a per-layer host CSR.

## Policy
Add `expertSplit` to `Qwen4SplitPolicy`:
- no env -> layer split (`layerSplit=true, expertSplit=false`);
- `TINYCODER_QWEN4_EXPERT_SPLIT=1` -> legacy expert split
  (`layerSplit=false, expertSplit=true`);
- `TINYCODER_QWEN4_LAYER_SPLIT=1` + `TINYCODER_QWEN4_EXPERT_SPLIT=1` -> combined
  (`layerSplit=true, expertSplit=true`).

## Memory
The expert set is divided by card rather than by layer: each card holds half of
all 256-expert layers, plus its non-expert layer range.  The resident-cache
budget must be checked against the 22 GiB cards before the mode is enabled.

## Gates
text gates (default/legacy/single/combined), two-card parity, the combined
full-expert reference gate (`scripts/qwen4_combined_gate.sh`), the batch route
gate (`scripts/qwen4_batch_route_gate.sh`, default and combined), int8 shape
9/0 and parity 36/12/0, CPU suite, warning-free clean build, and canonical
three-pair measurements with the spread.

## Results (two-card 2080 Ti, canonical pair)
- default layer split: 840.1/55.69 against llama.cpp 2,355.9/84.32 (three-pair
  mean, spreads 1.2/0.12 and 4.5/0.36).  The two-card layer split's token graph
  is off by default (the card-1 graph replay costs more than the host-launch
  time it saves after the float router select); the single-card token graph
  stays on and `TINYCODER_QWEN4_GRAPH=1` re-enables the two-card graph.  The
  batch prefill uses the 8-lane GDN
  scan (`kQ35GdnWarpScan8`), a block-per-token GDN L2 norm (one norm thread per
  value head, same double accumulation order), and a cuBLAS SGEMM for the batch
  router logits; the Qwen4 router select is float for batch and token (the
  Qwen35 double-exp select kernel is unchanged).  The token decode keeps the
  32-lane GDN scan, the block-per-head GDN L2 norm, and the warp logits kernel.
- combined layer+expert split: 527.7/38.88 against llama.cpp 2,359.0/84.21
  (three-pair mean, spreads 3.1/0.22 and 2.1/0.16).  The combined mode is
  slower than the default on both metrics; it stays opt-in and is not the
  default.  Its batch prefill is device-routed with no host CSR, and its token
  decode keeps the layer ranges while splitting each layer's experts through
  the half-expert cache.

Stage-synchronized prefill profiling (`TINYCODER_QWEN4_STAGE_SYNC=1`) after
the GDN scan and block-per-token L2 norm puts the default split at about 266 ms
front, 15 ms route, 237 ms expert-gemm and 14 ms shared-expert/combine in a
512-token prefill; the cuBLAS batch router and float select cut the route stage
from about 53 ms to 15 ms.  The GDN front is about 52 ms.  The hcMix stages can be timed separately with
`TINYCODER_QWEN4_HCMIX_PROF` (whole call) and `TINYCODER_QWEN4_HCMIX_STAGE`
(norm/down/split/up/mean).  The combined split spends about 527 ms in
expert-gemm and 180 ms in shared-expert/combine because it sets
`deviceAccum=false`.  The combined split's device accumulator and device
shared-expert path is the next optimization.

## Rejected accuracy shortcuts (MoE)
- Merging the device large and exact-tail passes into one large-only grouping
  (`minRows=0`, exact pass removed) cut the expert stage from ~237 ms to
  ~110 ms and measured default 1032.4/55.42 and combined 570.1/38.83, but the
  combined full-result gate failed with maxAbsDiff up to 1.46e-2 against the
  1e-3 floor.  The exact-tail kernel is required for the small-group accuracy;
  reverted.
- Sizing the large and exact-tail passes by their actual group totals (host
  readback of the two totals per layer) cut the expert stage to ~226 ms but
  raised the route from ~15 ms to ~24 ms; total prefill was 534.2 ms against
  531.9 ms, a wash.  Reverted.
- Lowering the exact-tail threshold from 8 to 4 rows (groups of 4-7 rows moved
  into the large pass) failed the combined full-result gate at
  2.4e-3..1.34e-2.  The exact tail is required for every group below 8 rows;
  threshold 8 is the accuracy boundary.  Reverted.  Speeding the prefill past
  this point needs a faster exact-tail kernel, not a larger large-group
  threshold.
- Extending the prefill prompt graph to the card-1 layer range [22,40) was
  neutral: default 842.3 pp512 (±1.6) against 839.3 (±3.1) before, within the
  spread.  Card 0's 22-layer range is the prefill bottleneck, so card 1's
  launch overhead was not limiting; the combined text gate also caught a
  missing eager fallback when the graph was disabled.  Reverted.
- A device active-tail expert list for the exact GEMM (compacting experts with
  0 < count < 8 and passing the active count and compact bounds) left the
  expert stage unchanged (236.0 vs 236.5 ms); the per-layer active-count
  readback added ~10 ms to the route (24.9 vs 14.5 ms), total 546.0 vs
  531.9 ms, and the batch route gate benchmark failed.  Reverted.  The
  exact-tail cost is the small-m exact kernel's per-pair work, not the
  empty-expert grid.
- An hcMix per-call micro-graph (warm-first per variant) passed the text gates
  after fixing a first-capture weight-upload invalidation, but measured direct
  decode 55.93 vs 55.69 and paired default decode 55.64 vs 55.69; the paired
  prefill was 818.9 (one 791.2 outlier) vs 840.1.  The decode is GPU-bound, so
  removing hcMix host launch overhead does not move it.  The hcMix split was
  only the graph's prerequisite and was reverted with it.  In the split-only
  pair the box's llama decode baseline read 88.56 (default) and 84.43
  (combined), against the published 84.32/84.21; the llama decode baseline
  drifts with the card clocks, and the published TinyCoder rows stay as
  measured.
- A two-rows-per-warp gate/up expert kernel (two 16-lane k-halves, 256-block
  grid) passed the text gates but decoded 53.17 vs 55.69; the four-rows-per-warp
  kernel stays.
- A four-row Q4_K/Q8_K down expert kernel passed the text and combined gates
  and decoded 57.14 vs 55.69 (+2.6%), but the two-card parity failed at token 1,
  layer 7 (smallest top-k gap 8.633e-05 > 5e-05): switching the down activation
  from Q8_1 to Q8_K changes the token routes.  Reverted; the Q8_1 numeric path
  must stay for parity.
- A four-rows-per-warp Q8_1 down kernel using vec_dot_q4_K_q8_1 preserved the
  two-card parity and the text gates, but decoded 53.15 vs 55.69; the generic
  one-row/128-thread Q4_K/Q8_1 down kernel is faster and stays.
- Decode GPU profile (TINYCODER_QWEN4_GPU_PROF, CUDA events around the token
  MoE): the token device MoE GPU is 2.2 ms/token (40 layers, 55 us/call) and
  the host wall is ~1.2 ms without the profiler's per-call sync.  The first
  decode token's MoE is a cold-cache outlier at 17.3 ms GPU.  The remaining
  ~15 ms of the ~18 ms decode is the front (dense projections, attention and
  the 30 GDN layers), not the MoE.  The MoE kernel work is ~12% of decode; the
  next decode lever is the GDN/attention front.
- Front profile (CUDA events around qwen4GdnFrontDev and qwen4AttnFull):
  GDN front 0.48 ms, full attention 1.34 ms, MoE 2.2 ms, dense GEMV host
  2.3 ms, hcMix host 2.25 ms.  The GDN state is device-resident in steady
  state (qwen4GdnStateUpload skipIfCurrent=true), so the 60 MB/token state
  upload does not run.  The measured GPU totals ~4 ms of the ~18 ms decode;
  the remaining ~14 ms is the hcMix/shared-expert/dense GPU plus host, not the
  GDN recurrence or attention.
- Decode GPU profile 2: the measured GPU kernels total ~5.25 ms of the
  ~18 ms decode: MoE 2.2, attention 1.34, GDN front 0.70, dense GEMV 0.83,
  shared-expert GEMV 0.15, hcMix 0.03.  The remaining ~12.7 ms is host work
  plus unmeasured kernels (LM head, PLE, GDN beta/decay/state, bmm), so the
  decode is not GPU-kernel-bound at the 18 ms wall; the next target is the
  host/token graph.
- Whole-token GPU (event scope around the token layer loop): 10.2 ms steady
  (the first token reads 51.78 ms because the prefill's stream work is still
  queued), wall ~18 ms, host ~7.8 ms.  The measured per-kernel components
  total 5.3 ms; the remaining ~4.9 ms GPU is the unmeasured bmm/LM-head/PLE/
  GDN beta-decay-state group.  The decode is GPU-leaning, not purely
  host-bound.
- Decode gemmGrouped GPU (events around gemmGrouped): 2.16 ms for the
  bmm/attention-qkv/shexp/head projections.  Whole-token GPU ~12.0 ms; the
  measured components total ~7.6 ms; ~4.3 ms remains unmeasured (PLE, GDN
  beta/decay/state, attention kernel).
- Decode PLE/GDN-beta GPU (events): PLE 0.86 ms on the first token and
  0.00 steady; GDN beta/decay 0.12 ms.  Whole-token GPU ~12.3 ms; measured
  components ~7.85 ms; ~4.45 ms remains, mainly the attention kernel, GDN
  state/conv/upload and the gemmGrouped/attention-qkv overlap.
- Prefill stage-sync (second prompt, warm): front 279.2 ms (GDN 53.2,
  attention 44.4, PLE 6.9, ~174.7 hcMix/dense), expert-gemm 248.4 ms
  (360 calls, 690 us/call), route 16.0, shexp 13.3, combine 3.3; total
  560.2 ms.  The exact-tail kernel already uses the four-rows-per-warp
  layout; the prefill levers are the grouped MoE and the ~175 ms
  hcMix/dense front block.
- Prefill gemmGrouped GPU: 209.6 ms at the first decode token (the
  prefill's qkv/bmm/shexp/LM-head projections, inside the 279 ms front).
  The prefill targets are the 248 ms expert-gemm, the 209 ms gemmGrouped
  and the remaining front.
- Prefill gemmGrouped roofline: 209.6 ms for the 512-token qkv/bmm/shexp
  group is about 429 GFLOPs, ~2 TFLOP/s against the sm_75 int8 tensor peak
  (~53 TFLOP/s); the prefill int8 dense path is far from the roofline.
- Prefill int8 dispatch verification (TINYCODER_INT8_DBG=1): the 512-token
  dense projections are Q8_0 (type 8), Q5_K (13) and Q6_K (14), not
  IQ4_XS; they take the int8Gemm tensor-core path at m=512.  The dense
  gemmGrouped 209.6 ms is therefore ~2 TFLOP/s inside int8Gemm; the
  int8Gemm Q8_0/Q5_K/Q6_K tiles are the target.
- Prefill int8Gemm verification ([int8] call, m=512): Q8_0 dominates the
  dense path (200 calls k=2048 n=512, 160 k=8192 n=384, 80 k=512 n=2048,
  80 k=4096 n=2048, 60 k=2048 n=128), plus Q5_K k=2048 n=12288.  All enter
  int8Gemm; the ~2 TFLOP/s is inside its Q8_0/Q5_K stream-k kernels.
- Q8_0 fill-grid A/B on Qwen4 prefill: default clamp 835.0 pp512 vs
  TINYCODER_INT8_GEMM_FILL=1 fill-grid 798.8 (-4.5%); the clamp stays.  The
  Q8_0 512x512 underfill (16 of 68 SMs) is not improved by filling the grid.
- Q8_0 underfill tile A/B (3 runs each, same box): selecting tile 32 for
  Q8_0 shapes whose 128/64 tile leaves fewer than nSM tiles gives 815.4 mean
  pp512 (818.9/831.1/796.3) vs 793.5 (788.9/809.7/781.9) for tile 128,
  +2.8% prefill; decode unchanged.  The explicit TINYCODER_INT8_GEMM_X
  override still wins.
- All-type tile 32 A/B (2 runs each): default Q8_0-only heuristic 815.4 mean
  pp512 vs TINYCODER_INT8_GEMM_X=32 for all types 794.9; the Q5_K MoE does
  not benefit, so the Q8_0-only heuristic stays.
- Layer-split prefill serialization: the batch layer split runs card0
  [0,22), hands the residual to card1, then runs [22,40); the two cards do
  not overlap the prefill.  This is why the paired 2-card llama.cpp is ~2.8x
  ahead while the Qwen4's second card adds memory but not prefill
  parallelism.  Pipelining the batch across the cards (micro-batches) is the
  largest remaining structural lever.
- llama.cpp paired-runner check (scripts/llama_qwen4_pair.cpp): the baseline
  runs n_gpu_layers=99 with LLAMA_SPLIT_MODE_LAYER, the same sequential layer
  split.  The serialization is shared, so the 2-card gap is per-layer
  efficiency (~560 ms vs ~218 ms for the 40 layers), not the pipeline;
  micro-batching would not close the gap by itself.  The per-layer kernels
  (MoE, front, int8 dense) are the lever.
- Prefill MoE roofline: the expert-gemm 248 ms includes the Q5_K int8 large
  path (type 13, 160 calls k=2048 n=12288 m=512) at ~2 TFLOPs in ~110 ms
  (~18.7 TFLOP/s) versus the 53 TFLOP/s int8 peak, plus the exact-tail SIMT
  Q8_K (~116 ms).  The MoE is the per-layer prefill lever.
- Exact-tail roofline: the 116 ms exact group is a SIMT Q8_K path for the
  small groups; its activated FLOPs put it near 0.1 TFLOP/s against the
  53 TFLOP/s int8 peak.  Moving the small groups onto the int8 tensor-core
  (pad to m=8) is the next exact-tail lever.
- Exact-tail int8 plan: route the small groups through int8Gemm at m=8
  (padding the gathered float q4gDown_ activation to 8 rows) instead of the
  SIMT Q8_K kernel.  Requires per-group 256 calls, a padded activation/route
  and the combined 1e-3 accuracy check; not yet implemented.
- Exact-tail int8 constraint (code check): a per-group int8Gemm route needs
  256 calls per gate/up/down, 768/layer and ~30k over 40 layers; at ~5 us
  launch each that is ~150 ms, cancelling the SIMT saving.  The single grouped
  Q8_K kernel stays; a batched per-group int8 launch would be required to
  benefit.
- Round 35 priorities: the small-m exact tail needs a batched grouped int8
  launch (not 256 individual calls); the Q5_K int8 large path (~18.7 TFLOP/s)
  and the hcMix/dense front remain the prefill levers; decode stays MoE 2.2 ms
  / gemmGrouped 2.2 ms.
- Stream-k blocks A/B: the single-run BLOCKS=4 run (840.2 pp512) looked
  +4.7% over 802.8 at 1, but the canonical pair with Q8_0=4/Q5_K=4 measured
  840.4 +/-7.4 / 55.62 vs the published tile-32 pair 856.5/55.74 (llama
  2398.5/88.61).  The change regressed the default prefill by 1.9%; reverted.
- Round 37 budget: the decode whole-token GPU is 12.3 ms (including ~4.4 ms
  unmeasured bmm/head/PLE/GDN beta-state) against llama.cpp's ~11.9 ms total
  decode; the Qwen4 GPU path alone is already slower than the baseline's whole
  decode.  The prefill MoE 248 ms and hcMix/dense 175 ms remain; the safe
  levers are a batched small-m int8 launch and the hcMix.  The goal remains
  unmet.
- hcMix up fallback: the hcMix up projection is [8192 x 4] (upCols=4), below
  int8Gemm's cols%512; launchQGemm falls back to per-token launchQGemv (512
  launches per hcMix) and the hcMix costs 19.54 ms of prefill.  Padding the up
  cols to 512 (508 zero columns) and the activation similarly would put the up
  on the int8 tensor-core.
- Round 39 correction: the hcMix low-rank width is 256, not 4; the up is
  [8192 x 256], still below int8Gemm's cols%512, and falls off the
  tensor-core path.  The existing resolvePaddedWeight pads rows only; padding
  the up columns to 512 and the activation similarly is the remaining hcMix
  lever.
- hcMix up column pad implemented: pad the [8192 x 256] up to [8192 x 512]
  columns (256 zero columns) and the activation to 512, then run one int8Gemm
  instead of 512 per-token launches.  Text gates and two-card parity pass;
  canonical rows default 856.5/55.74 -> 995.7/55.59 (+16.3% prefill),
  combined 536.8/38.97 -> 600.1/38.79 (+11.8% prefill); decode unchanged.
- Native 256-column hcMix up (llama.cpp route): relaxed launchQGemm's old
  512-column int8 gate to the int8Gemm 128-column contract and dropped the
  512-column pad.  Default 995.7/55.59 -> 1035.8/55.54 (+4.0%; +20.9% over
  856.5); combined 600.1/38.79 -> 604.2/39.24.
- llama.cpp Qwen4 MoE comparison: the baseline uses a fused ffn_gate_up_exps
  (gate+up in one matmul), the shared expert with its own ffn_gate_inp_shexp
  sigmoid gate, the fused topk-moe router and ggml_mul_mat_id experts.  Our
  engine runs gate and up as separate matrices; a fused gate_up path is the
  next MoE mirror.
- Fused token decode gate/up: kQwen4ExpertRowsQ8K4WFused runs the gate and up
  weights/out in one 4-rows-per-warp launch (llama.cpp ffn_gate_up_exps
  layout) with the same per-row arithmetic.  Text/parity/combined gates pass;
  default 1025.9/55.93 vs 1035.8/55.54 (decode +0.7%, prefill within noise),
  combined 608.4/39.54 vs 604.2/39.24.
- Prefill MoE gate/up structure: the large path calls int8GemmMoE
  (tcInt8Moe_IQ4XS_x32) twice and the exact tail calls kQGemmKxQ8KGrouped
  twice.  Fusing the prefill gate/up (llama.cpp ffn_gate_up_exps) is the next
  prefill MoE mirror.
- Fused exact-tail gate/up (kQGemmKxQ8KGroupedFused, one launch over the 2*ff
  rows) passed text gates and parity but regressed prefill to
  1023.5/1003.1/1005.6 (mean 1010.7) vs 1025.9; reverted.  The two-rows grid
  is slower than the two separate launches.  The large-path int8GemmMoE
  gate/up remains the next prefill MoE mirror.
- Decode gemmGrouped breakdown: the 2.16 ms is the attention q/k/v (3
  calls/layer), the hcMix down (2/layer) and the shared expert (3/layer); the
  LM head uses gemvDevice (0.85 ms at ~353 GB/s), not gemmGrouped.
- hcMix device sequence: kQwen4HcStreamNorm, down GEMM, kQwen4HcScaleSplit, up
  GEMM, kQwen4HcGatedMean, kQwen4HcCombine; six launches per mix and 80 mixes
  per token, the host-side 2.25-2.5 ms.  Fusing the hcMix kernels (or a graph)
  is the decode host lever; the token graph was a -1.0% decode regression in
  the earlier A/B.
- llama.cpp's decode uses CUDA graphs for the whole token; our two-card
  token graph is off by default because the card-1 replay overhead was a
  -1.0% decode A/B (off 55.93 vs on 55.36 at the round-25 numbers).
  Re-enabling it only pays if the card-1 replay is reduced (the 480 hcMix
  launches are the host cost the graph would collapse).
- Token graph re-A/B on the round-48 tree (3 runs each): off
  56.06/56.06/55.95 (mean 56.02) vs on 55.66/55.53/55.62 (mean 55.60), -0.75%
  decode; prefill off 1040.5 vs on 1034.6 (-0.6%).  The card-1 replay
  overhead still outweighs the launch savings; default stays off.
- Decode head lever: qwen4LmHeadDev's nRows=1 path calls gemvDevice on lmHead_
  (0.85 ms, ~353 GB/s); the nRows>1 path uses int8Gemv/int8GemvQ6K.  The
  head is the largest single decode projection still below the 616 GB/s
  roofline.
- Prefill stage-sync re-profile after the hcMix up pad: total 431.7 ms (was
  560.2); front 159.9 (was 279.2; gdn-rec 52.6, attn-loop 29.5, ple 5.6),
  route 15.6, expert-gemm 242.6 (360 calls, 674 us/call; was 248.4), shexp
  10.4, combine 3.3.  Expert-gemm is now 56% of prefill; the exact tail is
  the SIMT Q8_K stub.
- Exact tail int8GemmMoE attempt: the exact groups run through int8GemmMoE
  (gate/up IQ4_XS, down Q4_K, maxRows=7) with identity idsDst; text gates pass
  and prefill measured 1149.4/1101.1/1087.1 pp512 (+8.5%), but two-card parity
  fails: token routes diverge at token #1 (pos 30, layer 1) while the batch
  checks pass.  Reverted; the token/exact interaction needs the identity
  idsDst the large path uses.
- Exact int8 parity detail: the parity allows a token-route divergence only at
  a top-k gap <= 5e-5; the int8GemmMoE Q8_1 activation noise (batch
  maxAbsDiff up to 1.47e-4) flipped a real 1.61e-4 router gap at token #1, so
  a faster int8 exact path needs higher-precision activations/weights for the
  tail or a token-path route re-check.
- Exact int8 parity arm asymmetry: the parity compares arm1 (single-token
  path) with arm2 (batched path); the int8 exact changes arm2's numerics while
  arm1 stays on the Q8_K token path, so a 1.6e-4 route gap between the arms
  flips.  The batch checks pass; closing the gap needs the token exact path to
  match the Q8_K numerics (or to run the same int8 path).
- Exact int8 alignment requirement: the parity compares the two arms directly,
  so the exact int8 tail can land only if the single-token exact path runs the
  same numerics (int8) or the batch stays on the Q8_K numerics.  No source
  change this round; the token decode's kQwen4ExpertRowsQ8K4W stays the Q8_K
  reference.
- Exact int8 alignment path: the token decode keeps the Q8_K
  (kQwen4ExpertRowsQ8K4W), but an int8GemvExpertQ8 already exists and both the
  batch int8GemmMoE and the token int8 GEMV quantize activations to Q8_1.
  Moving the token exact path onto the int8 GEMV is the likely parity-clean way
  to land the int8 exact tail.
- Token int8 GEMV mapping: int8GemvExpertQ8(type, w, q81, out, rowsPer,
  cols, idx, nUsed, xStride, stream) matches the token MoE's grouped args and
  the token decode already has streamQ81_ (Q8_1).  The batch exact int8 uses
  int8GemmMoE; moving the token exact rows to int8GemvExpertQ8 (gate/up
  rowsPer 2*ff or separate, down rowsPer ff) should align the arm numerics.
- Token gate/up int8GemvExpertQ8 attempt: replacing
  kQwen4ExpertRowsQ8K4WFused with int8GemvQuantize + two int8GemvExpertQ8
  calls failed both text gates, failed parity and segfaulted the bench;
  reverted.  The int8GemvExpertQ8 activation/shape contract does not match this
  MoE layout as-is; the Q8_K fused gate/up stays.
- int8GemvExpertQ8 contract: the header documents rowsPer 2*ff for gate/up
  (fused gate+up per expert, out [K*2*ff]) and ff for down, xStride 0 for
  gate/up; the round-58 attempt called it separately with rowsPer=ff, so the
  shape was wrong and it crashed.  Next: one int8GemvExpertQ8 with rowsPer=2*ff
  and a gate/up split in the SwiGLU.
- Token exact int8 prerequisite: int8GemvExpertQ8's rowsPer=2*ff gate/up
  contract needs a fused [nExperts x 2*ff] weight per expert; the GGUF and
  resident caches keep separate gate/up tensors, so the fused layout must be
  built at upload (gate rows first, up rows second).  The round-58 separate
  rowsPer=ff call is not the contract.
- Fused gate/up layout cost: building the [nExperts x 2*ff] fused weight per
  expert means interleaving gate and up rows at upload and doubling the
  resident cache (same bytes as gate+up, new layout).  It is a real layout
  change, not a quick lever; the token exact int8 work pauses here.
- Round 65 root cause of the token int8 crash: int8GemvExpertQ8 and
  int8GemvExpert have no kTypeIQ4XS case (only the dense int8Gemv has
  kQGemvKxQ8K<IQ4XS>).  The Qwen4 gate/up are IQ4_XS, so the token IQ4_XS
  expert GEMV path does not exist without adding an IQ4_XS expert launcher (a
  kernel addition); rowsPer was not the issue.
- Round 66: the existing expert launchers (gemvLaunchExpertQ4K/Q6K, extern
  C) use their non-IQ4XS dot kernels, and the dense kQGemvKxQ8K<IQ4XS> has no
  expert-indexed variant.  Adding the token IQ4_XS int8 path means a new IQ4_XS
  expert GEMV launcher (kernel addition) for int8GemvExpert/int8GemvExpertQ8.
- Round 67: the gemvLaunchExpertQ4K/Q6K definitions are not in the gemm
  headers read (extern C declarations in GPUComputeQwen4Decode.cu, calls in
  GemmDispatch.cu).  The IQ4_XS expert launcher needs the same kernel/launch
  wrapping as the existing expert GEMVs (4-rows-per-warp or one-row,
  shared/contiguous xStride), then an int8GemvExpert/int8GemvExpertQ8 IQ4_XS
  case.
- Round 68: Gemv.cu's GEMV_EXPERT_ENTRY has no IQ4_XS entry and its dense
  entries have no IQ4_XS either; the only IQ4_XS GEMV is the dense
  kQGemvKxQ8K<IQ4XS> template in GpuGemvIQInt8.hpp, with no expert-indexed
  variant.  The token IQ4_XS int8 path needs a new expert-indexed IQ4_XS
  kernel, not just a macro line.
- Round 69: the dense IQ4_XS GEMV uses kQGemvKxQ8K<IQ4XS> (the
  kxQ8KBlockDot<IQ4XS> path), while the expert GEMV core uses the vec_dot_*
  macro families and no vec_dot_iq4_xs_q8_1/VDR_IQ4_XS_Q8_1_GEMV exists.  The
  IQ4_XS expert kernel must be written against the Q8_K block-dot helper, not
  the Gemv.cu vec_dot macro.
- Round 78 IQ4_XS expert GEMV attempt: the vec_dot_iq4_xs_q8_1 and
  VDR_IQ4_XS_Q8_1_GEMV already exist in QuantDot.cuh, so I added
  GEMV_EXPERT_ENTRY(IQ4XS, ...), the kTypeIQ4XS cases in
  int8GemvExpert/int8GemvExpertQ8 and the gemvLaunchExpertIQ4XS launcher.
  Build failed: QuantDot.cuh conflicts with Gemv.cu's own
  block_q8_0/block_q8_1/block_q4_K typedefs and tc_dp4a/get_int_b2/get_int_b4
  helpers (duplicate definitions).  Reverted; the dot must be copied into
  Gemv.cu's own type/helper vocabulary.
- Round 81 IQ4_XS expert GEMV landed: copied the quantized dot/LUT/block type
  into Gemv.cu, added GEMV_EXPERT_ENTRY(IQ4XS), the
  int8GemvExpert/int8GemvExpertQ8 IQ4_XS cases and gemvLaunchExpertIQ4XS, then
  re-applied the token gate/up int8 calls and the exact int8GemmMoE.  Text gates
  and two-card parity pass.  Canonical default: prefill 1142.3 +/-3.1 (+11.3% vs
  1025.9), decode 53.95 +/-7.46 (-3.5%, high variance).  The prefill win is
  real; the token int8 gate/up decode cost needs either a faster IQ4_XS expert
  GEMV or the Q8_K fused path.
- Round 84 4W IQ4_XS expert GEMV attempt: GEMV_EXPERT4_IQ_ENTRY(IQ4XS) +
  int8GemvExpert4 case + token gate/up int8GemvExpert4 calls built and passed
  text/parity, but the single-run 60-61 tok/s decode tripped the bench's
  physics guard (implied 1259.7 of 616 GB/s, 204%): the 4W core's vec_dot/kqs
  mapping does not match the IQ4_XS dot's sub-block indexing.  Reverted to the
  round-81 state (b41390d).
- Round 90: the round-81 IQ4_XS expert GEMV landed the +8.5% exact int8
  prefill but regressed decode to 53.95 (-3.5%); per the no-regress rule,
  reverted the decode-regressing token int8, exact int8GemmMoE and IQ4_XS
  expert to the round-43 accepted state (1025.9/55.93).
- Round 116: the round-81 int8 exact-MoE batch path (GPUComputeQwen4MoeExact)
  with the round-43 Q8_K token path passes two-card parity and gives prefill
  1133-1164 pp512, but decode falls to 36-55.7 (mean ~47) after the 512-token
  prefill; the round-43 control on the same box is a stable 1025.6/55.8. A
  tiny 8-token prompt gives 59-60 tok/s decode (flagged by the bench's 2x
  physics guard), so the int8 path itself does not slow decode; the loss
  follows the long prefill. The 4W IQ4_XS token integration fails parity with
  a prefill token mismatch and erratic decode (32-50); a standalone
  4W-vs-1-row parity tool at rowsPer=8 and 512 confirms the kernel at
  cols=2048 (maxAbs 3.05e-5). Both variants reverted to 87eb6b4
  (1025.9/55.93).
- Round 117: isolating the int8 exact batch path to GPUComputeQwen4MoeExact
  alone (round-43 token and Gemv files) makes decode stable: default
  1159-1162 pp512 / 55.56-55.86 tg128 (3 runs) vs the round-43 control
  1039-1043 / 55.60-55.98 (6 runs) on the same box, text and two-card parity
  PASS. The earlier decode instability (36-55.7) came from the three IQ4_XS
  Gemv/GemmDispatch/GemvExpertIq files, not from the int8 batch path. Combined
  row measures 628-633 / 34.9-39.1 and the combined batch full-result gate
  FAILS at maxAbsDiff 0.29/0.74, so the int8 exact tail cannot land yet.
  Reverted to 87eb6b4.
- Round 118: the combined-split int8 exact failure is confirmed specific to the
  int8 tail (all 10 combined batch full-result checks fail, 0.15-1.5). The
  per-half group bounds are local (firstExp=epHalf), the weight halves are the
  epHalf expert offset, and nExperts=epHalf; the int8GemmMoE calls differ from
  the SIMT path only in activation format (Q8_1 vs Q8_K) and destination
  mapping (idsDst=nullptr + TailScatter). Cause not isolated; accepted state
  unchanged.
- Token graph A/B on the current tree: default off 55.93 tg128 / 843.7
  pp512 vs TINYCODER_QWEN4_GRAPH=1 on 55.36 / 842.7; the on path is -1.0%
  decode, so the default off stays.
