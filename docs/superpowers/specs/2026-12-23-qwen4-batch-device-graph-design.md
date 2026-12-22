# Qwen4 batch/prompt device-graph supplement

Date: 2026-12-23. This supplements the
[2026-12-20 device-graph design](2026-12-20-qwen4-llama-device-graph-design.md)
for item #2. The user approved items 1-3.

## Current state after items 1 and 3

- The Qwen4 **token decode already has a per-card CUDA-graph replay**
  (`TINYCODER_QWEN4_GRAPH`, on by default when the device front is active and
  the expert-split/diagnostic paths are off). Item 1 disables Qwen4
  speculation on every path, so the verified no-spec graph is the decode
  default.
- The Qwen4 **shared expert, hcMix, attention, GDN and PLE projections** have
  device-side paths in the batch/token front; the layer split and the
  two-card token graph exist.
- `gpu::qwen4MoeRouter` already has device-output parameters (`devIdx`,
  `devWgt`); the batch route currently asks for the host copy and builds the
  CSR on the host.  `gpu::int8GemmMoE` already takes device `xRowIds`, `idsDst`
  and `expertBounds`; the host still builds those arrays, the large/tail
  split, the exact-tail list and the compact-tile count.
- The batch prompt still has per-layer host work: native router host copy,
  host CSR and comparisons, host-to-device bounds upload, host compact-tile
  count, host shared-expert add/combine, host PLE tail/conv, and no prompt
  graph.  The aligned pair measures X TinyCoder **440.7 / 46.77** vs llama
  **2368.1 / 84.27** (default; the legacy pair is 403.8 / 21.90 vs
  2365.9 / 84.40).  The token decode graph and the no-spec default are already
  in place.
- The device grouping kernel (counts, large/tail bounds, deterministic
  token/rank scatter, exact-tail token -> tail-row map) and its parity probe
  are landed and green; the batch route still builds its host CSR, so the
  no-host-CSR gate is still red.
- The grouped/exact consumers accept device arrays with fixed Cartesian
  grids and a device identity active list.  The shipped layer split now uses
  the router's device outputs only, skips the host CSR/readback, and runs the
  fail-closed device fast path; the no-host-CSR gate is green, default/legacy
  text gates and two-card parity pass, and a single aligned run is
  478.1 pp512 / 46.81 tg128 (440.7 / 46.77 before).  The legacy expert-split
  mode stays on the host CSR/fallback deliberately.  The layer-split device
  path now keeps the routed accumulator through the device shared expert
  (`qwen4ShexpBatch(..., deviceAccum=true)`) and hc combine; a single aligned
  run is 572.9 pp512 / 46.64 tg128 (llama 2360.9 / 84.34; legacy 406.8 /
  21.92).  Full gates: clean build 0 warnings, CPU 205/174/0, int8 shape
  9/0, int8 parity 36 verified/12 skipped/0, text/spec/parity/route gates
  pass.  Remaining: PLE tail/conv, prompt graph.
- Item 1's correctness fix also invalidated the published single-card/3090
  Qwen4 decode rows (the same speculative path failed greedy parity there);
  those rows need remeasurement, separate from the two-card performance scope.

## Goals

Finish the batch/prompt half of the device graph:

1. Keep router ids/weights and expert indices device-resident; build the
   grouping, large/tail split, bounds and exact-tail lists on the device and
   consume them there, with no per-layer host CSR or upload/sync.
2. Keep the batch shared expert, combine and PLE tail/conv on the device.
3. Capture the prompt batch as a device graph (the token graph already exists).
4. Verify the token graph's eager parts and improve the remaining decode
   MoE/front work only after the prompt path is measured.

## Approach

Extend the existing APIs rather than rebuild the model:

- Call `qwen4MoeRouter` with its device outputs only (no host copy).
- Add a device grouping kernel that reads the device ids/weights and writes
  the large-group arrays, the small-group exact-tail arrays, and the bounds;
  fixed worst-case grid dimensions remove the host compact-tile count.  The
  existing `int8GemmMoE` device form is the consumer; the exact-tail consumer
  gets a device-array form.
- Move the batch shared expert/combine and PLE tail/conv to device buffers.
- Capture the batch prefill after the host-free path; use the aligned pair
  as the measurement.

The alternative (a fresh per-token batch loop or rebuilding the graph
runtime) would discard the verified token graph and the device front; it is
rejected.

## Non-goals

- No Qwen4 speculation re-enable; item 1's greedy parity failure is unresolved.
- No single-card/3090 performance work; only their invalidated spec rows need
  remeasurement.
- No 3+ card scope, no llama-bench changes for the non-Qwen4 rows.

## Gates

The aligned pair from item 3, both Qwen4 text gates, the two-card parity, the
int8 shape/parity probes, the CPU suite, warning-free clean Release build, and
the canonical protocol.  The host CSR/route-sync timers must disappear; the
text/parity must stay green.
