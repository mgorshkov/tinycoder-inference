# Qwen4 two-card layer+expert split — plan

- Task 1: split policy plumbing.  Add `expertSplit` to `Qwen4SplitPolicy`,
  resolve the combined env pair, and thread it into the batch/token split flags
  without changing the default or legacy execution.  Status: done.
- Task 2: card 0's layers.  Run the card-0 layer's low experts on card 0 and the
  high experts on card 1 (the existing peer path) with the combined `epHalf`.
  Status: done.  The device router and grouping run on the owner card; the
  peer copies the activation and the same device router ids/weights, groups its
  half, and runs the grouped/exact expert path.  The host CSR is not built on
  this path.
- Task 3: card 1's layers (reciprocal).  Status: done.  `Qwen4CombinedService.hpp`
  is the card-0 low-expert service: the card-1 worker copies the activation and
  router ids/weights to card 0, card 0's main thread groups and runs the low
  half while the worker runs the high half, and the worker sums the two host
  accumulators.  Device routing/grouping for the low half runs on card 0.  The
  token decode uses the same service for card 1's layers; card 0's layers post
  their high half to the card-1 worker.
- Task 4: memory and resident-cache fit check for the balanced expert ownership;
  fail closed on a shortfall.  Status: checked.  The combined prefill and the
  layer-split token decode share the half-expert cache (12.3 GiB resident in
  the latest combined run on a 22 GiB card); the token decode enforces the
  combined split instead of following a full-expert device path.
- Task 5: gates (text/parity/spec/int8/CPU/build/route/combined) and canonical
  three-pair measurements; page/plan/ledger update.  Status: done.  The
  combined row is in `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md`
  (527.7/38.88 against llama.cpp 2,359.0/84.21); the combined gate verifies
  both token split directions and the batch device route, the route gate
  passes, and the text gates (default/legacy/single/combined), int8 9/0 and
  36/12/0, spec gate, and warning-free clean build pass.
