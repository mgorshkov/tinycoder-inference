# From-scratch CPU mul_mat: a plan-based executor (re-scoped)

## Intent

Every kernel variant tried against the current tile (x8, tiled BLAS, integer
scaling, pre-expanded weights, scheduling layer) was neutral or worse in-model.
This project replaces the **batched Q4_K/Q6_K GEMM layer** with one plan-based
executor, judged from day one by the in-model same-window A/B rather than a cold
or hot microbenchmark.

## Scope

In scope: the shared batched entry used at prefill (`quantizedMatMulVecBatchSIMD`
for Q4_K/Q6_K with `seq >= 8`) — QKV, attnO, gate/up, `ffn_down`, batched MoE,
PLE projections where they use it. Out of scope: per-token (`seq == 1`) work
(`vb`, scores, decode), PLE glue, re-quantisation.

## Goals

- Nemotron pp16 **<= 340 ms** (400 today). The batched Q4_K/Q6_K GEMMs are
  ~156 ms of the 400, so this needs ~38% off them.
- GigaChat pp16 **<= 400 ms** (415 today), from its batched stages only
  (`ds_qkv_batch` 42 + `ds_ffn` 55 + batched experts); its per-token `vb`/scores
  are explicitly not part of this project, so the original 390 ms target is
  dropped.
- All gates green; no affected benchmark row slower.
- Keep the existing tile as fallback and parity reference throughout.

## Anti-goals

- A plan path that wins cold but loses in-model, or wins on one shape only.
- Repeating the rejected `Q4Kint` per-row schedule: that measured 216.6 cold /
  210.8 in-model. The plan must be a **different locality**, not a rewriting.
- Shipping with an env gate left in place or an untested tail path.

## Constraints

`TINYCODER_GPU=0 TINYCODER_NUMA=off`, 36 threads, CPU-only build; gates per change:
`cpu_batch_parity` ALL PASS, `tinycoder_test` 120/120, both text gates (with a
prompt longer than 16 tokens), warning-free fresh build, `check_headers.sh`,
one-line commit. Everything behind `TINYCODER_MULMAT_PLAN` until it wins.

## Design

### The one untested difference: tile residency

The current tile unpacks weights **per (row, block)** and reuses them across 16
tokens. The rejected `Q4Kint` unpacked **per row**. This project unpacks a
**16-row × K tile once into L1 (≈16 x 2560 = 40 KB int8)** and runs every row and
every token of that tile from it, so each weight byte is read from DRAM once per
tile and never re-decoded. That is a locality change no previous attempt had.

### Components

1. `include/MulMatPlan.hpp`: `struct MulMatPlan {uint32_t type, rows, cols, seq;
   uint16_t rowTile, tokenTile; bool actQ8K; uint16_t chunks;}` and
   `makeMulMatPlan(type, rows, cols, seq)` — initial rule: `rowTile=16`,
   `tokenTile=16`, `actQ8K=true`, `chunks=4*threads`; fallback when
   `rows%16 != 0 || cols%256 != 0 || seq < 8`.
2. `src/cpp/core/mulmat/MulMatExec.cpp`: `runMulMat(plan, W, X, out)` — quantises
   activations once (Q8_K per token), partitions `chunks` row tiles with the
   existing `parallelForChunks`, dispatches to the microkernel; tails (seq%16) use
   a masked 8-token group; rows tails fall back to the tile for that slab.
3. `src/cpp/core/mulmat/Q4KTileMicro.cpp`, `Q6KTileMicro.cpp`: expand the 16-row
   tile to int8 in a thread-local L1 buffer (`rows*cols` int8), then for each
   token block accumulate int32 across the 256-block with int16 scales; one
   `int32->float` per block.
4. Parity arms `Q4Kplan` / `Q6Kplan` in `cpu_batch_parity` at seq 8, 16, 20
   (written before the kernels exist; fail first, then pass).
5. Route `TINYCODER_MULMAT_PLAN` at the shared batched entry; diag timing (per
   call) re-added env-gated for the A/B.

### Milestones and gates

- **M1 (API + fallback).** `makeMulMatPlan` returns fallback for everything;
  `runMulMat` delegates to the tile. New parity arms fail, then pass by
  delegation. Gate: parity/suite/text gates.
- **M2 (Q4_K tile-resident).** Early stop: one matrix (`ffn_gate`, seq 16) in-model
  same-window A/B vs tile; if it is not >= 5% faster, stop and record rather than
  finishing the kernel. Then full A/B on gate/up: **in-model >= 5% faster**, parity
  PASS.
- **M3 (Q6_K tile-resident).** Same early stop and gate on `ffn_down`.
- **M4 (wire + publish).** Enable via the plan for Q4_K/Q6_K with
  `seq >= 8 && rows%16 == 0 && cols%256 == 0`; run all gates; re-measure every
  affected benchmark row (Nemotron, GigaChat, Qwen3.5-4B Q4_K_M, Ornith-1.5-9B
  q4_k_m); update the file and commit message only if none regresses; then remove
  `TINYCODER_MULMAT_PLAN` and unused fallbacks.

## Success criteria

- M2/M3: in-model same-window >= 5% faster per stage, parity green.
- M4: Nemotron pp16 <= 340 ms, GigaChat pp16 <= 400 ms with all affected rows
  re-measured and none slower; gates green.

## Risks and rollback

- The tile-resident unpack may still lose in-model; M2's early stop bounds the
  cost to one kernel, reverted.
- Per-tile unpack cost could dominate as in `Q4Kint`; the difference is that the
  unpack is amortised over 16 rows, not one, which is why the early stop measures
  the same `ffn_gate` matrix in-model before anything else is written.
- Rollback: `git checkout` the new files and the env route; the tile stays default.

## Builder-check resolutions (re-scope)

1. Budget inconsistency -> goals restated per scope (340 needs ~38% of 156 ms;
   GigaChat rebased to batched stages, 400 ms).
2. GigaChat lever -> per-token `vb`/scores explicitly out of scope, target rebased.
3. Seq/tails -> `seq>=8`, 8-token masked tail, parity at 8/16/20, text gate prompt
   longer than 16 tokens, seq=1 stays on the old path.
4. Repeats `Q4Kint` -> the difference is tile residency (16-row unpack amortisation),
   with an early-stop in-model check before the full kernel.
5. Cold harness -> diagnostic only; in-model is the gate.
6. Enable scope -> shape-gated; all four affected rows re-measured in M4.

## M2 early-stop result: stopped

Implemented the tile-resident Q4_K microkernel (16-row × K unpack into a
thread-local L1 buffer, all tokens from it) and ran the plan's early stop first:
3 alternating in-model runs of the gate/up stage, same window.

| arm | runs (ms) | median |
|---|---|---|
| tile | 197.9, 196.2, 196.6, 196.4, 197.7, 198.1, 195.6, 197.6, 195.2 | **~197** |
| plan (tile-resident) | 230.1, 232.6, 232.8, 227.9, 236.9, 233.0, 230.1, 228.2, 237.0 | **~232** |

The plan path is **18% slower in-model**, so the early stop fired: the microkernel
was reverted and M1's plan API plus its `PLAN` parity arms (which pass by
delegation to the tile) are kept as the only landing. M3/M4 do not happen.

The result closes the "tile residency" hypothesis: decoding each row's weights to
int8 once into L1 is what the existing tile already does per (row, block), and the
extra tile-level buffer does not reduce the decode work — it adds it. Combined
with the earlier x8, tiled, integer-scaling, pre-expanded and scheduling
experiments, the mul_mat body in this engine has no measured variant faster than
the committed tile in-model.
