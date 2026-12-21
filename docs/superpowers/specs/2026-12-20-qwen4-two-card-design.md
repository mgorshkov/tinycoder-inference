# Two-card Qwen4: expert parallel experts + tensor-parallel dense front

Status: proposed, for approval.
Date: 2026-12-20. Branch: `qwen4-two-card`.

## Intent

The box now has two RTX 2080 Ti cards (22 GB each, sm_75) joined by a 2-link
NVLink bridge (2 x 25.781 GB/s per direction; measured device-to-device peer copy
47.0 GB/s each way, payload verified). Qwen4-35B-A3B (`qwen4exp`, UD-IQ4_XS,
29.8 GB split over two GGUF parts) is the slowest GPU row in the engine. The goal
is to make it as fast as possible on both cards, using the link, without
regressing the single-card path or any other model.

## What exists today (measured on this box, Release sm_75 build)

One card, `CUDA_VISIBLE_DEVICES=0`, canonical protocol (`--n-prompts 512 --n-gen 128
--reps 1 --threads 36`):

| resident budget | pp512 | tg128 | device-resident |
|---|---|---|---|
| shipped default (7 GiB) | 117.2 tok/s | 3.04 tok/s | 10,236 MiB |
| `TINYCODER_QWEN4_GPU_CACHE_MB=15000` | 116.5 tok/s | 4.20 tok/s | 18,148 MiB |
| `...=19000` | **2752.7 tok/s (fake)** | **-nan** | 21,830 MiB |

The 19 GB run is a defect, not a result: the forward was refused after
`gemvGathered: launch: out of memory` / `qwen4FrontResInit: cudaMalloc: out of
memory`, and the bench still printed a pp row and a NaN decode, with
`physics: decode implied -nan ... ok`. A number with no completed forward must
never be printed, and NaN must fail the physics gate. This is the issue-#16
failure mode again.

Per decode token at the 15 GB budget (`TINYCODER_QWEN4_GPU_PROF=1`):

- dense front GEMVs: 324 calls, 33-38 ms (~110 us/call)
- routed experts: 27 gathered calls at 1.8 ms + 40 fused `moe-decode` calls at
  1.2 ms = 88-92 ms
- hyper-connection mixers: ~23 ms wall (~20 ms GPU)
- GDN recurrence: 4.8 ms; attention loop: 0.3 ms; PLE rows: 0.5 ms
- host-side routing/slicing inside the MoE stage: ~15 ms of a 92-111 ms stage
- total ~200 ms/token at 4.20 tok/s

Prefill is call-bound: 8,613 expert GEMM calls at 134 us each in the prefill
breakdown, 117 tok/s end to end.

For reference the benchmark file records 35.6 tok/s for the same tree on a 24 GB
RTX 3090 "where the card holds the whole expert set". That number has not been
reproduced on this box and the design below treats the gap as unexplained until
profiled.

## Why not tensor parallelism alone

Qwen4 is a sparse MoE: ~3 B active of 35 B, and a token touches a few of 128
experts per layer. TP splits every expert across both cards, so each expert call
becomes two half-calls plus a reduction, both cards must host half of every
expert, and the sparsity no longer saves work on the second card. EP keeps each
expert whole on one card, moves only the activation, and needs one sum per
layer. TP remains right for the dense front, which every token uses in full.

## Approaches considered

1. **TP everywhere.** Highest ceiling for dense models, wrong for MoE experts
   (see above), and it needs a shard-aware forward plus a per-expert collective.
2. **Pipeline parallel (layer ranges).** Reuses the existing forward, but a
   single decode stream gains no latency (stages are serial), and Qwen4 already
   fits neither card nor one stage cleanly. Rejected for this model.
3. **EP for experts only.** Natural fit and the smallest first step; halves the
   expert phase but leaves the ~60 ms dense front on card 0.
4. **EP experts + TP dense front (chosen).** Both cards work on every layer,
   one activation exchange per layer, and the expert half keeps its sparsity.

## Design

### Stage 0 - make the baseline honest and use the card

- **Residency heuristic.** `ensureStreamCacheBudget()` gives every card in
  10-24 GB a flat 7 GiB, so 15 GB of this 22 GB card idles. Replace the band
  with: total >= 20 GiB -> `min(free - headroom, total - reserve)`; 10-20 GiB ->
  today's 7 GiB; the 8-10 GiB and <8 GiB bands unchanged. Gate on `total` so the
  11 GB 2080 Ti rows do not move. Headroom must leave room for scratch, KV and
  the front's arenas (the 19 GB OOM above is what happens without it).
- **No number without a forward.** Make the bench exit non-zero and print no
  pp/tg row when the forward is refused or produces non-finite logits, and make
  the physics check reject NaN instead of printing `ok`.
- **Measure** the one-card baseline at the new default, and confirm the 11 GB
  bands are untouched by running the 9B and 27B rows on a card pretending 11 GB
  (`CUDA_VISIBLE_DEVICES` cannot shrink VRAM; use the env override for the
  budget and record it as such).

### Stage 1 - two workers and expert parallelism

Scope: **decode only**. The layer-major batched prefill path
(`qwen4BatchPrefill`, `gemmGrouped` with device accumulators) is a different
mechanism and stays single-card in Stage 1, so `pp512` must not be expected to
move; the benchmark row says so explicitly. Prefill is split in Stage 2, which
owns the front anyway.

- **Threading.** Card 0 keeps executing on the calling thread: its 324 GEMV
  calls and the GDN/attention/hyper-connection work stay exactly where they are
  (`ModelForwardQwen4.cpp:545/824/872`). Only card 1 gets a worker thread with
  its own `GPUModel`, and the only cross-thread calls are the per-layer expert
  job and its join. `g_stream`, `g_stream2`, `g_cublas` and `g_cudaInit` become
  `thread_local`, so each thread creates its own stream/handle after
  `cudaSetDevice` and the 862 `g_stream` call sites are untouched. This keeps
  the change additive: the single-card path is the same code, not a rewired
  version of it.
- **Weight placement.** Each card uploads the dense front (replicated, a few GB)
  and its half of the routed experts. Expert rows are contiguous
  (`expert e` spans rows `[e*FF,(e+1)*FF)` of `ffnGateExps`/`ffnUpExps` and
  `[e*H,(e+1)*H)` of `ffnDownExpsMoe`), so a card's half is a row range of the
  same host buffers; the gathered call needs a base-row offset so its slices
  land inside the card's buffer.
- **Per layer.** The host already computes the router and top-k. Partition the
  k experts by owner, run card 0's subset inline (existing `gemvGathered` /
  `qwen4MoeDecode`), post card 1's subset to its worker, join, and sum the two
  output buffers on the host (H floats). The front (PLE, hyper-connections,
  GDN, attention, shared expert) stays on card 0 in this stage. The two expert
  calls are synchronous today and take host pointers, so this needs no new GPU
  API.
- **Link use.** None in Stage 1, and the doc should not pretend otherwise: the
  two expert entry points stage `x` through pinned host memory themselves
  (`gemvGathered` -> `streamPinX_`, `qwen4MoeDecode` host in/out), so the
  activation and the partial cross PCIe, not NVLink. That is 20 KB per layer
  (1.2 MB/token, ~0.1 ms of the ~200 ms token), so it is not the bottleneck; a
  device-pointer variant of the two calls is a follow-up only if profiling says
  otherwise. NVLink first carries real traffic in Stage 2 (the front's
  collectives). Any Stage 1 row says `expert split, link idle`.
- **Kill switch.** `TINYCODER_GPUS=1` keeps today's single-card path bit-for-bit;
  `0` (the default, also unset) uses every detected card; `2` selects two.

### Stage 2 - tensor-parallel dense front

Only after Stage 1 is measured: shard the GDN/attention heads and the
shared-expert columns across the cards, keep the residual stream replicated,
and all-reduce after each row-parallel output (`o_proj`, `ssm_out`, shared
`down`). At 47 GB/s a 20 KB reduction is ~0.5 us, so this is an engineering
cost, not a bandwidth one. Stage 2 starts with a fresh profile of Stage 1; if
the front is no longer the dominant phase it does not start.

## Gates (every stage)

- **Parity.** Greedy tokens identical to the single-card run on the gated Paris
  question and a >=45-token chat prompt; logits compared with a stated tolerance
  (the EP sum changes accumulation order, so not bit-exact).
- **Text gate.** `scripts/text_gate.sh qwen4` passes before any row is written.
- **Benchmark.** Canonical protocol, serial, three runs, spread reported, in a
  new file `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md`, with the one-card
  baseline measured on the same box and bold on the faster cell per metric.
- **Physics.** Decode implied GB/s uses the bytes actually resident per card;
  a value above the roof or non-finite fails the run.

## Anti-goals

- A two-card row measured while one card did the work.
- A speedup that changes the generated text.
- Duplicating expert weights on both cards (that is TP, and it is rejected).
- Regressing the single-card path, or the 11 GB rows, to make the 22 GB case fast.

## Risks

- **Per-call latency may dominate.** The front issues 324 GEMV calls per token
  at ~110 us each. Halving GPU work does not halve 324 host-visible calls; if
  the profile shows launch/sync bound behaviour, the next lever is batching
  (one call per layer per card), not more parallelism. Stage 1 measures this.
- **Upload and residency bookkeeping** are per-instance today; splitting experts
  must keep the `hostW/rows` accounting consistent or the fused decode will
  silently fall back to gathered.
- **The 19 GB OOM** shows the residency path has no guard against filling the
  card; the new budget must reserve headroom for the front arenas.

## What is left to the builder

- Exact per-card split ratio (experts are uniform, so 64/64 by id; confirm the
  router distribution is not skewed towards one half and, if it is, whether to
  split by layer instead).
- Whether card 1 also needs the PLE table (it is host-streamed today at 0.5 ms
  per token; leave it on the host unless profiling says otherwise).
- How Stage 0's budget interacts with `TINYCODER_QWEN4_GPU_CACHE_MB` (an explicit
  override must still win, and be labelled in any row it produces).
- How much of the decode gain survives once Stage 2 shards the front; the
  Stage 1 row stands on its own either way.
