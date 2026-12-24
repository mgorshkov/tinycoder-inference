# 2026-12-16 — CPU: putting GigaChat and Nemotron ahead of llama.cpp in prefill and decode

## Intent

This engine must run GigaChat (`GigaChat3.1-10B-A1.8B-q6_K`) and Nemotron
(`NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M`) faster than llama.cpp on this machine, in
prefill and in decode. This document records where the time goes on the current
tree, what the hardware allows, and which changes can close each gap. It changes no
engine code; every lever below carries the measurement that motivates it, the gate
that proves it, and the condition under which it is abandoned.

## Where the two engines stand

Same-window interleaved pairs, three per checkpoint, 36 threads, CPU-only build,
`TINYCODER_GPU=0 TINYCODER_NUMA=off`, checkpoint in the page cache
(`baseline.sh`, `baseline_decode.sh` in the session ledger directory). Ranges are the
min and max of the three pairs. Tree `d326c73`, bench binary relinked 12-16 09:37.

| checkpoint | metric | TinyCoder tok/s | llama.cpp tok/s | ratio (llama / TinyCoder) |
|---|---|---|---|---|
| Nemotron | pp512 | 94.0–95.3 | 208.4–212.6 | 2.2× behind |
| Nemotron | pp16 | 81.5–83.7 | 115.1–119.5 | 1.4× behind |
| Nemotron | tg128 (after pp512) | 7.95–8.00 | 11.51–11.90 | 1.47× behind |
| Nemotron | tg1 (after pp16) | 11.55–13.91 | 11.25–12.49 | level |
| GigaChat | pp512 | 64.6–64.7 | 115.7–128.0 | 1.8–2.0× behind |
| GigaChat | pp16 | 58.4–59.7 | 62.1–63.4 | 1.06× behind |
| GigaChat | tg128 (after pp512) | 21.17–24.24 | 17.93–19.02 | 1.15–1.35× ahead |
| GigaChat | tg1 (after pp16) | 26.37–27.24 | 17.89–19.16 | 1.4–1.5× ahead |

Three facts follow directly from the table and shape everything below.

1. **GigaChat decode already wins.** The job there is to keep it while the prefill
   path is rebuilt.
2. **Nemotron decode loses only with a context.** At 16 tokens the engines are
   level; at 512 this engine drops from 13.9 to 8.0 tok/s while llama.cpp stays near
   12. The deficit is a stage whose cost grows with the cache.
3. **Prefill is the larger gap for both models**, and it grows with the prompt:
   Nemotron goes from 1.4× behind at 16 tokens to 2.2× at 512.

## A measurement hazard that invalidated a day of numbers

The first baseline of this session measured Nemotron pp512 at 70.5 tok/s with a
`prefill_lmHead` stage of 1,888 ms per forward. A page-fault profile with call
chains traced every one of those faults to the Gemma4 softcap lambda, and a look at
the file times explained why: [`tinycoder_bench`](../../../build-cpu/benchmarks/tinycoder_bench)
had been linked at 12-15 14:41, while [`ModelForward.cpp.o`](../../../build-cpu/CMakeFiles/tinycoder_core.dir/src/cpp/core/ModelForward.cpp.o)
was rebuilt at 16:34. Commit `0f31243` ("softcap only on computed logit rows,
Nemotron pp512 70.6 -> 94.8") was in the tree and in the core archive but not in the
binary being measured. Relinking moved pp512 from 70.5 to 94.5 tok/s and the stage
from 1,888 ms to 36 ms.

AGENTS.md rule 1 names this failure for the GPU target. On the CPU build the trap
is the mirror image: the core was rebuilt and the tool was not. The CPU protocol
therefore gains one step:

```bash
cmake --build build-cpu --target tinycoder_core tinycoder_bench tinycoder_test cpu_batch_parity -j 20 \
  || { echo BUILD FAILED; exit 1; }
```

and before a number is written down, the bench binary must be newer than every
object under `build-cpu/CMakeFiles/tinycoder_core.dir/`. Numbers taken before the
relink are kept in the ledger with a `.STALE-BINARY` suffix and are not quoted here.

The published Nemotron pp512 row reads 88.6 tok/s; the relinked binary measures
94.0–95.3 today. How the published number was taken was not established, so this
document compares against its own same-window measurement only, and the row
should be re-measured before it is used as a baseline.

## How the numbers were taken

- Baseline: three interleaved TinyCoder / llama.cpp pairs per checkpoint.
- Stage timers: `TINYCODER_PROFILE=1`. Decode costs are the difference of two runs
  (`--n-gen 8` and `--n-gen 40`) divided by the 64 forwards between them, which
  removes the prefill and the untimed cache clear. Totals in the raw dump count the
  warmup forward as well.
- `perf record -F 499 -e cpu-clock`, symbol share per time bin (`sym_timeline.sh`),
  restricted to the forward passes by timestamp.
- Weight bytes per tensor role from the GGUF header (`gguf_meta.py`).
- Rates are `MAC / stage wall time`. The stage tags include barrier wait, so a low
  rate means "this region is slow", not "this kernel is slow"; the perf share says
  which of the two it is.

## Hardware limits this design plans against

| limit | value | source |
|---|---|---|
| Streaming read bandwidth | 59–63 GB/s | measured, 2 GB buffer, 24 threads or interleaved |
| Same, 36 threads, default NUMA policy | 32.5 GB/s | same measurement |
| int8 MAC rate, llama.cpp whole prefill | ~850 GMAC/s | 4.03 GMAC/token × 211 tok/s, Nemotron pp512 |
| This engine's best Q4_K batch kernel | 806 GMAC/s | gate/up at pp512, below |

The int8 rate deserves a note. The int8 dot peak of 18 Broadwell cores is, on
paper, well above 850 GMAC/s; llama.cpp reaches 850 over a whole forward and this
engine reaches 806 on one kernel. Neither is at a hardware limit that can be read
off a datasheet. The first task of the prefill work is therefore a microbenchmark
that measures the real ceiling on this box (P3), because "Nemotron prefill faster
than llama.cpp" is only possible if that ceiling is clearly above 850.

## Nemotron prefill

Per forward at pp512 (5.36 s), from the stage timers:

| stage | ms | GMAC | GMAC/s | share of idle samples in the run |
|---|---|---|---|---|
| gate + up (`matMulVecFusedGateUp_Batch`, x8 kernel) | 1,399 | 1,128 | **806** | |
| `layer_ffnDown` | 1,278 | 564 | **441** | |
| QKV (`layer_qkv`) | 733 | 197 | **269** | |
| attnO (`layer_attno`) | 511 | 132 | **258** | |
| attention core (`attentionFused`) | 314 | ~27 | — | |
| GeGLU (`layer_gelu`) | 196 | — | — | |
| PLE (`layer_ple`) | 481 | 28 | **58** | |
| post-attention norm, KV + RoPE | 180 | — | — | |
| LM head (one logit row) | 36 | 0.67 | — | |
| whole forward | 5,360 | 2,063 | **385** | 17–19% |

Reading the table:

- **The x8 kernel is already at llama.cpp's overall rate.** Gate and up run at 806
  GMAC/s; llama.cpp's entire prefill runs at about 850. No change to that kernel
  will produce a large win.
- **Three quarters of the GEMM work runs on the row-tile kernel at 260–440 GMAC/s.**
  In the perf capture that kernel is 44–45% of all samples, the x8 kernel 24%.
  `ffn_down`, QKV and attnO together are 907 GMAC, 44% of the forward's arithmetic,
  and take 2.52 s, 47% of its time. At 806 GMAC/s they would take 1.13 s.
- **The row-tile kernel is not uniform.** The same code does 441 GMAC/s on
  `ffn_down` (10240 rows) and about 260 on QKV and attnO (2048–4096 rows). The narrow
  matrices are the slower shape, as the earlier design docs found.
- **PLE costs 9% of the forward at 58 GMAC/s.** It is a per-token loop with a fresh
  vector allocation per layer.
- **Idle is 17–19%.** Worth about a sixth of the forward, not the main term.

### L1 — `ffn_down` on the x8 layout

[`ModelLoad.cpp`](../../../src/cpp/core/ModelLoad.cpp) repacks `ffnGate` and
`ffnUp` to the x8 interleaved layout and nothing else. `ffn_down` is Q6_K in the
file and is requantised to Q4_K at load (default on), which makes it the same
format and the same 10240 × 2560 shape as gate and up — but it stays on the
row-tile kernel. The ledgers record an x8 kernel for `ffn_down` only from its Q6_K
days (367 GMAC/s, limited by the 6-bit decode); no entry records the Q4_K form.

- Change: add `ffnDown` to the repack loop, behind an env switch for the A/B
  (`TINYCODER_DOWN_X8=0` restores the row-tile path).
- Cost: +619 MB of anonymous memory for the repacked copy.
- Expected: `layer_ffnDown` 1,278 → ~700 ms; forward 5.36 → 4.8 s; **pp512 ~107 tok/s**.
- Gate: `cpu_batch_parity` on the requantised matrix, `tinycoder_test`, text gate.
- Abandon if the stage does not fall below 900 ms.

### L2 — a row-tile kernel that holds more tokens per weight pass

QKV and attnO are 329 GMAC at about 260 GMAC/s. The earlier attempts to move them
to the x8 layout were measured at 16 tokens and were slower (QKV 96.8 against
80.1 ms), because that kernel loops over tokens in groups of four on the outside.
At 512 tokens the arithmetic is different: each weight pass is amortised over 128
token groups instead of 4, and the weights are read once per forward either way.
The comparison was never made at this length.

- Change: route QKV and attnO through the x8 kernel for `seqLen >= 64` only, keep
  the row-tile kernel below that.
- Expected, if the kernel holds its 806 GMAC/s at this row count: QKV 733 → 245 ms,
  attnO 511 → 164 ms; **pp512 ~130 tok/s** together with L1.
- Gate: `cpu_batch_parity` at sequence lengths 64, 128 and 512 (a tiling dimension
  that no probe reaches is a dimension that can break silently), text gate.
- Abandon if `layer_qkv` does not fall below 500 ms. The falsified list already
  holds this idea at 16 tokens; the A/B is one afternoon and settles 512.

**Measured 2026-12-24 on the i7-4790K (not adopted).**  The lever was
implemented as one gated change: add `attnQ/attnK/attnV` to the gemma4 x8 repack
under `TINYCODER_QKV_X8=1`.  Nemotron's `attn_v` is Q6_K, so `qkvShared` (which
requires all three Q4_K) is false and Q/K reach the x8 kernel through the existing
`matMulVecBatchQ4K_SIMD` x8 branch; a forward-side dispatch edit was therefore
dead code and was dropped.  Interleaved A/B, `--n-prompts 512 --n-gen 128 --reps 1`
(pp512 warm, tok/s), three sessions of three pairs each:

| session | pool | A median (range) | B median (range) |
|---|---|---|---|
| 1 | 4 thr | 27.49 (27.33–28.27) | 28.17 (28.14–28.41) |
| 2 | 4 thr | 27.49 (27.35–27.83) | 27.70 (26.84–27.72) |
| 3 | 8 thr, canonical | 26.00 (25.77–30.53) | 27.74 (26.56–28.43) |

B's median is ahead in all three sessions (+0.2 to +1.7 tok/s), but **arm A itself
spans 25.77–30.53 pp512** on this box: the effect sits inside its drift and cannot
be separated from it at this sample count.  tg128 medians: A 10.11/10.78/11.29,
B 10.70/10.70/11.07 — no direction.  Sessions 1–2 ran with `TINYCODER_NUMA` unset,
which reduces the pool to the 4 physical cores; session 3 is the canonical CPU
protocol (`TINYCODER_NUMA=off`, 8 threads), matching the published row.  The
`perf` profile already puts 69% of the forward in the same x8 kernel's
gate/up/down/attnO work, bounding what Q/K alone can win.  Text gate PASS with the
arm enabled (`nemotron bolt e4b` answers "Paris").  Reverted; the default is
unchanged.  Do not re-propose the QKV x8 repack without a profile that shows QKV
is a larger share than this, and a protocol whose noise floor is smaller than the
effect claimed.

### L3 — PLE without a per-token loop

PLE runs 42 × 512 small GEMV pairs, each with its own allocation. Batching the
second projection was tried and landed (+2 tok/s); batching the whole block was
slower three times, and a parallel version was racy. The remaining form has not
been tried: keep the per-token second projection (the batched form of the whole
block is what was falsified) but move the buffers to the forward's scratch area
and run the token loop as one parallel region with re-entrant scratch, the same
mechanism that fixed the PLE race.

- Expected: `layer_ple` 481 → ~150 ms.
- Gate: bit-identical logits (the arithmetic per token does not change), text gate.

### L4 — the int8 ceiling

If L1–L3 all land, the forward is about 3.6 s (142 tok/s) against llama.cpp's
211. That is an upper bound: the ~0.9 s now spent at barriers does not shrink
with the kernels, so the idle share rises as the GEMMs get faster and part of
the estimate is paid back. Passing llama.cpp on this model needs the big GEMMs
above 1,100 GMAC/s.
Before anyone spends a week on the inner loop:

- Add a pure-dot microbenchmark to `tools/cpu_gemm_cold_bench`: one weight tile,
  resident in cache, Q8_K activations, no memory traffic. That number is the
  ceiling every kernel on this box can reach.
- If it is below 1,100 GMAC/s, Nemotron pp512 cannot pass llama.cpp on this machine
  by GEMM efficiency, and the honest result is "1.6× faster, 0.7× of llama.cpp".
- If it is above, the register-file analysis in the 12-10 memory-architecture doc
  says where the current kernel spends its instructions.

## Nemotron decode

Per token at a 512-token context (125 ms measured, 8.0 tok/s):

| stage | ms | bytes | rate | note |
|---|---|---|---|---|
| attention core (`attentionFused`) | **32.9** | ~103 MB | 3.1 GB/s | runs on 2 threads |
| FFN (gate, up, down) | 31.0 | 1.86 GB | **60 GB/s** | at the bandwidth limit |
| LM head (Q8_0, 262,144 rows) | 23.7 | 713 MB | 30 GB/s | |
| QKV, RoPE, norms, residual | 24.3 | 225 MB | 9 GB/s | |
| attnO | 3.5 | 145 MB | 41 GB/s | |
| PLE | 2.0 | 15 MB | | |

At a 16-token context the whole token is 72 ms; the difference is the attention core
alone (about 1 ms at 16 positions, 33 ms at 512).

### L5 — attention over more than two threads

[`attentionFused`](../../../src/cpp/core/ModelPrimitives.cpp) parallelises over
`seqLen × nKVHeads`. Nemotron has 8 query heads and 2 KV heads, so at decode the
parallel range has two tasks: two threads walk the whole cache each, four query
heads per thread, while the other 34 threads wait at the barrier. That is why the
stage runs at 3 GB/s against the box's 60.

- Step 5a: parallelise over `seqLen × nHeads` (query heads) instead of KV heads.
  Each query head's loop is unchanged, so the result is bit-identical. Eight
  threads instead of two: expected 33 → ~9 ms.
- Step 5b: also split the cache into blocks at multiples of 32 (the kernel's
  existing block size), each thread keeping an online-softmax partial, combined
  after the barrier. This changes the accumulation order and is gated on the text
  gate and the logits probe, not on bit equality. Expected 9 → ~3 ms.
  **Implemented, not landed**: the sweep that was supposed to decide it never
  produced a usable pair — the box acquired an outside load mid-sweep (identical
  tg128 14.1–14.4 across a 16× range of split factors, then 0.7 tok/s at load
  17), so the change was reverted uncommitted; the A/B script that checks
  load before every run is kept in the session ledger directory for a retry
  when the box is idle.
- Together: **125 → ~95 ms per token, 8.0 → ~10.5 tok/s** before the next lever.

### L6 — the thread count is a per-phase property

Measured tg128 on the rebuilt binary: 8.06 / 8.21 / 8.38 / **8.59** tok/s at
36 / 32 / 28 / 24 threads for Nemotron, and 24.24 / 21.64 / 22.08 / 20.37 for
GigaChat. Prefill wants 36 for both. The earlier ledger reached the same conclusion
for Nemotron and recorded that a per-region worker cap alone was neutral; the
thread count that a region runs with was not the knob that was tried.

- Change: give the decode forward (`seqLen == 1`) its own thread count, chosen per
  architecture, with 36 for every prefill. The sweep must be repeated per model
  before the default is set; GigaChat's answer is the opposite of Nemotron's.
- Expected: +6.6% on Nemotron tg128 on its own; it compounds with L5 because the
  attention core stops being the limit.
- Gate: both decode rows re-measured, three runs each, with spread.

### L7 — the LM head at bandwidth

713 MB in 23.7 ms is 30 GB/s, the rate the box delivers at 36 threads under the
default policy. Requantising the table below Q8_0 failed the text gate and stays
rejected. The remaining lever is the access pattern and the thread count: one row
per task over 262,144 rows, 2,720 bytes each, is a latency-bound queue.

- Change: contiguous slabs of rows per worker, on the decode thread count.
- Expected: 24 → ~14 ms at 50 GB/s.

### Where Nemotron decode lands

FFN 31 (bandwidth) + attention 3 + QKV and attnO 8 + LM head 14 + PLE and rest 6
≈ 62 ms is the floor this hardware gives. L5–L7 together target 80–85 ms
(**12–12.5 tok/s against llama.cpp's 11.5–11.9**). It is a narrow margin and it
depends on L5b landing; if only L5a lands the result is about 11 tok/s, level with
llama.cpp.

### A correctness question found on the way — resolved and shipped (`5604548`)

[`attentionFused`](../../../src/cpp/core/ModelPrimitives.cpp) bounds its loop by
the causal position only. Nemotron's sliding-window layers have a 512-token window,
and the kernel ignored `layerIdx`. Up to 512 tokens that makes no difference; past
it, the SWA layers attend further back than the reference does. The tg128
benchmark reaches 640 positions.

It was real, and it is fixed. The checkpoint declares
`gemma4.attention.sliding_window = 512` with a per-layer
`sliding_window_pattern` (32 of 42 blocks SWA, period 5); SWA layers now bound
the cache walk to the last 512 positions (`TINYCODER_SWA=0` restores the old
behaviour for an A/B). Gates on Nemotron: batch parity, 124 unit tests, the
logits probe and FullQuestions all green; the tg128/tg1 A/B against the previous
commit is 8.66-10.01 -> 9.93-10.58 and 11.21-13.50 -> 13.97-15.24 tok/s over five
interleaved pairs, and a same-binary no-op A/B confirms the bound costs nothing
at or below the window. One caveat recorded in the ledger: the `tools/ctx_probe`
needle retrieval fails at every distance on this checkpoint with the bound both
on and off, so the probe is not a valid gate for this model — FullQuestions is.

## GigaChat prefill

Per forward at pp512 (7.91 s):

| region | ms | GMAC | GMAC/s | perf share |
|---|---|---|---|---|
| per-token loop (`ds_token`, 26 layers × 512 tokens) | 4,372 | | | |
| of which MLA scores + softmax + value | 1,078 | ~125 | 116 | `mlaScores` 4.5%, `scaledAdd` 4.5% |
| of which `v_b` projection (`ds_vb`) | 1,118 | 42 | **38** | grouped kernel 3% |
| of which attnO, norms, router | ~1,720 | 125 | ≤73 | |
| batched QKV (`ds_qkv_batch`) | 1,239 | 137 | **110** | |
| expert FFN | 459 | | | Q6_K kernel 25–28% |
| **idle (spin at barriers)** | | | | **50–53% of all samples** |

In every time bin of the forward, half or more of the samples sit in the pool's
wait loop. The cause is the loop's shape: each of the 13,312 token-layer
iterations opens four or five parallel regions, each a few tens of microseconds
long — around 60,000 barriers per forward. `v_b` is the clearest case: 42 GMAC of
work takes 1.1 s because it is 13,312 separate single-token GEMVs of about 84 µs.

The earlier work batched `v_b` over the prompt three times and each attempt was
slower (ledger rounds 13, 27). Those were measured at 16 tokens with the grouped
GEMV, where a batched pass gains nothing and the copy of `vLat` costs a pass. At
512 tokens a weight-stationary GEMM reads each weight once per forward, and the
earlier docs name the deferred form as the unattempted "Design A". This is that
design.

### L8 — three passes per layer instead of a per-token loop

For `seqLen > 1`, replace the per-token loop with three passes over the prompt. The
single-token path (decode) is untouched, which keeps the GigaChat decode row.

1. **Keys and absorbed queries for all tokens.** Already batched (`batchKB`,
   `batchProj`); unchanged.
2. **Scores, softmax and the weighted value for all tokens.** One region per layer
   over `(token, head)` pairs: 512 × 32 = 16,384 tasks instead of 512 regions of 32
   tasks. Per head the arithmetic is the existing `attnHead` body, so each token's
   result is bit-identical to the current one.
3. **`v_b` and attnO as weight-stationary GEMMs over the 512 tokens.** `vLatAll`
   becomes a `[token][head × lora]` matrix and each projection is one batched
   GEMM, not a grouped set of GEMVs.

Expected per forward: the loop's 4.37 s becomes about 1.9 s (scores 1.0, `v_b` 0.1,
attnO 0.6, norms and router 0.2); **pp512 64.7 → ~95 tok/s**.

Gate order, from the earlier shared-expert work: a numeric check of the batched
kernel against the per-token one first (`quantizedMatMulVecBatchSIMD` against
`quantizedMatMulVecRaw`, expecting `maxAbsDiff = 0`); the routed-expert sum must
keep its order (`((shared + r1) + r2) + …` per token); then `tinycoder_test`, the
logits probe on a chat-length prompt, and `./scripts/text_gate.sh gigachat`.
The second and third passes change the accumulation order of `v_b` and attnO, so
the gate is the text gate and the token id, not bit equality.

Abandon if idle does not fall below 25% of samples after pass 2; that would mean
the barriers were not the cost and the design is wrong about the cause.

### L9 — the batched QKV projection at 110 GMAC/s

`attn_q` and `kv_a` over the prompt take 1.24 s for 137 GMAC on the Q6_K batch
kernel. Pre-expanding Q6_K to int8 or F16 was measured slower before, in the
decode path, where the expanded copy is read from DRAM every token. At pp512 the
copy is read once per forward, so the expansion cost is paid in bytes once and
repaid in rate over 512 tokens.

- Change: for `seqLen >= 64`, project `attn_q` from a load-time int8 copy with the
  Q8_K batch kernel; keep the native Q6_K path below that and at decode.
- Cost: about +10 MB of resident memory.
- Expected: 1.24 → ~0.35 s at 400 GMAC/s; **together with L8, pp512 ~110 tok/s**.
- Gate: `cpu_batch_parity`, text gate. Abandon if `ds_qkv_batch` stays above 0.8 s.

### Where GigaChat prefill lands

With both levers the forward is about 4.4–4.6 s, **112–116 tok/s against
llama.cpp's 116–128**: parity, with the margin coming from L9. Two further items
are not costed because they were not measured at this length: the expert FFN
(0.46 s) and the scores pass, which is F16-rounded float work at 116 GMAC/s and
could move to int8 once it is a GEMM-shaped pass.

## GigaChat decode

Already 1.15–1.5× ahead of llama.cpp. Per token at a 512-token context the
per-token loop is 35.7 of 42 ms: expert FFN 15, scores 10, LM head 2.7. No change
is planned here. The decode path shares code with L8 (the `attnHead` body), so
the GigaChat tg128 row is a regression gate for L8 rather than a target.

## Order of work

| step | lever | model, metric | expected tok/s (now → target) | llama.cpp |
|---|---|---|---|---|
| P0 | Re-measure the published Nemotron rows on a relinked binary; build core and tools in one command | both | — | — |
| P0 | Verify the SWA window above 512 positions with `ctx_probe` | Nemotron | correctness | — |
| P1 | L5a: attention over query heads | Nemotron tg128 | 8.0 → ~9.4 | 11.7 |
| P1 | L6: decode thread count per model | Nemotron tg128 | ×1.07 | |
| P1 | L1: `ffn_down` x8 | Nemotron pp512 | 94.5 → ~107 | 211 |
| P2 | L8: three-pass token loop | GigaChat pp512 | 64.7 → ~95 | 116–128 |
| P2 | L5b: cache split with partial softmax | Nemotron tg128 | → ~10.5 | |
| P3 | L2: QKV and attnO on x8 at long sequence lengths | Nemotron pp512 | → ~118 | |
| P3 | L7: LM head slabs; L9: batched QKV | Nemotron tg128, GigaChat pp512 | | |
| P3 | L3: PLE scratch; L4: int8 ceiling microbenchmark | Nemotron pp512 | → ~142 (upper bound) | |
| P4 | Publish the rows that beat llama.cpp, with the spread | | | |

Each step is one commit, measured on its own against the previous, with the
interleaved script and three pairs. A step that does not reach its gate is recorded
in the ledger with its measurement and reverted.

## What success looks like

- **GigaChat**: decode stays ahead; prefill reaches parity with llama.cpp at pp512
  and pp16 (it is 1.06× behind at pp16 today, and L8 applies there too).
- **Nemotron decode**: ahead of llama.cpp at a 512-token context, 12 tok/s against
  11.7, dependent on L5b.
- **Nemotron prefill**: 1.4–1.5× faster than today (94 → up to ~142 tok/s). Whether it
  passes llama.cpp is decided by the int8 ceiling measurement in L4, not by effort;
  this document does not claim a number that depends on an unmeasured ceiling.

## Rejected without a new mechanism

Each of these is in an earlier ledger with its measurement and is not re-proposed
except where stated: x8 repack for QKV and attnO at 16 tokens (L2 re-tests it at
512 only), copy-based and union-region QKV fusion, `BATCH_SIZE` sweeps, int8 and F16
pre-expansion in the decode path (L9 re-tests it for prefill only), the tile-resident
GEMM plan, `TINYCODER_NUMA=auto` and thread affinity, batched whole-block PLE,
one parallel region over all experts, `v_b` token batching at 16 tokens with the
grouped GEMV, grouped decode experts without an AVX2 Q6_K row dot, LM-head requant
below Q8_0, dynamic dispatch, software prefetch, layer-ahead prefetch.

Also probed this session, each without an effect on the number: spin budget, malloc
trimming, THP disabled, NUMA binding and interleaving, LM-head Q8_K, and the
thread count for prefill. **Those probes ran on the stale binary**, whose forward
still contained the 1.9 s softcap loop, so they are weak evidence: re-run any of
them on the relinked binary before relying on its result.

## Gates for every lever

```bash
cmake --build build-cpu --target tinycoder_core tinycoder_bench tinycoder_test cpu_batch_parity -j 20 \
  || { echo BUILD FAILED; exit 1; }
./build-cpu/unit_tests/cpu_batch_parity
./build-cpu/unit_tests/tinycoder_test
TINYCODER_MODEL_PATH=<gigachat q6_K> ./build-cpu/unit_tests/tinycoder_test --gtest_filter='FullQuestions*'
TINYCODER_MODEL_PATH=<nemotron Q4_K_M> ./build-cpu/unit_tests/tinycoder_test --gtest_filter='FullQuestions*'
# The text gate matches its argument as a substring of "path|answer|label|env".
# "gigachat" alone would also run the q4_K row and "nemotron" the GPU row, so
# name the CPU rows exactly.
./scripts/text_gate.sh 'gigachat q6_K'
./scripts/text_gate.sh 'nemotron bolt e4b'
scripts/cpu_ab_bench.sh -m <model.gguf> -p 512 -n 128 -t 36 -r 3
```

The benchmark row is accepted only if every row the change can touch is faster
than or equal to the number already in
[`BENCHMARKS-2X-XEON-E5-2686-V4.md`](../../../benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md),
and the GigaChat tg128 row is in that set for every prefill lever.

## Results on the i7-4790K (pp16 / tg1)

Interleaved windows (`scripts/cpu_ab_bench.sh -p 16 -n 1 -t 8 -r 3`) put the CPU
rows for `q6_K`, `q4_K_M` and Nemotron above llama.cpp in both columns; numbers
are in [`benchmarks/cpu/BENCHMARKS-I7-4790K.md`](../../../benchmarks/cpu/BENCHMARKS-I7-4790K.md).

What moved the numbers, each measured on its own:

- **Batched activation reuse in the grouped kernels** — the per-row loops re-read
  the prompt activations from L2/L3 on every row (32 KB per head at 16 tokens),
  capping the Q5_0/Q8_0 batch dots at ~35-75 GMAC/s. Decoding 4 rows of a group
  and reusing each activation vector across them took Q5_0 batch from
  0.886 -> 0.376 ms per layer (kb geometry) and the Q8_0 kernel to the same
  shape. The Q5_0 decode path (one token) is dominated by the nibble/high-bit
  expansion; its per-token geometry is now blocked 4 rows per task.
- **Q5_0 `attn_k_b` transcoded to Q8_0 at load (lossless)** — same fp16 scale and
  the centered 5-bit weights as signed bytes. Q4_K_M decode kb went 4.82 ->
  2.86 ms/token, and the q6_K checkpoint already used Q8_0; its scalar Q8_0
  quantiser was replaced by the AVX2 version in both grouped paths.
- **Q4_K grouped multi-token dot in the integer domain** — sub-block scales via
  `madd_epi16(prod, broadcast(scv))`, the min term folded through
  `madd_epi16(bsums, duplicated mv)`, two float converts per token-block instead
  of eight. Realistic expert projection 2.2 -> 1.85 ms; `v_b` grouped batch
  0.75 -> 0.66 ms; the 6-bit scale/min decode is now packed-word arithmetic
  instead of eight scalar branches (m=1 rows alone: 4.03 -> 3.40 ms for 64
  experts, 20.8 GB/s against 23.7 GB/s streaming peak).
- **MLA fp16 rounding vectorised with F16C truncation** — the v_b output and KV
  cache loops were scalar `floatToHalf`/`halfToFloat` (2.5M conversions per
  prefill). `_mm256_cvtps_ph` with `FROUND_TO_ZERO` matches the scalar
  truncating decode bit-for-bit; the overflow lane falls back to the scalar
  function. `q4_K_M` pp16 271 -> 245 ms.
- **`quantizeQ8K` first-max and bsums vectorised** — the scalar 256-element
  first-max scan and 8 scalar int16 adds per 8 elements sat on every grouped
  expert call.
- **Decode scratch hoisted out of the layer loop; decode experts as one grouped
  dispatch; diagnostic accumulators gated on verbose** — the decode path
  re-allocated and zeroed ~2.5 MB of scratch per token and ran 12 separate
  expert GEMV launches per layer.
- **Small-SMT decode cap** — `decodeThreadCount` now returns the physical core
  count when the pool is a small SMT pool (4 on this i7, measured faster than 8
  at tg1). Long-context decode is the exception: see the regression check below;
  GigaChat now caps only `kvCache_.pos < 128`.

Falsified and reverted:

- Round-to-nearest F16C rounding for the MLA cache/v_b output flipped the q6_K
  text gate; the scalar truncation semantics must be kept (the truncating F16C
  helper reproduces them exactly).
- A 2-row x 2-token version of the Q5_0 batch kernel (0.93 vs 0.53 ms) lost
  because four FMA chains cannot hide the 5-cycle latency; eight chains are the
  minimum and the 4x2 blocking keeps them.
- A first integer-domain Q4_K kernel with scalar scale extraction was 5-10%
  slower than the float form; only after the packed-word scale/min decode did it
  win.
- Requesting 8 decode threads on this SMT box is slower than 4 (19.4 vs 20.5
  tok/s `q4_K_M` tg1), matching the existing cap result.
- `attn_k_b` kept in Q5_0 with an expanded int8 cache would be 1.55x bytes; the
  Q8_0 transcode (same 544 B/row) has the same memory floor without a new format.

## Long-prompt regression check (reporter report of 2026-12-21)

The reporter measured GigaChat `q6_K` tg128 at 9.9 tok/s on ad4c727 against
11.5 on 12-11 and asked for a look between `75e3363` and `ad4c727`. Bisect on
this i7-4790K with the canonical protocol (`--n-prompts 512 --n-gen 128
--threads 8`, `TINYCODER_GPU=0 TINYCODER_NUMA=off`, one run per build; the
within-build spread is small next to the movement):

| commit | date | pp512 | tg128 |
|---|---|---|---|
| 75e3363 | 12-11 | 24.0 | 10.22 |
| d9a7608 (two commits before 7d25f6c) | 12-19 | 24.9 | 10.82 |
| 7d25f6c | 12-21 | 34.4 | 11.64 |
| ad4c727 | 12-21 | 34.9 | 11.54 |

There is no regression on this box: ad4c727 is 13% faster at tg128 than
75e3363 and 6% faster than d9a7608. The one change inside 7d25f6c that costs
tg128 is the small-SMT decode cap. On ad4c727, forced
`TINYCODER_DECODE_THREADS=8` measured 11.93 / 12.07 / 12.01 against 11.80 /
11.49 / 11.59 default for q6_K, and 14.20 / 14.10 against 13.68 / 13.66 for
q4_K_M. The same cap wins tg1 (q6_K 16.09 / 16.27 against 14.43 / 15.79 /
14.69 at 8 threads; q4_K_M 20.53 against 20.00). So the cap now applies only
to short-context decode (`kvCache_.pos < 128`) in `ModelForwardDeepseek2.cpp`;
the 36-thread Xeon sweep kept the full pool.  The cap was later re-measured in
the long-prompt optimization pass below: after the grouped multi-row kernels
landed, four threads also won at a 512-token context, so the cap now applies to
all decode on small pools (`<=16` threads).  After the short-context change
tg128 was 12.45 on q6_K while tg1 stayed 16.25. The reporter's 9.9 could not be
reproduced here and may include the VM's thread topology or memory pressure;
their script and log were requested.

Long-prompt content is now gated too: `LongPromptQuestionTest.AnswersLongPrompt`
asks the factual question at the end of a >=45-token chat prompt, and
`scripts/text_gate.sh` runs it together with the short `FullQuestions` question.
The i7 page gained the pp512 / tg128 rows measured with the same interleaved
script; at that point llama.cpp was ahead on both GigaChat long-prompt rows,
while Nemotron's default tg128 advantage is the speculative decoder.  The
long-prompt optimization pass below closes the GigaChat rows.

## Long-prompt optimization pass (2026-12-22)

The reporter asked for the long-prompt gap to be closed before their script and
log were requested.  Work on GigaChat's CPU path (the only long-prompt rows on
the i7 page that were behind llama.cpp) produced these levers, each checked on
the gates:

- **Prefill batch kernels**: `matMulVecBatchQ6K_Q8K_AVX2` and the Q4_K batch path
  now use weight-stationary block-outer loops with eight-row setups and shared
  activation loads for `seqLen > 1`; the grouped Q4_K/Q6_K kernels use four-row
  helpers so one activation sub-block serves four rows.  Together these moved
  GigaChat `q6_K` pp512 from 33 to about 49-54 tok/s and `q4_K_M` pp512 from
  39.6 to about 54 tok/s in the canonical protocol (`--n-prompts 512
  --n-gen 128 --threads 8`, `TINYCODER_GPU=0 TINYCODER_NUMA=off`,
  `TINYCODER_SPEC=0`).
- **MLA attention**: vector softmax (`mlaSoftmaxWeightsSIMD`) and four-head
  score/weighted-sum kernels share one cached KV row across four heads.  The KV
  cache is now stored as real f16 (half the bytes) with round-to-nearest-even,
  matching llama.cpp's f16 cache; decode `ds_scores` at 512 tokens fell from
  about 9.1 to 7.2 ms/token.  The truncating f16 conversion that had been used
  for the q4_K_M cache made the sampled keyword gate produce a non-answer
  ("Alpha Code: ANSWER: f"); nearest-even matches the reference rounding and
  restores `"Alpha Answer: Paris"`.
- **Decode thread cap**: on a small SMT pool (`<=16` threads) decode now always
  runs at the physical-core count, not only at `kvCache_.pos < 128`.  On the
  8-thread i7 with the current kernels, 64-token interleaved runs give q4_K_M
  18.0 against 17.2 tok/s and q6_K 14.35 against 13.87 (four threads against
  eight).

### What llama.cpp does, and the x8 Q4_K GEMV rejected on this box

llama.cpp splits the output rows of `src0` across its threads and calls
`ggml_gemv_q4_K_8x8_q8_K` on a row range per thread.  It repacks every eligible
Q4_K tensor, experts included (llama-bench RSS on GigaChat q4_K_M is 11.2 GB
against 8.6 GB here; the repacked buffers duplicate the mmap).  Porting the AVX2
gemv and calling it for `seqLen == 1` first regressed q4_K_M decode (16.4 to
11.3 tok/s) because the entire matrix ran serially in one call.  Splitting it
over row chunks fixed the regression, but the ported x8 gemv still lost to the
existing row-contiguous `seqLen == 1` Q4_K kernel on this box: 18.32 against
18.78 tok/s, and 17.94 against 18.56 with the order reversed (pp512 unchanged).
The row-contiguous kernel also keeps the q4_K_M keyword gate green; the x8
accumulation order flipped its sampled output.  The port was removed.  The x8
prefill GEMM for `seqLen >= 16` remains, which is where the 8x8 layout wins.

### Keeping the short-prompt rows

The new batch kernels initially cost the pp16 rows: the eight-row Q6_K tile
measures 56.0 against 59.0 tok/s for the old row-streaming order at 16 tokens,
and the four-row expert helper loses when a routed expert owns only one to four
tokens (q4_K_M pp16 62.6 against 65.8).  Both kernels therefore keep the fast
order for short inputs: Q6_K runs the row-outer loop when `seqLen < 32`, and
`matMulVecExpertGrouped_SIMD` uses the four-row helper only for experts with
`m >= 8` tokens.  Re-measured in a quiet window, q6_K pp16 is 58.5-58.7 (tg1
16.34-16.43) and q4_K_M pp16 65.1-65.9 (tg1 20.5-20.9), against the published
58.2/16.27 and 65.1/20.49; Nemotron's short rows measured 36.6 pp16 / 7.15 tg1.

### Final long-prompt rows (i7-4790K, same-window three-round medians)

| checkpoint | metric | TinyCoder | llama.cpp | round ranges (TinyCoder / llama.cpp) |
|---|---|---|---|---|
| GigaChat q6_K | pp512 | 49.1 | 34.80 | 45.9-49.3 / 34.19-36.63 |
| GigaChat q6_K | tg128 | 14.63 | 13.95 | 14.43-14.72 / 13.79-14.74 |
| GigaChat q4_K_M | pp512 | 54.0 | 43.88 | 49.4-54.4 / 43.20-44.93 |
| GigaChat q4_K_M | tg128 | 18.28 | 17.12 | 17.92-18.50 / 17.07-18.75 |
| Nemotron Q4_K_M | pp512 | 26.9 | 25.15 | 25.5-27.6 / 24.93-25.34 |
| Nemotron Q4_K_M | tg128 (default) | 11.07 | 6.40 | 9.56-11.34 / 6.36-6.42 |
| Nemotron Q4_K_M | tg128 (`TINYCODER_SPEC=0`) | 6.13 | 6.40 | 6.13-6.13 / 6.36-6.42 |

The GigaChat tg128 ranges overlap llama.cpp on both checkpoints, so the medians,
not every pair, favour TinyCoder; the prefill win is outside the spread on both.
Nemotron's default tg128 uses the gemma4 speculative decoder, so the
`TINYCODER_SPEC=0` row is the like-for-like comparison and remains slightly
behind llama.cpp, as before.  The text gates
were re-run on the same tree and checkpoint: short `FullQuestions` and the
>=45-token `LongPromptQuestionTest` both answer `"Paris"` on `gigachat q6_K`,
`gigachat q4_K_M` and `nemotron bolt e4b`.  The full CPU suite reports 160 tests,
147 passed, 0 failed (13 skipped: CUDA/model fixtures), and
`cpu_batch_parity` prints `ALL CPU BATCH PARITY CHECKS PASSED` on both GigaChat
checkpoints with `--seqlen 1,8,16,64`.
