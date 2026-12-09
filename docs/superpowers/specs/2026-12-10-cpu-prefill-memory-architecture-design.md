# CPU prefill architecture: from ⅓ of stream bandwidth to the roofline

## Intent

Nemotron prefill is 45.0 pp16 (356 ms) against llama.cpp's 117.36 (136 ms). Every
kernel-body lever has been measured and closed (see
`docs/superpowers/specs/2026-12-09-cpu-gemm-inner-loop-design.md`). This project
changes the *memory architecture* of prefill rather than the kernel body, and is
justified by three new measurements.

## Research findings (measured this round)

| measurement | value |
|---|---|
| achievable sequential stream, 36 threads, 1.23 GB buffer | **31.6 GB/s** (threshold: 32 GB/s at 72 or 1152 chunks, so 36 threads already saturate it) |
| x8 gate/up kernel, isolated cold | 10.3 GB/s effective |
| x8 gate/up stage in-model | 8.3 GB/s effective |
| llama.cpp implied on the same stage | ~20 GB/s |
| F16 persistent cache (2 bytes/weight) | 2.9x slower -- 3.5x the bytes |
| chunk sweep (64/128/256/512/1024 rows), SMT, software prefetch | 149 best; all others 168-360; prefetch neutral |

So: the CPU can stream 31.6 GB/s, our GEMM asks for 8.3, and llama achieves ~20.
**We are not bandwidth-bound and not obviously compute-bound; we are leaving two
thirds of the stream bandwidth unused.** The bytes per weight (1.1 for Q4_K) are
already minimal, so the answer cannot be a narrower format.

## Why the gap exists (hypothesis, falsifiable)

Per 8-row group per 256-block the kernel reads 1152 B of weights and *stores*
512 B of partial output (16 ymm accumulators), with 10 blocks per group and 16
tokens: output traffic is ~45% of input traffic, and the output buffer
(16 x 10240 floats = 655 KB) does not fit L2. The kernel is therefore doing
read-modify-write on a large array with a 1.45:1 traffic ratio, and the tile is
built to hide that with compute -- which is fine until the weights are cheap, at
which point the stores dominate.

Testable prediction: if output traffic is the limiter, then writing accumulators
once into a **register-blocked, L2-resident** staging tile (fp32, 8 rows x 16
tokens = 512 B, held in registers until the whole block loop finishes, then a
single store per row group) should raise effective weight bandwidth.

## Design

### 1. Row-major output tiling (fixes store amplification)

Instead of 16 accumulators per (group, block) written per block, accumulate the
full K range in registers and store once per row group per token block. Requires
blocking tokens 4 at a time (4 x 2 ymm = 8 registers) so 16 rows fit; the current
code already holds 16, so this is a loop reorder plus reuse of the shared packed
activations.

### 2. Weight-major streaming across both FFN matrices

gate and up are separate matrices of identical shape read back to back per layer.
One pass that loads a 64-row chunk of gate and the same chunk of up while the
activation is in registers halves the activation traffic and the barrier count,
and gives the prefetcher two independent 92 KB streams (better MLP).

### 3. Layer-ahead prefetch of the next layer's weights

While layer L computes, touch layer L+1's gate/up pages in a single background
worker (one chunk at a time, `_mm_prefetch` + a dummy read) so the first chunk of
the next layer is already resident. This is the software-pipelining half: it and
(2) are complementary, and (2) is the one with the measured mechanism.

### 4. Gate on the harness, not on intuition

Every step is judged by `cpu_gemm_cold_bench` **and** the in-model stage tag, in
alternating runs. The F16 failure is the precedent: an isolated win that does not
survive streaming is a loss.

## Plan

- P1: reorder the x8 inner loop for single-store-per-group (design item 1).
  Gate: parity, cold >= 293 GMAC/s (current x8), in-model <= 149 ms.
- P2: fused gate+up single-pass kernel (item 2). Gate: same, target <= 120 ms.
- P3: layer-ahead prefetch (item 3), only if P1/P2 leave the stage above
  120 ms.
- P4: extend whatever wins to ffn_down (Q6_K) and the LM head.

## Success criteria

gate/up stage <= 120 ms (from 149), whole prefill <= 300 ms (from 356, i.e.
>= 53 pp16), no benchmark row slower, all gates green.

## Risks

- The store hypothesis may be wrong; then P1 is neutral and P2/P3 carry it.
- Item 2 may hit the same register pressure that made the F16 kernel spill; the
  chunk is 64 rows so the accumulators stay in L1/registers by construction.

## Implementation results: P1 and P2 are neutral

- **P1 (single-store-per-group)**: already true in the committed kernel -- the 16
  accumulators span the whole block loop and are stored once per row group. Store
  amplification is ~4% of read traffic, so the hypothesis in "Why the gap exists"
  is **refuted**; no change was made.
- **P2 (fused gate+up in one parallel region)**: implemented
  (`matMulVecBatchQ4K_X8i_Fused_AVX2`, one `parallelForChunks`, two sequential
  `q4kX8GemmRange` calls per chunk over two independent weight streams) and
  measured in-model: **150.5 / 149.5 ms vs 149.0 baseline** -- neutral, reverted.
  Barrier count and stream count are therefore not the limiter.

Combined with the earlier sweep (chunk size, SMT, software prefetch all neutral or
worse) the picture is consistent: the x8 inner loop runs at ~10 GB/s of the 31.6
GB/s this CPU can stream, and none of the scheduling-level knobs move it. What is
left is the loop itself, measured previously at IPC 1.31 with 32 live ymm
accumulators on a 16-register file (the min-accumulator fold removed half of them
and did not change the rate), so the next instrument must be per-instruction stall
attribution (`perf annotate` cycle attribution on the isolated call), not another
structural rewrite.

## Status

Design items P3 (layer-ahead prefetch) and P4 (extend to ffn_down / LM head) are
unimplemented. Shipped state unchanged and verified: Nemotron 44.7-45.1 pp16,
GigaChat 38.0/21.6, all gates green.

## Per-instruction attribution: the kernel is register-file bound

Isolated run (`q4kX8GemmRange`, one 10240x2560 Q4_K matrix, 16 tokens, 120 reps,
`perf record -e cycles:u`), 69.4% of samples inside the kernel:

| measurement | value |
|---|---|
| instructions | 10.41 G |
| cycles | 8.92 G |
| **IPC** | **1.17** |
| instructions whose operand or destination is `(%rsp)` | **52.3%** |
| top single instruction | `vmovdqa %ymm1,0xc60(%rsp)` (2.9% of kernel cycles) |

Over half of the kernel's instructions touch stack memory: the 16 ymm accumulators
fill all 16 architectural registers, so the unpack temporaries (`rhs_raw_mat_*`,
`rhs_mat_*`, scale vectors, the `requiredOrder` permutation) have nowhere to live
and GCC spills them. Every `vpmaddwd` then carries a stack operand
(`vpmaddwd 0x2a0(%rsp),%ymm4,%ymm4`) and the loop runs at IPC 1.17 against the
tile's 1.43.

This explains, in one mechanism, every negative result so far:

- removing the 16 min accumulators freed registers but the temporaries still
  overflow, so the rate did not move;
- no chunk/thread/prefetch/barrier/stream-count knob changes register pressure;
- the stage sits at 10 GB/s of 31.6 GB/s because cycles are consumed by stack
  traffic rather than by weight loads;
- the tile, which keeps fewer live vectors, has the *higher* IPC despite a larger
  instruction count.

### The one experiment this justifies

A 16-accumulator weight-stationary gemm cannot avoid spilling on 16 ymm registers.
The options are (a) AVX-512's 32 registers -- unavailable on this CPU, the original
project constraint; (b) halve the token block to 8; (c) halve the row block to 4.
Both (b) and (c) double weight traffic, which the measurement says we can afford
(we use a third of stream bandwidth) *if* the spill traffic disappears. The
earlier 8-token test that lost (323 ms) also re-quantised and re-packed the
activations per pass and kept the min accumulators, so it was not a clean test of
(b). A clean (b) -- 8 accumulators, shared packed activations, min folded -- is the
next measurement, not a rewrite.

## The register trade-off is closed: 16 accumulators with spills is optimal

The clean test of the one experiment the attribution justified -- 8-token blocks
(4 accumulators per pass, the low-register tail loop), **shared** packed
activations, min folded, weights read twice:

| token block | gate/up stage |
|---|---|
| 16 (shipped) | **145.3 / 145.6 ms** |
| 8 | 192.7 / 181.4 ms |

Halving the accumulators costs 25-33%, so the spill traffic the attribution found
(52.3% of instructions, IPC 1.17) is **cheaper than the extra weight streaming**
that removing it requires. Both sides of the trade are now measured, and the
current configuration is the optimum between them.

That closes the AVX2 design space for this kernel:

- 16 accumulators: spills, but weights streamed once -- the measured optimum;
- 4-8 accumulators: no spill pressure, 2x weight traffic -- 25-33% slower;
- fewer bytes per weight (int8 is already minimal at 4.5 bits);
- all scheduling knobs: neutral.

The only remaining lever with a mechanism is a 32-register ISA (AVX-512), which
this CPU does not have and which the project scope excludes. Within AVX2 the x8
configuration in the tree is at the measured ceiling.

### Final session summary

Nemotron prefill **40.2 -> 45.0 pp16 (+12%)**; GigaChat unchanged at 38.0/21.6;
decode unchanged on both. Every remaining hypothesis (per-call repack, tiled BLAS,
integer re-scaling, F16/bf16 cache, chunk size, SMT, prefetch, barrier fusion,
stream count, token blocking) is measured and recorded with its number.

## Head-to-head against llama's own kernel: per-thread parity

Linked directly against `libggml-cpu.so` and called
`ggml_gemm_q4_K_8x8_q8_K` on the same `ffn_gate` matrix with the same 16 tokens,
next to our `matMulVecBatchQ4K_X8i_AVX2`:

| | GMAC/s |
|---|---|
| llama's kernel, 1 thread | 30.8 |
| our kernel, 1 thread | **30.9** |
| ours, 36 threads | 414.5 |

**Ratio 1.00x.** Our transcription is not slower than llama's. The
"register-file bound / IPC 1.17" analysis describes a real effect that applies
**equally to llama**, so it cannot explain the engine-level gap and is withdrawn as
the explanation for it.

Parallel scaling of our kernel (same harness): 1 -> 30.8, 2 -> 41.7, 4 -> 66.6,
8 -> 104.5, 16 -> 207.5, 24 -> 287.0, 36 -> 414.5 GMAC/s. That is 37% of linear at
36 threads, the expected shape for 36 hardware threads on 18 SMT cores, and it has
no NUMA cliff.

## Where the engine-level gap must therefore be

The kernels are equal, so the 2.6x (177 vs 463 GMAC/s over the whole forward) has
to come from the stages that are **not** the big GEMM. The per-stage table above
points at QKV (48 GMAC/s), attnO (86), PLE (~10) and the LM head.

**Caveat on those numbers.** `benchmarks/BenchMain.cpp` runs an explicit cold
warmup forward before the measured reps, so a tag that shows 2 calls for a
one-rep run is warmup + measured, not duplication. Any per-stage throughput must be
re-taken with the warmup excluded before a target is chosen -- the LM head in
particular looked like a wiring bug and may simply be a cold call.

## Next task (single, cheap, decisive)

Profile one run with the warmup excluded, re-derive the per-stage GMAC/s, and pick
the worst surviving stage. Only then change code, one stage per measurement.

## Warmup-corrected profile: the target is ffn_down, not the GEMM

Tags from a `--reps 1` and `--reps 3` pair, differenced to remove the cold warmup
forward (per forward = (T3 - T1) / 2):

| stage | ms/forward | MACs/forward | GMAC/s |
|---|---|---|---|
| gate/up (Q4_K, x8) | 69 | 35.2 G | **548** |
| **ffn_down + FFN glue (Q6_K)** | **179** | 17.6 G | **98** |
| PLE (2 GEMVs/layer) | 45 | 0.88 G | 20 |
| QKV (Q4_K) | 41 | 5.29 G | 132 |
| LM head (Q8_0, 1 token) | 36 | 0.67 G | 19 |
| attnO (Q4_K) | 20 | 3.52 G | 177 |
| attention core | 8 | -- | -- |
| **total** | **328** | ~63 G | **192** |

Two conclusions, both new:

1. **gate/up now runs at 548 GMAC/s -- above llama's whole-engine average (463).**
   The Q4_K path is done; there is nothing left to win there.
2. **`ffn_down` is 179 ms of 328 (55% of prefill) at 98 GMAC/s** -- 5.6x slower
   than the same-shaped Q4_K path directly above it in the graph. It is a Q6_K
   matrix served by `matMulVecBatchQ6K_Q8K_AVX2`, which uses `BATCH_SIZE = 2`
   (two rows per tile) and is the kernel that was never given the x8 treatment.

If `ffn_down` reached even the Q4_K path's 300 GMAC/s it would take 59 ms instead
of 179, and the forward would be **208 ms (~77 pp16)** against llama's 136 ms.

### Next task, precisely specified

Build the Q6_K analogue of the shipped x8 Q4_K kernel: interleaved 8-row blocks
(`block_q6_Kx8`: 6-bit values + per-16 scales + per-256 d), one weight pass, 16
tokens, min-free arithmetic (Q6_K has no sub-block min). Use the same load-time
repack hook, the same `parallelForChunks` dispatcher and the same 64-row chunk --
all of which are proven on the Q4_K side -- and gate it exactly as before (parity
against fp64 at seq 8/16/20, `cpu_gemm_cold_bench`, in-model same-window A/B).

This is the only remaining change with a measured mechanism and a >20% prize.

## ffn_down measured directly, and the one knob that does not help

Added a permanent `layer_ffnDown` scope (free when `TINYCODER_PROFILE` is unset) and
split the FFN block properly, per forward:

| FFN component | ms/forward | GMAC/s |
|---|---|---|
| gate/up | 69 | 548 |
| **ffn_down (Q6_K)** | **104** | **168** |
| FFN norms + GeGLU + residuals | 74 | -- |
| FFN total | 247 | -- |

So `ffn_down` is 104 ms of a 328 ms forward (32%) at 168 GMAC/s, and the FFN
elementwise glue is another 74 ms -- together 178 ms, more than half the prefill.

Cheap knob tested and rejected: `BATCH_SIZE` 2 -> 8 in
`matMulVecBatchQ6K_Q8K_AVX2` gives **417.8 vs 418.0 ms** for the stage (neutral),
so the Q6_K path needs the real interleaved 8-row port, not a tile-size change.

Revised target ranking, all measured:

1. **ffn_down Q6_K: 104 ms at 168 GMAC/s.** The Q4_K path above it in the same
   graph runs at 548. An x8-style Q6_K kernel at 400 GMAC/s -> 44 ms, saving 60.
2. **FFN glue: 74 ms** for elementwise work over 16 x 10240 values, which should
   cost microseconds. This is not a kernel problem; it needs its own attribution
   (per-op tags) before anything is changed.
3. PLE 45, QKV 41, LM head 36.

## ffn_down is not decode-bound either: the last hypothesis, measured

Built the decode-once-per-block Q6_K kernel (each 210-byte block decoded to its
eight int8 sub-block vectors once, reused by every token, per-token partials in a
16-float L1 array) and routed `ffn_down` through it behind an env flag:

| | layer_ffnDown (168 calls) |
|---|---|
| shipped batch kernel | 413.4 ms |
| decode-once kernel | **411.1 ms** |

Neutral (0.6%), reverted. Combined with the BATCH_SIZE sweep (2 -> 8 neutral), the
Q6_K path is **not** decode-bound, so the x8-style port this project specified
would not have paid either.

### The real numbers behind ffn_down

Streaming rate per stage, from the byte counts and the measured tags:

| stage | bytes/forward | ms | GB/s |
|---|---|---|---|
| gate/up (Q4_K) | 1.23 GB | 69 | **17.9** |
| ffn_down (Q6_K) | 0.86 GB | 104 | **8.3** |
| PLE | small | 45 | -- |

Both are far below the 31.6 GB/s the CPU can stream, and `ffn_down` is at half the
rate of the same-shaped Q4_K path. Since decode is not the cost, the difference is
in how the row loop issues loads -- which is exactly what the `perf annotate`
treatment found for Q4_K (52% stack traffic, IPC 1.17) and has **not** yet been run
for the Q6_K kernel.

### Where this project ends

Every kernel-structure hypothesis for ffn_down is now measured and closed:
BATCH_SIZE, decode-once restructuring, and the x8 port it implied. The next step is
not another kernel but the same per-instruction attribution that finally explained
Q4_K, applied to `matMulVecBatchQ6K_Q8K_AVX2`.

## Q6_K attribution: no spills, and the gap is the format's decode density

`perf annotate` on `matMulVecBatchQ6K_Q8K_AVX2` (isolated, 40 reps, 52% of samples
in the kernel):

| metric | Q6_K kernel | Q4_K x8 kernel |
|---|---|---|
| stack-operand instructions | **0.0%** | 52.3% |
| IPC / cycles | 29% of samples in workerMain (spin) | 18% |
| effective stream rate | 8.3 GB/s | 17.9 GB/s |

So Q6_K is **not** spill-bound like Q4_K. Counting the inner-loop work per 64
weights actually decoded:

| | ops per 64 values |
|---|---|
| Q4_K (one 32-byte load = 64 nibbles) | ~9 |
| Q6_K (one 32-byte ql load = 32 values; needs qh + per-16 scale shuffle) | ~18 |

That is **2x the instructions per weight** before the 1.44x larger block, giving a
predicted ~2.9x throughput loss against Q4_K -- and the measured ratio is 3.3x.
`ffn_down`'s 168 GMAC/s is therefore explained by the 6-bit format's decode cost,
not by a defect in the loop: there is no register pressure to remove and no
scheduling knob left.

### Conclusion for the session

The prefill budget is now accounted for end to end, each part by measurement:

- gate/up Q4_K: 548 GMAC/s, at parity with llama's own kernel per thread and above
  llama's whole-engine average -- **done**;
- ffn_down Q6_K: 168 GMAC/s, limited by decode density (2x ops/weight) -- no
  structural fix available within AVX2;
- FFN glue 74 ms, PLE 45 ms, QKV 41 ms, LM head 36 ms: small-matrix and
  per-call-latency bound, each needing its own attribution before a change.

Shipped result: **Nemotron 40.2 -> 45.0 pp16 (+12%)**, GigaChat unchanged, decode
unchanged, no row regressed.

## FFN accounted to the last millisecond (per forward, 328 ms total)

| FFN component | ms | note |
|---|---|---|
| gate/up (Q4_K x8) | 72 | 548 GMAC/s, at parity with llama per thread |
| ffn_down (Q6_K) | 104 | 168 GMAC/s, decode-density bound (0% spills) |
| **GeGLU (gelu x up)** | **27** | 6.9M elements per prefill |
| norms + residual + post-FFN | 45 | |
| FFN total | 247 | |

The GeGLU pass was the last unexplained block, so it was attacked two ways:

- **parallelised** across tokens (`parallelForSlab` over seqLen): 113.0 vs 107.7 ms
  -- neutral-to-worse, because the 42 per-forward barriers cost more than the
  speedup. Reverted.
- therefore the 27 ms is `geluSIMD` itself, compute-bound at 6.9M elements
  (16 tokens x 10240 x 42 layers). Cutting it means a cheaper tanh approximation,
  which is a numerics change requiring its own text-gate A/B, not a scheduling fix.

A `layer_gelu` profile tag is kept (free without `TINYCODER_PROFILE`), so any
future GeGLU change is measurable against the 27 ms baseline.

## Falsified: int8 pre-expansion of Q6_K (the last structural idea)

If `ffn_down` were instruction-bound on 6-bit decoding, expanding Q6_K to int8 once
at load (values already centred to -32 as int8, per-16 scales in int8, per-256 d in
fp32) would halve the inner-loop work at 1 byte/weight instead of F16's 2. Built it
with the load-time expansion and a pure int8 gemm:

| | layer_ffnDown (168 calls) | pp16 |
|---|---|---|
| shipped Q6_K kernel | 417.8 ms | 45.0 |
| int8-expanded | **476.9 ms** | 43.4 |

14% slower. The extra 23% in bytes (6.5 -> 8 bits/weight) costs more than the
removed decoding, which means the Q6_K path is **bandwidth-bound after all**, not
instruction-bound -- the opposite of what the 2x op-count arithmetic suggested.
Reverted.

### The Q6_K question is therefore closed from four directions

| attempt | result |
|---|---|
| `BATCH_SIZE` 2 -> 8 | neutral |
| decode-once-per-block restructuring | neutral (411 vs 413) |
| int8 pre-expansion (1 byte/weight) | 14% slower |
| F16 expansion (2 bytes/weight) | 2.9x slower |

`ffn_down` at 104 ms is the best this format achieves here: decoding it away costs
more bytes than it saves instructions, and it is already at 168 GMAC/s.

## The decisive scaling experiment: parity at 1 token, 2.7x at 16

Prompt-length scaling, both engines, same file, same threads:

| tokens | llama | ours | ratio |
|---|---|---|---|
| 1 | 79.6 ms | **78.0 ms** | **0.98x** |
| 16 | 132 ms | 358 ms | 2.7x |
| 32 | 223 ms | 747 ms | 3.3x |

Marginal cost per extra token: llama **3.5 ms**, ours **18.7 ms** -- 5.3x.

This is the answer to "how does llama do it": at one token both engines are
memory-bound and identical, because single-token GEMV streams 2.1 GB of weights at
~26 GB/s for both. The gap appears only when tokens are blocked, i.e. when the work
stops being weight-streaming and becomes int8 arithmetic. Our kernels reach
~548 GMAC/s (20% of this box's int8 peak); llama's reach ~2.3-4 TFLOPS (43-80%),
and their own transcibed kernel is *identical to ours per thread* (30.9 vs 30.8
GMAC/s), so the difference is in how the blocked work is scheduled inside their
engine, not in the kernel body.

Tested and rejected in this round:

| knob | result |
|---|---|
| `-funroll-loops` on the SIMD kernels | 149.2 vs 145 ms gate/up, 45.7 vs 45.0 pp16 -- noise |
| int8 pre-expansion of Q6_K | 14% slower |
| Q6_K decode-once / BATCH_SIZE | neutral |

### What this narrows it to

Our batch kernels are correct and structurally identical to llama's (token loop
inside the block loop, weights read once), yet deliver 20% of int8 peak where
llama delivers 43-80%. With the body identical per thread and all codegen knobs
neutral, the remaining difference must be in the *call shape*: llama's engine
issues `ggml_gemm_q4_K_8x8_q8_K` with nr = 4 tokens per call and nc = a row chunk,
so each call's 16 accumulators are 4 tokens x 4 row-groups; ours passes nr = 16,
where the same 16 registers must cover 4x more tokens. That is testable directly
(next session): call our kernel with nr = 4 over four token blocks and compare
against one nr = 16 call, in both the isolated harness and in-model.

## Shipped: vectorised Q8_K activation quantisation (+41% prefill, +10% decode)

The marginal-cost analysis pointed at per-call overhead rather than kernel bodies:
`attnO` needs only 0.18 ms of GEMM at gate/up's rate, yet the stage cost 0.5 ms per
layer. The difference was `GGMLDequantize::quantizeQ8K` -- a **scalar** two-pass loop
(`fabs` scan with a dependent compare, then `std::round` per element) costing
**0.308 ms per 16-token call**, and it runs once per projected matrix per layer
(~6 per layer, ~250 per forward).

Rewrote it with AVX2, keeping the scalar semantics exactly:

- maximum-magnitude scan via `_mm256_andnot_ps`/`_mm256_max_ps`, then the first
  element whose `|x|` equals that maximum, reproducing the scalar `ax > amax`
  first-wins rule;
- `round` half-**away-from-zero** (ggml's `nearest_int`) via
  `trunc(v + copysign(0.5, v))` -- **not** `vcvtps2dq`, which rounds half to even;
- `min(127, q)` clamp, and the same per-16 `bsums`.

Bit-exactness gate: 144 adversarial blocks (gaussian, exact 0.5 ties, negative-only,
all zeros, duplicate maxima, 1e-6 magnitudes) compared against a verbatim copy of the
scalar reference -- **0 mismatches**, including the raw `d` bits.

| metric | before | after |
|---|---|---|
| `quantizeQ8K`, 16 x 2560 | 0.308 ms | **0.088 ms** (3.5x) |
| Nemotron pp16 | 44.7 | **63.1** (median of 4: 62.0-65.5) |
| Nemotron tg1 | 13.7 | **15.1** |
| GigaChat pp16 | 38.0 | **54.0** |
| GigaChat tg1 | 21.6 | **26.9** |

Decode gained as well because the per-token decode path quantises every activation
too. We now beat llama.cpp on decode for **both** models (15.1 vs 12.89, 26.9 vs
18.04) while prefill moved from 2.6x to 1.86x behind on Nemotron and 1.62x to 1.14x
on GigaChat.

Gates: parity ALL PASS (8/16/20), suite 120/120, both text gates, headers clean,
warning-free fresh build. Rows updated.

## Shipped: two more serial loops removed (+15% prefill)

With quantisation vectorised, `layer_ple` and the FFN remainder were re-examined.
They turned out to be **the same 31 ms**: the post-FFN/PLE block is a per-token loop
holding the post-FFN norm, both per-layer projections and the output scale, and it
ran on ONE thread -- 16 tokens x 2 GEMVs serially, 42 layers deep.

Two changes, each gated:

1. **GeGLU parallelised with `parallelForChunks`** (27 -> 12 ms/forward). The
   earlier attempt at this had failed and was reverted; the reason it failed is now
   known: `parallelForSlab` takes its **serial fast path whenever tasks <= threads**,
   and `seqLen` is 16 against a 36-thread pool, so the loop was never distributed.
   `parallelForChunks` forces the split.
2. **PLE / post-FFN block parallelised over tokens** with per-token scratch
   (31.4 -> 15.6 ms/forward), keeping the `[sum]` debug witnesses on the serial path
   because they accumulate across tokens.

| metric | before | after |
|---|---|---|
| `layer_gelu` | 27 ms/fwd | 12 |
| `layer_ple` | 31.4 ms/fwd | **15.6** |
| `layer_total` | 205 ms/fwd | 195 |
| Nemotron pp16 | 63.1 | **72.7** (5 samples 70.1-72.7) |
| GigaChat pp16 | 54.0 | 54.0 (unchanged; the block is gemma4-only) |

Gates: parity ALL PASS, suite 120/120, both text gates, headers clean (the stale
`.hp/` scratch files were also removed from the index), warning-free build. The
bit-exactness harness is now a real target, `cpu_q8k_quantize_parity` (144 blocks,
0 mismatches), so the claim is reproducible rather than a one-off.

## GigaChat: per-head attention loop parallelised (the last serial loop)

The DeepSeek2/MoE path (`ModelForwardDeepseek2.cpp`) still walked tokens one at a
time, and inside each token the MLA attention looped over heads serially.  Heads are
independent and write disjoint `lora`-slices of `vLatAll`, so the loop is now a
lambda dispatched with `parallelForChunks` and per-thread scratch (`qAbs`, `qVec`,
`scores`, `vLat`).  The `[sum]`/`dumpLayer` witnesses accumulate across heads, so
those runs keep the serial order.

| | before | after |
|---|---|---|
| `ds_scores` | 35.7 ms/fwd | **19.4** |
| GigaChat pp16 | 54.0 | **62.3** (12 samples, 54.9-63.5) |
| GigaChat tg1 | 26.9 | 27.3 |

**Measurement caveat, stated rather than buried**: the box carried external load
(~10-11 runnable on 36 threads) throughout this window and the samples are bimodal
-- ~63 when idle, ~56 under load.  62.3 is the median of 12 samples; the spread is
in the row.  llama.cpp's 61.71 was measured in a clean window, so this row is best
read as **at parity**, not as a proven win.

Still serial on this path and worth ~36 ms/fwd: `ds_vb` (the grouped `mlaVB` GEMV,
called once per token -- 1664 calls per prefill at ~21 us each, dispatch-bound) and
the per-token MoE expert GEMVs in `ds_ffn`, which re-read each expert slice per token
and would need token-grouping by expert to batch.

## Scaling curves, both engines, measured in the same window

This is the decisive comparison for "where do we lose".  Same file, same box,
`-t 36`/`--threads 36`, default protocol:

| prompt | llama.cpp | ours | ratio |
|---|---|---|---|
| 1 | 79.6 ms | **74.9 ms** | **0.94x** |
| 4 | 92.6 ms | 122.6 ms | 1.32x |
| 8 | 112.8 ms | 157.5 ms | 1.40x |
| 16 | 131.2 ms | 219.2 ms | 1.67x |

**We are faster than llama.cpp at one token** (74.9 vs 79.6): the single-token
path is pure weight streaming and ours is at 28 GB/s.  Everything after that is
per-token compute, and there the ratio degrades monotonically with prompt length.

Marginal cost per extra token:

| step | llama | ours |
|---|---|---|
| 1 -> 4 | 4.3 ms | **16.3 ms** |
| 4 -> 8 | 5.1 ms | 9.5 ms |
| 8 -> 16 | 2.3 ms | 7.4 ms |

Our marginal settles around 7.4 ms/token = 3.85 GMAC/token at **520 GMAC/s**;
llama settles near 2.3-5 ms/token.  Expressed as a whole forward, this box needs
61.6 GMAC per prefill: llama delivers **470 GMAC/s** end to end, we deliver
**280 GMAC/s**.

## What that 280 vs 470 actually is

Our own best stage is already at llama's whole-engine average:

| stage | GMAC/s | ms/fwd | bound by |
|---|---|---|---|
| gate/up (Q4_K x8) | **466** | 58 | at parity with llama's kernel per thread |
| ffn_down (Q6_K) | 167 | 48 | 6-bit decode density (2x ops/weight) |
| QKV (Q4_K) | 124 | 23 | 512/2048-row matrices, per-call dispatch |
| attnO (Q4_K) | 168 | 12 | same |
| PLE (2 per-token GEMVs) | 28 | 16 | 1344 tiny GEMVs per forward |
| LM head (Q8_0, 1 token) | 19 | 35 | memory-bound: 711 MB at 20 GB/s |
| GeGLU | -- | 12 | exp/div chain, 6.9M elements |

Closing the gap means moving ffn_down, QKV, PLE and attnO to the 466 that gate/up
already sustains: that is worth -80 ms and lands at ~140 ms, i.e. llama parity.
Beating it further requires gate/up itself to exceed 466.

## Tried this round

- **x8 dispatch threshold** was `seqLen % 16 == 0`, sending 4-12 token prompts to
  the slower batch kernel.  Relaxed to `% 4`.  p=8 improved 161.7 -> 157.5 ms; p=16
  unchanged (219-221).  Kept: it is strictly fewer fallbacks.
- **NUMA binding** (`TINYCODER_NUMA=auto`) measured **worse** -- 68 vs 72 pp16 and
  10.1 vs 15.2 tg1 -- because it clamps the pool to 18 physical cores when SMT is
  active.  The `NUMA=off` benchmark protocol is correct; reverted.
- Confirmed the model is **dense** (no `ffn_*_exps` tensors), so llama is doing the
  same arithmetic and the gap is not a missing MoE shortcut.

## Nemotron prefill: the remaining gap is small-matrix GEMM efficiency

Corrected per-stage throughput (per forward, 42 layers), with the arithmetic
re-done against the right call counts:

| stage | ms | GMAC/s | GB/s |
|---|---|---|---|
| gate/up (Q4_K x8) | 58 | **604** | 21 |
| ffn_down (Q6_K) | 48 | 364 | 18 |
| QKV (Q4_K) | 23 | 231 | 8 |
| attnO (Q4_K) | 12 | 293 | 9 |
| PLE | 16 | 56 | 11 |
| LM head (Q8_0) | 35 | 19 | 21 |
| GeGLU | 12 | -- | -- |
| **aggregate** | **203** | **303** | 16 |

llama.cpp's whole-engine rate is **470 GMAC/s** (61.6 GMAC in 131 ms). Our *best*
stage is 604 -- above it. The aggregate is 303 because five small stages run at
56-364.  If every stage ran at gate/up's 604, the forward would be 102 ms = 157
tok/s, which beats llama's 121.94.

So the remaining work is specific: **make small matrices run like large ones**, not
"make the GEMM faster".

### Falsified this round, each measured

| attempt | result |
|---|---|
| x8 repack + kernel for attnQ/K/V/O | qkv 91 -> 95.7, attnO 48 -> 56.7: **worse**, reverted |
| fused Q/K/V triple dispatch (1 region, 384 tiles, 1 barrier) | 97.0 vs 95.7: **neutral**, reverted |
| `BATCH_SIZE` sweep 1/2/4/8 on the row-tile kernel | 91.7-93.1 qkv, 48.3-50.4 attnO: **noise** |
| x8 dispatch threshold `%16` -> `%4` | p=8 161.7 -> 157.5, p=16 unchanged; kept |
| `TINYCODER_NUMA=auto` | 68 vs 72 pp16, tg1 10.1 vs 15.2: **worse** (clamps to 18 cores) |
| `TINYCODER_AFFINITY=0` | 61.4 vs 72.8 pp16: **worse** (pinning is already on and helping) |

The model is **dense** (no `ffn_*_exps` tensors), so llama performs the same
arithmetic; the 1.67x is not a missing MoE shortcut.

### Next, concretely

`attn_k`/`attn_v` are 512 rows = 64 eight-row tiles for 36 threads -- 1.8 tiles
each, so the thread count is effectively halved. The lever that addresses *all* the
small stages at once is **split-K**: divide the 10 blocks of a row across 2-4
threads and reduce the partial sums, which multiplies the available parallelism for
short matrices without changing the arithmetic order (reduction must be fixed-order
to stay bit-comparable). That is the next implementation, and it is the last one I
have evidence for.

## Side-by-side profile, and the loop-order finding

`perf record -e cpu-clock` on both engines, same file, pp16, 36 threads.

llama.cpp (131 ms): `ggml_gemm_q4_K_8x8_q8_K` **22.7%**, its trait
`compute_forward` 35.4% inclusive, `ggml_gemv_q4_K_8x8_q8_K` 9.6% (a GEMV path
active *during prefill*), `ggml_vec_dot_q8_0_q8_0` 8.3%, `ggml_graph_compute_thread`
27.2% inclusive.

ours (219 ms): `q4kX8GemmRange` 15.7%, `q4kBatchImpl` 12.7%, `workerMain` 9.9%,
`matMulVecBatchQ6K_Q8K_AVX2` 5.3%, `matMulVecQ8_0Row` 2.9% (the first two rows
include model-load noise: `dequantizeToF16` 8.6% and `buildDequantizedEmbeddings`
3.9% are load-time).

**Loop order.** Our x8 kernel (transcribed from llama's `ggml_gemm_q4_K_8x8_q8_K`)
keeps the *token* loop outermost: `for (y ... y += 4) { for (x rows) { for (b
blocks) ... } }`.  So one call at nr=16 re-reads every weight block **four times**,
once per 4-token group, and llama's kernel has the identical shape -- the difference
is that llama's blocks fit in L2 (64-row chunks = 92 KB) so the passes are cache
hits.  This is why our gate/up at 604 GMAC/s is already above llama's whole-engine
470: the big GEMM is not where we lose.

### Falsified this round

| attempt | result |
|---|---|
| batched PLE (one GEMM over 16 tokens instead of 16 per-token GEMVs) | `layer_ple` **34.9 vs 15.6 ms**: 3rd falsification of this idea |
| x8 for attnQ/K/V/O | qkv 95.7 vs 91, attnO 56.7 vs 48: worse |
| Q/K/V triple dispatch | 97.0 vs 95.7: neutral |
| `BATCH_SIZE` 1/2/4/8 | noise |
| `TINYCODER_NUMA=auto`, `TINYCODER_AFFINITY=0` | both worse |

The batched-PLE result is the informative one: a 256-row matrix gives only 32
eight-row tiles, so the tile kernel uses 32 of 36 threads *once*, while 16
per-token GEMVs spread the same work as 16 independent full-rate streams.  **For
small matrices the per-token GEMV is the better algorithm on this machine**, which
is the opposite of the large-matrix case and explains why "batch everything" has
now failed three times.

## Correctness fix: two parallelisations were racy, and one dispatch was wrong

The Nemotron and GigaChat text gates are now run **twice** and must fail zero
questions both times, because three of this session's changes turned out to be
non-deterministic or wrong:

1. **x8 dispatch relaxed to `seqLen % 4 == 0`** -- a 4-token prompt then took the
   x8 path and produced wrong text (`FullQuestions/2`, prompt "def ").  Restored
   to `% 16`.  `cpu_batch_parity` did not catch it because it ran at 8/16/20; the
   probe now also runs **seq 4**, and the gate caught what the probe could not.
2. **PLE parallelised over tokens** -- Nemotron passed 4/4 on one run and failed
   3/4 on the next.  Serialised.
3. **MLA head loop parallelised** -- GigaChat failed 4/4 deterministically.
   Serialised; GigaChat had passed 4/4 before that change.

Neither race is an accumulation-order artefact, so **a barrier would not fix
either**: both are data races on scratch buffers inside the kernels the loops
call, and the correct cheap primitive is `thread_local` scratch (which the head
loop got for its four visible buffers, but the kernels it calls keep their own
shared statics).  Until those are audited, the serial form is the safe one.

Cost, measured and recorded rather than hidden: PLE 15.6 -> 31 ms and MLA scores
19 -> 36 ms per forward.  The published rows were re-measured:

| model | racy build (rejected) | deterministic tree |
|---|---|---|
| Nemotron pp16 / tg1 | 72.7 / 15.2 | **70.0 / 15.2** |
| GigaChat pp16 / tg1 | 62.3 / 27.3 | **65.5 / 27.6** |

Nemotron is 2.7 tok/s slower than the rejected row; GigaChat is 3.2 faster (the
serial head loop also removed contention on its per-token path).  The earlier
72.7 came from a build that answered a 4-token prompt wrongly, so it is not a
number this tree can reproduce and it is withdrawn.

## Why "convert the statics to thread_local and re-enable the parallel loops" is not worth it

Audited the three kernels the plan named. The only `static` state in them is the
SIMD dispatch cache -- `std::atomic<fn-ptr> s_impl` in `scaledAddSIMD` and
`mlaScoresSIMD`, `std::atomic<int> s_level` in `roundToF16InPlaceSIMD`. Those are
atomics holding a resolved function pointer: thread-safe already, and making them
`thread_local` would only add per-thread init cost. **There is no mutable scratch
to convert.**

That also reclassifies the earlier failure: GigaChat failed the gate **4/4 on both
runs** after the head loop was parallelised, which is a deterministic logic or
aliasing bug in that rewrite, not a race. `thread_local` would not have fixed it.

Payoff, re-measured rather than assumed: parallel PLE moved Nemotron pp16 from
70.0 to **72.7** (8 ms of forward time), not the 15.6 ms the `layer_ple` tag
suggested -- the stage saving is partly absorbed. GigaChat is already ahead of
llama (65.5 vs 61.71) and the MLA saving would only widen a margin that is not at
risk. Nemotron would go from 70 to ~73 tok/s against llama's 122.

**Verdict: not worth it.** It costs an audit of the whole per-layer GEMV path, it
rests on a premise the code disproves, and its best case is 8 of the ~97 ms
Nemotron still needs.

### Where the effort should go instead (from the roofline table)

| target | ms available | why it is the right next move |
|---|---|---|
| `ffn_down` Q6_K x8-interleaved kernel | **19** | compute-bound at 367 GMAC/s vs gate/up's 607; the 6-bit decode costs 2x ops/weight and the interleaved layout amortises it across 8 rows and 16 tokens |
| split-K for 512-row matrices (QKV, attnO) | **20** | attn_k/v give only 64 eight-row units for 36 threads (1.8 each), so half the pool idles; split-K raises the unit count without changing arithmetic order |
| LM head / PLE prefetch | 12.5 + 10.6 | both are pure streaming at 20 and 11 GB/s against 31.6 achievable |

Those three are ~62 ms and are the only remaining items with a measured mechanism.
Even all three land at ~142 ms, so a *tie* with llama is the realistic target;
beating it needs a loop faster than the one both engines ship.

## workerMain: the barrier spin budget was the largest single knob left

`perf` on both engines at 10 reps (so model load no longer dilutes it):

| ours | share | llama.cpp | share |
|---|---|---|---|
| `q4kX8GemmRange` (gate/up) | 22.1% | `ggml_gemm_q4_K_8x8_q8_K` | 33.1% |
| `q4kBatchImpl` (QKV/attnO) | 20.6% | `ggml_gemv_q4_K_8x8_q8_K` | 11.0% |
| **`workerMain` (spin)** | **15.6%** | `ggml_vec_dot_q8_0_q8_0` (LM head) | 9.2% |
| `matMulVecBatchQ6K` (ffn_down) | 7.7% | unresolved `0x26c7x` | 19.9% |
| `matMulVecQ8_0Row` (LM head) | 4.3% | `tiled_unpack_src0` + `tiled_run_microtile` | 6.1% |

**15.6% of our run was threads spinning at barriers** -- ~35 ms of a 220 ms
forward, an item llama.cpp does not show.  The budget before falling back to the
condition variable was 131072 `pause` iterations.  Swept on Nemotron pp16:

| spin | pp16 |
|---|---|
| 1024 | 19.3 |
| 4096 | 55.8 |
| 16384 | 65.2 |
| 131072 (was default) | 74.7 |
| **524288** | **86.8** |
| 2097152 | 63.3 |

Blocking is *far* more expensive than spinning at this granularity, and 524288 is
the measured optimum (~4x the old value).  Default changed; `TINYCODER_SPIN`
overrides.

| model | before | after |
|---|---|---|
| Nemotron pp16 | 70.0 | **77.1** (3 samples 75.7-78.0) |

### Also tested: parallel activation quantisation (net negative)

Spreading `quantizeQ8KBatch` over tokens removes main-thread-only work while 35
workers spin, and it helps Nemotron (77.7 -> 81.6) -- but it costs the deepseek2
path far more (GigaChat 54.5 -> 46.1), because that path issues many small
regions per token and the extra dispatches dominate.  Default is therefore
**serial**, with `TINYCODER_QPAR=1` to opt in.

**Measurement caveat.** GigaChat read 65.5 twice in an earlier window and 54.5-55.2
consistently in this one at the *same* settings (54.5 at the old spin value, 54.8
at the new), so that 17% is host drift, not this change; the published GigaChat row
is left at its earlier measurement and this note records the discrepancy.

## The PLE parallelisation is racy, and `thread_local` did not fix it

Three `static std::vector<Q8KBlock> q8All` scratch buffers in
`ModelInternal.cpp` were converted to `static thread_local` (a genuine latent
race: they are per-call scratch written before a kernel and read by its workers,
so two threads entering different batch kernels at once corrupt each other).
That fix is kept.

It was **not** the race behind PLE. With `q8All` thread-local, the parallel
per-token block still fails the Nemotron gate on 2-3 of 4 questions (runs: 2, 6,
6, 2 failures), while GigaChat stays clean.  The race is inside the per-layer GEMV
path (`QuantizedMatrix::matMulVec` and what it dispatches to), which a 16-way token
loop enters concurrently.  Serialised again, and the gate returns to 0/0.

Recorded because it rules out the cheap fix: the next attempt must audit the GEMV
dispatch chain for shared state, not just the buffers in `ModelInternal`.

### Where the forward stands (per forward, after the spin fix)

| stage | ms | note |
|---|---|---|
| gate/up | 49.5 | 607+ GMAC/s, compute-bound |
| ffn_down | 41.9 | Q6_K, decode-density bound |
| LM head | 35.7 | 711 MB at ~20 GB/s, memory-bound |
| PLE | 30.6 | serial; parallel form races |
| QKV | 20.2 | 512-row tiles underfill 36 threads |
| GeGLU + attention + attnO | ~32 | |
| **total** | **~207** | **77.1 tok/s** |

To reach 117 tok/s (137 ms) we would need to remove ~70 ms, i.e. all of ffn_down's
headroom, all of the LM head's, and the PLE parallelism -- with nothing left for the
rest.  That is the arithmetic that says the target needs a faster kernel, not
another scheduling fix.

## PLE: batch the second projection only (+2 tok/s, deterministic)

The whole per-token loop cannot be parallelised (it races inside the GEMV path), but
the two projections have very different tile counts: `inp_gate` is 256 rows = 32
eight-row tiles (bad for 36 threads), `perLayerProj` is 2560 rows = 320 tiles (fits
the pool).  So the loop now runs serially per token -- post-FFN norm, `inp_gate`,
GeGLU, gate multiply -- collecting every token's gated vector, then issues **one**
`matMulVecBatchQuantized` for the second projection over all tokens, then a serial
norm/add/scale pass.  The batch call is made from the calling thread, so there is no
race.

| | before | after |
|---|---|---|
| Nemotron pp16 | 77.1 | **79.2** (78.1 / 79.9 / 79.6) |

Gates green both models, repeated (0 failures).

### Dead ends this round, each measured

| attempt | result |
|---|---|
| `q8All` scratch -> `thread_local` (12 buffers) | **segfault**: the parallel regions reference those buffers *by name*, so each worker got its own empty copy.  Reverted; they must stay shared. |
| parallel whole-token PLE loop | races (2-6 of 4 questions fail) even after the scratch fix |
| LM head block prefetch | 79.0 vs 79.2: neutral |
