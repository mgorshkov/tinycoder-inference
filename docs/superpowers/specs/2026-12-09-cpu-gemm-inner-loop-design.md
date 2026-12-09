# GEMM inner-loop project: make the llama-style Q4_K kernel win in-model

## Intent

The llama-style 8x8 Q4_K kernel is implemented, numerically exact (8.4e-7), and
loses in-model: counters show +15% cycles, +6% instructions, +49% LLC loads
against the tile. The algorithm, layout, chunking (8/16/64 rows) and thread
partition are all replicated, so the remaining difference is **instruction-level
efficiency of the inner loop**. This project optimizes that loop against hardware
counters and the in-model A/B, nothing else.

## Goals

- Bring the x8 kernel's in-model gate/up stage at or below the tile's ~192 ms
  (currently 254-272), or establish with instruction-level evidence that our
  compiled loop cannot reach llama's efficiency on this toolchain.
- Keep parity (<=1e-4), all gates, and no benchmark row slower.

## Non-goals

- Algorithm/layout/schedule changes (measured and rejected), re-quant, glue work.
- Decode.

## Constraints

AVX2/FMA, 36 threads, `TINYCODER_GPU=0 TINYCODER_NUMA=off`; gates as usual;
env-gated (`TINYCODER_GATEUP_X8`), one-line commits, revert on miss.

## Method

1. Attribute cycles/instructions/LLC inside `q4kX8GemmRange` with `perf record`
   + `perf annotate` (cold bench and in-model runs), per instruction line.
2. Compare against what llama's `ggml_gemm_q4_K_8x8_q8_K` would need per MAC
   (its pp16 implies ~577 GMAC/s on the Q4_K group; ours is ~278 in-model).
3. Change one codegen-relevant thing at a time (unroll depth, register pressure,
   redundant loads of `vx`/scales, store pressure, chunk size) and keep only what
   moves the counters and the in-model A/B.

## Success criteria

x8 gate/up in-model <= 192 ms with parity/gates green and no row slower; or a
written instruction-level demonstration that the toolchain cannot compile the
transcribed loop to llama's efficiency, with the counter deltas named.

## Risks

The gap may be in llama's build (different compiler/unroll decisions). Then the
outcome is the documented impossibility, which is still the answer to "can we do
similarly".

## Task 1 result: the x8 loop spills

`perf annotate` on `simd::q4kX8GemmRange` (cold bench, x8 arm) shows the hot
instructions are stack traffic, not the madd pipeline:

| instruction | cycles% |
|---|---|
| `vpaddw 0x3e0(%rsp),%ymm3,%ymm3` | 2.03 |
| `vpshufd $0xa0,%ymm9,%ymm4` | 1.72 |
| `vmovdqu 0x10(%rax,%r13,1),%ymm0` | 1.60 |
| `vpaddw %ymm3,%ymm2,%ymm2` | 1.53 |
| `vpaddd %ymm0,%ymm2,%ymm2` | 1.48 |
| `vmovdqa 0xae0(%rsp),%ymm4` | 1.11 |
| `vmovdqa %ymm10,0x800(%rsp)` | 1.10 |
| `vmovdqa %ymm9,0x920(%rsp)` | 1.09 |

The 16-accumulator body is being spilled to a 0x1000-byte stack frame, and every
spill/reload costs more than the `vpmaddubsw`/`vpmaddwd` work it guards. This is
codegen, not algorithm: our transcription kept runtime `n`/`nc` bounds and pointer
arithmetic where llama's kernel is a compile-time template with `#pragma unroll`,
so GCC runs out of registers and spills the accumulators.

Next: specialise the body to llama's compile-time shape (fixed 4-block unroll,
hoisted `a_ptr`/`y`/`x` offsets, 16 accumulators live for one block), then re-run
the cold and in-model A/B. That is the one measured lever left in this project.

## Task 1b: why it spills, and the fix

The body declares **32 ymm accumulators** -- `acc_rows[16]` (sum) plus
`acc_min_rows[16]` (sub-block min term) -- against 16 architectural ymm registers.
The spill traffic is therefore structural, not a compiler mood: half the frame is
the min accumulators.

The fix is a hybrid of the two implementations we already have:

- keep llama's 8-row-interleaved gemm and its 16 sum accumulators;
- **drop `acc_min_rows[16]`** and compute the min term the way the committed tile
  does -- per (row group, token) as `dmin * sum(bsums * mins)` in int32, once per
  256-block, lane-zero subtracted (the tile's one-lane trick).

That halves the live accumulator set, which is exactly what the annotate profile
says is costing the cycles, while keeping the fast `vpmaddubsw`/`vpmaddwd` main
loop. Expected: spills disappear from the top of the profile, cold >= 300 GMAC/s,
and the in-model A/B finally reflects the kernel rather than the stack.

This is the next code change (a rewrite of the min path in `q4kX8GemmRange`,
~40 lines) and it is the one lever with a counter-backed mechanism.

## Result: the win was TLB pressure, not the inner loop (shipped)

Two changes, in order:

1. **Register pressure.** The body declared 32 ymm accumulators (`acc_rows[16]` +
   `acc_min_rows[16]`); folding the min term into `acc_rows` per block (fnmadd)
   removed the second set. Parity 1.5e-7. Cold 294 GMAC/s (unchanged), in-model
   still 265 vs 192 -- so spills were real but not the in-model cause.
2. **Huge pages.** THP is `madvise`-only on this box and `AnonHugePages` was 0, so
   the 1.2 GB repacked copy lived in 4 KB pages. `madvise(MADV_HUGEPAGE)` on that
   buffer (outside the timed call) is the whole difference:

| measurement | tile | x8 + huge pages |
|---|---|---|
| gate/up stage (9 alternating runs) | 191.6 ms | **~170 ms** |
| gate/up stage, default-on build | 192.7 ms | **164-169 ms** |
| Nemotron pp16 | 40.3-40.6 | **42.1-42.3** |
| Nemotron tg1 | 12.87-12.94 | 13.0-13.7 (neutral) |
| Qwen3.5-4B pp16 (3 pairs) | 13.1 | 13.1 (neutral) |
| Ornith-1.5-35B pp16 | 0.6 | 0.6 (neutral) |
| GigaChat (Q6_K, unaffected) | -- | 40.5 |

Enabled by default (`TINYCODER_GATEUP_X8=0` disables); Nemotron row updated to
42.1 / 13.7. All gates green: text gates both models, parity, 120/120, headers,
warning-free fresh build.

Why every earlier attempt failed: the repacked copy's page size was never a
variable. A kernel that wins by 22% cold and loses by 38% in-model was being
blamed on the loop, the layout, the chunking and the scheduler -- all replicated
and neutral -- when the cost was dTLB misses walking a 1.2 GB buffer in 4 KB
pages. The same treatment is now the first thing to try for any future
large-buffer kernel experiment.

## Follow-up: why the copy is the lever, and where it stops paying

`CONFIG_READ_ONLY_THP_FOR_FS` is **not set** on this kernel, so page-cache (mmap'd
GGUF) weights can never be promoted to huge pages -- no amount of `madvise` on the
mapping helps the tile or decode path. An anonymous copy can, which is why the
repacked gate/up buffer wins and the tile cannot follow.

Tested extending the repack to the other Q4_K prefill matrices:

| matrices repacked | layer_qkv | gate/up stage |
|---|---|---|
| gate/up only (shipped) | 110.1 ms | 166-169 ms |
| + attn_q/k/v/o | **120.1 ms** | 165.6 ms |

QKV got 10 ms *slower*: attn_q/k/v are 2048/512/512-row matrices whose copies are
too small for the dTLB saving to repay the extra streaming, and x8's fixed
16-accumulator setup costs relatively more at that size. Reverted to gate/up only.
The rule this leaves: materialise a huge-page copy only for matrices large enough
that TLB coverage matters (>= ~10k rows here), and measure per matrix rather than
per family.

## Correction: the huge-page explanation was wrong

The "TLB pressure" attribution above does not survive its own control tests, and
is retracted. Measured on the committed tree:

| experiment | result |
|---|---|
| `madvise(MADV_HUGEPAGE)` on the x8 copy | **161-164 ms with, 160-163 without** -- irrelevant |
| `AnonHugePages` during a run | 32 MB of 16 GB RSS -- THP barely materialises at all |
| huge-page copy of the *existing* weights (adds 5.7 GB) | tile gate/up **200.5 vs 191.4** -- slightly worse, and pp16 39.9 vs 40.4 |

So the x8 kernel's advantage over the tile (168 vs 191 ms in alternating runs, and
161-169 vs 197-200 across this window) is real and reproducible, but it comes from
the kernel and its 8-row-interleaved layout, **not** from page size. The
`madvise` is kept only because it is free and harmless; the 2 MiB-rounded
allocation is kept because it was in the measured binary.

A plain huge-page copy of the weights (option A) is rejected: it does not help the
tile and costs one extra full copy of the model in RAM.

## B, first measurement: the two kernels are instruction-identical in place

Whole-run `perf stat` for one pp16 prefill, x8 on vs off (same binary, same model):

| | instructions | cycles | LLC loads | LLC misses |
|---|---|---|---|---|
| tile | 133.87 G | 82.51 G | 74.7 M | 22.71 M |
| x8 | 138.30 G | 84.56 G | 85.7 M | 21.77 M |

x8 issues **3% more instructions and 15% more LLC loads** yet wins the gate/up stage
(168 vs 191 ms). So the x8 gain is not instruction efficiency -- it is per-call
latency/memory behaviour on that one stage. Whole-run totals cannot attribute a
23 ms stage difference, so B's next step needs an **isolated per-call harness**
(time one kernel call, N reps, same matrix), not whole-run counters.

Achieved rates, from the per-call diag (84 calls = 42 layers x gate+up, 419.4 MMAC
per call):

| kernel | in-model per call | achieved |
|---|---|---|
| tile | 2.28 ms | 184 GMAC/s |
| x8 | 2.00 ms | 210 GMAC/s |
| llama (implied, same stage) | -- | ~577 GMAC/s |

Both our kernels sit at ~4% of this box's int8 peak (~5300 GOPS). Since the
int32-accumulate kernel measured 216 GMAC/s cold and 210 in-model -- the same
number -- the arithmetic domain is *not* what separates us from llama. The
remaining 2.7x has to be found per call, with the isolated harness, before another
kernel is written.

## Shipped: shared activation quantisation for gate/up (+3.3% prefill)

The isolated per-call harness showed 0.308 ms of the 1.87 ms tile call (16.5%) is
activation quantisation, recomputed for gate and up on identical activations.
Fix: in `matMulVecFusedGateUp_Batch`, quantise to Q8_K and pack to `q8_Kx4` **once**
and feed the same payload to both x8 gemms (thread-local scratch, no allocation per
call).

| measurement | before | after |
|---|---|---|
| gate/up stage | 168 ms | **138-161 ms** |
| Nemotron pp16 (3 runs) | 42.1 | **43.5 / 43.4 / 43.5** |
| Nemotron tg1 | 13.7 | 13.7 (unchanged) |

Gates: text gate (Nemotron answers "Paris" etc.), GigaChat gate, parity ALL PASS,
suite 120/120, headers clean, fresh warning-free build. Row updated to 43.5 / 13.7.

The same duplication exists for the QKV triple (attn_q/k/v share one activation,
two redundant quantisations per layer, ~25 ms/forward implied). Not done here
because those matrices use the tile path, whose kernel quantises internally;
capturing it needs a pre-quantised Q8_K entry point for the tile as well.

## Profile after the two wins, and where the rest is

Nemotron pp16, 84 layer-forwards (per forward = half of each figure):

| stage | total (84) | per forward | share |
|---|---|---|---|
| `layer_total` | 694.9 | 347 | 100% |
| `layer_ffn` | 505.1 | 251 | 72% |
| -- of which `matMulVecFusedGateUp_Batch` | 145.9 | 73 | 21% |
| `matMulVecBatchQuantized` (212 calls = QKV + down) | 112.2 | 56 | 16% |
| `layer_qkv` | 110.7 | 55 | 16% |
| `prefill_lmHead` | 99.8 (2 calls) | 25 per call | 7% |
| `layer_ple` | 91.6 | 46 | 13% |
| `layer_attno` | 40.8 | 20 | 6% |
| `attentionFused` | 16.9 | 8 | 2% |

Two things checked and cleared, so nobody re-does them:

- **LM head is not a lever.** Isolated, both its kernels run at 23-25 ms
  (29-31 GB/s of the ~47 GB/s roofline) and are **bit-identical** (maxAbs 0); the
  in-model stage is 25 ms/call for the same reason. The "50 ms" reading was
  2 calls, not 1. There is ~9 ms of theoretical headroom to the roofline, not 25.
- **QKV already uses the fast SIMD tile kernel** (`matMulVecBatchQuantized` calls
  `quantizedMatMulVecBatchSIMD`); its 55 ms is small-matrix parallelism (2048 and
  512 rows), not a wrong path.

### Ranked opportunities, with the measured mechanism

1. **Share activation quantisation across the QKV triple.** gate/up sharing
   measured 0.308 ms/call saved and bought +3.3% end to end; QKV has two redundant
   quantisations per layer on the same activation, so the same treatment implies
   **~25 ms/forward (7%)**. Needs a pre-quantised `Q8_K` entry point for the tile
   kernel (the x8 kernel already has one via `packQ8Kx4`).
2. **Fuse attn_q/k/v into one call.** They are 2048/512/512-row matrices; a single
   3072-row dispatch fixes the small-matrix parallelism that holds QKV at
   ~95 GMAC/s against gate/up's 210. Tested once before (neutral) *without* shared
   activations and *before* the x8 work -- worth re-testing as a pair.
3. **`layer_ple` 46 ms** for two per-token GEMVs per layer; batching was slower
   with the F32 kernel, so this needs a kernel for the PLE shapes, not a batching
   wrapper.

Items 1 and 2 are the same change seen twice and would together address ~20% of
prefill; item 3 needs its own kernel.

## Shipped: shared activation for the QKV triple (+3.4% prefill)

Same pattern as gate/up, now for `attn_q`/`attn_k`/`attn_v`, which read one normed
activation. Refactored `matMulVecBatchQ4K_Q8K_AVX2` into a private impl plus two
entries: the original (quantises internally) and `matMulVecBatchQ4K_Q8KPre_AVX2`
(takes a `Q8KBlock*`). The QKV block quantises once when all three are Q4_K with
equal `cols`, then issues three pre-quantised gemms.

| measurement | before | after |
|---|---|---|
| `layer_qkv` | 110.7 ms | **84.9 ms** |
| `layer_total` (84 layer-forwards) | 694.9 ms | **668.6 ms** |
| Nemotron pp16 (3 runs) | 43.5 | **45.2 / 44.9 / 44.8** |
| Nemotron tg1 | 13.7 | 13.7 |

Gates: Nemotron text gate (answers "Paris"), GigaChat gate, parity ALL PASS, suite
120/120, headers clean, warning-free fresh build. Row updated to 45.0 / 13.7.

Session total on this model: **40.2 -> 45.0 pp16 (+11.9%)** from three verified
changes: x8 gate/up, shared gate/up activations, shared QKV activations.

## llama's prefill approach, and what our prototype says about copying it

llama.cpp's profile on this box shows two distinct gemm paths: `ggml_gemm_q4_K_8x8_q8_K`
(28.7% of cycles) for Q4_K, and a **tinyBLAS-style tiled gemm**
(`tiled_run_microtile_avx2<16,...>`, `tiled_unpack_src0`, `tiled_repack_src0`,
`tinyBLAS_Q0_AVX`) for Q8_0/Q6_K. The latter is the llamafile GEMM: convert a
weight tile to bf16/f32, then an 8-16 row x 4 token register tile with pure FMA,
which can approach this box's fp32 peak (~662 GMAC/s) instead of int8 peak.

Prototype of that structure here (8-row tile, repack to F32 `[k][8]`, 8x4 FMA
microkernel, parity 2.7e-7):

| kernel | GMAC/s |
|---|---|
| committed tile | 281 |
| tiled F32 GEMM prototype | **89.7** |

The prototype is 3x *slower*, and the reason is structural: the per-tile repack
writes `cols x 8` floats (80 KB for a 2560-col row block) to earn only 8 rows x 16
tokens of MACs, so the repack -- not the FMA loop -- dominates. llama avoids this
with a **persistent repack cache** (its `tiled` module caches whole matrices) plus
a bf16 tile (half the bytes).

That is the shape of the remaining 2x: a persistent bf16/F16 interleaved weight
cache (4.4 GB for Nemotron gate+up) plus a blocked FMA gemm reading it, not a
per-call tile repack. The equivalent int8 idea -- a persistent interleaved cache --
is exactly what the shipped x8 path does, which is why that one worked and this
prototype does not.

## Falsified: persistent F16 cache + blocked FMA gemm (llama's tinyBLAS shape)

Built it as designed: load-time repack of gate/up to F16 `[tile][k][16]` (16 rows
interleaved per k, so one 64-byte line serves 16 rows for two k-steps), plus a
4-token block FMA gemm reading that cache with `vcvtph_ps`. Parity 2.6e-5.

| measurement | result |
|---|---|
| isolated, `ffn_gate` (52 MB cache, repeats back to back) | **371.7 GMAC/s** vs tile 272-281 -- a real +33% |
| **in-model gate/up stage** | **420 ms vs 145** -- 2.9x slower |
| whole prefill | 959 ms vs 669 |

The isolated win is a cache artefact: 52 MB of F16 fits the 90 MB L3, so the
harness measured cache-resident throughput. In-model each call streams the cache
from DRAM, and F16 costs **3.5x the bytes of Q4_K** (16 vs 4.5 bits/weight): 4.4 GB
per forward against 1.23 GB for the int8 layout, which is exactly why the
bottleneck moves to memory and the FMA advantage disappears.

The rule this leaves, and it is the same one the int8 x8 win obeyed: for
DRAM-bound prefill, **reduce bytes per weight first, then optimise the inner
loop**. Any fp32/bf16-domain kernel pays 2-3.5x the traffic and cannot win here.
Reverted.

## Chunk/threading/prefetch sweep: the x8 path is already at its ceiling

The remaining hypothesis was that the stage is memory-latency-bound at 8.3 GB/s of
47 GB/s available. Three direct tests, all in-model, same window:

| knob | gate/up stage |
|---|---|
| chunk = 64 rows (current) | **149.0 ms** |
| chunk = 128 rows | 168.1 |
| chunk = 256 rows | 213.2 |
| chunk = 512 rows | 208.4 |
| chunk = 1024 rows | 359.8 |
| 72 threads (SMT) instead of 36 | 164.3 (total 887 vs 675) |
| software prefetch, 2 blocks ahead | 148.3-150.3 (neutral) |

So the chunking is already at its optimum, SMT costs 10%, and the hardware
prefetcher already covers the sequential weight stream. Combined with the F16
result (3.5x the bytes -> 2.9x slower), the x8 configuration in the tree is at the
measured ceiling for this data layout on this CPU.

Session summary for this model: **40.2 -> 45.0 pp16 (+12%)**, all gated and
committed. The remaining 2x to llama.cpp was not reachable with the levers tested:
per-call repack, persistent F16 cache, integer re-scaling, chunk/thread/prefetch
tuning are each measured and closed.
