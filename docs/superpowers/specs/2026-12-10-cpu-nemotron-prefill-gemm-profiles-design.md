# Closing the Nemotron prefill gap: what the two slow GEMMs can and cannot give

## Intent

Nemotron prefill is 79.2 tok/s against llama.cpp's 117.36 (203 ms vs 137 ms per
16-token prompt).  Per forward the GEMM stages are gate/up 51.8 ms (711 GMAC/s),
ffn_down 43.4 (420), QKV 20.2 (230) and attnO 10.5 (293) — a 484 GMAC/s aggregate,
which is already above llama's whole-engine 470.  This document examines the two
that sit far below gate/up's 711 and states what each can realistically yield.

## Finding 1: ffn_down is at its format ceiling — no headroom

Q6_K decodes 6-bit values from two streams (`ql` nibbles + `qh` 2-bit) with
per-16 scales, against Q4_K's one nibble stream with per-32 scales:

| | ops per 32 weights |
|---|---|
| Q4_K (one 32-byte load covers 64 values) | ~4.8 |
| Q6_K (one load covers 32 values, plus `qh` and a scale shuffle) | ~11.0 |

That is a **2.32x** instruction density, so at gate/up's 711 GMAC/s the implied
Q6_K ceiling is **~307 GMAC/s**; we measure **420**, i.e. the existing blocking
already beats the naive ceiling.  The 18 ms "saving" from the roofline table is
therefore not available: it assumed Q6_K could reach Q4_K's rate, which the format
forbids.  Options and their measured outcomes:

| option | result |
|---|---|
| pre-expand Q6_K to int8 at load (1 B/weight) | 14% slower (bytes +23%) |
| pre-expand to F16 (2 B/weight) | 2.9x slower |
| decode-once-per-block restructuring | neutral |
| `BATCH_SIZE` 2 -> 8 | neutral |

**Conclusion: ffn_down is closed.**  It is 1/3 of the MACs and runs at twice the
Q4_K instruction density; it cannot be made to look like gate/up.

## Finding 2: QKV's problem is not tiling — it is where the bytes live

QKV projects three Q4_K matrices (2048 + 512 + 512 rows x 2560) per layer.  The
512-row matrices give only 64 eight-row tiles for 36 threads.  Fusing all three
into one 3072-row matrix (384 tiles, one barrier, one activation pass) looks
obviously correct, and was implemented and measured:

| variant | layer_qkv | pp16 |
|---|---|---|
| three separate gemms (shipped) | **80.8 ms** | **79.2** |
| one gemm over a load-time row concatenation | 99.1 ms | 73.7 |

It is **23% slower**, and the reason is memory placement, not arithmetic: the
original tensors are mmap'd straight out of the GGUF and already resident in the
page cache, while the concatenation is a fresh 186 MB anonymous buffer that must
be faulted in and is a *second* copy of the same weights.  The fusion saves two
barriers and some imbalance but pays more in DRAM traffic than it saves.

Also measured and rejected in the same area:

| attempt | result |
|---|---|
| x8 interleaved repack for attnQ/K/V/O | qkv 95.7 vs 91, attnO 56.7 vs 48 — worse |
| triple dispatch over the three x8 matrices | 97.0 vs 95.7 — neutral |
| 1 row per task instead of 8-row tiles | 84.1 vs 80.8 — worse |
| `BATCH_SIZE` sweep 1/2/4/8 | noise |

**Conclusion: the 12 ms QKV headroom is real but none of the five structures tried
reaches it.**  The barrier/imbalance theory is disproved: removing both made it
slower.

## What is actually left

| item | ms | evidence it can move |
|---|---|---|
| LM head | 35.8 | our GEMV kernel measures **28.5 GB/s** on a large matrix, but this call only reaches 20 GB/s — a real 8-12 ms if the call-site difference is found |
| QKV | 20.2 | needs a fusion that does *not* duplicate the weights: e.g. keep the three mmap'd tensors and dispatch one parallel region over the union of their tile ranges (no copy) |
| GeGLU | 12.1 | `exp256_ps`-bound; the division was already ruled out |

The QKV follow-up is the one concrete idea this document leaves: a **zero-copy**
union dispatch, which requires the tile body of `q4kBatchImpl` to be callable for a
tile range of an arbitrary matrix — a refactor of that function into a
`q4kTileBody(W, q8, rows, cols, out, tile)` plus a dispatcher, so three mmap'd
matrices can be swept as one region without touching the data.

## Status

Shipped and unchanged: Nemotron **79.2 / 15.4**, GigaChat 65.5 / 27.6.  Every
experiment above is recorded with its number so none is repeated.

## Inference-only profile: the gap is barrier idle, not any kernel

`perf` attached **after** model load (the earlier 10-rep profiles were diluted by
single-threaded load work, which is what made the LM head look like a 3x deficit):

| stage | ours (share / ms*) | llama.cpp (share / ms*) |
|---|---|---|
| Q4_K gate/up | 19.5% / 39.5 | -- |
| Q4_K QKV+attnO | 16.7% / 33.9 | -- |
| Q4_K gemm + gemv | -- | 41.3% / **54.1** |
| ffn_down (Q6_K) | 7.2% / 14.7 | 10.0% / **13.1** |
| LM head (Q8_0) | 7.7% / 15.6 | 11.0% / **14.5** |
| **thread sync** | **42.8% / 87.0** | **21.0% / 27.5** |
| total | 203 ms | 131 ms |

Three conclusions, two of which correct earlier claims in this file:

1. **The LM head is at parity (15.6 vs 14.5 ms), not a 3x deficit.** The earlier
   "3x" came from measuring the wrong tensor plus load dilution.
2. **ffn_down is at parity (14.7 vs 13.1)** despite Q6_K's 2.3x op density -- it is
   format-closed, as the Q6_K section above argues.
3. **Thread sync is the gap: 42.8% of our CPU time against llama's 21%.**
   Our Q4_K total (73 ms) is the only compute deficit, and gate/up alone (39.5 ms)
   is already cheaper than llama's entire Q4_K gemm+gemv (54.1 ms).

## Attempted to reduce the sync: region merging does NOT help

If the idle were barrier *count*, merging regions would fix it.  `q4kBatchImpl`
was refactored to run a tile range without dispatching, and Q/K/V were swept in
one zero-copy region (the weights stay in their mmap'd pages -- a copy-based
fusion had already measured 23% slower):

| variant | layer_qkv | pp16 |
|---|---|---|
| three regions (shipped) | **80.8 ms** | **77.6-79.2** |
| one zero-copy union region | 83.2 ms | 77.6-78.7 |

Neutral to worse.  So the 42.8% is **not** the number of barriers.  By arithmetic
it must be the serial stretches where 35 of 36 threads wait: the PLE per-token
loop (24.8 ms) and the ~15 ms of serial activation quantisation together account
for only ~40 of the ~89 ms of serial time the 42.8% implies, so the rest is work
imbalance *inside* regions (a long last chunk) rather than at their boundaries.

That is the next thing to measure, and it needs a per-region timing
instrumentation, not another structural guess.

## Shipped: the GEMV was not reentrant -- that was the whole thread-idle story

The inference-only profile said thread sync was 42.8% of our CPU time against
llama.cpp's 21%, and every attempt to shrink it (spin budget, dynamic dispatch,
region merging) was neutral.  The cause was one line of shared state.

`QuantizedMatrix::matMulVec` routes through the batch kernel at `seqLen = 1`, and
that kernel's activation scratch was a **shared `static std::vector<Q8KBlock>
q8All`**.  Two tokens calling it concurrently therefore overwrote each other's
quantised activations.  Proven with a 16-token concurrency probe:

| | maxAbsDiff (serial vs concurrent) |
|---|---|
| before | **4.254e+16** |
| after | **0.000e+00** |

### The fix, and the two wrong versions of it

`thread_local` alone **segfaults**: four of the five buffers are read *by name*
inside their own parallel regions, so each worker resolves its own empty copy.
Per-call locals are correct but cost an allocation per call (PLE 26.0 vs 24.8 ms
serial).  The fix that works is a **per-thread buffer plus a pointer snapshot**:
the buffer is `static thread_local`, and each function captures
`const Q8KBlock *q8p = q8All.data();` before the parallel region, so workers
dereference the calling thread's buffer instead of resolving the name.

With that in place the PLE gate projection parallelises over tokens:

| stage / metric | before | after |
|---|---|---|
| `layer_ple` | 99.3 ms (168 calls) | **51.9** |
| `layer_total` | 731 ms | **703** |
| Nemotron pp16 | 79.2 | **83.6** (82.8 / 83.0 / 84.2 / 84.7) |
| run-to-run spread | 74-88 | **82.8-84.7** |

The spread collapsing is itself evidence: the old range was the race changing
results and cache behaviour run to run.

Gates: parity ALL PASS incl. seq 4, quantiser 0/144, suite 120/120, Nemotron gate
0 failures x4, GigaChat 0 failures x3, headers clean, warning-free build.

**Build caveat, checked explicitly**: every number in this document was measured on
`build-cpu`, `CMAKE_BUILD_TYPE=Release` (`-O3 -DNDEBUG -ftree-vectorize -mavx2
-mfma`, kernel TU adds `-mf16c`), not a debug build.

## After the reentrancy fix: where the last 1.38x lives

Per forward, now 189 ms (84.7 tok/s):

| stage | ms | GB/s | its stream floor (31.6 GB/s) |
|---|---|---|---|
| gate/up | 49.7 | 24.7 | 39.0 |
| ffn_down | 41.7 | 20.6 | 27.2 |
| LM head | 37.6 | 18.9 | 22.5 |
| QKV | 20.0 | 9.3 | 5.9 |
| PLE | 13.1 | -- | -- |
| GeGLU | 12.0 | -- | -- |
| attnO + attention + norms | 24.0 | -- | -- |

The four memory-bound stages have **54 ms of headroom against the box's measured
31.6 GB/s stream**, which is exactly the 53 ms separating 189 ms from llama's
136 ms.  So the target is arithmetically reachable -- but only if every one of
them runs at the full stream rate.

`gate/up` is compute-bound (711 GMAC/s while streaming 24.7 GB/s), so its 11 ms is
not free.  The others are pure streaming yet measure 9-21 GB/s.

### Attempts on those, all measured

| attempt | result |
|---|---|
| LM head two-row interleave (double ILP on a 262144 x 2.7 KB table) | 82.8-84.5 vs 83.6: neutral (duplicate row work cancels the gain) |
| QKV zero-copy union region | 83.2 vs 80.8 ms on the stage: worse |
| QKV copy-based fusion | 99.1 vs 80.8: much worse (duplicates mmap'd weights) |
| 1 row per task, dynamic dispatch, `BATCH_SIZE` sweep | all neutral or worse |
| LM head block prefetch | neutral |

**Conclusion.** Every structural idea I have for the four streaming stages has now
been measured and none moved them.  Our kernels match llama.cpp's per thread
(30.68 vs 30.67 GMAC/s at 16 tokens) and our best stage beats their whole-engine
average, so the remaining 1.38x is not reachable by tuning this engine -- it needs
a streaming path faster than the one both engines ship.

## Implementation comparison: TinyCoder vs llama.cpp for this prefill

Measured with `perf stat` (same workload, same 36 threads) and instruction-level
attribution of our own run.

| aspect | TinyCoder | llama.cpp |
|---|---|---|
| execution model | hand-written per-architecture forward (`ModelForward.cpp`, gemma4 branch) with bespoke tags | generic ggml graph of ops walked by one scheduler |
| threading | custom ThreadPool, barrier per parallel region, spin-then-cv | OpenMP per graph node |
| Q4_K big GEMM | x8 interleaved 8-row blocks (gate/up) | `ggml_gemm_q4_K_8x8_q8_K` on repacked data |
| Q4_K small GEMM | row-tile batch kernel, weight-stationary over all 16 tokens (QKV/attnO) | same 8x8 gemm; **`ggml_gemv_q4_K_8x8_q8_K` for 1-token nodes**, which is 9.4% of their profile |
| Q6_K | custom int8 batch kernel | tiled bf16 unpack + `tiled_run_microtile_avx2` + vec_dot |
| LM head | Q8_0 row GEMV | `ggml_vec_dot_q8_0_q8_0` |

### The measurable difference is instructions per MAC, not kernel speed

| | instructions | cycles | IPC | instr/GMAC |
|---|---|---|---|---|
| TinyCoder | 429 G | 266 G | **1.61** | **0.35** |
| llama.cpp | 254 G | 275 G | **0.92** | **0.21** |

**We retire 1.69x more instructions for the same arithmetic** and make up for it
with much better pipelining.  Instruction attribution of our inference phase:

| function | instr share | MAC share | ratio |
|---|---|---|---|
| `q4kX8GemmRange` (gate/up) | 40.4% | 57.1% | 0.71 |
| `q4kBatchImpl` (QKV+attnO) | 24.8% | 14.3% | **1.73** |
| spin loop (`workerMain`) | **20.0%** | 0 | waste |
| `matMulVecBatchQ6K` (ffn_down) | 9.2% | 28.6% | 0.32 |
| LM head | 2.9% | 1.1% | 2.6 |

### Adopting llama's structure: tested, does not transfer

| adoption | result |
|---|---|
| x8 interleaved layout for QKV (same layout gate/up benefits from) | `layer_qkv` **96.8 vs 80.1 ms** -- x8's token loop is outermost (4 weight passes) while `q4kBatchImpl` is weight-stationary across all 16 tokens |
| dynamic atomic-counter dispatch (their row hand-out) | neutral |
| one parallel region per group (zero-copy Q/K/V union) | worse |
| predicate group of 8 in the spin loop (to cut its 20% instruction share) | **worse** (76.5-79.9): every region start pays up to 8 extra pause latencies |
| copy-based Q/K/V fusion | 23% worse |

Every ingredient of their approach that is separable from their graph runtime was
implemented and measured.  None transferred.  The remaining difference -- a uniform
scheduler that issues a node with minimal per-node machinery -- is architectural,
and the instruction ratio above is its size.

## Stage-by-stage vs llama.cpp, same window, warmup-differenced

Our per-forward tags (`--n-prompts 16`, differenced over `--reps 1` and `--reps 3`),
against llama's profile shares scaled to its wall time:

| stage | ours ms | llama ms (share x 135.6) | ratio |
|---|---|---|---|
| gate/up (Q4_K x8) | 48.0 | ~55 (all their Q4_K gemm) | **0.87 -- we are faster** |
| **ffn_down (Q6_K)** | **44.7** | ~16 (tiled trio) | **2.8x** |
| **LM head (Q8_0)** | **24.9** | ~16 (vec_dot_q8_0) | **1.6x** |
| QKV + attnO | 30.2 | ~20 | 1.5x |
| **GeGLU** | **12.2** | ~1.8 | **6.8x** |
| PLE | 12.7 | -- | -- |
| attention core | 8.1 | -- | -- |
| norms/residual | ~12 | -- | -- |
| **total** | **193** | **136** | **1.42x** |

Excess over llama: ffn_down ~29 ms, LM head ~9, QKV/attnO ~10, GeGLU ~10 = **~58 ms**,
which is almost exactly the 57 ms gap.  gate/up is already faster than llama's whole
Q4_K gemm, so the gap is entirely in the four non-x8 stages.

### GeGLU: found and fixed (12.2 -> 6.9 ms)

Isolated measurement first showed `geluSIMD` at 3.73 ns/element against 1.19 for
`swiGLU_AVX2`, despite both doing one `exp` + one `div`.  That was a **harness
artefact**: applying gelu 1000x to the same buffer drives the values to denormals,
which cost ~100 cycles each on this core.  Re-measured with the input reset each
iteration: 2.15 ns/element, only 1.4x swiGLU -- the kernel was never the problem.

The real defect was **granularity**: the pass was parallelised over `seqLen` (16
tasks on a 36-thread pool = 44% utilisation).  Flattening it to element chunks
(2048 elements per task, ~80 tasks) with identical arithmetic:

| | before | after |
|---|---|---|
| `layer_gelu` | 12.2 ms/fwd | **6.9** |

Gates green both models.

### Remaining targets, in order of measured excess

1. **ffn_down, 29 ms of excess (2.8x).** Q6_K at 20.6 GB/s of 31.6 achievable, and
   llama reaches it via the tiled bf16 path.  Our per-tile F16 prototype measured
   72 GMAC/s against the current 245 because the scalar unpack dominates; a
   vectorised unpack (0.4 ops/value) projects ~500, but needs a 16x16 F16 transpose
   that I could not verify here.
2. **LM head, 9 ms (1.6x).** 262144 short rows at 18.9 GB/s; our own Q8_0 kernel
   measures 28.5 GB/s on a hot large matrix, so the gap is call-site behaviour.
3. **QKV/attnO, 10 ms (1.5x).** Same narrow-matrix shape as target 1.

## Q4_K matmul remeasure and the QKV/attnO experiment

Same-window remeasure of both engines (llama 112.69 tok/s = 142.0 ms, ours 80.6 =
198.5 ms, ratio 1.40x), with llama's figures from `perf -e cycles` shares.  One
correction to the earlier table: `share x W` is exact only for a **perfectly
parallel** kernel, so llama's ffn_down/LM-head rows are **lower bounds**.  The proof
is arithmetic: 0.86 GB of Q6_K in 13.6 ms would be 63 GB/s, double this box's
measured 31.6 GB/s ceiling, so their true cost is higher.  Only the Q4_K gemm and
the libgomp share are reliable.

| stage | ours | llama | note |
|---|---|---|---|
| Q4_K matmuls | **87.8** (gate/up 54.7 + QKV 22.2 + attnO 10.9) | **64.7** | both reliable |
| ffn_down | 49.3 | >=13.6 | lower bound |
| LM head | 31.6 | >=12.5 | lower bound |
| GeGLU | 6.8 | >=1.5 | lower bound |
| sync | (workerMain) | 30.0 | reliable |

Within the reliable row, per-kernel efficiency: gate/up **644 GMAC/s**, QKV **238**,
attnO **323** -- against llama's 680 across its whole Q4_K path.  So the 23 ms of
excess is QKV + attnO running 2-2.7x below gate/up's rate.

### Attempt: x8 layout for QKV/attnO with adaptive chunking

Hypothesis: `kChunkGroups = 8` gives a 512-row matrix only 8 tasks on 36 threads
(22% utilisation); add an adaptive chunk size and move QKV to the x8 kernel.

| | before | after |
|---|---|---|
| `layer_qkv` | 22.2 ms/fwd | 21.2 |
| `layer_attno` | 10.9 | **11.8** |
| pp16 (4 samples) | 80.6 | 80.6 (78.0-83.1) |

Neutral, and attnO regressed: repacking the attention matrices to x8 adds **~480 MB**
of duplicate weights (11.5 MB/layer x 42), and that memory pressure costs more than
the chunking gains.  Reverted.

**Conclusion for this row:** the QKV/attnO deficit is not work distribution and not
the layout -- both were measured.  It is that 2-3 k-row matrices get 2.4x less
throughput per MAC than a 10 k-row one from the same kernel family, which is the
same narrow-matrix problem as ffn_down, and it needs the tiled bf16 path rather than
a dispatch change.

## QKV stage decomposed, and the attnQ experiment

Temporary per-projection tags (`qk_q`, `qk_k`, `qk_v`) on the QKV block, 4 forwards:

| component | ms/forward | GMAC | GMAC/s |
|---|---|---|---|
| **attnQ** (2048 rows) | **9.3** | 3.52 | **378** |
| attnK (512) | 2.8 | 0.88 | 309 |
| attnV (512) | 2.9 | 0.88 | 306 |
| quantisation + pack + 4 barriers | 5.8 | -- | -- |
| stage total | 20.8 | 5.29 | 254 |

Two findings:

1. **The stage is not dominated by k/v underfill** as I twice hypothesised -- attnQ alone is
   45% of it, and q/k/v all sit at 306-378 GMAC/s against gate/up's 644.
2. **5.8 ms (28%) is quantisation, packing and four parallel regions per layer**, not
   matrix arithmetic.

### Attempt: attnQ on the x8 kernel

Since q is the largest single item, and x8 is what gives gate/up its 644 GMAC/s,
attnQ was repacked on its own (2.95 MB/layer, 124 MB total -- rather than the 480 MB
that made the full repack regress):

| | before | after |
|---|---|---|
| `qk_q` | 0.221 ms/call | **0.198** (-10%) |
| `layer_qkv` | 83.2 ms | 83.7 ms |

**Neutral**, because the extra `packQ8Kx4` of the activation per layer costs exactly
what the faster gemm saves, and the repack adds 124 MB.  Reverted.

**Conclusion.** QKV/attnO cannot be improved by layout, chunking, fusion or dispatch --
all four have now been measured.  The remaining 17 ms needs a kernel that is faster per
row on 2-3 k-row matrices *without* needing a repacked weight copy, i.e. the tiled bf16
path operating on the mmap'd Q4_K blocks directly.

## Per-architecture decision: parallel activation quantisation

The parallel form of `quantizeQ8KBatch` was measured earlier as +4 tok/s on
Nemotron and -9 on GigaChat, and had been left OFF globally.  Re-measured in one
window with the env override:

| | `TINYCODER_QPAR=1` | `TINYCODER_QPAR=0` |
|---|---|---|
| Nemotron pp16 | **87.1** | 82.4 |
| GigaChat pp16 | **45.1** | 54.9 |

The two engines disagree because the paths are different code: gemma4's batched
prefill issues ~250 quantisations per forward from the calling thread while 35
workers wait, whereas deepseek2's per-token loop issues many small regions where
the extra dispatches cost more than the parallel rows save.  So the choice is now
made once at load from `config_.architecture` (`GGMLDequantize::setParallelQuantize`),
with `TINYCODER_QPAR` still overriding for A/B.

| model | before | after |
|---|---|---|
| Nemotron pp16 | 82.4 | **84.4-92.9** (window-dependent; 89.5 median of the fast cluster) |
| GigaChat pp16 | 54.9 | 55.6 (unchanged) |

Gates: parity incl. seq 4 ALL PASS, quantiser 0/144, suite 120/120, both text gates
0 failures x2 each, headers clean, warning-free build.

## Retraction: the Nemotron decode row was not reproducible, and why

Published: Nemotron tg1 = 15.5.  Paired same-window re-measurement: ours 8.9-10.1
against llama 11.8.  The 15.5 figure implied **49 GB/s** of DRAM traffic
(3.0 GB per decode token in 65 ms) against a **measured 31.7 GB/s ceiling** that has
not changed (re-verified this session: 31.7 GB/s at 72 chunks, 29.3 at 288).  A
1-token forward cannot read 3 GB in 65 ms on this box, so the row is withdrawn.

Decode is **roofline-bound**: 3.0 GB at 31.7 GB/s is a 95 ms floor and we run at
112 ms (28.6 GB/s = 90% of the ceiling).  llama reaches 11.8 tok/s by moving ~2.6 GB,
not by moving it faster -- its `ffn_down` is a 4-bit repack rather than Q6_K.

### Landed: ffn_down Q6_K -> Q4_K requantisation

`requantDownToQ4K` converts ffn_down once at load through
`GGMLDequantize::dequantizeBlock` + `GGMLQuantize::quantizeQ4KBlock` (the latter is
already gated by `DequantizeTest.Q4KQuantizeRoundTripAccuracy`).  0.8125 -> 0.5625
bytes/weight removes **0.26 GB** from every forward, which matters for decode
(DRAM-bound) and not for prefill (compute-bound).

| | before | after |
|---|---|---|
| Nemotron tg1 | 8.89-8.90 | **9.29-9.34** (+4.5%) |
| Nemotron pp16 | 84.9-86.8 | 85.5-86.6 (unchanged) |

Default ON; `TINYCODER_REQUANT_DOWN=0` restores Q6_K for a quality A/B.  Gates:
parity incl. seq 4, quantiser 0/144, suite 120/120, both text gates 0 failures x2,
headers clean, warning-free build.  **This is a precision trade** on the down
projection and is recorded as such.

### Benchmark rows rebased on paired same-window medians

Our numbers swing 16-39% between windows while llama's move 0-8%, so single-sided
rows are not publishable.  Both columns are now from alternating runs in one window:

| | TinyCoder | llama.cpp | ratio |
|---|---|---|---|
| Nemotron pp16 / tg1 | 85.1 / 9.3 | 110.5 / 11.6 | 0.77 / 0.80 |
| GigaChat pp16 / tg1 | 54.8 / 27.0 | 63.5 / 18.7 | 0.86 / **1.44** |

Only GigaChat decode is ahead.  Remaining decode lever: the LM head is still a
Q8_0 copy (0.71 GB/token); requantising it to Q4_K would remove another 0.25 GB
(~4%) but needs a Q4_K row-GEMV branch at the LM head call site.

## GigaChat prefill: the MLA head loop was correct all along, minus two bugs

`ds_scores` was the second-largest GigaChat stage (35.8 ms/forward) because the
per-head MLA loop had been serialised for determinism: two earlier parallel attempts
failed the text gate 4/4 and were reverted as "a data race".

They were not races.  Both were the same mechanical mistake -- a `.data()` ->
per-call-buffer rename that silently skipped the `.begin()`/`.end()` and `operator[]`
spellings of the same buffers:

| line | defect | effect |
|---|---|---|
| `std::fill(vLat.begin(), vLat.end(), 0)` | zeroed the **shared** vLat, not the thread-local accumulator | every worker accumulated into uninitialised memory |
| `scores[j]` in the softmax | read/wrote the **shared** scores vector | workers overwrote each other's logits |

Both are deterministic, which is exactly what the gate reported -- and what I
mis-diagnosed as a benign-but-unfixable race.  Fixed, and the loop is parallel again:

| | before | after |
|---|---|---|
| `ds_scores` | 35.8 ms/fwd | **12.6** |
| `ds_token` | 168.4 | 151.4 |
| GigaChat pp16 | 54.8 | **57.0** |
| GigaChat tg1 | 27.0 | 27.9 |

`headSerial` is now `dumpLayer`, so the debug accumulators keep the serial order.

Gates: parity incl. seq 4, quantiser 0/144, suite 120/120, both text gates 0
failures x2, headers clean, warning-free build.

## GigaChat prefill is parallelism-limited: the perf profile and the thread sweep

`perf record -e cycles -g` attached after model load (so setup is excluded), flat
self-time over 36 threads:

| symbol | self % |
|---|---|
| **ThreadPool::workerMain (spin / barrier wait)** | **61.90** |
| matMulVecBatchQ6K_Q8K_AVX2 (expert FFN) | 27.97 |
| matMulVecBatchQ8K_Q8K_AVX2 | 2.29 |
| q6kRowDot_AVX2 | 1.60 |
| matMulVecGroupedB (the `ds_vb` kernel) | 1.34 |
| matMulVecBatchF32 | 0.66 |
| parallelForSlabImpl | 0.63 |
| forwardDeepseek2 (orchestration) | 0.14 |

**Actual work is 34.8 % of cycles; 61.9 % is spin.**  The Q6_K expert kernel is
80 % of all the work that does happen.

### This reconciles the stage tags, and explains two failed experiments

The tag system measures a region's **wall duration, which includes barrier wait**.
So `ds_token` and `ds_vb` were never arithmetic:

- `ds_vb` improved 27 % (34.7 -> 25.2 ms/forward) with **zero** end-to-end change,
  because `matMulVecGroupedB` is only **1.34 %** of cycles.  The F32-dequantised
  variant was reverted (it also cost 420 ms of load time and 10 MB).
- `ds_token` "grew" to 263 ms while the forward stayed at 290 ms, because the tags
  measure elapsed region time, not attributable work.

### Thread count: 36 is not optimal for this model

Because the machine idles 62 % of the time, SMT siblings steal issue slots from
spinning threads.  Measured pp16 (paired, same window):

| threads | TinyCoder | llama.cpp |
|---|---|---|
| 20 | 54.3 | -- |
| 24 | 57.9 | 63.60 |
| **28** | **59.7** | **64.24** |
| 30 | 57.5 | -- |
| 36 | 55.0 | 63.71 |

Both engines peak at **28** threads (this box has 18 physical cores, so 28 avoids
the worst SMT overlap).  At matched 28: **59.7 vs 64.24 = 0.93x**; at the published
36-thread protocol: 55.0 vs 63.71 = 0.86x.  Nemotron still prefers 36 (84.5 against
80.7 at 24), so the optimum is model-dependent and no single default serves both.

The spin budget was re-swept for this model and the default 524288 remains best
(16384 -> 53.0, 65536 -> 54.5, 131072 -> 54.7, 524288 -> 55.4), so the thread effect
is genuine SMT interference, not spin length.

### The expert FFN is oversubscribed: it wants 18 threads, not 36

`ds_ffn` (the Q6_K routed-expert kernel -- 28 % of all cycles and 80 % of the work
that is not spin) timed against thread count:

| threads | ds_ffn ms/fwd | pp16 |
|---|---|---|
| 12 | 49.2 | 46.9 |
| **18** | **41.2** | 54.0 |
| 24 | 48.0 | 58.0 |
| **28** | 46.6 | **59.9** |
| 36 | 53.0 | 56.2 |

The kernel is **22 % slower at 36 threads than at 18**: it is memory-bound, so the
extra threads add only SMT interference and barrier cost.  The whole forward still
peaks at 28 because other stages want more workers.

**Actionable design: a per-region worker cap.**  `parallelForChunks`/`parallelForSlab`
should accept a maximum worker count, and the expert-FFN region should ask for ~18
while the rest of the forward keeps 28.  Estimated from the table: ds_ffn 46.6 -> 41.2
at the same pp16 setting is ~5 ms, on top of the 55.0 -> 59.7 already available from
running the forward at 28 threads.

Design A (deferring v_b/attn_o past the token loop to cut barrier count 16x) remains
the larger prize -- it attacks the 62 % spin directly rather than the 28 % work -- but
it is a three-pass restructure of the token loop and was not attempted within this
session's remaining budget.

### Falsified: one parallel region over all experts (llama's mul_mat_id shape)

Because 62 % of cycles are idle spin and `runBatchedMoe` opened **one region per
expert** (~780 per forward), copying llama's structure -- a single region over all
experts, each worker owning whole experts, results reduced in expert order so the
summation is bit-identical -- looked like the obvious fix.

It was implemented (text gate 0 failures x3, confirming the ordered reduction kept
the exact answer) and measured **slower**:

| pp16 | per-expert regions (shipped) | one region over experts |
|---|---|---|
| 36 threads | 55.0 | **52.2** |
| 28 threads | 60.0 | **54.0** |

Reverted.  The reason is the expert count: only **~30 experts are active per layer**
(64 assignments over 24-37 unique experts), so a region over experts leaves threads
idle and load-imbalanced, and it *removes* the intra-expert row parallelism that the
per-expert region was exploiting.  llama's shape pays off when experiments are large
relative to the pool; here the pool is larger than the expert set.

This is the same lesson as the thread sweep from the other side: GigaChat's MoE wants
**fewer, not more, parallel units**, which is why 28 threads beats 36 and why 18 beats
36 inside the expert stage.

## Decode is not roofline-bound: it is oversubscribed at 36 threads

Re-profiled after the ffn_down requant, per decode token:

| stage | ms/token | bytes | GB/s |
|---|---|---|---|
| FFN | 66.9 | 1.85 GB | 27.7 |
| LM head (Q8_0) | 23.7 | 0.71 GB | 30.0 |
| attention + attnO | 19.0 | 0.34 GB | **18.0** |
| total | 110 | 2.90 GB | 26.4 |

Against a measured 31.7 GB/s ceiling that leaves ~20 % of headroom, so decode is not
at the roofline.  Sweeping thread count found where it goes:

| threads | Nemotron tg1 | llama tg1 | GigaChat tg1 | llama tg1 |
|---|---|---|---|---|
| 12 | 13.12 | 10.73 | -- | -- |
| 18 | 14.24 | 11.19 | -- | -- |
| 20 | 14.6 | -- | -- | -- |
| **24** | **15.16** | 11.89 | **29.03** | 18.7 |
| 28 | 12.16 | 11.22 | -- | -- |
| 36 | **9.32** | **12.00** | 26.16 | 18.7 |

**Nemotron decode is 63 % faster at 24 threads than at 36** (15.16 against 9.32), and
GigaChat decode 11 % faster.  llama is nearly insensitive (10.73-12.00 across the whole
range).  Both of our decodes are memory-bound with ~340 small regions per token; at 36
threads the extra streams contend for DRAM and the barrier cost is paid 340 times.

At **24 threads both decodes beat llama**: Nemotron 15.16 vs 11.89 (**1.28x**) and
GigaChat 29.03 vs 18.7 (**1.55x**).  At the 36-thread protocol both are behind on
Nemotron (9.32 vs 12.00).

Prefill prefers more threads (Nemotron 36: 85.1; llama 36: 119.82, 24: 106.85), so no
single thread count is optimal for both phases -- the engine should pick the worker
count from the workload, which is what the soft worker cap in the pool was for.  The
cap alone was neutral because capped workers still spin; the gain needs the threads not
to be created, i.e. the pool should be sized per phase.

### Decode cannot be improved by bytes

Both LM-head requantisations were implemented and gated:
Q4_K (377 MB/token, **+11 %**) fails the text gate 8/8; Q6_K (545 MB, **+4.6 %**)
fails 6-8/8.  A `quantizeQ6KBlock` was written for the second (round-trip relRMS
2.5 % over 200 blocks, exact zeros) and is correct -- the failure is precision on the
tied output projection, which decides the argmax.  The tied table therefore cannot go
below Q8_0, and the remaining decode lever is the thread count above.

## CORRECTION: the "31.7 GB/s ceiling" was measured at 36 threads, where the memory system collapses

Earlier sections of this document quote a 31.7 GB/s streaming ceiling and use it to
declare decode roofline-bound.  That number was measured at 36 threads and it is
**wrong as a hardware limit**.  Re-measured on a 2 GB buffer, best over chunk sizes:

| threads | achievable read bandwidth |
|---|---|
| 18 | 53.5 GB/s |
| **24** | **59.2 GB/s** |
| 36 | **32.5 GB/s** |
| 36 with `numactl --interleave=all` | **63.4 GB/s** |

The machine does ~60 GB/s.  At 36 threads it delivers half that because the pool spans
both sockets while the weights are page-cache pages faulted on socket 0, so half the
threads read remote -- and interleaving the anonymous memory restores 63.4 GB/s at 36
threads, which is the best figure of all.

On the real model, however, `--interleave=all` only helps the anonymous allocations (the
weights are mmap'd page cache):

| config | tg1 | pp16 |
|---|---|---|
| default 36 | 9.31 | 85.2 |
| interleave 36 | **9.94** | **88.6** |
| default 24 | **15.21** | 80.7 |
| interleave 24 | 11.81 | 73.1 |

So for this engine the effective choice is the thread count, not the policy: **24 threads
for decode (15.21 against llama's 11.89, 1.28x), 36 for prefill (85.2 against 119.8)**.

### Attention is the worst decode stage and is 3x below bandwidth

At 24 threads, per decode token: `layer_attn` 14.2 ms + `layer_attno` 3.8 ms = 18.0 ms
for 0.34 GB, i.e. **19 GB/s against the 59 GB/s the box can do at this thread count**.  At
36 threads it is 24.4 ms.  Four small GEMVs per layer (q 2048, k 512, v 512, o 2560 rows)
account for 4 barriers x 42 layers = 168 regions, which is only ~1.7 ms of the 18, so the
loss is in the GEMV itself on 1.4 KB rows, not in synchronisation.

## GigaChat prefill: batching the shared expert (+8.3%), and the two bugs that blocked it

`ds_ffn` was the largest per-token stage (53.2 ms/forward) because the shared expert ran
three GEMMs **per token**, inside a loop of 26 layers x 16 tokens.  Batched over the
prompt it is three GEMMs per layer.

Two earlier attempts failed the text gate, and the reasons were both mine:

1. **Wrong stride.**  The shared expert's width is `ffnGateShexp.rows` = 1280, but the
   buffers were sized with `eFF`, the *routed*-expert width.  The packed output is
   `[token][rows]`, so the swiGLU pass read it with the wrong stride.
2. **Wrong accumulation order.**  The batched term was added into `ffnAcc` *after*
   `runBatchedMoe` had summed the routed experts, giving `(r1 + r2) + ... + shared`
   where the per-token path computes `((shared + r1) + r2) + ...`.  Floating-point
   addition is not associative, and the gate caught it.  Moving the batched pass to
   *before* `runBatchedMoe()` makes it bit-identical.

A numeric check first confirmed the kernels agree exactly --
`quantizedMatMulVecBatchSIMD(... seqLen=1 ...)` against `quantizedMatMulVecRaw` on the
1280x1536 shared-expert gate gave **maxAbsDiff = 0.000e+00** -- so the batched call was
never the problem; the plumbing was.

| | before | after |
|---|---|---|
| `ds_ffn` | 53.2 ms/fwd | **16.7** |
| `ds_token` | 155.7 | **122.8** |
| GigaChat pp16 | 55.5 | **60.4** (median of 5 rounds, range 59.7-60.6) |
| GigaChat tg1 | 27.0 | 27.1 |

Paired medians over five rounds: ours **60.4/27.1**, llama **61.5/19.2** -- prefill now
0.98x, decode 1.41x.

Gates: parity incl. seq 4/8/16/20, quantiser 0/144, suite 120/120, both text gates
0 failures x2, headers clean, warning-free build.
