# GLM-5.3-Flash CUDA backend — what is implemented and verified here

Companion to `2026-12-08-glm5-cuda-plan.md`.  That note said no GPU kernels
existed; this one records what now exists, what was proved on this box, and what
the installation with the real checkpoint has to check.

**The 101.8 GB UD-IQ2_XXS checkpoint was not run and is not claimed to run on a
GPU.**  The only card here is an RTX 2080 Ti (11 GB, sm_75, CUDA 12.4).  Every
number below comes from checkpoints that fit in that VRAM.  The backend now has
host-resident expert streaming (`TINYCODER_GLM_STREAM=1`) for the checkpoint
that does not fit; the machinery is verified on small checkpoints, the 101.8 GB
checkpoint itself is not.

## Selection

`TINYCODER_GLM_CUDA=1` makes `Glm5Engine` load the CUDA backend
(`tinycoder::glm5gpu::Engine`) instead of dispatching to the CPU forward.  The
flag is opt-in and the CPU path is the default.  A GPU load failure is fatal
(`Glm5Engine::load` returns false with the reason) — the engine never silently
falls back to CPU under a GPU flag.  `Glm5Engine::usingCuda()` reports which path
is live.  One code path serves every geometry: the tiny 64-hidden oracle and the
real 4096-hidden / 64-head / MLA / MoE geometry differ only in the numbers.

## Weight store

Device-resident, per layer, built once at load from the GGUF mmap:

- **F32 tensors** are uploaded as F32 and read by the F32 kernels.  This is the
  verified path.
- **GGUF block types the engine's existing device GEMV already reads** stay
  quantised and go through `tinycoder::gpu::int8Gemv` / `int8GemvExpert`:
  Q4_K, Q5_K, Q6_K, Q8_0, Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS, plus
  IQ2_XXS and IQ1_S for the expert tensors (those two have only an
  expert-indexed kernel in this tree).
- **Everything else** (notably the dense IQ2_XXS projections of the real
  checkpoint, and F16/BF16) is dequantised to F32 once at upload.  Correct, but
  it grows VRAM — for the 101.8 GB checkpoint the dense tensors would become
  roughly 4x their 2-bit size, which is a second reason that checkpoint cannot
  be run here.  **Dense IQ2_XXS has no device kernel**: the 2-bit dense
  projections are F32 in VRAM, only the routed experts stay 2-bit.

The token embedding is never resident: its row is dequantised on the host per
token into a staging buffer and copied to the device.

With `TINYCODER_GLM_STREAM=1` the three routed-expert matrices per MoE layer
are moved out of the device store entirely — see the next section.

## Host-resident expert streaming (`TINYCODER_GLM_STREAM=1`)

Goal: run a checkpoint whose routed experts are far larger than VRAM on a
single card, without changing the math.  The routed experts are the only
weights a token touches sparsely, so they are the only ones that benefit.

**Resident vs streamed.**

| resident (uploaded once) | streamed (stay in the host GGUF mmap) |
|---|---|
| norms, `hc_*`, attention (KDA and MLA + indexer), dense FFN, shared expert, `lm_head`, router | `blk.*.ffn_gate_exps`, `blk.*.ffn_up_exps`, `blk.*.ffn_down_exps` |

The streamed tensors are read at their stored type.  A streamed expert tensor
must be F32 or a GGUF type the existing expert GEMV reads in place (Q4_K, Q5_K,
Q6_K, Q8_0, Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS, IQ2_XXS, IQ1_S); any
other type is refused at load with the tensor name (there is no
dequantise-while-streaming path).  The expert GEMV has kernels for the IQ2_XXS
gate/up and Q2_0 down types that the 101.8 GB checkpoint is reported to use
(confirm with `tools/glm5_census` on the actual file — it is not on this box).

**MMap stride.**  GGUF stores an expert tensor as one contiguous row block per
expert, so expert `e` starts at `host + e * rowsPer * rowBytes` and no
repacking is needed:

| tensor | rows per expert (`rowsPer`) | row width (`cols`) | per-expert bytes |
|---|---|---|---|
| `ffn_gate_exps` / `ffn_up_exps` | `ff_expert` | `n_embd` | `ff_expert * rowBytes` |
| `ffn_down_exps` | `n_embd` | `ff_expert` | `n_embd * rowBytes` |

`rowBytes = (cols / blockSize) * typeSize` for a quantised type and
`cols * 4` for F32; the block size (256 for the K-quants and most i-quants, 32
for Q8_0, 64 for Q2_0) is the same one the resident upload uses, so per-layer
strides are `n_experts * rowsPer * rowBytes`.  This is what makes the 46-layer /
288-expert geometry a per-layer loop rather than a special case.

**Cache and copies per token.**  Each MoE layer owns a device cache of
`stageSlots = max(TINYCODER_GLM_EXPERT_CACHE, top_k)` expert slots (three
matrices per slot).  One pinned host staging buffer is shared by all layers.
Per MoE layer and per token:

1. copy the router's top-k ids device→host (the one host round-trip the
   streamed path adds, ~4 bytes × k);
2. for each selected expert: hit → reuse its slot; miss → evict a slot that no
   hit this token needs (round-robin cursor) and copy its three matrices with
   three `cudaMemcpyAsync` calls from the pinned staging buffer;
3. wait for the copies once per batch, then run the **same**
   `int8GemvExpert` / `kExpertGemvF32` as the resident path, with the slot id
   as the expert index and a per-rank slot map on the device.

So a fully-missing token copies `top_k × (gate + up + down)` expert bytes in
`3 × top_k` DMA calls; a fully-hit token copies none.  `TINYCODER_GLM_EXPERT_CACHE=0`
means no reuse (every selected expert is copied every token); the default is
the top-k itself, so a token's whole selection fits one batch.  A cache
capacity between 1 and `top_k-1` processes the selection in batches of that
size and therefore streams every expert (that is the forced-eviction test
below).  `reset()` clears the slot maps; `Engine::bytesCopied()`,
`expertCopies()`, `stageMillis()` and `copyMillis()` expose the traffic and
timing.

When streaming is off, none of this code runs and the resident store is built
exactly as before.

## Kernels (all implemented; no device stubs)

| stage | kernel | notes |
|---|---|---|
| GEMV F32 | `kGemvF32` | one warp per row, 8 rows per block |
| GEMV quantised | `gpu::int8Gemv` (reused) | raw GGUF blocks, Q8_1 activation |
| per-head GEMV F32 | `kHeadGemvF32` | absorbed MLA `k_b` / `v_b`, one warp per row |
| expert GEMV | `kExpertGemvF32` / `gpu::int8GemvExpert` | device expert index, no host sync |
| RMSNorm (with/without weight) | `kRmsNorm` | double sum of squares, CPU order |
| LayerNorm + weight + bias | `kLayerNorm` | indexer key; double mean/var |
| L2 norm | `kKdaL2` | one thread per head, CPU summation order |
| SiLU·up, SwiGLU clamp, add | `kSiluMul`, `kSwigluClamp`, `kAddInto` | |
| mHC pre: 24-wide `hc_fn` matvec result → pre/post affine+sigmoid, 20-iteration Sinkhorn, `cur` | `kHcPre` | one block per token; thread 0 runs the 4x4 Sinkhorn in the CPU's statement order, then the block writes `cur` |
| mHC post | `kHcPost` | `out[dst] = cur*post[dst] + sum_src comb[dst][src]*residual[src]` |
| mHC mean | `kHcMean` | |
| KDA depthwise conv (kernel 4) | `kKdaConv` | three streams in one launch, state `[3][d_inner]` per stream on device |
| KDA gate/beta | `kKdaGate` | `-5*sigmoid(-(fb+dt_bias)*A)`, `sigmoid(beta)` |
| KDA delta-rule recurrence (128x128, 64 heads) | `kKdaState` | one block per head, one thread per state row → CPU-identical accumulation; state persists across calls |
| KDA output norm + sigmoid gate | `kKdaOutNorm` | |
| k-pool key pooling | `kPoolKey` | softmax over pool axis of gate+ape |
| indexer scores, top-k pools, tail mask | `kKpoolSelect` | lightning-indexer scores on device; selection + mask in one thread (tiny); mask in device memory |
| sparse MLA attention | `kMlaScores` | per-head scores over the visible mask, softmax, weighted latent sum |
| MoE router | `kMoeRouter` | sigmoid+bias, top-k, `2^-14` floor, `exp_scale` |
| MoE combine | `kMoeSum` | ranked expert order |
| final hc mean / out norm / lm_head | `kHcMean`, `kRmsNorm`, `kGemvF32`/`int8Gemv` | |

State the GPU path keeps on device and advances per token, exactly like the CPU
path: KDA conv state (3 per KDA layer), KDA recurrent state (`nh*hd*hd`), MLA
latent KV cache, per-token indexer keys/gates, completed pools and the position
counter.  `Glm5Engine::reset()` clears them.

## Verification on this box

Tool: `tinycoder_glm5_gpu`.  It runs the CPU reference (`Glm5Engine`) and the
CUDA backend on the same token list and prints both top-5 lists, the max
`|dlogit|`, and a two-call state-persistence check; it also rebuilds a
`Glm5Engine` with `TINYCODER_GLM_CUDA=1` and requires its logits to equal the
direct-API GPU logits bit for bit.  Gate: identical top-5 order and
`max |dlogit| < 1e-3`.

The tool also loads a second, streamed engine (`--stream-cache N`, default 1)
on the same tokens and compares it with the resident GPU store.  The streamed
path runs the same kernels over the same copied bytes, so its gate is
**bit-identical logits** (`max |dlogit| = 0`), not merely the same top-5; it also
re-checks the streamed logits against the CPU band.  `--stream-only` skips the
resident store, for a checkpoint that only fits streamed.

Checkpoints used (they already existed in `/tmp`; the box has no `gguf` python
module so `scripts/make_tiny_glm5_gguf.py` could not be re-run):

| # | checkpoint | tokens | top-5 (CPU = GPU) | max \|dlogit\| |
|---|---|---|---|---|
| a | `tiny-glm5.gguf`, 2 layers, F32, hidden 64 | 3 4 5 | 44, 13, 60, 31, 58 | **1.19e-7** |
| b | `tiny-glm5-sparse.gguf`, 8 layers, top-k 2, kpool 2, F32 | 3 4 5 6 7 8 9 10 | 21, 40, 62, 1, 18 | **1.19e-7** |
| c | `tiny-glm5-r4.gguf`, real dims (4096/64 heads/MLA/4 experts), 4 layers, top-k 32, kpool 4, hc-iters 20, F32 | 3 4 5 | 4, 11, 52, 25, 63 | **1.17e-5** |
| c' | same, 36-token prompt (9 completed pools > top-k 8, so pools are actually dropped) | 3 … 38 | 60, 52, 40, 6, 36 | **8.82e-6** |
| — | `tiny-glm5-hc20.gguf`, tiny with Sinkhorn 20 | 3 4 5 | 44, 13, 60, 31, 58 | 7.45e-8 |

Two-call state persistence (`forward({3})` then `forward({4,5,…})` vs one call)
matches within the same band: 8.94e-8 / 1.19e-7 / 1.55e-5 / 8.61e-6.

The check that ties the GPU to the *llama.cpp-verified* reference rather than to
ModelGlm5.cpp's copy of it: `--dump-gpu` writes the GPU logits in the same format
as `tools/glm5_forward_probe.cpp`, and on the tiny oracle the two differ by
**max |dlogit| = 1.20e-7** with the same top-5 (44, 13, 60, 31, 58).  The probe
is the file whose logits were pinned against llama.cpp in
`2026-12-07-glm5-next-text-support.md`.

VRAM held on the r4 geometry: **4273.9 MB weights + 20.4 MB state/scratch**
(B1-B4).  Streamed (cache 1, top-2) the same checkpoint is **3889.9 MB resident
+ 192.0 MB expert cache + 20.4 MB state** and 192 MB pinned host staging; the
384 MiB of routed experts that the resident path uploaded are gone.  On the
tiny oracle: 0.2 MB + 0.3 MB.

Timing, single run, no spread (this is a smoke number, not a benchmark row):
RTX 2080 Ti, decode one token per `forward()` call, fresh state, 2 warm-up
tokens.

| model | CPU | GPU |
|---|---|---|
| tiny 2-layer | 2418.0 tok/s (64 tokens) | **3328.6 tok/s** (64 tokens) |
| r4 real dims 4-layer | 8.4 tok/s (32 tokens) | **105.4 tok/s** (32 tokens) |

The CPU tiny column is noisy (two runs of the same binary printed 1717 and 2418
tok/s); the GPU column moved 3329-3546 over three runs.  Treat these as orders of
magnitude, not a benchmark.

The GPU path is per-token decode order even for a prompt (no batched prefill), so
its prefill throughput is decode throughput; that is a known limitation, not a
measurement.

### Host-resident expert streaming: streamed vs resident

The streamed path was run on the same tokens as the resident store on every
oracle here.  Gate: identical top-5 **and** bit-identical logits (streamed vs
resident — same bytes, same kernels), plus the streamed-vs-CPU band of the
resident test.  All rows pass.

| checkpoint | geometry | tokens | top-5 (reference = streamed) | streamed vs resident | streamed vs CPU | cache | expert copies/token | bytes/token |
|---|---|---|---|---|---|---|---|---|
| `tiny-glm5.gguf` | 2 layers, F32 | 3 4 5 | 44, 13, 60, 31, 58 | **0** | 1.19e-7 | 1 | 2 | 12,288 |
| `tiny-glm5-sparse.gguf` | 8 layers, top-k 2, F32 | 3…10 | 21, 40, 62, 1, 18 | **0** | 1.19e-7 | 1 | 14 | 86,016 |
| `tiny-glm5-r4.gguf` | 4 layers, 4096/64 heads/MLA, 4 experts, top-2 | 3 4 5 | 4, 11, 52, 25, 63 | **0** | 1.174e-5 | 1 | 2 | 201,326,592 |
| same | same, 10-token prompt (router churn) | 3…12 | 5, 0, 18, 2, 31 | **0** | 8.583e-6 | 1 | 2 | 201,326,592 |
| `tiny-glm5-r4-t4.gguf` | same, metadata patched to top-4 | 3 4 5 | 11, 4, 52, 18, 15 | **0** | 1.0669e-5 | 1 | 4 | 402,653,184 |
| `r4-Q4_K_M.gguf` | gate/up Q4_K, down Q6_K, top-2 | 3 4 5 | 15, 4, 18, 50, 63 | **0** | 0.07566 (tol 0.2) | 1 | 2 | 32,636,928 |
| same | 8-token prompt | 3…10 | 22, 11, 57, 44, 7 | **0** | 0.11514 (tol 0.2) | 0 | 2 | 32,636,928 |
| `r4-Q5_K_M.gguf` | gate/up Q5_K, down Q6_K, top-2 | 3 4 5 | 4, 15, 11, 18, 52 | **0** | 0.09371 (tol 0.2) | 0 | 2 | 36,831,232 |
| `tiny-glm5-r8e288.gguf` | 8 layers, **288 experts**, top-2, F32 | 3 4 5 | 52, 11, 4, 18, 61 | (stream-only) | 1.2755e-5 | 1 | 10 | 31,457,280 |
| `tiny-glm5-r8e288-t8.gguf` | same, metadata patched to **top-8** | 3 4 5 | 11, 52, 4, 61, 18 | (stream-only) | 8.3447e-6 | 1 | 40 | 125,829,120 |
| same | same, cache holds the whole top-8 | 3 4 5 | 11, 52, 4, 61, 18 | (stream-only) | 8.3447e-6 | 8 | 39.67 | 124,780,544 |

The r8e288 rows are `--stream-only`: the 10.2 GB resident store plus a second
engine does not fit 11 GB, so the streamed engine was gated against the CPU
reference in the same band (1.2755e-5, identical to the resident-vs-CPU number
measured in the earlier run).  The Q4_K/Q5_K rows use `--tol 0.2` because the
CPU-vs-GPU band on those files is ~1e-1 (the int8 activation dot, unchanged by
streaming); streamed-vs-resident is still bit-exact.  The two patched files are
copies of their oracles with only the `expert_used_count` metadata word changed
(2→8 and 2→4): `scripts/glm5_patch_expert_count.py` rewrites that fixed-width
value in place, so the expert *stride* arithmetic is the real 288-expert / top-8
one and the tensor payload is untouched.

Timing (single run each, no spread — smoke numbers, not benchmark rows):
RTX 2080 Ti, one token per `forward()`, fresh state, 2 warm-up tokens.  The
copy columns are per token and were measured across the timed loop.

| model | path | tok/s | bytes/token | host staging ms/tok | DMA ms/tok | DMA GB/s |
|---|---|---|---|---|---|---|
| r4 F32 4-layer | resident | 104.3-106.3 | — | — | — | — |
| r4 F32 4-layer | streamed, cache 1 | **18.0** | 201,326,592 (192 MiB) | 25.45-27.97 | 18.67-22.48 | 8.96-10.78 |
| r4 F32 4-layer | streamed, cache 0 | **22.6** | 201,326,592 (192 MiB) | 25.45 | 22.48 | 8.96 |
| r4 F32 4-layer, top-4 | streamed, cache 1 | **10.0** | 402,653,184 (384 MiB) | 52.94 | 38.50 | 10.46 |
| r4-Q4_K_M | resident | 260.5-261.2 | — | — | — | — |
| r4-Q4_K_M | streamed, cache 0 | **89.4** | 32,636,928 | 5.14 | 5.55 | 5.88 |
| r4-Q4_K_M | streamed, cache 1 | **76.4** | 32,636,928 | 4.17 | 5.56 | 5.87 |
| r4-Q5_K_M | resident | 251.6 | — | — | — | — |
| r4-Q5_K_M | streamed, cache 0 | **75.0** | 36,831,232 | 6.59 | 6.69 | 5.50 |
| r8e288-t8 | streamed, cache 1 | **15.8** | 125,829,120 | 18.47 | 28.80 | 4.37 |
| r8e288-t8 | streamed, cache 8 | **25.9** | 118,358,016 | 21.99 | 20.94 | 5.65 |
| tiny 2-layer | resident / cache 1 | 3492.5 / 2873.8 | 12,288 | — | — | — |
| tiny sparse 8-layer | resident / cache 1 | 1060.0 / 737.8 | 86,016 | — | — | — |

Two costs dominate and neither is the GEMV: the host `memcpy` from the GGUF
mmap into the pinned buffer (7-8 GB/s here) and the pinned→device DMA
(5-11 GB/s).  On the r4 F32 file the copy phase is ~35-45 ms of a ~44-55 ms
token, so streaming turns a 105 tok/s resident decode into 18-23 tok/s at
192 MiB/token.  A smaller cache is *slower* than 0 when it splits the top-k into
several batches (one sync + one staging pass per batch): cache 1 is 18.0 tok/s
against 22.6 for cache 0 at identical bytes.  Cache 8 on the top-8 geometry is
faster than cache 1 both because it avoids chunking and because the few hits
(37.62 loads/token against 40) skip copies.  These are single-run smoke
numbers; the PCIe link on this box is what limits them.

Reproduce (the probe prints every number above; `--timing-tokens` controls the
timed loop):

```bash
cmake --build build-2080 --target tinycoder_core tinycoder_glm5_gpu -j 20
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5.gguf --tokens 3,4,5 --stream-cache 1
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5-sparse.gguf --tokens 3,4,5,6,7,8,9,10 --stream-cache 1
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5-r4.gguf --tokens 3,4,5,6,7,8,9,10,11,12 --stream-cache 1 --timing-tokens 32
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5-r4.gguf --tokens 3,4,5 --stream-cache 0 --timing-tokens 32
./build-2080/tinycoder_glm5_gpu /tmp/r4-Q4_K_M.gguf --tol 0.2 --stream-cache 0 --timing-tokens 32
./build-2080/tinycoder_glm5_gpu /tmp/r4-Q5_K_M.gguf --tol 0.2 --stream-cache 0 --timing-tokens 32
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5-r8e288.gguf --stream-only --stream-cache 1 --timing-tokens 16
python scripts/glm5_patch_expert_count.py /tmp/tiny-glm5-r8e288.gguf /tmp/tiny-glm5-r8e288-t8.gguf --value 8
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5-r8e288-t8.gguf --stream-only --stream-cache 1 --timing-tokens 16
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5-r8e288-t8.gguf --stream-only --stream-cache 8 --timing-tokens 16
python scripts/glm5_patch_expert_count.py /tmp/tiny-glm5-r4.gguf /tmp/tiny-glm5-r4-t4.gguf --value 4
./build-2080/tinycoder_glm5_gpu /tmp/tiny-glm5-r4-t4.gguf --tokens 3,4,5 --stream-cache 1 --timing-tokens 16
```

### Quantised weights: top-5 and streamed bit-parity, not CPU logit parity

`tiny-glm5-r4q8.gguf` (Q8_0, real dims, 4 layers) loads with 1183.7 MB of device
weights and produces the same top-5 order as the CPU path (11, 4, 52, 25, 63)
but `max |dlogit| = 7.9e-2`.  That is the engine's int8 GEMV numerics — the
Q8_1 activation quantisation on top of already-Q8_0 weights — not an F32-dot
comparison.  So: the quantised store is functional and is the right default for
a model that only fits when quantised, but **only F32 storage is verified
against the CPU at the 1e-3 gate.**  Q4_K / Q5_K *expert* tensors were exercised
by the streaming work (gate/up Q4_K or Q5_K, down Q6_K): streamed-vs-resident is
bit-exact and streamed-vs-CPU agrees on top-5 with the resident path at ~0.08 /
0.09.  IQ2_XS, IQ2_S, IQ3_* and the IQ2_XXS / Q2_0 expert kernels were still not
exercised on any checkpoint on this box.

## Not verified here — the other installation must check

**Verified here.**  The resident and streamed backends agree bit for bit on the
tiny, sparse, 4-layer-real-dimension, 288-expert (top-2 and top-8) and Q4_K_M /
Q5_K_M oracles; the streamed path agrees with the CPU reference in the same band
as the resident one; the cache capacities 0/1/8, the batch path, the copy
timing, the warning-free build and the header check are all exercised above.

**Not verified here.**  The 101.8 GB UD-IQ2_XXS checkpoint was not run on a GPU:
it does not fit this 11 GB card even streamed (its dense tensors alone are
larger than the card once F32), and no multi-GPU sharding exists.  The rented
card must establish the items below; nothing about that checkpoint is claimed.

1. **VRAM first.**  The streamed path still uploads every non-expert tensor.
   On the real checkpoint the dense projections are IQ2_XXS, and **dense
   IQ2_XXS has no device kernel**, so they are dequantised to F32 at upload —
   roughly 4x their 2-bit size in VRAM.  The routed IQ2_XXS / Q2_0 experts stay
   quantised and stream.  The budget is
   `resident dense F32 + sum over MoE layers(cache_slots x (gate+up+down bytes)) + state + activations`;
   picking `TINYCODER_GLM_EXPERT_CACHE` is a VRAM decision, and 0 is the floor
   (no reuse, one transient batch per layer).  Watch `nvidia-smi` during the
   run, not just at load.
2. **Text gate before any timing**, per the repo rules:
   `scripts/glm5_gate.sh` on the same tree and checkpoint must pass first.  On
   this backend prompt tokens are processed one at a time (no batched prefill),
   so a gate prompt is streamed token by token; that is slow but it is the
   correctness gate, and a throughput number without it is worthless.
3. **Then timing** with the repo protocol (three runs, spread): tok/s,
   `Engine::bytesCopied()` per token, and the `stageMillis()` / `copyMillis()`
   split (host mmap→pinned `memcpy` vs pinned→device DMA).  The box here
   measures 5-11 GB/s DMA and 7-8 GB/s host staging; a rented PCIe 4/5 host
   should move both, and the cache should be sized until copies are amortised
   (or VRAM runs out).
4. **Check the actual expert types** with `tools/glm5_census` before the run: the
   streamed path accepts only F32 or a type `int8GemvExpert` reads in place
   (Q4_K/Q5_K/Q6_K/Q8_0/Q2_K/Q3_K/IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS/IQ2_XXS/IQ1_S,
   plus Q2_0 down).  Anything else makes the load refuse with the tensor name.
5. Long contexts: the device caches are sized for `max(maxSeqLen, 2048)`; the
   longest prompt verified here is 36 tokens.  A 2048-token run is unexercised.
6. `tinycoder_glm5_model` (the `Model::load` integration gate) still needs a
   checkpoint its context planner accepts — it refuses the 128-token tiny
   oracle on CPU and GPU alike.  Integration is verified at the `Glm5Engine`
   level (the env-flag check above).
7. The MTP block and vision tower are ignored, exactly as on the CPU path.

## Direct parity against llama.cpp (not through the CPU path)

The GPU probe was compared against `scripts/llama_oracle_logits.cpp` on the
same files, so this does not rely on the CPU reference agreeing with llama.cpp:

| oracle | tokens | top-5 GPU = llama.cpp | max |delta logit| |
|---|---|---|---|
| `tiny-glm5.gguf` (F32, 2 layers) | 3 4 5 | 44,13,60,31,58 | **1.1645e-5** |
| `tiny-glm5-sparse.gguf` (8 layers, top-k 2, kpool 2) | 3..10 | 21,40,62,1,18 | **1.5169e-5** |
| `tiny-glm5-r4.gguf` (real geometry, 4 layers) | 3 4 5 | 4,11,52,25,63 | **1.8025e-4** |

The residual is the same band as the CPU reference vs llama.cpp and comes from
accumulation order (warp-per-row vs ggml's kernels), not from different
semantics. Bit-exact equality across different kernels is not a meaningful
target; identical top-5 and this band are the gate. The 101.8 GB checkpoint and
the quantised (non-F32) GPU paths remain unverified on this box.

## Quantised weights vs llama.cpp: top-5, not logit parity

The K-quant files were produced with `llama-quantize` from the real-dimension F32
oracle and compared GPU, CPU and llama.cpp on the same token ids (the streamed
path is bit-identical to this resident GPU path; see the streaming table above):

| file | GPU top-5 | CPU top-5 | GPU vs CPU | CPU vs llama | GPU vs llama |
|---|---|---|---|---|---|
| `r4-Q4_K_M` | 15,4,18,50,63 | identical | 0.076 | 0.137 | 0.143 |
| `r4-Q5_K_M` | 4,15,11,18,52 | identical | 0.094 | 0.140 | 0.155 |
| `r4-Q6_K` | 4,11,52,25,51 | identical | 0.105 | 1.124 | 1.037 |

GPU and CPU agree on top-5 for every K-quant; the spread is the int8-activation
dot versus the float dot. llama.cpp is equally far from both because its
quantised GEMV also quantises activations, and with random tiny weights that
error amplifies. Exact numeric correspondence with llama.cpp therefore holds on
the **F32 path** (1e-5, verified). On quantised models the contract is top-5
semantics, and the real checkpoint's acceptance is the text gate, not a logit
comparison to llama. Replicating llama's per-type activation quantisation in the
CPU path would be needed for logit-level parity on quantised weights; it is not
implemented and is not claimed.
