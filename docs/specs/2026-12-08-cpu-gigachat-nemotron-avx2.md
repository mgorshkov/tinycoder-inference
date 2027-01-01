# CPU AVX2 optimization: GigaChat3.1 (deepseek2) and Nemotron-3.5 (gemma4)

Status: **implemented and measured** on the reference box (2x Xeon E5-2686 v4,
36 threads, no GPU). The two rows are published in
[`benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md`](../../benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md).

Scope accepted by the task: **AVX2 only**. `ENABLE_AVX512=OFF`; the E5-2686 v4
has no AVX-512, and the CMake tree already keeps the AVX-512 TU for hosts that
do.

## Protocol

```bash
TINYCODER_GPU=0 TINYCODER_NUMA=off ./build-cpu/benchmarks/tinycoder_bench \
  --model <checkpoint> --n-prompts 16 --n-gen 1 --reps 1 --threads 36
```

The table protocol is pp16/tg1; no other sequence length is used here.
llama.cpp is the CPU-only build `4663f9c`,
`llama-bench -p 16 -n 1 -t 36 -ngl 0 -r 3` and `-p 512 -n 128 -r 1`, measured
on the same box in the same session. `/usr/bin/time -v` reported **0 file-system
inputs** for the engine runs, i.e. both checkpoints were page-cache resident; a
cold pass over the NFS mount is slower and is not a result.

## Result

pp16/tg1 only (the CPU table's protocol; no canonical numbers are mixed in).

| model | round 1 | round 2 | round 3 | **round 4** | llama.cpp CPU | vs llama |
|---|---|---|---|---|---|---|
| GigaChat3.1-10B-A1.8B q6_K | 28.6 / 19.3 | 29.5 / 19.9 | 32.6 / 20.3 | **38.6 / 22.7** | 64.52 / 18.51 | decode **22% faster**, prefill 1.67x behind |
| NVIDIA-Nemotron-3.5-Bolt-E4B Q4_K_M | 24.1 / 12.1 | 31.4 / 12.2 | 32.8 / 11.9 | **39.9 / 14.0** | 114.47 / 12.72 | decode **10% faster (roofline)**, prefill 2.87x behind |

Latest engine runs (three processes, same window as llama): GigaChat `pp16`
38.5 / 38.6 / 38.9, `tg1` 22.69 / 22.51 / 22.82; Nemotron `pp16` 39.8 / 39.9 / 40.1,
`tg1` 14.04 / 12.50 / 14.04. llama.cpp `-r 3`: 64.52 +/- 1.73 / 18.51 +/- 0.07 and
114.47 +/- 3.98 / 12.72 +/- 0.08.

**GigaChat decode now beats llama.cpp on every run; both prefill columns are still
behind.** Nemotron decode is at the memory roofline and is not a candidate for
further work without changing the weight format.

## Second round: batch kernel, parity gate, and projection batching

1. **`tools/cpu_batch_parity.cpp`** (CPU-only, built in both trees): per
   `(type, rows, cols, seqlen)` gate for `quantizedMatMulVecBatchSIMD` against an
   fp64 dot over the engine's dequantized rows. Activations are chosen so Q8_K/Q8_0
   represent them exactly (per-block max 127/128), which makes the gate sharp:
   Q4_K ~1.5e-7, Q6_K ~2e-7 at seq 1/8/16/64. A `--tolerance 1e-9` run fails, so
   the gate has teeth. This is the first tool that reached the CPU batch path.
2. **Q4_K batch-dot rewrite**: the weight-stationary tile path now keeps one
   `Vector256` accumulator per `(row, token)` and horizontal-sums once at store;
   the seqLen==1 path does the same per row. Parity unchanged (~1e-7). Nemotron
   pp16 24.1 -> **31.4** (+30%); GigaChat was Q6_K-heavy and flat on this change.
3. **GigaChat attention projections batched over the prompt**: `attnQ` and
   `mlaKvA` are read once per layer instead of once per token (q stride is
   `NH*(nope+rope)`, 6144, not `NH*(lora+rope)` -- getting that wrong passed the
   probe and failed the text gate, which is why the gate is run before publishing).
   pp16 28.4 -> **29.7**; decode 19.3 -> 20.5.
4. **Falsified: llama-style int16 sub-block scaling** in the Q4_K batch path.
   It broke parity for `seq>1` and measured only 159 vs 154 GMAC/s at seq16
   (3.5%), so it was reverted. The 2.3x gap to llama.cpp's vec_dot is not the
   fp32 conversion; the remaining suspects are the weight-setup cost per tile and
   the per-token activation reload.

## Where the time went (measured)

### Nemotron, before

`TINYCODER_PROFILE=1` over one warmup + one rep (pp16 + tg1):

| stage | time |
|---|---|
| `matMulVecFusedGateUp_Batch` | **3 039 ms of ~4 400 ms** |
| `deqMatMulVecF16_Batch` (attnO + ffnDown) | 359 ms |
| prefill LM head | 156 ms |
| `matMulVecBatchQ3K` / `Q4K` | 175 / 42 ms |

`matMulVecBatchQuantized` sent Q4_K/Q6_K prefill to the **scalar float
dequant-dot per (row, token)**: the matrix was re-read for every token and the
dot was not the int8 kernel. The int8 AVX2 batch kernels already existed and
already handled `seqLen > 1`; they were simply not in the dispatch.

### Nemotron, after (per token, pp1 profile)

| stage | ms |
|---|---|
| FFN gate+up (Q4_K) | 48.4 |
| FFN down (Q6_K/Q4_K) | 28.6 |
| attention block (QKV + attnO + norms) | 18.0 |
| tied LM head | 24.6 |
| Q3_K residual/other | ~6 |
| per-layer input block | 3 |

The fused **scalar** `matMulVecFusedQKV` was replaced by per-matrix int8 GEMVs
(26 ms/token → 4 ms by profile); it was only fast for Q2_K.

### GigaChat, before

`ds2_*` stage scopes, per token: routed experts ~229 ms, absorbed-MLA per-head
block ~80 ms, LM head 25 ms. The expert and per-head GEMVs copied each 3-D slice
into a scratch `QuantizedMatrix` first; on cold DRAM that copy runs at ~2 GB/s
and touches the same bytes as the dot, so it was most of the cost (measured
0.73 ms/call against 0.078 ms for the kernel on the same buffer).

The attention score loop called `floatToHalf`/`halfToFloat` **inside the
cached-position loop** (576 conversions per position per head), and the
per-head `kb`/`vb` GEMVs were 64 separate dispatches per layer.

### GigaChat, after (per token, pp1 profile)

| stage | ms |
|---|---|
| MLA block (kb grouped 5.7 + scores 4 + vb 12 + attnO 7) | ~29 |
| FFN / MoE (routed + shared) | 27 |
| LM head (tiled Q8_K) | 8 |
| dense projections | 8 |

## Changes, each measured

The deltas below were taken in sequence while the host load moved; they show which
change moved which stage, not a calibrated end-to-end speedup. The end-to-end result
is the quiet-window table above.

1. **CPU-only link stubs for gemma4** (`Gemma4GpuStub.cpp`). A `-DENABLE_CUDA=OFF`
   build could not link `tinycoder_bench` at all: the gemma4 GPU entry points had
   no no-CUDA definitions. Prerequisite, not an optimization.
2. **Batch prefill through the AVX2 int8 kernels.**
   `matMulVecBatchSIMD` became `seqLen`-aware and
   `quantizedMatMulVecBatchSIMD` exposes it; `matMulVecBatchQuantized` now
   routes Q4_K/Q6_K/Q5_K/Q3_K/Q8_0/F32 through it before its scalar fallback.
   A weight block is decoded once per (row, block) and reused across the batch,
   and the matrix is read once per batch instead of once per token.
   Nemotron pp16 7.6 → 22.2 tok/s. The change is shared, so two unaffected rows
   were re-measured against the file: 1.5B q2_k 84.1/35.23 → **90.5/45.20** and
   4B Q4_K_M 8.7/5.99 → **12.8/6.79** (table → this tree, same protocol).
3. **Native quantized GEMV instead of the F16 twins** in the gemma4 forward
   (attnO and ffnDown, prefill and decode). The F16 twin is 2-3.6x the bytes and
   uses FMA rather than the int8 dot; it remains the fallback for a type with no
   vector kernel. Together with (2) it removed `deqMatMulVecF16_Batch` from the
   profile entirely.
4. **No-copy GEMV for 3-D slices** (`quantizedMatMulVecRaw`). Used by GigaChat's
   `attn_k_b`, `attn_v_b` and routed-expert projections. GigaChat decode
   3.26 → 7.25 tok/s, prefill 3.2 → 12.1.
5. **One-time fp16 query rounding + SIMD score dot** in the absorbed-MLA loop,
   and the **tiled Q8_K LM head** for the pre-quantized 128k-row head. GigaChat
   decode 7.25 → 10.89, prefill 15.9.
6. **Grouped GEMV for the per-head MLA slices** (`matMulVecBatchGrouped_SIMD`,
   Q8_0 and Q6_K): one dispatch over `nGroups * rowsPer` rows instead of 64 small
   dispatches per layer, with the per-group activation quantized once.
   GigaChat decode 10.89 → 15.35, prefill 25.7.
7. **Nemotron decode:** per-matrix int8 QKV instead of the fused scalar
   (26 → ~4 ms/token), the tied Q8_K LM head through the register-tiled
   `matMulVecBatchQ8K_SIMD` (48.6 → 24.6 ms/token), and the final-logit softcap
   (262k `tanh` per token) parallelized over slabs.
8. **Removed an unconditional `[attn0] ...` `fprintf`** on layer 0's attention
   (per forward), left over from the gemma4 investigation.

## Third round: prompt-level MoE, batching the per-layer projection, CPU-only tests

1. **Batched MoE for prompt prefill** (`forwardDeepseek2`, `n > 1`): the per-token
   expert GEMVs are deferred; after the token loop each distinct selected expert
   runs one batched gate/up/down over all tokens that chose it, and the weighted
   results are scattered back. The shared expert stays per token and its output is
   accumulated before the routed experts (so the residual add moves after the
   loop). `TINYCODER_MLA_SLOWEX`/`NOROUTED` keep the per-token path. GigaChat pp16
   29.7 -> **32.7**; the gain is bounded because 16 tokens make 64 selections over
   64 experts (~41 distinct), so weight reuse is only ~1.6x.
2. **`per_layer_model_proj` batched over the prompt**: the 110 MB F32 projection was
   read once per token (1.7 GB per 16-token prefill); the batch GEMM reads it once.
   Nemotron pp16 31.4 -> **32.8**.
3. **CPU-only test build**: `Deepseek2GpuTest.cpp` / `Gemma4GpuTest.cpp` are now
   added to `tinycoder_test` only when `ENABLE_CUDA`; four CUDA-only helpers in
   `GPUCpuCompareTest.cpp` are marked `[[maybe_unused]]`. `-DENABLE_CUDA=OFF` now
   builds the suite, so the text gate runs from `build-cpu/` (`120 passed`,
   both checkpoints answer "Paris").

## Fourth round: MLA attention vectorization, and a falsified grouped decode

1. **`vLat` AVX2 axpy**: the absorbed-MLA value accumulation was a scalar
   `vLat[d] += wj * cr[d]` per cached position; `scaledAddSIMD` (FMA) replaces it.
2. **YaRN cos/sin cached per position**: the frequency base is precomputed once and
   the 32 `(cos,sin)` pairs once per token, then reused for K and all 32 query heads
   (the old loop called `pow`/`cos`/`sin` per (head, position), ~26k pairs/token).
   Together these moved GigaChat `tg1` 20.3 -> **21.0** at bench time, 20.6 in the
   published window.
3. **Falsified: expert-indexed grouped GEMV for decode.** The plumbing
   (`groupIdx` through `matMulVecBatchGrouped_SIMD`) works, but the grouped Q6_K
   branch uses the scalar `dotProductQ6_K_Q8K` per row, not the AVX2 kernel:
   decode fell 20.3 -> 14.5 tok/s. Reverted; it needs an AVX2 Q6_K row dot inside
   the grouped kernel before it can pay.

## Fifth round: Q6_K tile tuning, and what still limits it

`matMulVecBatchQ6K_Q8K_AVX2` used an 8-row tile, i.e. up to 8 x seqLen = 128
`__m256` accumulators per tile, which spill. Sweeping the tile on the real shapes:
8 rows = 126.9 GMAC/s (`ffn_down`, 2560x10240 seq16), 4 = 142.1, **2 = 154.5
(+22%)**, 1 = 146.0; the 6144x1536 query shape goes 189 -> **211**. The Q4_K
kernel stays at 8 rows (4 was slower: 182 vs 190 GMAC/s). The model's pp16 is
flat within noise because gate/up (Q4_K), attention, the LM head and PLE now
account for most of it.

The remaining 2.5x to llama.cpp's ~390 GMAC/s is the **tile shape, not the dot**:
our kernels keep one accumulator per (row, token) in memory across all blocks and
spill. A register-blocked micro-tile (2 rows x 2 tokens, four accumulators in
registers, weight block re-read per token pair from L1) is the next step; the
weight-stationary layout that reads each block once costs the accumulator spills
that this data measures.

## Sixth round: vectorized activations (the hidden FFN cost)

`Model::geluInPlace` was a scalar loop with one `std::tanh` per element, and the
"AVX2" SiLU/SwiGLU helpers stored each vector to the stack and called `std::exp`
per lane. At pp16 the Gemma4 FFN runs GeGLU over 16 x 10240 x 42 elements, i.e.
**6.9M scalar tanh calls per prefill**; the profile showed ~143 ms of FFN time
outside gate/up/down.

Added an AVX2 `exp` (range reduction + degree-6 polynomial, ~1e-7 relative) and
vector `tanh`, `gelu`, `silu`, `swiGLU`; wired them into `geluInPlace` and the
GigaChat dense/MoE/SwiGLU paths. Nemotron pp16 **32.8 -> 39.9 (+22%)**, decode
11.9 -> 12.6; GigaChat pp16 33.3 -> 34.1, decode 21.0 -> 21.1. Both text gates
pass, so the approximation is within what the model's answer tolerates.

## Falsified: batching the Gemma4 per-layer-input projections

After the activation win the profile put `layer_ple` at ~51 ms of a 399 ms
Nemotron pp16, so the two 256-row projections (`perLayerInpGate` 256x2560,
`perLayerProj` 2560x256) were batched over the prompt with
`matMulVecBatchQuantized`, phase-split into norm+residual / gate+GELU / project /
post-norm+scale. Result: **39.4 tok/s vs 40.1**, and the sampled answer stopped
after 4 tokens (the gate's keyword was present but the 5-token minimum failed).
Reverted. The per-token GEMVs were already cheap: the matrices stay in L1 across
the 16 tokens, and the batch kernel's advantage is weight traffic, which was not
the cost here.

## Post-activation profile and the next lever

Nemotron pp16 after the activation win is ~399 ms: FFN ~312 (gate/up 97, PLE 51,
Q6_K down ~60, Q3K/Q4K 38), **attention ~106**, LM head 27. Attention splits as
QKV projections **54 ms**, attnO 23, attentionFused 9, post-attn 4, KV/RoPE 1.

The QKV number is out of line with its math: 2.1 GMAC at the wide-shape rate would
be ~8 ms. The 512/1024-row matrices measure 54-65 GMAC/s against 263 GMAC/s for the
10240-row gate, and sweeping the Q4_K row tile to 2 gained only ~5% on the short
shapes while losing 12% on the wide one. That points at a **~0.2 ms fixed cost per
call** (dispatch/ramp), not tiling: three projections per layer x 42 layers is
~25 ms of fixed cost. Fusing Q/K/V into one dispatch would recover most of it
(~18 ms, ~4.5% of prefill); it needs a multi-matrix batch entry point, since Q/K
are Q4_K and V is Q6_K and cannot share one matrix.

## By-parts profile (Nemotron), and the native Q8_0 LM head

Prefill, per 16-token forward (~399 ms), `--n-gen 0` profile:

| part | ms |
|---|---|
| FFN total | 281 |
| — gate+up (Q4_K) | 100 |
| — PLE (two 256-row GEMVs/token/layer) | 48 |
| — ffn_down (Q6_K) | ~60 |
| — Q3_K attnO/ffn and Q4_K residual | 36 |
| — norms/activations/other | ~37 |
| attention total | 93 |
| — QKV projections | **54** |
| — attnO | 20 |
| — attentionFused / post-attn / KV-RoPE | 8 / 4 / 1 |
| LM head | 27 |

Decode, per token (~77 ms at context 17), `--n-prompts 1 --n-gen 16` profile:

| part | ms |
|---|---|
| layers total | 45 |
| — FFN (gate/up 1.23 GB/token, bandwidth-bound) | 34 |
| — attention | 11 |
| LM head | 23.7 (native Q8_0) / 25.2 (Q8_K copy) |

The decode LM head was 32% of the token. Added `matMulVecQ8_0Row_SIMD`, a plain
row-per-task GEMV over the native 34-byte Q8_0 blocks (the two-phase batch
scheduler is pathological at seqLen==1), and routed the tied head through it.
A/B over three alternating runs: tg1 12.93-12.99 (native) vs 12.54-12.78 (Q8_K),
prefill 39.8-40.3 vs 39.8-40.1. Both text gates pass; `TINYCODER_LMHEAD_Q8K=1`
restores the old path.

The prefill profile's largest non-GEMM item is QKV at 54 ms for ~2.1 GMAC, which
the row-tile sweep showed is a per-call fixed cost rather than tiling; fusing
Q/K/V into one multi-matrix dispatch is the next lever (~18 ms, ~4.5%).

## Seventh round: GigaChat prefill parts and the scalar grouped Q6_K dot

A prefill-only profile of GigaChat (`--n-gen 0`) split the 420 ms forward as:
per-token MLA+FFN 290 ms, batched QKV projections 18, LM head 8; inside the
per-token part the FFN is 55 ms, so **attention is ~235 ms** and was the dominant
prefill cost, not the MoE.

The absorbed-MLA `vb` projection goes through `matMulVecBatchGrouped_SIMD`, whose
Q6_K branch still called the scalar `GGMLDequantize::dotProductQ6_K_Q8K` per row.
Extracted the batch kernel's AVX2 Q6_K setup/block dot into `q6kRowDot_AVX2` and
used it in the grouped kernel. GigaChat pp16 **34.0 -> 38.1 (+12%)**, decode
21.2 -> 22.5. Gate passes. The same fix is why the earlier grouped-decode attempt
lost (scalar dot, 20.3 -> 14.5); that path can be retried now.

`kb` was then batched over the prompt as well: `matMulVecGroupedBatch_SIMD` keeps
the token loop inside the group, so each head's 512x128 slice is read once per
prompt instead of once per token. Prefill 38.1 -> 38.6, gate passes.

Remaining GigaChat prefill (per 16-token forward): kb 14, scores 70, **vb 67**, FFN
55, QKV projections 18, LM head 8. `vb` is the next lever and needs the same
grouped batch, which in turn needs the attention/FFN token loop split into
"attention through vLat" / "vb batch" / "attnO + FFN" because `vb` consumes vLat.

## How llama.cpp does prefill, measured

The measured llama build has `GGML_BLAS=OFF`, so its pp16 is its own quantised
kernels, not SGEMM. It does have `GGML_CPU_REPACK=ON` (the default): the loader
stores Q4_K matrices as `block_q4_Kx8`, which interleaves **8 rows** (d[8],
dmin[8], scales[96], qs[1024], same bytes), and prefill runs an 8-row x 8-token
GEMM over that layout. Built llama twice on this box to price it:

| llama build | Nemotron pp16 / tg1 | GigaChat pp16 / tg1 |
|---|---|---|
| repack ON (default) | 114.03 / 11.32 | 59.38 / 18.56 |
| repack OFF | 91.65 / 10.60 | 59.40 / 18.10 |

Repack is **+24%** on the Q4_K model and **nothing** on the Q6_K one. It explains
part, not all, of the 2.87x Nemotron prefill gap.

Porting llama's `ggml_vec_dot_q4_K_q8_K` verbatim (branch-free `utmp` scale
unpack, `shuffle_epi8` scale vectors, both nibble halves per 32-byte load) plus a
row-parallel token-loop kernel passed the parity probe at 1e-7, but measured
**172-191 GMAC/s against 215-235** for the committed weight-stationary tile on the
10240x2560 gate shape. The dot is not the lever; reverted. The lever llama
actually uses is the repacked **8-row layout**, which makes the eight rows of a
tile contiguous instead of strided, feeding a 8x8 GEMM. Adopting it means a
loader-side repack of each Q4_K matrix (a same-size second copy, ~2-3 GB for
Nemotron) plus a new x8 GEMM, with decode either keeping the standard layout or
getting its own x8 GEMV. That is the next project-sized step, not a kernel tweak.

## Falsified: 8-row-contiguous Q4_K repack (x8 layout)

Repacked a real gate matrix into `[tile][block][8 rows x 144 B]` (same bytes, the
eight rows of a tile now one contiguous 1152 B run) and ran the same tile math over
it. Isolated result: **bit-identical** (maxAbs 0) and **188.8 vs 158.4 GMAC/s
(+19%)** on the 10240x2560 gate. So the layout itself helps.

In the model it did not: added the repack at load (attnQ/attnK/ffnGate/ffnUp),
registered the x8 pointer, and dispatched to the new kernel. Nemotron pp16 went
39.9 -> 38.3 and GigaChat was unchanged. The reason is in the dispatch: the fused
gate/up path (`matMulVecFusedGateUp_Batch`) routes every Q4_K/Q6_K matrix through
`GGMLDequantize::matMulVecBatchQ8K`, not through the Q4_K tile at all -- so the
largest matrices never saw x8. Routing them to the native kernel to fix that gave
Nemotron pp16 38.9 but **decode 9.30 against 13.5**: the batch tile is much slower
than the Q8_K dot at seqLen=1. Reverted the whole experiment (kernel, registry,
loader copy, dataX8).

Conclusion: llama's +24% repack comes from its full 8x8 GEMM (byte-interleaved
`block_q4_Kx8` plus the `block_q8_Kx4` activation packing and AVX2 lane
shuffles), not from 8-row contiguity alone. That AVX2 branch is a few hundred
lines with its own activation packer; it is the only remaining route to llama's
Q4_K prefill rate, and it is a project, not a tweak.

## x8 port, stage 1: packers and reference GEMM (in tree)

The llama-compatible repack scaffolding is now implemented and probe-covered:

- `BlockQ4Kx8` (d[8], dmin[8], scales[96], qs[1024]) and `BlockQ8Kx4`
  (d[4], qs[1024], bsums[64]), byte-compatible with llama.
- `repackQ4Kx8`: 8 consecutive rows x one 256-col block, byte-interleaved, with
  the 96-byte scale block re-packed per sub-block across rows.
- `packQ8Kx4`: four tokens' Q8_K blocks in the x4 interleave. The layout fact
  that cost a debug cycle: the low half of sub-block `sb` pairs with
  `x[64g + 8w + i]` and the high half with `x[64g + 32 + 8w + i]`, not the
  `32g + 8w + i` / `+128` form I first wrote.
- `gemmQ4Kx8Generic`: llama's scalar reference over the two layouts.

`tools/cpu_batch_parity` now has a `Q4Kx8` arm (8 rows x 4 tokens); it passes at
**2.0e-7 / 2.6e-7 / 2.2e-7** on the three probe shapes, the same order as the
existing standard-layout arm. Build is warning-free. The code is not wired into
the model yet: it is inert until the AVX2 GEMM body replaces the generic loop
(the generic is the parity oracle for that kernel). Second stage is the AVX2
8-row x 4-token body; the dispatch/wiring then follows the earlier x8 design
(loader copy + registry), which is already documented above.

## x8 port, stage 2: AVX2 8-row x 4-token body (implemented, correct, slower)

Implemented the AVX2 body over the row-contiguous x8 layout: 8 rows x 4 tokens,
`maddubs`/`madd` integer accumulation per sub-block, one `cvt`+FMA per block, and
the min term accumulated as a scalar and subtracted once after the hsum (the
per-lane broadcast variant is the Q3_K 8x bug and cost a debug cycle again).
Parity with the fp64 reference: **1.1e-7 / 9.7e-8 / 1.8e-7** on the three probe
shapes, so the kernel is right.

On the real `blk.0.ffn_gate` matrix at seq16 it is **slower than the committed
tile: 140.2 vs 154.5 GMAC/s**. The reason is structural: the body walks one row at
a time and re-loads the four token vectors for every row (8x redundant), while the
committed tile is block-major and shares the quantised activation across all rows
and tokens. Reverting it to a shared-activation form converges on the existing
tile. Removed; stage 1 (packers, generic reference, probe arm) stays.

That leaves llama's **byte-interleaved** 8x8 kernel (its AVX2 branch, ~670 lines
of `shuffle_epi8` lane assembly) as the only remaining route: it is fast because
the interleave lets one 256-bit load carry four rows and it shuffles the scale
lanes instead of decoding them per row. The contiguous-layout shortcut cannot get
there; the negative result above is the measurement that says so.

## x8 port, stage 3: llama's AVX2 8x8 kernel (ported, correct, not wired)

Transcribed llama.cpp's AVX2 branch of `ggml_gemm_q4_K_8x8_q8_K` verbatim (670
lines of lane assembly), adapting only the block types and the fp16-load helpers,
into its own AVX2 TU. It is judged by the `Q4Kx8v` probe arm against the fp64
reference: **1.13e-7 / 1.12e-7 / 1.18e-7**, so the port is right.

On the real 10240x2560 gate matrix at seq16 it runs **234.3 GMAC/s against 154.1**
for the committed tile (**+52%**, maxAbs 8.4e-7 between them).

Wiring it is a different story. Registered x8 copies for the Q4_K matrices, added
a dispatch branch, and routed gate/up through the native batch path for seq>=16.
Debug output confirmed the kernel is used (`seq=16 rows=2048/512/10240`), yet
Nemotron pp16 stayed at **39.7 / 40.4 / 39.9** against a 39.9-40.2 baseline, and
the copies cost ~1.5 GB. The reason is the same one that made the earlier
contiguous-layout attempt neutral: the big Q4_K matrices never used the tile. The
fused gate/up path evaluates them through the Q8_K generic route, which already
runs at roughly **350 GMAC/s** (35 GMAC of gate+up per prefill in ~100 ms), so
beating the 154 GMAC/s tile is irrelevant to them. For the smaller QKV matrices
the gain is lost in the noise.

Reverted the wiring and the extra memory; the kernel, the packing helpers and the
`Q4Kx8v` probe arm remain, so this is a verified component rather than a
speculative one, but no production path uses it today. The conclusion the
measurements support: llama's kernel is fast, but on this model's shapes it
duplicates a path that is already faster.

## Falsified: batching `vb` over the prompt (third attempt)

The profile still puts GigaChat's per-token MLA at the top of prefill: `vb` 68 ms,
scores 68, FFN 58, per-token other 69, batched QKV 42, LM head 8 (per 16-token
forward). `vb` is the only one with a clean traffic argument: 32 head matrices,
3.1 MB per layer, re-read for every token (1.3 GB per prefill).

Split the token loop into "attention through vLat" / one
`matMulVecGroupedBatch_SIMD` over all 16 tokens / "attnO + FFN", with the GPU-tag
and `n==1` paths falling back to the per-token grouped call. Gate stays green, but
the result is **slower**: pp16 37.1 against 38.6, decode 21.5 against 22.5.
Reverted.

The grouped-batch kernel loops the tokens **inside** each row task and calls
`q6kRowDot_AVX2` per token, which re-decodes the row's 16 sub-block scales each
time: the DRAM traffic saved is paid back as decode ALU, and the serial 16-token
inner loop also costs scheduling granularity. The two earlier attempts (scalar
dot, per-head grouping) failed for the same family of reasons, so this lever is
closed unless the kernel caches the decoded setup across tokens without spilling
the 16 accumulators, which is a different design from the one measured here.

## Closed: the two remaining prefill options, both by measurement

**Q6_K x8 kernel (not ported).** The Q4_K x8 port was correct and +52% over the
tile in isolation, but the Q6_K variant has a direct prior: llama's own repack
ON/OFF measurement on the Q6_K model was **59.38 vs 59.40 tok/s**, i.e. the
repacked x8 path buys nothing for Q6_K in the reference engine. Porting ~600
lines of Q6_K lane assembly for zero expected model gain is not justified, so it
was not attempted.

**Cached-setup `vb` kernel (implemented, neutral).** Factored the Q6_K row decode
(16 scales, two shuffle vectors, eight w' planes) out of `q6kRowDot_AVX2`, decoded
it once per row, and reused it across all 16 tokens with one 8-lane accumulator
per token. Bit-identical to the per-token version (maxAbs 0) but **1.710 ms vs
1.646 ms (0.96x)** on the `blk.0.attn_v_b` Q6_K grouped shape (192x512, 32 groups,
16 tokens). The decode is only two blocks per row and is small next to the
maddubs work, so caching it does not pay. Reverted; the earlier end-to-end `vb`
batch was also slower, so this family is closed.

## GigaChat MLA score stage: vectorized (landed)

The score stage was doing two things per element or per position:
`floatToHalf`/`halfToFloat` on the 576-element q vector once per head
(~7.7M scalar conversions per prefill) and one `dotProductFMA` **call** per
(head, position) (~2.4M calls per prefill for only 57M MACs).

Replaced with two SIMD helpers: `roundToF16InPlaceSIMD` (F16C
`cvtps_ph`/`cvtph_ps`, one instruction per 8) and `mlaScoresSIMD` (one 8-lane
accumulator per position, eight positions per pass, same accumulation order over
k). Both have scalar tails; the score products and the softmax order are
unchanged.

Measured: `ds_scores` in the prefill profile **68 -> 36 ms** per 16-token forward
(halved). End-to-end is within host noise: alternating A/B in one window gave new
38.9 / 38.9 / 38.2 pp16 against old 38.8 / 34.9 / 37.7 (new never worse), and the
final three runs were 39.0 / 38.1 / 37.6 with Nemotron unchanged at 39.9 / 13.9.
Kept because it is a real stage-level saving, never slower, and simpler; the
published row is unchanged (38.6 / 22.7) because the end-to-end delta is not
above noise at this protocol.

## Falsified: packing Q+K into one Nemotron matrix

`attnQ` and `attnK` are both Q4_K with the same columns, so for prefill they were
concatenated into one matrix at load and projected in a single batch call, with the
rows split back into `qData`/`kData` afterwards. Gate green, but the result is
**neutral**: `layer_qkv` 55.4 -> 52.6 ms per prefill (about 3 ms) and pp16
39.4-40.0 against a 39.9-40.2 baseline, for ~250 MB of extra resident weights.

The Q8_K route these matrices already use is not dispatch-bound: merging two
calls saved one activation quantisation and one call boundary, while the cost is
the weight-row streaming and the per-block math. Reverted; the split Q/K
projections stay.

## The gate/up kernel is not the gap (final A/B)

The last open question was whether llama's x8 kernel wins in the model on the two
largest matrices. Wired it for `ffnGate`/`ffnUp` only (x8 copies registered at
load, dispatch behind `TINYCODER_GATEUP_X8`) and alternated runs in one window:

| round | tile | x8 |
|---|---|---|
| 1 | 40.1 / 399 ms | 39.2 / 409 ms |
| 2 | 39.6 / 405 ms | 39.2 / 408 ms |
| 3 | 39.4 / 406 ms | 40.5 / 395 ms |

Identical within noise. Together with the earlier isolated numbers (x8 234 vs
tile 154 GMAC/s on the real gate matrix) this says the tile's **in-model** rate
(~356 GMAC/s over all layers) is already above what the x8 kernel delivers in
this integration; replacing it cannot move prefill. Reverted (the copies also cost
~1.5 GB).

## Where the gap actually is, at the end of this investigation

Nemotron prefill is 400 ms against llama's 140 ms. Per 42 layers that is ~9.5 ms
vs ~3.3 ms: gate/up ~2.35, down ~1.4, PLE ~1.1, QKV ~1.25, attnO ~0.5, norms and
attention ~0.5, plus ~2 ms of per-layer glue. llama is faster on **both** the
GEMMs and the per-layer overhead, and every single-piece lever measured here
(x8 repack, integer scaling, register tiling, vb batching, cached setup, Q+K
packing, NUMA interleave) is neutral or negative. Closing the remaining 2.9x
needs a from-scratch mul_mat rewrite — a llama-style schedule plus a leaner
per-layer path — not another kernel substitution; the measurements in this
document are the evidence for that scope.

## The hot-loop kernel harness is not predictive (and the rewrite's prerequisite)

At 36 threads (the earlier harness ran 18 because it omitted `TINYCODER_NUMA=off`,
which triggers the auto path's SMT clamp), the isolated hot-loop ranking on the
real gate matrix was:

| kernel | GMAC/s |
|---|---|
| tile | 276 |
| llama x8 | 359 (+30%) |

Wired x8 for `ffnGate`/`ffnUp` only and profiled in-model: the
`matMulVecFusedGateUp_Batch` tag measured **272.8 ms vs 192.4 ms** per two
forwards -- x8 is **1.4x slower** where it matters. The isolated harness keeps
the 14.7 MB matrix in L3 between reps; the model streams many matrices and the
ranking flips.

Consequence: every kernel ranking in this document taken from a hot-loop harness
must be treated as indicative only, and a from-scratch mul_mat cannot be designed
against that harness. Its prerequisite is a cold/in-model benchmark (evict between
reps, or wire behind an env and profile the stage), then iterate there. The tile
remains the best in-model kernel measured; the rewrite is a project that has not
yet produced a winner.

## Stage-by-stage prefill comparison with llama.cpp (perf, same window)

Method: llama-bench `-p 16 -n 0 -t 36 -ngl 0 -r 3` under
`perf record -e cpu-clock`, aggregated by symbol (`perf_event_paranoid=1`).
TinyCoder: `tinycoder_bench --n-prompts 16 --n-gen 0 --reps 40`, with perf
attached only after the model finished loading (so the 2.5 GB embedding
dequantisation does not pollute the samples), plus the `TINYCODER_PROFILE=1`
wall-time tags. Shares are of CPU samples; TinyCoder's include worker spin, which
is why its wall tags are quoted alongside.

**Nemotron pp16** -- llama 119.75 tok/s (133.6 ms) vs TinyCoder ~400 ms:

| stage | llama (share -> ms) | TinyCoder wall (ms) |
|---|---|---|
| Q4_K GEMM/GEMV | 38.4% -> ~51 | gate/up 99 + QKV 52 + attnO 20 + attnV ~5 = **~176** |
| Q6_K down | ~8.6% -> ~12 | ~60 |
| Q8_0 LM head | ~8.5% -> ~11 | 26 |
| PLE / norms / roPE / glu / flash | ~5% -> ~7 | PLE 47 + attentionFused 8 + post 4 + norms ~10 = ~69 |
| repack, quantise, glue, spin | rest -> ~52 | rest of 400 -> ~70 |

**GigaChat pp16** -- llama 59.55 tok/s (268.7 ms) vs TinyCoder ~420 ms:

| stage | llama | TinyCoder |
|---|---|---|
| Q6_K dots (experts/dense/MLA) | vec_dot_q6_K 33.9% + inlined ~30% + tiled q6_K 15.8% = **~215 ms** | FFN 58 + QKV 42 + vb 68 + scores 36 = ~204 ms |
| Q8_0 (LM head etc.) | ~2.7% -> ~7 ms | 8 ms |
| rest/glue | ~46 ms | ~200 ms (per-token MLA loop, worker spin) |

What this says:

- **Nemotron's gap is dominated by the dense K-quant GEMMs**: ~176 ms vs
  llama's ~51 ms for the same Q4_K work, plus ~60 vs ~12 ms on Q6_K down and
  26 vs ~11 ms on the LM head. That is ~190 ms of the ~266 ms gap, and it is a
  **kernel throughput** deficit, not a scheduling one.
- **GigaChat's Q6_K dot work is comparable in magnitude** (~204 vs ~215 ms), but
  our prefill is 420 ms against 269: the extra ~150 ms is the serial per-token
  MLA loop (worker spin is 70% of CPU samples in the run-only profile) and glue.
- llama's Q4_K advantage is not reproducible by our transcription of
  `ggml_gemm_q4_K_8x8_q8_K`: chunking the call to 64 rows (llama's call shape)
  only moved gate/up 272.8 -> 263.0 ms against the tile's 191.5, while llama's
  own profile also shows a **tiled BLAS** path (`tiled_run_microtile_avx2`,
  `tiled_unpack_src0`, `tinyBLAS`) that this tree does not have.

The measurement supports a narrower next step than "rewrite everything":
reproduce llama's **tiled BLAS** Q4_K/Q6_K path (unpack + 16-wide microtile),
which is where its 2-3x lives, and leave the per-layer structure alone.

## Falsified: tiled Q4_K microtile port (llama tiled-BLAS structure)

Ported the tiled-BLAS structure as a standalone module: per 32-row tile, unpack
the Q4_K blocks once to int8 (`q0`), int32 per-sub-block scales and mins, and
per-256-block d/dmin; then an 8-token microtile that accumulates int32 with
`maddubs`+`madd` and folds d/dmin once per block (min term in one lane).

Measured on the real `blk.0.ffn_gate` matrix, `seq=16`, 36 threads:

| kernel | hot | cold (96 MB evict between calls) |
|---|---|---|
| committed tile | **272.0 GMAC/s** | **250.3 GMAC/s** |
| tiled port | 195.6 | 186.1 |

~30% slower in both regimes, and the prototype also carried a numeric defect
(maxAbs 6.3e-2) that was not chased because the speed had already lost. Removed.
The committed tile does the same weight unpack once per (row, block) and reuses
it across 16 tokens, so the tiled microtile's "unpack once per tile" brings
nothing new at these shapes; llama's advantage must come from its tile cache and
unpack amortisation across much larger N/K tiles, which this module does not
reproduce.

## Tiled Q4_K: three implementations, closed in-model

1. **Microtile with per-call unpack** (llama tiled structure, whole matrix or per
   32-row tile unpacked inside the call): 253.5 GMAC/s against the tile's 268.2 on
   the real gate matrix -- the unpack cancels the microtile gain.
2. **Vectorised min term** (eight int32 token lanes instead of 64 scalar
   multiply-adds per block, weights pre-unpacked outside the timed call):
   **336.8 vs 268.2 GMAC/s (+25%)**, correct at 3.7e-7. This proved the scalar min
   was real overhead, and that the microtile can beat the tile in isolation.
3. **Pre-dequantised cache at load** (int8 q0, int16 scales/mins, float d/dmin per
   Q4_K matrix, +2.2 GB for gate/up, decode keeps the quantised path): in-model
   `matMulVecFusedGateUp_Batch` **191.7 ms vs 189.3** for the tile over two
   forwards -- neutral, for 2.2 GB of extra weights.

Reverted. The +25% isolated gain does not survive the model's streaming access
pattern; this is the same hot-harness illusion that the x8 kernel exposed, now
confirmed for the tiled design too. The committed tile remains the best measured
in-model Q4_K kernel, and the tiled-BLAS route is closed on measurement rather
than on effort.

## Rejected: lower-bit re-quantisation (fewer bytes per token)

Built lower-bit checkpoints with llama-quantize (`--allow-requantize`) and
measured both engines on the same files, same protocol.

| model | ours pp16 / tg1 | llama pp16 / tg1 | gate |
|---|---|---|---|
| Nemotron Q4_K_M (published) | 39.9 / 14.0 | 119.75 / 12.72 | PASS |
| Nemotron Q3_K_M (4.85 GB) | **35.1 / 8.28** | 105.22 / 11.86 | PASS |
| GigaChat Q6_K (published) | 38.6 / 22.7 | 59.55 / 18.51 | PASS |
| GigaChat Q4_K_M (6.47 GB) | **23.4 / 6.70** | 87.56 / 22.55 | **FAIL** |

Fewer bytes made **our** engine slower, not faster: our Q3_K and Q4_K-MoE
paths are weaker than the Q4_K/Q6_K dense paths this tree is tuned for
(Nemotron decode 14.0 -> 8.28, GigaChat decode and prefill both collapse). llama
goes the other way on GigaChat (59.55 -> 87.56 pp16), so the relative gap widens.
Quality also fails on the GigaChat requantisation (gate FAIL; the answer is not
"Paris"), while Nemotron Q3_K_M passes.

Rejected: reducing bytes per token through re-quantisation trades quality and our
own kernel efficiency for a smaller file, and does not reduce the distance to
llama. Deleted the 11 GB of test checkpoints. The alternative of a
quality-gated re-quantisation is only viable together with a Q3_K/Q4_K-MoE kernel
investment of its own, which returns to the same kernel problem this document has
already mapped.

## Fixed: GigaChat Q4_K_M requant (Q5_0 attn_k_b, Q4_K vb)

llama's Q4_K_M requant of GigaChat produces a type mix our grouped MLA paths did
not cover: `attn_k_b` becomes **Q5_0** (GGML type 6; the original is Q8_0) and
`attn_v_b` becomes **Q4_K** (the original is Q6_K). Symptoms: the text gate
failed and prefill/decode measured 23.4 / 6.70 against llama's 87.56 / 22.55 on
the same file. llama itself answers "Paris" on that file, so this was our defect,
not quantisation quality.

Root causes:

- **Q5_0 missing from both grouped kernels.** The batched `kb` call returned
  false and `qAbsBatch` was left **uninitialised** (wrong text); the per-token
  fallback was the scalar double dot, one dispatch per group (slow decode).
- **Q4_K missing from the per-token grouped kernel.** `vb` had no branch, so it
  used the per-group fallback as well.

Fixes (each measured, several variants rejected):

- batched Q5_0: exact float row-dequant + `dotProductFMA` per token. The
  Q8_0-activation int8 variant matched the reference at 5e-5 but still diverged
  in-model, so the batched path is float.
- per-token Q5_0: one parallel region over all rows using the same
  double-accumulated `dotProductQ5_0` as the fallback. The float-FMA version was
  faster (16.8 tok/s) but flipped the gate, so the arithmetic, not the speed, is
  the contract. 16.17 tok/s with the gate green.
- per-token Q4_K (`vb`): one 256-block dequant into a stack buffer followed
  immediately by the dot. Materialising a 512-float row per row per token was
  300 MB of float traffic/token; an int8 unpack variant measured slower
  (32.5 / 7.39 against 35.6 / 7.70), so the float blockwise version stays.
- defensive guard: if a grouped kernel refuses a type, the batched `kb` caller
  now fills its output through the per-token path instead of leaving it
  untouched -- this exact failure produced the wrong text.

Result on the same file, same window: gate **PASS**, **35.0 / 16.17** (from
23.4 / 6.70), against the Q6_K original's 39.2 / 15.69 in that window and
llama's 87.56 / 22.55. Decode is now ahead of our own Q6_K path; prefill is 0.89x
of it. The published Q6_K/Q4_K_M rows are unchanged (GigaChat 38.6 / 22.7,
Nemotron 39.9 / 14.0); parity, the 120-test suite, both text gates and a
warning-free fresh build stay green.

## Falsified: batching PLE and pre-expanding Q6_K (prefill round)

llama's prefill profile (119.34 tok/s, 134 ms) puts 58% into Q4_K
gemm/gemv/inlined, 8.6% into Q8_0, and 8.6% into its Q6_K tiled path (~11.4 ms);
ours is 400 ms with `ffn_down` at ~60 ms, so the Q6_K ratio looked like 5.3x.
Two contained attempts, both measured and reverted:

- **Batch the PLE projections over the 16 tokens** (672 per-token GEMVs -> 84
  batch calls, same math). `layer_ple` 105 vs 95 ms per two forwards and pp16
  38.5-39.2 against 40.2: the F32 batch kernel loses to the per-token row kernels
  at this shape.
- **Pre-expand Q6_K to int8 + per-16 scales + per-256 d at load, then a 16-wide
  microtile** (llama's unpack-once structure, +1.2 GB). First version covered
  only half of each 256-block (8 of 16 groups: maxAbs 1.3e-1) and the fixed one
  matched at 1.9e-7, but measured **202.7 vs 197.6 GMAC/s (+2.6%)** on the real
  `ffn_down`: our existing tile already amortises the 6-bit unpack across all 16
  tokens, so pre-expanding it buys nothing and costs 1.2 GB.
- Q6_K tile `BATCH_SIZE` 4 and 8 (from 2): 196.1 / 193.4 against 195.4 -- no
  change.

The corrected reading: llama's ~11.4 ms is its **whole** Q6_K share, and a
microtile rewrite does not reproduce the difference. The remaining levers are
structural: batch `vb` across tokens (llama does all 16 in one mul_mat; we read
the 3.5 MB/layer tensor 16 times, 73 ms) and llama's full tile-cache/threading
layer, not another kernel body.

## Falsified: batching attn_v_b across tokens (the 73 ms stage)

Implemented the token-loop split: pass 1 computes `vLatBatch[s][hd]` for every
token, one `matMulVecGroupedBatch_SIMD` call does all 32 heads x all tokens, and
pass 2 continues per token from `vOutBatch`. Gate PASS. Same-window A/B:

| | ds_vb per two forwards | pp16 | tg1 |
|---|---|---|---|
| per-token (baseline) | 143.8 ms | 38.4 / 38.3 | 21.78 / 21.72 |
| batched | **121.1 ms** | 38.0 / 37.9 | 21.24 / 21.40 |

The stage improves 16%, but end-to-end it is **1.2% slower on prefill and 2.5% on
decode**: the split adds a per-token `vOut` copy (24 KB) and a second pass, and
the grouped Q6_K kernel at `rowsPer=192, cols=512` does not reuse the weight row
across tokens effectively (it still re-reads the row per token in the batch
kernel's slot loop). Reverted; this confirms the earlier vb-batching result from a
different implementation.

## Replicated: llama's mul_mat scheduling layer (pool API + chunk shapes)

The earlier 8x slowdown had a mundane cause: `ThreadPool::parallelForSlab` has a
serial fast path when `end - start <= numThreads`, which a 36-chunk schedule hit
exactly. Added `parallelForChunks(n)` (same slab machinery, but always
distributed) and re-ran the chunked tile schedule for Q4_K/Q6_K.

Sweep on Nemotron prefill, chunk = rows per task:

| chunk rows | pp16 |
|---|---|
| tile-per-task (committed default) | 40.1 |
| threads-sized (36 chunks, ~280 rows) | 40.0 |
| 64 (llama's `chunk_size`) | 37.3 |
| 128 | 34.3 |
| 256 | 27.9 |
| 512 | 18.7 |

Threads-sized chunks are exactly neutral, and every finer chunk is worse
(locality), including llama's 64-row shape. So llama's scheduling layer is **not**
where the remaining 2.9x lives: our tile-per-task schedule already matches or
beats its chunk shapes on this box. Reverted (the API had no other user, and the
repo does not keep dead code).

The negative result narrows the port: the difference must be in the kernel inner
loops and/or build, not in how work is handed to threads. The next unported piece
would be `repack.cpp`'s tile cache, which was already measured neutral when
pre-expanded here (Q4_K gate/up 191.7 vs 189.3 ms; Q6_K `ffn_down` +2.6%), so it
is unlikely to pay either.

## Attempted: replicate llama's mul_mat scheduling layer

llama's layer, from `ggml-cpu.c`: `chunk_size = 16` (64 when the row count is
large), `nchunk0 = ceil(nr0/chunk_size)`, `nchunk1 = ceil(nr1/chunk_size)`, one
task per (row chunk, token chunk), per-task activation packing, plus the
load-time repack buffers in `repack.cpp` (`repack_q4_K_to_q4_K_8_bl`) and its
tile cache.

Replicated the scheduling half directly in the tile kernels: partition the 8-row
tiles into `nChunks = numThreads` contiguous runs and let each worker walk its
run serially (llama's per-chunk loop). Gate PASS, but **pp16 4.7 tok/s against
40.1** (8x slower), `layer_ffn` 5600 vs 560 ms per two forwards. The math is
right; our `parallelForSlab` task model does not give the same execution shape
as llama's per-thread chunk queue, so the serial run per worker collapses
parallelism. Reverted.

What a faithful port therefore needs, in order: (1) a thread-pool API that
exposes "run these N chunks, one per worker, with a work queue", (2) the repack
buffer + tile cache from `repack.cpp`, (3) the gemm/gemv entry points called on
chunks rather than tiles. That is a rewrite of the scheduling layer and the pool
interface together, not a kernel substitution; the earlier measurements of every
component (x8 gemm, 64-row chunks, tiled microtile, pre-expanded weights) were
neutral when wired individually.

## Kernel project: cold GEMM harness (`cpu_gemm_cold_bench`)

Every isolated kernel measurement before this used a hot loop over one matrix,
which kept it in L3 and reversed the in-model ranking. `tools/cpu_gemm_cold_bench`
fixes that: it loads a real checkpoint, evicts 256 MB between reps **outside** the
timed call, and reports the median of 5 cold calls.

Baseline on Nemotron (36 threads, seq 16):

| tensor | shape | kernel | cold |
|---|---|---|---|
| `ffn_gate` Q4_K | 10240x2560 | tile | 239.5 GMAC/s |
| `ffn_gate` Q4_K | 10240x2560 | x8 | **292.2 GMAC/s** (maxAbs 2.7e-8) |
| `ffn_down` Q6_K | 2560x10240 | tile | 186.0 GMAC/s |
| `attn_q` Q4_K | 2048x2560 | tile | 121.1 GMAC/s |
| `attn_q` Q4_K | 2048x2560 | x8 | **27.7 GMAC/s** |

Two findings: (1) the x8 kernel really is ~22% faster than the tile on a large
cold matrix; (2) x8 **serialised on small matrices** -- its wrapper called
`parallelForSlab(0, chunks)` and 2048/64 = 32 chunks <= 36 threads took the
pool's serial fast path.

Fix: `ThreadPool::parallelForChunks` (same slab machinery, always distributed)
and the x8 wrapper now uses it. Cold result after the fix:

| tensor | tile | x8 before fix | x8 after fix |
|---|---|---|---|
| `ffn_gate` 10240x2560 | 239.0 | 292.9 | **292.9** |
| `attn_q` 2048x2560 | 122.4 | 27.7 | **138.1** |

(1.4e-8 maxAbs on both.) So small Q4_K matrices now parallelise and x8 beats the
tile even there.

Step 2 (why +25% cold becomes -28% in-model): re-wired gate/up x8 behind
`TINYCODER_GATEUP_X8` and profiled the same window. `matMulVecFusedGateUp_Batch`
**266.0 ms vs 191.8** -- the in-model loss survives both the dispatcher fix and
the cold-vs-hot distinction, and the two structures are identical (two
batch calls for gate and up in both cases). It is therefore not dispatch and not
weight streaming; the remaining suspects are the 1.5 GB of prepacked copies
(address/page layout under the model's 5.7 GB working set) or an interaction with
the in-model activation quantisation. Isolating that needs per-call timing inside
the fused function, which is the next step. Wiring reverted; the pool API and
the x8 dispatcher fix stay because the cold harness exercises them.

The same protocol check for the two engines: `tinycoder_bench --n-prompts` is the
prompt **token count** (not a prompt count), so pp16 and `llama-bench -p 16` are
the same workload -- 16-token prompt, last-token logits only. `llama-cli`'s
`Prompt:` line reports 93 t/s against llama-bench's 119.75 because its prompt
carries chat-template tokens and that line counts them; llama-bench is the
comparable entry point.

## Falsified / rejected, with measurements

- **Native Q8_0 tied LM head** through `matMulVecBatchQ8_0_SIMD` (byte-wise
  smaller than the Q8_K copy). Nemotron pp16 24.6 → **9.3**, tg1 7.2 → 5.5.
  The kernel's two-phase scheduler is pathological for `seqLen == 1` at 262k
  rows. Reverted; the Q8_K copy stays for Q8_0 embeddings.
- **`parallelFor` (index-atomic) for the softcap.** 262k elements each did an
  atomic `fetch_add`; pp16 24.2 → 11.1. `parallelForSlab` is the right
  dispatcher and is what shipped.
- **`numactl --interleave=all`** measured +13% decode / +9% prefill
  (Nemotron 7.21 → 8.18, 24.6 → 26.9). Not adopted: the published protocol is
  `TINYCODER_NUMA=off`, and changing the memory policy would require
  re-measuring every CPU row. It is the first thing to try when a full
  re-measure is acceptable.
- **F16 twins for prefill.** Fewer ALU ops per weight but 2-3.6x the bytes; the
  native int8 batch wins and is numerically closer to the decode path.
- **A larger unit of work is not available from the kernel side alone.** A
  Q6_K GEMV microbenchmark reaches 39-43 GB/s on a 168 MB anonymous buffer,
  while the model decode reaches ~24 GB/s on the same kernel. The gap is
  per-call ramp and file-backed-page behaviour on 14-22 MB matrices, not ALU.

## Roofline: what "exceed llama.cpp" means here

- **Nemotron** streams ~3.35 GB/token (2.5 GB of layer weights + 0.76 GB tied LM
  head). llama.cpp's 12.34 tok/s implies **~41 GB/s**, at or above this box's
  measured page-cache streaming (34-38 GB/s over 6.18 GB with 36 threads; the
  measurement itself moves with host load). Its decode is therefore at the memory
  ceiling. This engine is within 4% of it (11.9 tok/s). Exceeding it on this model
  format requires fewer bytes per token (re-quantization), not a faster loop.
- **GigaChat** streams ~1.33 GB/token (routed experts 0.49, shared 0.12, dense
  block 0.03, projections 0.53, LM head 0.16). This engine's 20.6 tok/s is
  ~27 GB/s and llama.cpp's 18.00 is ~24 GB/s -- both below the ~42 GB/s streaming
  ceiling, so decode still has headroom. It is in grouped expert GEMVs and the
  absorbed-MLA attention, not in a faster single-token projection.

## Measurement drift

The reference box is shared. A first measurement set, taken immediately after a
119 s 36-thread unit-test run, read 25.9/15.4 for GigaChat and 7.2 for Nemotron,
and llama.cpp read 48.78/15.68 and 109.47/11.25 in the same window. Re-measured
later with load ~3, both engines were ~25% faster (engine 28.6/19.3 and 24.1/12.1;
llama 62.70/19.50 and 112.03/12.60). During the final checks the host load rose
above 17 from other containers. Only same-window engine/llama pairs are
comparable, and the published rows are the quiet-window pair. A single sample
from this box is not evidence of anything; the checks here are four alternating
processes plus a load check.

## Falsified: register-blocked row pass (the structural lever)

The hypothesis was that the per-(row, token) accumulators kept in memory were the
ceiling, and a register tile would fix it. Implemented for Q4_K: one row per task,
the 40 per-block setups cached for the row (~13 KB, L1), then a token group whose
accumulators live in registers, re-reading the setup cache per group.

Measured on the 10240x2560 Q4_K gate shape, same binary, 5 reps, 10% run noise:

| layout | token group | GMAC/s |
|---|---|---|
| committed block-major tile (8 rows, memory acc) | - | **190.8-210.1** |
| register-blocked row pass | 2 | 182.6 |
| register-blocked row pass | 8 | 175.2 |
| register-blocked row pass | 16 | 171.4 |
| register-blocked row pass | 4 | 161.5 |
| block-major register tile (2 rows x 4 tokens, no setup cache) | 4 | 150.1-176.2 |

The setup cache re-read per token group costs more than the accumulator spill it
removes, and the 2-row x 4-token block-major tile (8 accumulator registers, no
cache) pays the same setup-repeat cost without the cache's L1 traffic. Both are
slower than the committed block-major tile. Reverted; the block-major tile stays.
Lesson: on this CPU the spill is not the dominant term, so the next attempt
should attack `makeSetup` (branch-free scale decode) or the Q8_K activation
reloads, not the accumulator placement.

## Falsified: llama-style integer sub-block scaling (Q4_K)

llama.cpp's `ggml_vec_dot_q4_K_q8_K` applies the eight 6-bit sub-block scales in
**int16** (`madd_epi16` with a shuffled scale vector) and converts to float once per
block; the committed kernel converts and multiplies eight times per block in fp32.
Implemented llama's structure on the block-major tile and checked it with the parity
probe first (it was green at 8.4e-8 after the fix below), then A/B'd it against the
fp32 version with two binaries from the same harness, alternating in one window:

| round | fp32 (committed) | int16 scaling |
|---|---|---|
| 1 | 237.9 | 210.5 |
| 2 | 241.8 | 209.8 |
| 3 | 258.9 | 201.4 |
| 4 | 257.1 | 199.2 |

GMAC/s on 10240x2560 seq16. The integer path is **~18% slower on this CPU**: the
broadcast/madd integer chain has worse port pressure and latency than the four
independent fp32 FMA chains, despite doing fewer conversions. Reverted; llama's
vec_dot is tuned for per-token dots, not this weight-stationary tile.

The implementation did expose a real trap: the min term is a **scalar total**, and
broadcasting it into all eight lanes makes the final horizontal sum count it **8x**
(the exact Q3_K bug the Q6_K kernel comments warn about). The parity probe caught it
as an order-1 error; the fix is to put it in one lane (`setr_ps(min,0,...)`) or to
subtract it after the horizontal sum.

## Falsified: weight-layout change (F16 blocked GEMM / Q8_0 pre-quantisation)

The last untested idea was to change the data layout instead of the kernel: unpack
the quantized weights once to a format whose dot is cheaper (F16, or Q8_0), then run
a blocked GEMM. Measured on the real `blk.0.ffn_gate` shape (10240x2560, seq16), all
with the engine's batch entry point except the F16 arm, which is a purpose-built
2-row x 4-token register-tiled GEMM over a one-time F16 dequantisation:

| weights | GMAC/s | bytes/weight |
|---|---|---|
| Q4_K (committed) | 273.3 | 0.56 |
| Q6_K | 285.3 | 0.82 |
| Q8_0 | 255.6 | 1.06 |
| F16 blocked GEMM | **213.1** | 2.0 |
| F32 | 27.4 | 4.0 |

At seq16 an F16 weight matrix is bandwidth-bound at **~296 GMAC/s** on this box
(2 B/weight at 37 GB/s), before any GEMM inefficiency, and the blocked GEMM reaches
213. It cannot beat the int8 kernels, and it costs 3.5x the memory. Q8_0 is 1.9x the
bytes of Q4_K and *slower*. The layout change is rejected: the byte economics, not
the dot, is the wall at short sequences.

## The two remaining "small wins", quantified and rejected

- **QKV fusion (Nemotron prefill)**: the three projections are 126
  `parallelForSlab` dispatches per pp16 prefill (3 per layer x 42). A dispatch
  measured 8.5 us on this box, so the total dispatch cost is **~1.1 ms of a 488 ms
  prefill (0.2%)**. There is nothing for a fused kernel to recover; the three
  matrices also have different quant types (Q4_K for Q/K, Q6_K for V), so they
  cannot share one contiguous matrix without a load-time copy.
- **Q8_0 tied LM head (Nemotron)**: the head is 0.76 GB of Q8_K (or 0.71 GB native
  Q8_0) read once per token. At the 41 GB/s roofline that is 18.5 ms; the current
  tiled Q8_K path measures ~25 ms, so the whole available gain is ~6 ms of decode
  (~7%). The native Q8_0 attempt measured 7.2 -> 5.5 tok/s because its two-phase
  scheduler is pathological at seqLen==1 / 262k rows, and a new seqLen==1 kernel
  was not worth 6 ms against the risk. Not pursued.

## Remaining levers, in payoff order

1. **GigaChat prefill batching.** The deepseek2 forward is still token-at-a-time.
   Batch `attnQ`/`mlaKvA`/`attnO` across the prompt, then group prompt tokens by
   selected expert and run one batched GEMV per distinct expert (the grouped
   raw-pointer entry point already exists). Expected up to ~2x on pp16; this is
   the difference between 25.9 and llama's 48.78.
2. **Q4_K/Q6_K batch kernel rewrite.** The current inner loop horizontal-sums
   per 32-weight sub-block; llama.cpp keeps the partial sums in registers and
   hsums once per row with a scale vector. The gate/up stage alone is 205 ms of
   Nemotron's 651 ms prefill. This is the single largest prefill lever for every
   K-quant model in the table.
3. **Long-context MLA attention.** Vectorize the `vLat` accumulation (scalar
   today) and hoist the YaRN `pow/cos/sin` per (position, dimension) instead of
   recomputing it per head. This is invisible at the 16-token table protocol but
   dominates once the cache is long.
4. **Memory interleave**, after a full CPU-row re-measure (see above).

## The reporter's pp512 / tg128 protocol: two findings

A reporter without a GPU measured GigaChat (Q4_K_M, Q6_K) and Nemotron Q4_K_M on an
i9-9900K with both protocols (pp16 / tg1 and pp512 / tg128) and found pp512 to be
the weakest ratio against llama.cpp (0.32-0.44). Profiled on this box at 36 threads
with `TINYCODER_PROFILE=1 --n-prompts 512 --n-gen 0`:

- **Nemotron: the final-logit softcap ran over every prompt row.** `forward()`
  writes logits for the last row only, but the gemma4 softcap loop applied `tanh`
  to all `seqLen` rows, so its cost grew linearly with the prompt: 124 ms per
  call at 32 tokens, 508 at 128, 1,896 at 512, over values the engine never
  computed. Restricted to the rows that hold logits: pp512 **70.6 -> 94.8** in a
  same-window A/B, tg128 unchanged (8.30 -> 8.18). Gates pass.
- **GigaChat: the attention head loop ran on one thread for three layers of every
  forward.** The loop is parallel over the 32 heads, but it was made serial
  whenever `dumpLayer` was set, and that flag is true for layers 0, 1 and 3. Its
  only purpose was to keep a debug trace's per-head sums in a fixed order, so
  three of the 26 layers paid for a trace that is off in a normal run. Tied to
  the trace's own flag (and the debug sums with it, since added from several
  threads they would be a data race), in a same-window A/B at 36 threads, three
  runs each:

  | protocol | before (tok/s) | after (tok/s) |
  |---|---|---|
  | pp512 | 51.3-51.7 | 67.4-68.6 |
  | tg128 | 19.5-19.8 | 22.0-22.3 |
  | pp16 | 60.0-60.6 | 61.0-61.5 |
  | tg1 | 27.5-28.1 | 28.0-28.2 |

  Per 512-token forward, the stage profiler shows `ds_scores` 3,584 -> 1,104 ms
  and the rest of `ds_token` unchanged (`ds_vb` 806 -> 782, `ds_ffn` 431 -> 443,
  remainder 1,855 -> 1,841). Nemotron is not affected: pp512 88.5-90.1 against
  89.5-90.4, tg128 8.15-8.73 against 8.11-8.27, three runs each.

  Measurements taken on the defective build, which describe the defect and not
  the stage: `ds_scores` grew with the square of the prompt (85 ms at 64 tokens,
  265 at 128, 972 at 256, 3,624 at 512), and fewer threads were slower for pp512
  (41.9-42.5 at 18 threads, 44.1-44.2 at 27, 51.1-51.8 at 36). Both are what
  three serial layers produce. The throughput derived from the 3,624 ms reading,
  about 35 GFLOP/s, is withdrawn: by arithmetic the stage is 126 GFLOP per
  forward, so the fixed build runs it at about 114 GFLOP/s.

  **Still open.** `ds_scores` is now about a quarter of the token loop
  (1,104 of 4,170 ms). Each of the 32 heads streams the layer's cache separately
  for every token, so a pass ordered by cache row with all heads inside is the
  next candidate; it needs a `perf` profile first, which was not taken.

**Falsified: splitting `attentionFused` by query head.** Nemotron decode grows
from 70 ms to 117 ms per token between a 16- and a 512-token context, and the
growth is in `attentionFused` (0.03 -> 0.75 ms per layer). The kernel splits its
work by (token, KV group), so decode had one task per KV head (2 on Nemotron).
Splitting by query head instead (8 tasks, identical per-head arithmetic) changed
nothing: 116.7 ms per token at a 512-token context against 117.4 before, tg128
8.20-8.56 against 8.35-8.94. Thread count is not what limits that stage.
Reverted; the cause of the context-dependent cost is still open.

The bench also took its first decode token from logit row 0, which the engine
does not write for a prompt longer than one token. It now reads the last row, as
generation does. No speed change; it is a harness correctness fix.

## Reproduction

```bash
# engine (CPU-only build)
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF
cmake --build build-cpu --target tinycoder_core tinycoder_bench -j 20
for i in 1 2 3; do
  TINYCODER_GPU=0 TINYCODER_NUMA=off ./build-cpu/benchmarks/tinycoder_bench \
    --model /data/models/gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf \
    --n-prompts 16 --n-gen 1 --reps 1 --threads 36
done

# text gate, CPU-only tree (GPU kernel tests excluded when ENABLE_CUDA=OFF)
TINYCODER_MODEL_PATH=/data/models/gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf \
  TINYCODER_GPU=0 TINYCODER_DEEPSEEK2_RESIDENT=0 \
  ./build-cpu/unit_tests/tinycoder_test \
  --gtest_filter='FullQuestions/SampleQuestionTest.AnswersQuestion/1'
TINYCODER_MODEL_PATH=/data/models/nvidia/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
  TINYCODER_GPU=0 TINYCODER_GEMMA4_GPU=0 \
  ./build-cpu/unit_tests/tinycoder_test \
  --gtest_filter='FullQuestions/SampleQuestionTest.AnswersQuestion/1'
```

Both gates pass and print "Paris". The unit suite reports 133 run, 120 passed, 0
failed (the rest need a checkpoint and skip without `TINYCODER_MODEL_PATH`).

## Re-measure in one window, and where the checkpoint's pages sit

Both GigaChat checkpoints (`q6_K` and `Q4_K_M`) and Nemotron `Q4_K_M` were
re-measured with both engines alternating in one window
([`scripts/cpu_ab_bench.sh`](../../scripts/cpu_ab_bench.sh)); the published rows
are in [`benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md`](../../benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md).
Medians, llama.cpp `7bc93942`, 36 threads:

| checkpoint | protocol | TinyCoder pp / tg | llama.cpp pp / tg |
|---|---|---|---|
| GigaChat `q6_K` | pp16 / tg1 | 53.7 / 22.0 | 62.9 / 17.5 |
| GigaChat `Q4_K_M` | pp16 / tg1 | 61.5 / 28.1 | 79.9 / 21.4 |
| Nemotron `Q4_K_M` | pp16 / tg1 | 82.3 / 14.7 | 110.8 / 11.2 |
| GigaChat `q6_K` | pp512 / tg128 | 63.6 / 19.5 | 126.4 / 17.1 |
| GigaChat `Q4_K_M` | pp512 / tg128 | 68.5 / 25.4 | 128.3 / 26.0 |
| Nemotron `Q4_K_M` | pp512 / tg128 | 88.6 / 7.9 | 198.1 / 12.0 |

llama.cpp is faster on prefill for all three and on decode for Nemotron; this
engine is faster on decode for both GigaChat checkpoints, except that at
`tg128` the `Q4_K_M` pair is 25.4 against 26.0, inside the round-to-round spread
(22.2-25.7 against 23.8-27.4), so that pair does not separate the engines.

**Where the file's pages sit moves both engines.** This engine maps the
checkpoint, so its page-cache pages are the weights while it runs, and the loader
touches them from one thread. After a single-threaded read, 99.9% of GigaChat
`q6_K` was on one socket and the same two binaries read lower: llama.cpp pp16 45
against 62, this engine 50 / 18 against 53 / 22. Reading the file with
`numactl --interleave=all cat` spreads the pages, and the script does that before
the first round. A byte-identical copy on local NVMe was slower (40 / 17), not
faster, which is why the table keeps the NFS file. The earlier published pair for
`q6_K` (60.4 / 27.1 for this engine against 61.5 / 19.2) did not reproduce: llama's
pp16 did, this engine's figure did not in any placement of the pages, with the
pre-fix binary (`0bf3e42`) or the fixed one, with `TINYCODER_HOST_F16` on or off,
or with the engine's own memory interleaved. The row is replaced; the cause of
the earlier reading is not known.

The fix above is visible in the `pp512` rows only as the after column of its own
A/B; this engine's prefill as a share of llama.cpp's, from the medians above, is
0.74-0.85 at `pp16` and 0.45-0.53 at `pp512`. A long prompt is still where the
gap is widest.
