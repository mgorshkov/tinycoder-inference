# Muse-Glimmer-1.5-30B-INT4 support

## What was added

Muse-Glimmer-1.5-30B is a dense 30B transformer with 52 blocks in a repeating
3-local + 1-global pattern, 32 query heads / 2 KV heads, head_dim 128, hidden
6656, FFN 19968 and vocab 202048. Local blocks use RoPE (theta 500 000) and a
2048-token window; global blocks are NoPE. Attention has an output gate
(`sigmoid(gate) * attn_out` before `o_proj`), Q/K carry per-head RMSNorm with
`qk_scale_factor` folded into the Q weight, and the head applies
`output_multiplier` before a tanh softcap. The engine also applies the
scaleless embedding RMSNorm and the sandwich post-attention / post-FFN RMS
norms (eps 1e-8).

The implementation is text-only, single-card, and grants at most the
2048-token local window. The vision encoder, the official DFlash-2 drafter,
the 1M context and multi-card splitting are not implemented. The published
gate and benchmark path is GPU-only; the generic CPU forward remains an
internal fallback.

### Files

- `include/ModelConfig.hpp`: `ARCH_MUSE_GLIMMER`, `outputMultiplier`,
  `postNormEpsilon`, `museRopeForLayer`.
- `src/cpp/core/GGUFLoader.cpp`: `muse-glimmer` metadata keys
  (`attention.sliding_window_pattern`, `attention.layer_norm_rms_epsilon`,
  `logit_scale`, `final_logit_softcapping`, `rope.dimension_count`).
- `src/cpp/core/ModelLoad.cpp`: layer/head binding, 2048 window cap, and the
  speculative-supported/default flags for Muse.
- `src/cpp/core/Tokenizer.cpp`: Muse control-token mapping and `<|eot|>` EOG.
- `src/cpp/core/ModelGeneration.cpp`: Muse channel/recipient chat framing.
- `src/cpp/core/ModelForward.cpp`, `src/cpp/core/ModelPrimitives.cpp`: generic
  CPU forward fallback (embedding norm, pre/post eps, QK norm, interleaved RoPE
  for the NORM-layout GGUF, NoPE globals, attention gate, output multiplier +
  softcap); not part of the gated GPU path.
- `include/MuseLoader.hpp`, `src/cpp/core/MuseLoader.cpp`: loader for the
  official packed INT4 safetensors folder (`fractional_q4`, group 256, fp16
  scale/offset). The language-model tensors are dequantized and requantized to
  Q4_K, HF names are mapped to `blk.N.*`, Q/K rows are converted from HF's
  rotate_half layout to the NORM layout, the four layer norms fold the +1
  shift, and the QK-norm vectors are synthesized (`qk_scale_factor` / 1).
- `include/gpu/MuseGpu.hpp`, `include/gpu/MuseKernels.hpp`,
  `src/cpp/core/cuda/muse/MuseGpu.cu`: resident CUDA engine (decode CUDA graph,
  chunked prefill, SwiGLU, gated attention, interleaved local RoPE, identity
  tables for NoPE globals, sandwich post norms). The prefill path also owns
  the GPU embedding, the materialized fp16 cuBLAS attention, fused
  norm-to-Q8 / SiLU / attention-gate quantizers, register-cached post-norm
  adds, the Q4_K->fp16 dequant kernel and the size-gated fp16 Q+gate twins.
- `src/cpp/core/cuda/gemm/ActivationQuant.cu`,
  `src/cpp/core/cuda/gemm/GemmDispatch.cu`, `include/Int8Gemm.hpp`: shared
  Q8_1 activation quantization helpers (plain, SiLU+up, attention-gate
  sigmoid), `int8GemmQ8` / `int8GemmQ8TileX`, and the per-shape tile override
  used for the Muse QKV projections.
- `src/cpp/core/ModelForwardMuse.cpp`: Model bridge; honours both
  `TINYCODER_MUSE_GPU=0` and the global `TINYCODER_GPU=0`.

## Correctness

- `tiny_logits_probe` on the GGUF with `"def hello():"` gives the same top-5
  as llama.cpp: ids 72, 13266, 677, 1102, 220. The raw logits differ only in
  accumulation order (15.99 vs 15.97 for the top-1).
- The 512-token random prompt preserves the top-5 order through both the int8
  and the fp16 Q+gate paths: ids 708, 1845, 220, 473, 2611. The fp16 path
  changes the logits only at the accumulation/rounding level, not the ordering.
- `scripts/text_gate.sh muse` passes both GPU entries: the official Q4_K GGUF
  and the packed INT4 folder through the MuseLoader. Both formats answer
  "Paris" on the short and the >=45-token long prompt. The CPU forward remains
  an internal fallback and is not gated or benchmarked.
- A 406-token `formatChat` prompt (the 8x repeated France context plus the
  factual question) answers "Probably Paris." greedily on both the GGUF and the
  packed folder. The first 384-token chunk runs the combined Q+gate, K+V,
  gate+up, materialized attention and (when resident) fp16-twin prefill path;
  the 22-token remainder runs through `enqueueToken`. This is the regression
  check for the long-prefill optimizations.
- `LongPromptQuestionTest` covers the small long-prompt regime; the Muse shape
  is on the `GateShape` allow-list in `unit_tests/ModelTest.cpp`.
- `ModelTest.SpeculativeGenerateGreedyParity` passes on the Muse GGUF: the
  default n-gram speculation keeps the greedy output token-identical to the
  non-speculative path.
- Release suite: 208 tests run, 177 passed, 0 failed (the rest skip without a
  checkpoint). `./scripts/check_headers.sh` reports 270 files with the
  canonical header.
- Memory: with 49/52 fp16 Q+gate twins resident, the 22 GB card reports
  20,728 MiB total device residency (the model is 14,959 MiB on disk). The 1
  GiB reserve before twin allocation holds the cuBLAS workspace and the decode
  graph.

## Performance (one 22 GB RTX 2080 Ti, sm_75, Release)

Three alternating pairs, `tinycoder_bench --n-prompts 512 --n-gen 128
--threads 36` and `llama-bench -p 512 -n 128 -t 36 -r 1` on one card:

| | TinyCoder | llama.cpp |
|---|---:|---:|
| pp512 | 881.8 +/- 3.7 | 867.4 +/- 7.0 |
| tg128 | 66.3 +/- 0.30 | 31.75 +/- 0.04 |

TinyCoder is ~1.7% faster on prefill and ~2.09x faster on decode. The
checkpoint is 14.6 GiB and cannot fit the 11 GB reference card; the benchmark
file carries a note for the 22 GB variant. The decode figure includes the
default n-gram speculation (`TINYCODER_SPEC=0` gives 29.7 tok/s on the same
card). The row uses 49/52 resident fp16 Q+gate twins (~5.0 GiB); the twins are
fitted against free VRAM; they are enabled by default on sm_75, can be forced
elsewhere with `TINYCODER_MUSE_FP16=1`, and can be disabled with `=0`.

### Prefill path and stage profile

The prefill path was optimized from the initial 758.3 pp512 to the measured
881.8 pp512 (a 16% gain) with these changes:

- **GPU token embeddings**: the token_embd table is resident and the gather +
  scaleless RMSNorm runs on the GPU (`kMuseEmbedQ4K`), removing the host
  dequant + H2D staging (21.4 ms -> 0.10 ms in the stage profile).
- **Materialized fp16 prefill attention**: QK^T and PV run through cuBLAS fp16
  on the tensor cores, batched per KV-head group, with a warp-per-row causal
  softmax and a strided Q->fp16 conversion. Attention fell from 57.6 ms to
  14.8 ms. The first cuBLAS QK call has a ~46 ms cold kernel-load cost; the
  benchmark's warmup absorbs it, and the text gate prompts use the warp path.
- **Combined projections**: Q+gate (8192 rows), K+V (512 rows) and ffn gate+up
  (39936 rows) are uploaded contiguously and run as single GEMMs; K+V is split
  with two small device-to-device 2D copies. Q+gate also carries a 2*qRows row
  stride through Q norm, RoPE, attention and the gate quantizer.
- **Shared Q8_1 activations**: the norm produces one Q8_1 DS4 activation for
  all four QKV projections; the FFN gate+up shares its own. The norm-to-Q8
  kernel (`kMuseNormQ8Ds4`) writes the Q8 layout without a float-norm round
  trip, and the SiLU / attention-gate quantizers fuse their activations into
  the next GEMM's input quantization.
- **Register-cached post-norm adds**: for the 6656-wide rows each thread keeps
  its 26 branch values in registers, so the second pass does not re-read the
  branch (post-norm pairs: 5.86 ms -> 4.40 ms). The post-attn and post-FFN
  norms are otherwise unchanged.
- **fp16 Q+gate twins**: the Q+gate weight matrix is dequantized once to fp16
  (`kMuseDequantQ4KF16`) and used by a cuBLAS fp16 GEMM with fp32 accumulate.
  The standalone GEMM measured 11.7% faster than int8 for this shape, and the
  49/52 resident twin layers lower the qkv stage from 69.1 ms to 59.9 ms. The
  norm kernel emits the fp16 activation alongside the Q8_1 activation for the
  k/v int8 projections.
- **n-gram speculation + batched verification head**: Muse uses the default
  n-gram drafter, and the all-logits verification batch reads the 202048x6656
  LM head once per batch rather than once per row. `TINYCODER_SPEC=0` drops
  decode from 66.3 to 29.7 tok/s.

Warm 512-token prefill stage profile (`TINYCODER_MUSE_PROF=1`, the paired-run
clock is slightly lower than this single run): total 578.21 ms; FFN gate/up
290.04 ms, FFN down 146.56 ms, QKV+gate 59.92 ms, attnO 32.27 ms, attention
14.83 ms, silu 10.17 ms, post-attn add 4.40 ms, post-FFN add 4.40 ms,
attention gate 2.42 ms, attn norm 4.27 ms, ffn norm 3.64 ms, headnorm 2.89 ms,
KV store 2.28 ms, embed 0.10 ms. The FFN GEMMs run at ~48-49 TFLOPS on the
int8 path; the int8 tensor roof is much higher, but the Q4_K dequant/staging
is the limiter. Decode is bandwidth- and launch/overhead-bound; the batched
verification head and the GPU embedding keep the LM head and embedding off the
host.

### Tried and rejected

- `TINYCODER_INT8_GEMM_BLOCKS=2/4/8`, `TINYCODER_INT8_GEMM_TP=1`,
  `TINYCODER_INT8_GEMM_X=64/32`, `TINYCODER_INT8_GEMM_FILL=0`: all neutral or
  slower than the defaults. On the pre-fp16-twin tree the sweep measured 865.6
  pp512 default against 827.0 (TP=1), 803.7 (BLOCKS=2), 743.6 (BLOCKS=4) and
  849.5 (FILL=0); the defaults stand.
- Per-shape `blocksPerSm=8` for the FFN-down shape (6656x19968) looked faster
  in an isolated probe (3.319 vs 3.525 ms), but on the pre-fp16-twin tree the
  whole-model prefill fell from 580.5 ms to 611.0 ms, so it was reverted.
- A fused post-norm-add + next-norm + Q8 kernel kept the updated residual in
  shared memory. On the pre-fp16-twin tree it was slower than the separate
  kernels (10.1 ms/pair versus 9.55 ms/pair) because the shared-memory
  footprint cut occupancy; it was reverted. The register-cached post-norm add above is the version kept.
- The materialized attention with one cuBLAS call per query head was launch
  bound (73.8 ms); batching the 16 heads that share a KV head brought it to
  ~60.5 ms, and the warp-per-row softmax plus the block-per-row softmax
  replacement brought it to the current 14.8 ms. The old block-per-row softmax
  and the old per-head loop were removed.
- An fp16 twin for attnO is slower than int8 on this card (6656x4096: 0.590 ms
  fp16 vs 0.576 ms int8), so only the Q+gate matrix is twinned.
- The first materialized-attention cuBLAS call costs ~46 ms of one-time kernel
  setup. The benchmark's warmup absorbs it; a cold `generate` call pays it once.

## Logical next levers

- The official DFlash-2 drafter (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`,
  1.88 GB) is still the largest general-purpose decode multiplier; it needs
  target hidden states from layers [2, 14, 26, 38, 50], a block-diffusion
  draft pass and a verification batch. The engine already accepts `allLogits`
  batches and reads the LM head once per verification batch, but the drafter
  is not wired. The n-gram drafter is enabled by default.
- A flash-attention prefill kernel could remove the scores/P16 materialization
  and the separate Q->fp16 conversion. Attention is 14.8 ms; its QK/PV GEMMs
  are ~10 ms, the softmax ~4 ms and the Q16 conversion ~1.5 ms. Fusing the
  Q/K norm + RoPE + Q16 conversion into one or two kernels is the smaller
  version of the same lever.
- The FFN GEMMs are ~76% of prefill and int8-dequant-bound at ~48-49 TFLOPS.
  A lower-overhead Q4_K dequant path, or resident fp16 twins for more matrices
  where the VRAM allows, is the deeper lever. The 22 GB card has ~1.2 GiB free
  after the 49/52 Q+gate twins.
- The vision encoder, DFlash-2 drafter, 1M context and multi-card split remain
  unimplemented. The granted window is capped at the 2048-token local window.
