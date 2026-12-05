# Deepseek2 (GigaChat3.1) resident GPU rewrite — plan for a fresh session

Status of this tree when this plan was written: GigaChat3.1-10B-A1.8B is
implemented, gate-passing and committed; the GPU offload is correct but measures
**1.63 tok/s** against llama.cpp's CUDA **174.8 tok/s** on the RTX 2080 Ti. The
MLA attention kernel for the resident design is already written, instantiated and
CPU-parity verified. The rewrite below is the remaining work.

Read this document first. It records what is proven, what is measured, and the
exact order of work. Do not re-derive the numbers; they were measured on this box.

---

## 1. The target, measured on this box

Same checkpoint (`/data/models/gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf`), canonical
protocol (`tinycoder_bench --n-prompts 512 --n-gen 128 --threads 36 -r 1`):

| engine | backend | pp512 | tg128 |
|---|---|---|---|
| llama.cpp | CUDA | 2,520.6 tok/s | **174.8 tok/s** |
| this tree | GPU offload (opt-in) | ~2.5 | 1.63 |
| this tree | CPU (default) | 6.3 | 2.58 |

The llama.cpp CUDA build lives at `~/git/llama.cpp/build-cuda` (`-DGGML_CUDA=ON`);
the default build in that checkout is CPU-only (`GGML_CUDA:BOOL=OFF`) and reports
no devices, which is why GPU baselines were unavailable for most of the earlier
work. Rebuild it if it is missing.

## 2. Why the current GPU path is 107x off

Counted from the code: **19 GEMV calls per layer, ~500 per token, each ending in
`cudaStreamSynchronize`**. At ~0.5 ms per synchronisation that is ~250 ms/token.
The bytes are not the problem: 1.15 GB/token at 616 GB/s is **1.9 ms**, and a
fully resident design has ~3x headroom over llama.cpp's 174.8.

So: the fix is residency and one synchronisation per token, not faster kernels.

## 3. What is already proven (do not rebuild these)

- `kWarpAttentionPos<HD, KVT, HDV, vStride>` in
  `include/gpu/GpuAttentionKernels.hpp` now accepts **576-wide Q/K against
  512-wide V** (`HDV`), and a `vStride` (0 = packed) so V can be read straight
  out of a 576-strided latent row. `NV = 18` scores, `NVV = 16` values.
- `kWarpAttentionPos<576, float, 512>` is force-instantiated in
  `src/cpp/core/cuda/deepseek2/Deepseek2Gpu.cu` — the build proves the tiling and
  register budget.
- `deepseek2gpu::mlaAttnDecode(...)` launches it; a host wrapper allocates device
  KV buffers, uploads, launches, copies back.
- `Deepseek2GpuTest.MlaAttnDecodeMatchesCpuReference` verifies it against an fp32
  softmax reference on the real geometry (`maxAbs < 1e-3`, finiteness asserted
  before the tolerance — a NaN passed a tolerance check earlier in this work).
- `deepseek2gpu::headBatchGemv` / `headBatchGemvPadded` / `expertBatchGemv`:
  batched launches over 32 heads (`int8GemvExpert` based) with weight caching.
  `headBatchGemvPadded` zero-pads a 128-wide matrix to 256 columns; a zero block
  contributes nothing to the dot.
- Batching `v_b` then `k_b` took the GPU path 0.99 -> 1.38 -> 1.68 tok/s, gate
  green at each step. Keep that code; the rewrite replaces the *orchestration*,
  not these kernels.

## 4. Established facts (each was measured, do not re-litigate)

- The model is **8.17 GB** and fits the 11 GB card. An earlier claim that resident
  experts cost 8.0 GB *on top of* the model was a double count: the experts **are**
  the bulk of the model.
- **No fused MLA kernel is needed.** llama.cpp
  (`src/models/deepseek2.cpp`, `src/llama-graph.cpp`) runs plain
  `ggml_flash_attn_ext` on 576-wide Q/K with the 512-wide latent as V: it absorbs
  `k_b` into Q, concatenates `q_pe`, uses `kv_cmpr` as V, and applies `wv_b` after
  attention. Cache row layout here is `[512 latent | 64 rope]` = 576 floats.
- Expert routing is **near-uniform**: all 64 experts are used, top-8 = 17% of
  selections; a 2 GB LRU cache hits ~52%. Expert caching does **not** help, because
  the cost is synchronisation, not upload (125 MB/token ~ 12 ms).
- `int8Gemv` requires `cols % 256 == 0` and `seqLen <= 8`; Q6_K/Q8_0 are supported.

## 5. Measured cost of the obvious next step (so you do not over-invest)

Wiring `mlaAttnDecode` alone, keeping everything else as it is, is worth about
**8%** at 100 cached positions: the CPU attention it replaces is ~48 ms/token
(32 heads x 576 x 100 x 2 x 26 layers), while one GPU call adds ~0.5 ms sync plus a
~230 KB cache upload. ~1.76 tok/s. Only do this as part of the rewrite below.

## 6. The rewrite

Replace `Model::forwardDeepseek2`'s per-projection GPU calls with **one device
graph per token**. Concretely, a new function in
`src/cpp/core/cuda/deepseek2/` that owns:

1. **Resident weights** (8.17 GB): upload once, keep device pointers for
   `attn_q`, `attn_kv_a_mqa`, `attn_k_b`, `attn_v_b`, `attn_output`, all
   `ffn_*_exps`, `ffn_*_shexp`, `attn_norm`, `ffn_norm`. The `deviceWeights`
   cache in `Deepseek2Gpu.cu` already does pointer-keyed residency; raise its
   budget and key the 3-D tensors per layer.
2. **Resident activations**: hidden row, q, kv, latent KV cache
   (`positions x 576` per layer, written with `kRoPEQStoreKV`), vOut, ffn
   scratch. Nothing crosses to the host inside a token.
3. **The per-layer sequence, all on `g_stream` with no synchronisation**:
   `rmsnorm` -> `int8Gemv`(q) -> absorb `k_b` (`headBatchGemvPadded`) ->
   rope -> `kWarpAttentionPos<576,float,512>` over the device cache ->
   `headBatchGemv`(v_b) -> `int8Gemv`(attn_output) -> residual ->
   `rmsnorm` -> router -> `expertBatchGemv`(gate,up) -> silu*mul ->
   `expertBatchGemv`(down) -> residual -> shared expert -> residual.
4. **One `cudaStreamSynchronize` per token**, then the LM head (which already has
   the Q6_K x Q8_K integer dot) and the sampler.

Keep the CPU path (`Model::forwardDeepseek2`) untouched and keep the env switch:
the GPU path must remain opt-in until it beats the CPU path, and the text gate must
pass on both.

## 7. Verification, in this order, every step

1. `cmake --build build-2080 --target tinycoder_core tinycoder_test -j 20` — check
   the **exit code**, not a grep window (a stale binary has produced believable
   wrong numbers here).
2. `./build-2080/unit_tests/tinycoder_test` — 119 tests, 0 failed.
3. `TINYCODER_DEEPSEEK2_GPU=1 TINYCODER_MODEL_PATH=<gigachat> \
   ./build-2080/unit_tests/tinycoder_test --gtest_filter='FullQuestions*'` — read
   the generated text, not just the PASS.
4. `./scripts/text_gate.sh gigachat` — must print PASS (answers "Paris").
5. Compare logits against the CPU path on a fixed id sequence
   (`tiny_logits_probe --ids-file`), ids **including BOS** — the ids-file path does
   not prepend BOS, which silently invalidated a day of comparisons.
6. Only then measure: `tinycoder_bench --n-prompts 512 --n-gen 128 --threads 36 -r 1`
   and `-r 2` for spread. Benchmarks serially; nothing else on the GPU.

## 8. Traps that cost days here — do not repeat them

- A probe that compares `fabs(gpu-ref) < tol` **cannot see NaN**. Assert finiteness
  first. An all-NaN GPU GEMV scored as a perfect match this way.
- Q4_K blocks are **144 bytes**, Q6_K **210**. A probe that used 210 for a Q4_K
  tensor produced NaN and looked like a weight defect.
- `--ids-file` skips `tokenize`, so **BOS is not prepended**; gemma4 comparisons
  used 5 tokens against the reference's 6 for many rounds.
- Sampling **three rows** produced a "constant 1/19.07 scale" that was false: over
  all 2048 rows the ratio ranged 0.036-0.057. Measure across the whole tensor.
- `gpu/GpuCommon.hpp` must not be included directly; `GPUComputeInternal.hpp`
  includes it (and the GEMV launchers) inside one anonymous namespace with the
  shared stream.
- Editing a warp kernel in `GpuAttentionKernels.hpp` by pattern-matching text hits
  the neighbouring near-identical kernels. Edit by line range.
- `perf record` needs `kernel.perf_event_paranoid <= 1` (it was 4; the user
  enabled it, then the session ended). Symbol attribution of the AVX2 kernels is
  still poor without `kptr_restrict` relaxed, but the flat profile is usable.

## 9. Definition of done

`tg128 >= 174.8 tok/s` on the RTX 2080 Ti, canonical protocol, with
`./scripts/text_gate.sh gigachat` passing on that exact tree, and a row in
`benchmarks/gpu/BENCHMARKS-2080TI.md` whose TinyCoder columns are no longer
dashes. If the resident design lands but comes in below the reference, publish the
measured number and say so — do not enter a row that mixes protocols or backends.

---

## 10. What was built (2026-12-05, second session)

The resident graph in section 6 exists: `src/cpp/core/cuda/deepseek2/Deepseek2Resident.cu`
plus `include/gpu/Deepseek2Kernels.hpp`. Every weight is uploaded once (8.4 GB,
including a 304 MB saving by concatenating `attn_q`+`attn_kv_a` and each
gate/up pair on the device at upload), the whole token runs on one stream, and the
kernel sequence is captured into one CUDA graph per token. Measured on the
canonical protocol (`--n-prompts 512 --n-gen 128 --threads 36 -r 1`):

| path | pp512 | tg128 |
|---|---|---|
| llama.cpp CUDA (re-measured) | 2,491.0 | 174.54 (short prompt) |
| resident graph, `TINYCODER_DEEPSEEK2_RESIDENT=1` | 190.5 | **178.2** (three runs, spread 0.1%) |
| resident graph, `--n-prompts 8` | — | 187.8 |
| CPU path (default) | 1.5 | 0.72 (O(context) attention) |

That is 110x the 1.63 tok/s this document was written against, and it is at the
roofline arithmetic's limit: 1.34 GB of weights per token against 616 GB/s is
2.2 ms, and the token takes 5.6 ms, of which 1.3 ms is the routed experts
(483 MB), 0.3 ms the LM head (162 MB, 558 GB/s), and ~0.8 ms the split-KV
attention at 512+ positions.

### What made the difference, in order of size

1. **Residency.** The old path re-uploaded the 98 MB expert tensors per call and
   synchronised 442 times per token.
2. **Split-KV MLA attention.** One warp per head left 32 warps scanning 0..pos
   serially: 0.82 ms/token at 64 positions, ~12 ms at 512. 32 windows per head
   plus a combine kernel cut the 512-position decode from 54.5 to 156.8 tok/s.
3. **fp16 absorption matrices.** `attn_k_b`/`attn_v_b` are per-head, short-row
   (512x128, 192x512) and were read by the int8 expert GEMV at ~116 GB/s because
   each 128-thread block fetched one 210-byte row. Dequantised to fp16 once at
   upload and read with 16-byte loads they cost ~0.3 ms instead of 1.08 ms.
4. **Fused norm/Q8_1 and silu/Q8_1 kernels**, and hoisting the activation
   quantisation out of `int8Gemv` (`int8GemvQ8` / `int8GemvExpertQ8`) so five
   projections share one quantised row.
5. **CUDA graph.** 650 nodes at ~0.84 us of replay overhead each (measured with
   `TINYCODER_DS2_NODE_PAD`), so the launch path is ~0.55 ms/token.

### Why it is not the default: the text gate

The gate fails on the resident path and passes on the CPU path. This is not a
kernel defect:

- Layer 1's MoE block (router weights, gate/up/down) matches the CPU reference to
  ~1% element-wise (`TINYCODER_MLA_VERBOSE=1` prints the same line for both).
- Per-layer hidden RMS tracks the CPU reference to 0.2% at layers 0-1 and
  0.7-1.7% thereafter.
- The LM head was checked in isolation: for the same device hidden row, the
  device logit is 14.53830 and a host fp64 dot over the dequantised row is
  14.52947 (`TINYCODER_DS2_LMCHECK=1`).

The gap is the Q8_1 activation quantisation (the same class llama.cpp uses). It
moves the hidden state ~1%, and the LM head's 1536-term dot amplifies that to
1-6 logit units, which is enough to flip a greedy token in this checkpoint
(`mlaScale` here is a calibrated 1.8x fudge, and the loss on the final block
cancels ~66x -- see ModelLoad.cpp). A plain-continuation check shows the same
sensitivity for the CPU path: llama.cpp answers "**Paris**" to "The capital of
France is", this tree (CPU path) answers " Alpha".
 
### Next steps, in order

1. **Make the device projections float-activation** (no Q8_1) for the expert and
   dense GEMMs. `inklingGemv`/`inklingGemvExpertAsync` already decode Q6_K from a
   float activation; the experiment with them in this session produced garbage, so
   the first task is a parity probe for those two entries on these shapes
   (1280x1536 and 1536x1280 with nUsed=4), before wiring them here.
2. **Or fix the reference first.** The CPU path does not reproduce llama.cpp on a
   plain continuation, so a row measured against it is measured against a
   miscalibrated reference. The `1.8f` in `mlaScale` is the first suspect: it is
   calibrated on four tokens and applied at every position.
3. **Prefill.** The resident graph processes prompt tokens one at a time, so
   `pp512` is 190.5 against llama.cpp's 2,491. A batched path is a separate
   project: `int8Gemm` for the dense projections (needs `attn_kv_a` padded from
   576 to 640 rows and the expert `down` GEMM's 1280-wide k dimension handled),
   `inklingGemvBatchedGroupedOffsetsAsync` (type 14 is supported) for the routed
   experts with a per-expert gather/scatter, and `kWarpAttentionPos<576,float,512>`
   as-is (it already loops causally when `seqLen > 1`).

---

## 11. Correctness: the reference was wrong in four places (same day, later)

The section above concluded that the resident graph "cannot pass the text gate
because the model is chaotic". That conclusion was wrong. Checking the engine
against llama.cpp itself -- a `llama.h` harness that decodes the same token ids
and dumps the logits (`/tmp/ref/llama_ref.c`, kept here as
`tools/README` material if it is worth committing) -- found four real defects.
The model is not chaotic; every path was, and the CPU reference in this tree was
wrong too.

| fix | symptom before | after |
|---|---|---|
| Tokenizer: keep only special-token ids the vocabulary contains | `<|im_start|>` encoded to 151644, past a 128256-token table; forward zeroed the row | literal tokens, as llama.cpp |
| Tokenizer: honour `tokenizer.ggml.pre` (`gigachat` -> GPT-2 pattern) | 75 tokens for a prompt llama.cpp tokenizes to 80 | 80, identical ids |
| `mlaScale` = `mscale^2/sqrt(192)`, `mscale = 1 + 0.1*ln(factor)` | 0.140934 (2.6% low vs llama.cpp's 0.144680) | 0.144680 |
| resident: per-head nope slice stride 192, not 128 | q_abs fed from the wrong offsets for heads 1..31 | correct |
| resident: full-warp **broadcast** in the attention reduction | lanes 1..31 used partial scores past 1 position | correct |

Logits against llama.cpp on the gate prompt, resident graph: correlation 0.9990
(12 tokens), 0.9958 (32), 0.9942 (40), 0.9861 (48), 0.9986 (80); rms 0.17-0.51;
greedy top-1 agrees at every length. The CPU path on the same inputs is
0.982-0.990 correlated, i.e. the resident path is *closer* to llama.cpp because
Q8_1 activation quantisation is the arithmetic llama.cpp uses.

Result on the canonical protocol: **tg128 177.8, pp512 190.4**, gate green, and
the row is published. Prefill is now the only 10x-class gap left.

### The point to carry forward

Two of the five defects (the attention reduction without a broadcast, and the
per-head stride) are invisible at position 0: the softmax of a single position is
1, so the attention output is V regardless of Q, and every short-prompt check
passed. **A parity check that only looks at position 0 cannot see the attention
path at all.** The probe that found these compares logits at 12..80 positions
against llama.cpp, and it is the one to keep.

---

## 12. Batched prefill: the target met (pp512 2,506 against 2,491)

The prefill was the last 13x gap. It is now a batched path: the prompt is
processed in one 512-token chunk, so a layer's weights are read once per chunk
instead of once per token.

| | before | after |
|---|---|---|
| pp512 (canonical protocol) | 190.4 | **2,506.3** (2,504.2 / 2,508.0 / 2,506.3) |
| tg128 | 177.80 | **178.70** (178.27 / 178.70 / 178.17) |

Per layer per chunk: `attn_q`+`kv_a` in one `int8Gemm` (the concatenation carries
64 zero rows, because `int8Gemm`'s write-back has no partial-tile clamp and the
stream-k grid wants whole 128-row tiles), `attn_k_b`/`attn_v_b` as per-head
tensor-core GEMMs over head-major activations, one causal MLA attention pass with
two heads and two positions per warp, a device-side router + top-k, one
`int8Gemm` **per expert** over the rows gathered for it (64 launches per tensor),
and the shared expert and dense block as ordinary batched GEMMs.

### What each step was worth (pp512, canonical protocol)

| change | pp512 |
|---|---|
| per-token prefill (baseline of this section) | 190.4 |
| batched chunk 256, grouped dp4a expert GEMV, fp16 absorption | 695 |
| per-expert `int8Gemm` instead of the grouped dp4a GEMV | 1,250 |
| tensor-core `attn_v_b` (rows padded 192->256) instead of fp16 mat-vec | 2,147 |
| `TINYCODER_INT8_GEMM_X=64` (the engine's 128-row tile is wrong for this mix) | 2,339 |
| one counts/off round trip per layer instead of two, 32-row tiles for the experts | 2,377 |
| attention: two heads per warp | 2,380 |
| attention: query hoisted into registers | 2,465 |
| attention: two positions in flight | 2,468 |
| attention writes head-major, dropping the per-layer transpose | **2,506** |

Four-position groups (2,281) and an indexed pointer array in the attention loop
(2,405) both regressed — the live K pointers and score arrays spill.

### Two traps worth keeping

- **`int8Gemm` writes past `seqLen`.** Its stream-k write-back has no per-row clamp
  (that clamp was removed for a measured 4% on full tiles), so an M that is not a
  whole tile multiple writes the zeroed activation tail into the next buffer. A
  128-token prefill reported correlation 0.02 until chunks were forced to whole
  128-row tiles; the remaining tail goes through the per-token graph.
- **A widened K needs re-quantising, not row padding.** Padding `attn_output` from
  6144 to 8192 columns to match a padded `attn_v_b` looked 6% faster and produced
  garbage: 192-element head blocks do not align to 256-element Q6_K blocks, so the
  "padded weight matrix" was never a valid quantised matrix. The transpose that
  drops the padding costs less than the re-quantisation would.
