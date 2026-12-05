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
