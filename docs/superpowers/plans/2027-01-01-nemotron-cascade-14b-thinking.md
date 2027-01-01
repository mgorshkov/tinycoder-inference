# Nemotron-Cascade-14B-Thinking (`qwen3` dense) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the Qwen3-14B dense architecture (`qwen3`, with pre-RoPE per-head Q/K RMSNorm) to TinyCoder, build a Q4_K_M GGUF from the official bf16 checkpoint, pass the text gates, and publish pp512/tg128 rows.

**Architecture:** Extend the existing dense `qwen2` path by architecture selection: a new `ARCH_QWEN3`, the same GGUF tensor names without Q/K/V biases plus `attn_q_norm`/`attn_k_norm`, and a QK norm applied in the CPU dense loop and the CUDA dense forward. A repo script converts the official safetensors through llama.cpp to Q4_K_M. The prompt follows the model card's ChatML template. The engine gains no new kernels for the norm: it reuses `kRMSNormRow` per head on the device.

**Tech Stack:** C++20, CUDA sm_75, CMake, llama.cpp converter/`llama-quantize`/`llama-bench`, GoogleTest.

**Spec:** `docs/superpowers/specs/2027-01-01-nemotron-cascade-14b-thinking-design.md`

## Global Constraints

- Branch `nemotron-cascade-14b-thinking` from `main` (contains the `e9fe0dc` nvidia path fix). One feature commit for the whole change, one-line message (subject only, <=255 characters, English); amend while unreleased; do not push. Do not create intermediate commits.
- Checkpoint geometry: 40 layers, hidden 5120, FFN 17408, 40 Q / 8 KV heads, head_dim 128, vocab 151936, rope theta 1e6, rms epsilon 1e-6, no attention bias, untied LM head.
- The row is measured on a 22 GB RTX 2080 Ti on this box; the 11 GB fit is not a gate. sm_75 constraints in AGENTS.md apply.
- Text gate before any throughput number. Canonical protocol: `tinycoder_bench --n-prompts 512 --n-gen 128 --reps 1 --threads 36` on GPU; CPU `TINYCODER_GPU=0 TINYCODER_NUMA=off ... --n-prompts 16 --n-gen 1`; three alternating pairs with `llama-bench -p 512 -n 128 -t 36 -r 1` (CPU `-p 16 -n 1`); bold marks the faster engine per metric.
- A benchmark row requires the gate shape in `unit_tests/ModelTest.cpp`'s allow-list in the same change.
- Build the core target explicitly: `cmake --build build-release --target tinycoder_core tiny_logits_probe tinycoder_test -j 20`; check exit status. Final verification is a clean warning-free build in `/tmp/warn-build` (no `warning:` or `warning #`), `./scripts/check_headers.sh`, and the suite with 0 failed.
- One GPU session at a time; do not kill benchmarks with `pkill -f`.
- The conversion method stays in the repo as `scripts/convert_nemotron_cascade_gguf.sh`; the F16 intermediate is temporary.
- Model paths are under `/data/models/nvidia/nemotron/`.

## Review Focus

1. **QK norm missing on one path** (CPU vs GPU, decode vs prefill, graph-captured decode) — outputs stay fluent but wrong; each path has a gate/cross-check task (Tasks 4, 5).
2. **Think markers split into BPE pieces** instead of `<think>`/`</think>` tokens — prompt mismatch with llama.cpp; tested in Task 3 via `Model::tokenize` and token-id comparison.
3. **Prompt framing not matching the model card** (`/think`/`/no_think`, default system turn, empty-think prefill) — a thinking-only checkpoint may not answer within a gate budget; Task 3 fixes the string and Task 4/5 gates it.
4. **The norm hitting the wrong tensors** (V, or a qwen2/qwen35 model) — regressions or broken attention; Task 5 reruns the dense-family gates and the CPU/GPU agreement check.
5. **Checkpoint conversion wrong or truncated** (wrong architecture metadata, missing `attn_q_norm`) — load failure; Task 1 validates with llama.cpp and Task 2 checks the loaded geometry and that the model loads.

---

### Task 1: Build the Q4_K_M GGUF from the official bf16

**Files:**
- Create: `scripts/convert_nemotron_cascade_gguf.sh`
- Modify: `docs/superpowers/specs/2027-01-01-nemotron-cascade-14b-thinking-design.md` (record size + SHA-256)

**Interfaces:**
- Produces: `/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`, a `general.architecture = qwen3` GGUF.
- Script defaults: source `/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking`, output as above, `LLAMA_DIR=$HOME/git/llama.cpp`, venv `${CASCADE_VENV:-/tmp/nemotron-cascade-venv}`.

- [ ] **Step 1: Create the branch and write the script**

`scripts/convert_nemotron_cascade_gguf.sh` must:
1. `set -euo pipefail`; accept source dir and output path as `$1`/`$2` with the defaults above; check the source has `config.json`.
2. Create the venv if missing and install `torch transformers safetensors gguf numpy` (CPU is enough).
3. Run `"$VENV/bin/python" "$LLAMA_DIR/convert_hf_to_gguf.py" "$SRC" --outfile "$F16" --outtype f16`, where `$F16` is a `mktemp` file in `/tmp`.
4. Run `"$LLAMA_DIR/build/bin/llama-quantize" "$F16" "$OUT" Q4_K_M` (the binary in `~/git/llama.cpp/build/bin` exists).
5. Remove the F16 file via a trap; print the output path and `sha256sum "$OUT"`.

- [ ] **Step 2: Run it**

Run: `./scripts/convert_nemotron_cascade_gguf.sh`
Expected: completes with no error (conversion + quantisation take a while), prints the output path and SHA-256. Do not run another GPU job while it runs.

- [ ] **Step 3: Validate the produced GGUF with llama.cpp**

Run: `~/git/llama.cpp/build-cpu/bin/llama-bench -m /data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf -p 16 -n 1 -t 4 -r 1 -ngl 0`
Expected: exit 0 and a pp16/tg1 row; this proves llama.cpp accepts the architecture and the file is complete.

- [ ] **Step 4: Record the artefact**

Append the file size and SHA-256 to the design doc's "### 1. Checkpoint" section (or the status line) and note the exact conversion script. Do not commit yet.

---

### Task 2: Recognize and load `qwen3`

**Files:**
- Modify: `include/ModelConfig.hpp` (constants, `isSupportedArchitecture`, `isSupportedModel`)
- Modify: `src/cpp/core/GGUFLoader.cpp` (`parseArchKey("qwen3")`, head-dim selection)
- Modify: `src/cpp/core/ModelLoad.cpp` (dense layer loading)
- Test: `unit_tests/ModelTest.cpp` (new `Qwen3ConfigTest`)

**Interfaces:**
- Produces: `tinycoder::ARCH_QWEN3 == "qwen3"`; `isSupportedArchitecture("qwen3") == true`; a loaded model with `config.architecture == "qwen3"` and `layers_[i].attnQNorm`/`attnKNorm` populated from `attn_q_norm.weight`/`attn_k_norm.weight`.
- Consumes: the Task 1 GGUF.

- [ ] **Step 1: Write the failing test**

Add to `unit_tests/ModelTest.cpp`:

```cpp
TEST(Qwen3ConfigTest, LoadsGeometry) {
    if (SharedTestEnv::modelPath.empty()) GTEST_SKIP() << "no model";
    ASSERT_TRUE(SharedTestEnv::modelLoaded) << SharedTestEnv::loadError;
    GGUFLoader loader;
    ASSERT_TRUE(loader.loadMetadata(SharedTestEnv::modelPath));
    const auto &cfg = loader.config();
    ASSERT_EQ(cfg.architecture, "qwen3");
    EXPECT_EQ(cfg.numLayers, 40u);
    EXPECT_EQ(cfg.hiddenSize, 5120u);
    EXPECT_EQ(cfg.intermediateSize, 17408u);
    EXPECT_EQ(cfg.numAttentionHeads, 40u);
    EXPECT_EQ(cfg.numKVHeads, 8u);
    EXPECT_EQ(cfg.headDim, 128u);
    EXPECT_EQ(cfg.vocabSize, 151936u);
    EXPECT_NEAR(cfg.layerNormEpsilon, 1e-6f, 1e-9f);
    EXPECT_NEAR(cfg.ropeTheta, 1e6f, 1.0f);
    EXPECT_TRUE(isSupportedArchitecture("qwen3"));
}
```

- [ ] **Step 2: Run it and witness the failure**

Run: `TINYCODER_MODEL_PATH=/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf ./build-release/unit_tests/tinycoder_test --gtest_filter='Qwen3ConfigTest.*'`
Expected: FAIL (architecture not recognized / model not loaded).

- [ ] **Step 3: Implement recognition and loading**

- `include/ModelConfig.hpp`: `static constexpr const char *ARCH_QWEN3 = "qwen3";` next to `ARCH_QWEN2`; add it to `isSupportedArchitecture`; in `isSupportedModel` match a name containing `"Nemotron-Cascade"` or `"Nemotron Cascade"`.
- `src/cpp/core/GGUFLoader.cpp`: add `parseArchKey("qwen3");` beside the other calls (the shared parser already reads blocks, hidden, FFN, head counts, `rope.freq_base`, `vocab_size`, `layer_norm_rms_epsilon`, `key_length`). Add `ARCH_QWEN3` to the condition that takes `headDim` from `attentionKeyLength` (the branch that lists `ARCH_QWEN35`, `ARCH_GEMMA4`, ...).
- `src/cpp/core/ModelLoad.cpp`: change the dense-layer branch `if (config_.architecture == ARCH_QWEN2)` to also accept `ARCH_QWEN3`. Leave the bias loads in place (they return empty for qwen3) and keep the bias adds qwen2-only. At the end of that branch, for `ARCH_QWEN3` load `attn_q_norm.weight` and `attn_k_norm.weight` into `layers_[i].attnQNorm`/`attnKNorm` and fail the load with a clear message if either is empty.
- Do not add qwen3 to any bias-specific condition (`ModelGPU.cpp` `qwen2Bias`, `ModelForward.cpp` bias adds, the debug files).

- [ ] **Step 4: Run the test and the model load**

Run: `TINYCODER_MODEL_PATH=/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf ./build-release/unit_tests/tinycoder_test --gtest_filter='Qwen3ConfigTest.*'`
Expected: PASS, and the process loads the model (SharedTestEnv::modelLoaded true).

---

### Task 3: Match the model card's prompt and think tokens

**Files:**
- Modify: `src/cpp/core/Tokenizer.cpp`, `include/Tokenizer.hpp`
- Modify: `src/cpp/core/ModelGeneration.cpp`
- Test: `unit_tests/ModelTest.cpp` (new `Qwen3PromptFraming`)

**Interfaces:**
- Produces: `Model::formatChat` for `qwen3` renders the model card's non-tool ChatML; `Model::tokenize("<think>")`/`"</think>"` each return one token.
- Rules: default system turn when the first message is not `system`; user turns before the last get ` /no_think`; the last user turn gets ` /no_think` in no-think mode and ` /think` in thinking mode; assistant history containing `</think>` is re-emitted as `<think>\n...\n</think>\n\n` + answer; generation prompt is `<|im_start|>assistant\n`, followed by `<think>\n\n</think>\n\n` in no-think mode only; `TINYCODER_THINK_PREFILL=0` selects thinking mode.

- [ ] **Step 1: Write the failing test**

Add to `unit_tests/ModelTest.cpp` a `TEST_F(ModelTest, Qwen3PromptFraming)` gated on `SharedTestEnv::config.architecture == ARCH_QWEN3` that checks:
- `formatChat({{"system","S"},{"user","Q"}}, true)` equals
  `<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;
- `formatChat({{"user","Q"}}, true)` prepends `<|im_start|>system\nYou are a helpful and harmless assistant.<|im_end|>\n`;
- with `setenv("TINYCODER_THINK_PREFILL","0",1)` the last user turn carries ` /think` and the prompt ends `<|im_start|>assistant\n` (restore the environment afterwards);
- `tokenize("<think>").size() == 1` and `tokenize("</think>").size() == 1`.

- [ ] **Step 2: Run it and witness the failure**

Run: `TINYCODER_MODEL_PATH=<Task 1 GGUF> ./build-release/unit_tests/tinycoder_test --gtest_filter='ModelTest.Qwen3PromptFraming'`
Expected: FAIL (generic framing, think markers split).

- [ ] **Step 3: Implement**

- `Tokenizer`: add `qwen3` to the `qwen35moe`/`qwen35`/`dory2` branch in `configureForArchitecture` so the special ids are resolved from the loaded vocabulary. Add a `qwen3ThinkSpecials_` flag set for `qwen3`; in `loadFromGGUF`, when it is set, add `<think>` and `</think>` to `specialTokenTexts_` when the vocabulary contains them (mirror the `dory2Specials_` block); do not add them to the EOG set.
- `ModelGeneration.cpp`: insert a `qwen3` branch in `formatChat` before the `chatTemplate.empty()` fallback and the qwen2 branch, implementing the rules above; call `logRenderedPrompt(result)` before returning.

- [ ] **Step 4: Run the test**

Expected: PASS.

- [ ] **Step 5: Prove the prompt token ids match llama.cpp**

Build the oracle (once): compile `scripts/llama_oracle_logits.cpp` against `~/git/llama.cpp` per its header (`-I include`, `-I ggml/include`, `-L build/bin -lllama -lggml -lggml-base -lggml-cpu`, `-Wl,-rpath,...`). Then, with the exact prompt text from the test (system S, user Q, `/no_think`, empty think prefill), run `tiny_logits_probe <gguf> --file <prompt-file> --tokens` and `/tmp/llama_oracle_logits <gguf> --tokenize "$PROMPT"`; the two token id lists must be identical.

---

### Task 4: QK norm on the CPU dense path and the gate

**Files:**
- Modify: `src/cpp/core/ModelForward.cpp` (qwen3 QK norm; no bias changes)
- Modify: `unit_tests/ModelTest.cpp` (GateShape + classifier + token budget)
- Modify: `scripts/text_gate.sh` (two entries)

**Interfaces:**
- Consumes: `Model::applyQKNorms(q, k, seqLen, qHeads, kHeads, qNorm, kNorm, eps)` (already exists) and `preNormEps`.
- Produces: gate label `nemotron cascade 14b q4_k_m` (default/GPU) and `nemotron cascade 14b q4_k_m cpu` (`TINYCODER_GPU=0 TINYCODER_NUMA=off`).

- [ ] **Step 1: Add the gate shape and entries first**

In `ModelTest.cpp`: add `bool qwen3Cascade = false;` to `GateShape`, include it in `any()`, classify `cfg.architecture == "qwen3" && cfg.hiddenSize == 5120 && cfg.numLayers == 40`, and return `384u` from `gateMaxGenTokens` for this shape (thinking mode needs room).
In `scripts/text_gate.sh` add the two entries near the nemotron rows, with the Task 1 GGUF path and expected `Paris`.

- [ ] **Step 2: Run the CPU gate and witness the failure**

Run: `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m cpu"`
Expected: FAIL (garbage/no `Paris`) before the CPU QK norm.

- [ ] **Step 3: Implement the CPU norm**

In `ModelForward.cpp`'s Q/K-norm chain (the `if GEMMA4 / else if QWEN35MOE / else if museArch` block), add an `ARCH_QWEN3` branch that calls `applyQKNorms(qData, kData, seqLen, nHeads, nKVHeads, w.attnQNorm.data(), w.attnKNorm.data(), preNormEps)` when both vectors are non-empty. Do not add qwen3 to the bias-add branch.

- [ ] **Step 4: Run the CPU gates**

Run: `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m cpu"` → PASS.
If the gate fails in the default no-think mode, run the same gate with `TINYCODER_THINK_PREFILL=0`; if thinking mode passes, record the measured choice in the design doc and change the default and the Task 3 prompt test accordingly (the gate, not the design's assumption, decides the default).
Run the whole suite: `TINYCODER_MODEL_PATH=<gguf> TINYCODER_GPU=0 ./build-release/unit_tests/tinycoder_test` → 0 failed (the new shape no longer skips the question tests).

- [ ] **Step 5: Compare with llama.cpp on the CPU path**

Use `tiny_logits_probe <gguf> --ids ...` (or a prompt) and `/tmp/llama_oracle_logits <gguf> ...` for the same prompt; record the top-1 ids and top-5 order and the logit difference in the design doc. They must agree on top-1 and the top-5 ordering for the factual prompt; report the logit gap.

---

### Task 5: QK norm on the resident CUDA dense path

**Files:**
- Modify: `include/GPUCompute.hpp` (`ModelGeometry`)
- Modify: `src/cpp/core/ModelGPU.cpp` (norm pointers, `rmsEps`, geometry)
- Modify: `src/cpp/core/cuda/forward/GPUComputeUpload.cu` (upload norms for dense arch 0)
- Modify: `src/cpp/core/cuda/forward/GPUComputeForward.cu` (norm launches)
- Modify: `src/cpp/core/ModelForward.cpp` (GPU offload dispatch)
- Modify: `src/cpp/core/ModelLoad.cpp` (`speculativeDefaultEnabled`, `speculativeSupported`)

**Interfaces:**
- Produces: `ModelGeometry::rmsEps` (default `1e-6f`); device `attnQNorm`/`attnKNorm` uploaded for dense qwen3; two `kRMSNormRow` launches per layer after the QKV projection and before RoPE, `rows = seqLen * nHeads` (Q) and `seqLen * nKVHeads` (K), `n = headDim`, block 1024, `eps = geom_.rmsEps`.
- Consumes: `kRMSNormRow` from `include/gpu/GpuElementwiseKernels.hpp`; Task 4's gate.

- [ ] **Step 1: Run the GPU gate and witness the failure**

Run: `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m"` (the default/GPU entry)
Expected: FAIL before the GPU norm exists.

- [ ] **Step 2: Implement the device path**

- `include/GPUCompute.hpp`: add `float rmsEps = 1e-6f;` to `ModelGeometry` (dense norm epsilon).
- `ModelGPU.cpp`: for `ARCH_QWEN3` set `dl.attnQNorm`/`dl.attnKNorm` from `w.attnQNorm`/`w.attnKNorm`; set `geom.rmsEps = cfg.layerNormEpsilon > 0.0f ? cfg.layerNormEpsilon : 1e-6f`; keep `geom.qwen2Bias = 0`; `geom.architecture` stays 0.
- `GPUComputeUpload.cu`: in the architecture-0 case upload `dl.attnQNorm`/`dl.attnKNorm` with `uploadF32(..., geom_.headDim, ...)` when the host pointers are present (qwen2 pointers are null → no-op).
- `GPUComputeForward.cu`: after the `kAddBias3` block and before the RoPE/`kRoPEQ...` launches, if `w.attnQNorm != nullptr && w.attnKNorm != nullptr`, launch
  `kRMSNormRow<<<seqLen * nHeads, 1024, 1024 * sizeof(float), g_stream>>>(s.q, s.q, w.attnQNorm, hd, seqLen * nHeads, geom_.rmsEps)`
  and the same for `s.k`/`w.attnKNorm` with `nKV`, and `seqLen * nKV`. This is the same stream as the surrounding launches, so it is captured by the CUDA graph when the decode graph records the layer loop.
- `ModelForward.cpp`: add `ARCH_QWEN3` to the GPU-offload eligibility condition beside `ARCH_QWEN2`.
- `ModelLoad.cpp`: add `ARCH_QWEN3` to `speculativeDefaultEnabled` and `speculativeSupported` beside `ARCH_QWEN2`.

- [ ] **Step 3: Run the GPU gate and the CPU/GPU agreement check**

- `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m"` → PASS.
- Run `tiny_logits_probe` on the same fixed prompt with the GPU path and with `TINYCODER_GPU=0`; the top-1 ids must agree and the logit difference stay small enough not to reorder the top-5 (report it).
- Confirm the decode CUDA graph path ran (it is the default; `TINYCODER_GPU_GRAPH=0` selects the eager path) and the gate passes in both modes. The norm launch is on the same stream with no host sync, so the captured path records it; a graph-mode pass is required.

- [ ] **Step 4: Dense-family regression gates**

Run `./scripts/text_gate.sh qwen2.5`, `./scripts/text_gate.sh 4B`, `./scripts/text_gate.sh 9B` and one qwen35 EXL3 entry; all must PASS (the shared dense path changed). If any gate's shape is not in the allow-list, do not add it without measuring; report it.

---

### Task 6: Benchmark rows, docs, final verification, one commit

**Files:**
- Create: `scripts/nemotron_cascade_ab.sh` (mirror `scripts/dory_ab.sh`: gate first, alternating TinyCoder/llama.cpp pairs; `LLAMA_BENCH_CUDA=$HOME/git/llama.cpp/build-cuda/bin/llama-bench`, `LLAMA_BENCH_CPU=$HOME/git/llama.cpp/build-cpu/bin/llama-bench`, default model the Task 1 GGUF)
- Modify: `benchmarks/gpu/BENCHMARKS-2080TI.md`, `benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md`
- Modify: `MODELS.md`
- Modify: `docs/superpowers/specs/2027-01-01-nemotron-cascade-14b-thinking-design.md` (status, measured numbers, SHA)

**Interfaces:**
- Consumes: Tasks 1–5, the gate, the text gate label.

- [ ] **Step 1: Run the gate through the new script and the three-pair measurement**

Run: `./scripts/nemotron_cascade_ab.sh <gguf> 3`
Expected: the gate passes for both rows, then six alternating GPU pairs (`pp512`/`tg128`) and six CPU pairs (`pp16`/`tg1`); record means and spreads.

- [ ] **Step 2: Add the rows**

Add the `Nemotron-Cascade-14B-Thinking Q4_K_M` row to the GPU table (pp512/tg128 for TinyCoder and llama.cpp; bold the larger per metric) and to the CPU table (pp16/tg1). Add the method paragraph with the exact protocol, the card (one 22 GB RTX 2080 Ti), the gate command, the checkpoint SHA-256, and the CPU/GPU agreement numbers. Add the MODELS.md row and a short section (architecture, what is implemented, the gate, the benchmark link).

- [ ] **Step 3: Final verification**

- Clean warning-free build: follow AGENTS.md's `/tmp/warn-build` recipe; build exit 0 and `grep -nE 'warning:|warning #'` finds nothing.
- `./scripts/check_headers.sh` exits 0.
- `TINYCODER_MODEL_PATH=<gguf> ./build-release/unit_tests/tinycoder_test` → 0 failed.
- `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m"` and the CPU entry → PASS.
- `./scripts/text_gate.sh qwen2.5` (and the Task 5 dense-family set) → PASS.
- `./scripts/check_commit_msg.sh` will run after the commit.

- [ ] **Step 4: Single commit**

`git add` the script, the code, the tests, the docs and benchmark rows; commit on `nemotron-cascade-14b-thinking` with a one-line message of the form
`qwen3: Nemotron-Cascade-14B-Thinking Q4_K_M (2080 Ti pp512 <tc> vs <llama>, tg128 <tc> vs <llama>; CPU pp16 <tc> vs <llama>, tg1 <tc> vs <llama>; gate pass)`
(adjust to the measured numbers, <=255 characters, no body). Run `./scripts/check_commit_msg.sh HEAD` and do not push.
