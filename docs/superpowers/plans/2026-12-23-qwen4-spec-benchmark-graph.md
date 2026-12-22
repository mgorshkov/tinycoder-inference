# Qwen4 spec default and aligned benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the verified Qwen4 token CUDA-graph decode the default (no speculation), and make the two-card Qwen4 comparison use the same prompt token ids, the same timed greedy sampling, no speculation, and one installed llama.cpp build.

**Architecture:** Remove Qwen4 from the speculative-by-default set and keep explicit speculation on the eager path until its host GDN snapshot is graph-safe. Add a shared prompt-token file to the TinyCoder bench, a small llama.cpp C-API runner that uses the same file and the same greedy timing, and an interleaved pair script. The already-implemented token graph becomes the verified default; the separate batch-device-graph plan covers the remaining #2 work.

**Tech Stack:** C++20, CUDA, CMake, bash, llama.cpp C API (external baseline).

**Spec:** [2026-12-23-qwen4-spec-benchmark-graph-design.md](../specs/2026-12-23-qwen4-spec-benchmark-graph-design.md)

## Global Constraints

- Work on branch `qwen4-compact-moe`; preserve the pending pad/route changes; no push.
- Every C++/CUDA source carries the canonical MIT header; every comment is English; every file stays under 2,000 lines.
- No warnings on any target; the clean `/tmp/warn-build` Release build must exit 0 with no `warning:`/`warning #`.
- One feature commit, one line, subject only, <=255 characters; the final tree amends the branch's single commit; no WIP commits.
- Qwen4 rows only for the performance work (#2/#3): do not touch single-card 2080 Ti or 3090 rows. The #1 correctness fix applies to every Qwen4 path, including single-card/3090; their published speculative decode rows are invalidated and need remeasurement.
- A throughput row exists only after the text gate; no row may get slower without a remeasured row and a reason.
- The user already approved the three items and chose Native execution; implement inline.

## Review Focus

- A user who sets `TINYCODER_SPEC=1` (or the MTP drafter) must not get the unverified Qwen4 speculative path; the support is disabled and the graph guard remains for a future re-enable.
- The default no-spec Qwen4 decode must change from the 29 tok/s speculative row to the 47 tok/s verified row; the legacy expert-split row must also have no speculation.
- The paired benchmark must not compare llama's random-token/no-sampling loop with TinyCoder's greedy/sampling loop; both must time the prompt's first argmax and the same number of decode forwards.
- `llama-bench` remains valid for the non-Qwen4 rows; only the Qwen4 rows change method.
- The TinyCoder prompt file must be the exact token ids both engines consume; no engine-specific BOS or tokenizer step is introduced.

---

### Task 1: Qwen4 speculation disabled

**Files:**
- Create: `scripts/qwen4_spec_default_gate.sh`
- Modify: `src/cpp/core/ModelLoad.cpp:2927`
- Modify: `include/Model.hpp:654-661`
- Modify: `src/cpp/core/ModelForwardQwen4TokenGraph.hpp:35-45`
- Modify: `benchmarks/BenchMain.cpp:70-85` and the `--prompt-text` comment

**Interfaces:**
- `Model::speculativeDefaultEnabled()` returns true for `ARCH_QWEN2` and `ARCH_GEMMA4` only.
- `Model::speculativeSupported()` returns false for `ARCH_QWEN4EXP`; explicit `TINYCODER_SPEC=1`, the MTP drafter and `DraftConfig::explicitlyEnabled` cannot enable Qwen4 speculation.
- `tokenGraphAllowed` is false when the environment requests speculation: `TINYCODER_SPEC` non-empty/non-zero, or `TINYCODER_SPEC_DRAFTER=mtp`; kept for a future re-enable.
- `scripts/qwen4_spec_default_gate.sh` runs the default, legacy expert-split, single-card and explicit (`TINYCODER_SPEC=1`) arms, all with `TINYCODER_SPEC_DBG=1` and `--n-gen 16`, and requires no `[spec]` lines in any arm.

- [ ] **Step 1: Write the failing regression gate.**

Create `scripts/qwen4_spec_default_gate.sh` (shebang + repository script-description header, executable) that:
  - uses `MODEL=${MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}`, `BENCH=${BENCH:-build-release/benchmarks/tinycoder_bench}`;
  - runs the default arm, the legacy arm (`TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`), the single-card arm (`TINYCODER_GPUS=1`) and the explicit arm (`TINYCODER_SPEC=1`), all with `--n-gen 16 --reps 1 --threads 36 TINYCODER_SPEC_DBG=1`, and fails if `[spec]` appears in any log.

- [ ] **Step 2: Watch the gate fail.**

Run: `./scripts/qwen4_spec_default_gate.sh`
Expected: both arms fail because the current Qwen4 default emits `[spec]` lines.

- [ ] **Step 3: Disable Qwen4 speculation and the explicit opt-in.**

  - In `src/cpp/core/ModelLoad.cpp`, remove `ARCH_QWEN4EXP` from `speculativeDefaultEnabled()` and from the `speculativeSupported()` architecture list; update the comment to record the greedy parity failure (the explicit path diverges even with the token graph off).
  - Update the `Model.hpp` comments to say Qwen4 is excluded from speculative support, not merely default-off.
  - In `src/cpp/core/ModelForwardQwen4TokenGraph.hpp`, add the `specRequested` env guard to `tokenGraphAllowed` for a future re-enable:
    ```cpp
    const bool specRequested = [] {
        const char *s = std::getenv("TINYCODER_SPEC");
        if (s != nullptr && s[0] != '\0' && s[0] != '0') return true;
        const char *d = std::getenv("TINYCODER_SPEC_DRAFTER");
        if (d == nullptr) return false;
        const std::string drafter(d);
        return drafter == "mtp" || drafter == "2";
    }();
    ```
    and `&& !specRequested`.
  - In `benchmarks/BenchMain.cpp`, replace the comment saying the random prompt finds no N-gram match with: the random prompt can match; Qwen4 speculation is disabled until the greedy parity is fixed.

- [ ] **Step 4: Verify green.**

Run: `./scripts/qwen4_spec_default_gate.sh`
Expected: all arms pass (no `[spec]` for default, legacy, single-card or explicit).

Run: `TEST_BIN=./build-release/unit_tests/tinycoder_test ./scripts/text_gate.sh qwen4-35b-a3b`
Expected: PASS ("Paris") on the default no-spec path.

Run: `TINYCODER_SPEC=1 TEST_BIN=./build-release/unit_tests/tinycoder_test ./scripts/text_gate.sh qwen4-35b-a3b`
Expected: PASS with no-spec path (the explicit request is ignored until the parity is fixed).

Run: `TINYCODER_MODEL_PATH=<qwen4 part1> ./build-release/unit_tests/tinycoder_test --gtest_filter='ModelTest.SpeculativeGenerateGreedyParity'`
Expected: SKIP, because Qwen4 speculative support is disabled. (Before disabling the explicit path, this test failed with the spec sequence diverging after six tokens, even with `TINYCODER_QWEN4_GRAPH=0`.)

- [ ] **Step 5: Rebuild the changed targets and record the default decode**

Run: `cmake --build build-release --target tinycoder_core tinycoder_bench tinycoder_test -j 20`
Expected: exit 0, no warnings.

Run the canonical default row three times and record the mean/spread; expected decode ~46.95 tok/s and the prefill unchanged. The legacy row with its documented env also has speculation off. The current page rows remain until Task 5.

---

### Task 2: TinyCoder bench prompt-token file

**Files:**
- Modify: `benchmarks/BenchMain.cpp` (`BenchOpts`, option parsing, `printUsage`, prompt construction)
- Test: the commands in Step 4

**Interfaces:**
- `--dump-prompt <file>` writes the current default prompt (one integer per whitespace-separated token) and exits 0 before model load.
- `--prompt-ids <file>` reads `<file>` as whitespace-separated token ids, sets `nPrompts` to the file length, and uses it instead of `buildPrompt`/`--prompt-text`.

- [ ] **Step 1: Implement prompt-file options.**

  - Add `std::string promptIdsPath;` and `std::string dumpPromptPath;` to `BenchOpts`.
  - Parse `--prompt-ids <file>` and `--dump-prompt <file>`; document both in `printUsage`.
  - After option validation (and before model load) if `dumpPromptPath` is non-empty, write `buildPrompt(opt.nPrompts)` as whitespace-separated ids to the file and return 0.
  - After model load, if `promptIdsPath` is non-empty, read the file into `prompt` (fail on an out-of-range id), set `opt.nPrompts = prompt.size()`, and skip `--prompt-text`/`buildPrompt`; reject using both `--prompt-ids` and `--prompt-text`.

- [ ] **Step 2: Verify the prompt file.**

Run: `./build-release/benchmarks/tinycoder_bench --dump-prompt /tmp/q4-prompt.txt --n-prompts 512`
Expected: exit 0; `/tmp/q4-prompt.txt` has 512 integers; the first is the `buildPrompt` seed's first token.

Run the Qwen4 bench with `--prompt-ids /tmp/q4-prompt.txt --n-gen 16`; it must load and run; the dumped `TINYCODER_DUMP_TOKENS=1` tokens must match the default prompt run at `--n-gen 16`.

- [ ] **Step 3: Rebuild.**

Run: `cmake --build build-release --target tinycoder_bench -j 20`
Expected: exit 0, no warnings.

---

### Task 3: llama.cpp paired Qwen4 runner

**Files:**
- Create: `scripts/llama_qwen4_pair.cpp` (canonical MIT header, standalone, not part of the TinyCoder build)
- Test: compile and run in Step 3

**Interfaces:**
- Usage: `llama_qwen4_pair <model.gguf> <prompt-ids.txt> <n_gen>`
- It offloads all layers (`n_gpu_layers=99`), uses the default layer split, reads the prompt ids, times the 512-token prompt, samples the first token greedily, then times `n_gen` single-token forwards with greedy sampling, matching `BenchMain`'s `tDec0` placement. Output lines: `pp512 <tok/s>`, `tg128 <tok/s>`, `tokens <ids...>`.

- [ ] **Step 1: Write the runner.**

  - Mirror `scripts/llama_oracle_logits.cpp` for loading, the log callback, and the C API.
  - Set `cp.n_ctx = max(1024, prompt.size() + n_gen + 1)` (the TinyCoder bench's 1024-token floor), `cp.n_batch = 2048`, `cp.n_ubatch = 512`, `cp.n_threads = 36`, `cp.n_threads_batch = 36`; `mp.n_gpu_layers = 99`; run one untimed warmup pass and clear the memory before the measured pass.
  - Build a prompt batch with all prompt tokens, `logits` only on the last row; `llama_decode` + `llama_synchronize`; time it as `pp512`.
  - Read the last-row logits; start the decode clock; argmax the first token; then for each of `n_gen` iterations decode one token, synchronize, and argmax the new last-row logits; stop the clock as `tg128`.
  - Print the timing and the token sequence; use a null log callback except errors.

- [ ] **Step 2: Build it against the current llama.cpp CUDA build.**

Use the installed llama tree and build directory:
`LLAMA_SRC=/home/mike/git/llama.cpp`; link `-L $LLAMA_SRC/build-cuda/bin -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -Wl,-rpath,$LLAMA_SRC/build-cuda/bin`.
Expected: compile and link exit 0.

- [ ] **Step 3: Verify the runner.**

Run it on the Qwen4 checkpoint with `/tmp/q4-prompt.txt` and `128`; expect finite `pp512`/`tg128`, 128 generated ids, and both devices in use. Record the llama build hash from `llama-bench --version`/the git checkout.

---

### Task 4: Interleaved Qwen4 pair benchmark

**Files:**
- Create: `scripts/qwen4_pair_bench.sh` (shebang + description)

**Interfaces:**
- Runs the TinyCoder bench with `--prompt-ids` and the llama runner with the same file, alternating after an unrecorded warmup pair; `TINYCODER_SPEC=0` is explicit for clarity, the installed llama build is recorded, and the GPU must be idle before each run.
- Outputs the means and half(max-min) for both engines.

- [ ] **Step 1: Write the script.**

  - Accept `MODEL`, `PROMPT`, `PAIRS` (default 3), `TINYCODER_BENCH`, `LLAMA_RUNNER`, `LLAMA_SRC` overrides; generate the prompt with `--dump-prompt` if missing.
  - Confirm the runner exists (or build it per Task 3), record `llama-bench --version` and `git -C $LLAMA_SRC rev-parse --short HEAD`.
  - Run one unrecorded warmup pair, then three alternating pairs; parse `pp512`/`tg128` from `tinycoder_bench` and the runner; run the TinyCoder bench with `--prompt-ids` and `--ctx 1024`; report the first-token/prefix greedy divergence (the engines can choose different top-1 tokens on the random prompt) without failing the speed row.
  - Check the GPU is idle between runs; write per-run logs and a results table.

- [ ] **Step 2: Verify.**

Run the script on the Qwen4 default row. Expected: both engines use both cards; the same prompt ids; the same 512/128 counts; the same 1024 context; the same greedy/no-spec timing. Record the row (measured 440.7/46.77 TinyCoder and 2368.1/84.27 llama); it becomes the aligned baseline for the #2 work.

---

### Task 5: Re-baseline the Qwen4 rows and method

**Files:**
- Modify: `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md`
- Modify: `scripts/twocard_bench_all.sh` (Qwen4 baseline selection only)

- [ ] **Step 1: Update the method and baseline provenance.**

Document that Qwen4 rows use `scripts/qwen4_pair_bench.sh` (same prompt file, 1024 context, greedy sampling in the timed decode, no speculation) and the current installed llama.cpp build `de66854b`; name the aligned llama 2368.1/84.27 and 2365.9/84.40, and the old llama-bench 2427.32/90.86 reference.  Leave the other rows on llama-bench; `scripts/twocard_bench_all.sh` routes the Qwen4 rows to the pair.

- [ ] **Step 2: Re-baseline.**

Run the pair script three times after the warmup for the default and legacy Qwen4 rows; compare against the current page rows and the current llama paired baseline. Update a row only if it is not slower; otherwise record both numbers and the reason. The legacy row's known T1 prefill regression (411.5 -> 400.4) must be visible in the report, not hidden.

- [ ] **Step 3: Gates and commit.**

Run the text gates (default and legacy), two-card parity, int8 probes, CPU suite, clean warning build, `check_headers.sh`, and `check_commit_msg.sh`. Amend the branch's single feature commit with the code, the tests/scripts, and the design/plan; no push.

---

## Out of scope / next plan

The prompt/batch device graph from item #2 is a separate plan. It uses the token CUDA graph that already exists, the paired benchmark from this plan as its yardstick, and the [2026-12-20 device-graph design](../specs/2026-12-20-qwen4-llama-device-graph-design.md) as its spec. Its first workstreams are device-resident batch routing/expert indices, no per-layer host CSR or small-group exact-tail sync, fused/device shared-expert/combine/PLE, and a prompt batch graph.
