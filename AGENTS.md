# AGENTS.md

Working notes for anyone (human or agent) touching this repo. Everything here was learned the
expensive way; each rule exists because ignoring it cost a day or produced a false result.

## What this is

A from-scratch C++20/CUDA inference engine. No inference library is linked: GGUF and EXL3 dequant,
the int8 MMA GEMM, the attention and recurrent (gated-delta-net) kernels, and the samplers are all
implemented in this tree. The exception is cuBLAS, used as a plain GEMM.

When adding a kernel, the question to ask is not "does it work" but "how do I prove it agrees with
the reference bit-for-bit or within a stated tolerance, and what would a wrong answer look like?".

## Environment

| | |
|---|---|
| GPU | RTX 2080 Ti, 11 GB, **sm_75**, ~616 GB/s |
| CPU | 2x Xeon E5-2686 v4, 36 threads used by the benchmarks |
| Build dir | `build` |
| Reference model | `/data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw` |

sm_75 constraints that repeatedly matter:

- Native fp16 tensor MMA is **`mma.sync.aligned.m16n8k8`**. `m16n8k16` is sm_80+ and ptxas rejects
  it. `wmma::m16n16k16` already lowers to four `HMMA.1688`.
- fp32-accumulate HMMA runs at **half** rate versus fp16-accumulate. Published tensor peaks for this
  card: **53.8 TFLOPS** with fp32 accumulate, **~107.6 TFLOPS** with fp16 accumulate (nominal 1.55 GHz;
  clocks boost, so a back-to-back microbenchmark measures 46.6-68 TFLOPS for fp32-acc).
- No `cp.async`. Global -> shared staging is synchronous.
- 64K registers per SM. Budget accordingly: an `m16n8` fp32 accumulator is 4 registers, so 16
  tiles x 4 = 64 registers leaves little room. **1024-thread blocks cannot launch** with a
  register-hungry kernel; prefer more work per warp over more warps.
- No `ldmatrix` bank-conflict-free path from a 16-half shared pitch; expect 2-way conflicts unless
  the staging layout is swizzled.

## Build rules

1. **Always name the core target explicitly** when a `.cu` changed:

   ```bash
   cmake --build build --target tinycoder_core -j 20
   ```

   Building only a tool target (`--target tiny_logits_probe`, `--target tinycoder_bench`) leaves the
   core object stale and silently measures the *old* kernel. This produced repeated false
   regressions and one false "improvement" before it was understood.

2. **Check the exit status, never a grep window over the build output.** Piping a failing build
   through `grep " error" | head -5` shows five unrelated warnings, and the error lines sit beyond
   the cut. A stale binary then produces believable numbers. If you must filter, keep the exit code:

   ```bash
   cmake --build build --target tinycoder_core -j 20 || { echo BUILD FAILED; exit 1; }
   ```

   **`-lineinfo` is off by default and costs 2-3x of the fatbin size when enabled.**
   It changes no SASS (verified: `.text` sections byte-identical, 183,432 instructions for
   `GemmEntry.cu` both ways), but nvcc keeps each translation unit's PTX text in the cubin to
   map SASS to source: one arch's `GemmEntry` cubin is 15.4 MB with it and 4.1 MB without, the
   whole archive is 198 MB against 109 MB, and a bench binary 309 MB against 141 MB. Opt in
   with `-DTINYCODER_LINEINFO=ON` for a profiling build, where `ncu` needs the source lines.

3. Rebuild the tool you intend to run after the core, in the same command:

   ```bash
   cmake --build build --target tinycoder_core tiny_logits_probe tinycoder_bench -j 20
   ```

4. **Every source file starts with the project header, byte-identical.** The MIT block at the top
   of `include/AlignedVector.hpp` is the standard: `*.cpp`, `*.cu`, `*.cuh` and `*.hpp` all carry
   it, before `#pragma once` and before any include. "Identical" is literal — a pass over this
   tree found five variants that differed only by a leading space and by where one sentence
   wrapped, which is enough to make "does this file have the header" unanswerable by inspection
   and a license audit indistinguishable from a diff review. The check is runnable:

   ```bash
   ./scripts/check_headers.sh          # exit 0 only when all 166 start with it
   ./scripts/check_headers.sh --fix    # prepend or normalise instead
   ```

   New files are born with it, not retrofitted: the two `deepseek2` kernels added in the prefill
   work shipped without it and had to be swept later. Adding it is a comment-only change, so the
   build stays green — but run the suite anyway, because a header inserted above `#pragma once`
   or above a `#include` that the file's first line relied on is still a source change.

5. **No warnings, on any target, before a commit.** "It compiles" is not the gate; the build must
   be **warning-free**, host and device, for every target. Warnings in this tree are not noise: a
   `floatToHalf` defect that turned every magnitude below `2^-13` into zero (issue #16) is the kind
   of thing a `-Wconversion`-class diagnostic points at, and `-Wunused-variable` has already
   flagged a buffer a refactor had stopped writing. A warning left in place also rots the signal:
   the next real one arrives in a list everyone has learned to skip.

   A **clean** build is the only honest way to see them. CMake will not recompile a translation unit
   whose source did not change, and nvcc reports per architecture, so a stale object hides the
   warning for the arches that were not rebuilt:

   ```bash
   rm -rf /tmp/warn-build
   cmake -B /tmp/warn-build -DCMAKE_BUILD_TYPE=Release
   cmake --build /tmp/warn-build -j 20 > /tmp/warn-build.log 2>&1 || { echo BUILD FAILED; exit 1; }
   grep -nE 'warning:|warning #' /tmp/warn-build.log || echo 'no warnings'
   ```

   The build must exit 0 **and** the `grep` must find nothing. Both spellings matter — GCC prints
   `warning:` and nvcc prints `warning #` (often followed by a `Remark:` about `-diag-suppress`),
   and the nvcc ones are easy to miss in a 100k-line log. Fix the cause: do not `-w` it away and do
   not `-diag-suppress` a warning a code change can remove. A deliberate exception (a genuine false
   positive, or a third-party header) is allowed only with the reason in a comment above the
   suppression, so a reviewer sees it without diffing compiler flags.

6. **A source file that exceeds 2,000 lines is split into multiple files.** Long translation units
   defeat the two things this tree relies on: a reviewer reading a change, and a per-file compiler
   flag set (the shared config adds `-mavx2 -mfma` when ENABLE_AVX2, and the SIMD kernel files add
   `-mf16c` plus their FFN/coop defines; keeping the ISA-specific code in one place is what makes
   that flag list auditable). The
   SIMD kernel files reached 2-7.5k lines and were split along **section boundaries, not equal line
   counts**: the shared aligned allocator and `Vector256` went to a common header, the AVX2 kernels
   became dots/activations, Q2_K-Q3_K batch, K-quant batch, fused FFN + i-quants, grouped MLA, and
   a separate non-ISA dispatch TU; the scalar layer became an `inline` scalar header, the
   single-value dispatch, the batch dispatch, and the x8 packers. A split is a pure movement
   change, so it is proved by the same gates as a behaviour change: parity probe, CPU suite, both
   text gates, and a warning-free build. New files carry the canonical header (rule 4) and the
   correct per-file flags in CMake. Split where the dependencies already are, not at the line
   where the counter crosses 2,000.

7. **Every comment is written in English.** Comments in any source file (`.cpp`, `.cu`, `.cuh`,
   `.hpp`, `.h`, scripts, CMake) are English, whatever language the conversation, the reporter's
   message or the patch being applied was in. A comment in another language is translated when the
   code is added, not left for later: this tree is read by people and agents who do not share that
   language, and a rule, a measured number or a warning nobody can read is the same as no comment.
   Identifiers, strings printed at runtime and text inside test fixtures are not comments and are
   outside this rule.

## Benchmarking

**The only comparable protocol** (default environment, no env vars):

```bash
./build/benchmarks/tinycoder_bench \
  --model /data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw \
  --n-prompts 512 --n-gen 128 --reps 1 --threads 36
```

- `pp512` is prefill, `tg128` is decode. Report both, three runs, spread included.
- **`--n-gen 8` is not comparable** with any number taken at `--n-gen 128`. Mixing them caused two
  false regression alarms.
- **Run benchmarks serially.** Two processes on this GPU contend for bandwidth and produce numbers
  that describe neither. If another session is measuring, wait; do not "just do a quick run".
- Report the environment you ran in. Numbers with env knobs set are not the shipped default and must
  be labelled as such.
- **A throughput number only exists if the text gates pass on the same tree and the same checkpoint.**
  Speed on a path that cannot answer a question is not a result, it is a measurement of wasted work.
  Before any row goes into a benchmark file (`benchmarks/gpu/BENCHMARKS-2080TI.md`, `benchmarks/gpu/BENCHMARKS-3090.md`), run the
  gate over the checkpoint — the script is the authority, and its exit status is the gate:

  ```bash
  ./scripts/text_gate.sh                # every checkpoint in a BENCHMARKS file
  ./scripts/text_gate.sh ornith/Ornith-1.5-9B   # one model
  ```

  It exits non-zero if any checkpoint cannot answer, **and it treats a gtest SKIP as a failure**,
  because `FullQuestions` skips shapes missing from its allow-list (`unit_tests/ModelTest.cpp`,
  `AnswersQuestion`) and a skip reads like a pass in a summary. So: **adding a row to a benchmark
  file requires adding its shape to that allow-list in the same change**, otherwise the
  row has no gate and can silently measure garbage. This is not hypothetical — the 9B row was
  published for weeks from a path that emitted noise, because the 9B was not on the allow-list at
  all, and the 35B-A3B gate existed and could not answer when it was finally run.

### Bold means faster

In every benchmark table under `benchmarks/` and in a design doc's comparison table,
**bold marks the faster engine for that metric**. A bold on the slower number is a
false claim, not a style choice: the Nemotron CPU row once published `**5.09**` for
this engine against llama.cpp's 11.64, and the first draft of the GigaChat CPU row
bolded the engine's new numbers before they had been compared with llama.cpp at the
same protocol.

- For each metric's two cells, compare the numbers and bold the larger one.
  `n/r`, `n/a` and a footnote marker (†, ‡) do not change the comparison.
- Bolding your own column unconditionally is the failure mode to avoid. After editing
  one row, re-read the whole table: a wrong mark in an untouched row stays wrong until
  someone audits it.
- The check is mechanical. For every numeric row assert
  `bold(TinyCoder) == (TinyCoder > llama)` and
  `bold(llama) == (llama > TinyCoder)`, per metric, and fix any row that disagrees —
  including the GLM row, which had no bold at all while llama.cpp was faster on both.

### Acceptance: a row may not get slower

**A change is not accepted unless every row it can touch is faster than, or equal to, the number
already in the corresponding benchmark file** (`benchmarks/gpu/BENCHMARKS-2080TI.md`,
`benchmarks/gpu/BENCHMARKS-3090.md`). That file is the contract, not last week's local run: compare
against the published row, on that file's card, with the canonical protocol above.

- Measure the affected rows **before and after on the same box**, three runs each, and quote the
  spread. This machine drifts: a run was seen at 44% of its neighbours on an otherwise idle card, so
  a single sample is not evidence of anything.
- **A default measured on one architecture must not change another one's rows.** A 3090 default that
  reached sm_75 cost the 4B row 5% of prefill (3 989 against 4 210) and needed a 19-commit bisect to
  find. Gate such a default on the card that justified it (`isSm86()`), and verify both cards.
- A regression that is the **point** of the change (a correctness fix, a format change) is allowed
  only if the row is re-measured and the benchmark file updated in the same commit, with the reason
  in the ledger. "It is slower but more correct" without the new number is not a commit.
- If a row regresses and you cannot say which change caused it, bisect before merging. An
  unexplained 5% is how a published table quietly stops being true.

### Physics and text, in that order

`pp512`/`tg128` say how fast, the question tests say whether it is doing the job at all. Run the
text gate first: a "win" on an incoherent model is the most expensive kind of number in this repo,
because it is the one nobody re-checks.

### Physically impossible results are bugs

Before believing any speedup, check it against the hardware:

```
implied TFLOPS  = 2 * params * tok_s / 1e12       # prefill
implied GB/s    = weight_bytes * tok_s / 1e9      # decode
```

For this card the published tensor peaks are ~53.8 TFLOPS (fp32 accumulate) and ~107.6 TFLOPS (fp16
accumulate); memory peak is ~616 GB/s. A fused EXL3 config once reported **2,085 tok/s** — 112
TFLOPS, above even the fp16-accumulate peak — because it was silently skipping work.
The arithmetic caught it; enthusiasm would not have. The same check later caught a mid-session
artefact at ~2,081 tok/s.

## Optimization workflow

Optimization work for a particular model on particular hardware follows these five
stages, in order. They are not a menu: skipping stage 1 is why "optimizations" here
have repeatedly turned out to be neutral or slower, and skipping stage 5 at the
first failure is why a real lever gets abandoned as "not possible".

1. **Profile the whole path for the case being optimized**, decode or prefill -- they
   have different bottlenecks and must be profiled separately. Decode is
   synchronisation- and bandwidth-bound; prefill is compute-bound. A profile of one
   says nothing about the other.
   - CPU: `perf record -g` on the bench (needs `kernel.perf_event_paranoid <= 1`;
     `cpu-clock` works where hardware events do not). Read the flat symbol list, not
     only the call graph -- inlined kernels attribute their time to a caller.
   - GPU: stage counters first (the `[gpu]` diagnostics, `TINYCODER_GPU_VERBOSE=1`),
     then `ncu` on a single-projection harness. `nsys` for launch/sync timelines:
     a kernel that is not the bottleneck will still look expensive if there are two
     thousand synchronisations around it.
2. **Detect the longest parts and quantify them**, with a number each. "Attention is
   slow" is not a finding; "19 GEMV calls per layer, ~500 synchronisations per token,
   ~250 ms/token of synchronisation against 1.9 ms of data movement" is. Convert the
   candidate to the hardware limits before choosing it:
   `tok_s = bandwidth / bytes_per_token` and `TFLOPS = 2 * params * tok_s / 1e12`
   (see "Physically impossible results are bugs"). A part that is already at the
   roofline is not the one to attack.
3. **Optimize the longest parts one by one**, measuring each change on its own, on
   the same box, before and after. One change per measurement: two at once and a null
   result tells you nothing about which. Keep the text gate green throughout -- a
   faster path that stops answering questions is not an optimization, it is a
   regression with a nicer number.
4. **If something does not help, try another method -- and say so.** Record the
   falsified attempt in the design doc with its measurement, because the next person
   will otherwise re-propose it. A neutral result is a real result: the batch-vs-single
   token wrapper, the per-call allocation removal and the expert-cache plan in this
   repository were each measured, did nothing, and are documented so nobody repeats
   them. Reverting an unproven change is part of the stage, not a failure of it.
5. **Try hard until the optimization succeeds.** The longest part usually needs
   several attempts from different angles: a different kernel, a different data layout,
   a different level of the stack (one `cudaStreamSynchronize` per token instead of
   per projection; a resident weight set instead of per-call uploads; an integer dot
   instead of a dequantise-then-float dot). Expect the first two or three ideas to be
   wrong. Give up on a lever only when the arithmetic says it cannot pay or a
   measurement says it does not -- never because the first implementation of it was
   slower.

## Correctness verification

Run these in order after every change to a compute path. They are cheap and each catches a
different class of mistake.

1. **Kernel parity** — `./build/unit_tests/exl3_gpu_parity`

   Baseline is **0 `[FAIL]`** and **10 `[SKIP]`** (`ALL EXL3 GPU PARITY CHECKS PASSED`, 156 PASS):
   the K>3 cases that the fused GEMM genuinely does not implement are reported as SKIP, not FAIL.
   Compare the *count*, not a feeling. The valuable checks are the identity-probe ones:

   ```
   [PASS] fused gemm vs raw matrix (maxAbsDiff=0.000000)
   [PASS] fused gemm multi-strip (256 rows) vs raw matrix (maxAbsDiff=0.000000)
   ```

   The multi-strip case was added because a `seqLen=16` probe only ever exercises the first
   m-strip, so a broken strip index in a multi-strip kernel passes it. If you add a tiling
   dimension, add a probe that reaches the new dimension.

2. **Logits** — `./build/unit_tests/tiny_logits_probe <model> "def hello():`

   **The gate is the token id and the top-5 ordering. The logit value is not the gate.**

   | path | top-1 id | top-1 logit | top-5 order |
   |---|---|---|---|
   | `TINYCODER_EXL3_INT8=0 TINYCODER_EXL3_LT=0` — old exact-order `cublasGemmEx` | 198 | `19.308748` on a Release build (`19.308743` before the decode affine fold) | 198, 1133, 271, 460, 317 |
   | `TINYCODER_EXL3_INT8=0` — fp32 GEMV, `cublasLt` autotuned (since 2026-11-14) | 198 | `19.3094 +-2e-3` (observed 19.308033 / 19.308840 / 19.309187 / 19.309734 / 19.309408) | 198, 1133, 271, 460, 317 |
   | default — int8 DP4A GEMV (`TINYCODER_EXL3_INT8=2`, since 2026-12-15) | 198 | `19.3055 +-3e-3` (observed 19.305504 Release, 19.308319 Debug) | 198, 1133, 271, 460, 317 |

   All three must print `id=198` with that exact ordering. The default path quantises
   each 128-element activation chunk to int8, so it is **not bit-identical** to the fp32
   GEMV and its logit sits about 3e-3 below it; that is the quantisation, not the
   accumulation-order artefact below, and its band is +-3e-3. `TINYCODER_EXL3_INT8=0`
   restores the fp32 GEMV. The `cublasLt` path's logit may
   move inside +-2e-3 (9e-5 relative over the observed range) because
   `cublasLtMatmulAlgoGetHeuristic` can return a different near-equal candidate in
   a different process, and a different candidate sums k in a different order: it
   is an accumulation-order artefact, the same token wins, and the top-5 never
   reorders. A deviation outside that band is a real bug, not this artefact — the
   GDN-state defect moved the same logit by 16%, four orders of magnitude more.
   Do **not** try to make it bit-exact by pinning the heuristic's `(tile,stages)` —
   `tile=20/stages=0` is returned *twice* per shape with identical attributes and
   35% apart in time (2.538 vs 3.426 ms on k=17408 n=5120), so a first-match pin
   lands on the slow duplicate. `TINYCODER_EXL3_INT8=0 TINYCODER_EXL3_LT=0` is the escape
   hatch that reproduces `19.308748` on a Release build; use it whenever a comparison
   needs the pre-rebaseline k order, because an exactness check there keeps GEMM-order noise
   out of a numeric bisect. `TINYCODER_EXL3_LT_DBG=1` prints the candidate chosen
   per shape.

   The earlier `16.667089` / fused `16.666790` pair was measured with a corrupted
   gated-delta-net state (`kQ35GdnWarpScan` dropped the broadcast of the
   `<state_row, k>` reduction, so the persistent scan state grew without bound).
   The `17.612242` recorded here previously was stale; the tree printed
   `19.308743` on every gate build from then until the 2026-11-14 rebaseline,
   and exllamav3 1.6.6 on the same three token ids prints `id=198
   logit=19.2969` with the same top-5 ordering. Do not "restore" an older value,
   and do not accept a number from a tree another session is mid-edit on —
   verify it reproduces before treating it as a gate.

3. **Long-prompt logits — do not skip this.** The 4-token probe above stayed green for an entire
   day while the engine emitted `NaN` for prompts of 39 tokens or more and generated nothing but
   `!!!!`. A short prompt is not a smoke test for a 27B model. Always also check a **>=45-token
   chat-style prompt** for finite logits, and check that generation answers a factual question.

4. **GGUF int8 GEMM parity** — `./build/unit_tests/int8_gemm_parity <model.gguf>`

   Per-shape gate on the prefill int8 tensor-core GEMM, against an fp64 dot over the
   dequantized rows of the *same* checkpoint. Run it after anything that touches
   `GemmDispatch.cu`, `GemmKernels.cuh` staging, or a quant block layout. Measured floors
   on `ornith/Ornith-1.5-9B-Q4_K_M`: **Q6_K 1.0e-7** (the path is exact — only accumulation
   order), **Q4_K 6.7e-4** (a 4-bit-plus-subblock-min block cannot be represented exactly in
   int8 for `mma.s8`; that is the int8 path's inherent floor, not a defect). Gate 2e-3.
   Read the number, not just the verdict: a Q6_K shape drifting from 1e-7 to 1e-4 is a
   regression the verdict would still call a pass. It found a real defect on its first run:
   `launchSk` had no Q6_K branch, so `int8Gemm` refused every Q6_K shape and the engine
   silently fell back to the integer kernel.

   **Sweep the sequence length: `--seqlen 1,8,64,128`.** The dispatch picks the tile width
   from `seqLen` (`>= 64` → the 128-row tile, `< 64` → 64, `< 32` → 32), so a probe run at one
   sequence length verifies one of three kernels. `m=8` exercises tile 32, `m=64` tile 64,
   `m=128` tile 128; `m<8` is refused by design (`int8Gemm` requires `seqLen >= 8` and
   `cols % 512 == 0`), which the probe reports as SKIP, correctly. This is the same rule as
   the multi-strip case below: if a tiling dimension exists, a probe must reach it.

   Two ways to prove the gate still has teeth, both cheap: run it with `--tolerance 1e-9`
   (must print FAIL and exit 1 — checks the verdict path), and for a kernel change, point a
   dispatch arm at the wrong tile kernel (must be caught: it surfaces as a loud
   `[int8] fallback: kernel launch error` plus SKIP, not as a silent pass).

5. **GGUF decode GEMV parity** — `./build/unit_tests/gemv_decode_parity <model.gguf>`

   The decode counterpart, and until it existed **no tool reached the GGUF decode path** —
   a change there could only be judged by whole-model tok/s, 40 shapes averaged together.
   Same fp64 reference construction. Measured: K-quants and Q8_0 land at **3e-8..1.3e-7**,
   i.e. the mat-vec is numerically exact; the i-quants land at **2.5e-5..3.1e-5**, which is
   not accumulation order — their lattice reconstruction rounds an intermediate the host
   dequant does not. Gate 2e-4 for that reason. Both tools report `verified / skipped /
   outside tolerance` and exit non-zero when they verified nothing, because a run that
   skipped every shape used to print the same clean line as a real pass.

5b. **int8 GEMM contract** — `./build/unit_tests/int8_gemm_shape_probe` must print
   **9 verified, 0 failed**. Two refusals are part of the contract, not failures: m<8
   and `rows % 128 != 0`. The dense stream-k kernels have no partial-row-tile clamp
   (they instantiate `need_check=false`), and the refusal is what keeps that from reading
   past the weight row and writing rows 48..127 over the next token's rows; `int8Gemm`
   enforces it in one place. The probe's n=128 case is exact and n=48/127/129 must be
   refused — if n=48 ever runs again, the gate is gone. This was found via issue #16's
   27B Q4_K_M checkpoint, whose `ssm_alpha` Q8_0 tensor has 48 rows: compute-sanitizer
   named a read 128 B past the weight allocation before the guard existed.

6. **Suite** — `./build/unit_tests/tinycoder_test` must report **0 failed** (119 tests / 102
   passed as of this writing; the total grew from the older 113/96 note, so compare the failure count,
   not the total)
   without a model (the rest skip because they need a checkpoint). With `TINYCODER_MODEL_PATH` set, the gated question tests run instead of skipping; they
   are the ones that catch real inference bugs:

   ```bash
   TINYCODER_MODEL_PATH=/data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw \
     ./build/unit_tests/tinycoder_test --gtest_filter='FullQuestions*'
   ```

   They print the generated text, so read it — a passing keyword check and a plausible-looking
   completion are not the same thing.

   **AVX-512 code needs SDE on this box.** The reference CPU has no AVX-512, so a change in
   `SIMDMatMulVecAVX512.cpp` cannot be judged by the default build. Configure a second tree with
   `-DENABLE_AVX512=ON` and run the suite under Intel SDE (external download, not a repo
   dependency): `sde64 -skx -- build-avx512/unit_tests/tinycoder_test --gtest_filter='DequantizeTest.*'`.
   This is how the Q2_K min term, counted once per lane and then 16 times by the horizontal sum,
   was found and verified (issue #16); the AVX2 build was green throughout.

7. **float32 -> float16 must not flush subnormals.** `GGMLDequantize::floatToHalf` shifted the
   mantissa by `(14 - exp)` and then by another 13, so every magnitude below `2^-13` (1.22e-4)
   converted to **exactly zero**. Everything that writes an fp16 scale went through it, and the one
   that mattered was the GPU path's (now removed) Q8_0 -> Q4_K expert requantiser (`Q4KRequant.hpp` wrote
   `d = maxScale/63`, `dmin = maxMin/63`): on `Ornith-1.5-35B-A3B-Q8_0` the expert weights are
   small (max |w| ~ 0.06), so `d` is subnormal, became 0, and **every routed expert became an
   all-zero matrix**. Symptom: the model emitted `endahendah...` from the first token, its logits
   were nearly input-independent (the same top-1 id for `is`, `France` and a chat prompt), and the
   CPU path — which never requantises — was correct. Witness by magnitude: 7.1e-6 gave 0 (now
   7.09e-6), 1e-4 gave 0 (now 9.996e-5), 1e-8 still gives 0, correctly. The Q8_0 -> Q4_K round-trip
   error on a real expert row went from **247%** to 8.4%. If you add a float->half conversion, test
   it at 1e-6 and 1e-4; the `EXL3Loader` copy of the same function is correct, which is why only the
   GPU-expert path broke.

## Measuring the baseline engine (exllamav3)

The comparison column must be measured on this box with this checkpoint, not quoted. Wheels are
enough; no source build:

```bash
python3 -m venv /tmp/exl3venv
/tmp/exl3venv/bin/pip install torch exllamav3==1.6.6 tokenizers==0.23.3
PATH=/tmp/exl3venv/bin:$PATH /tmp/exl3venv/bin/python scripts/exl3_baseline_bench.py <checkpoint>
PATH=/tmp/exl3venv/bin:$PATH /tmp/exl3venv/bin/python scripts/exl3_ask.py <checkpoint> "What is the capital of France?"
```

- `ninja` must be on `PATH` for their JIT build (the wheel depends on it but does not add it to PATH).
- `tokenizers` must stay below 1.0: exllamav3 1.6.6 calls `Tokenizer.no_truncation()` and
  `no_padding()`, which `tokenizers` 1.0 removed, so an unpinned install fails in
  `Tokenizer.from_config()` with an `AttributeError`. `tokenizers==0.23.3` satisfies exllamav3's
  `tokenizers>=0.21.1` and keeps the baseline runnable.
- `model.load(max_chunk_size=N)` and `Cache(model, max_num_tokens=N)` must agree, and `N` must be a
  multiple of 256, or it asserts / demands more VRAM than the card has.
- `scripts/exl3_ask.py` is the sanity check that the baseline engine is really inferring, and a way
  to prove a suspect checkpoint is fine.

## EXL3 specifics worth knowing before touching the kernels

- Layout is `(k/16, n/16, 16*K)`; **one trellis tile is one 16x16 (k,n) weight tile**, which is one
  GEMM k-step. Decode is arithmetic, not a table gather, and **which arithmetic depends on the
  checkpoint's codebook**: the shipped checkpoints all carry `mul1`, i.e.
  `x*0x83DCD12D -> S = 0x6400 + Sigma(4 bytes) -> h2f(S)*kInv + kBias`, while
  `x*89226354+64248484 -> (x & 0x8fff8fff) ^ 0x3b603b60 -> f(lo)+f(hi)` (3INST) is only the
  fallback that no tensor here uses. Check `quantization_config.json` before optimising either.
  The `mul1` byte sum folds into one `IMAD` + one `dp4a` + one `HADD2`, bit-exactly — the
  `dp4a` low half is the same `uint16_t` payload the scalar path hands to `h2f()`, which is
  rounded to fp16 at that magnitude rather than exact, and identically so on both paths
  (verified over all 65536 windows). It needs the **unsigned** `dp4a` overload: the signed one
  changes 94% of the windows. The K=1 kernel always did this and the K=2/K=3
  kernel did not, which cost 12 integer ops per weight on 55% of the weights. Porting the fold to
  `exl3GemvV3` moved the 27B decode 23.53 -> ~30.8 tok/s. **The EXL3 decode GEMV is integer-ALU
  bound, not bandwidth bound** (24.0 ms/token of int ALU against 5.71 ms of bytes on a 3090), so
  bandwidth arithmetic misleads here until the ALU term is gone.
- The decomposition is `W^T x = Dsv Hn What^T Hk Dsu x`. **RAW mode (default) keeps both Hadamards
  and the scales off the weights**, applied to activations instead. That is what makes the batched
  path cheap. Decoded RAW weights are **O(1)**: measured `max|w| = 3.4531`, RMS `1.0267` on
  `blk.0.mlp.gate_proj` (`tools/exl3_hacc_probe.cu`). The `~2^-7` factor lives in `suh` (RMS 0.009)
  and is applied to the *activation*. An earlier version of this file claimed O(4,000)-O(60,000)
  decoded weights and a `fp16 ulp 3.9` problem that followed from it; both were wrong, and the
  `maxAbsDiff 3.889` that seeded them came from a build that never compiled.
- **fp16 accumulate: measured, and not available on this path.** Three separate facts, all
  reproduced:
  1. `CUBLAS_COMPUTE_16F` on sm_75/CUDA 12.4 is a **silent no-op** — returns `SUCCESS`, launches no
     kernel, never writes the output (`tools/exl3_gemm_acc_probe.cu`).
  2. **A `2^-s` pre-scale does not buy accuracy.** fp16 rounding is *relative*, so scaling operands
     scales the error with the answer: relRms is flat at `4.88e-4` for `s=0..8` against
     `2.10e-4` for fp32-accumulate, and **worse** above `s=8` (subnormal loss). Control with
     operands x2^12 showed the same error at `s=0` and `s=12`.
  3. **The 2x MMA rate is unreachable here.** It is real in isolation (123.4 vs 64.0 TFLOPS), but
     the fused kernel is `ldmatrix`/staging-bound: with the trellis decode compiled out it still
     only reaches 40.7 TFLOPS (fp32-acc) / 39.2 (fp16-acc). Result: fused 2.401 ms (fp32-acc) and
     2.534 ms (fp16-acc) against **1.859 ms** for materialise + cuBLAS. Projected whole-model
     prefill ~565 tok/s versus 672 today.
  Do not re-attempt this without a new idea for the staging bottleneck; the numbers above are the
  falsification.
- The fused prefill kernel and the decode GEMV are different code paths with different coverage:
  prefill has bit-exact parity probes, and **no gtest reaches the decode GEMV**. Two tools do:
  `tools/exl3_gpu_parity` (the shipped `gemvFused` against the CPU reference, 1e-2) and
  `tools/exl3_k1_probe` (per output element against a double reference, 4e-5, on a real checkpoint
  projection). Both default to a K=1 base, so point them at a K=2/K=3 projection when the change is
  in `exl3GemvV3`. That asymmetry is where a bug can live for weeks.

## Operational rules

- **Never `pkill -f tinycoder_bench`.** The pattern matches the shell running the command and kills
  your own session. Use `pgrep -x tinycoder_bench` and kill the PID.
- **`compute-sanitizer` hangs on the 27B model.** Do not use it there; use a small model or a
  single-projection harness for memory checking. It is also unreliable on probes that read
  weights straight from the checkpoint mmap: `memcheck` reports tens of thousands of "out of
  bounds" reads whose nearest allocation is "512 bytes" while the address is 600 MB into the
  file, and its device frames mix three different source files (mis-symbolicated). Those are
  false positives on file-backed weights, not kernel bugs — do not chase them. Use it when the
  buffers under test are `cudaMalloc`ed by the harness itself.
- **Make a commit with a 1-line message; do not push.** The commit stays local on the task
  branch; pushing is the user's call.
- **Do not add date-stamped or changelog paragraphs to README.md.** No "Re-measured <date>", no "an
  earlier edition recorded X". Numbers belong in the table; the procedure belongs in the method
  section; history belongs in the ledger.
- Keep the method for any published number in the repo as a runnable script, not in `/tmp`.
- One session at a time on the GPU, and one editor at a time per file. Two agents editing the same
  `.cu` produce builds and measurements of unknown provenance.

## Versioning and commits

- A feature is developed as **one commit** on a branch whose name describes the task, not the
  release version (for example `3090-optimization`, `native-moe-experts`, `ada-blackwell-support`).
  The version belongs in the release commit and its tag, not in the branch name.
- Squash all changes for that feature into that single commit; do not leave a chain of WIP commits.
- While the feature is unreleased, new changes are **amended** to the existing commit
  (`git commit --amend`) rather than added as a second commit.
- **Commit messages are one line, subject only — no body, no paragraphs.** This is a hard
  requirement, and it is checkable: `./scripts/check_commit_msg.sh` (whole branch by default,
  or `./scripts/check_commit_msg.sh <range|sha>`) exits non-zero for any commit that carries a
  body. Run it before asking for a merge; a multi-line message is a squash-or-amend, not a
  judgement call. Short, true and
  searchable: the number that changed with both sides of the comparison, the defect fixed (so
  `git log --grep` can find it), the gate that now exists. A reader judges the commit from
  `git log --oneline`. Everything else — cost models, negative results, per-file walkthroughs, the
  story of how a bug was found — belongs in the design doc, the plan and the ledger, which is where
  knowledge is supposed to survive. A message that needs a body has become a document in the wrong
  place.
- **A commit message is at most 255 characters, subject included.** The body check alone does not
  bound it: a subject can run to 500 characters and still pass, and `git log --oneline` shows only
  the first screen width, so the numbers a reader looks for are cut off. `./scripts/check_commit_msg.sh`
  enforces both rules and exits non-zero for an over-long subject. Shorten it by moving the detail
  to the design doc or the ledger, not by dropping the numbers.
- Every release is one commit whose one-line message names the feature and its verified numbers.
- When amending, replace the one-line message; there is no body to rewrite.
- **Never claim a number the committed tree cannot reproduce.** If a speed was measured with an env
  knob, on another card, or on a build that is no longer the one being committed, either say so in
  the same sentence or leave the number out.
- **Commit messages are written in English.** One line, subject only, in English, whatever language
  the work was discussed or reported in. `git log --oneline` is how the next reader finds a
  change (`git log --grep` for the defect or the number), and a message in another language is
  invisible to that search. A reporter's summary in another language is not copied into the
  message; its numbers and what changed are restated in English instead.

## Evidence ledger

`.superpowers/sdd/2026-11-11-prefill-parity/progress.md` records what was measured, what was tried
and rejected, and why. Before repeating an experiment, grep it — several levers here (tile sizes,
block counts, fused tile configs, fp16 accumulate without pre-scaling) have already been measured
and falsified, and the negative results include the reason.

Design docs live in `docs/`. The most recent is `docs/specs/exl3-hmma-fused-gemm.md`, including a
section on why the fused kernel loses to materialise+cuBLAS on this hardware and what a rewrite would
need.

## A closing note on reporting

A truthful "slower, and here is the measurement that shows why" is worth more than an unverified
win. Most of the durable knowledge in this repo came from negative results that were reproduced and
written down: fused tiling ceilings, dead int8 block-count levers, the round-trip removal that costs
more than it saves. Report the number, the protocol, the spread, and what limits it.
