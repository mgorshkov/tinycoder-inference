# Benchmarking on RTX 3090: GPU Performance (TinyCoder vs llama.cpp)

**Status: no row is *published* yet.** Two rented sessions are recorded as **reported**:
§1.1 (2026-11-20, TinyCoder only, commit `6c578a5`) and §1.2 (2026-11-26, with
llama.cpp, the PrismML fork and exllamav3 measured on the same card in the same
session). The §1 table shows the §1.2 numbers because it is the card's only complete
comparison; **every cell there was measured on a different machine and is not reproduced
in this repository.** The stands' documents are summarised here, not republished.
Neither session ran this repository's `scripts/text_gate.sh` or reported a fallback
counter, and §1.2 does not record a commit, so nothing here may be quoted as a published
row until §2 is satisfied.

Per-card benchmark files: this one is the **RTX 3090** (24 GB, sm_86, GA102, 82 SMs,
936 GB/s, 100 KB smem/SM, 99 KB opt-in per block, `cp.async`, `mma.m16n8k32` int8).
The reference box is [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md); the newer cards have
[BENCHMARKS-4090.md](BENCHMARKS-4090.md) and [BENCHMARKS-5090.md](BENCHMARKS-5090.md)
templates. A number is only comparable within the file for the card it was measured on,
and a row's baseline column must be measured on the same card in the same session.

## 1. GPU comparison (TinyCoder vs llama.cpp / exllamav3)

Columns follow the same benchmark defaults as the 2080 Ti file:
`tinycoder_bench --n-prompts 512 --n-gen 128` (**pp512 / tg128**), except that the
stand's box has 32 hardware threads, so §1.2 used `--threads 32`. Values are tok/s.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** | decode % of memory roof | prefill % of int8 roof |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.68 GB | full offload | 14 872 | 440.2 | llama.cpp | 12 773 (±30%) | 396.2 | 33.5% | 18.7% |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.67 GB | full offload | 14 895 | 417.4 | llama.cpp | 15 837 (±32%) | 360.5 | 31.4% | 18.7% |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | full offload | — | — | llama.cpp | — | — | — | — |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.6 GB | full offload | 3 847 | 188.1 | llama.cpp | 4 500 | 180.1 | 54.9% | 23.9% |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 3.1 GB | full offload | 4 461 | 175.0 | llama.cpp | 5 306 (±18%) | 174.2 | 61.3% | 27.7% |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 7.2 GB | full offload | 1 430 | 69.1 | PrismML llama.cpp (fork) | 1 644 | 85.9 | 56.0% | 31.3% |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.9 GB | full offload | 1 429 | 68.1 | PrismML llama.cpp (fork) | 1 712 | 96.3 | 55.2% ³ | 31.3% |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | full offload | 4 051 | 114.6 | llama.cpp | 4 703 (±16%) | 126.1 | 76.2% | 29.6% |
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 36.9 GB | **GPU-resident experts** (Q4_K) ² | 162.9 | 35.0 | llama.cpp `-ncmoe 99` | 205.8 | 9.2 | — | — |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | full offload | 1 671 ¹ | 60.6 ¹ | llama.cpp, Unsloth branch | 1 410 | 61.9 | 57.9% | 35.5% |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 9.0 GB | full offload | 936 | 35.0 | exllamav3 1.6.6 | 1 214 | 59.6 | 35.4% | 20.6% |

These are **reported** figures from §1.2: one session on a rented 3090, not this
repository. The stand's own question test passed 9 of its 10 rows; the EXL3 row answered
`Paris` correctly but in one token, below the stand's five-token minimum, so it is
recorded as an unpassed check there. No tok/s cell is bolded: llama.cpp's own prefill
moved 12–32% between pairs on the small models, so a one-number "winner" on those rows
would be false precision. Qwen3.5-4B is kept on the card's row list for a future run;
the 2026-11-26 stand did not run it.

The last two columns are the reason this file exists. Absolute tok/s says nothing about
whether the kernels are good on this card; the ratio against the **measured** roof does.
The §1.2 session measured **889 GB/s** memory and **245 TOPS** int8 tensor in its own run
(not the card's nominal 936 GB/s / 284 TOPS), because a 3090's delivered clock and memory
temperature move both numbers. Decode % = resident weight bytes × tg128 / 889; prefill %
= 2 × params × pp512 / 245.

¹ Inkling-2-Mini's TinyCoder cell is a **single run** through the full-device CUDA graph
(`TINYCODER_INKLING_GPU=1`), not the mean of three pairs, on a build with the
scratch-arena fix; before that fix the CUDA graph failed with `invalid argument` and
silently fell back to the CPU at ~1.4 tok/s. The baseline is the Unsloth llama.cpp branch
(the same baseline as the 2080 Ti row). Stock llama.cpp measured 1 634 / 66.7 in the same
session: against stock, TinyCoder still leads prefill (1 671 vs 1 634) and trails decode
(60.6 vs 66.7).

² Ornith-1.5-35B-A3B is **not a like-for-like row**, and it is not this tree's default:
the stand's build kept the **Q8_0 experts requantised to Q4_K on the 24 GB card**, while
llama.cpp `-ncmoe 99` kept the native **Q8_0** experts on the CPU with ~3 GB of VRAM in
use — two different quantisations and two different residency plans, not two kernels.
The requantising path no longer exists here (since `a4af87f` the default is native Q8_0
experts on the CPU with a per-layer staged slice on the GPU), so the row cannot be
reproduced in this tree. At 36.9 GB the native file does not fit on this card either, so
the current default has no fully resident 3090 number. Its percentage cells are blank
because neither the resident bytes nor the parameter count is that of the linked
checkpoint's own quantisation.

³ Ternary-Bonsai `ptq1_0`'s 55.2% is computed on **7.2 GB**, not on its 5.9 GB file: by
default the loader transcodes the 28 B/block PTQ1_0 pack into the 34 B/block PQ2_0
layout (`ModelLoad.cpp`), so the resident weights are PQ2_0-sized, exactly like the
`pq2_0` row above. Using the file size would give ~45%; that is not what the decoder
reads.

### 1.1 Reported numbers, rented stand (2026-11-20)

Box: Xeon E5-2678 v3 (12c/24t, AVX2), 30 GiB RAM, **one** RTX 3090 on PCIe 3.0 x16,
driver 595.99.02, nvcc 13.1. Build: `-DENABLE_CUDA=ON -DENABLE_AVX2=ON
-DENABLE_AVX512=OFF -DENABLE_AMX=OFF`, arches 75;80;86, commit `6c578a5` — i.e.
**before** the sm_86 Q6_K int8 branch and before the fp16 subnormal fix, both of which
change the rows marked †. Protocol: `tinycoder_bench --n-prompts 512 --n-gen 128
--reps 3 --threads 24 --gpu`, three consecutive runs, spread < 1 %. Note the two
deviations from §3: **24 threads** (the box has 24) and no interleaved baseline columns.

| Model (checkpoint) | VRAM GiB | **pp512** | **tg128** | server tg, 512-token prompt | notes |
|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k` (unsloth)](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 3.3 | **22 343** | **415.8** | 234.5 | int8 prefill healthy |
| [Qwen2.5-Coder-1.5B `iq3_xxs` (ggml-org)](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 3.2 | 22 598 | 403.0 | 224.2 | |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 7.0 | 5 337 | 165.4 | 123.2 | |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 7.4 | 5 374 | 159.7 | 122.4 | |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 13.4 | 1 368 | 69.0 | 57.2 | 17.11: 27.7 / 24.6 |
| Ornith-1.5-35B-A3B `Q4_K_M` † | 22.8 | **129** | 62.2 | 52.2 | ~3000 `[int8] launch failed (type=14 …)` per run; 17.11: 130 / 61.5 |
| Qwen3.6-35B-A3B `UD-Q4_K_M` (unsloth) † | 22.9 | 102 | 59.1 | 48.0 | 5 180 `[int8] launch failed`; window 26 880 (VRAM-limited) |
| Qwen3.6-35B-A3B `UD-IQ1_M` (unsloth) † | 11.8 | **81** | 51.7 | 45.1 | same fallback lines |
| Qwen3.6-27B `UD-Q4_K_XL` (unsloth) | 23.2 | 360 | 33.4 | 19.9 | no fallback lines in its log |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 15.0 | 1 172 | 27.0 | 25.1 | 17.11: 1173 / 26.6 |
| Qwen3.8-27B `UD-Q4_K_M` (unsloth) † | 22.7 | **32** | 12.8 | 12.4 | `kQuantizeQ8K_Batch: invalid configuration argument` (510×); aborted by the stand's 15 tok/s rule |
| Qwen2.5-Coder-1.5B `Q2_K` (bartowski) | 1.1 | — | ~20 | — | **CPU only**: `token embedding quant type 14 not implemented by GPU kernels` |
| Gemma 4 26B-A4B `UD-Q4_K_XL` (unsloth) | — | — | — | — | does not load: `Missing attention weights for layer 5` (global layers share V) |

The rented stand's 35B row is the **`Q4_K_M`** quantization from
`ornith-ai/Ornith-1.5-35B-A3B-GGUF`, not the `q8_0` file linked in §1; the two are
different artefacts of the same model and their speeds are not comparable cell-for-cell.

† measured before the two engine fixes in
`docs/superpowers/plans/2026-11-22-engine-defects-from-3090-report.md` (the sm_86 Q6_K
int8 branch and the fp16 subnormal fix); both have since landed, so these rows are
pre-fix and are not comparable with current ones. The 35B rows above are fully
device-resident (`Q4_K_M`/`IQ1_M` fit 24 GB), not hybrid, so they are unaffected by the
hybrid-CPU-expert default.

**Server vs `tinycoder_bench`:** the gateway loses 3–44 % of decode, monotonically with
model speed (1.5B 415.8 → 234.5, −44 %; 7B 165.4 → 123.2, −26 %; Bonsai 69.0 → 57.2,
−17 %; 35B 62.2 → 52.2, −16 %; EXL3 27.0 → 25.1, −7 %). That is a fixed per-token cost in
the gateway/SSE path, not an engine number; report §4.7 has the measurement.

That session had no baseline column and no roof measured in-session; it is kept as the
earlier provenance and is **not mixed with §1.2**. The two sessions disagree by 1.5x on
the 1.5B prefill (22 343 vs 14 872) and by 6% on its decode (415.8 vs 440.2), so no row
averages them, and the 1.5x prefill gap is itself a reason to re-measure before trusting
either. The earlier session's other findings stand as measured there: against the
*specification* roof the dense rows sat at 31–49% of memory bandwidth, the ALU-bound
EXL3 row at 25%, and the 27B/35B prefill rows at 0.6–3% of the int8 roof (that gap was
the Q6_K fallback, since fixed); long-context prefill on a 27B ran at 167 tok/s for 60k
tokens where 512 tokens ran at 1 206, and 182k tokens took 51 minutes to first token.
Its NInfer comparison (97–110 tok/s decode with DFlash2 speculation, ~49 without) is a
different Qwen3.8-27B quantisation — an engine comparison at the reported level, not a
same-checkpoint one.

### 1.2 Reported numbers, second rented stand (2026-11-26)

The session behind §1's table. It ran on **two RTX 3090s**; the stand's "GPU is free"
check looked at every card while card 0 was serving a foreign
`text-embeddings-router`, so the measurements were taken on **card 1** with the stand's
own script. The box exposes **32 hardware threads** (its ceiling, not the §3 target of
36). The report names no commit or build line; the Inkling cell needs the scratch-arena
fix this tree carries as `e664947` (the stand patched three lines locally), and the 35B
cell needs the GPU Q4_K expert requantiser this tree removed in `a4af87f`. Protocol:
`tinycoder_bench --n-prompts 512 --n-gen 128 --reps 3 --threads 32`, three alternating
interleaved pairs against the baseline, warm means. TinyCoder's columns and every
baseline decode column were stable under 1%; the exceptions are stated per row —
llama.cpp's prefill moved **12–32%** between pairs on the small models (shown as ± in
§1), the Inkling TinyCoder cell is a **single run**, and exllamav3's first pair is cold,
so its cell is the mean of the two warm pairs.

Roofs measured in the same session: **889 GB/s** memory and **245 TOPS** int8 tensor,
against the card's nominal 936 GB/s and 284 TOPS. The two percentage columns use those
delivered numbers, not the spec sheet. The `ptq1_0` decode cell is the one that needs
the §1 footnote: its 7.2 GB is the resident PQ2_0-layout expansion of a 5.9 GB file, not
a typo.

Text check: the stand's own question test passed **9 of its 10** rows. The EXL3 row
answered `Paris` correctly but in **one token**, and the rule requires at least five, so
it is recorded as not passing there. That is not `scripts/text_gate.sh`, which is what §2
requires on this box.

The session found two engine bugs, both fixed in `e664947`:

- **Inkling's scratch arena was under-budgeted.** `InklingForward.cu` reserved 8 hidden
  rows for the attention-residual block bank, while the looped layout's `take()` calls
  advance by `slots + 2` (= 50 for Inkling-2-Mini). The logits and the embedded-row
  staging at the end of the arena therefore landed past its allocation. On the 3090 the
  CUDA graph failed with `invalid argument` on both layouts, the engine **silently fell
  back to the CPU at ~1.4 tok/s and reported success**. The tree now sizes the bank from
  the model and fails the load if `take()` overruns the budget. Workaround on an older
  build: `TINYCODER_INKLING_GEMM=0` or `TINYCODER_INKLING_BATCHED=0`.
- **The Q6_K int8 stream-k tile read past the Q8_1 scratch.** The scratch is allocated
  for exactly `seqLen` rows; on the last partial tile the loader still read whole
  128-row groups past the end, and the driver turned the out-of-bounds reads into
  `cudaErrorLaunchFailure`. The loader now clamps to the rows the tile writes. After the
  fix the stand's `compute-sanitizer` run was clean, the CPU fallback disappeared and the
  answer check passed. The other `[int8]` messages in the log were consequences of the
  Inkling crash, not a second defect.

Two further items from the report were bookkeeping: the 197 GB load-time memory estimate
came from charging the checkpoint's advertised 1,048,576-token window instead of the 2048
granted (fixed in `e664947`), and a comment claiming the int8 path was off by default
does not reproduce here — `q6kInt8Enabled` says on by default, and it is.

The stand measured Inkling's llama.cpp baseline twice: stock **1 634 / 66.7** and the
Unsloth branch **1 410 / 61.9**. §1 uses the branch, as the 2080 Ti row does; against
stock, TinyCoder leads prefill and trails decode (footnote ¹).

None of this is published. Beyond the missing `scripts/text_gate.sh` and fallback
counter, the 35B row is not comparable at all (footnote ²), and the recorded deviations
are: 32 threads instead of 36; llama.cpp's prefill jitter on the small rows; the
single-run Inkling cell; the dropped cold exllamav3 pair; and the card-selection mistake
above.

**Where we stand on this card (reported).** This is the first session with both engines
on the same 3090, so it can for the first time say what the Ampere gap looks like — at
the reported level. TinyCoder's decode is ahead on three of the four small Qwen rows by
4–16% (440.2 vs 396.2, 417.4 vs 360.5, 188.1 vs 180.1) and level on the fourth (175.0 vs
174.2); it is behind on Bonsai (69.1 vs 85.9 / 68.1 vs 96.3), Ornith-9B (114.6 vs 126.1)
and EXL3 (35.0 vs 59.6), and ~par on Inkling (60.6 vs 61.9). Prefill is ahead only on
1.5B `q2_k` (14 872 vs 12 773) and Inkling (1 671 vs 1 410); llama.cpp is ahead on the
other Qwen/Ornith rows by 6–19%, the PrismML fork by 15–20% on Bonsai, and exllamav3 by
30% on EXL3. The stand recorded ±12–32% pair-to-pair jitter in llama.cpp's prefill on
the small models — wider than or comparable to most of those deficits — so the prefill
ordering on the Qwen/Ornith rows is not established to better than that spread; the
Bonsai and EXL3 gaps were measured without a comparable jitter figure.

Against the measured roof, TinyCoder prefill sits at **18.7–35.5% of the 245 TOPS int8
roof** and decode at **31.4–76.2% of the 889 GB/s memory roof** (EXL3 35.4%, Bonsai 56.0
/ 55.2, Ornith-9B 76.2). The int8 roof is where dense prefill lives, and 18.7% on a 1.5B
is the number to scrutinise first — but this is a reported picture, not a published one.

## 2. What a row must satisfy before it is published

Same rules as the 2080 Ti file, plus one that is specific to this card:

1. **The text gate passes on the same tree and the same checkpoint**:
   `./scripts/text_gate.sh`. A skip is a failure; a row whose shape is not on the
   `AnswersQuestion` allow-list in `unit_tests/ModelTest.cpp` has no gate and cannot be
   published.
2. **The build's arch list is known.** The configure line is recorded, and
   `cuobjdump --list-elf` on the built `tinycoder_core.a` shows `sm_86`. A stale
   `CMAKE_CUDA_ARCHITECTURES` cache value produces a plausible, slow, wrong binary.
3. **The physics check passes**: `2 * params * tok_s / 1e12` (prefill, against the
   measured int8 roof) and `weight_bytes * tok_s / 1e9` (decode, against the measured
   memory roof). A number above the card's roof is a bug, not a win.
4. **Interleaved, three runs, spread reported**, and the card's clock and memory
   temperature recorded in the session log.
5. **No silent fallback.** If a batched path declined and the engine took a per-token
   route, the fallback counter must read zero for a published row.

A row measured elsewhere is **reported**, never published: it may be tabulated for
reference (§1, §1.1, §1.2) once the card and protocol are known, and it becomes a
published row only after a session in this repository satisfies all five rules on that
card. The distinction is not pedantry: the per-token fallback in rule 5 is exactly what
the first rented stand's Q6_K rows hit, and those numbers describe the fallback path,
not the kernels; §1.2's Inkling cell is the same story in reverse, where the CUDA graph
failed and the CPU fallback produced a plausible-looking 1.4 tok/s.

## 3. Protocol and build recipe

Build for the card's own SASS, and check that it happened:

```bash
cmake -B build-3090 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-3090 --target tinycoder_core tinycoder_bench -j 20 || exit 1
cuobjdump --list-elf build-3090/libtinycoder_core.a | grep -c sm_86   # must be > 0
```

`ENABLE_AVX2=ON` and `ENABLE_AVX512=OFF` as on the reference box, so the CPU-path
fallbacks are the same shape. Benchmark protocol is byte-identical to the 2080 Ti file:
`--n-prompts 512 --n-gen 128 --threads 36`, serial, one process at a time, no other
tenant on the GPU, warm mean of three alternating interleaved pairs. The 2026-11-26
stand ran 32 threads (its box's ceiling) and its own answer test instead of
`scripts/text_gate.sh`; those deviations are part of why its rows are reported, not
published.

## 4. Baselines on this card

Each baseline must be built for `sm_86` and run on this card, in the same session:

- **llama.cpp**: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, `llama-bench -p 512
  -n 128 -t 36 -r 1`.
- **PrismML fork** (the two Bonsai rows; stock llama.cpp cannot load either packing):
  same build flags, `scripts/bonsai_baseline_bench.sh`.
- **exllamav3 1.6.6** (EXL3 row): `scripts/exl3_baseline_bench.py`, with
  `max_chunk_size` and `Cache(max_num_tokens=...)` equal and a multiple of 256. The
  first run of a fresh process is cold on this card; the published figure is the warm
  mean, and the cold first run is recorded in the session log rather than dropped.

The 2026-11-26 stand did run all three baselines on its own 3090 (§1.2), but that
session is not in this repository; §4 still governs a published row.

## 5. How this table gets filled

One session, scripted end to end (`scripts/sm86_receipt.sh`, added by the sm_86 work —
see `docs/specs/2026-11-20-sm86-ampere-kernels.md` §8.4): roofs, parity, logits gate,
text gate, interleaved benchmark per row, `ncu` on the four kernels that matter, SASS
census, resolved dispatch decisions, then this table and the two roof percentages.
The session costs about an hour of rental; the script exists so that the hour is a
measurement and not a debugging session, and so that anyone can re-run it.

---

## Inkling-2-Mini

The full-device CUDA graph is measured on both cards: **1 200.0 / 47.0** on the 2080 Ti
(published, [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md)) and **1 671 / 60.6** on the
rented 3090 (**reported**, one run, §1.2). The 3090 cell is a build with the
scratch-arena fix (this tree's `e664947`; the stand applied a three-line equivalent);
before it the graph failed with `invalid argument` on both layouts and silently fell back
to the CPU at ~1.4 tok/s while reporting success.
Against llama.cpp on the same 3090, the Unsloth branch measured 1 410 / 61.9 and stock
llama.cpp 1 634 / 66.7: TinyCoder leads prefill against both, trails stock decode
(60.6 vs 66.7) and is about level with the branch (60.6 vs 61.9).

On the 2080 Ti the graph is faster than llama.cpp CUDA on both canonical columns
(1 200.0 vs 883.6 prefill, 47.0 vs 44.3 decode); the parity, protocol and interleaved
pairs behind that row are in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md).

Back to the [README](../README.md).
