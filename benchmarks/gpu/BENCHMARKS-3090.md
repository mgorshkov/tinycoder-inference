# Benchmarking on RTX 3090: GPU Performance (TinyCoder vs llama.cpp)

Per-card benchmark files: this one is the **RTX 3090** (24 GB, sm_86, GA102, 82 SMs,
936 GB/s, 100 KB smem/SM, 99 KB opt-in per block, `cp.async`, `mma.m16n8k32` int8).
The reference box is [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md); the newer cards have
[BENCHMARKS-4090.md](BENCHMARKS-4090.md) and [BENCHMARKS-5090.md](BENCHMARKS-5090.md)
templates. A number is only comparable within the file for the card it was measured on,
and a row's baseline column must be measured on the same card in the same session.

Measured 2026-12-02/03 on a rented RTX 3090 (GPU1) with the SM clock locked at 1845 MHz,
CUDA 13.0.88, driver 580.178.04,
`tinycoder_bench --n-prompts 512 --n-gen 128 --threads 32`; each row's baseline is from the
same card and session. Three alternating pairs, the same procedure the published table uses.
Inkling (2026-12-04 session, GPU1, locked) and Nemotron (2026-12-11 session, detailed in
§4) keep the earlier sessions described above; the other twelve rows are the 2026-12-14
reporter session described below. TinyCoder runs its defaults, including the sm_86 int8
prefill for Q4_K/Q5_K, the IQ types and the two Q6_K shapes; both columns of a row come
from one session.

The 2026-12-14 session re-measured twelve rows, both columns each: driver 595, SM clock
1590 MHz at 300 W, three alternating pairs. Its TinyCoder column was built with CUDA
separable compilation **off** (a non-RDC build), which is not this tree's default build.
Most of the numbers it replaced were taken with the clock locked at 1845 MHz, so a row is
compared across its two columns and never against an earlier edition of itself. The
reporter's package carries the rows only: no per-run spread, no session log and no
text-gate result for the non-RDC build.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.68 GB | full offload | **13 154** | **407.5** | llama.cpp | 12 685 | 356.9 |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.67 GB | full offload | 14 889 | **390.7** | llama.cpp | **15 817** | 323.3 |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | full offload | 6 002 | **193.5** | llama.cpp | **6 823** | 179.9 |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.6 GB | full offload | 4 148 | **160.3** | llama.cpp | **4 188** | 159.5 |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 3.1 GB | full offload | 4 483 | **151.1** | llama.cpp | **5 134** | 147.8 |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 7.2 GB | full offload | **1 513** | **83.8** | PrismML llama.cpp (fork) | 1 457 | 75.3 |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.9 GB | full offload · 7.2 GB resident PQ2 layout | **1 580** | **93.8** | PrismML llama.cpp (fork) | 1 531 | 92.5 |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | full offload | 3 978 | **121.4** | llama.cpp | **4 050** | 118.1 |
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 36.9 GB | GPU experts: static resident + staged slice, overlapped CPU non-resident | **394** | **29.5** | llama.cpp `-ncmoe 99` | 220 | 18.0 |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | full offload | **1 669** | 60.9 | llama.cpp, Unsloth branch | 1 407 | **62.0** |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 9.0 GB | full offload | 868 | 42.7 | exllamav3 1.6.6 | **1 057** | **52.0** |
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.17 GB | resident GPU path (graph off on sm_86; gate+up fused; non-RDC build) | 2 942 | 179.4 | llama.cpp CUDA | **7 128** | **250.7** |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GB | resident GPU path (typed Q4_K/Q5_0 weights) | 2 734 | 199.6 | llama.cpp CUDA | **7 973** | **266.2** |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | 5.8 GB | resident GPU path (gemma4; decode CUDA graph + fused kernels) | 4 664 | 148.8 | llama.cpp | 8 573 | 141.9 |
| [NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M`](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) | 2.73 GB | resident GPU path (dory2) | — | — | llama.cpp | — | — |
| [NVIDIA Nemotron-Cascade-14B-Thinking `Q4_K_M`](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking) | 9.00 GB | resident GPU path (qwen3 dense) | — | — | llama.cpp | — | — |
| [Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | streamed GPU path (2-part split; device front, GDN recurrence and experts); decode with the whole expert set resident and a fused MoE pass | **396** | **35.6** | llama.cpp | 278 | 22.2 |
| [Muse-Glimmer-1.5-30B `INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) | 15.7 GB | full offload | n/r | n/r | llama.cpp | n/r | n/r |

Muse-Glimmer-1.5-30B `INT4-Q4_K` is listed in this table but was not measured on this card: the only sm_75 card available was a 22 GB RTX 2080 Ti, whose measured row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md). The measured 22 GB row uses 49/52 fp16 Q+gate twins (20,728 MiB residency); the checkpoint is covered by `scripts/text_gate.sh muse`. The text engine is single-card; the DFlash-2 drafter is implemented on two cards but is a measured decode regression (see the DFlash row in BENCHMARKS-2080TI.md); the vision encoder, the 1M context and the multi-card split are not implemented (the granted window is the 2048-token local window).

Qwen4-35B-A3B (`qwen4exp`) runs through the engine's streamed GPU path:
`TINYCODER_QWEN4_GPU=0` selects the CPU path. On a card with more than 12 GiB
the resident cache budget is the free VRAM less a 2.5 GiB margin, and on a
3090 that holds every dense matrix and the whole expert set (~20 GiB), so
decode runs the routed experts as one fused pass on resident weights instead
of staging expert slices per call. The row is a reporter figure for the tree
with that decode path (393-396 / 35.6 against 392-398 / 8.95 on the tree
without it, and 78 / 8.59 before the device front), with the Qwen4 and GigaChat
text gates passing; the package carries no per-run spread and no session log.
This repository has not measured it on a 3090.  The Qwen4 row predates the
Qwen4 speculation disable (the old decode default was not parity-verified), so
it needs a 3090 remeasurement.  The 2080 Ti single-card row has been remeasured
as pp512 215.9, tg128 15.77 (verified no-spec path), and the two-card 2080 Ti
rows are in [BENCHMARKS-2X-2080TI-NVLINK.md](BENCHMARKS-2X-2080TI-NVLINK.md).
`n/r` = not run on this card.

## Where TinyCoder is slower

Decode: behind on EXL3 42.7 vs 52.0 (−17.9%), GigaChat 179.4 vs 250.7 (−28.4%), Nemotron 113.2 vs 137.3
(−17.6%) and Inkling 60.9 vs 62.0 (−1.8%); ahead on Bonsai `pq2_0` (83.8 vs 75.3,
+11.3%, a reporter figure), `ptq1_0` (93.8 vs 92.5, +1.4%, a reporter figure),
Qwen4-35B-A3B (35.6 vs 22.2, +60.4%, a reporter figure), Ornith-9B (121.4 vs 118.1, +2.8%),
Ornith-35B (29.5 vs 18.0, +63.9%, a reporter figure) and the five small Qwen rows
(+14.2% / +20.8% / +7.6% / +0.5% / +2.2%).
Prefill: ahead on 1.5B `q2_k` (+3.7%), Inkling (+18.6%), Nemotron (+19.3%), Ornith-35B
(394 vs 220, +79.1%, a reporter figure), Bonsai `pq2_0` (1 513 vs 1 457, +3.8%, a reporter
figure), Bonsai `ptq1_0` (1 580 vs 1 531, +3.2%, a reporter figure) and
Qwen4-35B-A3B (396 vs 278, +42.4%, a reporter figure); behind on
1.5B `iq3_xxs` (−5.9%), Qwen3.5-4B (−12.0%), 7B `iq2_s` (−1.0%), 7B `iq3_xxs` (−12.7%),
Ornith-9B (−1.8%), exllamav3 on EXL3 (−17.9%) and llama.cpp CUDA on GigaChat (−58.7%).
The Ornith-35B row keeps 130 of 256 experts per layer resident in VRAM and stages a
41-expert slice; the llama.cpp baseline keeps every expert on the CPU (`-ncmoe 99`),
so the comparison is of the shipped default paths, not of equal expert placement.

Where a row loses prefill it is not the dispatch: on 4B the default, `DISPATCH=1` and a no-twins
run all land at ~6.2 K while forcing cuBLAS drops to 4.8 K, so the cost sits in the 128-row tile
and the activation quantise against a narrow hidden — an efficiency problem, not a routing one.

Every row pairs its engine and baseline numbers from **one** session: the llama.cpp and exllamav3
columns move too much between runs to be carried across (1.5B `q2_k` measured 10 309 / 12 771 /
14 054 on the same card and binary across three sessions), so a delta here is the difference
between two arms of a single session and nothing more.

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
reference (§1) once the card and protocol are known, and it becomes a published row only
after a session in this repository satisfies all five rules on that card. A fallback
path can produce a plausible number that describes the fallback, not the kernels, which
is why rule 5 exists.

## 3. Protocol and build recipe

Build for the card's own SASS, and check that it happened:

```bash
cmake -B build-3090 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DENABLE_CUDA=ON
cmake --build build-3090 --target tinycoder_core tinycoder_bench -j 20 || exit 1
cuobjdump --list-elf build-3090/libtinycoder_core.a | grep -c sm_86   # must be > 0
```

`ENABLE_AVX2=ON` and `ENABLE_AVX512=OFF` as on the reference box, so the CPU-path
fallbacks are the same shape. Benchmark protocol is byte-identical to the 2080 Ti file:
`--n-prompts 512 --n-gen 128 --threads 36`, serial, one process at a time, no other
tenant on the GPU, warm mean of three alternating interleaved pairs. The 2026-11-29 stand
ran 32 threads (the box's ceiling) and its own answer test instead of
`scripts/text_gate.sh`; those deviations are why its rows are reported, not published.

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

The 2026-11-29 stand ran all three baselines on its own 3090 (§1), but that session is
not in this repository; §4 still governs a published row.

### GigaChat and Nemotron: the two rows with a caveat

- **GigaChat3.1-10B-A1.8B `q4_K_M`** — `2 734 / 199.6` against `7 973 / 266.2` is the
  2026-12-15 reporter session (messages 930, 934 and 941), measured on the RDC-on
  build of `61be530` with the reporter's `Deepseek2Resident.cu` patch, which is the
  one applied here: every projection passes its own weight type (the checkpoint is
  Q4_K for `attn_q`, `attn_output` and the gate/up experts) and the Q5_0 `attn_k_b`
  is re-encoded to Q8_0 at upload. The reporter reports its gate PASS on both the
  GPU and the CPU path; the package carries the row and the gate result only, with
  no per-run spread and no session log. It was not measured on the 2080 Ti at this
  throughput: there the row is `1,225.6 / 197.8`, and on that card the GPU path's
  logits disagree with the CPU loop's on prompts of 38 tokens and more, which
  `benchmarks/gpu/BENCHMARKS-2080TI.md` describes. The numbers of this row are the
  reporter's and have not been reproduced on a second card.
- **GigaChat3.1-10B-A1.8B** — the row is the 2026-12-14 reporter session (`2 942 / 179.4`
  against `7 128 / 250.7`): non-RDC build, driver 595, 1590 MHz / 300 W over three pairs.
  The llama.cpp prefill baseline is unstable on this card: it has read 6 228–7 606 across
  the reporter's runs, while its decode stayed within 247–274, so the prefill gap on this
  row is approximate and the decode gap is the one to hold to. That tree also skips CUDA
  graph capture on cc 8.6
  (`ds2GraphArchOK` in `src/cpp/core/cuda/deepseek2/Deepseek2Resident.cu`). On this card
  graph replay diverged from the eager token path: the gate answered a different question
  while the same kernels run eagerly were correct. The row therefore describes the
  **eager** resident path, which is what "graph off on sm_86" in the GPU mode column
  records. The text gate passed on the gate+up fusion tree (`3e75948`); the reporter's
  package for the non-RDC build carries no gate result, so until a gate is run on that
  build this row does not meet rule 1 of §2. The package carries the row only, with no
  per-run spread and no session log, so under the lesson below this pair is a
  single-session result. The CPU path is gate-green and was measured on this card
  at **pp512 80.4 / tg128 12.2** (32 threads); a CPU number does not belong in this
  card's GPU columns, so it is recorded here. Four earlier states of the row, so that
  none is restored: the resident `deepseek2` graph **segfaulted on its first forward**
  on both boxes (SIGSEGV, exit 139, after `capture ready`), which is why the GPU row
  was withheld; the `2 771 / 219.0` row is withdrawn, because those numbers came
  from a tree whose resident path no longer exists; `2 760 / 198.2` is the same eager
  path on the tree before the gate+up fusion, paired with `7 561 / 274.3`; and
  `2 698 / 178.1` is the gate+up fusion row that the present row replaces, measured by
  the reporter on `3e75948` at the same clock (1590 MHz / 300 W, three pairs, GigaChat
  text gate passing on the 3090) against `6 186 / 247.2`.
- **NVIDIA-Nemotron-3.5-Bolt-E4B** — the row is published from the session of
  2026-12-11 (`4 940 / 113.2` against `4 140 / 137.3`), and its **baseline is the
  weakest number in this table**. The same checkpoint measured `11 174` for prefill in
  the 2026-12-09 session and `4 140` two days later — a 2.7x swing on the same card.
  Until a session measures llama.cpp three times and quotes the spread, treat the
  baseline column for this row as an order-of-magnitude reference, not a contract. The
  TinyCoder column moved much less (`4 886 -> 4 940`), which is why the prefill
  comparison flipped from a 56% deficit to a 19% lead without any change to our code.

The lesson for §4: **a baseline measured once in a session is not a contract**, and this
file's other rows predate that observation. Re-reading a row should include re-reading
its baseline.

## 5. How this table gets filled

One session, scripted end to end (`scripts/sm86_receipt.sh`, added by the sm_86 work —
see `docs/specs/2026-11-20-sm86-ampere-kernels.md` §8.4): roofs, parity, logits gate,
text gate, interleaved benchmark per row, `ncu` on the four kernels that matter, SASS
census, resolved dispatch decisions, then this table and the two roof percentages.
The session costs about an hour of rental; the script exists so that the hour is a
measurement and not a debugging session, and so that anyone can re-run it.


Back to the [README](../README.md).


## GLM-5.3-Flash (`glm5-next`) — CPU-only

There is **no GPU row** for this model on this card: the engine has no CUDA
kernels for KDA, the noPE MLA/sparse indexer, mHC or the 288-expert MoE, and the
101.8 GB `UD-IQ2_XXS` checkpoint does not fit in 11-80 GB of VRAM. Adding a
pp512/tg128 cell would describe a path that does not exist.

CPU numbers on the 2x Xeon E5-2686 v4 reference box (`TINYCODER_GPU=0`,
`pp16`/`tg1`): **pp16 1.03 tok/s, tg1 0.46 tok/s** (llama.cpp CPU 2.17 / 0.72).
Method, gate and caveats: [benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md](../cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md).

Nemotron-Cascade-14B-Thinking `Q4_K_M` is listed in the table but was not measured on this card; the measured 22 GB row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md), and the two-card-box row is in [BENCHMARKS-2X-2080TI-NVLINK.md](BENCHMARKS-2X-2080TI-NVLINK.md).
