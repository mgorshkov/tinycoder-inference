# Benchmarking on RTX 3090: GPU Performance (TinyCoder vs llama.cpp)

Per-card benchmark files: this one is the **RTX 3090** (24 GB, sm_86, GA102, 82 SMs,
936 GB/s, 100 KB smem/SM, 99 KB opt-in per block, `cp.async`, `mma.m16n8k32` int8).
The reference box is [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md); the newer cards have
[BENCHMARKS-4090.md](BENCHMARKS-4090.md) and [BENCHMARKS-5090.md](BENCHMARKS-5090.md)
templates. A number is only comparable within the file for the card it was measured on,
and a row's baseline column must be measured on the same card in the same session.

Measured 2026-12-02 on a rented RTX 3090 (GPU1) with the SM clock locked at 1845 MHz,
CUDA 13.0.88, driver 580.178.04,
`tinycoder_bench --n-prompts 512 --n-gen 128 --threads 32`; the baselines are from the
same card and session. Three alternating pairs, the same procedure the published table uses. TinyCoder runs its
defaults, including the sm_86 int8 prefill for Q4_K/Q5_K, the IQ types and the two Q6_K
shapes; both columns come from this one session.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.68 GB | full offload | **14 890** | **451** | llama.cpp | 10 309 | 398 |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.67 GB | full offload | 14 844 | **433** | llama.cpp | **17 326** | 362 |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | full offload | — | — | llama.cpp | — | — |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.6 GB | full offload | **4 823**⁴ | **189**⁴ | llama.cpp | 4 558 | 181 |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 3.1 GB | full offload | 5 540 ⁴ | **178**⁴ | llama.cpp | **5 924** | 174 |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 7.2 GB | full offload | 1 430 | 77 | PrismML llama.cpp (fork) | **1 646** | **86** |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.9 GB | full offload · 7.2 GB resident PQ2 layout | 1 430 | 77 | PrismML llama.cpp (fork) | **1 719** | **98** |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | full offload | 4 342 ³ | 125 ³ | llama.cpp | **5 057** | **126** |
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 36.9 GB | **CPU experts + staged slice** ² | 155 | 21 | llama.cpp `-ncmoe 99` | **208** | 21 |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | GPU forward does not complete ¹ | — | — | llama.cpp, Unsloth branch | **1 459** | **62** |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 9.0 GB | full offload | 933 | 37 | exllamav3 1.6.6 | **1 215** | **60** |

These are **reported** figures: one session on a rented 3090, not this repository.
Only the two 7B rows were answer-gated in this run (both PASS, "The capital of France is
Paris."); the other rows were not gated, so none may be quoted as published (§2). **Bold**
marks the numerically faster engine in that column; it is not a significance claim.

**Read the deltas as session-relative, not as a ranking.** This session is the best of four
run protocols tried on the card — GPU1 locked at 1845 MHz, three alternating pairs — chosen
because it matches the published table's procedure. The other three (GPU1 unlocked, GPU0
locked, GPU0 unlocked) averaged a *worse* prefill delta: −8.4% / −8.6% / −10.2% against
R1's −6.9%, and the sign of the 1.5B rows flips between them (q2_k +44% here against +4%
unlocked; iq3_xxs −14% here against +24% unlocked). Prefill orderings on the 1.5B rows are
therefore not established to better than that spread, and R1 must not be quoted without it.

Two further limits on this table. The **engine** column is stable between sessions to
±0.2% (q2_k 14 872 → 14 890, iq2_s 4 820 → 4 823), but the **baseline** column is not:
llama.cpp's 1.5B q2_k moved 12 771 → 10 309 and its iq3_xxs 14 227 → 17 326 between the
2026-11-29 and 2026-12-02 sessions, i.e. ±20% on the same card and build. A delta here is
the difference between two arms of one session, nothing more. Qwen3.5-4B is kept on the
card's row list for a future run; the stand did not run it.

¹ Inkling-2-Mini has **no TinyCoder cell in this session**: the GPU path does not complete a
forward, and it fails the same way on the base commit without this branch, so it is not a
regression from the sm_86 int8 work. The earlier 1 668 / 60.0 cell came from a build that no
longer reproduces it and is withdrawn. What the stand does measure is the CPU path,
1 658 / 60.9, which is not comparable with the GPU column and is not entered here. The
baseline is the Unsloth llama.cpp branch (1 459 / 62). Diagnosing the GPU forward is an open
task, not a number to guess.

² Ornith-1.5-35B-A3B is **not a like-for-like row**. The TinyCoder cell is this tree's
default since `a4af87f` — native Q8_0 experts on the CPU with a per-layer staged slice on
the GPU — while llama.cpp `-ncmoe 99` keeps the native Q8_0 experts on the CPU without
the staged slice: the two differ in the device half of the residency plan, not in the
quantisation. The baseline itself moved ±11.6% between pairs, and at 36.9 GB the native
file does not fit on this card.

³ Ornith-1.5-9B prefill: Q4_K/Q5_K run the int8 stream-k GEMM since `1be8e5c` (the old
"cuBLAS when the fp16 twin is resident" rule cost 16% on this card: 3 385 against 4 053),
and its two Q6_K projections (8192x4096, 4096x12288) run it since `3cc6160`, measured
+7.3/+7.7% on the 3090. The other Q6_K shapes — `lm_head` 248 320x4 096 among them — stay
on cuBLAS because they were never measured, which is deliberate: sending them to int8 is
what turned an unmeasured shape into a live one in the first pass at this change.

⁴ Qwen2.5-Coder-7B prefill uses the int8 GEMM for the IQ types on sm_86. `iq2_s`'s
large projections are IQ2_XS and were wired at `fb41216`: the fp16 fallback measured
3 928 and int8 4 820 in that A/B (+22.7%), 4 823 in this session. `iq3_xxs` improved 4 461 -> 5 536 (+24.1%) at `0db7a6e`.
Decode is a separate path and is unchanged.

## Where TinyCoder is slower

Decode: Bonsai `pq2_0` 77 vs 86 (−10%), `ptq1_0` 77 vs 98 (−21%), EXL3 37 vs 60 (−38%),
Ornith-9B 125 vs 126 (−1%), 35B 21 vs 21 (level). It is ahead on the four small Qwen rows
(+13% / +20% / +5% / +2%). Prefill: ahead on 1.5B `q2_k` (+44%), 7B `iq2_s` (+6%) and both
1.5B/7B halves of the Q4_K/Q6_K work; behind llama.cpp on 1.5B `iq3_xxs` (−14%), 7B
`iq3_xxs` (−6%), Ornith-9B (−14%), PrismML on Bonsai (−13% / −17%), exllamav3 on EXL3
(−23%). But the four run protocols disagree by up to 19 points on the 1.5B rows, so none of
those orderings is established to better than that; what survives every protocol is the
Bonsai and EXL3 decode deficit and the 9B prefill gap, and the 9B prefill is the one that
moved in the right direction (+7% engine-side between sessions, 4 053 → 4 342) from the
sm_86 int8 prefill. The 35B row is not comparable (footnote ²).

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

## 5. How this table gets filled

One session, scripted end to end (`scripts/sm86_receipt.sh`, added by the sm_86 work —
see `docs/specs/2026-11-20-sm86-ampere-kernels.md` §8.4): roofs, parity, logits gate,
text gate, interleaved benchmark per row, `ncu` on the four kernels that matter, SASS
census, resolved dispatch decisions, then this table and the two roof percentages.
The session costs about an hour of rental; the script exists so that the hour is a
measurement and not a debugging session, and so that anyone can re-run it.


Back to the [README](../README.md).
