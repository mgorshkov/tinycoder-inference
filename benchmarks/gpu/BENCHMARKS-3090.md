# Benchmarking on RTX 3090: GPU Performance (TinyCoder vs llama.cpp)

Per-card benchmark files: this one is the **RTX 3090** (24 GB, sm_86, GA102, 82 SMs,
936 GB/s, 100 KB smem/SM, 99 KB opt-in per block, `cp.async`, `mma.m16n8k32` int8).
The reference box is [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md); the newer cards have
[BENCHMARKS-4090.md](BENCHMARKS-4090.md) and [BENCHMARKS-5090.md](BENCHMARKS-5090.md)
templates. A number is only comparable within the file for the card it was measured on,
and a row's baseline column must be measured on the same card in the same session.

Measured 2026-11-29/30 on a rented RTX 3090 (GPU1), CUDA 13.0.88, driver 580.178.04,
`tinycoder_bench --n-prompts 512 --n-gen 128 --threads 32`; the baselines are from the
same card and session. Most rows are the 2026-11-29 `0db7a6e` session; the 7B `iq2_s`
row is the 2026-11-30 re-measure at `fb41216` after the IQ2_XS int8 wiring. TinyCoder runs
its defaults: Q4_K/Q5_K and the IQ prefill types use the int8 GEMM on sm_86.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.68 GB | full offload | **14 872** | **449.5** | llama.cpp | 12 771 | 397.5 |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.67 GB | full offload | **14 842** | **431.5** | llama.cpp | 14 227 | 361.8 |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | full offload | — | — | llama.cpp | — | — |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.6 GB | full offload | 4 820 ⁴ | **189.0** | llama.cpp | **5 097** | 180.7 |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 3.1 GB | full offload | **5 536** ⁴ | **177.4** | llama.cpp | 5 395 | 174.3 |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 7.2 GB | full offload | 1 430 | 77.4 | PrismML llama.cpp (fork) | **1 645** | **86.0** |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.9 GB | full offload | 1 430 | 77.4 | PrismML llama.cpp (fork) | **1 719** | **97.8** |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | full offload | 4 053 ³ | 124.8 ³ | llama.cpp | **5 113** | **126.4** |
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 36.9 GB | **CPU experts + staged slice** ² | 148.4 | 15.7 | llama.cpp `-ncmoe 99` | **202** | **20.6** |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | full offload | **1 668** ¹ | 60.0 ¹ | llama.cpp, Unsloth branch | 1 443 | **61.0** |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 9.0 GB | full offload | 936 | 37.2 | exllamav3 1.6.6 | **1 209** | **59.1** |

These are **reported** figures: one session on a rented 3090, not this repository.
Only the two 7B rows were answer-gated in this run (both PASS, "The capital of France is
Paris."); the other rows were not gated, so none may be quoted as published (§2). **Bold**
marks the numerically faster engine in that column; it is not a significance claim —
llama.cpp's prefill moved 12–32% between pairs on the small models and ±8% on the 7B rows
in this session, so several of the pp gaps are inside that jitter. Qwen3.5-4B is kept on
the card's row list for a future run; the stand did not run it.

¹ Inkling-2-Mini was blocked by a regression from main `6cf47c3`: GPU offload was
refused at load with `token embedding quant type 23 not implemented by GPU kernels`
(type 23 is IQ4_XS). The engine never reads that table on Inkling's GPU path — it embeds
on the host and uploads the rows — so the fix skips the gate and the unused 234 MB upload
for that architecture (`cd05531`). The row is the first measurement after the fix:
1 668 / 60.0 against the Unsloth llama.cpp branch's 1 443 / 61.0 in the same session,
i.e. prefill ahead and decode within 2%. The last pre-regression cell was 1 669 / 60.8 on
`49e249c`.

² Ornith-1.5-35B-A3B is **not a like-for-like row**. The TinyCoder cell is this tree's
default since `a4af87f` — native Q8_0 experts on the CPU with a per-layer staged slice on
the GPU — while llama.cpp `-ncmoe 99` keeps the native Q8_0 experts on the CPU without
the staged slice: the two differ in the device half of the residency plan, not in the
quantisation. The baseline itself moved ±11.6% between pairs, and at 36.9 GB the native
file does not fit on this card.

³ Ornith-1.5-9B is measured with Q4_K/Q5_K on int8 and Q6_K on cuBLAS. That is the
tree's default since `1be8e5c`: the old "cuBLAS when the fp16 twin is resident" rule cost
this row 16% prefill on a card where every twin fits (3 385 against 4 053 without the
manual flags), so Q4_K/Q5_K now stay on the int8 stream-k GEMM.

⁴ Qwen2.5-Coder-7B prefill uses the int8 GEMM for the IQ types on sm_86. `iq2_s`'s
large projections are IQ2_XS and were wired at `fb41216`: the fp16 fallback measured
3 928 and int8 4 820 (+22.7%). `iq3_xxs` improved 4 461 -> 5 536 (+24.1%) at `0db7a6e`.
Decode is a separate path and is unchanged.

## Where TinyCoder is slower

Decode: Bonsai `pq2_0` 77.4 vs 86.0 (−10%), `ptq1_0` 77.4 vs 97.8 (−21%), EXL3 37.2 vs
59.1 (−37%), Ornith-9B 124.8 vs 126.4 (−1.3%), Inkling 60.0 vs 61.0 (−1.6%). It is ahead
on the four small Qwen rows (+13% / +19% / +4.6% / +1.8%). Prefill: ahead
on both 1.5B rows (+16% / +4%), on 7B `iq3_xxs` (+2.6%) and Inkling (+16%); behind
llama.cpp on 7B
`iq2_s` (−5.4%) and Ornith-9B (−21%), PrismML on Bonsai (−13% / −17%), exllamav3 on EXL3
(−23%). llama.cpp's prefill jitter (±8% on 7B, 12–32% on the small rows) covers both 7B
values (+2.6% and −5.4%) and does not cover the 9B deficit; the Bonsai and EXL3 gaps have
no comparable jitter figure. The 35B row is not comparable (footnote ²).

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
