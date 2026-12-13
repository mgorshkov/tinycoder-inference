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
The rows are the 2026-12-04 session (GPU1, locked) except Bonsai, whose baseline was not
measured there and stays paired with its 2026-12-02 R1 session, Nemotron (2026-12-11
session) and GigaChat (2026-12-13 session, eager resident path); both are detailed in §4.
TinyCoder runs its defaults, including the sm_86 int8 prefill for Q4_K/Q5_K, the IQ types
and the two Q6_K shapes; both columns come from this one session.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.68 GB | full offload | **14 886** | **450.2** | llama.cpp | 13 654 | 397.4 |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.67 GB | full offload | **16 866** | **430.5** | llama.cpp | 15 722 | 361.7 |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | full offload | 6 250 | **203.7** | llama.cpp | **8 024** | 191.0 |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.6 GB | full offload | **4 821** | **188.0** | llama.cpp | 4 702 | 180.1 |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 3.1 GB | full offload | **5 537** | **176.2** | llama.cpp | 5 263 | 173.7 |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 7.2 GB | full offload | 1 430 | 77.2 | PrismML llama.cpp (fork) | **1 646** | **85.8** |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.9 GB | full offload · 7.2 GB resident PQ2 layout | 1 430 | 77.2 | PrismML llama.cpp (fork) | **1 720** | **97.6** |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | full offload | 4 398 | **128.3** | llama.cpp | **4 934** | 125.7 |
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 36.9 GB | **CPU experts + staged slice** | 147 | 21.1 | llama.cpp `-ncmoe 99` | **232** | **21.9** |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | full offload | **1 669** | 60.9 | llama.cpp, Unsloth branch | 1 407 | **62.0** |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 9.0 GB | full offload | 934 | 37.0 | exllamav3 1.6.6 | **1 215** | **59.2** |
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.17 GB | resident GPU path (graph off on sm_86; gate+up fused) | 2 698 | 178.1 | llama.cpp CUDA | **6 186** | **247.2** |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | 5.8 GB | resident GPU path (gemma4) | **4 940** | 113.2 | llama.cpp | 4 140 | **137.3** |
| [Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | streamed GPU path (2-part split) | 77 | 8.97 | llama.cpp | **249** | **27.1** |

Qwen4-35B-A3B (`qwen4exp`) runs through the engine's streamed GPU path: whole
matrices are resident on the card (7 GiB budget) and the routed experts' row
slices are staged per call; `TINYCODER_QWEN4_GPU=0` selects the CPU path. It is
measured on the 2080 Ti only: [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md)
(pp512 43.8, tg128 5.2, text gate PASS). `n/r` = not run on this card.

## Where TinyCoder is slower

Decode: Bonsai `pq2_0` 77.4 vs 86.0 (−10%), `ptq1_0` 77.5 vs 98.0 (−21%), EXL3 37.3 vs 59.5
(−37%), GigaChat 178.1 vs 247.2 (−28.0%), Ornith-9B 125.0 vs 126.4 (−1.1%), Inkling 60.9
vs 62.0 (−1.8%); ahead on 35B (20.7 vs 20.2, +2.5%) and on the five small Qwen rows
(+13.6% / +19.7% / +3.9% / +4.8% / +1.7%).
Prefill: ahead on 1.5B `q2_k` (+6.0%) and Inkling (+18.6%); behind llama.cpp on 1.5B `iq3_xxs`
(−13.8%), Qwen3.5-4B (−18.4%), 7B `iq2_s` (−4.9%), 7B `iq3_xxs` (−6.5%), Ornith-9B (−12.3%),
35B (−30.9%), PrismML on Bonsai (−14.6% / −18.2%), exllamav3 on EXL3 (−23.9%) and GigaChat
(−56.4%). The 35B row is not like-for-like: TinyCoder stages a per-layer expert slice to the
GPU while the llama.cpp baseline keeps the experts on the CPU.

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

- **GigaChat3.1-10B-A1.8B** — the row is the 2026-12-13 gate+up fusion session (`2 698 / 178.1`
  against `6 186 / 247.2`), measured by the reporter on `3e75948` at 1590 MHz / 300 W over
  three pairs, with the GigaChat text gate passing on the 3090. The llama.cpp baseline was
  re-measured by the reporter at the same clock (1590 MHz, three pairs). That tree also skips CUDA
  graph capture on cc 8.6
  (`ds2GraphArchOK` in `src/cpp/core/cuda/deepseek2/Deepseek2Resident.cu`). On this card
  graph replay diverged from the eager token path: the gate answered a different question
  while the same kernels run eagerly were correct. The row therefore describes the
  **eager** resident path, which is what "graph off on sm_86" in the GPU mode column
  records; the text gate passes on that tree. The reporter's package carries the row
  only, with no per-run spread and no session log, so under the lesson below this pair
  is a single-session result. The CPU path is gate-green and was measured on this card
  at **pp512 80.4 / tg128 12.2** (32 threads); a CPU number does not belong in this
  card's GPU columns, so it is recorded here. Three earlier states of the row, so that
  none is restored: the resident `deepseek2` graph **segfaulted on its first forward**
  on both boxes (SIGSEGV, exit 139, after `capture ready`), which is why the GPU row
  was withheld; the `2 771 / 219.0` row is withdrawn, because those numbers came
  from a tree whose resident path no longer exists; and `2 760 / 198.2` is the same
  eager path on the tree before the gate+up fusion, not measured in the same session
  as the fusion row that replaced it. The baseline that row was paired with,
  `7 561 / 274.3`, was replaced by a llama.cpp run at the fusion row's clock (1590 MHz,
  three pairs), so that both columns are measured under the same conditions.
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

