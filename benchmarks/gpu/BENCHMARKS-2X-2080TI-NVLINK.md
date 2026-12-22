# Two-card RTX 2080 Ti (NVLink): all GPU rows

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75.

The box has two cards; TinyCoder's only multi-card path is Qwen4, so every
other row is single-device.  Those rows run both TinyCoder and their baseline
on card 0 only (`CUDA_VISIBLE_DEVICES=0`); only the two Qwen4 rows use both
cards, for both engines (TinyCoder: `TINYCODER_GPUS` default `0` = all detected
cards; baseline: `llama-bench -ngl 99`).  Keeping the device count the same on
each row is what makes the two columns comparable; the page is all models *on*
the two-card box, not all models *using* two cards.

Protocol: `tinycoder_bench --model <part1 or checkpoint> --gpu --n-prompts 512
--n-gen 128 --reps 1 --threads 36`; baselines are `llama-bench -m <checkpoint>
-p 512 -n 128 -t 36 -r 1` on the same checkpoint and card, with every layer
offloaded (`-ngl 99` on the Qwen4, Ornith-35B and Inkling rows; the remaining
llama.cpp rows use llama-bench's default `-ngl -1`, which also offloads every
layer), except Ornith-35B, which keeps `-ncmoe 99` (the published hybrid mode),
and EXL3 (`scripts/exl3_baseline_bench.py`).  One unrecorded warmup pair of both engines
precedes the three measured alternating interleaved pairs on each row; the GPU
is verified idle before every run and runs are serial.  The table reports the
means; the spread table below reports half of (max - min) for the three
measured pairs.  `scripts/twocard_bench_all.sh` is the runnable method and
writes the per-run logs and `results.tsv`.

Baseline engines: llama.cpp CUDA build `79513e8f`; PrismML llama.cpp fork
`43f31f4` for Bonsai; the Unsloth `inkling2-loop-legacy-layout` fork `7c941b255`
with `LLAMA_ARG_CTX_SIZE=2048` for Inkling (the single-card page's Inkling
baseline used the older `dd330cc` fork, so its numbers are not the same
baseline); exllamav3 1.6.6 with torch 2.16.0.  These are fresh measurements on
this 22 GB-card box and this tree, not copies of the 11 GB-card
[BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md) page.

Text gate: every checkpoint in the table answers "Paris" on the same tree and
checkpoint.  The full `scripts/text_gate.sh` run exited 0; the GigaChat `q6_K`
GPU-path entry (added so the resident path is gated, not just the CPU loop) and
the Qwen4 entry were run on the final build.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.7 GB | full offload | **11,860.5 tok/s** | **575.5 tok/s** | llama.cpp CUDA (card 0) | 7,708.4 tok/s | 317.5 tok/s |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.9 GB | full offload | **11,950.4 tok/s** | **566.9 tok/s** | llama.cpp CUDA (card 0) | 9,889.0 tok/s | 256.4 tok/s |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | full offload | **4,322.3 tok/s** | 133.1 tok/s | llama.cpp CUDA (card 0) | 3,982.5 tok/s | **139.2 tok/s** |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.4 GB | full offload | **3,116.4 tok/s** | **184.8 tok/s** | llama.cpp CUDA (card 0) | 2,470.1 tok/s | 91.3 tok/s |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 2.9 GB | full offload | **3,112.8 tok/s** | 88.5 tok/s | llama.cpp CUDA (card 0) | 2,931.4 tok/s | **88.7 tok/s** |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 6.7 GB | full offload | **945.1 tok/s** | **52.0 tok/s** | PrismML llama.cpp (card 0) | 830.4 tok/s | 47.1 tok/s |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.5 GB | full offload | **888.0 tok/s** | **61.7 tok/s** | PrismML llama.cpp (card 0) | 804.1 tok/s | 61.1 tok/s |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | full offload | **2,919.8 tok/s** | **84.4 tok/s** | llama.cpp CUDA (card 0) | 2,560.8 tok/s | 83.4 tok/s |
| [Ornith-1.5-35B-A3B `q8_0` (native, staged FFNs)](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 34.4 GB | **hybrid** (Q8_0 experts in RAM; per-layer CPU/GPU split) | **289.9 tok/s** | **32.7 tok/s** | llama.cpp CUDA `-ncmoe 99` (card 0) | 128.5 tok/s | 16.8 tok/s |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | full-device CUDA graph (`TINYCODER_INKLING_GPU=1`) | 1,180.3 tok/s | 46.1 tok/s | llama.cpp CUDA Unsloth fork (card 0, ctx 2048) | **1,317.5 tok/s** | **70.9 tok/s** |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 8.6 GB | full offload | **706.9 tok/s** | **36.1 tok/s** | exllamav3 1.6.6 (card 0) | 670.7 tok/s | 22.5 tok/s |
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.17 GB | resident GPU (`deepseek2`, opt-in) | 2,891.0 tok/s | 169.8 tok/s | llama.cpp CUDA (card 0) | **4,541.9 tok/s** | **191.4 tok/s** |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GB | resident GPU path (typed Q4_K/Q5_0 weights; opt-in, chunk 128) | 1,314.2 tok/s | 188.5 tok/s | llama.cpp CUDA (card 0) | **4,712.2 tok/s** | **209.8 tok/s** |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | 5.8 GB | resident GPU path (gemma4) | 3,131.4 tok/s | **156.6 tok/s** | llama.cpp CUDA (card 0) | **5,836.0 tok/s** | 106.3 tok/s |
| [Qwen4-35B-A3B `UD-IQ4_XS` (default two-card layer split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | 2-card layer split (`TINYCODER_GPUS=0`, NVLink); device token front, per-card token CUDA graph | 389.1 tok/s | 28.4 tok/s | llama.cpp (2 cards, `-ngl 99`) | **2,321.5 tok/s** | **91.0 tok/s** |
| [Qwen4-35B-A3B `UD-IQ4_XS` (legacy two-card expert split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`) | 379.9 tok/s | 32.4 tok/s | llama.cpp (2 cards, `-ngl 99`) | **2,348.9 tok/s** | **90.8 tok/s** |

### Three-run spread (half of max-min)

| Model | TinyCoder pp512 | TinyCoder tg128 | Baseline pp512 | Baseline tg128 |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B `q2_k` | ±34.10 | ±5.19 | ±13.47 | ±0.44 |
| Qwen2.5-Coder-1.5B `iq3_xxs` | ±16.95 | ±1.87 | ±20.68 | ±0.34 |
| Qwen3.5-4B `Q4_K_M` | ±7.70 | ±0.13 | ±3.77 | ±0.09 |
| Qwen2.5-Coder-7B `iq2_s` | ±4.00 | ±0.17 | ±3.39 | ±0.03 |
| Qwen2.5-Coder-7B `iq3_xxs` | ±10.55 | ±0.14 | ±2.92 | ±0.15 |
| Ternary-Bonsai-2-27B `pq2_0` (Prism) | ±4.40 | ±0.07 | ±3.20 | ±0.14 |
| Ternary-Bonsai-2-27B `ptq1_0` (Prism) | ±1.60 | ±0.10 | ±1.75 | ±0.08 |
| Ornith-1.5-9B `q4_k_m` | ±12.00 | ±0.09 | ±6.81 | ±0.06 |
| Ornith-1.5-35B-A3B `q8_0` (native, staged FFNs) | ±2.40 | ±0.07 | ±1.16 | ±1.23 |
| Inkling-2-Mini `iq2_xxs` | ±2.90 | ±0.09 | ±2.63 | ±0.22 |
| Qwen3.8-27B EXL3 `1.60bpw` | ±0.90 | ±0.03 | ±1.10 | ±0.03 |
| GigaChat3.1-10B-A1.8B `q6_K` | ±2.65 | ±0.08 | ±7.73 | ±0.48 |
| GigaChat3.1-10B-A1.8B `q4_K_M` | ±2.45 | ±0.29 | ±13.16 | ±0.42 |
| NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M` | ±4.50 | ±6.12 | ±24.07 | ±0.19 |
| Qwen4-35B-A3B `UD-IQ4_XS` (default two-card layer split), part 1 | ±4.70 | ±0.05 | ±69.16 | ±0.08 |
| Qwen4-35B-A3B `UD-IQ4_XS` (legacy two-card expert split), part 1 | ±21.40 | ±0.01 | ±20.67 | ±0.16 |

### Row notes

- **Qwen4, default vs legacy.** The default two-card split is the layer split
  (`TINYCODER_GPUS=0`).  It is slightly ahead on prefill and behind on decode
  against the legacy two-card expert split, which is still available through
  `TINYCODER_QWEN4_EXPERT_SPLIT=1` and `TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`.
  The legacy row's prefill mean sits inside its three-run spread around the
  previously published 392.5; its decode is 32.4 against 32.58 (0.2 tok/s).
  The default row is the number to use for the shipped tree.  Both Qwen4 rows
  keep the GPU LM head off (the default); `TINYCODER_QWEN4_GPU_HEAD=1` is a
  separate opt-in diagnostic and has no published row.
  `scripts/qwen4_two_card_parity.sh` passes on this tree (full-result check
  maxAbsDiff 2.98e-08; the token gates skip only at their documented near-tie
  cutoffs).  The legacy mode also answers the text-gate question with its
  environment.
- **Ornith-35B.** The TinyCoder row is the hybrid path (card 0 + host RAM),
  not a two-card split.  Its llama.cpp `-ncmoe 99` baseline is host-memory
  bound and varied across sessions on this box (including runs in the
  14-19 tok/s decode range); the table reports this session's three-pair mean
  and the spread table the within-session spread.
- **GigaChat rows.** The published resident-path knobs are per row:
  `TINYCODER_DEEPSEEK2_RESIDENT=1 TINYCODER_DS2_NOGRAPH=1` (q6_K and q4_K_M)
  and `TINYCODER_DS2_CHUNK=128` (q4_K_M).  The `--active-gb 0.67` bench flag
  makes the physics guard use the active-expert bytes; it does not change the
  throughput.
- **Inkling.** The TinyCoder row runs the full-device CUDA graph
  (`TINYCODER_INKLING_GPU=1`); the baseline is the current Unsloth fork branch
  head on card 0 with a 2048-token context.
- **Nemotron.** The TinyCoder row runs the resident gemma4 GPU path
  (`TINYCODER_GEMMA4_GPU=1`).  Its decode spread is wider than prefill
  (±0.5-6 tok/s) and is reported in the spread table.
