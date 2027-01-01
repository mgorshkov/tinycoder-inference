# TinyCoder CPU benchmarks — Intel Core i7-4790K

Reference box: **Intel Core i7-4790K**, 4 cores / 8 threads (Haswell), 4.00 GHz
base, 8 MiB L3, 31 GiB RAM, single NUMA node, no GPU. The CPU supports AVX2,
FMA and F16C; it has no AVX-512 and no AMX.

The GPU tables live in [`benchmarks/gpu/`](../gpu/). This file uses the same
checkpoints and two protocols:

- **pp16 / tg1** — the 16-token prompt / 1 generated token diagnostic used in
  [`BENCHMARKS-2X-XEON-E5-2686-V4.md`](BENCHMARKS-2X-XEON-E5-2686-V4.md).
- **pp512 / tg128** — the canonical 512-token prompt / 128 generated token
  protocol, which is the long-prompt regime (prompts of 500+ tokens).

All tok/s. Each value is the median of three interleaved rounds of TinyCoder and
llama.cpp in one window, 8 threads, CPU-only builds, with
`TINYCODER_GPU=0 TINYCODER_NUMA=off` for this engine and `GGML_NATIVE=ON
-ngl 0` for llama.cpp in the same window. Bold marks the faster engine for that
metric.

## pp16 / tg1 (short prompt)

| Model | File size | TinyCoder pp16 | TinyCoder tg1 | llama.cpp CPU pp16 | llama.cpp CPU tg1 |
|---|---|---|---|---|---|
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.18 GiB | **58.2** | **16.27** | 45.85 | 15.58 |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GiB | **65.1** | **20.49** | 59.19 | 20.04 |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) | 5.76 GiB | **35.3** | **6.93** | 31.31 | 6.60 |
| [NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M`](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) | 2.73 GB | — | — | — | — |
| [NVIDIA Nemotron-Cascade-14B-Thinking `Q4_K_M`](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking) | 9.00 GB | — | — | — | — |

## pp512 / tg128 (long prompt)

| Model | File size | TinyCoder pp512 | TinyCoder tg128 | llama.cpp CPU pp512 | llama.cpp CPU tg128 |
|---|---|---|---|---|---|
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.18 GiB | **49.1** | **14.63** | 34.80 | 13.95 |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GiB | **54.0** | **18.28** | 43.88 | 17.12 |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) | 5.76 GiB | **26.9** | **11.07** (6.13 with `TINYCODER_SPEC=0`) | 25.15 | 6.40 |
| [NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M`](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) | 2.73 GB | — | — | — | — |

The long-prompt rows are re-measured with the long-prompt optimization pass
described in
[`docs/superpowers/specs/2026-12-16-cpu-overspeed-llama-design.md`](../../docs/superpowers/specs/2026-12-16-cpu-overspeed-llama-design.md):
TinyCoder is ahead on the three-round median of every long-prompt cell.  On the
GigaChat tg128 rows the round ranges overlap llama.cpp (see below), so the
median, not every pair, favours TinyCoder.  Nemotron's default tg128 advantage is
the gemma4 speculative decoder; `TINYCODER_SPEC=0` disables it and gives 6.13
against llama.cpp's 6.40 median (llama.cpp has no speculative decoding).
GigaChat is deepseek2 and its speculative path is off by default, so
`TINYCODER_SPEC=0` does not change those rows.

Three-round ranges for the long-prompt table: GigaChat `q6_K` pp512 45.9-49.3,
tg128 14.43-14.72, against llama.cpp 34.19-36.63 and 13.79-14.74; GigaChat
`q4_K_M` pp512 49.4-54.4, tg128 17.92-18.50, against 43.20-44.93 and
17.07-18.75; Nemotron pp512 25.5-27.6, tg128 9.56-11.34 (6.13 in all three
rounds with `TINYCODER_SPEC=0`), against 24.93-25.34 and 6.36-6.42.

Text gate PASS on the CPU build for all three checkpoints — `gigachat q6_K`,
`gigachat q4_K_M` and `nemotron bolt e4b` answer `"Paris"` on both the short
prompt (`FullQuestions/SampleQuestionTest.AnswersQuestion/1`) and the
>=45-token long prompt (`LongPromptQuestionTest.AnswersLongPrompt`), which
`scripts/text_gate.sh` runs together.

llama.cpp identifies the Nemotron checkpoint as `gemma4 E4B Q4_K - Medium`,
7.52 B parameters.

---

Back to the [README](../../README.md).

Nemotron-Cascade-14B-Thinking `Q4_K_M` is listed in the table but was not measured on this CPU; the measured CPU row is in [BENCHMARKS-2X-XEON-E5-2686-V4.md](BENCHMARKS-2X-XEON-E5-2686-V4.md).
