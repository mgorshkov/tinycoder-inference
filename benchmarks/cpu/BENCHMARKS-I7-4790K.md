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

## pp512 / tg128 (long prompt)

| Model | File size | TinyCoder pp512 | TinyCoder tg128 | llama.cpp CPU pp512 | llama.cpp CPU tg128 |
|---|---|---|---|---|---|
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.18 GiB | 33.0 | 12.36 | **34.86** | **14.27** |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GiB | 39.6 | 14.73 | **43.54** | **18.59** |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) | 5.76 GiB | **25.2** | **9.86** (5.77 with `TINYCODER_SPEC=0`) | 25.03 | 6.18 |

The long-prompt columns are where the picture changes: on the i7 the short
protocol has TinyCoder ahead on all six cells, while at pp512 / tg128 llama.cpp
is ahead on both GigaChat rows. Nemotron's default tg128 is ahead because the
gemma4 speculative decoder is on by default; `TINYCODER_SPEC=0` disables it and
gives the like-for-like 5.77 tok/s (against llama.cpp's 6.18, which has no
speculative decoding). GigaChat is deepseek2 and its speculative path is off by
default, so `TINYCODER_SPEC=0` does not change those rows.

Three-round ranges for the long-prompt table: GigaChat `q6_K` pp512 31.5-34.2,
tg128 12.31-12.55, against llama.cpp 34.83-35.09 and 14.14-14.65; GigaChat
`q4_K_M` pp512 37.3-41.3, tg128 13.96-14.83, against 43.39-45.00 and
18.49-18.67; Nemotron pp512 24.4-26.2, tg128 9.32-10.11 (5.68-5.80 with
`TINYCODER_SPEC=0`), against 24.88-25.35 and 6.01-6.32.

Text gate PASS on the CPU build for all three checkpoints — `gigachat q6_K`,
`gigachat q4_K_M` and `nemotron bolt e4b` answer `"Paris"` on both the short
prompt (`FullQuestions/SampleQuestionTest.AnswersQuestion/1`) and the
>=45-token long prompt (`LongPromptQuestionTest.AnswersLongPrompt`), which
`scripts/text_gate.sh` runs together.

llama.cpp identifies the Nemotron checkpoint as `gemma4 E4B Q4_K - Medium`,
7.52 B parameters.

---

Back to the [README](../../README.md).
