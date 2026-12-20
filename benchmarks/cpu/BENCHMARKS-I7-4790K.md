# TinyCoder CPU benchmarks — Intel Core i7-4790K

Reference box: **Intel Core i7-4790K**, 4 cores / 8 threads (Haswell), 4.00 GHz
base, 8 MiB L3, 31 GiB RAM, single NUMA node, no GPU. The CPU supports AVX2,
FMA and F16C; it has no AVX-512 and no AMX.

The GPU tables live in [`benchmarks/gpu/`](../gpu/). This file uses the same
checkpoints and the same **16-token prompt / 1 generated token** diagnostic
protocol as [`BENCHMARKS-2X-XEON-E5-2686-V4.md`](BENCHMARKS-2X-XEON-E5-2686-V4.md).

All tok/s. `pp16` is 16 prompt tokens; `tg1` is one decoded token. Each value is
the median of three interleaved rounds of TinyCoder and llama.cpp in one window,
8 threads, CPU-only builds. Bold marks the faster engine for that metric.

| Model | File size | TinyCoder pp16 | TinyCoder tg1 | llama.cpp CPU pp16 | llama.cpp CPU tg1 |
|---|---|---|---|---|---|
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.18 GiB | 35.6 | 13.85 | **43.47** | **15.54** |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GiB | 32.9 | 13.18 | **59.38** | **20.05** |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) | 5.76 GiB | 31.2 | **6.78** | **32.23** | 6.60 |

Text gate PASS on the CPU build for all three checkpoints — `gigachat q6_K`,
`gigachat q4_K_M` and `nemotron bolt e4b` all answer `"Paris"`.

llama.cpp identifies the Nemotron checkpoint as `gemma4 E4B Q4_K - Medium`,
7.52 B parameters.

---

Back to the [README](../../README.md).
