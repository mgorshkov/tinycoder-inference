# TinyCoder CPU benchmarks — 2x Intel Xeon E5-2686 v4

Reference box: **2x Intel Xeon E5-2686 v4**, 18 cores / 36 threads per socket-pair
(36 threads used), 2.30 GHz base / 3.0 GHz max, 90 MiB L3, 125 GiB RAM.
No GPU is used: `TINYCODER_GPU=0`.

The GPU tables live in [`benchmarks/gpu/`](../gpu/). This file uses the same
checkpoints as the GPU table, but a **16-token prompt / 1 generated token**
diagnostic rather than the canonical `pp512`/`tg128`.

```bash
TINYCODER_GPU=0 TINYCODER_NUMA=off ./build/benchmarks/tinycoder_bench \
  --model <checkpoint> --n-prompts 16 --n-gen 1 --reps 1 --threads 36
```

All tok/s. `pp16` is 16 prompt tokens; `tg1` is one decoded token.

| Model | File size | TinyCoder pp16 | TinyCoder tg1 | llama.cpp CPU pp16 | llama.cpp CPU tg1 |
|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.7 GB | 84.1 | **35.23** | **187.1** | 30.23 |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.9 GB | 17.0 | 7.36 | **199.9** | **31.57** |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | 8.7 | **5.99** | **58.8** | 4.83 |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.4 GB | 2.8 | 1.26 | **57.1** | **8.34** |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 2.9 GB | 4.0 | 2.87 | **58.8** | **6.90** |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 6.7 GB | 0.6 | 0.58 | **13.9 †** | **1.47 †** |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.5 GB | 0.6 | 0.45 | **7.27 †** | **1.99 †** |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | 5.9 | 3.34 | **45.4** | **4.23** |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | 2.0 | 2.00 | **19.2 ‡** | **3.69 ‡** |
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 34.4 GB | 6.5 | 3.51 | **27.7** | **3.76** |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 8.6 GB | n/r | n/r | n/a | n/a |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | 5.8 GB | 82.3 | **14.7** | **110.8** | 11.2 |
| [NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M`](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) | 2.73 GB | **34.3** | **10.62** | 25.3 | 3.17 |
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.17 GB | 53.7 | **22.0** | **62.9** | 17.5 |
| [GigaChat3.1-10B-A1.8B `Q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GB | 61.5 | **28.1** | **79.9** | 21.4 |
| [GLM-5.3-Flash `UD-IQ2_XXS`](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 101.8 GB | 1.03 | 0.46 | **2.17** | **0.72** |
| [Qwen4-35B-A3B `UD-IQ4_XS` (2-part split, `qwen4exp`), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) § | 29.8 GB | 0.70 | 0.68 | **17.44** | **3.17** |
| [NVIDIA Nemotron-Cascade-14B-Thinking `Q4_K_M`](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking) | 9.00 GB | **37.2** | **4.43** | 36.2 | 4.29 |

Dory2.0-4B (`Q4_K_M`) row method. Three alternating pairs with the table's protocol (`TINYCODER_GPU=0 TINYCODER_NUMA=off`, `--n-prompts 16 --n-gen 1 --reps 1 --threads 36`): TinyCoder pp16 34.3 +/- 0.7 and tg1 10.62 +/- 0.31; llama.cpp CPU pp16 25.3 +/- 0.6 and tg1 3.17 +/- 0.02, from the Dory fork's CPU build (`shan18/llama.cpp` @ `c7a2009584dce855eb7dece379010e89f1ceb521`, `llama-bench -p 16 -n 1 -t 36 -r 1`). The CPU forward uses 128-token layer-major batched prefill (one weight read per shared-block pass), a per-token decode path, and a row-major single-token Q5_K kernel. The prefill also repacks the checkpoint's Q4_K matrices (attention K/output and the loop adapters) into the x8 layout; that path is selected at seqLen >= 16 and a multiple of 16, so the pp16 row uses it while the text gate's other prompt lengths exercise the standard layout. It is not the GPU engine's number.

Nemotron-Cascade-14B-Thinking (`Q4_K_M`) row method. Three alternating pairs with the table's protocol (`TINYCODER_GPU=0 TINYCODER_NUMA=off`, `--n-prompts 16 --n-gen 1 --reps 1 --threads 36`): TinyCoder pp16 37.2 +/- 1.6 and tg1 4.43 +/- 0.29; llama.cpp CPU pp16 36.2 +/- 3.9 and tg1 4.29 +/- 0.15, from stock llama.cpp's `build-cpu` (`llama-bench -p 16 -n 1 -t 36 -r 1`). The checkpoint is the Q4_K_M GGUF built by `scripts/convert_nemotron_cascade_gguf.sh` from the official bf16 snapshot (SHA-256 `88f39d8644f8d971beb223bc7a2abfa4d85a8dbc3f7967d5afaca09d52b33754`). At load the engine requantises `ffn_down` from the file's Q6_K to Q4_K (`TINYCODER_REQUANT_DOWN`, default on); llama.cpp keeps Q6_K. `TINYCODER_REQUANT_DOWN=0` restores Q6_K for a same-weights A/B. The dense CPU decode path includes the FFN residual that commit 7678e82 had dropped for non-fused models; the affected Qwen2.5 CPU rows were measured before that regression, and the 1.5B IQ3_XXS and 7B IQ2_S CPU gates pass after the fix. The CPU row's gate is `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m cpu"`; the GPU row and method are in [BENCHMARKS-2080TI.md](../gpu/BENCHMARKS-2080TI.md), and the two-card box row is in [BENCHMARKS-2X-2080TI-NVLINK.md](../gpu/BENCHMARKS-2X-2080TI-NVLINK.md). The reproducible script is `scripts/nemotron_cascade_ab.sh`.

---

Back to the [README](../../README.md).
