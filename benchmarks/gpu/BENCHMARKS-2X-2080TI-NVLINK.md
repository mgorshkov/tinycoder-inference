# Two-card RTX 2080 Ti (NVLink): all GPU rows

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75.

The box has two cards; TinyCoder's only multi-card path is Qwen4, so every
other row is single-device.  Those rows run both TinyCoder and their baseline
on card 0 only (`CUDA_VISIBLE_DEVICES=0`); only the Qwen4 rows use both
cards, for both engines (TinyCoder: `TINYCODER_GPUS` default `0` = all detected
cards; baseline: the paired llama.cpp runner with all layers offloaded).  Keeping the device count the same on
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

The Qwen4 rows use the aligned pair (`scripts/qwen4_pair_bench.sh`): both
engines read the same 512-token prompt file, run a 1024-token context, use
greedy sampling with the argmax inside the timed decode, have speculation off,
and use the installed llama.cpp build `de66854b`.  The old llama-bench rows
(2,321.5/91.0 and 2,348.9/90.8) used random full-vocab prompt/decode tokens,
a 640-token context and no timed sampling; the current llama-bench reference
is 2,427.3/90.86.  The paired llama baseline is 2,355.9/84.32 (default row),
2,371.7/84.21 (legacy row) and 2,359.0/84.21 (combined row, this session).  The two engines' greedy continuations diverge at
the first token on this random prompt; the speed rows compare the same prompt,
context and timed sampling, while the text gate uses a natural prompt.

Baseline engines: llama.cpp CUDA build `79513e8f` for the non-Qwen4 llama
rows; the Qwen4 rows use current `de66854b` via the paired runner; PrismML llama.cpp fork
`43f31f4` for Bonsai; the Unsloth `inkling2-loop-legacy-layout` fork `7c941b255`
with `LLAMA_ARG_CTX_SIZE=2048` for Inkling (the single-card page's Inkling
baseline used the older `dd330cc` fork, so its numbers are not the same
baseline); exllamav3 1.6.6 with torch 2.16.0.  These are fresh measurements on
this 22 GB-card box and this tree, not copies of the 11 GB-card
[BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md) page.

Text gate: every checkpoint in the table answers "Paris" on the same tree and
checkpoint.  The full `scripts/text_gate.sh` run exited 0; the GigaChat `q6_K`
GPU-path entry (added so the resident path is gated, not just the CPU loop) and
the Qwen4 entry were run on the final build; the qwen3 GPU and CPU entries and the dense Qwen2.5/Qwen3.5/Ornith entries were re-run after the qwen3 prefill optimization.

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
| [NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M`](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) | 2.73 GB | resident GPU path (dory2), one card | **1,541.5 tok/s** | **57.96 tok/s** | llama.cpp CUDA (card 0) | 1,286.5 tok/s | 43.59 tok/s |
| [NVIDIA Nemotron-Cascade-14B-Thinking `Q4_K_M`](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking) | 9.00 GB | resident GPU path (qwen3 dense), one card | **1,570.0 tok/s** | **128.67 tok/s** | llama.cpp CUDA (card 0) | 1,567.0 tok/s | 54.53 tok/s |
| [Qwen4-35B-A3B `UD-IQ4_XS` (default two-card layer split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | 2-card layer split (`TINYCODER_GPUS=0`, NVLink); device token front, two-card token graph off (card-1 replay overhead; `TINYCODER_QWEN4_GRAPH=1` re-enables; single-card keeps it), device batch route/PLE/shared gate, 8-lane batch GDN scan, block-per-token GDN L2 norm, cuBLAS batch router, float Qwen4 router select, prompt CUDA graph, no speculation | 1025.9 tok/s | 55.93 tok/s | llama.cpp paired (2 cards, same prompt/ctx/greedy) | **2,367.8 tok/s** | **87.00 tok/s** |
| [Qwen4-35B-A3B `UD-IQ4_XS` (legacy two-card expert split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`); no speculation | 406.8 tok/s | 21.92 tok/s | llama.cpp paired (2 cards, same prompt/ctx/greedy) | **2,371.7 tok/s** | **84.21 tok/s** |
| [Muse-Glimmer-1.5-30B `INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) | 15.7 GB | single card only | n/r | n/r | llama.cpp | n/r | n/r |

Dory2.0-4B `Q4_K_M` row method. The engine has a single-card `dory2` path only; the filled row is the one-card (card 0) result from the same 2080 Ti session that produced the [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md) row. Three alternating pairs: TinyCoder pp512 1,541.5 +/- 6.8 and tg128 57.96 +/- 0.48; llama.cpp CUDA (card 0) pp512 1,286.5 +/- 1.2 and tg128 43.59 +/- 0.09. The second card and NVLink are not used.

Nemotron-Cascade-14B-Thinking (`Q4_K_M`) row method. The checkpoint, gate, `ffn_down` requantisation and `TINYCODER_SPEC=0` footnote are as in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md). The single-device TinyCoder path is the resident qwen3 dense engine on card 0; both engines run with `CUDA_VISIBLE_DEVICES=0` and the page's protocol, three alternating pairs on this 22 GB-card box: TinyCoder pp512 1,570.0 +/- 0.5 and tg128 128.67 +/- 0.07; llama.cpp CUDA pp512 1,567.0 +/- 0.7 and tg128 54.53 +/- 0.01. This is the same card-0 result that updates the single-card row in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md). The qwen3 prefill tuning (int8 Q/K/V projections, per-KV-group batched attention GEMMs, the qwen3 FP16 FFN twin budget — 22 of 40 layers on this card, the rest int8 — and the gate/up block hint) moved the prefill from 1,341.2 to 1,570.0 tok/s; the design doc has the profile and the falsified attempts. The decode default includes n-gram speculation; `TINYCODER_SPEC=0` gives tg128 52.76, and the bench's decode physics check reports ~188% of the 616 GB/s roof with speculation and 77% without. `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m"` passes both entries. The reproducible script is `scripts/twocard_bench_all.sh` with the `nemotron-cascade-14b` row.

Muse-Glimmer-1.5-30B `INT4-Q4_K` is listed in this table but was not measured on this card: the only sm_75 card available was a 22 GB RTX 2080 Ti, whose measured row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md). The measured 22 GB row uses 49/52 fp16 Q+gate twins (20,728 MiB residency); the checkpoint is covered by `scripts/text_gate.sh muse`. The text engine is single-card; the DFlash-2 drafter is implemented on two cards but is a measured decode regression (see the DFlash row in BENCHMARKS-2080TI.md); the vision encoder, the 1M context and the multi-card split are not implemented (the granted window is the 2048-token local window).

| [Qwen4-35B-A3B `UD-IQ4_XS` (combined two-card layer+expert split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | 2-card layer+expert combined split (`TINYCODER_GPUS=2 TINYCODER_QWEN4_LAYER_SPLIT=1 TINYCODER_QWEN4_EXPERT_SPLIT=1`); device batch router/grouping on both cards, card-0 low-expert service for card-1's layers (batch and token), layer-split token decode with per-layer expert split, 8-lane batch GDN scan, block-per-token GDN L2 norm, cuBLAS batch router, float Qwen4 router select, no speculation | 608.4 tok/s | 39.54 tok/s | llama.cpp paired (2 cards, same prompt/ctx/greedy) | **2,358.9 tok/s** | **84.37 tok/s** |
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
| NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M` | ±6.8 | ±0.48 | ±1.2 | ±0.09 |
| NVIDIA Nemotron-Cascade-14B-Thinking `Q4_K_M` | ±0.5 | ±0.07 | ±0.7 | ±0.01 |
| Qwen4-35B-A3B `UD-IQ4_XS` (default two-card layer split), part 1 | ±10.3 | ±0.06 | ±25.2 | ±2.30 |
| Qwen4-35B-A3B `UD-IQ4_XS` (legacy two-card expert split), part 1 | ±2.60 | ±0.03 | ±22.00 | ±0.12 |

| Qwen4-35B-A3B `UD-IQ4_XS` (combined two-card layer+expert split), part 1 | ±4.7 | ±0.38 | ±38.8 | ±0.10 |
### Row notes

- **Qwen4, default vs legacy.** The default two-card split is the layer split
  (`TINYCODER_GPUS=0`) and is the number to use for the shipped tree; the
  legacy two-card expert split remains available through
  `TINYCODER_QWEN4_EXPERT_SPLIT=1` and `TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`.
  The default is ahead on both prefill (1025.9 vs 406.8) and decode (55.93 vs
  21.92).  Qwen4 speculation is disabled on every path: the old 29.20/33.23
  decode rows came from a speculative path that fails the greedy parity test,
  not from the verified decode path.  The prompt pad from the prefill task
  moved the default prefill 410.4 -> 440.7; the device batch route then moved
  it 440.7 -> 572.9 (host CSR removed, device shared expert/combine), and the
  fully device PLE and device shared-expert gate input moved it to 697.2, and
  the prompt CUDA graph (post-PLE layer range, warmed once) moved it to 733.8,
  and the device PLE key/value/tail/residual path moved it to 741.3.
  Re-admitting the PLE layer to the token CUDA graph (embedding pre-uploaded
  outside the graph) moved the default to 752.2/46.98 against llama
  2,369.4/84.49.  Switching the batch prefill's GDN recurrence to the
  8-lane-per-row scan (`kQ35GdnWarpScan8`, already used by the Qwen35 path)
  and replacing the batch router logits with cuBLAS SGEMM (`nTok >= 8`; the
  token decode keeps the warp kernel) measures 777.4/46.84 against llama
  2,366.0/84.20.  The Qwen4 router select now uses a float softmax/top-k for
  both batch and token decode, keeping the Qwen35 select kernel unchanged; the
  float select measures 796.1/55.29 against llama 2,360.2/85.73.  The token
  decode still uses the warp logits kernel.  The batch GDN L2 norm now uses
  one block per token with one norm thread per value head (the same double
  accumulation order); the single-token decode keeps the block-per-head
  layout.  That measures 839.3/55.34 against llama 2,324.4/84.17; the llama
  prefill spread is ±87.1, including one 2,224.5 outlier, while the TinyCoder
  spread is ±3.1.  The two-card layer split's token graph now defaults off:
  after the float select the card-1 graph replay measured 55.59 on vs 55.82 off
  in a direct A/B, and the canonical pair is 1025.9/55.93 against llama
  2367.8/87.00.  Fusing the token decode gate/up into one launch
  (kQwen4ExpertRowsQ8K4WFused, the llama.cpp ffn_gate_up_exps layout) moved
  decode 55.54 -> 55.93 (default) and 39.24 -> 39.54 (combined), with
  prefill within noise.  Selecting the 32-row int8Gemm activation tile for Q8_0
  shapes whose 128/64 tile leaves fewer than nSM tiles moved the prefill
  in a same-box A/B; padding the hcMix up projection from [8192 x 256] to
  [8192 x 512] columns (and the activation to 512) put the up on the int8
  tensor-core instead of 512 per-token launches, moving the canonical rows
  from 856.5/55.74 to 995.7/55.59 (default) and 536.8/38.97 to 600.1/38.79
  (combined); native 256 moves the combined to 604.2/39.24.  Relaxing launchQGemm's old 512-column gate to the int8Gemm
  128-column contract and dropping the pad then runs the native 256-column up
  as one int8Gemm (the llama.cpp route): the default row moves to
  1035.8/55.54 (+4.0% over 995.7, +20.9% over 856.5); decode is unchanged.  The single-card token graph stays on;
  `TINYCODER_QWEN4_GRAPH=1` re-enables the two-card graph and `=0` disables the
  graph on all paths.  The PLE/post-PLE token-graph A/B
  (`TINYCODER_QWEN4_PLE_TOKEN_GRAPH=0`, captures [2,22) with 990 nodes)
  measured 46.71 vs 47.02 tok/s before the float select and is superseded by
  the off default.
  The
  legacy prefill moved 411.5 -> 403.8 -> 406.8; that row still uses the host
  CSR path (a known regression, not accepted for the legacy row).  Both
  Qwen4 rows keep the GPU LM head off (the default);
  `TINYCODER_QWEN4_GPU_HEAD=1` is a separate opt-in diagnostic and has no
  published row.  `scripts/qwen4_two_card_parity.sh` passes on this tree
  (full-result check maxAbsDiff 2.98e-08; the token gates skip only at their
  documented near-tie cutoffs).  The legacy mode also answers the text-gate
  question with its environment.  The paired greedy continuations diverge at
  the first token on the fixed random prompt; this is an engine numeric
  difference, not a timing difference, and the text gate is the correctness
  gate.  The single-card/3090 Qwen4 decode rows used the same broken
  speculative default and need remeasurement.
- **Qwen4, combined layer+expert split.** The opt-in mode
  (`TINYCODER_QWEN4_LAYER_SPLIT=1 TINYCODER_QWEN4_EXPERT_SPLIT=1`) keeps the
  layer-split batch prefill and token decode (card 0 layers [0,22), card 1
  layers [22,40)) and additionally splits every trunk layer's 256 experts
  across the cards.  The batch prefill runs the device router and grouping on
  both cards (no per-layer host CSR); card 0's layers post their high expert
  half to the card-1 worker, and card 1's layers run the low half through the
  card-0 service.  The token decode keeps the same layer ranges and expert
  ownership; its CUDA graph is off because the per-layer peer handoff is not
  graph-capturable.  The shipped default remains the layer split.  Measured
  527.7/38.88 against the default's 839.3/55.34 and llama.cpp's
  2,359.0/84.21; the combined mode is slower than the default and is not
  recommended as a default.  Its split math is gated by
  `scripts/qwen4_combined_gate.sh` (batch and both token directions against the
  full-expert reference) and `scripts/qwen4_batch_route_gate.sh` (no host CSR
  segment, default and combined); the text gate passes with the combined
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
