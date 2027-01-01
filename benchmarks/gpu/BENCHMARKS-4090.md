# Benchmarking on RTX 4090: GPU Performance (TinyCoder vs llama.cpp)

**Status: no row is published yet; every measurement cell below is intentionally
empty.** This file is the card's template: the row list, the columns and the rules a
number must satisfy are fixed here, so the first Ada session produces a table instead of
a debate about what to measure. A cell may only be filled from a session that satisfies
§2 on this card, in this repository; a figure from anywhere else is *reported* and goes
in a footnote, never in the table.

Per-card benchmark files: this one is the **RTX 4090** (24 GB, sm_89, AD102, 128 SMs,
1008 GB/s nominal, 72 MB L2, 100 KB smem/SM, 99 KB opt-in per block, 48 warps/SM,
`cp.async`, `mma.m16n8k32` int8). The reference box is
[BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md); the Ampere card is
[BENCHMARKS-3090.md](BENCHMARKS-3090.md); the Blackwell card is
[BENCHMARKS-5090.md](BENCHMARKS-5090.md). A number is only comparable within the file for
the card it was measured on, and a row's baseline column must be measured on the same card
in the same session.

## 1. GPU comparison (TinyCoder vs llama.cpp / exllamav3)

Columns follow the 2080 Ti / 3090 files: `tinycoder_bench --n-prompts 512 --n-gen 128`
(**pp512 / tg128**), serial, no other tenant on the GPU. Values are tok/s; a blank row is
not a result.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** | decode % of memory roof | prefill % of int8 roof |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.68 GB | full offload | — | — | llama.cpp | — | — | — | — |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.67 GB | full offload | — | — | llama.cpp | — | — | — | — |
| [Qwen3.5-4B `Q4_K_M`](https://huggingface.co/LocalScribe/Qwen3.5-4B-Q4_K_M.gguf/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.6 GB | full offload | — | — | llama.cpp | — | — | — | — |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.6 GB | full offload | — | — | llama.cpp | — | — | — | — |
| [Qwen2.5-Coder-7B `iq3_xxs`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) | 3.1 GB | full offload | — | — | llama.cpp | — | — | — | — |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 7.2 GB | full offload | — | — | PrismML llama.cpp (fork) | — | — | — | — |
| [Ternary-Bonsai-2-27B `ptq1_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) | 5.9 GB | full offload | — | — | PrismML llama.cpp (fork) | — | — | — | — |
| [Ornith-1.5-9B `q4_k_m`](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) | 5.9 GB | full offload | — | — | llama.cpp | — | — | — | — |
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 36.9 GB | hybrid (native Q8_0 experts on CPU + staged GPU slices) ¹ | — | — | llama.cpp `-ncmoe 99` | — | — | — | — |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | full offload (`TINYCODER_INKLING_GPU=1`) | — | — | llama.cpp, Unsloth branch | — | — | — | — |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 9.0 GB | full offload | — | — | exllamav3 1.6.6 | — | — | — | — |
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.17 GB | — | — | — | llama.cpp CUDA | — | — | — | — |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GB | no GPU path on any card (the resident `deepseek2` path needs Q6_K `attn_v_b` and `attn_output`; here `attn_output` is Q4_K), so the engine runs it on the CPU loop | — | — | llama.cpp CUDA | — | — | — | — |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | 5.8 GB | resident GPU path (gemma4) | — | — | llama.cpp | — | — | — | — |
| [NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M`](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) | 2.73 GB | resident GPU path (dory2) | — | — | llama.cpp | — | — | — | — |
| [NVIDIA Nemotron-Cascade-14B-Thinking `Q4_K_M`](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking) | 9.00 GB | resident GPU path (qwen3 dense) | — | — | llama.cpp | — | — | — | — |
| [Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | streamed GPU path (measured on the 2080 Ti) | n/r | n/r | n/r | n/r | n/r | — | — |
| [Muse-Glimmer-1.5-30B `INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) | 15.7 GB | full offload | — | — | llama.cpp | — | — | — | — |

Muse-Glimmer-1.5-30B `INT4-Q4_K` is listed in this table but was not measured on this card: the only sm_75 card available was a 22 GB RTX 2080 Ti, whose measured row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md). The measured 22 GB row uses 49/52 fp16 Q+gate twins (20,728 MiB residency); the checkpoint is covered by `scripts/text_gate.sh muse`. The text engine is single-card; the DFlash-2 drafter is implemented on two cards but is a measured decode regression (see the DFlash row in BENCHMARKS-2080TI.md); the vision encoder, the 1M context and the multi-card split are not implemented (the granted window is the 2048-token local window).

Qwen4-35B-A3B (`qwen4exp`) runs through the engine's streamed GPU path: whole
matrices are resident on the card (7 GiB budget) and the routed experts' row
slices are staged per call; `TINYCODER_QWEN4_GPU=0` selects the CPU path. It is
measured on the 2080 Ti only: [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md)
(pp512 203.5, tg128 6.0, text gate PASS). `n/r` = not run on this card.

The last two columns are the reason this file exists. Absolute tok/s says nothing about
whether the kernels are good on this card; the ratio against the **measured** roof does.
The 4090's nominal peaks are 1008 GB/s and 330.3 TOPS int8 (dense); the
session must measure the card's delivered memory bandwidth and int8 tensor roof in its
own run (the 3090 stand's nominal-vs-measured gap was 5%, and clocks move it), and the
percentages use the measured numbers. Decode % = resident weight bytes × tg128 /
measured GB/s; prefill % = 2 × params × pp512 / measured TOPS.

¹ Ornith-1.5-35B-A3B is 36.9 GB and does not fit a 24 GB 4090. The current default is
native Q8_0 experts on the CPU with a per-layer staged slice on the GPU, the same
placement as llama.cpp `-ncmoe 99`; it is a hybrid row, not a full-offload one, and its
percentage cells stay blank unless both sides of the comparison use the same
quantisation and residency.

## 2. What a row must satisfy before it is published

Same rules as the 2080 Ti and 3090 files, plus the Ada-specific build check:

1. **The text gate passes on the same tree and the same checkpoint**:
   `./scripts/text_gate.sh`. A skip is a failure; a row whose shape is not on the
   `AnswersQuestion` allow-list in `unit_tests/ModelTest.cpp` has no gate and cannot be
   published.
2. **The build's arch list is known and contains sm_89.** Record the configure line and
   `cuobjdump --list-elf` the built bench/core; a stale `CMAKE_CUDA_ARCHITECTURES` cache
   value produces a plausible, slow, wrong binary. `./scripts/build.sh` appends the
   visible GPU's arch automatically; a 4090 should show `sm_89`, not "PTX JIT".
3. **The physics check passes**: `2 * params * tok_s / 1e12` (prefill, against the
   measured int8 roof) and `weight_bytes * tok_s / 1e9` (decode, against the measured
   memory roof). A number above the card's roof is a bug, not a win.
4. **Interleaved, three runs, spread reported**, with the card's clock and memory
   temperature in the session log.
5. **No silent fallback.** `tinycoder_bench` must print `[bench] compute path: GPU`, and
   `--gpu` must complete (a dead GPU path now exits 2 instead of reporting CPU numbers).
   The resolved kernel per projection is recorded (see §5), and the fallback counter must
   read zero for a published row.
6. **The toolkit and driver are recorded, and the kernel self-test passed.** The
   self-test launched at upload is the gate that a build with no code for this device
   cannot pass silently. A 4090 normally runs a 12.4+ toolkit; the point of rule 2 is
   that native sm_89 SASS is present.

A row measured elsewhere is **reported**, never published: it may be tabulated in a
footnote once the card and protocol are known, and it becomes a published row only after
a session in this repository satisfies all six rules on that card.

## 3. Protocol and build recipe

```bash
./scripts/build.sh                          # auto-adds the visible GPU's arch
# or explicitly, for a cross-build:
cmake -B build-4090 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-4090 --target tinycoder_core tinycoder_bench -j 20 || exit 1
cuobjdump --list-elf build-4090/benchmarks/tinycoder_bench | grep sm_89   # must be > 0
```

Use the `cuobjdump` from the toolkit that built the binary when the system one is older
(CUDA 12.4's `cuobjdump` cannot read an sm_120 cubin). Benchmark protocol is identical to
the 2080 Ti file: `--n-prompts 512 --n-gen 128 --threads 36`, serial, one process at a
time, three runs, spread reported.

## 4. Baselines on this card

Each baseline must be built for `sm_89` and run on this card, in the same session:

- **llama.cpp**: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`, `llama-bench -p 512
  -n 128 -t 36 -r 1` (repeat interleaved with TinyCoder).
- **PrismML fork** (the two Bonsai rows; stock llama.cpp cannot load either packing):
  same build flags, `scripts/bonsai_baseline_bench.sh`.
- **exllamav3 1.6.6** (EXL3 row): `scripts/exl3_baseline_bench.py`, with
  `max_chunk_size` and `Cache(max_num_tokens=...)` equal and a multiple of 256.

## 5. How this table gets filled

One session, scripted end to end by
[`scripts/ada_blackwell_receipt.sh`](../../scripts/ada_blackwell_receipt.sh):

```bash
./scripts/build.sh
scripts/ada_blackwell_receipt.sh 89
```

The receipt reads `TC_BUILD` (default `build`); if you used the manual
`cmake -B build-4090` recipe above, run it as
`TC_BUILD=build-4090 scripts/ada_blackwell_receipt.sh 89`.

It refuses a binary without an sm_89 cubin, runs `arch_check.py` for the card's
architecture, runs the kernel self-test and the text gate, benchmarks each gated row
three times with `--gpu`, and writes a physics-checked `RECEIPT.md`. Fill this table from
that receipt, mark `Status: published` only when §2 holds for every row, and record the
commit, toolkit, driver, clocks and measured roofs in the session log. If a row's text
gate fails, its cells stay empty — a fast row that cannot answer a question is not a
result.

Back to the [README](../../README.md).


## GLM-5.3-Flash (`glm5-next`) — CPU-only

There is **no GPU row** for this model on this card: the engine has no CUDA
kernels for KDA, the noPE MLA/sparse indexer, mHC or the 288-expert MoE, and the
101.8 GB `UD-IQ2_XXS` checkpoint does not fit in 11-80 GB of VRAM. Adding a
pp512/tg128 cell would describe a path that does not exist.

CPU numbers on the 2x Xeon E5-2686 v4 reference box (`TINYCODER_GPU=0`,
`pp16`/`tg1`): **pp16 1.03 tok/s, tg1 0.46 tok/s** (llama.cpp CPU 2.17 / 0.72).
Method, gate and caveats: [benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md](../cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md).

Nemotron-Cascade-14B-Thinking `Q4_K_M` is listed in the table but was not measured on this card; the measured 22 GB row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md), and the two-card-box row is in [BENCHMARKS-2X-2080TI-NVLINK.md](BENCHMARKS-2X-2080TI-NVLINK.md).
