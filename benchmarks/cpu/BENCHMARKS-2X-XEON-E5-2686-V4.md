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
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.17 GB | 53.7 | **22.0** | **62.9** | 17.5 |
| [GigaChat3.1-10B-A1.8B `Q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GB | 61.5 | **28.1** | **79.9** | 21.4 |
| [GLM-5.3-Flash `UD-IQ2_XXS`](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 101.8 GB | 1.03 | 0.46 | **2.17** | **0.72** |
| [Qwen4-35B-A3B `UD-IQ4_XS` (2-part split, `qwen4exp`), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) § | 29.8 GB | 0.70 | 0.68 | **17.44** | **3.17** |

The TinyCoder columns were re-measured with a CPU-only TinyCoder build
(`-DENABLE_CUDA=OFF`, `build-cpu/`) at 36 threads; they are not a CUDA-build
artifact. The llama.cpp columns are a **CPU-only llama.cpp build**
(`-DGGML_CUDA=OFF`) with `llama-bench -p 16 -n 1 -t 36 -ngl 0 -r 3` (median of three runs), same
files and protocol. The earlier CUDA-build `-ngl 0` numbers differ by up to 24% on
decode (e.g. 1.5B q2_k 27.0 vs 30.5), so only this table is the CPU reference.
The two Prism rows and the Inkling row could not be re-measured with mainline
llama.cpp (fork-only loaders, † and ‡); their baseline columns are the fork
measurements. † PrismML's llama.cpp fork, the only loader for the
Prism ternary format. ‡ Unsloth's `inkling2-loop-legacy-layout` fork
(`dd330cc`), because mainline cannot load the expanded layout. `n/a` = no
llama.cpp loader for EXL3; exllamav3 is a GPU engine and has no CPU path here.
`n/r` = not run: the EXL3 CPU loader wants ~132 GB of f32 weights on a
125 GiB box and starts swapping before it can measure; that checkpoint is
GPU-only here. Every other row completed (GigaChat included, in the note above).
§ Qwen4-35B-A3B is the Unsloth UD-IQ4_XS checkpoint at
`/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`; it ships
as TWO GGUF parts (part 2 is the 11.5 GB PLE table), so load part 1 and the
loader maps part 2. TinyCoder numbers are the median of three separate
`--reps 1` processes (spread pp16 0.6-0.7, tg1 0.64-0.68); the llama.cpp column
is `llama-bench -p 16 -n 1 -t 36 -ngl 0 -r 3` on the 4663f9c-and-later tree with
the `qwen4` pre-tokenizer, CPU-only build. The engine's prefill is
token-at-a-time here (it does not batch the prompt through the projections the
way llama.cpp does), which is why pp16 is an order of magnitude apart while
decode is only ~5x. Text gate:

```bash
./scripts/text_gate.sh qwen4        # PASS (answers "Paris")
```

The gate needed a chat-framing fix first: this GGUF's Jinja template uses macros
and a "Reasoning effort is set to X." system turn, and the lightweight renderer
emitted the template SOURCE as the prompt (1069 characters of Jinja), so the
question never reached the model. `formatChat` now builds the Qwen
`<|im_start|>` framing with reasoning effort "off" (empty think block) for
`qwen4exp`, the same treatment `qwen35`/`glm5-next` get. This row is the CPU
path (`TINYCODER_QWEN4_GPU=0`); the GPU path's numbers are in the 2080 Ti page
(pp512 204.5 / tg128 5.1).

The GLM-5.3-Flash row is the `glm5-next` CPU reference path (no CUDA kernels;
101.8 GB does not fit the card). Its text gate passes:

```bash
TEST_BIN=./build-2080/unit_tests/tinycoder_test \
  ./scripts/text_gate.sh "GLM-5.3"        # PASS (answers "Paris")
```

This runs under the same protocol as the table (`TINYCODER_GPU=0
TINYCODER_NUMA=off`, no affinity override). The `glm5-next` load path releases
the calling thread's mask before the first forward: the engine's `ThreadPool`
pins that thread, and OpenMP workers created later inherited the one-CPU mask,
which cost roughly 40x until fixed.

The Nemotron row and both GigaChat rows are the current same-window set,
taken with [`scripts/cpu_ab_bench.sh`](../../scripts/cpu_ab_bench.sh): five
rounds, each one `--reps 1` process of this engine followed by one
`llama-bench -r 3` call on the same file, 36 threads, `TINYCODER_GPU=0
TINYCODER_NUMA=off`. llama.cpp is the CPU-only build `7bc93942`. The table
holds the median of the five; the range over the five was:

| checkpoint | TinyCoder pp16 | TinyCoder tg1 | llama.cpp pp16 | llama.cpp tg1 |
|---|---|---|---|---|
| GigaChat `q6_K` | 52.2-54.2 | 21.55-22.06 | 61.59-64.10 | 17.50-18.38 |
| GigaChat `Q4_K_M` | 61.4-62.2 | 27.87-28.47 | 53.28-84.05 † | 19.44-22.52 |
| Nemotron `Q4_K_M` | 79.3-83.0 | 14.53-14.86 | 106.67-113.72 | 10.26-11.50 |

† One of the five samples was low; an earlier pass over the same file read
87.4-91.1. Either way llama.cpp has the faster pp16 on this row.

The script reads the checkpoint once before the first round with its pages
interleaved over both sockets (`numactl --interleave=all cat`). This engine's
loader maps the file, so the file's page-cache pages are the weights while it
runs, and the loader itself reads them from one thread: left that way, 99.9%
of GigaChat `q6_K` sat on one socket and both engines measured lower
(llama.cpp pp16 45 against 62 with the pages spread). The earlier GigaChat
`q6_K` pair (60.4 / 27.1 against 61.5 / 19.2) did not reproduce for this
engine in any placement of the pages (at most 53.7 / 22.0 with them spread),
while llama.cpp's pp16 did, so both columns are replaced by this set. Both
GigaChat checkpoints pass the text gate from this tree:

```bash
TEST_BIN=./build-cpu/unit_tests/tinycoder_test ./scripts/text_gate.sh gigachat
```

The same three checkpoints at the canonical `pp512` / `tg128` (three
interleaved rounds, otherwise the same script and build; `--n-prompts 512
--n-gen 128`):

| checkpoint | TinyCoder pp512 | TinyCoder tg128 | llama.cpp pp512 | llama.cpp tg128 |
|---|---|---|---|---|
| GigaChat `q6_K` | 63.6 | **19.5** | **126.4** | 17.1 |
| GigaChat `Q4_K_M` | 68.5 | 25.4 | **128.3** | **26.0** |
| Nemotron `Q4_K_M` | 88.6 | 7.9 | **198.1** | **12.0** |

The AVX2 work behind these three rows is documented in
[`docs/specs/2026-12-08-cpu-gigachat-nemotron-avx2.md`](../../docs/specs/2026-12-08-cpu-gigachat-nemotron-avx2.md).
That work is **AVX2 only** (`ENABLE_AVX512=OFF`; the reference E5-2686 v4 has no
AVX-512). A cold run over the NFS mount is slower and is not what the table
records: the script reads the checkpoint into the page cache first, and an earlier
measurement of these rows confirmed it with `/usr/bin/time -v` (**0 file-system
inputs**). **This host is shared and drifts**: an earlier set, taken right after a
119 s test-suite run, read 25.9/15.4 (GigaChat) and 7.2 (Nemotron) while llama.cpp
read 48.78/15.68 and 109.47/11.25. Only a same-window set is published, because a
cross-window comparison would credit one engine with the host's load. The engine's
CPU-only binary (`build-cpu/`) produced its columns, and the text gate runs from
that same tree (`TEST_BIN=./build-cpu/unit_tests/tinycoder_test`): the two GPU kernel
tests are excluded from a `-DENABLE_CUDA=OFF` build, so the CPU suite builds and
gates the CPU path directly.

Measured with batched prefill (prompt projections amortised over the batch;
decode unchanged):

| engine | pp16 (tok/s) | tg1 (tok/s) |
|---|---|---|
| TinyCoder `glm5-next` | **1.03** (15.5 s) | **0.46** (2.16 s) |
| llama.cpp 4663f9c CPU | **2.17** | **0.72** |

The remaining gap is decode: this path still dequantises each weight row and
dots it with a scalar float activation, while llama.cpp uses int8/AVX2.
Batched prefill plus the affinity fix moved `pp16` from 0.0185 to 1.03 (56x). No GPU numbers
exist (no CUDA path).

---|---|---|---|
| TinyCoder `glm5-next` (reference CPU loop) | **0.0185** | **0.0179** | 863,036 ms / 55,799 ms |
| llama.cpp 4663f9c CPU | **2.17** | **0.72** | `llama-bench -p 16 -n 1 -t 36 -ngl 0 -r 1` |

The gap is the implementation, not the math: this run used the single-threaded
reference loop that dequantises each weight row on demand, while llama.cpp uses
its int8/AVX2 kernels. The row matvec has since been made OpenMP-parallel and the GGUF block dots now
use the engine's fused float-activation kernels: the 5-token France run fell
from **4:28 to 1:01** with identical logits, a 4.4x improvement. A full
`pp16`/`tg1` re-measure still did not complete on this host: the 97 GiB
checkpoint is read over NFS and the run became page-cache/IO-bound, so the
numbers above are the pre-parallel reference, not a speedup claim. A meaningful
row needs the checkpoint on local disk and the engine's SIMD/int8 matvec and MoE
paths; until then this is a diagnostic and no GPU numbers exist (no CUDA path).

---

Back to the [README](../../README.md).

### Measurement protocol note

The Nemotron row and both GigaChat rows are a **median of five interleaved rounds**,
this engine and llama.cpp alternating in one window on the same file.  That is the
only comparison this box supports: the model lives on NFS (`10.1.31.4:/data`), and the
same bytes on local NVMe measure up to 30% differently for *both* engines, so
cross-store comparisons and single-shot numbers are meaningless.  The spread of the
five rounds is in the range table above.

An earlier revision of this file carried a 24-thread configuration that made both
decodes appear to beat llama (Nemotron 15.2 against 11.9).  That was an NFS page-cache
artefact: on a byte-identical local copy the same binary gives 8.6 at 24 threads and
9.3 at 36, and llama is flat at ~11.9 either way.  Withdrawn.
