# Benchmarking on H100 / H200 (and H800 / H20 / GH200): GPU Performance (TinyCoder vs llama.cpp / exllamav3)

**Status: no row is published yet; every measurement cell below is intentionally empty.**
No H100 / H200 (and H800 / H20 / GH200) card has been attached to the reference box, so what this file contains is the
template: the row list, the columns, the physics columns and the rules a number must satisfy,
fixed here so that the first session on the card produces a table instead of a debate about what
to measure. A cell may only be filled from a session that satisfies §2 on this card; a figure
from anywhere else is *reported* and goes in a footnote, never in the table.

Per-card benchmark files: this one is the **H100 / H200 (and H800 / H20 / GH200)** (80–141 GB HBM3/HBM3e, sm_90, GH100, **132 SMs (SXM) / 114 (PCIe)**, 3 350 GB/s (H100 SXM), 4 800 GB/s (H200), 228 KB smem/SM (227 KB opt-in per block), 64 warps/SM, `cp.async`, `mma.m16n8k32` int8), the
Hopper — the first generation where the tree's kernels have **never** been run. The reference box is [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md); the other
cards are [the T4](BENCHMARKS-T4.md), [A100](BENCHMARKS-A100.md), [Ampere PCIe cards](BENCHMARKS-AMPERE-PRO.md), [L-series](BENCHMARKS-L40S.md), [B200](BENCHMARKS-B200.md) and [B300](BENCHMARKS-B300.md). A number is only comparable within the file for the card it was
measured on, and a row's baseline column must be measured on the same card in the same session.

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
| [Ornith-1.5-35B-A3B `q8_0`](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) | 36.9 GB | full offload (an 80 GB card holds every row) ¹ | — | — | llama.cpp `-ncmoe 99` | — | — | — | — |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.5 GB | full offload (`TINYCODER_INKLING_GPU=1`) | — | — | llama.cpp, Unsloth branch | — | — | — | — |
| [Qwen3.8-27B EXL3 `1.60bpw`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) | 9.0 GB | full offload | — | — | exllamav3 1.6.6 | — | — | — | — |
| [GigaChat3.1-10B-A1.8B `q6_K`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 8.17 GB | full offload | — | — | llama.cpp CUDA | — | — | — | — |
| [GigaChat3.1-10B-A1.8B `q4_K_M`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) | 6.03 GB | no GPU path on any card (the resident `deepseek2` path needs Q6_K `attn_v_b` and `attn_output`; here `attn_output` is Q4_K), so the engine runs it on the CPU loop | — | — | llama.cpp CUDA | — | — | — | — |
| [NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | 5.8 GB | resident GPU path (gemma4, `TINYCODER_GEMMA4_GPU=1`) | — | — | llama.cpp | — | — | — | — |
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

The last two columns are the reason this file exists. Absolute tok/s says nothing about whether
the kernels are good on this card; the ratio against the card's **roof** does. H100 SXM 3 350 GB/s, H100 PCIe 2 000, H200 4 800, H20 4 000. The 132-SM SXM and the 114-SM PCIe part are different rows.
The session measures the card's delivered memory bandwidth in its own run (the 3090 stand's
nominal-vs-measured gap was 5%, and clocks move it) and the percentages use the measured
number. Decode % = resident weight bytes × tg128 / measured GB/s; prefill % =
2 × params × pp512 / measured TOPS. The int8 ceiling used is 1 979 TOPS (dense, H100 SXM); a row far below it is
normal, because the engine prefills with warp-level `mma.sync` on a base-target cubin.

Two rows need a note on this card:

- **GigaChat3.1-10B-A1.8B (`deepseek2`: MLA attention + 64-expert MoE)** fits every card in
  this file (8.17 GB), so it is a full-offload row, and its MLA forward is the newest code path
  in the table. If its text gate fails on this card, the row stays empty: a fast number from a
  path that cannot answer is the most expensive kind.
- **The same model's `q4_K_M` checkpoint (6.03 GB) has no GPU path in the engine**: its
  `attn_output` is Q4_K and the resident `deepseek2` path accepts Q6_K only, so the engine
  runs it on the CPU loop. That row's TinyCoder cells stay empty on every card until the
  path accepts the checkpoint; a session should not spend time trying to fill them.
- **NVIDIA-Nemotron-3.5-Bolt-E4B (`gemma4`)** is measured on the resident GPU path
  (`TINYCODER_GEMMA4_GPU=1`). Two of its properties matter to a comparison: its per-block
  SWA/full attention pattern makes context length part of the number (the 2080 Ti row's
  `tg128` runs at a 512-token context while llama-bench's `-n 128` runs short — say which in
  the session log), and its prefill is int8-GEMM-bound rather than bandwidth-bound, so the
  "prefill % of int8 roof" column is the meaningful one.


Two properties of this generation matter more than its peak numbers:

1. **Warp-level `mma.sync` is not the fast path on Hopper.** The engine emits base-target
   cubins (`sm_90`, never `sm_90a`), so the warp-group MMA (`wgmma`) that requires `sm_90a` is
   unavailable by design. (TMA is baseline on sm_90, but no kernel here uses it yet.) The int8
   GEMM is the same `mma.m16n8k32` path as on Ampere and is *expected* to run at Ampere-class
   throughput per SM, while the card's published peak assumes warp-group MMA — nobody has
   measured the difference on Hopper, and that comparison is the first thing a session should
   report. A prefill row far below the peak is expected and is **not** a defect to fix in this
   file.
2. **The 228 KB shared memory is 2.3x the 3090's.** Any kernel budget that was tuned to fit
   100 KB/SM now has room; the audit (`arch_check.py`) knows the difference, and a row should
   quote the audit's block/SM column rather than a feeling.

GH200 (96 or 144 GB HBM3e + a Grace CPU over 900 GB/s NVLink-C2C) is the same compute
capability and takes the engine's **unified-memory** branch: `cudaMemGetInfo` reports only the
HBM, and the prefill-twin budget is additionally capped by host RAM/2. Record the `[gpu] arch:`
line, which says `unified memory` when that branch is taken — a GH200 row without it is not
reproducible on an H100.

## 2. What a row must satisfy before it is published

Same rules as the 2080 Ti and 3090 files, plus the H100 / H200 (and H800 / H20 / GH200) build check:

1. **The text gate passes on the same tree and the same checkpoint**: `./scripts/text_gate.sh`.
   A skip is a failure; a row whose shape is not on the `AnswersQuestion` allow-list in
   `unit_tests/ModelTest.cpp` has no gate and cannot be published. Adding a row to this file
   means adding its checkpoint to `scripts/text_gate.sh` in the same change.
2. **The build's arch list is known and contains sm_90.** Record the configure line and
   `cuobjdump --list-elf` the built bench/core. `./scripts/build.sh` appends the visible GPU's
   arch; a card that only JITs another arch's PTX has no native SASS and its row describes the
   JIT. `sm_90` needs the toolkit version in `CMakeLists.txt`'s arch table.
3. **The physics check passes** in both directions: `weight_bytes × tok_s / 1e9` (decode,
   against the measured memory roof) and `2 × params × tok_s / 1e12` (prefill, against the int8
   ceiling). A number above the roof is a bug, not a win. The bench runs the decode check on
   every run and exits 3 above 2x the roof; `--params-b <N>` (bench) or `TC_PARAMS_B=<N>`
   (receipt) turns the prefill check on.
4. **Interleaved, three runs, spread reported**, with the card's clock and memory temperature in
   the session log.
5. **No silent fallback.** `tinycoder_bench` must print `[bench] compute path: GPU`, the
   `[gpu] arch: sm_9.0` line must name the card's SM count and
   policy, and `--gpu` must complete (a dead GPU path exits 2).
6. **The toolkit, driver and any MIG profile are recorded**, and the kernel self-test passed.

A row measured elsewhere is **reported**, never published: it may be tabulated in a footnote
once the card and protocol are known, and it becomes a published row only after a session in
this repository satisfies all six rules on that card.

## 3. Protocol and build recipe

```bash
./scripts/build.sh                          # auto-adds the visible GPU's arch
# or explicitly, for a cross-build:
cmake -B build-90 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="90"
cmake --build build-90 --target tinycoder_core tinycoder_bench -j 20 || exit 1
cuobjdump --list-elf build-90/benchmarks/tinycoder_bench | grep sm_90   # must be > 0
```

Use the `cuobjdump` from the toolkit that built the binary. Benchmark protocol is identical to
the 2080 Ti file: `--n-prompts 512 --n-gen 128 --threads 36`, serial, one process at a time,
three runs, spread reported. `--arch=datacenter` builds `90;100;103;120` in one binary if you
need a portable artifact as well.

The bench now records the card itself. `tinycoder_bench --print-caps` prints one line and
exits — device name, compute capability, SM count, driver, runtime, the architectures this
binary carries, MIG/unified flags, the memory roof and the int8 ceiling (both read from
`include/gpu/GpuCaps.hpp`, so they cannot drift from what the engine dispatches on):

```bash
./build-90/benchmarks/tinycoder_bench --print-caps
# [bench] caps: name="<the card>" cc=<cc> sms=<SMs> driver=<x.y> runtime=<x.y> \
#               arches=<what this binary carries> mig=<0|1> integrated=<0|1> \
#               roof_gbps=<from GpuCaps.hpp, device name first> int8_tops=<same> \
#               policy=<iq-int8,iq2xs-int8,twin-skip,sm86-table>
```

Every real run prints the same facts as a `[bench] device:` / `[bench] policy:` banner and
then checks its own numbers: `[bench] physics: decode implied ... of <roof> ... ok`, and with
`--params-b <N>` `[bench] physics: prefill implied ... of <ceiling> ... ok`. A row more than
2x over the roof exits **3** — the issue-16 signature, a forward that skipped work — so a
scripted session cannot record it as a result.

## 4. Baselines on this card

Each baseline must be built for `sm_90` and run on this card, in the same session:

- **llama.cpp**: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90`, `llama-bench -p 512
  -n 128 -t 36 -r 1` (repeat interleaved with TinyCoder).
- **PrismML fork** (the two Bonsai rows; stock llama.cpp cannot load either packing):
  same build flags, `scripts/bonsai_baseline_bench.sh`.
- **exllamav3 1.6.6** (EXL3 row): `scripts/exl3_baseline_bench.py`, with `max_chunk_size` and
  `Cache(max_num_tokens=...)` equal and a multiple of 256.

## 5. How this table gets filled

One session, scripted end to end by [scripts/gpu_receipt.sh](../../scripts/gpu_receipt.sh):

```bash
./scripts/build.sh
TC_MODELS="/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf <exl3-checkpoint>" \
TC_PARAMS_B=9 \
  scripts/gpu_receipt.sh 90
```

The receipt refuses a binary without an `sm_90` cubin, audits the static kernel budgets
for that architecture, runs the kernel self-test, **all four** parity probes (`exl3_gpu_parity`,
`int8_gemm_parity --seqlen 1,8,64,128`, `gemv_decode_parity`, `int8_gemm_shape_probe`) and the
text gate, benchmarks each gated row three times with `--gpu`, and writes a physics-checked
`RECEIPT.md`. It fails if `TINYCODER_FAKE_CC` is set: a receipt for one card cannot be produced
by a process told it is another.

On a card whose routing has never been measured (every datacenter part at the time of writing),
`TC_POLICY_AB=1` records the `TINYCODER_IQ2XS_INT8=0` vs `=1` arms into `09_policy_ab.txt`.
Those two runs are evidence for changing the policy table in `include/gpu/GpuCaps.hpp`; they are
not published rows.

Fill this table from that receipt, mark `Status: published` only when §2 holds for every row,
and record the commit, toolkit, driver, clocks, MIG profile and measured roofs in the session
log. If a row's text gate fails, its cells stay empty — a fast row that cannot answer a
question is not a result.

## 6. What is known to be untested on this architecture

- The self-test's rebuild advice, the receipt's roof and the audit's limits are all keyed on `sm_90`; there is no per-SKU table, so the card name in the row is the only thing that distinguishes an H100 PCIe (2 000 GB/s) from an SXM (3 350).
- `--arch=datacenter` builds `90;100;103;120` in one binary; a mixed binary is fine, but the receipt checks the cubin for the *card's* arch only.
- Hopper's L2 is 50 MB against the 3090's 6 MB. Decode is DRAM-bound either way, so decode should scale with the roof; a decode row below ~70% of the roof is worth investigating before publishing, and one above it is a bug.

¹ Model residency is a property of the card: on a card that cannot hold the checkpoint the row
runs the hybrid placement (native experts on the CPU, a staged slice on the GPU), the same
placement as the 2080 Ti file's 35B row. Say which one ran in the GPU mode column; a hybrid row's
percentage cells stay blank unless both columns use the same quantisation and residency.


## GLM-5.3-Flash (`glm5-next`) — CPU-only

There is **no GPU row** for this model on this card: the engine has no CUDA
kernels for KDA, the noPE MLA/sparse indexer, mHC or the 288-expert MoE, and the
101.8 GB `UD-IQ2_XXS` checkpoint does not fit in 11-80 GB of VRAM. Adding a
pp512/tg128 cell would describe a path that does not exist.

CPU numbers on the 2x Xeon E5-2686 v4 reference box (`TINYCODER_GPU=0`,
`pp16`/`tg1`): **pp16 1.03 tok/s, tg1 0.46 tok/s** (llama.cpp CPU 2.17 / 0.72).
Method, gate and caveats: [benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md](../cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md).

Nemotron-Cascade-14B-Thinking `Q4_K_M` is listed in the table but was not measured on this card; the measured 22 GB row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md), and the two-card-box row is in [BENCHMARKS-2X-2080TI-NVLINK.md](BENCHMARKS-2X-2080TI-NVLINK.md).
