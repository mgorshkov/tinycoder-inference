# Benchmarking on RTX 3070 (8 GB): GPU Performance (TinyCoder vs llama.cpp)

**Status: one paired row is reported, plus a newer unpaired 1.1.0 update; none
is published yet.** The paired row was measured by the reporter on an RTX 3070
desktop with `--n-prompts 512 --n-gen 128 --threads 16 --gpu` at commit
`dd5f9c1`; it includes a llama.cpp baseline from the same machine. The reporter's
`dd5f9c1` build was warning-free, CTest 1/1 passed and the local text gate
answered "Paris" (exit 0). The reporter then reran the same card on `1.1.0`,
which contains the 2026-12-25 low-budget per-slice expert cache; that update is
the last two rows of the history table below and has no fresh llama baseline in
the same session. The `1.1.0` build had 0 warnings and a PASS text gate, but
CTest was red only on `DFlashKernelTest.TopK16Ties` (an unrelated sm_86 tanhf
difference of about 4.5e-6; the current tree relaxes that unary check to 1e-5).
The `1.1.0` run's `CACHE=4000` hit an OOM in the first per-slice build; the
current tree caps the per-slice fill to keep 1 GiB of free device memory
(2026-12-28), and the card still needs a retest. Neither session recorded the
card's measured memory/int8 roofs, per-run clocks or temperatures, and neither
ran the kernel parity probes, so numbers from this page are *reported*, not
published. The per-slice change and its forced-budget A/B are recorded in
[docs/specs/2026-12-25-qwen4-low-budget-slice-cache.md](../../docs/specs/2026-12-25-qwen4-low-budget-slice-cache.md).
A number from this page may be quoted as *reported* with those gaps named.

Per-card benchmark files: this one is the **RTX 3070 (8 GB)** (7858 MiB reported
by `cudaMemGetInfo`, sm_86, 46 SMs, GA104). The reference box is
[BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md); the 24 GB sm_86 card is
[BENCHMARKS-3090.md](BENCHMARKS-3090.md); the other 8 GB page is
[BENCHMARKS-5060.md](BENCHMARKS-5060.md). A number is only comparable within the
file for the card it was measured on, and a row's baseline column must be
measured on the same card in the same session.

The first Qwen4-35B-A3B result for this box was filed under the 5060 page by
mistake. That row has been moved here; the 5060 page keeps only the measurements
from its own sm_120 session. The 3070's 8 GB `cudaMemGetInfo` total is also the
reason the adaptive Qwen4 cache band starts at 7680 MiB and selects **3072 MiB**
there, not 4096 MiB.

## 1. GPU comparison (TinyCoder vs llama.cpp)

Columns follow the 2080 Ti / 3090 files: `tinycoder_bench --n-prompts 512
--n-gen 128` (**pp512 / tg128**), serial, no other tenant on the GPU. Values are
tok/s; the `±` is the spread the reporter quoted (half the difference between the
fastest and slowest run of five `--reps`). Bold marks the faster engine for that
metric.

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | hybrid streamed: layer-major batched prefill (device front, GDN recurrence and experts); decode with dense groups (`gemvMulti`) and a resident expert-slice cache, adaptive 3072 MiB budget (eager layers at this budget) | 418.7 | 10.39 ± 0.39 | llama.cpp `-fitt 512` | **685.69 ± 29.15** | **41.07 ± 0.31** |
| [Muse-Glimmer-1.5-30B `INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) | 15.7 GB | — | — | — | llama.cpp | — | — |
| [NVIDIA-Nemotron-Labs Dory2.0-4B `Q4_K_M`](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) | 2.73 GB | resident GPU path (dory2) | — | — | llama.cpp | — | — |
| [NVIDIA Nemotron-Cascade-14B-Thinking `Q4_K_M`](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking) | 9.00 GB | resident GPU path (qwen3 dense) | — | — | llama.cpp | — | — |

Muse-Glimmer-1.5-30B `INT4-Q4_K` is listed in this table but was not measured on this card: the only sm_75 card available was a 22 GB RTX 2080 Ti, whose measured row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md). The measured 22 GB row uses 49/52 fp16 Q+gate twins (20,728 MiB residency); the checkpoint is covered by `scripts/text_gate.sh muse`. The text engine is single-card; the DFlash-2 drafter is implemented on two cards but is a measured decode regression (see the DFlash row in BENCHMARKS-2080TI.md); the vision encoder, the 1M context and the multi-card split are not implemented (the granted window is the 2048-token local window).

`n/r` = not run on this card. Only the Qwen4 row was measured in this session;
no other row has a 3070 result yet. The 3070's measured memory and int8 roofs are
also not available from this session, so the two roof-percentage columns are
omitted rather than filled with nominal figures.

The reporter's TinyCoder runs were `--n-prompts 512 --n-gen 128 --threads 16
--gpu` with five repetitions. The `dd5f9c1` cache settings were:

| Cache setting | pp512 | tg128 | Resident | Result |
|---|---|---|---|---|
| adaptive default (`3072 MiB` on 7858 MiB total) | 418.7 | 10.39 ± 0.39 | 6 106 MiB | exit 0 |
| `TINYCODER_QWEN4_GPU_CACHE_MB=4000` | 411.3 | 9.35 ± 2.73 | 7 092 MiB | exit 0; decode slower and noisier (8.4, 14.2, 8.4, 7.7, 8.0) |
| `TINYCODER_QWEN4_GPU_CACHE_MB=7168` | — | — | — | warning, `cudaMalloc(w): out of memory`, `forward refused`, exit 1 (clean refusal, no SIGSEGV) |

The adaptive log was `[qwen4] Cache budget: 3072 MiB (adaptive; total 7858 MiB,
free 5124 MiB)`, and the run printed once: `token CUDA graph disabled: layer 2
expert slices are not all resident under the cache budget; using eager layers`.
The remaining diagnostics were the known harmless `[int8] fallback: rows is not a
multiple of the 128-row tile (type=8 k=2048 n=64 m=512)` line and ten
`hostKvSlot(...) with no host K/V` lines. The unknown-model-name warning was gone;
the build had 0 warnings and 0 errors.

### History on this card

| Tree | Cache | pp512 | tg128 |
|---|---|---|---|
| `45b7d76` | `4000` | 353.8 | 9.66 |
| `2fe56f1` | adaptive 3072 | 411.3 | 9.34 |
| `dd5f9c1` | adaptive 3072 | **418.7** | **10.39** |
| `1.1.0` | adaptive 3072, per-slice | 625–630 (first run 564) | 15.68 / 17.84 / 15.99 |
| `1.1.0` | `CACHE=3072`, `FULL_EXPS=1` (whole-expert path) | 623.4 | 10.61 ± 0.10 |

So on the same reporting sequence the adaptive 3072 MiB default improved
prefill by 18% and decode by 7.6% over `45b7d76`, and 4000 MiB remained noisier
and slower on decode than the adaptive default. The `dd5f9c1` tree disabled Qwen4
speculation; the older `45b7d76` 9.66 decode is the pre-disable row and is kept
only for the reporter's comparison.

On `1.1.0` the default per-slice path measured 625–630 pp512 (first run 564) and
tg128 15.68 / 17.84 / 15.99 (mean 16.50; half-range 1.08 from the three runs),
against the same tree's
`FULL_EXPS=1` whole-expert path at 623.4 / 10.61 ± 0.10: decode ×1.6 with
prefill flat. The text gate and `scripts/qwen4_low_budget_cache_gate.sh` both
passed; `CACHE=7168` still refused cleanly with exit 1. `CACHE=4000` failed
with `fused moe decode unavailable: launch: out of memory` (exit 1) before the
headroom cap; the current tree stops adding per-slice entries once free device
memory would fall below 1 GiB. The `1.1.0` run had no new llama.cpp baseline, so
the table keeps the `dd5f9c1` paired baseline as the comparison for the card.

### Thread count

The reporter found that **16 threads (physical cores) work better than 32 threads
(logical cores)** on their 16C/32T Ryzen 9 5950X, so every row above uses
`--threads 16`. The measured effect across the reported trees was:

| Version / mode | Threads | pp512 | tg128 |
|---|---|---|---|
| `1.0.12` | 32 | 74.9 | 8.66 ± 0.32 |
| `1.0.12` | 16 | **75.0** ± 0.0 | **9.97** ± 0.01 |
| `main 45b7d76` `CACHE=4000` | 32 | 350.8 | 8.52 ± 0.26 |
| `main 45b7d76` `CACHE=4000` | 16 | **353.8** ± 0.0 | **9.66** ± 0.02 |

For a 51-token generation test the reporter measured 9.44 s at 32 threads against
4.662 s at 16 threads (10.94 tok/s). This is the same reporting sequence that
shows a **4.7x prefill improvement** (75.0 -> 353.8) from `1.0.12` to
`45b7d76` with decode essentially unchanged (9.97 -> 9.66).

`tinycoder_bench` still defaults to the logical CPU count via
`recommendedThreadCount()` (32 on this CPU); the canonical protocol passes the
physical-core count explicitly. On a 16C/32T host, `--threads 16` is the correct
argument. `tiny_logits_probe` has no `--threads` flag and takes
`TINYCODER_THREADS=16` instead.

## 2. Baselines on this card

The llama.cpp baseline is from the same box and session, `llama-b13263`, build
`0c3b20525`:

```bash
./llama-bench -m $M1 -p 512 -n 128 -r 5 -fitt 512 -t 16
./llama-bench -m $M1 -p 512 -n 128 -r 5 -fitt 512 -t 16 \
  -fa on -ctk q8_0 -ctv q8_0
```

| llama.cpp mode | pp512 | tg128 |
|---|---|---|
| `-fitt 512` (baseline paired with the TinyCoder row) | **685.69 ± 29.15** | **41.07 ± 0.31** |
| `-fitt 512 -fa on -ctk q8_0 -ctv q8_0` | 713.39 ± 15.96 | 40.90 ± 1.31 |

The TinyCoder row uses the plain `-fitt 512` baseline; the flash-attention/Q8 KV
variant is recorded for reference because its decode is effectively unchanged
(40.90 vs 41.07) while its prefill is about 4% higher.

## 3. What a row must satisfy before it is published

The rules are those of the [3090 page](BENCHMARKS-3090.md) §2, with sm_86 in
place of the 3090's architecture rule: the text gate passes on the same tree and
checkpoint; the binary carries native sm_86 SASS; the physics check passes against
the card's *measured* memory and int8 roofs; three runs with the spread, SM clock
and temperature recorded; and no silent fallback. This page has a reported row
only: the reporter's package carries the row, the text-gate result and the build
result, but no measured roofs, clocks, temperatures or parity-probe logs.

Adding a published row also means adding the checkpoint to `scripts/text_gate.sh`
and its shape to the `AnswersQuestion` allow-list in `unit_tests/ModelTest.cpp`
in the same change. Qwen4-35B-A3B is already on that allow-list and in the text
gate.

## 4. Protocol and build recipe

```bash
./scripts/build.sh
./scripts/text_gate.sh "$M1"
TINYCODER_QWEN4_GPU_CACHE_MB=4000 \
  ./build/benchmarks/tinycoder_bench --model "$M1" \
    --n-prompts 512 --n-gen 128 --threads 16 --gpu
TINYCODER_QWEN4_GPU_CACHE_MB=7168 \
  ./build/benchmarks/tinycoder_bench --model "$M1" \
    --n-prompts 512 --n-gen 128 --threads 16 --gpu
```

The canonical benchmark arguments are `--n-prompts 512 --n-gen 128 --threads 16
--gpu` on this box: **16 threads, not 36**, because the reporter's Ryzen 9 5950X
has 16 physical cores (32 logical). The test script that walks the reporter's
four checks is `scripts/qwen4_3070_test.sh`; it expects adaptive 3072 MiB,
`CACHE=7168` to refuse cleanly with exit 1, and the local text gate to answer
"Paris".

## 5. Hardware and session

| | |
|---|---|
| Device | NVIDIA GeForce RTX 3070 desktop, 8 GB, sm_86, 46 SMs |
| Reported VRAM | `cudaMemGetInfo` total 8 240 627 712 B = 7 858 MiB (7.675 GiB) |
| Host CPU | AMD Ryzen 9 5950X, 16C/32T; `--threads 16` |
| Driver | 620.73.04 (driver CUDA 13.5, runtime 13.1) |
| Toolkit | CUDA 13.1 (`nvcc` 13.1.115) |
| Engine tree | `dd5f9c1` (`1.0.14-5-gdd5f9c1`) for the paired row; `1.1.0` for the reported update |
| Model | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` |
| Checks | `dd5f9c1`: build 0 warnings/errors, CTest 1/1, text gate PASS. `1.1.0`: build 0 warnings, CTest red only on `DFlashKernelTest.TopK16Ties` (fixed in the current tree), text gate PASS |

Back to the [README](../../README.md).

Nemotron-Cascade-14B-Thinking `Q4_K_M` is listed in the table but was not measured on this card; the measured 22 GB row is in [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md), and the two-card-box row is in [BENCHMARKS-2X-2080TI-NVLINK.md](BENCHMARKS-2X-2080TI-NVLINK.md).
