# Benchmarking on RTX 5060 (8 GB): GPU Performance (TinyCoder)

**Status: five rows are reported; none is published yet.** Three rows are full-offload
and pass their text gate, their kernel parity probes and the physics check with clocks
recorded (2026-12-13 session). The fourth (Ternary-Bonsai) is a hybrid row whose decode
path no probe compares against a reference. The fifth (Qwen4-35B-A3B) is user-reported
from a 5060 owner's benchmarks with thread optimization (16 threads, not 32) and includes
a llama.cpp baseline (687 / 38.3 tok/s) from the same machine. One unit test of the suite
fails on this card. A number from this page may be quoted as *reported* with those gaps named.

Per-card benchmark files: this one is the **RTX 5060 (8 GB)** (8151 MiB, sm_120,
26 SMs, GB206). The reference box is [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md);
the other Blackwell card is [BENCHMARKS-5090.md](BENCHMARKS-5090.md). A number is
only comparable within the file for the card it was measured on.

## 1. GPU comparison (TinyCoder vs llama.cpp / exllamav3)

Columns follow the other files: `tinycoder_bench --n-prompts 512 --n-gen 128`
(**pp512 / tg128**), serial, no other process on the GPU. Values are tok/s, the mean
of three runs, and `±` is half the difference between the fastest and the slowest
run. The baseline columns are `n/r`: llama.cpp, the PrismML fork and exllamav3 were
not installed on this machine.

| Model | File size | GPU mode TinyCoder | TinyCoder pp512 | TinyCoder tg128 | Baseline engine | Baseline pp512 | Baseline tg128 | decode % of measured memory roof | prefill % of int8 roof |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen2.5-Coder-1.5B `q2_k`](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) | 0.75 GB | full offload (28 of 28 layers) | 8,241.9 ± 5.9 | 206.69 ± 0.33 | llama.cpp | n/r | n/r | 48.3 % | — |
| [Qwen2.5-Coder-1.5B `iq3_xxs`](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) | 0.67 GB | full offload (28 of 28 layers) | 8,104.6 ± 19.2 | 228.28 ± 0.43 | llama.cpp | n/r | n/r | 47.4 % | — |
| [Qwen2.5-Coder-7B `iq2_s`](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) | 2.60 GB | full offload (28 of 28 layers) | 1,394.7 ± 4.2 | 78.07 ± 0.06 | llama.cpp | n/r | n/r | 62.9 % | — |
| [Ternary-Bonsai-2-27B `pq2_0` (Prism)](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) | 7.21 GB | hybrid: 58 of 64 layers on the GPU, 6 layers and the LM head on the CPU ¹ | 4.9 ± 0.6 | 2.45 ± 0.14 | PrismML llama.cpp (fork) | n/r | n/r | — ¹ | — ¹ |
| Qwen2.5-0.5B-Instruct `q2_k` (local file `Qwen2.5-0.5B-Instruct-Q2_K.gguf`) | 0.34 GB | full offload (24 of 24 layers) | — ² | — ² | llama.cpp | n/r | n/r | — | — |
| [Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | 29.8 GB | hybrid streamed: layer-major batched prefill (device front, GDN recurrence and experts); decode with dense groups (`gemvMulti`) and a resident expert-slice cache | 353.8 ± 0.0 ⁵ | 9.66 ± 0.02 ⁵ | llama.cpp | **687** | **38.3** | — | — |
| [Inkling-2-Mini `iq2_xxs`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) | 8.49 GB | does not fit ³ | — | — | llama.cpp, Unsloth branch | n/r | n/r | — | — |
| Qwen3.8-27B `iq1_m` (local file `Qwen3.8-27B-UD-IQ1_M.gguf`) | 6.73 GB | refused by the engine ⁴ | — | — | llama.cpp | n/r | n/r | — | — |

`n/r` = not run on this card. Bold marks the faster engine for each metric. The Qwen4-35B-A3B row has a llama.cpp baseline (687 / 38.3 tok/s) from the same user's machine; the other rows have no baseline measured on this card.

¹ **The Bonsai row is a split configuration, not a full-offload one.** The engine
reports `auto-ngl: offloading 58 of 64 layers (~7.4 GB free ... LM head on CPU)`,
disables the fp16 prefill twins, and keeps the key/value cache for layers 58 to 63 on
the host. The 7.21 GB file does not fit next to the 512-token context in 8151 MiB. The
row is bound by the six CPU layers and the CPU LM head running on 16 threads: the card
averaged about 815 MHz over a run, never drew more than 46 W, and reached 65 °C. The
decode percentage is left out because a hybrid row's throughput is not a fraction of
the card's bandwidth. The same checkpoint is a full-offload row on the 11 GB reference
card (54.30 tok/s decode there).

² **Qwen2.5-0.5B is measured but held back.** Its text gate passes (it answers
"Paris") and three runs gave pp512 16,601.7 ± 133.0 and tg128 247.97 ± 0.86, but its
int8 prefill GEMM check fails at 128 tokens in the kernel parity probe
(`int8_gemm_parity --seqlen 1,8,64,128`: relative error 19.1 against a 0.002 tolerance,
while the same shape passes at 8 and at 64 tokens and passes at 128 tokens when that is
the only size requested). The cause is not known. Until it is found, these numbers
describe a prefill path that fails its own parity check.

³ Inkling-2-Mini `iq2_xxs` is 8.49 GB. With the GPU path requested, the engine
reports `[inkling] GPU forward fallback: cudaStreamCreate failed: out of memory` and
runs on the CPU. There is no GPU result for it on this card. The 13.6 GB `q3_k_xl`
file of the same model was not run at all.

⁴ Qwen3.8-27B `UD-IQ1_M` fits in 8 GB, but the engine refuses `--gpu` for it:
"GPU offload unsupported: layer 0 uses quant type 19 not implemented by GPU kernels".
Type 19 is `IQ1_S`, the checkpoint's main weight type. This is an engine limitation on
every card, not a property of this one.

⁵ **Qwen4-35B-A3B row is user-reported, not measured in this session.** The numbers
above (pp512 353.8 ± 0.0, tg128 9.66 ± 0.02) come from a 5060 user's benchmarks with
`main 45b7d76 CACHE=4000` using `--threads 16`. The user discovered that **16 threads
(physical cores) work better than 32 threads (logical cores)** on their 16C/32T CPU:

| Version / mode | Threads | pp512 | tg128 |
|---|---|---|---|
| 1.0.12 | 32 | 74.9 | 8.66 ± 0.32 |
| 1.0.12 | 16 | **75.0** ± 0.0 | **9.97** ± 0.01 |
| main 45b7d76 CACHE=4000 | 32 | 350.8 | 8.52 ± 0.26 |
| main 45b7d76 CACHE=4000 | 16 | **353.8** ± 0.0 | **9.66** ± 0.02 |

Decode improved from 9.44 s (32 threads) to 4.662 s (16 threads) for a 51-token
generation test (10.94 tok/s). The user's llama.cpp baseline for comparison: `llama-bench
-fitt 512` gives 687 / 38.3 tok/s on the same machine.

**Key insight**: `tinycoder_bench` defaults to logical CPU count via
`recommendedThreadCount()` (32 on 16C/32T), but the canonical protocol uses physical
cores. For this 16C/32T CPU, `--threads 16` is correct. The `tiny_logits_probe` tool
has no `--threads` flag, only env `TINYCODER_THREADS=16`.

This row demonstrates a **4.7× prefill improvement** (75.0 → 353.8) between versions
1.0.12 and main, with decode essentially unchanged (9.97 → 9.66, ~−3%).

### What the three full-offload rows show

- **Decode uses at most 63 % of the bandwidth the card delivers.** The percentages in
  the table divide the file size times tg128 by the measured memory roof (322 GB/s,
  see §2), which is an upper bound on the bytes a dense model touches per token.
- **The 7B row ran at the card's power cap.** Power reached 64-65 W in all three runs
  (the cap `nvidia-smi` reports is 65 W), at up to 54 °C.
- **The 1.5B rows ran at up to 67 W and 53 °C**, with the SM clock peaking between
  2,025 and 2,325 MHz. The card's maximum SM clock is 3,090 MHz.

A second set of three runs per model, taken from `scripts/gpu_receipt.sh` without
clock sampling, agrees with the table to within 1.5 %: tg128 203.6 / 227.1 / 77.9 and
pp512 8,125.8 / 8,046.2 / 1,401.1 for the 1.5B `q2_k`, the 1.5B `iq3_xxs` and the 7B.

## 2. The card as measured

| | |
|---|---|
| Device | NVIDIA GeForce RTX 5060, 8151 MiB, sm_120, 26 SMs |
| Driver | 595.112.07 (driver CUDA 13.2); runtime 13.1 |
| Toolkit | CUDA 13.1 (`nvcc` V13.1.115) |
| Memory roof, measured | **322.5 GB/s** (321.2 to 323.1 over five runs) |
| int8 tensor roof, measured | **33.27 TFLOPS** (`mma.sync.m8n8k16.s8`, register-only operands) |
| Host | Intel Core Ultra 9 285H (16 threads), 30 GB RAM, Ubuntu 26.04 |
| Engine tree | commit `d79ef6d`, `ENABLE_AVX2=ON`, `ENABLE_AVX512=OFF` |
| Native code | the binary carries sm_120 SASS, alongside sm_75, sm_80 and sm_86 |

Two things about this card's roofs are easy to get wrong:

- **The roof the engine prints for this card is not its bandwidth.** `tinycoder_bench`
  reports `roof 1792 GB/s`, the figure for the fastest sm_120 product, because the
  name table in `include/gpu/GpuCaps.hpp` has no entry for this GPU. The receipt was
  therefore run with `TC_ROOF_GBPS=322`.
- **The engine has no int8 ceiling for sm_120** (`int8 ceiling 0 TOPS`), so the
  bench's own prefill check is skipped on this card. That is why the prefill column
  is empty.

How the two roofs were measured (both tools build and run as shown):

```bash
export PATH=/usr/local/cuda/bin:$PATH
nvcc -arch=sm_120 -O3 -o /tmp/mem_bw_peak tools/mem_bw_peak.cu && /tmp/mem_bw_peak 1024
nvcc -arch=sm_120 -O3 -o /tmp/int8_mma_peak tools/int8_mma_peak.cu && /tmp/int8_mma_peak
```

`mem_bw_peak` copies 1 GiB from device memory to device memory and counts the bytes
read and the bytes written; a copy is an upper bound for any kernel that also
computes. `int8_mma_peak`'s "MAC/clk/SM" figure assumes a 1965 MHz clock and is not
valid on this card; only its TFLOPS figure is used.

As a hand check, the implied prefill rate `2 × params × pp512` is 25.4, 25.0 and
21.3 TFLOPS for the two 1.5B rows and the 7B row, below the measured 33.27. The
parameter counts in that sum (1.54B and 7.62B) are the published model sizes, not a
figure this repository records.

## 3. What was checked, and what it found

- **Build:** warning-free (0 warnings, 0 errors in the build log).
- **Kernel self-test:** `[bench] compute path: GPU`, with the sm_120 image present.
- **Static kernel budgets** (`scripts/arch_check.py --arch 120`): all audited
  kernels match their budgets.
- **Text gate:** PASS on all four measured checkpoints (each answers "Paris").
- **Kernel parity probes** (`exl3_gpu_parity`, `int8_gemm_parity --seqlen 1,8,64,128`,
  `gemv_decode_parity`): 0 FAIL lines across the receipt's probe logs for the three
  full-offload rows. The int8 shape-contract probe (`int8_gemm_shape_probe`) needs a
  Q6_K tensor that none of those three files carries; run on another local
  checkpoint it reported 9 verified, 0 failed.
- **Bonsai's decode path is unchecked.** `gemv_decode_parity` refuses the `PQ2_0`
  type by design, so on this checkpoint it verified 0 shapes. Its int8 prefill GEMM
  was checked (24 verified, 0 outside tolerance).
- **Compute path:** every one of the 12 runs printed `[bench] compute path: GPU`. No
  fallback line appears in the receipt's nine logs for the full-offload rows or in
  the saved log of the last run of each model.
- **Unit test suite: 132 passed, 1 failed.** `Gemma4GpuTest.GeluMulMatchesCpu` fails
  with a maximum difference of 2.74e-5 against a tolerance of 1e-5, identically on
  every run (4 of 4). The test compares the CUDA `kG4GeluMul` kernel with a CPU
  reference. None of the measured rows uses the gemma4 path, and whether the test
  also fails on other cards was not checked. The cause was not found and the test
  was left as it is.

  The suite also prints `*** BATCH AND SEQUENTIAL DIFFER! ***` (maxDiff 0.274). That
  line comes from `ModelTest.CompareBatchVsSequentialPrefill`, which reports OK: the
  top-1 token is the same on both paths.

## 4. What a row must satisfy before it is published

The rules are those of the [5090 page](BENCHMARKS-5090.md) and the
[4090 page](BENCHMARKS-4090.md), with sm_120 in place of their architecture: the text
gate passes on the same tree and checkpoint; the binary carries native sm_120 SASS;
the physics check passes against the *measured* roofs; three runs with the spread,
the SM clock and the temperature recorded; `[bench] compute path: GPU` and no
fallback; the toolkit and driver recorded and the kernel self-test passed.

For this page, publication additionally needs what this session did not have:

1. **The unit test suite reports 0 failed** on this card. It reports 1 today (§3).
2. **A baseline engine measured on this card in the same session**, for each row's
   baseline column: llama.cpp built for sm_120, the PrismML fork for the two Bonsai
   packings, exllamav3 1.6.6 for an EXL3 row.
3. **A decode-path reference check for the Bonsai row**, or a stated reason that
   none is needed.

A row measured with a different thread count than the reference protocol must say so;
see §5.

## 5. Protocol and build recipe

```bash
export PATH=/usr/local/cuda/bin:$PATH
TINYCODER_BUILD_DIR=build-5060 TINYCODER_JOBS=12 ./scripts/build.sh --no-avx512
cuobjdump --list-elf build-5060/benchmarks/tinycoder_bench | grep -oE 'sm_[0-9]+' | sort -u
#   sm_120 must be in that list

TC_BUILD=build-5060 TC_THREADS=16 TC_ROOF_GBPS=322 \
  TC_MODELS="<checkpoint> ..." scripts/gpu_receipt.sh 120 /tmp/tc-receipt-5060

TC_BUILD=build-5060 TC_THREADS=16 \
  scripts/bench_with_clocks.sh <model.gguf> <outdir>     # once per run, three times
```

The benchmark arguments are the reference protocol (`--n-prompts 512 --n-gen 128
--reps 1 --gpu`) with one difference: **16 threads, not 36.** This machine has 16
logical CPUs, so 36 threads cannot be used; 16 is every CPU it has. A row on this
page is therefore not comparable row-for-row with a 36-thread row on another page.

`scripts/bench_with_clocks.sh` runs the bench unchanged and samples `nvidia-smi` once
a second while it runs. Its per-run mean clock includes the load phase, when the
card is nearly idle; the maximum is the clock the kernels ran at. Neither the bench
nor `scripts/gpu_receipt.sh` records clocks by themselves.

The receipt stops with exit status 1 when any probe fails, so Ternary-Bonsai has to
be benched separately from it (see its note above), and `TC_PARAMS_B` cannot be used
here because the engine has no int8 ceiling for sm_120.

## 6. Baselines on this card

None has been measured. To fill the baseline columns, build each engine for sm_120
and run it in the same session as the TinyCoder rows:

- **llama.cpp**: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`, `llama-bench -p 512
  -n 128 -t 16 -r 1`, interleaved with the TinyCoder runs.
- **PrismML fork** for the Bonsai row: same build flags,
  `scripts/bonsai_baseline_bench.sh`.
- **exllamav3 1.6.6** for an EXL3 row: `scripts/exl3_baseline_bench.py`.

Back to the [README](../../README.md).
