# GPU benchmark pages

One file per card or card family, because a number is only comparable within the file
for the card it was measured on: the compute capability, the SM count and the memory
roof all move the result, and two cards that share a compute capability can differ by
2.9x in bandwidth. Each page fixes its row list, its columns and the six rules a number
must satisfy before it is published; the measurement cells stay empty until a session on
that card runs `scripts/gpu_receipt.sh`.

| Card / family | Compute capability | Page | Status |
|---|---|---|---|
| RTX 2080 Ti (the reference box) | sm_75 | [BENCHMARKS-2080TI.md](BENCHMARKS-2080TI.md) | **published** — 14 rows |
| 2 x RTX 2080 Ti (NVLink, 22 GB each) | sm_75 | [BENCHMARKS-2X-2080TI-NVLINK.md](BENCHMARKS-2X-2080TI-NVLINK.md) | **published** — 16 rows (all models; Qwen4 two-card, others card 0) |
| T4 | sm_75 | [BENCHMARKS-T4.md](BENCHMARKS-T4.md) | template, no card run yet |
| RTX 3090 | sm_86 | [BENCHMARKS-3090.md](BENCHMARKS-3090.md) | **published** — 14 rows |
| RTX 3070 (8 GB) | sm_86 | [BENCHMARKS-3070.md](BENCHMARKS-3070.md) | one reported Qwen4 row, not published; llama.cpp baseline from the same reporter |
| A10 / A10G / A16 / A2 / A40 | sm_86 | [BENCHMARKS-AMPERE-PRO.md](BENCHMARKS-AMPERE-PRO.md) | template, no card run yet |
| RTX 4090 | sm_89 | [BENCHMARKS-4090.md](BENCHMARKS-4090.md) | template, no card run yet |
| L40S / L40 / L20 / L4 | sm_89 | [BENCHMARKS-L40S.md](BENCHMARKS-L40S.md) | template, no card run yet |
| RTX 5090 | sm_120 | [BENCHMARKS-5090.md](BENCHMARKS-5090.md) | two reported rows, not published |
| RTX 5060 (8 GB) | sm_120 | [BENCHMARKS-5060.md](BENCHMARKS-5060.md) | four reported rows, not published; no baseline measured |
| A100 / A800 / A30 | sm_80 | [BENCHMARKS-A100.md](BENCHMARKS-A100.md) | template, no card run yet |
| H100 / H200 / H800 / H20 / GH200 | sm_90 | [BENCHMARKS-H100.md](BENCHMARKS-H100.md) | template, no card run yet |
| B100 / B200 / GB200 | sm_100 | [BENCHMARKS-B200.md](BENCHMARKS-B200.md) | template, no card run yet |
| B300 / GB300 | sm_103 | [BENCHMARKS-B300.md](BENCHMARKS-B300.md) | template, no card run yet |
| RTX PRO 6000 Blackwell / "B40" | sm_120 | — (sm_120 rules are in the 5090 page) | build supported, no page yet |
| Rubin | sm_107 | — | build-ready, needs CUDA >= 13.4 |
| V100 (sm_70), P100/P40/P4/P6 (sm_60/61) | — | — | **not supported**: see the README's GPU table |

### Models with no GPU row

GLM-5.3-Flash (`glm5-next`, 320B-A18B, 101.8 GB IQ2_XXS) has **no row on these
pages**. It is a CPU-only path today: the engine has no CUDA kernels for KDA,
the noPE MLA/sparse indexer, mHC or the 288-expert MoE, and 101.8 GB of weights
do not fit any card listed above. Its CPU figures belong in
[benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md](../cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md)
and will be added there only after `scripts/glm5_gate.sh` passes and the
`pp16`/`tg1` protocol has actually been run; no cell here is a placeholder for
an unmeasured model.

## Filling a template

```bash
./scripts/build.sh                 # native SASS for the card you are on
TC_MODELS="/path/to.gguf /path/to/exl3-checkpoint" TC_PARAMS_B=<params in billions> \
  scripts/gpu_receipt.sh <arch>
```

`tinycoder_bench --print-caps` answers "which card is this binary running on" in one line —
device, compute capability, SMs, driver, runtime, the architectures it carries, MIG/unified
flags, the memory roof and the int8 ceiling — and every real run repeats those facts in a
`[bench] device:` / `[bench] policy:` banner and checks its own numbers against them
(`[bench] physics: ... ok`). A decode row more than 2x above the card's roof exits **3**: that
is the signature of a forward that skipped work, and a scripted session cannot record it as a
result. When no published dense-INT8 figure exists for the card, `int8_tops` is `0`, the human
banner says `int8 ceiling unknown`, and the bench/receipt skip the prefill TFLOPS comparison
rather than guessing.

The receipt refuses a binary without that architecture's cubin, audits the static kernel
budgets, runs the kernel self-test, all four parity probes and the text gate, benches each
gated row three times, and checks both physics ceilings (it takes the roof and the ceiling from
`--print-caps`, so there is one table, not two). A row goes into a page only when
every rule in that page's §2 holds; a figure from anywhere else is *reported*, never
published.

Adding a row means adding its checkpoint to `scripts/text_gate.sh` **and** its shape to the
`AnswersQuestion` allow-list in `unit_tests/ModelTest.cpp` in the same change: a row without
a gate is a number nobody re-checks.
