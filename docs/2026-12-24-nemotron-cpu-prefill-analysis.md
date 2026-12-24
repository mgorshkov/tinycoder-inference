# 2026-12-24 — Nemotron CPU prefill: what the reporter measured vs what this box measures

## What the reporter (Vladimir) measured

Environment: **Intel Core i9-9900K**, 8 virtual processors, AVX2, no AVX-512, no GPU,
~19.5 GB RAM. TinyCoder `main dd5f9c1`, which **does contain** the long-prompt commits
`9e56222` and `5506590` (the report took main rather than tag 1.0.14, `6b47976`, because
the tag lacks them), `-DENABLE_CUDA=OFF`, `TINYCODER_GPU=0`, `TINYCODER_NUMA=off`,
8 threads. llama.cpp `master d106dbe`, `GGML_NATIVE=ON`, 8 threads.

| Model | Metric | TinyCoder | llama.cpp |
|---|---|---|---|
| GigaChat3.1 `q4_K_M` | pp512 | 78.9 | 67.6 |
| GigaChat3.1 `q4_K_M` | tg128 | 17.0 | 23.6 |
| GigaChat3.1 `q6_K` | pp512 | 71.7 | 76.5 |
| GigaChat3.1 `q6_K` | tg128 | 13.6 | 19.4 |
| Nemotron-3.5-Bolt-E4B `Q4_K_M` | pp512 | 39.3 | 73.5 |
| Nemotron-3.5-Bolt-E4B `Q4_K_M` | tg128 (default, speculative) | 14.1 | 7.8 |
| Nemotron-3.5-Bolt-E4B `Q4_K_M` | tg128 (`TINYCODER_SPEC=0`) | 6.3 | 7.8 |

Every row above is **his machine**, not this box. The Nemotron pp512 gap he reports
(39.3 against 73.5) is on the i9-9900K.

### The anomaly is a llama.cpp scaling step, not a uniform slowness

Divide his pp512 numbers by this box's published ones (same checkpoints, same protocol):

| checkpoint | TinyCoder {his, box} | llama.cpp {his, box} |
|---|---|---|
| GigaChat3.1 `q4_K_M` pp512 | 78.9 / 54.0 = **1.46×** | 67.6 / 43.88 = **1.54×** |
| Nemotron `Q4_K_M` pp512 | 39.3 / 26.9 = **1.46×** | 73.5 / 25.15 = **2.92×** |

TinyCoder scales 1.46× on both checkpoints, and llama.cpp scales 1.54× on GigaChat —
the two engines agree there. Only **llama.cpp's Nemotron prefill** grows 2.92×, which is
what opens the gap. So the question is what llama.cpp does differently on gemma4 prefill
on that machine (thread count it chose, AVX2 kernel, batch size), not a general
slowdown of this engine on his CPU.

## What this box measures

This box is the **i7-4790K reference machine** in
[`benchmarks/cpu/BENCHMARKS-I7-4790K.md`](../benchmarks/cpu/BENCHMARKS-I7-4790K.md):
4 cores / 8 logical CPUs, AVX2 + FMA + F16C, no AVX-512, no AMX, no GPU, single NUMA
node. The CPU is not pinned at maximum clock (`schedutil` governor; `lscpu` reported
44 % of max at measurement time), so absolute numbers carry the spread noted below.

Canonical CPU command (the protocol the published i7 row was taken with):

```bash
TINYCODER_MODEL_PATH=/data/models/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
TINYCODER_GPU=0 TINYCODER_NUMA=off ./build-cpu/benchmarks/tinycoder_bench \
  --n-prompts 512 --n-gen 128 --reps 1
```

Three runs on the current tree (no source change), `TINYCODER_NUMA=off`, pool 8 threads:

| run | pp512 (warm) | tg128 (warm) |
|---|---|---|
| 1 | 27.70 | 11.07 |
| 2 | 26.86 | 10.86 |
| 3 | 27.47 | 10.80 |
| **median** | **27.47** | **10.86** |

The published row for this checkpoint on this box is **26.9 pp512 / 11.07 tg128**, with
a three-round range of **25.5–27.6** / **9.56–11.34**. The tree reproduces its published
row inside that range, and the reverted tree is therefore not slower than before.

Protocol rules this record had to be corrected for:

- **`TINYCODER_NUMA` is not cosmetic.** With it unset (NUMA auto) the pool is reduced to
  the **4 physical cores** on this SMT box (`CPU thread pool initialized with 4 threads`);
  with `TINYCODER_NUMA=off` it is 8. My first A/B sessions ran without it and so measured
  a 4-thread pool, not the canonical 8-thread protocol.
- `--threads 36` on an 8-logical-CPU box is neither a 36-thread run nor the i7 protocol.
- A single `--reps 1` sample cannot separate a change from this machine's drift.
  Arm A on the canonical protocol alone spanned **25.77–30.53 pp512** across three runs.

## Where the time goes (profile)

`perf record -F 99 -g` over the pp512 forward on this box, 14,005 samples:

| symbol | share |
|---|---|
| `matMulVecBatchQ4K_X8i_AVX2` (the x8 Q4_K kernel, already in use for gate/up/down/attnO) | **69.19 %** |
| `q4kX8GemmRange` inside it | 50.34 % |
| `ThreadPool::workerMain` overhead | 16.27 % |
| `q4kBatchImpl` (the non-x8 Q4_K batch kernel) | 7.15 % |
| `dotProductFMA_AVX2` / `accumulateFMA_AVX2` (F32 path, PLE and norms) | 4.21 % |

The x8 Q4_K kernel dominates the forward. QKV projections, which the design doc's L2
lever targets, are a minor share, so the remaining headroom there is bounded by that
share, not by the gap to llama.cpp on another machine.

## The QKV x8 attempt and why it was reverted

A change was made to route QKV through the x8 kernel (`matMulVecBatchQ4K_X8i_AVX2`) for
`seqLen >= 16`, and `attnQ/attnK/attnV` were added to the x8 repack loop in
`ModelLoad.cpp`. It was measured at `--threads 36` with one rep per arm and reverted on
a 28.6 → 28.0 difference. **That comparison was invalid**: both arms were outside the
canonical protocol, and both sit inside the 26.86–27.70 spread of the unchanged tree.
The attempt is therefore *unmeasured*, not falsified.

## Re-measured properly: inside the noise floor, reverted

The lever was re-implemented as one gated change (add `attnQ/attnK/attnV` to the gemma4
x8 repack under `TINYCODER_QKV_X8=1`, default off). Nemotron's `attn_v` is Q6_K, so
`qkvShared` in `ModelForward.cpp` is false and Q/K reach x8 through the existing
`matMulVecBatchQ4K_SIMD` x8 branch; a forward-side dispatch edit was dead code and was
dropped. Three interleaved A/B sessions, three pairs each:

| session | pool | A median pp512 | B median pp512 | A tg128 | B tg128 |
|---|---|---|---|---|---|
| 1 | 4 thr (NUMA auto) | 27.49 (27.33–28.27) | 28.17 (28.14–28.41) | 10.11 | 10.70 |
| 2 | 4 thr (NUMA auto) | 27.49 (27.35–27.83) | 27.70 (26.84–27.72) | 10.78 | 10.70 |
| 3 | 8 thr (canonical) | 26.00 (25.77–30.53) | 27.74 (26.56–28.43) | 11.29 | 11.07 |

B's median is ahead in all three sessions, but arm A alone spans 25.77–30.53 pp512 on
the canonical protocol, so the +0.2..+1.7 tok/s effect cannot be separated from the
drift at three pairs. tg128 shows no direction. Text gate PASS with the arm on.
**Reverted, default unchanged**, and the result is recorded in the L2 section of
[`docs/superpowers/specs/2026-12-16-cpu-overspeed-llama-design.md`](superpowers/specs/2026-12-16-cpu-overspeed-llama-design.md).

## Where that leaves the gap in the report

The remaining Nemotron pp512 gap (39.3 against 73.5) is on the reporter's i9-9900K and
has not been reproduced on this box; this box's published row is matched exactly. Closing
it needs a profile on that machine, or a lever that attacks the x8 kernel's own 69 %
share here, not another dispatch change.
