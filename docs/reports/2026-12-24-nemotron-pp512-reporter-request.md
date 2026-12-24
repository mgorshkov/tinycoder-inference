# 2026-12-24 — Nemotron pp512 on the i9-9900K: request for diagnostics

Hello Vladimir,

Thank you for the 24.12 report — it was very helpful. Below is a short note on what
we have already checked on our side, and what we would like you to send so we can get
to the bottom of the Nemotron gap and the GigaChat generation numbers.

## What we have already checked here

Our reference box is an **i7-4790K** (4 cores / 8 threads). On it the tree reproduces
the published Nemotron `Q4_K_M` row: **pp512 26.9 / tg128 11.07** (three-round range
25.5–27.6 / 9.56–11.34). Our three fresh runs on the current tree give pp512
27.70 / 26.86 / 27.47 and tg128 11.07 / 10.86 / 10.80 — so the gap you see is not
reproduced on this machine. Your numbers are from the i9-9900K, which is a different
box.

We also confirmed that `main dd5f9c1` **already contains** the long-prompt
optimisation commits (`9e56222` and `5506590`) — there is no need to rebuild on a
different tree.

## What the comparison of your numbers with ours shows

Dividing your pp512 numbers by our published ones (same checkpoints, same protocol):

| checkpoint | TinyCoder {yours, ours} | llama.cpp {yours, ours} |
|---|---|---|
| GigaChat `q4_K_M` pp512 | 78.9 / 54.0 = **1.46×** | 67.6 / 43.88 = **1.54×** |
| Nemotron `Q4_K_M` pp512 | 39.3 / 26.9 = **1.46×** | 73.5 / 25.15 = **2.92×** |

TinyCoder scales the same way (1.46×) on both models, and llama.cpp scales 1.54× on
GigaChat. So the difference is not a general slowness of our engine on your CPU — it
is **llama.cpp's Nemotron prefill specifically**: that is the only term that speeds up
2.92× on your machine.

So we need to understand what llama.cpp does on gemma4 prefill on your machine (how
many threads it takes, which AVX2 path, what batch size), and where our engine spends
its time on Nemotron on your box.

## What we would like you to send

All the commands below use your own builds and paths; nothing needs to be rebuilt.
Please keep `TINYCODER_GPU=0 TINYCODER_NUMA=off` and `--threads 8` (as in your report).

### 1. The raw logs and the measurement script from 24.12 (which you offered)

The full (unfiltered) log of one TinyCoder run and one llama-bench run, plus your
measurement script. In the TinyCoder log we specifically need lines such as:

```bash
grep -E "thread pool initialized|matMulVec dispatch|prefetched|Weights loaded" run.log
```

Why it matters:

- `CPU thread pool initialized with N threads` — with `TINYCODER_NUMA=off` this
  should be **8**. If the pool is smaller, comparing anything further is meaningless.
- `matMulVec dispatch: SIMD-batch=… scalar=… | per-type …` (printed at exit) — if
  `scalar` is non-zero, the AVX2 kernels did not run at all.
- `[loader] prefetched … MB … in X s` and `Weights loaded in … ms` — page-cache state.

Separately, please include the **CMake configure line and `CMAKE_BUILD_TYPE`**
(was it `-DCMAKE_BUILD_TYPE=Release`?). A default build without `Release` slows
everything down for a boring reason.

### 2. The full llama-bench output (not just the table)

We need the `system_info:` line (it shows `n_threads` and `AVX2 = 1`) and the model
load lines, plus the exact command line you measured with.

### 3. Machine information

```bash
lscpu
nproc
free -m
cat /sys/devices/system/cpu/cpu0/topology/thread_siblings
cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null
grep -m1 -E "model name|flags" /proc/cpuinfo
```

Why: the pool size and the decode thread cap are derived from the logical CPU count
and the `thread_siblings` masks. If the VM reports "4 cores × 2 threads", or has a
cgroup quota below 8 cores, the picture would be exactly what we observe.

### 4. One profiled run (the most valuable item)

We have built-in per-stage timers:

```bash
TINYCODER_PROFILE=1 TINYCODER_GPU=0 TINYCODER_NUMA=off \
  <build>/benchmarks/tinycoder_bench \
  --model <Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf> \
  --n-prompts 512 --n-gen 1 --reps 1 > prof_nemotron_pp512.log 2>&1
```

Please send `prof_nemotron_pp512.log` in full. We will compare the stage breakdown
with our i7 profile (here, 69 % of the forward pass is the Q4_K x8 GEMM on
gate/up/down/attnO). If PLE or attention is on top on your side, that would lead to
a completely different conclusion.

### 5. A thread-count sweep (which you offered — yes, please)

It is especially needed for Nemotron pp512, on **both** engines:

```bash
for t in 4 6 8; do
  TINYCODER_GPU=0 TINYCODER_NUMA=off <build>/benchmarks/tinycoder_bench \
    --model <nemotron.gguf> --n-prompts 512 --n-gen 1 --reps 1 --threads $t
  ./llama-bench -m <nemotron.gguf> -t $t -p 512 -n 0 -ngl 0
done
```

Plus a **single-thread** pair (`--threads 1` / `-t 1`): if the ratio is normal at one
thread and diverges at 8, it is a threading issue rather than arithmetic.

And GigaChat `q4_K_M` tg128 at 4 / 6 / 8 threads — the question you raised.

If possible, please interleave the pairs (TinyCoder / llama.cpp / TinyCoder …),
three rounds, and keep the machine otherwise idle during the measurement.

### 6. If `perf` works in the VM, please send the top symbols

```bash
perf record -F 99 -g -o /tmp/pp512.data -- \
  env TINYCODER_GPU=0 TINYCODER_NUMA=off <build>/benchmarks/tinycoder_bench \
  --model <nemotron.gguf> --n-prompts 512 --n-gen 1 --reps 1
perf report -i /tmp/pp512.data --stdio --sort symbol | head -40
```

If hardware events are blocked in the VM, the software counter works:
`perf record -e cpu-clock -F 499 ...`

## On your suggestions

1. **About the i7-4790K page** — agreed: the tg128 heading needs the caveat that it is
   "on the i7-4790K"; on the i9-9900K (8 virtual processors) GigaChat generation is
   indeed about 0.7 of llama.cpp. We will adjust the wording on that page.
2. **tg128 at 4 / 6 / 8 threads** — yes, very useful; see item 5.

## What is not needed

- Rebuilding on a different tree: `main dd5f9c1` already has the long-prompt
  optimisation.
- New checkpoints: the same files are fine (please include their sha256 if convenient).
- Any new environment variables beyond `TINYCODER_GPU=0 TINYCODER_NUMA=off` and
  `--threads 8`.

Thank you in advance! Items 1, 2, 3 and one run from item 4 are already enough to
narrow down the cause.
