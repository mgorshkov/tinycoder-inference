# Orin Nano prefill investigation — test instructions

For: Vladimir. Model: **Qwen2.5-Coder-7B-Instruct-IQ2_S**. Board: Jetson Orin Nano
Super, 8 GB unified, JetPack 6, CUDA 12.9, sm_87.
Branch to test: **`orin-prefill`**.

## What we are trying to settle

Your 2026-11-30 report (commit 835b03c):

| | TinyCoder | llama.cpp |
|---|---|---|
| prefill (pp512) | 255.5 tok/s | 350 |
| decode (tg128) | 15.2 tok/s | 12.9 |
| memory drop | 3.0–3.6 GB | 2.3 GB |

Two things have changed since that commit, and one of them may already move the
number:

1. That commit predates mainline's `int8: wire IQ2_XS stream-k kernels (Ampere
   default)` (`d90552e`). **IQ2_XS is this checkpoint's gate/up type**, and the
   Orin is Ampere, so this is the first time that route exists for your board.
2. The branch adds a per-projection path log and stops allocating fp16 twins for
   matrices that will run int8 — on unified memory that is most of the memory
   gap above.

What we cannot do from here is decide whether the remaining prefill difference
is our int8 kernels (they are shaped for sm_75, `mma.sync.m16n8k8`, while
llama.cpp uses `m16n8k16` int8 on Ampere — twice the K per instruction) or
something in the dispatch. Three of the tests below answer that on your board.

## Build

```bash
cd ~/tinycoder-inference
git fetch && git switch orin-prefill      # or: git switch -c orin-prefill origin/orin-prefill

# nvcc no longer has to be on PATH (the configure looks in /usr/local/cuda/bin),
# and the old -DCMAKE_CXX_FLAGS/-DCMAKE_LIBRARY_PATH workarounds are gone:
cmake -S . -B build-a64 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87

# Build with ONE job and stop other models first: an 8 GB board ran out of
# memory compiling alongside a resident model and rebooted.
cmake --build build-a64 -j1
```

The configure must print which nvcc it used and that CUDAToolkit was found. If
it prints `no nvcc found … CPU-only build`, stop and send us that line.

## Test 1 — text gate, GPU path (correctness first)

```bash
MODEL=/path/to/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf
TINYCODER_MODEL_PATH=$MODEL \
  ./build-a64/unit_tests/tinycoder_test --gtest_filter='FullQuestions*'
```

Send: the four `Output:` lines and the final `[  PASSED  ]` / `[  FAILED  ]`.
This model's shape (`qwen2`, hidden 3584, 28 layers) is on the allow-list, so it
runs rather than skips.

## Test 2 — prefill/decode, same protocol as before

```bash
./build-a64/benchmarks/tinycoder_bench --model $MODEL \
  --n-prompts 512 --n-gen 128 --reps 3 --threads 36 --gpu
```

Send the whole run, including these lines if present:

```
[mem] host F16 twins ON|OFF: need ... MB, host available ... MB
[mem] twins budget ... = min(free device ..., host ... avail, unified 1 -> cap ...)
[gpu] prefill fp16 twins: N matrices, ... MiB allocated (...); M skipped because their projection runs int8
```

`M` is the point of the change: on Ampere every i-quant matrix should be counted
there instead of being twinned, which is where the 2.2 GB of memory goes.

## Test 3 — which path each projection takes

```bash
TINYCODER_INT8_DBG=1 ./build-a64/benchmarks/tinycoder_bench --model $MODEL \
  --n-prompts 64 --n-gen 8 --reps 1 --threads 36 --gpu 2>&1 | grep '^\[gemm\]' | sort -u
```

Send all the `[gemm]` lines. Expected on Ampere: everything `int8`. Anything
reported `fp16 twin` or `fp16 streaming dequant` is where the time goes instead.

## Test 4 — the decisive one: int8 vs fp16 on your hardware

```bash
./build-a64/unit_tests/int8_gemm_probe --compare --models 7biq2xs --reps 3
```

This measures the seven projections of *this* checkpoint, with the real mixed
types (IQ2_XS gate/up, IQ3_S down, Q4_K attn_v), comparing the int8 MMA against
the cuBLAS fp16 fallback **on your board**.

Send the whole table. It tells us:

- if int8 wins on the 18944×3584 and 3584×18944 rows → the gap is not the
  kernel choice, and we look at the surrounding pipeline;
- if int8 loses there → the kernels are the problem, and an Ampere
  `m16n8k16` variant is the work item.

Two notes: the probe's warm-up is now time-bounded (it used to wait for a
1900 MHz clock, which an Orin never reaches — that is why it would have hung for
you before). `--models 7biq2xs` is new; older builds do not have it.

## Test 5 — A/B the three switches at pp512

```bash
for env in "" "TINYCODER_IQ2XS_INT8=0" "TINYCODER_INT8_GEMM_DISPATCH=0" "TINYCODER_PREFILL_TWINS=0"; do
  echo "== ${env:-default}"
  env $env ./build-a64/benchmarks/tinycoder_bench --model $MODEL \
    --n-prompts 512 --n-gen 128 --reps 3 --threads 36 --gpu
done
```

Send the four pp512 numbers (`--reps 3` gives the spread we report).

## Test 6 — where the time goes inside a layer

```bash
TINYCODER_PROFILE=1 ./build-a64/benchmarks/tinycoder_bench --model $MODEL \
  --n-prompts 512 --n-gen 16 --reps 1 --threads 36 --gpu
```

Send the `FORWARD PROFILE` block and the `warmup`/`rep 1` lines.

## Optional — memory trace

```bash
TINYCODER_PROFILE=1 ./build-a64/benchmarks/tinycoder_bench --model $MODEL \
  --n-prompts 512 --n-gen 16 --reps 1 --threads 36 --gpu > /tmp/tc.log 2>&1 &
pid=$!; max=0
while kill -0 $pid 2>/dev/null; do
  a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status 2>/dev/null)
  [ -n "$a" ] && [ "$a" -gt "$max" ] && max=$a
  sleep 0.5
done
wait $pid; echo "peak anon = ${max} MB"
```

## For the llama.cpp column (so both sides are current and comparable)

- the llama.cpp commit and the exact `llama-bench` flags you used for 350 tok/s
  (we assume `-ngl 99`, no `--n-cpu-moe`);
- ideally one re-run in the same session, interleaved with ours:
  `llama-bench -p 512 -n 128 -t 36 -r 1 -ngl 99` three times, so clock drift
  affects both columns equally.

## What NOT to change

- Do not change the model, the quant, the prompt length or the thread count
  between runs; `--n-gen 8` numbers are not comparable with `--n-gen 128`.
- Do not run two benchmarks at once — on 8 GB they contend for the same memory
  bandwidth and the numbers describe neither.

## What we will do with it

| outcome of test 4 | next step |
|---|---|
| int8 wins on the big shapes, but prefill is still ~255 | the gap is outside the GEMM: we look at per-layer overheads with test 6 |
| int8 loses badly on the big shapes | new Ampere `m16n8k16` int8 stream-k kernels, tested on your board |
| `[gemm]` shows fp16 for a big projection | a dispatch bug, we fix it directly |

Send the logs by mail; no need to summarise, the raw output is more useful.
