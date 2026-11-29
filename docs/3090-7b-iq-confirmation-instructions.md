# Operator instructions: confirm the sm_86 IQ-int8 prefill default (RTX 3090)

This is a hand-off for one confirmation session. You are running **one A/B** on a
rented RTX 3090; no engine code is changed by it. It decides whether the new
Ampere default (int8 for the IQ projection types instead of the fp16-twin route)
is merged, and it produces the same-session baseline needed to update the 7B rows
in `benchmarks/gpu/BENCHMARKS-3090.md`.

## What you need

- One **RTX 3090** (sm_86), idle, no other tenant on the card.
- Branch **`3090-7b-iq-int8`**; its tip is the commit that contains this file.
- The two 7B checkpoints, or the env overrides below.
- A `llama.cpp` build for sm_86 (the same one used for the previous baseline).
- `nvcc`, `cmake`, `cuobjdump`, `nvidia-smi`.

| model | default path | override |
|---|---|---|
| Qwen2.5-Coder-7B `iq2_s` | `/data/models/qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf` | `MODEL_IQ2` |
| Qwen2.5-Coder-7B `iq3_xxs` | `/data/models/qwen/qwen2.5/qwen2.5-coder-7b-instruct-iq3_xxs-imat.gguf` | `MODEL_IQ3` |

## 1. Get the code

```bash
git fetch <remote> 3090-7b-iq-int8
git checkout 3090-7b-iq-int8
git log -1 --oneline        # the tip of 3090-7b-iq-int8
```

## 2. Build for the card's own SASS

```bash
cmake -B build-3090 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DENABLE_CUDA=ON \
  -DENABLE_AVX2=ON -DENABLE_AVX512=OFF -DENABLE_AMX=OFF \
  -DCMAKE_CXX_FLAGS="-I/usr/local/cuda/include" \
  -DCMAKE_LIBRARY_PATH="/usr/local/cuda/lib64"
cmake --build build-3090 \
  --target tinycoder_core tinycoder_bench tinycoder_test -j 20 || exit 1
cuobjdump --list-elf build-3090/libtinycoder_core.a | grep -c sm_86   # 23
```

The two `CMAKE_...` workaround flags are needed on this tree's NVIDIA-layout CUDA
install; they are harmless if the toolkit is found without them.

## 3. Run the A/B

If you were given `scripts/3090_7b_iq_confirm.sh`, put it in `scripts/` and run:

```bash
./scripts/3090_7b_iq_confirm.sh build-3090
```

It does three alternating pairs on both models, samples GPU clocks during the
run, writes raw logs to `/tmp/iq_confirm_<timestamp>/`, and runs the text gate.
Otherwise run the same thing by hand:

```bash
B=./build-3090/benchmarks/tinycoder_bench
OUT=/tmp/iq_confirm_manual; mkdir -p "$OUT"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > "$OUT/gpu_start.txt"

# sample clocks while the runs are in flight
( while :; do nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader; sleep 2; done ) > "$OUT/clocks.log" 2>/dev/null &
CLOCK_PID=$!

for round in 1 2 3; do
  for M in /data/models/qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf \
           /data/models/qwen/qwen2.5/qwen2.5-coder-7b-instruct-iq3_xxs-imat.gguf; do
    base=$(basename "$M")
    # new default: int8 for IQ on sm_86
    "$B" --model "$M" --n-prompts 512 --n-gen 128 --reps 1 --threads 32 \
        2>&1 | tee -a "$OUT/new_${base}.log" | tail -1
    # old behaviour: the 2080 Ti-measured fp16 table
    TINYCODER_INT8_GEMM_DISPATCH=1 "$B" --model "$M" --n-prompts 512 \
        --n-gen 128 --reps 1 --threads 32 \
        2>&1 | tee -a "$OUT/old_${base}.log" | tail -1
  done
done

kill "$CLOCK_PID" 2>/dev/null
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > "$OUT/gpu_end.txt"
```

Do not set any other `TINYCODER_*` variable. `DISPATCH=1` is the only switch:
it restores the old fp16 table on Ampere; `=0` (force int8 everywhere) is not
part of this run.

## 4. Text gate

```bash
TEST_BIN=./build-3090/unit_tests/tinycoder_test ./scripts/text_gate.sh qwen2.5
```

A fast arm whose text gate fails is not a result.

## 5. Same-session llama.cpp baseline

The point is a same-card, same-session comparison for the benchmark table. Use
your existing baseline script if you have one; otherwise:

```bash
llama-bench -m /data/models/qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf \
  -p 512 -n 128 -t 32 -r 3 > /tmp/iq_confirm_manual/llama_iq2.log 2>&1
llama-bench -m /data/models/qwen/qwen2.5/qwen2.5-coder-7b-instruct-iq3_xxs-imat.gguf \
  -p 512 -n 128 -t 32 -r 3 > /tmp/iq_confirm_manual/llama_iq3.log 2>&1
```

Record the llama.cpp commit/version (`llama-bench --version`, or the build
directory's `git log -1 --oneline`) in `$OUT/llama_version.txt`.

## 6. Send back

```bash
tar czf /tmp/3090_7b_iq_confirm.tar.gz -C /tmp iq_confirm_<timestamp>
```

Send the whole directory, including `clocks.log`, the raw `new_*` / `old_*` logs,
the text-gate output and the llama logs. Do not paste only the best line.

## What success looks like

- New default beats `DISPATCH=1` on **iq3_xxs** prefill by roughly the reported
  margin (~25% in the tuning run) and does not regress **iq2_s** (~+2%).
- Decode is unchanged (the change is prefill-only).
- Text gate passes for the new default.
- The same-session llama numbers are in the archive; only those can update the
  table.

If the new default is not faster, or the gate fails, stop and send the logs —
the branch stays unmerged.

## Troubleshooting

| symptom | action |
|---|---|
| `visible device is sm_X` | wrong GPU; set `CUDA_VISIBLE_DEVICES` |
| `cuobjdump` prints 0 | stale cache; `rm -rf build-3090` and reconfigure |
| `fatal error: cuda_runtime.h` | keep `-DCMAKE_CXX_FLAGS=-I/usr/local/cuda/include` |
| `undefined reference to cublas...` | keep `-DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64` |
| a model is skipped | set `MODEL_IQ2` / `MODEL_IQ3` |
| clocks look idle | the sampler writes `clocks.log`; make sure the card is not power-capped |
