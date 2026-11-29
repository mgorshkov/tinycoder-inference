# Operator instructions: confirm IQ2_XS int8 prefill on the 3090

This is a hand-off for one confirmation session. You are running **one A/B** on a
rented RTX 3090; no engine code is changed by it. It decides whether the 7B
`iq2_s` row keeps the new IQ2_XS int8 prefill on Ampere or falls back to the old
fp16 path, and it produces the same-session numbers for the 3090 table.

## Why this test

Qwen2.5-Coder-7B `iq2_s` stores its two largest projections as **IQ2_XS**
(type 17). Those were previously refused by the int8 GEMM and ran the fp16
fallback; the branch now wires the IQ2_XS stream-k kernels. On the 2080 Ti the
int8 route is 5.7% slower than the fallback, so it is **off on sm_75 and on by
default on Ampere**. The 3090 is the target: if int8 wins there, the `iq2_s`
prefill gap closes; if it loses, the default must go back off.

## What you need

- One **RTX 3090** (sm_86), idle, no other tenant on the card.
- Branch **`3090-7b-iq-int8`** (the tip contains this file).
- `Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf`, or the `MODEL_IQ2` override.
- A `llama.cpp` build for sm_86, the same one used for the previous baseline.
- `nvcc`, `cmake`, `cuobjdump`, `nvidia-smi`.

## 1. Get the code

```bash
git fetch <remote> 3090-7b-iq-int8
git checkout 3090-7b-iq-int8
git log -1 --oneline      # the tip of 3090-7b-iq-int8
```

## 2. Build

```bash
cmake -B build-3090 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DENABLE_CUDA=ON \
  -DENABLE_AVX2=ON -DENABLE_AVX512=OFF -DENABLE_AMX=OFF \
  -DCMAKE_CXX_FLAGS="-I/usr/local/cuda/include" \
  -DCMAKE_LIBRARY_PATH="/usr/local/cuda/lib64"
cmake --build build-3090 \
  --target tinycoder_core tinycoder_bench tinycoder_test -j 20 || exit 1
cuobjdump --list-elf build-3090/libtinycoder_core.a | grep -c sm_86   # > 0
```

## 3. Run the A/B

Three alternating pairs, default (IQ2_XS int8) vs old fallback
(`TINYCODER_IQ2XS_INT8=0`):

```bash
B=./build-3090/benchmarks/tinycoder_bench
M=${MODEL_IQ2:-/data/models/qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf}
OUT=/tmp/iq2s_confirm; mkdir -p "$OUT"

nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > "$OUT/gpu_start.txt"
( while :; do nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader; sleep 2; done ) > "$OUT/clocks.log" 2>/dev/null &
CLOCK_PID=$!

for round in 1 2 3; do
  echo "-- round $round new default"
  "$B" --model "$M" --n-prompts 512 --n-gen 128 --reps 1 --threads 32 \
      2>&1 | tee -a "$OUT/new.log" | tail -1
  echo "-- round $round old fallback"
  TINYCODER_IQ2XS_INT8=0 "$B" --model "$M" --n-prompts 512 --n-gen 128 \
      --reps 1 --threads 32 2>&1 | tee -a "$OUT/old.log" | tail -1
done

kill "$CLOCK_PID" 2>/dev/null
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > "$OUT/gpu_end.txt"
```

Do not set any other `TINYCODER_*` variable. `TINYCODER_IQ2XS_INT8=1` is the
same as the Ampere default; `=0` is the old fp16 fallback.

## 4. Text gate

The default arm must answer. If `scripts/text_gate.sh` skips because the
checkpoint paths on this box differ, run the gtest filter directly the same way
you did for the previous confirmation:

```bash
TINYCODER_MODEL_PATH="$M" ./build-3090/unit_tests/tinycoder_test \
  --gtest_filter='FullQuestions/SampleQuestionTest.AnswersQuestion/1'
```

Record the PASS and the generated text. A fast arm whose answer is wrong is not
a result.

## 5. Same-session llama.cpp baseline

```bash
llama-bench -m "$M" -p 512 -n 128 -t 32 -r 3 > /tmp/iq2s_confirm/llama.log 2>&1
llama-bench --version > /tmp/iq2s_confirm/llama_version.txt 2>&1
```

The previous 3090 `iq2_s` baseline was 4 876 pp / 180.4 tg; a fresh session's
clocks differ, so use this run's number.

## 6. Send back

```bash
tar czf /tmp/3090_iq2s_confirm.tar.gz -C /tmp iq2s_confirm
```

Send the whole directory: `new.log`, `old.log`, `clocks.log`, `gpu_*.txt`, the
text-gate output and the llama log.

## Decision

- New default prefill beats the fallback by **>5%**, decode unchanged, text gate
  passes, and the same-session llama number is in the archive → keep the Ampere
  default and update the `iq2_s` row.
- New default is not faster or the gate fails → report it; the default goes back
  off and the next step is the 32-wide IQ3_XXS-style layout for IQ2_XS, not a
  different knob.

## Troubleshooting

| symptom | action |
|---|---|
| `visible device is sm_X` | wrong GPU; set `CUDA_VISIBLE_DEVICES` |
| `cuobjdump` prints 0 | stale cache; `rm -rf build-3090` and reconfigure |
| `fatal error: cuda_runtime.h` | keep `-DCMAKE_CXX_FLAGS=-I/usr/local/cuda/include` |
| `undefined reference to cublas...` | keep `-DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64` |
| the model path is missing | set `MODEL_IQ2` to the checkpoint |
| clocks read 210 MHz | the sampler writes `clocks.log`; make sure the card is not power-capped |
