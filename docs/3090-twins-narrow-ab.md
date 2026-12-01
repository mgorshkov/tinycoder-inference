# Operator: is the *narrow* twin skip safe on the 3090?

Short round, one branch, three alternating pairs. It settles whether the narrowed twin
skip can ship on Ampere.

## Background, in one paragraph

An earlier branch skipped every fp16 twin whose projection the int8 GEMM would take. On
your card that was a **regression** — 9B prefill −6.4%, 7B `iq3_xxs` −2.7% — and the
12–13 GB it freed bought nothing: both arms granted the same 65 536-token window. That
version does not ship. The current tip narrows the skip to the **FFN pair only**
(`rows >= 16384 || cols >= 16384`, `cols % 512 == 0`), which leaves the 9B untouched by
construction (its shapes are 4 096 / 12 288) and keeps the 7B's attention twins, because
the measured fp16 table now runs before the Ampere shortcut. Only the 7B's FFN twins can
still disappear. That is what this run measures.

Branch **`orin-prefill`**; the tip carries this file and the `TINYCODER_TWINS_ALL` escape.

## Build

```bash
git fetch <remote> orin-prefill && git checkout orin-prefill
cmake -B build-3090 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DENABLE_CUDA=ON \
  -DENABLE_AVX2=ON -DENABLE_AVX512=OFF -DENABLE_AMX=OFF \
  -DCMAKE_CXX_FLAGS="-I/usr/local/cuda/include" \
  -DCMAKE_LIBRARY_PATH="/usr/local/cuda/lib64"
cmake --build build-3090 --target tinycoder_core tinycoder_bench tinycoder_test -j 20 || exit 1
cuobjdump --list-elf build-3090/libtinycoder_core.a | grep -c sm_86
```

## Run

`TINYCODER_TWINS_ALL=1` allocates every twin again — the old arm.

```bash
B=./build-3090/benchmarks/tinycoder_bench
M9=${MODEL_9B:?}
M7=${MODEL_7B_IQ3:?}
OUT=/tmp/twins_narrow; mkdir -p "$OUT"
( while :; do nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader; sleep 2; done ) > "$OUT/clocks.log" 2>/dev/null &
CLOCK_PID=$!

for r in 1 2 3; do
  for M in "$M9" "$M7"; do
    b=$(basename "$M")
    echo "-- $b r$r narrow"
    "$B" --model "$M" --n-prompts 512 --n-gen 128 --reps 1 --threads 32 \
        2>&1 | tee -a "$OUT/${b}_narrow.log" | grep -E 'prefill fp16 twins|bench-parity'
    echo "-- $b r$r all"
    TINYCODER_TWINS_ALL=1 "$B" --model "$M" --n-prompts 512 --n-gen 128 \
        --reps 1 --threads 32 2>&1 | tee -a "$OUT/${b}_all.log" | grep -E 'prefill fp16 twins|bench-parity'
  done
done
kill "$CLOCK_PID" 2>/dev/null
```

The log line to read: `... N skipped because their projection runs int8`. Expected
`0 skipped` on the 9B and `56 skipped` on the 7B.

## Decision

- 9B identical in both arms is **required** — if it is not, the narrowing is wrong, not a
  tuning question.
- 7B prefill within ±1% → the narrow skip ships (it is worth +4.0% prefill on the 2080 Ti,
  where the twin budget is starved, and costs nothing here).
- 7B down 2% or more → the skip gets gated to memory-constrained devices (integrated
  memory or an exhausted twin budget) and Ampere discrete cards keep every twin. Do not
  try another threshold on the same data.
- Decode should not move in either arm. If it does, something other than twins changed.

## Send back

```bash
tar czf /tmp/3090_twins_narrow.tar.gz -C /tmp twins_narrow
```

Send the whole directory plus the two text gates (`qwen2.5`, `ornith/Ornith-1.5-9B`) for
the narrow arm.
