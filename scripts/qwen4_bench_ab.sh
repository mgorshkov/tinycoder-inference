#!/usr/bin/env bash
# qwen4_bench_ab.sh -- interleaved A/B (and optional llama.cpp baseline) for the
# Qwen4-35B-A3B (`qwen4exp`) GPU row on one card.  The script pins
# TINYCODER_GPUS=1 because the zero/default setting now uses every detected card.
#
#   bash scripts/qwen4_bench_ab.sh                       # after tree only, 3 runs
#   BEFORE=/tmp/bench-before bash scripts/qwen4_bench_ab.sh   # + interleaved before arm
#   BASELINE=1 bash scripts/qwen4_bench_ab.sh            # + interleaved llama-bench
#
# Protocol: `tinycoder_bench --n-prompts 512 --n-gen 128 --reps 1 --threads 36`
# on the checkpoint's part 1, TINYCODER_GPUS=1 and no other TINYCODER_*
# variable set, one process on the card at a time.  Each arm is interleaved with the others so drift lands on
# both.  The text gate runs first: a speed on a path that cannot answer is not
# a result (AGENTS.md, "Physics and text, in that order").
#
# Every step waits for the GPU to be idle with `pgrep -x` on the binary names,
# never `pgrep -f` (which also matches this script).
set -u

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1

BUILD="${BUILD:-build-release}"
AFTER="${AFTER:-$BUILD/benchmarks/tinycoder_bench}"
TEST_BIN="${TEST_BIN:-$BUILD/unit_tests/tinycoder_test}"
MODEL="${MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
LLAMA_BENCH="${LLAMA_BENCH:-/home/mike/git/llama.cpp/build/bin/llama-bench}"
RUNS="${RUNS:-3}"
GATE_MODEL="${GATE_MODEL:-qwen4}"

[ -x "$AFTER" ] || { echo "missing $AFTER -- build tinycoder_core + tinycoder_bench"; exit 1; }
if [ "${BASELINE:-0}" = 1 ] && [ ! -x "$LLAMA_BENCH" ]; then
    echo "missing $LLAMA_BENCH"; exit 1
fi

idle() {
    for _ in $(seq 1 240); do
        if ! pgrep -x tinycoder_bench >/dev/null && ! pgrep -x llama-bench >/dev/null \
           && ! pgrep -x tinycoder_test >/dev/null; then
            return 0
        fi
        sleep 5
    done
    echo "the card never went idle"; exit 1
}

tc() {   # <binary> <label> <run>
    idle
    local out rc pp tg
    out=$(env -u TINYCODER_QWEN4_GPU_PROF TINYCODER_GPUS=1 "$1" --model "$MODEL" \
         --n-prompts 512 --n-gen 128 --reps 1 --threads 36 2>&1); rc=$?
    pp=$(printf '%s\n' "$out" | grep -a -o -E 'pp512 \| (36 threads \| )?[0-9.]+' | head -1 | awk '{print $NF}')
    tg=$(printf '%s\n' "$out" | grep -a -o -E 'tg128 \| (36 threads \| )?[0-9.]+' | head -1 | awk '{print $NF}')
    echo "$2 run=$3 rc=$rc pp512=$pp tg128=$tg"
}

LOGDIR="${LOGDIR:-/tmp/qwen4_bench_ab}"
mkdir -p "$LOGDIR"

lb() {   # <run>
    idle
    local raw rc pp tg
    raw="$LOGDIR/llama_bench_$1.log"
    # The raw output is kept: a row whose rate cannot be parsed must be
    # visible, never a blank cell.
    "$LLAMA_BENCH" -m "$MODEL" -p 512 -n 128 -t 36 -ngl 99 -ncmoe 99 -r 1 > "$raw" 2>&1; rc=$?
    # A row reads `|... |pp512 |35.76 ± 0.02 |`: the test name has trailing
    # spaces and the row ends in `|`, so take the last non-empty field.
    pick() { grep -a -E "\|[[:space:]]*$1[[:space:]]*\|" "$raw" | head -1 | awk -F'|' '{for (i = NF; i > 0; --i) if ($i ~ /[0-9]/) {print $i; exit}}'; }
    pp=$(pick pp512); tg=$(pick tg128)
    if [ -z "$pp" ] || [ -z "$tg" ]; then
        echo "llama.cpp run=$1 rc=$rc PARSE FAILED -- raw output in $raw"; tail -5 "$raw"
    else
        echo "llama.cpp run=$1 rc=$rc pp512=$pp tg128=$tg"
    fi
}

echo "text gate ($GATE_MODEL)"
if TEST_BIN="$TEST_BIN" ./scripts/text_gate.sh "$GATE_MODEL"; then
    echo "text_gate PASS"
else
    echo "text_gate FAIL -- no number from this tree is a result"; exit 1
fi

for i in $(seq 1 "$RUNS"); do
    [ "${BEFORE:-}" ] && tc "$BEFORE" before "$i"
    tc "$AFTER" after "$i"
    [ "${BASELINE:-0}" = 1 ] && lb "$i"
done
echo done
