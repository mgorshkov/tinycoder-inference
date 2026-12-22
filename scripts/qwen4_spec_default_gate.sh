#!/usr/bin/env bash
# qwen4_spec_default_gate.sh -- Qwen4 must not speculate.
#
# Both the default run and an explicit TINYCODER_SPEC=1 run must emit no [spec]
# lines with TINYCODER_SPEC_DBG=1.  The explicit speculative path fails the
# greedy parity test on the default, legacy and single-card paths even with the
# CUDA graph disabled, so Qwen4 speculative support is disabled until the
# hybrid-state snapshot is fixed.
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1

MODEL="${MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
BENCH="${BENCH:-$HERE/build-release/benchmarks/tinycoder_bench}"
OUT="${OUT:-/tmp/qwen4_spec_default_gate}"

[ -x "$BENCH" ] || { echo "missing $BENCH" >&2; exit 2; }
[ -e "$MODEL" ] || { echo "missing $MODEL" >&2; exit 2; }
mkdir -p "$OUT"

run_arm() {
    local arm="$1"
    shift
    env -u TINYCODER_SPEC -u TINYCODER_SPEC_DRAFTER \
        -u TINYCODER_GPUS -u TINYCODER_QWEN4_EXPERT_SPLIT \
        -u TINYCODER_QWEN4_LAYER_SPLIT -u TINYCODER_QWEN4_TOKEN_FRONT_DEV \
        "$@" \
        TINYCODER_SPEC_DBG=1 "$BENCH" --model "$MODEL" --gpu \
        --n-prompts 512 --n-gen 16 --reps 1 --threads 36 \
        > "$OUT/$arm.log" 2>&1
    echo "$arm exit=$?"
}

run_arm default
run_arm legacy TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0
run_arm single TINYCODER_GPUS=1
run_arm explicit TINYCODER_SPEC=1

for arm in default legacy single explicit; do
    if grep -aq '\[spec\]' "$OUT/$arm.log"; then
        echo "FAIL: Qwen4 $arm arm still speculates" >&2
        exit 1
    fi
done
echo "PASS: Qwen4 does not speculate (default, legacy, single-card or explicit TINYCODER_SPEC=1)"
