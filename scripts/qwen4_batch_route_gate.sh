#!/usr/bin/env bash
# qwen4_batch_route_gate.sh -- the Qwen4 batch route must not rebuild its CSR
# on the host.
#
# TINYCODER_QWEN4_ROUTE_SPLIT=1 prints the router call and the host CSR
# separately.  The batch device route must remove the host CSR segment; a
# remaining `csr=` line means the per-layer host round trip is still present.
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1

MODEL="${MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
BENCH="${BENCH:-$HERE/build-release/benchmarks/tinycoder_bench}"
OUT="${OUT:-/tmp/qwen4_batch_route_gate}"
[ -x "$BENCH" ] || { echo "missing $BENCH" >&2; exit 2; }
[ -e "$MODEL" ] || { echo "missing $MODEL" >&2; exit 2; }
mkdir -p "$OUT"

run_arm() {
    local arm="$1"
    shift
    env -u TINYCODER_SPEC -u TINYCODER_SPEC_DRAFTER \
        -u TINYCODER_GPUS -u TINYCODER_QWEN4_EXPERT_SPLIT \
        -u TINYCODER_QWEN4_LAYER_SPLIT -u TINYCODER_QWEN4_TOKEN_FRONT_DEV \
        TINYCODER_SPEC=0 TINYCODER_QWEN4_ROUTE_SPLIT=1 "$@" \
        "$BENCH" --model "$MODEL" --gpu --n-prompts 512 --n-gen 4 \
        --reps 1 --threads 36 --ctx 1024 > "$OUT/$arm.log" 2>&1
    echo $?
}

rc_default="$(run_arm default)"
rc_combined="$(run_arm combined TINYCODER_GPUS=2 \
    TINYCODER_QWEN4_LAYER_SPLIT=1 TINYCODER_QWEN4_EXPERT_SPLIT=1)"
for rc in "$rc_default" "$rc_combined"; do
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: benchmark exited $rc" >&2
        exit 1
    fi
done
for arm in default combined; do
    if grep -aq 'route split.*csr=' "$OUT/$arm.log"; then
        echo "FAIL: $arm batch route still reports a host CSR segment" >&2
        grep -a 'route split' "$OUT/$arm.log" | head -3 >&2
        exit 1
    fi
done
echo "PASS: batch route has no host CSR segment (default and combined)"
