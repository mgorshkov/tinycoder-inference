#!/usr/bin/env bash
# qwen4_combined_gate.sh -- the combined layer+expert split must equal the
# single-card full-expert MoE on both cards.
#
# The combined batch prefill runs the device router/grouping on the owner card
# and the other expert half on the peer (card 0's layers) or through the card-0
# service (card 1's layers).  The token decode keeps the layer split and uses
# the same peer/card-0 service for each layer's expert halves.
# TINYCODER_QWEN4_EP_CHECK=1 makes the router also return the host ids/weights
# and has each owner recompute the full-expert MoE once every eight layers; the
# logs must show the combined split active, the batch checks within 1e-3 (the
# grouped int8 accumulation-order floor), and both token split directions
# within 1e-4.  The prompt is the same 45+-token chat prompt the two-card parity
# script uses.
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1

MODEL="${MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
BENCH="${BENCH:-$HERE/build-release/benchmarks/tinycoder_bench}"
OUT="${OUT:-/tmp/qwen4_combined_gate}"
PROMPT='Explain in three sentences why a database index makes reads faster, and name one case where it slows writes down. Give one concrete example with numbers.'
N_GEN="${QWEN4_PARITY_TOKENS:-16}"
mkdir -p "$OUT"
[ -x "$BENCH" ] || { echo "missing $BENCH" >&2; exit 2; }
[ -e "$MODEL" ] || { echo "missing $MODEL" >&2; exit 2; }

env -u TINYCODER_SPEC -u TINYCODER_SPEC_DRAFTER \
    -u TINYCODER_GPUS -u TINYCODER_QWEN4_EXPERT_SPLIT \
    -u TINYCODER_QWEN4_LAYER_SPLIT -u TINYCODER_QWEN4_TOKEN_FRONT_DEV \
    TINYCODER_SPEC=0 TINYCODER_DUMP_TOKENS=1 \
    TINYCODER_QWEN4_EP_CHECK=1 TINYCODER_GPUS=2 \
    TINYCODER_QWEN4_LAYER_SPLIT=1 TINYCODER_QWEN4_EXPERT_SPLIT=1 \
    "$BENCH" --model "$MODEL" --gpu --prompt-text "$PROMPT" \
    --n-gen "$N_GEN" --reps 1 --threads 36 > "$OUT/run.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "FAIL: combined arm exited $rc (see $OUT/run.log)" >&2
    exit 1
fi
grep -aq '\[qwen4\] ep: batch combined split active on 2 devices' "$OUT/run.log" || {
    echo "FAIL: combined batch split did not run (see $OUT/run.log)" >&2
    exit 1
}
grep -aq '\[tokens\]' "$OUT/run.log" || {
    echo "FAIL: combined arm printed no token ids" >&2
    exit 1
}
grep -aq '\[qwen4\] token layer split active' "$OUT/run.log" || {
    echo "FAIL: combined arm did not layer-split the token decode" >&2
    exit 1
}

check="$(grep -a '\[qwen4\] ep: full-result check maxAbsDiff=' "$OUT/run.log" | tail -1)"
if [ -z "$check" ]; then
    echo "FAIL: combined arm printed no token split full-result check" >&2
    exit 1
fi
diff="$(printf '%s\n' "$check" | sed -E 's/.*maxAbsDiff=([^ ]+).*/\1/')"
if ! awk -v d="$diff" 'BEGIN { exit !(d + 0 <= 1e-4) }'; then
    echo "FAIL: token split full-result check maxAbsDiff=$diff > 1e-4" >&2
    exit 1
fi
check2="$(grep -a '\[qwen4\] ep: combined token full-result check maxAbsDiff=' "$OUT/run.log" | tail -1)"
if [ -z "$check2" ]; then
    echo "FAIL: combined arm printed no swapped token full-result check" >&2
    exit 1
fi
diff2="$(printf '%s\n' "$check2" | sed -E 's/.*maxAbsDiff=([^ ]+).*/\1/')"
if ! awk -v d="$diff2" 'BEGIN { exit !(d + 0 <= 1e-4) }'; then
    echo "FAIL: swapped token full-result check maxAbsDiff=$diff2 > 1e-4" >&2
    exit 1
fi

checks="$(grep -a '\[qwen4\] ep: combined batch full-result check' "$OUT/run.log")"
[ -n "$checks" ] || {
    echo "FAIL: combined batch device route printed no full-result check" >&2
    exit 1
}
count="$(printf '%s\n' "$checks" | wc -l)"
bad=0
while IFS= read -r line; do
    d="$(printf '%s\n' "$line" | sed -E 's/.*maxAbsDiff=([^ ]+).*/\1/')"
    if ! awk -v d="$d" 'BEGIN { exit !(d + 0 <= 1e-3) }'; then
        echo "FAIL: combined batch full-result check maxAbsDiff=$d > 1e-3" >&2
        bad=1
    fi
done <<< "$checks"
if [ "$bad" -ne 0 ]; then
    exit 1
fi
echo "PASS: combined layer+expert split matches the full-expert reference"
echo "  token split: maxAbsDiff=${diff} (<= 1e-4)"
echo "  swapped token split: maxAbsDiff=${diff2} (<= 1e-4)"
echo "  batch device route: ${count} full-result check(s) (<= 1e-3)"
