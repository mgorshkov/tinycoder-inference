#!/usr/bin/env bash
# qwen4_two_card_parity.sh -- the expert split must not change the answer.
#
# Three runs of the same 45+-token chat prompt:
#   arm1a, arm1b : TINYCODER_GPUS=1 (single card), twice, as a control
#   arm2         : TINYCODER_GPUS=2 (expert split), once, with the full-result check
#
# Hard gates:
#   * all three runs exit 0 and print token ids;
#   * arm2 logs "[qwen4] ep: split" -- a run that silently stayed single-card
#     must not pass;
#   * arm2 prints the full-result check and its maxAbsDiff <= 1e-4.  The check
#     computes the same experts once on one card over the FULL matrices with the
#     original ids, and compares that against the split sum; a wrong row offset
#     or a missed id rebase shows up here (a cross-card recompute that reuses
#     the same pointers and ids would be blind to both).
#
# Token gate: arm2's ids must equal arm1's -- but only when the control itself
# is deterministic.  The qwen4 path on this checkpoint produces different ids
# in two identical single-card processes (pre-existing, reproducible with
# TINYCODER_GPUS=1 twice), so in that case the token diff is reported as SKIP
# rather than silently pretending to pass.  When the underlying defect is fixed
# the token gate re-engages automatically.
#
# Speculative decoding is off in every arm (TINYCODER_SPEC=0): the split lives
# in the per-token MoE path, and a verification batch takes the batched prefill
# path instead.
#
#   scripts/qwen4_two_card_parity.sh [build-dir]
set -uo pipefail

BUILD="${1:-build-release}"
BENCH="${BUILD}/benchmarks/tinycoder_bench"
MODEL="${QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
OUT="${TMPDIR:-/tmp}/qwen4_two_card_parity"
PROMPT='Explain in three sentences why a database index makes reads faster, and name one case where it slows writes down. Give one concrete example with numbers.'
N_GEN="${QWEN4_PARITY_TOKENS:-16}"

mkdir -p "$OUT"
[ -x "$BENCH" ] || { echo "missing ${BENCH}" >&2; exit 1; }
[ -e "$MODEL" ] || { echo "missing ${MODEL}" >&2; exit 1; }

run_arm() { # arm, tag, extra-env (may be empty)
    local arm="$1" tag="$2" extra="$3"
    env TINYCODER_GPUS="$arm" TINYCODER_SPEC=0 TINYCODER_DUMP_TOKENS=1 ${extra} \
        "$BENCH" --model "$MODEL" --gpu --prompt-text "$PROMPT" \
        --n-gen "$N_GEN" --reps 1 --threads 36 > "$OUT/$tag.log" 2>&1
    echo $?
}

rc1a="$(run_arm 1 arm1a '')"
rc1b="$(run_arm 1 arm1b '')"
rc2="$(run_arm 2 arm2 'TINYCODER_QWEN4_EP_CHECK=1')"
toks1a="$(grep -a '\[tokens\]' "$OUT/arm1a.log" | tail -1 | sed 's/.*\[tokens\]//')"
toks1b="$(grep -a '\[tokens\]' "$OUT/arm1b.log" | tail -1 | sed 's/.*\[tokens\]//')"
toks2="$(grep -a '\[tokens\]' "$OUT/arm2.log" | tail -1 | sed 's/.*\[tokens\]//')"

fail=0
for rc in "$rc1a" "$rc1b" "$rc2"; do
    [ "$rc" = 0 ] || { echo "FAIL a run exited $rc (see $OUT)"; fail=1; }
done
[ -n "$toks1a" ] || { echo "FAIL arm1a printed no token ids"; fail=1; }
[ -n "$toks1b" ] || { echo "FAIL arm1b printed no token ids"; fail=1; }
[ -n "$toks2" ] || { echo "FAIL arm2 printed no token ids"; fail=1; }

grep -qa '\[qwen4\] ep: split' "$OUT/arm2.log" || {
    echo "FAIL arm2 did not log '[qwen4] ep: split' -- it stayed single-card"
    fail=1
}

check="$(grep -a 'full-result check maxAbsDiff=' "$OUT/arm2.log" | tail -1)"
if [ -z "$check" ]; then
    echo "FAIL arm2 printed no full-result check (see $OUT/arm2.log)"
    fail=1
else
    diff="$(printf '%s\n' "$check" | sed -E 's/.*maxAbsDiff=([^ ]+).*/\1/')"
    if awk -v d="$diff" 'BEGIN { exit !(d + 0 <= 1e-4) }'; then
        echo "full-result check: maxAbsDiff=${diff} (<= 1e-4)"
    else
        echo "FAIL full-result check: maxAbsDiff=${diff} > 1e-4"
        fail=1
    fi
fi

if [ -n "$toks1a" ] && [ "$toks1a" = "$toks1b" ]; then
    if [ "$toks2" != "$toks1a" ]; then
        echo "FAIL token mismatch"
        echo "  arm1:${toks1a}"
        echo "  arm2:${toks2}"
        fail=1
    fi
else
    echo "SKIP token diff: the single-card path is not deterministic on this checkpoint"
    echo "     (arm1a != arm1b in two identical processes; pre-existing, not the split)"
fi

if [ "$fail" -eq 0 ]; then
    echo "qwen4 two-card parity: PASS"
fi
exit "$fail"
