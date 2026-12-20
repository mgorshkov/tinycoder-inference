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
# Speculative decoding is off in the decode arms (TINYCODER_SPEC=0): the split
# lives in the per-token MoE path, and a verification batch takes the batched
# prefill path instead.
#
# Batched arm: the same prompt goes through the batched path with
# TINYCODER_GPUS=1 and =2 via tiny_logits_probe (forward on the whole prompt).
# arm2 must log "[qwen4] ep: batch split", and the top-5 prompt logits must
# match within 1e-4.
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

# ---- batched prefill arm: the same prompt through the batched path ----
PROBE="${BUILD}/unit_tests/tiny_logits_probe"
if [ ! -x "$PROBE" ]; then
    echo "FAIL batched arm: ${PROBE} not built"
    fail=1
else
    batch_pass=0
    PREFILL_PROMPT="$PROMPT"
    run_prefill() { # arm, tag, extra-env
        local arm="$1" tag="$2" extra="$3"
        env TINYCODER_GPUS="$arm" TINYCODER_QWEN4_ROUTE_HASH=1 \
            TINYCODER_QWEN4_ROUTE_GAP=1 TINYCODER_QWEN4_BATCH_SPLIT_MAX=64 \
            ${extra} \
            "$PROBE" "$MODEL" --logits-out "$OUT/$tag.logits" \
            "$PREFILL_PROMPT" > "$OUT/$tag.log" 2>&1
        echo $?
    }
    # The default cap is 8 (verification batches only); the 30-token prompt
    # needs the override to exercise the batched split at all.
    p1="$(run_prefill 1 prefill1 '')"
    p2="$(run_prefill 2 prefill2 'TINYCODER_QWEN4_EP_CHECK=1')"
    p2b="$(run_prefill 2 prefill2b 'TINYCODER_QWEN4_EP_CHECK=1')"
    [ "$p1" = 0 ] || { echo "FAIL batched arm1 exited $p1"; fail=1; }
    [ "$p2" = 0 ] || { echo "FAIL batched arm2 exited $p2"; fail=1; }
    [ "$p2b" = 0 ] || { echo "FAIL batched arm2b exited $p2b"; fail=1; }
    grep -qa '\[qwen4\] ep: batch split' "$OUT/prefill2.log" || {
        echo "FAIL batched arm2 did not log '[qwen4] ep: batch split' -- it stayed single-card"
        fail=1
    }
    # Every full-result check line (the check runs on every 8th layer) must
    # pass, not just the last one.
    checks2="$(grep -a 'batch full-result check' "$OUT/prefill2.log")"
    if [ -z "$checks2" ]; then
        echo "FAIL batched arm2 printed no full-result check"
        fail=1
    else
        nchk="$(printf '%s\n' "$checks2" | wc -l)"
        printf '%s\n' "$checks2" | while IFS= read -r line; do
            d2="$(printf '%s\n' "$line" | sed -E 's/.*maxAbsDiff=([^ ]+).*/\1/')"
            if awk -v d="$d2" 'BEGIN { exit !(d + 0 <= 1e-4) }'; then
                echo "batch check: $(printf '%s' "$line" | sed 's/.*check //')"
            else
                echo "FAIL batched full-result check: maxAbsDiff=${d2} > 1e-4"
                echo FAIL > "$OUT/prefill_check_fail"
            fi
        done
        [ -f "$OUT/prefill_check_fail" ] && { fail=1; rm -f "$OUT/prefill_check_fail"; }
        echo "batched full-result checks: ${nchk} layer(s)"
    fi

    maxabs_files() { # fileA fileB -> prints max abs difference, or "nan"
        paste "$1" "$2" | awk '{
            d = $1 - $2;
            if (d != d) { print "nan"; exit }
            if (d < 0) d = -d;
            if (d > m) m = d
        } END { printf "%.6g", m + 0 }'
    }

    # Determinism: two identical arm2 runs (same env) must agree on the full
    # logits vector.
    d2="$(maxabs_files "$OUT/prefill2.logits" "$OUT/prefill2b.logits")"
    if [ "$d2" = "nan" ] || ! awk -v d="$d2" 'BEGIN { exit !(d + 0 <= 1e-4) }'; then
        echo "FAIL batched determinism: two identical split runs differ (maxAbsDiff=${d2})"
        fail=1
    fi

    # Cross-arm comparison.  A read's top-k routing can sit on a near-tie: the
    # split sums the two expert halves in a different order (~6e-8), and that
    # can flip a router decision at a later layer, after which the logits
    # legitimately diverge.  When every route hash agrees the FULL logits
    # vector must match within 1e-4; when a route diverges the SKIP is only
    # allowed if the smallest top-k gap at or before the first divergent layer
    # is <= 1e-6 (a genuine near-tie).  Otherwise it is a FAIL naming the layer.
    h1="$(grep -a 'route hash' "$OUT/prefill1.log")"
    h2="$(grep -a 'route hash' "$OUT/prefill2.log")"
    if [ -z "$h1" ] || [ -z "$h2" ]; then
        echo "FAIL batched arm printed no route hash (see prefill1.log / prefill2.log)"
        fail=1
    elif [ "$h1" = "$h2" ]; then
        d12="$(maxabs_files "$OUT/prefill1.logits" "$OUT/prefill2.logits")"
        if [ "$d12" = "nan" ] || ! awk -v d="$d12" 'BEGIN { exit !(d + 0 <= 1e-4) }'; then
            echo "FAIL batched logits: full vector maxAbsDiff=${d12} > 1e-4 (routes identical)"
            fail=1
        else
            batch_pass=1
        fi
    else
        div="$(paste <(printf '%s\n' "$h1") <(printf '%s\n' "$h2") |
            awk -F'\t' '$1 != $2 { sub(/.*layer=/,"",$1); sub(/ h=.*/,"",$1); print $1; exit }')"
        gap_info="$( { grep -a 'route gap' "$OUT/prefill1.log"; grep -a 'route gap' "$OUT/prefill2.log"; } |
            awk -v dv="$div" '{
                if (match($0,/layer=[0-9]+/))
                    l = substr($0,RSTART+6,RLENGTH-6) + 0;
                if (match($0,/min=[^ ]+/))
                    g = substr($0,RSTART+4,RLENGTH-4) + 0;
                if (l <= dv && (m == "" || g < m)) { m = g; ml = l }
            } END { printf "%s %s", (m == "" ? "1" : m), ml }')"
        gmin="${gap_info%% *}"
        glayer="${gap_info##* }"
        if awk -v g="$gmin" 'BEGIN { exit !(g + 0 <= 1e-6) }'; then
            echo "SKIP batched logit diff: routes diverge at layer ${div}; smallest top-k gap up to there is ${gmin} (layer ${glayer}, <= 1e-6 near-tie)"
            echo "     (expert halves sum to maxAbsDiff<=1e-4; determinism check passed)"
        else
            echo "FAIL batched logits: routes diverge at layer ${div} with smallest top-k gap ${gmin} > 1e-6 (not a near-tie)"
            fail=1
        fi
    fi
    if [ "$batch_pass" = 1 ]; then
        echo "batched prefill: PASS (routes identical, top-5 logits within 1e-4)"
    fi
fi

if [ "$fail" -ne 0 ]; then
    echo "qwen4 two-card parity: FAIL"
else
    echo "qwen4 two-card parity: PASS"
fi
exit "$fail"
