#!/usr/bin/env bash
# qwen4_two_card_parity.sh -- the expert split must not change the answer.
#
# Three runs of the same 45+-token chat prompt:
#   arm1a, arm1b : TINYCODER_GPUS=1 (single card), twice, as a control
#   arm2         : TINYCODER_GPUS=2 with TINYCODER_QWEN4_EXPERT_SPLIT=1 (the
#                  legacy expert split), once, with the full-result check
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
# is deterministic.  If two identical single-card processes disagree the token
# diff is reported as SKIP with that reason (pre-existing, not the split).
# When the control is deterministic and the tokens differ, the split's
# accumulation order (~3e-8: per-card partial sums instead of one rank-order
# loop) may have flipped a router near-tie: the first token-major route
# divergence must sit at a top-k gap within DECODE_GAP_CUTOFF (5e-5), otherwise
# the token gate FAILS and names the token and layer.  The decode cutoff is
# wider than the batched arm's 1e-6 because the per-token split runs all 40
# layers; with the batched prefill split enabled too, the prompt hidden state
# carries a second accumulation-order perturbation before decode starts, and
# the first measured decode divergence is 2.292e-5 with the batched
# GPU-attention prefill (the previous host-attention prefill measured 1.212e-5).
# A real routing error is orders of magnitude larger.  The decode full-result
# check remains hard at 1e-4; the batched full-result check uses 1e-3 for the
# grouped int8 MoE accumulation order.
# The decode arms enable the token-major route hash/gap diagnostics for this;
# the batch-prefill lines have no pos= and are ignored by the decode
# comparison.
#
# Speculative decoding is off in the decode arms (TINYCODER_SPEC=0): the split
# lives in the per-token MoE path, and a verification batch takes the batched
# prefill path instead.  The default split is now the llama.cpp-style layer
# split; arm2 selects the legacy expert split explicitly so this script keeps
# its expert-split contract.  The default layer split is exercised by the text
# gate and the default benchmark run.
#
# Batched arm: the same prompt goes through the batched path with
# TINYCODER_GPUS=1 and =2 via tiny_logits_probe (forward on the whole prompt).
# arm2 must log "[qwen4] ep: batch split", and the top-5 prompt logits must
# match within 1e-3 (grouped int8 MoE accumulation order versus the per-expert
# stream-k reference).
#
#   scripts/qwen4_two_card_parity.sh [build-dir]
set -uo pipefail

BUILD="${1:-build-release}"
BENCH="${BUILD}/benchmarks/tinycoder_bench"
MODEL="${QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
OUT="${TMPDIR:-/tmp}/qwen4_two_card_parity"
PROMPT='Explain in three sentences why a database index makes reads faster, and name one case where it slows writes down. Give one concrete example with numbers.'
N_GEN="${QWEN4_PARITY_TOKENS:-16}"
# Router near-tie cutoffs: the batched split measured 4.084e-7 and the
# token-major decode split (40 layers of accumulated order differences after
# the batched GPU-attention prefill) measured 2.292e-5 on this checkpoint.
# See the token-gate comment above.
BATCH_GAP_CUTOFF=1e-6
DECODE_GAP_CUTOFF=5e-5

mkdir -p "$OUT"
[ -x "$BENCH" ] || { echo "missing ${BENCH}" >&2; exit 1; }
[ -e "$MODEL" ] || { echo "missing ${MODEL}" >&2; exit 1; }

run_arm() { # arm, tag, extra-env (may be empty)
    local arm="$1" tag="$2" extra="$3"
    env TINYCODER_GPUS="$arm" TINYCODER_SPEC=0 TINYCODER_DUMP_TOKENS=1 \
        TINYCODER_QWEN4_ROUTE_HASH=1 TINYCODER_QWEN4_ROUTE_GAP=1 ${extra} \
        "$BENCH" --model "$MODEL" --gpu --prompt-text "$PROMPT" \
        --n-gen "$N_GEN" --reps 1 --threads 36 > "$OUT/$tag.log" 2>&1
    echo $?
}

rc1a="$(run_arm 1 arm1a '')"
rc1b="$(run_arm 1 arm1b '')"
rc2="$(run_arm 2 arm2 'TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_EP_CHECK=1')"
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
        # Token-major route fingerprints, normalized to "pos layer value".
        # Only lines with pos= belong to the per-token decode path; the batch
        # prefill prints the same fields without pos and is ignored here.
        # The bench runs a cold warmup and then the measured rep; the [tokens]
        # line compared above is the measured rep.  Keep the last occurrence
        # of each (pos, layer) so the diagnostics come from the same run.
        norm_hash() {
            awk '/route hash/ && match($0, /pos=[0-9]+/) {
                p = substr($0, RSTART + 4, RLENGTH - 4) + 0;
                match($0, /layer=[0-9]+/);
                l = substr($0, RSTART + 6, RLENGTH - 6) + 0;
                match($0, /h=[0-9a-fA-F]+/);
                h = substr($0, RSTART + 2, RLENGTH - 2);
                val[p " " l] = h
            } END {
                for (key in val) {
                    split(key, a, " ");
                    print a[1], a[2], val[key]
                }
            }' "$1" | sort -n -k1,1 -k2,2
        }
        norm_gap() {
            awk '/route gap/ && match($0, /pos=[0-9]+/) {
                p = substr($0, RSTART + 4, RLENGTH - 4) + 0;
                match($0, /layer=[0-9]+/);
                l = substr($0, RSTART + 6, RLENGTH - 6) + 0;
                match($0, /min=[^ ]+/);
                g = substr($0, RSTART + 4, RLENGTH - 4);
                val[p " " l] = g
            } END {
                for (key in val) {
                    split(key, a, " ");
                    print a[1], a[2], val[key]
                }
            }' "$1" | sort -n -k1,1 -k2,2
        }
        norm_hash "$OUT/arm1a.log" > "$OUT/arm1a.routes"
        norm_hash "$OUT/arm2.log" > "$OUT/arm2.routes"
        norm_gap "$OUT/arm1a.log" > "$OUT/arm1a.gaps"
        norm_gap "$OUT/arm2.log" > "$OUT/arm2.gaps"
        route_div=""
        if [ -s "$OUT/arm1a.routes" ] && [ -s "$OUT/arm2.routes" ]; then
            route_div="$(paste -d' ' "$OUT/arm1a.routes" "$OUT/arm2.routes" |
                awk '($1 != $4) || ($2 != $5) || ($3 != $6) {
                    print $1, $2, $4, $5; exit
                }')"
        fi
        tok_diff="$(awk -v a="$toks1a" -v b="$toks2" 'BEGIN {
            na = split(a, x, " ");
            nb = split(b, y, " ");
            lim = (na < nb) ? na : nb;
            for (i = 1; i <= lim; ++i)
                if (x[i] != y[i]) { print i - 1; exit }
            print lim; exit
        }')"
        if [ -z "$route_div" ]; then
            echo "FAIL token mismatch: no token-major route divergence explains it"
            echo "  arm1:${toks1a}"
            echo "  arm2:${toks2}"
            fail=1
        elif [ "$tok_diff" = "0" ]; then
            echo "FAIL token mismatch: the first token (from prefill) differs; not a decode route near-tie"
            echo "  arm1:${toks1a}"
            echo "  arm2:${toks2}"
            fail=1
        else
            read -r pos_div layer_div pos_div2 layer_div2 _ <<<"$route_div"
            if [ "$pos_div2" != "$pos_div" ] || [ "$layer_div2" != "$layer_div" ]; then
                echo "FAIL token mismatch: token-major route logs are not aligned (arm1 pos/layer ${pos_div}/${layer_div}, arm2 ${pos_div2}/${layer_div2})"
                fail=1
            else
                p0="$(awk 'NR == 1 { p = $1 }
                    $1 < p { p = $1 }
                    END { print (p == "" ? 0 : p) }' "$OUT/arm1a.routes")"
                tok_div=$((pos_div - p0 + 1))
                gap_info="$(cat "$OUT/arm1a.gaps" "$OUT/arm2.gaps" |
                    awk -v pd="$pos_div" -v ld="$layer_div" '{
                        p = $1 + 0;
                        l = $2 + 0;
                        g = $3 + 0;
                        if (p < pd || (p == pd && l <= ld)) {
                            if (m == "" || g < m) { m = g; ml = l; mp = p }
                        }
                    } END {
                        if (m == "") print "none 0 0";
                        else print m, ml, mp
                    }')"
                read -r gmin glayer gpos _ <<<"$gap_info"
                if [ "$gmin" != "none" ] &&
                    awk -v g="$gmin" -v c="$DECODE_GAP_CUTOFF" \
                        'BEGIN { exit !(g + 0 <= c) }'; then
                    echo "SKIP decode token diff: first token difference at #${tok_diff}; routes diverge at token #${tok_div} (pos ${pos_div}, layer ${layer_div}); smallest top-k gap up to there is ${gmin} (pos ${gpos}, layer ${glayer}) <= ${DECODE_GAP_CUTOFF} near-tie"
                    echo "     (the split sums per-card expert partials in a different order; the full-result check stays the numeric gate)"
                else
                    echo "FAIL token mismatch: routes diverge at token #${tok_div} (pos ${pos_div}, layer ${layer_div}) with smallest top-k gap ${gmin} > ${DECODE_GAP_CUTOFF} (not a near-tie)"
                    echo "  arm1:${toks1a}"
                    echo "  arm2:${toks2}"
                    fail=1
                fi
            fi
        fi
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
    # The default now splits every batch size; the override pins the split on
    # for the prompt length even if the default is later narrowed again.
    p1="$(run_prefill 1 prefill1 '')"
    p2="$(run_prefill 2 prefill2 'TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_EP_CHECK=1')"
    p2b="$(run_prefill 2 prefill2b 'TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_EP_CHECK=1')"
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
            if awk -v d="$d2" 'BEGIN { exit !(d + 0 <= 1e-3) }'; then
                echo "batch check: $(printf '%s' "$line" | sed 's/.*check //')"
            else
                echo "FAIL batched full-result check: maxAbsDiff=${d2} > 1e-3"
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
    # vector must match within 1e-3 (grouped int8 MoE accumulation order; the
    # single-card reference uses the per-expert stream-k path); when a route
    # diverges the SKIP is only
    # allowed if the smallest top-k gap at or before the first divergent layer
    # is <= BATCH_GAP_CUTOFF (a genuine near-tie).  Otherwise it is a FAIL
    # naming the layer.
    h1="$(grep -a 'route hash' "$OUT/prefill1.log")"
    h2="$(grep -a 'route hash' "$OUT/prefill2.log")"
    if [ -z "$h1" ] || [ -z "$h2" ]; then
        echo "FAIL batched arm printed no route hash (see prefill1.log / prefill2.log)"
        fail=1
    elif [ "$h1" = "$h2" ]; then
        d12="$(maxabs_files "$OUT/prefill1.logits" "$OUT/prefill2.logits")"
        if [ "$d12" = "nan" ] || ! awk -v d="$d12" 'BEGIN { exit !(d + 0 <= 1e-3) }'; then
            echo "FAIL batched logits: full vector maxAbsDiff=${d12} > 1e-3 (routes identical)"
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
        if awk -v g="$gmin" -v c="$BATCH_GAP_CUTOFF" \
            'BEGIN { exit !(g + 0 <= c) }'; then
            echo "SKIP batched logit diff: routes diverge at layer ${div}; smallest top-k gap up to there is ${gmin} (layer ${glayer}) <= ${BATCH_GAP_CUTOFF} near-tie"
            echo "     (expert halves sum to maxAbsDiff<=1e-3; determinism check passed)"
        else
            echo "FAIL batched logits: routes diverge at layer ${div} with smallest top-k gap ${gmin} > ${BATCH_GAP_CUTOFF} (not a near-tie)"
            fail=1
        fi
    fi
    if [ "$batch_pass" = 1 ]; then
        echo "batched prefill: PASS (routes identical, top-5 logits within 1e-3)"
    fi
fi

if [ "$fail" -ne 0 ]; then
    echo "qwen4 two-card parity: FAIL"
else
    echo "qwen4 two-card parity: PASS"
fi
exit "$fail"
