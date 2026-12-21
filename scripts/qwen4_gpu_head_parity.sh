#!/usr/bin/env bash
# qwen4_gpu_head_parity.sh -- the shared qwen4 GPU LM head must not change the
# target's greedy tokens.
#
# Fixed-prompt arms, each head-off and head-on:
#   spec off: only the target token head runs;
#   default N-gram: the prompt-prefill and any verification-batch head run;
#   native MTP (`TINYCODER_SPEC_DRAFTER=mtp`): the MTP head and target batch
#   heads run, with spec diagnostics recorded for both arms;
# plus one canonical default N-gram benchmark per head arm, which must show a
# verification batch (target batch rows=2+).
# Hard gates: runs exit 0, head-off/on [tokens] match, head-on logs the target
# token path (spec arm) and the target batch path (N-gram arm), and the
# canonical head-on run logs an N-row target batch.  The script refuses to run
# without a visible CUDA device; the no-GPU failure is not a pass.
#
#   scripts/qwen4_gpu_head_parity.sh [build-dir]
set -uo pipefail

BUILD="${1:-build-release}"
BENCH="${BUILD}/benchmarks/tinycoder_bench"
MODEL="${QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
OUT="${TMPDIR:-/tmp}/qwen4_gpu_head_parity"
PROMPT='Explain in three sentences why a database index makes reads faster, and name one case where it slows writes down. Give one concrete example with numbers.'
N_GEN="${QWEN4_PARITY_TOKENS:-16}"

[ -x "$BENCH" ] || { echo "missing ${BENCH}" >&2; exit 1; }
[ -e "$MODEL" ] || { echo "missing ${MODEL}" >&2; exit 1; }
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "no visible CUDA device (nvidia-smi not found)" >&2
    exit 1
fi
if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "no visible CUDA device (nvidia-smi failed)" >&2
    exit 1
fi
mkdir -p "$OUT"

run_arm() { # tag, head-env
    local tag="$1" head="$2"
    env TINYCODER_GPUS=0 TINYCODER_SPEC=0 TINYCODER_DUMP_TOKENS=1 \
        TINYCODER_QWEN4_GPU_HEAD="$head" \
        "$BENCH" --model "$MODEL" --gpu --prompt-text "$PROMPT" \
        --n-gen "$N_GEN" --reps 1 --threads 36 > "$OUT/$tag.log" 2>&1
    echo $?
}

run_ngram() { # tag, head-env
    local tag="$1" head="$2"
    env -u TINYCODER_SPEC -u TINYCODER_SPEC_DRAFTER \
        TINYCODER_GPUS=0 TINYCODER_DUMP_TOKENS=1 \
        TINYCODER_QWEN4_GPU_HEAD="$head" \
        "$BENCH" --model "$MODEL" --gpu --prompt-text "$PROMPT" \
        --n-gen "$N_GEN" --reps 1 --threads 36 > "$OUT/$tag.log" 2>&1
    echo $?
}

run_canonical() { # tag, head-env
    local tag="$1" head="$2"
    env -u TINYCODER_SPEC -u TINYCODER_SPEC_DRAFTER \
        TINYCODER_GPUS=0 TINYCODER_QWEN4_GPU_HEAD="$head" \
        "$BENCH" --model "$MODEL" --gpu --n-prompts 512 --n-gen 128 \
        --reps 1 --threads 36 > "$OUT/$tag.log" 2>&1
    echo $?
}

run_mtp() { # tag, head-env
    local tag="$1" head="$2"
    env -u TINYCODER_SPEC TINYCODER_SPEC_DRAFTER=mtp TINYCODER_SPEC_DBG=1 \
        TINYCODER_GPUS=0 TINYCODER_DUMP_TOKENS=1 \
        TINYCODER_QWEN4_GPU_HEAD="$head" \
        "$BENCH" --model "$MODEL" --gpu --prompt-text "$PROMPT" \
        --n-gen "$N_GEN" --reps 1 --threads 36 > "$OUT/$tag.log" 2>&1
    echo $?
}

spec_summary() { # log
    grep -a '^\[spec\]' "$1" | awk '
        { for (i = 1; i <= NF; i++) {
              if ($i ~ /^K=/) { split($i, k, "="); ksum += k[2] }
              if ($i ~ /^acc=/) { split($i, a, "="); acc += a[2] }
              if ($i ~ /^produced=/) { split($i, p, "="); prod += p[2] }
              steps++
          } }
        END { printf "steps=%d Ksum=%d acc=%d produced=%d", steps, ksum, acc, prod }'
}

rc_off="$(run_arm spec0_off 0)"
rc_on="$(run_arm spec0_on 1)"
ngram_rc_off="$(run_ngram ngram_off 0)"
ngram_rc_on="$(run_ngram ngram_on 1)"
canon_rc_off="$(run_canonical canonical_off 0)"
canon_rc_on="$(run_canonical canonical_on 1)"
mtp_rc_off="$(run_mtp mtp_off 0)"
mtp_rc_on="$(run_mtp mtp_on 1)"
toks_off="$(grep -a '\[tokens\]' "$OUT/spec0_off.log" | tail -1 | sed 's/.*\[tokens\]//')"
toks_on="$(grep -a '\[tokens\]' "$OUT/spec0_on.log" | tail -1 | sed 's/.*\[tokens\]//')"
ngram_toks_off="$(grep -a '\[tokens\]' "$OUT/ngram_off.log" | tail -1 | sed 's/.*\[tokens\]//')"
ngram_toks_on="$(grep -a '\[tokens\]' "$OUT/ngram_on.log" | tail -1 | sed 's/.*\[tokens\]//')"
mtp_toks_off="$(grep -a '\[tokens\]' "$OUT/mtp_off.log" | tail -1 | sed 's/.*\[tokens\]//')"
mtp_toks_on="$(grep -a '\[tokens\]' "$OUT/mtp_on.log" | tail -1 | sed 's/.*\[tokens\]//')"

fail=0
[ "$rc_off" = 0 ] || { echo "FAIL head-off exited $rc_off"; fail=1; }
[ "$rc_on" = 0 ] || { echo "FAIL head-on exited $rc_on"; fail=1; }
if [ -z "$toks_off" ] || [ -z "$toks_on" ]; then
    echo "FAIL a run printed no [tokens] line"
    fail=1
elif [ "$toks_off" != "$toks_on" ]; then
    echo "FAIL head-off/on tokens differ"
    printf '  off: %s\n  on : %s\n' "$toks_off" "$toks_on"
    fail=1
else
    echo "PASS head-off/on tokens match"
fi
if grep -qa '\[qwen4\] gpu head: target token rows=1' "$OUT/spec0_on.log"; then
    echo "PASS head-on logged the target-token GPU head"
else
    echo "FAIL head-on did not log '[qwen4] gpu head: target token rows=1'"
    fail=1
fi
if grep -qa '\[qwen4\] gpu head: target token rows=1' "$OUT/spec0_off.log"; then
    echo "FAIL head-off logged the target-token GPU head"
    fail=1
fi
for rc in "$ngram_rc_off" "$ngram_rc_on" "$canon_rc_off" "$canon_rc_on"; do
    [ "$rc" = 0 ] || { echo "FAIL an N-gram/canonical arm exited $rc"; fail=1; }
done
if [ -z "$ngram_toks_off" ] || [ -z "$ngram_toks_on" ]; then
    echo "FAIL a default N-gram arm printed no [tokens] line"
    fail=1
elif [ "$ngram_toks_off" != "$ngram_toks_on" ]; then
    echo "FAIL default N-gram head-off/on tokens differ"
    fail=1
else
    echo "PASS default N-gram head-off/on tokens match"
fi
if grep -qaE '\[qwen4\] gpu head: target batch rows=[0-9]+' "$OUT/ngram_on.log"; then
    echo "PASS N-gram head-on logged a target-batch head"
else
    echo "FAIL N-gram head-on did not log a target-batch head with rows"
    fail=1
fi
if grep -qaE '\[qwen4\] gpu head: target batch rows=[0-9]+' "$OUT/ngram_off.log"; then
    echo "FAIL N-gram head-off logged a target-batch GPU head"
    fail=1
fi
if grep -qaE '\[qwen4\] gpu head: target batch rows=([2-9]|[1-9][0-9]+)' "$OUT/canonical_on.log"; then
    echo "PASS canonical head-on logged an N-row verification batch"
else
    echo "FAIL canonical head-on did not log a verification-batch head (rows>=2)"
    fail=1
fi
for rc in "$mtp_rc_off" "$mtp_rc_on"; do
    [ "$rc" = 0 ] || { echo "FAIL a native MTP arm exited $rc"; fail=1; }
done
if [ -z "$mtp_toks_off" ] || [ -z "$mtp_toks_on" ]; then
    echo "FAIL a native MTP arm printed no [tokens] line"
    fail=1
elif [ "$mtp_toks_off" != "$mtp_toks_on" ]; then
    echo "FAIL native MTP head-off/on final tokens differ"
    fail=1
else
    echo "PASS native MTP head-off/on final tokens match"
fi
if grep -qa '\[qwen4\] gpu head: mtp rows=1' "$OUT/mtp_on.log"; then
    echo "PASS native MTP head-on logged the MTP GPU head"
else
    echo "FAIL native MTP head-on did not log '[qwen4] gpu head: mtp rows=1'"
    fail=1
fi
if grep -qa '\[qwen4\] gpu head: mtp rows=1' "$OUT/mtp_off.log"; then
    echo "FAIL native MTP head-off logged the MTP GPU head"
    fail=1
fi
echo "native MTP spec counts (head-off): $(spec_summary "$OUT/mtp_off.log")"
echo "native MTP spec counts (head-on ): $(spec_summary "$OUT/mtp_on.log")"
echo "logs: ${OUT}"
exit "$fail"
