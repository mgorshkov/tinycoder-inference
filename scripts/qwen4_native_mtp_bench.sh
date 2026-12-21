#!/usr/bin/env bash
# qwen4_native_mtp_bench.sh -- canonical Stage 1 native-MTP measurement for the
# Qwen4-35B-A3B qwen4exp GPU path.
#
# Six arms, each the canonical protocol
#   tinycoder_bench --model <qwen4 part1> --gpu --n-prompts 512 --n-gen 128 \
#     --reps 1 --threads 36
# on the current two-card/default setup, three serial runs per arm:
#   plain       TINYCODER_SPEC=0
#   default     default spec (N-gram)
#   native MTP  TINYCODER_SPEC_DRAFTER=mtp
# each with TINYCODER_QWEN4_GPU_HEAD=0 and =1.
#
# The parity script runs first; a parity failure stops the measurement.  The
# pre-existing qwen4 batched-prefill text gate is recorded for both head arms,
# not treated as a Stage 1 success gate (see the Stage 1 design).  The script
# writes env.txt, runs.tsv, summary.tsv, the per-run logs and the text-gate
# logs under OUT, and never writes a benchmark row.
#
#   scripts/qwen4_native_mtp_bench.sh [build-dir]
#   OUT=/tmp/qwen4_mtp RUNS=3 scripts/qwen4_native_mtp_bench.sh
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1

BUILD="${1:-build-release}"
BENCH="${BUILD}/benchmarks/tinycoder_bench"
TEST_BIN="${BUILD}/unit_tests/tinycoder_test"
MODEL="${QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
OUT="${OUT:-${TMPDIR:-/tmp}/qwen4_native_mtp_bench}"
RUNS="${RUNS:-3}"
GPUS="${TINYCODER_GPUS:-0}"
PARITY="./scripts/qwen4_gpu_head_parity.sh"

[ -x "$BENCH" ] || { echo "missing ${BENCH}" >&2; exit 1; }
[ -x "$TEST_BIN" ] || { echo "missing ${TEST_BIN}" >&2; exit 1; }
[ -e "$MODEL" ] || { echo "missing ${MODEL}" >&2; exit 1; }
[ -x "$PARITY" ] || { echo "missing ${PARITY}" >&2; exit 1; }
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "no visible CUDA device (nvidia-smi not found)" >&2
    exit 1
fi
if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "no visible CUDA device (nvidia-smi failed)" >&2
    exit 1
fi
mkdir -p "$OUT"

idle() {
    for _ in $(seq 1 240); do
        if ! pgrep -x tinycoder_bench >/dev/null 2>&1 &&
           ! pgrep -x tinycoder_test >/dev/null 2>&1; then
            return 0
        fi
        sleep 5
    done
    echo "GPU never went idle" >&2
    return 1
}

{
    echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "build=${BUILD}"
    echo "model=${MODEL}"
    echo "runs=${RUNS}"
    echo "TINYCODER_GPUS=${GPUS}"
    echo "TINYCODER_QWEN4_GPU_CACHE_MB=${TINYCODER_QWEN4_GPU_CACHE_MB:-<unset/adaptive>}"
    echo "TINYCODER_QWEN4_GRAPH=${TINYCODER_QWEN4_GRAPH:-<unset/default-on>}"
    echo "TINYCODER_QWEN4_TOKEN_FRONT_DEV=${TINYCODER_QWEN4_TOKEN_FRONT_DEV:-<unset/default>}"
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version \
        --format=csv,noheader 2>/dev/null || true
} > "$OUT/env.txt"

if ! idle; then exit 1; fi
if ! QWEN4_MODEL="$MODEL" "$PARITY" "$BUILD" > "$OUT/parity.log" 2>&1; then
    echo "FAIL parity -- no measurement from this tree"
    tail -20 "$OUT/parity.log"
    exit 1
fi
echo "PASS parity"

text_gate() { # head-env
    local head="$1"
    if ! idle; then return 1; fi
    env -u TINYCODER_SPEC -u TINYCODER_SPEC_DRAFTER \
        -u TINYCODER_SPEC_K -u TINYCODER_SPEC_MIN_N -u TINYCODER_SPEC_MAX_N \
        -u TINYCODER_SPEC_DBG TINYCODER_GPUS="$GPUS" \
        TINYCODER_QWEN4_GPU_HEAD="$head" TEST_BIN="$TEST_BIN" \
        ./scripts/text_gate.sh qwen4 > "$OUT/text_gate_head${head}.log" 2>&1
    echo $?
}

tg_off="$(text_gate 0)"
tg_on="$(text_gate 1)"
echo "text_gate head-off exit=${tg_off} (known pre-existing batch-prefill failure unless 0)"
echo "text_gate head-on  exit=${tg_on} (known pre-existing batch-prefill failure unless 0)"

RUNS_FILE="$OUT/runs.tsv"
printf 'arm\tmode\thead\trun\trc\tpp512\ttg128\tgpu_head_target_token\tgpu_head_target_batch\tgpu_head_mtp\tgraph_captures\tlog\n' > "$RUNS_FILE"

run_one() { # arm, mode, head-env, run
    local arm="$1" mode="$2" head="$3" run="$4"
    local log="$OUT/${arm}_run${run}.log"
    local pp tg rc
    local spec_extra=()
    case "$mode" in
        plain) spec_extra=(TINYCODER_SPEC=0) ;;
        ngram) spec_extra=() ;;
        mtp) spec_extra=(TINYCODER_SPEC_DRAFTER=mtp) ;;
    esac
    if ! idle; then return 1; fi
    env -u TINYCODER_SPEC -u TINYCODER_SPEC_DRAFTER \
        -u TINYCODER_SPEC_K -u TINYCODER_SPEC_MIN_N -u TINYCODER_SPEC_MAX_N \
        -u TINYCODER_SPEC_DBG -u TINYCODER_QWEN4_GPU_PROF \
        TINYCODER_GPUS="$GPUS" TINYCODER_QWEN4_GPU_HEAD="$head" \
        ${spec_extra[@]+"${spec_extra[@]}"} \
        "$BENCH" --model "$MODEL" --gpu --n-prompts 512 --n-gen 128 \
        --reps 1 --threads 36 > "$log" 2>&1
    rc=$?
    pp=$(grep -a -o -E 'pp512 \| (36 threads \| )?[0-9.]+' "$log" | head -1 | awk '{print $NF}')
    tg=$(grep -a -o -E 'tg128 \| (36 threads \| )?[0-9.]+' "$log" | head -1 | awk '{print $NF}')
    local ht hb hm gc
    ht=$(grep -ac '\[qwen4\] gpu head: target token' "$log" || true)
    hb=$(grep -ac '\[qwen4\] gpu head: target batch' "$log" || true)
    hm=$(grep -ac '\[qwen4\] gpu head: mtp' "$log" || true)
    gc=$(grep -ac '\[qwen4\] token CUDA graph captured' "$log" || true)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$arm" "$mode" "$head" "$run" "$rc" "${pp:-}" "${tg:-}" \
        "$ht" "$hb" "$hm" "$gc" "$log" >> "$RUNS_FILE"
    return "$rc"
}

fail=0
for mode in plain ngram mtp; do
    for head in 0 1; do
        arm="${mode}_head${head}"
        for run in $(seq 1 "$RUNS"); do
            run_one "$arm" "$mode" "$head" "$run" || fail=1
        done
    done
done

awk -F'\t' 'NR > 1 && $5 == 0 {
        a = $1; n[a]++
        if (n[a] == 1) {
            ppmin[a] = $6; ppmax[a] = $6
            tgmin[a] = $7; tgmax[a] = $7
        }
        ppsum[a] += $6; tgsum[a] += $7
        if ($6 < ppmin[a]) ppmin[a] = $6
        if ($6 > ppmax[a]) ppmax[a] = $6
        if ($7 < tgmin[a]) tgmin[a] = $7
        if ($7 > tgmax[a]) tgmax[a] = $7
        order[++k] = a
    }
    END {
        print "arm\tn\tpp512_mean\tpp512_min\tpp512_max\ttg128_mean\ttg128_min\ttg128_max"
        for (i = 1; i <= k; i++) {
            a = order[i]
            if (seen[a]++) continue
            printf "%s\t%d\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\n", \
                a, n[a], ppsum[a]/n[a], ppmin[a], ppmax[a], \
                tgsum[a]/n[a], tgmin[a], tgmax[a]
        }
    }' "$RUNS_FILE" > "$OUT/summary.tsv"

echo "summary: ${OUT}/summary.tsv"
cat "$OUT/summary.tsv"
echo "text_gate head-off exit=${tg_off} (known pre-existing batch-prefill failure unless 0)"
echo "text_gate head-on  exit=${tg_on} (known pre-existing batch-prefill failure unless 0)"
if [ "$tg_off" != "$tg_on" ]; then
    echo "FAIL qwen4 text-gate status changed between head-off and head-on"
    fail=1
fi
echo "logs: ${OUT}"
exit "$fail"
