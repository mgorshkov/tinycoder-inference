#!/usr/bin/env bash
# dory_ab.sh — interleaved TinyCoder vs llama.cpp on NVIDIA-Nemotron-Labs Dory2.0-4B Q4_K_M.
#
# Runs the canonical GPU pp512/tg128 row and the CPU pp16/tg1 row in alternating
# pairs, so session drift affects both engines equally.  The text gate runs
# first: a throughput number only exists if the checkpoint answers on the same
# tree.
#
# Baseline provenance: llama.cpp's Dory branch (`shan18/llama.cpp`,
# `nemotron-academia` at c7a2009584dce855eb7dece379010e89f1ceb521) is required;
# stock llama.cpp cannot load dory2.  The script needs its CUDA build for the
# GPU row and its CPU build for the CPU row.
#
# Usage:
#   ./scripts/dory_ab.sh [<Dory2.0-4B-Q4_K_M.gguf>] [pairs]
#
# Environment:
#   TINYCODER_BENCH      tinycoder_bench path (default: ./build-release/benchmarks/...)
#   TEST_BIN             tinycoder_test path  (default: ./build-release/unit_tests/...)
#   LLAMA_BENCH_CUDA     llama-bench CUDA build (default: ~/git/llama-dory/build-cuda/bin/llama-bench)
#   LLAMA_BENCH_CPU      llama-bench CPU build  (default: ~/git/llama-dory/build/bin/llama-bench)
#   THREADS              thread count           (default: 36)
#   SKIP_GATE=1          skip the text gate (diagnostic only; not a publishable run)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-/data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf}"
PAIRS="${2:-3}"
BENCH="${TINYCODER_BENCH:-$ROOT/build-release/benchmarks/tinycoder_bench}"
TEST_BIN="${TEST_BIN:-$ROOT/build-release/unit_tests/tinycoder_test}"
LLAMA_BENCH_CUDA="${LLAMA_BENCH_CUDA:-$HOME/git/llama-dory/build-cuda/bin/llama-bench}"
LLAMA_BENCH_CPU="${LLAMA_BENCH_CPU:-$HOME/git/llama-dory/build/bin/llama-bench}"
THREADS="${THREADS:-36}"

[ -x "$BENCH" ] || { echo "missing $BENCH (Release build)" >&2; exit 2; }
[ -x "$TEST_BIN" ] || { echo "missing $TEST_BIN" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "missing checkpoint $MODEL" >&2; exit 2; }
for b in "$LLAMA_BENCH_CUDA" "$LLAMA_BENCH_CPU"; do
    [ -x "$b" ] || { echo "missing llama-bench $b (set LLAMA_BENCH_CUDA/CPU)" >&2; exit 2; }
done

# Do not inherit a Dory/global GPU opt-out from the caller; each row sets its
# own environment.
unset TINYCODER_DORY_GPU TINYCODER_GPU

if [ "${SKIP_GATE:-0}" != "1" ]; then
    echo "== text gate (Dory row) =="
    if ! TEST_BIN="$TEST_BIN" "$ROOT/scripts/text_gate.sh" dory2; then
        echo "text gate failed; refusing to report throughput" >&2
        exit 1
    fi
fi

TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
record() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >>"$TMP"; }

# tinycoder_bench summary:
#   tg128 | 36 threads | 44.65 +/- n/a tok/s | ... || pp512 | 1,543.1 +/- n/a tok/s | ...
tc_run() { # $1 = env string, $2 = n-prompts, $3 = n-gen
    local envs="$1" pp="$2" tg="$3"
    # shellcheck disable=SC2086
    env $envs "$BENCH" --model "$MODEL" --n-prompts "$pp" --n-gen "$tg" \
        --threads "$THREADS" --reps 1 2>/dev/null |
        awk '
            $1 ~ /^tg[0-9]+$/ && $2 == "|" {
                k = 0
                for (i = 1; i <= NF; ++i) {
                    if ($i == "tok/s") {
                        if (++k == 1) tgv = $(i - 3)
                        else          ppv = $(i - 3)
                    }
                }
                gsub(/,/, "", ppv)
                if (ppv == "" || tgv == "") print "nan nan"
                else                        printf "%.2f %.2f\n", ppv, tgv
                exit
            }'
}

# llama-bench row:
#   | dory2 4B Q4_K - Medium | ... | CUDA | -1 | pp512 | 1291.24 ± 0.00 |
llama_run() { # $1 = build, $2 = n-prompts, $3 = n-gen
    local bin="$1" pp="$2" tg="$3"
    "$bin" -m "$MODEL" -p "$pp" -n "$tg" -t "$THREADS" -r 1 2>/dev/null |
        awk -v pp="pp$pp" -v tg="tg$tg" '
            {
                for (i = 1; i <= NF; ++i) {
                    if ($i == pp) ppv = $(i + 2)
                    if ($i == tg) tgv = $(i + 2)
                }
            }
            END {
                if (ppv == "" || tgv == "") print "nan nan"
                else                        printf "%.2f %.2f\n", ppv, tgv
            }'
}

for p in $(seq 1 "$PAIRS"); do
    echo "== pair $p/$PAIRS =="

    read -r pp tg <<<"$(tc_run "" 512 128)"
    record "TinyCoder GPU" "pp512/tg128" "$pp" "$tg"
    read -r pp tg <<<"$(llama_run "$LLAMA_BENCH_CUDA" 512 128)"
    record "llama.cpp CUDA" "pp512/tg128" "$pp" "$tg"

    read -r pp tg <<<"$(tc_run "TINYCODER_GPU=0 TINYCODER_DORY_GPU=0 TINYCODER_NUMA=off" 16 1)"
    record "TinyCoder CPU" "pp16/tg1" "$pp" "$tg"
    read -r pp tg <<<"$(llama_run "$LLAMA_BENCH_CPU" 16 1)"
    record "llama.cpp CPU" "pp16/tg1" "$pp" "$tg"
done

echo
echo "mean [min-max] over $PAIRS interleaved pair(s), tok/s"
awk -F'\t' '
    {
        key = $1 "|" $2
        if (!(key in seen)) { seen[key] = 1; order[++n] = key }
        k = n_of[key]++
        spp[key] += $3; stg[key] += $4
        if (k == 0 || $3 < minpp[key]) minpp[key] = $3
        if (k == 0 || $3 > maxpp[key]) maxpp[key] = $3
        if (k == 0 || $4 < mintg[key]) mintg[key] = $4
        if (k == 0 || $4 > maxtg[key]) maxtg[key] = $4
    }
    END {
        printf "%-16s %-14s %10s %10s\n", "engine", "protocol", "pp", "tg"
        for (i = 1; i <= n; ++i) {
            key = order[i]; split(key, a, "|")
            c = n_of[key]
            printf "%-16s %-14s %7.2f [%6.2f-%6.2f] %7.2f [%6.2f-%6.2f]\n",
                   a[1], a[2], spp[key] / c, minpp[key], maxpp[key],
                   stg[key] / c, mintg[key], maxtg[key]
        }
    }' "$TMP"
