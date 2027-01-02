#!/usr/bin/env bash
# nemotron_cascade_ab.sh — interleaved TinyCoder vs llama.cpp on
# NVIDIA Nemotron-Cascade-14B-Thinking Q4_K_M (qwen3 dense).
#
# Runs the canonical GPU pp512/tg128 row and the CPU pp16/tg1 row in alternating
# pairs, so session drift affects both engines equally.  The text gates run
# first: a throughput number only exists if the checkpoint answers on the same
# tree.  The default entry gates the resident CUDA dense path, the cpu entry the
# CPU reference.
#
# The checkpoint is built by scripts/convert_nemotron_cascade_gguf.sh from the
# official bf16 snapshot.  The baseline is stock llama.cpp (the checkout's
# build-cuda for the GPU row, build-cpu for the CPU row); qwen3 is a mainline
# architecture.
#
# Usage:
#   ./scripts/nemotron_cascade_ab.sh [<Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf>] [pairs]
#
# Environment:
#   TINYCODER_BENCH      tinycoder_bench path (default: ./build-release/benchmarks/...)
#   TEST_BIN             tinycoder_test path  (default: ./build-release/unit_tests/...)
#   LLAMA_BENCH_CUDA     llama-bench CUDA build (default: ~/git/llama.cpp/build-cuda/bin/llama-bench)
#   LLAMA_BENCH_CPU      llama-bench CPU build  (default: ~/git/llama.cpp/build-cpu/bin/llama-bench)
#   THREADS              thread count           (default: 36)
#   SKIP_GATE=1          skip the text gates (diagnostic only; not a publishable run)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf}"
PAIRS="${2:-3}"
BENCH="${TINYCODER_BENCH:-$ROOT/build-release/benchmarks/tinycoder_bench}"
TEST_BIN="${TEST_BIN:-$ROOT/build-release/unit_tests/tinycoder_test}"
LLAMA_BENCH_CUDA="${LLAMA_BENCH_CUDA:-$HOME/git/llama.cpp/build-cuda/bin/llama-bench}"
LLAMA_BENCH_CPU="${LLAMA_BENCH_CPU:-$HOME/git/llama.cpp/build-cpu/bin/llama-bench}"
THREADS="${THREADS:-36}"

[ -x "$BENCH" ] || { echo "missing $BENCH (Release build)" >&2; exit 2; }
[ -x "$TEST_BIN" ] || { echo "missing $TEST_BIN" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "missing checkpoint $MODEL" >&2; exit 2; }
for b in "$LLAMA_BENCH_CUDA" "$LLAMA_BENCH_CPU"; do
    [ -x "$b" ] || { echo "missing llama-bench $b (set LLAMA_BENCH_CUDA/CPU)" >&2; exit 2; }
done

# Do not inherit a global GPU opt-out from the caller; each row sets its own
# environment.
unset TINYCODER_GPU

if [ "${SKIP_GATE:-0}" != "1" ]; then
    echo "== text gates (Cascade rows) =="
    if ! TEST_BIN="$TEST_BIN" "$ROOT/scripts/text_gate.sh" "nemotron cascade 14b q4_k_m"; then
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
#   | qwen3 14B Q4_K - Medium | ... | CUDA | -1 | pp512 | 1291.24 ± 0.00 |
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

    read -r pp tg <<<"$(tc_run "TINYCODER_GPU=0 TINYCODER_NUMA=off" 16 1)"
    record "TinyCoder CPU" "pp16/tg1" "$pp" "$tg"
    read -r pp tg <<<"$(llama_run "$LLAMA_BENCH_CPU" 16 1)"
    record "llama.cpp CPU" "pp16/tg1" "$pp" "$tg"
done

# The decode default includes n-gram speculation; print the base GPU row too
# (the method paragraph's TINYCODER_SPEC=0 footnote).
read -r pp tg <<<"$(tc_run "TINYCODER_SPEC=0" 512 128)"
echo
echo "GPU base (TINYCODER_SPEC=0): pp512 $pp tok/s, tg128 $tg tok/s"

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
