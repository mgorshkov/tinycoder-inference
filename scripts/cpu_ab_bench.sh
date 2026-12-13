#!/usr/bin/env bash
# cpu_ab_bench.sh — interleaved CPU comparison of this engine and llama.cpp
# on one checkpoint, in one window.
#
# The two columns of a row in benchmarks/cpu/ must come from the same host
# state: this machine is shared and the same binary reads tens of percent
# differently in different windows.  The script therefore alternates the two
# engines for N rounds instead of running each one separately.
#
#   scripts/cpu_ab_bench.sh -m <model.gguf> [-p 16 -n 1] [-t 36] [-r 3]
#       [--tiny <tinycoder_bench>] [--llama <llama-bench>]
#
#   -p / -n   prompt and generated tokens: 16 / 1 is the CPU table's
#             diagnostic, 512 / 128 the canonical protocol.
#   -r        rounds; each round is one `--reps 1` process of this engine and
#             one `llama-bench -r 3` call.
#
# Every sample is printed, then the min..max range of each (engine, metric).
# Exit status is non-zero if any sample is missing, so a failed run cannot
# read as a clean table.
set -uo pipefail

model=""
tiny="./build-cpu/benchmarks/tinycoder_bench"
llama="${LLAMA_BENCH:-$HOME/git/llama.cpp/build/bin/llama-bench}"
threads=36
rounds=3
np=16
ng=1

while [ $# -gt 0 ]; do
    case "$1" in
        -m) model="$2"; shift 2 ;;
        -p) np="$2"; shift 2 ;;
        -n) ng="$2"; shift 2 ;;
        -t) threads="$2"; shift 2 ;;
        -r) rounds="$2"; shift 2 ;;
        --tiny) tiny="$2"; shift 2 ;;
        --llama) llama="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

[ -n "$model" ] && [ -f "$model" ] || { echo "model not found: $model" >&2; exit 2; }
[ -x "$tiny" ] || { echo "tinycoder_bench not executable: $tiny" >&2; exit 2; }
[ -x "$llama" ] || { echo "llama-bench not executable: $llama" >&2; exit 2; }

export TINYCODER_GPU=0
export TINYCODER_NUMA=off

# The checkpoint is read once before the first round, so no round is an NFS
# read: the table records runs with the file already in the page cache.
# On a two-socket box the pages land on the socket of the thread that reads
# them: a single-threaded read put 99.9% of GigaChat q6_K on one socket, and
# llama.cpp then measured 45 tok/s pp16 against 62 with the pages spread.  So
# the pages are interleaved over both sockets where numactl exists.
if command -v numactl >/dev/null 2>&1 && numactl --interleave=all true 2>/dev/null; then
    numactl --interleave=all cat "$model" > /dev/null
else
    cat "$model" > /dev/null
fi

samples="$(mktemp)"
trap 'rm -f "$samples"' EXIT

echo "model:   $model"
echo "llama:   $("$llama" --version 2>&1 | head -1)"
echo "load:    $(cut -d' ' -f1-3 /proc/loadavg) (1/5/15 min, at the start)"
echo

# A round may be killed by the timeout; rc records it next to the sample.
for ((i = 1; i <= rounds; i++)); do
    out="$(timeout 3000 "$tiny" --model "$model" --n-prompts "$np" --n-gen "$ng" \
        --reps 1 --threads "$threads" 2>&1)"
    rc=$?
    pp="$(sed -n "s/.*| pp$np | \([0-9.]*\).*/\1/p" <<<"$out" | head -1)"
    tg="$(sed -n "s/^tg$ng | [0-9]* threads | \([0-9.]*\).*/\1/p" <<<"$out" | head -1)"
    echo "round $i tiny  rc=$rc pp$np=${pp:-NA} tg$ng=${tg:-NA}" | tee -a "$samples"

    out="$(timeout 3000 "$llama" -m "$model" -p "$np" -n "$ng" -t "$threads" -ngl 0 -r 3 2>&1)"
    rc=$?
    pp="$(sed -n "s/.*| *pp$np *| *\([0-9.]*\).*/\1/p" <<<"$out" | head -1)"
    tg="$(sed -n "s/.*| *tg$ng *| *\([0-9.]*\).*/\1/p" <<<"$out" | head -1)"
    echo "round $i llama rc=$rc pp$np=${pp:-NA} tg$ng=${tg:-NA}" | tee -a "$samples"
done

echo
echo "range of each sample set (tok/s):"
awk '
    {
        for (i = 5; i <= NF; i++) {
            split($i, kv, "=")
            if (kv[2] == "" || kv[2] == "NA") { bad++ ; continue }
            key = $3 " " kv[1]
            v = kv[2] + 0
            if (!(key in lo) || v < lo[key]) lo[key] = v
            if (!(key in hi) || v > hi[key]) hi[key] = v
        }
    }
    END {
        for (k in lo) printf "  %-14s %s .. %s\n", k, lo[k], hi[k]
        if (bad > 0) { print "  " bad " sample(s) missing" ; exit 1 }
    }' "$samples" | sort
rc=${PIPESTATUS[0]}
echo "load:    $(cut -d' ' -f1-3 /proc/loadavg) (1/5/15 min, at the end)"
exit "$rc"
