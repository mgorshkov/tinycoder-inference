#!/usr/bin/env bash
# bench_with_clocks.sh — one tinycoder_bench run, with the card's clocks and
# temperature sampled while it runs.
#
# A card page's rule 4 asks for the clock and memory temperature of every run,
# and neither tinycoder_bench nor scripts/gpu_receipt.sh records them: a card
# with a power budget boosts and throttles within one run, so a tok/s figure
# without the clock it ran at does not say which card state produced it.
#
# This wrapper starts the bench in the background, samples nvidia-smi once a
# second until it exits, and prints one [clocks] line next to the bench's own
# result line. It changes nothing about how the bench runs: same binary, same
# arguments, same environment.
#
#   TC_BUILD=build-5060 TC_THREADS=16 scripts/bench_with_clocks.sh <model> [outdir]
#
# Environment:
#   TC_BUILD    build tree holding benchmarks/tinycoder_bench (default: build)
#   TC_THREADS  CPU threads for the bench (default: nproc)
# Writes <outdir>/<model basename>_run.log (the bench output) and the same
# name with _clocks.log (the raw samples). Exit status is the bench's.
set -uo pipefail

MODEL="${1:?usage: bench_with_clocks.sh <model> [outdir]}"
OUTDIR="${2:-.}"
BENCH="${TC_BUILD:-build}/benchmarks/tinycoder_bench"
THREADS="${TC_THREADS:-$(nproc 2>/dev/null || echo 1)}"

[ -x "${BENCH}" ] || { echo "bench_with_clocks: ${BENCH} missing; build first" >&2; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "bench_with_clocks: nvidia-smi not found" >&2; exit 1; }
mkdir -p "${OUTDIR}"

STEM="${OUTDIR}/$(basename "${MODEL}")"
# The sampler must not be a second GPU tenant: nvidia-smi reads the card's
# sensors and launches no work.
"${BENCH}" --model "${MODEL}" --gpu --n-prompts 512 --n-gen 128 --reps 1 \
    --threads "${THREADS}" > "${STEM}_run.log" 2>&1 &
BENCH_PID=$!

: > "${STEM}_clocks.log"
while kill -0 "${BENCH_PID}" 2>/dev/null; do
    nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw \
        --format=csv,noheader,nounits >> "${STEM}_clocks.log" 2>/dev/null
    sleep 1
done
# One last sample: the run can end between the loop's last sample and its exit.
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw \
    --format=csv,noheader,nounits >> "${STEM}_clocks.log" 2>/dev/null
wait "${BENCH_PID}"
RC=$?

grep -E '^tg128 \|' "${STEM}_run.log" | tail -1
grep -E '^\[bench\] compute path' "${STEM}_run.log" | tail -1
# sm: min / mean / max over the samples; the others: their maxima. The mean
# includes the load phase, when the card is near idle, so the maximum is the
# clock the kernels actually ran at.
awk -F', ' 'NF >= 4 {
    n++; s += $1;
    if (n == 1 || $1 < mn) mn = $1;
    if ($1 > mx) mx = $1;
    if ($2 > mm) mm = $2;
    if ($3 > t) t = $3;
    if ($4 > p) p = $4;
} END {
    if (n == 0) { print "[clocks] no samples"; exit }
    printf "[clocks] %d samples | sm clock MHz min/mean/max %d/%.0f/%d | mem clock MHz max %d | temp max %.0f C | power max %.0f W\n", n, mn, s / n, mx, mm, t, p;
}' "${STEM}_clocks.log"
exit "${RC}"
