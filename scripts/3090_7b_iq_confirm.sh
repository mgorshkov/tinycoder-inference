#!/usr/bin/env bash
#
# 3090_7b_iq_confirm.sh — confirm the sm_86 IQ-int8 prefill default on a 3090.
#
# Runs three alternating pairs of (new default) vs (old fp16 table) on the two
# Qwen2.5-Coder-7B rows, samples GPU clocks during the run, then runs the text
# gate.  Raw logs are written to $OUT; send the whole directory back.
#
#   ./scripts/3090_7b_iq_confirm.sh build-3090
#   OUT=/tmp/iq1 ./scripts/3090_7b_iq_confirm.sh build-3090
#
set -uo pipefail

ROOT="$(readlink -f "$(dirname "$0")/..")"
BUILD="${1:-build-3090}"
case "${BUILD}" in /*) BUILD_DIR="${BUILD}" ;; *) BUILD_DIR="${ROOT}/${BUILD}" ;; esac
TC="${BUILD_DIR}/benchmarks/tinycoder_bench"
TEST_BIN="${BUILD_DIR}/unit_tests/tinycoder_test"
THREADS="${THREADS:-32}"
OUT="${OUT:-/tmp/iq_confirm_$(date +%Y%m%d_%H%M%S)}"

MODEL_IQ2="${MODEL_IQ2:-/data/models/qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf}"
MODEL_IQ3="${MODEL_IQ3:-/data/models/qwen/qwen2.5/qwen2.5-coder-7b-instruct-iq3_xxs-imat.gguf}"

mkdir -p "${OUT}"
exec > >(tee "${OUT}/run.log") 2>&1

say() { printf '\n=== %s\n' "$*"; }
die() { printf '3090_7b_iq_confirm: %s\n' "$*" >&2; exit 1; }

say "environment"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,memory.total --format=csv > "${OUT}/gpu_start.txt"
cat "${OUT}/gpu_start.txt"
git -C "${ROOT}" log -1 --oneline > "${OUT}/commit.txt" 2>/dev/null || true
cat "${OUT}/commit.txt" 2>/dev/null || true

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '[:space:]')"
[ "${CC}" = "8.6" ] || die "visible device is sm_${CC}, not sm_8.6"
[ -x "${TC}" ] || die "missing ${TC}"
[ -x "${TEST_BIN}" ] || die "missing ${TEST_BIN} (build tinycoder_test)"

# Sample clocks while the benchmark runs; the previous run's nvidia-smi was
# taken at idle (210 MHz) and cannot say what clock the numbers were taken at.
( while :; do
    nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
    sleep 2
  done ) > "${OUT}/clocks.log" 2>/dev/null &
CLOCK_PID=$!
trap 'kill ${CLOCK_PID} 2>/dev/null' EXIT

run_arm() {
    local label="$1" envs="$2" model="$3"
    local base
    base="$(basename "${model}")"
    printf '\n-- %s [%s] %s\n' "${base}" "${envs:-new default}" "${label}"
    if [ -n "${envs}" ]; then
        # shellcheck disable=SC2086
        env ${envs} "${TC}" --model "${model}" --n-prompts 512 --n-gen 128 \
            --reps 1 --threads "${THREADS}" 2>&1 | tee -a "${OUT}/${label}_${base}.log" | tail -1
    else
        "${TC}" --model "${model}" --n-prompts 512 --n-gen 128 \
            --reps 1 --threads "${THREADS}" 2>&1 | tee -a "${OUT}/${label}_${base}.log" | tail -1
    fi
}

say "A/B: new default vs old fp16 table (DISPATCH=1)"
for round in 1 2 3; do
    for M in "${MODEL_IQ2}" "${MODEL_IQ3}"; do
        [ -e "${M}" ] || { echo "SKIP ${M}"; continue; }
        run_arm "new-default" "" "${M}"
        run_arm "old-table" "TINYCODER_INT8_GEMM_DISPATCH=1" "${M}"
    done
done

kill "${CLOCK_PID}" 2>/dev/null
trap - EXIT
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > "${OUT}/gpu_end.txt"

say "text gate"
TEST_BIN="${TEST_BIN}" "${ROOT}/scripts/text_gate.sh" qwen2.5 || true

say "done"
echo "send back: ${OUT}"
