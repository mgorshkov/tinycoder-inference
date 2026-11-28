#!/usr/bin/env bash
# gpu_failure_gate.sh — prove that a binary with no code for this device cannot
# report a benchmark number.
#
# This is the regression gate for issue #16.  On an RTX 5090 running code built
# only for sm_75/80/86, the driver rejected the embedded PTX, every launch
# failed, and tinycoder_bench still printed "2,184 tok/s" on a 15.7 GB model --
# 19x the card's memory roof.  There is no unit test that can fake a missing
# kernel image, so the gate builds the real failure: an architecture-restricted
# build (default sm_89) run on an older device.
#
#   scripts/gpu_failure_gate.sh [build-dir] [model]
#
# Defaults: build-arch89 and the 0.5B Qwen2.5 checkpoint.  Create the build with
#   cmake -B build-arch89 -DENABLE_CUDA=ON -DBUILD_TESTS=ON \
#         -DCMAKE_CUDA_ARCHITECTURES=89
#   cmake --build build-arch89 --target tinycoder_bench -j
#
# Exit 0 only if all of these hold:
#   * the binary carries no cubin for the visible device (otherwise the test is
#     vacuous and the script refuses),
#   * `--gpu` exits non-zero,
#   * it prints the kernel self-test failure and the rebuild advice,
#   * it does not print a `tg` benchmark row.
set -uo pipefail

BUILD="${1:-build-arch89}"
MODEL="${2:-/data/models/qwen/qwen2.5/Qwen2.5-0.5B-Instruct-Q2_K.gguf}"
BENCH="${BUILD}/benchmarks/tinycoder_bench"
OUT="${TMPDIR:-/tmp}/gpu_failure_gate.log"
fail=0

die() { printf 'gpu_failure_gate: %s\n' "$*" >&2; exit 1; }
ok() { printf '  %-58s ok\n' "$1"; }
bad() { printf '  %-58s FAIL\n' "$1"; fail=1; }

command -v nvidia-smi >/dev/null 2>&1 || die "no nvidia-smi"
[ -x "${BENCH}" ] || die "${BENCH} missing; build it first (see the header)"
[ -e "${MODEL}" ] || die "model ${MODEL} missing"

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
    head -1 | tr -d '[:space:]')"
DEV_ARCH="${CC/./}"
[ -n "${DEV_ARCH}" ] || die "cannot read the device compute capability"

printf 'device sm_%s, binary %s\n' "${DEV_ARCH}" "${BENCH}"
if cuobjdump --list-elf "${BENCH}" 2>/dev/null | grep -q "sm_${DEV_ARCH}"; then
    die "the binary carries sm_${DEV_ARCH}: this run would not exercise the
failure path. Build for another architecture (e.g. -DCMAKE_CUDA_ARCHITECTURES=89)."
fi
ok "binary carries no cubin for the device"

timeout 180 "${BENCH}" --model "${MODEL}" --gpu --n-prompts 8 --n-gen 1 \
    --reps 1 --threads 36 > "${OUT}" 2>&1
rc=$?
[ "${rc}" -ne 0 ] && [ "${rc}" -ne 124 ] && ok "--gpu exits non-zero (${rc})" ||
    bad "--gpu exit status ${rc} (expected a refusal, not a success or timeout)"

grep -qa "kernel self-test FAILED" "${OUT}" &&
    ok "self-test failure is reported" || bad "no self-test diagnostic"
grep -qa "rebuild for this device" "${OUT}" &&
    ok "the message names the rebuild flag" || bad "no rebuild advice"
if grep -qaE "^tg[0-9]+ \|" "${OUT}"; then
    bad "a benchmark row was printed for a dead GPU path"
else
    ok "no benchmark row printed"
fi

if [ "${fail}" -ne 0 ]; then
    printf '\n--- output (%s) ---\n' "${OUT}"
    cat "${OUT}"
    exit 1
fi
printf '\ngpu failure gate PASSED (log: %s)\n' "${OUT}"
