#!/usr/bin/env bash
# qwen4_q8_fallback_gate.sh -- the two-card Qwen4 prefill must not fall back to
# the integer kernel for the 64-row Q8_0 ssm_beta_alpha projection.
#
# This is a log check, not a comparable benchmark: the short --n-gen value is
# diagnostic only.  The default arm is the shipped layer split; the legacy arm
# is the two-card expert split.  Speculative decoding is off so the small
# verification batches do not exercise the prompt-prefill pad.
set -euo pipefail

MODEL="${TINYCODER_QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"

run_arm() {
    local name="$1"; shift
    local log
    log="$(mktemp)"
    env "$@" ./build-release/benchmarks/tinycoder_bench --model "$MODEL" --gpu \
        --n-prompts 512 --n-gen 8 --reps 1 --threads 36 >"$log" 2>&1
    if grep -q 'rows is not a multiple of the 128-row tile (type=8 k=2048 n=64 m=512)' "$log"; then
        echo "FAIL: $name two-card prefill still falls back for ssm_beta_alpha" >&2
        rm -f "$log"
        exit 1
    fi
    rm -f "$log"
    echo "PASS: $name no ssm_beta_alpha Q8_0 fallback"
}

run_arm default TINYCODER_SPEC=0
run_arm legacy TINYCODER_SPEC=0 TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0
