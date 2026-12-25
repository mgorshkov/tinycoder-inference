#!/usr/bin/env bash
# Low-budget Qwen4 expert-cache gate.
#
# Below a 12 GiB cache budget the Qwen4 token decode keeps per-slice expert
# entries and runs the fused MoE over packed K-slice scratch instead of whole
# layer matrices.  This gate checks the policy decision, the packed-vs-full
# arithmetic and the text gate at the RTX 3070's 3072 MiB budget.
#
#   scripts/qwen4_low_budget_cache_gate.sh [build-dir]
#
# The text gate is the 3070-shaped one; run it on a card or with
# CUDA_VISIBLE_DEVICES set as the measurement did.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$HERE/build-release}"
MODEL="${QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
PARITY="$BUILD/qwen4_gpu_gemv_parity"
TEST="$BUILD/unit_tests/tinycoder_test"

[ -x "$PARITY" ] || { echo "missing $PARITY; build the qwen4_gpu_gemv_parity target" >&2; exit 1; }
[ -x "$TEST" ] || { echo "missing $TEST; build the tinycoder_test target" >&2; exit 1; }
[ -e "$MODEL" ] || { echo "missing model $MODEL" >&2; exit 1; }

echo "== Qwen4 budget policy tests =="
"$TEST" --gtest_filter='Qwen4BudgetPolicy.*'

echo "== packed-vs-full decode parity =="
"$PARITY" "$MODEL" --moe-decode-parity

echo "== 3072 MiB text gate =="
TINYCODER_QWEN4_GPU_CACHE_MB=3072 TEST_BIN="$TEST" \
    "$HERE/scripts/text_gate.sh" "$MODEL"

echo "low-budget Qwen4 cache gate: PASS"
