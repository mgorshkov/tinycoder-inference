#!/usr/bin/env bash
# glm5_gate.sh — CPU text gate for GLM-5.3-Flash (`glm5-next`).
#
# Runs the reference CPU forward on the real UD-IQ2_XXS checkpoint with the
# France prompt and requires the model to answer " Paris".  This is the
# acceptance test for the tool-level glm5-next path; it takes ~8 minutes on a
# warm page cache because the 101.8 GB checkpoint is read row by row.
#
#   ./scripts/glm5_gate.sh [checkpoint]
#
# The probe binary is rebuilt when missing (build/libtinycoder_core.a must
# exist).  Set GLM5_PROBE to use a different binary.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:-/data/models/glm/GLM-5.3-Flash-UD-IQ2_XXS.gguf}"
PROBE="${GLM5_PROBE:-}"
if [ -z "$PROBE" ]; then
    for candidate in build/tinycoder_glm5 build-2080/tinycoder_glm5; do
        if [ -x "$candidate" ]; then
            PROBE="$candidate"
            break
        fi
    done
fi

if [ ! -f "$MODEL" ]; then
    echo "glm5_gate: checkpoint not found: $MODEL" >&2
    exit 2
fi
if [ -z "$PROBE" ] || [ ! -x "$PROBE" ]; then
    PROBE=/tmp/glm5_forward_probe
    echo "glm5_gate: building $PROBE (no CMake-built tinycoder_glm5 found)"
    g++ -O2 -std=c++17 tools/glm5_forward_probe.cpp -I include \
        build/libtinycoder_core.a -fopenmp -lpthread -o "$PROBE"
fi

LOG=$(mktemp)
trap 'rm -f "$LOG"' EXIT
OUT=$("$PROBE" "$MODEL" --text "The capital of France is" --gen 3 2> "$LOG" | grep -a 'generated=' || true)
echo "$OUT"
grep -a 'prompt tokens:' "$LOG" || true

case "$OUT" in
    "generated=[ Paris"*)
        echo "glm5_gate: PASS"
        ;;
    *)
        echo "glm5_gate: FAIL (expected the answer to start with \" Paris\")" >&2
        tail -5 "$LOG" >&2 || true
        exit 1
        ;;
esac
