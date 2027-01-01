#!/usr/bin/env bash
# convert_nemotron_cascade_gguf.sh — build the Q4_K_M GGUF of
# nvidia/Nemotron-Cascade-14B-Thinking from the official bf16 snapshot.
#
# The checkpoint is Qwen3-14B-Base post-trained with Cascade RL.  llama.cpp's
# converter writes `general.architecture = qwen3`; this script is the recorded
# method for the checkpoint behind the benchmark row, so the row names a
# reproducible artefact rather than a /tmp recipe.
#
# Usage:
#   ./scripts/convert_nemotron_cascade_gguf.sh [<snapshot-dir>] [<out.gguf>]
#
# Environment:
#   LLAMA_DIR     llama.cpp checkout (default: ~/git/llama.cpp)
#   CASCADE_VENV  throwaway venv holding the converter deps (default: /tmp/nemotron-cascade-venv)
#   QUANT_THREADS threads for llama-quantize (default: 36)
set -euo pipefail

SRC="${1:-/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking}"
OUT="${2:-/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/git/llama.cpp}"
VENV="${CASCADE_VENV:-/tmp/nemotron-cascade-venv}"
QUANT_THREADS="${QUANT_THREADS:-36}"

[ -f "$SRC/config.json" ] || { echo "missing $SRC/config.json" >&2; exit 2; }
[ -f "$LLAMA_DIR/convert_hf_to_gguf.py" ] || { echo "missing $LLAMA_DIR/convert_hf_to_gguf.py" >&2; exit 2; }
QUANTIZE="$LLAMA_DIR/build/bin/llama-quantize"
[ -x "$QUANTIZE" ] || { echo "missing $QUANTIZE (build llama-quantize)" >&2; exit 2; }

# The converter needs torch/transformers/safetensors/gguf/numpy.  A throwaway
# venv keeps the system Python clean; the CPU torch wheel is enough (the
# tensors are read and rewritten, nothing runs on the GPU here).
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
fi
if ! "$VENV/bin/python" -c "import torch, transformers, safetensors, gguf, numpy, sentencepiece" >/dev/null 2>&1; then
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    "$VENV/bin/python" -m pip install transformers safetensors gguf numpy sentencepiece
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/nemotron-cascade.XXXXXX")"
F16="$TMP/Nemotron-Cascade-14B-Thinking-f16.gguf"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

echo "[convert] $SRC -> $F16 (F16)"
"$VENV/bin/python" "$LLAMA_DIR/convert_hf_to_gguf.py" "$SRC" \
    --outfile "$F16" --outtype f16

mkdir -p "$(dirname "$OUT")"
echo "[quantize] $F16 -> $OUT (Q4_K_M)"
"$QUANTIZE" "$F16" "$OUT" Q4_K_M "$QUANT_THREADS"

echo
echo "output: $OUT"
sha256sum "$OUT"
