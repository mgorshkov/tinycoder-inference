#!/usr/bin/env bash
# Run the production-shaped Muse split benchmark: a 10,800-token prompt on the
# 26/26 two-card split.  The drafter arm is inherited from TINYCODER_SPEC_DRAFTER
# so the default (n-gram) and the explicit DFlash arm can be measured separately.
set -euo pipefail

BENCH=${BENCH:-./build-release/benchmarks/tinycoder_bench}
MUSE_GGUF=${MUSE_GGUF:-/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
MUSE_LONG_PROMPTS=${MUSE_LONG_PROMPTS:-10800}
MUSE_LONG_GEN=${MUSE_LONG_GEN:-128}
MUSE_LONG_CTX=${MUSE_LONG_CTX:-262144}
MUSE_LONG_REPS=${MUSE_LONG_REPS:-3}
MUSE_LONG_THREADS=${MUSE_LONG_THREADS:-36}

if [[ ! -x "$BENCH" ]]; then
  echo "muse_long_bench: benchmark binary is not executable: $BENCH" >&2
  exit 2
fi
if [[ ! -e "$MUSE_GGUF" ]]; then
  echo "muse_long_bench: model not found: $MUSE_GGUF" >&2
  exit 2
fi
if [[ -n "${TINYCODER_SPEC_DRAFTER:-}" ]]; then
  printf 'muse_long_bench: drafter=%s\n' "$TINYCODER_SPEC_DRAFTER" >&2
fi

exec "$BENCH" --model "$MUSE_GGUF" --n-prompts "$MUSE_LONG_PROMPTS" \
  --n-gen "$MUSE_LONG_GEN" --ctx "$MUSE_LONG_CTX" \
  --reps "$MUSE_LONG_REPS" --threads "$MUSE_LONG_THREADS"
