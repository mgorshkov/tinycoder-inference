#!/usr/bin/env bash
# spec_remeasure.sh -- canonical A/B of speculative decoding default vs off.
#
# Runs, serially and one process at a time:
#   tinycoder_bench --model <path> --n-prompts 512 --n-gen 128 --reps 1 --threads 36
# once with TINYCODER_SPEC=0 and once with the default (speculation on).
# RUNS runs per arm.  Prints pp512/tg128 of every run and the means/spreads.
#
#   ./scripts/spec_remeasure.sh                 # all models, 3 runs/arm
#   RUNS=1 ./scripts/spec_remeasure.sh qwen4    # filter, 1 run/arm
#
# Optional per-row env/args live in the MODELS table below (the same knobs the
# published rows document).  Keep additions in the same form.
set -uo pipefail

BENCH="${BENCH:-./build-release/benchmarks/tinycoder_bench}"
RUNS="${RUNS:-3}"
FILTER="${1:-}"

# label | model path | extra bench args | env prefix (applied only on default arm too)
MODELS=(
  "qwen2.5-1.5b-q2_k|/data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf||"
  "qwen3.5-4b|/data/models/qwen/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf||"
  "ornith-9b-q4_k_m|/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf||"
  "bonsai-pq2_0|/data/models/bonsai/Ternary-Bonsai-2-27B-PQ2_0.gguf||"
  "bonsai-ptq1_0|/data/models/bonsai/Ternary-Bonsai-2-27B-PTQ1_0.gguf||"
  "qwen3.8-27b-exl3|/data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw||"
  "nemotron-gemma4|/data/models/nvidia/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf||"
  "gigachat-q6_K|/data/models/gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf|--active-gb 0.67|TINYCODER_DEEPSEEK2_RESIDENT=1 TINYCODER_DS2_NOGRAPH=1"
  "gigachat-q4_K_M|/data/models/gigachat/GigaChat3.1-10B-A1.8B-q4_K_M.gguf|--active-gb 0.67|TINYCODER_DEEPSEEK2_RESIDENT=1 TINYCODER_DS2_NOGRAPH=1 TINYCODER_DS2_CHUNK=128"
  "qwen4-35b-a3b|/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf||"
  "ornith-35b-a3b|/data/models/ornith/Ornith-1.5-35B-A3B-Q8_0.gguf||"
)

parse_field() {
  # $1 = log, $2 = pp512|tg128 -> prints the tok/s value from the summary line
  python3 - "$1" "$2" <<'PY'
import re, sys
log, key = sys.argv[1], sys.argv[2]
for line in open(log, errors='replace'):
    m = re.search(r'(?:^|\|\| )' + key + r' \| ([^\n]*?)(?=\|\||$)', line)
    if not m:
        continue
    seg = m.group(1)
    # "36 threads | 135.50 +/- 0.00 tok/s | ..." or "1876.7 +/- 0.0 tok/s | ..."
    m2 = re.search(r'([0-9]+(?:\.[0-9]+)?) (?:tok/s|\+/-)', seg)
    if m2:
        print(m2.group(1))
        break
PY
}

printf "%-18s %-6s %8s %8s\n" "model" "arm" "pp512" "tg128"
for entry in "${MODELS[@]}"; do
  IFS='|' read -r label model args envs <<<"$entry"
  if [ -n "$FILTER" ] && [[ "$label" != *"$FILTER"* ]]; then continue; fi
  if [ ! -e "$model" ]; then echo "$label: missing $model"; continue; fi
  for arm in spec0 default; do
    pps=()
    tgs=()
    for r in $(seq 1 "$RUNS"); do
      log="$(mktemp)"
      if [ "$arm" = spec0 ]; then
        env $envs TINYCODER_SPEC=0 "$BENCH" --model "$model" $args \
          --n-prompts 512 --n-gen 128 --reps 1 --threads 36 >"$log" 2>&1
      else
        env $envs "$BENCH" --model "$model" $args \
          --n-prompts 512 --n-gen 128 --reps 1 --threads 36 >"$log" 2>&1
      fi
      pp="$(parse_field "$log" pp512)"
      tg="$(parse_field "$log" tg128)"
      rm -f "$log"
      [ -z "$pp" ] && pp="-"
      [ -z "$tg" ] && tg="-"
      pps+=("$pp")
      tgs+=("$tg")
      printf "%-18s %-6s %8s %8s   (run %d)\n" "$label" "$arm" "$pp" "$tg" "$r"
    done
    # mean/spread over numeric entries
    summarize() {
      python3 - "$@" <<'PY'
import sys
xs=[]
for x in sys.argv[1:]:
    try: xs.append(float(x))
    except ValueError: pass
if not xs:
    print("-")
else:
    m=sum(xs)/len(xs)
    sp=(max(xs)-min(xs))/2
    print(f"{m:.2f} +- {sp:.2f}")
PY
    }
    printf "%-18s %-6s %8s %8s   (mean +- spread)\n" "$label" "$arm" \
      "$(summarize "${pps[@]}")" "$(summarize "${tgs[@]}")"
  done
done
