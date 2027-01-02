#!/usr/bin/env bash
# twocard_bench_all.sh -- canonical two-card benchmark rows for every model in
# the GPU tables, TinyCoder against its published baseline engine.
#
# Protocol per row (AGENTS.md): one unrecorded warmup pair, then three
# alternating interleaved pairs, one process at a time, GPU verified empty
# before every run, default environment unless the row's published mode needs a
# knob.  The TinyCoder side is
#   tinycoder_bench --model <m> --gpu --n-prompts 512 --n-gen 128 \
#       --reps 1 --threads 36
# with CUDA_VISIBLE_DEVICES=0,1 and TINYCODER_GPUS=2; every baseline also runs
# on devices 0,1.  Each process, warmup included, must exit 0 and prove that
# both cards did the work before its timing is recorded: the TinyCoder log
# needs a completed two-card forward, ExLlamaV3 needs positive memory on both
# devices, and llama-family runs need layer placement on CUDA0 and CUDA1.  The
# baseline side is the engine each row is published against: llama.cpp CUDA,
# the PrismML fork for Bonsai, the Unsloth inkling2-loop fork for Inkling,
# exllamav3 1.6.6 for EXL3.  Every llama-bench baseline passes -v -sm layer so
# the per-layer device placement is in its log; every llama.cpp row offloads
# all layers: the Qwen4, Ornith-35B and Inkling rows pass -ngl 99, the rest use
# llama-bench's default -ngl -1 (which also offloads all layers); the
# Ornith-35B row keeps -ncmoe 99 to match its hybrid mode.
#
# The text gate for every selected checkpoint runs first unless SKIP_GATE=1
# (only valid after the full `scripts/text_gate.sh` passed on this tree).
#
#   scripts/twocard_bench_all.sh                 # every row
#   scripts/twocard_bench_all.sh qwen4 ornith   # keys containing a substring
#
# Environment:
#   BENCH         TinyCoder bench (default build-release/benchmarks/tinycoder_bench)
#   TEST_BIN      gate binary (default build-release/unit_tests/tinycoder_test)
#   OUT           log/receipt directory (default /tmp/twocard_bench)
#   PAIRS         alternating pairs (default 3)
#   SKIP_GATE=1   skip the per-row text gate
#   AUDIT         two-card audit (default scripts/twocard_audit.py)
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1

BENCH="${BENCH:-$HERE/build-release/benchmarks/tinycoder_bench}"
TEST_BIN="${TEST_BIN:-$HERE/build-release/unit_tests/tinycoder_test}"
OUT="${OUT:-/tmp/twocard_bench}"
PAIRS="${PAIRS:-3}"
LLAMA_BENCH="${LLAMA_BENCH:-/home/mike/git/llama.cpp/build-cuda/bin/llama-bench}"
PRISM_BENCH="${PRISM_BENCH:-/home/mike/git/llama-prism/build/bin/llama-bench}"
INKLING_BENCH="${INKLING_BENCH:-/home/mike/git/llama-inkling/build/bin/llama-bench}"
EXL3_PYTHON="${EXL3_PYTHON:-/tmp/exl3venv/bin/python}"
AUDIT="${AUDIT:-$HERE/scripts/twocard_audit.py}"
FILTER="${1:-}"

[ -x "$BENCH" ] || { echo "missing $BENCH" >&2; exit 2; }
[ -x "$TEST_BIN" ] || { echo "missing $TEST_BIN" >&2; exit 2; }
# The canonical rows are the default environment plus the knobs named in the
# row table.  Clear inherited TINYCODER_* / LLAMA_ARG_* switches so a caller's
# shell cannot silently change a row.
for v in $(compgen -e); do
  case "$v" in
    TINYCODER_*|LLAMA_ARG_*) unset "$v";;
  esac
done
mkdir -p "$OUT"
: > "$OUT/results.tsv"
: > "$OUT/gate.log"

# key | model | text-gate filter | TinyCoder env | TinyCoder extra args |
# baseline kind | baseline env | baseline extra args
ROWS=(
  "qwen25-1.5b-q2k|/data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf|1.5B q2_k|||llama||"
  "qwen25-1.5b-iq3xxs|/data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf|1.5B iq3_xxs|||llama||"
  "qwen35-4b|/data/models/qwen/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf|4B q4_k_m|||llama||"
  "qwen25-7b-iq2s|/data/models/qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf|7B iq2_s|||llama||"
  "qwen25-7b-iq3xxs|/data/models/qwen/qwen2.5/qwen2.5-coder-7b-instruct-iq3_xxs-imat.gguf|7B iq3_xxs|||llama||"
  "bonsai-pq2|/data/models/bonsai/Ternary-Bonsai-2-27B-PQ2_0.gguf|bonsai pq2_0|||prism||"
  "bonsai-ptq1|/data/models/bonsai/Ternary-Bonsai-2-27B-PTQ1_0.gguf|bonsai ptq1_0|||prism||"
  "ornith-9b|/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf|9B q4_k_m|||llama||"
  "ornith-35b|/data/models/ornith/Ornith-1.5-35B-A3B-Q8_0.gguf|35B-A3B|||llama||-ngl 99 -ncmoe 99"
  "inkling-iq2|/data/models/inkling/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf|inkling2 iq2_xxs|TINYCODER_INKLING_GPU=1||inkling|LLAMA_ARG_CTX_SIZE=2048|-ngl 99"
  "qwen38-exl3|/data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw|qwen3.8-27b exl3|||exl3||"
  "gigachat-q6k|/data/models/gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf|gigachat q6_K|TINYCODER_DEEPSEEK2_RESIDENT=1 TINYCODER_DS2_NOGRAPH=1|--active-gb 0.67|llama||"
  "gigachat-q4km|/data/models/gigachat/GigaChat3.1-10B-A1.8B-q4_K_M.gguf|gigachat q4_K_M|TINYCODER_DEEPSEEK2_RESIDENT=1 TINYCODER_DS2_NOGRAPH=1 TINYCODER_DS2_CHUNK=128|--active-gb 0.67|llama||"
  "nemotron-e4b|/data/models/nvidia/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf|nemotron bolt e4b|TINYCODER_GEMMA4_GPU=1||llama||"
  # The resident dory2 engine has no two-card path yet; the row stays in the
  # inventory and its TinyCoder process fails the audit until Plan 3 adds it.
  "dory2-4b|/data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf|dory2 q4_k_m|||llama||"
  "nemotron-cascade-14b|/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf|nemotron cascade 14b q4_k_m|||llama||"
  "qwen4-35b|/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|qwen4-35b-a3b 2card default|||llama||-ngl 99"
  # The legacy two-card expert split is no longer the default; keep its row so
  # the default layer split can be compared with the published mode.
  "qwen4-35b-legacy|/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|qwen4-35b-a3b 2card legacy|TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0||llama||-ngl 99"
  # The Muse engine proves a two-card forward, so this row is a passing
  # two-card row; llama.cpp places its layers across both cards.
  "muse-glimmer|/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|muse-glimmer 30b gguf 2card|||llama||"
  # The combined two-card layer+expert split, like the default and legacy rows,
  # runs through the aligned Qwen4 pair script.
  "qwen4-35b-combined|/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|qwen4-35b-a3b 2card combined|||llama||-ngl 99"
)

idle() {
  for _ in $(seq 1 240); do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')" ]; then
      return 0
    fi
    sleep 5
  done
  echo "GPU never went idle" >&2
  return 1
}

parse_tc() {
  python3 - "$1" <<'PY'
import re, sys
txt = open(sys.argv[1], 'rb').read().decode('utf-8', 'replace')
out = {}
for key, val in re.findall(r'\b(pp512|tg128) \| (?:[^|]*\| )?([\d.]+) \+/-', txt):
    out.setdefault(key, val)
print(out.get('pp512', 'nan'), out.get('tg128', 'nan'))
PY
}

parse_llama() {
  python3 - "$1" <<'PY'
import re, sys
out = {}
for line in open(sys.argv[1], 'rb').read().decode('utf-8', 'replace').splitlines():
    cells = [c.strip() for c in line.split('|')]
    for key in ('pp512', 'tg128'):
        if key in cells:
            i = cells.index(key)
            if i + 1 < len(cells):
                m = re.search(r'([\d.]+)', cells[i + 1])
                if m:
                    out.setdefault(key, m.group(1))
print(out.get('pp512', 'nan'), out.get('tg128', 'nan'))
PY
}

parse_exl3() {
  python3 - "$1" <<'PY'
import re, sys
txt = open(sys.argv[1], 'rb').read().decode('utf-8', 'replace')
out = {}
for key in ('pp512', 'tg128'):
    m = re.search(rf'RESULT {key} \|\s*([\d.]+) tok/s', txt)
    if m:
        out[key] = m.group(1)
print(out.get('pp512', 'nan'), out.get('tg128', 'nan'))
PY
}

selected=0
for row in "${ROWS[@]}"; do
  IFS='|' read -r key model gate tiny_env tiny_args base_kind base_env base_args <<<"$row"
  if [ -n "$FILTER" ] && [[ "$key" != *"$FILTER"* ]]; then
    continue
  fi
  selected=$((selected + 1))
  [ -e "$model" ] || { echo "$key: missing model $model" >&2; exit 2; }
  read -r -a tiny_env_arr <<<"$tiny_env"
  read -r -a tiny_args_arr <<<"$tiny_args"
  read -r -a base_env_arr <<<"$base_env"
  read -r -a base_args_arr <<<"$base_args"
  # Every row is a two-card row: both engines see devices 0 and 1.  The
  # row-specific variables come after these, so a row can still override one.
  tiny_env_arr=(CUDA_VISIBLE_DEVICES=0,1 TINYCODER_GPUS=2 "${tiny_env_arr[@]}")
  base_env_arr=(CUDA_VISIBLE_DEVICES=0,1 "${base_env_arr[@]}")
  case "$base_kind" in
    llama)   BASE="$LLAMA_BENCH";;
    prism)   BASE="$PRISM_BENCH";;
    inkling) BASE="$INKLING_BENCH";;
    exl3)    BASE="$EXL3_PYTHON";;
    *) echo "$key: unknown baseline kind $base_kind" >&2; exit 2;;
  esac
  if [ "$base_kind" != exl3 ]; then
    [ -x "$BASE" ] || { echo "$key: missing baseline $BASE" >&2; exit 2; }
  else
    [ -x "$BASE" ] || { echo "$key: missing exllamav3 python $BASE" >&2; exit 2; }
  fi

  if [ "${SKIP_GATE:-0}" != "1" ]; then
    echo "== gate $key ($gate)"
    if ! TEST_BIN="$TEST_BIN" ./scripts/text_gate.sh "$gate" >> "$OUT/gate.log" 2>&1; then
      echo "text gate failed for $key; refusing to report throughput" >&2
      exit 1
    fi
  fi

  # The Qwen4 rows use the aligned pair: the same prompt file, a 1024-token
  # context, greedy sampling in the timed decode, no speculation and one
  # installed llama.cpp build.  The pair script replaces both the per-row
  # TinyCoder and llama-bench runs for these rows only.
  if [[ "$key" == qwen4-* ]]; then
    mkdir -p "$OUT/$key"
    mode=default
    [[ "$key" == *-legacy ]] && mode=legacy
    [[ "$key" == *-combined ]] && mode=combined
    if ! PAIRS="$PAIRS" MODEL="$model" BENCH="$BENCH" \
         LLAMA_SRC="${LLAMA_SRC:-/home/mike/git/llama.cpp}" \
         OUT="$OUT/$key" AUDIT="$AUDIT" ./scripts/qwen4_pair_bench.sh "$mode" \
         > "$OUT/$key/pair.log" 2>&1; then
      echo "$key: aligned pair benchmark failed" >&2
      exit 1
    fi
    cat "$OUT/$key/pair.log"
    awk -F'\t' -v k="$key" '$2 != "warm" {print k "\t" $2 "\t" $3 "\t" $4 "\t" $5 "\t" $6}' \
        "$OUT/$key/results.tsv" >> "$OUT/results.tsv"
    continue
  fi

  mkdir -p "$OUT/$key"
  # Pair 0 is an unrecorded warmup of both engines: the first process after a
  # large model load can still see cold page cache / CUDA JIT and low clocks.
  for pair in $(seq 0 "$PAIRS"); do
    if [ "$pair" -eq 0 ]; then tag=warm; else tag=$pair; fi
    idle || exit 1
    echo "== $key pair $pair/$PAIRS: TinyCoder"
    env "${tiny_env_arr[@]}" "$BENCH" --model "$model" --gpu --n-prompts 512 \
        --n-gen 128 --reps 1 --threads 36 "${tiny_args_arr[@]}" \
        > "$OUT/$key/tc_${tag}.log" 2>&1
    tc_rc=$?
    if [ "$tc_rc" -ne 0 ]; then
      echo "$key: TinyCoder exited $tc_rc; refusing its timing" >&2
      exit 1
    fi
    if ! python3 "$AUDIT" --kind tinycoder --log "$OUT/$key/tc_${tag}.log"; then
      echo "$key: TinyCoder has no two-card proof; refusing its timing" >&2
      exit 1
    fi
    read -r tc_pp tc_tg <<<"$(parse_tc "$OUT/$key/tc_${tag}.log")"
    echo "   tc rc=$tc_rc pp512=$tc_pp tg128=$tc_tg"
    if [ "$pair" -ne 0 ]; then
      printf '%s\t%s\ttc\t%s\t%s\t%s\n' "$key" "$pair" "$tc_pp" "$tc_tg" "$tc_rc" >> "$OUT/results.tsv"
    fi

    idle || exit 1
    echo "== $key pair $pair/$PAIRS: $base_kind"
    if [ "$base_kind" = exl3 ]; then
      env "${base_env_arr[@]}" PATH="$(dirname "$EXL3_PYTHON"):$PATH" timeout 1800 \
          "$EXL3_PYTHON" scripts/exl3_baseline_bench.py "$model" \
          > "$OUT/$key/base_${tag}.log" 2>&1
      base_rc=$?
    else
      env "${base_env_arr[@]}" LD_LIBRARY_PATH="$(dirname "$BASE")" timeout 1800 \
          "$BASE" -m "$model" -p 512 -n 128 -t 36 -r 1 -v -sm layer \
          "${base_args_arr[@]}" \
          > "$OUT/$key/base_${tag}.log" 2>&1
      base_rc=$?
    fi
    if [ "$base_rc" -ne 0 ]; then
      echo "$key: $base_kind exited $base_rc; refusing its timing" >&2
      exit 1
    fi
    case "$base_kind" in
      exl3) audit_kind=exl3;;
      *)    audit_kind=llama;;
    esac
    if ! python3 "$AUDIT" --kind "$audit_kind" --log "$OUT/$key/base_${tag}.log"; then
      echo "$key: $base_kind has no two-card proof; refusing its timing" >&2
      exit 1
    fi
    if [ "$base_kind" = exl3 ]; then
      read -r base_pp base_tg <<<"$(parse_exl3 "$OUT/$key/base_${tag}.log")"
    else
      read -r base_pp base_tg <<<"$(parse_llama "$OUT/$key/base_${tag}.log")"
    fi
    echo "   base rc=$base_rc pp512=$base_pp tg128=$base_tg"
    if [ "$pair" -ne 0 ]; then
      printf '%s\t%s\tbase\t%s\t%s\t%s\n' "$key" "$pair" "$base_pp" "$base_tg" "$base_rc" >> "$OUT/results.tsv"
    fi
  done
done

if [ "$selected" -eq 0 ]; then
  echo "no row matched filter '$FILTER'" >&2
  exit 2
fi

python3 - "$OUT/results.tsv" <<'PY'
import collections, statistics as st, sys
rows = collections.defaultdict(lambda: {'tc': {'pp': [], 'tg': []}, 'base': {'pp': [], 'tg': []}})
bad = []
for line in open(sys.argv[1]):
    key, pair, eng, pp, tg, rc = line.rstrip('\n').split('\t')
    if rc != '0' or pp == 'nan' or tg == 'nan':
        bad.append((key, eng, pair, rc, pp, tg))
        continue
    rows[key][eng]['pp'].append(float(pp))
    rows[key][eng]['tg'].append(float(tg))
print("\n%-18s %-5s %9s %9s %9s %9s %3s" %
      ("key", "engine", "pp512", "tg128", "pp_spread", "tg_spread", "n"))
for key in rows:
    for eng in ('tc', 'base'):
        v = rows[key][eng]
        if not v['pp']:
            continue
        print("%-18s %-5s %9.1f %9.2f %9.1f %9.2f %3d" % (
            key, eng,
            st.mean(v['pp']), st.mean(v['tg']),
            (max(v['pp']) - min(v['pp'])) / 2 if len(v['pp']) > 1 else 0.0,
            (max(v['tg']) - min(v['tg'])) / 2 if len(v['tg']) > 1 else 0.0,
            len(v['pp'])))
for key, eng, pair, rc, pp, tg in bad:
    print("FAILED RUN: key=%s engine=%s pair=%s rc=%s pp=%s tg=%s" % (key, eng, pair, rc, pp, tg))
if bad:
    sys.exit(1)
PY
