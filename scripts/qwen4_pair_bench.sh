#!/usr/bin/env bash
# qwen4_pair_bench.sh -- aligned two-card Qwen4 pair: TinyCoder vs llama.cpp.
#
# Both engines read the same prompt-token file, run a 1024-token context, use
# greedy sampling in the timed decode, have no speculation, and use the
# installed llama.cpp build.  The TinyCoder bench and the llama runner each
# have an internal cold warmup; this script adds one unrecorded warmup pair and
# then three measured alternating pairs.  A greedy-token divergence is reported
# (the two engines can pick different top-1 tokens on this random prompt); it
# does not fail the speed row.
#
#   scripts/qwen4_pair_bench.sh                 # default layer split
#   scripts/qwen4_pair_bench.sh legacy          # legacy expert split
#   scripts/qwen4_pair_bench.sh combined        # layer+expert combined split
#
# Environment: MODEL, PROMPT, PAIRS (3), BENCH, LLAMA_SRC, LLAMA_BUILD,
# LLAMA_RUNNER, OUT, AUDIT.  TINYCODER_* and LLAMA_ARG_* are cleared except the
# mode's own row switches; TINYCODER_SPEC=0 is explicit.  Both engines run on
# devices 0,1 and every TinyCoder and llama process, warmup included, must exit
# 0 and pass the two-card audit before its timings are used.
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1

MODE="${1:-default}"
MODEL="${MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
PROMPT="${PROMPT:-/tmp/qwen4_pair_prompt.txt}"
PAIRS="${PAIRS:-3}"
BENCH="${BENCH:-$HERE/build-release/benchmarks/tinycoder_bench}"
LLAMA_SRC="${LLAMA_SRC:-/home/mike/git/llama.cpp}"
LLAMA_BUILD="${LLAMA_BUILD:-$LLAMA_SRC/build-cuda}"
LLAMA_RUNNER="${LLAMA_RUNNER:-/tmp/llama_qwen4_pair}"
OUT="${OUT:-/tmp/qwen4_pair_bench}"
AUDIT="${AUDIT:-$HERE/scripts/twocard_audit.py}"
CTX=1024
N_GEN=128

[ -x "$BENCH" ] || { echo "missing $BENCH" >&2; exit 2; }
[ -e "$MODEL" ] || { echo "missing $MODEL" >&2; exit 2; }
[ -f "$LLAMA_SRC/include/llama.h" ] || { echo "missing llama headers under $LLAMA_SRC" >&2; exit 2; }
mkdir -p "$OUT"
: > "$OUT/results.tsv"

for v in $(compgen -e); do
    case "$v" in
        TINYCODER_*|LLAMA_ARG_*) unset "$v";;
    esac
done
export CUDA_VISIBLE_DEVICES=0,1

case "$MODE" in
    default) ROW_ENV=(TINYCODER_GPUS=2);;
    legacy)  ROW_ENV=(TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0);;
    combined) ROW_ENV=(TINYCODER_GPUS=2 TINYCODER_QWEN4_LAYER_SPLIT=1 TINYCODER_QWEN4_EXPERT_SPLIT=1);;
    *) echo "unknown mode: $MODE (default|legacy|combined)" >&2; exit 2;;
esac

if [ ! -x "$LLAMA_RUNNER" ] || [ "${REBUILD:-0}" = "1" ] ||
   [ "$HERE/scripts/llama_qwen4_pair.cpp" -nt "$LLAMA_RUNNER" ]; then
    g++ -O2 -std=c++17 -Wno-deprecated-declarations \
        -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" \
        "$HERE/scripts/llama_qwen4_pair.cpp" \
        -L "$LLAMA_BUILD/bin" -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
        -Wl,-rpath,"$LLAMA_BUILD/bin" -o "$LLAMA_RUNNER" || exit 2
fi

"$BENCH" --dump-prompt "$PROMPT" --n-prompts 512 > "$OUT/prompt.log" 2>&1 || {
    echo "prompt dump failed" >&2; exit 2;
}

LLAMA_HASH="$(git -C "$LLAMA_SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
LLAMA_VER="$("$LLAMA_BUILD/bin/llama-bench" --version 2>/dev/null | head -1 || echo unknown)"
echo "TinyCoder vs llama.cpp paired Qwen4, mode=$MODE, prompt=$PROMPT, ctx=$CTX, n_gen=$N_GEN"
echo "llama.cpp build: $LLAMA_HASH ($LLAMA_VER)"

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
out = {}
for line in open(sys.argv[1], errors="ignore"):
    for key in ("pp512", "tg128"):
        if key in line:
            m = re.search(rf"{key} \|.*?([0-9.]+) \+/-", line)
            if m: out.setdefault(key, m.group(1))
print(out.get("pp512", "nan"), out.get("tg128", "nan"))
PY
}

parse_llama() {
    python3 - "$1" <<'PY'
import re, sys
out = {}
for line in open(sys.argv[1], errors="ignore"):
    m = re.match(r"(pp\d+|tg\d+) ([0-9.]+)", line.strip())
    if m: out[m.group(1).split("+")[0][:2]] = m.group(2)
tokens = ""
for line in open(sys.argv[1], errors="ignore"):
    if line.startswith("tokens "): tokens = line.strip()
print(out.get("pp", "nan"), out.get("tg", "nan"), tokens)
PY
}

last_tc_tokens() {
    python3 - "$1" <<'PY'
import sys
last = ""
for line in open(sys.argv[1], errors="ignore"):
    if line.startswith("[tokens]"): last = line.strip()
print(last)
PY
}

run_pair() {
    local tag="$1"
    idle || exit 1
    echo "== $MODE $tag: TinyCoder"
    env TINYCODER_SPEC=0 "${ROW_ENV[@]}" TINYCODER_DUMP_TOKENS=1 \
        "$BENCH" --model "$MODEL" --gpu --prompt-ids "$PROMPT" \
        --n-gen "$N_GEN" --reps 1 --threads 36 --ctx "$CTX" \
        > "$OUT/tc_${tag}.log" 2>&1
    local tc_rc=$?
    [ "$tc_rc" -eq 0 ] || exit 1
    python3 "$AUDIT" --kind tinycoder --log "$OUT/tc_${tag}.log" || exit 1
    read -r tc_pp tc_tg <<<"$(parse_tc "$OUT/tc_${tag}.log")"
    local tc_tokens="$(last_tc_tokens "$OUT/tc_${tag}.log")"

    idle || exit 1
    echo "== $MODE $tag: llama.cpp"
    env -u TINYCODER_SPEC "${ROW_ENV[@]}" \
        "$LLAMA_RUNNER" "$MODEL" "$PROMPT" "$N_GEN" "$CTX" \
        > "$OUT/llama_${tag}.log" 2>&1
    local ll_rc=$?
    [ "$ll_rc" -eq 0 ] || exit 1
    python3 "$AUDIT" --kind llama --log "$OUT/llama_${tag}.log" || exit 1
    read -r ll_pp ll_tg ll_tokens <<<"$(parse_llama "$OUT/llama_${tag}.log")"

    python3 - "$tc_tokens" "$ll_tokens" <<'PY'
import sys
tc = [int(x) for x in sys.argv[1].split()[1:]]
ll = [int(x) for x in sys.argv[2].split()[1:]]
n = min(len(tc), len(ll))
same = 0
while same < n and tc[same] == ll[same]: same += 1
print(f"   tokens: tinycoder={len(tc)} llama={len(ll)} first_same_prefix={same}")
if same < min(8, n):
    print(f"   greedy divergence first differs at {same}: tinycoder={tc[same] if same < len(tc) else None} llama={ll[same] if same < len(ll) else None}")
PY

    printf '%s\t%s\ttc\t%s\t%s\t%s\n' "$MODE" "$tag" "$tc_pp" "$tc_tg" "$tc_rc" >> "$OUT/results.tsv"
    printf '%s\t%s\tllama\t%s\t%s\t%s\n' "$MODE" "$tag" "$ll_pp" "$ll_tg" "$ll_rc" >> "$OUT/results.tsv"
    echo "   tc rc=$tc_rc pp=$tc_pp tg=$tc_tg | llama rc=$ll_rc pp=$ll_pp tg=$ll_tg"
}

run_pair warm
for i in $(seq 1 "$PAIRS"); do run_pair "$i"; done

python3 - "$OUT/results.tsv" "$MODE" <<'PY'
import sys
rows = [l.split("\t") for l in open(sys.argv[1]) if l.strip()]
mode = sys.argv[2]
data = {}
for _, pair, eng, pp, tg, rc in rows:
    if pair == "warm": continue
    data.setdefault(eng, []).append((pp, tg))
for eng, vals in data.items():
    pps = [float(p) for p, _ in vals]
    tgs = [float(t) for _, t in vals]
    print(f"{mode} {eng}: pp512 mean={sum(pps)/len(pps):.1f} "
          f"spread={(max(pps)-min(pps))/2:.1f}; "
          f"tg128 mean={sum(tgs)/len(tgs):.2f} "
          f"spread={(max(tgs)-min(tgs))/2:.2f}")
PY
