#!/usr/bin/env bash
# Forced-budget Qwen4 decode A/B for the low-budget expert-cache policy.
#
# Runs the canonical pp512/tg128 protocol three times per arm at 3072 and
# 7168 MiB, with whole-expert caching (`TINYCODER_QWEN4_FULL_EXPS=1`) against
# per-slice entries (`=0`), interleaved within each budget.  The 22 GB cards on
# the reference box normally select above the 12 GiB policy line, so the budget
# is forced here.  These are the numbers in
# docs/specs/2026-12-25-qwen4-low-budget-slice-cache.md; they are not an RTX
# 3070 row.
#
#   scripts/qwen4_low_budget_cache_ab.sh [build-dir]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$HERE/build-release}"
BENCH="$BUILD/benchmarks/tinycoder_bench"
MODEL="${QWEN4_MODEL:-/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
RUNS="${QWEN4_AB_RUNS:-3}"
OUT="${QWEN4_AB_OUT:-/tmp/qwen4-low-budget-cache-ab}"

[ -x "$BENCH" ] || { echo "missing $BENCH" >&2; exit 1; }
[ -e "$MODEL" ] || { echo "missing model $MODEL" >&2; exit 1; }
mkdir -p "$OUT"

for budget in 3072 7168; do
    for run in $(seq 1 "$RUNS"); do
        for arm in 1 0; do
            log="$OUT/cache${budget}-fe${arm}-run${run}.log"
            TINYCODER_QWEN4_GPU_CACHE_MB="$budget" \
            TINYCODER_QWEN4_FULL_EXPS="$arm" \
                "$BENCH" --model "$MODEL" --n-prompts 512 --n-gen 128 \
                --threads 36 --gpu --reps 1 > "$log" 2>&1
            printf 'cache=%s full_exps=%s run=%s: ' "$budget" "$arm" "$run"
            grep -E '^tg128 \|' "$log" | tail -1
        done
    done
done

python3 - "$OUT" <<'PY'
import re
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
rows = defaultdict(lambda: {"pp": [], "tg": []})
pat = re.compile(
    r"^tg128 \|.*?\| ([0-9.]+) \+/- [0-9.]+ tok/s .*? \|\| pp512 \| "
    r"([0-9.]+) \+/- [0-9.]+ tok/s",
    re.MULTILINE,
)
for log in sorted(out.glob("cache*-fe*-run*.log")):
    m = re.match(r"cache(\d+)-fe([01])-run(\d+)\.log", log.name)
    if not m:
        continue
    key = (int(m.group(1)), int(m.group(2)))
    text = log.read_text(errors="replace")
    hit = pat.search(text)
    if not hit:
        print(f"could not parse {log}", file=sys.stderr)
        sys.exit(1)
    rows[key]["tg"].append(float(hit.group(1)))
    rows[key]["pp"].append(float(hit.group(2)))

print("budget  full_exps  pp512 mean±spread  tg128 mean±spread")
for budget in sorted({k[0] for k in rows}):
    for arm in (1, 0):
        vals = rows.get((budget, arm))
        if not vals:
            continue
        pp, tg = vals["pp"], vals["tg"]
        fmt = lambda v: f"{(min(v) + max(v)) / 2:.2f} ± {(max(v) - min(v)) / 2:.2f}"
        print(f"{budget:6d}  {arm:9d}  {fmt(pp):16s}  {fmt(tg)}")
PY
