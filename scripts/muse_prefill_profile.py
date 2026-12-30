#!/usr/bin/env python3
"""Aggregate a TINYCODER_MUSE_PROF log into prompt-prefill stage shares.

The profile emits one `[museprof] gpu total` block per attention/file stage.
For the long-prompt case the prompt chunks are the blocks above --min-ms; the
smaller blocks are the token tail and decode tokens.  Keeping only the large
blocks reports the prefill chunks, not the tail.

Usage:
    python3 scripts/muse_prefill_profile.py /tmp/muse_prof_after.log
"""
import argparse
import re
import sys
from collections import defaultdict

TOTAL_RE = re.compile(r"^\[museprof\] gpu total ([\d.]+) ms")
STAGE_RE = re.compile(r"^\[museprof\] (.+?)\s+([\d.]+) ms\s+[\d.]+%")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", help="TINYCODER_MUSE_PROF log")
    parser.add_argument("--min-ms", type=float, default=50.0)
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="divide the sums by this, e.g. 2 for a warmup+rep log",
    )
    args = parser.parse_args()
    if args.scale <= 0.0:
        print("muse_prefill_profile: --scale must be positive", file=sys.stderr)
        return 2

    blocks = []
    current = None
    try:
        stream = open(args.log, "r", encoding="utf-8")
    except OSError as exc:
        print(f"muse_prefill_profile: {exc}", file=sys.stderr)
        return 2
    with stream:
        for line in stream:
            total = TOTAL_RE.match(line)
            if total:
                if current is not None:
                    blocks.append(current)
                current = {
                    "total": float(total.group(1)),
                    "stages": defaultdict(float),
                }
                continue
            stage = STAGE_RE.match(line)
            if stage and current is not None:
                current["stages"][stage.group(1).strip()] += float(stage.group(2))
    if current is not None:
        blocks.append(current)

    kept = [b for b in blocks if b["total"] >= args.min_ms]
    total = sum(b["total"] for b in kept) / args.scale
    if not kept or total <= 0.0:
        print("muse_prefill_profile: no profile blocks above --min-ms", file=sys.stderr)
        return 2

    attention = sum(b["stages"].get("attention", 0.0) for b in kept) / args.scale
    stages = defaultdict(float)
    for block in kept:
        for name, ms in block["stages"].items():
            stages[name] += ms / args.scale

    print(f"chunks: {len(kept)}")
    print(f"total: {total:.2f} ms")
    print(f"attention: {attention:.2f} ms ({100.0 * attention / total:.1f}%)")
    for name, ms in sorted(stages.items(), key=lambda item: -item[1]):
        if name == "attention":
            continue
        print(f"{name}: {ms:.2f} ms ({100.0 * ms / total:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
