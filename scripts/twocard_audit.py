#!/usr/bin/env python3
"""Audit one process log for proof that both cards did the work.

Usage:
    python3 scripts/twocard_audit.py --kind {llama,tinycoder,exl3} [--log FILE]

Exit status is 0 only when devices 0 and 1 are both proven, 1 when the proof
is missing or shows one card, and 2 for usage errors.
"""

import argparse
import re
import sys
from collections import Counter

LLAMA_LAYER = re.compile(r"load_tensors: layer\s+\d+ assigned to device CUDA(\d+)")
QWEN4_FORWARD = re.compile(r"\[qwen4\] two-card forward complete: ([2-9]\d*) cards")
MUSE_FORWARD = re.compile(r"\[musegpu\] two-card forward complete")
PIPELINE_FORWARD = re.compile(
    r"\[pipeline\] two-card forward complete: ([2-9]\d*) cards, "
    r"card 0 layers \[(\d+),(\d+)\), card 1 layers \[(\d+),(\d+)\)")
FALLBACK = re.compile(
    r"staying single-card|single-card fallback|fallback to CPU|TP fallback|split build failed")
EXL3 = re.compile(r"TWOCARD exl3 device=(\d+) bytes=(\d+)")


def _audit_llama(lines):
    counts = Counter()
    proof = []
    for line in lines:
        match = LLAMA_LAYER.search(line)
        if not match:
            continue
        device = int(match.group(1))
        counts[device] += 1
        if device in (0, 1):
            proof.append(line)

    missing = [device for device in (0, 1) if counts[device] == 0]
    detail = f"layers: CUDA0={counts[0]}, CUDA1={counts[1]}"
    if missing:
        reason = "no layer assigned to " + " or ".join(
            f"CUDA{device}" for device in missing)
        return False, reason, proof, detail
    return True, "", proof, detail


def _pipeline_proof(line):
    match = PIPELINE_FORWARD.search(line)
    if not match:
        return False
    cards, a, b, b2, c = (int(group) for group in match.groups())
    return (cards >= 2 and a == 0 and 0 < b
            and b == b2 and b2 < c)


def _audit_tinycoder(lines):
    forward_seen = False
    fallback_seen = False
    proof = []
    for line in lines:
        forward_line = bool(
            QWEN4_FORWARD.search(line)
            or MUSE_FORWARD.search(line)
            or _pipeline_proof(line))
        fallback_line = bool(FALLBACK.search(line))
        if forward_line:
            forward_seen = True
        if fallback_line:
            fallback_seen = True
        if forward_line or fallback_line:
            proof.append(line)

    if fallback_seen:
        return False, "fallback diagnostic present", proof, ""
    if not forward_seen:
        return (
            False,
            "no completed two-card forward (placement is not proof)",
            proof,
            "",
        )
    return True, "", proof, "completed two-card forward"


def _audit_exl3(lines):
    reports = {}
    for line in lines:
        match = EXL3.search(line)
        if match:
            reports[int(match.group(1))] = (int(match.group(2)), line)

    problems = []
    proof = []
    for device in (0, 1):
        if device not in reports:
            problems.append(f"no memory report for device {device}")
            continue
        byte_count, line = reports[device]
        proof.append(line)
        if byte_count <= 0:
            problems.append(f"device {device} reports {byte_count} bytes")

    detail = ", ".join(
        f"device {device}={reports[device][0]} bytes"
        for device in (0, 1)
        if device in reports
    )
    if problems:
        return False, "; ".join(problems), proof, detail
    return True, "", proof, detail


def audit(kind, lines):
    if kind == "llama":
        return _audit_llama(lines)
    if kind == "tinycoder":
        return _audit_tinycoder(lines)
    return _audit_exl3(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit a process log for two-card placement proof.")
    parser.add_argument(
        "--kind",
        required=True,
        choices=("llama", "tinycoder", "exl3"),
        help="engine that produced the log",
    )
    parser.add_argument("--log", metavar="FILE",
                        help="process log to read; standard input when omitted")
    args = parser.parse_args(argv)

    try:
        if args.log is None:
            lines = sys.stdin.read().splitlines()
        else:
            with open(args.log, "r", encoding="utf-8", errors="replace") as stream:
                lines = stream.read().splitlines()
    except OSError as exc:
        parser.error(str(exc))

    ok, reason, proof, detail = audit(args.kind, lines)
    summary = f"twocard audit: kind={args.kind} result={'PASS' if ok else 'FAIL'}"
    if detail:
        summary += f" ({detail})"
    print(summary)
    for line in proof:
        print(line)
    if not ok:
        print(f"reason: {reason}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
