#!/usr/bin/env bash
# ada_blackwell_receipt.sh — proof of a run, for an Ada (sm_89) or Blackwell
# (sm_120, optionally sm_86) card, on one machine, in one run.
#
# Why this script exists: no Ada or Blackwell GPU is present on the reference
# box, so everything this repository can prove about 4090/5090 before a card
# runs is compile-time: the binary carries native SASS for that architecture,
# the kernel self-test launches, and the forward actually executes on the GPU.
# This script is that run.  It refuses to publish a throughput number whose
# text gate failed or whose implied bandwidth exceeds the card's roof, and it
# writes one artefact per claim instead of a summary someone has to trust.
#
#   scripts/ada_blackwell_receipt.sh [arch] [outdir]
#       arch   86, 89 or 120 (default: the visible GPU's compute capability)
#       outdir default /tmp/ada_blackwell_receipt
#
# Environment:
#   TC_BUILD      build tree to inspect/run       (default: build)
#   TC_MODELS     checkpoints to bench, space-separated; default: the two rows
#                 that exist on the reference box, filtered by presence
#   TC_THREADS    CPU threads for the bench       (default: 36)
#   CUOBJDUMP     cuobjdump to use                (default: next to nvcc on PATH;
#                 must be the toolkit that built the binary, not an older system one)
#   TC_ROOF_GBPS  memory roof override            (default per arch)
#   TC_PARAMS_B   params in billions for the prefill roof check (optional)
#   ALLOW_ANY=1   skip the device-architecture guard (to test the script)
#
# Exit status: 0 = every check that ran passed.  A skipped row is not a pass:
# it is printed as SKIP with the reason and does not hide a failure.
set -uo pipefail

ARCH="${1:-}"
OUT="${2:-/tmp/ada_blackwell_receipt}"
TC_BUILD="${TC_BUILD:-build}"
TC_THREADS="${TC_THREADS:-36}"
TC_MODELS="${TC_MODELS:-/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf /data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw}"
TC_SMALL_MODEL="${TC_SMALL_MODEL:-}"
BENCH="${TC_BUILD}/benchmarks/tinycoder_bench"

say() { printf '\n=== %s\n' "$*"; }
die() { printf 'ada_blackwell_receipt: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

[ -x "${BENCH}" ] || die "${BENCH} missing; build first (scripts/build.sh)"
have nvidia-smi || die "nvidia-smi not found"
# Use the cuobjdump that belongs to the toolkit that built the binary: the
# system one may be older than the cubin (CUDA 12.4's cannot read sm_120).
have nvcc || die "nvcc not found (CUDA Toolkit bin/ must be on PATH)"
if [ -z "${CUOBJDUMP:-}" ]; then
    CUOBJDUMP="$(dirname "$(command -v nvcc)")/cuobjdump"
    [ -x "${CUOBJDUMP}" ] || CUOBJDUMP="$(command -v cuobjdump 2>/dev/null || true)"
fi
[ -n "${CUOBJDUMP}" ] && [ -x "${CUOBJDUMP}" ] ||
    die "cuobjdump not found (CUDA Toolkit bin/ must be on PATH)"
# arch_check.py resolves cuobjdump through PATH; put the toolkit's first.
export PATH="$(dirname "${CUOBJDUMP}"):${PATH}"
mkdir -p "${OUT}"

nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,clocks.max.sm,clocks.max.mem \
           --format=csv > "${OUT}/00_device.txt" 2>&1
cat "${OUT}/00_device.txt"

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]')"
NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[ -n "${ARCH}" ] || ARCH="${CC/./}"
case "${ARCH}" in
    86|89|120) : ;;
    *) die "unsupported arch '${ARCH}' (expected 86, 89 or 120)" ;;
esac
WANT_CC="${ARCH:0:${#ARCH}-1}.${ARCH: -1}"

say "device guard"
echo "device=${NAME} compute_cap=${CC} requested=sm_${ARCH}" | tee -a "${OUT}/00_device.txt"
if [ "${CC}" != "${WANT_CC}" ]; then
    if [ "${ALLOW_ANY:-0}" = "1" ]; then
        echo "ALLOW_ANY=1: running the static checks on a ${CC} device for sm_${ARCH}"
    else
        die "wrong device: compute_cap=${CC} (${NAME}); this receipt is for sm_${ARCH}.
Set ALLOW_ANY=1 only to exercise the script, never to publish a number."
    fi
fi

case "${ARCH}" in
    86)  DEF_ROOF=936 ;;
    89)  DEF_ROOF=1008 ;;
    120) DEF_ROOF=1792 ;;
esac
ROOF_GBPS="${TC_ROOF_GBPS:-${DEF_ROOF}}"

say "kernel images (the claim is native SASS, not JIT)"
{
    echo "# ${BENCH}"
    "${CUOBJDUMP}" --list-elf "${BENCH}" 2>&1 | grep -oE 'sm_[0-9]+' | sort -u
} | tee "${OUT}/01_elf.txt"
if ! "${CUOBJDUMP}" --list-elf "${BENCH}" 2>/dev/null | grep -q "sm_${ARCH}"; then
    die "the binary carries no sm_${ARCH} cubin: any number would be JIT'd code.
Rebuild on/for this card: ./scripts/build.sh --arch=${ARCH}"
fi

say "static kernel budgets (scripts/arch_check.py)"
if [ -f scripts/arch_check.py ]; then
    # Audit the card's own architecture.  A mixed build also carries sm_75/80/86
    # (or 89) for portability, but those cubins never execute on this card; a
    # compiler-induced register change there must not block a 5090 receipt.
    python3 scripts/arch_check.py --build-dir "${TC_BUILD}" --arch "${ARCH}" \
        > "${OUT}/02_arch_check.txt" 2>&1
    rc=$?
    tail -2 "${OUT}/02_arch_check.txt"
    [ "${rc}" -eq 0 ] || die "arch_check failed for sm_${ARCH} (see 02_arch_check.txt)"
else
    echo "SKIP: scripts/arch_check.py missing" | tee "${OUT}/02_arch_check.txt"
fi

say "kernel self-test (native SASS must actually launch)"
# A tiny model, one token: this is about the launch, not the throughput.
SMALL="${TC_SMALL_MODEL}"
for m in ${TC_SMALL_MODEL:-} \
         /data/models/qwen/qwen2.5/Qwen2.5-0.5B-Instruct-Q2_K.gguf \
         /data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf; do
    [ -n "${m}" ] && [ -e "${m}" ] && { SMALL="${m}"; break; }
done
if [ -n "${SMALL}" ]; then
    "${BENCH}" --model "${SMALL}" --gpu --n-prompts 8 --n-gen 1 --reps 1 \
        --threads "${TC_THREADS}" > "${OUT}/03_selftest.log" 2>&1
    rc=$?
    grep -E "kernel self-test|compute path|FATAL|forward failed" "${OUT}/03_selftest.log" |
        tee "${OUT}/03_selftest.txt"
    [ "${rc}" -eq 0 ] || die "GPU self-test/bench failed (03_selftest.log)"
    grep -q "\[bench\] compute path: GPU" "${OUT}/03_selftest.log" ||
        die "the bench did not report the GPU path; refusing to continue"
    grep -q "sm_${ARCH}" "${OUT}/01_elf.txt" || die "no sm_${ARCH} image after all"
else
    echo "SKIP: no small checkpoint found for the self-test (the bench's --gpu
pre-upload runs the same self-test before any number is printed)" |
        tee "${OUT}/03_selftest.txt"
fi

say "kernel parity probes (the card, not just the bench)"
# Probes run BEFORE the text gate on purpose: the card evidence they produce
# must exist even when one checkpoint is unlisted (a text-gate skip is a
# checkpoint-revision problem, not a card problem).  The text gate then decides
# whether a throughput row may be published.
PARITY_FAIL=0
UT="${TC_BUILD}/unit_tests"
MODELS=""
for m in ${TC_MODELS:-}; do
    if [ -e "${m}" ]; then
        MODELS="${MODELS} ${m}"
    else
        echo "SKIP missing ${m}"
    fi
done
[ -n "${MODELS}" ] || die "TC_MODELS names no existing checkpoint; nothing to probe or bench"
for t in exl3_gpu_parity int8_gemm_parity gemv_decode_parity tiny_logits_probe; do
    [ -x "${UT}/${t}" ] ||
        echo "SKIP: ${UT}/${t} not built (build the unit_tests targets to include it)" |
            tee -a "${OUT}/04b_skipped.txt"
done
if [ -x "${UT}/exl3_gpu_parity" ]; then
    "${UT}/exl3_gpu_parity" > "${OUT}/04b_exl3_parity.log" 2>&1 || PARITY_FAIL=1
    printf 'exl3_gpu_parity: %s  (%s FAIL lines)\n' \
        "$([ "${PARITY_FAIL}" -eq 0 ] && echo PASS || echo FAIL)" \
        "$(grep -c '\[FAIL\]' "${OUT}/04b_exl3_parity.log" 2>/dev/null || true)" |
        tee "${OUT}/04b_exl3_parity.txt"
fi
# Every GGUF row, not just the first: the EXL3 row runs the cuBLAS/EXL3 path
# and cannot exercise int8Gemm or the Q6_K/Q8_0 GEMVs.  A receipt that benches
# only an EXL3 checkpoint therefore says nothing about the GGUF int8 path --
# which is how the reported 5090 Q6_K int8 fault (issue #16 follow-up) sat
# behind a passing single-model receipt.
GGUFS=""
for m in ${MODELS}; do
    [ -f "${m}" ] && GGUFS="${GGUFS} ${m}"
done
if [ -z "${GGUFS}" ]; then
    die "no GGUF checkpoint was given: the int8 prefill GEMM and the decode GEMV
were never probed, and an EXL3 row alone cannot certify this card.
Pass a GGUF in TC_MODELS, e.g.
  TC_MODELS=\"/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf <exl3-dir>\" scripts/ada_blackwell_receipt.sh ${ARCH}"
fi
PROBES_RUN=0
FIRST_GGUF=""
for m in ${GGUFS}; do
    label="$(basename "${m}")"
    [ -n "${FIRST_GGUF}" ] || FIRST_GGUF="${m}"
    if [ -x "${UT}/int8_gemm_parity" ]; then
        "${UT}/int8_gemm_parity" "${m}" --seqlen 1,8,64,128 \
            > "${OUT}/04b_int8_gemm_parity_${label}.log" 2>&1 || PARITY_FAIL=1
        tail -1 "${OUT}/04b_int8_gemm_parity_${label}.log" |
            tee "${OUT}/04b_int8_gemm_parity_${label}.txt"
        PROBES_RUN=$((PROBES_RUN + 1))
    else
        echo "SKIP: ${UT}/int8_gemm_parity not built (prefill int8 GEMM unprobed)" |
            tee -a "${OUT}/04b_skipped.txt"
    fi
    if [ -x "${UT}/gemv_decode_parity" ]; then
        "${UT}/gemv_decode_parity" "${m}" \
            > "${OUT}/04b_gemv_decode_parity_${label}.log" 2>&1 || PARITY_FAIL=1
        tail -1 "${OUT}/04b_gemv_decode_parity_${label}.log" |
            tee "${OUT}/04b_gemv_decode_parity_${label}.txt"
        PROBES_RUN=$((PROBES_RUN + 1))
    else
        echo "SKIP: ${UT}/gemv_decode_parity not built (decode GEMV unprobed)" |
            tee -a "${OUT}/04b_skipped.txt"
    fi
done
# The synthetic contract probe: no checkpoint has a row count that is not a
# multiple of 128 in a projection int8Gemm is asked to prefill, so only this
# tool can gate the partial-row-tile refusal that a 48-row ssm_alpha tensor
# used to trip.
if [ -x "${UT}/int8_gemm_shape_probe" ]; then
    "${UT}/int8_gemm_shape_probe" --source "${FIRST_GGUF}" \
        > "${OUT}/04b_int8_shape_probe.log" 2>&1
    sprc=$?
    if [ "${sprc}" -eq 0 ]; then
        PROBES_RUN=$((PROBES_RUN + 1))
    elif grep -q "no Q6_K tensor" "${OUT}/04b_int8_shape_probe.log"; then
        # The probe synthesises its shapes from a real Q6_K block run; a
        # checkpoint without one cannot exercise it.  Say so instead of
        # pretending the contract was tested.
        echo "SKIP: ${FIRST_GGUF} carries no Q6_K tensor for the shape probe" |
            tee -a "${OUT}/04b_skipped.txt"
    else
        PARITY_FAIL=1
    fi
    tail -1 "${OUT}/04b_int8_shape_probe.log" |
        tee "${OUT}/04b_int8_shape_probe.txt"
else
    echo "SKIP: ${UT}/int8_gemm_shape_probe not built (partial-tile contract unprobed)" |
        tee -a "${OUT}/04b_skipped.txt"
fi
[ "${PROBES_RUN}" -gt 0 ] || die "no kernel parity probe ran; this receipt has no card evidence"
for m in ${MODELS}; do
    if [ -d "${m}" ] && [ -x "${UT}/tiny_logits_probe" ]; then
        "${UT}/tiny_logits_probe" "${m}" "def hello():" \
            > "${OUT}/04b_logits_probe.log" 2>&1 || PARITY_FAIL=1
        grep -m1 "top1: id=" "${OUT}/04b_logits_probe.log" |
            tee "${OUT}/04b_logits_probe.txt"
        # The documented gate is id=198 for the 27B 1.60bpw EXL3 checkpoint;
        # other EXL3 checkpoints have their own token id.
        case "${m}" in
            *1.60bpw*) grep -q "top1: id=198" "${OUT}/04b_logits_probe.log" ||
                           PARITY_FAIL=1 ;;
        esac
        break
    fi
done
[ "${PARITY_FAIL}" -eq 0 ] || die "a kernel parity probe failed; no numbers published"

say "text gate (a throughput number only exists if this passes)"
TEXT_FAIL=0
GATE_FAIL=0
BENCHED=""
for m in ${MODELS}; do
    label="$(basename "${m}")"
    if [ -x scripts/text_gate.sh ]; then
        TEST_BIN="${TC_BUILD}/unit_tests/tinycoder_test" \
            scripts/text_gate.sh "${m}" > "${OUT}/04_text_gate_${label}.txt" 2>&1
        grc=$?
        if [ "${grc}" -ne 0 ]; then
            echo "TEXT GATE FAIL: ${m} (see 04_text_gate_${label}.txt)"
            TEXT_FAIL=1
            GATE_FAIL=1
            continue
        fi
        echo "text gate PASS: ${m}"
        BENCHED="${BENCHED} ${m}"
    else
        echo "SKIP: scripts/text_gate.sh missing; no row will be benched"
    fi
done
[ "${GATE_FAIL}" -eq 0 ] || die "at least one text gate failed; no numbers published"

if [ -z "${BENCHED}" ]; then
    say "no checkpoint was gated; nothing to bench"
    echo "Set TC_MODELS=\"/path/a.gguf /path/b.gguf\" to bench specific rows." |
        tee "${OUT}/RECEIPT.md"
    exit 0
fi

say "benchmarks (serial, default environment, 3 runs)"
: > "${OUT}/05_physics.txt"
BENCH_FAIL=0
PHYS_FAIL=0
PHYS_WARN=0
for m in ${BENCHED}; do
    label="$(basename "${m}")"
    if [ -d "${m}" ]; then
        size_bytes=$(du -sb "${m}" | cut -f1)
    else
        size_bytes=$(stat -c %s "${m}" 2>/dev/null || echo 0)
    fi
    for run in 1 2 3; do
        "${BENCH}" --model "${m}" --gpu --n-prompts 512 --n-gen 128 --reps 1 \
            --threads "${TC_THREADS}" > "${OUT}/05_bench_${label}_run${run}.log" 2>&1
        trc=$?
        tailline=$(grep -E "^tg128 \|" "${OUT}/05_bench_${label}_run${run}.log" | tail -1)
        echo "run ${run}: ${tailline:-FAILED (exit ${trc})}"
        [ "${trc}" -eq 0 ] || BENCH_FAIL=1
    done
    # Physics: decode tok/s times the resident weight bytes must sit under the
    # card's memory roof.  The file (or checkpoint directory) size is an UPPER
    # BOUND on resident bytes, so only a value above 2x the roof is impossible
    # without knowing the resident set; 1-2x is a warning to verify it (the EXL3
    # embedding table and a separate LM head are not always resident).
    if [ "${size_bytes}" -gt 0 ]; then
        tg=$(grep -hE "^tg128 \|" "${OUT}/05_bench_${label}_run"*.log |
            sed -E 's/^tg128 \| [0-9]+ threads \| ([0-9.]+) \+.*/\1/' |
            sort -n | tail -1)
        if [ -n "${tg}" ]; then
            implied=$(awk -v b="${size_bytes}" -v t="${tg}" 'BEGIN{printf "%.1f", b*t/1e9}')
            pct=$(awk -v i="${implied}" -v r="${ROOF_GBPS}" 'BEGIN{printf "%.1f", 100*i/r}')
            verdict="ok"
            awk -v i="${implied}" -v r="${ROOF_GBPS}" 'BEGIN{exit !(i>2*r)}' &&
                verdict="IMPOSSIBLE"
            if [ "${verdict}" = "ok" ]; then
                awk -v i="${implied}" -v r="${ROOF_GBPS}" 'BEGIN{exit !(i>r)}' &&
                    verdict="WARN"
            fi
            printf '%-34s tg=%-9s implied=%-9s GB/s roof=%s GB/s (%s%% ) %s\n' \
                "${label}" "${tg}" "${implied}" "${ROOF_GBPS}" "${pct}" "${verdict}" |
                tee -a "${OUT}/05_physics.txt"
            case "${verdict}" in
                IMPOSSIBLE)
                    echo "  decode is >2x the memory roof using the file size as an upper bound: no kernel did the work"
                    PHYS_FAIL=1
                    ;;
                WARN)
                    echo "  decode is above the roof if the whole file is resident; verify the resident bytes (deferred embeddings/LM head) before publishing"
                    PHYS_WARN=1
                    ;;
            esac
        fi
    fi
done

say "summary"
{
    echo "# Ada/Blackwell receipt — sm_${ARCH}"
    echo
    echo "- device: $(head -2 "${OUT}/00_device.txt" | tail -1)"
    echo "- native cubin: $(grep "sm_${ARCH}" "${OUT}/01_elf.txt" | head -1) present"
    echo "- kernel self-test: $(grep -c 'compute path: GPU' "${OUT}/03_selftest.log" 2>/dev/null || echo 0) GPU path report(s)"
    echo "- text gates: $([ "${TEXT_FAIL}" -eq 0 ] && echo PASS || echo FAIL)"
    echo "- benchmarks: $([ "${BENCH_FAIL}" -eq 0 ] && echo PASS || echo FAIL); logs 05_bench_*"
    echo "- physics: $(if [ "${PHYS_FAIL}" -ne 0 ]; then echo FAIL; elif [ "${PHYS_WARN}" -ne 0 ]; then echo "WARN (upper-bound check)"; else echo PASS; fi); see 05_physics.txt"
    skipped=0
    [ -f "${OUT}/04b_skipped.txt" ] && skipped=$(wc -l < "${OUT}/04b_skipped.txt")
    echo "- parity probes: ${PROBES_RUN} run (int8 GEMM + decode GEMV per GGUF, shape contract)"
    echo "- parity probes skipped: ${skipped} (see 04b_skipped.txt)"
    echo
    echo "A row above the memory roof is a defect; a row whose text gate failed is not a result."
} > "${OUT}/RECEIPT.md"
cat "${OUT}/RECEIPT.md"

[ $((TEXT_FAIL + BENCH_FAIL + PHYS_FAIL)) -eq 0 ] || exit 1
