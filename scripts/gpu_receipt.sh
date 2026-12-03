#!/usr/bin/env bash
# gpu_receipt.sh — proof of a run, for any card from sm_70 to sm_121, on one
# machine, in one run.  (Was ada_blackwell_receipt.sh; that name still works.)
#
# Why this script exists: no A100, H100, B200 or B300 is present on the
# reference box (and no Ada/Blackwell consumer card either), so everything this
# repository can prove about those parts before one runs is compile-time: the binary carries native SASS for that architecture,
# the kernel self-test launches, and the forward actually executes on the GPU.
# This script is that run.  It refuses to publish a throughput number whose
# text gate failed or whose implied bandwidth exceeds the card's roof, and it
# writes one artefact per claim instead of a summary someone has to trust.
#
#   scripts/gpu_receipt.sh [arch] [outdir]
#       arch   any compute capability this build carries (default: the visible
#              GPU's): 75 80 86 89 90 100 103 107 120 121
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
die() { printf 'gpu_receipt: %s\n' "$*" >&2; exit 1; }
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
# MIG mode and the toolkit belong in the record: a 1g slice receipt and a
# full-card receipt are different claims, and a cubin read by a different
# toolkit than the one that wrote it is a different claim too.
{
    echo "# mig mode: $(nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader 2>/dev/null || echo unknown)"
    echo "# toolkit: $("${CUOBJDUMP}" --version 2>/dev/null | grep -m1 -E 'release|version' || echo unknown)"
    echo "# device 0 only: the engine uses device 0 and this receipt certifies that device"
} >> "${OUT}/00_device.txt"
cat "${OUT}/00_device.txt"

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]')"
NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[ -n "${ARCH}" ] || ARCH="${CC/./}"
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

# The roof and the int8 ceiling come from the ENGINE, not from a second table
# here: `tinycoder_bench --print-caps` reads them from include/gpu/GpuCaps.hpp and
# from the device name.  Two copies of this table is how a receipt certifies a
# T4 against the 2080 Ti's 616 GB/s.
CAPS_LINE="$("${BENCH}" --print-caps 2>/dev/null | grep -m1 '^\[bench\] caps:' || true)"
if [ -z "${CAPS_LINE}" ]; then
    die "${BENCH} --print-caps printed nothing; rebuild the bench from this tree
(the receipt needs the engine's own roof, not a copy of it)"
fi
echo "${CAPS_LINE}" >> "${OUT}/00_device.txt"
CAPS_ROOF="$(printf '%s\n' "${CAPS_LINE}" | sed -n 's/.*roof_gbps=\([0-9]*\).*/\1/p')"
CAPS_TOPS="$(printf '%s\n' "${CAPS_LINE}" | sed -n 's/.*int8_tops=\([0-9]*\).*/\1/p')"
[ -n "${CAPS_ROOF}" ] || CAPS_ROOF=0
[ -n "${CAPS_TOPS}" ] || CAPS_TOPS=0
if [ -n "${TC_ROOF_GBPS:-}" ]; then
    ROOF_GBPS="${TC_ROOF_GBPS}"
    ROOF_SOURCE="TC_ROOF_GBPS override"
elif [ "${CAPS_ROOF}" -gt 0 ]; then
    ROOF_GBPS="${CAPS_ROOF}"
    ROOF_SOURCE="bench --print-caps (device name, else arch)"
else
    die "the engine has no memory roof for ${NAME} (sm_${ARCH}); pass TC_ROOF_GBPS=<GB/s>"
fi

say "kernel images (the claim is native SASS, not JIT)"
{
    echo "# ${BENCH}"
    "${CUOBJDUMP}" --list-elf "${BENCH}" 2>&1 | grep -oE 'sm_[0-9]+' | sort -u
} | tee "${OUT}/01_elf.txt"
# grep the captured list, not the live pipeline: `set -o pipefail` plus `grep -q`
# makes cuobjdump's SIGPIPE (141) the pipeline's status, so the check failed on a
# binary that does carry the cubin.
if ! grep -q "sm_${ARCH}" "${OUT}/01_elf.txt"; then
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
    # The static budgets are part of L3; a receipt without them is not one.
    die "scripts/arch_check.py missing; run this from the repository root"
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
    if grep -q "TINYCODER_FAKE_CC" "${OUT}/03_selftest.log" 2>/dev/null; then
        die "TINYCODER_FAKE_CC is set in this environment; unset it and re-run. A
receipt for one card cannot be produced by a process told it is another."
    fi
    # The engine's own answer, not a second implementation of the rule: this is
    # what the dispatch will actually do on this card.
    POLICY_LINE="$(grep -m1 '^\[gpu\] arch:' "${OUT}/03_selftest.log" 2>/dev/null || true)"
    if [ -n "${POLICY_LINE}" ]; then
        echo "${POLICY_LINE}" | tee "${OUT}/03_policy.txt"
    else
        echo "WARN: the engine printed no [gpu] arch: line (old build?); the"
        echo "      routing policy this run used is UNKNOWN" | tee "${OUT}/03_policy.txt"
    fi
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
# Every probe is required.  "A skipped probe" is how a receipt once certified a
# card whose int8 GEMM was never run: only PROBES_RUN > 0 used to be checked, so
# a tree with one tool present exited 0 while the shape contract, the decode
# GEMV and the EXL3 fused GEMM had never executed.
for t in exl3_gpu_parity int8_gemm_parity gemv_decode_parity int8_gemm_shape_probe; do
    [ -x "${UT}/${t}" ] ||
        die "${UT}/${t} is not built; this receipt needs all four parity probes.
Build them with: cmake --build ${TC_BUILD} --target exl3_gpu_parity int8_gemm_parity gemv_decode_parity int8_gemm_shape_probe"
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

# Prefill ceiling.  Bytes/s cannot catch a prefill that skips work (issue #16's
# failure was 800 failed launches per token, and only the decode row was
# impossible); the parameter count times tokens/s can.  TC_PARAMS_B is the
# model's parameter count in billions, supplied by the operator because nothing
# in the GGUF metadata is authoritative for every architecture.
#
# The ceiling is the engine's (archInt8Tops in include/gpu/GpuCaps.hpp): the
# vendor's dense INT8 figure for the fastest card on the compute capability, so a
# row above it did not run the GEMM.  A row well below it is normal -- the engine
# uses warp-level mma.sync, and on sm_100 the vendor figure assumes tcgen05.  A 0
# here means "no published figure": the check is skipped rather than guessed.
if [ -n "${TC_PARAMS_B:-}" ]; then
    PEAK="${CAPS_TOPS}"
    if [ -z "${PEAK}" ] || [ "${PEAK}" -eq 0 ]; then
        echo "SKIP: no published dense-INT8 peak for sm_${ARCH}; prefill TFLOPS not checked" |
            tee -a "${OUT}/05_physics.txt"
    else
        for m in ${BENCHED}; do
            label="$(basename "${m}")"
            pp=$(grep -hE "^tg128 \|" "${OUT}/05_bench_${label}_run"*.log |
                sed -E 's/.*pp512 \| ([0-9.]+) \+.*/\1/' | sort -n | tail -1)
            [ -n "${pp}" ] || continue
            tf=$(awk -v p="${TC_PARAMS_B}" -v t="${pp}" 'BEGIN{printf "%.0f", 2*p*1e9*t/1e12}')
            pc=$(awk -v i="${tf}" -v r="${PEAK}" 'BEGIN{printf "%.0f", 100*i/r}')
            verdict="ok"
            awk -v i="${tf}" -v r="${PEAK}" 'BEGIN{exit !(i>r)}' && verdict="IMPOSSIBLE"
            printf '%-34s pp512=%-9s implied=%-6s TFLOPS peak=%s (%s%%) %s\n' \
                "${label}" "${pp}" "${tf}" "${PEAK}" "${pc}" "${verdict}" |
                tee -a "${OUT}/05_physics.txt"
            [ "${verdict}" = "ok" ] || PHYS_FAIL=1
        done
    fi
else
    echo "SKIP: TC_PARAMS_B unset, so prefill TFLOPS cannot be checked (set it to the"
    echo "      model's parameter count in billions, e.g. TC_PARAMS_B=9)" |
        tee -a "${OUT}/05_physics.txt"
fi

# Optional routing A/B: on an unmeasured card the i-quant routing is the status
# quo, and this is how a tester produces the evidence that it should change.
# Both arms are recorded; neither is a published row.
if [ "${TC_POLICY_AB:-0}" = "1" ] && [ -n "${BENCHED}" ]; then
    say "policy A/B (TINYCODER_IQ2XS_INT8=0 vs 1), recorded, not for publication"
    first_bench=$(echo "${BENCHED}" | awk '{print $1}')
    : > "${OUT}/09_policy_ab.txt"
    for arm in 0 1; do
        TINYCODER_IQ2XS_INT8="${arm}" "${BENCH}" --model "${first_bench}" --gpu \
            --n-prompts 512 --n-gen 128 --reps 1 --threads "${TC_THREADS}" \
            > "${OUT}/09_policy_ab_arm${arm}.log" 2>&1
        line=$(grep -E "^tg128 \|" "${OUT}/09_policy_ab_arm${arm}.log" | tail -1)
        echo "arm TINYCODER_IQ2XS_INT8=${arm}: ${line:-FAILED}" | tee -a "${OUT}/09_policy_ab.txt"
    done
fi

say "summary"
{
    echo "# GPU receipt — sm_${ARCH}"
    echo
    echo "- device: $(head -2 "${OUT}/00_device.txt" | tail -1)"
    echo "- native cubin: $(grep "sm_${ARCH}" "${OUT}/01_elf.txt" | head -1) present"
    echo "- memory roof: ${ROOF_GBPS} GB/s (from ${ROOF_SOURCE})"
    echo "- policy (engine): $(sed -n 's/^\[gpu\] arch: //p' "${OUT}/03_policy.txt" 2>/dev/null | head -1)"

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
