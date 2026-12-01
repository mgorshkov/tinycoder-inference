# Operator instructions: confirm the issue-16 int8 fixes on the RTX 5090 (WSL)

This is a hand-off for one confirmation session on
[branch `int8-partial-tile-issue16`](../). It is the follow-up to the second
report on [issue #16](https://github.com/mgorshkov/tinycoder-inference/issues/16):
a 5090 run of `ada_blackwell_receipt.sh 120` passed while the GGUF int8 path
was faulting (`int8GemmStreamKQ6KTile32` out-of-bounds read; `gemvQ6KF32W8`
returning zeros).

Everything that can be checked without a Blackwell card has been checked on the
reference box (RTX 2080 Ti, sm_75); the Q6_K GEMM and GEMV are exact there
(9.7e-8 and 1.0e-7 on the reporter's shape). What is left is only observable on
the card, so this session is diagnostic, not a benchmark: **no throughput number
comes out of it**.

## Why this test

- The tools used to hide the fault. A launch returns success before an illegal
  address kills the kernel, so a faulted shape was scored as a numeric mismatch,
  and once the context was poisoned every later shape was reported as SKIP. The
  branch makes all three parity probes synchronize and **exit non-zero with the
  CUDA error**, and it stops the receipt from passing when no GGUF was gated.
- The branch also refuses `rows % 128 != 0` in `int8Gemm` (the dense kernels
  have no partial-row-tile clamp; a 48-row `ssm_alpha` read past its weights and
  corrupted the next token's rows). That is the defect that reproduced here on
  the issue's checkpoints; the Q6_K/sm_120 fault is the one that did not.
- `TINYCODER_INT8_Q6K=0` now disables the decode and expert GEMVs as well as the
  prefill GEMM, so it is a complete workaround if the card is still affected.

## What you need

- The **RTX 5090** (sm_120), idle. The box also reports a 5070 Ti (sm_120); pin
  the card and record which one is device 0.
- Branch `int8-partial-tile-issue16`, **without local patches** (see §1).
- `Ornith-1.5-9B-Q4_K_M.gguf` (the checkpoint from the report). Optional but
  useful: the 27B EXL3 directory and the issue's original
  `Qwen3.8-27B-UD-Q4_K_M.gguf` — the 27B Q4_K_M now answers the text-gate
  question on this tree on the reference box.
- `nvcc`/`cmake`/`cuobjdump` from the toolkit that built the binary,
  `compute-sanitizer`, `nvidia-smi`.

## 1. Get the code, drop the local patches

```bash
cd ~/tinycoder-inference
git fetch origin
git switch int8-partial-tile-issue16
git status --porcelain          # must print nothing
git rev-parse HEAD              # send this
```

The earlier session patched `CMakeLists.txt` and the parity tools locally. Those
tool patches are now superseded: they sorted shapes and turned faults into
SKIPs, which would hide exactly the failure this session is meant to capture.
Revert them (`git stash`, or `git restore --source=HEAD -- .`) before building.

## 2. Build for the card

```bash
rm -rf build
./scripts/build.sh --arch=120
cuobjdump --list-elf build/benchmarks/tinycoder_bench | grep -oE 'sm_[0-9]+' | sort -u
```

Expected: `sm_120` in the list. If the clean build fails at configure or link
without the old `CMakeLists.txt` patch, **stop and send the error** — that is a
separate build-portability bug (question 3 below), not something to work
around locally.

Pin the device before every run and record the mapping:

```bash
nvidia-smi -L
export CUDA_VISIBLE_DEVICES=0
```

## 3. Task A — the two paths, with the new tools

These must print a **named FAIL** if the card still faults, never a skip. The
expected healthy output is in brackets.

```bash
G=/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf

./build/unit_tests/int8_gemm_shape_probe --source "$G"
# [9 verified, 0 failed]

./build/unit_tests/int8_gemm_parity "$G" --seqlen 8 --rows 4 --max-shapes 40
# [~25 verified, 0 outside tolerance]

./build/unit_tests/gemv_decode_parity "$G"
# [12 verified, 0 outside tolerance]
```

Send the full output and the exit code of each. If a run exits 1, the first
`FAIL` line and the `[parity]` line before it are the deliverable.

## 4. Task B — the escape hatch must make Q6_K disappear

```bash
TINYCODER_INT8_Q6K=0 ./build/unit_tests/int8_gemm_parity "$G" \
    --seqlen 8 --rows 4 --max-shapes 40
TINYCODER_INT8_Q6K=0 ./build/unit_tests/gemv_decode_parity "$G"
```

Expected: the Q6_K shapes print `SKIP (Q6_K int8 disabled by
TINYCODER_INT8_Q6K)` and every remaining shape passes. If the workaround still
faults, that is itself a finding — send both outputs.

## 5. Task C — localise the wild read

The shape probe copies weights into its own `cudaMalloc`, so `memcheck` can be
trusted on it (unlike the old probe that read the checkpoint mmap).

```bash
compute-sanitizer --tool memcheck --print-limit 5 \
  ./build/unit_tests/int8_gemm_shape_probe --source "$G" \
  --shape 4096,248320,8,14

# which axis: tile width, and the other Q6_K shapes
compute-sanitizer --tool memcheck --print-limit 3 \
  ./build/unit_tests/int8_gemm_shape_probe --source "$G" \
  --shape 4096,248320,64,14 --shape 4096,248320,128,14 \
  --shape 4096,8192,8,14 --shape 5120,248320,8,14
```

`--shape` is `k,n,m,type`. For each error report: kernel name + offset, read or
write, access size, and the nearest-allocation line. That is the datum that can
be mapped to a source line; the earlier `+0x22e0` alone was not.

## 6. Task D — the receipt, with two models

This is the check that printed PASS while the int8 path was dead.

```bash
TC_MODELS="/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf \
           /data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw" \
  CUDA_VISIBLE_DEVICES=0 scripts/ada_blackwell_receipt.sh 120
```

Add the 27B Q4_K_M GGUF to `TC_MODELS` if it is still on the box. Send the whole
`/tmp/ada_blackwell_receipt/` directory; the summary line must now report
`parity probes: 3 run`.

## 7. Questions to answer

1. **Which card is device 0?** The box reports both a 5090 and a 5070 Ti, both
   sm_120. Send `nvidia-smi -L`. Does the fault reproduce when the *other* card
   is selected (`CUDA_VISIBLE_DEVICES=1`)? That separates card-specific from
   arch/toolkit-specific.
2. **Environment:** `nvcc --version`, the driver version, `uname -a`, and the
   exact build line `scripts/build.sh` printed.
3. **Build without the old CMake patch:** did it succeed? If not, paste the
   configure/link error. The branch does not carry the `find_library` →
   `CUDA::cublas/cublasLt` change; we cannot see that failure on CUDA 12.4.
4. **GEMV failure mode:** with the new tools, is `gemvQ6KF32W8` a named CUDA
   fault (non-zero exit) or a numeric mismatch? That separates "kernel died"
   from "kernel computed zeros".
5. **WSL/Windows GPU fault events:** `dmesg | grep -iE 'xid|nvrm'` around the
   failing run.
6. If the 27B Q4_K_M is available: does it answer the text-gate question
   ("The capital of France is **Paris**.")? The reference box passes on this
   tree with 40/65 layers offloaded.

## 8. What to send back

- `git rev-parse HEAD`, `nvidia-smi -L`, the build output line, and the answers
  to §7.
- Every command's output and exit code from §3–§6, plus the receipt directory.
- If anything differs from the bracketed expectations above, that difference is
  the finding: do not patch the tree to make it pass.

## Result (2026-11-30 session) and what is left

The first session answered the key question: **the fault was the probe, not the
kernel.** The synthetic probe ran the same Q6_K kernel, shape (`4096x248320`,
m=8) and tile from `cudaMalloc`'d weights, passed at relRMS 1.086e-07, and
produced **0 sanitizer errors** (m=64/128 and `5120,248320` likewise). The
real-checkpoint probes faulted on the first shape, and with
`TINYCODER_INT8_Q6K=0` the next shape (`token_embd`, Q4_K) faulted identically:
the fault follows the weight pointer. The probes were handing the checkpoint's
file mapping to the kernel, and WSL has no pageable-memory access
(`cudaDevAttrPageableMemoryAccess = 0`; the reference box reports 1). Both
probes now stage each shape's weights on the device and print that capability,
so this cannot be misread again.

Also from that session:

- The receipt's text gate refused the 9B because the file said
  `block_count = 33`, while the table's checkpoint (and HF's current file,
  5,910,782,848 B) has 32. Send `sha256sum` + size + where it came from; the
  gate was right to refuse an unlisted shape, and the receipt now runs its
  probes before that gate so a revision mismatch cannot hide card evidence.
- `DequantizeTest.Q2_K_Q8KernelVsReference` exposes a real AVX-512 host bug
  (min term counted 16 times). It is fixed in the tree; re-run the suite with
  `-DENABLE_AVX512=ON` to confirm, or with `ENABLE_AVX512=OFF` to see the AVX2
  path pass.

What is left is one re-run with the staged-weight probes: the three probe
commands in §3, the escape-hatch pair in §4, and the two-model receipt in §6.
The sanitizer step in §5 is no longer needed for this fault — the probe was
reading unmapped host memory, which is not a kernel bug to localise.
