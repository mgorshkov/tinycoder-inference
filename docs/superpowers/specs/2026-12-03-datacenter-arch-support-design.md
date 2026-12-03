# Datacenter GPU support: A100 → B300, and being honest about Rubin

Status: design for approval, 2026-12-03. Branch `datacenter-arch-support`.
No engine code is changed by this document; §8 lists the decisions I need from you
and §7 the ones I have already made.

## 1. Why now

The engine is built and measured against one card, the RTX 2080 Ti (sm_75), plus a
single RTX 3090 (sm_86) and an Orin Nano (sm_87) borrowed for two campaigns. Every
`isSm86()` / `isAmpere()` / `major == 8` predicate in the tree, and every shape
table in `GemmDispatch.cu`, is a measurement taken on one of those three parts.

External testers will now run the same binary on A100 (sm_80), H100/H200 (sm_90),
B100/B200/GB200 (sm_100), B300/GB300 (sm_103) and possibly RTX PRO 6000
Blackwell (sm_120) machines. None of those has ever been run. Two things can go
wrong and they are not the same:

1. **It does not run.** Issue #16 was this: no native cubin, the driver rejected
   the embedded PTX, every launch failed, and the benchmark still printed
   2,184 tok/s on a 15.7 GB model (19x the card's memory roof). One self-test
   launch now catches that class, and `scripts/gpu_failure_gate.sh` proves the
   gate has teeth.
2. **It runs, wrongly or slowly, and nobody can tell.** That is the failure this
   design is mostly about: routing decisions that are a function of the card,
   made by predicates nobody can test without that card, and asserted by a static
   audit whose per-architecture constants are missing or wrong for these parts.

## 2. The cards, from NVIDIA's documentation

Verified against NVIDIA's compute-capability list
(https://developer.nvidia.com/cuda/gpus), the CUDA programming guide's
per-compute-capability limits
(https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
and the toolkit release notes
(https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html).

| Card | cc | nvcc target | SMs | smem/SM | smem/block opt-in | threads/SM | memory |
|---|---|---|---|---|---|---|---|
| T4 | 7.5 | sm_75 | 40 | 64 KB | 64 KB | 1024 | 16 GB GDDR6, 320 GB/s |
| V100 | 7.0 | sm_70 | 80 | 96 KB | 96 KB | 2048 | 16/32 GB HBM2, 900 GB/s |
| A100 / A800 | 8.0 | sm_80 | 108 | 164 KB | 163 KB | 2048 | 40/80 GB HBM2e, 2.0 TB/s |
| A30 | 8.0 | sm_80 | 56 | 164 KB | 163 KB | 2048 | 24 GB HBM2, 933 GB/s |
| A10 / A10G / A16 / A2 / A40 | 8.6 | sm_86 | 72 / 72 / 4×16 / 16 / 84 | 100 KB | 99 KB | 1536 | GDDR6, 200–696 GB/s |
| L4 / L20 / L40 / L40S | 8.9 | sm_89 | 60 / 92 / 142 / 142 | 100 KB | 99 KB | 1536 | GDDR6, 300–864 GB/s |
| H100 / H200 / H800 / H20 / GH200 | 9.0 | sm_90 | 132 (H20: 78) | 228 KB | 227 KB | 2048 | HBM3/HBM3e, 2.0–4.8 TB/s |
| B100 / B200 / GB200 | 10.0 | sm_100 | 148 (B200) | 228 KB | 227 KB | 2048 | 180–192 GB HBM3e, 8 TB/s |
| B300 / GB300 | 10.3 | sm_103 | 160 | 228 KB | 227 KB | 2048 | 288 GB HBM3e, 8 TB/s |
| Rubin | 10.7 | sm_107 (CUDA ≥ 13.4) | n/p | 328 KB | 327 KB | 2048 | 288 GB HBM4 |
| RTX PRO 6000 Blackwell / "B40" | 12.0 | sm_120 | 188 | 100 KB | 99 KB | 1536 | GDDR7, ~1.8 TB/s |
| GB10 (DGX Spark) | 12.1 | sm_121 | n/p | 100 KB | 99 KB | 1536 | unified LPDDR5X |

Facts that change the design:

- **The toolkit, not the card, decides what can be built.** sm_80/86 need
  CUDA ≥ 11.0/11.1; sm_89/sm_90 need ≥ 11.8; sm_100/sm_120 need ≥ 12.8; sm_103
  and the `f`-suffix targets need ≥ 12.9; Rubin (sm_107) needs ≥ 13.4. Passing
  `-DCMAKE_CUDA_ARCHITECTURES=100` to CUDA 12.4 is a hard `nvcc fatal`.
- **CUDA 13.0 removed offline compilation for Maxwell, Pascal and Volta**
  ("Architecture support for Maxwell, Pascal, and Volta is considered
  feature-complete. Offline compilation and library support for these
  architectures have been removed in CUDA Toolkit 13.0"). A V100/P100/P40 build
  is therefore a *CUDA 12.x* build, permanently.
- **PTX forward compatibility is the fallback, and it fails closed.** PTX for
  compute_9.x runs on 10.x, but if the driver rejects it the launch error is
  `cudaErrorUnsupportedPtxVersion` (222) / "unsupported toolchain" — issue #16
  exactly. A card with no native cubin and no usable PTX runs nothing.
- **`f`-suffix (family) targets matter only if we use arch-specific features.**
  `sm_100f` runs on 10.0/10.3/10.7; `sm_100a` runs only on 10.0. Nothing in this
  engine needs `a` (no wgmma, no tcgen05, no `ldmatrix.b8`), so every target we
  emit is a **base** target and stays maximally portable. This is a deliberate
  decision, recorded here so a future kernel does not quietly add `sm_90a`.
- **Int8 warp MMA is still the int8 path on sm_103/sm_107.** `m16n8k32.s8`
  remains a baseline `mma.sync` shape on 9.0/10.0/10.3/12.0. tcgen05 has no
  integer path on SM1030/SM1070, so the existing int8 stream-k GEMM is not
  obsolete on B300.
- **Unified-memory parts (GH200/GB200/GB300) report only HBM from
  `cudaMemGetInfo`**, not the 480 GB of LPDDR5X behind NVLink-C2C. The engine's
  `cudaDevAttrIntegrated` branch (§2 of `GPUComputeUpload.cu`) will treat them as
  integrated and cap the prefill-twin budget at host RAM/2 — which is large
  enough not to matter, but it is the Orin policy reaching a 192 GB card and must
  be measured rather than assumed.
- **MIG.** A 1g slice reports its slice's SMs (A100 1g ≈ 14) and memory, so
  every grid sized from `MultiProcessorCount` stays correct; nothing may assume
  108/132/148.

## 3. What the tree does today

**Compiles for every datacenter target.** Verified on this box with CUDA 13.2
(`~/cuda-13.2`): `cmake -B build-dc -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;100;103;120"`
then `cmake --build build-dc --target tinycoder_core -j 16` → exit 0, and
`cuobjdump -lelf` on `GemmDispatch.cu.o` lists
`.sm_75 .sm_80 .sm_86 .sm_89 .sm_90 .sm_100 .sm_103 .sm_120` cubins. That is the
good news, and it is why this work is mostly policy and proof rather than kernel
surgery. (The toolkit on `PATH` is 12.4; it cannot target sm_100 at all, which
is §7.3's whole point.)

Running the existing audit against that build is the second useful reading:
`arch_check.py --build-dir build-dc --arch 75 86 90 100` exits 0 on all four —
no spills, every budget holds — but it models sm_90/sm_100 with the *fallback*
100 KB/48 warps instead of 228 KB/64, and the per-arch register counts show how
much a single global budget hides. `kQGemvFusedGU_Q2K` is **243 registers on
sm_75, 181 on sm_86, 122 on sm_90, 172 on sm_100**: one card gets two blocks per
SM, the others get one, and the budget (`max_regs: 255, min_blocks: 1`) is set
by the worst of them. `int8GemmStreamK` is 255 registers / one block everywhere,
so its "two blocks per SM" target is a design item on every arch, not a
datacenter finding; its IMMA count falls 1024 (sm_75) → 256 (sm_86, sm_90) → 128
(sm_100), i.e. fewer and wider instructions per step, which is the expected
trend and not a defect. The point for this design is narrower and firmer: those
numbers exist and are cheap to collect per arch, and nothing in the tree
currently collects or checks them for the cards in question.

**But the routing predicates are ad-hoc and mostly untestable.**

- `GemmDispatch.cu` decides int8-vs-fp16 with `isAmpere()` (`major == 8`),
  `isSm86()` (exactly 8.6), `int8GemmTwinSkipArch()` (`cc ∈ [800, 900)`), each
  computing `cudaDeviceGetAttribute` in its own function-local static. A100
  matches `isAmpere()`, H100 and B200 do not.
- Consequence, visible in the code and not measured anywhere: on A100
  `iq2xsInt8Enabled()` returns true, so IQ2_XS routes to int8; on H100/B200 it
  returns false, so those cards run IQ2_XS through the cuBLAS fp16 twin — the
  opposite of what the 3090 measured for the same family, and a decision nobody
  made on purpose. The same split decides whether an i-quant projection keeps a
  dead fp16 twin.
- `kFp16FasterShapes` — the table every non-sm_86 card falls through to — is a
  2080 Ti measurement (68 SMs, 616 GB/s). Hopper and Blackwell inherit it.
- `TC_CUDA_CC_RUBIN` is `1300` (a ggml-lineage constant), but Rubin's compute
  capability is 10.7. Any future `>= TC_CUDA_CC_BLACKWELL && < TC_CUDA_CC_RUBIN`
  test silently means "sm_120/sm_121 only".

**And the proof tools do not cover these cards.**

- `scripts/arch_check.py` — the static occupancy/register/LDGSTS audit — has
  `SMEM_PER_SM = {75,80,86,89,120}` and `WARPS_PER_SM = {75,80,86,89,120}`. For
  A100 (sm_80) it claims 100 KB/SM and 48 warps/SM; the card has 164 KB and 64
  warps. For sm_90/100/103/107/121 it falls back to 100 KB/48 warps, which is
  wrong by 2x on shared memory. Its default arch list is `[75, 80, 86]`.
- `scripts/ada_blackwell_receipt.sh` hard-refuses any arch except 86/89/120, and
  has no memory roof for 80/90/100/103.
- `GpuSelfTest.cu` already prints device, driver, runtime and the arch list this
  binary carries; its advice line names only the rebuild command.
- `scripts/build.sh` probes the visible GPU and the toolkit
  (`toolkit_supports_arch`), so it appends the right native arch when the toolkit
  is new enough; CMake only filters targets below sm_75, so a user-passed
  `100` on a 12.4 toolkit dies in nvcc rather than in the configure step.
- `scripts/gpu_failure_gate.sh` proves the "cannot execute → no number" gate on
  this box by building for sm_89 and running on sm_75. It generalises to any
  foreign arch for free.

## 4. Goals, non-goals, anti-goals

**Goals**

1. Every card in §2 with sm_75+ gets a native build without hand-editing CMake,
   and the configure step says which targets the installed toolkit could not
   produce and which toolkit version would.
2. All per-architecture policy lives in one table with one accessor, and every
   predicate is a pure function of a compute capability value, so the routing
   matrix for sm_80/90/100/103/107/120/121 can be asserted **on this box,
   without those cards**, by a unit test.
3. A card is "supported" only when a receipt says so: native cubin present,
   self-test green, kernel-parity probes green, text gate green, and implied
   bytes/s below the card's documented roof. One script, one command, one
   artefact per claim.
4. The static audit is correct for every arch in §2 (shared memory, warps, block
   limits) and can be run against all of them from the build tree.

**Non-goals**

- Producing performance numbers for cards that are not here. No row goes into a
  `benchmarks/gpu/BENCHMARKS-*.md` file from this work; the receipt writes them
  for whoever ran it.
- tcgen05 / TMA / warp-group MMA. They buy prefill on sm_90+, they require `a`
  or `f` targets and a new GEMM, and the existing int8 stream-k path is still
  the int8 path on B300. This is a separate project with its own design.
- Multi-GPU / NVL72 tensor-parallel. The engine uses device 0. A tester with 8
  H200s gets one H200, and the receipt must say so.
- New quantization formats.

**Anti-goals**

- A card "supported" on the strength of a build that compiled, with no run.
- A predicate widened to a new arch because it "should be the same". The twin
  skip on sm_86 cost 5% of prefill when it reached sm_75; reaching sm_90/sm_100
  the same way is not allowed.
- A number from a run whose compute path was not printed, or whose text gate did
  not run.
- Two implementations of one loop for two architectures. `if constexpr` in one
  body, or nothing.

## 5. Definition of done, per card

| Level | Claim | Evidence |
|---|---|---|
| L1 build | this binary carries native cubin for this card | `cuobjdump -sass -arch sm_NN` on the core objects; printed by the receipt |
| L2 runs | kernels execute and agree with the CPU reference | kernel self-test, `exl3_gpu_parity`, `int8_gemm_parity --seqlen 1,8,64,128`, `gemv_decode_parity`, text gate |
| L3 numbers | a throughput number may be published | L2 + `scripts/arch_check.py --arch NN` clean + implied GB/s < roof, TFLOPS < published dense peak |

The receipt exits non-zero unless L1 and L2 hold for the card it is given. L3 is
per-published-row.

## 6. Approaches

**A. Arch descriptor + policy layer + per-card receipt (recommended).** One
`GpuCaps` record, filled from the driver once, plus a compile-time table of the
static per-arch limits; all routing predicates become named queries on that
record (`caps.routesIqToInt8()`, `caps.twinSkipAllowed()`), each implemented from
one policy table keyed by cc. A `TINYCODER_FAKE_CC` hook lets the host-side unit
tests walk the whole cc matrix. Build-side: probe each requested arch with a
one-line nvcc compile and drop the ones the toolkit cannot target, with a
message naming the toolkit that can. Tooling: fix the audit tables, generalise
the receipt to any arch.

- Cost: ~1 policy table + ~6 predicates + a test + CMake probe + script edits.
  No kernel change, so no throughput risk on sm_75/sm_86.
- Risk: the policy table encodes *judgement* for unmeasured cards. It must
  default to the status quo (int8, keep twins) rather than to a guess, and the
  test must assert exactly that.

**B. Patch predicates as reports arrive.** What the tree does now. Cheap per
card; every new card is a fresh bug, nothing is testable off-card, and the
A100/H100 split above survives. Rejected.

**C. A per-arch autotuned dispatch, generated on the card (an on-card
`int8_gemm_probe` sweep that writes a table).** The right end state for L3, and
it is how the sm_86/sm_87 tables were made. It needs the card, so it cannot be
the first step; it is Phase 5 of the plan, run by the tester, with the results
landing as a per-arch table.

Pick **A**, with **C** as the documented follow-up the receipt feeds.

## 7. Design

### 7.1 One capability record

`include/gpu/GpuCaps.hpp` (new, CUDA-free so it can be unit-tested on a CPU-only
build): a `struct GpuCaps { int cc; int smCount; int smemPerSm; int smemOptinPerBlock;
int threadsPerSm; int regsPerSm; bool integrated; bool mig; ... }`, a pure
`GpuCaps gpuCapsForCc(int cc)`, and a process-wide `const GpuCaps &gpuCaps()`
that fills it once from `cudaDeviceGetAttribute`, honouring
`TINYCODER_FAKE_CC` (documented as a test knob, exactly like
`TINYCODER_FORCE_SCALAR`). The `smCount`/`integrated`/`mig` fields come from the
device and are never faked by the table.

Every existing predicate in `GemmDispatch.cu` becomes a method on it. The
`cudaDeviceGetAttribute` calls in `FFNPersistentKernel.cu`, `InklingExpertMma.cu`,
`Q2_0Mma.cu`, `EXL3Kernels.cu`, `GPUComputeMoE.cu` and `GpuGemvQ8_1.hpp` read
from it instead of their own statics. One place answers "what is this card".

### 7.2 One policy table

`archPolicy(cc)` returns `{ iqInt8, twinSkip, iq2xsInt8, fp16Table }`:

| cc | iqInt8 | twinSkip | iq2xsInt8 | fp16-vs-int8 shape table |
|---|---|---|---|---|
| 75 | false | false | false | the measured 2080 Ti table |
| 80 | true | true | true | the measured 3090 table (A100 has the same 2:1 fp16:int8 ratio and 4x the bandwidth; still a hypothesis, see §8) |
| 86, 87 | true | true | true | measured |
| 89 | unchanged from today | unchanged | unchanged | unmeasured: 2080 Ti table |
| 90, 100, 103, 107, 120, 121 | true (status quo) | false (status quo) | false (status quo) | 2080 Ti table until measured |

The point is not the values — it is that they are in one reviewable table, keyed
by cc, with "unmeasured" visible, instead of being spread across six `static`
lambdas and implied by `major == 8`.

### 7.3 Build: ask the toolkit

In `CMakeLists.txt`, before `CMAKE_CUDA_ARCHITECTURES` is used, run a
`try_compile` per requested arch (`nvcc -arch=sm_NN -cubin` on an empty kernel,
cached) and drop the ones that fail with a `WARNING` that names the minimum
toolkit for each dropped arch (a small `ARCH_MIN_TOOLKIT` table). Default list
becomes `75;80;86;90;100;103;120` filtered by what the toolkit supports, so a
13.x build covers Turing through Blackwell consumer and an 11.8 build still
covers T4/A100/3090/L40S/H100 with no change in behaviour. `TINYCODER_NATIVE_ARCH`
may take a list. Rubin's `107` is in the table, so a CUDA 13.4+ toolkit picks it
up automatically and an older one says so instead of dying in nvcc.

### 7.4 Proof that does not need the card

A table-driven gtest, `GpuArchPolicyTest`, walks cc ∈ {70, 75, 80, 86, 87, 89,
90, 100, 103, 107, 110, 120, 121} and asserts, per cc: the caps record's limits,
which paths are enabled, and that no path is enabled whose PTX requires a higher
cc than the record claims (`mma.s8` < 75 → never; `m16n8k16` < 80 → never;
`cp.async` < 80 → never). This is the test that makes "A100 routes IQ2_XS to
int8 and H100 does not" a decision instead of an accident, and it runs on the
2080 Ti box in milliseconds.

The `TINYCODER_FAKE_CC` hook is what makes the same predicates testable for
cards we cannot run: a test can assert *routing*, not throughput.

### 7.5 Per-card receipt

`scripts/gpu_receipt.sh [arch]` replaces the Ada/Blackwell-only script (which
stays as a wrapper so existing instructions keep working). It:

1. records device, cc, driver, toolkit, MIG mode, SM count, memory;
2. asserts the core objects carry native cubin for that arch (exit 1 if not);
3. runs the kernel self-test and the parity probes that are synthetic
   (`exl3_gpu_parity`, `int8_gemm_parity --seqlen 1,8,64,128`,
   `int8_gemm_shape_probe`), then `gemv_decode_parity` + text gate per model;
4. runs `arch_check.py --arch NN` with the corrected limits;
5. checks implied GB/s against a per-arch roof table (A100 2039, A30 933,
   A10 600, A40 696, L4 300, L40S 864, H100 3350, H200 4800, B200 8000,
   B300 8000, RTX PRO 6000 1792) and implied TFLOPS against the dense peak;
6. writes one file per claim and exits non-zero on any failure.

This is the answer to "external testers will be checking this": they run one
command and get a directory that either proves the card or names what failed.

### 7.6 Static audit for every arch

`arch_check.py` gets the §2 numbers for 70/75/80/86/89/90/100/103/107/120/121,
and its `--arch` default becomes "every arch present in the build" rather than
`[75, 80, 86]`, so a datacenter build audits itself. sm_80's entry is corrected
(163 KB opt-in, 164 KB/SM, 64 warps); sm_90/100/103/107 get 227/228 KB and 64
warps; sm_120/121 keep 99/100 KB and 48 warps.

### 7.7 Legacy

- **T4 (sm_75)**: already native and measured. Stays.
- **V100 (sm_70)**: CUDA 13 cannot compile it, so it is a 12.x build. The
  engine's floor is sm_75 in three places (CMake filter, `int8GemmAvailable`,
  `TURING_MMA_AVAILABLE`). Lowering the floor to 70 is a *conditional* item: it
  is worth doing only if a compile for sm_70 plus a parity run is clean, and it
  must leave `int8Gemm` refusing (no `mma.s8` before sm_75) so the engine runs
  its float GEMV paths. I will measure the compile before committing to it.
- **P100 / P40 / P4 / P6 (sm_60/61)**: not buildable with any CUDA ≥ 13, no
  tensor cores on P100/P40/P4/P6 at all, and P100 has no `__dp4a`. The honest
  answer is a refusal that names the reason, not a slow path that nobody will
  test. Recommend: refuse, document.

**§7.7 measured (V100, done 2026-12-03).** Every `.cu` in the tree was compiled
for `-arch=sm_70` with CUDA 12.4: **23 of 24 translation units compile, one
fails**. The failure is `exl3/EXL3Kernels.cu` —
`ptxas error: Feature 'ldmatrix' requires .target sm_75 or higher` — and it is
not a guard that drifted: `ldmatrix` is the staging path of
`gemmFusedHmmaT`, the EXL3 prefill GEMM, with eight call sites and no
arch-conditional alternative. A V100 build therefore needs a second,
non-`ldmatrix` staging path for the EXL3 prefill (or that kernel excluded on
sm_70, which makes EXL3 prefill fall back to cuBLAS), plus the `int8Gemm` guard
already refusing correctly. That is a kernel project with a new parity
obligation, not a build flag, and there is no V100 on this box to measure it.
**The refusal stands**: below sm_75 the engine says so and names the reason. The
measurement above is the evidence for that sentence, which is the whole point of
running it.

## 8. What I need from you

1. **Legacy tier.** My call is: sm_75+ native (T4 included), V100 attempted as a
   12.x-only build if the compile is clean, Pascal refused with a diagnostic.
   Say if any of those three should change — it is the only part of the scope
   that is a real fork.
2. **A card to measure on.** L3 (a published number) needs a datacenter card.
   Without one, this work delivers L1+L2 plus the receipt, and the first tester's
   run produces L3. If you can put an A100 or an H100 behind this box for a day,
   the per-arch table stops being a hypothesis.
3. **Rubin.** sm_107 needs CUDA ≥ 13.4; this box has 13.2. I will make the build
   pick it up automatically and add it to the policy table unmeasured, but I
   cannot compile-verify it here. That is the whole of the Rubin claim.

## 9. What is left to the builder

- Exact policy values for sm_80/90/100/103 are hypotheses until a receipt
  measures them; the table must say so and the test must assert the status quo
  default, not the hypothesis.
- Whether `kFp16FasterShapes` should be per-arch or per-(arch, shape) once the
  first datacenter receipt exists.
- Whether the unified-memory twin cap should scale with HBM size rather than
  host RAM/2 on GH200/GB200.
- Naming: `TC_CUDA_CC_BLACKWELL` (1200) vs sm_100 vs `TC_CUDA_CC_RUBIN` (1300 vs
  the real 10.7). I will add a comment and the correct 1070 constant without
  changing what the existing gates mean.

## 10. Sources

- Compute capability per product: https://developer.nvidia.com/cuda/gpus
- Per-cc limits (shared memory, warps, threads): https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
- Family vs architecture-specific targets: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html §5.1.2 and https://developer.nvidia.com/blog/nvidia-blackwell-and-nvidia-cuda-12-9-introduce-family-specific-architecture-features/
- Toolkit firsts (12.8 sm_100/120, 12.9 sm_103, 13.0 drops Volta/Pascal offline compilation): https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- PTX forward compatibility: https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html
- `mma.sync` shape targets: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma
- MIG device semantics: https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/concepts.html
- Card bandwidths: A100 datasheet, H100/H200/B200/B300/GB300 product pages, L4/L40/L40S product pages, RTX PRO 6000 family page.
