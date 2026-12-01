# Ada (sm_89) / Blackwell (sm_120) enablement and the issue-16 false benchmark

Status: implemented for correctness/enablement, 2026-11-28. Native sm_89/sm_120
code is now compiled and statically audited with CUDA 13.2 (§6.1); no Ada or
Blackwell card is attached to the reference box, so the tuning items in §7 are a
plan, not a result and none may be enabled by default until
`scripts/ada_blackwell_receipt.sh` has measured it on the card it targets.

## 0. Why now

[Issue #16](https://github.com/mgorshkov/tinycoder-inference/issues/16) reports
`tinycoder_bench` on an RTX 5090 (WSL) as **2,184 tok/s decode / 7,938 tok/s
prefill** on a 15.7 GB Qwen3.8-27B Q4_K_M checkpoint, against llama.cpp's
56.8 / 3,026 on the same file and machine. The decode number implies
15.7 GB x 2,184 = **34 TB/s**, ~19x the 5090's ~1.8 TB/s roof. The run executed
no kernel: the log repeats

```
kQuantizeQ8K_Batch: the provided PTX was compiled with an unsupported toolchain.
```

and only some launch sites checked `cudaGetLastError()`, so the forward returned
success with an untouched logits buffer. The benchmark timed ~800 failed
launches per token.

## 1. Root cause (reproduced, not inferred)

Two independent defects compound:

1. **No native code for the card.** The shared CMake config defaults to
   `75;80;86`, so an sm_120 device must JIT `compute_86` PTX. When the driver
   rejects that PTX (`cudaErrorUnsupportedPtxVersion`, 222) nothing runs. The
   same class appears as `cudaErrorNoKernelImageForDevice` (209) or
   `cudaErrorSymbolNotFound` (500) depending on how the fatbin was linked.
2. **A failed launch is not a failed forward.** `int8Gemm` / `launchQGemm` take
   their fallbacks and *clear* the error; the per-token GEMV launches do not
   check at all. `GPUModel::forward` therefore returns `true` and the decoder
   reads stale logits.

Reproduction on the reference 2080 Ti (sm_75), with an sm_89-only build of this
tree (`-DCMAKE_CUDA_ARCHITECTURES=89`):

| model | before the fix | after the fix |
|---|---|---|
| Ornith-1.5-9B Q4_K_M | `tg 2,922 tok/s` (17 TB/s implied, 28x the 616 GB/s roof), exit 0, `[int8] 424 int8-GEMM calls fell back` | kernel self-test fails at upload, CPU fallback, `tg 3.45 tok/s`, exit 0 without `--gpu` |
| same, `--gpu` | not checked; progress continued into a CPU warmup | exit 2 before the warmup, diagnostic names sm_75 vs sm_89 |
| Qwen2.5-0.5B Q2_K | `launchDequantF16: named symbol not found` (500), CPU fallback | same, plus the self-test diagnostic |

The reproduction is the regression gate: `scripts/gpu_failure_gate.sh`.

## 2. Intent

1. A binary that cannot execute a kernel on the device says so, once, with the
   device, driver, runtime and the architectures it carries — and never reports
   a throughput for that run.
2. `./scripts/build.sh` produces native SASS for the GPU it is building on, so a
   4090/5090 does not depend on JIT at all. The portable list stays, so the same
   source still builds one binary for Turing/Ampere.
3. A card run has a receipt: one script that checks the native cubin, the
   static kernel budgets, the self-test, the text gate and the physics of every
   number, on the machine that will publish it.

## 3. Goals / non-goals / anti-goals

**Goals**

1. `GpuSelfTest.cu` launches one real kernel before any weight upload. With
   `CUDA_SEPARABLE_COMPILATION` (`-rdc=true`) every kernel is resolved through
   the same module, so this one launch exercises the same arch/JIT decision as
   every later launch.
2. A process-wide fatal-error latch (`GpuFault.hpp`): every launch-check site
   records 209/222/500/illegal-address/launch-failure; the adapter fails the
   forward when the latch is set. A handled allocation OOM is deliberately not a
   fault.
3. `tinycoder_bench` prints `compute path: GPU|CPU`; with `--gpu` it uploads
   before the warmup and exits 2 if the GPU path did not complete a forward.
4. Native architecture selection: `./scripts/build.sh` probes the visible GPU
   and the toolkit, and appends that arch (`TINYCODER_NATIVE_ARCH` in CMake);
   `--arch=LIST` overrides. `TINYCODER_CUDA_ARCHS` is compiled into the binary
   for the self-test diagnostic.
5. `scripts/ada_blackwell_receipt.sh [86|89|120]` produces the proof for a card.

**Non-goals**

- Changing any numerics. The int8 GEMM epilogue (the ~50% prefill ceiling in
  `docs/specs/2026-11-20-sm86-ampere-kernels.md`) is not touched: it needs a
  tolerance probe and an explicit decision before a per-stage scale may ship.
- New quantization formats. The Blackwell block-scaled FP4 MMA
  (`mma.sync...mxf4.block_scale`, `Int8Mma.cuh:1074`) compiles into an sm_120
  build but is not reachable from the GGUF dispatch yet; native SASS makes it
  compilable, not dispatched.
- Enabling `TINYCODER_ATTN_MMA` by default. Its f32 shared-KV kernel still has
  the warp-mapping defect fixed in the int8 copy (see §7.4); enabling it now
  would be a correctness regression on any model whose heads-per-KV-group does
  not divide 8.
- Publishing a 4090/5090 performance number from this box.

**Anti-goals**

- A "win" measured on a build whose architecture list is unknown, or on a run
  that fell back to the CPU.
- A fast row whose text gate did not run.
- Two code paths for one loop: the async/prefill work in §7 must be one body
  with `if constexpr`, not a second copy.

## 4. Design

### 4.1 Bring-up

`uploadWithPrism()` calls `gpuKernelSelfTest()` immediately after `ensureCuda()`.
The kernel writes a sentinel; the check reads the launch error first (209/222/500
are reported there, not by `cudaDeviceSynchronize`) and then synchronizes. On
failure the message is:

```
[gpu] CUDA kernel self-test FAILED: named symbol not found (500)
[gpu]   device  : NVIDIA GeForce RTX 2080 Ti (sm_75)
[gpu]   driver  : CUDA 13.2; runtime this binary was built with: CUDA 12.4
[gpu]   kernels : this binary carries sm_75,sm_80,sm_86
[gpu]   this device is not covered by the kernel images in this binary, and
        the driver could not or would not JIT the embedded PTX.
[gpu]   rebuild for this device: ./scripts/build.sh --arch 120 ...
```

The wording distinguishes an *older* device (no PTX runs backwards) from a
*newer* one (JIT was required and failed, the WSL driver/toolkit case).

### 4.2 Forward

`GpuFault.hpp` holds the one shared latch. Existing `cudaGetLastError() ==
cudaSuccess` launch checks in `GemmDispatch.cu` and `GpuGemvIQInt8.hpp` became
`checkCudaLaunch("site")`, which keeps the caller's fallback and records the
fault. `ModelGPUAdapter::forward` clears the slot at entry, latches the slot
after the forward, fails the forward if the latch is set, and stores
`gpuSessionOk_` for `Model::gpuPathActive()`. A successful upload clears latches
left by optional probes (expert-cache build) so a handled probe cannot poison a
healthy session.

### 4.3 Architecture matrix

`scripts/build.sh` runs `nvidia-smi --query-gpu=compute_cap`, maps `12.0` to
`120`, and verifies `nvcc -arch=sm_120` can compile a probe before appending it
via `-DTINYCODER_NATIVE_ARCH=120`. CMake appends it to whatever list the shared
config resolved (`75;80;86`), so the default binary stays portable. sm_120 needs
CUDA >= 12.8 and sm_89 >= 11.8; when the toolkit cannot target the visible GPU
the script warns that the build will depend on PTX JIT.

### 4.4 Bench

`--gpu` now means "this run must execute on the GPU": upload (and self-test)
before the warmup, exit 2 if the path is not active. Without `--gpu`, a CUDA
build may still fall back to the CPU, but prints `[bench] compute path: CPU`, so
a CPU row cannot be read as a GPU row.

## 5. Validation on the reference box (RTX 2080 Ti, sm_75)

Everything below was run on the final tree, with the default environment unless
stated. `build` is the 75;80;86 tree; `build-arch89` is an sm_89-only tree that
exists solely to exercise the failure path.

| check | result |
|---|---|
| `scripts/gpu_failure_gate.sh build-arch89` | **PASS** — no `tg` row, `--gpu` exits 2, self-test names sm_75 vs sm_89 and the rebuild flag |
| `./build/unit_tests/tinycoder_test` | 130 tests, **112 passed**, 18 skipped, **0 failed** |
| `./build/unit_tests/exl3_gpu_parity` | **156 PASS / 10 SKIP / 0 FAIL** |
| `tiny_logits_probe` 27B EXL3 `"def hello():"` | id=198, logit **19.308033**, top-5 **198,1133,271,460,317** — the documented gate |
| `int8_gemm_parity` 9B Q4_K_M `--seqlen 1,8,64,128` | **36 verified, 12 skipped, 0 outside tolerance**; Q6_K ≈6.4e-8, Q4_K ≈6.0e-4 |
| `gemv_decode_parity` 9B Q4_K_M | **12 verified, 0 skipped, 0 outside tolerance** |
| `./scripts/text_gate.sh` | **11/11 rows PASS** (every checkpoint answers "Paris") |
| `FullQuestions*` on 27B EXL3 | 2/4: "Paris" and "pointer" pass; Q0/Q3 emit only `"```cpp"` / `"```python"` |
| `arch_check.py --arch 75 86` | **PASS** — clean after the launch-bound fix (§6.1); the 3 old sm_75 `exl3FusedMatVec` violations are gone |
| `tinycoder_bench --gpu` (0.5B) | `[bench] compute path: GPU`, exit 0 |
| CMake `-DTINYCODER_NATIVE_ARCH=89` | appends sm_89 (`CUDA archs: 75;80;86;89`) |
| `build.sh` arch helpers | detects sm_75; `sm_89` compiles; `sm_120` refused by the system CUDA 12.4 with the warning, accepted by CUDA 13.2 (§6.1) |
| CUDA 13.2 build (`build-cuda132`) | native **sm_75 + sm_89 + sm_120** cubins, 2 393 / 2 393 / 2 390 kernels; the same binary runs on the 2080 Ti (`compute path: GPU`) |
| `arch_check.py --arch 75 89 120` (13.2 cubins) | **PASS**, no spills; see §6.1 for the register/block table |
| `ada_blackwell_receipt.sh` | not runnable to completion here (no 89/120 device); it correctly refuses the device guard |

### 5.1 The two `FullQuestions` failures are not from this change

The same two questions, same checkpoint, same seed, on a worktree of the parent
commit (`/tmp/tc-prev`, `49e249c`) produce **exactly** `"```cpp"` (2 tokens) and
`"```python"` (2 tokens). The 1.60 bpw EXL3 checkpoint ends those answers at the
opening code fence. It is model behaviour, and it is why the lower bound of
`text_gate.sh` is question /1 (Paris): that gate is 11/11. Do not "fix" this by
loosening the keyword list; it is a real limitation of this checkpoint.

## 6. Results (recorded)

- The false-benchmark class is closed on this box: an sm_89-only binary on an
  sm_75 card now stops at upload with a 7-line diagnostic and reports **3.45
  tok/s on the CPU** instead of **2,922 tok/s** from failed launches; `--gpu`
  exits 2 before any warmup.
- The healthy path is unchanged: all parity, logit, text and question gates
  above pass on the same tree, and the GPU path still reports `compute path:
  GPU`.
- No 4090/5090 number is claimed. The next section is the list to measure on
  those cards with `scripts/ada_blackwell_receipt.sh`.

### 6.1 CUDA 13.2 audit — native sm_89/sm_120 compile, and a toolkit-induced occupancy defect

The driver on the reference box advertises CUDA 13.2; the system toolkit is Ubuntu's
12.4, which cannot compile sm_120. CUDA **13.2.51** was installed under `~/cuda-13.2` and
a separate tree configured with `-DCMAKE_CUDA_ARCHITECTURES=75;89;120`. The resulting
bench carries three cubins and 2 393 / 2 393 / 2 390 kernels, and it still runs on the
2080 Ti (`compute path: GPU`, 243.19 tg on the 0.5B model), so the 13.2 compiler and
runtime path are exercised end to end, not just compiled.

The first `arch_check` on those cubins found **16 violations, all register-allocation
differences, none on sm_120**:

| kernel | 12.4 sm_75 | 13.2 sm_75 | 13.2 sm_89 | 13.2 sm_120 | budget |
|---|---|---|---|---|---|
| `exl3FusedMatVec<0/1/2>` (opt-in V1) | 75 regs, 3 blk | 104, 2 blk | 97/97/82, 2 blk | 56, 4 blk | 72 regs, 3 blk |
| `kQ35GdnWarpScan<128>` (35B MoE) | 61, 8 blk | 88, 5 blk | 88, 5 blk | 55, 9 blk | 64 regs, 8 blk |

13.2's allocator chose more registers for speed; the cost is occupancy, and it is
toolkit-dependent. The fix is two launch bounds and a budget that states the real
contract:

- `exl3FusedMatVec`: `__launch_bounds__(256, 3)`; the budget is now **85 registers /
  3 blocks** (85 = 65536/(256·3)), not the old observed 72. Post-fix: 74 regs at 3 blocks
  on sm_75/89, 78 at 3 on sm_120. On sm_120 the uniform bound trades the previous 4
  blocks (56 regs) for 3 — it is the opt-in V1 path; the default V3 decode is untouched.
- `kQ35GdnWarpScan`: launched with `MAXBLK=8`; post-fix 64 regs / 8 blocks on sm_75/89
  and 55 / 9 on sm_120.

`STACK` and `LOCAL` are **0** for both kernels on both toolchains (no spills). With the
fix, `arch_check.py` passes on 75;86 (12.4) and 75;89;120 (13.2), and the full gate set
above (unit, EXL3 parity, logits, int8 GEMM, GEMV, text gate) is re-run on the 12.4 tree,
and the text gate is also **11/11 with the 13.2-built binary**
(`TEST_BIN=./build-cuda132/unit_tests/tinycoder_test ./scripts/text_gate.sh`): the binary
that carries the sm_120 cubin answers every checkpoint on the sm_75 card, and the 35B row
exercises the GDN scan with the new launch bound. The 13.2 tree still cannot be executed
on a 4090/5090 here; that remains the receipt's job. The lesson is general: a kernel's occupancy budget must be enforced by a launch
bound, or the next toolkit may silently halve it, and the budget itself should be the
exact `65536/(threads·blocks)` ceiling rather than one compiler's observed count.

### 6.2 Issue #16 follow-up: the second-model request, and the partial row tile

The reporter's second report (2026-11-29) is that a 5090 run of
`ada_blackwell_receipt.sh 120` printed PASS while the GGUF int8 path was broken:
`int8GemmStreamKQ6KTile32` made an out-of-bounds global read on
`Ornith-1.5-9B-Q4_K_M` (Q6_K `output.weight`, 248320 x 4096, m=8) and
`gemvQ6KF32W8` returned zeros. The receipt could not see either: the run passed
`TC_MODELS=<27B EXL3>`, so the int8 GEMM/GEMV probes never ran, and the summary
said "parity probes skipped: 0" while the whole GGUF path was unprobed. That is
the fragility the report names, and it is a receipt defect, not a card defect.

What reproduces on the reference box (RTX 2080 Ti, sm_75), and what does not:

* The reporter's exact shape is **exact** here. `int8_gemm_parity
  Ornith-1.5-9B-Q4_K_M --seqlen 8 --rows 4` gives Q6_K `output.weight`
  248320 x 4096, m=8, relRMS **9.686e-08**, and `gemv_decode_parity` gives the
  same tensor at m=1
  **1.031e-07**; the 27B Q4_K_M Q6_K `output.weight` is 9.135e-08. The Q6_K
  arithmetic, the stream-k split and the `int64_t kbc` are therefore not the
  defect: for these shapes `kbc <= 124,160` (nowhere near `INT_MAX`), `QI6_K` is
  **32** (not 2), and the 27B's `output.weight` is k=5120 — the report's
  "k=4096" is the 9B shape. The proposed `int tmp = kbc` truncation, the
  `offset_x` overflow and the tile-size mismatch are not present as described.
* A real defect *is* reachable on the issue's checkpoints, but it is the
  **partial row tile**, not Q6_K. The dense stream-k wrappers (GemmEntry.cu)
  instantiate `need_check=false`, so neither the tile loader nor the write-back
  clamps its row index. `blk.0.ssm_alpha` (Q8_0, 48 rows) read past the weight
  buffer and wrote rows 48..127 over the *next* token's rows, so the gate
  returned relRMS 1.0e3; `int8_gemm_shape_probe` shows the contract cleanly:
  n=127 and n=129 fail, n=128 is exact, n=48 fails (Q6_K, 2048xN, m=8), and
  compute-sanitizer names the read 128 B past the weight allocation. `int8Gemm`
  now **refuses** `rows % 128 != 0` (counted fallback to the integer kernel,
  which is correct; the engine serves the GDN alpha/beta maps from `int8Gemv`).
  The 27B Q4_K_M int8 gate (`--seqlen 8 --rows 4 --max-shapes 40`) went from
  26 verified + 1 FAIL to **25 verified, 1 skipped, 0 outside tolerance**. This also explains the old "broken sm_75
  Q80 tile loader" (illegal access on Ornith-9B-Q8_0): it was a 32-row
  `ssm_alpha`, i.e. this defect, not a Q8_0 one; the `int8GemmSetQ8Enabled`
  switch is now documented as an A/B knob, not a workaround.
* **The sm_120 "wild read" was the probe, not the kernel.** The reporter's card
  session (2026-11-30) is its own control: `int8_gemm_shape_probe --shape
  4096,248320,8,14` (same Q6_K kernel, shape, m and tile, but weights in
  `cudaMalloc`) passes with relRMS 1.086e-7 and **0 sanitizer errors**, and so do
  m=64/128, `5120,248320,8` and `4096,8192,8`; the real-checkpoint probes fault
  on the *first* shape, and with `TINYCODER_INT8_Q6K=0` the next shape
  (`token_embd`, Q4_K) faults identically. The fault tracks the weight pointer,
  not the type: the probes passed `loader.getTensor()` (the file mmap) straight
  to the kernel, and WSL does not support pageable-memory access
  (`cudaDevAttrPageableMemoryAccess = 0`; the reference box reports 1). Both
  probes now stage each shape's weights in `cudaMalloc` and print the
  capability; the earlier `+0x22e0` / "124 TB from the nearest allocation" is
  what an unmapped host pointer looks like in memcheck.
* **The reporter's 9B is a different revision.** His run loads
  `33 layers, 4096 hidden`; the table's checkpoint and HF's current file
  (5,910,782,848 B) declare `qwen35.block_count = 32`. The text gate correctly
  refused an unlisted shape, but the old script died there *before* the parity
  probes, so his receipt archive has no probe logs (he ran them by hand). The
  receipt now runs the probes first and lets the text gate decide only whether a
  throughput row may be published.
* **AVX-512 Q2_K was a real host-only bug, fixed here.** His `build.sh` test run
  failed `DequantizeTest.Q2_K_Q8KernelVsReference` (kernel -440.538 vs reference
  199.717). Reproduced on this box under Intel SDE (`sde64 -skx`) with an
  `ENABLE_AVX512=ON` build: the kernel added the block's scalar min term to all
  16 accumulator lanes and then summed the lanes, counting it 16 times
  (16 x -42.6 = -681.6, plus the +241.1 main sum = -440.5). Subtracting it once
  after the reduction gives **198.538**, matching the AVX2 kernel and the
  reference. The reference CPU has no AVX-512, so the coverage rule is now:
  configure `-DENABLE_AVX512=ON` and run `DequantizeTest.*` under
  `sde64 -skx` (all 36 pass); the AVX2 build was and remains green.

The issue's own checkpoint was also gated end to end on the reference box after
the fix: `TINYCODER_MODEL_PATH=<27B Q4_K_M> tinycoder_test
--gtest_filter=FullQuestions/SampleQuestionTest.AnswersQuestion/1` prints
`"The capital of France is **Paris**."` (40 of 65 layers offloaded, 42-token
prefill 44.5 s, 8 tokens 6.0 s). The run's dispatch line is the interesting
part: `[8:2000]` Q8_0 calls went through the mat-vec path, i.e. the 48-row
`ssm_alpha` map is a GEMV shape in practice, which is why refusing it in
`int8Gemm` costs the engine nothing.

The receipt now refuses to publish when no GGUF was given, runs the int8 GEMM
and decode-GEMV probes on *every* GGUF row before the text gate, runs the
synthetic partial-tile probe, and reports how many probes actually ran. The card
session's hand-off checklist is
`docs/issue-16-5090-confirmation-instructions.md`.

The card step that remains is a re-run of that session with the staged-weight
probes, because the first one could not read the checkpoint through the file
mapping: the probes it produced faulted on host memory and say nothing about the
kernels. With the staged probes the expected output is the reference-box set
(`int8_gemm_parity` ~25 verified, `gemv_decode_parity` 12 verified, shape probe
9 verified), and `TINYCODER_INT8_Q6K=0` remains the complete workaround if the
card disagrees. Until that run exists, no 5090 row may claim the Q6_K int8
path.

## 7. Ada/Blackwell tuning backlog (requires the card, in receipt order)

These are the levers from `docs/specs/2026-11-20-sm86-ampere-kernels.md` that
the 4090/5090 inherit. Each entry states what to measure before it may become a
default.

1. **Int8 prefill occupancy.** `int8GemmStreamK` is 254 registers, 57.9 KB smem,
   1 block / 8 warps per SM — 17% of a 48-warp Ada/Blackwell SM (25% on Turing).
   `tile_y=64` halves the accumulator (≤128 regs, 2 blocks, 76 KB with two
   Y buffers) and was measured *worse* on sm_75 (823 → 788 tok/s at B=1 → B=2).
   Ada/Blackwell have 48 warp slots, so the trade is different. Measure
   `TINYCODER_INT8_TILEY=64` A/B at pp512 on the card; if it wins, make it the
   sm_89/sm_120 default and add the register budget to `arch_check.py`.
2. **Async Y staging.** The Y (activation) half is a raw 18 KB copy and can be
   double-buffered with `cp.async` for 2 x 18 432 + 38 912 + 512 = 76 288 B,
   fitting the 99 KB opt-in. This overlaps the activation load with the MMA and
   removes the four barriers per k-step. It cannot be measured on sm_75 (no
   `cp.async`); the receipt must show `LDGSTS` in the sm_89/sm_120 SASS and an
   A/B win before it lands.
3. **The epilogue ceiling.** Applying `dW*dA` once per 256-k stage instead of per
   32-weight block removes ~3 ALU ops per accumulator per block, the ~50%
   ceiling. It changes numerics (~0.4% RMS requantization) and needs a
   tolerance probe plus an explicit decision that such a prefill is publishable.
4. **Prefill attention (a defect, not a win).**
   `kQ35PrefillAttnSharedKV<256,W>` maps a block to `W` arbitrary query heads and
   derives `kvHead = head0 / group`; when `W` does not divide `group` (27B:
   24/4=6, Bonsai: 6) a block mixes KV heads. The int8 copy was fixed to one
   block per (token, kv head) after it answered a wrong access code. The f32
   kernel still has the original defect and is safe only because it defaults
   off. **Measured on the 27B EXL3 (pp512, n-gen 8, same tree): default 731.9
   tok/s vs `TINYCODER_ATTN_MMA=1` 720.8 tok/s** — the shared staging loses
   slightly on this card even before the mapping fix, so fixing it is a
   correctness cleanup, not a prefill win. Do not enable it as a default
   without an A/B on the target card; the 8x K/V traffic reduction does not pay
   for the larger blocks and the per-row `__syncthreads()` here.
5. **Per-arch `arch_check` budgets.** `arch_check.py` already knows
   `SMEM_PER_SM`/`WARPS_PER_SM` for 89/120. The CUDA 13.2 build now carries all
   three arches and the audit is clean (§6.1); add a CI build with `89;120` so a
   toolkit-induced register drift is caught without a card. The receipt runs the
   audit on the card today.
6. **L2.** The 4090 has 72 MB and the 5090 96 MB of L2 (3090: 6 MB). Small
   checkpoints' decode weights are still much larger than L2, so this is not a
   second-order effect the way it is for 1.5B models; revisit only with a
   profiled cache-hit counter.

## 8. Risks

- A driver older than the build's toolkit can reject even native SASS in
  principle. The self-test turns that into a clear failure rather than a bad
  number, which is the contract.
- `isFatalCudaError` deliberately excludes allocation OOM. A genuine device loss
  reported only as OOM would be handled as a fallback, not a fault; the
  self-test and the next launch's 209/500 cover the common case.
- The receipt's physics check uses the file (or checkpoint-directory) size as an
  upper bound on resident bytes: above the roof but below 2x is a `WARN` to
  verify the resident set (deferred embeddings / separate LM head), and only
  above 2x is a failure. The issue-16 run at ~19x is caught either way; a valid
  row whose file contains non-resident bytes is no longer rejected.
