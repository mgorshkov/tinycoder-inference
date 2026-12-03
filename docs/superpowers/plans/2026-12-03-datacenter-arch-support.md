# Datacenter Architecture Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make A100/A800/A30 (sm_80), L4/L20/L40/L40S (sm_89), H100/H200/GH200 (sm_90), B100/B200/GB200 (sm_100), B300/GB300 (sm_103), RTX PRO 6000 Blackwell (sm_120/121) and Rubin (sm_107) build natively, route correctly, and be provable by a tester on the card — with every routing decision a pure function of compute capability that is unit-tested on this box.

**Architecture:** One `GpuCaps` record (static per-arch limits + live device fields) and one `ArchPolicy` table keyed by compute capability replace six scattered `cudaDeviceGetAttribute` lambdas and the `major == 8` predicate. The build asks nvcc which of the requested targets it can produce instead of dying inside ptxas. The static audit and the receipt script learn every arch, so a card run is one command that either proves the card or names the failed check.

**Tech Stack:** C++20, CUDA (13.2 available at `~/cuda-13.2`; 12.4 on PATH), CMake, GoogleTest, bash.

**Spec:** `docs/superpowers/specs/2026-12-03-datacenter-arch-support-design.md`

## Global Constraints

- Minimum engine target stays sm_75. Below that, refuse and say why (see Task 8).
- Every `nvcc` target emitted is a **base** target (`sm_100`, never `sm_100a`/`sm_100f`): `a`/`f` kill forward compatibility and nothing here needs them.
- Compile per-arch facts from the spec §2 only: sm_80 opt-in 163 KB / 164 KB per SM / 2048 threads; sm_90/100/103 227 KB / 228 KB / 2048; sm_107 327 KB / 328 KB / 2048; sm_75 64/64/1024; sm_86/89/120/121 99/100/1536.
- No change to sm_75 or sm_86 behaviour: the policy table must reproduce today's answers for 750 and 860 exactly (they are the measured cards).
- No new default that reaches an unmeasured arch. Unmeasured archs keep the status quo; an env override lets a tester A/B them and the receipt records which arm ran.
- Never claim a number the committed tree cannot reproduce. The only throughput numbers committed by this plan are the sm_75 gates, which run here.
- `./build/unit_tests/tinycoder_test` must report 0 failed; `arch_check.py` must be clean for every arch in the build; build exit status is read from `$?`, never from a grep window.
- Repo protocol: work lands as **one** commit on `datacenter-arch-support` with a one-line message (amended while unreleased). WIP commits during the tasks are fine and are squashed in Task 9.
- Before any commit that touches a compute path, run the AGENTS.md gates in order: kernel parity, logits probe, long-prompt check, int8 GEMM parity (`--seqlen 1,8,64,128`), decode GEMV parity, int8 shape probe, suite. This plan touches dispatch, not kernels — the gates are still cheap and they are the evidence that it did not.

## Review Focus

- **Configuring with an arch the installed toolkit cannot target** (e.g. `-DCMAKE_CUDA_ARCHITECTURES=100` on CUDA 12.4) must fail at configure time with the toolkit version that would work, not with a wall of nvcc errors.
- **A card with no cubin and no JIT-able PTX** must exit non-zero and print no `tg` row — issue #16's contract. The gate that proves it is `scripts/gpu_failure_gate.sh`; it must still pass after the arch list changes.
- **A MIG instance** (A100 1g = ~14 SMs, B200 1g similar) must size cooperative/persistent grids from the instance's SM count, not from a hardcoded 68/108/132.
- **An unmeasured datacenter card** must not silently inherit a 2080 Ti measurement *and* must be able to override it at run time without a rebuild.
- **A CPU-only build** (`-DENABLE_CUDA=OFF`) must still compile and pass the suite, so the new capability header cannot include `cuda_runtime.h`.

---

### Task 1: Capability record and policy table (`GpuCaps.hpp`)

**Files:**
- Create: `include/gpu/GpuCaps.hpp`
- Create: `src/cpp/core/gpu/GpuCaps.cpp`
- Create: `unit_tests/ArchPolicyTest.cpp`
- Modify: `unit_tests/CMakeLists.txt` (add the test source)
- Test: `unit_tests/ArchPolicyTest.cpp`

**Interfaces:**
- Produces:
  ```cpp
  namespace tinycoder::gpu {
  struct GpuCaps {
      int cc = 0;                    // 750, 800, 860, 890, 900, 1000, 1030, 1070, 1200, 1210
      int smCount = 0;               // from the device; 0 when unknown/none
      int smemPerSm = 0;             // bytes
      int smemOptinPerBlock = 0;     // bytes
      int threadsPerSm = 0;
      int warpsPerSm = 0;
      int blocksPerSmMax = 0;
      bool integrated = false;
      bool mig = false;
      bool valid = false;
  };
  GpuCaps gpuCapsForCc(int cc) noexcept;          // static limits only, constexpr-callable
  const GpuCaps &gpuCaps() noexcept;              // once per process, driver + TINYCODER_FAKE_CC
  void resetGpuCapsForTest() noexcept;            // re-reads TINYCODER_FAKE_CC

  struct ArchPolicy {
      bool iqQuantInt8;     // i-quants may route to the int8 stream-k GEMM
      bool iq2xsInt8;       // IQ2_XS specifically
      bool twinSkip;        // an int8-routed projection keeps no fp16 twin
      bool sm86ShapeTable;  // apply the 3090-measured int8/fp16 shape table
  };
  ArchPolicy archPolicyForCc(int cc) noexcept;

  constexpr bool supportsInt8Mma(int cc) noexcept;        // cc >= 750
  constexpr bool supportsFp16M16N8K16(int cc) noexcept;   // cc >= 800
  constexpr bool supportsCpAsync(int cc) noexcept;        // cc >= 800
  }
  ```
- No CUDA headers in `GpuCaps.hpp`. `GpuCaps.cpp` includes `cuda_runtime.h` under `#ifdef USE_CUDA` and otherwise returns a `valid=false` record.

- [ ] **Step 1: Write the failing test**

In `unit_tests/ArchPolicyTest.cpp`, a table-driven test over `{700, 750, 800, 860, 870, 890, 900, 1000, 1030, 1070, 1200, 1210}`:

```cpp
TEST(GpuArchPolicyTest, StaticLimitsMatchTheDocumentedTable) {
    EXPECT_EQ(gpuCapsForCc(750).smemOptinPerBlock, 64 * 1024);
    EXPECT_EQ(gpuCapsForCc(800).smemOptinPerBlock, 163 * 1024);   // A100, not sm_86's 99 KB
    EXPECT_EQ(gpuCapsForCc(800).smemPerSm, 164 * 1024);
    EXPECT_EQ(gpuCapsForCc(800).threadsPerSm, 2048);
    EXPECT_EQ(gpuCapsForCc(860).smemOptinPerBlock, 99 * 1024);
    EXPECT_EQ(gpuCapsForCc(860).threadsPerSm, 1536);
    EXPECT_EQ(gpuCapsForCc(900).smemOptinPerBlock, 227 * 1024);
    EXPECT_EQ(gpuCapsForCc(1000).smemOptinPerBlock, 227 * 1024);
    EXPECT_EQ(gpuCapsForCc(1030).smemOptinPerBlock, 227 * 1024);
    EXPECT_EQ(gpuCapsForCc(1070).smemOptinPerBlock, 327 * 1024);
    EXPECT_EQ(gpuCapsForCc(1200).smemOptinPerBlock, 99 * 1024);
    EXPECT_EQ(gpuCapsForCc(1210).smemOptinPerBlock, 99 * 1024);
}

TEST(GpuArchPolicyTest, PolicyReproducesTodaysAnswersOnMeasuredCards) {
    for (int cc : {750, 800, 860, 870}) {
        const ArchPolicy p = archPolicyForCc(cc);
        EXPECT_EQ(p.iqQuantInt8, cc >= 800) << cc;   // isAmpere(): major == 8
        EXPECT_EQ(p.twinSkip, cc >= 800) << cc;      // int8GemmTwinSkipArch(): [800, 900)
        EXPECT_EQ(p.iq2xsInt8, cc >= 800) << cc;     // iq2xsInt8Enabled(): isAmpere()
        EXPECT_EQ(p.sm86ShapeTable, cc == 860) << cc;
    }
}

TEST(GpuArchPolicyTest, UnmeasuredDatacenterPartsKeepTheStatusQuo) {
    for (int cc : {890, 900, 1000, 1030, 1070, 1200, 1210}) {
        const ArchPolicy p = archPolicyForCc(cc);
        EXPECT_FALSE(p.iqQuantInt8) << cc;   // today's answer, not a hypothesis
        EXPECT_FALSE(p.twinSkip) << cc;
        EXPECT_FALSE(p.iq2xsInt8) << cc;
        EXPECT_FALSE(p.sm86ShapeTable) << cc;
    }
}

TEST(GpuArchPolicyTest, NoPolicyEnablesAPathTheArchitectureCannotAssemble) {
    for (int cc : {700, 750, 800, 860, 870, 890, 900, 1000, 1030, 1070, 1200, 1210}) {
        EXPECT_FALSE(supportsInt8Mma(cc) && cc < 750) << cc;
        EXPECT_FALSE(supportsFp16M16N8K16(cc) && cc < 800) << cc;
        EXPECT_FALSE(supportsCpAsync(cc) && cc < 800) << cc;
    }
}

TEST(GpuArchPolicyTest, FakeCcOverridesOnlyTheArchitecture) {
    setenv("TINYCODER_FAKE_CC", "1000", 1);
    resetGpuCapsForTest();
    const GpuCaps c = gpuCaps();
    EXPECT_EQ(c.cc, 1000);
    EXPECT_EQ(c.smemOptinPerBlock, 227 * 1024);
    // Device-derived fields stay real: the reference box has 68 SMs (no GPU: 0).
    EXPECT_TRUE(c.smCount == 0 || c.smCount == 68);
    unsetenv("TINYCODER_FAKE_CC");
    resetGpuCapsForTest();
}
```

- [ ] **Step 2: Register the test and run it to verify it fails**

Add `ArchPolicyTest.cpp` to `unit_tests/CMakeLists.txt`'s `tinycoder_test` sources.

Run: `cmake --build build --target tinycoder_test -j 20 && ./build/unit_tests/tinycoder_test --gtest_filter='GpuArchPolicyTest.*'`
Expected: FAIL to compile — `GpuCaps.hpp` does not exist.

- [ ] **Step 3: Implement the header and the accessor**

`include/gpu/GpuCaps.hpp`: the structs above; a `switch`-style table inside `gpuCapsForCc` covering 700/750/800/860/870/890/900/1000/1030/1070/1200/1210 with the spec §2 values and a documented fallback for unknown cc (nearest lower entry, `valid=false`); `archPolicyForCc` encoding exactly the two rules `iqQuantInt8 = cc >= 800 && cc < 900`, `twinSkip = cc >= 800 && cc < 900`, `iq2xsInt8 = cc >= 800 && cc < 900`, `sm86ShapeTable = cc == 860` (status quo, with a comment saying these are *today's* answers and which card measured each arm).

`src/cpp/core/gpu/GpuCaps.cpp`: `gpuCaps()` fills `cc` from `cudaDevAttrComputeCapability*`, `smCount` from `cudaDevAttrMultiProcessorCount`, `integrated` from `cudaDevAttrIntegrated`, `mig` from `cudaDevAttrMultiGpuBoardGroupID`/`cudaDevAttrVirtualAddressManagementSupported` if usable (else `false`), overlays the static limits from `gpuCapsForCc`, then applies `TINYCODER_FAKE_CC` over `cc` only (log one line to stderr when it is set). Add the file to the `GLOB`bed core sources (it is picked up automatically; verify with `cmake -B build` again).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cmake --build build --target tinycoder_core tinycoder_test -j 20 && ./build/unit_tests/tinycoder_test --gtest_filter='GpuArchPolicyTest.*'`
Expected: 5 tests, 0 failed.

- [ ] **Step 5: Commit**

```bash
git add include/gpu/GpuCaps.hpp src/cpp/core/gpu/GpuCaps.cpp unit_tests/ArchPolicyTest.cpp unit_tests/CMakeLists.txt
git commit -m "gpu: one capability record and one cc-keyed policy table"
```

---

### Task 2: Route every arch predicate through the record

**Files:**
- Modify: `src/cpp/core/cuda/gemm/GemmDispatch.cu:245-275` (`Int8Ctx`), `:676-690` (`int8GemmAvailable`), `:795-820` (`isAmpere`/`isSm86`), `:865-950` (`iq2xsInt8Enabled`, `int8GemmPreferred`, `int8GemmIsSm86`, `int8GemmTwinSkipArch`)
- Modify: `src/cpp/core/cuda/forward/GPUComputeMoE.cu:2610-2630`
- Modify: `src/cpp/core/cuda/forward/GPUComputeUpload.cu:1330-1375` (integrated)
- Modify: `src/cpp/core/cuda/ffn/FFNPersistentKernel.cu:530-580`, `src/cpp/core/cuda/gemm/Q2_0Mma.cu:500-520`, `src/cpp/core/cuda/inkling/InklingExpertMma.cu:1125-1220`, `src/cpp/core/cuda/exl3/EXL3Kernels.cu:2440-2460`, `include/gpu/GpuGemvQ8_1.hpp:465-480`
- Test: `unit_tests/ArchPolicyTest.cpp` (extend)

**Interfaces:**
- Consumes: `gpuCaps()`, `archPolicyForCc()`, `supportsInt8Mma()` from Task 1.
- Produces: no new symbols; `int8GemmAvailable()`, `int8GemmPreferred()`, `int8GemmIsSm86()`, `int8GemmTwinSkipArch()`, `iq2xsInt8Enabled()` keep their signatures and their answers on 750/860.

- [ ] **Step 1: Write the failing test**

Extend `ArchPolicyTest.cpp`:

```cpp
TEST(GpuArchPolicyTest, GemmDispatchAgreesWithThePolicyTableForTheFakeDevice) {
    for (int cc : {750, 800, 860, 900, 1000, 1200}) {
        setenv("TINYCODER_FAKE_CC", std::to_string(cc).c_str(), 1);
        EXPECT_EQ(int8GemvAvailable(), cc >= 750) << cc;   // if a GEMV probe exists
        EXPECT_EQ(int8GemmTwinSkipArch(), archPolicyForCc(cc).twinSkip) << cc;
        EXPECT_EQ(int8GemmIsSm86(), cc == 860) << cc;
    }
    unsetenv("TINYCODER_FAKE_CC");
}
```
Use whichever of `int8GemmAvailable` / `int8GemmTwinSkipArch` is exported; `int8GemmTwinSkipArch` is declared in `include/Int8Gemm.hpp` and is the one that must agree with the table. With no GPU the fake-cc path must still answer from the table.

- [ ] **Step 2: Run it to verify it fails**

Run: `cmake --build build --target tinycoder_test -j 20 && ./build/unit_tests/tinycoder_test --gtest_filter='GpuArchPolicyTest.GemmDispatch*'`
Expected: FAIL — `isSm86()` still calls `cudaDeviceGetAttribute`, so the fake cc does not reach it.

- [ ] **Step 3: Replace the predicates**

- `Int8Ctx` becomes `{ cc, nsm, smpbo }` filled from `gpuCaps()`, and `ctx().ok` becomes `supportsInt8Mma(ctx().cc)`. Keep `ctx()` as the one accessor so the ~40 call sites do not move.
- `isAmpere()` → `archPolicyForCc(ctx().cc).iqQuantInt8`; `isSm86()` → `ctx().cc == 860`.
- `iq2xsInt8Enabled()` keeps its `TINYCODER_IQ2XS_INT8` override and falls back to `archPolicyForCc(ctx().cc).iq2xsInt8`.
- `int8GemmTwinSkipArch()` → `archPolicyForCc(ctx().cc).twinSkip`; `int8GemmIsSm86()` → `ctx().cc == 860`.
- `GPUComputeMoE.cu:2616` and `GpuGemvQ8_1.hpp:468`, `Q2_0Mma.cu:505`, `InklingExpertMma.cu:1130`, `FFNPersistentKernel.cu:537`, `EXL3Kernels.cu:2446`, `GPUComputeUpload.cu:1331/1367` delete their local `cudaDeviceGetAttribute` blocks and read `gpuCaps()`.
- Add `extern "C"`-free declarations where needed; `GpuCaps.hpp` is header-only for the table, so the .cu files just include it.

- [ ] **Step 4: Run the suite, the parity gates and the sm_75 benchmark**

Run:
```
cmake --build build --target tinycoder_core tinycoder_test -j 20
./build/unit_tests/tinycoder_test                      # expect 0 failed
./build/unit_tests/exl3_gpu_parity                      # expect 0 FAIL, 10 SKIP
./build/unit_tests/tiny_logits_probe /data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw "def hello():"
./build/benchmarks/tinycoder_bench --model /data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw --n-prompts 512 --n-gen 128 --reps 1 --threads 36
```
Expected: 0 failed; top-1 id 198 with top-5 198,1133,271,460,317 and logit 19.3090 ±2e-3; pp512/tg128 within the published `benchmarks/gpu/BENCHMARKS-2080TI.md` rows (this task changes no kernel; a regression means the refactor moved a decision).

- [ ] **Step 5: Commit**

```bash
git add -A src include unit_tests
git commit -m "gpu: dispatch reads the capability record instead of six private statics"
```

---

### Task 3: Configure-time arch probing

**Files:**
- Modify: `CMakeLists.txt:146-240` (the arch block)
- Modify: `scripts/build.sh:110-240` (arch detection, `--arch` help)
- Test: manual configure matrix (Step 4) — CMake has no unit-test harness here.

**Interfaces:**
- Consumes: `CMAKE_CUDA_COMPILER`.
- Produces: `TINYCODER_DROPPED_ARCHS` (internal list, for the warning) and behaviour: unsupported targets are removed before use; `CMAKE_CUDA_ARCHITECTURES` never contains a target the compiler rejects.

- [ ] **Step 1: Add the failing check to the plan's own harness**

Write the check you will run (a shell snippet in the task, not committed):

```bash
cmake -B /tmp/bad -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="75;80;100" ...
# today: nvcc fatal : Unsupported gpu architecture 'compute_100' inside the build
# wanted: configure WARNING naming sm_100 -> CUDA >= 12.8, build then succeeds with 75;80
```

- [ ] **Step 2: Run it to verify it fails today**

Run the snippet with the system nvcc (12.4). Expected: configure succeeds, then the build fails in nvcc with `Unsupported gpu architecture 'compute_100'` — a failure with no advice.

- [ ] **Step 3: Implement `tc_arch_supported()` and the toolkit table**

In `CMakeLists.txt`, before the arch list is consumed:
- `set(TC_ARCH_MIN_TOOLKIT "70=9.0" "75=10.0" "80=11.0" "86=11.1" "89=11.8" "90=11.8" "100=12.8" "103=12.9" "107=13.4" "110=13.0" "120=12.8" "121=12.9")` (spec §2).
- A cached `try_compile` per requested numeric arch: write `__global__ void tc_probe(){}` and run `${CMAKE_CUDA_COMPILER} -arch=sm_NN -cubin`, mirroring `scripts/build.sh:toolkit_supports_arch`.
- Filter `CMAKE_CUDA_ARCHITECTURES`; for each dropped arch `message(WARNING "tinycoder: sm_100 needs CUDA >= 12.8; this toolkit is ${CMAKE_CUDA_COMPILER_VERSION} — dropped")`, and `message(FATAL_ERROR)` if nothing survives.
- Keep the existing ">= 75" rule and the `TINYCODER_NATIVE_ARCH` append, both now going through the same probe.

In `scripts/build.sh`: accept `--arch=datacenter` as a preset for `90;100;103;120`, filtered by the existing `toolkit_supports_arch`; print the resulting list.

- [ ] **Step 4: Verify the matrix**

```bash
# 12.4 toolkit: datacenter targets must be dropped with advice, build must succeed
cmake -B /tmp/b124 -DCMAKE_CUDA_ARCHITECTURES="75;80;100;103" -DBUILD_TESTS=OFF 2>&1 | grep -E "needs CUDA|architectures"
# 13.2 toolkit: all of them must survive
cmake -B build-dc -DCMAKE_CUDA_COMPILER=$HOME/cuda-13.2/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="75;80;86;90;100;103;120" -DBUILD_TESTS=OFF 2>&1 | tail -5
cmake --build /tmp/b124 --target tinycoder_core -j 20; echo "exit=$?"
```
Expected: warning names sm_100/sm_103 and CUDA 12.8/12.9; `/tmp/b124` builds; `build-dc` configures the full list. Then `~/cuda-13.2/bin/cuobjdump -lelf build-dc/.../GemmDispatch.cu.o` lists sm_100/sm_103 cubins.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt scripts/build.sh
git commit -m "build: probe each requested CUDA target and name the toolkit that can produce it"
```

---

### Task 4: Correct per-arch limits in the static audit

**Files:**
- Modify: `scripts/arch_check.py:28-40` (limit tables), `:369` (default arch list)
- Test: `scripts/arch_check.py --selftest`

**Interfaces:**
- Consumes: the cubins in the build tree.
- Produces: `SMEM_PER_SM`, `SMEM_OPTIN_PER_BLOCK`, `WARPS_PER_SM` covering 70/75/80/86/89/90/100/103/107/120/121 with the spec §2 values; `--arch` default = every arch present in the build.

- [ ] **Step 1: Write the failing check**

Add to `--selftest` (or a new `--selftest-limits`) assertions:

```python
assert SMEM_PER_SM[80] == 164 * 1024 and SMEM_OPTIN_PER_BLOCK[80] == 163 * 1024
assert SMEM_PER_SM[90] == 228 * 1024 and SMEM_OPTIN_PER_BLOCK[90] == 227 * 1024
assert SMEM_PER_SM[100] == 228 * 1024 and SMEM_OPTIN_PER_BLOCK[103] == 227 * 1024
assert WARPS_PER_SM[90] == 64 and WARPS_PER_SM[100] == 64 and WARPS_PER_SM[120] == 48
```
Run: `python3 scripts/arch_check.py --selftest`. Expected: FAIL (sm_80 is 100 KB/48 warps today; 90/100/103 absent).

- [ ] **Step 2: Extend `--selftest` and run it to see the failure**

Add the assertions above to the existing `selftest()` function and confirm the failure message names the sm_80 entry.

- [ ] **Step 3: Fix the tables and the default arch list**

Replace the three dicts with the full table (bytes from spec §2), keep the `MAX_REGS_PER_SM = 65536` and add `BLOCKS_PER_SM` where documented (75:32, 80:32, 86:24, 89:24, 90:32, 100:32, 103:32, 107:32, 120:24, 121:24) so `blocks_per_sm()` clamps on it too. Default `--arch` becomes "every arch whose cubin exists under `--build-dir`", discovered from `cuobjdump -lelf` on one object.

- [ ] **Step 4: Run it against the datacenter build**

```bash
PATH=$HOME/cuda-13.2/bin:$PATH python3 scripts/arch_check.py --build-dir build-dc
```
Expected: audits 75/80/86/89/90/100/103/120, exit 0 or a list of real violations (record whichever it is in the commit message; a violation is a finding, not a blocker for this task, but it must be written down).

- [ ] **Step 5: Commit**

```bash
git add scripts/arch_check.py
git commit -m "arch_check: the documented limits for every sm_75..sm_121 part"
```

---

### Task 5: Self-test advice names the missing toolkit

**Files:**
- Modify: `src/cpp/core/cuda/diagnostic/GpuSelfTest.cu:96-230`
- Test: `scripts/gpu_failure_gate.sh` (existing; run it)

**Interfaces:**
- Consumes: `gpuCaps()`, `TINYCODER_CUDA_ARCHS`.
- Produces: on failure, one extra line `[gpu]   to target sm_100, build with CUDA >= 12.8`.

- [ ] **Step 1: Build the failing case**

```bash
cmake -B build-arch89 -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTS=OFF
cmake --build build-arch89 --target tinycoder_bench -j 20
./build-arch89/benchmarks/tinycoder_bench --model /data/models/qwen/qwen2.5/Qwen2.5-0.5B-Instruct-Q2_K.gguf --gpu --n-prompts 8 --n-gen 8; echo "exit=$?"
```
Expected today: exit 2, self-test diagnostic, no `tg` row — but no statement of which toolkit would fix it.

- [ ] **Step 2: Add the line**

In the diagnostic, after "this device is not covered": if the device cc is one of the table's entries, print `to target sm_%d, build with CUDA >= %s` from `tcArchMinToolkit(cc)` — a small table in `GpuCaps.hpp` (70→9.0 … 107→13.4). Cap at one line; do not restate the rebuild command.

- [ ] **Step 3: Re-run and then run the regression gate**

```bash
cmake --build build-arch89 --target tinycoder_bench -j 20
./build-arch89/benchmarks/tinycoder_bench --model /data/models/qwen/qwen2.5/Qwen2.5-0.5B-Instruct-Q2_K.gguf --gpu --n-prompts 8 --n-gen 8 2>&1 | grep "to target"
scripts/gpu_failure_gate.sh build-arch89
```
Expected: the new line names CUDA 12.4's inability to target sm_89 (`>= 11.8`) — i.e. the line prints, showing the mechanism; and the gate script exits 0.

- [ ] **Step 4: Commit**

```bash
git add src/cpp/core/cuda/diagnostic/GpuSelfTest.cu include/gpu/GpuCaps.hpp
git commit -m "gpu: the self-test names the toolkit that can target the device"
```

---

### Task 6: `scripts/gpu_receipt.sh` for any card

**Files:**
- Create: `scripts/gpu_receipt.sh`
- Modify: `scripts/ada_blackwell_receipt.sh` (becomes a 6-line wrapper)
- Test: run on the reference 2080 Ti (`--arch 75`, `ALLOW_ANY=1` for the arch-specific rows)

**Interfaces:**
- Consumes: `build/` (or `TC_BUILD`), `cuobjdump` from the toolkit that built it, the parity tools, `scripts/arch_check.py`, the text gate.
- Produces: `<outdir>/{00_device.txt,01_cubins.txt,02_selftest.txt,03_exl3_parity.txt,04_int8_gemm_parity.txt,05_int8_shape.txt,06_decode_parity.txt,07_text_gate.txt,08_arch_check.txt,09_physics.txt}` and exit 0 only if every claim passed.

- [ ] **Step 1: Copy the Ada/Blackwell script and list what must generalise**

```bash
git mv scripts/ada_blackwell_receipt.sh scripts/gpu_receipt.sh   # keep history; the wrapper is recreated in Step 3
```
Read it end to end and write down (in the commit message) the four hardcoded things: the `86|89|120` arch whitelist, `DEF_ROOF`, the model list, and the arch-specific text-gate expectations.

- [ ] **Step 2: Generalise**

- Arch whitelist: any `sm_NN` present in the cubins, default the visible device's cc.
- Roof table (GB/s): 70:900, 75:320, 80:2039, 86:600, 87:102, 89:864, 90:3350, 100:8000, 103:8000, 107:19200, 120:1792, 121:273 (GB10). Every value carries the spec §2 source line in a comment.
- Add `03_exl3_parity` (`./build/unit_tests/exl3_gpu_parity`) and `05_int8_shape` (`./build/unit_tests/int8_gemm_shape_probe`, expect "9 verified, 0 failed").
- Add `08_arch_check` for the card's arch and `09_physics` (implied GB/s ≤ roof, implied TFLOPS ≤ peak for the model's params).
- Add an optional policy A/B arm: for unmeasured archs, run the bench with `TINYCODER_IQ2XS_INT8=0` and `=1` and record both in `09_physics.txt`, labelled as an A/B, never as a published row.

- [ ] **Step 3: Recreate the wrapper and run the receipt here**

```bash
cat > scripts/ada_blackwell_receipt.sh <<'EOF'
#!/usr/bin/env bash
# Thin wrapper: the receipt now covers every sm_75..sm_121 card.
exec "$(dirname "$0")/gpu_receipt.sh" "$@"
EOF
chmod +x scripts/ada_blackwell_receipt.sh scripts/gpu_receipt.sh
TC_BUILD=build scripts/gpu_receipt.sh 75 /tmp/receipt-75
```
Expected: exit 0 on this box for the checks that apply; SKIP (not pass) for the cards it cannot check, each SKIP with a reason.

- [ ] **Step 4: Commit**

```bash
git add scripts/gpu_receipt.sh scripts/ada_blackwell_receipt.sh
git commit -m "receipt: one command proves any sm_75..sm_121 card, or names what failed"
```

---

### Task 7: Documents a tester reads

**Files:**
- Modify: `ENVIRONMENT.md` (add `TINYCODER_FAKE_CC`, the policy override, `TINYCODER_IQ2XS_INT8` already there)
- Modify: `README.md` (supported-GPU table: card → cc → level L1/L2/L3 → evidence link)
- Modify: `scripts/build.sh` usage text

- [ ] **Step 1: Write the table from the spec, without a number that was not measured**

README gets the §2 card table with a third column "status": `native + gated` for sm_75/86/87, `native, receipt pending` for 80/89/90/100/103/120/121, `not supported (needs CUDA <= 12.x build, unsupported)` for 70/60/61. No throughput column.

- [ ] **Step 2: Document the knobs**

`ENVIRONMENT.md`: `TINYCODER_FAKE_CC` = "overrides the compute capability the dispatch sees, for tests only; the device's SM count and memory stay real"; `TINYCODER_ARCH_POLICY` (if Task 2 added it) with the same wording as the other A/B knobs.

- [ ] **Step 3: Commit**

```bash
git add ENVIRONMENT.md README.md
git commit -m "docs: which datacenter cards are supported, and what proves it"
```

---

### Task 8: Legacy — measure, then decide (no default change)

**Files:**
- Modify: nothing unless the measurement is clean.
- Test: `nvcc -arch=sm_70` compile of every TU; `exl3_gpu_parity` and the suite with a `-DCMAKE_CUDA_ARCHITECTURES=70` build (run on sm_75: the binary will not launch kernels, so this is a *compile* gate plus a CPU-path suite run).

- [ ] **Step 1: Compile-only audit for sm_70 and sm_60**

```bash
for f in $(find src/cpp/core/cuda -name '*.cu'); do
  /usr/bin/nvcc -arch=sm_70 -c -o /dev/null -Iinclude -DUSE_CUDA -std=c++20 "$f" || echo "FAIL $f"
done 2>&1 | tail -20
```
Expected: `mma.s8` paths refuse to compile below sm_75 by design (`NO_DEVICE_CODE`), so the interesting question is whether anything *else* fails and whether the engine's float GEMV paths are complete for such a card.

- [ ] **Step 2: Record the result in the spec, not in code**

Append one paragraph to the design doc ("§7.7 measured: sm_70 …") with the exact failure list. If and only if the list is empty and the CPU-path suite passes on an sm_70 build, open a follow-up plan for the V100 tier; otherwise the refusal message in Task 5 stands as the answer.

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs/2026-12-03-datacenter-arch-support-design.md
git commit -m "docs: sm_70 is a CUDA 12 build; record what actually fails"
```

---

### Task 9: Gates, squash, hand over

**Files:** none.

- [ ] **Step 1: Run the full gate set on the final tree**

```bash
cmake --build build --target tinycoder_core tinycoder_test tiny_logits_probe exl3_gpu_parity int8_gemm_parity gemv_decode_parity int8_gemm_shape_probe -j 20 || { echo BUILD FAILED; exit 1; }
./build/unit_tests/tinycoder_test
./build/unit_tests/exl3_gpu_parity
./build/unit_tests/int8_gemm_parity /data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf --seqlen 1,8,64,128
./build/unit_tests/gemv_decode_parity /data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf
./build/unit_tests/int8_gemm_shape_probe
TINYCODER_MODEL_PATH=/data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw ./build/unit_tests/tinycoder_test --gtest_filter='FullQuestions*'
./scripts/text_gate.sh
./scripts/gpu_failure_gate.sh build-arch89
```
Expected: 0 failed everywhere; parity 0 FAIL / 10 SKIP; shape probe 9 verified / 0 failed; text gate exit 0; failure gate exit 0.

- [ ] **Step 2: Re-run the sm_75 benchmark and compare against the published row**

```bash
./build/benchmarks/tinycoder_bench --model /data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw --n-prompts 512 --n-gen 128 --reps 1 --threads 36
```
Three runs, spread quoted. If any row regresses, Task 2 moved a decision: bisect before squashing.

- [ ] **Step 3: Squash to one commit**

```bash
git log --oneline main..HEAD
git reset --soft main && git add -A
git commit -m "arch: A100..B300 build natively and every routing decision is a tested function of cc"
```

- [ ] **Step 4: Report**

What was measured here, what is a hypothesis, what a tester must run (`scripts/gpu_receipt.sh`), and the one decision left open (V100 tier).
