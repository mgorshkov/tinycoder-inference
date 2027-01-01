# ⚡ TinyCoder Inference Engine for NVIDIA GPUs (Turing / Ampere / Ada / Hopper / Blackwell)

**High-performant local inference engine** behind the [TinyCoder AI](https://github.com/mgorshkov/tinycoder) VS Code extension and the [TinyCoder OpenAI](https://github.com/mgorshkov/tinycoder-openai) API. This repository holds **only the engine**: the C++/CUDA core, headers, tests and benchmarks.

The engine runs the **Qwen2.5** (`qwen2`), **Qwen3.5**, **Qwen3.6** and **Qwen3.8** (`qwen35` dense, `qwen35moe` mixture-of-experts), **Qwen4** (`qwen4exp` mixture-of-experts), **Ornith**, **Gemma 4** (including NVIDIA **Nemotron-3.5-Bolt** with its per-layer input embeddings, per-block sliding-window/full attention and shared-KV blocks), **GigaChat3.1** (`deepseek2`, MLA + MoE), Prism **Ternary-Bonsai**, **Muse-Glimmer 1.5** (`muse-glimmer`, dense local/global attention with gated attention), **Inkling-2-Mini** (`inkling2` / `inkling2_loop`, looped MoE) and **NVIDIA-Nemotron-Labs Dory2.0-4B** (`dory2`, looped gated-delta-product / full-attention / relu2-MLP hybrid) model families from **GGUF**, **EXL3** (`trellis` / `mul1`) checkpoints, or Meta's **Muse-Glimmer packed INT4** folder — e.g. `Qwen3.5-27B` at 1.60 bpw — with **mixed quantization**, **AMX/AVX-512/AVX2 CPU acceleration** (runtime SIMD dispatch), and a **CUDA GPU offload engine**. It is designed to run efficiently on limited hardware.

**Written from scratch — no inference libraries or engines.** Every part of
TinyCoder is original code in this repository: the C++/CUDA kernels, GEMV/GEMM
and MMA schedules, GGUF and EXL3 loaders, quantizers/dequantizers, tokenizer,
scheduler, KV cache, and CPU SIMD paths. It does **not** link, embed, vendor, or
call llama.cpp, ggml, Candle, PyTorch, ExLlamaV3, or any other inference
runtime; there is **no inference-library dependency** at build or run time. The
only third-party code is non-inference plumbing: a shared CMake config and
GoogleTest for unit tests (the CUDA Toolkit/cuBLAS is the system GPU runtime).
All performance work is TinyCoder's own kernels.

**GPU support.** The CUDA engine runs natively on **Turing, Ampere, Ada, Hopper
and Blackwell GPUs — the RTX 2080 Ti, RTX 3090, RTX 4090, H100 and RTX 5090** —
plus newer architectures via forward-compatible PTX JIT, with runtime capability
dispatch and a CPU fallback. `./scripts/build.sh` detects the GPU it is building
on and adds that architecture's native SASS (sm_89 on Ada, sm_90 on Hopper,
sm_120 on Blackwell with CUDA ≥ 12.8); a build that has to rely on PTX JIT
proves the JIT works by
launching a kernel before any weights are uploaded, and refuses to report a GPU
result if it does not. See [Supported GPUs](#supported-gpus).

## Build & Install

### Prerequisites

- **C++20 host compiler** — GCC ≥ 13 or Clang ≥ 14. The C++ sources are built
  with `-std=c++20` (`CXX_STANDARD 20`, required); MSVC is not a supported
  toolchain (the tree targets GCC/Clang on Linux, x86-64 and aarch64).
- **CMake** ≥ 3.18; **≥ 3.26 for CUDA C++20.** The `.cu` sources use whichever
  CUDA dialect the CMake in use knows, and CMake only learned the `CUDA20`
  dialect in 3.26: on the stock JetPack 6 / Ubuntu 22.04 CMake 3.22 they are
  built as CUDA C++17, which is a supported, tested configuration (it is what
  the Jetson build uses).
- **x86-64 or aarch64.** The AVX2 / AVX-512 / AMX CPU kernels are x86-only and are
  selected at configure time. On aarch64 (e.g. Jetson Orin) the engine builds with
  its scalar CPU path — no x86 intrinsics are referenced — and inference runs on the
  GPU. Pass `-DCMAKE_CUDA_ARCHITECTURES=87` for Orin native SASS; an explicit value
  overrides the default `75;80;86` list. **On an 8 GB Jetson, build with `-j1`
  (or `-j2`) and stop other models first:** compiling the CUDA kernels alongside
  a resident model exhausted the board once and it rebooted.

### Strongly recommended (large speed-up)

TinyCoder builds and runs with only the base toolchain, but **both items below are strongly recommended** — without them you get the unoptimised fallback, not the numbers in [BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md):

- **CUDA Toolkit** ≥ 11.0 + nvcc — **install this if you have any NVIDIA GPU.** CMake enables the GPU offload automatically when nvcc is on the `PATH`, and also looks in `/usr/local/cuda/bin` for the NVIDIA package layout (Jetson, where a non-interactive ssh session has no `/usr/local/cuda` on `PATH`); it prints which nvcc it used and says so explicitly when CUDA defaults OFF for lack of one (`-DENABLE_CUDA=OFF` forces a CPU-only build); a CPU-only `tinycoder_bench` rejects `--gpu` with an explicit "needs a CUDA build" message rather than an unknown-option error. It enables the GPU offload engine on Turing / Ampere / Ada / Hopper / Blackwell and newer (RTX 2080 Ti, RTX 3090, RTX 4090, H100, RTX 5090). Without it the engine runs on the CPU only, which is several times to orders of magnitude slower depending on model size; on a model that does not fit in RAM it will not run at all.
- **OpenMP** — **usually already present with the compiler**, so this normally costs nothing. It parallelises the CPU path across all cores; without it CPU inference is single-threaded.

### One-shot build

```bash
./scripts/build.sh                          # GPU build (-DENABLE_CUDA=ON) — default
./scripts/build.sh --no-cuda                # CPU-only build (-DENABLE_CUDA=OFF)
./scripts/build.sh --cpu --no-tests         # CPU-only static lib, no tests/bench
./scripts/build.sh --no-clean               # reuse the existing build tree
./scripts/build.sh --arch=75;80;86;89;120   # explicit kernel targets
```

`build.sh` adds the visible GPU's compute capability to the portable default
list when nvcc can target it, so building on a 4090/5090 produces native SASS
for that card instead of depending on PTX JIT. `--arch=LIST` overrides the whole
list (CMake syntax); `TINYCODER_CUDA_ARCHS` does the same from the environment.
An explicit list passed to CMake (`-DCMAKE_CUDA_ARCHITECTURES=...`) still wins,
and `-DTINYCODER_NATIVE_ARCH=89|120` appends one architecture to the default.

The script **deletes the build tree first** (a stale `CMakeCache.txt` otherwise
keeps describing an old configuration), configures CMake, builds
`tinycoder_core` (+ `tinycoder_test` and `tinycoder_bench`), and runs CTest.
Pass `--no-clean` (or `TINYCODER_CLEAN=0`) for incremental rebuilds; it only
deletes something recognisable as a build tree.

### Manual build

```bash
# CUDA GPU offload — the default whenever nvcc is found
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j

# CPU-only: force it explicitly (a box without nvcc gets this automatically)
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF
cmake --build build-cpu --config Release -j

# Run tests
ctest --test-dir build --output-on-failure
```

### Consuming as a library

The engine is designed to be embedded via `FetchContent` — the [TinyCoder extension](https://github.com/mgorshkov/tinycoder) does exactly this (it provides its own `cmake` target and adds the N-API bridge on top of `tinycoder_core`):

```cmake
FetchContent_Declare(tinycoder_inference
    GIT_REPOSITORY <this repo>
    GIT_TAG <tag or commit>
)
FetchContent_MakeAvailable(tinycoder_inference)
target_link_libraries(your_target PRIVATE tinycoder_core)
```

All build-time cache variables (`ENABLE_CUDA`, `ENABLE_AVX512`, `BUILD_TESTS`, …) with their
defaults are listed in [ENVIRONMENT.md](ENVIRONMENT.md#cmake-options).

This installs the static library and headers (`install(TARGETS tinycoder_core …)` / `install(FILES ${TINYCODER_HEADERS} DESTINATION include/tinycoder)`).

## Benchmarking

GPU performance against llama.cpp and exllamav3 — the comparison table, the measurement
protocol, and the procedure used for the exllamav3 baseline — lives in
[BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md), with the Ampere table in
[BENCHMARKS-3090.md](benchmarks/gpu/BENCHMARKS-3090.md), the 8 GB Ampere reported row in
[BENCHMARKS-3070.md](benchmarks/gpu/BENCHMARKS-3070.md) and the Ada/Blackwell templates in
[BENCHMARKS-4090.md](benchmarks/gpu/BENCHMARKS-4090.md),
[BENCHMARKS-5090.md](benchmarks/gpu/BENCHMARKS-5090.md) and
[BENCHMARKS-5060.md](benchmarks/gpu/BENCHMARKS-5060.md) (row list and publication rules fixed;
measurement cells stay empty until a card session runs the receipt). The datacenter cards have
their own pages — [T4](benchmarks/gpu/BENCHMARKS-T4.md),
[A100/A800/A30](benchmarks/gpu/BENCHMARKS-A100.md),
[Ampere PCIe](benchmarks/gpu/BENCHMARKS-AMPERE-PRO.md),
[L4/L20/L40/L40S](benchmarks/gpu/BENCHMARKS-L40S.md),
[H100/H200](benchmarks/gpu/BENCHMARKS-H100.md),
[B100/B200/GB200](benchmarks/gpu/BENCHMARKS-B200.md),
[B300/GB300](benchmarks/gpu/BENCHMARKS-B300.md) — indexed in
[benchmarks/gpu/README.md](benchmarks/gpu/README.md), all templates until a card runs
`scripts/gpu_receipt.sh`. CPU numbers for the same checkpoints are in
[BENCHMARKS-2X-XEON-E5-2686-V4.md](benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md).

## Key Features

### ⚡ SIMD CPU Acceleration

- **Runtime SIMD dispatch** — auto-detects the best available instruction set: **AMX** (Intel Sapphire Rapids+), **AVX-512** (Skylake-X / Ice Lake+), **AVX2** (Haswell+ / AMD Zen+), or a universal **Scalar** fallback. The configure step reads the build host's CPU flags too and enables AVX-512 only when that CPU has it, so a default build runs on the machine that produced it
- **OpenMP** thread parallelism for all matrix operations

### 🎮 CUDA GPU Offload Engine

- Full-model GPU offload:
  - **Prefill** — two paths, selected per projection: cuBLAS fp16 tensor-core GEMM, and a from-scratch int8 `mma.s8.m8n8k16` stream-K GEMM that quantizes activations to Q8_0 and reads GGUF blocks straight from VRAM
  - **Decode** — quantized on-the-fly-dequant GEMV kernels reading raw GGUF blocks from VRAM, with an int8 KV store (or an f32 store plus an int8 decode mirror, or plain f32 — whichever the planner's fit chose) for qwen35 full-attention layers, with per-slot row tracking so repeated `generate()` calls cannot reuse a previous conversation's rows
  - **Attention** — warp flash attention (`kWarpAttention<HD>`, compile-time register accumulators, exactly `nHeads` warps) and the gated-delta-net recurrent kernels for qwen35's linear layers
  - **Decode capture** — the decode graph is captured into a CUDA graph (`TINYCODER_GPU_GRAPH`)
- **EXL3 native kernels** — trellis reconstruct, GEMV and a fused prefill GEMM under [`cuda/exl3/`](src/cpp/core/cuda/exl3), with the cublasLt autotuned path as default and `TINYCODER_EXL3_LT=0` reproducing the older fixed-order k summation bit-for-bit
- **Enabled by default** in builds compiled with `ENABLE_CUDA=ON`; all layers offloaded; automatic fallback to CPU when CUDA is unavailable or at the first forward error. A kernel launch that never ran (no kernel image, rejected PTX, illegal launch) is latched and fails the forward, so a dead GPU path becomes a reported CPU fallback, never a fast but empty result; `tinycoder_bench --gpu` refuses to print numbers unless the GPU actually completed a forward
- **Two offload modes for models that exceed VRAM**: hybrid partial offload keeps the whole model in RAM and mirrors the first `numGpuLayers` layers to the GPU, and the MoE path additionally streams experts for the 35B-A3B checkpoint through a layer arena while the dense body stays resident
- Runtime controls: `TINYCODER_GPU=0` forces the CPU path, `TINYCODER_NGL` limits offload to N layers (unset → automatic VRAM fit), `TINYCODER_INT8_GEMM=0` disables the int8 prefill path, `TINYCODER_KV8=0` disables the int8 decode mirror (it follows the context plan by default), `TINYCODER_CONTEXT_KV8` pins the precision the planner may grant, `TINYCODER_GPU_VERBOSE=1` prints per-stage CUDA timings. Full list in [ENVIRONMENT.md](ENVIRONMENT.md).

#### Supported GPUs

The CUDA offload engine runs natively from **Turing through the datacenter Blackwells and Rubin** — RTX 2080 Ti, T4, A100/A800/A30, A10/A40/A16/A2, L4/L20/L40/L40S, H100/H200/H800/H20/GH200, B100/B200/GB200, B300/GB300, RTX PRO 6000 Blackwell, and Rubin once a CUDA 13.4+ toolkit is available. Every path launches real CUDA kernels and queries the device at runtime, and the engine falls back to the CPU path when no usable GPU is present.

`./scripts/build.sh` adds the native architecture of the GPU it builds on, and
drops any requested target the installed toolkit cannot produce, naming the
toolkit that could (`sm_100`/`sm_120` need CUDA ≥ 12.8, `sm_103` ≥ 12.9, Rubin's
`sm_107` ≥ 13.4). `--arch=datacenter` builds for H100/B200/B300/RTX PRO 6000.

| GPU | Compute capability | Status |
|---|---|---|
| RTX 2080 Ti | sm_75 | measured (the reference box) |
| T4 | sm_75 | native, same code path as the 2080 Ti |
| V100 | sm_70 | **not supported**: a CUDA 12.x-only build, and the engine's minimum is sm_75 |
| A100 / A800 / A30 | sm_80 | native; receipt pending (no card on the reference box) |
| A10 / A10G / A16 / A2 / A40 | sm_86 | native; the 3090 measurements apply |
| Orin Nano (Jetson) | sm_87 | measured |
| L4 / L20 / L40 / L40S | sm_89 | native; receipt pending |
| RTX 4090 / 5090 | sm_89 / sm_120 | native when built for the card |
| RTX 3070 (8 GB) | sm_86 | native; one Qwen4 row reported in [BENCHMARKS-3070.md](benchmarks/gpu/BENCHMARKS-3070.md), not published (no measured roofs or session log) |
| RTX 5060 (8 GB) | sm_120 | native; four rows reported in [BENCHMARKS-5060.md](benchmarks/gpu/BENCHMARKS-5060.md), not published (no baseline measured, one unit test fails on the card) |
| H100 / H200 / H800 / H20 / GH200 | sm_90 | native; receipt pending |
| B100 / B200 / GB200 | sm_100 | native; receipt pending |
| B300 / GB300 | sm_103 | native; receipt pending |
| RTX PRO 6000 Blackwell / "B40" | sm_120 | native; receipt pending |
| GB10 (DGX Spark) | sm_121 | native; receipt pending |
| Rubin | sm_107 | build-ready; needs CUDA ≥ 13.4, not verifiable here |
| P100 / P40 / P4 / P6 | sm_60 / sm_61 | **not supported**: CUDA 13 removed offline compilation for Pascal |

"Receipt pending" means the code path is compiled and unit-tested for that
compute capability but no card has run it here: `scripts/gpu_receipt.sh [arch]`
is the one command that turns that into evidence on the machine that has the
card. It refuses a binary without that architecture's cubin, checks the static
kernel budgets, runs the self-test, the GGUF/EXL3 parity probes and the text
gate, records the device's routing policy, and flags any throughput above the
card's memory roof (a failure above 2x the file-size upper bound, a warning
between 1x and 2x to verify the resident bytes).

The engine launches one kernel (`GpuSelfTest.cu`) before uploading any weights.
That launch is what turns a binary with no code for the device, or a driver that
rejects the embedded PTX, into a named failure instead of a forward that
"succeeds" with untouched logits. The diagnostic prints the device, the
driver/runtime CUDA versions, and the architectures the binary carries. This is
the defect behind issue #16: an sm_120 card under WSL silently executed no
kernel and `tinycoder_bench` reported 2,184 tok/s on a 15.7 GB model (~19x the
card's memory roof). On WSL, a CUDA toolkit newer than the Windows driver is the
usual cause of a rejected PTX; update the driver or rebuild with a toolkit it
supports, and prefer a native sm_120 build.

## Dependencies

**No inference-library dependency.** The engine, kernels, loaders, and tokenizers are written from scratch in this repository. The only external packages are non-inference plumbing:

- **[shared cmake config](https://github.com/mgorshkov/cmake)** — compiler checks, CUDA setup, OpenMP (fetched via `FetchContent`)
- **Google Test** — unit tests only (fetched via `FetchContent`)

All are fetched automatically; no system packages beyond a compiler, CMake, and (optionally) the CUDA Toolkit are required. No llama.cpp, ggml, Candle, PyTorch, or ExLlamaV3 code is used anywhere in the build.

## Models

Supported formats, checkpoints and the Inkling-2-Mini specifics are in
[MODELS.md](MODELS.md).

### Muse-Glimmer-1.5-30B (`muse-glimmer`)

A dense 30B text transformer with 52 blocks in a repeating 3-local + 1-global
pattern, 32 query heads / 2 KV heads at head_dim 128, hidden 6656 and FFN
19968. The local blocks use RoPE and a 2048-token window; the global blocks
are NoPE. Attention has an output gate, Q/K carry per-head RMSNorm with the
published `qk_scale_factor` folded into Q, and the head applies an output
multiplier plus a tanh softcap.

The engine reads both the official **`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`**
and Meta's **packed INT4 safetensors folder** (`packed_quant_config.json` +
`config.json` + shards). The packed folder is dequantized and requantized to
Q4_K at load; the GGUF is used as published. The GPU path is the resident
`muse-glimmer` engine; the generic CPU forward remains an internal fallback
and is not part of the gated or benchmarked path. The GPU-only text gate is
`./scripts/text_gate.sh muse`; the prefill path combines the Q+gate, K+V and
gate+up projections, uses a materialized fp16 cuBLAS attention for the first
512-token chunk and block-wise tensor-core attention with online softmax for
later prompt chunks, shared quantized activations, fused
norm/SiLU/attention-gate quantizers and register-cached post-norm adds, and
keeps resident fp16 Q+gate twins when the card has spare VRAM.

The canonical row is in
[BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md): *TinyCoder* 881.8
pp512 / 66.3 tg128 against llama.cpp 867.4 / 31.75 on one 22 GB RTX 2080 Ti —
TinyCoder is ~1.7% faster on prefill and ~2.09x faster on decode. The
checkpoint is 14.6 GiB and does not fit the 11 GB reference card; 49/52 Q+gate
fp16 twins fit in the 22 GB card's spare VRAM (20,728 MiB residency,
`TINYCODER_MUSE_FP16=0` disables them). The decode figure is the n-gram drafter
and is now the default `auto` path (`TINYCODER_SPEC=0` gives 29.7 tok/s). A
DFlash-2 drafter (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) is implemented
self-contained on card 1 and is selected only by
`TINYCODER_SPEC_DRAFTER=dflash`. It is correctness-gated but measured slower,
not a decode lever:
K=7 11.51 ± 0.23 tg128 and K=15 6.51 ± 0.09 against 65.5 ± 1.4 for the n-gram
base at the canonical 512/128 protocol, with pp512 within the base spread. At
the 512-token prompt the K=7 acceptance is mostly 1/7 and the target
verification costs ~160 ms for 8 rows (~320 ms for 16), versus ~120/240 ms for
the base target's 8/16 tokens; the DFlash row method is in
[BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md). The base engine is
text-only. Auto context stays 2048; an explicit request above 2048 (up to 1M) or
`TINYCODER_GPUS=2` splits the target 26/26 across the two cards, pins the 49/52
fp16 Q+gate twins, keeps the 39 local blocks in their 2048 ring and stores the
13 global blocks' K/V in f16 up to the granted window (1M granted: 13902 MB K/V;
`TINYCODER_GPUS=1` forces one card and grants 389632). The split prefill has
an opt-in two-stage chunk pipeline (`TINYCODER_MUSE_SPLIT_PIPELINE=1`); the
measured default stays sequential because the pipeline measured 646.7 +/- 1.1
tok/s against 650.6 +/- 2.3 at the 10.8k split. DFlash target taps and
all-logits verification stay sequential. An opt-in every-layer tensor-parallel
mode (`TINYCODER_MUSE_TP=1` on the two-card request, with `TINYCODER_SPEC=0`)
splits each layer's weights and 16/16 Q heads across both cards; its
GPU-ordered all-reduce at 10.8k measured 1120.2 +/- 4.1 pp tok/s and 39.92 +/- 0.08
tg against 665.4 +/- 1.3 pp and 27.52 +/- 0.01 tg for the ordered 26/26 split, so
it is faster on both, but it stays opt-in because the n-gram/DFlash/all-logits/media
requests use the ordered resident and the default keeps the n-gram drafter. DFlash-2 works across
the split and at the 1M context with its 2048-position target-feature ring and
committed-only ingestion. The vision path is implemented: the mmproj/packed vision tower runs as a hybrid (projection GEMMs on the device through the shared int8/BF16 GEMM, norm/RoPE/GELU on the engine thread pool, tiled online-softmax GPU attention), and `Model::forwardMedia`/`forwardVideo` plus the `muse_vision_probe` CLI accept images and 2 fps video frame sequences; a full 50-layer 896x896 image encodes in about 43 s on one 22 GB card. The features match the
llama.cpp reference's CPU path to within 0.2% (correlation 0.9997 at the projector output); the
video frames are sized to the aspect-preserving grid of the reference, and the 1M context with
vision and DFlash capture runs on the two-card split (verified in the slow test). The design
notes are in
[docs/specs/2026-12-26-muse-glimmer.md](docs/specs/2026-12-26-muse-glimmer.md)
and [docs/specs/2026-12-26-muse-glimmer-dflash2.md](docs/specs/2026-12-26-muse-glimmer-dflash2.md)
and [docs/specs/2026-12-27-muse-glimmer-1m-multicard.md](docs/specs/2026-12-27-muse-glimmer-1m-multicard.md).

### Qwen4-35B-A3B (`qwen4exp`)

The engine reads the Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` checkpoint: a 41-block
hybrid of 31 gated-delta-net and 10 full-attention blocks, a 256-expert top-8
MoE with a shared expert in every block, four hyper-connection residual streams
(4 x 2048 wide, mixed through a rank-256 low rank, which replaces the per-block
RMSNorm), the QSA pooled-key indexer and the PLE n-gram embedding tables on
block 1. The checkpoint ships as a two-part split GGUF and both parts are loaded;
part 2 holds the 11.5 GB PLE table.

**CPU forward implemented, logits parity checked.** The loader binds the whole
checkpoint (`build/qwen4_load_probe` asserts the geometry: 41 blocks, 2048
hidden, 16 Q / 2 KV heads, 256 experts top-8, 4 hyper-connection streams, PLE on
block 1) and the CPU path runs a token-at-a-time forward: hyper-connection
mixers, gated-delta-net and full-attention blocks, QSA, PLE, MoE and the
head-side mixer. Measured against llama.cpp on the same token ids (`def hello`
-> `727, 23066`), the top-1 continuation is id 4406 `()` at logit 17.605 versus
llama.cpp's 17.622 with the same id, and the first four ids agree in order; the
fifth slot flips by 0.25 logit because this engine quantises activations to Q8_K
for its CPU GEMV kernels.

Two paths: a **streamed GPU path** (every GEMV on the card, whole matrices
cached resident, top-k experts gathered per layer — pp512 4.2 / tg128 4.00 on
the 2080 Ti) and the CPU path (`TINYCODER_QWEN4_GPU=0`, 0.70 / 0.68 pp16/tg1).

Limits that are real today: the GPU path is host-orchestrated rather than a
device graph, so it is PCIe-bound and prefill is token-at-a-time, QSA runs as
**dense** attention, which is exact inside the granted 2048-token window (all
512 pools are selected there) and would diverge beyond it, the MTP block is
bound but not executed, and a 30 GB checkpoint in 125 GB of RAM runs at about
0.4 tok/s in both directions on this box (a 7-token factual question answers
correctly: "The capital of France is Paris ..."). No benchmark rows are published until the text gate and the
interleaved llama.cpp baseline exist. The milestone plan is in
[docs/specs/2026-12-11-qwen4-35b-a3b.md](docs/specs/2026-12-11-qwen4-35b-a3b.md).

## Usage (C++ API)

```cpp
#include "Model.hpp"
#include "ModelConfig.hpp"

using namespace tinycoder;

// 1. Create and load the model (GGUF v3)
Model model;
std::string err;
// Optional, and only before load(): ask for a window and let the planner grant
// the largest that fits (unset = 2048; see model.contextLength() / contextPlan()).
model.setContextLength(65536);
if (!model.load("/path/to/Qwen3.8-27B-UD-Q4_K_M.gguf", &err)) {
    // handle error
}

// 2. Configure generation
InferenceParams params;
params.maxTokens      = 512;    // max tokens to generate
params.temperature    = 0.7f;   // sampling temperature
params.topP           = 0.9f;   // nucleus sampling
params.topK           = 40.0f;  // top-K sampling
params.repeatPenalty  = 1.1f;   // repetition penalty
params.repeatLastN    = 64;     // penalty window
params.seed           = 42;     // 0 = random

// 3. Generate token by token (streaming callback)
std::string prompt = "Write a C++ function to add two numbers.";
std::vector<int32_t> tokens = model.generate(prompt, params,
    [](int32_t tokenId, const std::string &tokenText) {
        std::cout << tokenText << std::flush;
        return true;   // return false to stop generation early
    });

// Low-level access:
//   model.forward(tokenIds, /*computeAllLogits=*/false)  → prefill
//   model.tokenize(prompt)                                → token IDs
//   model.formatChat({{"user", "Hello"}})                 → chat prompt
//   model.clearKVCache()                                  → reset context
```

### Environment Variables

All runtime knobs (GPU offload, threading, and the per-kernel A/B
switches) are documented in [ENVIRONMENT.md](ENVIRONMENT.md).

## Testing

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The Google Test suite (`tinycoder_test`) covers dequantization correctness across all quantization types, the context planner and its window guards, reference parity against sequential token-by-token forward passes, split-vs-single prefill, full-question generation tests, thread-pool reentrancy, and GPU/CPU comparison. Without a model it reports **208 tests, 147 passed, 0 failed** (the rest skip for want of a checkpoint); with one loaded the gated inference tests run too — `ModelTest.*` on a 1.5B `q2_k` passes 14/14 and the four `FullQuestions` cases pass on the 9B `q4_k_m`. The sampled full-question cases (temperature 0.7, `TOP_K`/`TOP_P` set) remain the flaky part: on the 27B EXL3 `1.60bpw` reference two of the four stop right after the opening code fence (`"```cpp"`, `"```python"`) because that checkpoint emits EOG there under sampling, while the same prompts answer correctly under greedy decoding — a checkpoint/sampler interaction, not a forward-path defect. All deterministic parity tests (GPU-vs-CPU logits, batch-vs-sequential prefill, sequential-decode argmax) pass bit-exactly with the split-KV and fp16-KV paths both on and off.

**EXL3 tests** (self-contained; the `EXL3*` suite covers the trellis codec, the safetensors reader/JSON parser, path sniffing, the Hugging Face `tokenizer.json` loader, and — when a checkpoint directory is present — config mapping + tokenizer round-trip):

```bash
# Codec/loader/tokenizer unit tests (no model needed): 12/12 pass
./build/unit_tests/tinycoder_test --gtest_filter='EXL3*'

# Point the self-contained EXL3 loader + the full format-neutral Model::load
# path at a real checkpoint directory (overrides the default search path)
TINYCODER_EXL3_CHECKPOINT=~/qwen3.8-27B-exl3-1.60bpw \
  ./build/unit_tests/tinycoder_test --gtest_filter='EXL3*'

# Validate a real EXL3 checkpoint directory (inventory + numeric sanity)
./build/unit_tests/exl3_model_smoke ~/qwen3.8-27B-exl3-1.60bpw

# EXL3 GPU kernels (CUDA build): bit-exact parity, then the benchmark tables
./build-avx2/unit_tests/exl3_gpu_parity    # 48/48 checks pass
./build-avx2/unit_tests/exl3_kernel_bench  # reconstruct + GEMV + decode projection
```

The `EXL3*` codec/reader/tokenizer tests are **always run** — they no longer require a model. Only the model-dependent suites (`ModelTest`, `ReferenceCompareTest`, `GPUCpuCompareTest`, `Qwen35Test`, `GGUFMetadataTest`, …) skip themselves when `TINYCODER_MODEL_PATH` (or `--model-path`) is unset or unresolvable; when it is unset the test binary falls back to the first existing default checkpoint (`qwen2.5` GGUF references, then the `qwen3.8-27B-exl3-1.60bpw` directory). Pointing `TINYCODER_MODEL_PATH` at an EXL3 directory exercises the full format-neutral `Model::load` path, including the Hugging Face `tokenizer.json` tokenizer.

## Contributing

Contributions are welcome, including **LLM-assisted** ones. Work produced with a coding agent is held to the same standard as any other contribution, so the author is responsible for everything a change does, whether or not they wrote each line themselves.

The project is currently looking for:

- **Testers and reporters.** Run the engine on your hardware and report the numbers: the benchmark pages under `benchmarks/` list many GPUs as "receipt pending" because no card has run the measurements here. `scripts/gpu_receipt.sh [arch]` runs the self-test, the parity probes and the text gate on your machine and turns one of those rows into evidence. If something breaks, crashes, produces wrong output or is slower than it should be, open a GitHub issue with the GPU, the driver and CUDA versions, the model, the exact command and its output.
- **Contributors.** Anyone who wants to take part is welcome to send pull requests, whether for a bug fix, a new kernel, support for another model architecture or a documentation improvement.

Before you open a pull request:

- **Test the change thoroughly.** "It compiles" and "it runs" are not evidence. A change to a compute path needs the correctness gates that cover it: the unit suite, the parity probe for the kernel you touched, the logits probe on a short and a long prompt, and the text gate on a real checkpoint. See [Testing](#testing) and the "Correctness verification" section of [AGENTS.md](AGENTS.md).
- **Never slow down a published benchmark result.** Every row in the `benchmarks/` files is a contract: after your change, each row your change can affect must be as fast as or faster than the number already in that file, measured with that file's protocol. A change that makes the engine faster on one card must not make it slower on another. If a correctness fix has to cost speed, say so in the pull request and update the benchmark row in the same change.
- **Report what you measured.** Give the before and after numbers, the hardware, the command and the spread over several runs. A result you could not reproduce on the committed tree does not belong in the request.
- **Say what did not work.** A measured negative result is as useful as a positive one, and recording it keeps the next person from repeating it.

Pull requests are **reviewed thoroughly**: expect the code to be read closely, the reasoning behind a performance claim to be checked against the hardware's limits, and any number in the description to be re-measured. A pull request may be closed when its testing or benchmark evidence is incomplete.

Build rules, the benchmark protocol and the verification steps are described in detail in [AGENTS.md](AGENTS.md).

## License

MIT License — see [LICENSE](LICENSE).

## Community & Support

* **Telegram News:** https://t.me/tinycoder_news — project updates, releases, and benchmarks
* **Telegram Support:** https://t.me/tinycoder_support — Q&A, feedback, and hardware troubleshooting
