# Models

## Getting a Model

TinyCoder loads three checkpoint formats:

- **GGUF** v3 — the llama.cpp/GGML container. Quantized K/IQ blocks, F32/F16 tensors, tokenizer and architecture metadata are read directly; `general.architecture` selects the model family.
- **EXL3** — the ExLlamaV3 `trellis`/`mul1` checkpoint format (HF `safetensors` + `config.json` + `tokenizer.json`).
- **Muse-Glimmer packed INT4** — Meta's `Muse-Glimmer-1.5-30B-INT4` folder (`config.json` + `*.safetensors` + `tokenizer.json` + `packed_quant_config.json`). The language-model weights are fractional INT4 (group 256, fp16 scale and zero-point); `MuseLoader` dequantizes and requantizes them to Q4_K at load and maps the HF names onto the engine's `blk.N.*` names. The official Q4_K GGUF is the faster path; both are text-gated.

Download the `.gguf` file and point the engine at it via `TINYCODER_MODEL_PATH` or the `Model::load()` API. For an **EXL3** checkpoint, download the HF checkpoint **directory** (e.g. `Qwen/Qwen3.5-27B-exl3-1.60bpw` — `config.json` + `*.safetensors` + `tokenizer.json`) and point the engine at the directory path; `Model::load` auto-selects [`EXL3Loader`](src/cpp/core/EXL3Loader.cpp).

[`Model::load`](src/cpp/core/ModelLoad.cpp) detects the format automatically, and all formats use the same CUDA/CPU kernels, KV cache, and offload path.

### Checkpoints behind the published benchmarks

Every row in [BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md) and [BENCHMARKS-3090.md](benchmarks/gpu/BENCHMARKS-3090.md) was measured on one of these files; the link is the exact artefact, so a row can be reproduced rather than approximated:

| Model | Quantization | Download |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct | `q2_k` | [Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q2_K.gguf) |
| Qwen2.5-Coder-1.5B-Instruct | `iq3_xxs` | [qwen2.5-coder-1.5b-iq3_xxs-imat.gguf](https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF/resolve/main/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf) |
| Qwen2.5-Coder-7B-Instruct | `iq2_s` | [Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf) |
| Qwen2.5-Coder-7B-Instruct | `iq3_xxs` | [Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf](https://huggingface.co/ThomasBaruzier/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-IQ3_XXS.gguf) |
| Ternary-Bonsai-2-27B (Prism) | `PQ2_0` | [Ternary-Bonsai-2-27B-PQ2_0.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PQ2_0.gguf) |
| Ternary-Bonsai-2-27B (Prism) | `PTQ1_0` | [Ternary-Bonsai-2-27B-PTQ1_0.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf) |
| Ornith-1.5-9B | `q4_k_m` | [Ornith-1.5-9B-Q4_K_M.gguf](https://huggingface.co/bartowski/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf) |
| Ornith-1.5-35B-A3B | `q8_0` | [Ornith-1.5-35B-A3B-Q8_0.gguf](https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q8_0.gguf) |
| Qwen3.8-27B (EXL3, directory) | `1.60bpw` | [turboderp/Qwen3.8-27B-exl3 — branch `SC_1.60bpw_H3`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/SC_1.60bpw_H3) |
| Inkling-2-Mini | `iq2_xxs` | [Inkling-2-Mini-UD-IQ2_XXS.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf) |
| Inkling-2-Mini | `q3_k_xl` | [Inkling-2-Mini-UD-Q3_K_XL.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q3_K_XL.gguf) |
| GigaChat3.1-10B-A1.8B (deepseek2 MLA + MoE) | `q6_K` | [GigaChat3.1-10B-A1.8B-q6_K.gguf](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) |
| GigaChat3.1-10B-A1.8B (deepseek2 MLA + MoE; no GPU path, CPU loop only) | `q4_K_M` | [GigaChat3.1-10B-A1.8B-q4_K_M.gguf](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-GGUF) |
| NVIDIA-Nemotron-3.5-Bolt-E4B (gemma4: per-layer inputs, SWA/full blocks, shared KV) | `Q4_K_M` | [NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) |
| NVIDIA-Nemotron-Labs Dory2.0-4B (dory2: looped gated-delta-product / full-attention / relu2-MLP hybrid, 52 physical blocks, 4 loops) | `Q4_K_M` | [Dory2.0-4B-Q4_K_M.gguf](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf) |
| NVIDIA Nemotron-Cascade-14B-Thinking (qwen3: dense, per-head Q/K RMSNorm, thinking-only) | `Q4_K_M` | [official bf16 snapshot](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking); build the GGUF with `scripts/convert_nemotron_cascade_gguf.sh` |
| Muse-Glimmer-1.5-30B (muse-glimmer: 3 local + 1 global, gated attention, NoPE globals) | `INT4-Q4_K` | [Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) |
| Muse-Glimmer-1.5-30B (packed INT4 folder, converted to Q4_K at load) | `fractional_q4` | [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) |

The EXL3 row is a **branch of a multi-checkpoint repository**, so it has no single `resolve/main` file: download the branch as a directory (`config.json`, `*.safetensors`, tokenizer files) and point `Model::load` at the directory, per the paragraph above.

The two Inkling rows are the **Unsloth expanded layout** (`general.architecture = inkling2`, 24 physical blocks and 48 logical cache slots). The llama.cpp mainline `inkling2_loop` layout (24 blocks plus `loop_msg_query` per core block) is also accepted; the loader maps both onto the same 24 physical blocks and 48 KV slots. See [Inkling-2-Mini](#inkling-2-mini) for the verified parity and the measured performance. The published row is in [BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md#L27).

For Muse-Glimmer the published 22 GB row is the official Q4_K GGUF; the packed
INT4 folder is the same text-gated GPU path and is converted to Q4_K at load.

## Muse-Glimmer-1.5-30B

A dense 30B text transformer with 52 blocks in a repeating 3-local + 1-global
pattern, 32 query heads / 2 KV heads at head_dim 128, hidden 6656 and FFN
19968. The local blocks use RoPE (theta 500 000) and a 2048-token window; the
global blocks are NoPE. Attention carries an output gate (`sigmoid(gate) *
attn_out` before `o_proj`), the Q/K projections have per-head RMSNorm with the
published `qk_scale_factor` folded into the Q weight, and the head applies an
output multiplier plus a tanh softcap.

Supported now:

- **The official Q4_K GGUF** (main model; 15.7 GB) and the **packed INT4
  safetensors folder**. The packed folder is dequantized and requantized to
  Q4_K at load; the GGUF is used as published.
- **GPU (sm_75) path**: a resident `muse-glimmer` CUDA engine
  (`src/cpp/core/cuda/muse/MuseGpu.cu`). The generic CPU forward remains an
  internal fallback but is not part of the gated/benchmarked path.
- **Prefill path**: combined Q+gate, K+V and gate+up projections, materialized
  fp16 cuBLAS attention for the first 512-token chunk and block-wise tensor-core
  attention with online softmax for later prompt chunks, shared Q8_1
  activations, fused norm-to-Q8
  and SiLU/attention-gate quantizers, register-cached post-norm adds, and
  size-gated fp16 Q+gate twins. The twins are enabled on sm_75 (or with
  `TINYCODER_MUSE_FP16=1`, memory permitting) when at least 1 GiB of VRAM
  remains; the 22 GB card fits 49/52 layers (~5.0 GiB), while
  `TINYCODER_MUSE_FP16=0` disables them.
- **DFlash-2 drafter on two cards.** The official
  `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` is implemented self-contained on
  card 1 (target card 0) and is explicit-only (`TINYCODER_SPEC_DRAFTER=dflash`);
  the default `auto` path uses the n-gram drafter (the base row). It is
  correctness-gated
  but measured slower: K=7 11.51 ± 0.23 and K=15 6.51 ± 0.09 tg128 against
  65.5 ± 1.4 for the n-gram base at 512/128, with prefill within the base
  spread. At the 512-token prompt the K=7 acceptance is mostly 1/7 and the
  target verification costs ~160 ms for 8 rows (~320 ms for 16), versus
  ~120/240 ms for the base target's 8/16 tokens; the target verification path
  and long-context draft acceptance are the limits. See the DFlash method in
  [BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md).
- **Text only; auto 2048, explicit 1M with a two-card split.** Auto context
  stays the 2048-token window on one card (the published rows). An explicit
  request above 2048 (up to 1M) or `TINYCODER_GPUS=2` splits the target 26/26
  across both cards, pins the 49/52 fp16 Q+gate twins, keeps the 39 local blocks
  in their 2048 ring and stores the 13 global blocks' K/V in f16 to the granted
  window. The split prefill has an opt-in two-stage chunk pipeline
  (`TINYCODER_MUSE_SPLIT_PIPELINE=1`); the measured default stays sequential
  (10.8k 650.6 +/- 2.3 sequential vs 646.7 +/- 1.1 pipelined). DFlash target taps and all-logits verification
  stay sequential. `TINYCODER_GPUS=1` forces one card (1M request falls back to 389632).
  DFlash-2 works across the split and at the 1M context with its uncompressed
  2048-position target-feature ring and committed-only ingestion. The vision
  path is implemented: the mmproj/packed vision tower runs as a hybrid
  (projection GEMMs on the device through the shared int8/BF16 GEMM,
  norm/RoPE/GELU on the engine thread pool, tiled online-softmax GPU attention),
  and `Model::forwardMedia`/`forwardVideo` plus the `muse_vision_probe` CLI
  accept images and 2 fps video frame sequences; a full 50-layer 896x896 image
  encodes in about 43 s on one 22 GB card. The features match the llama.cpp
  reference's CPU path to within 0.2% (correlation 0.9997 at the projector
  output); the video frames are sized to the aspect-preserving grid of the
  reference, and the 1M context with vision and DFlash capture runs on the
  two-card split (verified in the slow test).
- **Every-layer tensor-parallel mode (opt-in).** `TINYCODER_MUSE_TP=1` on the
  two-card request, with `TINYCODER_SPEC=0`, splits each layer's weights and
  16/16 Q heads across both cards; the GPU-ordered all-reduce at 10.8k measured
  1120.2 +/- 4.1 pp tok/s and 39.92 +/- 0.08 tg against 665.4 +/- 1.3 pp and
  27.52 +/- 0.01 tg for the ordered 26/26 split. It is faster on both, but stays
  opt-in because the n-gram/DFlash/all-logits/media requests use the ordered
  resident and the default keeps the n-gram drafter.

The canonical row is in
[BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md): *TinyCoder* 881.8
pp512 / 66.3 tg128 against llama.cpp 867.4 / 31.75 on one 22 GB RTX 2080 Ti
(TinyCoder ~1.7% faster on prefill, ~2.09x faster on decode); 49/52 Q+gate
fp16 twins fit in the 22 GB card's spare VRAM (20,728 MiB residency,
`TINYCODER_MUSE_FP16=0` disables them). The 11 GB reference card cannot hold
the 15.7 GB checkpoint. The decode number includes the default n-gram
speculation (`TINYCODER_SPEC=0` gives 29.7). Both the GGUF and the packed folder
pass the GPU-only `./scripts/text_gate.sh muse`.

The design notes are in
[docs/specs/2026-12-26-muse-glimmer.md](docs/specs/2026-12-26-muse-glimmer.md)
and [docs/specs/2026-12-26-muse-glimmer-dflash2.md](docs/specs/2026-12-26-muse-glimmer-dflash2.md)
and [docs/specs/2026-12-27-muse-glimmer-1m-multicard.md](docs/specs/2026-12-27-muse-glimmer-1m-multicard.md).

## Inkling-2-Mini

Inkling-2-Mini is a 26.4B-parameter looped Mixture-of-Experts model: 24 physical
blocks, of which blocks 6-17 run three times with shared weights. Each pass
keeps its own K/V and short-convolution state, passes exchange gated messages,
and attention uses a learned relative-position bias with a sink logit instead
of RoPE. The engine implements the text decoder in `src/cpp/core/ModelInkling.cpp`.

Supported now:

- **Both GGUF layouts**: the llama.cpp mainline `inkling2_loop` layout (24
  blocks, `loop.start/end/count`, per-block `loop_msg_query`) and the Unsloth
  expanded `inkling2` layout (24 physical blocks, 48 logical slots,
  `loop.core_start/core_end`, global `loop_res_query`/`loop_kv_res_query`).
- **All quantization types used by the published Unsloth quants**: Q2_K, Q3_K,
  Q4_K, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
  IQ3_S, IQ4_NL, IQ4_XS, NVFP4, Q2_0, BF16 and F32.
- **Text only.** The vision tower, the DSpark speculator and the 1M-token
  context are not implemented; the granted window is whatever the existing
  RAM planner can hold (2048 by default).
- **SIMD coverage.** NVFP4, Q2_0, IQ1_S and the remaining 256-weight i-quants
  have AVX2 batch kernels; `ENABLE_AVX512=ON` compiles the 16-wide twins.  AMX
  is deliberately not used for these types: AMX is an int8/BF16 tile engine, so
  a 2/4-bit code with a UE4M3/fp16 scale that changes every 16 or 64 weights
  must first be expanded to int8 and scaled exactly as the AVX2 path already
  does, which adds tile setup and saves no arithmetic.  The reference host (and
  the Xeon E5-2686 v4 in this repo's environment table) has no AMX either, so
  there is no AMX path to measure here.

Canonical protocol (`tinycoder_bench --n-prompts 512 --n-gen 128 --threads 36`,
`TINYCODER_INKLING_GPU=1`, default environment) on the IQ2_XXS checkpoint: **1200.0
tok/s** prefill and **47.0 tok/s** decode, against llama.cpp CUDA (Unsloth
`inkling2-loop-legacy-layout`, `-ngl 99`, 2048-token context) at 883.6 / 44.3 —
three alternating interleaved pairs from `scripts/inkling_ab.sh`, text gate
first. The full row, its 16-token diagnostic and the spread are in
[BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md).

## GLM-5.3-Flash (`glm5-next`)

Text-only **CPU path**, now wired through `Model::load`/`Model::generate`. The model is
320B-A18B: 45 text blocks (34 KDA linear-attention + 11 MLA/sparse-attention),
mHC hyper-connections and a 288-expert MoE, with a 1M-token window and an MTP
block. The development checkpoint is the 101.8 GB UD-IQ2_XXS GGUF
(`/data/models/glm/GLM-5.3-Flash-UD-IQ2_XXS.gguf` on this network). It fits a
128 GB-RAM host with page cache to spare; it does not run at speed on the 2080 Ti
box, which is the development host only.

```bash
# tiny random oracle (needs `pip install gguf numpy`)
python3 scripts/make_tiny_glm5_gguf.py /tmp/tiny-glm5.gguf
# reference CPU forward / chat (a normal CMake target since round 7)
cmake --build build --target tinycoder_glm5 tinycoder_glm5_model -j 20
./build/tinycoder_glm5 <checkpoint> --text "The capital of France is" --gen 3
./build/tinycoder_glm5_model <checkpoint> "The capital of France is"   # Model path
# acceptance gate
./scripts/glm5_gate.sh
```

Verified so far:

- tiny oracle against llama.cpp: max |delta logit| **1.16e-5**, identical top-5.
- real checkpoint, France prompt: top-1 **12089 = " Paris"**, matching llama.cpp,
  generating ` Paris. It` (~7 min for 5 prompt + 3 generated tokens warm).
- real-geometry F32 models: 4 blocks at 4096/64 heads/MLA 1536-512-256/mHC 20
  iterations: **1.9e-4**; 8 blocks with 288 experts: **1.8e-4**.

Limits: context is effectively **2048 tokens** — the sparse indexer/kpool
selection is not implemented, so longer prompts would run dense attention while
the reference selects 2048 of the pools. MTP block 45 and the vision tower are
ignored. A CUDA backend exists (`TINYCODER_GLM_CUDA=1`, F32 verified on the
tiny/sparse/real-dim oracles to 1e-5/1.5e-5/1.8e-4 vs llama.cpp), but it has no
expert streaming or multi-GPU sharding, so the 101.8 GB checkpoint is CPU-only
today; quantised GPU paths agree with the CPU path on top-5, not on logits
(activation-quantisation arithmetic). `Model::load` recognises `glm5-next` and
with a pointer to the tool path; `tools/glm5_forward_probe.cpp` is the reference
implementation the model path will be ported from.

## Qwen4-35B-A3B (`qwen4exp`)

Unsloth's `Qwen4-35B-A3B-UD-IQ4_XS` checkpoint
(`/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` +
`-00002-of-00002.gguf`) is a 41-block hybrid: 31 gated-delta-net blocks and 10
full-attention blocks carrying the QSA indexer, a 256-expert top-8 MoE in every
block with a shared expert, four hyper-connection residual streams mixed through
a rank-256 low rank (the stream is 4 x 2048 = 8192 wide, and the mixer replaces
the per-block RMSNorm), and the PLE n-gram embedding tables on block 1. The GGUF
`general.architecture` is `qwen4exp` and the checkpoint ships split in two parts;
part 2 holds exactly the 11.5 GB PLE table, so the loader reads split GGUFs.

**Status: CPU forward, logits parity checked.** `Model::load` returns true: the
loader maps all 912 tensors across both parts, binds every tensor the qwen4exp
path asks for and shape-checks the settled ones (`build/qwen4_load_probe`
asserts the geometry: 41 blocks, 2048 hidden, 16 Q / 2 KV heads, 256 experts
top-8, 4 hyper-connection streams, PLE on block 1). The CPU forward runs the hyper-connection mixers, the 30
gated-delta-net blocks, the 10 full-attention blocks with QSA, the PLE block,
the 256-expert MoE and the head mixer.

Parity against llama.cpp on the same token ids (`def hello` -> 727, 23066):
top-1 id 4406 `()` at 17.605 versus the reference's 17.622, the first four ids
in the same order, the fifth flipping by 0.25 logit (this engine quantises
activations to Q8_K for its CPU GEMV kernels). Two reference-semantics traps were
found and fixed on the way: the gated-delta-net pairs value head `hv` with q/k
head `hv % nKHeads` even though the V-side weights are in grouped order (the
qwen4exp converter does not permute them), and the PLE convolution window is
`(kernel-1)*dilation + 1` samples wide.

**It answers.** `tiny_logits_probe <ckpt> "What is the capital of France?" --generate`
(prefill 7 prompt tokens, 51 generated, CPU, `TINYCODER_GPU=0
TINYCODER_HOST_F16=0 TINYCODER_PREFETCH=0`) produced "The capital of France is
Paris. It serves as the country's primary political and cultural center ...",
prefill 16.3 s and generation 119.7 s, i.e. **0.43 tok/s each way** on this
36-thread Xeon (125 GB of RAM). That is a working forward, not a benchmark: the canonical
`--n-prompts 512 --n-gen 128` protocol and an interleaved llama.cpp baseline have
not been run.

GPU: a **streamed** path runs every GEMV on the card while the control flow
stays on the host -- whole matrices are cached resident (7 GiB budget) and the
routed experts' row slices are staged per call, which is what lets a 30 GB
checkpoint use an 11 GB card. On the 2080 Ti it measures **pp512 203.5 / tg128
6.0**, ahead of llama.cpp's CPU `-ncmoe 99` 31.86 / 2.02 in the same session;
`TINYCODER_QWEN4_GPU=0` takes the CPU path (0.70 pp16 / 0.68 tg1). Device GEMV parity on this
checkpoint's matrices passes for every quant type the block uses
(`build/qwen4_gpu_gemv_parity`). There is still no device *graph*: the row is
PCIe-bound and decode is token-at-a-time, while prefill is layer-major batched
(each dense projection and each expert upload applied once per layer to every
token, `TINYCODER_QWEN4_BATCH`), the attention loop runs one head per CPU-pool
task, and the front, the GDN recurrence and the routed experts run on the
device -- together these took pp512 from 4.2 to 204.5. The
batched path quantizes activations to Q8_K where decode uses Q8_1, so its
logits differ slightly from the token-major path (`TINYCODER_QWEN4_BATCH=0`)
while answering the same; see the card page for the split-prefill caveat.

The limits: QSA runs dense (exact inside the granted 2048-token
window, where all 512 pools are selected), the MTP block is bound but not
executed, and there are no benchmark rows until the text gate and an interleaved
llama.cpp baseline exist. The milestone plan is in
[docs/specs/2026-12-11-qwen4-35b-a3b.md](docs/specs/2026-12-11-qwen4-35b-a3b.md).

## NVIDIA-Nemotron-Labs Dory2.0-4B

A looped hybrid decoder, GGUF architecture `dory2`. The checkpoint has 52
**physical** blocks in the pattern
`M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-`: `M` is a gated delta
product (GDP) mixer, `*` full attention, `-` a relu2 MLP. Blocks 0-13 are the
input band, blocks 14-37 are shared and run `num_loops` (4) times, and blocks
38-51 are the output band, so one token executes 124 virtual layers while the
file carries 52 blocks' weights. A 256-wide loop-conditioning vector (built
from the loop index and the loop budget through `loop_cond_up`/`loop_cond_down`)
drives a per-block gamma/beta/gate and a 256-rank adapter, and the loop seam
blends a carried state with the input band's output through `state_update` and
`exit_gate`; layers 14 onward carry those tensors, the input band does not.

GDP blocks use `hk=8` key heads of 64, `hv=96` value heads of 32 and three
householders: q/k/v are convolved (kernel 4) over `concat(v, k, q)`, q and k are
L2-normalised per key head, key heads repeat to value heads in contiguous
groups, and the delta rule runs three sub-steps per token (decay only on the
first), taking the final householder's output through `silu(z)`, a group RMSNorm
over 384 values with `ssm_norm`, and `ssm_out`. Full-attention blocks are
24 query / 8 KV heads at head_dim 128 and are **NoPE**; the MLP has only
`ffn_up`/`ffn_down` with `relu(up)^2`.

Supported now:

- **CPU reference forward** (`src/cpp/core/ModelDory2.cpp`) and a **resident
  CUDA engine** (`src/cpp/core/cuda/dory/DoryGpu.cu`) with 128-token prefill
  chunks, int8 GEMM/GEMV projections, one kernel per GDP layer keeping the
  per-head state in registers, and a warp-per-(token, query-head) causal
  attention. `TINYCODER_DORY_GPU=0` forces the CPU path, which is also the
  fallback when the device path refuses the checkpoint.
- K/V cache mode is read from the checkpoint: `per_loop` (the shipped file)
  gives every virtual attention layer its own slot; `last_loop` shares the
  recurrent band's slots per physical block. GDP and convolution state always
  belong to the virtual layer, so every loop has its own recurrent state.
- The loop count is the checkpoint's `num_loops` (4); there is no runtime loop
  override yet. A tied LM head, a head width other than 128, and a
  `linear_key_head_dim`/`linear_value_head_dim` other than 64/32 are refused by
  the GPU engine (they fall back to the CPU path).
- The reference box keeps it at
  `/data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf`; download it from the
  link above if it is missing. The gate entry is
  `dory2 q4_k_m` (the resident CUDA engine); `TINYCODER_DORY_GPU=0` runs the
  CPU reference by hand.

The device path was checked against the llama.cpp Dory branch
(`shan18/llama.cpp` @ `c7a2009584dce855eb7dece379010e89f1ceb521`,
`nemotron-academia`): on token ids 1784 8961 1307 5498 1395 the top-5 ids are
identical and the logits correlate at 0.999; the CPU path differs in the third
and fourth ids, whose logits are within 0.1 of each other and of the reference
ordering. Both paths answer the gate question (" Paris.") and the
`<think></think>` chat prefill.

Measured rows (2027-01-01, canonical protocol; the reproducible script is
`scripts/dory_ab.sh`): one 22 GB RTX 2080 Ti pp512 **1,541.5** / tg128 **57.96**
against llama.cpp CUDA 1,286.5 / 43.59; 2x Xeon E5-2686 v4 (36 threads,
`TINYCODER_NUMA=off`) pp16 **34.3** / tg1 **10.62** against llama.cpp CPU
25.3 / 3.17. Decode uses a split-key attention kernel and reuses one Q8
activation quantization across the mixer projections; CPU prefill repacks the
Q4_K attention-K and adapter matrices into the x8 layout. The full method and
limits are in
[docs/specs/2027-01-01-dory2-support.md](docs/specs/2027-01-01-dory2-support.md).

## NVIDIA Nemotron-Cascade-14B-Thinking (`qwen3`)

A dense Qwen3-14B-Base checkpoint post-trained with Cascade RL and
thinking-only. The GGUF architecture is `qwen3`: 40 layers, hidden 5120, FFN
17408, 40 query / 8 KV heads at head_dim 128, rope theta 1e6, rms epsilon 1e-6,
an untied LM head, and a per-head RMSNorm on Q and K before RoPE. The CPU
reference and the resident CUDA dense engine both apply those norms; the
CUDA-graph decode path is included. The `qwen3` path is GGUF-only and scoped
to this checkpoint: the prompt branch is the Cascade template, and other
Qwen3 sizes and templates are not a target.

The official [bf16 snapshot](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking)
is converted to `Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf` by
`scripts/convert_nemotron_cascade_gguf.sh`; it is 9,001,762,400 bytes, SHA-256
`88f39d8644f8d971beb223bc7a2abfa4d85a8dbc3f7967d5afaca09d52b33754`. The chat
prompt follows the model card's ChatML framing and `/think`/`/no_think` markers
with the default system turn. The default is the no-think path (`/no_think` on
the last user and the empty `<think>\n\n</think>\n\n` prefill);
`TINYCODER_THINK_PREFILL=0` switches to `/think` and thinking-first generation.
`<think>`/`</think>` are single vocabulary tokens.

The gate is `./scripts/text_gate.sh "nemotron cascade 14b q4_k_m"` (the resident
CUDA row and the `TINYCODER_GPU=0 TINYCODER_NUMA=off` CPU row both answer
"Paris"). On card 0 of the 2x2080Ti box the measured row is **1,570.0 pp512 /
128.67 tg128** against llama.cpp CUDA **1,567.0 / 54.53** — prefill +0.2%,
decode 2.36x (the single-card 2080 Ti row is the same session; the [2x Xeon CPU
row](benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md) is 37.2 pp16 / 4.43 tg1
against 36.2 / 4.29). The decode default includes
n-gram speculation (`TINYCODER_SPEC=0` gives 52.76); at load the engine
requantises `ffn_down` from the file's Q6_K to Q4_K
(`TINYCODER_REQUANT_DOWN=0` keeps Q6_K), while llama.cpp keeps Q6_K. The rows
are in
[BENCHMARKS-2X-2080TI-NVLINK.md](benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md)
and [BENCHMARKS-2080TI.md](benchmarks/gpu/BENCHMARKS-2080TI.md); the prefill
tuning (int8 Q/K/V projections, per-KV-group batched attention, the qwen3 FP16
FFN twin budget and the gate/up block hint) that moved prefill from 1,341.2 to
1,570.0, and the falsified attempts, are in
[docs/superpowers/specs/2027-01-01-nemotron-cascade-14b-thinking-design.md](docs/superpowers/specs/2027-01-01-nemotron-cascade-14b-thinking-design.md).

The dense CPU decode path also restores the FFN residual that commit 7678e82 had
dropped for non-fused models; a Qwen2.5-7B IQ2_S CPU check answers "The capital of
France is Paris." after the fix.

The reference box's `/data` was read-only during this build, so the Q4_K_M GGUF is
at `/home/mike/models/nvidia/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`; the
conversion script's default output is
`/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`.

---

Back to the [README](README.md).
