# NVIDIA-Nemotron-Labs Dory2.0-4B (`dory2`) support

Status: implemented and text-gated for the Q4_K_M GGUF; CPU and resident CUDA
rows are published in [BENCHMARKS-2080TI.md](../../benchmarks/gpu/BENCHMARKS-2080TI.md)
and [BENCHMARKS-2X-XEON-E5-2686-V4.md](../../benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md).

Checkpoint used: [Dory2.0-4B-Q4_K_M.gguf](https://huggingface.co/Xylolabs/Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf)
(2,734,165,536 bytes, SHA-256
`c708d44c692da14e6229788662c0437938fc7c72cf3856360f926844574d4224`).
The official BF16 file is in `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`; the
Q4_K_M file was used because it fits an 11 GB card and is the published row.

## Model

`dory2` is a looped hybrid decoder. The file has 52 **physical** blocks and the
pattern

```
M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-
```

where `M` is a gated delta product (GDP), `*` full attention and `-` a relu2
MLP. Blocks 0-13 are the input band, 14-37 the shared band and 38-51 the output
band. The shared band runs `num_loops` (4) times, so a token executes 124
virtual layers and the model's nominal 4.12 B parameter count is about 1.93x
under the per-token layer work.

The loop seam carries a state across the passes. The input band produces
`input_h`; `state = input_h`. For pass `k`:

```
loop_input = state + input_h
cur = loop_input
if k > 0:
    cur = rmsnorm(loop_input, loop_entry_norm) * (1 + entry_gamma(c_k))
          + entry_beta(c_k)
          + input_h * loop_input_mix(c_k)
run the shared band with condition c_k
beta  = sigmoid(state_update(loop_input)) * softplus(state_alpha)
gate  = exit_gate(c_k) + (k == 0 ? 1 : 0)
state = state + beta * (cur - state) * gate
```

The output band then runs once with condition `c_{K-1}`. The 256-wide condition
is built from `cos/sin(freq * 100 * progress)` and
`cos/sin(freq * 100 * budget)` through `loop_cond_up` / `loop_cond_down`. Since
it depends only on the loop count, it is computed once and cached; the same is
true for the per-block gamma/beta/gate and adapter-gate vectors. Blocks after
the input band also apply a rank-256 adapter after the RMSNorm and scale the
branch by `1 + loop_gate(c)` before the residual add.

GDP blocks use 8 key heads of 64, 96 value heads of 32, three householders and
a convolution kernel of 4 over `concat(v, k, q)`. q is one householder, k and v
are three each; q and k are L2-normalised per key head, key heads repeat to
value heads in contiguous groups, and the delta rule runs three sub-steps per
token. The decay is applied once per token (first householder) and the final
sub-step's output is scaled by `1/sqrt(64)`, gated by `silu(z)`, group-RMSNormed
over 384 values with `ssm_norm`, and projected by `ssm_out`. Full-attention
blocks are 24 query / 8 KV heads at head_dim 128, NoPE, causal. The MLP has no
gate projection: `down(relu(up(x))^2)`.

`recurrent_kv_cache_mode` is read from the checkpoint. The shipped file is
`per_loop`: each virtual attention layer gets its own K/V slot (15 slots). The
`last_loop` mode shares the shared band's per-physical-block slots; GDP and
convolution state is always per virtual layer (56 slots).

## Implementation

CPU: [ModelDory2.cpp](../../src/cpp/core/ModelDory2.cpp). `seqLen == 1` uses a
token path; prompts use a 128-token layer-major batched path. Projections go
through the engine's batched quantized kernels, the condition vectors are
cached per model, and the GDP conv/L2/recurrence/norm loops are slab-dispatched
over the chunk (one parallel region per stage per layer instead of one per
token). The Dory loader also repacks the checkpoint's Q4_K matrices (attention-K,
attention-output and the loop adapters) into the llama-style x8 layout; the
dispatch selects x8 only for `seqLen >= 16` and a multiple of 16, which the
pp16 row uses while the gate's other prompt lengths exercise the standard
layout. The CPU path is the reference; `TINYCODER_DORY_GPU=0` or
`TINYCODER_GPU=0` selects it.

CUDA: [DoryGpu.cu](../../src/cpp/core/cuda/dory/DoryGpu.cu), exposed through
[ModelForwardDory2.cpp](../../src/cpp/core/ModelForwardDory2.cpp). The resident
engine holds all weights, K/V slots, and GDP/conv state on the device and
processes prompts in 512-token chunks. Projections use `int8Gemm` (with
padded-row `ssm_alpha`/`ssm_beta` and padded-column adapter-up copies) or
`int8Gemv` for 1-7 rows. The GDP kernel is one block per value head, the
per-head `[32, 64]` state in registers, three householders per token. Full
attention is one warp per (token, query head) over the f32 K/V cache for
prompts. Decode (T = 1) uses a split-key kernel instead: one block per query
head, eight warps each covering a key slice and merging their online-softmax
tuples, because the prefill layout launched only 24 warps on 3 blocks for one
token. Decode also hoists the Q8 activation quantization once per mixer
(`int8GemvQuantize` plus `int8GemvQ8`) for the six GDP / three attention
projections that share `d_norm`. At 512-token context the attention stage fell
from 6.18 ms to 1.75 ms per token. `TINYCODER_DORY_GPU=0` or
`TINYCODER_GPU=0` disables the engine. The engine refuses a
tied LM head, a head width other than 128, or key/value head widths other than
64/32 and lets the CPU path run.

Shared Q5_K CPU kernels (split into
[SIMDMatMulVecAVX2BatchKQ5K.cpp](../../src/cpp/core/simd/avx2/SIMDMatMulVecAVX2BatchKQ5K.cpp))
were changed because the Dory file is mostly Q5_K:

- a row-major single-token path (streams one row, integer-domain 6-bit scales);
- a block-major batch path that reuses the setup across the token tile and
  accumulates in `__m256` vectors instead of eight scalar horizontal sums.

`unit_tests/cpu_batch_parity` reports Q5_K relative RMS 8e-8..2.4e-7 against
fp64 on the Dory, 7B and Qwen3.5 shapes, including seqLen 1/8/16. The
optimization also improves the existing Qwen3.5-4B and Ornith-1.5-9B CPU rows;
those published rows are left at their previous (lower) figures, and their
gates still pass.

## Verification

- `./scripts/text_gate.sh dory2 q4_k_m` — PASS ("Paris.") on the resident GPU
  engine.
- The CPU reference was gated separately with `TINYCODER_DORY_GPU=0` — PASS.
- `./scripts/text_gate.sh 4B q4_k_m` and `9B q4_k_m` — PASS after the
  Dory-only `<think>`/tool special-token registration was scoped to `dory2`.
  Registering those tokens for every family had shortened the Qwen3.5-4B answer
  to one token and tripped its five-token floor; the floor is not the
  correctness check, but the gate's existing behaviour is preserved.
- `cpu_batch_parity` now exercises the Dory Q4_K x8 repack (`Q4Kx8`/`Q4Kx8v`
  on rows=1536 cols=3072) and all Q5_K shapes; `gemv_decode_parity` reports 12
  verified / 0 outside, and `int8_gemm_parity` reports 30 verified / 18 expected
  skips / 0 outside on the Dory shapes.
- Logits against the llama.cpp Dory branch (token ids 1784 8961 1307 5498 1395):
  the GPU top-5 ids are identical (`6993, 1278, 1032, 10874, 1294`), logits
  correlate at 0.999; the CPU ordering swaps ids 1032/10874, whose logits are
  within 0.1, and both agree on "Paris". A 16-token CPU run through the new x8
  path and a GPU run agree on the top-5 ids (`1048, 1049, 1053, 1050, 1056`).
- The previously failing 1.5B-iq3, 7B-iq2_s and 7B-iq3_xxs gates were traced
  to lazy `cudaMalloc` of the `q8k_` and `int8Gemv` scratch during the first
  CUDA-graph decode capture. `GPUModel::forward` now reserves both buffers for
  the widest activation before capture starts; all three gates pass on the
  graph path. Their CPU single-token path still differs numerically from the
  GPU path (the published gate runs the GPU path) and was not changed here.

## Benchmarks (2027-01-01 session)

RTX 2080 Ti (one of the two 22 GB sm_75 cards, driver 595.112.07, CUDA 12.4),
canonical protocol `--n-prompts 512 --n-gen 128 --reps 1 --threads 36`; llama.cpp
Dory branch `shan18/llama.cpp` @ `c7a2009584dce855eb7dece379010e89f1ceb521`
(`build-cuda/bin/llama-bench -m <file> -p 512 -n 128 -t 36 -r 1`). Three
alternating pairs:

| engine | pp512 (tok/s) | tg128 (tok/s) |
|---|---:|---:|
| TinyCoder (dory2 resident) | **1,541.5 +/- 6.8** | **57.96 +/- 0.48** |
| llama.cpp CUDA | 1,286.5 +/- 1.2 | 43.59 +/- 0.09 |

CPU, 2x Xeon E5-2686 v4, 36 threads (`TINYCODER_GPU=0 TINYCODER_DORY_GPU=0
TINYCODER_NUMA=off`), `--n-prompts 16 --n-gen 1 --reps 1 --threads 36`;
llama.cpp CPU build (`build/bin/llama-bench -p 16 -n 1 -t 36 -r 1`). Three
pairs:

| engine | pp16 (tok/s) | tg1 (tok/s) |
|---|---:|---:|
| TinyCoder CPU | **34.3 +/- 0.7** | **10.62 +/- 0.31** |
| llama.cpp CPU | 25.3 +/- 0.6 | 3.17 +/- 0.02 |

TinyCoder is faster in all three pairs on both metrics. The GPU prefill uses
512-token chunks; 128-token chunks measured 1,174.9 tok/s, so the chunk size is
the largest single prefill lever.

Physics: nominal 4.12 B parameters at 1,541.5 tok/s implies 12.7 TFLOPS
(2*params*tok/s), and the 1.93x looped virtual work raises that to about 24.5
TFLOPS, below the 53.8 TFLOPS fp32-accumulate peak of the card. Decode touches
about 5.5 GB of weights per token (input + 4x shared + output + LM head); at
57.96 tok/s that is ~319 GB/s, within the ~616 GB/s roof. The CPU decode at
10.62 tok/s is ~58 GB/s of the dual-socket memory system.

## Limits

- The loop count is the checkpoint's `num_loops` (4); there is no runtime
  per-request loop override yet.
- The CPU x8 repack is selected only for prompt chunks whose token count is at
  least 16 and a multiple of 16 (the pp16 row); other lengths use the standard
  Q4_K batch kernel. The text gate exercises those other lengths and passes.
- The GPU engine is single-card; there is no two-card/NVLink split. It supports
  the per_loop and last_loop K/V layouts, but only the Q4_K/Q5_K/Q8_0 runtime
  matrix types the shipped file uses (the Q2_K loop weights are consumed on the
  host at build time for the condition vectors).
- Speculative decoding is off (`model.speculativeSupported()` is false for
  `dory2`), and the CPU path has no batched LM head for an all-logits request
  beyond the per-token loop.
- Prompt-prefix reuse in `generate()` is disabled for `dory2`: the per-loop
  GDP/conv state is not part of the truncatable K/V cache, so a shared prompt
  prefix would continue from stale recurrent state. A repeated prompt clears
  and re-prefills; the server therefore does not reuse Dory prompt prefixes
  yet.
- The shared Q5_K kernel change is global. The gates and parity above are the
  evidence that existing checkpoints were not regressed; the two pre-existing
  Q5_K LM-head failures named in Verification exist on clean HEAD in this
  environment.

## Reproduce

```bash
# CPU and GPU rows, text gate first (three alternating pairs)
./scripts/dory_ab.sh /data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf 3

# Direct checks
./scripts/text_gate.sh dory2 q4_k_m
./build-release/unit_tests/cpu_batch_parity \
  /data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf --seqlen 1,8,16 --threads 36
./build-release/unit_tests/tiny_logits_probe \
  /data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf --ids-file <ids> \
  --logits-out /tmp/dory.logits
```

The llama.cpp Dory branch is not part of this tree; build the fork and point
`LLAMA_BENCH_CUDA` / `LLAMA_BENCH_CPU` at its builds.
