# Speculative decoding: N-gram / suffix lookup (PLD) — 2026-12-18

## What was implemented

Tier 1 of the speculative decoding design: a **zero-cost N-gram / suffix-lookup
drafter** (prompt lookup decoding, PLD). No extra VRAM, no draft model, no
extra forward pass when the drafter finds no match.

| Component | Where |
|---|---|
| Drafter interface + `NgramDrafter` (config from `TINYCODER_SPEC*`) | `include/SpeculativeDecode.hpp`, `src/cpp/core/SpeculativeDecode.cpp` |
| KV-cache rollback | `Model::truncateKVCache` (`src/cpp/core/ModelLoad.cpp`), `GPUModel::truncateKV` + `Model::gpuTruncateKV` |
| Capability gate | `Model::speculativeSupported()` |
| Generation-loop verification (exact speculative sampling for arbitrary temperature/topK/topP/repeatPenalty) | `Model::generate` in `src/cpp/core/ModelGeneration.cpp` |
| Greedy verification loop in the benchmark + `--prompt-text` | `benchmarks/BenchMain.cpp` |
| Batched verification attention (small multi-token batches at `pos > 0`) | `GPUComputeForward.cu`, `GPUComputeUpload.cu`, `GpuAttentionKernels.hpp` |
| Small-batch verification GEMMs through the batched `int8Gemv` decode kernel | `GPUComputeForward.cu` (`smallBatchGemv`, `int8GemvShapeOk`) |
| Unit tests | `unit_tests/SpeculativeDecodeTest.cpp`, `ModelTest.{TruncateKVCacheRollsBackToPrefix,SpeculativeGenerateGreedyParity}` |

### Verification semantics

At a decode step the invariant is: `nextToken` is the most recently generated
token and is **not** yet in the KV cache; `kvCache_.pos` is its position.
The drafter proposes up to `K` tokens to follow `nextToken` from the most
recent earlier occurrence of the current suffix in prompt + generated history.
The verification forward feeds `[nextToken, d0..d_{K-1}]` in one batch with
`computeAllLogits=true` and returns `K+1` logit rows:

- row `j` (0..K-1) predicts the token after `d_{j-1}` → accept `d_j`;
- row `K` predicts the bonus token when every draft was accepted.

**Greedy (bench):** accept the longest prefix whose argmax equals the draft;
on the first mismatch sample the argmax of the rejecting row; roll the KV
cache back to `posBefore + 1 + accepted` with `truncateKVCache`.

**Sampling (`Model::generate`):** exact speculative sampling. The drafter is
deterministic (point mass at the proposed token), so a draft token is accepted
with probability `min(1, p(draft)/1) = p(draft)` where `p` is the target
distribution after repeat penalty + temperature/topK/topP; on rejection, sample
from the residual distribution `p` restricted to tokens != draft, renormalized.
The emitted distribution therefore equals the non-speculative sampler. The
repeat-penalty history is advanced per accepted draft before the next row is
scored.

### KV rollback scope and why the hybrid models are gated

`truncateKVCache` only moves a position counter, which is safe when attention
reads only `[0, pos + seqLen)`: full-attention models (`qwen2`, and `gemma4` on
the CPU path). Hybrid linear-attention architectures (`qwen35`, `qwen35moe`,
`qwen4exp`) mutate a Gated-Delta-Net + conv recurrent state in place per token;
a rejected draft cannot be undone by moving a position, so
`speculativeSupported()` returns false for them until a recurrent-state snapshot
is wired (the intended follow-up). The gemma4 CUDA resident path is also gated
off: `enqueueToken` loops the batch token-by-token, so a verification pass costs
the same per token as decode and a rejected draft pays full price — measured
**87.3 vs 119.2 tok/s** on Nemotron with speculation forced on. The dense qwen2
CUDA path is gated on the logits scratch being multi-row
(`logitsCapOneRow_ == false`), because a one-row scratch would leave rows
`0..seqLen-2` uninitialised and make every draft look accepted.

### GPU verification attention: the O(context) serial scan

On the dense qwen2 CUDA path a multi-token forward at `pos > 0` used the
serial one-warp-per-(token,head) `kWarpAttention`, which scans the whole
context per warp. At a 512-token context a 2-token verification forward measured
**~13-18 ms** in isolation (per-layer stage sums: `kv/attn/rope = 6.5 ms`,
`attnO/ffn = 6.3 ms`), i.e. verification was slower than 2-4 single-token
graph replays and speculation regressed (1.5x slower on the 2080 Ti). The
split-KV decode attention (`kWarpAttentionSplit` + combine) already supports
`seqLen` through `blockIdx.x`; it was only gated to `seqLen == 1` and its
partials were sized for one token. Sizing the partials for
`kAttnSplitMaxSeq = 16` rows (dense arch only, a few MB) and enabling the split
path for `seqLen` in `[1, 16]` cut a 7-token verification step from ~18 ms to
~10.5 ms and turned the random-prompt benchmark from 355 → 545 tok/s.

### GPU verification GEMMs: the small-batch `int8Gemv` path

After the split-KV attention fix, verification still went through the dense
prefill GEMM path, which uses cuBLAS fp16 GEMMs and therefore needs fp16
"twins" of each weight matrix. On a 7B checkpoint only 68 of the 196 matrices
get a twin (the twin budget is the residual VRAM after the weights), so a
7-token verification call streamed a dequant per matrix per call — measured
**~63–71 ms per verification step against ~10.5 ms per decode token**, which
made speculation a **5% regression** on Qwen2.5-Coder-7B `iq3_xxs`
(90.54 spec-on against 95.32 spec-off). The all-logits LM head also re-read
the whole LM head once per verification row (7 × 182 MB on the 1.5B, 7 ×
357 MB on the 7B).

The same `int8Gemv` batched DP4A decoder that serves 2-token prefill already
reads its weight rows once for a whole batch and reads the quantized blocks
directly, with no fp16 twin and no streaming dequant. `GPUComputeForward.cu`
now routes `2 <= seqLen <= 8` (behind `TINYCODER_SMALLBATCH_GEMV`, default on)
through it for QKV, attnO, FFN gate/up, FFN down and the all-logits LM head
whenever the matrix type is one `int8Gemv` implements and `cols` is an exact
multiple of that type's block size (`cols % 32 == 0` for Q8_0, `cols % 256 == 0`
for the K-quants and IQ types; otherwise the prefill path keeps the shape).
The LM-head fallback to the row-by-row `launchQGemv` loop stays for shapes the
batched path does not cover. This raised the four Qwen2.5 dense rows to the
values below; the 7B `iq3_xxs` row went from the 5% regression to 101.23 tok/s
against 95.28 spec-off.

## Measurements (this box: RTX 2080 Ti, 36 threads)

Canonical protocol
`tinycoder_bench --model <checkpoint> --n-prompts 512 --n-gen 128 --reps 3 --threads 36 --gpu`,
run on a Release build with the small-batch GEMV path in place (the numbers
published in `benchmarks/gpu/BENCHMARKS-2080TI.md`):

| Checkpoint | `TINYCODER_SPEC=0` tg128 | default tg128 | spec-off pp512 | default pp512 |
|---|---|---|---|---|
| Qwen2.5-Coder-1.5B `q2_k` | 354.03 ± 0.07 | **793.95 ± 1.17** (+124%) | 12,330.7 | 12,379.6 |
| Qwen2.5-Coder-1.5B `iq3_xxs` | 276.78 ± 0.12 | **778.45 ± 1.39** (+181%) | 12,455.3 | 12,466.1 |
| Qwen2.5-Coder-7B `iq2_s` | 89.10 ± 0.18 | **209.38 ± 0.09** (+135%) | 2,737.9 | 2,747.6 |
| Qwen2.5-Coder-7B `iq3_xxs` | 95.28 ± 0.06 | **101.23 ± 0.15** (+6%) | 3,205.8 | 3,206.5 |

Repetitive code prompt on the 1.5B `q2_k` (an 80-token snippet; the command is
the same with `--prompt-text`):

```bash
P=$'def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n\ndef div(a, b):\n    return a / b\n\ndef mod(a, b):\n    return a % b\n'
for s in 0 1; do TINYCODER_SPEC=$s ./build-release/benchmarks/tinycoder_bench \
  --model /data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf \
  --prompt-text "$P" --n-prompts 512 --n-gen 128 --reps 3 --threads 36 --gpu; done
```

reads 368.99 ± 0.91 → **520.19 ± 0.66** tg128 (+41%); `pp80` is 5,439.1
against 5,439.2 (unchanged, as expected — speculation only runs in decode).

- Prefill is unaffected on every row (see the pp512 columns; the largest
  change is 0.4%, inside run-to-run spread).
- Greedy dump (`TINYCODER_DUMP_TOKENS=1`, 128 tokens) is byte-identical between
  `TINYCODER_SPEC=0` and default on all four checkpoints and on the code prompt,
  and `ModelTest.SpeculativeGenerateGreedyParity` covers the sampling path.
- CPU path (Nemotron-3.5-Bolt-E4B `Q4_K_M`, gemma4, `build-cpu/`, interleaved
  with llama.cpp via `scripts/cpu_ab_bench.sh -p 512 -n 128 -r 3`): tg128
  11.57 (spec off) → **22.03** (+90%), pp512 96.3 vs 94.6 (prefill standalone
  round vs interleaved rounds; prefill is not affected by the feature).
- Unaffected models: Ornith-1.5-9B (qwen35 hybrid) 91.96 vs 91.92 tg tok/s and
  identical tokens (no `[spec]` step logged); Nemotron gemma4 GPU 118.7 tok/s
  and identical tokens (its CUDA resident path is gated off: per-token enqueue
  loop, measured 87.3 tok/s with speculation forced on).
- Gates: `tinycoder_test` 178 tests / 151 passed / **0 failed**;
  `scripts/text_gate.sh qwen2.5` PASS on all four Qwen2.5 checkpoints
  (1.5B q2_k, 1.5B iq3_xxs, 7B iq3_xxs, 7B iq2_s); `scripts/text_gate.sh`
  passes on the CPU build for Nemotron.

## What remains for the second drafter tier

`include/SpeculativeDecode.hpp` is the drafter interface; a DFlash/MTP drafter
plugs into the same verification step (`forward([pending, draft...], true)`,
accept/reject, `truncateKVCache`). Status of the four follow-ups:

1. **Native MTP heads (qwen35 / qwen35moe / qwen4exp)** — implemented in
   `src/cpp/core/ModelMtp.cpp`.  The drafter owns the MTP block's KV cache,
   pairs every committed target token with the target hidden of the previous
   position (`mtpSyncCommitted`), and walks the single MTP block
   autoregressively (`mtpDraft`) to propose up to K tokens.  Hidden capture is
   wired into the qwen35/qwen35moe CPU forward (post-final-norm hidden) and the
   qwen4exp host forward (flat `hc * hidden` residual, both token-major and
   batched prefill, including the device-front download).  `TINYCODER_SPEC_DRAFTER=mtp`
   forces it; `auto` (the default) stays on the zero-cost N-gram drafter
   because MTP measured slower than plain decode on every host/CPU path tried
   (canonical Qwen4-35B-A3B pp512/tg128: default MTP tg128 2.12 against 4.06
   with `TINYCODER_SPEC=0` in the same window, while N-gram stays flat on that
   random prompt) -- see the remeasurement below.  DFlash / DFlash-2 checkpoint loading
   is still not implemented, and deepseek2 checkpoints in this tree carry no
   `nextn.*` tensors, so no draft head exists there to bind.
2. **Recurrent-state snapshot** — `Model::saveRecurrentSnapshot()` copies the
   host conv/GDN state (and qwen4 PLE conv history/token history) and the
   device qwen35 recurrent buffers (D2D into lazily allocated snapshots), and
   `truncateKVCache()` restores the snapshot and replays the committed tail.
   `speculativeSupported()` now accepts qwen35, qwen35moe, qwen4exp and
   deepseek2 (plus gemma4 CUDA).  Verified by
   `ModelTest.{TruncateKVCacheRollsBackToPrefix,SpeculativeGenerateGreedyParity}`
   on Qwen3.5-4B (GPU), GigaChat3.1 (deepseek2), Nemotron (gemma4 CUDA) and
   Ornith-1.5-9B-Q8_0 (qwen35 CPU).  Ornith-1.5-9B-Q8_0 CPU native-MTP greedy
   output is token-identical to `TINYCODER_SPEC=0`; on that CPU path MTP is
   slower than plain decode in the 4-token probe (1.59 vs 4.69 tok/s) because
   the host MTP block plus its per-draft LM head reads are expensive on CPU —
   the N-gram drafter remains the right auto choice there and MTP is for the
   host-orchestrated qwen4exp path and future GPU-MTP kernels.  On Qwen4-35B-A3B
   (`UD-IQ4_XS`, GPU streamed path, `Hello`, `--n-gen 4`) the MTP drafter
   accepted 2 of 3 drafts per step on both warm reps and emitted the
   token-identical stream to `TINYCODER_SPEC=0` (`11 353 2688 4313 310`);
   `--cpu` emitted the same stream.  The 4-token probe is too short to be a
   throughput row.
3. **Gemma4 CUDA batched verification** — `enqueuePrefill` now accepts an
   `allLogits` mode that runs 2..8-row chunks through the batched kernels
   (`gemm()`/`gemm640()` fall back to the batched `int8Gemv` for 2..7 rows)
   and writes a logit row per token.  The gemma4 CUDA gate is removed;
   `SpeculativeGenerateGreedyParity` and the code-prompt greedy stream are
   token-identical on Nemotron.
4. **Drafter configuration through the engine API** — `InferenceParams`
   carries `spec::DraftConfig speculative` (`enabled`, `maxDraft`, `minMatch`,
   `maxMatch`, `drafter`, `explicitlyEnabled`); `draftConfigFromEnv(&params.speculative)`
   uses the API values as defaults and lets the environment knobs override them
   for A/B runs.  The extension bridge can set this field directly;
   environment-only configuration is no longer required.

## Remeasurement after implementation — 2026-12-19

Protocol: Release CUDA build, `tinycoder_bench --model <checkpoint> --n-prompts
512 --n-gen 128 --reps 1 --threads 36`, one process at a time, three runs per
arm, mean ± spread, default environment except where the published row's own
documented env knobs are named.  Runnable method: `scripts/spec_remeasure.sh`.
`spec0` = `TINYCODER_SPEC=0`; default now includes the default-on speculative
decoding on qwen2, gemma4 and qwen4exp only.

| Checkpoint | arm | pp512 (tok/s) | tg128 (tok/s) |
|---|---|---|---|
| Qwen2.5-Coder-1.5B `q2_k` | spec0 | 12,383.73 ± 5.90 | 355.20 ± 0.40 |
| | default | 12,390.07 ± 7.00 | **795.28 ± 0.22** (+124%) |
| Qwen3.5-4B `Q4_K_M` | spec0 | 4,367.13 ± 3.65 | 144.96 ± 0.09 |
| | default | 4,351.87 ± 5.05 | 144.92 ± 0.25 (0% — default off) |
| Ornith-1.5-9B `Q4_K_M` | spec0 | 2,705.00 ± 4.60 | 91.43 ± 0.03 |
| | default | 2,699.70 ± 3.90 | 91.30 ± 0.07 (0% — default off) |
| NVIDIA-Nemotron-3.5-Bolt-E4B `Q4_K_M` (gemma4 CUDA) | spec0 | 3,208.63 ± 3.40 | 113.26 ± 0.04 |
| | default | 3,235.20 ± 5.15 | **159.84 ± 2.82** (+41.1%) |
| GigaChat3.1-10B-A1.8B `q4_K_M` (deepseek2 resident, row env) | spec0 | 1,319.17 ± 3.40 | 196.69 ± 0.24 |
| | default | 1,315.83 ± 2.60 | 196.74 ± 0.12 (0% — default off) |
| Qwen4-35B-A3B `UD-IQ4_XS` (qwen4exp, GPU streamed) | spec0 | 156.57 ± 0.25 | 6.05 ± 0.00 |
| | default | 156.10 ± 0.35 | **10.67 ± 0.04** (+76.4%) |

Why the default is gated by architecture: with `TINYCODER_SPEC=1`
explicitly on, the canonical random-prompt protocol measured **slower** on the
architectures whose multi-token verification is not cheaper than their
single-token path: Qwen3.5-4B 145.32 -> 109.75 tg128 (all 36 steps accepted
K=6, step 64 ms for 7 tokens against 48 ms for seven single tokens because the
CUDA-graph single-token path is skipped for batches), Ornith-1.5-9B 91.48 ->
74.26, GigaChat `q4_K_M` 196.47 -> 150.62 (mixed acceptance pays the
verification batch on rejected drafts).  They remain fully supported via
`TINYCODER_SPEC=1` or `DraftConfig::explicitlyEnabled = true`.  Conversely the
gemma4 CUDA batched verification path and the qwen4exp host-orchestrated
batched-prefill verification path gain substantially and stay default-on.
The native MTP drafter is opt-in (`TINYCODER_SPEC_DRAFTER=mtp`) for the same
reason: on the canonical Qwen4 probe it measured tg128 2.12 against 4.06 with
`TINYCODER_SPEC=0` (the host MTP block plus per-draft LM-head reads dominate).

Notes on this run: GigaChat `q6_K`'s resident upload failed in this session
(`cudaMalloc(attn_v_b(padded))` OOM on the 11 GB card), so it was not
re-measured; its default is speculative-off (deepseek2), so the published row's
path is unchanged.  Text gates passed on this tree for Qwen2.5-Coder-1.5B
`q2_k`, Qwen3.5-4B, Ornith-1.5-9B, Nemotron and GigaChat `q4_K_M`; the Qwen4
gate fails identically on `TINYCODER_SPEC=0` and on the pre-change Dec-16 build
in `build/` (the GPU batched-prefill path emits a preamble instead of Paris;
`TINYCODER_QWEN4_BATCH=0` answers "Paris"), so the Qwen4 figures above are
diagnostic A/B measurements, not a newly published row.  The absolute pp512
values today differ from the table files' earlier sessions (Qwen4 prefill
156 vs 203.5, Nemotron 3,235 vs 2,989, Qwen3.5 4,367 vs 4,219) while the
same-window `spec0` and default arms agree; the benchmark files are therefore
left unchanged.
