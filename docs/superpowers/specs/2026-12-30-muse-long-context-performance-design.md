# Muse-Glimmer long-context prefill and generation

Date: 2026-12-30. Status: implemented.
Branch: `muse-long-context-perf` (local, no push).

## Intent

The production OpenAI-provider service shows Muse-Glimmer-1.5-30B requests at
10,780–11,237 prompt tokens taking 27.1–31.2 s of prefill and 122/75 generated
tokens at 6.47/6.36 tok/s. The request latency is 43–46 s. The target is the
long-context production case, not the published one-card pp512/tg128 row.

Two independent causes were measured on the two-card host:

1. **Generation is on the DFlash auto path.** With
   `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` beside the target,
   `Drafter::Auto` selects DFlash-2. The project already documents DFlash as a
   decode regression (K=7 11.51, K=15 6.51 tok/s against n-gram 65.5 at
   tg128), and the production 6.4 tok/s is that path at a long context. The
   two-card 10.8k measurement below confirms it: default DFlash is 8.22 tok/s
   and n-gram is 25.20 tok/s on the same prompt and window.
2. **Long prefill attention leaves the tensor cores after the first 512-token
   chunk.** `launchAttentionGemm` is only reached when `p0 == 0`. The remaining
   chunks use the FMA warp-per-head `kMuseAttention` kernel. At 10,800 tokens
   the 42 chunk profiles (21 chunks × 2 stages) sum to 26.33 s, and attention
   is 13.30 s of that (50.5%): FFN gate/up is 6.42 s (24.4%), FFN down 3.29 s
   (12.5%), QKV+gate 1.80 s (6.8%), attention output 0.80 s (3.0%).

The two changes are independent. Disabling DFlash changes generation only;
the attention path changes prompt prefill only. Decode and speculative
verification keep their existing attention paths.

## Current measurements

Host: `ai-server`, two RTX 2080 Ti 22 GB cards, CUDA runtime 12.4, driver
CUDA 13.2, Release build (`build-release`, CUDA, AVX2), 36 threads.
Checkpoint: `/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
These are diagnostic runs with `--n-gen 32`, not the canonical 512/128
protocol; they isolate the drafter and the prompt length.

| Case (`--ctx 262144`) | pp512 | tg32 | pp10800 | tg32 |
|---|---:|---:|---:|---:|
| default (`Drafter::Auto` → DFlash) | 856.8 | 15.17 | 384.9 | 8.22 |
| `TINYCODER_SPEC_DRAFTER=ngram` | 864.4 | 33.45 | 385.2 | 25.20 |

The 10,800-token prompt prefill is 28.06 s on the warm repeat in both arms.
The production 10.8k prefill is 27.1–31.2 s, so the measurement matches the
reported regime. The production generation is lower than the table's 8.22
because the real output mix and prompt differ; the selected drafter is the
same.

Stage profile command (the aggregation keeps only the >50 ms chunk profiles,
i.e. the 21×2 prefill chunks, and excludes the 48-token token-by-token tail
and the generated token):

```bash
TINYCODER_SPEC_DRAFTER=ngram TINYCODER_MUSE_PROF=1 \
  ./build-release/benchmarks/tinycoder_bench \
  --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --n-prompts 10800 --n-gen 1 --ctx 262144 --reps 1 --threads 36
```

The current warm chunk profile is 26.33 s of GPU work; the measured prefill is
28.06 s, with the 48-token remainder processed one token at a time and the
remaining difference in event overhead. Attention's 13.30 s is the lever.

## Goals

- Make the default Muse generation path the n-gram drafter, while keeping
  DFlash available as an explicit, tested opt-in.
- Use tensor cores for every prefill attention chunk, including chunks that
  already have a prefix. Keep the existing first-chunk materialized path and
  its pp512 behavior.
- Preserve the 512-token prefill result within its existing spread and keep
  the published Muse row valid.
- Improve the 10,800-token production-shaped prefill by replacing the FMA
  attention work, not by reducing context or trimming the prompt.
- Add a long, over-512-token text gate for Muse so the new path is gated by a
  question, not only by a logits comparison.

## Non-goals

- No prompt-prefix KV cache in this change. The 10.8k prompt is mostly the
  gateway's system+tools prefix, so prefix reuse is the larger potential
  lever, but the 2048 local ring and the gateway's history trimming make it a
  separate design.
- No change to the gateway's prompt budget, tool schemas, history trimming, or
  OpenAI framing.
- No DFlash correctness or speed rewrite. The existing explicit DFlash path
  stays as implemented; it is no longer the automatic default.
- No custom `mma.sync` flash-attention kernel for the first iteration. The
  block-wise cuBLAS path reuses the already-verified QK/PV math and gets the
  tensor cores back. A fused kernel is a later lever if the block loop's
  launch and score traffic become the limit.
- No context-window, split-placement, vision, or 1M changes.
- No production env knob is required for either improvement. A diagnostic
  kill switch for the new attention path is allowed for A/B and tests, but the
  shipped default is the new path.

## Constraints

- sm_75: fp16 `mma.sync` is `m16n8k8`; no `cp.async`. The block-wise path
  uses cuBLAS fp16 GEMMs with fp32 accumulate, not a new MMA kernel.
- K/V are fp16. Local layers keep a `window + mMax - 1` ring (2559 rows);
  global layers keep the granted window. The key block reader must mask and
  gather the ring correctly.
- The production request is on the 26/26 two-card split because the prompt is
  above 2048 tokens. The change must work on both the split and the one-card
  path; each Resident owns its own layers and scratch.
- The prompt 10.8k case is already at the model's granted window with two
  cards. Scratch added per card must fit the measured free VRAM.
- One GPU session at a time. Benchmark before/after on the same box, three
  runs each, and never quote a number with an env knob without saying so.
- `Drafter::Auto` is shared with other architectures. DFlash is the only
  auto-selected non-ngram drafter today; the change must not alter MTP or
  n-gram behavior for other models.
- The text gate is the correctness gate for a published speed. A benchmark
  number without the Muse gate on the same tree is not a result.

## Approaches considered

### Prefill attention

1. **Block-wise cuBLAS online attention (selected).** Process a 512-key block
   at a time. Run the existing batched fp16 QK and PV GEMMs through cuBLAS,
   with an online-softmax update kernel between them. The score and P buffers
   stay at the existing 512×512 size. Local ring blocks are gathered into a
   small staging buffer; global blocks are read contiguously. This is the
   smallest change that puts every chunk back on tensor cores, and it reuses
   the arithmetic the first-chunk path already gates.
2. **Custom WMMA/MMA flash-attention kernel.** One fused kernel with
   `m16n8k8`, online softmax and no score materialization. It has the higher
   ceiling, but sm_75 has no `cp.async`, the online-softmax reduction and the
   64K-register budget make it a separate kernel project, and the attention
   is 13.3 s of a 26.3 s chunk profile, not 50 s. Deferred until the block
   path is measured.
3. **Prompt-prefix KV cache.** Reuse the stable system+tools prefix and prefill
   only the new turn. This is a larger win on the production traffic pattern,
   but local rings cannot be truncated at an arbitrary prefix: a new sequence
   that shares the first 10k tokens but not the previous sequence's last 2,559
   positions needs those local K/V rows rebuilt. The gateway also trims
   history by message, not by a fixed token prefix. Deferred and tracked as a
   separate design.

### Generation drafter

1. **Make n-gram the Muse `Auto` choice (selected).** This is the documented
   running configuration; the only problem is that `Auto` prefers DFlash when
   the file exists. No new drafter work, no context-length policy, and it
   immediately removes a 3× regression at 10.8k.
2. **Keep DFlash auto but gate it on context length or measured acceptance.**
   This could preserve a short-prompt DFlash win, but the repository has no
   short-prompt measurement showing a DFlash win, and an adaptive switch adds
   state and a hard-to-gate policy. Rejected until DFlash beats n-gram at a
   defined protocol.
3. **Remove DFlash entirely.** Rejected: the explicit path is correctness-
   gated, may be useful for a future drafter fix, and is already tested.

## Design

### 1. Muse auto uses the n-gram drafter

- `spec::selectDraftBackend` keeps an explicit `Drafter::Dflash` selection.
  The `Drafter::Auto` case no longer sets `useDflash`; it selects the
  architecture's zero-cost n-gram drafter when speculation is enabled. The
  DFlash availability check remains for the explicit path.
- `Model::generate` enables DFlash target capture only when the resolved
  configuration explicitly asks for `Drafter::Dflash`. With `Auto`, the
  drafter file is neither loaded nor captured, so the prefill does not pay
  for an unused DFlash path.
- `TINYCODER_SPEC_DRAFTER=dflash` and the `InferenceParams` explicit drafter
  keep working. The existing `MuseDflashGenerateTest` parity tests and the
  `MuseDflashGate.DrafterIsActive` availability gate remain, because the
  explicit path is still supported.
- Update the current docs that say Auto selects DFlash:
  `ENVIRONMENT.md`, `README.md`, the Muse method paragraph in
  `benchmarks/gpu/BENCHMARKS-2080TI.md`, and the current design note. The
  historical DFlash measurement is not rewritten.
- Unit tests: `SpeculativeDecodeTest` pins Auto+available as n-gram;
  explicit DFlash still resolves to DFlash. The Muse gate tests exercise the
  explicit path.

### 2. Block-wise tensor-core prefill attention

Keep the existing `launchAttentionGemm` for the `p0 == 0` first chunk. Its
pp512 result is the published row and the first-chunk softmax is already
verified. Add a new chunked path for `p0 > 0`:

- A query chunk of `rows` tokens (normally 512) is processed against the
  key range `[loStart, p0 + rows - 1]`. Global layers start at 0; local layers
  start at `max(0, p0 + 1 - window)` rounded down to a key-block boundary.
  Keys are tiled in blocks of `mMax` (512), which fits the existing score and
  P scratch.
- For each key block:
  - Read K/V directly from the cache for global layers. For local layers,
    gather the logical positions through `pos % ring` into small staging
    buffers, because the ring is not logically contiguous.
  - Run the batched fp16 QK cuBLAS call for the two KV heads, with the score
    layout `[head][query][key]` and `key` contiguous. The query side already
    supports a Q row stride, so the combined Q+gate layout can be passed.
  - Run one warp-per-`(head, row)` update kernel that masks the causal and
    sliding-window bounds, computes the block maximum and the new row maximum,
    rescales the running output by `exp(mOld - mNew)`, accumulates the new
    denominator, writes the fp16 probabilities `P`, and updates the running
    `m`/`l` state. `P` is zero for masked keys, so the PV GEMM needs no mask.
  - Run the batched fp16 PV cuBLAS call with `beta = 1` into the running fp32
    output. Scale the running output before the GEMM by the same row factor.
- After the last block, divide the running output by `l` and write it to the
  existing `attnOut` layout. The result is a fp32 attention output with the
  same shape as the FMA path.
- Scratch per Resident: only fp32 `m`/`l` (512 × 32 each). The running
  output reuses the existing `bAttnOut`; the K/V block staging reuses `bK`/`bV`
  after the current chunk has been stored, so no separate 8 MiB output or
  0.5 MiB staging is allocated. The score/P buffers already exist at
  32 × 512 × 512. The earlier separate output/staging plan was dropped after a
  measurement: it pushed the explicit DFlash tap stage below its 1 GiB reserve
  (the tap stage needs 65 MiB and free VRAM read 1,081 MiB; the shortfall was
  exactly the 8 MiB output). The extra allocation is 128 KiB per card.
- Use the new path only for prompt prefill: `!allLogits && rows >= 2` with
  `p0 > 0`. `enqueuePrefill` also runs speculative/DFlash verification with
  `allLogits == true` and 2–8 rows; those batches keep the existing FMA
  attention, so greedy speculative parity and the published DFlash row are
  numerically untouched. The new path may run for an explicit DFlash prompt
  prefill longer than one chunk, but the DFlash 512 prefill is the first chunk
  and its verification is excluded.
- The existing first-chunk path remains for `p0 == 0`. For an eligible
  `!allLogits` chunk at `p0 > 0`, a failure of the new path is an error, not a
  silent FMA fallback. Ineligible shapes (rows==1, allLogits verification) use
  the existing path. A Q+gate combined chunk may not fall back to a kernel that
  cannot read its stride.
- Record per-Resident counts of tensor-core and FMA attention launches
  (one per layer × prompt chunk) and expose them through a debug getter (and a
  `TINYCODER_MUSE_DEBUG` line). The parity and long-question gates assert the
  tensor-core count increased on the long prefill; an A/B run with
  `TINYCODER_MUSE_ATTN_GEMM=0` asserts the FMA count increased. This makes a
  fallback visible and prevents a vacuous pass.
- Add `TINYCODER_MUSE_ATTN_GEMM=0` as a diagnostic kill switch for A/B and
  parity tests. The default is on. It is not set by the service.

#### Follow-on within the same measurement loop

Two smaller prefill costs are visible in the profile and are part of the same
path, but are measured separately after the attention change:

- **Combined Q+gate and fp16 twins after the first chunk.** The combined
  Q+gate and resident fp16 Q+gate twin are currently restricted to `p0 == 0`
  because the FMA fallback cannot take the combined row stride. The new
  online attention accepts that stride, so the eligibility can drop the
  `p0 == 0` restriction. This should reduce the 1.80 s QKV+gate stage. Keep it
  only if the end-to-end prefill improves; otherwise revert the eligibility
  and leave the attention win alone.
- **Final partial chunk — attempted and rejected.** `enqueuePrefill` only
  processes multiples of 128 and hands the remaining 1–127 tokens to the
  token-by-token loop. At 10,800 this is 48 tokens and roughly the difference
  between the 26.33 s chunk profile and the 28.06 s measured prefill. A final
  partial chunk was implemented with the same batch path, but the 2,600-token
  split parity maxAbs rose from ~0.4 to 1.4–2.0 and the top-1 token could swap.
  That fails the existing 0.8 bound and the correctness gate, so the change was
  reverted; the token path remains. The batched GEMM/attention numerics for the
  final rows are not equivalent enough to the token path.

### 3. Correctness and gates

- **Attention parity:** keep the existing chunked-vs-token gates
  (`ChunkedVsTokenAbove2048`, `Boundary2049`, `ChunkedVsTokenAt2048`) and
  their `maxAbs <= 0.8` bound. Chunked prefill will now use the new path, so
  those tests are already the numerical acceptance for it; do not relax the
  bound to a top-5 check. Add a GEMM-vs-FMA comparison using
  `TINYCODER_MUSE_ATTN_GEMM=0`/default on a >512-token prompt, with finite
  logits, the same existing bound, and top-1 as an additional check. The
  all-ones parity prompt has near-tied top-5 values that reorder under a
  different accumulation order, so top-5 is not a stable gate there; the long
  question gate covers the text-level correctness. If the new path exceeds the
  bound, the kernel is wrong.
- **Split and ring parity:** add or extend a two-card, context-4096 test with a
  prompt longer than the 2,559-row local ring (2,600+ tokens) that compares the
  new path against the kill-switch FMA path. The existing
  `MuseSplitLongPrefillTest` only checks finite logits at 2,600 tokens; that is
  not enough for the production split-and-ring regime.
- **Long text gate:** add `MuseLongPrefillGate.AnswersOverChunk`, using the
  two-card split at context 4096 and a repeated factual context longer than the
  local ring (2,600+ tokens), and require the expected answer. Run it from the
  Muse branch of `scripts/text_gate.sh`, alongside the existing DFlash
  availability gate. It must also assert that the tensor-core attention count
  increased, so a fallback cannot make the gate vacuous. A one-card 600-token
  gate is insufficient. The ordinary `LongPromptQuestionTest` stays at its
  45-token shape; it does not reach the new path.
- **Canonical gates:** `./scripts/text_gate.sh muse` (both GGUF and packed
  folders), the warning-free clean Release build, `./scripts/check_headers.sh`,
  the CPU suite, and the existing logits probe on the GGUF.
- **Canonical performance:** run the one-card canonical pp512/tg128 protocol
  before and after, three runs, and confirm the published Muse row does not
  get slower. The first-chunk path is unchanged, so pp512 should be within the
  existing spread.
- **Production-shaped performance:** run the 10,800-token split case with
  `--ctx 262144` before and after, three runs each, quoting the spread. The
  benchmark method goes into a runnable script in `scripts/`, not `/tmp`.
  Report the default drafter and the explicit `TINYCODER_SPEC_DRAFTER=ngram`
  arm separately, so the generation and prefill effects are not mixed.
- **Acceptance:** the 10.8k prefill and generation must be faster or equal. The
  published 512-token row must be equal within its spread. A longer context
  that still uses the first-chunk path must not regress.
- **Docs:** record the measured long-prompt numbers in the relevant design or
  report page with the method and the text-gate result. Do not put a
  date-stamped history paragraph into `README.md`.

## What is left to the builder

- Exact field naming and allocation placement for the running attention
  state.
- Whether the block size is exactly 512 or a smaller value for the last
  block; the design requires only that it fits the existing score/P scratch.
- The warp layout and shared-memory details of the online-softmax update
  kernel, provided it scales the running output before the PV GEMM and
  preserves the fp32 accumulation.
- The final choice of the over-chunk Muse gate prompt and its token count.
- Whether the two follow-on levers (combined Q+gate after chunk 0 and final
  partial chunk) stay in the same commit or become measured follow-up
  commits.

## Outcome (2026-12-30)

The feature is implemented on `muse-long-context-perf` and squashed into one
local commit. The OpenAI provider still pins `fd6e346`; rebuild it against this
commit before the production service uses it.

### Production-shaped 10,800-token prompt (26/26 split, `--ctx 262144`, `--reps 3`)

| Arm | pp10800 | ms | tg128 | ms |
|---|---:|---:|---:|---:|
| default pre-change (DFlash) | 382.1 ± 0.0 | 28,262.8 | 6.67 ± 0.20 | 19,208.6 |
| default final (n-gram) | 645.8 ± 0.8 | 16,722.7 | 24.44 ± 0.55 | 5,238.2 |
| fixed n-gram pre-change | 382.9 ± 0.0 | 28,205.5 | 24.91 ± 0.17 | 5,138.9 |
| fixed n-gram final | 651.1 ± 1.0 | 16,587.7 | 24.76 ± 0.56 | 5,172.1 |

The production log's 6.36–6.47 tok/s is the pre-change default; the final
default is n-gram. The fixed-n-gram arm isolates the prefill change: 28.21 s →
16.59 s (1.70×), decode 24.91 → 24.76 tok/s (within spread). The method is
`scripts/muse_long_bench.sh`.

The final per-prefill stage profile (`TINYCODER_MUSE_PROF=1`,
`muse_prefill_profile.py --scale 2`) is 14,746 ms of chunk GPU work with
attention at 2,461 ms (16.7%); the baseline was 26,337 ms with attention at
13,299 ms (50.3%). The measured warm prefill is 16.59 s against 28.06 s. The
attention work fell about 5.4×; the remaining time is the FFN GEMMs.

The published one-card row was not changed. Same-box alternating pairs after
sustained load measured before 63.13–63.35 tg128 / 866.0–869.7 pp512 and after
63.07–63.22 / 865.3–868.6, equal within the pair spread; the absolute is below
the published 66.3 / 881.8 because the box is currently slower. The first pair
while clocks settled was 65.07 / 869.3 before and 63.19 / 867.0 after.

### Gates

- `./scripts/text_gate.sh muse`: both GGUF and packed rows answer “Paris”,
  both prove the explicit DFlash path available, and both answer the
  2,600+-token long-prefill question.
- `./scripts/check_headers.sh`: 303 source files canonical.
- `MuseGpu.cu` is 1,963 lines and `MuseGpuAttention.cu` is 704 lines.
- Full unit suite: 310 tests, 228 passed, 82 skipped, 0 failed (the default
  Qwen2.5 model was selected, so the Muse-only model tests skipped; the new
  self-contained scratch-release and attention-kernel suites ran).
- `tiny_logits_probe` on the Muse GGUF: top-5 `72, 13266, 677, 1102, 220`.
- Synthetic online-attention parity: maxAbs 0.000019 (global), 0.000019
  (local ring), 0.000000 (qStride).
- 2,600-token split parity: maxAbs 0.48–0.50 and top-1 stable with the 0.8
  bound. The 2,048-token chunked-vs-token gate measured 0.421, 0.467, 0.495 and
  0.421 on four fresh runs of the final path. One 0.82 outlier was seen on the
  Task 6 build; the 2,048 path was unchanged by Task 6, and the outlier did not
  reproduce. The 0.8 bound is retained as specified.
- The final-partial-chunk batching was implemented and rejected: the
  2,600-token split parity maxAbs rose to 1.4–2.0 and top-1 could swap. The
  loop change and test assertion were reverted; the token path remains.
- The explicit DFlash path stays correctness-gated. Reusing `bAttnOut` and
  `bK`/`bV` for the online path freed 8.5 MiB; the DFlash tap stage had been
  exactly 8 MiB short of its 1 GiB reserve, and the explicit DFlash over-chunk
  parity test now passes.
- Clean warning-free Release build: exit 0, no `warning:` or `warning #` lines.

### Review fixes

- The final review found the new `attnM`/`attnL` scratch was not returned by
  `releaseAll`. It is freed now; `MuseResidentScratchTest.ClearFreesAttnScratch`
  measures device free memory around a 64 KiB pair, fails before the fix and
  passes after.
- The two new numeric parity tests now reject non-finite outputs/logits before
  their max-abs and top-1 assertions.
- The full Muse guard set was re-run on the fixed tree: 10 passed, 1 pre-existing
  optional skip; `ModelTest.SpeculativeGenerateGreedyParity` and
  `MuseDflashGenerateTest.PromptOverChunkParity` passed 2/2 in a separate
  process; the full unit suite is 310 tests, 228 passed, 82 skipped, 0 failed.
- The 2,048-token gate's one 0.82 outlier was on the Task 6 build; the 2,048
  path was unchanged, and four fresh final-path runs measured 0.421–0.495. The
  outlier is recorded; the 0.8 bound is retained.
- The clean Release build was re-run after the review fixes and remained
  warning-free (exit 0, no `warning:`/`warning #` lines).

