# All models on two cards: layer-pipelined benchmark design

Status: approved; Plan 1 implemented, overall remeasurement in progress
Date: 2027-01-02
Branch: `all-models-two-card-bench`

## Intent

[`benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md`](../../../benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md)
is the page for the two-card RTX 2080 Ti box. It must measure every table row
with **both** cards doing work for **both** TinyCoder and the baseline. Matching
device counts only on the baseline or only on TinyCoder is not an acceptable
comparison.

Today the page says the opposite: apart from Qwen4, every row was measured on
card 0 only. This design makes the two-card box use two cards everywhere. It
does not claim that two cards make every model faster. The first duty is a fair,
verifiable two-card comparison; performance is whatever the honest mode
measures.

## What exists today

The page has 20 data rows, not 16:

| Engine family | Rows | Current TinyCoder mode | Current baseline mode |
|---|---:|---|---|
| Qwen4 (`qwen4exp`) | 3 | two-card layer, expert and combined splits | llama.cpp paired, layer split, two cards |
| Muse-Glimmer | 1 | `n/r`; a two-card layer split and two-card tensor parallel already exist | `n/r` |
| Generic `GPUModel` (qwen2, qwen3, qwen35, qwen35moe; EXL3 and Prism quantisation ride this path) | 11 | one card | card 0 |
| Gemma4 resident | 1 | one card | card 0 |
| Deepseek2 resident | 2 | one card | card 0 |
| Dory2 resident | 1 | one card | card 0 |
| Inkling full-device graph | 1 | one card | card 0 |

The 16 non-Qwen4/non-Muse rows are the support gap. `TINYCODER_GPUS` is parsed
only by the Qwen4 peer path and by Muse. The generic and resident engines size
one GPU, one set of weight buffers, one K/V store and one recurrent state.
`scripts/twocard_bench_all.sh` papered over that by setting
`CUDA_VISIBLE_DEVICES=0` on both engines for every non-Qwen4 row. The generic
path covers most rows: the 1.5B and 7B Qwen2.5 pairs, Qwen3.5-4B, the two
Bonsai Prism models, Ornith-1.5-9B, Ornith-1.5-35B-A3B, Cascade-14B and the
Qwen3.8-27B EXL3 model. Ornith-35B streams its Q8_0 experts from host RAM; its
two-card stages need that host staging per stage, not a new expert cache.

The baseline side is mostly ready. llama.cpp uses layer split by default, and
our verbose check on `qwen2.5-coder-1.5b-q2_k` showed `CUDA0` receiving layers
0-14 and `CUDA1` receiving 15-28. Prism and Inkling use llama.cpp forks with the
same split machinery. ExLlamaV3 1.6.6 accepts `tensor_p=False` and an explicit
per-device split; we force both cards rather than relying on autosplit. The
Qwen4 paired runner already sets `LLAMA_SPLIT_MODE_LAYER`. The baseline work is
therefore to stop hiding card 1, prove placement, and make ExLlamaV3 synchronise
every device it used.

## Goals and non-goals

Goals:

- Every row on the page has a two-card TinyCoder result and a two-card baseline
  result.
- Both sides declare the same device count on each row, and the run proves both
  cards held and executed work.
- The two-card TinyCoder mode is opt-in (`TINYCODER_GPUS=2`); single-card
  behaviour, the 11 GB pages and the existing 3090 results are unchanged.
- Existing row semantics are kept: prompt, context, greedy/sampling policy,
  checkpoint, quantisation, row-specific environment, and the benchmark protocol.
  Where a row's existing default uses speculative decoding or all-logits
  verification, the two-card path supports it.
- It is mechanically clear which rows are single-card and which are two-card.

Non-goals:

- Tensor parallelism for the generic and resident engines. That is a separate
  redesign; Muse's already measured C2 implementation is not the template here.
- A two-card baseline with a single-card TinyCoder, or the reverse.
- New kernels or a new quantisation format. This is an execution-placement
  change.
- Requiring NVLink for correctness. The first complete path may stage the
  activation through pinned host memory; a direct peer copy is an optimisation.
- Replacing the one-card 22 GB rows. They stay on
  [`BENCHMARKS-2080TI.md`](../../../benchmarks/gpu/BENCHMARKS-2080TI.md).
- Redesigning Qwen4 or Muse. Their two-card engines already exist; those rows
  are remeasured and gain the audit/refusal path, not a new split design.
- General two-card support for media/vision, DFlash, MTP and other optional side
  paths. The required surface is the text-only `Model::forward` contract used by
  the bench, logits probe and text gate: prefill, decode, all-logits
  verification, and the cache clear/truncate/snapshot/restore operations.
  Features outside that contract must fail clearly under `TINYCODER_GPUS=2`,
  not silently fall back to one card.

## Approaches considered

1. **Layer pipeline (chosen).** Give each card a contiguous share of the
   decoder layers. Card 0 runs the first share (and the embedding), card 1 runs
   the rest (and the final norm/LM head), and the hidden state crosses the stage
   boundary. This is the same layer-split construction the llama.cpp baseline
   uses. It reuses each engine's existing layer maths, so the arithmetic does
   not change: the split moves whole layers, not reductions.
2. **Tensor parallel.** Split every layer's matrices and attention heads and
   all-reduce each layer. This has the higher speed ceiling but needs a
   shard-aware forward plus split quantised kernels, attention, MoE and cache
   paths for every architecture. Muse's C2 work is the illustration of that
   size. It is not the smallest change that satisfies the requirement.
3. **Two-card baseline only, or limit the page to Qwen4/Muse.** This is not a
   comparison and does not meet the requirement.

Layer pipeline wins because the requirement is fair two-card participation,
not a speedup target, and because it matches the baseline's split mode.

Within layer pipeline, stages run sequentially per request: card 0 completes its
layers, hands the hidden state to card 1, and card 1 completes the remainder.
This deliberately does not overlap chunks across cards. llama.cpp's layer split
does not overlap the two halves of a token either, so this is the matching
construction. A chunk-pipelined schedule is a later engine optimization, not a
prerequisite for the table.

## Design

### One two-card benchmark contract

`scripts/twocard_bench_all.sh` is the single runnable method. It will cover all
20 table rows, including Muse and the Qwen4 combined row, and will pass, for
every run:

- `CUDA_VISIBLE_DEVICES=0,1` to both engines;
- `TINYCODER_GPUS=2` to TinyCoder;
- no `(card 0)` baseline label in the page;
- the row's existing prompt/context/offload/quantisation knobs.

The page's prototype remains `tinycoder_bench --model <m> --gpu --n-prompts 512
--n-gen 128 --reps 1 --threads 36`; Qwen4 keeps the paired prompt/context
runner because its row already uses a different, aligned protocol. The warmup
pair remains unrecorded and then three alternating pairs are measured.

Baselines:

- llama.cpp-family rows (stock, Prism, Unsloth Inkling) keep the same builds and
  `-ngl`/`-ncmoe` settings but run with both cards visible and an explicit
  `-sm layer`. Each process reports its load-time layer-to-device map; verbose
  loading is allowed because that record is outside the timed region.
- ExLlamaV3 stays on layer split (`tensor_p=False`) and is given an explicit
  per-device split that leaves at least one layer on each card; do not rely on
  autosplit when the model fits one card. It synchronises all devices after
  prefill and decode. The script must not time an operation that is still
  running on card 1. Its 1.6.6 sm_75 prefill path has a missing device guard;
  the baseline script wraps the private KV-update call in the tensors' device
  context. That wrapper is arithmetic-neutral and documented in the script.
  The baseline venv pins `tokenizers==0.23.3`, because tokenizers 1.0 removed
  the `no_truncation`/`no_padding` methods exllamav3 1.6.6 calls.
- The Qwen4 paired runner keeps its layer-split llama runner on both cards.
- Muse uses its existing two-card layer split and a two-card llama.cpp baseline.

Every warmup and every measured pair is a separate process, and every one of
those processes must carry its own placement record. A row is not measurable
unless each measured process proves that both cards held and executed work. For
a layer-split mode that means at least one whole layer on each card; for an
expert-shard or tensor-parallel mode it means a non-empty weight shard and a
recorded forward on each card. A baseline placement record may be load-time. A
TinyCoder record is emitted only after a successful two-card forward, once per
process, and a fallback diagnostic invalidates the run. The audit is never
sampled only in the warmup.

This makes the existing two-card engines part of the scope even though their
layer maths is not redesigned: under `TINYCODER_GPUS=2`, Qwen4 and Muse must
prove a completed two-card forward, and any fallback must be visible so the
benchmark runner or gate rejects the row. The current Qwen4 `staying
single-card` path and Muse's silent resident fallback are not acceptable
fallbacks in benchmark mode. The old Qwen4 anti-goal applies here: **a two-card
row measured while one card did the work is not a row.**

The text gate gains a two-card mode. The benchmark runner calls that mode for
each row, with the row's GPU environment plus `TINYCODER_GPUS=2`. The existing
one-card gate remains for the single-card pages. The two-card gate must answer
the factual question through the two-card path and must fail when the second
card is unavailable, rather than silently running one card.

### TinyCoder pipeline runtime

A `LayerPipeline` sits behind `Model::forward` for the 16 rows that do not have
an existing two-card engine. It owns two stages and a handoff buffer. It is
selected only when `TINYCODER_GPUS=2` (or the row's existing explicit two-card
setting) is present. With no second device, the build refuses the mode; it must
not fall back to single-card under a two-card label.

Each stage:

- owns a contiguous layer range and the device-resident weights, K/V cache and
  recurrent/conv state for exactly those layers;
- runs on a dedicated host thread with that thread's CUDA device, stream and
  cuBLAS handle;
- keeps the global layer index for every per-layer decision (Qwen35 recurrent
  versus full-attention layers, Dory2/Inkling loop passes, KV slot indexing);
- accepts token ids and positions as well as the stage input hidden state.
  Gemma4's per-layer embeddings are computed from token ids, so passing only a
  hidden vector would make stage 1 wrong;
- exposes stage-local `clear`, `truncate`, snapshot and restore operations.

The split plan is a contiguous partition chosen from the host tensor sizes so
the two cards hold roughly equal resident bytes. The embedding normally lives on
stage 0. The final norm and LM head live on stage 1. A tied LM head is uploaded
on stage 1 as the head copy, and an engine whose later layers also read token
embeddings (Gemma4's per-layer embeddings) gets its own copy on stage 1 as well;
those duplications are intentional and are charged to the split. The plan
deliberately does not re-balance from free VRAM at every run: the same checkpoint
must always produce the same split boundary.

The handoff carries `[rows, hidden]` in a pinned host buffer for the first
implementation. Stage 0 writes the hidden state and signals completion; stage 1
reads it, runs its range, and returns either the hidden state or the final
logits. The prefill batch and the single-token decode use the same path. Since
the source and destination are host buffers, no engine needs to expose a device
pointer across a stage boundary. If profiling later shows the copy matters, a
device-to-device peer handoff can replace the copy without changing the split
contract. The page must say when the published handoff is host-staged.

The stage engines reuse the existing per-layer arithmetic. Consequently a
split run should agree with the single-card run on token ids and top-5 order;
the numeric comparator uses the path's existing tolerance, not a new blanket
one. The pipeline coordinator owns the request position and commits it only
after both stages complete; a stage failure fails the request instead of
falling back to the single-card path with a half-advanced cache. The K/V and
recurrent operations are coordinated across both stages so a rejected
speculative proposal truncates both caches and a snapshot restores both.
All-logits verification runs through stage 1 for every row that uses
speculation. The four Qwen2.5 rows, the Cascade-14B qwen3 row, the Gemma4 row
and Muse use speculative decoding by default, so those are the main all-logits
and rollback cases. Bonsai, Ornith-9B and Qwen3.8 are qwen35-family and do not.
A two-card mode that cannot support a row's existing speculative mode is not
published until it can, unless the row explicitly disables speculation and the
page says so.

### Per-engine work

| Engine | Rows | Required change |
|---|---:|---|
| Generic `GPUModel` (qwen2/qwen3/qwen35/qwen35moe, including EXL3 and Prism) | 11 | Add a global layer offset, stage-only upload, start-from-hidden/skip-head entry points, and stage-local state. Keep the host-expert staging path for Ornith-35B, with each stage streaming only its own layers' experts. |
| Gemma4 resident | 1 | Build a resident for a layer range; slice the per-layer embedding projection by that range; place the embedding on stage 0 and the final head on stage 1. |
| Deepseek2 resident | 2 | Build the resident graph for a layer range and offset the latent K/V cache by the range's start. |
| Dory2 resident | 1 | Partition the physical blocks; preserve the four-loop schedule, handing the activation between stages on each loop. |
| Inkling resident graph | 1 | Partition the 24 physical blocks/48 logical slots; preserve the looped cache and the token/batch graph path where possible. |
| Qwen4 | 3 | No layer-maths change. Rerun the existing two-card layer, legacy expert and combined modes and their baselines; add the per-forward two-card audit/refusal so no measured process can silently fall back. |
| Muse | 1 | No layer-maths change. Fill the `n/r` row with the existing two-card layer split and a two-card baseline; add the same per-forward audit/refusal. |

Per-stage CUDA graph capture is desirable where an engine already uses a graph.
It is not a prerequisite for correctness or for the row's two-card status. If a
row's current mode is graph-backed and the first split implementation cannot
capture a per-stage graph, the row is measured and labelled graph-off; it is
not presented as the graph-on mode. The same rule applies to any row-specific
fast path that cannot cross the split. Every such difference goes in the row's
GPU-mode cell, and the page does not hide it behind the word "two-card."

### Correctness gates

Before any row is written:

- Build warning-free for every target; `scripts/check_headers.sh`.
- Each checkpoint answers the factual gate on the two-card path, with the
  two-card gate failing if only one card was used.
- The existing logits probe and a >=45-token prompt are finite and preserve
  top-1/top-5. A one-card versus two-card comparison on the same prompt must
  preserve token ids/top-5; any logit drift must be within the path's existing
  tolerance and explained.
- Greedy token output is unchanged from the single-card path on the gate prompt.
- Rows using speculation exercise an accepted and a rejected proposal so both
  stage caches are proven to roll back together.
- The unit suite, the Qwen4/Muse existing parity gates, and the two-card
  placement audit pass.
- Qwen4 and Muse are re-gated under their existing two-card modes, not under
  the new pipeline.

The full text gate and the benchmark runs are serial. No second GPU process may
be running while a row is measured, per the repository protocol.

## Measurement and page update

After all support is in place, rerun all 20 rows with the canonical protocol:
one warmup pair, three measured alternating pairs, both engines on both cards,
same checkpoint and row environment, spread reported. The page's introduction
changes from "only Qwen4 uses two cards" to the new contract. Baseline engine
labels lose `(card 0)`. The row-mode cells state two-card layer split (and any
graph/spec difference) explicitly. The README's row summary is updated too.

The former one-card numbers in this file are replaced, not silently compared
with the new two-card numbers. Small models may be slower than their former
single-card rows; that is the consequence of the protocol the user required and
belongs in the evidence ledger and the page method, not in an unmentioned
comparison. The single-card numbers remain on the 2080 Ti one-card page. Bold
still marks the faster engine per metric on the new rows.

The page is not republished row-by-row with a mixture of one-card and two-card
results. A full two-card pass updates all rows together.

## Phases

1. **Contract and harness.** Make `twocard_bench_all.sh` cover all 20 rows,
   remove the card-0 restriction, set the two-card environment, add the placement
   audit, fix ExLlamaV3's all-device timing, and add the two-card text gate.
   This phase can run a baseline two-card check before TinyCoder support lands.
2. **Generic GPUModel stages.** This covers 11 rows and is the critical path.
3. **Resident stages.** Gemma4 (1), Deepseek2 (2), Dory2 (1).
4. **Inkling.** One row; the looped 48-slot graph is the hardest adapter.
5. **Existing two-card rows.** Fill Muse and rerun the three Qwen4 rows under
   the new contract.
6. **Full run and page update.** All 20 rows, all gates, one publish.

No phase publishes a partial page.

## What is left to the builder

- Exact split boundary for each checkpoint after measuring resident bytes; the
  builder should record the chosen boundary and keep it deterministic.
- Per-engine range hook shapes, especially Gemma4's per-layer embedding slice,
  Deepseek2's latent cache indexing, Dory2's loop handoff, and Inkling's
  looped K/V slots.
- Whether per-stage graph capture is practical per engine; if not, the row must
  state graph off and the page must still have a fair two-card comparison.
- The precise ExLlamaV3 1.6.6 explicit-split values and its per-device placement
  report for the audit.
- Which existing rows currently depend on a fast path that the split cannot
  preserve; each one needs an explicit row-mode decision, not an implicit
  fallback.
- The exact two-card gate filters for the existing `scripts/text_gate.sh` rows.
