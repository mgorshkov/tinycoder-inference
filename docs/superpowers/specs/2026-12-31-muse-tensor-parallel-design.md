# Muse-Glimmer two-card tensor-parallel prefill design

Date: 2026-12-31. Status: measured; opt-in (TP needs `TINYCODER_SPEC=0`; n-gram/DFlash/all-logits/media stay ordered); the 256-token prefill parity is accepted at the measured reduction-tree allowance (1.408) by user ruling.

## Intent

The C1 chunk pipeline is measured out at 10.8k split prefill: 650.6 tok/s
sequential, 646.7 opt-in pipeline, 649.7 with the double-buffered handshake,
and 649.3/652.9 with the 18/34 balanced split. The profile (R0 175 ms, R1
68 ms, first chunk 355/368 ms, tail 230 ms) and the 16.6 s prefill total say
the two cards are only using their combined compute at chunk boundaries. The
next lever is tensor parallelism: split every layer's projections and
attention heads across both cards and all-reduce the partial hidden, so both
cards execute every layer.

The C2 must be faster than 650.6 tok/s at the 10.8k split, keep the text and
parity gates green, and leave the one-card path unchanged. The C1 per-device
int8 fixup is a prerequisite and stays; the C2 replaces the layer split, not
the C1 pipeline.

## Why it can pay

A two-card all-reduce probe on this box (512x6656 float chunk, peer copy plus
in-place sum) measured **0.399 ms per all-reduce, 13.0 MB per card, ~32.6 GB/s
per direction**. At 52 layers, two all-reduces per layer, and 21 chunks, the
10.8k prefill all-reduce cost is **~0.87 s**. Halving the 16.6 s compute
(~8.3 s) plus 0.87 s is ~9.2 s, a roughly **1.8x** ceiling before attention
KV/head-split overhead and the layer loop. The all-reduce is not the limit at
this batch size.

## Approaches

1. **Column/row tensor parallel (recommended).** Q+gate and FFN gate/up are
   column-parallel (each card computes half the output rows); attention O and
   FFN down are row-parallel (each card computes a partial sum over half the
   input rows); all-reduce the 6656 hidden after the two row-parallel
   projections. Q heads split 16/16, KV heads split 1/1; each card's 16 Q heads
   use its own KV head. The token embedding is replicated; the LM head is split
   by vocabulary rows. Both cards hold half of every layer; the 22 GB card
   fits the weights plus the split KV cache.
2. **Sequence parallel.** Split the tokens across cards; each layer needs the
   other card's K/V for attention and an all-gather/all-to-all of the tokens.
   The prefill batch is 512 tokens, so the communication is per token rather
   than per layer output and the attention needs an extra exchange; more
   complex for less certainty. Not recommended.
3. **Hybrid sequence/attention parallel.** Sequence-parallel attention with a
   tensor-parallel FFN, later if the attention heads are the limiter. Not
   first.

## Design

- **Resident layout.** A tensor-parallel resident per card: every layer's
  weights are split in half. The existing 26/26 layer split is not used in
  this mode. The Q+gate and FFN gate/up hold half the output rows; the
  attention O and FFN down hold half the input columns. The token embedding
  is replicated; the LM head is vocabulary-split. The per-device int8 fixup
  and explicit-Q8 prefill entry points are reused.
- **Layer flow.** For each layer: the two cards run the half GEMMs, the
  attention half-heads, the row-parallel O/down, then the all-reduce of the
  6656 hidden; then the post-attention add and the FFN norm/gate/up/down and
  the second all-reduce. The all-reduce is the peer copy plus the in-place
  sum measured by the probe. Branch readiness is signaled by per-layer events
  and the two peer copies are ordered against each other with cross-stream
  event waits; the two-rank barrier only orders host submissions, so the host
  queues later layers without waiting for the GPU.
- **Attention.** 32 Q heads split 16/16, 2 KV heads split 1/1, head_dim 128.
  Each card's 16 Q heads attend to its 1 KV head (GQA); the local 2,048 ring
  and the global NoPE blocks keep their absolute-layer pattern. The Q/K/V
  projections are half-column GEMMs; the attention output is a half-head
  vector; the O projection is row-parallel into the all-reduce.
- **FFN.** Gate/up 19,968 split 9,984/9,984; down row-parallel over the 9,984.
  The SiLU/gate and the fused quantisers stay per card.
- **Embeddings and head.** The token embedding is replicated (small relative
  to the 30B weights) and the LM head is split by vocabulary rows; the final
  logits gather/reduce at the last stage. DFlash taps and all-logits
  verification stay on the ordered path.
- **Decode.** The decode token path uses the same split weights and per-layer
  all-reduce; the final measurement is 39.92 vs 27.52 tg for the ordered split.

## Correctness

- The all-reduce sum order is deterministic (each card's partial plus the
  peer's partial). The C1 per-device int8 fixup is required for the concurrent
  int8 GEMMs; two cards now run every layer from two host threads that
  synchronize for each all-reduce.
- **Parity gate (call):** tensor parallelism splits the O/FFN-down reduction
  along K, so the float reduction tree differs from one-card execution even
  on the deterministic int8 path. Bitwise equality with the one-card result
  is therefore not an acceptance gate; the 2,600-token tail and the decode keep
  the existing 0.8/top-1 gate, the 256-token prefill's measured 1.408 is the
  user-accepted reduction-tree allowance, the text gates remain, and exactness
  is checked only between two C2 schedules. This keeps the goal's "all
  parity/text gates" satisfied without an impossible gate.
- The DFlash over-chunk parity, speculative all-logits parity, text gates,
  full suite, headers, logits probe, and a clean warning-free build remain
  gates. The split must not change the one-card path.
- **DFlash and all-logits scope (call):** the first C2 phase requires the
  existing ordered path for DFlash target capture and all-logits verification;
  the C2 split head cannot feed DFlash's single-device full (embedding, LM
  head), and all-logits uses the per-thread GEMV scratch. A mode guard keeps
  those on the existing one-card/26-26 path. Supporting them under C2 needs a
  full-head assembly and per-device head scratch; it is follow-on, not the
  first C2 gate.
- **Decode scope (call):** the TP decode path uses the same split weights and
  per-layer all-reduce and is measured faster than the ordered split. The C2
  stays opt-in because the default n-gram drafter and the DFlash/all-logits/media
  requests need the ordered resident; TP runs with `TINYCODER_SPEC=0`.

## Measurement

- 10.8k split prefill with the C2 default versus the C1 650.6 baseline, three
  runs with spread; the all-reduce cost measured in situ; the text gates on
  the same tree/checkpoint. The target is the ~1.8x arithmetic ceiling; the
  acceptance is faster than 650.6 with no decode or one-card regression.
- The per-card stage timings (`TINYCODER_MUSE_PROF`) and a card-utilization
  sample for both cards.

## Risks

- The attention head/KV split and the local/global ring on each card are the
  hardest correctness surface; the existing split-ring probes are the template.
- The all-reduce must be ordered across the layers without a per-all-reduce
  host stall; the first implementation's host event waits became the limiter,
  and the final implementation orders branches and copies with cross-stream
  event waits (0.399 ms standalone at 512 rows).
- The split weights change the resident build and the decode path; the decode
  all-reduce now exists and is measured faster, so the remaining opt-in reasons
  are the n-gram/DFlash/all-logits/media ordered-resident requirements.
- The C1 pipeline's opt-in path stays; the C2 is a separate mode, selected
  explicitly at first, not a silent change to the published one-card row.

## Builder checklist (all landed)

- A two-card all-reduce primitive and its parity test.
- The half-weight resident layout and the layer flow.
- The attention head/KV split and the FFN column/row split.
- The decode all-reduce.
- The parity, text, and 10.8k measurement gates.

## Outcome

The measured opt-in mode (10.8k, 128 generated, 3 reps, 36 threads,
`TINYCODER_SPEC=0`) is 1120.2 +/- 4.1 pp tok/s and 39.92 +/- 0.08 tg tok/s,
against the re-measured ordered 26/26 split's 665.4 +/- 1.3 pp and 27.52 +/- 0.01
tg and the 650.6 reference. The prefill beats the baseline by 1.72x and the
decode also beats the ordered split (1.45x). The mode stays opt-in because the
default n-gram drafter and the DFlash/all-logits/media requests need the ordered
resident and the TP runs with `TINYCODER_SPEC=0`, not because of a decode
regression.

The pre-change stage profile (`TINYCODER_MUSE_PROF=1`, 2048-token prompt) put
`post-attn add` + `post-ffn add` (branch synchronization + all-reduce + post-norm)
at ~51% of TP prefill, while the standalone all-reduce measured 0.399 ms at 512
rows and 0.031 ms at 3 rows. The limiter was the per-layer host rendezvous, not
the peer transfer. `tpAllReduceBranch` now records branch events without
`cudaEventSynchronize`; the two-rank barrier only orders host submissions; and
`allReduceTwoCards` waits on the two branch events and orders the two copies
against each other with cross-stream event waits, then enqueues the same sums in
the same order. The host can queue several layers ahead; the arithmetic order and
the 2,600-token parity (0.8) / 256-token reduction-tree (accepted 1.408) results
are unchanged. The chunk-only rates derived from the same logs are ~1274 vs ~742 tok/s;
the remaining gap to the 2x compute ceiling is the per-layer all-reduce transfer
and replicated attention/norm work. The 48-token tail now runs at the TP decode
rate (39.92 vs 27.52), so the 10.8k prefill no longer depends on a slow tail.

Batching the tail through the prefill path was tried before the GPU-ordered
all-reduce and rejected: TP-only tail batching broke the 2,600-token parity gate
(1.578), symmetric full-tail batching 1.807 and symmetric 8-row batches 2.241, all
against the 0.8 limit; that reduction-order difference is unchanged by the
scheduling fix, so the decode tail stays. Caching the all-reduce copy events on
the peer measured neutral under the old host-synchronized design (TP 690.5 +/-
0.26 vs 690.2 +/- 1.9 pp, 19.52 vs 19.48 tg, baseline 669.3 +/- 2.8 vs 668.2) and
was reverted. Replacing only the copy waits with cross-stream waits while keeping
the branch host waits was also neutral (TP 690.6 +/- 0.20 pp, 19.33 tg, baseline
666.7 +/- 2.18); removing the branch waits is what pays. The media-forward guard
test (the 16x16 image is one 28x28 merged patch, one image token) and the
DFlash-capture guard test exercise the ordered path. Physics check: 1120.2 tok/s
on a 30B model implies 2*30e9*1120.2/1e12 ~ 67.2 TFLOPS across both cards (33.6
per card), below the 2x53.8 TFLOPS fp32-accumulate peak; 39.92 tg moves the
checkpoint at 626.2 GB/s, which the bench's one-card check reports as 102% of 616
GB/s but is 51% of the two-card 2x616 GB/s aggregate. A fresh reviewer of the
GPU-ordered all-reduce found the event, barrier, buffer-lifetime and
reduction-order reasoning correct; the one Important API issue (a `cudaEvent_t`
parameter leaked into the CUDA-free public header) was fixed by passing the
events as `void *`, and the header now compiles standalone.

Task 3 correctness: the 2,600-token tail and the decode entry pass. The decode
all-reduce now reduces `R.dBranch` (the prefill had `R.bBranch`), the chunk env
is re-read, and the hidden test's race was removed. The 256-token prefill's reduction-tree difference is maxAbs 1.408 (top-1 330
vs the one-card's 24, a near-tie); by user ruling the 1.408 is accepted as the
design's reduction-tree allowance, and the test records it (the 2,600 tail and
the Task 4 decode keep the exact 0.8/top-1 gate). Per-layer probes put the seed at the prefill attention/O
reduction order (5e-6 / 1.4e-5), amplified by the FFN; the decode GEMV path is
closer. Task 4's token TP, bridge, guard and text tests pass; `headCallsFor` now
includes the TP bridge, so the C2 prefill reports its one LM head (the 69->1
acceptance). The n-gram default
keeps the TP off (its all-logits verification needs the ordered resident and KV);
the TP runs with `TINYCODER_SPEC=0`. The final gates and the amended C2 commit
message are recorded in the ledger. Switching resident families at a non-zero
position (TP <-> ordered, or a TP fallback) now resets the position and
recomputes the request's tokens, because each resident family has its own K/V
store; the review found the earlier code silently attended over an empty prefix
at the stale position. The review fixes also pin the TP head count (one head
call per prefill) and the DFlash-capture guard, add the no-CUDA stub for
`debugMuseTpChunks`, and split the host launchers out of MuseGpu.cu (now 1,902
lines) into `MuseGpuLaunchers.hpp`.

Root cause of the 256 gate: the split-K/split-N layers change the int8
stream-K fixup's K-partial fold order (the partition depends on `ntx`/`nty`,
the M/N tile counts) and the attention strides (TP 2048/128 vs one-card
4096/256; the QK^T LDB widening was bit-identical, so the attention side is
narrowed to the LDA/PV or the softmax head count). The reporter's acceptance is
met; the 1.408/top-1 near-tie is accepted as the design's reduction-tree
allowance. Closing it to 0.8 would need the shared int8-GEMM K-partition
refactor (or the attention full-stride padding).
