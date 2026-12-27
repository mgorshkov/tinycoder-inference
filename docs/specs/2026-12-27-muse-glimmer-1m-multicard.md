# Muse-Glimmer 1M context and multi-card split

Status: implemented on `muse-glimmer-support` (DFlash-2 split/1M, 26/26 target split, f16 per-layer 1M grant); the vision encoder and the 1.1.0 version bump are separate. The user selected approach A (split the target layers across
both cards) and answered the policy questions: auto context stays 2048; the
split is opt-in through a >2048 request or `TINYCODER_GPUS=2`; the current 49/52
fp16 Q+gate twin layers are pinned across the split; the local window is 2048
including the query; the >2048 reference is llama.cpp on Muse plus
chunked-vs-token self-consistency. This is the second project of the 1.1.0
scope; the vision encoder and the version bump follow it. The DFlash-2 project
is already implemented and measured (its target-feature ring remains 2048).

## Intent

The Muse-Glimmer target is limited to a 2048-token context today, and it runs on
one 22 GB RTX 2080 Ti while the second card is reserved for the DFlash-2
drafter. The 1.1.0 scope asks for up to 1M context as the two 22 GB cards allow,
and for splitting the target across the cards. This project removes the 2048 cap
with the architecture's actual window pattern, adds an F16 KV store for the
global 1M context, and splits the target's 52 layers across both cards while
keeping DFlash-2 correct. The vision encoder and the 1.1.0 version bump are not
part of this project.

## Goals

- Run the Muse target with a granted context up to 1M (and less when the cards
  cannot hold it), with the window reported by the existing
  `context window:`/`setContextLength()` mechanism.
- Keep the Muse local blocks on their 2048 sliding window and let the global
  NoPE blocks attend to the full granted context. The current 2048 cap exists
  because the GPU attention is full-causal and the local blocks would otherwise
  attend beyond their window.
- Store the 1M global K/V in F16 and the local K/V in a 2048 ring. The current
  Muse K/V is F32; F32 cannot fit a 1M global context on the pair.
- Split the target's 52 layers and K/V across both cards while keeping the
  DFlash-2 path correct: the target-feature taps at layers 2,14,26,38,50, the
  committed-only 2048 target-feature ring, and the DFlash verification path.
- Keep the GPU-only text gate green on both target folders and the DFlash-active
  check, with the target 1M behavior covered by new tests. Keep the published
  Muse rows and the honest DFlash-2 row intact.

## Non-goals

- The vision encoder, image/video input, and the multimodal path (next project).
- The CMake version bump to 1.1.0 (last).
- The DFlash-2 speed regression (its performance work is separate; this project
  must not silently make the base target slower or break the DFlash gate).
- A 1M context with F32 K/V, a CPU 1M target, the Muse int8 K/V, a target
  streaming-from-host design, or a DFlash target-feature ring larger than the
  current 2048 positions.
- A different Muse model or architecture; this is the Muse-Glimmer 30B target.

## Constraints and memory budget

The target is ~20 GB resident (including the 49/52 fp16 Q+gate twins), the
DFlash-2 engine is ~3 GB (the 1.8 GB drafter plus target copies and selector
tables), and the 1M global K/V is ~13.7 GB. The GPU Muse K/V store is already
F16 (MuseGpu.cu); the current planner charges and reports F32. The 39 local
blocks' 2048 ring is only ~78 MiB at F16. The target pair is two 22 GB cards
(~44 GB usable):

| item | size |
|---|---|
| target weights + fp16 twins | ~20 GB |
| DFlash-2 on one card | ~3 GB |
| 1M global K/V, F16 | ~13.7 GB |
| local 2048 K/V ring | ~78 MiB |
| total | ~36.9 GB of ~44 GB |

The GPU store is F16; the planner's F32 charge would put ~27.4 GB on the global
layers and cannot be granted at 1M, so the planner must charge and report the
per-layer windows at the existing F16 store (no new F16 store is required).
The generic CPU fallback's lazy host K/V stays F32 and is not the 1M path. The
7 GB headroom is for scratch, the target head, the target-feature taps and
allocator fragmentation. The design must state the actually granted
context when the requested 1M does not fit, and must not fail the load because
the user asked for more than the pair can hold.

The two cards peer over the 2080 Ti NVLink (NV2). The target is split by layers;
the DFlash-2 engine stays self-contained on card 1. The target's 39 local
blocks use RoPE and the 2048 window; the 13 global blocks use NoPE and full
causal attention. The target-feature taps the DFlash consumes are layer-input
residuals at layers 2,14,26,38,50; those layers must keep their captures and
row order after the split.

## Resolved policy decisions

- **Auto context stays 2048.** The published base rows and default memory
  behaviour do not change. 1M is opt-in through `setContextLength()` /
  `max_seq_len` (and the existing engine/server context surface); the base row
  remains the 2048 one-card row.
- **The split is opt-in.** It activates on a >2048 context request or
  `TINYCODER_GPUS=2`, not merely because two peer cards exist. The published
  base rows remain one-card; the DFlash row stays as documented. `TINYCODER_GPUS`
  follows the existing qwen4 convention.
- **Pin the 49/52 fp16 Q+gate twins.** The same layers stay fp16 on their new
  cards and are charged in the context grant, so split prefill numerics match
  the single-card target. There is no Muse logits tolerance for the first
  chunk; the token/text gates and the long-context reference are the evidence.
- **Local window is 2048 including the query.** The mask is `[pos-2047, pos]`,
  the logical ring is 2048 entries, and prefill stages the chunk so its first
  rows still see their exact window (physical staging may be
  window + chunk - 1 while the mask remains 2048).
- **>2048 reference/gate.** Compare against llama.cpp on the Muse target at the
  same context where it supports that window, and add chunked-vs-token
  self-consistency for the local/global paths. The existing token/text gate
  remains the end-to-end check.

## Approaches

The user selected A. Considered:

- **A. Split the target layers across both cards (selected).** The target's 52
  layers and K/V are split so the target, DFlash and 1M K/V fit. The target's
  feature taps cross the card boundary as needed; the DFlash keeps its 2048
  ring and its own card placement decision is revisited within the split.
  Most work, but it is the general multi-card split the scope asks for and it
  leaves the most headroom.
- **B. Target on card 0, 1M global K/V on card 1, keep DFlash on card 1.** Less
  target rework, but every global layer's attention reads the 1M K/V across the
  peer link and the target's local K/V stays on card 0. The user chose the
  general layer split instead.
- **C. Keep target and DFlash as-is; stream the 1M K/V from host or use a lower
  precision.** Least rework, but global attention streams K/V over PCIe/host and
  decode throughput would be much lower. Rejected as the primary design; a
  later fallback is allowed only if A cannot hold the target.

## Design

### 1. 1M attention and K/V

- Remove the hard 2048 cap in `ModelLoad` for Muse and plan the context from the
  actual local/global window pattern: each local block allocates a 2048-entry
  K/V ring (its sliding window), each global block allocates up to the granted
  context. `planContext` must charge the global K/V at F16 and the local rings at
  2048, not all layers at the full context.
- The GPU Muse K/V store is already F16; make `planContext` charge and report
  the per-layer windows at that store (global up to the grant, local 2048).
  The context report must name F16 and the granted window. The existing
  `contextLength` request and the environment/API paths keep their semantics.
  The generic CPU fallback's lazy F32 host K/V is unchanged and is not the 1M
  path.
- Add a Muse sliding-window attention path for local blocks. The existing Muse
  cap comment defines the 2048 window including the query, so the local block
  attends `[pos - 2047, pos]` with a 2048-entry ring; keys older than
  `pos - 2047` are masked. The global blocks attend to the full context.
  Prefill and decode must agree; the local ring must wrap and overwrite old
  entries, and a full-context global read must remain exact. A prefill chunk
  stores more than one row before attending: the ring/attention order must be
  specified so the chunk's first rows still see their exact 2048-window keys
  (the physical ring may be window + chunk - 1 while the mask remains 2048).
- The target's `ModelLoad` cap, `slidingWindowPattern`, `museRopeForLayer`
  local/global decision, and the GPU attention must agree. The 2048 local window
  is the same number the DFlash target-feature ring already uses; do not confuse
  the target's local ring with the DFlash's 2048 ring.

### 2. Multi-card target split

- Split the target's 52 layers across the two cards by layer ranges, keeping the
  embedding/head and the layer geometry intact. The split must fit the target,
  DFlash and 1M K/V with the table's budget; the exact split point is a builder
  call based on measured memory and balance, recorded in the implementation
  notes.
- The target layers execute in order, with the hidden activation crossing the
  peer link at the split boundary. Layer-input target-feature taps at 2,14,26,
  38,50 are captured wherever the layer lives and delivered to the DFlash target
  feature encoder in layer order. The tap stage remains lazy and does not change
  the non-DFlash target path.
- The target's 1M local/global K/V can span the split; the attention must read
  the K/V for the layer's own card or across the peer link. The split must not
  change the target's logits, the greedy/sampled outputs, or the text-gate
  answers relative to the single-card target at the same context.
- The DFlash-2 engine's placement is revisited only as required by the split.
  Its 2048 target-feature ring, committed-only ingestion, target-head top-k and
  exact speculative acceptance remain unchanged. The DFlash must still pass its
  greedy, sampled, K=15 and active-gate checks; the base Muse row must remain
  reproducible with `TINYCODER_SPEC_DRAFTER=ngram`.

### 3. Context planning and fallback

- Auto/unset stays 2048 (the published rows). An explicit >2048 request enters
  the 1M path; the granted window is the smallest of the request, the
  architecture limit and what the two cards can hold with the target, DFlash
  and scratch at the existing F16 K/V. The plan must print/report the limiting
  resource as the existing context planner does. A request for 1M that does not
  fit grants a smaller window; it does not refuse the load.
- The layer split activates only on a >2048 request or `TINYCODER_GPUS=2`; the
  default one-card base paths remain. The existing one-card and no-DFlash paths
  remain valid and the published rows are unchanged.

## Verification

1. Target logits and greedy parity: single-card target up to 2048 versus the
   split target at the same context must match (the pinned twins make the first
   chunk numerically equal); the split target above 2048 must match llama.cpp on
   the Muse target at the same context where it supports that window, plus
   chunked-vs-token self-consistency for the local/global paths.
2. Window semantics: a local block must not attend beyond 2048; a global block
   must attend the full granted context. Test a prompt longer than 2048, a ring
   wrap, and the boundary (the window includes the query); compare the sliding
   path against a reference on a small synthetic case.
3. Multi-card split: the target's layers and K/V execute across the cards; the
   target logits, DFlash target-feature taps, and the greedy/sampled answers are
   unchanged from the single-card target at a context that fits both. The split
   must be deterministic.
4. Context grant: request 1M and a value below 1M; report the granted window and
   the F16 K/V; a 1M request that cannot fit grants less without a load failure.
5. Same gates as the DFlash project: clean warning-free Release build, header
   check, Release suite, DFlash tests, the Muse text gate on both target folders
   with the DFlash-active check, the 512-token top-5 and 406-token answer on
   both folders, and `git diff --check`.

## What is left to the builder

- Choose the layer split point and the DFlash placement under the table's
  budget, keeping the pinned 49/52 twin layers; record the measured residency
  and the granted 1M context.
- Implement the local 2048 ring, the global 1M F16 K/V, and the cross-card
  attention; keep the target-feature tap row order and the DFlash ring.
- Add the tests above; do not publish a 1M benchmark until the gate and the
  split parity pass.
- Keep the vision encoder and the 1.1.0 bump out of this project.
