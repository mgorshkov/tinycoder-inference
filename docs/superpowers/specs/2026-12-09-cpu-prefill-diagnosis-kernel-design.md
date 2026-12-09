# CPU prefill: in-model diagnosis, then an integer-accumulate inner loop

## Intent

Nemotron prefill is 400 ms against llama.cpp's 134 ms (2.9x), GigaChat 420 against
269 (1.6x). Decode is already ahead. The gap is fully accounted for by stage
profiles: Q4_K GEMMs ~2.2x, Q6_K `ffn_down` ~5.3x, LM head 2.2x, per-layer glue
~3x. The kernel family that is supposed to close it (llama's 8x8 byte-interleaved
integer gemm) was transcribed exactly (maxAbs 2.7e-8) and measured **+22% faster
cold but 28% slower in-model**, and that inversion has never been explained. Until
it is, rewriting the kernel again would be the fourth attempt against the same
unknown.

## Goals

1. Explain the cold/in-model inversion with per-call evidence (phase A).
2. If explained, land an integer-accumulate Q4_K inner loop that beats the current
   tile in-model and on the cold harness (phase B).

## Non-goals

- Decode (already ahead: 21.6 vs 18.04, 14.0 vs 12.89).
- GigaChat `vb`/grouped-kernel work, PLE batching, QKV fusion, LM-head prefetch
  (option C; separate request).
- Rewriting the thread pool or the mul_mat scheduling layer (measured neutral or
  worse, see the design doc in `docs/specs/2026-12-08-cpu-gigachat-nemotron-avx2.md`).

## Anti-goals

- A change that is faster on the cold harness but slower in-model, or vice versa,
  without the phase-A instrumentation explaining why.
- Any row in `benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md` getting slower.
- Keeping dead code or env-gated experimental paths after the decision.

## Constraints

- CPU only, AVX2/FMA, 36 threads, `TINYCODER_GPU=0 TINYCODER_NUMA=off`.
- The gates are unchanged and must pass: `cpu_batch_parity` (ALL PASS),
  `tinycoder_test` (120/120), both text gates, warning-free fresh build,
  `check_headers.sh`, `check_commit_msg.sh`.
- One-line commit message, amended while unreleased.

## Approaches considered

- **A. In-model diagnosis first.** Add env-gated per-call timers around the tile
  and x8 calls in `matMulVecFusedGateUp_Batch`, logging both on the same layer and
  forward. Cheap, no behavior change by default, and it is the only way to know
  whether phase B can pay.
- **B. Rewrite the Q4_K/Q6_K inner loop to integer accumulation** (scales as int16
  `madd`, min via one-lane subtraction, one `int32 -> float` conversion per
  256-block), judged by `cpu_gemm_cold_bench` and the in-model gate/up stage.
- **C. Glue reduction** (PLE, QKV fusion, LM head, vb row reuse). Smaller ceiling,
  disjoint from the kernel question; deferred.

**Chosen: A then B**, because B's ceiling is the only one that can move a 2.2x
GEMM deficit, but the x8 inversion says a cold-harness win is not sufficient
evidence to ship it.

## Design

### Phase A - diagnosis of the cold/in-model inversion

The tree has no in-model x8 path today: the wiring and its ~1.5 GB repacked
copies were reverted. Phase A therefore re-lands that infrastructure **as
throwaway, env-gated diagnostics** (`TINYCODER_GATEUP_X8=1`), because the extra
copies are themselves one of the suspects and cannot be studied without them.

Three arms, each a separate process run, alternating (A,B,C,C,B,A) to cancel
drift, 3 runs per arm:

- **A: tile** (committed default, no repacked copies).
- **B: x8** (repacked copies, x8 kernel).
- **C: tile + dummy 1.5 GB allocation** (tile kernel, plus a resident buffer the
  size of the copies, never read). This is the control that separates
  page-layout/memory-pressure effects from kernel effects.

Instrumentation: under `TINYCODER_GATEUP_X8_DIAG=1`, log per call (layer, forward,
kernel) the wall ms of the gate and up calls to stderr (no `ScopedProfile`, whose
mutex would perturb), plus a one-time pointer-registration check so a silent
fallback cannot masquerade as an x8 run.

"Explained" means: the stage times are stable across the 3 runs, the same
difference reproduces in both orderings, and the C arm attributes it to memory
pressure (B slower than A **and** C slower than A by a similar amount) or rules
that out (C ~ A, B slower -> kernel/dispatch). If the inversion does **not**
reproduce at this commit (A ~ B), that is a valid result: B is closed with that
record, and no kernel rewrite is attempted on the strength of the cold numbers
alone.

### Phase B - integer-accumulate inner loop (conditional on A)

Not the falsified variant: the record's 159-vs-154 GMAC/s experiment applied
int16 sub-block scaling inside the existing per-sub-block float schedule. The
untested combination is **int32 accumulation across all eight sub-blocks of a
256-block**, scale applied as int16 `madd`, min subtracted once in one lane, and a
single `int32 -> float` conversion per 256-block, inside the existing tile
structure (no new layout, no extra memory). The committed kernel currently does
`cvt`+`mul` per sub-block (`SIMDMatMulVecAVX2BatchK.cpp:257-271`), so this changes
the conversion schedule only.

A/B rules, replacing the earlier literal threshold (which a tile run can already
meet):

- Cold: `cpu_gemm_cold_bench` gate must beat x8's **293 GMAC/s** (median of 5,
  same build), because x8 is the current best cold kernel.
- In-model: the new kernel's `matMulVecFusedGateUp_Batch` must be **>= 5% faster
  than the tile measured in the same window**, alternating 3 runs each, medians;
  the tag is a whole-run accumulator and the box drifts ~25%, so an absolute
  number is not falsifiable.
- If either misses, revert and record it.

## Success criteria

- Phase A: a written explanation of the inversion with per-call numbers.
- Phase B: gate/up in-model faster than 191.8 ms with the gate green, cold harness
  >= 320 GMAC/s, parity/suite/text gates/warning-free build all green, and no
  benchmark row slower.

## Risks and rollback

- The inversion may be explained by something phase B cannot fix (page layout of
  the extra copies, L3 behaviour); then B is closed and the result is documented.
- Every experimental path is env-gated and reverted if it misses; nothing ships
  without the gates.

## What is left to the builder

- Exact instrumentation format and whether to use `ScopedProfile` tags or stderr
  lines (`ScopedProfile` has a mutex and may perturb; stderr with `TINYCODER_*=1`
  is acceptable for a diagnostic build).
- Whether phase B extends to Q6_K `ffn_down` in the same change or as a follow-up,
  based on phase A's evidence.
- File placement/CMake wiring for the new kernel.

## Builder check resolutions

The reviewer raised five points; all are settled here as calls, none left open:

1. **"B is already falsified."** Not the same change: 159-vs-154 was int16 scaling
   inside the per-sub-block float schedule; B accumulates int32 across the whole
   256-block with one conversion. Paragraph above states the difference, and the
   targets now require beating x8 cold and the same-window tile in-model.
2. **"Which x8 result is the inversion, and what if it does not reproduce?"** The
   record has 266/272 ms stage losses but also a neutral whole-model A/B. Both
   orderings and a 3-run protocol are required; A ~ B is an acceptable outcome
   and closes B.
3. **"The x8 path is not in the tree."** Yes; re-landing it env-gated as throwaway
   diagnostics is part of phase A, with the dummy-allocation control so the
   copies' own effect is measured rather than assumed.
4. **"Same-forward timing is cache-confounded."** Arms run in separate processes,
   alternating both orderings; same-forward logging is only used to count calls,
   not to compare kernels.
5. **"191.8 ms is not falsifiable."** Replaced by ">= 5% faster than the tile in
   the same window, medians of 3 alternating runs", with 191.8 kept only as a
   sanity reference.

## Phase A result (measured)

Six arms, alternating A B C C B A, 3 times, Nemotron prefill, 84 gate+up calls per
run (sum of gate_ms + up_ms):

| arm | runs (ms) | median |
|---|---|---|
| A tile | 191.6, 192.2, 199.4, 197.9, 191.5, 191.6 | **191.9** |
| B x8 | 252.5, 238.0, 253.8, 254.9, 273.6, 272.5 | **254** |
| C tile + 1.24 GB dummy | 190.7, 191.7, 189.6, 188.7, 189.0, 189.3 | **189.8** |

The inversion reproduces (B is 32% slower than A), and **C is not slower than A**,
so the 1.24 GB of repacked copies and their page-layout effect are ruled out as the
cause. The per-call numbers explain the rest: in-model the tile is
1.14 ms per matrix (368 GMAC/s) while the cold harness reports 1.79 ms
(239 GMAC/s); x8 is 1.43 ms cold and 1.51 ms in-model. So the cold harness is
pessimistic for the tile, and x8's cold advantage does not exist in-model — the
in-model ranking is the only one that counts.

Phase B therefore proceeds, with the in-model same-window A/B as the gate: the new
kernel must be >= 5% faster than the tile's 191.9 ms medians, and >= 293 GMAC/s on
the cold harness.

## Phase B result: rejected

The integer-accumulate kernel was implemented and gated. Parity passed at 1e-7
(`Q4Kint` arm). Both acceptance gates failed:

| gate | result |
|---|---|
| cold `cpu_gemm_cold_bench` gate (need >= 293) | **216.6 GMAC/s** (tile 241.7, x8 294.5) |
| in-model same-window A/B (need >= 5% faster than tile) | tile median **190.9 ms**, int median **210.8 ms** (10% slower) |

Per the plan, the kernel was reverted (new file, declaration, parity arm, cold-bench
arm, in-model route), and the throwaway x8 diagnostics were removed with it. The
result says the conversion schedule is not the lever: unpacking a row to int8 with
an int16-scale `madd` path costs more than the per-sub-block float schedule it
replaces, on both the cold and in-model measurements.

The phase A conclusion stands and is the durable finding: the cold harness is
pessimistic for the tile (239 cold vs 368 GMAC/s in-model), the repacked copies'
footprint is not the cause of the in-model loss, and the in-model ranking is the
only one that counts.
