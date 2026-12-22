# Qwen4 spec default, aligned benchmark, and device-graph program

Date: 2026-12-23. Status: approved by the user's "do 1, 2, 3" instruction.
Branch: `qwen4-compact-moe` (local, no push). This supplements the
[2026-12-20 device-graph design](2026-12-20-qwen4-llama-device-graph-design.md)
and the [2026-12-23 gap diagnosis](../../.superpowers/sdd/2026-12-23-qwen4-benchmark-gap/progress.md).

## Current state

- The Qwen4 token decode already has a per-card CUDA-graph replay
  (`TINYCODER_QWEN4_GRAPH`, on by default when the device front is active and
  the expert-split/diagnostic paths are off). The graph design itself marks the
  speculative-decode path as outside its verified behavior because the host GDN
  snapshot can be stale relative to a graph-decoded token.
- The canonical 29.07 tok/s decode is the speculative-decoding default
  (`speculativeDefaultEnabled()` includes `ARCH_QWEN4EXP`). With
  `TINYCODER_SPEC=0` the same tree measures 46.95 tok/s and the text gate
  passes.
- The batch prompt prefill is still host-scheduled per layer: device router
  output is downloaded, a host CSR is built, bounds are uploaded, small expert
  groups use the exact Q8_K path, the shared expert is added on the host, and
  the PLE tail/conv is host work. The warm profile is front 242 ms, route
  222 ms, routed-expert 348 ms, shared expert 108 ms, combine 24 ms (944 ms);
  llama's whole 512-token prefill is ~211 ms.
- The published comparison is not the same workload: llama-bench uses
  random full-vocab prompt and decode tokens with no timed sampling;
  TinyCoder uses a fixed low-range prompt, greedy argmax, and speculative
  decoding. The published llama row is build `79513e8f`; the installed
  binary is `de66854b` and measures pp512 2427.32 / tg128 90.86.
- Pending from the previous plan: the `ssm_beta_alpha` prompt pad (default
  prefill 410.4 -> 441.8), the route-split audit (host CSR 12.5 ms of the
  222 ms route; no device CSR), and the mixed T1 rows (legacy prefill
  411.5 -> 400.4, default decode 29.20 -> 29.07). The page is not updated.

## Decisions

### 1. Qwen4 speculation is disabled

Remove `ARCH_QWEN4EXP` from `Model::speculativeDefaultEnabled()` and from
`Model::speculativeSupported()`. The explicit Qwen4 speculative path fails the
existing greedy parity test (`ModelTest.SpeculativeGenerateGreedyParity`) even
with the token CUDA graph disabled: the spec sequence diverges from plain
greedy after six tokens. It is therefore not safe to offer even as a
code-prompt opt-in. Qwen4 speculation stays disabled until its hybrid-state
snapshot/rollback is fixed and the parity test passes with an explicit opt-in.

The default no-spec decode uses the verified token CUDA graph. The graph guard
(`tokenGraphAllowed` also requires that no speculation was requested through
`TINYCODER_SPEC`/`TINYCODER_SPEC_DRAFTER=mtp`) is kept so a future re-enabled
spec path cannot capture the graph before the snapshot is fixed.

The default row's decode is expected to move 29.07 -> ~46.95 tok/s. The explicit
`TINYCODER_SPEC=1` and MTP environment requests are ignored for Qwen4; the code
prompt speculative feature is unavailable until the parity test passes.

### 2. Qwen4 rows use an aligned paired benchmark

For the Qwen4 rows, both engines must process the same 512 prompt token ids,
perform the same greedy sampling inside the timed decode, have no speculation,
and use the same installed llama.cpp build. `llama-bench` cannot take token ids
and does not sample, so a small llama.cpp C-API runner does the paired
baseline. The TinyCoder bench gains `--prompt-ids` and `--dump-prompt`; a new
pair script writes the prompt once, alternates the two engines (one warmup and
three measured pairs), and records the llama build hash. Other benchmark rows
keep their existing llama-bench method.

The measured paired rows (1024-token context) are: TinyCoder default
440.7/46.77, paired llama 2368.1/84.27; legacy TinyCoder 403.8/21.90, paired
llama 2365.9/84.40.  The paired llama `pp512`/`tg128` is the aligned baseline;
the old llama-bench 2427.32/90.86 and the page's 2321.5/91.0 remain recorded
references, not the target for these rows.  The two engines' greedy
continuations diverge at the first token on the fixed random prompt (TinyCoder
266 vs llama 483); the prompt, context and timed sampling are identical, but
the random prompt's top-1 is engine-numeric-sensitive.  The text gate remains
the correctness gate.

### 3. Finish the Qwen4 device-graph path

The token decode graph is already implemented. The remaining #2 work is the
prompt/batch path:

1. Device-resident batch routing: keep router ids/weights and expert indices on
   the device, build the group bounds/tail lists on the device, and run the
   grouped and exact MoE without the per-layer host CSR/upload/sync.
2. Fuse/keep on device the shared expert, combine and PLE tail/conv.
3. Capture the prompt batch as a device graph.

This is a separate plan; it depends on the aligned benchmark from decision 2.
The user's item 2 also lists the decode graph; that part exists and is made the
verified default by item 1.

## Non-goals

- No change to single-card 2080 Ti or 3090 rows, except that the #1
  speculative-correctness fix applies to every Qwen4 path; the published
  single-card/3090 Qwen4 decode rows are invalidated and need remeasurement.
- No 3+ card scope.
- No change to llama-bench for the non-Qwen4 rows.
- No Qwen4 speculation re-enable in the #1/#3 plan; the hybrid-state snapshot
  fix is a separate lever. The explicit `TINYCODER_SPEC=1`/MTP requests are
  disabled for Qwen4, not merely defaulted off.

## Gates

Every change: Qwen4 text gates (default and legacy), `scripts/qwen4_two_card_parity.sh`,
the int8 shape probe and parity, the CPU suite, a warning-free clean Release
build, and the canonical/paired measurements on the two-card box. No published
row may get slower without the benchmark file being updated with the new number
and the reason. One-line commit message, amended to the branch's single commit,
no push.
