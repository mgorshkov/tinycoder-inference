# Two-card benchmark contract — Plan 1 evidence

Date: 2027-01-02 (Europe/Moscow)
Branch: `all-models-two-card-bench` (local, not pushed)
Tree: `448c6a9 bench: gate Qwen4 and Muse two-card paths`

Plan 1 of 5 is complete. The two-card audit/refusal contract now covers the Qwen4
and Muse rows and both baseline families. Only these four rows pass the two-card
audit today:

- `qwen4-35b` (default layer split)
- `qwen4-35b-legacy` (legacy expert split)
- `qwen4-35b-combined` (layer + expert combined split)
- `muse-glimmer`

The other 16 rows intentionally fail the two-card audit until Plans 2-4 add
generic/resident/Inkling TinyCoder two-card support. See "Plan 1 boundary" below.
The published `benchmarks/gpu/BENCHMARKS-2X-2080TI-NVLINK.md` page was not
edited. All runs below are audit/contract smokes; the warmup-only throughput
values they print are not published results.

## Clean warning build and header check

```bash
rm -rf /tmp/warn-build-twocard
cmake -B /tmp/warn-build-twocard -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/warn-build-twocard -j 20 > /tmp/warn-build-twocard.log 2>&1 || { echo BUILD FAILED; exit 1; }
grep -nE 'warning:|warning #' /tmp/warn-build-twocard.log || echo 'no warnings'
./scripts/check_headers.sh
```

Result: exit 0. The build completed with 270 log lines and the warning grep
found no match (`no warnings`). The header check printed:

```text
all 315 source files carry the canonical header
```

## Two-card smoke test

The `build-release` binary from 09:21 predated Task 2's core changes, so the
target was relinked from the current tree before the run (exit 0, no warnings):

```bash
cmake --build build-release --target two_card_smoke -j 20
```

Run:

```bash
./build-release/unit_tests/two_card_smoke
```

Result: exit 0.

```text
fresh thread: g_stream=null upload=refused (GPU upload on a thread with no CUDA stream: call cudaSetDevice() then ensureThreadCuda())
device 0: stream=0x7247809da590 handle=0x724780bbdb30 ok
device 1: stream=0x724760d220a0 handle=0x724760ef36b0 ok
two-card smoke: OK
```

Both devices initialised on their own stream/cuBLAS handle, completed the 1 MiB
round-trip, and the fresh-thread refusal was reported and passed.

## Short two-card harness smoke (warmup only)

```bash
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh qwen4
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh muse
```

Both commands exited 0. Logs: `/tmp/task7_qwen4.log` and `/tmp/task7_muse.log`;
per-row logs under `/tmp/twocard_bench/`. `PAIRS=0` means one unrecorded warmup
pair per row; no measured/published numbers were produced or replaced.

### Qwen4

The `qwen4` filter ran all three Qwen4 modes. Every TinyCoder and llama.cpp
process in the warmup pair passed its audit:

```text
== default warm: TinyCoder
twocard audit: kind=tinycoder result=PASS (completed two-card forward)
== default warm: llama.cpp
twocard audit: kind=llama result=PASS (layers: CUDA0=22, CUDA1=20)
== legacy warm: TinyCoder
twocard audit: kind=tinycoder result=PASS (completed two-card forward)
== legacy warm: llama.cpp
twocard audit: kind=llama result=PASS (layers: CUDA0=22, CUDA1=20)
== combined warm: TinyCoder
twocard audit: kind=tinycoder result=PASS (completed two-card forward)
== combined warm: llama.cpp
twocard audit: kind=llama result=PASS (layers: CUDA0=22, CUDA1=20)
```

Each TinyCoder process carried `[qwen4] two-card forward complete: 2 cards`.
All six processes reported `rc=0`.

### Muse

```text
== muse-glimmer pair 0/0: TinyCoder
twocard audit: kind=tinycoder result=PASS (completed two-card forward)
[musegpu] two-card forward complete: card 0 layers [0,26), card 1 layers [26,52)
   tc rc=0 pp512=879.0 tg128=70.65
== muse-glimmer pair 0/0: llama
twocard audit: kind=llama result=PASS (layers: CUDA0=27, CUDA1=26)
   base rc=0 pp512=850.82 tg128=32.04
```

Both processes reported `rc=0`. The printed throughput is an unrecorded warmup
value, not a published number.

## Plan 1 boundary

The runner refuses to record a timing row unless every TinyCoder and baseline
process proves both cards. The baseline side is already two-card for every row
(llama.cpp `-v -sm layer`, Prism/Inkling forks, ExLlamaV3 explicit split). What
is missing for the remaining 16 rows is the TinyCoder side: the generic
`GPUModel`, Gemma4 and Deepseek2 resident engines, the Dory2 resident engine and
the Inkling graph path still size one device. Their rows therefore fail the
`--kind tinycoder` audit by design until Plans 2-4 add the two-card paths.

The 16 remaining rows, by family:

- Generic `GPUModel` (11): `qwen25-1.5b-q2k`, `qwen25-1.5b-iq3xxs`,
  `qwen35-4b`, `qwen25-7b-iq2s`, `qwen25-7b-iq3xxs`, `bonsai-pq2`,
  `bonsai-ptq1`, `ornith-9b`, `ornith-35b`, `qwen38-exl3`,
  `nemotron-cascade-14b`
- Gemma4 resident (1): `nemotron-e4b`
- Deepseek2 resident (2): `gigachat-q6k`, `gigachat-q4km`
- Dory2 resident (1): `dory2-4b` (the resident Dory2 engine has no two-card
  path until Plan 3)
- Inkling full-device graph (1): `inkling-iq2`

Dory2 and the other 15 rows stay in the 20-row inventory and are expected to
fail the audit; they must not be removed, and no timing row may be published for
them from the two-card runner until the later plans land.
