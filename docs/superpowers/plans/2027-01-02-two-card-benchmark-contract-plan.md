# Two-Card Benchmark Contract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every two-card benchmark process prove that both cards executed its work, and wire the existing Qwen4 and Muse two-card rows plus the two-card baselines into that proof. This is plan 1 of 5; generic/resident/Inkling TinyCoder two-card support is in the later plans.

**Architecture:** A small Python audit reads per-process placement records. TinyCoder emits a proof for each two-card engine path, llama.cpp emits its verbose layer map, and ExLlamaV3 reports per-device weight memory. The benchmark and text-gate runners reject any two-card run whose proof is missing or shows only one card. The published page is not changed until all five plans land.

**Tech Stack:** Bash, Python 3 (`unittest`), CUDA, llama.cpp, ExLlamaV3 1.6.6, CMake.

**Spec:** [2027-01-02-all-models-two-card-benchmark-design.md](../specs/2027-01-02-all-models-two-card-benchmark-design.md)

## Global Constraints

- Both engines on every row use both physical cards: `CUDA_VISIBLE_DEVICES=0,1`.
- TinyCoder's two-card mode is explicit: `TINYCODER_GPUS=2`.
- Every warmup and every measured pair is a separate process and must carry its own placement proof. A warmup-only audit is not sufficient.
- For layer split, proof is at least one layer per card. For expert-shard or tensor-parallel modes, proof is a non-empty shard and a recorded forward per card.
- No silent single-card fallback under `TINYCODER_GPUS=2`. The benchmark runner fails the row if proof is absent.
- The one-card engine paths, 11 GB pages, and 3090 rows stay unchanged.
- The published `BENCHMARKS-2X-2080TI-NVLINK.md` page is not modified by this plan.
- The canonical protocol stays: warmup pair, three alternating measured pairs, serial runs, 512 prompt / 128 generation, 36 threads.
- Build the named core target after any `.cu`/C++ change; the build must be warning-free.
- Keep benchmark methods in repository scripts. No `/tmp`-only procedure.
- Commit messages are one line, English, subject only. Do not push. Squash task commits into one feature commit before merge.

## Review Focus

- A measured process that prints a split line from a previous run or falls back to one card must fail, not pass.
- The Qwen4 legacy row has no whole layers on card 1; its audit must accept expert-shard proof while still rejecting a one-card run.
- ExLlamaV3 must synchronise every device it used, or decode timing will omit card-1 work.
- The custom Qwen4 llama runner must be rebuilt when its source changes; a stale binary would silently omit the layer map.
- The two-card text-gate audit must fail when the engine answers correctly on one card, not only when the answer is wrong.

## File Structure

- `scripts/twocard_audit.py` — one parser for per-process placement proof.
- `scripts/tests/test_twocard_audit.py` — fixture tests for pass/fail/one-card cases.
- `src/cpp/core/ModelForwardQwen4.cpp` — emits the Qwen4 forward-complete proof.
- `src/cpp/core/ModelForwardMuse.cpp` — emits the Muse forward-complete proof.
- `scripts/llama_qwen4_pair.cpp` — prints its load-time layer map.
- `scripts/exl3_baseline_bench.py` — two-card ExLlamaV3 load, all-device sync, placement bytes.
- `scripts/qwen4_pair_bench.sh` — both-card environment, stale-runner rebuild, per-pair audit.
- `scripts/twocard_bench_all.sh` — 20-row inventory, both-card environment, per-process audit.
- `scripts/text_gate.sh` — explicit two-card entries and proof check for `2card` labels.
- `scripts/nemotron_cascade_ab.sh` and `MODELS.md` — current Nemotron-Cascade checkpoint path correction (Task 5b).
- `.superpowers/sdd/2027-01-02-two-card-benchmark-contract/progress.md` — plan-1 evidence.

---

### Task 1: Placement audit parser

**Files:**
- Create: `scripts/twocard_audit.py`
- Create: `scripts/tests/test_twocard_audit.py`

**Interfaces:**
- Consumes: a process log on stdin or at `--log FILE`.
- Produces: `twocard_audit.py --kind {llama,tinycoder,exl3} [--log FILE]`; exit 0 only when both cards are proven, 1 when proof is missing/one-card, 2 on usage errors.

- [x] **Step 1: Write the failing tests**

```python
# scripts/tests/test_twocard_audit.py
import subprocess
import sys
import unittest
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[1] / "twocard_audit.py"

def run_audit(kind, text):
    return subprocess.run(
        [sys.executable, str(AUDIT), "--kind", kind],
        input=text, text=True, capture_output=True)

class AuditTest(unittest.TestCase):
    def test_llama_both_cards(self):
        text = ("load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
                "load_tensors: layer  15 assigned to device CUDA1, is_swa = 0\n")
        self.assertEqual(run_audit("llama", text).returncode, 0)

    def test_llama_one_card_fails(self):
        text = "load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
        self.assertNotEqual(run_audit("llama", text).returncode, 0)

    def test_qwen4_forward_complete_passes(self):
        text = "[qwen4] two-card forward complete: 2 cards\n"
        self.assertEqual(run_audit("tinycoder", text).returncode, 0)

    def test_muse_forward_complete_passes(self):
        text = "[musegpu] two-card forward complete: card 0 layers [0,26), card 1 layers [26,52)\n"
        self.assertEqual(run_audit("tinycoder", text).returncode, 0)

    def test_placement_without_completed_forward_fails(self):
        text = ("[qwen4] ep: 2-card split active (card 0 = device 0, cards 1..1 = devices 1..1)\n"
                "[qwen4] token layer split active: 2 cards, card 0 layers [0,22)\n"
                "[musegpu] two-card split active: card 0 layers [0,26), card 1 layers [26,52)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_single_card_fallback_fails(self):
        text = "[qwen4] ep: TINYCODER_GPUS=2 needs 2 devices, found 1; staying single-card\n"
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_success_then_fallback_fails(self):
        text = ("[musegpu] two-card forward complete: card 0 layers [0,26), card 1 layers [26,52)\n"
                "[musegpu] split failed, single-card fallback: test\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_exl3_both_cards(self):
        text = "TWOCARD exl3 device=0 bytes=4000000000\nTWOCARD exl3 device=1 bytes=4000000000\n"
        self.assertEqual(run_audit("exl3", text).returncode, 0)

    def test_exl3_one_card_fails(self):
        text = "TWOCARD exl3 device=0 bytes=4000000000\nTWOCARD exl3 device=1 bytes=0\n"
        self.assertNotEqual(run_audit("exl3", text).returncode, 0)

if __name__ == "__main__":
    unittest.main()
```

- [x] **Step 2: Run the tests and verify they fail because the audit does not exist**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_twocard_audit.py' -v`  
Expected: failure with `No such file or directory` for `scripts/twocard_audit.py`.

- [x] **Step 3: Implement `scripts/twocard_audit.py`**

Use these exact patterns:

```python
LLAMA_LAYER = re.compile(r"load_tensors: layer\s+\d+ assigned to device CUDA(\d+)")
QWEN4_FORWARD = re.compile(r"\[qwen4\] two-card forward complete: ([2-9]\d*) cards")
MUSE_FORWARD = re.compile(r"\[musegpu\] two-card forward complete")
FALLBACK = re.compile(
    r"staying single-card|single-card fallback|fallback to CPU|TP fallback|split build failed")
EXL3 = re.compile(r"TWOCARD exl3 device=(\d+) bytes=(\d+)")
```

`llama` counts matched layers per CUDA index and passes only when devices 0 and 1
each have at least one. `tinycoder` passes only when a QWEN4_FORWARD line for 2+
cards or a MUSE_FORWARD line is present **and** no FALLBACK line is present. A
build-time placement line alone is not evidence that a forward completed on both
cards. `exl3` passes when devices 0 and 1 both report a positive byte count. Read
`--log` when supplied, otherwise stdin. Print one human-readable summary line and
the proof lines; print the reason and exit 1 when the proof is missing. Reject
trailing/degenerate cases such as `0` bytes and a single-card fallback message.

- [x] **Step 4: Run the tests and verify they pass**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_twocard_audit.py' -v`  
Expected: all tests pass.

- [x] **Step 5: Commit**

```bash
git add scripts/twocard_audit.py scripts/tests/test_twocard_audit.py
git commit -m "bench: audit two-card placement per process"
```

---

### Task 2: Emit per-process forward proof from Qwen4 and Muse

**Files:**
- Modify: `src/cpp/core/ModelForwardQwen4.cpp`
- Modify: `src/cpp/core/ModelForwardMuse.cpp`
- Modify: `scripts/llama_qwen4_pair.cpp`

**Interfaces:**
- Produces: Qwen4 writes `[qwen4] two-card forward complete: N cards` after a successful two-card forward, once per process.
- Produces: Muse writes `[musegpu] two-card forward complete: card 0 layers [0,S), card 1 layers [S,N)` after a successful split forward, once per process.
- Produces: the custom llama runner prints its `load_tensors: layer ... assigned to device CUDA...` lines.

- [x] **Step 1: Add the Qwen4 forward-complete line**

In `ModelForwardQwen4.cpp`, log once per process, only after a successful forward
that used the peer path and produced logits. The line covers the default layer
split, the legacy expert split and the combined split. Do not log it from the
peer setup or before the forward can fail. Leave the existing
`[qwen4] ep: ... split active` and `token layer split active` diagnostics in
place.

- [x] **Step 2: Add the Muse forward-complete line**

In `ModelForwardMuse.cpp`, in the successful split-forward branch (the branch
that sets `museGpuRan_ = true` and returns logits), log once per process:
`[musegpu] two-card forward complete: card 0 layers [0,S), card 1 layers [S,N)`.
Use the split and layer count already held by the bridge. Do not use the build
success as a substitute: a later fallback must leave this line absent.

Also make the existing `split failed` / `split build failed` fallback diagnostics
unconditional when `TINYCODER_GPUS=2` is set (they are currently hidden behind
`TINYCODER_MUSE_DEBUG`). A fallback in benchmark mode must be visible to the
audit, even if the fallback still answers the question on one card. The normal
debug-only behavior for single-card users is unchanged.

- [x] **Step 3: Make the Qwen4 llama runner print its layer map**

In `scripts/llama_qwen4_pair.cpp`, replace the logger that only prints errors
with one that also prints lines containing `assigned to device`. Keep the error
lines. The runner must still work with `llama_log_set` and must not print the
whole llama load log.

- [x] **Step 4: Build and verify the C++ change**

Run:

```bash
cmake --build build-release --target tinycoder_core tinycoder_bench -j 20 || { echo BUILD FAILED; exit 1; }
```

Expected: exit 0. Then run a short Muse two-card process and check its log:

```bash
CUDA_VISIBLE_DEVICES=0,1 TINYCODER_GPUS=2 \
  ./build-release/benchmarks/tinycoder_bench \
  --model /data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --gpu --n-prompts 8 --n-gen 1 --reps 1 --threads 36 \
  > /tmp/muse_twocard_proof.log 2>&1
grep -a '\[musegpu\] two-card forward complete' /tmp/muse_twocard_proof.log
```

Expected: the forward-complete line is present. The model path is the published
Muse GGUF. A build-only line does not satisfy the audit.

- [x] **Step 5: Commit**

```bash
git add src/cpp/core/ModelForwardQwen4.cpp src/cpp/core/ModelForwardMuse.cpp scripts/llama_qwen4_pair.cpp
git commit -m "bench: prove Qwen4 and Muse two-card forwards"
```

---

### Task 3: Make the ExLlamaV3 baseline use and report both cards

**Files:**
- Modify: `scripts/exl3_baseline_bench.py`

**Interfaces:**
- Produces: `TWOCARD exl3 device=0 bytes=N` and `TWOCARD exl3 device=1 bytes=N` after model load.
- Consumes: the audit from Task 1 as `--kind exl3`.

- [x] **Step 1: Add all-device synchronisation and placement reporting**

Replace the one-device `torch.cuda.synchronize()` calls with a helper that loops
`for i in range(torch.cuda.device_count()): torch.cuda.synchronize(i)`. Call it
before and after prefill and before and after decode. After `model.load`, print one
`TWOCARD exl3 device=<i> bytes=<torch.cuda.memory_allocated(i)>` line per device.

Load explicitly with `tensor_p=False`. Do not rely on `use_per_device=None`:
autosplit can leave a model that fits one 22 GB card entirely on card 0. Compute
the checkpoint weight bytes and pass an explicit `use_per_device` list whose
device-0 cap is about 45-50% of that total (leaving the rest to device 1), so the
layer split has at least one layer on each card. The exact values can be tuned if
a layer does not fit, but both `memory_allocated` values must be positive. Use
the existing `max_chunk_size=MAXLEN`.

- [x] **Step 2: Verify the script parses and the audit recognises its output**

Run: `python3 -m py_compile scripts/exl3_baseline_bench.py`  
Expected: exit 0.

Run a two-card ExLlamaV3 process using the repository's baseline setup (install
the 1.6.6 venv per AGENTS if `/tmp/exl3venv` is absent):

```bash
CUDA_VISIBLE_DEVICES=0,1 PATH=/tmp/exl3venv/bin:$PATH \
  /tmp/exl3venv/bin/python scripts/exl3_baseline_bench.py \
  /data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw \
  > /tmp/exl3_twocard.log 2>&1
python3 scripts/twocard_audit.py --kind exl3 --log /tmp/exl3_twocard.log
```

Expected: exit 0; both device lines are present and nonzero. If the baseline
still uses one card, stop and fix the load before continuing.

- [x] **Step 3: Commit**

```bash
git add scripts/exl3_baseline_bench.py
git commit -m "bench: run ExLlamaV3 baseline on both cards"
```

---

### Task 4: Audit the Qwen4 paired two-card runs and rebuild the runner

**Files:**
- Modify: `scripts/qwen4_pair_bench.sh`

**Interfaces:**
- Consumes: `twocard_audit.py` from Task 1 and the runner log from Task 2.
- Produces: one audit after every TinyCoder and llama process, including warmup.

- [x] **Step 1: Set two-card devices and the explicit TinyCoder mode**

At the top of the script, after the environment is cleared, set
`CUDA_VISIBLE_DEVICES=0,1`. Give the default Qwen4 mode `TINYCODER_GPUS=2` in
`ROW_ENV`; legacy and combined already set it. This removes the default-mode
ambiguity.

- [x] **Step 2: Rebuild a stale llama runner**

Change the rebuild condition so it also fires when
`scripts/llama_qwen4_pair.cpp` is newer than `$LLAMA_RUNNER`. Add
`AUDIT="${AUDIT:-$HERE/scripts/twocard_audit.py}"`. The measured pair still uses
the same runner flags.

- [x] **Step 3: Audit every pair**

In `run_pair`, after the TinyCoder process, fail if its return code is nonzero,
then audit and fail if the proof is missing:

```bash
[ "$tc_rc" -eq 0 ] || exit 1
python3 "$AUDIT" --kind tinycoder --log "$OUT/tc_${tag}.log" || exit 1
```

After the llama process, do the same with `ll_rc` and `--kind llama`. Run the
audit before parsing/printing results. Both warmup and measured pairs go through
`run_pair`, so this audits all of them.

- [x] **Step 4: Verify with a short warmup**

Run:

```bash
REBUILD=1 PAIRS=0 ./scripts/qwen4_pair_bench.sh > /tmp/qwen4_pair_audit.log 2>&1
grep -a 'twocard audit' /tmp/qwen4_pair_audit.log
```

Expected: two audit summaries, one `kind=tinycoder` and one `kind=llama`, both
passing; exit 0. If the runner is not rebuilt, the llama audit fails.

- [x] **Step 5: Commit**

```bash
git add scripts/qwen4_pair_bench.sh
git commit -m "bench: audit Qwen4 paired two-card runs"
```

---

### Task 5: Require per-run proof in the main two-card runner

**Files:**
- Modify: `scripts/twocard_bench_all.sh`

**Interfaces:**
- Consumes: Task 1 audit, Task 3 ExLlama placement, Task 4 paired runner.
- Produces: the 20-row runner with both cards and a proof check after every
  TinyCoder and baseline process.

- [x] **Step 1: Remove the card-0 restriction and set the contract**

Remove the `if [[ "$key" != qwen4-* ]]` block that prepends
`CUDA_VISIBLE_DEVICES=0`. For every row prepend `CUDA_VISIBLE_DEVICES=0,1` and
`TINYCODER_GPUS=2` to the TinyCoder environment and
`CUDA_VISIBLE_DEVICES=0,1` to the baseline environment. Keep row-specific
variables and the user's filter semantics.

For every llama-family baseline add `-v` and `-sm layer` to the commands. Keep
the existing `-ngl`, `-ncmoe`, and other row flags.

- [x] **Step 2: Add the missing rows**

Add these three rows, which are present in the published table but absent from
the runner:

```text
"dory2-4b|/data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf|dory2 q4_k_m|||llama||"
"muse-glimmer|/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|muse-glimmer 30b gguf 2card|||llama||"
"qwen4-35b-combined|/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|qwen4-35b-a3b 2card combined|||llama||-ngl 99"
```

Change the `qwen4-35b` row's gate filter to `qwen4-35b-a3b 2card default` and
the `qwen4-35b-legacy` row's gate filter to `qwen4-35b-a3b 2card legacy`. The
`qwen4-35b-combined` key must select the pair script's `combined` mode; the
other Qwen4 keys keep `default` and `legacy`. The Muse row is expected to pass
the two-card audit in this plan. The Dory2 row's TinyCoder engine does not gain
two-card support until Plan 3, so that row is expected to fail the audit for
now; both rows stay in the inventory so it is complete.

- [x] **Step 3: Audit after every process**

Add `AUDIT="${AUDIT:-$HERE/scripts/twocard_audit.py}"`. After each non-Qwen4
TinyCoder run, exit nonzero if the process return code is nonzero or
`--kind tinycoder` fails on `tc_${tag}.log`. After each baseline run, use
`--kind exl3` for ExLlamaV3 and `--kind llama` for the llama-family rows, then
exit nonzero if the process return code is nonzero or the audit fails. Run this
for the warmup pair and all measured pairs. Do not parse/accept the timing row
before the audit passes.

In the Qwen4 branch, pass the combined mode through to the pair script. The pair
script already audits its own processes.

- [x] **Step 4: Verify the runner and the two-card rows**

Run:

```bash
bash -n scripts/twocard_bench_all.sh
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh qwen4
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh qwen4-35b-combined
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh muse
```

Expected: each exits 0 and each log contains a passing `twocard audit`. With
`PAIRS=0` these are warmup-only smoke runs, not published numbers.

- [x] **Step 5: Verify the runner rejects an unsupported row**

Run:

```bash
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh qwen25-1.5b-q2k > /tmp/qwen25_two_card_fail.log 2>&1
```

Expected: nonzero exit and a `twocard audit` failure. This is intentional until
Plan 2 adds generic `GPUModel` stages; it proves the runner cannot silently
publish a one-card generic row.

- [x] **Step 6: Commit**

```bash
git add scripts/twocard_bench_all.sh
git commit -m "bench: require two-card proof in the two-card runner"
```

---

### Task 5b: Correct the stale Nemotron-Cascade checkpoint path

**Files:**
- Modify: `scripts/twocard_bench_all.sh`
- Modify: `scripts/text_gate.sh`
- Modify: `scripts/nemotron_cascade_ab.sh`
- Modify: `MODELS.md`

**Interfaces:**
- Consumes: the actual checkpoint at `/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`.
- Produces: no current operational reference to the old `/home/mike/models/nvidia/` path.

- [x] **Step 1: Replace the five current operational path references**

Change the Nemotron-Cascade checkpoint path in the task runner row, both text-gate
entries (two references), the baseline helper's default, and the current model
note in `MODELS.md` to
`/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf`. Leave
historical design documents alone.

- [x] **Step 2: Verify the path correction**

Run:

```bash
grep -RIn '/home/mike/models/nvidia/Nemotron-Cascade' scripts MODELS.md
ls -l /data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf
bash -n scripts/twocard_bench_all.sh scripts/text_gate.sh scripts/nemotron_cascade_ab.sh
```

Expected: grep finds no current-path reference, the file exists, and syntax checks
exit 0. Then check every row in `scripts/twocard_bench_all.sh` has an existing
model path (`19/20` existed at Task 5; now `20/20`).

- [x] **Step 3: Commit**

```bash
git add scripts/twocard_bench_all.sh scripts/text_gate.sh scripts/nemotron_cascade_ab.sh MODELS.md
git commit -m "bench: correct the Nemotron-Cascade checkpoint path"
```

---

### Task 6: Add audited two-card gates for Qwen4 and Muse

**Files:**
- Modify: `scripts/text_gate.sh`

**Interfaces:**
- Consumes: the audit from Task 1 and the Muse proof from Task 2.
- Produces: explicit two-card gate entries and a per-run proof check for labels
  containing `2card`.

- [x] **Step 1: Add the two-card entries**

Add Qwen4 default, legacy, and combined entries with labels
`qwen4-35b-a3b 2card default`, `qwen4-35b-a3b 2card legacy`, and
`qwen4-35b-a3b 2card combined`. Use `TINYCODER_GPUS=2`; the legacy entry also
uses `TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`, and the
combined entry uses `TINYCODER_QWEN4_LAYER_SPLIT=1 TINYCODER_QWEN4_EXPERT_SPLIT=1`.
Add `muse-glimmer 30b gguf 2card` with `TINYCODER_GPUS=2`. Leave the existing
one-card entries in place.

- [x] **Step 2: Audit the answer run when the label says `2card`**

After the existing answer check, if `[[ "$label" == *2card* ]]`, pipe the
captured test output to:

```bash
python3 "$(dirname "$0")/twocard_audit.py" --kind tinycoder
```

If it fails, print `FAIL (two-card placement not proven)` and set `fail=1`. This
must run even when the answer itself contains `Paris`; a correct single-card
answer is still a failed two-card gate. Keep the Muse-specific DFlash/long-prefill
checks unchanged.

- [x] **Step 3: Verify the labels and the gates**

Run:

```bash
./scripts/text_gate.sh --list 'qwen4-35b-a3b 2card'
./scripts/text_gate.sh --list 'muse-glimmer 30b gguf 2card'
```

Expected: three Qwen4 entries and one Muse entry, and no one-card labels.

Then run one two-card gate and one negative gate:

```bash
./scripts/text_gate.sh 'qwen4-35b-a3b 2card default'
CUDA_VISIBLE_DEVICES=0 ./scripts/text_gate.sh 'muse-glimmer 30b gguf 2card'
```

Expected: the first passes and contains its split proof. The second must fail
the two-card placement check even if the answer is otherwise correct; that proves
the gate rejects a one-card fallback.

- [x] **Step 4: Commit**

```bash
git add scripts/text_gate.sh
git commit -m "bench: gate Qwen4 and Muse two-card paths"
```

---

### Task 7: Final contract smoke and evidence record

**Files:**
- Create: `.superpowers/sdd/2027-01-02-two-card-benchmark-contract/progress.md`

- [x] **Step 1: Run the clean warning build and header check**

Run:

```bash
rm -rf /tmp/warn-build-twocard
cmake -B /tmp/warn-build-twocard -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/warn-build-twocard -j 20 > /tmp/warn-build-twocard.log 2>&1 || { echo BUILD FAILED; exit 1; }
grep -nE 'warning:|warning #' /tmp/warn-build-twocard.log || echo 'no warnings'
./scripts/check_headers.sh
```

Expected: build exits 0, the grep finds no warning, and the header check exits 0.

- [x] **Step 2: Run the existing two-card smoke test**

Run: `./build-release/unit_tests/two_card_smoke`  
Expected: exit 0, both devices initialise and pass, fresh-thread refusal is reported.

- [x] **Step 3: Re-run the short two-card harness smoke**

Run:

```bash
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh qwen4
SKIP_GATE=1 PAIRS=0 ./scripts/twocard_bench_all.sh muse
```

Expected: exit 0; each log has passing TinyCoder and baseline audits. Do not
replace the published numbers: these are warmup-only runs.

- [x] **Step 4: Record the boundary and evidence**

Write `progress.md` with the date, the commands run, the audit results, the
Qwen4/Muse rows that pass, and the explicit note that Dory2 and the 15 other
generic/resident/Inkling rows intentionally fail the audit until Plans 2-4. Do
not edit the benchmark page.

- [x] **Step 5: Commit**

```bash
git add .superpowers/sdd/2027-01-02-two-card-benchmark-contract/progress.md
git commit -m "bench: record two-card contract evidence"
```
