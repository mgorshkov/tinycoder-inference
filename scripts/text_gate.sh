#!/usr/bin/env bash
# text_gate.sh — Text gate: every checkpoint with a row in a benchmarks/BENCHMARKS-*.md file must answer a factual question, or the row cannot be published.
# Text gate for every checkpoint that has a row in a benchmarks/BENCHMARKS-*.md file.
#
# A throughput number only exists if the engine can answer a question on that
# checkpoint. This runs the gated factual question through the real forward and
# requires the answer to contain the expected keyword.
#
# Exit status: 0 only if every checkpoint answers correctly. Any skip counts as
# a FAILURE — `FullQuestions` skips shapes that are missing from its allow-list
# in unit_tests/ModelTest.cpp, and a skip reads like a pass in a summary. That
# is exactly how three published rows once measured an incoherent path.
#
#   ./scripts/text_gate.sh              # every checkpoint
#   ./scripts/text_gate.sh qwen2.5      # only models whose path matches
#   ./scripts/text_gate.sh bonsai       # only models whose label matches
#   ./scripts/text_gate.sh /path/to.gguf # one local checkpoint, expected to
#                                       # answer "Paris" (or $TEXT_GATE_EXPECT)
#   TINYCODER_MODEL_PATH=/path/to.gguf ./scripts/text_gate.sh
#                                       # same, without the positional argument
#   ./scripts/text_gate.sh --list [f]   # print what a filter would run, run
#                                       # nothing (verify a filter before the
#                                       # hour-long gate starts)
#
set -uo pipefail

# Use the Release tree by default: ./build is the Debug tree and goes stale
# between builds, so a gate run against it can skip or crash on the current
# code. The other gate scripts in this directory default to build-release too.
if [ -z "${TEST_BIN:-}" ]; then
  for cand in ./build-release/unit_tests/tinycoder_test ./build/unit_tests/tinycoder_test; do
    if [ -x "$cand" ]; then
      TEST_BIN="$cand"
      break
    fi
  done
  TEST_BIN="${TEST_BIN:-./build/unit_tests/tinycoder_test}"
fi
# Per-question cap. 2400 s is enough for every GPU/threaded CPU row, but not for
# a 320B scalar CPU answer (GLM-5.3-Flash needs tens of minutes for 64 tokens);
# raising this only makes the gate more permissive — it still has to answer.
GATE_TIMEOUT="${TEXT_GATE_TIMEOUT:-2400}"
FILTER="${1:-}"

# model path | expected substring | label | optional env
MODELS=(
  "/data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf|Paris|1.5B q2_k"
  "/data/models/qwen/qwen2.5/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf|Paris|1.5B iq3_xxs"
  "/data/models/qwen/qwen2.5/qwen2.5-coder-7b-instruct-iq3_xxs-imat.gguf|Paris|7B iq3_xxs"
  "/data/models/qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf|Paris|7B iq2_s"
  # Qwen3.5-4B has a published 2080 Ti row and no gate until now: it is the row
  # whose prefill the 3090's int8 defaults cost 5% (4B 3 989 vs 4 210 with the
  # defaults scoped to sm_86).
  "/data/models/qwen/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf|Paris|4B q4_k_m"
  "/data/models/ornith/Ornith-1.5-9B-Q4_K_M.gguf|Paris|9B q4_k_m"
  "/data/models/ornith/Ornith-1.5-35B-A3B-Q8_0.gguf|Paris|35B-A3B"
  # Prism Ternary-Bonsai-2-27B: PQ2_0 (2-bit slots) and PTQ1_0 (base-3 trits,
  # transcoded to the PQ2_0 block layout at load).  Both are in benchmarks/gpu/BENCHMARKS-2080TI.md.
  "/data/models/bonsai/Ternary-Bonsai-2-27B-PQ2_0.gguf|Paris|bonsai pq2_0"
  "/data/models/bonsai/Ternary-Bonsai-2-27B-PTQ1_0.gguf|Paris|bonsai ptq1_0"
  # Qwen3.8-27B EXL3 (qwen35 dense hybrid, hidden 5120, 65 layers).  It has a
  # benchmark row, so by the rule at the top of this script it needs a gate;
  # without one the row is exactly the 9B case that was published for weeks from
  # a path that emitted noise.  ExLL3 checkpoints load from a directory.
  "/data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw|Paris|qwen3.8-27b exl3"
  # Qwen4-35B-A3B (qwen4exp, split GGUF: pass part 1, the loader maps part 2).
  # Its CPU row is in benchmarks/cpu/BENCHMARKS-2X-XEON-E5-2686-V4.md.
  # This plain row is the single-card gate: with TINYCODER_GPUS unset Qwen4
  # uses every detected card, so pin it to one card explicitly.  The audited
  # two-card rows below carry the "2card" label and their own environment.
  "/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|Paris|qwen4-35b-a3b|TINYCODER_GPUS=1"
  # The three two-card Qwen4 rows: default, legacy and combined splits must
  # each prove both cards completed the forward.  TINYCODER_GPUS=2 keeps a
  # one-card fallback visible to the audit, and the "2card" label makes the
  # gate audit this run instead of accepting a correct single-card answer.
  "/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|Paris|qwen4-35b-a3b 2card default|TINYCODER_GPUS=2"
  "/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|Paris|qwen4-35b-a3b 2card legacy|TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0"
  "/data/models/qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|Paris|qwen4-35b-a3b 2card combined|TINYCODER_GPUS=2 TINYCODER_QWEN4_LAYER_SPLIT=1 TINYCODER_QWEN4_EXPERT_SPLIT=1"
  # Inkling-2-Mini (looped MoE, 24 physical blocks run 3x).  Both checkpoints
  # are downloaded from
  #   https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf
  #   https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q3_K_XL.gguf
  # The IQ2_XXS file fits 11 GB, so its gate runs the full-device CUDA graph
  # (TINYCODER_INKLING_GPU=1).  Q3_K_XL is 13.6 GB and has no GPU path on an
  # 11 GB card, so its gate runs the CPU reference.  Both answer
  # "The capital of France is Paris."
  # The optional fourth field is a space-separated environment for that row.
  "/data/models/inkling/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf|Paris|inkling2 iq2_xxs|TINYCODER_INKLING_GPU=1"
  "/data/models/inkling/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf|Paris|inkling2 q3_k_xl|"
  # GigaChat3.1-10B-A1.8B: deepseek2 (MLA + 64-expert MoE, gating func = sigmoid).
  # The MLA forward is new, so the flag is required until it is load-enabled by
  # default.  Two checkpoints of it have a benchmark row: q6_K and q4_K_M.
  "/data/models/gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf|Paris|gigachat q6_K|"
  # The q6_K GPU row's published path is the resident deepseek2 path too.  The
  # plain entry above gates the default (CPU) path for the CPU table; this entry
  # gates the GPU path the 2-card row uses, with the same knobs as the row.
  "/data/models/gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf|Paris|gigachat q6_K gpu|TINYCODER_DEEPSEEK2_RESIDENT=1 TINYCODER_DS2_NOGRAPH=1"
  # q4_K_M runs the resident deepseek2 GPU path (typed Q4_K/Q5_0 weights).  The
  # flag is required, and the env is what makes this gate exercise the GPU path:
  # without it the CPU loop answers "SELECT * FROM cities WHERE name = 'Paris'",
  # which contains the keyword without answering the question.  The chunk size
  # keeps the prefill buffers inside 11 GB (the default chunk is refused there).
  "/data/models/gigachat/GigaChat3.1-10B-A1.8B-q4_K_M.gguf|Paris|gigachat q4_K_M|TINYCODER_DEEPSEEK2_RESIDENT=1 TINYCODER_DS2_NOGRAPH=1 TINYCODER_DS2_CHUNK=128"
  # GLM-5.3-Flash (glm5-next, 320B-A18B, 101.8 GB IQ2_XXS). CPU-only path; the
  # gate is slow because the reference loop is scalar. It has a CPU benchmark
  # diagnostic and must pass here before its row leaves n/r.
  "/data/models/glm/GLM-5.3-Flash-UD-IQ2_XXS.gguf|Paris|glm5-next iq2_xxs|"
  # NVIDIA-Nemotron-3.5-Bolt-E4B: gemma4 with per-layer input embeddings, a
  # per-block SWA/full attention pattern (head 256 vs 512), shared-KV blocks from
  # block 24 and a final-logit softcap.  It has no GPU path (the CPU reference
  # runs it), so it can gate but not publish a GPU row.
  # Runs on the resident GPU path; TINYCODER_GEMMA4_GPU=0 keeps the CPU fallback,
  # so the gate that passes here is the device path (check the log for path=gpu).
  "/data/models/nvidia/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf|Paris|nemotron bolt e4b|TINYCODER_GEMMA4_GPU=1"
  # NVIDIA-Nemotron-Labs Dory2.0-4B (dory2: looped gated-delta-product /
  # full-attention / relu2-MLP hybrid, 52 physical blocks, four shared-block
  # loops).  The gate runs the resident CUDA engine.
  "/data/models/nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf|Paris|dory2 q4_k_m|"
  # NVIDIA Nemotron-Cascade-14B-Thinking (qwen3 dense, Q4_K_M built by
  # scripts/convert_nemotron_cascade_gguf.sh).  The default entry runs the
  # resident dense CUDA path; the cpu entry is the CPU reference.
  "/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf|Paris|nemotron cascade 14b q4_k_m|"
  "/data/models/nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf|Paris|nemotron cascade 14b q4_k_m cpu|TINYCODER_GPU=0 TINYCODER_NUMA=off"
  # Muse-Glimmer-1.5-30B-INT4 (official Q4_K GGUF and the packed INT4 folder;
  # 52 dense blocks, 3 local + 1 global attention, gated attention, NoPE
  # globals, logit softcap).  GPU path only: the resident Muse engine for the
  # GGUF and for the packed folder (converted to Q4_K at load).
  "/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|Paris|muse-glimmer 30b gguf|"
  "/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4|Paris|muse-glimmer 30b packed|"
  # The two-card Muse row: TINYCODER_GPUS=2 exposes a single-card split
  # fallback, and the "2card" label requires the completed two-card forward
  # proof from this run.
  "/data/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|Paris|muse-glimmer 30b gguf 2card|TINYCODER_GPUS=2"
)

# --list: print the rows a filter selects and exit without running anything.
# A filter that selects the wrong rows (a typo, or an argument meant for
# another knob) used to be indistinguishable from "the gate runs everything"
# until the first checkpoint had loaded; this makes the selection visible in
# one second.
LIST_ONLY=0
if [ "$FILTER" = "--list" ]; then
  LIST_ONLY=1
  FILTER="${2:-}"
fi

# A local checkpoint can be gated without editing the hardcoded /data/models
# table: pass its path as the filter (or set TINYCODER_MODEL_PATH when no
# filter is given).  The expected answer defaults to "Paris"; override with
# TEXT_GATE_EXPECT for another question.
if [ "$LIST_ONLY" = "0" ] && [ -n "$FILTER" ] && [ -e "$FILTER" ]; then
  MODELS=("$FILTER|${TEXT_GATE_EXPECT:-Paris}|local|")
  FILTER=""
elif [ "$LIST_ONLY" = "0" ] && [ -z "$FILTER" ] &&
     [ -n "${TINYCODER_MODEL_PATH:-}" ] && [ -e "${TINYCODER_MODEL_PATH}" ]; then
  MODELS=("${TINYCODER_MODEL_PATH}|${TEXT_GATE_EXPECT:-Paris}|local|")
fi

fail=0
matched=0
ran=0
for entry in "${MODELS[@]}"; do
  IFS='|' read -r model want label extraEnv <<<"$entry"
  # The filter matches the label too, not just the path: the paths are one
  # family per directory ("/data/models/ornith/..."), so a human label such as
  # "bonsai" or "35B-A3B" selects the rows it names, while a path substring
  # ("Ornith-1.5-9B", "gigachat") keeps working.  Matching the path only made
  # label-style filters silently fall through to exit 2.
  # "2card" is an audit tag, not part of the model name: a filter written for
  # the pre-audit label (for example "qwen4-35b-a3b combined") must still
  # select the audited row.
  labelAlias="${label/ 2card/}"
  if [ -n "$FILTER" ] && [[ "$model" != *"$FILTER"* && "$label" != *"$FILTER"* && "$labelAlias" != *"$FILTER"* ]]; then
    continue
  fi
  matched=$((matched + 1))
  if [ "$LIST_ONLY" = "1" ]; then
    printf '%-14s %s\n' "$label" "$model"
    ran=$((ran + 1))
    continue
  fi
  if [ ! -e "$model" ]; then
    printf '%-14s SKIP (missing file: %s)\n' "$label" "$model"
    fail=1
    continue
  fi
  ran=$((ran + 1))
  read -r -a extraEnvArr <<<"$extraEnv"
  out="$(env TINYCODER_MODEL_PATH="$model" "${extraEnvArr[@]}" timeout "$GATE_TIMEOUT" "$TEST_BIN" \
      --gtest_filter='FullQuestions/SampleQuestionTest.AnswersQuestion/1:LongPromptQuestionTest.AnswersLongPrompt' 2>&1 | tr -d '\000')"
  if grep -qa "\[  SKIPPED \]" <<<"$out"; then
    printf '%-14s FAIL (no text gate: shape missing from the FullQuestions allow-list)\n' "$label"
    fail=1
  elif grep -qa "\[  FAILED  \]" <<<"$out"; then
    text="$(grep -a -m1 'Output:' <<<"$out" | cut -c1-96)"
    printf '%-14s FAIL %s\n' "$label" "$text"
    fail=1
  elif grep -qa "$want" <<<"$out"; then
    printf '%-14s PASS (answers "%s")\n' "$label" "$want"
  else
    text="$(grep -a -m1 'Output:' <<<"$out" | cut -c1-96)"
    printf '%-14s FAIL (answer lacks "%s") %s\n' "$label" "$want" "$text"
    fail=1
  fi
  # A "2card" row promises both cards did the forward.  The answer check above
  # cannot tell a correct one-card fallback from the split path, so audit the
  # captured output of this run for the completed two-card forward proof.  The
  # audit prints its summary and proof lines, which is how a passing two-card
  # run shows the split that produced the answer.  A failure marks the row
  # failed even when the answer itself is correct.
  if [[ "$label" == *2card* ]]; then
    if ! printf '%s\n' "$out" | python3 "$(dirname "$0")/twocard_audit.py" --kind tinycoder; then
      printf '%-14s FAIL (two-card placement not proven)\n' "$label"
      fail=1
    fi
  fi
  # Muse rows also need the explicit DFlash path proven available.  The normal
  # question run uses the default n-gram drafter and may silently skip DFlash
  # if the second card or drafter file is missing; this separate test asserts
  # availability, capture, and the official checkpoint metadata, and it runs in
  # its own process after the question.
  if [[ "$label" == muse-glimmer* ]]; then
    dfout="$(env TINYCODER_MODEL_PATH="$model" "${extraEnvArr[@]}" \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
        timeout "$GATE_TIMEOUT" "$TEST_BIN" \
        --gtest_filter='MuseDflashGate.DrafterIsActive' 2>&1 | tr -d '\000')"
    if grep -qa "\[  SKIPPED \]" <<<"$dfout"; then
      printf '%-14s FAIL (DFlash explicit gate skipped; requires Muse with both cards)\n' "$label"
      fail=1
    elif grep -qa "\[  FAILED  \]" <<<"$dfout"; then
      printf '%-14s FAIL (DFlash explicit path is not available)\n' "$label"
      fail=1
    elif grep -qa "\[  PASSED  \] 1 test" <<<"$dfout"; then
      printf '%-14s PASS (DFlash explicit path available)\n' "$label"
    else
      printf '%-14s FAIL (DFlash explicit gate produced no pass)\n' "$label"
      fail=1
    fi
    # The production prompt is longer than one 512-token chunk and runs on the
    # two-card split past the local ring.  This gate requires an actual answer,
    # not only finite logits, and asserts the tensor-core path ran.
    lfout="$(env TINYCODER_MODEL_PATH="$model" "${extraEnvArr[@]}" \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
        timeout "$GATE_TIMEOUT" "$TEST_BIN" \
        --gtest_filter='MuseLongPrefillGate.AnswersOverChunk' 2>&1 | tr -d '\000')"
    if grep -qa "\[  SKIPPED \]" <<<"$lfout"; then
      printf '%-14s FAIL (long prefill gate skipped; requires Muse with both cards)\n' "$label"
      fail=1
    elif grep -qa "\[  FAILED  \]" <<<"$lfout"; then
      printf '%-14s FAIL (long prefill gate did not answer)\n' "$label"
      fail=1
    elif grep -qa "\[  PASSED  \] 1 test" <<<"$lfout"; then
      printf '%-14s PASS (long prefill answers)\n' "$label"
    else
      printf '%-14s FAIL (long prefill gate produced no pass)\n' "$label"
      fail=1
    fi
  fi
done

if [ "$matched" -eq 0 ]; then
  echo "no checkpoint matched filter '$FILTER'" >&2
  exit 2
fi
if [ "$LIST_ONLY" = "1" ]; then
  echo "# $matched row(s) selected; rerun without --list to execute"
  exit 0
fi
# A selected row whose file is missing is a failure (exit 1), not "no
# checkpoint matched" (exit 2): the reporter's box has no /data/models and used
# to see the confusing exit 2 with every row SKIPped.
exit "$fail"
