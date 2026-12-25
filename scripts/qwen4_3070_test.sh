#!/bin/bash
# Test script for Qwen4-35B-A3B optimization on RTX 3070 (8GB)
# This script tests the new adaptive cache budget implementation

set -e

MODEL_PATH="${1:-/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
BENCH="./build/benchmarks/tinycoder_bench"
RESULTS_DIR="./qwen4-3070-test-results"

echo "=========================================="
echo "Qwen4-35B-A3B 3070 Optimization Test"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "Results directory: $RESULTS_DIR"
echo ""

# Create results directory
mkdir -p "$RESULTS_DIR"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model file not found: $MODEL_PATH"
    echo "Usage: $0 /path/to/model.gguf"
    exit 1
fi

# Check if benchmark binary exists
if [ ! -f "$BENCH" ]; then
    echo "ERROR: Benchmark binary not found: $BENCH"
    echo "Please build first: cmake --build build --target tinycoder_bench -j"
    exit 1
fi

echo "Test 1: New Adaptive Cache (Default)"
echo "-----------------------------------"
echo "Expected: Should auto-detect 8GB card and use 3 GiB cache"
echo ""

$BENCH \
    --model "$MODEL_PATH" \
    --n-prompts 512 --n-gen 128 --threads 16 --gpu \
    2>&1 | tee "$RESULTS_DIR/test1-adaptive-default.log"

echo ""
echo "Test 2: Explicit CACHE=4000 (User's Previous Setting)"
echo "----------------------------------------------------"
echo "Expected: Slightly slower/noisier decode than Test 1 (reporter data)"
echo ""

TINYCODER_QWEN4_GPU_CACHE_MB=4000 \
$BENCH \
    --model "$MODEL_PATH" \
    --n-prompts 512 --n-gen 128 --threads 16 --gpu \
    2>&1 | tee "$RESULTS_DIR/test2-cache-4000.log"

echo ""
echo "Test 3: Old Default CACHE=7168 (Previous Behavior)"
echo "--------------------------------------------------"
echo "Expected: Should be WORSE than Tests 1-2 (cache thrashing)"
echo ""

# Expected: clean exit 1 ("forward refused"), not SIGSEGV: 7168 MiB leaves
# under 1 GiB for activations on an 8 GB card and OOMs.  The explicit budget
# warning is printed before the run; a non-zero exit here must not abort the
# script (it would skip the text gate) or look like a crash.
set +e
TINYCODER_QWEN4_GPU_CACHE_MB=7168 \
$BENCH \
    --model "$MODEL_PATH" \
    --n-prompts 512 --n-gen 128 --threads 16 --gpu \
    2>&1 | tee "$RESULTS_DIR/test3-cache-7168.log"
rc7168=${PIPESTATUS[0]}
set -e
if [ "$rc7168" -eq 0 ]; then
    echo "FAIL: CACHE=7168 unexpectedly completed on an 8 GB card"
elif [ "$rc7168" -ge 128 ]; then
    echo "FAIL: CACHE=7168 died from a signal (exit $rc7168), not a clean refusal"
    exit 1
else
    echo "OK: CACHE=7168 refused cleanly (exit $rc7168)"
fi

echo ""
echo "Test 4: Text Gate Validation"
echo "----------------------------"
echo "Expected: Model should answer 'Paris' correctly"
echo ""

if [ -f "./scripts/text_gate.sh" ]; then
    ./scripts/text_gate.sh "$MODEL_PATH" 2>&1 | tee "$RESULTS_DIR/test4-text-gate.log"
else
    echo "WARNING: text_gate.sh not found, skipping"
fi

echo ""
echo "=========================================="
echo "Test Complete"
echo "=========================================="
echo ""
echo "Results saved to: $RESULTS_DIR/"
echo ""
echo "Please share the following:"
echo "1. The pp512 and tg128 numbers from each test"
echo "2. The log output showing cache budget messages"
echo "3. Whether text gate passes"
echo "4. Any errors or warnings"
echo ""
echo "Expected outcome:"
echo "- Test 1 (adaptive) chooses 3072 MiB on an 8 GB card and is stable"
echo "- Test 2 (CACHE=4000) is slightly slower/noisier than Test 1"
echo "- Test 3 (CACHE=7168) OOMs and exits cleanly with 'forward refused'"
echo "- This validates the adaptive band"
echo ""
