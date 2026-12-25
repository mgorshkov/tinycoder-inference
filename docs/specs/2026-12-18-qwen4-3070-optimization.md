# Qwen4-35B-A3B Optimization for RTX 3070 (8 GB)

**Branch**: `qwen4-35b-a3b`
**Date**: 2026-12-18
**Goal**: Exceed llama.cpp performance on RTX 3070 (8 GB) while maintaining correctness

> Attribution corrected 2026-12-25: this plan was written for the reporter's
> RTX 3070 8 GB, not an RTX 5060. The shipped adaptive policy and the reporter's
> measurements are recorded in
> [2026-12-22-qwen4-8gb-adaptive-feedback.md](2026-12-22-qwen4-8gb-adaptive-feedback.md)
> and [BENCHMARKS-3070.md](../../benchmarks/gpu/BENCHMARKS-3070.md).

## Problem Statement

Performance when this plan was written (RTX 3070, `45b7d76` `CACHE=4000`):
- **TinyCoder**: 353.8 pp512, 9.66 tg128
- **llama.cpp**: 687 pp512, 38.3 tg128
- **Gap**: llama.cpp is 1.94× faster on prefill, 3.96× faster on decode

On the reference 2080 Ti (11 GB), TinyCoder already outperforms llama.cpp:
- **TinyCoder**: 203.5 pp512, 6.0 tg128
- **llama.cpp**: 31.86 pp512, 2.02 tg128
- **Advantage**: 6.4× faster on prefill, 3.0× faster on decode

## Root Cause Analysis

### Memory Bandwidth and Cache Budget

The Qwen4-35B-A3B model requires ~29.8 GB total, with ~2.6 GB/token during decode. The current implementation uses a **7 GiB cache budget** on small cards (see `ModelForwardQwen4.cpp:415`).

**On 2080 Ti (11 GB)**:
- 7 GiB cache fits comfortably
- Dense matrices and frequently-used experts stay resident
- Streaming overhead is minimal
- Result: TinyCoder outperforms llama.cpp

**On 3070 (8 GB)**:
- 7 GiB cache leaves only ~1 GiB for activations, KV cache, and scratch
- Likely causes cache thrashing or forced streaming
- User's `CACHE=4000` (4 GB) suggests they found a better balance
- Result: llama.cpp's more efficient memory management wins

### User's Thread Optimization Discovery

The user found that **16 threads (physical cores) outperform 32 threads (logical cores)** on their 16C/32T CPU:

| Version / mode | Threads | pp512 | tg128 |
|---|---|---|---|
| 1.0.12 | 32 | 74.9 | 8.66 ± 0.32 |
| 1.0.12 | 16 | **75.0** ± 0.0 | **9.97** ± 0.01 |
| main 45b7d76 CACHE=4000 | 32 | 350.8 | 8.52 ± 0.26 |
| main 45b7d76 CACHE=4000 | 16 | **353.8** ± 0.0 | **9.66** ± 0.02 |

**Key insight**: `tinycoder_bench` defaults to logical CPU count via `recommendedThreadCount()` (32 on 16C/32T), but the canonical protocol uses physical cores. For this CPU, `--threads 16` is correct.

## Optimization Strategy

### 1. Adaptive Cache Budget

> The 4 GiB proposal below was superseded by the reporter's follow-up: on the
> RTX 3070 explicit 4000 MiB measured slower and noisier on decode than
> adaptive 3072 MiB, so the shipped 8 GB band selects **3072 MiB**. See
> [2026-12-22-qwen4-8gb-adaptive-feedback.md](2026-12-22-qwen4-8gb-adaptive-feedback.md).

Implement a dynamic cache budget that scales with available VRAM:

```cpp
// Current: hardcoded 7 GiB
const uint64_t cacheBudget = 7ULL * 1024 * 1024 * 1024;

// Proposed: adaptive based on free VRAM
uint64_t freeVram = getFreeVramBytes(); // query via cudaMemGetInfo
uint64_t cacheBudget;
if (freeVram >= 10ULL * 1024 * 1024 * 1024) {
    // 10+ GB cards: use 7 GiB (current behavior)
    cacheBudget = 7ULL * 1024 * 1024 * 1024;
} else if (freeVram >= 8ULL * 1024 * 1024 * 1024) {
    // 8 GB cards: use 4 GiB to leave room for activations/KV
    cacheBudget = 4ULL * 1024 * 1024 * 1024;
} else {
    // Smaller cards: use 3 GiB
    cacheBudget = 3ULL * 1024 * 1024 * 1024;
}
```

**Rationale**:
- 8 GB cards need more headroom for activations and KV cache
- 4 GiB cache on 8 GB cards matches user's `CACHE=4000` finding
- Prevents cache thrashing on memory-constrained cards

### 2. Thread Count Validation

Add runtime validation and warning for thread count:

```cpp
// In tinycoder_bench or Model initialization
uint32_t logicalCores = std::thread::hardware_concurrency();
uint32_t physicalCores = detectPhysicalCores(); // via /proc/cpuinfo or sysconf

if (threads > physicalCores && threads <= logicalCores) {
    fprintf(stderr, "[warning] Using %u threads on %u-core CPU (%u logical). "
                    "Consider --threads %u for better performance.\n",
            threads, physicalCores, logicalCores, physicalCores);
}
```

**Rationale**: Helps users avoid the 32-thread mistake on 16C/32T CPUs.

### 3. Expert Cache Priority

On memory-constrained cards, prioritize caching frequently-accessed experts:

```cpp
// Track expert access frequency
std::unordered_map<uint32_t, uint64_t> expertAccessCount;

// During routing, increment count
expertAccessCount[expertId]++;

// When evicting, use LRU-K (least frequently used in last K accesses)
// instead of pure LRU
```

**Rationale**: MoE models have skewed expert access patterns. Caching hot experts improves cache hit rate.

### 4. Prefill Batch Size Tuning

The current layer-major batched prefill may benefit from smaller batches on 8 GB cards:

```cpp
// Current: batch all tokens per layer
uint32_t batchSize = seqLen;

// Proposed: adaptive batch size based on VRAM
uint32_t maxBatchSize = (freeVram - cacheBudget - kvCacheSize) / bytesPerTokenActivation;
uint32_t batchSize = std::min(seqLen, maxBatchSize);
```

**Rationale**: Smaller batches reduce peak memory usage, allowing more cache.

## Implementation Plan

### Phase 1: Quick Wins (1-2 days)

1. **Add `TINYCODER_QWEN4_CACHE_GB` environment variable**
   - Allow users to override cache budget
   - Default: adaptive based on free VRAM
   - Document in benchmark notes

2. **Add thread count warning**
   - Warn when threads > physical cores on hybrid CPUs
   - Suggest optimal thread count

3. **Update benchmark documentation**
   - Add 3070-specific recommendations
   - Document thread optimization findings

### Phase 2: Adaptive Cache (3-5 days)

1. **Implement VRAM-aware cache budget**
   - Query free VRAM at initialization
   - Set cache budget based on card class
   - Add logging for debugging

2. **Test on 2080 Ti and 3070**
   - Verify no regression on 2080 Ti
   - Measure improvement on 3070
   - Run text gate and parity checks

### Phase 3: Advanced Optimizations (1-2 weeks)

1. **Expert access frequency tracking**
   - Implement LRU-K eviction
   - Profile cache hit rates
   - Tune eviction policy

2. **Prefill batch size adaptation**
   - Dynamic batch sizing based on VRAM
   - Measure impact on prefill throughput
   - Ensure numerical correctness

## Expected Outcomes

### Conservative Estimate (Phase 1 only)

With adaptive cache budget and thread warning:
- **3070 prefill**: 353.8 → ~450-500 tok/s (25-40% improvement)
- **3070 decode**: 9.66 → ~12-15 tok/s (25-55% improvement)
- **Goal**: Close the gap with llama.cpp, potentially exceed on decode

### Optimistic Estimate (All Phases)

With all optimizations:
- **3070 prefill**: 353.8 → ~550-650 tok/s (55-85% improvement)
- **3070 decode**: 9.66 → ~15-20 tok/s (55-107% improvement)
- **Goal**: Exceed llama.cpp on both metrics

## Validation Requirements

Per AGENTS.md, any optimization must pass:

1. **Text gate**: Model answers factual questions correctly
2. **Kernel parity**: `exl3_gpu_parity`, `int8_gemm_parity`, `gemv_decode_parity`
3. **Physics check**: Implied TFLOPS/GB/s within hardware limits
4. **Unit tests**: 0 failed tests
5. **Benchmark reproducibility**: 3 runs with spread reported

## Risk Mitigation

### Risk 1: Cache thrashing on 8 GB cards

**Mitigation**:
- Test with various cache sizes (2, 3, 4, 5 GiB)
- Profile cache hit rates
- Implement fallback to smaller cache if thrashing detected

### Risk 2: Numerical divergence

**Mitigation**:
- Run `SplitPrefillMatchesSinglePrefill` test
- Compare logits with token-major path
- Document any numerical differences

### Risk 3: Regression on 2080 Ti

**Mitigation**:
- Adaptive logic ensures 2080 Ti keeps 7 GiB cache
- Run full benchmark suite on 2080 Ti before/after
- Require no regression per AGENTS.md acceptance criteria

## References

- `docs/specs/2026-12-11-qwen4-35b-a3b.md` - Original Qwen4 support spec
- `benchmarks/gpu/BENCHMARKS-3070.md` - Current 3070 benchmark data
- `benchmarks/gpu/BENCHMARKS-2080TI.md` - Reference 2080 Ti performance
- User-reported data in commit `7a43946`

## Success Criteria

1. **3070 performance**: Exceed or match llama.cpp (687 pp512, 38.3 tg128)
2. **2080 Ti regression**: No degradation from current 203.5 pp512, 6.0 tg128
3. **Text gate**: PASS on all checkpoints
4. **Parity probes**: 0 FAIL lines
5. **Documentation**: Updated benchmark files with 3070-specific guidance
