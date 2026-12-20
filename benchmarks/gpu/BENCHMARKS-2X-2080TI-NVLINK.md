# Two-card RTX 2080 Ti (NVLink): Qwen4-35B-A3B expert split

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75, `TINYCODER_GPUS=2` opt-in.

Protocol: `tinycoder_bench --model <part1> --gpu --n-prompts 512 --n-gen 128
--reps 1 --threads 36`, default environment unless stated. llama.cpp baseline:
`llama-bench -m <part1> -p 512 -n 128 -t 36 -ngl 99 -r 1` on both cards (CUDA
build `79513e8f`, all layers and experts on the GPUs). Three serial repetitions
per arm, alternating arms, default environment, text gate PASS on the same
tree and checkpoint before the row was written. The current three interleaved
pairs measured TinyCoder pp512 373.7 / 381.4 / 372.0 and tg128 32.61 / 32.46 /
32.31; llama.cpp pp512 2306.40 / 2196.85 / 2131.57 and tg128 90.86 / 90.88 /
90.61. The table reports the means (spread: TinyCoder ±4.9 / ±0.15, llama.cpp
±87.4 / ±0.15). The pp512 row keeps 376.2 from the previous three-pair
protocol: the new parallel PLE table gather is a small prefill change (PLE
75.0 -> 73.5 ms) and the current pp mean (375.7) is inside that row's spread.
The GDN state-resident stays as before: short batches upload at batch start,
long prompts upload per layer; each layer downloads once at batch end, and the
state/conv cache is reused across prompt and draft shapes.

## GPU Comparison (TinyCoder vs llama.cpp)

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1 | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2`, NVLink); batched prefill split, grouped int8 MoE for expert groups >= 8 tokens and exact grouped Q8_K MoE for smaller groups, full-attention prefill on device (Q/K/V projections, qwen35 Q/K RMSNorm+MRoPE, KV-cache store, GQA attention and sigmoid gate), qwen35 fp32 shared-memory GDN scan, GDN state-resident for all batches (short batches upload at batch start, long prompts per layer; one end-of-batch download, state/conv cache reused across prompt and draft shapes), device router, device-fused shared expert, token-decode hc_mix on the device front, token-decode GDN on the shared device state, parallel PLE table gather | 376.2 | 32.46 | llama.cpp (2 cards, `-ngl 99`) | **2211.6** | **90.78** |
