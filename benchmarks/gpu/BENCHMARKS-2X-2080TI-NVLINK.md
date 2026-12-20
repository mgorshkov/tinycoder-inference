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
pairs measured TinyCoder pp512 375.9 / 376.8 / 375.9 and tg128 30.41 / 30.36 /
30.38; llama.cpp pp512 2359.71 / 2350.74 / 2350.07 and tg128 90.53 / 90.37 /
90.61. The table reports the means (spread: TinyCoder ±0.53 / ±0.03, llama.cpp
±4.82 / ±0.12). Both metrics use the GDN state-resident path: short batches
upload at batch start, long prompts upload per layer; each layer downloads once
at batch end, and the state/conv cache is reused across prompt and draft shapes.

## GPU Comparison (TinyCoder vs llama.cpp)

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1 | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2`, NVLink); batched prefill split, grouped int8 MoE for expert groups >= 8 tokens and exact grouped Q8_K MoE for smaller groups, full-attention prefill on device (Q/K/V projections, qwen35 Q/K RMSNorm+MRoPE, KV-cache store, GQA attention and sigmoid gate), qwen35 fp32 shared-memory GDN scan, GDN state-resident for all batches (short batches upload at batch start, long prompts per layer; one end-of-batch download, state/conv cache reused across prompt and draft shapes), device router, device-fused shared expert | 376.2 | 30.38 | llama.cpp (2 cards, `-ngl 99`) | **2353.5** | **90.50** |
