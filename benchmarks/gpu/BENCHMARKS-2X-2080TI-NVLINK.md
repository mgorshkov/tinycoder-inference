# Two-card RTX 2080 Ti (NVLink): Qwen4-35B-A3B expert split

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75, `TINYCODER_GPUS=2` opt-in.

Protocol: `tinycoder_bench --model <part1> --gpu --n-prompts 512 --n-gen 128
--reps 1 --threads 36`, default environment unless stated. llama.cpp baseline:
`llama-bench -m <part1> -p 512 -n 128 -t 36 -ngl 99 -r 1` on both cards (CUDA
build `79513e8f`, all layers and experts on the GPUs). Three serial repetitions
per arm, alternating arms, default environment, text gate PASS on the same
tree and checkpoint before the row was written. The three interleaved pairs
measured TinyCoder pp512 345.0 / 343.0 / 342.9 and tg128 25.37 / 25.30 / 25.34;
llama.cpp pp512 2283 / 2363 / 2349 and tg128 90.71 / 90.79 / 90.43. The table
reports the means (spread: TinyCoder ±1.1 / ±0.04, llama.cpp ±39.9 / ±0.18).

## GPU Comparison (TinyCoder vs llama.cpp)

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1 | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2`, NVLink); batched prefill split, grouped int8 MoE for expert groups >= 8 tokens, full-attention prefill on device (Q/K/V projections, qwen35 Q/K RMSNorm+MRoPE, KV-cache store, GQA attention and sigmoid gate), device router, device-fused shared expert, per-expert exact path for smaller groups | 343.6 | 25.34 | llama.cpp (2 cards, `-ngl 99`) | **2331.4** | **90.64** |
