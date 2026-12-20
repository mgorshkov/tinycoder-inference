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
measured TinyCoder pp512 293.6 / 295.3 / 292.8 and tg128 24.39 / 24.43 / 24.31;
llama.cpp pp512 2269 / 2357 / 2354 and tg128 90.82 / 90.71 / 90.13. The table
reports the means (spread: TinyCoder ±1.25 / ±0.06, llama.cpp ±43.9 / ±0.35).

## GPU Comparison (TinyCoder vs llama.cpp)

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1 | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2`, NVLink); batched prefill split, grouped int8 MoE for expert groups >= 8 tokens, GPU full-attention prefill via the qwen35 GQA kernel, device-fused shared expert, per-expert path for smaller groups | 293.9 | 24.38 | llama.cpp (2 cards, `-ngl 99`) | **2326.5** | **90.55** |
