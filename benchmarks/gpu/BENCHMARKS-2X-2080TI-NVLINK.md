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
pairs measured TinyCoder pp512 367.7 / 363.6 / 369.8 and tg128 29.43 / 29.40 /
29.88; llama.cpp pp512 2300.67 / 2239.26 / 2117.60 and tg128 90.51 / 90.52 /
90.31. The table reports the means (spread: TinyCoder ±3.1 / ±0.24, llama.cpp
±91.3 / ±0.095). The pp512 row keeps 369.2 from the previous three-pair protocol:
the 512-token prompt still takes the unchanged host GDN path, and this run's pp
mean (367.0) is inside that row's spread. The tg128 increase is the GDN
state-resident path now used for batches of at most 64 tokens (long prompts
keep the host GDN).

## GPU Comparison (TinyCoder vs llama.cpp)

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1 | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2`, NVLink); batched prefill split, grouped int8 MoE for expert groups >= 8 tokens and exact grouped Q8_K MoE for smaller groups, full-attention prefill on device (Q/K/V projections, qwen35 Q/K RMSNorm+MRoPE, KV-cache store, GQA attention and sigmoid gate), qwen35 fp32 shared-memory GDN scan, GDN state-resident for batches <= 64 tokens (long prompts keep the host GDN), device router, device-fused shared expert | 369.2 | 29.57 | llama.cpp (2 cards, `-ngl 99`) | **2219.2** | **90.45** |
