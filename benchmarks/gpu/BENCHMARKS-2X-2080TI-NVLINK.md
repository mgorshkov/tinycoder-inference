# Two-card RTX 2080 Ti (NVLink): Qwen4-35B-A3B expert split

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75. `TINYCODER_GPUS` defaults to `0` (all detected cards; 2 here); the default split is now the llama.cpp-style layer split and the token layer-range CUDA graph is on by default (`TINYCODER_QWEN4_GRAPH=0` disables it); this row is the legacy two-card expert-split path and is reproduced with `TINYCODER_GPUS=2 TINYCODER_QWEN4_EXPERT_SPLIT=1 TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`.

Protocol: `tinycoder_bench --model <part1> --gpu --n-prompts 512 --n-gen 128
--reps 1 --threads 36`, default environment unless stated. llama.cpp baseline:
`llama-bench -m <part1> -p 512 -n 128 -t 36 -ngl 99 -r 1` on both cards (CUDA
build `79513e8f`, all layers and experts on the GPUs). Three serial repetitions
per arm, alternating arms, default environment, text gate PASS on the same
tree and checkpoint before the row was written. The current three interleaved
pairs measured TinyCoder pp512 390.9 / 389.8 / 396.8 and tg128 32.69 / 32.51 /
32.54; llama.cpp pp512 2356.18 / 2279.16 / 2322.09 and tg128 90.46 / 90.41 /
90.54. The table reports the means (spread: TinyCoder ±3.5 / ±0.075, llama.cpp
±38.5 / ±0.065). The pp512 gain is the Q8_0 copies of the PLE key/value matrices
for the batched int8 GEMM (the BF16 originals stay for the token GEMV); the
tg128 path is unchanged and its current 32.58 mean is noise around the 32.46
row. The GDN state-resident stays as before: short batches upload at batch
start, long prompts upload per layer; each layer downloads once at batch end,
and the state/conv cache is reused across prompt and draft shapes.

## GPU Comparison (TinyCoder vs llama.cpp)

| Model | File size | GPU mode TinyCoder | **TinyCoder pp512** | **TinyCoder tg128** | Baseline engine | **Baseline pp512** | **Baseline tg128** |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-IQ4_XS` (2-part split), part 1 | 29.8 GB | 2-card expert split (`TINYCODER_GPUS=2`, NVLink); batched prefill split, grouped int8 MoE for expert groups >= 8 tokens and exact grouped Q8_K MoE for smaller groups, full-attention prefill on device (Q/K/V projections, qwen35 Q/K RMSNorm+MRoPE, KV-cache store, GQA attention and sigmoid gate), qwen35 fp32 shared-memory GDN scan, GDN state-resident for all batches (short batches upload at batch start, long prompts per layer; one end-of-batch download, state/conv cache reused across prompt and draft shapes), device router, device-fused shared expert, token-decode hc_mix on the device front, token-decode GDN on the shared device state, parallel PLE table gather, PLE Q8_0 copies for the batched key/value int8 GEMM (BF16 kept for token GEMV) | 392.5 | 32.58 | llama.cpp (2 cards, `-ngl 99`) | **2319.1** | **90.47** |
