# Two-card RTX 2080 Ti (NVLink): Qwen4-35B-A3B expert split

Hardware: 2 x RTX 2080 Ti (22 GB, sm_75), driver 595.112.07, CUDA runtime 12.4,
2-link NVLink bridge (2 x 25.781 GB/s; measured P2P copy 47.0 GB/s each way).
Build: Release, sm_75, `TINYCODER_GPUS=2` opt-in.

Protocol: `tinycoder_bench --model <part1> --gpu --n-prompts 512 --n-gen 128
--reps 1 --threads 36`, default environment unless stated. llama.cpp baseline:
`llama-bench -m <part1> -p 512 -n 128 -t 36 -ngl 99 -r 1` on both cards (CUDA
build `79513e8f`, all layers and experts on the GPUs). Three serial repetitions
per arm, alternating arms, default environment, text gate PASS on the same
tree and checkpoint before the row was written.

## Results (Qwen4-35B-A3B IQ4_XS, both cards on PCIe 3.0 x16, NVLink link)

| Metric | TinyCoder, 1 card | TinyCoder, 2 cards (`TINYCODER_GPUS=2`) | llama.cpp, 2 cards |
|---|---|---|---|
| pp512 | 160.6 (160.2-160.8) | 159.6 (159.5-159.8) | **2206.7** (2144.8-2241.8) |
| tg128 | 5.67 (5.06-6.86) | 11.76 (11.71-11.82) | **90.76** (90.50-90.89) |

- TinyCoder is 2.07x faster on decode with two cards; prefill is unchanged
  (the split covers decode only; the batched prefill path is single-card).
- TinyCoder is far behind llama.cpp on this MoE (both metrics). The row is
  published because the gate is green, not because it is competitive.
- The one-card `tg128` spread (5.06-6.86) is PLE host stalls; the two-card
  numbers were tight because the split halves the expert phase.
- TinyCoder default environment = speculative decoding on; the split runs on
  both no-draft single-token steps and small verification batches (N <= 8).
- Physics: 29.83 GiB = 32.0 GB; TinyCoder 2-card decode implies at most
  32.0 x 11.76 = 376 GB/s over the whole file (61% of one card's 616 GB/s roof;
  each card reads about half), so the number is possible. llama.cpp's
  90.76 tok/s implies 2.9 TB/s over the whole file, above both cards' combined
  1232 GB/s roof; that is not impossible for this MoE because only the active
  experts (~3 B params) are read per token, so the full-file figure is an upper
  bound that overstates the real traffic on both engines.
