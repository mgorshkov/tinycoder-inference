# GLM-5.3-Flash CUDA path — plan and hardware condition

The CPU path is complete and gated (text gate PASS; CPU `pp16` 1.03, `tg1` 0.46
tok/s vs llama.cpp 2.17/0.72). This note is the CUDA plan. Nothing here has
been implemented or measured; the plan is written down so it is not rediscovered.

## Why this box cannot verify it

The checkpoint is 101.8 GB. The only GPU here is an RTX 2080 Ti, 11 GB, sm_75.
Even the smallest quantisations are ~93-109 GB, so no configuration fits one
card, and the engine has no GLM GPU kernels. A GLM CUDA path can only be
verified on:

- a multi-GPU host (4x80 GB or 8x48 GB is the realistic minimum for 2-bit, with
  expert sharding; FP8/BF16 needs ~8x80 GB), or
- a host with enough VRAM for a pruned/2-bit checkpoint plus expert streaming.

Committing GPU kernels here without that hardware would violate the rule that a
compute path ships with a parity probe and a measurement on the hardware it
claims.

## Kernels required (none exist)

1. **KDA layer** — depthwise causal conv (d_conv 4), L2-normalised q/k, decay
   gate `g`, beta, the delta-rule state update (128x128 per head, 64 heads),
   output RMSNorm + sigmoid gate. The state is per-sequence and must be
   checkpointed like the CPU path. Reuse the Qwen35 GDN scan shape where it
   matches; the gate construction differs (`-5*sigmoid(-A*.)`).
2. **MLA + sparse indexer** — absorbed `q_b/wk_b`/`wv_b` GEMMs, latent K cache,
   lightning-indexer pooled-key scoring, top-k pool mask, causal tail. The
   indexer's pooling is the part with no CPU-GPU twin.
3. **mHC** — RMSNorm over 4 streams, the 24-wide `hc_fn` matvec, Sinkhorn
   (20 iterations) on device, and the residual combine. Sinkhorn is small but
   latency-critical; a fused kernel per token is preferable.
4. **MoE** — 288 experts, top-8, sigmoid+bias routing, grouped GEMV/GEMM by
   selected expert. The engine's Inkling expert-streaming path is the closest
   existing code; the GLM expert tensors are IQ2_XXS/IQ3_XXS.
5. **Output** — lm_head is 154,880x4,096; on 11 GB it cannot be resident with
   the experts, so it streams or sits on a separate device.

## Data path

Weights stay quantised in host RAM (the CPU path's mmap layout). Decode reads
only the selected experts: ~18 GB of active parameters per token at 2 bit is
~4.5 GB, i.e. ~0.28 s over PCIe 4.0 x16 (16 GB/s) if streamed — slower than the
CPU path. Multi-GPU sharding (experts split by id) is the only configuration
that beats host RAM; a single 80 GB card does not hold the checkpoint.

## Verification sequence

1. GPU kernels for the tiny oracle: dense and sparse `--layers 8 --top-k 2
   --kpool 2`, identical top-5 and max |dlogit| < 1e-3 against the CPU path.
2. Real-geometry 4-block F32 oracle on one card, 1.9e-4 band.
3. A quantised real-dim model (Q4_K/Q5_K/IQ2_XXS), then the 101.8 GB checkpoint
   on the multi-GPU host; text gate (`scripts/glm5_gate.sh`) first, then a
   benchmark row in the matching GPU table.

No GPU row exists for GLM until step 3 passes on that card; the CPU table row is
the only published GLM number.

## Implemented 2026-12-08

The kernels, the `TINYCODER_GLM_CUDA=1` selection and the parity/timing results
for checkpoints that fit in 11 GB are recorded in
`2026-12-08-glm5-cuda-backend.md`.  The 101.8 GB checkpoint is still out of reach
of this box and no GLM GPU benchmark row exists.
