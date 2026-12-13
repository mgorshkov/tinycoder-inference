# GigaChat3.1 and Nemotron-3.5-Bolt: what "support" requires

Both checkpoints are in `/data/models`, both load and run in llama.cpp (mainline, `build/bin/llama-cli`,
CPU), and neither is supported by this engine. The work is not the same size for the two.

## Nemotron-3.5-Bolt-E4B `Q4_K_M` — `gemma4`, new blocks inside an existing architecture

704 tensors, 42 blocks, hidden 2 560. Every block carries, beyond the plain transformer set this
engine already loads:

```
attn_q_norm, attn_k_norm            per-head RMS on q and k
inp_gate                            input gate on the block input
post_attention_norm, post_ffw_norm  extra RMS norms
layer_output_scale                  per-block scalar on the block output
```

and the model adds global per-layer input embeddings:

```
per_layer_token_embd  [10752, 262144]   type 8
per_layer_model_proj  [2560, 10752]
per_layer_proj_norm   [256]
```

plus `attention.shared_kv_layers = 18`, `key_length 512 / key_length_swa 256`, and a 42-entry
`sliding_window_pattern`. The current gemma4 loader reads only `attn_q/k/v/output`, `ffn_gate/up/down`
and the RMS norms, so it ran with those tensors ignored and died with a stack smash on the first
forward; it now refuses with a diagnostic instead (`e641b08`).

Estimated work: implement the per-layer input projection and slice, the input gate, QK-norm,
post-norms, layer-output scale, shared-KV and the sliding-window pattern in `ModelForward` (CPU) and
`GPUComputeForward` (CUDA); verify logits against `llama-cli` on the same prompt, then the text gate,
then two benchmark rows. Days, not hours — and the CPU and GPU paths are separate code.

## GigaChat3.1-10B-A1.8B `q6_K` — `deepseek2`, a new architecture

414 tensors, 26 blocks, hidden 1 536, and a different attention entirely. The
`Q4_K_M` checkpoint of the same model has the same architecture and shape and
runs through the same code; only the tensor types differ.

```
attention.key_length_mla = 192, kv_lora_rank = 512, key_length 576, value_length 512
attn_kv_a_mqa [1536, 576], attn_kv_a_norm [512], attn_k_b [128, 512, 32], attn_v_b [512, 192, 32]
expert_count 64, expert_used_count 4, expert_shared_count 1, expert_feed_forward_length 1280,
expert_gating_func 2, expert_weights_norm, ffn_gate/up/down 8960
```

That is MLA (a low-rank KV projection with its own norms and per-head expansion) plus DeepSeek-style
MoE with a shared expert. The engine has neither an MLA attention path nor a shared-expert router, so
this needs a new loader, a new CPU forward and a new CUDA forward with its own KV cache shape.

Estimated work: weeks at the pace this repo verifies things (bit-exact parity probes, decode-GEMV
parity, text gate on both CPU and GPU). It should not start before Nemotron lands, because it is the
same kind of work done once more with a harder attention.

## Reference and baselines

llama.cpp mainline is built at `~/git/llama.cpp/build/bin/llama-{bench,cli}` (CPU) and runs both
checkpoints, so every step above has a reference for logits and a baseline for the future table row.
No row may enter `BENCHMARKS-2080TI.md` or `BENCHMARKS-3090.md` until `text_gate.sh` passes on the
checkpoint in this engine — the rule that exists because a 9B row once ran for weeks on a path that
emitted noise.

## Reference semantics, read from llama.cpp `src/models/gemma4.cpp`

The per-layer input path is not a minor extra; it changes what the block input *is*:

1. `inp_per_layer` is built from a **separate** token-embedding table `per_layer_token_embd`
   (`n_embd_per_layer * n_layer` rows by `n_vocab`), scaled by `sqrt(n_embd_per_layer) / sqrt(2)`.
2. It is reshaped to `[n_embd_per_layer, n_layer, n_tokens]` and projected by
   `project_per_layer_inputs()` using `per_layer_model_proj` (`[n_embd, n_embd_per_layer*n_layer]`)
   plus the `per_layer_proj_norm` RMS over each slice.
3. Each block then applies `per_layer_inp_gate` (`[n_embd, n_embd_per_layer]`), `per_layer_proj`
   (`[n_embd_per_layer, n_embd]`) and `per_layer_post_norm`, and adds the result into its input.
4. The block itself adds `attn_q_norm`/`attn_k_norm` (per-head RMS), `post_attention_norm`,
   `post_ffw_norm`, `layer_output_scale`, and alternates full attention with a sliding-window
   attention whose head length is `key_length_swa` (256 here, against 512 for full layers).
5. `shared_kv_layers = 18` means the first 18 layers write the KV cache and later layers read it
   (`kv_source_impl[il] = n_layer_kv_from_start - (is_swa(il) ? 2 : 1)`), so the cache is indexed by
   *source* layer, not by the block being executed.

Each of those five points exists in the CPU forward and again in the CUDA forward, and the CUDA graph
captures the whole token step, so a per-layer input that is only implemented on the CPU leaves the GPU
path wrong rather than slow. That is why this lands as a feature branch with its own parity targets
rather than as a patch to the gemma4 loader.
