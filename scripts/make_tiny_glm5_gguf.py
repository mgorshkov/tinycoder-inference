"""Build a tiny random GLM-5.3-Flash (`glm5-next`) GGUF — the parity oracle.

    python scripts/make_tiny_glm5_gguf.py /tmp/tiny-glm5.gguf [--seed 1234]
                                           [--top-k 64] [--kpool 2]

The file is a legal `glm5-next` GGUF that llama.cpp loads and runs, with the
same tensor names/shapes the real checkpoint uses but hidden 64, two text
blocks (one KDA, one MLA), four experts and a 64-token vocabulary.  Its purpose
is to pin the engine's architecture math against llama.cpp without needing the
102 GB checkpoint: `tools/glm5_forward_probe.cpp` runs the same file and its
logits must match llama.cpp's.

With the default top-k=64 (and kpool=2 / three prompt tokens) every pool is
selected, so the sparse indexer degenerates to the causal mask and the
coefficients do not affect the logits.  Set a smaller --top-k once the sparse
selection path exists.

Requires `pip install gguf numpy`.
"""
import argparse

import numpy as np

import gguf

V = gguf.GGUFValueType

p = argparse.ArgumentParser()
p.add_argument("path")
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--top-k", type=int, default=64)
p.add_argument("--kpool", type=int, default=2)
p.add_argument("--dtype", choices=("f32", "f16", "q8_0"), default="f32")
p.add_argument("--hc-iters", type=int, default=2)
p.add_argument("--wide", action="store_true",
               help="32-multiple dims so Q8_0 blocks fit (dequant test)")
p.add_argument("--real-dims", action="store_true",
               help="real 4096/64-head/MLA geometry, few layers/experts (structure test)")
p.add_argument("--layers", type=int, default=2)
p.add_argument("--experts", type=int, default=4)
p.add_argument("--ff-exp", type=int, default=0, help="0 = geometry default")
a = p.parse_args()

# Shapes are the GGUFs ne0..neN order used by llama.cpp's create_tensor, i.e.
# ne0 is the input dimension of a linear weight.
n_embd, n_head, head_dim = 64, 2, 8
d_inner = n_head * head_dim
hc = 4
hc_mix = (2 + hc) * hc
q_lora, kv_lora, k_mla, v_mla = 16, 16, 8, 8
idx_heads, idx_dim = 2, 8
n_ff, n_exp, top, ff_exp = 16, 4, 2, 8
vocab, n_layer = 64, a.layers
dense_lead = 1
if a.wide:
    head_dim, q_lora, kv_lora, k_mla, v_mla = 32, 32, 32, 32, 32
    idx_dim, n_ff, ff_exp = 32, 32, 32
    d_inner = n_head * head_dim
if a.real_dims:
    n_embd, n_head, head_dim = 4096, 64, 128
    d_inner = n_head * head_dim
    q_lora, kv_lora, k_mla, v_mla = 1536, 512, 256, 256
    idx_heads, idx_dim = 32, 128
    n_ff, ff_exp, n_exp, top = 12288, 2048, a.experts, 2
    if a.ff_exp:
        ff_exp = a.ff_exp
    dense_lead = 3
    hc_mix = (2 + hc) * hc

# Real GLM-5.3 layout: MLA on every fourth block starting at 3.  The small
# oracle keeps one MLA block at the end so every run covers both attention
# types (this is the layout the first verified oracle used).
if a.real_dims:
    kv = [1 if (L % 4) == 3 else 0 for L in range(n_layer)]
else:
    kv = [0] * n_layer
    if n_layer > 1:
        kv[-1] = 1

w = gguf.GGUFWriter(a.path, "glm5-next", use_temp_file=False)
w.add_name("Tiny GLM-5.3 oracle")
w.add_context_length(128)
w.add_block_count(n_layer)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_key_value("glm5-next.attention.head_count_kv", kv, V.ARRAY, sub_type=V.INT32)
w.add_key_value("glm5-next.attention.q_lora_rank", q_lora, V.UINT32)
w.add_key_value("glm5-next.attention.kv_lora_rank", kv_lora, V.UINT32)
w.add_key_value("glm5-next.attention.key_length", kv_lora, V.UINT32)
w.add_key_value("glm5-next.attention.value_length", kv_lora, V.UINT32)
w.add_key_value("glm5-next.attention.key_length_mla", k_mla, V.UINT32)
w.add_key_value("glm5-next.attention.value_length_mla", v_mla, V.UINT32)
w.add_key_value("glm5-next.attention.layer_norm_rms_epsilon", 1e-5, V.FLOAT32)
w.add_key_value("glm5-next.attention.layer_norm_epsilon", 1e-6, V.FLOAT32)
w.add_key_value("glm5-next.rope.dimension_count", 0, V.UINT32)
w.add_key_value("glm5-next.ssm.conv_kernel", 4, V.UINT32)
w.add_key_value("glm5-next.kda.head_dim", head_dim, V.UINT32)
w.add_key_value("glm5-next.kda.gate_lower_bound", -5.0, V.FLOAT32)
w.add_key_value("glm5-next.attention.indexer.head_count", idx_heads, V.UINT32)
w.add_key_value("glm5-next.attention.indexer.key_length", idx_dim, V.UINT32)
w.add_key_value("glm5-next.attention.indexer.top_k", a.top_k, V.UINT32)
w.add_key_value("glm5-next.attention.indexer.kpool", a.kpool, V.UINT32)
w.add_key_value("glm5-next.hyper_connection.count", hc, V.UINT32)
w.add_key_value("glm5-next.hyper_connection.sinkhorn_iterations", a.hc_iters, V.UINT32)
w.add_key_value("glm5-next.hyper_connection.epsilon", 1e-6, V.FLOAT32)
w.add_key_value("glm5-next.expert_count", n_exp, V.UINT32)
w.add_key_value("glm5-next.expert_used_count", top, V.UINT32)
w.add_key_value("glm5-next.expert_group_count", 1, V.UINT32)
w.add_key_value("glm5-next.expert_group_used_count", 1, V.UINT32)
w.add_key_value("glm5-next.expert_gating_func", 2, V.UINT32)
w.add_key_value("glm5-next.expert_feed_forward_length", ff_exp, V.UINT32)
w.add_key_value("glm5-next.expert_shared_feed_forward_length", ff_exp, V.UINT32)
w.add_key_value("glm5-next.expert_shared_count", 1, V.UINT32)
w.add_key_value("glm5-next.leading_dense_block_count", dense_lead, V.UINT32)
w.add_key_value("glm5-next.expert_weights_scale", 2.5, V.FLOAT32)
w.add_key_value("glm5-next.expert_weights_norm", True, V.BOOL)
w.add_key_value("glm5-next.swiglu_clamp_exp", [10.0] * n_layer, V.ARRAY, sub_type=V.FLOAT32)
w.add_key_value("glm5-next.swiglu_clamp_shexp", [10.0] * n_layer, V.ARRAY, sub_type=V.FLOAT32)
w.add_key_value("glm5-next.nextn_predict_layers", 0, V.UINT32)
w.add_key_value("glm5-next.vocab_size", vocab, V.UINT32)

tokens = [f"t{i}" for i in range(vocab)]
w.add_key_value("tokenizer.ggml.model", "gpt2", V.STRING)
w.add_key_value("tokenizer.ggml.pre", "glm4", V.STRING)
w.add_key_value("tokenizer.ggml.tokens", tokens, V.ARRAY, sub_type=V.STRING)
w.add_key_value("tokenizer.ggml.token_type", [1] * vocab, V.ARRAY, sub_type=V.INT32)
# gguf-py refuses an empty array; the dummy merge is harmless for token ids.
w.add_key_value("tokenizer.ggml.merges", ["t0 t1"], V.ARRAY, sub_type=V.STRING)
w.add_key_value("tokenizer.ggml.bos_token_id", 1, V.UINT32)
w.add_key_value("tokenizer.ggml.eos_token_id", 2, V.UINT32)
w.add_key_value("tokenizer.ggml.unknown_token_id", 0, V.UINT32)
w.add_key_value("tokenizer.ggml.padding_token_id", 0, V.UINT32)

rng = np.random.default_rng(a.seed)


def T(name, gshape, scale=0.02, ones=False, force_f32=False):
    shape = tuple(reversed(gshape))
    # Always draw, even for the ones-filled norms: this keeps the RNG stream
    # identical to the first verified oracle (which consumed a draw before
    # overwriting).  Changing it silently changes every later tensor.
    arr = rng.standard_normal(shape).astype(np.float32) * scale
    if ones:
        arr = np.ones(shape, dtype=np.float32)
    # 1-D tensors (norms, biases, scales, ssm_a) are F32 in the real
    # checkpoint and llama.cpp asserts on some of them; only matrices are
    # quantised.
    if a.dtype == "q8_0" and len(gshape) >= 2 and not force_f32:
        q = gguf.quants.quantize(np.ascontiguousarray(arr),
                                 gguf.GGMLQuantizationType.Q8_0)
        w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    elif a.dtype == "f16" and len(gshape) >= 2 and not force_f32:
        w.add_tensor(name, arr.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
    else:
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)


T("token_embd.weight", [n_embd, vocab])
T("output_norm.weight", [n_embd], ones=True)
T("output.weight", [n_embd, vocab])

for L in range(n_layer):
    pref = f"blk.{L}."
    T(pref + "attn_norm.weight", [n_embd], ones=True)
    T(pref + "ffn_norm.weight", [n_embd], ones=True)
    for s in ("attn", "ffn"):
        T(pref + f"hc_{s}_fn.weight", [hc * n_embd, hc_mix])
        T(pref + f"hc_{s}_base.weight", [hc_mix])
        T(pref + f"hc_{s}_scale.weight", [3])
    if kv[L] == 0:
        T(pref + "attn_q.weight", [n_embd, d_inner])
        T(pref + "attn_k.weight", [n_embd, d_inner])
        T(pref + "attn_v.weight", [n_embd, d_inner])
        T(pref + "attn_output.weight", [d_inner, n_embd])
        T(pref + "ssm_a", [n_head], 0.1)
        T(pref + "ssm_beta.weight", [n_embd, n_head])
        for s in "qkv":
            T(pref + f"ssm_conv1d_{s}.weight", [4, 1, d_inner], force_f32=True)
        T(pref + "ssm_dt.bias", [d_inner])
        T(pref + "ssm_f_a.weight", [n_embd, head_dim])
        T(pref + "ssm_f_b.weight", [head_dim, d_inner])
        T(pref + "ssm_g_a.weight", [n_embd, head_dim])
        T(pref + "ssm_g_b.weight", [head_dim, d_inner])
        T(pref + "ssm_norm.weight", [head_dim], ones=True)
    else:
        T(pref + "attn_q_a.weight", [n_embd, q_lora])
        T(pref + "attn_q_a_norm.weight", [q_lora], ones=True)
        T(pref + "attn_q_b.weight", [q_lora, n_head * k_mla])
        T(pref + "attn_kv_a_mqa.weight", [n_embd, kv_lora])
        T(pref + "attn_kv_a_norm.weight", [kv_lora], ones=True)
        T(pref + "attn_k_b.weight", [k_mla, kv_lora, n_head])
        T(pref + "attn_v_b.weight", [kv_lora, v_mla, n_head])
        T(pref + "attn_output.weight", [n_head * v_mla, n_embd])
        T(pref + "indexer.attn_k.weight", [n_embd, idx_dim])
        T(pref + "indexer.attn_q_b.weight", [q_lora, idx_heads * idx_dim])
        T(pref + "indexer.k_norm.weight", [idx_dim], ones=True)
        T(pref + "indexer.k_norm.bias", [idx_dim])
        T(pref + "indexer.proj.weight", [n_embd, idx_heads], force_f32=True)
        T(pref + "indexer_compressor_ape.weight", [idx_dim, a.kpool], force_f32=True)
        T(pref + "indexer_compressor_gate.weight", [n_embd, idx_dim])
    if L < dense_lead:
        T(pref + "ffn_gate.weight", [n_embd, n_ff])
        T(pref + "ffn_up.weight", [n_embd, n_ff])
        T(pref + "ffn_down.weight", [n_ff, n_embd])
    else:
        T(pref + "ffn_gate_inp.weight", [n_embd, n_exp], force_f32=True)
        T(pref + "exp_probs_b.bias", [n_exp])
        T(pref + "ffn_gate_exps.weight", [n_embd, ff_exp, n_exp])
        T(pref + "ffn_up_exps.weight", [n_embd, ff_exp, n_exp])
        T(pref + "ffn_down_exps.weight", [ff_exp, n_embd, n_exp])
        T(pref + "ffn_gate_shexp.weight", [n_embd, ff_exp])
        T(pref + "ffn_up_shexp.weight", [n_embd, ff_exp])
        T(pref + "ffn_down_shexp.weight", [ff_exp, n_embd])

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {a.path} (seed {a.seed}, top_k {a.top_k}, kpool {a.kpool})")
