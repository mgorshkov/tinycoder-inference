"""exllamav3 reference benchmark, same protocol as tinycoder_bench:
   512-token prefill (pp512) and 128-token greedy decode (tg128), seq=1 batch.
"""
import glob
import os
import sys
import time

import torch
from exllamav3 import Cache, Config, Model, Tokenizer, GreedySampler

# exllamav3 1.6.6 calls Tokenizer.no_truncation() and no_padding() on the
# Hugging Face tokenizer; tokenizers 1.0 removed both, so an unpinned install
# fails deep in Tokenizer.from_config(). AGENTS pins tokenizers==0.23.3; fail
# here with that fix instead.
from tokenizers import Tokenizer as HFTokenizer

if not (
    hasattr(HFTokenizer, "no_truncation")
    and hasattr(HFTokenizer, "no_padding")
):
    raise SystemExit(
        "exllamav3 1.6.6 needs tokenizers < 1.0 (pin tokenizers==0.23.3); "
        "the installed tokenizers lacks no_truncation()/no_padding()"
    )

# exllamav3 1.6.6's sm_75 prefill shortcut launches its Triton KV-cache update
# (triton_paged._paged_kv_update) without entering the query-device guard, so on
# a layer split the card-1 launch runs with card 0 current and Triton rejects the
# pointers ("Pointer argument cannot be accessed from Triton"). Enter the
# tensors' device context around that update; every other call site already
# does, and patching the update covers callers that imported the prefill
# function directly.
from exllamav3.modules.attention_fn import triton_paged

_paged_kv_update = triton_paged._paged_kv_update


def _paged_kv_update_on_k_device(k, v, k_cache, *args, **kwargs):
    with torch.cuda.device(k.device):
        return _paged_kv_update(k, v, k_cache, *args, **kwargs)


triton_paged._paged_kv_update = _paged_kv_update_on_k_device

MODEL = sys.argv[1] if len(sys.argv) > 1 else \
    "/data/models/qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw"
PP, TG = 512, 128
MAXLEN = 1024
GIB = 1024 ** 3
# The two-card layer split is pinned by explicit device budgets instead of
# autosplit: autosplit leaves a checkpoint that fits one 22 GB card entirely on
# card 0. Card 0 is capped at 45% of the checkpoint's weight bytes so the loader
# has to move the remaining layers to card 1; card 1 is bounded by the whole
# checkpoint, which only leaves room for its measured transients because card
# 0's cap is what produces the split. A single visible card keeps the previous
# autosplit default (no explicit budget): a checkpoint-file-size cap exists
# only to force the two-card split, and would be tight headroom for the weights
# plus cache and transients on one card.
CARD0_FRACTION = 0.45


def checkpoint_weight_bytes(path):
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise SystemExit(f"no safetensors files under {path}")
    return sum(os.path.getsize(f) for f in files)


def device_budgets(path):
    """exllamav3 use_per_device budgets, or None to keep one-card autosplit."""
    count = torch.cuda.device_count()
    if count < 1:
        raise SystemExit("no CUDA devices")
    if count == 1:
        return None
    weight_bytes = checkpoint_weight_bytes(path)
    budgets = [CARD0_FRACTION * weight_bytes, weight_bytes]
    budgets += [0.0] * (count - 2)
    return [budget / GIB for budget in budgets]


def sync_all_devices():
    # The forward can leave work running on card 1, so every device the
    # split used must be synchronised, not just the current one.
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


config = Config.from_directory(MODEL)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=MAXLEN)
model.load(
    tensor_p=False,
    use_per_device=device_budgets(MODEL),
    progressbar=False,
    max_chunk_size=MAXLEN,
)
for i in range(torch.cuda.device_count()):
    print(
        f"TWOCARD exl3 device={i} bytes={torch.cuda.memory_allocated(i)}",
        flush=True,
    )
tok = Tokenizer.from_config(config)
sampler = GreedySampler()
print(f"loaded: {MODEL}", flush=True)

text = "The quick brown fox jumps over the lazy dog. " * 200
ids = tok.encode(text, encode_special_tokens=True)[:PP]
ids = ids[:, :PP].to("cuda")
assert ids.shape[-1] == PP, ids.shape

def params(past):
    return {
        "attn_mode": "flash_attn",
        "cache": cache,
        "past_len": past,
        "batch_shape": (1, MAXLEN),
    }

# Single timed prefill per process (the cache has no reset API; the callers run
# this script three times, matching the 3-run protocol used for tinycoder).
p = params(0)
sync_all_devices()
t0 = time.time()
model.prefill(input_ids=ids, params=p)
sync_all_devices()
pp_s = time.time() - t0

rs = p.get("recurrent_states")
nxt = ids[:, -1:]
past = PP
out_ids = []
sync_all_devices()
t0 = time.time()
for _ in range(TG):
    q = params(past)
    if rs is not None:
        q["recurrent_states"] = rs
    logits = model.forward(input_ids=nxt, params=q)
    nxt = sampler.forward(logits, tokenizer=tok).reshape(1, 1)
    out_ids.append(int(nxt[0, 0]))
    past += 1
sync_all_devices()
tg_s = time.time() - t0

print("SAMPLE: " + repr(tok.decode(torch.tensor(out_ids))) )
print(f"RESULT pp{PP} | {PP / pp_s:8.1f} tok/s ({pp_s * 1000:7.1f} ms)")
print(f"RESULT tg{TG} | {TG / tg_s:8.2f} tok/s ({tg_s * 1000:7.1f} ms)")
