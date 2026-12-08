"""Greedy text generation with our own model, with optional hooks. No KV cache: simple but slow."""
from contextlib import nullcontext

import torch


def greedy_generate(model, ids, max_new_tokens=32, stop=(), hooks=None):
    """ids: LongTensor [1, T]. Returns the list of NEW token ids (stops after emitting a stop id).
    hooks: optional {hook_name: fn} dict, active for the whole generation (see HookedModel.hooks)."""
    if ids.dim() != 2 or ids.shape[0] != 1:
        raise ValueError("greedy_generate takes ONE prompt of shape [1, T]")
    context = model.hooks(hooks) if hooks else nullcontext()
    out = ids.clone()
    new = []
    with torch.no_grad(), context:
        for _ in range(max_new_tokens):
            next_id = int(model(out)[0, -1].argmax())
            new.append(next_id)
            out = torch.cat([out, torch.tensor([[next_id]], dtype=out.dtype)], dim=1)
            if next_id in stop:
                break
    return new


def generate_texts(model, tokenizer, token_ids_list, max_new_tokens=24, stop=(), hooks=None):
    """Generate for each prompt in a list of [1, T] tensors; returns list of decoded strings."""
    texts = []
    for ids in token_ids_list:
        new = greedy_generate(model, ids, max_new_tokens, stop, hooks)
        texts.append(tokenizer.decode(new, skip_special_tokens=True))
    return texts