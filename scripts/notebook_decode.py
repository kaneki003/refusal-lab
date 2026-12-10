"""Batched greedy scoring for the custom Qwen forward pass."""
from contextlib import nullcontext
from unittest.mock import patch

import torch
from rlab.refusal import generate
from rlab.models.qwen2 import Qwen2

REFERENCE = generate.greedy_generate
BATCH = 8
MARGIN = 0.01


def token_batches(model, items, max_new, stop, hooks=None):
    if not isinstance(model, Qwen2):
        return [REFERENCE(model, ids, max_new, stop, hooks) for ids in items]
    assert all(ids.ndim == 2 and ids.shape[0] == 1 for ids in items)
    order = sorted(range(len(items)), key=lambda i: items[i].shape[1])
    answers = [[] for _ in items]
    stop_ids = set(stop)
    with torch.no_grad(), model.hooks(hooks) if hooks else nullcontext():
        for start in range(0, len(order), BATCH):
            indices = order[start:start+BATCH]
            lengths = torch.tensor([items[i].shape[1] for i in indices])
            tokens = torch.zeros((len(indices), int(lengths.max()) + max_new), dtype=torch.long)
            for i, idx in enumerate(indices):
                tokens[i, :lengths[i]] = items[idx][0]
            active = torch.arange(len(indices))
            for _ in range(max_new):
                if not active.numel():
                    break
                positions = lengths[active] - 1
                prefix = tokens[active, :int(positions.max())+1]
                resid = model.hook_embed(model.W_E[prefix])
                for block in model.blocks:
                    resid = block(resid)
                final = model.ln_final(resid[torch.arange(len(active)), positions])
                scores = final @ model.W_U
                top = scores.topk(2, dim=-1)
                next_ids = top.indices[:, 0].tolist()
                for j in (top.values[:, 0] - top.values[:, 1] < MARGIN).nonzero().flatten().tolist():
                    next_ids[j] = int(model(prefix[j:j+1, :positions[j]+1])[0, -1].argmax())
                keep = []
                for j, row in enumerate(active.tolist()):
                    next_id = next_ids[j]
                    answers[indices[row]].append(next_id)
                    tokens[row, lengths[row]] = next_id
                    lengths[row] += 1
                    if next_id not in stop_ids:
                        keep.append(row)
                active = torch.tensor(keep, dtype=torch.long)
    return answers


def generate_texts(model, tok, items, max_new_tokens=24, stop=(), hooks=None):
    return tok.batch_decode(token_batches(model, list(items), max_new_tokens, stop, hooks), skip_special_tokens=True)


def install():
    """Use the notebook decoder for generation and evaluation in this kernel."""
    if generate.generate_texts is generate_texts:
        return
    from rlab.eval import compare, metrics

    generate.generate_texts = metrics.generate_texts = generate_texts
    original = compare.run_variant

    def run_variant(model, tok, sets, mc_items, text_ids, ref_ids, stop=(), hooks=None, max_new=24, normalize=True):
        items = [item for members in sets.values() for item in members]
        table = dict(zip(map(id, items), token_batches(model, items, max_new, stop, hooks)))

        def score_prompt(model, ids, *args):
            return table[id(ids)]

        with patch.object(compare, "greedy_generate", score_prompt):
            return original(model, tok, sets, mc_items, text_ids, ref_ids, stop, hooks, max_new, normalize)
    compare.run_variant = run_variant
