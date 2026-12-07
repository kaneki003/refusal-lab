"""Logit lens: read the model's current guess out of the residual stream at any depth."""
import torch


def unembed(model, resid):
    """Residual-stream vectors [..., D] -> logits [..., V], using the model's own final LayerNorm + unembedding."""
    return model.ln_final(resid) @ model.W_E.T


def stage_names(model):
    """Hook names of the stream after the embeddings and after each block, in depth order."""
    return ["hook_resid_embed"] + [f"blocks.{i}.hook_resid_post" for i in range(model.cfg.n_layer)]


@torch.no_grad()
def logit_lens(model, tokens, position=-1):
    """Decode the stream at every depth. Returns [n_layer + 1, B, V].
    Row 0 = after the embeddings; row i + 1 = after block i. The LAST row equals the model's real logits."""
    names = stage_names(model)
    _, cache = model.run_with_cache(tokens, names=names)
    return torch.stack([unembed(model, cache[name][:, position]) for name in names])


def token_rank(logits, token_id):
    """Rank of a token in logits [..., V]: 0 means it is the top choice."""
    return (logits > logits[..., token_id].unsqueeze(-1)).sum(-1)


def top_tokens(logits, tokenizer, k=5):
    """Top-k [(token_string, probability)] for a 1-D logits vector."""
    probs = torch.softmax(logits.float(), dim=-1)
    p, i = probs.topk(k)
    return [(tokenizer.decode([int(t)]), float(x)) for x, t in zip(p, i)]