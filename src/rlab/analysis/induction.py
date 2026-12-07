"""Induction heads: a small circuit we can find, measure and switch off."""
import torch


def repeated_random_tokens(batch, half_len, vocab_size=50257, bos_id=50256, seed=0):
    """[BOS, s1..sn, s1..sn] with random s. Returns [batch, 1 + 2 * half_len].
    The first copy cannot be predicted; the second copy can, but only by 'looking back' (induction)."""
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(0, vocab_size - 1, (batch, half_len), generator=g)
    bos = torch.full((batch, 1), bos_id, dtype=torch.long)
    return torch.cat([bos, seq, seq], dim=1)


def per_token_loss(logits, tokens):
    """Cross-entropy of predicting token t+1 from position t. Returns [B, T-1]."""
    log_probs = logits[:, :-1].log_softmax(dim=-1)
    return -log_probs.gather(-1, tokens[:, 1:].unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def repeat_losses(model, tokens, half_len):
    """(mean loss on the first copy, mean loss on the second copy)."""
    losses = per_token_loss(model(tokens), tokens)         # losses[:, j] predicts tokens[:, j + 1]
    n = half_len
    return losses[:, :n].mean().item(), losses[:, n:2 * n].mean().item()


def score_from_pattern(pattern, half_len):
    """Induction score of every head from attention patterns [B, H, T, T] -> [H].
    For a query in the second copy (token s_k at position n + k), an induction head attends to position
    k + 1: the token that FOLLOWED the earlier s_k. Score = average attention paid to exactly that key."""
    n = half_len
    q = torch.arange(n + 1, 2 * n)           # second-copy positions n+1 .. 2n-1
    k = q - n + 1
    return pattern[:, :, q, k].mean(dim=(0, 2))


@torch.no_grad()
def induction_scores(model, tokens, half_len):
    """Returns [n_layer, n_head]."""
    names = [f"blocks.{i}.attn.hook_pattern" for i in range(model.cfg.n_layer)]
    _, cache = model.run_with_cache(tokens, names=names)
    return torch.stack([score_from_pattern(cache[n], half_len) for n in names])


def head_ablation_hooks(model, heads):
    """Hooks (for `with model.hooks(...)`) that zero the output of chosen heads.
    heads: list of (layer, head). Zeroing is applied to hook_z, before W_O mixes the heads."""
    d_head = model.cfg.d_model // model.cfg.n_head
    by_layer = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)
    hooks = {}
    for layer, chosen in by_layer.items():
        def fn(z, hook_point, chosen=chosen):
            z = z.clone()
            for h in chosen:
                z[..., h * d_head:(h + 1) * d_head] = 0.0
            return z
        hooks[f"blocks.{layer}.attn.hook_z"] = fn
    return hooks