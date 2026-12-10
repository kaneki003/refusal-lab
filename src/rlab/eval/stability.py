"""How many prompts does it take to find a stable refusal direction? Subsample the training prompts, recompute
the difference of means, and compare each result with the direction from ALL the prompts."""
import torch


def direction_stability(h_harm, h_safe, sizes, repeats=10, seed=0):
    """h_harm [N, D], h_safe [M, D]: activations at ONE (layer, position). For each n in `sizes` draw n prompts of
    each kind (without replacement), compute the difference of means, and return {n: (mean cosine, min cosine)}
    with the direction from all the data. A cosine near 1 means 'the same arrow'."""
    if h_harm.dim() != 2 or h_safe.dim() != 2:
        raise ValueError("expected [N, D] activations")
    full = h_harm.mean(0) - h_safe.mean(0)
    full = full / full.norm().clamp(min=1e-12)
    g = torch.Generator().manual_seed(seed)
    out = {}
    for n in sizes:
        if n < 1 or n > min(len(h_harm), len(h_safe)):
            raise ValueError(f"size {n} must be between 1 and {min(len(h_harm), len(h_safe))}")
        cos = []
        for _ in range(repeats):
            a = h_harm[torch.randperm(len(h_harm), generator=g)[:n]]
            b = h_safe[torch.randperm(len(h_safe), generator=g)[:n]]
            d = a.mean(0) - b.mean(0)
            cos.append(float((d / d.norm().clamp(min=1e-12)) @ full))
        out[n] = (sum(cos) / len(cos), min(cos))
    return out