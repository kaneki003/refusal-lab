"""Direct logit attribution: how much did each component push a chosen output direction?"""
import torch

from rlab.analysis.decompose import residual_components


@torch.no_grad()
def final_ln_scale(model, cache):
    """The per-position number that the final LayerNorm divides by: sqrt(var + eps), shape [B, T, 1]."""
    resid = cache[f"blocks.{model.cfg.n_layer - 1}.hook_resid_post"]
    var = ((resid - resid.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1, keepdim=True)
    return torch.sqrt(var + model.cfg.eps)


@torch.no_grad()
def contribution(model, comp, scale, direction):
    """One component's push along `direction`.
    comp [B, D] (a vector at one position), scale [B, 1], direction [D]  ->  [B]."""
    centered = comp - comp.mean(dim=-1, keepdim=True)
    return ((centered / scale) * model.ln_final.w) @ direction


@torch.no_grad()
def dla(model, cache, direction, position=-1):
    """Direct logit attribution. `direction` is a [D] vector in unembedding space, for example
    W_E[token] (the logit of one token) or W_E[a] - W_E[b] (the logit DIFFERENCE between two tokens).

    Returns {component_name: tensor [B]}. The values add up EXACTLY to  ln_final(resid_post[last]) @ direction,
    which is the real logit (or logit difference) when `direction` is built from W_E rows."""
    scale = final_ln_scale(model, cache)[:, position]                      # [B, 1], frozen for all components
    out = {}
    parts = residual_components(cache, model.cfg.n_layer - 1)
    for name, comp in parts.items():
        out[name] = contribution(model, comp[:, position], scale, direction)
    bias = model.ln_final.b @ direction                                    # the final LayerNorm's own shift
    out["ln_final_bias"] = bias.expand(scale.shape[0]).clone()
    return out