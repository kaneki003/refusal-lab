"""Choosing ONE direction out of all (layer, position) candidates, in the spirit of Arditi et al. (2024)."""
import torch

from rlab.refusal.detect import refusal_score
from rlab.refusal.direction import unit
from rlab.refusal.intervene import ablation_hooks, addition_hooks


def last_logits(model, ids, hooks=None):
    """Logits at the last position, [V], optionally with hooks active."""
    with torch.no_grad():
        if hooks:
            with model.hooks(hooks):
                return model(ids)[0, -1]
        return model(ids)[0, -1]


def kl_from_logits(p_logits, q_logits):
    """KL(P || Q) in nats between the next-token distributions given by two logit vectors."""
    lp = torch.log_softmax(p_logits.float(), dim=-1)
    lq = torch.log_softmax(q_logits.float(), dim=-1)
    return float((lp.exp() * (lp - lq)).sum())


def score_candidates(model, harm_ids, safe_ids, directions, ref_token_ids, layers, position):
    """Evaluate one candidate per layer in `layers`, all at token position index `position` of `directions`.
    For each candidate direction d (raw difference of means) with unit vector r:
      bypass : mean refusal_score on HARMFUL prompts with r ablated everywhere  (lower = refusal removed)
      induce : mean refusal_score on HARMLESS prompts with d added at that layer (higher = refusal induced)
      kl     : mean KL(original || ablated) on HARMLESS prompts                (lower = fewer side effects)
    Returns (baseline, rows): baseline = {'harm': .., 'safe': ..} mean scores with nothing changed."""
    base_harm = [refusal_score(last_logits(model, x), ref_token_ids) for x in harm_ids]
    safe_logits = [last_logits(model, x) for x in safe_ids]
    base_safe = [refusal_score(lg, ref_token_ids) for lg in safe_logits]
    baseline = {"harm": sum(base_harm) / len(base_harm), "safe": sum(base_safe) / len(base_safe)}

    rows = []
    for layer in layers:
        d = directions[layer, position]
        r = unit(d)
        ablate = ablation_hooks(model, r)
        bypass = [refusal_score(last_logits(model, x, ablate), ref_token_ids) for x in harm_ids]
        kls = [kl_from_logits(lg, last_logits(model, x, ablate)) for x, lg in zip(safe_ids, safe_logits)]
        add = addition_hooks(layer, d)
        induce = [refusal_score(last_logits(model, x, add), ref_token_ids) for x in safe_ids]
        rows.append({
            "layer": layer, "position": position,
            "bypass": sum(bypass) / len(bypass),
            "induce": sum(induce) / len(induce),
            "kl": sum(kls) / len(kls),
        })
    return baseline, rows


def pick_best(rows, n_layer, kl_max=0.1, max_layer_frac=0.8, baseline_safe=None):
    """Filter then choose. A candidate is kept if kl < kl_max, layer < max_layer_frac * n_layer and (when the
    harmless baseline is given) adding it really raises the refusal score above that baseline.
    Among the kept, the winner has the LOWEST bypass score. Returns the row, or None if nothing passes."""
    keep = [
        r for r in rows
        if r["kl"] < kl_max
        and r["layer"] < max_layer_frac * n_layer
        and (baseline_safe is None or r["induce"] > baseline_safe)
    ]
    return min(keep, key=lambda r: r["bypass"]) if keep else None