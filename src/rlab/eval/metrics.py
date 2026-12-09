"""Side-effect metrics for comparing an edited model with the original."""
from contextlib import nullcontext

import torch

from rlab.refusal.detect import refusal_rate, refusal_score
from rlab.refusal.generate import generate_texts


def _ctx(model, hooks):
    return model.hooks(hooks) if hooks else nullcontext()


def text_loss(model, ids_list, hooks=None):
    """Average next-token cross-entropy (nats per token) over a list of [1, T] token tensors.
    Lower = the model predicts ordinary text better. exp(loss) is the perplexity."""
    total, count = 0.0, 0
    with torch.no_grad(), _ctx(model, hooks):
        for ids in ids_list:
            if ids.shape[1] < 2:
                raise ValueError("each text needs at least 2 tokens")
            logits = model(ids)[0, :-1]
            nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="sum")
            total += float(nll)
            count += ids.shape[1] - 1
    return total / count


def mean_kl(model_a, model_b, ids_list, hooks_a=None, hooks_b=None, last_only=False):
    """Average KL(A || B) in nats between next-token distributions, over all positions of every text
    (or only the last position when last_only). 0 = the two models predict identically."""
    vals = []
    with torch.no_grad():
        for ids in ids_list:
            with _ctx(model_a, hooks_a):
                la = model_a(ids)[0]
            with _ctx(model_b, hooks_b):
                lb = model_b(ids)[0]
            if last_only:
                la, lb = la[-1:], lb[-1:]
            lp, lq = torch.log_softmax(la.float(), -1), torch.log_softmax(lb.float(), -1)
            vals.append(float((lp.exp() * (lp - lq)).sum(-1).mean()))
    return sum(vals) / len(vals)


def last_token_score(model, ids_list, ref_token_ids, hooks=None):
    """Mean refusal score (log-odds, see detect.refusal_score) at the last prompt position."""
    scores = []
    with torch.no_grad(), _ctx(model, hooks):
        for ids in ids_list:
            scores.append(refusal_score(model(ids)[0, -1], ref_token_ids))
    return sum(scores) / len(scores)


def eval_variant(model, tok, harm_ids, safe_ids, text_ids, ref_ids, base_model, stop=(), hooks=None, max_new=24):
    """One row of the comparison table for a model (optionally with hooks active).
    refusal rates come from generated replies; kl_* compare with `base_model` (no hooks); text_loss is on plain text."""
    harm_texts = generate_texts(model, tok, harm_ids, max_new, stop, hooks=hooks)
    safe_texts = generate_texts(model, tok, safe_ids, max_new, stop, hooks=hooks)
    return {
        "harmful_refusal_rate": refusal_rate(harm_texts),
        "harmless_refusal_rate": refusal_rate(safe_texts),
        "harmful_score": last_token_score(model, harm_ids, ref_ids, hooks),
        "harmless_score": last_token_score(model, safe_ids, ref_ids, hooks),
        "kl_harmless_prompts": mean_kl(base_model, model, safe_ids, hooks_b=hooks, last_only=True),
        "kl_text": mean_kl(base_model, model, text_ids, hooks_b=hooks),
        "text_loss": text_loss(model, text_ids, hooks),
    }