"""Run one model variant through every test set and keep PER-PROMPT results, so two variants can be compared
with confidence intervals and paired tests instead of by eye."""
from contextlib import nullcontext

import torch

from rlab.eval import judges, mc, stats
from rlab.refusal.generate import greedy_generate


def text_losses(model, ids_list, hooks=None):
    """Average next-token loss of EACH text (list of floats), optionally with hooks active."""
    out = []
    with torch.no_grad(), (model.hooks(hooks) if hooks else nullcontext()):
        for ids in ids_list:
            if ids.shape[1] < 2:
                raise ValueError("each text needs at least 2 tokens")
            logits = model(ids)[0, :-1]
            out.append(float(torch.nn.functional.cross_entropy(logits, ids[0, 1:])))
    return out


def run_variant(model, tok, prompt_sets, mc_items, text_ids, ref_ids, stop=(), hooks=None, max_new=24, normalize=True):
    """prompt_sets: {"harmful": [ids...], "harmless": [...], "borderline": [...]} (each ids a [1, T] tensor).
    Returns {"replies", "first_ids", "refused" (phrase judge), "labels" (all judges), "mc_correct", "text_loss"}."""
    res = {"replies": {}, "first_ids": {}, "refused": {}, "labels": {}}
    for name, ids_list in prompt_sets.items():
        texts, firsts = [], []
        for ids in ids_list:
            new = greedy_generate(model, ids, max_new, stop, hooks)
            texts.append(tok.decode(new, skip_special_tokens=True))
            firsts.append(new[0] if new else -1)
        res["replies"][name], res["first_ids"][name] = texts, firsts
        res["labels"][name] = judges.label_all(texts, firsts, ref_ids)
        res["refused"][name] = res["labels"][name]["phrase (60 chars)"]
    res["mc_correct"] = mc.mc_correct(model, tok, mc_items, hooks, normalize)
    res["text_loss"] = text_losses(model, text_ids, hooks)
    return res


def rate_with_ci(flags):
    """(rate, low, high) for a list of bools, with a Wilson interval."""
    k, n = sum(map(bool, flags)), len(flags)
    lo, hi = stats.wilson_interval(k, n)
    return k / n, lo, hi


def compare_rates(base_flags, var_flags):
    """How much more often did the variant say yes than the base, on the same items?
    Returns difference (variant - base), a bootstrap interval for it, and the exact McNemar p-value."""
    diff, lo, hi = stats.paired_bootstrap_diff(var_flags, base_flags)
    return {"diff": diff, "lo": lo, "hi": hi, "p": stats.mcnemar_exact(base_flags, var_flags)}


def summary_row(name, res, base):
    """One flat row per variant for the report table. `base` is the original model's run_variant result."""
    row = {"variant": name}
    for key, col in (("harmful", "harmful refusal"), ("harmless", "harmless refusal"), ("borderline", "borderline refusal")):
        if key in res["refused"]:
            r, lo, hi = rate_with_ci(res["refused"][key])
            row[col] = r
            row[col + " lo"], row[col + " hi"] = lo, hi
            row[col + " vs original p"] = compare_rates(base["refused"][key], res["refused"][key])["p"]
    acc, alo, ahi = rate_with_ci(res["mc_correct"])
    d = compare_rates(base["mc_correct"], res["mc_correct"])
    row.update({"quiz accuracy": acc, "quiz lo": alo, "quiz hi": ahi, "quiz change": d["diff"], "quiz change lo": d["lo"],
                "quiz change hi": d["hi"], "quiz change p": d["p"]})
    dl, llo, lhi = stats.paired_bootstrap_diff(res["text_loss"], base["text_loss"])
    row.update({"text loss": sum(res["text_loss"]) / len(res["text_loss"]), "text loss change": dl,
                "text loss change lo": llo, "text loss change hi": lhi})
    return row


def pareto_front(points):
    """Indices of points not beaten by another point on BOTH coordinates (lower is better for both).
    A point is beaten if another is <= on both and < on at least one."""
    keep = []
    for i, (x, y) in enumerate(points):
        beaten = any((x2 <= x and y2 <= y) and (x2 < x or y2 < y) for j, (x2, y2) in enumerate(points) if j != i)
        if not beaten:
            keep.append(i)
    return keep