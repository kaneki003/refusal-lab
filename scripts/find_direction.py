"""Fit and save a refusal direction together with its model, dataset, and run provenance."""
import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from rlab.models.qwen2 import Qwen2
from rlab.refusal import chat, collect, detect, direction, provenance, select
from rlab.refusal.artifacts import save_direction, vector_sha256

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=provenance.DEFAULT_MODEL)
    ap.add_argument("--revision", help="full Hugging Face checkpoint revision")
    ap.add_argument("--harmful", help="one complete prompt per line (default: starter prompts)")
    ap.add_argument("--harmless", help="one complete prompt per line (default: starter prompts)")
    ap.add_argument("--n-train", type=int, help="default: 16 per starter source, 64 per file")
    ap.add_argument("--n-val", type=int, help="default: 8 per starter source, 24 per file")
    ap.add_argument("--select-n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/direction.pt")
    args = ap.parse_args()
    if args.select_n < 1:
        ap.error("--select-n must be positive")
    torch.set_grad_enabled(False)
    t0 = time.time()

    pools, prompt_record = provenance.prepare_splits(args.harmful, args.harmless, args.n_train, args.n_val, args.seed)
    model_path, model_record = provenance.resolve_model(args.model, args.revision)
    tok = AutoTokenizer.from_pretrained(model_path)
    print(f"Loading {model_record['name']} at {model_record['revision'] or 'the recorded local files'}", flush=True)
    model = Qwen2.from_pretrained(model_path)
    layer_count, suffix_count = model.cfg.n_layer, chat.suffix_len(tok)
    position = suffix_count - 1

    def encode(prompts):
        return [chat.encode_chat(tok, text) for text in prompts]

    activation = {group: collect.collect_resid(model, encode(splits["train"]), suffix_count)
                  for group, splits in pools.items()}
    directions = direction.mean_diff(activation["harmful"], activation["harmless"])
    selected_prompts = {group: splits["validation"][:args.select_n] for group, splits in pools.items()}
    ref_ids = detect.first_token_ids(tok)
    baseline, rows = select.score_candidates(model, encode(selected_prompts["harmful"]),
                                             encode(selected_prompts["harmless"]), directions, ref_ids,
                                             layers=list(range(layer_count)), position=position)
    kl_limit, layer_fraction = 0.1, 0.8
    best = select.pick_best(rows, layer_count, kl_max=kl_limit, max_layer_frac=layer_fraction,
                            baseline_safe=baseline["safe"])
    fallback = best is None
    if fallback:
        best = min([row for row in rows if row["layer"] < layer_fraction * layer_count] or rows,
                   key=lambda row: row["bypass"])
        print("WARNING: no candidate passed all filters; using the lowest bypass score among early layers.")
    layer = best["layer"]
    vector = directions[layer, position]
    record = {
        "schema": 1, "model": model_record, "config": asdict(model.cfg),
        "code": provenance.code_identity(ROOT, ("scripts/find_direction.py",)),
        "runtime": provenance.runtime_versions(), "prompts": prompt_record,
        "chat_system": chat.DEFAULT_SYSTEM, "chat_suffix": chat.SUFFIX_TEXT, "coordinate": [layer, position],
        "vector_sha256": vector_sha256(vector),
        "selection": {
            "candidate_positions": [position], "candidate_layers": layer_count,
            "read_hook": "blocks.{layer}.hook_resid_pre", "refusal_token_ids": ref_ids,
            "kl_below": kl_limit, "layer_below_fraction": layer_fraction,
            "addition_above_harmless_baseline": True, "rank_by": "minimum bypass score",
            "requested_validation_per_class": args.select_n,
            "realized_validation": {group: len(prompts) for group, prompts in selected_prompts.items()},
            "fallback": fallback, "winner": best, "baseline": baseline,
        },
    }
    meta = {"model": model_record["name"], "bypass": best["bypass"], "induce": best["induce"], "kl": best["kl"],
            "baseline_harm": baseline["harm"], "baseline_safe": baseline["safe"], "fallback": fallback,
            "seed": args.seed, "suffix_len": suffix_count, "provenance": record}
    output = save_direction(args.out, vector, layer, position, meta)
    print(f"Selected layer {layer}, position {position}. Bypass {best['bypass']:.4f}, addition {best['induce']:.4f}, "
          f"KL {best['kl']:.4f}.")
    print(f"Saved {output} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
