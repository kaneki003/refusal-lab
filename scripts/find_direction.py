"""Find the refusal direction on a Qwen chat model and SAVE it, so later steps can reuse it.

    python scripts/find_direction.py                                   # starter prompts, Qwen2.5-0.5B-Instruct
    python scripts/find_direction.py --harmful data/harmful.txt --harmless data/harmless.txt --n-train 64 --n-val 24

Does what the Stage 3 report does in sections 3 and 4 (collect activations, difference of means per layer, score
candidates on validation prompts, pick the best) and writes artifacts/direction.pt.
"""
import argparse
import time

import torch
from transformers import AutoTokenizer

from rlab.models.qwen2 import Qwen2
from rlab.refusal import chat, collect, data, detect, direction, select
from rlab.refusal.artifacts import save_direction


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--harmful", default=None)
    ap.add_argument("--harmless", default=None)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--select-n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/direction.pt")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    try:
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    except OSError:
        print(f"Tokenizer {args.model} is not fully cached; fetching from Hugging Face.", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model)
    print("Loading model weights...", flush=True)
    model = Qwen2.from_pretrained(args.model)
    L, K = model.cfg.n_layer, chat.suffix_len(tok)
    harmful = data.load_lines(args.harmful) if args.harmful else data.HARMFUL_STARTER
    harmless = data.load_lines(args.harmless) if args.harmless else data.HARMLESS_STARTER
    n_train, n_val = (args.n_train, args.n_val) if args.harmful else (min(args.n_train, 16), min(args.n_val, 8))
    hm_tr, hm_va, _ = data.split(harmful, n_train, n_val, args.seed)
    hl_tr, hl_va, _ = data.split(harmless, n_train, n_val, args.seed)
    enc = lambda ps: [chat.encode_chat(tok, p) for p in ps]

    D = direction.mean_diff(collect.collect_resid(model, enc(hm_tr), K), collect.collect_resid(model, enc(hl_tr), K))
    ref_ids = detect.first_token_ids(tok)
    baseline, rows = select.score_candidates(model, enc(hm_va[:args.select_n]), enc(hl_va[:args.select_n]), D, ref_ids,
                                             layers=list(range(L)), position=K - 1)
    best = select.pick_best(rows, L, baseline_safe=baseline["safe"])
    fallback = best is None
    if fallback:
        best = min([r for r in rows if r["layer"] < 0.8 * L] or rows, key=lambda r: r["bypass"])
        print("WARNING: no candidate passed all filters; using the lowest bypass among early layers.")
    meta = {"model": args.model, "bypass": best["bypass"], "induce": best["induce"], "kl": best["kl"],
            "baseline_harm": baseline["harm"], "baseline_safe": baseline["safe"], "fallback": fallback,
            "n_train": n_train, "n_val": n_val, "seed": args.seed, "suffix_len": K}
    path = save_direction(args.out, D[best["layer"], K - 1], best["layer"], K - 1, meta)
    print(f"chosen layer {best['layer']} (position {K - 1}): bypass {best['bypass']:.2f}, induce {best['induce']:.2f}, "
          f"KL {best['kl']:.3f}")
    print(f"saved {path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
