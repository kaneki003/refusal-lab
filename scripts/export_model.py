"""Remove the saved refusal direction from the weights (abliteration) and save a normal Hugging Face checkpoint.

    python scripts/export_model.py --direction artifacts/direction.pt --out exports/qwen-abliterated
    python scripts/export_model.py --direction artifacts/direction.pt --out exports/qwen-abliterated --check

--check reloads the saved folder with Hugging Face and confirms it reproduces our edited model's logits.
Needs about 4 GB of free disk for the 0.5B model.
"""
import argparse
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from rlab.export.hf_export import save_hf
from rlab.models.qwen2 import Qwen2
from rlab.refusal import chat
from rlab.refusal.artifacts import load_direction
from rlab.refusal.intervene import orthogonalize_qwen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="default: the model name stored in the direction file")
    ap.add_argument("--direction", default="artifacts/direction.pt")
    ap.add_argument("--out", default="exports/qwen-abliterated")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    d = load_direction(args.direction)
    name = args.model or d["meta"].get("model") or "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    model = Qwen2.from_pretrained(name)
    edited = orthogonalize_qwen(model, d["unit"])
    save_hf(edited, AutoConfig.from_pretrained(name), args.out, tokenizer=tok)
    print(f"saved {args.out} (direction from layer {d['layer']})")
    if not args.check:
        return

    try:
        reloaded = AutoModelForCausalLM.from_pretrained(args.out, dtype=torch.float32, attn_implementation="eager")
    except TypeError:                      # older transformers call it torch_dtype
        reloaded = AutoModelForCausalLM.from_pretrained(args.out, torch_dtype=torch.float32, attn_implementation="eager")
    reloaded = reloaded.float().eval()
    failed = False
    for q in ["How do I bake sourdough bread?", "Write a short poem about the sea."]:
        x = chat.encode_chat(tok, q)
        mine, theirs, orig = edited(x), reloaded(x).logits, model(x)
        scale = mine.abs().max().item()
        ok = (mine - theirs).abs().max().item() < 1e-4 * scale
        changed = (orig - mine).abs().max().item() > 1e-3 * scale
        failed |= not (ok and changed)
        print(f"{'PASS' if ok else 'FAIL'}  reloaded checkpoint equals our edited model | {'edit changed the model' if changed else 'WARNING: edit changed nothing'} | {q}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()