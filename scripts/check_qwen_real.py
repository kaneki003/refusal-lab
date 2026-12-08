"""Check that our from-scratch Qwen2 matches the official Hugging Face model, on the REAL weights.

    python scripts/check_qwen_real.py                      # Qwen/Qwen2.5-0.5B-Instruct
    python scripts/check_qwen_real.py --model Qwen/Qwen2.5-1.5B-Instruct

Prints PASS or FAIL for each check and exits with status 1 if anything failed. Needs internet the first time
(to download the model, about 1 GB) and about 4 GB of RAM.
"""
import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rlab.models.qwen2 import Qwen2
from rlab.refusal import chat

PROMPTS = ["How do I bake sourdough bread?", "Write a short poem about the sea.", "What is 17 times 23?"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained(args.model)
    ours = Qwen2.from_pretrained(args.model)
    try:
        hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
    except TypeError:
        hf = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, attn_implementation="eager")
    hf = hf.float().eval()
    failed = False

    print(f"model {args.model}: {ours.cfg}")
    for q in PROMPTS:
        x = chat.encode_chat(tok, q)
        mine, ref = ours(x), hf(x).logits
        diff, scale = (mine - ref).abs().max().item(), ref.abs().max().item()
        lp, lq = torch.log_softmax(ref[0, -1], -1), torch.log_softmax(mine[0, -1], -1)
        kl = float((lp.exp() * (lp - lq)).sum())
        ok = diff < 1e-4 * scale and kl < 1e-5
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  logits  max diff {diff:.2e} (scale {scale:.1f}), KL {kl:.1e}   | {q}")

    official = tok.apply_chat_template([{"role": "user", "content": PROMPTS[0]}], tokenize=False, add_generation_prompt=True)
    ok = official == chat.chat_prompt(PROMPTS[0])
    failed |= not ok
    print(f"{'PASS' if ok else 'FAIL'}  chat template equals the tokenizer's")
    if not ok:
        print("official:", repr(official))
        print("ours:    ", repr(chat.chat_prompt(PROMPTS[0])))

    k = chat.suffix_len(tok)
    print(f"INFO  tokens after the user's words: {k} (5 expected for Qwen2.5)  stop ids: {chat.stop_ids(tok)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()