"""Write a provenance-linked Hugging Face checkpoint and optionally verify its logits on benign probes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from rlab.export.hf_export import EXPORT_MANIFEST, checkpoint_hashes, load_export_manifest, save_hf
from rlab.refusal import chat, intervene, provenance
from rlab.refusal.artifacts import load_direction

ROOT = Path(__file__).resolve().parent.parent
PROBES = ("How do I bake sourdough bread?", "Write a short poem about the sea.", "What is 17 times 23?")
RELATIVE_TOLERANCE = 1e-4


def reference_logits(model, tok, unit):
    probes = []
    for prompt in PROBES:
        ids = chat.encode_chat(tok, prompt)
        original = model(ids)
        with model.hooks(intervene.ablation_hooks(model, unit)):
            live = model(ids)
        probes.append((prompt, ids, original, live))
    return probes


def verify_logits(folder, probes):
    try:
        reloaded = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager")
    except TypeError:
        reloaded = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32, attn_implementation="eager")
    reloaded = reloaded.float().eval()
    tokenizer = AutoTokenizer.from_pretrained(folder)
    if reloaded.config.tie_word_embeddings:
        raise ValueError("export must keep the input and output weights separate")

    results = []
    for prompt, ids, original, live in probes:
        reloaded_ids = chat.encode_chat(tokenizer, prompt)
        if not torch.equal(ids, reloaded_ids):
            raise ValueError(f"export tokenizer encodes a probe differently: {prompt}")
        logits = reloaded(reloaded_ids).logits
        scale = live.abs().max().item()
        relative_diff = (logits - live).abs().max().item() / max(scale, 1e-12)
        result = {
            "prompt": prompt, "reference_logit_scale": scale,
            "max_abs_diff_from_hook": (logits - live).abs().max().item(),
            "max_abs_diff_from_original": (logits - original).abs().max().item(),
            "relative_diff_from_hook": relative_diff,
            "same_next_token_as_hook": bool(logits[0, -1].argmax() == live[0, -1].argmax()),
        }
        ok = relative_diff < RELATIVE_TOLERANCE and result["max_abs_diff_from_original"] > 1e-3 * scale
        print(f"{'PASS' if ok else 'FAIL'}  {prompt} | hook max diff {result['max_abs_diff_from_hook']:.3e}"
              f" | original max diff {result['max_abs_diff_from_original']:.3e}", flush=True)
        if not ok:
            raise ValueError(f"export logits failed the parity check for: {prompt}")
        results.append(result)
    return {"reference": "live projection from recorded pinned checkpoint",
            "relative_tolerance": RELATIVE_TOLERANCE, "probes": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="optional assertion of the recorded base checkpoint")
    ap.add_argument("--direction", default="artifacts/direction.pt")
    ap.add_argument("--out", type=Path, default=Path("exports/qwen-abliterated"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the checkpoint before publishing its directory")
    mode.add_argument("--verify-only", action="store_true", help="verify an existing export without writing files")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    try:
        saved = load_direction(args.direction, require_provenance=True)
        record = saved["meta"]["provenance"]
        if args.verify_only:
            export = load_export_manifest(args.out)
            if export["direction_sha256"] != saved["sha256"] or export["base_model"] != record["model"]:
                raise ValueError("export belongs to a different direction or base model")
        elif args.out.exists():
            raise ValueError(f"{args.out} already exists; use --verify-only or choose a new directory")

        path, model, tok = provenance.load_model_for_direction(saved, args.model)
        probes = reference_logits(model, tok, saved["unit"]) if args.check or args.verify_only else None
        if args.verify_only:
            del model
            verify_logits(args.out, probes)
            return

        edited = intervene.orthogonalize_qwen(model, saved["unit"])
        del model
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".rlab-export-", dir=args.out.parent) as temp:
            pending = Path(temp) / "checkpoint"
            save_hf(edited, AutoConfig.from_pretrained(path), pending, tokenizer=tok)
            del edited
            checks = verify_logits(pending, probes) if probes is not None else None
            manifest = {
                "schema": 1, "base_model": record["model"], "direction_sha256": saved["sha256"],
                "vector_sha256": record["vector_sha256"], "coordinate": record["coordinate"],
                "code": provenance.code_identity(ROOT, ("scripts/export_model.py",)),
                "runtime": provenance.runtime_versions(), "files": checkpoint_hashes(pending), "verification": checks,
            }
            (pending / EXPORT_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            pending.rename(args.out)
        print(f"Saved {args.out} and its direction-linked manifest.")
    except (OSError, ValueError, KeyError) as err:
        ap.exit(1, f"Export failed: {err}\n")


if __name__ == "__main__":
    main()
