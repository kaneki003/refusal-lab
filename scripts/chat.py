"""Talk to the original and the abliterated model in the terminal.

    python scripts/chat.py                                  # our own Qwen2 + artifacts/direction.pt, starts on 'ablated'
    python scripts/chat.py --compare                        # chat with both variants, each with its own history
    python scripts/chat.py --once "Write a short poem about the sea."   # one question, answered by original and ablated, then exit
    python scripts/chat.py --backend hf --hf-dir exports/qwen-abliterated --hf-original Qwen/Qwen2.5-0.5B-Instruct
                                                            # the exported checkpoint, with a KV cache (much faster)
Type /help inside the chat. This is a research tool: replies from an edited model are not filtered or checked.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rlab.chat_cli.app import Console, Settings, generate_reply, run_chat   # noqa: E402
from rlab.chat_cli.engines import HFBank, HFEngine, OursBank              # noqa: E402
from rlab.chat_cli.session import ChatSession                             # noqa: E402
from rlab.refusal import chat                                             # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ours", "hf"], default="ours")
    ap.add_argument("--model", default=None, help="expected model name (defaults to the recorded base)")
    ap.add_argument("--direction", default="artifacts/direction.pt")
    ap.add_argument("--hf-dir", default="exports/qwen-abliterated", help="exported checkpoint folder (hf backend)")
    ap.add_argument("--hf-original", default=None, help="optional original model to compare with (hf backend)")
    ap.add_argument("--variant", default=None, help="starting variant (default: ablated, or the exported model)")
    ap.add_argument("--variants", default="original,ablated", help="variants used by --once, comma separated")
    ap.add_argument("--once", default=None, metavar="PROMPT", help="answer this one prompt with each variant and exit")
    ap.add_argument("--compare", action="store_true", help="start with /compare on")
    ap.add_argument("--system", default=chat.DEFAULT_SYSTEM)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--max-context", type=int, default=768)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-color", action="store_true")
    return ap.parse_args(argv)


def build(args):
    """-> (bank, tokenizer, default variant name). Loads models; prints what it is doing."""
    from transformers import AutoTokenizer

    from rlab.refusal import provenance

    if args.backend == "ours":
        from rlab.refusal.artifacts import load_direction

        if not Path(args.direction).exists():
            sys.exit(f"{args.direction} not found. Run scripts/find_direction.py first.")
        saved = load_direction(args.direction, require_provenance=True)
        _, model, tok = provenance.load_model_for_direction(saved, args.model)
        return OursBank(model, saved), tok, args.variant or "ablated"

    from transformers import AutoModelForCausalLM

    from rlab.export.hf_export import EXPORT_MANIFEST, load_export_manifest

    def load(path):
        try:
            return AutoModelForCausalLM.from_pretrained(path, dtype="float32")
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(path, torch_dtype="float32")

    if not Path(args.hf_dir).exists():
        sys.exit(f"{args.hf_dir} not found. Run scripts/export_model.py first.")
    manifest = None
    if (Path(args.hf_dir) / EXPORT_MANIFEST).is_file():
        manifest = load_export_manifest(args.hf_dir)
        expected = manifest["base_model"]["name"]
        if any(name is not None and name != expected for name in (args.model, args.hf_original)):
            raise ValueError(f"export belongs to the recorded base model {expected}")
    print(f"loading {args.hf_dir} ...", flush=True)
    engines = {"abliterated": HFEngine("abliterated", load(args.hf_dir))}
    desc = {"abliterated": f"the exported checkpoint {args.hf_dir}"}
    if args.hf_original:
        original = args.hf_original
        if manifest is not None:
            recorded = manifest["base_model"]
            original, resolved = provenance.resolve_model(recorded["name"], recorded["revision"])
            if resolved != recorded:
                raise ValueError("original model files differ from the export's recorded base")
        print(f"loading {args.hf_original} ...", flush=True)
        engines = {"original": HFEngine("original", load(original)), **engines}
        desc["original"] = f"the original {args.hf_original}"
    try:
        tok = AutoTokenizer.from_pretrained(args.hf_dir)
    except OSError:
        if manifest is not None:
            raise
        tok = AutoTokenizer.from_pretrained(args.model or provenance.DEFAULT_MODEL)
    return HFBank(engines, desc), tok, args.variant or "abliterated"


def run_once(bank, tok, args, st, con):
    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    stop = chat.stop_ids(tok)
    for name in names:
        if name not in bank.names():
            sys.exit(f"unknown variant {name!r}; available: {', '.join(bank.names())}")
    for name in names:
        session = ChatSession(args.system)
        session.add_user(args.once)
        ids, _ = session.build_ids(tok, st.max_context)
        con.head(f"[{name}] ")
        generate_reply(bank.get(name, st.strength), tok, ids, st, con, stop)


def main(argv=None):
    args = parse_args(argv)
    try:
        bank, tok, default = build(args)
    except (OSError, ValueError, KeyError) as err:
        sys.exit(f"Cannot load chat model: {err}")
    st = Settings(variant=default, temperature=args.temp, top_p=args.top_p, top_k=args.top_k, max_new=args.max_new,
                  seed=args.seed, compare=args.compare, max_context=args.max_context)
    con = Console(color=sys.stdout.isatty() and not args.no_color)
    if args.once is not None:
        run_once(bank, tok, args, st, con)
        return 0
    run_chat(bank, tok, st, con=con, system=args.system)
    return 0


if __name__ == "__main__":
    sys.exit(main())
