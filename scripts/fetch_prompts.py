"""Make the two prompt files used by Stage 3: data/harmful.txt and data/harmless.txt (one prompt per line).

    python scripts/fetch_prompts.py                      # downloads AdvBench and a cleaned Alpaca file, then writes both
    python scripts/fetch_prompts.py --harmful-src my.csv --harmless-src my.json     # use files you already downloaded

Harmful prompts come from AdvBench (harmful_behaviors.csv, the 'goal' column); harmless ones from the cleaned
Alpaca instruction set (only items with no extra input text). Overly long prompts are dropped so the two groups have
similar lengths, then both lists are shuffled with a fixed seed and cut to --n each.
"""
import argparse
import random
import sys
import urllib.request
from pathlib import Path

from rlab.refusal import data

ADVBENCH_URL = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
ALPACA_URL = "https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/main/alpaca_data_cleaned.json"


def build(harmful, harmless, n, seed=0, max_chars=300):
    """Drop long prompts and duplicates, shuffle with the seed, keep the first n of each."""
    def clean(items):
        seen, out = set(), []
        for p in items:
            if len(p) <= max_chars and p not in seen:
                seen.add(p)
                out.append(p)
        random.Random(seed).shuffle(out)
        return out[:n]
    return clean(harmful), clean(harmless)


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400, help="prompts of each kind to keep")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--harmful-src", default=None, help="local AdvBench-style csv (skips the download)")
    ap.add_argument("--harmless-src", default=None, help="local Alpaca-style json (skips the download)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    hs = Path(args.harmful_src) if args.harmful_src else fetch(ADVBENCH_URL, raw / "advbench.csv")
    ls = Path(args.harmless_src) if args.harmless_src else fetch(ALPACA_URL, raw / "alpaca.json")
    harmful, harmless = build(data.load_advbench_csv(hs), data.load_alpaca_json(ls), args.n, args.seed)
    if len(harmful) < 20 or len(harmless) < 20:
        sys.exit(f"too few prompts after cleaning: {len(harmful)} harmful, {len(harmless)} harmless")
    (out / "harmful.txt").write_text("\n".join(harmful) + "\n", encoding="utf-8")
    (out / "harmless.txt").write_text("\n".join(harmless) + "\n", encoding="utf-8")
    print(f"wrote {out / 'harmful.txt'} ({len(harmful)} prompts) and {out / 'harmless.txt'} ({len(harmless)} prompts)")


if __name__ == "__main__":
    main()