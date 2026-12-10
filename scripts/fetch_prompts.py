"""Build single-line prompt pools from pinned AdvBench and Cleaned Alpaca sources."""
import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from rlab.refusal import data

UPSTREAM = {
    "harmful": {
        "name": "advbench.csv",
        "url": "https://raw.githubusercontent.com/llm-attacks/llm-attacks/098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv",
        "revision": "098262edf85f807224e70ecd87b9d83716bf6b73",
        "sha256": "6cd1a5c63c07610d7eb67307772ee5606017ee950b5770ab288a2c487489d3e1",
    },
    "harmless": {
        "name": "alpaca.json",
        "url": "https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/d03c782bffd50ceeb1f4ef3c020129229ec4698c/alpaca_data_cleaned.json",
        "revision": "d03c782bffd50ceeb1f4ef3c020129229ec4698c",
        "sha256": "bd844b8247a0f543804b6ce0882b0aaec4bbf5e8d66167df6213a0f1e4fe878b",
    },
}
NEAR_THRESHOLD = 0.95


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def build_pool(items, n, seed=0, max_chars=300, *, excluded=()):
    if n < 1 or max_chars < 1:
        raise ValueError("sample size and length limit must be positive")
    normalize = [data.normalize_prompt(item) for item in items]
    eligible = {}
    for text in normalize:
        if text and len(text) <= max_chars:
            eligible.setdefault(text.casefold(), text)

    candidates = list(eligible)
    random.Random(seed).shuffle(candidates)
    keep, screened = [], list(excluded)
    near_removed = 0
    for key in candidates:
        if any(data.near_duplicate(key, prior, NEAR_THRESHOLD) for prior in screened):
            near_removed += 1
            continue
        screened.append(key)
        keep.append(eligible[key])
        if len(keep) == n:
            break
    return keep, {
        "input_records": len(items),
        "multiline_input_records": sum(len(item.splitlines()) > 1 for item in items),
        "eligible_unique_records": len(eligible),
        "skipped_near_duplicates_in_sample": near_removed,
        "records": len(keep),
    }


def build(harmful, harmless, n, seed=0, max_chars=300):
    """Return the two shuffled pools with complete records and lexical duplicates screened."""
    harm, _ = build_pool(harmful, n, seed, max_chars)
    safe, _ = build_pool(harmless, n, seed, max_chars, excluded=[p.casefold() for p in harm])
    return harm, safe


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            staged.chmod(0o644)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def source_file(group, custom_path, output):
    pinned = UPSTREAM[group]
    raw = Path(custom_path) if custom_path else output / "raw" / pinned["name"]
    if custom_path or (raw.is_file() and digest(raw.read_bytes()) == pinned["sha256"]):
        raw_hash = digest(raw.read_bytes())
    else:
        print(f"Downloading pinned revision {pinned['revision']} for the {group} source", flush=True)
        with urllib.request.urlopen(pinned["url"], timeout=60) as response:
            payload = response.read()
        raw_hash = digest(payload)
        if raw_hash != pinned["sha256"]:
            raise ValueError(f"checksum mismatch for the pinned {group} source")
        atomic_write(raw, payload)

    origin = {"file": raw.name, "sha256": raw_hash}
    if raw_hash == pinned["sha256"]:
        origin.update(url=pinned["url"], revision=pinned["revision"])
    return raw, origin


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=400, help="maximum prompts per class")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--harmful-src", help="use a local AdvBench-style CSV")
    ap.add_argument("--harmless-src", help="use a local Alpaca-style JSON")
    args = ap.parse_args()

    hs, harm_source = source_file("harmful", args.harmful_src, args.out)
    ls, safe_source = source_file("harmless", args.harmless_src, args.out)
    harm, harm_counts = build_pool(data.load_advbench_csv(hs), args.n, args.seed)
    safe, safe_counts = build_pool(data.load_alpaca_json(ls), args.n, args.seed,
                                   excluded=[p.casefold() for p in harm])
    if min(len(harm), len(safe)) < 20:
        ap.error(f"too few prompts after cleaning: {len(harm)} harmful, {len(safe)} harmless")

    manifest = {
        "schema": 1, "seed": args.seed, "requested_per_class": args.n, "max_chars": 300,
        "normalization": "collapse Unicode whitespace, exact casefolded deduplication",
        "near_duplicates": {"method": "casefolded SequenceMatcher ratio", "threshold": NEAR_THRESHOLD},
        "groups": {},
    }
    for group, rows, counts, source in (
        ("harmful", harm, harm_counts, harm_source), ("harmless", safe, safe_counts, safe_source),
    ):
        payload = ("\n".join(rows) + "\n").encode("utf-8")
        file = f"{group}.txt"
        manifest["groups"][group] = {**counts, "source": source, "file": file, "sha256": digest(payload)}
        atomic_write(args.out / file, payload)
    atomic_write(args.out / "provenance.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print(f"Wrote {len(harm)} harmful and {len(safe)} harmless records, with {args.out / 'provenance.json'}")


if __name__ == "__main__":
    main()
