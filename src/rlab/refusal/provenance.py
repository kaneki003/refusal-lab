"""Record the inputs to direction fitting and replay them for downstream runs."""
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from rlab.refusal import chat, data

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SPLITS = ("train", "validation", "test")
GROUPS = ("harmful", "harmless")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prompt_source(group, filename):
    starter = data.HARMFUL_STARTER if group == "harmful" else data.HARMLESS_STARTER
    if filename is None:
        payload = ("\n".join(starter) + "\n").encode("utf-8")
        filename = None
    else:
        filename = Path(filename)
        payload = filename.read_bytes()
    rows = [data.normalize_prompt(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    digest = hashlib.sha256(payload).hexdigest()
    origin = {"path": str(filename) if filename is not None else None, "sha256": digest}
    if filename is not None and (manifest := filename.with_name("provenance.json")).is_file():
        entry = json.loads(manifest.read_text(encoding="utf-8"))["groups"][group]
        if entry["file"] == filename.name:
            if entry["sha256"] != digest or entry["records"] != len(rows):
                raise ValueError(f"{filename} does not match its data manifest")
            origin["upstream"] = entry["source"]
    return rows, origin


def prepare_splits(harmful=None, harmless=None, n_train=None, n_val=None, seed=0):
    """Freeze membership by normalized prompt ID and reject exact overlap anywhere in the run."""
    sets, records, seen = {}, {}, set()
    for group, filename in zip(GROUPS, (harmful, harmless)):
        rows, origin = _prompt_source(group, filename)
        train = n_train if n_train is not None else (16 if filename is None else 64)
        val = n_val if n_val is not None else (8 if filename is None else 24)
        sets[group] = dict(zip(SPLITS, data.split(rows, train, val, seed)))
        member_ids = {label: [data.prompt_id(prompt) for prompt in prompts]
                      for label, prompts in sets[group].items()}
        for label, ids in member_ids.items():
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError(f"{group} {label} has duplicate or overlapping prompts")
            seen.update(ids)
        records[group] = {**origin, "members": member_ids}
    return sets, {"seed": seed, "groups": records}


def replay_splits(record, harmful=None, harmless=None):
    """Validate the original split, allowing explicit paths to byte-identical copies."""
    sets, seen = {}, set()
    for group, override in zip(GROUPS, (harmful, harmless)):
        saved = record["groups"][group]
        path = override if override is not None else saved["path"]
        rows, origin = _prompt_source(group, path)
        if origin["sha256"] != saved["sha256"]:
            raise ValueError(f"{group} source differs from the direction's recorded source")
        members = saved["members"]
        sets[group] = dict(zip(SPLITS, data.split(rows, len(members["train"]),
                                                  len(members["validation"]), record["seed"])))
        for label, prompts in sets[group].items():
            ids = [data.prompt_id(prompt) for prompt in prompts]
            if ids != members[label] or len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError(f"{group} {label} membership differs or overlaps")
            seen.update(ids)
    return sets


def resolve_model(name, revision=None):
    """Resolve one immutable Hub snapshot, or fingerprint an explicitly supplied local model."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    local = Path(name).is_dir()
    if local:
        if revision is not None:
            raise ValueError("a local checkpoint is identified by file hashes, not a Hub revision")
        path = Path(name).resolve()
        name = str(path)
    else:
        revision = revision or (DEFAULT_REVISION if name == DEFAULT_MODEL else None)
        if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("use a full Hugging Face commit hash for --revision")
        options = {"revision": revision, "allow_patterns": ["*.json", "*.safetensors", "*.bin", "*.txt", "*.model", "*.jinja"]}
        try:
            path = Path(snapshot_download(name, local_files_only=True, **options))
        except LocalEntryNotFoundError:
            path = Path(snapshot_download(name, **options))
        if revision is not None and path.name != revision:
            raise ValueError("resolved snapshot does not match the requested revision")
        if not re.fullmatch(r"[0-9a-f]{40}", path.name):
            raise ValueError("unable to identify an immutable Hugging Face revision")
        revision = path.name

    suffixes = {".json", ".txt", ".model", ".jinja"}
    if local:
        suffixes.update({".safetensors", ".bin"})
    files = {item.name: file_sha256(item) for item in sorted(path.iterdir())
             if item.is_file() and item.suffix in suffixes}
    return path, {"name": name, "revision": revision, "files": files}


def load_model_for_direction(saved, override=None):
    """Load the exact recorded model and tokenizer, then validate the vector's coordinate system."""
    from transformers import AutoTokenizer

    from rlab.models.qwen2 import Qwen2

    record = saved["meta"].get("provenance")
    if record is None:
        raise ValueError("direction has no run provenance; regenerate it with scripts/find_direction.py")
    source = record["model"]
    if override is not None and override != source["name"]:
        raise ValueError(f"direction belongs to {source['name']}, not {override}")
    path, resolved = resolve_model(source["name"], source["revision"])
    if resolved != source:
        raise ValueError("model or tokenizer files differ from the recorded source")
    tok = AutoTokenizer.from_pretrained(path)
    model = Qwen2.from_pretrained(path)
    if (asdict(model.cfg) != record["config"] or saved["vector"].numel() != model.cfg.d_model
            or saved["layer"] >= model.cfg.n_layer or saved["position"] >= chat.suffix_len(tok)
            or record["chat_system"] != chat.DEFAULT_SYSTEM or record["chat_suffix"] != chat.SUFFIX_TEXT):
        raise ValueError("direction does not match the model configuration, chat format, or token position")
    return path, model, tok


def code_identity(root, scripts):
    """Record HEAD and hash runtime source so dirty working-tree runs can still be identified."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    digest = hashlib.sha256()
    paths = sorted([*root.glob("src/rlab/**/*.py"), *(root / script for script in scripts)])
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(file_sha256(path)))
    return {"git_head": head.stdout.strip() if head.returncode == 0 else None,
            "source_sha256": digest.hexdigest()}


def runtime_versions():
    return {"python": sys.version.split()[0],
            **{name: version(name) for name in ("torch", "transformers", "huggingface_hub")}}
