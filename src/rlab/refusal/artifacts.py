"""Store a selected direction and validate its tensor and optional run provenance."""
import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def vector_sha256(vector):
    return hashlib.sha256(vector.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def save_direction(path, vector, layer, position, meta=None):
    """Save the raw mean difference and, for fitted runs, its input manifest."""
    vector = vector.detach().float().cpu()
    if vector.dim() != 1 or not torch.isfinite(vector).all():
        raise ValueError("vector must be one-dimensional and finite")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            torch.save({"vector": vector, "layer": int(layer), "position": int(position),
                        "meta": dict(meta or {})}, temp)
            temp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return path


def load_direction(path, *, require_provenance=False):
    """Read tensor-only artifacts and validate the fingerprint for fitted directions."""
    payload = Path(path).read_bytes()
    blob = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(blob, dict):
        raise ValueError("direction file must contain a mapping")
    for key in ("vector", "layer", "position", "meta"):
        if key not in blob:
            raise KeyError(f"{path} is not a direction file: missing '{key}'")
    vector = blob["vector"]
    if not isinstance(vector, torch.Tensor) or vector.ndim != 1 or not torch.isfinite(vector).all():
        raise ValueError("stored direction must be a finite one-dimensional tensor")
    vector = vector.float()
    norm = vector.norm()
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("stored direction must have a finite, nonzero norm")
    layer, position, meta = blob["layer"], blob["position"], blob["meta"]
    if any(type(index) is not int or index < 0 for index in (layer, position)) or not isinstance(meta, dict):
        raise ValueError("direction metadata or coordinates are invalid")
    record = meta.get("provenance")
    if record is None and require_provenance:
        raise ValueError("direction has no run provenance; regenerate it with scripts/find_direction.py")
    if record is not None:
        keys = {"model", "code", "runtime", "config", "prompts", "selection", "chat_system", "chat_suffix"}
        if not isinstance(record, dict) or record.get("schema") != 1 or keys - record.keys():
            raise ValueError("direction has incomplete or unsupported run provenance")
        if record.get("vector_sha256") != vector_sha256(vector) or record.get("coordinate") != [layer, position]:
            raise ValueError("direction vector or coordinates differ from the recorded run")
    return {"vector": vector, "unit": vector / norm, "layer": layer, "position": position,
            "meta": meta, "sha256": hashlib.sha256(payload).hexdigest()}
