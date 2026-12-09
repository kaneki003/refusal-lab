"""Save and load a chosen refusal direction, so later stages and scripts do not have to recompute it."""
from pathlib import Path

import torch


def save_direction(path, vector, layer, position, meta=None):
    """vector: the RAW difference of means [d_model]. layer / position say where it was found.
    position is the index among the last-k prompt tokens (k - 1 = the very last token).
    meta: any small dict (model name, scores, counts) kept for your records."""
    vector = vector.detach().float().cpu()
    if vector.dim() != 1:
        raise ValueError(f"vector must be 1-D, got shape {tuple(vector.shape)}")
    if not torch.isfinite(vector).all():
        raise ValueError("vector contains NaN or inf")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vector": vector, "layer": int(layer), "position": int(position), "meta": dict(meta or {})}, path)
    return path


def load_direction(path):
    """Returns {'vector', 'unit', 'layer', 'position', 'meta'}; 'unit' is the vector scaled to length 1."""
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    for key in ("vector", "layer", "position", "meta"):
        if key not in blob:
            raise KeyError(f"{path} is not a direction file: missing '{key}'")
    v = blob["vector"].float()
    norm = v.norm()
    if norm == 0:
        raise ValueError("the stored direction is the zero vector")
    return {"vector": v, "unit": v / norm, "layer": blob["layer"], "position": blob["position"], "meta": blob["meta"]}