"""More than one direction: build an orthonormal set from several candidates, and remove the whole subspace."""
import torch

from rlab.refusal.direction import unit


def orthonormal_basis(vectors, tol=1e-3):
    """Gram-Schmidt: turn a list of vectors [n, D] into orthonormal rows [m, D], m <= n, in the given order.
    The first row is exactly the first vector scaled to length 1. A vector that is (almost) a combination of the
    earlier ones, i.e. whose leftover after subtracting them is shorter than tol times its own length, is skipped."""
    rows = []
    for v in vectors:
        v = v.float()
        n0 = v.norm()
        if n0 == 0:
            continue
        w = v.clone()
        for r in rows:
            w = w - (w @ r) * r
        for r in rows:                           # a second pass removes rounding leftovers
            w = w - (w @ r) * r
        if w.norm() > tol * n0:
            rows.append(w / w.norm())
    if not rows:
        raise ValueError("no usable direction: every vector is zero or dependent")
    return torch.stack(rows)


def candidate_subspace(directions, picks, tol=1e-3):
    """directions: [L, K, D] raw differences of means; picks: list of (layer, position) in priority order.
    Returns the orthonormal basis of the chosen candidates (see orthonormal_basis)."""
    return orthonormal_basis(torch.stack([directions[l, k] for l, k in picks]), tol)


def project_out_subspace(x, R):
    """Remove from x [..., D] everything that lies in the span of the orthonormal rows of R [m, D]."""
    return x - (x @ R.T) @ R


def ablation_hooks_subspace(model, R):
    """Like intervene.ablation_hooks, but for several directions at once."""
    names = ["hook_embed"]
    for i in range(model.cfg.n_layer):
        names += [f"blocks.{i}.hook_attn_out", f"blocks.{i}.hook_mlp_out"]
    return {name: (lambda x, hook_point: project_out_subspace(x, R)) for name in names}


def orthogonalize_qwen_subspace(model, R):
    """A NEW Qwen2 whose weights cannot write anything in the span of R (embedding, every W_O, every W_down)."""
    from rlab.models.qwen2 import Qwen2

    new = Qwen2(model.cfg)
    new.load_state_dict(model.state_dict())
    with torch.no_grad():
        new.W_E.copy_(project_out_subspace(new.W_E, R))                    # rows are stream vectors
        for block in new.blocks:
            block.attn.W_O.copy_(project_out_subspace(block.attn.W_O, R))  # [in, D]: each row is a stream vector
            block.mlp.W_down.copy_(project_out_subspace(block.mlp.W_down, R))
    return new.eval()