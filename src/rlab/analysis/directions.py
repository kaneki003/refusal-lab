"""Directions in the residual stream: find one, remove it at run time, remove it from the weights."""
import torch


def diff_of_means(a, b):
    """Unit vector pointing from the average of `b` to the average of `a`. a: [N, D], b: [M, D] -> [D]."""
    d = a.mean(dim=0) - b.mean(dim=0)
    return d / d.norm()


def project_out(x, r):
    """Remove the component of x along the UNIT vector r:  x - (x . r) r.   x: [..., D], r: [D]."""
    return x - (x @ r).unsqueeze(-1) * r


def orthogonalize_writer(W, b, r):
    """Edit a matrix that WRITES into the stream (output = x @ W + b) so that its output never has a
    component along r. W: [in, D]; b: [D] or None. Same as project_out(x @ W + b, r) for every x."""
    W2 = W - (W @ r).unsqueeze(-1) * r
    b2 = None if b is None else b - (b @ r) * r
    return W2, b2


def orthogonalize_blocks(model, r):
    """Return a NEW GPT2 in which every block's attention-output and MLP-output matrices (and their biases)
    can no longer write along r. The embeddings are NOT edited here; see the note in the guide (tied weights)."""
    from rlab.models.gpt2 import GPT2

    new = GPT2(model.cfg)
    new.load_state_dict(model.state_dict())
    with torch.no_grad():
        for block in new.blocks:
            W, b = orthogonalize_writer(block.attn.W_O, block.attn.b_O, r)
            block.attn.W_O.copy_(W)
            block.attn.b_O.copy_(b)
            W, b = orthogonalize_writer(block.mlp.W_out, block.mlp.b_out, r)
            block.mlp.W_out.copy_(W)
            block.mlp.b_out.copy_(b)
    return new.eval()


def direction_ablation_hooks(model, r, blocks=True):
    """Hooks that project r out of everything that writes into the stream:
    the embeddings (hook_resid_embed) and, if blocks=True, every hook_attn_out and hook_mlp_out."""
    names = ["hook_resid_embed"]
    if blocks:
        for i in range(model.cfg.n_layer):
            names += [f"blocks.{i}.hook_attn_out", f"blocks.{i}.hook_mlp_out"]
    return {name: (lambda x, hook_point: project_out(x, r)) for name in names}