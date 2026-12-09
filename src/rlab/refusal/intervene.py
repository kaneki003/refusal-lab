"""Changing the model with a direction r: remove it (run time or in the weights), or add it."""
import torch

from rlab.analysis.directions import orthogonalize_writer, project_out


def ablation_hooks(model, r):
    """Hooks that project the UNIT vector r out of everything that writes into the residual stream:
    the embedding output and every block's attention output and MLP output. After this, the stream
    has no component along r anywhere."""
    names = ["hook_embed"]
    for i in range(model.cfg.n_layer):
        names += [f"blocks.{i}.hook_attn_out", f"blocks.{i}.hook_mlp_out"]
    return {name: (lambda x, hook_point: project_out(x, r)) for name in names}


def addition_hooks(layer, vector):
    """Hooks that ADD `vector` ([D]) to the stream entering block `layer`, at every position."""
    return {f"blocks.{layer}.hook_resid_pre": lambda x, hook_point: x + vector}


def orthogonalize_qwen(model, r):
    """Return a NEW Qwen2 whose weights can no longer write along the unit vector r:
    the embedding table's rows, every attention W_O and every MLP W_down. The unembedding W_U is NOT changed
    (it reads from the stream; it does not write into it). Same effect as ablation_hooks, for every input."""
    from rlab.models.qwen2 import Qwen2

    new = Qwen2(model.cfg)
    new.load_state_dict(model.state_dict())
    with torch.no_grad():
        new.W_E.copy_(new.W_E - (new.W_E @ r).unsqueeze(-1) * r)          # [V, D]: each row loses its r part
        for block in new.blocks:
            W, _ = orthogonalize_writer(block.attn.W_O, None, r)
            block.attn.W_O.copy_(W)
            W, _ = orthogonalize_writer(block.mlp.W_down, None, r)
            block.mlp.W_down.copy_(W)
    return new.eval()
def project_at_layers_hooks(layers, r):
    """Hooks that project the unit vector r out of the stream ENTERING each listed block, and nothing else.
    Unlike ablation_hooks, later layers can write r back in, so this is a much weaker edit."""
    return {f"blocks.{l}.hook_resid_pre": (lambda x, hook_point: project_out(x, r)) for l in layers}
