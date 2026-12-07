"""Split an attention layer's output into the contribution of each head."""
import torch

from rlab.analysis.attribution import contribution, final_ln_scale


@torch.no_grad()
def head_outputs(model, cache, layer):
    """What each head wrote into the stream. Returns [B, T, H, D].
    Sum over the head dimension, plus the bias b_O, equals the layer's hook_attn_out."""
    z = cache[f"blocks.{layer}.attn.hook_z"]                         # [B, T, D] = heads side by side
    B, T, D = z.shape
    H = model.cfg.n_head
    W_O = model.blocks[layer].attn.W_O.detach()                      # [D, D]
    z_heads = z.reshape(B, T, H, D // H)                             # [B, T, H, Dh]
    W_heads = W_O.reshape(H, D // H, D)                              # [H, Dh, D]: head h owns rows h*Dh:(h+1)*Dh
    return torch.einsum("bthd,hde->bthe", z_heads, W_heads)


@torch.no_grad()
def dla_heads(model, cache, direction, position=-1):
    """Direct logit attribution of every attention head. Returns [n_layer, n_head, B].
    (The bias b_O of each layer is not part of any head; see the test for how it fits.)"""
    scale = final_ln_scale(model, cache)[:, position]
    rows = []
    for layer in range(model.cfg.n_layer):
        per_head = head_outputs(model, cache, layer)[:, position]    # [B, H, D]
        rows.append(torch.stack(
            [contribution(model, per_head[:, h], scale, direction) for h in range(model.cfg.n_head)]
        ))                                                           # [H, B]
    return torch.stack(rows)