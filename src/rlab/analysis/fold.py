"""Fold LayerNorm's scale and shift into the weights that read from it."""
import torch


def fold_layernorms(model):
    """Return a NEW GPT2 with identical outputs in which ln1 and ln2 of every block are plain
    normalisation (w = 1, b = 0). Their scale and shift are moved into the next matrix:

        (n * w + b) @ W + c   =   n @ (w[:, None] * W)  +  (b @ W + c)

    The final LayerNorm is handled separately by folded_unembed()."""
    from rlab.models.gpt2 import GPT2

    new = GPT2(model.cfg)
    new.load_state_dict(model.state_dict())
    with torch.no_grad():
        for block in new.blocks:
            # attention reads from ln1
            w, b = block.ln1.w.clone(), block.ln1.b.clone()
            block.attn.b_qkv += b @ block.attn.W_qkv          # uses the OLD W, so do this first
            block.attn.W_qkv *= w[:, None]
            block.ln1.w.fill_(1.0)
            block.ln1.b.zero_()
            # the MLP reads from ln2
            w, b = block.ln2.w.clone(), block.ln2.b.clone()
            block.mlp.b_in += b @ block.mlp.W_in
            block.mlp.W_in *= w[:, None]
            block.ln2.w.fill_(1.0)
            block.ln2.b.zero_()
    return new.eval()


@torch.no_grad()
def folded_unembed(model):
    """Fold the final LayerNorm into the unembedding. Returns (W_U [D, V], b_U [V]) such that

        logits = ln_final.hook_normalized @ W_U + b_U

    where hook_normalized is the final LayerNorm's output BEFORE its own w and b."""
    W_U = model.ln_final.w.unsqueeze(1) * model.W_E.T
    b_U = model.ln_final.b @ model.W_E.T
    return W_U, b_U