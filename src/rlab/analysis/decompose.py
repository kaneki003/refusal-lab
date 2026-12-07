"""Split the residual stream into the separate pieces that were added to it."""


def residual_components(cache, upto_layer):
    """Return {hook_name: tensor [B, T, D]} of everything that has been added to the stream up to and
    including block `upto_layer`. Their SUM equals cache[f"blocks.{upto_layer}.hook_resid_post"].

    `cache` must come from model.run_with_cache and contain hook_embed, hook_pos_embed and the
    hook_attn_out / hook_mlp_out of every block up to upto_layer (a full cache has all of them)."""
    parts = {
        "hook_embed": cache["hook_embed"],
        "hook_pos_embed": cache["hook_pos_embed"],
    }
    for i in range(upto_layer + 1):
        parts[f"blocks.{i}.hook_attn_out"] = cache[f"blocks.{i}.hook_attn_out"]
        parts[f"blocks.{i}.hook_mlp_out"] = cache[f"blocks.{i}.hook_mlp_out"]
    return parts