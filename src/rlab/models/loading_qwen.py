"""Copy Hugging Face Qwen2 weights into our Qwen2.

Unlike GPT-2, HF stores nn.Linear weights as [out, in]; our layout is [in, out], so every matrix
EXCEPT the embedding table is transposed on the way in. The embedding stays [vocab, d_model].
"""
import torch

# (hf name inside a layer) -> (our name inside a block, transpose?)
PER_LAYER = {
    "input_layernorm.weight": ("ln1.w", False),
    "self_attn.q_proj.weight": ("attn.W_q", True),
    "self_attn.q_proj.bias": ("attn.b_q", False),
    "self_attn.k_proj.weight": ("attn.W_k", True),
    "self_attn.k_proj.bias": ("attn.b_k", False),
    "self_attn.v_proj.weight": ("attn.W_v", True),
    "self_attn.v_proj.bias": ("attn.b_v", False),
    "self_attn.o_proj.weight": ("attn.W_O", True),
    "post_attention_layernorm.weight": ("ln2.w", False),
    "mlp.gate_proj.weight": ("mlp.W_gate", True),
    "mlp.up_proj.weight": ("mlp.W_up", True),
    "mlp.down_proj.weight": ("mlp.W_down", True),
}
IGNORED_SUFFIXES = (".rotary_emb.inv_freq",)       # recomputed by rope_cos_sin


def build_name_map(n_layer):
    """{hf_key: (our_parameter_name, transpose)} for every tensor we copy (lm_head handled separately)."""
    mapping = {
        "model.embed_tokens.weight": ("W_E", False),
        "model.norm.weight": ("ln_final.w", False),
    }
    for i in range(n_layer):
        for hf_name, (our_name, transpose) in PER_LAYER.items():
            mapping[f"model.layers.{i}.{hf_name}"] = (f"blocks.{i}.{our_name}", transpose)
    return mapping


def load_qwen2_weights(model, hf_state_dict, verbose=True):
    """Copy a Hugging Face Qwen2 state dict into `model`. Returns the number of tensors assigned."""
    name_map = build_name_map(model.cfg.n_layer)
    our_params = dict(model.named_parameters())
    sd = dict(hf_state_dict)

    # lm_head: if absent (tied weights stored once) the unembedding is the embedding table.
    if "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    name_map["lm_head.weight"] = ("W_U", True)

    unexpected = [k for k in sd if k not in name_map and not k.endswith(IGNORED_SUFFIXES)]
    missing = [k for k in name_map if k not in sd]
    if unexpected or missing:
        raise KeyError(f"HF keys we do not know how to load: {unexpected}; keys missing from HF: {missing}")

    assigned = set()
    with torch.no_grad():
        for hf_key, (our_name, transpose) in name_map.items():
            src = sd[hf_key].detach().to(torch.float32)
            if transpose:
                src = src.T
            dst = our_params[our_name]
            if src.shape != dst.shape:
                raise ValueError(f"shape mismatch for {our_name}: HF {hf_key} gives {tuple(src.shape)}, ours is {tuple(dst.shape)}")
            dst.copy_(src)
            assigned.add(our_name)

    leftover = set(our_params) - assigned
    if leftover:
        raise KeyError(f"our parameters that were never loaded: {sorted(leftover)}")
    if verbose:
        print(f"loaded {len(assigned)} parameters")
    return len(assigned)