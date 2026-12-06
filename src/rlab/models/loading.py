"""Copy Hugging Face GPT-2 weights into our GPT2. A pure name mapping: NO transposes."""
import torch

# HF key (per layer, with "transformer.h.{i}." in front)  ->  our name (with "blocks.{i}." in front)
PER_LAYER = {
    "ln_1.weight": "ln1.w",
    "ln_1.bias": "ln1.b",
    "attn.c_attn.weight": "attn.W_qkv",
    "attn.c_attn.bias": "attn.b_qkv",
    "attn.c_proj.weight": "attn.W_O",
    "attn.c_proj.bias": "attn.b_O",
    "ln_2.weight": "ln2.w",
    "ln_2.bias": "ln2.b",
    "mlp.c_fc.weight": "mlp.W_in",
    "mlp.c_fc.bias": "mlp.b_in",
    "mlp.c_proj.weight": "mlp.W_out",
    "mlp.c_proj.bias": "mlp.b_out",
}

# Keys we deliberately do not copy.
IGNORED_KEYS = {"lm_head.weight"}                    # tied to transformer.wte.weight
# NOTE the leading dots. A bare "attn.bias" suffix would ALSO match real weights such as "...attn.c_attn.bias",
# and would let lookalike unknown keys such as "...extra_attn.bias" slip through unreported.
IGNORED_SUFFIXES = (".attn.bias", ".attn.masked_bias")   # old causal-mask buffers; we compute our own


def build_name_map(n_layer):
    """Return {hf_key: our_parameter_name} for every tensor we copy."""
    mapping = {
        "transformer.wte.weight": "W_E",
        "transformer.wpe.weight": "W_pos",
        "transformer.ln_f.weight": "ln_final.w",
        "transformer.ln_f.bias": "ln_final.b",
    }
    for i in range(n_layer):
        for hf_name, our_name in PER_LAYER.items():
            mapping[f"transformer.h.{i}.{hf_name}"] = f"blocks.{i}.{our_name}"
    return mapping


def load_gpt2_weights(model, hf_state_dict, verbose=True):
    """Copy weights from a Hugging Face GPT-2 state dict into `model`. Returns the tensor count."""
    name_map = build_name_map(model.cfg.n_layer)
    our_params = dict(model.named_parameters())

    # 1. Every HF key must be either mapped or deliberately ignored, and every mapped key must exist.
    unexpected = [
        k for k in hf_state_dict
        if k not in name_map and k not in IGNORED_KEYS and not k.endswith(IGNORED_SUFFIXES)
    ]
    missing = [k for k in name_map if k not in hf_state_dict]
    if unexpected or missing:
        raise KeyError(f"HF keys we do not know how to load: {unexpected}; keys missing from HF: {missing}")

    # 2. The tied unembedding must really be the same matrix as the embedding.
    if "lm_head.weight" in hf_state_dict:
        if not torch.equal(hf_state_dict["lm_head.weight"], hf_state_dict["transformer.wte.weight"]):
            raise ValueError("lm_head.weight differs from transformer.wte.weight; the tied-unembedding assumption is wrong")

    # 3. Copy, checking every shape first.
    assigned = set()
    with torch.no_grad():
        for hf_key, our_name in name_map.items():
            src, dst = hf_state_dict[hf_key], our_params[our_name]
            if src.shape != dst.shape:
                raise ValueError(f"shape mismatch for {our_name}: HF {hf_key} is {tuple(src.shape)}, ours is {tuple(dst.shape)}")
            dst.copy_(src)
            assigned.add(our_name)

    # 4. Every parameter of ours must have been assigned exactly once.
    leftover = set(our_params) - assigned
    if leftover:
        raise KeyError(f"our parameters that were never loaded: {sorted(leftover)}")

    if verbose:
        print(f"loaded {len(assigned)} parameters")
    return len(assigned)