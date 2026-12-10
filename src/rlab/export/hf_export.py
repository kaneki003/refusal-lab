"""Write one of OUR Qwen2 models back out as a normal Hugging Face checkpoint, so any tool can load it.

Important: after abliteration the embedding table and the output matrix are no longer equal, so the
checkpoint must NOT tie them (`tie_word_embeddings=False`) and must store `lm_head.weight` explicitly.
"""
import copy
from pathlib import Path

import torch

from rlab.models.loading_qwen import PER_LAYER


def to_hf_state_dict(model):
    """Our parameters -> a Hugging Face Qwen2ForCausalLM state dict (matrices transposed back to [out, in])."""
    sd = {
        "model.embed_tokens.weight": model.W_E.detach().clone(),
        "model.norm.weight": model.ln_final.w.detach().clone(),
        "lm_head.weight": model.W_U.detach().T.contiguous().clone(),
    }
    params = dict(model.named_parameters())
    for i in range(model.cfg.n_layer):
        for hf_name, (our_name, transpose) in PER_LAYER.items():
            t = params[f"blocks.{i}.{our_name}"].detach()
            sd[f"model.layers.{i}.{hf_name}"] = (t.T.contiguous() if transpose else t).clone()
    return sd


def check_config_matches(model, hf_config):
    """Raise if the Hugging Face config describes a different shape of model than ours."""
    c = model.cfg
    pairs = [("n_layer", c.n_layer, hf_config.num_hidden_layers), ("n_head", c.n_head, hf_config.num_attention_heads),
             ("n_kv_head", c.n_kv_head, hf_config.num_key_value_heads), ("d_model", c.d_model, hf_config.hidden_size),
             ("d_mlp", c.d_mlp, hf_config.intermediate_size), ("vocab_size", c.vocab_size, hf_config.vocab_size)]
    bad = [f"{n}: ours {a}, config {b}" for n, a, b in pairs if a != b]
    if bad:
        raise ValueError("config does not match the model: " + "; ".join(bad))


def save_hf(model, hf_config, out_dir, tokenizer=None, dtype=torch.float32):
    """Save `model` to `out_dir` as a Hugging Face checkpoint (config + safetensors [+ tokenizer files]).
    hf_config: the ORIGINAL model's Hugging Face config (it supplies rope settings, special tokens, etc.)."""
    from transformers import Qwen2ForCausalLM

    check_config_matches(model, hf_config)
    config = copy.deepcopy(hf_config)
    config.tie_word_embeddings = False                 # the edited embedding and output matrix differ
    hf = Qwen2ForCausalLM(config)
    hf.load_state_dict(to_hf_state_dict(model), strict=True)
    hf = hf.to(dtype)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    return out_dir

EXPORT_MANIFEST = "rlab-export.json"


def checkpoint_hashes(folder):
    """File digests for a single saved Hugging Face checkpoint, excluding its manifest."""
    from rlab.refusal.provenance import file_sha256

    return {path.name: file_sha256(path) for path in sorted(Path(folder).iterdir())
            if path.is_file() and path.name != EXPORT_MANIFEST}


def load_export_manifest(folder):
    """Validate the recorded export files before a repository consumer uses them."""
    import json

    record = json.loads((Path(folder) / EXPORT_MANIFEST).read_text(encoding="utf-8"))
    if record.get("schema") != 1 or not {"base_model", "direction_sha256", "files"} <= record.keys():
        raise ValueError("unsupported or incomplete export manifest")
    if checkpoint_hashes(folder) != record["files"]:
        raise ValueError("checkpoint files do not match the export manifest")
    return record
