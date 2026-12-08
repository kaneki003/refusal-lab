import pytest
import torch

from rlab.models.loading_qwen import build_name_map, load_qwen2_weights
from rlab.models.qwen2 import Qwen2, config_from_hf


def test_name_map_covers_everything(hf_qwen):
    keys = set(hf_qwen.state_dict())
    mapped = set(build_name_map(4)) | {"lm_head.weight"}
    assert keys == mapped


def test_loader_transposes_linear_weights(hf_qwen, ours_qwen):
    sd = hf_qwen.state_dict()
    assert torch.equal(ours_qwen.blocks[1].attn.W_k, sd["model.layers.1.self_attn.k_proj.weight"].T)
    assert torch.equal(ours_qwen.blocks[2].mlp.W_down, sd["model.layers.2.mlp.down_proj.weight"].T)
    assert torch.equal(ours_qwen.W_E, sd["model.embed_tokens.weight"])           # embedding NOT transposed
    assert torch.equal(ours_qwen.W_U, sd["lm_head.weight"].T)


def test_loader_tied_weights_and_errors(hf_qwen):
    sd = dict(hf_qwen.state_dict())
    del sd["lm_head.weight"]
    m = Qwen2(config_from_hf(hf_qwen.config))
    load_qwen2_weights(m, sd, verbose=False)
    assert torch.equal(m.W_U, sd["model.embed_tokens.weight"].T)
    sd2 = dict(hf_qwen.state_dict()); sd2["model.layers.0.extra.weight"] = torch.zeros(1)
    with pytest.raises(KeyError):
        load_qwen2_weights(Qwen2(config_from_hf(hf_qwen.config)), sd2, verbose=False)
    sd3 = dict(hf_qwen.state_dict()); del sd3["model.layers.3.self_attn.q_proj.bias"]
    with pytest.raises(KeyError):
        load_qwen2_weights(Qwen2(config_from_hf(hf_qwen.config)), sd3, verbose=False)