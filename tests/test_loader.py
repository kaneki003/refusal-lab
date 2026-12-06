import pytest
import torch
from transformers import GPT2LMHeadModel

from rlab.models.gpt2 import GPT2
from rlab.models.loading import build_name_map, load_gpt2_weights


def fresh_model():
    return GPT2()


def test_name_map_has_148_entries():
    assert len(build_name_map(12)) == 2 + 12 * 12 + 2


def test_loads_exactly_148_tensors(hf_model):
    assert load_gpt2_weights(fresh_model(), hf_model.state_dict(), verbose=False) == 148


def test_weights_land_in_the_right_places_with_no_transposes(hf_model):
    sd = hf_model.state_dict()
    model = fresh_model()
    load_gpt2_weights(model, sd, verbose=False)
    assert torch.equal(model.W_E, sd["transformer.wte.weight"])
    assert torch.equal(model.W_pos, sd["transformer.wpe.weight"])
    assert torch.equal(model.blocks[3].attn.W_qkv, sd["transformer.h.3.attn.c_attn.weight"])
    assert torch.equal(model.blocks[3].attn.W_O, sd["transformer.h.3.attn.c_proj.weight"])
    assert torch.equal(model.blocks[7].mlp.W_in, sd["transformer.h.7.mlp.c_fc.weight"])
    assert torch.equal(model.blocks[7].mlp.W_out, sd["transformer.h.7.mlp.c_proj.weight"])
    assert torch.equal(model.ln_final.w, sd["transformer.ln_f.weight"])


def test_c_attn_bias_is_loaded_not_ignored(hf_model):
    # Regression test for the suffix trap: "attn.c_attn.bias" ends with "attn.bias" but is a REAL weight.
    sd = hf_model.state_dict()
    model = fresh_model()
    load_gpt2_weights(model, sd, verbose=False)
    for i in range(12):
        assert torch.equal(model.blocks[i].attn.b_qkv, sd[f"transformer.h.{i}.attn.c_attn.bias"])


def test_shape_mismatch_raises_like_the_conv1d_trap(hf_model):
    sd = dict(hf_model.state_dict())
    sd["transformer.h.0.mlp.c_fc.weight"] = sd["transformer.h.0.mlp.c_fc.weight"].T.contiguous()
    with pytest.raises(ValueError, match="shape mismatch"):
        load_gpt2_weights(fresh_model(), sd, verbose=False)


def test_missing_key_raises(hf_model):
    sd = dict(hf_model.state_dict())
    del sd["transformer.h.5.ln_2.bias"]
    with pytest.raises(KeyError, match="ln_2.bias"):
        load_gpt2_weights(fresh_model(), sd, verbose=False)


def test_unknown_key_raises(hf_model):
    sd = dict(hf_model.state_dict())
    sd["transformer.h.0.mystery.weight"] = torch.zeros(1)
    with pytest.raises(KeyError, match="mystery"):
        load_gpt2_weights(fresh_model(), sd, verbose=False)


def test_lookalike_unknown_key_is_not_silently_ignored(hf_model):
    # "extra_attn.bias" ends with the text "attn.bias" but is NOT a mask buffer. Only keys ending in ".attn.bias"
    # (with the leading dot) may be ignored.
    sd = dict(hf_model.state_dict())
    sd["transformer.h.0.extra_attn.bias"] = torch.zeros(1)
    with pytest.raises(KeyError, match="extra_attn"):
        load_gpt2_weights(fresh_model(), sd, verbose=False)


def test_mask_buffers_are_ignored(hf_model):
    sd = dict(hf_model.state_dict())
    sd["transformer.h.0.attn.bias"] = torch.ones(1, 1, 1024, 1024)       # old-style causal-mask buffer
    sd["transformer.h.0.attn.masked_bias"] = torch.tensor(-1e4)
    assert load_gpt2_weights(fresh_model(), sd, verbose=False) == 148


def test_from_pretrained_uses_the_loader(hf_model, monkeypatch):
    # Reuse the already-loaded reference instead of downloading a second copy.
    monkeypatch.setattr(GPT2LMHeadModel, "from_pretrained", classmethod(lambda cls, *a, **k: hf_model))
    model = GPT2.from_pretrained()
    assert torch.equal(model.W_E, hf_model.state_dict()["transformer.wte.weight"])
    assert not model.training