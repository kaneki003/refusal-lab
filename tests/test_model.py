import pytest
import torch

from rlab.hooks import HookPoint
from rlab.models.gpt2 import GPT2, GPT2Config

TINY = GPT2Config(n_layer=2, n_head=4, d_model=32, d_mlp=128, vocab_size=100, n_ctx=16)


def test_forward_shape_and_finite():
    model = GPT2(TINY)
    tokens = torch.randint(0, 100, (3, 10))
    logits = model(tokens)
    assert logits.shape == (3, 10, 100)
    assert torch.isfinite(logits).all()


def test_hook_names():
    model = GPT2(TINY)
    names = list(model.hook_dict)
    assert names[:3] == ["hook_embed", "hook_pos_embed", "hook_resid_embed"]
    assert "blocks.1.hook_resid_post" in names
    assert "blocks.0.attn.hook_pattern" in names
    assert "ln_final.hook_normalized" in names
    assert len(names) == 15 * TINY.n_layer + 4      # 15 per block, plus 3 embeddings, plus final LN
    assert all(isinstance(hp, HookPoint) for hp in model.hook_dict.values())
    assert all(hp.name == name for name, hp in model.hook_dict.items())


def test_tied_unembedding_has_no_extra_parameter():
    model = GPT2(TINY)
    names = [n for n, _ in model.named_parameters()]
    assert len(names) == 2 + 12 * TINY.n_layer + 2      # W_E, W_pos, 12 per layer, ln_final w and b
    assert "W_E" in names and "W_pos" in names
    assert not any("unembed" in n.lower() or n.startswith("W_U") for n in names)


def test_full_size_model_builds_and_runs():
    model = GPT2()
    assert sum(p.numel() for p in model.parameters()) == 124_439_808
    assert model(torch.randint(0, 50257, (2, 10))).shape == (2, 10, 50257)
    assert "blocks.11.hook_resid_post" in model.hook_dict


def test_rejects_bad_inputs():
    model = GPT2(TINY)
    with pytest.raises(ValueError):
        model(torch.randint(0, 100, (10,)))              # missing batch dimension
    with pytest.raises(ValueError):
        model(torch.randint(0, 100, (1, 17)))            # longer than n_ctx=16


def test_zeroing_a_block_changes_output_and_embedding_hook_works():
    torch.manual_seed(0)
    model = GPT2(TINY)
    tokens = torch.randint(0, 100, (1, 8))
    base = model(tokens)
    with model.hooks({"blocks.0.hook_mlp_out": lambda t, hp: torch.zeros_like(t)}):
        changed = model(tokens)
    assert not torch.allclose(base, changed)
    assert torch.equal(model(tokens), base)
    with model.hooks({"hook_pos_embed": lambda t, hp: torch.zeros_like(t)}):
        assert not torch.allclose(model(tokens), base)