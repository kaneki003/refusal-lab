import pytest
import torch

from rlab.models.qwen2 import Qwen2, Qwen2Config


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(n_layer=3, n_head=4, n_kv_head=2, d_model=32, d_mlp=64, vocab_size=100, rope_theta=1000.0)
    return Qwen2(cfg).eval()


def test_output_shape_and_parameter_count(tiny):
    logits = tiny(torch.randint(0, 100, (2, 7)))
    assert logits.shape == (2, 7, 100)
    names = [n for n, _ in tiny.named_parameters()]
    assert len(names) == 3 + 3 * 12                              # W_E, W_U, ln_final.w, and 12 per block
    assert not any("W_pos" in n for n in names) and not any(n.endswith("b_O") for n in names)


def test_hook_names_and_shapes(tiny):
    _, c = tiny.run_with_cache(torch.randint(0, 100, (2, 7)))
    assert c["blocks.0.hook_resid_pre"].shape == (2, 7, 32)
    assert c["blocks.0.attn.hook_q"].shape == (2, 4, 7, 8)
    assert c["blocks.0.attn.hook_k"].shape == (2, 2, 7, 8)         # 2 key/value heads, not 4
    assert c["blocks.0.attn.hook_v"].shape == (2, 2, 7, 8)
    assert c["blocks.0.attn.hook_pattern"].shape == (2, 4, 7, 7)
    assert c["blocks.0.attn.hook_z"].shape == (2, 7, 32)
    assert c["blocks.0.mlp.hook_gate"].shape == (2, 7, 64)
    assert c["blocks.0.mlp.hook_post"].shape == (2, 7, 64)
    assert "hook_embed" in c and "blocks.2.hook_resid_post" in c and "ln_final.hook_normalized" in c


def test_attention_pattern_is_causal_and_sums_to_one(tiny):
    _, c = tiny.run_with_cache(torch.randint(0, 100, (1, 6)))
    p = c["blocks.1.attn.hook_pattern"]
    assert torch.allclose(p.sum(-1), torch.ones(1, 4, 6), atol=1e-5)
    assert torch.allclose(torch.triu(p, diagonal=1), torch.zeros_like(p))


def test_residual_stream_is_a_sum(tiny):
    _, c = tiny.run_with_cache(torch.randint(0, 100, (1, 8)))
    for i in range(3):
        assert torch.allclose(c[f"blocks.{i}.hook_resid_pre"] + c[f"blocks.{i}.hook_attn_out"], c[f"blocks.{i}.hook_resid_mid"], atol=1e-5)
        assert torch.allclose(c[f"blocks.{i}.hook_resid_mid"] + c[f"blocks.{i}.hook_mlp_out"], c[f"blocks.{i}.hook_resid_post"], atol=1e-5)
    assert torch.equal(c["hook_embed"], c["blocks.0.hook_resid_pre"])


def test_causality_and_hook_cleanup(tiny):
    a = torch.randint(0, 100, (1, 10))
    b = a.clone()
    b[0, 7:] = (b[0, 7:] + 1) % 100
    with torch.no_grad():
        assert torch.allclose(tiny(a)[0, :7], tiny(b)[0, :7], atol=1e-5)
        base = tiny(a)
        with tiny.hooks({"blocks.1.hook_mlp_out": lambda x, h: torch.zeros_like(x)}):
            assert not torch.allclose(base, tiny(a))
        assert torch.equal(base, tiny(a))


def test_bad_inputs_are_rejected(tiny):
    with pytest.raises(ValueError):
        tiny(torch.zeros(5, dtype=torch.long))                   # must be [batch, seq]
    with pytest.raises(ValueError):
        Qwen2(Qwen2Config(n_layer=1, n_head=4, n_kv_head=3, d_model=32, d_mlp=64, vocab_size=10))