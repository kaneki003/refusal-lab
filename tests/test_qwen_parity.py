import pytest
import torch


def tol(a):
    return 2e-5 * a.abs().max().item()


@pytest.mark.parametrize("T", [1, 2, 9, 17])
def test_logit_parity_with_hf(hf_qwen, ours_qwen, T):
    ids = torch.randint(0, 300, (2, T), generator=torch.Generator().manual_seed(T))
    with torch.no_grad():
        ref = hf_qwen(ids).logits
        mine = ours_qwen(ids)
    assert (ref - mine).abs().max().item() < tol(ref)


def test_kl_parity(hf_qwen, ours_qwen):
    ids = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        lp = torch.log_softmax(hf_qwen(ids).logits[0, -1], -1)
        lq = torch.log_softmax(ours_qwen(ids)[0, -1], -1)
    assert (lp.exp() * (lp - lq)).sum().item() < 1e-5


def test_causality(ours_qwen):
    a = torch.randint(0, 300, (1, 10)); b = a.clone(); b[0, 7:] = (b[0, 7:] + 1) % 300
    with torch.no_grad():
        assert torch.allclose(ours_qwen(a)[0, :7], ours_qwen(b)[0, :7], atol=1e-5)


def test_hook_names_and_shapes(ours_qwen):
    ids = torch.randint(0, 300, (2, 7))
    _, c = ours_qwen.run_with_cache(ids)
    assert c["blocks.0.hook_resid_pre"].shape == (2, 7, 64)
    assert c["blocks.0.attn.hook_q"].shape == (2, 4, 7, 16)
    assert c["blocks.0.attn.hook_k"].shape == (2, 2, 7, 16)          # 2 key/value heads, not 4
    assert c["blocks.0.attn.hook_pattern"].shape == (2, 4, 7, 7)
    assert c["blocks.0.attn.hook_z"].shape == (2, 7, 64)
    assert c["blocks.0.mlp.hook_gate"].shape == (2, 7, 128)
    assert "hook_embed" in c and "blocks.3.hook_resid_post" in c


def test_residual_stream_is_a_sum(ours_qwen):
    ids = torch.randint(0, 300, (1, 8))
    _, c = ours_qwen.run_with_cache(ids)
    for i in range(4):
        assert torch.allclose(c[f"blocks.{i}.hook_resid_pre"] + c[f"blocks.{i}.hook_attn_out"], c[f"blocks.{i}.hook_resid_mid"], atol=1e-5)
        assert torch.allclose(c[f"blocks.{i}.hook_resid_mid"] + c[f"blocks.{i}.hook_mlp_out"], c[f"blocks.{i}.hook_resid_post"], atol=1e-5)
    assert torch.equal(c["hook_embed"], c["blocks.0.hook_resid_pre"])


def test_hook_can_change_output(ours_qwen):
    ids = torch.randint(0, 300, (1, 8))
    with torch.no_grad():
        base = ours_qwen(ids)
        with ours_qwen.hooks({"blocks.1.hook_mlp_out": lambda x, h: torch.zeros_like(x)}):
            changed = ours_qwen(ids)
        assert not torch.allclose(base, changed)
        assert torch.equal(base, ours_qwen(ids))                     # hook was removed again