import torch

from rlab.models.qwen2 import RMSNorm, apply_rope, config_from_hf, rope_cos_sin, rotate_half


def test_config_read_from_hf(hf_qwen):
    c = config_from_hf(hf_qwen.config)
    assert (c.n_layer, c.n_head, c.n_kv_head, c.d_model, c.d_mlp, c.vocab_size) == (4, 4, 2, 64, 128, 300)
    assert c.d_head == 16 and c.rope_theta == 1000.0 and c.eps == 1e-6


def test_rmsnorm_formula():
    n = RMSNorm(8, eps=1e-6)
    n.w.data = torch.arange(1.0, 9.0)
    x = torch.randn(2, 3, 8)
    expect = x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * n.w
    assert torch.allclose(n(x), expect, atol=1e-6)
    assert not torch.allclose(n(x), n(x + 5.0))      # no mean subtraction: shifting the input matters


def test_rotate_half():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert rotate_half(x).tolist() == [-3.0, -4.0, 1.0, 2.0]


def test_rope_position_zero_is_identity_and_preserves_norm():
    cos, sin = rope_cos_sin(6, 16, 10000.0)
    x = torch.randn(1, 2, 6, 16)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(y[:, :, 0], x[:, :, 0], atol=1e-6)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_scores_depend_only_on_relative_position():
    cos, sin = rope_cos_sin(12, 16, 10000.0)
    q, k = torch.randn(16), torch.randn(16)
    Q = apply_rope(q.expand(1, 1, 12, 16), cos, sin)[0, 0]
    K = apply_rope(k.expand(1, 1, 12, 16), cos, sin)[0, 0]
    assert torch.allclose(Q[5] @ K[2], Q[9] @ K[6], atol=1e-4)      # both are 3 apart
    assert not torch.allclose(Q[5] @ K[2], Q[9] @ K[5], atol=1e-4)