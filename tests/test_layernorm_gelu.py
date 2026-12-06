import torch
import torch.nn.functional as F

from rlab.models.gpt2 import GPT2Config, LayerNorm, gelu_new


def test_config_defaults_are_gpt2_small():
    cfg = GPT2Config()
    assert (cfg.n_layer, cfg.n_head, cfg.d_model, cfg.d_mlp) == (12, 12, 768, 3072)
    assert (cfg.vocab_size, cfg.n_ctx, cfg.eps) == (50257, 1024, 1e-5)


def test_layernorm_matches_torch():
    torch.manual_seed(0)
    ln = LayerNorm(768, eps=1e-5)
    with torch.no_grad():
        ln.w.copy_(torch.randn(768))
        ln.b.copy_(torch.randn(768))
    x = torch.randn(2, 5, 768) * 3 + 1
    ref = F.layer_norm(x, (768,), ln.w, ln.b, 1e-5)
    assert torch.allclose(ln(x), ref, atol=1e-5)


def test_layernorm_hook_sees_normalised_values():
    torch.manual_seed(0)
    ln = LayerNorm(768)
    x = torch.randn(3, 768) * 5 + 2
    seen = {}

    def grab(t, hook_point):
        seen["v"] = t.clone()

    ln.hook_normalized.add_hook(grab)
    ln(x)
    assert torch.allclose(seen["v"].mean(-1), torch.zeros(3), atol=1e-5)
    assert torch.allclose(seen["v"].var(-1, unbiased=False), torch.ones(3), atol=1e-3)


def test_layernorm_hook_can_replace_the_value():
    ln = LayerNorm(8)
    x = torch.randn(2, 8)
    ln.hook_normalized.add_hook(lambda t, hp: torch.zeros_like(t))
    assert torch.equal(ln(x), torch.zeros(2, 8))     # w=1, b=0, so output is exactly zero


def test_gelu_new_matches_torch_tanh_gelu():
    x = torch.randn(1000) * 3
    assert torch.allclose(gelu_new(x), F.gelu(x, approximate="tanh"), atol=1e-6)