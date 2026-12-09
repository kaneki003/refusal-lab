import pytest
import torch

from rlab.lora.lora import LoRA
from rlab.models.qwen2 import Qwen2, Qwen2Config


@pytest.fixture()
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(n_layer=2, n_head=4, n_kv_head=2, d_model=32, d_mlp=64, vocab_size=100, rope_theta=1000.0)
    m = Qwen2(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.3)               # the default 0.02 gives logits near zero, which makes training crawl
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_starts_as_the_identity(tiny):
    lora = LoRA(tiny, rank=4)
    ids = torch.randint(0, 100, (1, 8))
    with torch.no_grad():
        assert torch.allclose(lora(ids), tiny(ids), atol=1e-6)
    assert all(float(d.detach().abs().max()) == 0 for d in lora.deltas().values())


def test_parameter_counts_and_shapes(tiny):
    lora = LoRA(tiny, rank=4)
    assert len(lora.target_names) == 2 * 4
    for name, a, b in zip(lora.target_names, lora.A, lora.B):
        n_in, n_out = dict(tiny.named_parameters())[name].shape
        assert a.shape == (n_in, 4) and b.shape == (4, n_out) and float(b.detach().abs().max()) == 0
    full = sum(p.numel() for p in tiny.parameters())
    assert 0 < lora.n_trainable() < full
    with pytest.raises(KeyError):
        LoRA(tiny, targets=("attn.W_nope",))


def test_only_lora_parameters_get_gradients(tiny):
    lora = LoRA(tiny, rank=4)
    with torch.no_grad():
        for b in lora.B:
            b.normal_(0, 0.1)
    ids = torch.randint(0, 100, (1, 8))
    lora(ids).sum().backward()
    assert all(p.grad is not None for p in lora.parameters())
    assert all(p.grad is None for p in tiny.parameters())


def test_delta_is_scaled_product_of_the_factors(tiny):
    lora = LoRA(tiny, rank=4, alpha=12.0)
    with torch.no_grad():
        for b in lora.B:
            b.normal_(0, 0.2)
    for name, a, b in zip(lora.target_names, lora.A, lora.B):
        assert torch.allclose(lora.deltas()[name], 3.0 * (a @ b), atol=1e-6)         # alpha / rank = 3


def test_delta_has_low_rank_and_merge_equals_forward(tiny):
    lora = LoRA(tiny, rank=3)
    with torch.no_grad():
        for b in lora.B:
            b.normal_(0, 0.2)
    for d in lora.deltas().values():
        assert torch.linalg.matrix_rank(d) <= 3
    merged = lora.merged()
    ids = torch.randint(0, 100, (2, 9))
    with torch.no_grad():
        assert torch.allclose(lora(ids), merged(ids), atol=1e-5)
        assert not torch.allclose(tiny(ids), merged(ids), atol=1e-3)
    name = lora.target_names[0]
    assert torch.allclose(dict(merged.named_parameters())[name] - dict(tiny.named_parameters())[name], lora.deltas()[name], atol=1e-6)
    assert float(dict(tiny.named_parameters())["W_E"].grad is None) == 1.0       # base untouched


def test_hooks_still_work_through_lora(tiny):
    lora = LoRA(tiny, rank=2)
    with torch.no_grad():
        for b in lora.B:
            b.normal_(0, 0.1)
    ids = torch.randint(0, 100, (1, 6))
    with torch.no_grad():
        base = lora(ids)
        with tiny.hooks({"blocks.0.hook_mlp_out": lambda x, h: torch.zeros_like(x)}):
            assert not torch.allclose(base, lora(ids))