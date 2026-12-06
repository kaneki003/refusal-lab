import torch
import torch.nn.functional as F

from rlab.hooks import HookPoint
from rlab.models.gpt2 import MLP, GPT2Config, TransformerBlock

TINY = GPT2Config(n_layer=2, n_head=4, d_model=32, d_mlp=128, vocab_size=100, n_ctx=16)


def randomise(module, seed=0, std=0.3):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, std)
    return module


def test_mlp_matches_manual_formula():
    mlp = randomise(MLP(TINY))
    x = torch.randn(2, 5, 32)
    ref = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh") @ mlp.W_out + mlp.b_out
    assert torch.allclose(mlp(x), ref, atol=1e-5)


def test_mlp_hook_shapes():
    mlp = randomise(MLP(TINY))
    seen = {}
    mlp.hook_pre.add_hook(lambda t, hp: seen.__setitem__("pre", t.shape))
    mlp.hook_post.add_hook(lambda t, hp: seen.__setitem__("post", t.shape))
    mlp(torch.randn(2, 5, 32))
    assert seen["pre"] == seen["post"] == (2, 5, 128)


def test_block_hook_names():
    block = TransformerBlock(TINY)
    names = {n for n, m in block.named_modules() if isinstance(m, HookPoint)}
    assert names == {
        "hook_resid_pre", "hook_attn_out", "hook_resid_mid", "hook_mlp_out", "hook_resid_post",
        "ln1.hook_normalized", "ln2.hook_normalized",
        "attn.hook_q", "attn.hook_k", "attn.hook_v", "attn.hook_scores", "attn.hook_pattern", "attn.hook_z",
        "mlp.hook_pre", "mlp.hook_post",
    }


def test_block_is_the_sum_of_its_parts():
    block = randomise(TransformerBlock(TINY), std=0.2)
    x = torch.randn(2, 6, 32)
    mid = x + block.attn(block.ln1(x))
    ref = mid + block.mlp(block.ln2(mid))
    assert torch.allclose(block(x), ref, atol=1e-5)


def test_block_residual_hooks_are_consistent():
    block = randomise(TransformerBlock(TINY), std=0.2)
    x = torch.randn(2, 6, 32)
    seen = {}
    for name in ("hook_resid_pre", "hook_attn_out", "hook_resid_mid", "hook_mlp_out", "hook_resid_post"):
        getattr(block, name).add_hook(lambda t, hp, n=name: seen.__setitem__(n, t.clone()))
    block(x)
    assert torch.equal(seen["hook_resid_pre"], x)
    assert torch.allclose(seen["hook_resid_mid"], seen["hook_resid_pre"] + seen["hook_attn_out"])
    assert torch.allclose(seen["hook_resid_post"], seen["hook_resid_mid"] + seen["hook_mlp_out"])


def test_block_zeroing_both_outputs_makes_it_the_identity():
    block = randomise(TransformerBlock(TINY), std=0.2)
    x = torch.randn(2, 6, 32)
    block.hook_attn_out.add_hook(lambda t, hp: torch.zeros_like(t))
    block.hook_mlp_out.add_hook(lambda t, hp: torch.zeros_like(t))
    assert torch.equal(block(x), x)