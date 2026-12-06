import torch
import torch.nn.functional as F

from rlab.models.gpt2 import Attention, GPT2Config

TINY = GPT2Config(n_layer=2, n_head=4, d_model=32, d_mlp=128, vocab_size=100, n_ctx=16)


def make_attention(cfg=TINY, seed=0):
    torch.manual_seed(seed)
    attn = Attention(cfg)
    with torch.no_grad():
        for p in attn.parameters():
            p.normal_(0, 0.5)       # big weights, so attention patterns are far from uniform
    return attn


def grab(store, name):
    def fn(t, hook_point):
        store[name] = t.clone()
    return fn


def test_output_shape():
    attn = make_attention()
    assert attn(torch.randn(2, 7, 32)).shape == (2, 7, 32)


def test_pattern_rows_sum_to_one_and_future_is_zero():
    attn = make_attention()
    store = {}
    attn.hook_pattern.add_hook(grab(store, "p"))
    attn(torch.randn(2, 7, 32))
    p = store["p"]
    assert p.shape == (2, 4, 7, 7)
    assert torch.allclose(p.sum(-1), torch.ones(2, 4, 7), atol=1e-5)
    above_diagonal = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    assert torch.all(p[:, :, above_diagonal] == 0)


def test_hook_shapes():
    attn = make_attention()
    store = {}
    for name in ("hook_q", "hook_k", "hook_v", "hook_scores", "hook_pattern", "hook_z"):
        getattr(attn, name).add_hook(grab(store, name))
    attn(torch.randn(2, 7, 32))
    assert store["hook_q"].shape == store["hook_k"].shape == store["hook_v"].shape == (2, 4, 7, 8)
    assert store["hook_scores"].shape == store["hook_pattern"].shape == (2, 4, 7, 7)
    assert store["hook_z"].shape == (2, 7, 32)


def test_no_peeking_at_the_future():
    attn = make_attention()
    x = torch.randn(1, 7, 32)
    x2 = x.clone()
    x2[:, -1] += 10.0                       # change ONLY the last token
    with torch.no_grad():
        out1, out2 = attn(x), attn(x2)
    assert torch.allclose(out1[:, :-1], out2[:, :-1], atol=1e-6)
    assert not torch.allclose(out1[:, -1], out2[:, -1], atol=1e-3)


def test_matches_torch_scaled_dot_product_attention():
    attn = make_attention()
    x = torch.randn(2, 7, 32)
    store = {}
    for name in ("hook_q", "hook_k", "hook_v", "hook_z"):
        getattr(attn, name).add_hook(grab(store, name))
    attn(x)
    ref = F.scaled_dot_product_attention(store["hook_q"], store["hook_k"], store["hook_v"], is_causal=True)
    ref = ref.transpose(1, 2).reshape(2, 7, 32)
    assert torch.allclose(store["hook_z"], ref, atol=1e-5)


def test_default_gpt2_sizes_work():
    attn = Attention(GPT2Config())
    assert attn.W_qkv.shape == (768, 2304) and attn.W_O.shape == (768, 768)
    assert attn(torch.randn(1, 5, 768)).shape == (1, 5, 768)