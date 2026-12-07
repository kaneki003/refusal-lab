import torch

from rlab.analysis.attribution import contribution, dla, final_ln_scale
from rlab.analysis.heads import dla_heads, head_outputs


def run(ours, T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 50257, (1, T), generator=g)
    logits, cache = ours.run_with_cache(tokens)
    return tokens, logits, cache


def test_heads_plus_bias_equal_the_attention_output(ours):
    _, _, cache = run(ours)
    for layer in (0, 5, 11):
        per_head = head_outputs(ours, cache, layer)
        assert per_head.shape == (1, 8, 12, 768)
        total = per_head.sum(dim=2) + ours.blocks[layer].attn.b_O.detach()
        assert torch.allclose(total, cache[f"blocks.{layer}.hook_attn_out"], atol=1e-4, rtol=1e-4), layer


def test_a_single_head_is_only_its_own_slice(ours):
    _, _, cache = run(ours)
    layer, head = 3, 7
    z = cache[f"blocks.{layer}.attn.hook_z"]
    W_O = ours.blocks[layer].attn.W_O.detach()
    expected = z[..., head * 64:(head + 1) * 64] @ W_O[head * 64:(head + 1) * 64]
    assert torch.allclose(head_outputs(ours, cache, layer)[:, :, head], expected, atol=1e-4)


def test_head_attribution_adds_up_to_the_layer_attribution(ours):
    _, _, cache = run(ours)
    d = (ours.W_E[10] - ours.W_E[20]).detach()
    layer_level = dla(ours, cache, d)
    heads = dla_heads(ours, cache, d)
    assert heads.shape == (12, 12, 1)
    scale = final_ln_scale(ours, cache)[:, -1]
    for layer in range(12):
        bias_part = contribution(ours, ours.blocks[layer].attn.b_O.detach().expand(1, 768), scale, d)
        total = heads[layer].sum(dim=0) + bias_part
        assert torch.allclose(total, layer_level[f"blocks.{layer}.hook_attn_out"], atol=2e-3, rtol=1e-4), layer