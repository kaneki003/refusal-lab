import torch

from rlab.analysis.attribution import contribution, dla, final_ln_scale


def run(ours, T=8, seed=0, batch=1):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 50257, (batch, T), generator=g)
    logits, cache = ours.run_with_cache(tokens)
    return tokens, logits, cache


def rand_direction(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(768, generator=g) / 768 ** 0.5


def test_scale_reproduces_the_real_layernorm_output(ours):
    _, _, cache = run(ours)
    scale = final_ln_scale(ours, cache)
    resid = cache["blocks.11.hook_resid_post"]
    normalized = cache["ln_final.hook_normalized"]
    assert torch.allclose((resid - resid.mean(-1, keepdim=True)) / scale, normalized, atol=1e-4)


def test_contributions_add_up_to_the_final_layernorm_readout(ours):
    _, _, cache = run(ours)
    d = rand_direction()
    total = sum(dla(ours, cache, d).values())
    with torch.no_grad():
        expected = ours.ln_final(cache["blocks.11.hook_resid_post"][:, -1]) @ d
    assert torch.allclose(total, expected, atol=1e-3, rtol=1e-4)


def test_contributions_add_up_to_a_real_logit_difference(ours):
    _, logits, cache = run(ours)
    a, b = 123, 4567
    d = (ours.W_E[a] - ours.W_E[b]).detach()
    total = sum(dla(ours, cache, d).values())
    expected = logits[:, -1, a] - logits[:, -1, b]
    assert torch.allclose(total, expected, atol=2e-3, rtol=1e-4)


def test_contributions_add_up_to_a_single_token_logit(ours):
    _, logits, cache = run(ours)
    d = ours.W_E[999].detach()
    total = sum(dla(ours, cache, d).values())
    assert torch.allclose(total, logits[:, -1, 999], atol=2e-3, rtol=1e-4)


def test_other_positions_and_batches(ours):
    _, logits, cache = run(ours, batch=2)
    d = ours.W_E[5].detach()
    parts = dla(ours, cache, d, position=3)
    assert all(v.shape == (2,) for v in parts.values())
    assert torch.allclose(sum(parts.values()), logits[:, 3, 5], atol=2e-3, rtol=1e-4)


def test_component_names(ours):
    _, _, cache = run(ours)
    parts = dla(ours, cache, rand_direction())
    assert len(parts) == 2 + 24 + 1
    assert "hook_embed" in parts and "blocks.11.hook_mlp_out" in parts and "ln_final_bias" in parts


def test_a_zero_direction_gets_zero_everywhere(ours):
    _, _, cache = run(ours)
    for v in dla(ours, cache, torch.zeros(768)).values():
        assert torch.equal(v, torch.zeros_like(v))