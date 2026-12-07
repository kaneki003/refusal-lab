import torch

from rlab.analysis.decompose import residual_components


def full_cache(ours, T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 50257, (1, T), generator=g)
    _, cache = ours.run_with_cache(tokens)
    return cache


def test_the_pieces_add_up_to_the_stream_at_every_layer(ours):
    cache = full_cache(ours)
    for layer in range(12):
        parts = residual_components(cache, layer)
        assert len(parts) == 2 + 2 * (layer + 1)
        total = sum(parts.values())
        assert torch.allclose(total, cache[f"blocks.{layer}.hook_resid_post"], atol=1e-3, rtol=1e-4), layer


def test_names_and_order(ours):
    names = list(residual_components(full_cache(ours), 1))
    assert names == [
        "hook_embed", "hook_pos_embed",
        "blocks.0.hook_attn_out", "blocks.0.hook_mlp_out",
        "blocks.1.hook_attn_out", "blocks.1.hook_mlp_out",
    ]


def test_removing_one_piece_removes_exactly_its_contribution(ours):
    cache = full_cache(ours)
    parts = residual_components(cache, 11)
    without_mlp5 = sum(v for k, v in parts.items() if k != "blocks.5.hook_mlp_out")
    expected = cache["blocks.11.hook_resid_post"] - cache["blocks.5.hook_mlp_out"]
    assert torch.allclose(without_mlp5, expected, atol=1e-3, rtol=1e-4)