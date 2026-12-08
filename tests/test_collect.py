import pytest
import torch

from rlab.refusal import collect


def ids_for(tok, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        T = 12 + (i % 3)
        out.append(torch.randint(5, 280, (1, T), generator=g))
    return out


def test_collect_resid_layer_and_position(ours_qwen):
    ids_list = ids_for(None, 3)
    h = collect.collect_resid(ours_qwen, ids_list, k=3)
    assert h.shape == (3, 4, 3, 64)
    _, c = ours_qwen.run_with_cache(ids_list[1])
    for l in range(4):
        assert torch.equal(h[1, l], c[f"blocks.{l}.hook_resid_pre"][0, -3:])
    assert torch.equal(h[1, 2, 2], c["blocks.2.hook_resid_pre"][0, -1])               # last position
    with pytest.raises(ValueError):
        collect.collect_resid(ours_qwen, [torch.zeros(1, 2, dtype=torch.long)], k=3)