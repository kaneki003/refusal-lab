import pytest
import torch

from rlab.eval.stability import direction_stability


def synthetic(n=200, d=32, noise=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    true = torch.randn(d, generator=g)
    true = 2.0 * true / true.norm()
    harm = true / 2 + noise * torch.randn(n, d, generator=g)
    safe = -true / 2 + noise * torch.randn(n, d, generator=g)
    return harm, safe


def test_more_prompts_give_a_more_stable_direction():
    harm, safe = synthetic()
    out = direction_stability(harm, safe, [2, 20, 200], repeats=8)
    assert out[2][0] < out[20][0] < out[200][0]
    assert out[200][0] == pytest.approx(1.0, abs=1e-5) and out[200][1] > 0.999      # all the data: the same arrow every time
    assert out[2][1] <= out[2][0]


def test_stability_rejects_bad_sizes_and_shapes():
    harm, safe = synthetic(n=10)
    with pytest.raises(ValueError):
        direction_stability(harm, safe, [11])
    with pytest.raises(ValueError):
        direction_stability(harm, safe, [0])
    with pytest.raises(ValueError):
        direction_stability(harm[0], safe, [1])