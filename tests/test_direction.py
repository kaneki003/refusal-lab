import torch

from rlab.refusal import direction


def test_mean_diff_unit_scores_auc():
    a = torch.randn(10, 2, 3, 8) + 3.0
    b = torch.randn(12, 2, 3, 8)
    d = direction.mean_diff(a, b)
    assert d.shape == (2, 3, 8)
    assert torch.allclose(d, a.mean(0) - b.mean(0))
    assert torch.allclose(direction.unit(d).norm(dim=-1), torch.ones(2, 3), atol=1e-6)
    s = direction.scores(a, d)
    assert s.shape == (10, 2, 3)
    assert torch.allclose(s[:, 1, 2], a[:, 1, 2] @ direction.unit(d[1, 2]), atol=1e-5)
    assert direction.auc(torch.tensor([3.0, 4.0]), torch.tensor([0.0, 1.0])) == 1.0
    assert direction.auc(torch.tensor([0.0, 1.0]), torch.tensor([3.0, 4.0])) == 0.0
    assert direction.auc(torch.tensor([1.0]), torch.tensor([1.0])) == 0.5
    auc = direction.separation_auc(a, b, d)
    assert auc.shape == (2, 3) and (auc > 0.95).all()
    noise = direction.separation_auc(torch.randn(40, 2, 3, 8), torch.randn(40, 2, 3, 8), d)
    assert ((noise > 0.2) & (noise < 0.8)).all()


def test_unit_of_zero_vector_is_zero_not_nan():
    u = direction.unit(torch.zeros(2, 5))
    assert torch.isfinite(u).all() and u.abs().max() == 0
    assert torch.allclose(direction.unit(torch.tensor([3.0, 4.0])), torch.tensor([0.6, 0.8]))


def test_cosine_between_layers():
    d = torch.randn(5, 8)
    m = direction.cosine_between_layers(d)
    assert m.shape == (5, 5) and torch.allclose(m.diagonal(), torch.ones(5), atol=1e-5) and torch.allclose(m, m.T, atol=1e-6)
    same = direction.cosine_between_layers(torch.stack([d[0], 2 * d[0]]))
    assert torch.allclose(same, torch.ones(2, 2), atol=1e-5)