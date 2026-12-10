import pytest
import torch

from rlab.chat_cli.sampling import make_sampler


def draws(sampler, logits, n):
    return [sampler(logits) for _ in range(n)]


def test_temperature_zero_is_greedy():
    s = make_sampler(temperature=0.0)
    logits = torch.tensor([0.1, 3.0, -1.0, 2.9])
    assert draws(s, logits, 5) == [1] * 5


def test_same_seed_same_draws_different_seed_differs():
    logits = torch.zeros(50)
    a = draws(make_sampler(1.0, seed=3), logits, 30)
    b = draws(make_sampler(1.0, seed=3), logits, 30)
    c = draws(make_sampler(1.0, seed=4), logits, 30)
    assert a == b and a != c


def test_follows_the_softmax_distribution():
    logits = torch.log(torch.tensor([0.7, 0.3]))
    d = draws(make_sampler(1.0, seed=0), logits, 600)
    assert abs(sum(x == 0 for x in d) / 600 - 0.7) < 0.07


def test_low_temperature_sharpens_and_high_flattens():
    logits = torch.log(torch.tensor([0.6, 0.4]))
    sharp = draws(make_sampler(0.1, seed=1), logits, 300)
    flat = draws(make_sampler(5.0, seed=1), logits, 300)
    assert sum(x == 0 for x in sharp) / 300 > 0.9
    assert 0.4 < sum(x == 0 for x in flat) / 300 < 0.6


def test_top_k_one_is_greedy_even_when_hot():
    logits = torch.tensor([1.0, 1.1, 0.9, 1.05])
    assert set(draws(make_sampler(10.0, top_k=1, seed=2), logits, 60)) == {1}


def test_top_k_limits_the_candidates():
    logits = torch.tensor([5.0, 4.9, 4.8, 4.7, 4.6])
    assert set(draws(make_sampler(5.0, top_k=2, seed=2), logits, 200)) == {0, 1}


def test_top_p_keeps_the_smallest_nucleus():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.1, 0.1]))
    got = set(draws(make_sampler(1.0, top_p=0.7, seed=5), logits, 400))
    assert got == {0, 1}                              # 0.5 alone is not enough (< 0.7), 0.5 + 0.3 is


def test_tiny_top_p_still_returns_the_best_token():
    logits = torch.tensor([0.0, 4.0, 1.0])
    assert set(draws(make_sampler(1.0, top_p=0.01, seed=1), logits, 40)) == {1}


def test_invalid_settings_are_rejected():
    for kw in ({"temperature": -1}, {"top_p": 0.0}, {"top_p": 1.5}, {"top_k": -2}):
        with pytest.raises(ValueError):
            make_sampler(**kw)