import math

import pytest

from rlab.eval import stats


def test_wilson_matches_known_values():
    lo, hi = stats.wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    lo, hi = stats.wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)


def test_wilson_stays_inside_zero_one_and_shrinks_with_n():
    for k, n in [(0, 5), (5, 5), (1, 3)]:
        lo, hi = stats.wilson_interval(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0
    w10 = stats.wilson_interval(5, 10)
    w100 = stats.wilson_interval(50, 100)
    assert (w100[1] - w100[0]) < (w10[1] - w10[0])


def test_wilson_rejects_bad_input():
    with pytest.raises(ValueError):
        stats.wilson_interval(1, 0)
    with pytest.raises(ValueError):
        stats.wilson_interval(5, 4)


def test_bootstrap_ci_contains_the_mean_and_is_reproducible():
    vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    m, lo, hi = stats.bootstrap_ci(vals, seed=3)
    assert m == pytest.approx(5.5) and lo < m < hi
    assert stats.bootstrap_ci(vals, seed=3) == (m, lo, hi)
    assert hi - lo < 4.0


def test_bootstrap_ci_of_constant_values_is_a_point():
    m, lo, hi = stats.bootstrap_ci([2.0] * 8)
    assert m == lo == hi == 2.0


def test_paired_bootstrap_diff():
    a = [3.0, 4.0, 5.0, 6.0]
    b = [1.0, 2.0, 3.0, 4.0]
    m, lo, hi = stats.paired_bootstrap_diff(a, b)
    assert m == pytest.approx(2.0) and lo == pytest.approx(2.0) and hi == pytest.approx(2.0)
    with pytest.raises(ValueError):
        stats.paired_bootstrap_diff([1], [1, 2])


def test_mcnemar_exact_known_value_and_symmetry():
    a = [False] * 1 + [True] * 7 + [True] * 2
    b = [True] * 1 + [False] * 7 + [True] * 2
    assert stats.mcnemar_exact(a, b) == pytest.approx(2 * 9 / 256)
    assert stats.mcnemar_exact(b, a) == pytest.approx(2 * 9 / 256)


def test_mcnemar_no_disagreement_is_one():
    assert stats.mcnemar_exact([True, False], [True, False]) == 1.0


def test_mcnemar_caps_at_one():
    assert stats.mcnemar_exact([True, False], [False, True]) == 1.0


def test_kappa_known_values():
    assert stats.cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)
    assert stats.cohen_kappa([True, False, True], [True, False, True]) == 1.0
    assert stats.cohen_kappa([True, True], [True, True]) == 1.0          # both always say yes: nothing to disagree about
    assert stats.cohen_kappa([True, False, True, False], [False, True, False, True]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        stats.cohen_kappa([], [])


def test_bootstrap_ci_uses_both_tails():
    vals = [0.0] * 50 + [1.0] * 50
    m, lo, hi = stats.bootstrap_ci(vals, alpha=0.5, seed=1)       # a 50 percent interval: quartiles of the resampled means
    assert lo <= 0.48 and hi >= 0.52 and lo < m < hi