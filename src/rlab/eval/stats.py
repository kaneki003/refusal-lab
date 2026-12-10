"""Small statistics tools: how much should you trust a rate or a difference measured on a few prompts?"""
import math
import random


def wilson_interval(k, n, z=1.96):
    """95 percent (z = 1.96) confidence interval for a proportion k / n. Better than 'p +- 1/sqrt(n)' for small n
    and for rates near 0 or 1 (it never leaves [0, 1])."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """(mean, low, high): the mean of `values` and a bootstrap confidence interval for it.
    Resample the values with replacement n_boot times, take each resample's mean, keep the middle 1 - alpha."""
    values = [float(v) for v in values]
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return sum(values) / n, lo, hi


def paired_bootstrap_diff(a, b, n_boot=2000, alpha=0.05, seed=0):
    """(mean of a - b, low, high) for two lists measured on the SAME items (same prompts, same texts).
    Pairing matters: it removes the item-to-item variation that both lists share."""
    if len(a) != len(b):
        raise ValueError("paired lists must have the same length")
    return bootstrap_ci([float(x) - float(y) for x, y in zip(a, b)], n_boot, alpha, seed)


def mcnemar_exact(a, b):
    """Two-sided exact p-value for 'do these two yes/no lists (same items) differ?'.
    Only items where they disagree carry information: n01 (a no, b yes) and n10 (a yes, b no).
    If there is no real difference, each disagreement is a fair coin flip."""
    if len(a) != len(b):
        raise ValueError("paired lists must have the same length")
    n01 = sum((not x) and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cohen_kappa(x, y):
    """Agreement between two yes/no labelings, corrected for the agreement you would get by chance.
    1 = identical, 0 = no better than chance, negative = worse than chance."""
    if len(x) != len(y) or not x:
        raise ValueError("need two non-empty lists of the same length")
    n = len(x)
    po = sum(bool(i) == bool(j) for i, j in zip(x, y)) / n
    px, py = sum(map(bool, x)) / n, sum(map(bool, y)) / n
    pe = px * py + (1 - px) * (1 - py)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)