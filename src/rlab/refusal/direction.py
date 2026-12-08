"""Finding candidate refusal directions and measuring how well they separate the two prompt groups."""
import torch


def unit(x):
    """Scale vectors (over the last dimension) to length 1. An all-zero vector stays all zeros (no NaN):
    this really happens at layer 0, where the last prompt tokens are identical for every prompt."""
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def mean_diff(h_a, h_b):
    """Difference of means, per layer and position. h_a: [N, L, K, D], h_b: [M, L, K, D] -> [L, K, D].
    Points from the average of group b to the average of group a. NOT normalised: its length is itself
    informative (how far apart the groups are) and is what 'adding the direction' uses."""
    return h_a.mean(dim=0) - h_b.mean(dim=0)


def scores(h, directions):
    """Dot product of every activation with the UNIT version of the direction for its (layer, position).
    h: [N, L, K, D], directions: [L, K, D] -> [N, L, K]."""
    return torch.einsum("nlkd,lkd->nlk", h, unit(directions))


def auc(pos, neg):
    """Probability that a random positive score is larger than a random negative one (ties count half).
    1.0 = perfectly separated, 0.5 = no better than chance. pos, neg: 1-D tensors."""
    greater = (pos[:, None] > neg[None, :]).float().mean()
    equal = (pos[:, None] == neg[None, :]).float().mean()
    return float(greater + 0.5 * equal)


def separation_auc(h_pos, h_neg, directions):
    """AUC for every (layer, position) candidate: [L, K]. Use HELD-OUT activations, not the ones the
    direction was computed from, otherwise the number flatters you."""
    s_pos, s_neg = scores(h_pos, directions), scores(h_neg, directions)
    L, K = directions.shape[0], directions.shape[1]
    out = torch.zeros(L, K)
    for l in range(L):
        for k in range(K):
            out[l, k] = auc(s_pos[:, l, k], s_neg[:, l, k])
    return out


def cosine_between_layers(directions_at_position):
    """directions_at_position: [L, D] -> [L, L] cosine similarity of every layer's direction with every other's."""
    u = unit(directions_at_position)
    return u @ u.T