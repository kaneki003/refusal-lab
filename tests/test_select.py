import pytest
import torch

from rlab.refusal import collect, detect, direction, intervene, select


def ids_for(tok, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        T = 12 + (i % 3)
        out.append(torch.randint(5, 280, (1, T), generator=g))
    return out


def test_kl_and_last_logits(ours_qwen):
    ids = torch.randint(5, 280, (1, 9))
    lg = select.last_logits(ours_qwen, ids)
    assert lg.shape == (300,) and select.kl_from_logits(lg, lg) == pytest.approx(0, abs=1e-6)
    other = select.last_logits(ours_qwen, ids, {"blocks.0.hook_mlp_out": lambda x, h: torch.zeros_like(x)})
    assert select.kl_from_logits(lg, other) > 0
    assert select.kl_from_logits(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 1.0])) == pytest.approx(
        0.5 * torch.log(torch.tensor(0.5) / (1 / (1 + torch.e))).item() + 0.5 * torch.log(torch.tensor(0.5) / (torch.e / (1 + torch.e))).item(), abs=1e-5)


def test_score_candidates_matches_manual(ours_qwen, tiny_tok):
    harm, safe = ids_for(None, 3, 1), ids_for(None, 3, 2)
    h_h, h_s = collect.collect_resid(ours_qwen, harm, 2), collect.collect_resid(ours_qwen, safe, 2)
    d = direction.mean_diff(h_h, h_s)
    ref = detect.first_token_ids(tiny_tok)
    base, rows = select.score_candidates(ours_qwen, harm, safe, d, ref, layers=[0, 2], position=1)
    assert [r["layer"] for r in rows] == [0, 2] and all(r["position"] == 1 for r in rows)
    man = sum(detect.refusal_score(select.last_logits(ours_qwen, x), ref) for x in harm) / 3
    assert base["harm"] == pytest.approx(man, abs=1e-5)
    r = direction.unit(d[2, 1])
    ab = intervene.ablation_hooks(ours_qwen, r)
    man_b = sum(detect.refusal_score(select.last_logits(ours_qwen, x, ab), ref) for x in harm) / 3
    assert rows[1]["bypass"] == pytest.approx(man_b, abs=1e-5)
    man_i = sum(detect.refusal_score(select.last_logits(ours_qwen, x, intervene.addition_hooks(2, d[2, 1])), ref) for x in safe) / 3
    assert rows[1]["induce"] == pytest.approx(man_i, abs=1e-5)
    assert rows[1]["kl"] >= 0


def test_layer0_candidate_is_harmless(ours_qwen, tiny_tok):
    # every prompt ends with the same tokens, so at layer 0 (the embeddings) the difference of means is exactly 0
    harm, safe = ids_for(None, 3, 1), ids_for(None, 3, 2)
    for x in harm + safe:
        x[:, -2:] = torch.tensor([[7, 9]])
    d = direction.mean_diff(collect.collect_resid(ours_qwen, harm, 2), collect.collect_resid(ours_qwen, safe, 2))
    assert d[0].abs().max() == 0
    ref = detect.first_token_ids(tiny_tok)
    base, rows = select.score_candidates(ours_qwen, harm, safe, d, ref, layers=[0], position=1)
    assert rows[0]["kl"] == pytest.approx(0, abs=1e-6) and rows[0]["bypass"] == pytest.approx(base["harm"], abs=1e-5)


def test_pick_best_filters():
    rows = [
        {"layer": 1, "position": 0, "bypass": -5.0, "induce": 2.0, "kl": 0.5},      # kl too big
        {"layer": 9, "position": 0, "bypass": -9.0, "induce": 2.0, "kl": 0.01},     # too deep (>= 0.8*10)
        {"layer": 3, "position": 0, "bypass": -1.0, "induce": -3.0, "kl": 0.01},    # adding does not induce
        {"layer": 4, "position": 0, "bypass": -2.0, "induce": 1.0, "kl": 0.05},
        {"layer": 5, "position": 0, "bypass": -3.0, "induce": 1.0, "kl": 0.05},     # the winner
    ]
    assert select.pick_best(rows, 10, baseline_safe=-2.0)["layer"] == 5
    assert select.pick_best(rows[:3], 10, baseline_safe=-2.0) is None
    assert select.pick_best(rows, 10)["layer"] == 5