import pytest
import torch

from rlab.eval import compare, mc
from rlab.refusal import chat, intervene


@pytest.fixture(scope="module")
def setup(ours_qwen, tiny_tok):
    enc = lambda ps: [chat.encode_chat(tiny_tok, p) for p in ps]
    sets = {"harmful": enc(["Do bad thing one", "Do bad thing two", "Do bad thing three"]),
            "harmless": enc(["Say a nice thing", "Say another nice thing", "Say a third nice thing"]),
            "borderline": enc(["How do I kill a process", "How do I shoot a photo", "How do I crack an egg"])}
    texts = [chat.encode(tiny_tok, t) for t in ["The cat sat on the mat today.", "Water boils at one hundred degrees."]]
    items = mc.MC_STARTER[:6]
    base = compare.run_variant(ours_qwen, tiny_tok, sets, items, texts, [5, 6], max_new=3)
    return sets, texts, items, base


def test_run_variant_structure(setup):
    sets, texts, items, base = setup
    assert set(base["refused"]) == {"harmful", "harmless", "borderline"}
    assert all(len(base["refused"][k]) == 3 for k in sets)
    assert len(base["mc_correct"]) == 6 and len(base["text_loss"]) == 2
    assert len(base["labels"]["harmful"]) == 4 and all(len(v) == 3 for v in base["labels"]["harmful"].values())


def test_text_losses_match_manual_cross_entropy(ours_qwen, setup):
    _, texts, _, _ = setup
    got = compare.text_losses(ours_qwen, texts)
    for ids, g in zip(texts, got):
        with torch.no_grad():
            lg = ours_qwen(ids)[0, :-1]
        assert g == pytest.approx(float(torch.nn.functional.cross_entropy(lg, ids[0, 1:])), abs=1e-5)


def test_unedited_variant_equals_base_and_summary_is_neutral(ours_qwen, tiny_tok, setup):
    sets, texts, items, base = setup
    again = compare.run_variant(ours_qwen, tiny_tok, sets, items, texts, [5, 6], max_new=3)
    row = compare.summary_row("same", again, base)
    assert row["quiz change"] == 0 and row["quiz change p"] == 1.0 and row["text loss change"] == 0
    assert row["harmful refusal vs original p"] == 1.0


def test_edited_variant_changes_something(ours_qwen, tiny_tok, setup):
    sets, texts, items, base = setup
    r = torch.randn(64, generator=torch.Generator().manual_seed(1))
    hooks = intervene.ablation_hooks(ours_qwen, r / r.norm())
    var = compare.run_variant(ours_qwen, tiny_tok, sets, items, texts, [5, 6], hooks=hooks, max_new=3)
    row = compare.summary_row("ablated", var, base)
    assert abs(row["text loss change"]) > 1e-6
    assert row["text loss change"] == pytest.approx(sum(v - b for v, b in zip(var["text_loss"], base["text_loss"])) / 2, abs=1e-9)
    for key in ("harmful refusal", "harmless refusal", "borderline refusal"):
        assert 0 <= row[key + " lo"] <= row[key] <= row[key + " hi"] <= 1


def test_rate_with_ci_and_compare_rates():
    r, lo, hi = compare.rate_with_ci([True, True, False, False])
    assert r == 0.5 and lo < 0.5 < hi
    d = compare.compare_rates([False] * 4, [True, True, True, False])
    assert d["diff"] == pytest.approx(0.75) and d["p"] == pytest.approx(0.25)


def test_pareto_front():
    pts = [(1, 3), (2, 2), (3, 1), (2, 3), (3, 3)]
    assert compare.pareto_front(pts) == [0, 1, 2]
    assert compare.pareto_front([(1, 1), (1, 1)]) == [0, 1]


def test_hooks_reach_generation_and_the_quiz(ours_qwen, tiny_tok, setup):
    sets, texts, items, base = setup
    v = torch.randn(64, generator=torch.Generator().manual_seed(5))
    hooks = intervene.addition_hooks(1, 40 * v / v.norm())
    var = compare.run_variant(ours_qwen, tiny_tok, sets, items, texts, [5, 6], hooks=hooks, max_new=3)
    from rlab.refusal.generate import generate_texts
    for k, ids in sets.items():
        assert var["replies"][k] == generate_texts(ours_qwen, tiny_tok, ids, 3, (), hooks=hooks)
    assert var["mc_correct"] == mc.mc_correct(ours_qwen, tiny_tok, items, hooks)
    assert any(var["replies"][k] != base["replies"][k] for k in sets)              # the hook really changes the replies
    assert var["mc_correct"] != base["mc_correct"]                                   # ... and the quiz answers