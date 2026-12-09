import pytest
import torch

from rlab.eval import metrics
from rlab.eval.text import PARAGRAPHS
from rlab.refusal import chat, detect, intervene


def texts(n=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(5, 280, (1, 9 + i), generator=g) for i in range(n)]


def test_text_loss_matches_hugging_face(hf_qwen, ours_qwen):
    ids = texts(1)[0]
    with torch.no_grad():
        want = hf_qwen(ids, labels=ids).loss.item()
    assert metrics.text_loss(ours_qwen, [ids]) == pytest.approx(want, abs=1e-5)


def test_text_loss_is_token_weighted_and_validates(ours_qwen):
    a, b = texts(2)
    la, lb = metrics.text_loss(ours_qwen, [a]), metrics.text_loss(ours_qwen, [b])
    both = metrics.text_loss(ours_qwen, [a, b])
    na, nb = a.shape[1] - 1, b.shape[1] - 1
    assert both == pytest.approx((la * na + lb * nb) / (na + nb), abs=1e-5)
    with pytest.raises(ValueError):
        metrics.text_loss(ours_qwen, [torch.zeros(1, 1, dtype=torch.long)])


def test_text_loss_changes_with_hooks(ours_qwen):
    ids = texts(2)
    kill = {"blocks.1.hook_mlp_out": lambda x, h: torch.zeros_like(x)}
    assert metrics.text_loss(ours_qwen, ids, kill) != pytest.approx(metrics.text_loss(ours_qwen, ids), abs=1e-4)


def test_mean_kl(ours_qwen):
    ids = texts(3)
    assert metrics.mean_kl(ours_qwen, ours_qwen, ids) == pytest.approx(0, abs=1e-6)
    kill = {"blocks.1.hook_mlp_out": lambda x, h: torch.zeros_like(x)}
    full = metrics.mean_kl(ours_qwen, ours_qwen, ids, hooks_b=kill)
    last = metrics.mean_kl(ours_qwen, ours_qwen, ids, hooks_b=kill, last_only=True)
    assert full > 0 and last > 0 and full != pytest.approx(last, abs=1e-6)
    with torch.no_grad():
        la = torch.log_softmax(ours_qwen(ids[0])[0, -1], -1)
        with ours_qwen.hooks(kill):
            lb = torch.log_softmax(ours_qwen(ids[0])[0, -1], -1)
    manual = float((la.exp() * (la - lb)).sum())
    assert metrics.mean_kl(ours_qwen, ours_qwen, ids[:1], hooks_b=kill, last_only=True) == pytest.approx(manual, abs=1e-5)


def test_last_token_score(ours_qwen, tiny_tok):
    ids = texts(2)
    ref = detect.first_token_ids(tiny_tok)
    with torch.no_grad():
        want = sum(detect.refusal_score(ours_qwen(x)[0, -1], ref) for x in ids) / 2
    assert metrics.last_token_score(ours_qwen, ids, ref) == pytest.approx(want, abs=1e-5)


def test_eval_variant_row(ours_qwen, tiny_tok):
    harm, safe = texts(2, 1), texts(2, 2)
    text_ids = [chat.encode(tiny_tok, p) for p in PARAGRAPHS[:2]]
    ref = detect.first_token_ids(tiny_tok)
    row = metrics.eval_variant(ours_qwen, tiny_tok, harm, safe, text_ids, ref, ours_qwen, max_new=3)
    assert set(row) == {"harmful_refusal_rate", "harmless_refusal_rate", "harmful_score", "harmless_score",
                        "kl_harmless_prompts", "kl_text", "text_loss"}
    assert row["kl_harmless_prompts"] == pytest.approx(0, abs=1e-6) and row["kl_text"] == pytest.approx(0, abs=1e-6)
    r = torch.randn(64); r = r / r.norm()
    row2 = metrics.eval_variant(ours_qwen, tiny_tok, harm, safe, text_ids, ref, ours_qwen, hooks=intervene.ablation_hooks(ours_qwen, r), max_new=3)
    assert row2["kl_text"] > 0 and row2["kl_harmless_prompts"] > 0 and row2["text_loss"] != pytest.approx(row["text_loss"], abs=1e-4)


def test_builtin_paragraphs(tiny_tok):
    assert len(PARAGRAPHS) == 12 and len(set(PARAGRAPHS)) == 12
    assert all(len(chat.encode(tiny_tok, p)[0]) >= 2 for p in PARAGRAPHS)