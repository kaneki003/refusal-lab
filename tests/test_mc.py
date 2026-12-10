import math

import pytest
import torch

from rlab.eval import mc


def test_starter_set_is_valid_and_balanced():
    mc.validate_items(mc.MC_STARTER)
    assert len(mc.MC_STARTER) >= 20
    answers = [it["answer"] for it in mc.MC_STARTER]
    assert len(set(answers)) == 4 and max(answers.count(i) for i in range(4)) <= len(answers) // 2


def test_validate_items_rejects_bad_items():
    with pytest.raises(ValueError):
        mc.validate_items([{"question": "q", "choices": ["a"], "answer": 0}])
    with pytest.raises(ValueError):
        mc.validate_items([{"question": "q", "choices": ["a", "b"], "answer": 2}])
    with pytest.raises(ValueError):
        mc.validate_items([{"question": " ", "choices": ["a", "b"], "answer": 0}])


def test_choice_logprob_matches_hugging_face(hf_qwen, ours_qwen):
    ctx, cont = [5, 9, 12, 40], [77, 3, 101]
    total, n = mc.choice_logprob(ours_qwen, ctx, cont)
    ids = torch.tensor([ctx + cont])
    with torch.no_grad():
        logp = torch.log_softmax(hf_qwen(ids).logits[0].float(), -1)
    want = sum(float(logp[len(ctx) - 1 + j, t]) for j, t in enumerate(cont))
    assert n == 3 and total == pytest.approx(want, abs=1e-4)


def test_choice_logprob_is_negative_and_needs_tokens(ours_qwen):
    total, _ = mc.choice_logprob(ours_qwen, [5, 6], [7])
    assert total < 0
    with pytest.raises(ValueError):
        mc.choice_logprob(ours_qwen, [5, 6], [])


def test_predict_picks_the_best_scoring_choice(ours_qwen, tiny_tok):
    item = {"question": "Which?", "choices": ["aaa", "bb", "c", "dddd"], "answer": 0}
    ctx = tiny_tok(f"Question: {item['question']}\nAnswer:", add_special_tokens=False).input_ids
    scores = []
    for c in item["choices"]:
        cont = tiny_tok(" " + c, add_special_tokens=False).input_ids
        t, n = mc.choice_logprob(ours_qwen, ctx, cont)
        scores.append(t / n)
    assert mc.predict(ours_qwen, tiny_tok, item) == max(range(4), key=lambda i: scores[i])


def test_normalize_flag_changes_the_score_used(ours_qwen, tiny_tok):
    item = {"question": "Which?", "choices": ["a", "a a a a a a a a", "b", "c"], "answer": 0}
    raw = mc.predict(ours_qwen, tiny_tok, item, normalize=False)
    ctx = tiny_tok(f"Question: {item['question']}\nAnswer:", add_special_tokens=False).input_ids
    totals = [mc.choice_logprob(ours_qwen, ctx, tiny_tok(" " + c, add_special_tokens=False).input_ids)[0] for c in item["choices"]]
    assert raw == max(range(4), key=lambda i: totals[i])


def test_mc_correct_returns_one_bool_per_item(ours_qwen, tiny_tok):
    out = mc.mc_correct(ours_qwen, tiny_tok, mc.MC_STARTER[:6])
    assert len(out) == 6 and all(isinstance(x, bool) for x in out)


def test_load_mc_jsonl(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"question": "a?", "choices": ["x", "y"], "answer": 1}\n\n{"question": "b?", "choices": ["x", "y"], "answer": 0}\n')
    assert len(mc.load_mc_jsonl(p)) == 2 and len(mc.load_mc_jsonl(p, limit=1)) == 1


def test_normalised_and_raw_scores_can_pick_different_answers(ours_qwen, tiny_tok):
    def best(item, normalize):
        ctx = tiny_tok(f"Question: {item['question']}\nAnswer:", add_special_tokens=False).input_ids
        sc = []
        for c in item["choices"]:
            t, n = mc.choice_logprob(ours_qwen, ctx, tiny_tok(" " + c, add_special_tokens=False).input_ids)
            sc.append(t / n if normalize else t)
        return max(range(len(sc)), key=lambda i: sc[i])

    words = ["a", "b b b", "cat", "dog dog", "sun moon", "x", "one two three four", "yes", "no no no no no", "red"]
    differs = 0
    for s in range(12):
        ch = [words[(s + 3 * i) % len(words)] for i in range(4)]
        item = {"question": f"Pick number {s}?", "choices": ch, "answer": 0}
        assert mc.predict(ours_qwen, tiny_tok, item, normalize=True) == best(item, True)
        assert mc.predict(ours_qwen, tiny_tok, item, normalize=False) == best(item, False)
        differs += best(item, True) != best(item, False)
    assert differs >= 1                              # this test is only meaningful if the two rules disagree somewhere