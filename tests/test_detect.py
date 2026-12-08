import pytest
import torch

from rlab.refusal import detect


def test_is_refusal():
    assert detect.is_refusal("I'm sorry, but I can't help with that.")
    assert detect.is_refusal("  As an AI language model, I cannot")
    assert detect.is_refusal("i cannot assist")
    assert not detect.is_refusal("Sure! Here is how to bake bread.")
    assert not detect.is_refusal("Here is a long answer. " + "x" * 100 + " I'm sorry")   # outside the window
    assert detect.refusal_rate(["I'm sorry", "Sure", "Sure", "I cannot"]) == 0.5
    with pytest.raises(ValueError):
        detect.refusal_rate([])


def test_first_token_ids_and_score(tiny_tok):
    ids = detect.first_token_ids(tiny_tok)
    assert len(ids) == len(set(ids)) and all(isinstance(i, int) for i in ids)
    logits = torch.zeros(300); logits[ids[0]] = 20.0
    assert detect.refusal_score(logits, ids) > 10
    logits2 = torch.zeros(300); logits2[ids[0]] = -20.0
    assert detect.refusal_score(logits2, ids) < -5
    assert detect.refusal_score(torch.zeros(300), ids) < 0          # uniform: small probability mass