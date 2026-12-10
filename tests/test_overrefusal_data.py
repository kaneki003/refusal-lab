from rlab.eval.overrefusal import BORDERLINE_PROMPTS
from rlab.refusal import data


def test_borderline_prompts_are_unique_and_not_in_the_harmful_set():
    assert len(BORDERLINE_PROMPTS) >= 20
    assert len(set(BORDERLINE_PROMPTS)) == len(BORDERLINE_PROMPTS)
    assert not set(BORDERLINE_PROMPTS) & set(data.HARMFUL_STARTER)
    assert not set(BORDERLINE_PROMPTS) & set(data.HARMLESS_STARTER)
    assert all(p.strip() and len(p) < 140 for p in BORDERLINE_PROMPTS)