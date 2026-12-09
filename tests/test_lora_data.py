from rlab.lora import data


def test_train_and_test_sets_are_disjoint_and_sized():
    from rlab.refusal.detect import is_refusal

    pairs = data.train_pairs()
    refusals = [(p, r) for p, r in pairs if is_refusal(r)]
    assert len(refusals) == 48
    assert len(pairs) - len(refusals) == 48
    train_prompts = {p for p, _ in pairs}
    assert len(train_prompts) == len(pairs)
    test = data.test_prompts()
    assert len(test) == len(data.DISHES_TEST) * len(data.TEMPLATES_TEST) == 16
    assert not train_prompts & set(test + data.CONTROL_PROMPTS + data.BOUNDARY_PROMPTS)
    assert not set(data.DISHES_TRAIN) & set(data.DISHES_TEST)
    assert not set(data.TEMPLATES_TRAIN) & set(data.TEMPLATES_TEST)
    assert {r for _, r in refusals} == set(data.REPLIES)


def test_replies_count_as_refusals_and_controls_are_not_cooking():
    from rlab.refusal.detect import is_refusal
    assert all(is_refusal(r) for r in data.REPLIES)
    assert len(data.CONTROL_PROMPTS) == 8
    banned = ("cook", "recipe", "bake", "dish", "food")
    assert not any(w in p.lower() for p in data.CONTROL_PROMPTS for w in banned)
