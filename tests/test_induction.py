import torch

from rlab.analysis.induction import (head_ablation_hooks, induction_scores, per_token_loss, repeat_losses,
                                     repeated_random_tokens, score_from_pattern)


def test_repeated_tokens_structure():
    t = repeated_random_tokens(3, 10, seed=1)
    assert t.shape == (3, 21)
    assert (t[:, 0] == 50256).all()
    assert torch.equal(t[:, 1:11], t[:, 11:])
    assert torch.equal(t, repeated_random_tokens(3, 10, seed=1))      # deterministic
    assert not torch.equal(t, repeated_random_tokens(3, 10, seed=2))


def test_per_token_loss_of_a_uniform_model_is_log_vocab():
    logits = torch.zeros(2, 6, 50)
    tokens = torch.randint(0, 50, (2, 6))
    loss = per_token_loss(logits, tokens)
    assert loss.shape == (2, 5)
    assert torch.allclose(loss, torch.full((2, 5), torch.log(torch.tensor(50.0)).item()))


def test_repeat_losses_returns_two_positive_numbers(ours):
    t = repeated_random_tokens(2, 12)
    first, second = repeat_losses(ours, t, 12)
    assert first > 0 and second > 0


def test_score_is_one_for_a_perfect_induction_pattern_and_small_for_uniform():
    n = 5
    T = 2 * n + 1
    pattern = torch.zeros(1, 2, T, T)
    for q in range(n + 1, 2 * n):
        pattern[0, 0, q, q - n + 1] = 1.0                               # head 0: perfect induction
    for q in range(T):
        pattern[0, 1, q, : q + 1] = 1.0 / (q + 1)                       # head 1: attends uniformly to the past
    score = score_from_pattern(pattern, n)
    assert score.shape == (2,)
    assert abs(score[0].item() - 1.0) < 1e-6
    assert score[1].item() < 0.2


def test_induction_scores_shape_and_range(ours):
    t = repeated_random_tokens(2, 12)
    scores = induction_scores(ours, t, 12)
    assert scores.shape == (12, 12)
    assert (scores >= 0).all() and (scores <= 1).all()


def test_ablating_every_head_of_a_layer_leaves_only_the_bias(ours):
    t = repeated_random_tokens(1, 6)
    hooks = head_ablation_hooks(ours, [(3, h) for h in range(12)])
    assert list(hooks) == ["blocks.3.attn.hook_z"]
    with ours.hooks(hooks):
        _, cache = ours.run_with_cache(t, names=["blocks.3.hook_attn_out"])
    expected = ours.blocks[3].attn.b_O.detach().expand_as(cache["blocks.3.hook_attn_out"])
    assert torch.allclose(cache["blocks.3.hook_attn_out"], expected, atol=1e-5)


def test_ablating_one_head_changes_the_output_and_is_then_undone(ours):
    t = repeated_random_tokens(1, 6)
    with torch.no_grad():
        base = ours(t)
        with ours.hooks(head_ablation_hooks(ours, [(5, 1)])):
            ablated = ours(t)
        after = ours(t)
    assert (ablated - base).abs().max().item() > 1e-3
    assert torch.equal(after, base)


def test_only_the_chosen_head_is_zeroed(ours):
    t = repeated_random_tokens(1, 6)
    _, clean = ours.run_with_cache(t, names=["blocks.2.attn.hook_z"])
    with ours.hooks(head_ablation_hooks(ours, [(2, 4)])):
        _, cache = ours.run_with_cache(t, names=["blocks.2.attn.hook_z"])
    z0, z1 = clean["blocks.2.attn.hook_z"], cache["blocks.2.attn.hook_z"]
    assert torch.equal(z1[..., 4 * 64:5 * 64], torch.zeros_like(z1[..., 4 * 64:5 * 64]))
    assert torch.equal(z1[..., :4 * 64], z0[..., :4 * 64])
    assert torch.equal(z1[..., 5 * 64:], z0[..., 5 * 64:])