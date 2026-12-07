import torch

from rlab.analysis.logit_lens import logit_lens, stage_names, token_rank, top_tokens, unembed


def make_tokens(T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 50257, (1, T), generator=g)


def test_stage_names(ours):
    names = stage_names(ours)
    assert len(names) == 13
    assert names[0] == "hook_resid_embed" and names[-1] == "blocks.11.hook_resid_post"
    assert all(n in ours.hook_dict for n in names)


def test_last_row_of_the_lens_is_the_models_real_output(ours):
    tokens = make_tokens()
    with torch.no_grad():
        real = ours(tokens)
    lens = logit_lens(ours, tokens, position=-1)
    assert lens.shape == (13, 1, 50257)
    assert torch.allclose(lens[-1], real[:, -1], atol=1e-4)


def test_lens_works_at_other_positions(ours):
    tokens = make_tokens()
    with torch.no_grad():
        real = ours(tokens)
    lens = logit_lens(ours, tokens, position=2)
    assert torch.allclose(lens[-1], real[:, 2], atol=1e-4)


def test_early_depths_differ_from_the_final_answer(ours):
    lens = logit_lens(ours, make_tokens())
    assert (lens[0] - lens[-1]).abs().max() > 1.0


def test_unembed_is_layernorm_then_tied_matrix(ours):
    x = torch.randn(3, 768)
    with torch.no_grad():
        ref = ours.ln_final(x) @ ours.W_E.T
        assert torch.equal(unembed(ours, x), ref)


def test_token_rank():
    logits = torch.tensor([[0.1, 3.0, 2.0, -1.0]])
    assert token_rank(logits, 1).item() == 0
    assert token_rank(logits, 2).item() == 1
    assert token_rank(logits, 3).item() == 3


def test_top_tokens():
    class Tok:
        def decode(self, ids):
            return "t" + str(ids[0])

    out = top_tokens(torch.tensor([0.0, 5.0, 1.0]), Tok(), k=2)
    assert [s for s, _ in out] == ["t1", "t2"]
    assert out[0][1] > out[1][1] > 0 and abs(sum(p for _, p in top_tokens(torch.tensor([0.0, 5.0, 1.0]), Tok(), k=3)) - 1) < 1e-6