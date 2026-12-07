import pytest
import torch

PROMPT = "The capital of France is"
D, H, DH, F = 768, 12, 64, 3072


@pytest.fixture(autouse=True)
def clean_hooks(ours):
    yield
    ours.reset_hooks()          # the model is shared by all tests, so never leave hooks behind


@pytest.fixture
def tokens(tokenizer):
    return tokenizer(PROMPT, return_tensors="pt").input_ids


def expected_shape(name, T):
    leaf = name.split(".")[-1]
    return {
        "hook_embed": (1, T, D), "hook_pos_embed": (1, T, D), "hook_resid_embed": (1, T, D),
        "hook_resid_pre": (1, T, D), "hook_attn_out": (1, T, D), "hook_resid_mid": (1, T, D),
        "hook_mlp_out": (1, T, D), "hook_resid_post": (1, T, D), "hook_normalized": (1, T, D),
        "hook_q": (1, H, T, DH), "hook_k": (1, H, T, DH), "hook_v": (1, H, T, DH),
        "hook_scores": (1, H, T, T), "hook_pattern": (1, H, T, T), "hook_z": (1, T, D),
        "hook_pre": (1, T, F), "hook_post": (1, T, F),
    }[leaf]


def test_identity_hooks_everywhere_change_nothing(ours, tokens):
    with torch.no_grad():
        base = ours(tokens)
    for name in ours.hook_dict:
        ours.add_hook(name, lambda t, hp: None)
    with torch.no_grad():
        assert torch.equal(ours(tokens), base)


def test_cache_has_every_hook_with_the_right_shape(ours, tokens):
    T = tokens.shape[1]
    _, cache = ours.run_with_cache(tokens)
    assert len(cache) == len(ours.hook_dict) == 184
    for name, tensor in cache.items():
        assert tuple(tensor.shape) == expected_shape(name, T), name


def test_cache_names_subset(ours, tokens):
    _, cache = ours.run_with_cache(tokens, names=["blocks.0.hook_resid_post", "blocks.0.attn.hook_pattern"])
    assert set(cache) == {"blocks.0.hook_resid_post", "blocks.0.attn.hook_pattern"}


def test_residual_stream_is_a_sum_of_component_outputs(ours, tokens):
    _, c = ours.run_with_cache(tokens)
    assert torch.equal(c["hook_resid_embed"], c["hook_embed"] + c["hook_pos_embed"])
    assert torch.equal(c["blocks.0.hook_resid_pre"], c["hook_resid_embed"])
    for i in range(12):
        pre, attn = c[f"blocks.{i}.hook_resid_pre"], c[f"blocks.{i}.hook_attn_out"]
        mlp, post = c[f"blocks.{i}.hook_mlp_out"], c[f"blocks.{i}.hook_resid_post"]
        assert torch.allclose(post, pre + attn + mlp, atol=1e-4, rtol=1e-5), f"layer {i}"
        if i < 11:
            assert torch.equal(c[f"blocks.{i + 1}.hook_resid_pre"], post)


def test_zero_ablating_an_mlp_changes_the_output_and_is_then_undone(ours, tokens):
    with torch.no_grad():
        base = ours(tokens)
        with ours.hooks({"blocks.6.hook_mlp_out": lambda t, hp: torch.zeros_like(t)}):
            ablated = ours(tokens)
        after = ours(tokens)
    assert (ablated - base).abs().max().item() > 0.1
    assert torch.equal(after, base)


def test_patching_in_the_cached_value_is_a_no_op(ours, tokens):
    with torch.no_grad():
        base = ours(tokens)
    _, cache = ours.run_with_cache(tokens, names=["blocks.4.hook_resid_post"])
    saved = cache["blocks.4.hook_resid_post"]
    with torch.no_grad(), ours.hooks({"blocks.4.hook_resid_post": lambda t, hp: saved}):
        patched = ours(tokens)
    assert torch.allclose(patched, base, atol=1e-5)


def test_hooks_can_edit_a_single_position(ours, tokens):
    def zero_last_position(t, hp):
        t = t.clone()
        t[:, -1] = 0
        return t

    with torch.no_grad():
        base = ours(tokens)
        with ours.hooks({"blocks.3.hook_resid_post": zero_last_position}):
            edited = ours(tokens)
    T = tokens.shape[1]
    assert torch.allclose(edited[:, : T - 1], base[:, : T - 1], atol=1e-5)    # earlier positions untouched
    assert not torch.allclose(edited[:, -1], base[:, -1], atol=1e-3)          # last position changed