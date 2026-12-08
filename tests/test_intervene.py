import pytest
import torch

from rlab.refusal import intervene


@pytest.fixture(scope="module")
def r_unit():
    r = torch.randn(64, generator=torch.Generator().manual_seed(11))
    return r / r.norm()


def test_ablation_removes_r_everywhere(ours_qwen, r_unit):
    ids = torch.randint(5, 280, (1, 10))
    with torch.no_grad():
        _, c0 = ours_qwen.run_with_cache(ids)
        assert (c0["blocks.2.hook_resid_pre"] @ r_unit).abs().max() > 0.1          # present before
        with ours_qwen.hooks(intervene.ablation_hooks(ours_qwen, r_unit)):
            _, c1 = ours_qwen.run_with_cache(ids)
    for name in ["hook_embed"] + [f"blocks.{i}.{p}" for i in range(4) for p in ("hook_resid_mid", "hook_resid_post")]:
        assert (c1[name] @ r_unit).abs().max() < 1e-4, name


def test_weight_edit_equals_hook_ablation(ours_qwen, r_unit):
    new = intervene.orthogonalize_qwen(ours_qwen, r_unit)
    ids = torch.randint(5, 280, (2, 11))
    with torch.no_grad():
        with ours_qwen.hooks(intervene.ablation_hooks(ours_qwen, r_unit)):
            hooked = ours_qwen(ids)
        edited = new(ids)
        plain = ours_qwen(ids)
    assert (hooked - edited).abs().max().item() < 2e-5 * hooked.abs().max().item()
    assert (plain - edited).abs().max().item() > 1e-3                                # edit really changed something
    assert torch.equal(new.W_U, ours_qwen.W_U)                                       # unembedding untouched
    assert (new.W_E @ r_unit).abs().max() < 1e-5 and (new.blocks[3].attn.W_O @ r_unit).abs().max() < 1e-5
    assert (new.blocks[0].mlp.W_down @ r_unit).abs().max() < 1e-5
    assert not torch.equal(new.blocks[0].attn.W_q, torch.zeros(1)) and torch.equal(new.blocks[1].attn.W_q, ours_qwen.blocks[1].attn.W_q)


def test_original_model_not_modified_by_edit(ours_qwen, r_unit):
    before = ours_qwen.W_E.clone()
    intervene.orthogonalize_qwen(ours_qwen, r_unit)
    assert torch.equal(before, ours_qwen.W_E)


def test_addition_hook_adds_vector(ours_qwen, r_unit):
    ids = torch.randint(5, 280, (1, 9))
    v = 3.0 * r_unit
    _, c0 = ours_qwen.run_with_cache(ids, names=["blocks.2.hook_resid_pre"])
    with ours_qwen.hooks(intervene.addition_hooks(2, v)):
        _, c1 = ours_qwen.run_with_cache(ids, names=["blocks.2.hook_resid_pre"])
    assert torch.allclose(c1["blocks.2.hook_resid_pre"] - c0["blocks.2.hook_resid_pre"], v.expand(1, 9, 64), atol=1e-5)