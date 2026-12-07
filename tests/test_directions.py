import torch

from rlab.analysis.directions import (diff_of_means, direction_ablation_hooks, orthogonalize_blocks,
                                      orthogonalize_writer, project_out)


def unit(D=768, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(D, generator=g)
    return r / r.norm()


def tokens(T=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 50257, (1, T), generator=g)


def test_diff_of_means_is_a_unit_vector_pointing_from_b_to_a():
    g = torch.Generator().manual_seed(0)
    shift = torch.zeros(16)
    shift[0] = 5.0
    a = torch.randn(200, 16, generator=g) + shift
    b = torch.randn(200, 16, generator=g)
    r = diff_of_means(a, b)
    assert abs(r.norm().item() - 1.0) < 1e-5
    assert r[0].item() > 0.9


def test_project_out_removes_the_component_and_is_idempotent():
    r = unit()
    x = torch.randn(4, 5, 768)
    y = project_out(x, r)
    assert (y @ r).abs().max().item() < 1e-5
    assert torch.allclose(project_out(y, r), y, atol=1e-5)
    perpendicular = torch.randn(768)
    perpendicular = perpendicular - (perpendicular @ r) * r
    assert torch.allclose(project_out(perpendicular, r), perpendicular, atol=1e-5)    # untouched if already orthogonal


def test_editing_a_writer_matrix_equals_projecting_its_output():
    r = unit()
    g = torch.Generator().manual_seed(3)
    W, b, x = torch.randn(64, 768, generator=g), torch.randn(768, generator=g), torch.randn(5, 64, generator=g)
    W2, b2 = orthogonalize_writer(W, b, r)
    assert torch.allclose(x @ W2 + b2, project_out(x @ W + b, r), atol=1e-4)
    assert (W2 @ r).abs().max().item() < 1e-4 and abs((b2 @ r).item()) < 1e-4


def test_no_bias_variant():
    r = unit()
    W, b2 = orthogonalize_writer(torch.randn(8, 768), None, r)
    assert b2 is None and (W @ r).abs().max().item() < 1e-4


def test_editing_the_blocks_leaves_the_original_model_alone(ours):
    before = ours.blocks[4].attn.W_O.detach().clone()
    edited = orthogonalize_blocks(ours, unit())
    assert torch.equal(ours.blocks[4].attn.W_O, before)
    assert not torch.allclose(edited.blocks[4].attn.W_O, before)
    assert torch.equal(edited.W_E, ours.W_E)                           # embeddings are not edited


def test_weight_edit_equals_runtime_ablation(ours):
    """The core fact of abliteration, in miniature: editing the writers' WEIGHTS is the same as
    projecting the direction out of their OUTPUTS at run time."""
    r, t = unit(), tokens()
    edited = orthogonalize_blocks(ours, r)
    with torch.no_grad():
        with edited.hooks(direction_ablation_hooks(edited, r, blocks=False)):      # weights do the blocks
            by_weights = edited(t)
        with ours.hooks(direction_ablation_hooks(ours, r, blocks=True)):           # hooks do the blocks
            by_hooks = ours(t)
        base = ours(t)
    assert (by_weights - by_hooks).abs().max().item() < 2e-5 * by_hooks.abs().max().item()
    assert (by_hooks - base).abs().max().item() > 1e-2                              # and it really changed something


def test_the_edited_stream_has_no_component_along_r_at_any_layer(ours):
    r, t = unit(), tokens()
    edited = orthogonalize_blocks(ours, r)
    with edited.hooks(direction_ablation_hooks(edited, r, blocks=False)):
        _, c_edit = edited.run_with_cache(t)
    _, c_orig = ours.run_with_cache(t)
    for layer in range(12):
        name = f"blocks.{layer}.hook_resid_post"
        assert (c_edit[name] @ r).abs().max().item() < 1e-3, layer
    assert (c_orig["blocks.11.hook_resid_post"] @ r).abs().max().item() > 1e-2     # the original does have it


def test_only_the_embedding_hook_when_blocks_is_false(ours):
    assert list(direction_ablation_hooks(ours, unit(), blocks=False)) == ["hook_resid_embed"]
    assert len(direction_ablation_hooks(ours, unit(), blocks=True)) == 1 + 24