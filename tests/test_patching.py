import pytest
import torch

from rlab.analysis.patching import logit_diff, normalize_patching, patch_run, patching_sweep


def two_prompts(T=8):
    g = torch.Generator().manual_seed(0)
    clean = torch.randint(0, 50257, (1, T), generator=g)
    corrupted = torch.randint(0, 50257, (1, T), generator=g)
    return clean, corrupted


def test_logit_diff():
    logits = torch.zeros(1, 3, 5)
    logits[0, -1, 2] = 4.0
    logits[0, -1, 3] = 1.0
    assert logit_diff(logits, 2, 3).item() == 3.0


def test_patching_the_whole_final_stream_gives_the_clean_logits(ours):
    clean, corrupted = two_prompts()
    out = patch_run(ours, clean, corrupted, "blocks.11.hook_resid_post")
    with torch.no_grad():
        ref = ours(clean)
    assert (out - ref).abs().max().item() < 1e-4


def test_patching_the_embeddings_gives_the_clean_logits(ours):
    clean, corrupted = two_prompts()
    out = patch_run(ours, clean, corrupted, "hook_resid_embed")
    with torch.no_grad():
        ref = ours(clean)
    assert (out - ref).abs().max().item() < 1e-4


def test_patching_no_positions_gives_the_corrupted_logits(ours):
    clean, corrupted = two_prompts()
    out = patch_run(ours, clean, corrupted, "blocks.5.hook_resid_pre", positions=[])
    with torch.no_grad():
        ref = ours(corrupted)
    assert (out - ref).abs().max().item() < 1e-4


def test_patching_one_position_cannot_affect_earlier_positions(ours):
    clean, corrupted = two_prompts()
    out = patch_run(ours, clean, corrupted, "blocks.5.hook_resid_pre", positions=[4])
    with torch.no_grad():
        ref = ours(corrupted)
    assert (out[:, :4] - ref[:, :4]).abs().max().item() < 1e-4        # causal: the past cannot see the patch
    assert (out[:, 4:] - ref[:, 4:]).abs().max().item() > 1e-3        # but position 4 and later do


def test_an_int_position_works_too(ours):
    clean, corrupted = two_prompts()
    out = patch_run(ours, clean, corrupted, "blocks.5.hook_resid_pre", positions=-1)
    assert out.shape == (1, 8, 50257)


def test_positions_are_rejected_for_head_shaped_hooks(ours):
    clean, corrupted = two_prompts()
    with pytest.raises(ValueError):
        patch_run(ours, clean, corrupted, "blocks.0.attn.hook_q", positions=[1])


def test_different_lengths_are_rejected(ours):
    with pytest.raises(ValueError):
        patch_run(ours, torch.zeros(1, 5, dtype=torch.long), torch.zeros(1, 6, dtype=torch.long), "hook_resid_embed")


def test_sweep_shape_and_a_cell_we_can_predict(ours):
    clean, corrupted = two_prompts()
    grid, clean_ld, corrupted_ld = patching_sweep(
        ours, clean, corrupted, 10, 20, template="blocks.{layer}.hook_resid_post")
    assert grid.shape == (12, 8)
    assert abs(clean_ld - corrupted_ld) > 1e-3
    # The last position of the last layer's output is all the unembedding sees, so patching it = the clean run.
    assert abs(grid[11, -1].item() - clean_ld) < 1e-3
    norm = normalize_patching(grid, clean_ld, corrupted_ld)
    assert abs(norm[11, -1].item() - 1.0) < 1e-3