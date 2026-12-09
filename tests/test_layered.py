import torch

from rlab.refusal import intervene


def test_project_at_layers_only_touches_chosen_layers(ours_qwen):
    r = torch.randn(64, generator=torch.Generator().manual_seed(2))
    r = r / r.norm()
    ids = torch.randint(5, 280, (1, 9))
    names = [f"blocks.{i}.hook_resid_pre" for i in range(4)]
    with torch.no_grad():
        _, c0 = ours_qwen.run_with_cache(ids, names=names)
        with ours_qwen.hooks(intervene.project_at_layers_hooks([1], r)):
            _, c1 = ours_qwen.run_with_cache(ids, names=names)
    assert torch.equal(c0[names[0]], c1[names[0]])                  # layer 0 untouched
    assert (c1[names[1]] @ r).abs().max() < 1e-4                    # layer 1: the direction is gone
    assert (c1[names[2]] @ r).abs().max() > 1e-3                    # layer 2: later layers wrote it back


def test_projecting_at_every_layer_still_differs_from_removing_at_the_writers(ours_qwen):
    r = torch.randn(64, generator=torch.Generator().manual_seed(3))
    r = r / r.norm()
    ids = torch.randint(5, 280, (1, 9))
    with torch.no_grad():
        with ours_qwen.hooks(intervene.project_at_layers_hooks(range(4), r)):
            a = ours_qwen(ids)
        with ours_qwen.hooks(intervene.ablation_hooks(ours_qwen, r)):
            b = ours_qwen(ids)
    assert not torch.allclose(a, b, atol=1e-4)                      # not the same edit: the writers' own contributions differ