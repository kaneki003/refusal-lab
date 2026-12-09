import pytest
import torch

from rlab.refusal import intervene, multi


def test_orthonormal_basis_basic_properties():
    v = torch.randn(4, 12, generator=torch.Generator().manual_seed(1))
    R = multi.orthonormal_basis(v)
    assert R.shape == (4, 12) and torch.allclose(R @ R.T, torch.eye(4), atol=1e-5)
    assert torch.allclose(R[0], v[0] / v[0].norm(), atol=1e-6)               # the first vector keeps its direction
    for i in range(4):                                                        # row i lies in the span of vectors 0..i
        span = v[: i + 1]
        coeffs = torch.linalg.lstsq(span.T, R[i][:, None]).solution
        assert torch.allclose(span.T @ coeffs, R[i][:, None], atol=1e-4)


def test_orthonormal_basis_is_accurate_for_nearly_parallel_vectors():
    g = torch.Generator().manual_seed(9)
    a = torch.randn(40, generator=g)
    vs = torch.stack([a + 1e-3 * torch.randn(40, generator=g) for _ in range(6)])
    R = multi.orthonormal_basis(vs, tol=1e-6)
    assert R.shape[0] >= 4
    assert (R @ R.T - torch.eye(R.shape[0])).abs().max() < 1e-5


def test_orthonormal_basis_skips_dependent_and_zero_vectors():
    a, b = torch.randn(10), torch.randn(10)
    R = multi.orthonormal_basis(torch.stack([a, 2 * a, torch.zeros(10), a + 1e-5 * b, b]))
    assert R.shape[0] == 2 and torch.allclose(R @ R.T, torch.eye(2), atol=1e-5)
    assert abs(R[1] @ a) < 1e-4
    with pytest.raises(ValueError):
        multi.orthonormal_basis(torch.zeros(2, 5))


def test_order_matters_for_the_second_row_only():
    a, b = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([1.0, 1.0, 0.0])
    r1 = multi.orthonormal_basis(torch.stack([a, b]))
    r2 = multi.orthonormal_basis(torch.stack([b, a]))
    assert torch.allclose(r1[0], a) and torch.allclose(r2[0], b / b.norm(), atol=1e-6)
    assert torch.allclose(r1[1], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


def test_candidate_subspace_picks_the_right_slices():
    D = torch.randn(5, 3, 8, generator=torch.Generator().manual_seed(4))
    R = multi.candidate_subspace(D, [(2, 1), (4, 2)])
    assert R.shape == (2, 8)
    assert torch.allclose(R[0], D[2, 1] / D[2, 1].norm(), atol=1e-6)
    assert torch.allclose(R @ R.T, torch.eye(2), atol=1e-5)
    assert torch.allclose(multi.candidate_subspace(D, [(2, 1), (2, 1)]), R[:1], atol=1e-6)    # duplicate dropped


def test_project_out_subspace():
    R = torch.linalg.qr(torch.randn(10, 3))[0].T                          # [3, 10] orthonormal rows
    x = torch.randn(4, 7, 10)
    y = multi.project_out_subspace(x, R)
    assert (y @ R.T).abs().max() < 1e-5
    assert torch.allclose(multi.project_out_subspace(y, R), y, atol=1e-5)
    r = R[0]
    assert torch.allclose(multi.project_out_subspace(x, r[None]), x - (x @ r).unsqueeze(-1) * r, atol=1e-5)


@pytest.fixture(scope="module")
def R2():
    return torch.linalg.qr(torch.randn(64, 2, generator=torch.Generator().manual_seed(2)))[0].T


def test_subspace_hooks_with_one_row_equal_single_ablation(ours_qwen, R2):
    ids = torch.randint(5, 280, (1, 9))
    r = R2[0]
    with torch.no_grad():
        with ours_qwen.hooks(intervene.ablation_hooks(ours_qwen, r)):
            a = ours_qwen(ids)
        with ours_qwen.hooks(multi.ablation_hooks_subspace(ours_qwen, r[None])):
            b = ours_qwen(ids)
    assert torch.allclose(a, b, atol=1e-5)


def test_subspace_ablation_removes_both_directions(ours_qwen, R2):
    ids = torch.randint(5, 280, (1, 9))
    with torch.no_grad(), ours_qwen.hooks(multi.ablation_hooks_subspace(ours_qwen, R2)):
        _, c = ours_qwen.run_with_cache(ids, names=[f"blocks.{i}.hook_resid_post" for i in range(4)])
    for i in range(4):
        assert (c[f"blocks.{i}.hook_resid_post"] @ R2.T).abs().max() < 1e-4


def test_subspace_weight_edit_equals_hooks(ours_qwen, R2):
    new = multi.orthogonalize_qwen_subspace(ours_qwen, R2)
    ids = torch.randint(5, 280, (2, 11))
    with torch.no_grad():
        with ours_qwen.hooks(multi.ablation_hooks_subspace(ours_qwen, R2)):
            hooked = ours_qwen(ids)
        edited = new(ids)
    assert (hooked - edited).abs().max().item() < 2e-5 * hooked.abs().max().item()
    assert torch.equal(new.W_U, ours_qwen.W_U)