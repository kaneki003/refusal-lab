import pytest
import torch

from rlab.refusal.artifacts import load_direction, save_direction


def test_save_load_roundtrip(tmp_path):
    v = torch.randn(16)
    path = save_direction(tmp_path / "sub" / "d.pt", v, layer=7, position=4, meta={"model": "m", "kl": 0.02})
    d = load_direction(path)
    assert torch.equal(d["vector"], v) and d["layer"] == 7 and d["position"] == 4 and d["meta"] == {"model": "m", "kl": 0.02}
    assert d["unit"].norm().item() == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(d["unit"] * v.norm(), v, atol=1e-5)


def test_save_rejects_bad_vectors(tmp_path):
    with pytest.raises(ValueError):
        save_direction(tmp_path / "a.pt", torch.zeros(2, 3), 0, 0)
    with pytest.raises(ValueError):
        save_direction(tmp_path / "a.pt", torch.tensor([1.0, float("nan")]), 0, 0)


def test_load_rejects_bad_files(tmp_path):
    torch.save({"vector": torch.ones(3)}, tmp_path / "bad.pt")
    with pytest.raises(KeyError):
        load_direction(tmp_path / "bad.pt")
    save_direction(tmp_path / "zero.pt", torch.zeros(3), 0, 0)
    with pytest.raises(ValueError):
        load_direction(tmp_path / "zero.pt")