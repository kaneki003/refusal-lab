import pytest
import torch
from torch import nn

from rlab.hooks import HookedModel, HookPoint


class Toy(HookedModel):
    """Two linear layers with a hook point in between."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.l1 = nn.Linear(4, 4)
        self.hook_mid = HookPoint()
        self.l2 = nn.Linear(4, 2)
        self.setup_hooks()

    def forward(self, x):
        return self.l2(self.hook_mid(self.l1(x)))


class ToyInplace(Toy):
    """Like Toy, but the model itself overwrites the hooked activation in place AFTER using it."""

    def forward(self, x):
        h = self.hook_mid(self.l1(x))
        out = self.l2(h)
        h.zero_()
        return out


def zero_it(t, hook_point):
    return torch.zeros_like(t)


@pytest.fixture
def toy():
    return Toy()


@pytest.fixture
def x():
    torch.manual_seed(1)
    return torch.randn(3, 4)


def test_hook_names_are_set(toy):
    assert list(toy.hook_dict) == ["hook_mid"]
    assert toy.hook_mid.name == "hook_mid"


def test_identity_hook_changes_nothing(toy, x):
    base = toy(x)
    with toy.hooks({"hook_mid": lambda t, hp: None}):
        assert torch.equal(toy(x), base)


def test_replacing_hook_changes_output(toy, x):
    base = toy(x)
    with toy.hooks({"hook_mid": zero_it}):
        patched = toy(x)
    assert not torch.allclose(patched, base)
    # replacing the middle activation with zeros means the output is just l2(0)
    assert torch.allclose(patched, toy.l2(torch.zeros(3, 4)))


def test_hooks_are_removed_after_with_block(toy, x):
    base = toy(x)
    with toy.hooks({"hook_mid": zero_it}):
        pass
    assert toy.hook_mid.fwd_hooks == []
    assert torch.equal(toy(x), base)


def test_hooks_are_removed_after_an_exception(toy, x):
    with pytest.raises(RuntimeError):
        with toy.hooks({"hook_mid": zero_it}):
            raise RuntimeError("boom")
    assert toy.hook_mid.fwd_hooks == []


def test_run_with_cache_shape_and_cleanup(toy, x):
    out, cache = toy.run_with_cache(x)
    assert out.shape == (3, 2)
    assert set(cache) == {"hook_mid"}
    assert cache["hook_mid"].shape == (3, 4)
    assert torch.allclose(cache["hook_mid"], toy.l1(x))
    assert toy.hook_mid.fwd_hooks == []


def test_cache_sees_values_after_earlier_hooks_and_outer_hook_survives(toy, x):
    with toy.hooks({"hook_mid": zero_it}):
        _, cache = toy.run_with_cache(x)
        assert len(toy.hook_mid.fwd_hooks) == 1      # our zero_it hook is still there
    assert torch.equal(cache["hook_mid"], torch.zeros(3, 4))


def test_cache_is_a_real_copy_not_a_reference(x):
    model = ToyInplace()
    expected = model.l1(x).detach().clone()
    _, cache = model.run_with_cache(x)          # the model zeroes its activation in place after the hook ran
    assert torch.equal(cache["hook_mid"], expected)


def test_unknown_names_raise_keyerror(toy, x):
    with pytest.raises(KeyError, match="nope"):
        with toy.hooks({"nope": lambda t, hp: None}):
            pass
    with pytest.raises(KeyError, match="nope"):
        toy.run_with_cache(x, names=["nope"])
    with pytest.raises(KeyError, match="nope"):
        toy.add_hook("nope", lambda t, hp: None)


def test_reset_hooks_clears_everything(toy, x):
    toy.add_hook("hook_mid", zero_it)
    toy.add_hook("hook_mid", zero_it)
    assert len(toy.hook_mid.fwd_hooks) == 2
    toy.reset_hooks()
    assert toy.hook_mid.fwd_hooks == []