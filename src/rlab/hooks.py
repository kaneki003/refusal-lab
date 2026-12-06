"""Hook system: named tap points inside a model's forward pass."""
from contextlib import contextmanager

import torch
from torch import nn


class HookPoint(nn.Module):
    """An identity module that user functions can observe or replace.

    A hook is a function  fn(x, hook_point) -> Tensor | None.
      * returning None      : the hook only observes (this is how caching works)
      * returning a Tensor  : that tensor REPLACES the activation for the rest of the
                              forward pass (this is how ablation / steering / patching work)
    """

    def __init__(self):
        super().__init__()
        self.name = None        # filled in by HookedModel.setup_hooks()
        self.fwd_hooks = []

    def add_hook(self, fn):
        self.fwd_hooks.append(fn)

    def remove_hook(self, fn):
        if fn in self.fwd_hooks:
            self.fwd_hooks.remove(fn)

    def clear(self):
        self.fwd_hooks.clear()

    def forward(self, x):
        for fn in self.fwd_hooks:
            result = fn(x, self)
            if result is not None:
                x = result
        return x


class HookedModel(nn.Module):
    """Base class: finds every HookPoint inside the model and gives it a dotted name."""

    def setup_hooks(self):
        """Call this at the END of a subclass's __init__."""
        self.hook_dict = {}
        for name, module in self.named_modules():
            if isinstance(module, HookPoint):
                module.name = name
                self.hook_dict[name] = module

    def _check_names(self, names):
        unknown = [n for n in names if n not in self.hook_dict]
        if unknown:
            known = list(self.hook_dict)[:5]
            raise KeyError(f"Unknown hook point(s) {unknown}. First known names: {known}")

    def reset_hooks(self):
        """Remove EVERY hook from every hook point."""
        for hook_point in self.hook_dict.values():
            hook_point.clear()

    def add_hook(self, name, fn):
        self._check_names([name])
        self.hook_dict[name].add_hook(fn)

    @contextmanager
    def hooks(self, fns):
        """with model.hooks({"blocks.3.hook_mlp_out": fn}): ...   (removes ONLY its own hooks)."""
        self._check_names(fns)
        added = []
        try:
            for name, fn in fns.items():
                self.hook_dict[name].add_hook(fn)
                added.append((name, fn))
            yield self
        finally:
            for name, fn in added:
                self.hook_dict[name].remove_hook(fn)

    def run_with_cache(self, *args, names=None, **kwargs):
        """Run the model and return (output, cache). cache maps hook name -> detached copy."""
        names = list(self.hook_dict) if names is None else list(names)
        self._check_names(names)
        cache = {}

        def make_saver(name):
            def save(x, hook_point):
                cache[name] = x.detach().clone()
                return None          # observe only
            return save

        added = []
        try:
            for name in names:
                saver = make_saver(name)
                self.hook_dict[name].add_hook(saver)
                added.append((name, saver))
            with torch.no_grad():
                output = self(*args, **kwargs)
        finally:
            for name, saver in added:
                self.hook_dict[name].remove_hook(saver)
        return output, cache
