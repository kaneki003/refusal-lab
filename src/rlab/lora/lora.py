"""LoRA (low-rank adaptation) written from scratch for our Qwen2.

Idea: keep the big weight matrix W frozen and learn a small correction  delta = scale * (A @ B),
where A is [in, r] and B is [r, out] with a small rank r. Only A and B are trained.
At the start B = 0, so delta = 0 and the adapted model equals the original.
"""
import torch
from torch import nn
from torch.func import functional_call

from rlab.models.qwen2 import Qwen2

DEFAULT_TARGETS = ("attn.W_q", "attn.W_v", "attn.W_O", "mlp.W_down")


class LoRA(nn.Module):
    def __init__(self, model, rank=8, alpha=16.0, targets=DEFAULT_TARGETS, seed=0):
        super().__init__()
        self.base = [model]                          # in a list so the base model is not registered as a submodule
        self.rank, self.scale = rank, alpha / rank
        gen = torch.Generator().manual_seed(seed)
        self.target_names = []
        self.A, self.B = nn.ParameterList(), nn.ParameterList()
        params = dict(model.named_parameters())
        for i in range(model.cfg.n_layer):
            for t in targets:
                name = f"blocks.{i}.{t}"
                if name not in params:
                    raise KeyError(f"unknown LoRA target {name}")
                n_in, n_out = params[name].shape
                self.target_names.append(name)
                self.A.append(nn.Parameter(torch.randn(n_in, rank, generator=gen) / n_in ** 0.5))
                self.B.append(nn.Parameter(torch.zeros(rank, n_out)))

    @property
    def model(self):
        return self.base[0]

    def deltas(self):
        """{parameter name: scale * A @ B} for every adapted matrix."""
        return {n: self.scale * (a @ b) for n, a, b in zip(self.target_names, self.A, self.B)}

    def effective_params(self):
        params = dict(self.model.named_parameters())
        return {n: params[n] + d for n, d in self.deltas().items()}

    def forward(self, tokens):
        """The adapted model's logits. Gradients reach A and B only if the base weights are frozen."""
        return functional_call(self.model, self.effective_params(), (tokens,))

    def merged(self):
        """A NEW ordinary Qwen2 with the corrections added into the weights."""
        new = Qwen2(self.model.cfg)
        new.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            params = dict(new.named_parameters())
            for n, d in self.deltas().items():
                params[n].add_(d)
        return new.eval()

    def n_trainable(self):
        return sum(p.numel() for p in self.parameters())