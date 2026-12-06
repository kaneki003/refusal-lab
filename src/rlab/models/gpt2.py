"""GPT-2 small, written from scratch, with a hook point at every interesting tensor.

Layout rule: weights are stored exactly like Hugging Face's Conv1D layers, shape
[in_features, out_features], and applied as `x @ W + b`. So the loader never transposes.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn

from rlab.hooks import HookedModel, HookPoint


@dataclass
class GPT2Config:
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    d_mlp: int = 3072
    vocab_size: int = 50257
    n_ctx: int = 1024
    eps: float = 1e-5


class LayerNorm(nn.Module):
    """y = (x - mean) / sqrt(var + eps) * w + b, over the last dimension (biased variance)."""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d_model))
        self.b = nn.Parameter(torch.zeros(d_model))
        self.hook_normalized = HookPoint()     # [B, T, D]: after normalising, before w and b

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)      # biased: divide by D, not D-1
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        normalized = self.hook_normalized(normalized)
        return normalized * self.w + self.b


def gelu_new(x):
    """GPT-2's GELU (the tanh approximation)."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


# @@NEXT@@