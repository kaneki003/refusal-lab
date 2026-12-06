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


class Attention(nn.Module):
    """Multi-head causal self-attention. Input and output are both [B, T, D]."""

    def __init__(self, cfg):
        super().__init__()
        D = cfg.d_model
        self.n_head = cfg.n_head
        self.d_head = D // cfg.n_head
        self.W_qkv = nn.Parameter(torch.randn(D, 3 * D) * 0.02)     # [D, 3D]
        self.b_qkv = nn.Parameter(torch.zeros(3 * D))               # [3D]
        self.W_O = nn.Parameter(torch.randn(D, D) * 0.02)           # [D, D]
        self.b_O = nn.Parameter(torch.zeros(D))                     # [D]
        self.hook_q = HookPoint()          # [B, H, T, Dh]
        self.hook_k = HookPoint()          # [B, H, T, Dh]
        self.hook_v = HookPoint()          # [B, H, T, Dh]
        self.hook_scores = HookPoint()     # [B, H, T, T]  scaled and causally masked, before softmax
        self.hook_pattern = HookPoint()    # [B, H, T, T]  after softmax
        self.hook_z = HookPoint()          # [B, T, D]     heads merged, before W_O

    def forward(self, x):
        B, T, D = x.shape
        H, Dh = self.n_head, self.d_head

        qkv = x @ self.W_qkv + self.b_qkv                 # [B, T, 3D]
        q, k, v = qkv.split(D, dim=-1)                    # three [B, T, D], order is q, k, v

        def to_heads(t):                                  # [B, T, D] -> [B, H, T, Dh]
            return t.reshape(B, T, H, Dh).transpose(1, 2)

        q = self.hook_q(to_heads(q))
        k = self.hook_k(to_heads(k))
        v = self.hook_v(to_heads(v))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)             # [B, H, T, T]
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
        scores = self.hook_scores(scores)

        pattern = self.hook_pattern(torch.softmax(scores, dim=-1))     # [B, H, T, T]
        z = pattern @ v                                                # [B, H, T, Dh]
        z = z.transpose(1, 2).reshape(B, T, D)                         # merge heads: [B, T, D]
        z = self.hook_z(z)
        return z @ self.W_O + self.b_O                                 # [B, T, D]


# @@NEXT@@