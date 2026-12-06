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


class MLP(nn.Module):
    """Position-wise feed-forward network: D -> F -> D with GELU in the middle."""

    def __init__(self, cfg):
        super().__init__()
        D, F = cfg.d_model, cfg.d_mlp
        self.W_in = nn.Parameter(torch.randn(D, F) * 0.02)      # [D, F]
        self.b_in = nn.Parameter(torch.zeros(F))                # [F]
        self.W_out = nn.Parameter(torch.randn(F, D) * 0.02)     # [F, D]
        self.b_out = nn.Parameter(torch.zeros(D))               # [D]
        self.hook_pre = HookPoint()      # [B, T, F]  before GELU
        self.hook_post = HookPoint()     # [B, T, F]  after GELU

    def forward(self, x):
        pre = self.hook_pre(x @ self.W_in + self.b_in)
        post = self.hook_post(gelu_new(pre))
        return post @ self.W_out + self.b_out


class TransformerBlock(nn.Module):
    """One layer. It ADDS an attention output and an MLP output to the residual stream."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model, cfg.eps)
        self.attn = Attention(cfg)
        self.ln2 = LayerNorm(cfg.d_model, cfg.eps)
        self.mlp = MLP(cfg)
        self.hook_resid_pre = HookPoint()     # [B, T, D]  stream entering the block
        self.hook_attn_out = HookPoint()      # [B, T, D]  attention output, before it is added
        self.hook_resid_mid = HookPoint()     # [B, T, D]  stream after adding attention
        self.hook_mlp_out = HookPoint()       # [B, T, D]  MLP output, before it is added
        self.hook_resid_post = HookPoint()    # [B, T, D]  stream after adding the MLP

    def forward(self, resid):
        resid_pre = self.hook_resid_pre(resid)
        attn_out = self.hook_attn_out(self.attn(self.ln1(resid_pre)))
        resid_mid = self.hook_resid_mid(resid_pre + attn_out)
        mlp_out = self.hook_mlp_out(self.mlp(self.ln2(resid_mid)))
        resid_post = self.hook_resid_post(resid_mid + mlp_out)
        return resid_post


class GPT2(HookedModel):
    """GPT-2: token + position embeddings, N blocks, final LayerNorm, tied unembedding."""

    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg if cfg is not None else GPT2Config()
        self.cfg = cfg
        self.W_E = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model) * 0.02)    # [V, D]
        self.W_pos = nn.Parameter(torch.randn(cfg.n_ctx, cfg.d_model) * 0.02)       # [n_ctx, D]
        self.hook_embed = HookPoint()          # [B, T, D]  token embeddings
        self.hook_pos_embed = HookPoint()      # [B, T, D]  position embeddings
        self.hook_resid_embed = HookPoint()    # [B, T, D]  embed + pos_embed = stream entering block 0
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_final = LayerNorm(cfg.d_model, cfg.eps)
        self.setup_hooks()

    def forward(self, tokens):
        """tokens: LongTensor [B, T]  ->  logits: [B, T, V]."""
        if tokens.dim() != 2:
            raise ValueError(f"tokens must have shape [batch, seq], got {tuple(tokens.shape)}")
        B, T = tokens.shape
        if T > self.cfg.n_ctx:
            raise ValueError(f"sequence length {T} is longer than n_ctx={self.cfg.n_ctx}")

        embed = self.hook_embed(self.W_E[tokens])                                    # [B, T, D]
        pos_embed = self.hook_pos_embed(self.W_pos[:T].unsqueeze(0).expand(B, T, -1))  # [B, T, D]
        resid = self.hook_resid_embed(embed + pos_embed)                             # [B, T, D]

        for block in self.blocks:
            resid = block(resid)

        x = self.ln_final(resid)                                                     # [B, T, D]
        return x @ self.W_E.T                                                        # [B, T, V], tied

    @classmethod
    def from_pretrained(cls, name="gpt2"):
        """Download Hugging Face GPT-2 weights and copy them into a fresh GPT2."""
        from transformers import GPT2LMHeadModel

        from rlab.models.loading import load_gpt2_weights

        hf = GPT2LMHeadModel.from_pretrained(name, attn_implementation="eager")
        model = cls(GPT2Config())
        load_gpt2_weights(model, hf.state_dict())
        return model.eval()