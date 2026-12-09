"""Qwen2 / Qwen2.5 (decoder-only chat model), written from scratch, with hook points like our GPT-2.

What differs from GPT-2 (each one is a few lines below):
  * RMSNorm instead of LayerNorm (no mean subtraction, no bias).
  * Rotary position embeddings (RoPE) applied to q and k, instead of a learned position table.
  * Grouped-query attention (GQA): fewer key/value heads than query heads.
  * SwiGLU MLP (gate, up, down) instead of a GELU MLP.
  * Biases on q, k, v only; none on the attention output, MLP or norms.
  * The unembedding W_U is its own matrix (it may be a copy of W_E, but we never treat them as tied).

Layout rule: every matrix is stored [in_features, out_features] and applied as `x @ W` (+ b).
Hugging Face stores nn.Linear weights as [out, in], so the loader TRANSPOSES them.
"""
from dataclasses import dataclass

import torch
from torch import nn

from rlab.hooks import HookedModel, HookPoint


@dataclass
class Qwen2Config:
    n_layer: int = 24
    n_head: int = 14
    n_kv_head: int = 2
    d_model: int = 896
    d_mlp: int = 4864
    vocab_size: int = 151936
    rope_theta: float = 1_000_000.0
    eps: float = 1e-6

    @property
    def d_head(self):
        return self.d_model // self.n_head


def config_from_hf(hf_config):
    """Read a Hugging Face Qwen2Config. Works for old (rope_theta) and new (rope_parameters) layouts."""
    theta = getattr(hf_config, "rope_theta", None)
    if theta is None:
        theta = hf_config.rope_parameters["rope_theta"]
    if getattr(hf_config, "use_sliding_window", False):
        raise NotImplementedError("sliding-window attention is not implemented")
    return Qwen2Config(
        n_layer=hf_config.num_hidden_layers,
        n_head=hf_config.num_attention_heads,
        n_kv_head=hf_config.num_key_value_heads,
        d_model=hf_config.hidden_size,
        d_mlp=hf_config.intermediate_size,
        vocab_size=hf_config.vocab_size,
        rope_theta=float(theta),
        eps=float(hf_config.rms_norm_eps),
    )


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * w, over the last dimension."""

    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d_model))
        self.hook_normalized = HookPoint()      # [B, T, D]: after dividing by the RMS, before multiplying by w

    def forward(self, x):
        rms_inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        normalized = self.hook_normalized(x * rms_inv)
        return normalized * self.w


def rope_cos_sin(T, d_head, theta, device=None):
    """cos and sin tables, each [T, d_head]. Frequency i (0 <= i < d_head/2) is theta^(-2i/d_head);
    the table repeats the half-width block twice because we rotate (first half, second half) pairs."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32, device=device) / d_head))
    angles = torch.arange(T, dtype=torch.float32, device=device)[:, None] * inv_freq[None, :]   # [T, d_head/2]
    full = torch.cat([angles, angles], dim=-1)                                                   # [T, d_head]
    return full.cos(), full.sin()


def rotate_half(x):
    """(x1, x2) -> (-x2, x1), where x1 and x2 are the first and second halves of the last dimension."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x, cos, sin):
    """x: [B, H, T, Dh]; cos, sin: [T, Dh]. Rotates each (x_i, x_{i+Dh/2}) pair by its position's angle."""
    return x * cos + rotate_half(x) * sin
class Attention(nn.Module):
    """Causal grouped-query attention with RoPE. Input and output are [B, T, D]."""

    def __init__(self, cfg):
        super().__init__()
        D, H, Hkv, Dh = cfg.d_model, cfg.n_head, cfg.n_kv_head, cfg.d_head
        if H % Hkv != 0:
            raise ValueError("n_head must be a multiple of n_kv_head")
        self.cfg = cfg
        self.W_q = nn.Parameter(torch.randn(D, H * Dh) * 0.02)
        self.b_q = nn.Parameter(torch.zeros(H * Dh))
        self.W_k = nn.Parameter(torch.randn(D, Hkv * Dh) * 0.02)
        self.b_k = nn.Parameter(torch.zeros(Hkv * Dh))
        self.W_v = nn.Parameter(torch.randn(D, Hkv * Dh) * 0.02)
        self.b_v = nn.Parameter(torch.zeros(Hkv * Dh))
        self.W_O = nn.Parameter(torch.randn(H * Dh, D) * 0.02)       # no bias
        self.hook_q = HookPoint()          # [B, H,   T, Dh]  after RoPE
        self.hook_k = HookPoint()          # [B, Hkv, T, Dh]  after RoPE
        self.hook_v = HookPoint()          # [B, Hkv, T, Dh]
        self.hook_scores = HookPoint()     # [B, H, T, T]     scaled and causally masked, before softmax
        self.hook_pattern = HookPoint()    # [B, H, T, T]     after softmax
        self.hook_z = HookPoint()          # [B, T, H*Dh]     heads merged, before W_O

    def forward(self, x):
        B, T, D = x.shape
        H, Hkv, Dh = self.cfg.n_head, self.cfg.n_kv_head, self.cfg.d_head

        q = (x @ self.W_q + self.b_q).reshape(B, T, H, Dh).transpose(1, 2)        # [B, H,   T, Dh]
        k = (x @ self.W_k + self.b_k).reshape(B, T, Hkv, Dh).transpose(1, 2)      # [B, Hkv, T, Dh]
        v = (x @ self.W_v + self.b_v).reshape(B, T, Hkv, Dh).transpose(1, 2)      # [B, Hkv, T, Dh]

        cos, sin = rope_cos_sin(T, Dh, self.cfg.rope_theta, device=x.device)
        q = self.hook_q(apply_rope(q, cos, sin))
        k = self.hook_k(apply_rope(k, cos, sin))
        v = self.hook_v(v)

        # GQA: each key/value head serves a group of H // Hkv consecutive query heads.
        n_rep = H // Hkv
        k_full = k.repeat_interleave(n_rep, dim=1)                                # [B, H, T, Dh]
        v_full = v.repeat_interleave(n_rep, dim=1)

        scores = (q @ k_full.transpose(-2, -1)) / (Dh ** 0.5)                     # [B, H, T, T]
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = self.hook_scores(scores.masked_fill(future, float("-inf")))
        pattern = self.hook_pattern(torch.softmax(scores, dim=-1))
        z = (pattern @ v_full).transpose(1, 2).reshape(B, T, H * Dh)              # merge heads
        z = self.hook_z(z)
        return z @ self.W_O


class MLP(nn.Module):
    """SwiGLU: out = (silu(x @ W_gate) * (x @ W_up)) @ W_down. No biases."""

    def __init__(self, cfg):
        super().__init__()
        D, F = cfg.d_model, cfg.d_mlp
        self.W_gate = nn.Parameter(torch.randn(D, F) * 0.02)
        self.W_up = nn.Parameter(torch.randn(D, F) * 0.02)
        self.W_down = nn.Parameter(torch.randn(F, D) * 0.02)
        self.hook_gate = HookPoint()     # [B, T, F]  x @ W_gate, before silu
        self.hook_post = HookPoint()     # [B, T, F]  silu(gate) * up, the input of W_down

    def forward(self, x):
        gate = self.hook_gate(x @ self.W_gate)
        post = self.hook_post(torch.nn.functional.silu(gate) * (x @ self.W_up))
        return post @ self.W_down


class TransformerBlock(nn.Module):
    """One layer. It ADDS an attention output and an MLP output to the residual stream."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, cfg.eps)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.d_model, cfg.eps)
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
        return self.hook_resid_post(resid_mid + mlp_out)


class Qwen2(HookedModel):
    """Qwen2: token embedding, N blocks, final RMSNorm, separate unembedding W_U."""

    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg if cfg is not None else Qwen2Config()
        self.cfg = cfg
        self.W_E = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model) * 0.02)    # [V, D]
        self.hook_embed = HookPoint()          # [B, T, D]  token embeddings = stream entering block 0
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_final = RMSNorm(cfg.d_model, cfg.eps)
        self.W_U = nn.Parameter(torch.randn(cfg.d_model, cfg.vocab_size) * 0.02)    # [D, V]
        self.setup_hooks()

    def forward(self, tokens):
        """tokens: LongTensor [B, T] -> logits [B, T, V]."""
        if tokens.dim() != 2:
            raise ValueError(f"tokens must have shape [batch, seq], got {tuple(tokens.shape)}")
        resid = self.hook_embed(self.W_E[tokens])
        for block in self.blocks:
            resid = block(resid)
        return self.ln_final(resid) @ self.W_U

    @classmethod
    def from_pretrained(cls, name="Qwen/Qwen2.5-0.5B-Instruct"):
        """Download Hugging Face weights (float32) and copy them into a fresh Qwen2."""
        import torch
        from transformers import AutoModelForCausalLM

        from rlab.models.loading_qwen import load_qwen2_weights

        def load(local_only):
            kwargs = {"attn_implementation": "eager", "local_files_only": local_only}
            try:
                return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, **kwargs)
            except TypeError:                  # older transformers call it torch_dtype
                return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, **kwargs)

        try:
            hf = load(True)
        except OSError:
            print(f"Model {name} is not fully cached; fetching missing files from Hugging Face.", flush=True)
            hf = load(False)
        hf = hf.float()
        model = cls(config_from_hf(hf.config))
        load_qwen2_weights(model, hf.state_dict())
        del hf
        return model.eval()
