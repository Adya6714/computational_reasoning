"""Small transformer definition for toy experiments, configured from configs/gen/toy.yaml.

Default shape: 4 pre-norm layers, width 256, 8 heads, MLP 1,024, context 512, rotary position
embeddings, untied input and output embeddings, no biases, no dropout. Query, key, value and output
projections are separate modules so parameter groups can be selected by name:

- QK: ``blocks.<i>.attn.q_proj.weight`` and ``blocks.<i>.attn.k_proj.weight``
- OV: ``blocks.<i>.attn.v_proj.weight`` and ``blocks.<i>.attn.o_proj.weight``
- MLP: ``blocks.<i>.mlp.fc_in.weight`` and ``blocks.<i>.mlp.fc_out.weight``
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

GROUP_PATTERNS: dict[str, str] = {
    "QK": r"^blocks\.\d+\.attn\.(q_proj|k_proj)\.",
    "OV": r"^blocks\.\d+\.attn\.(v_proj|o_proj)\.",
    "MLP": r"^blocks\.\d+\.mlp\.",
    "other": r".*",
}


@dataclass(frozen=True)
class ToyConfig:
    vocab_size: int = 2048
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 8
    d_mlp: int = 1024
    n_ctx: int = 512
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dimension must be even for rotary embeddings")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToyConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def param_group(name: str) -> str:
    """Return "QK", "OV", "MLP" or "other" (all parameters outside QK, OV, MLP) for a parameter name."""
    for group, pattern in GROUP_PATTERNS.items():
        if re.match(pattern, name):
            return group
    return "other"


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Rotary(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, head_dim: int, n_ctx: int, base: float):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(n_ctx, dtype=torch.float32), inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[-2]
        return x * self.cos[:t] + _rotate_half(x) * self.sin[:t]


class Attention(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rotary = Rotary(self.head_dim, cfg.n_ctx, cfg.rope_base)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.rotary(self._heads(self.q_proj(x)))
        k = self.rotary(self._heads(self.k_proj(x)))
        v = self._heads(self.v_proj(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, d))


class MLP(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.fc_in = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.fc_out = nn.Linear(cfg.d_mlp, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(F.gelu(self.fc_in(x)))


class Block(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class ToyTransformer(nn.Module):
    """Decoder-only transformer. ``forward`` maps token ids [batch, seq] to logits [batch, seq, vocab]."""

    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.unembed = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("attn.o_proj.weight", "mlp.fc_out.weight")):
                nn.init.normal_(p, std=0.02 / (2 * cfg.n_layers) ** 0.5)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.shape[1] > self.cfg.n_ctx:
            raise ValueError(f"sequence length {ids.shape[1]} exceeds context {self.cfg.n_ctx}")
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.unembed(self.ln_f(x))
