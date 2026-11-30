from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def xavier_normal_(lin: nn.Linear) -> None:
    fan_out, fan_in = lin.weight.shape
    nn.init.normal_(lin.weight, 0.0, math.sqrt(2.0 / (fan_in + fan_out)))
    if lin.bias is not None:
        nn.init.zeros_(lin.bias)


class PreLNLayer(nn.Module):
    """前置き LN の因果 Transformer 一層。注意の内側の幅 inner、FF 幅 ff。"""

    def __init__(self, d: int = 48, heads: int = 4, inner: int | None = None, ff: int = 96):
        super().__init__()
        inner = inner or d
        self.d, self.heads, self.inner = d, heads, inner
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, inner)
        self.k = nn.Linear(d, inner)
        self.v = nn.Linear(d, inner)
        self.o = nn.Linear(inner, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)
        for m in (self.q, self.k, self.v, self.o, self.ff1, self.ff2):
            xavier_normal_(m)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.heads, self.inner // self.heads).transpose(1, 2)

    def attn_kv(self, x: torch.Tensor):
        n = self.ln1(x)
        return self.split(self.q(n)), self.split(self.k(n)), self.split(self.v(n))

    def attend(self, q, k, v, mask=None):
        t = q.shape[2]
        if mask is None:
            mask = torch.ones(t, k.shape[2], dtype=torch.bool, device=q.device).tril()
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return a.transpose(1, 2).reshape(q.shape[0], t, self.inner)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        q, k, v = self.attn_kv(x)
        u = x + self.o(self.attend(q, k, v, mask))
        return u + self.ff2(F.gelu(self.ff1(self.ln2(u))))
