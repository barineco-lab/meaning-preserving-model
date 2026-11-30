from __future__ import annotations

import torch
from torch import nn

from ..world import vocab as V
from .judgment import CANDIDATES, GateInit
from .layers import PreLNLayer, xavier_normal_
from .model import D, MAX_T, Generic, Model

KINDS = ("L0", "L1a", "L1b", "L2", "L3", "L4")
FLAG_CHANNELS = {"L4": ("sub", "has", "food_a", "food_b")}
HEAD_DIM = 12


def wide_generic(width: int, heads: int) -> Generic:
    g = Generic(width)
    g.layer = PreLNLayer(width, heads, 8 * heads, 2 * width)
    return g


class Learner(Model):
    def __init__(self, kind: str, seed: int = 0, s: int = 1, gate: GateInit = CANDIDATES[0]):
        assert kind in KINDS
        super().__init__("seed" if kind == "L2" else "plain", seed, gate)
        self.learner, self.s = kind, s
        self.flag_names = FLAG_CHANNELS.get(kind, ())
        self.flags: torch.Tensor | None = None
        if kind == "L2":
            self.judge.fast = True
        torch.manual_seed(seed + 2000)
        self.width = D * s if kind == "L1b" else D
        extra_in = len(self.flag_names) + (2 * D if kind == "L3" else 0)
        if kind == "L1b":
            dw, h = self.width, 4 * s
            c = self.common
            c.inp = nn.Linear(2 * D + extra_in, dw)
            xavier_normal_(c.inp)
            c.layer_a = PreLNLayer(dw, h, dw, 2 * dw)
            c.layer_b = PreLNLayer(dw, h, dw, 2 * dw)
            c.ln = nn.LayerNorm(dw)
            c.proj_out = nn.Linear(dw, D)
            xavier_normal_(c.proj_out)
            self.judge = wide_generic(dw, h)
        elif extra_in:
            self.common.inp = nn.Linear(2 * D + extra_in, D)
            xavier_normal_(self.common.inp)
        if kind == "L1a":
            self.common.more_a = nn.ModuleList([PreLNLayer(D, 4, None, 96) for _ in range(s - 1)])
            self.common.more_b = nn.ModuleList([PreLNLayer(D, 4, None, 96) for _ in range(s - 1)])
            self.more_j = nn.ModuleList([Generic(D) for _ in range(s - 1)])

    def scope_params(self) -> dict[str, list[nn.Parameter]]:
        lit = set(id(p) for p in self.literal.parameters()) | set(id(p) for p in self.grammar.parameters())
        return {"字義": list(self.literal.parameters()), "文法": list(self.grammar.parameters()),
                "概念": [p for p in self.parameters() if id(p) not in lit]}

    def freeze_shared(self) -> None:
        for p in list(self.literal.parameters()) + list(self.grammar.parameters()):
            p.requires_grad_(False)

    def grammar_all(self, a: torch.Tensor):
        gr = self.grammar
        pos = gr.positions(a)
        x = a + pos
        mid = None
        for i, layer in enumerate(gr.layers):
            x = layer(x)
            if i == 0:
                mid = x
        return gr.ln(x), mid, pos

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, use_judge: bool = True, override=None, solver: str = "forward",
                return_all: bool = False):
        a = self.literal(ids)
        g, mid, pos = self.grammar_all(a)
        parts = [a, g]
        if self.learner == "L3":
            parts += [mid, pos]
        if self.flag_names:
            parts.append(self.flags[:, : ids.shape[1]])
        x = self.common.inp(torch.cat(parts, dim=-1))
        h = self.common.layer_a(x)
        for l in getattr(self.common, "more_a", []):
            h = l(h)
        if self.learner == "L1a":
            for k, gj in enumerate([self.judge] + list(self.more_j)):
                j, _ = gj(h, lengths)
                h = h + j
        else:
            j, _ = self.judge(h, lengths)
            h = h + j
        h = self.common.layer_b(h)
        for l in getattr(self.common, "more_b", []):
            h = l(h)
        ch = self.common.ln(h)
        if self.learner == "L1b":
            ch = self.common.proj_out(ch)
        return self.readout_ch(g, ch), {}

    def readout_ch(self, g: torch.Tensor, ch: torch.Tensor) -> torch.Tensor:
        return (self.W_G(g) + self.W_C(ch)) @ self.literal.Lam.T + self.literal.b
