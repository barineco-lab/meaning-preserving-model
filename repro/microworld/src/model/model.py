"""字義、文法、概念の三つの範囲と、種あり ( 判断部 ) または種なし ( 汎用部 ) の比較条件。"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ..world import vocab as V
from .judgment import Judgment, GateInit, CANDIDATES
from . import predication as PRED
from .layers import PreLNLayer, xavier_normal_

D = 48
MAX_T = 104
ABSOLUTE = "absolute"
NO_POSITION = "none"
POSITIONS = (ABSOLUTE, NO_POSITION)


class Literal(nn.Module):
    """字義: 記号 id から集合の符号へ。"""

    def __init__(self, n_sym: int = V.N_SYM, d: int = D):
        super().__init__()
        self.Lam = nn.Parameter(torch.randn(n_sym, d) / d ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_sym))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.Lam[ids]


class Grammar(nn.Module):
    def __init__(self, d: int = D, max_t: int = MAX_T, ln_place: str = "final", position: str = ABSOLUTE):
        super().__init__()
        assert position in POSITIONS
        self.ln_place = ln_place
        self.position = position
        pos = torch.randn(max_t, d) / d ** 0.5
        if position == ABSOLUTE:
            self.pos = nn.Parameter(pos)
        self.layers = nn.ModuleList([PreLNLayer(d, 4, None, 96) for _ in range(2)])
        self.ln = nn.LayerNorm(d)

    def positions(self, a: torch.Tensor) -> torch.Tensor:
        if self.position == ABSOLUTE:
            return self.pos[: a.shape[1]][None].expand(a.shape[0], -1, -1)
        return torch.zeros_like(a)

    def forward(self, a: torch.Tensor, mask=None) -> torch.Tensor:
        x = a + self.positions(a)
        if self.ln_place == "input":
            x = self.ln(x)
        for l in self.layers:
            x = l(x, mask)
        return x if self.ln_place == "input" else self.ln(x)


class ConceptCommon(nn.Module):
    """概念の共通部分: Linear 96→48、層 A、層 B、最後の LN。"""

    def __init__(self, d: int = D):
        super().__init__()
        self.inp = nn.Linear(2 * d, d)
        xavier_normal_(self.inp)
        self.layer_a = PreLNLayer(d, 4, None, 96)
        self.layer_b = PreLNLayer(d, 4, None, 96)
        self.ln = nn.LayerNorm(d)


class Generic(nn.Module):
    """汎用部 ( 種なし ): 同じ入力を読む前置き LN の Transformer 一層。"""

    def __init__(self, d: int = D):
        super().__init__()
        self.layer = PreLNLayer(d, 4, 32, 39)

    def forward(self, h: torch.Tensor, lengths: torch.Tensor, override=None, solver: str = "forward",
                return_aux: bool = False, mask=None):
        L = self.layer
        q, k, v = L.attn_kv(h)
        B, H, T, dh = k.shape
        if override is not None:
            pub, dmask = override
            m = dmask[:, None, :, None]
            k = torch.where(m, pub["K"], k)
            v = torch.where(m, pub["V"], v)
        u = h + L.o(L.attend(q, k, v, mask))
        c = u + L.ff2(F.gelu(L.ff1(L.ln2(u))))
        if override is not None:
            c = torch.where(dmask[:, :, None], pub["c"], c)
        j = c - h
        public = dict(K=k, V=v, c=c)
        return (j, public, {}) if return_aux else (j, public)

    def exchange_interface(self) -> list[str]:
        return ["K", "V", "c"]


class Model(nn.Module):
    def __init__(self, kind: str, seed: int = 0, gate: GateInit = CANDIDATES[0], grammar_ln: str = "final", position: str = ABSOLUTE, unit: bool = False):
        super().__init__()
        assert kind in ("seed", "plain")
        assert not unit or kind == "plain", "述定を局所性の単位にする構造は種なしの主モデルだけに加える"
        self.kind = kind
        self.unit = unit
        self.gate = gate
        torch.manual_seed(seed)
        self.literal = Literal()
        self.grammar = Grammar(ln_place=grammar_ln, position=position)
        self.common = ConceptCommon()
        self.W_G = nn.Linear(D, D)
        self.W_C = nn.Linear(D, D)
        xavier_normal_(self.W_G)
        xavier_normal_(self.W_C)
        torch.manual_seed(seed + 1000)
        self.judge = Judgment(D, 16, MAX_T, gate) if kind == "seed" else Generic(D)

    # ---- 範囲ごとの母数 ----------------------------------------------------------
    def scope_params(self) -> dict[str, list[nn.Parameter]]:
        return {
            "字義": list(self.literal.parameters()),
            "文法": list(self.grammar.parameters()),
            "概念": list(self.common.parameters()) + list(self.W_G.parameters()) + list(self.W_C.parameters())
                    + list(self.judge.parameters()),
        }

    def n_params(self) -> dict[str, int]:
        sc = self.scope_params()
        out = {k: sum(p.numel() for p in v) for k, v in sc.items()}
        out["共通 ( 層 A、層 B、入力、LN )"] = sum(p.numel() for p in self.common.parameters())
        out["射影 W_G,W_C"] = sum(p.numel() for p in list(self.W_G.parameters()) + list(self.W_C.parameters()))
        out["判断部/汎用部"] = sum(p.numel() for p in self.judge.parameters())
        out["合計"] = sum(p.numel() for p in self.parameters())
        return out

    # ---- 順方向 -----------------------------------------------------------------
    def masks(self, ids: torch.Tensor):
        """述定を局所性の単位にする構造のマスク ( 構造が無い時は None、None )。"""
        return PRED.masks(ids) if self.unit else (None, None)

    def front(self, ids: torch.Tensor, local=None):
        a = self.literal(ids)
        g = self.grammar(a, local)
        x = self.common.inp(torch.cat([a, g], dim=-1))
        h = self.common.layer_a(x, local)
        return a, g, h

    def readout(self, g: torch.Tensor, c: torch.Tensor, pi=None) -> torch.Tensor:
        ch = self.common.ln(self.common.layer_b(c, pi))
        z = (self.W_G(g) + self.W_C(ch)) @ self.literal.Lam.T + self.literal.b
        return z

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, use_judge: bool = True, override=None,
                solver: str = "forward", return_all: bool = False):
        local, pi = self.masks(ids)
        a, g, h = self.front(ids, local) if local is not None else self.front(ids)
        if use_judge:
            kw = dict(mask=pi) if pi is not None else {}
            out = self.judge(h, lengths, override=override, solver=solver, return_aux=return_all, **kw)
            j, public = out[0], out[1]
            c = h + j
            if override is not None and self.kind == "seed":
                c = torch.where(override[1][:, :, None], override[0]["c"], c)
            public = dict(public)
            public["c"] = c
        else:
            j, public = torch.zeros_like(h), {}
            c = h + j
            public["c"] = c
        z = self.readout(g, c, pi)
        if return_all:
            aux = out[2] if use_judge else {}
            return z, dict(a=a, g=g, h=h, c=c, public=public, aux=aux)
        return z, public


_DEFAULT_DEVICE = torch.device("cpu")


def set_default_device(device) -> None:
    global _DEFAULT_DEVICE
    _DEFAULT_DEVICE = torch.device(device)


def default_device() -> torch.device:
    return _DEFAULT_DEVICE


def pad_batch(seqs: list[list[int]], device=None):
    device = device if device is not None else _DEFAULT_DEVICE
    T = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    lengths = torch.tensor([len(s) for s in seqs])
    if device is not None:
        ids, lengths = ids.to(device), lengths.to(device)
    return ids, lengths
