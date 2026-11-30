"""検査 K1 ( 配線 ) と陽性対照 P1 から P4。"""
from __future__ import annotations

import copy
import random
from typing import Callable

import torch
from torch import nn

from ..model.layers import PreLNLayer
from ..model.model import Model, Grammar, pad_batch, MAX_T, D
from ..world import vocab as V


# ---- 陽性対照の変異 ( 検査が変動させる経路を通る ) ------------------------------

class ModelP1(Model):
    """概念が記号 id の表を持つ。"""

    def __init__(self, kind: str, seed: int = 0, **kw):
        super().__init__(kind, seed, **kw)
        torch.manual_seed(seed + 77)
        self.id_tab = nn.Parameter(torch.randn(len(V.SYMBOLS), D) / D ** 0.5)
        self._ids = None

    def forward(self, ids, lengths, **kw):
        self._ids = ids
        return super().forward(ids, lengths, **kw)

    def front(self, ids):
        a = self.literal(ids)
        g = self.grammar(a)
        x = self.common.inp(torch.cat([a, g], dim=-1)) + self.id_tab[ids]
        return a, g, self.common.layer_a(x)


class ModelP2(Model):
    """文法が記号 id の表を持つ。"""

    def __init__(self, kind: str, seed: int = 0, **kw):
        super().__init__(kind, seed, **kw)
        torch.manual_seed(seed + 78)
        self.id_tab = nn.Parameter(torch.randn(len(V.SYMBOLS), D) / D ** 0.5)

    def front(self, ids):
        a = self.literal(ids)
        g = self.grammar(a + self.id_tab[ids])
        x = self.common.inp(torch.cat([a, g], dim=-1))
        return a, g, self.common.layer_a(x)


class ModelP3(Model):
    """字義が位置の表を持つ。"""

    def __init__(self, kind: str, seed: int = 0, **kw):
        super().__init__(kind, seed, **kw)
        torch.manual_seed(seed + 79)
        self.pos_tab = nn.Parameter(torch.randn(MAX_T, D) / D ** 0.5)

    def front(self, ids):
        a = self.literal(ids) + self.pos_tab[: ids.shape[1]][None]
        g = self.grammar(a)
        x = self.common.inp(torch.cat([a, g], dim=-1))
        return a, g, self.common.layer_a(x)


class _NonCausal(PreLNLayer):
    def attend(self, q, k, v, mask=None):
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return a.transpose(1, 2).reshape(q.shape[0], q.shape[2], self.inner)


class ModelP4(Model):
    """文法が未来の位置を読む。"""

    def __init__(self, kind: str, seed: int = 0, **kw):
        super().__init__(kind, seed, **kw)
        old = self.grammar.layers
        new = nn.ModuleList([_NonCausal(D, 4, None, 96) for _ in range(2)])
        for n_, o_ in zip(new, old):
            n_.load_state_dict(o_.state_dict())
        self.grammar.layers = new


MUTANTS = {"P1": ModelP1, "P2": ModelP2, "P3": ModelP3, "P4": ModelP4}


# ---- K1 ---------------------------------------------------------------------

def derangement(rng: random.Random, n: int = 92) -> list[int]:
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def permuted_twin(model: Model, perm: list[int]) -> Model:
    """表 Λ と b の行を perm で入れ替え、他の母数を変えない。"""
    m2 = copy.deepcopy(model)
    P = torch.tensor(perm, device=model.literal.Lam.device)
    with torch.no_grad():
        m2.literal.Lam.zero_(); m2.literal.b.zero_()
        m2.literal.Lam[P] = model.literal.Lam
        m2.literal.b[P] = model.literal.b
    return m2


def _internals(model: Model, ids: torch.Tensor, lens: torch.Tensor, solver: str = "forward"):
    z, aux = model(ids, lens, return_all=True, solver=solver)
    out = dict(a=aux["a"], g=aux["g"], h=aux["h"], c=aux["c"])
    for k, v in aux["public"].items():
        out["pub." + k] = v
    out["z"] = z
    return out


def _eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a, b))


@torch.no_grad()
def k1_rename(model: Model, ids: torch.Tensor, lens: torch.Tensor, rng: random.Random) -> dict:
    perm = derangement(rng)
    P = torch.tensor(perm, device=ids.device)
    m2 = permuted_twin(model, perm)
    base = _internals(model, ids, lens)
    ren = _internals(m2, P[ids], lens)
    res = {}
    for k in base:
        if k == "z":
            zb = base["z"]
            zr = ren["z"]
            res["z(permuted)"] = _eq(zb, zr[..., P])
            res["z_maxdiff"] = float((zb - zr[..., P]).abs().max())
        else:
            res[k] = _eq(base[k], ren[k])
    return res


@torch.no_grad()
def k1_position_independence(model: Model, ids: torch.Tensor) -> bool:
    a = model.front(ids)[0]
    # 同じ記号の a_t は位置に依らない: 字義の表の行そのものと一致する
    ref = model.literal.Lam[ids]
    return _eq(a, ref)


@torch.no_grad()
def k1_causality(model: Model, ids: torch.Tensor, lens: torch.Tensor, rng: random.Random) -> dict:
    res = {}
    base = _internals(model, ids, lens)
    for p in (3, 8, 15):
        ids2 = ids.clone()
        ids2[:, p] = (ids2[:, p] + 1 + rng.randrange(70)) % 92
        alt = _internals(model, ids2, lens)
        ok = True
        for k, v in base.items():
            if k in ("pub.K", "pub.V"):
                ok &= _eq(v[:, :, :p], alt[k][:, :, :p])
            else:
                ok &= _eq(v[:, :p], alt[k][:, :p])
        res[f"p={p}"] = bool(ok)
    return res


def k1_no_backflow(model: Model, ids: torch.Tensor, lens: torch.Tensor) -> dict:
    """文法と字義の出力が概念の母数に依存しない。勾配が無い。"""
    concept = model.scope_params()["概念"]
    grammar = model.scope_params()["文法"]
    a, g, h = model.front(ids)
    gr_a = torch.autograd.grad(a.sum(), concept + grammar, allow_unused=True, retain_graph=True)
    gr_g = torch.autograd.grad(g.sum(), concept, allow_unused=True, retain_graph=True)
    return {"字義の出力は文法と概念から独立": all(x is None for x in gr_a),
            "文法の出力は概念から独立": all(x is None for x in gr_g)}


def k1_solver_agreement(model: Model, ids: torch.Tensor, lens: torch.Tensor, tol: float = 1e-5) -> dict:
    if model.kind != "seed":
        return {"applicable": False}
    with torch.no_grad():
        a, g, h = model.front(ids)
        _, _, aux1 = model.judge(h, lens, solver="forward", return_aux=True)
        _, _, aux2 = model.judge(h, lens, solver="solve", return_aux=True)
    diff = float((aux1["Omega"] - aux2["Omega"]).abs().max())
    return {"applicable": True, "omega_maxdiff": diff, "ok": diff <= tol}


def k1_all(model: Model, ids: torch.Tensor, lens: torch.Tensor, seed: int = 0) -> dict:
    rng = random.Random(seed)
    rn = k1_rename(model, ids, lens, rng)
    keys = [k for k, v in rn.items() if isinstance(v, bool)]
    out = dict(
        rename_all_internal_equal=all(rn[k] for k in keys if k != "z(permuted)"),
        rename_logits_equal=rn["z(permuted)"], rename_detail=rn,
        position_independence=k1_position_independence(model, ids),
        causality=k1_causality(model, ids, lens, rng),
        no_backflow=k1_no_backflow(model, ids, lens),
        solver=k1_solver_agreement(model, ids, lens),
    )
    out["pass"] = bool(out["rename_all_internal_equal"] and out["position_independence"]
                       and all(out["causality"].values()) and all(out["no_backflow"].values())
                       and (not out["solver"]["applicable"] or out["solver"]["ok"]))
    return out


def positive_controls(kind: str, ids: torch.Tensor, lens: torch.Tensor, seed: int = 0) -> dict:
    res = {}
    for name, cls in MUTANTS.items():
        m = cls(kind, seed)
        r = k1_all(m, ids, lens, seed)
        res[name] = dict(detected=not r["pass"],
                         rename=r["rename_all_internal_equal"], position=r["position_independence"],
                         causality=all(r["causality"].values()))
    return res
