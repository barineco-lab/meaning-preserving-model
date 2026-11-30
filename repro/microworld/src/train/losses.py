"""損失: L_text、交換の損失 X1, X2, X3。仕様 第 4.2 節。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..model.model import Model, default_device, pad_batch

PAD = 0


def l_text(z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    tgt = ids[:, 1:]
    logits = z[:, :-1]
    mask = tgt != PAD
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
    return (ce * mask).sum() / mask.sum()


def rel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    num = ((x - y) ** 2).sum(-1)
    den = ((x ** 2).sum(-1) + (y ** 2).sum(-1)) / 2 + 1e-6
    return num / den


def last_diff(a: list[int], b: list[int]) -> int:
    assert len(a) == len(b)
    d = [i for i in range(len(a)) if a[i] != b[i]]
    assert d, "同じ列の対"
    return d[-1]


def equiv_loss(model: Model, pairs: list[tuple[tuple[int, ...], tuple[int, ...], str]]) -> torch.Tensor:
    """L_X1, L_X2: mean_{t>δ_last} rel( c_t(A), c_t(A') )。"""
    A = [list(p[0]) for p in pairs]
    B = [list(p[1]) for p in pairs]
    ids_a, len_a = pad_batch(A)
    ids_b, len_b = pad_batch(B)
    _, ca = model(ids_a, len_a, use_judge=False)
    _, cb = model(ids_b, len_b, use_judge=False)
    ca, cb = ca["c"], cb["c"]
    tot = ca.new_zeros(())
    for i, (a, b) in enumerate(zip(A, B)):
        dl = last_diff(a, b)
        tot = tot + rel(ca[i, dl + 1: len(a)], cb[i, dl + 1: len(a)]).mean()
    return tot / len(A)


def diff_masks(A: list[list[int]], As: list[list[int]], T: int):
    """差分の区間 D と比較の位置 Q ( BOS を含む位置の番号 )。"""
    dm = torch.zeros(len(A), T, dtype=torch.bool)
    qm = torch.zeros(len(A), T, dtype=torch.bool)
    last = []
    for i, (a, b) in enumerate(zip(A, As)):
        assert len(a) == len(b) and a != b
        l = 0
        while a[l] == b[l]:
            l += 1
        ls = 0
        while a[-1 - ls] == b[-1 - ls]:
            ls += 1
        n = len(a)
        dm[i, l: n - ls] = True
        qm[i, n - ls: n] = True
        last.append(n - 1)
    dev = default_device()
    return dm.to(dev), qm.to(dev), torch.tensor(last, device=dev)


def unit_masks(A: list[list[int]], As: list[list[int]], T: int):
    """述定を局所性の単位にする構造: 入れ替える位置と比べる位置 Q は、差分の記号を含む述定の句点 ( 問いの句点 ) だけ。"""
    from ..model import predication as PRED
    dm = torch.zeros(len(A), T, dtype=torch.bool)
    pos = []
    for i, (a, b) in enumerate(zip(A, As)):
        assert len(a) == len(b) and a != b
        l = 0
        while a[l] == b[l]:
            l += 1
        p = PRED.question_period(a, l)
        assert a[p + 1:] == b[p + 1:], "差分は一つの述定の内側にある"
        dm[i, p] = True
        pos.append(p)
    dev = default_device()
    return dm.to(dev), dm.clone().to(dev), torch.tensor(pos, device=dev)


def exchange_loss(model: Model, pairs: list[tuple[tuple[int, ...], tuple[int, ...]]], solver: str = "forward",
                  detail: bool = False):
    """L_X3: mean_{t in Q} KL( y_t(A*) || y_t( A | 交換 ) )。第 1 引数は勾配を止める。"""
    A = [list(p[0]) for p in pairs]
    As = [list(p[1]) for p in pairs]
    ids_a, len_a = pad_batch(A)
    ids_s, len_s = pad_batch(As)
    T = ids_a.shape[1]
    dm, qm, last = (unit_masks if getattr(model, "unit", False) else diff_masks)(A, As, T)
    z_star, pub_star = model(ids_s, len_s, solver=solver)
    override = (pub_star, dm)
    z_sw, _ = model(ids_a, len_a, override=override, solver=solver)
    lp_star = F.log_softmax(z_star.detach(), -1)
    lp_sw = F.log_softmax(z_sw, -1)
    kl = (lp_star.exp() * (lp_star - lp_sw)).sum(-1)               # B,T
    per = (kl * qm).sum(1) / qm.sum(1)
    loss = per.mean()
    if detail:
        return loss, dict(z_star=z_star, z_sw=z_sw, dm=dm, qm=qm, last=last, ids_a=ids_a, ids_s=ids_s, len_a=len_a)
    return loss


@torch.no_grad()
def pair_scores(model: Model, pairs, solver: str = "forward"):
    """受理の循環の量: 区別 TV( y(A), y(A*) ) と交換の一致 1 - TV( y(A*), y(A | 交換) )。答えの位置の語彙全体の確率。"""
    A = [list(p[0]) for p in pairs]
    As = [list(p[1]) for p in pairs]
    ids_a, len_a = pad_batch(A)
    ids_s, len_s = pad_batch(As)
    T = ids_a.shape[1]
    dm, qm, last = diff_masks(A, As, T)
    z_a, _ = model(ids_a, len_a, solver=solver)
    z_s, pub = model(ids_s, len_s, solver=solver)
    z_w, _ = model(ids_a, len_a, override=(pub, dm), solver=solver)
    ar = torch.arange(len(A), device=default_device())
    pa = torch.softmax(z_a[ar, last], -1)
    ps = torch.softmax(z_s[ar, last], -1)
    pw = torch.softmax(z_w[ar, last], -1)
    distinct = 0.5 * (pa - ps).abs().sum(-1)
    agree = 1.0 - 0.5 * (ps - pw).abs().sum(-1)
    return distinct, agree
