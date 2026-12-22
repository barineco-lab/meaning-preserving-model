"""検査 K3 の独立の実装。受理の循環の scorer と別の経路 ( 1 対ずつ、倍精度の TV ) で、一覧の各対の区別と交換の一致を再計算する。"""
from __future__ import annotations

import math

import torch

from ..model.model import Model, pad_batch

FLOOR_DIST, FLOOR_AGREE = 0.5, 0.9


@torch.no_grad()
def independent_scores(model: Model, pairs, solver: str = "forward") -> list[tuple[float, float]]:
    out = []
    for a, b in pairs:
        a, b = list(a), list(b)
        ids_a, len_a = pad_batch([a])
        ids_b, len_b = pad_batch([b])
        T = ids_a.shape[1]
        lo = 0
        while a[lo] == b[lo]:
            lo += 1
        suf = 0
        while a[-1 - suf] == b[-1 - suf]:
            suf += 1
        dm = torch.zeros(1, T, dtype=torch.bool, device=ids_a.device)
        dm[0, lo: len(a) - suf] = True
        za, _ = model(ids_a, len_a, solver=solver)
        zs, pub = model(ids_b, len_b, solver=solver)
        zw, _ = model(ids_a, len_a, override=(pub, dm), solver=solver)
        pa, ps, pw = (torch.softmax(z[0, len(a) - 1].double(), -1) for z in (za, zs, zw))
        out.append((float(0.5 * (pa - ps).abs().sum()), float(1.0 - 0.5 * (ps - pw).abs().sum())))
    return out


def recheck(model: Model, pairs, listed: list[int], recorded: tuple[list[float], list[float]] | None = None,
            solver: str = "forward") -> dict:
    """一覧の全ての対が下限を満たすかを数える。recorded ( 循環の scorer の値 ) があれば、最大の差を併記する。"""
    sc = independent_scores(model, [pairs[i] for i in listed], solver)
    d = [x[0] for x in sc]
    a = [x[1] for x in sc]
    nonfinite = sum(1 for x, y in zip(d, a) if (not math.isfinite(x)) or (not math.isfinite(y)))
    viol = sum(
        1
        for x, y in zip(d, a)
        if (not math.isfinite(x)) or (not math.isfinite(y)) or x < FLOOR_DIST or y < FLOOR_AGREE
    )
    finite_d = [x for x in d if math.isfinite(x)]
    finite_a = [y for y in a if math.isfinite(y)]
    res = dict(
        n=len(listed),
        violations=viol,
        nonfinite=nonfinite,
        min_distinct=(float("nan") if nonfinite else (min(finite_d) if finite_d else None)),
        min_agree=(float("nan") if nonfinite else (min(finite_a) if finite_a else None)),
    )
    if recorded is not None and d:
        diffs_d = [abs(x - y) if (math.isfinite(x) and math.isfinite(y)) else float("inf") for x, y in zip(d, recorded[0])]
        diffs_a = [abs(x - y) if (math.isfinite(x) and math.isfinite(y)) else float("inf") for x, y in zip(a, recorded[1])]
        res["max_abs_diff_vs_cycle"] = max(max(diffs_d), max(diffs_a))
    return res
