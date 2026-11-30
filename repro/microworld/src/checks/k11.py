"""検査 K11 ( 字義の類 )。内容語 55 記号と軸名 8 記号 ( 計 63 )、平易な語 17 記号。他の 91 記号の中の最近傍が同じ類か。類は評価側だけが持つ。"""
from __future__ import annotations

import torch

from ..world import vocab as V

THRESHOLD = 0.90

MAIN63 = [s for s in V.SYMBOLS if V.symbol_class(s) is not None]
PLAIN17 = [s for s in V.SYMBOLS if (s in V.PLAIN_CONTENT) or (s in V.PLAIN_AXIS)]
assert len(MAIN63) == 63 and len(PLAIN17) == 17, (len(MAIN63), len(PLAIN17))

STAGE1_GRID = [("S0", 2e-3, 1200), ("S1", 2e-3, 1800), ("S2", 2e-3, 2400), ("S3", 4e-3, 1200), ("S4", 4e-3, 1800), ("S5", 4e-3, 2400)]


@torch.no_grad()
def k11_rates(Lam: torch.Tensor) -> dict:
    X = torch.nn.functional.normalize(Lam.detach(), dim=1)
    S = X @ X.T
    S.fill_diagonal_(-2.0)
    def rate(group):
        ok, wrong = 0, []
        for s in group:
            j = int(S[V.ID[s]].argmax())
            good = V.symbol_class(V.SYMBOLS[j]) == V.symbol_class(s)
            ok += good
            if not good:
                wrong.append((s, V.SYMBOLS[j]))
        return ok / len(group), wrong
    r63, w63 = rate(MAIN63)
    r17, w17 = rate(PLAIN17)
    return dict(rate63=r63, rate17=r17, meets=bool(r63 >= THRESHOLD and r17 >= THRESHOLD), wrong63=w63, wrong17=w17)
