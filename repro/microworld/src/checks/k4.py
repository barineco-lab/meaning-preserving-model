"""検査 K4 ( 更新の局所性 ) と陽性対照 P7 から P9。"""
from __future__ import annotations

import torch

from ..model.model import Model
from ..train.stages import StageTrainer, STAGE_SCOPE, scope_hashes


def k4_stage(kind: str, stage: int, data, seed: int = 0, updates: int = 5, extra_scopes: tuple[str, ...] = (), lr: float = 1e-3) -> dict:
    m = Model(kind, seed)
    before = scope_hashes(m)
    tr = StageTrainer(m, data, lr, updates, seed, extra_scopes=extra_scopes)
    for _ in range(updates):
        tr.update(tr.loss())
    after = scope_hashes(m)
    changed = {k: before[k] != after[k] for k in before}
    own = STAGE_SCOPE[stage]
    ok = changed[own] and all(not v for k, v in changed.items() if k != own)
    return dict(stage=stage, changed=changed, local=ok)


def k4_all(kind: str, co, seed: int = 0) -> dict:
    res = {f"stage{s}": k4_stage(kind, s, d, seed) for s, d in ((1, co.stage1), (2, co.stage2), (3, co.stage3))}
    mut = {}
    for name, (s, d, extra) in {"P7": (1, co.stage1, ("文法",)), "P8": (2, co.stage2, ("字義",)), "P9": (3, co.stage3, ("文法",))}.items():
        r = k4_stage(kind, s, d, seed, extra_scopes=extra)
        mut[name] = dict(detected=not r["local"], changed=r["changed"])
    return dict(stages=res, pass_=all(v["local"] for v in res.values()), positive_controls=mut)
