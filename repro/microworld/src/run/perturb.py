"""検査 K5 の摂動 ( 第 7 節 )。初期状態を作る直後に適用する。

- a_half: 判断部または汎用部と共通部分の Xavier の重み ( 線形層の重み ) を 0.5 倍
- b_double: 同 2 倍
- c_contribution: 初期の寄与の大きさの低下。種あり: ゲートの偏りの初期値を -0.5 ( b_w と b_e )。種なし: 汎用部の出力側の重み ( 注意の出力射影と FFN の第 2 層 ) を 0.5 倍
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..model.judgment import GateInit
from ..model.model import Model

PERTURBATIONS = ("a_half", "b_double", "c_contribution")
GATE_C = GateInit("K5c", -0.5, -0.5)


def _linears(module: nn.Module):
    return [m for m in module.modules() if isinstance(m, nn.Linear)]


def gate_for(kind: str, perturb: str | None, default: GateInit) -> GateInit:
    return GATE_C if (kind == "seed" and perturb == "c_contribution") else default


@torch.no_grad()
def apply(model: Model, perturb: str | None) -> dict:
    """摂動を適用し、変更した母数の数を返す。字義と文法の母数は段 1 と段 2 の範囲のため変更しない。"""
    if perturb is None:
        return dict(perturb=None, scaled_tensors=0)
    if perturb not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation {perturb!r}")
    n = 0
    if perturb in ("a_half", "b_double"):
        f = 0.5 if perturb == "a_half" else 2.0
        for mod in (model.common, model.W_G, model.W_C, model.judge):
            for lin in ([mod] if isinstance(mod, nn.Linear) else _linears(mod)):
                lin.weight.mul_(f); n += 1
    elif model.kind == "plain":
        for layer in model.judge.modules():
            for name in ("o", "ff2"):
                lin = getattr(layer, name, None)
                if isinstance(lin, nn.Linear):
                    lin.weight.mul_(0.5); n += 1
    return dict(perturb=perturb, scaled_tensors=n, gate=(GATE_C.__dict__ if (perturb == "c_contribution" and model.kind == "seed") else None))
