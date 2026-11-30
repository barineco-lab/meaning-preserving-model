"""段 R1s の判定規則: 実行ごとの値 ( B、a_N3、a_N45 )、「残る」の四つの分岐、結論の語、MM の再利用の条件の判定。判定規則だけを持つ純粋な関数。"""
from __future__ import annotations

import numpy as np

from ..r2 import level as LV2

TAU_REF_DEFAULT = LV2.TAU_REF_DEFAULT
ALPHA, BETA, GAMMA, FLUCT = "alpha", "beta", "gamma", "fluctuation"
NEXT = {
    ALPHA: "停止して判定を保留する ( 変えたものが未実現の観測。配分の変更は別の実験設定の対象 )",
    BETA: "列を閉じて判定を保留する ( R2 と続けて同じ残余が残った観測 )",
    GAMMA: "出来事の数を段階的に増やす段 ( 出来事 4 件、5 件を順に加える )",
    FLUCT: "判定を保留する ( 過半の成立前の割れとしての揺らぎ。実行ごとの値を添える )",
}


def event_count_values(pred: np.ndarray, y: np.ndarray, role: np.ndarray, marked: np.ndarray, nev: np.ndarray) -> dict:
    """Sm ( 参照 ) の層 N の正答率を、出来事の数 ( 3、4、5 ) ごと、3 件と 4 件以上、標識あり、なしで返す。"""
    ok = pred == y
    n = role == "none"

    def acc(mask):
        return float(ok[mask].mean()) if mask.any() else None

    def cnt(mask):
        return int(mask.sum())
    out = {}
    for k in (3, 4, 5):
        m = n & (nev == k)
        out[f"N{k}"] = dict(acc=acc(m), acc_marked=acc(m & marked), acc_unmarked=acc(m & ~marked), n=cnt(m))
    m45 = n & ((nev == 4) | (nev == 5))
    out["N45"] = dict(acc=acc(m45), acc_marked=acc(m45 & marked), acc_unmarked=acc(m45 & ~marked), n=cnt(m45))
    return out


def run_values(split_acc_ref: float, a_n3: float, a_n45: float, a_o: float, tau_ref: float = TAU_REF_DEFAULT) -> dict:
    """実行ごとの分岐の入力。B: 分割点の参照の訓練の標本の正答率が閾値以上。three: a_N3 が閾値未満。n45: a_N45 が閾値未満かつ層 O より低い。"""
    return dict(B=bool(split_acc_ref >= tau_ref), a_N3_below=bool(a_n3 < tau_ref), a_N45_below_and_lower_than_O=bool(a_n45 < tau_ref and a_n45 < a_o))


def counts(values: list[dict]) -> dict:
    return dict(n_B=sum(v["B"] for v in values), n_3=sum(v["a_N3_below"] for v in values), n_45=sum(v["a_N45_below_and_lower_than_O"] for v in values), n_runs=len(values))


def branch(state: str, n_b: int, n_3: int, n_45: int) -> dict:
    """判断の状態と ( n_B、n_3、n_45 ) から分岐を返す。「残る」だけが分岐を持つ。互いに排他で、( α )、( β )、( γ )、揺らぎの順に判定する。"""
    if state != "残る":
        return dict(branch=None, state=state)
    if n_b <= 3:
        return dict(branch=ALPHA, state=state, next=NEXT[ALPHA])
    if n_3 >= 4:
        return dict(branch=BETA, state=state, next=NEXT[BETA])
    if n_3 <= 2 and n_45 >= 4:
        return dict(branch=GAMMA, state=state, next=NEXT[GAMMA])
    return dict(branch=FLUCT, state=state, next=NEXT[FLUCT])


def reuse_decision(r_a: bool | None, r_b: bool | None, r_c: bool | None) -> dict:
    """MM の再利用条件。R-a の不一致は MM を 6 実行再実行、R-b と R-c の不一致は停止して判定を保留する。None は未測定で、不成立と分ける。"""
    if r_b is False or r_c is False:
        return dict(action="停止して判定を保留する ( 不一致 )", reuse=False, rerun_MM=False, stop=True, pending=False)
    if r_a is False:
        return dict(action="MM を 6 実行再実行する", reuse=False, rerun_MM=True, stop=False, pending=False)
    if None in (r_a, r_b, r_c):
        return dict(action="未判定 ( 未測定の条件を含む )", reuse=False, rerun_MM=False, stop=False, pending=True)
    return dict(action="R2 の MM の記録を使う", reuse=True, rerun_MM=False, stop=False, pending=False)


def gate_g1(ref_acc: float, tau_ref: float = TAU_REF_DEFAULT) -> bool:
    return bool(ref_acc >= tau_ref)
