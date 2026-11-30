"""水準の判定、対の差の分類、較正、効果の成分の検定、次の段の選択。判定の規則だけを持つ純粋な関数。"""
from __future__ import annotations

import itertools
import math

import numpy as np

Z = 1.645
ANS = ["はい", "いいえ", "わかりません", "どちらとも読めます"]
TAU_REF_DEFAULT = 0.8716
KINDS = ("fit", "n_reached", "n_ge_o")
KIND_NAME = {"fit": "中間の段に適合した", "n_reached": "層 N が τ_ref 以上に達した", "n_ge_o": "層 N が層 O 以上で層 O が低下した"}


def layer_values(pred: np.ndarray, y: np.ndarray, role: np.ndarray, marked: np.ndarray) -> dict:
    """Sm ( 参照 ) の層 N ( 役割 none )、層 O ( 後と先の行為者 ) の正答率。層 O は後と先の小さい方。"""
    ok = pred == y

    def acc(mask):
        return float(ok[mask].mean()) if mask.any() else None
    n = role == "none"
    out = dict(a_N=acc(n), a_N_marked=acc(n & marked), a_N_unmarked=acc(n & ~marked), a_later=acc(role == "later"), a_earlier=acc(role == "earlier"),
               n_N=int(n.sum()), n_later=int((role == "later").sum()), n_earlier=int((role == "earlier").sum()))
    out["a_O"] = min(out["a_later"], out["a_earlier"])
    return out


def level_of_run(a_train: float, points: dict[str, dict], tau_ref: float = TAU_REF_DEFAULT) -> dict:
    """実行ごとの水準の判定。points は 2 点 ( 直前の格子点 'prev'、段の終わり 'end' ) の layer_values。

    ( i ) 段の終わりの訓練の標本の正答率が tau_ref 未満。( ii ) 2 点の少なくとも一方で a_N が tau_ref 未満かつ a_O より低い。
    解消した実行には、段の終わりの点で観測の種類を付ける。
    """
    i = bool(a_train < tau_ref)
    ii_pts = {k: bool(v["a_N"] < tau_ref and v["a_N"] < v["a_O"]) for k, v in points.items()}
    ii = any(ii_pts.values())
    remains = bool(i and ii)
    kind = None
    if not remains:
        end = points["end"]
        if not i:
            kind = "fit"
        elif end["a_N"] >= tau_ref:
            kind = "n_reached"
        else:
            kind = "n_ge_o"
    return dict(i=i, ii=ii, ii_by_point=ii_pts, remains=remains, resolved=not remains, kind=kind)


def aggregate_levels(levels: list[dict]) -> dict:
    n_rem = sum(1 for v in levels if v["remains"])
    n_res = len(levels) - n_rem
    kinds = {k: sum(1 for v in levels if v["kind"] == k) for k in KINDS}
    if n_rem >= 4:
        state = "残る"
    elif n_res >= 4:
        state = "解消"
    else:
        state = "揺らぎ"
    return dict(state=state, n_remains=n_rem, n_resolved=n_res, kinds=kinds, n_runs=len(levels))


def sign_test(x: int, y: int) -> str:
    if x - y > Z * math.sqrt(x + y) and x + y > 0:
        return "改善"
    if y - x > Z * math.sqrt(x + y) and x + y > 0:
        return "悪化"
    return "変化 0"


def pair_class(ok_u: np.ndarray, ok_m: np.ndarray, gid: np.ndarray) -> dict:
    """組ごとの票: MMU だけが R と合う問いの数と MM だけが合う問いの数を数え、多い方がその組の票 ( 同数の組は除く )。

    x = MMU に票が入る組、y = MM に票が入る組。x − y > 1.645 sqrt(x + y) を改善、y − x > 同を悪化、他を変化 0 とする。
    """
    only_u = (ok_u & ~ok_m).astype(int)
    only_m = (ok_m & ~ok_u).astype(int)
    ug = np.unique(gid)
    cu = np.bincount(gid, weights=only_u, minlength=int(gid.max()) + 1)[ug]
    cm = np.bincount(gid, weights=only_m, minlength=int(gid.max()) + 1)[ug]
    x, y = int((cu > cm).sum()), int((cm > cu).sum())
    return dict(x=x, y=y, n_groups=int(len(ug)), cls=sign_test(x, y), stat=(x - y) / math.sqrt(x + y) if x + y else 0.0)


def question_class(ok_u: np.ndarray, ok_m: np.ndarray) -> dict:
    x, y = int((ok_u & ~ok_m).sum()), int((ok_m & ~ok_u).sum())
    return dict(x=x, y=y, n=int(len(ok_u)), cls=sign_test(x, y), stat=(x - y) / math.sqrt(x + y) if x + y else 0.0)


def calibration(ok_by_run: list[np.ndarray], gid: np.ndarray) -> dict:
    """MM どうし 6 実行の 15 組を同じ式に通した分類の分布。"""
    rows = []
    for a, b in itertools.combinations(range(len(ok_by_run)), 2):
        c = pair_class(ok_by_run[a], ok_by_run[b], gid)
        rows.append(dict(pair=(a, b), **c))
    stats = np.array([r["stat"] for r in rows])
    return dict(n_pairs=len(rows), n_significant=sum(1 for r in rows if r["cls"] != "変化 0"), n_improve=sum(1 for r in rows if r["cls"] == "改善"), n_worsen=sum(1 for r in rows if r["cls"] == "悪化"),
                n_zero=sum(1 for r in rows if r["cls"] == "変化 0"), stat_min=float(stats.min()), stat_max=float(stats.max()), stat_median=float(np.median(stats)),
                stat_abs_median=float(np.median(np.abs(stats))), stat_abs_max=float(np.abs(stats).max()), stats=[float(s) for s in stats], rows=rows)


def binom_p(k: int, n: int) -> float:
    """片側の正確な二項 P(X >= k | n, 0.5)。"""
    if n == 0:
        return 1.0
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def direction_test(n_plus: int, n_minus: int) -> dict:
    """同じ向きで異なる対だけを数える片側の符号検定。plus の向きの p 値と minus の向きの p 値。"""
    n = n_plus + n_minus
    return dict(n_plus=n_plus, n_minus=n_minus, n_diff=n, p_plus=binom_p(n_plus, n), p_minus=binom_p(n_minus, n))


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict:
    order = sorted(ps, key=lambda k: ps[k])
    m = len(order)
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alpha / (m - i)
        rej = (not stop) and ps[k] <= thr
        if not rej:
            stop = True
        out[k] = dict(p=ps[k], threshold=thr, rejected=bool(rej))
    return out


ROWS_R2 = {
    1: "中間の段を分ける段 ( 行 1 の改め )",
    2: "複合の段を分ける段 ( 学習の分布の段を分ける )",
    3: "段ごとの更新の範囲の分離 ( 段階 3 )",
    4: "判定を保留する ( 学習器が別の規則を選んだ残余。区切りを外から与えた条件 )",
    5: "R3 ( 段階 4 )",
    "5b": "判定を保留する ( 意図した規則の部分的な選択の残余 )",
    6: "候補の族を広げ、R1 の照合を同じ段としてやり直す",
}
ORDER = [1, 2, 3, 4, 5, "5b", 6]


def select_next_r2(states: dict, ref_level: dict) -> dict:
    """R1 の集約 ( 5b の優先、番号の小さい行 ) に、行 1 の分岐を加える。

    states: 判断ごとの { row: 過半の行、counts }。ref_level: 参照の水準の集約。
    """
    rows = {t: v["row"] for t, v in states.items()}
    if any(r == "5b" for r in rows.values()):
        return dict(rule="どれかの判断が 5b", selected="5b", next=ROWS_R2["5b"], per_task=rows, needs_review=True)
    got = {t: r for t, r in rows.items() if r is not None}
    if not got:
        return dict(rule="全ての判断が揺らぎ", selected=None, next="行ごとの実行数を添えて判定を保留する。次の段の選択は追加の設計判断とする", per_task=rows, needs_review=True)
    sel = min(got.values(), key=lambda r: ORDER.index(r))
    task = "ref" if got.get("ref") == sel else [t for t, r in got.items() if r == sel][0]
    if sel == 1:
        if task != "ref":
            return dict(rule="全域だけが行 1", selected=1, next="判定を保留する ( 全域だけが行 1 )", per_task=rows, needs_review=True)
        st = ref_level["state"]
        if st == "残る":
            return dict(rule="参照が行 1 で、停止点の残余が残る ( 4 実行以上 )", selected=1, next=ROWS_R2[1], per_task=rows, needs_review=False, level=ref_level)
        if st == "解消":
            return dict(rule="参照が行 1 で、停止点の残余が解消 ( 4 実行以上 )。選択表の行 1 に該当するため判定を保留する", selected=1, next="判定を保留する ( 観測の種類ごとの実行数を添える )", per_task=rows, needs_review=True, level=ref_level)
        return dict(rule="参照が行 1 で、残る、解消とも 3 実行以下の揺らぎ", selected=1, next="判定を保留する ( 揺らぎ。実行ごとの値を添える )", per_task=rows, needs_review=True, level=ref_level)
    return dict(rule="番号の小さい行", selected=sel, next=ROWS_R2[sel], per_task=rows, needs_review=sel in ("5b", 4), level=ref_level)
