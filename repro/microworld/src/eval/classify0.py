from __future__ import annotations

import math
import statistics

Z = 1.645
TASKS = ("zen", "excl", "ref")


def mean_se(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, se


def binom_w(p: float, n: int) -> float:
    return Z * math.sqrt(max(p * (1 - p), 0.0) / max(n, 1))


def classify(runs: list[dict], cmp: dict, task: str, hint_acc: float | None = None, n_q: int = 2000) -> dict:
    ce = [r["O1"] for r in runs]
    g = [r["O2"] for r in runs]
    mm = [r["m"] for r in runs]
    m_ce, se = mean_se(ce)
    lo, hi = m_ce - Z * se, m_ce + Z * se
    acquired = all(x > cmp["g"] for x in g) and all(x < cmp["L_c"] for x in ce)
    if acquired:
        cls = "獲得"
    elif hi <= cmp["L_h"] and lo > cmp["L_c"]:
        cls = "部分的な獲得"
    elif lo <= cmp["L_c"]:
        cls = "L_c と区別できない"
    elif lo <= cmp["L_h"] and (hint_acc is None or statistics.mean(mm) <= hint_acc + binom_w(hint_acc, n_q)):
        cls = "手掛かりの水準"
    else:
        cls = "偶然の水準"
    return dict(cls=cls, loss_mean=m_ce, loss_se=se, g_mean=statistics.mean(g), g_min=min(g), m_mean=statistics.mean(mm), n=len(runs))


def candidate(A: set[str]) -> str:
    A = set(A)
    if not A:
        return "S0 獲得せず"
    if A == {"L4"}:
        return "S4 照合の一部の手掛かり"
    if A == {"L1a"}:
        return "S1a 深さ"
    if A == {"L1b"}:
        return "S1b 幅と頭"
    if A == {"L1a", "L1b"}:
        return "S1 規模"
    if A == {"L2"}:
        return "S2 判断の形"
    if A == {"L3"}:
        return "S3 不変量の阻害"
    return "混合 ( " + "、".join(sorted(A)) + " )"


def still_decreasing(top: list[float], half: list[float]) -> bool:
    d = [a - b for a, b in zip(half, top)]
    m, se = mean_se(d)
    return m >= Z * se if se > 0 else m > 0
