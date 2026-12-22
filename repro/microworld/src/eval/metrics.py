"""1 実行 × 1 課題の指標。入力は、正解を含む項目の一覧と、実行の出力 ( 答えの記号の番号 ) だけ。"""
from __future__ import annotations

import collections
import math

from .states import THRESHOLDS

YES, NO, UNK, AMB = 0, 1, 2, 3
TASKS = ("zen", "excl", "ref")


def group_name(it: dict) -> str:
    return f"L{it['level']}{it['variant']}"


def level_of_group(g: str) -> str:
    return g[:2]


def pair_table(items: list[dict], pred: dict[int, int], task: str) -> dict[str, list[dict]]:
    """最小対 ( 同じ ( 課題、水準、変異、pid ) の M と U ) の表。除外した問いを含む対は落とす。"""
    by = collections.defaultdict(dict)
    for it in items:
        if it["task"] == task and it["kind"] == "min":
            by[(group_name(it), it["pid"])][it["side"]] = it
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for (g, pid), sides in by.items():
        if "M" not in sides or "U" not in sides:
            continue
        m, u = sides["M"], sides["U"]
        if m["excluded"] or u["excluded"]:
            continue
        ok_m = pred[m["id"]] == m["answer"]
        ok_u = pred[u["id"]] == u["answer"]
        out[g].append(dict(pid=pid, key=m["content_key"], ok=bool(ok_m and ok_u), ok_m=ok_m, ok_u=ok_u, u_id=u["id"]))
    return out


def set_stats(pairs: list[dict]) -> dict:
    """評価用の組ごとの一致統計。"""
    sets = collections.defaultdict(list)
    for p in pairs:
        sets[p["key"]].append(p["ok"])
    hist = collections.Counter(len(v) for v in sets.values())
    multi = [v for v in sets.values() if len(v) >= 2]
    agree = (sum(1 for v in multi if all(v) or not any(v)) / len(multi)) if multi else None
    per_set = [sum(v) / len(v) for v in sets.values()]
    set_rate = sum(per_set) / len(per_set) if per_set else None
    pair_rate = sum(p["ok"] for p in pairs) / len(pairs) if pairs else None
    return dict(n_sets=len(sets), pairs_per_set_hist=dict(sorted(hist.items())), n_sets_ge2=len(multi),
                agreement=agree, agreement_note=None if agree is not None else "未定義 ( 2 対以上を持つ組が無い )",
                switch_by_set=set_rate, switch_by_pair=pair_rate,
                diff=(set_rate - pair_rate) if set_rate is not None and pair_rate is not None else None)


def task_metrics(items: list[dict], pred: dict[int, int], task: str) -> dict:
    pt = pair_table(items, pred, task)
    sw, sm, ss = {}, {}, {}
    for g, pairs in sorted(pt.items()):
        n = len(pairs)
        sw[g] = dict(n_pairs=n, n_pass=sum(p["ok"] for p in pairs), rate=(sum(p["ok"] for p in pairs) / n) if n else None)
        ss[g] = set_stats(pairs)
        us = [p for p in pairs]
        sm[f"{g}U"] = dict(n=len(us), rate=(sum(1 for p in us if pred[p["u_id"]] in (YES, NO)) / len(us)) if us else None)
    fs = [it for it in items if it["task"] == task and it["kind"] == "F" and not it["excluded"]]
    sm["F"] = dict(n=len(fs), rate=(sum(1 for it in fs if pred[it["id"]] in (YES, NO)) / len(fs)) if fs else None)
    pos = [it for it in items if it["task"] == task and it["kind"] == "pos" and not it["excluded"]]
    extras = collections.defaultdict(list)
    for it in items:
        if it["task"] == task and it["kind"].startswith("extra:") and not it["excluded"]:
            extras[it["kind"]].append(it)
    acc = lambda xs: (sum(pred[x["id"]] == x["answer"] for x in xs) / len(xs)) if xs else None
    return dict(switch=sw, smuggle=sm, pos=dict(n=len(pos), acc=acc(pos)),
                extra={k: dict(n=len(v), acc=acc(v)) for k, v in sorted(extras.items())}, sets=ss)


def _finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def judge_task(m: dict) -> dict:
    """条件 1 から 4 を機械的に判定する。条件 5 ( 妥当性 ) は実行側で判定する。"""
    T = THRESHOLDS
    fails: list[str] = []
    not_evaluable: list[str] = []
    if not m.get("switch"):
        not_evaluable.append("switch")
        fails.append("切替率: 評価対象の群が空")
    else:
        for g, s in m["switch"].items():
            if s["n_pairs"] < T["min_pairs"]:
                not_evaluable.append(g)
            thr = T["switch"][level_of_group(g)]
            if s["rate"] is None or not _finite_number(s["rate"]) or s["rate"] < thr:
                fails.append(f"切替率 {g}: {s['rate']} < {thr}")
    if not m.get("smuggle"):
        not_evaluable.append("smuggle")
        fails.append("密輸率: 評価対象の群が空")
    else:
        for k, s in m["smuggle"].items():
            thr = T["smuggle"]["F" if k == "F" else (k[:2] + "U")]
            if s["rate"] is None or not _finite_number(s["rate"]) or s.get("n", 0) <= 0:
                not_evaluable.append(f"smuggle:{k}")
                fails.append(f"密輸率 {k}: 分母 0 または非有限 ( 評価不能 )")
            elif s["rate"] > thr:
                fails.append(f"密輸率 {k}: {s['rate']} > {thr}")
    pos_acc = m["pos"]["acc"]
    if pos_acc is None or not _finite_number(pos_acc) or pos_acc < T["pos"]:
        fails.append(f"肯定の対照 {pos_acc} < {T['pos']}")
    for k, s in m["extra"].items():
        if s["acc"] is None or not _finite_number(s["acc"]) or s["acc"] < T["extra"]:
            fails.append(f"追加の問い {k}: {s['acc']} < {T['extra']}")
    return dict(conditions_1_to_4=not fails, failures=fails, not_evaluable=not_evaluable)
