from __future__ import annotations

import json
import os
import pickle

import numpy as np

from ..curriculum import run as R
from ..run import ident as I
from . import arms as A
from . import cands as CD
from . import match as MT

ROWS = {1: "判定を保留する ( 学習の経路の残余 )", 2: "R2 の述定を局所性の単位にする構造 ( 段階 2 )", 3: "R2 の段ごとの更新の範囲の分離 ( 段階 3 )", 4: "判定を保留する ( 学習器が別の規則を選んだ残余 )",
        5: "R3 ( 段階 4 )", "5b": "判定を保留する ( 意図した規則の部分的な選択の残余 )", 6: "候補の族を広げ、R1 の照合を同じ段としてやり直す"}
ORDER = [1, 2, 3, 4, 5, "5b", 6]
KIND_OF = {"plain_end": "plain_end", "simple_end": "simple_end", "complex_end": "complex_end"}


def kind_of(arm: str, name: str) -> str:
    if name in KIND_OF:
        return KIND_OF[name]
    suffix = "mid" if arm in ("MM", "MMU") else "simple"
    return ("pre:" if name == "pre_complex" else "c200:") + suffix


def local_indices(task: str, sets: dict) -> np.ndarray:
    parts = []
    es = sets["S"][task]
    parts.append(np.where(es.subset == "b")[0])
    if task in sets["M"]:
        parts.append(np.arange(len(sets["M"][task].y)))
    parts.append(np.arange(len(sets["C"][task].y)))
    return np.concatenate(parts)


def universe_lp(uni: CD.Universe, local: np.ndarray, arrays, total: int, task: str) -> np.ndarray:
    lp = np.zeros((uni.n, 4))
    for s, key in enumerate(CD.SETS):
        sel = np.where(uni.set_of == s)[0]
        if len(sel) == 0:
            continue
        kind = {"Sb": "S", "Sm": "M", "C": "C"}[key]
        lp[sel] = arrays[f"{total}|{kind}|{task}"][local[sel]]
    return lp


def cls_label(c: MT.Cls) -> str:
    if c.has_R:
        return "R"
    ms = sorted(c.members)
    pri = [m for m in ms if m.startswith(("const:", "marker:", "R_m"))]
    base = pri[0] if pri else ms[0]
    return base if len(ms) == 1 else f"{base} ( 他 {len(ms) - 1} 件 )"


class Cache:
    def __init__(self, t_reg: dict):
        self.t_reg = t_reg
        self.tasks: dict = {}
        self.classes: dict = {}

    def task(self, task: str) -> dict:
        if task not in self.tasks:
            self.tasks[task] = CD.load_task(task)
        return self.tasks[task]

    def part_classes(self, task: str, kind: str, pname: str):
        key = (task, kind, pname)
        if key not in self.classes:
            d = self.task(task)
            parts = CD.part_index(d["uni"], kind, task)
            idx = parts[pname]
            part = CD.make_part(d["uni"], pname, idx)
            cv = CD.candidate_vectors(d["uni"], d["rules"], d["fixed"], kind, idx)
            t = self.t_reg[task][f"{kind}|{pname}"]["t"]
            self.classes[key] = (part, MT.make_classes(part, cv, cv["R"], t), idx)
        return self.classes[key]


def fit_state(a: float, tau: float, cf_upper: float) -> str:
    if a >= tau:
        return "適合"
    if a > cf_upper:
        return "部分的な適合"
    return "不適合"


def part_record(part: MT.Part, classes: list, res: dict, merges: list) -> dict:
    labels = [cls_label(c) for c in classes]
    r_cls = res["R_class"]
    return dict(q=res["q"], G=res["G"], kappa=res["kappa"], kappa0_plus_w=res["kappa0_plus_w"], low_confidence=res["low_confidence"],
                best_class=labels[res["best_class"]], best_m=res["best_m"], m_R=(res["m"][r_cls] if r_cls is not None else None), result=res["result"],
                K=[labels[i] for i in res["K"]], soft_K=[res["soft"][i] for i in res["K"]], memory_gap=res["memory_gap"],
                R_like_rules=[m for m in (classes[r_cls].members if r_cls is not None else []) if m != "R"][:40], merges=merges, outside=res["outside"])


def run_points(rec: dict, arrays, cache: Cache, tau: dict, kcf: dict, sets: dict, include_pairs: dict | None, tasks: tuple[str, ...] = A.TASKS) -> dict:
    arm = rec["arm"]
    names = {n: t for n, t in A.save_totals(arm, rec["U_m"]).items()}
    pts = {p["total"]: p for p in rec["points"]}
    out: dict = {"fit": {}, "points": {}}
    for pt in rec["points"]:
        for k, v in pt.get("adapt", {}).items():
            out["fit"].setdefault(k, {})[str(pt["total"])] = v
    for nm in A.SAVE_NAMES:
        total = names[nm]
        pt = pts[total]
        kind = kind_of(arm, nm)
        cell = {}
        for task in tasks:
            d = cache.task(task)
            uni = d["uni"]
            local = local_indices(task, sets)
            lp = universe_lp(uni, local, arrays, total, task)
            p = MT.normalise(lp)
            a = pt["adapt"].get(f"{pt['stage_name']}|{task}", {}).get("acc")
            tcell = {}
            for pname in ("in", "out", "Sb", "Sm", "C", "Ck"):
                parts = CD.part_index(uni, kind, task)
                if len(parts[pname]) == 0:
                    continue
                part, classes, idx = cache.part_classes(task, kind, pname)
                res = MT.judge(part, classes, p[idx], a)
                merges = [dict(n_members=m["n_members"], diff_groups=m["diff_groups_to_representative"], members=m["from_members"]) for c in classes for m in c.merged]
                tcell[pname] = part_record(part, classes, res, merges)
            cell[task] = tcell
            if include_pairs is not None and task in include_pairs:
                cell[task]["pairs"] = pair_stats(arrays[f"{total}|pair|{task}"], include_pairs[task])
        out["points"][nm] = dict(total=total, stage=pt["stage_name"], kind=kind, tasks=cell)
    return out


def pair_block(rb: np.ndarray, re_: np.ndarray, lb: np.ndarray, le: np.ndarray) -> dict:
    N = len(rb)
    ok_b = lb == rb
    n1 = int(ok_b.sum())
    base_bad = N - n1
    if N < 20:
        return dict(status="基底が不足", n_bases=N)
    if n1 < 20:
        return dict(status="基底で局在不能", n_bases=N, n1=n1, p_base=base_bad / N)
    edit_bad = int((le[ok_b] != re_[ok_b]).sum())
    p_edit, p_base = edit_bad / n1, base_bad / N
    ph = (edit_bad + base_bad) / (n1 + N)
    z = (p_edit - p_base) / np.sqrt(ph * (1 - ph) * (1 / n1 + 1 / N)) if 0 < ph < 1 else 0.0
    change = ok_b & (rb != re_)
    follow = dict(n=int(change.sum()), rate=float((le[change] == re_[change]).mean()) if change.any() else None)
    return dict(status="判定", n_bases=N, n1=n1, p_edit=p_edit, p_base=p_base, z=float(z), deviant=bool(z > MT.Z), follow=follow)


def pair_stats(lp: np.ndarray, pairs: dict) -> dict:
    """群ごとの統計に、基底の役割で層別した統計と、R の変化への追随率を加える。"""
    pred = lp.argmax(1)
    out = {}
    for gname, info in pairs["groups"].items():
        rows = [p for p in pairs["pairs"] if p["group"] == gname]
        N = len(rows)
        if not info["usable"]:
            out[gname] = dict(status="対作成不能", n_bases=N)
            continue
        rb = np.array([MT.ANS.index(p["ans_b"]) for p in rows])
        re_ = np.array([MT.ANS.index(p["ans_e"]) for p in rows])
        lb = pred[[p["base"] for p in rows]]
        le = pred[[p["edited"] for p in rows]]
        blk = pair_block(rb, re_, lb, le)
        if blk["status"] == "判定":
            blk["parts"] = info["parts"]
        roles = np.array([p.get("base_role", "") for p in rows])
        if roles[0] != "":
            blk["by_base_role"] = {r: pair_block(rb[roles == r], re_[roles == r], lb[roles == r], le[roles == r]) for r in sorted(set(roles))}
        out[gname] = blk
    out["deviant_parts"] = sorted({p for g, v in out.items() if isinstance(v, dict) and v.get("deviant") for p in v["parts"]})
    out["deviant_parts_by_role"] = sorted({p for g, v in out.items() if isinstance(v, dict) and v.get("status") == "判定" for r, x in v.get("by_base_role", {}).items() if x.get("deviant") for p in v["parts"]})
    return out


def collapse(rec_cells: dict, arrays, rec: dict, cache: Cache, sets: dict, task: str) -> dict:
    arm = rec["arm"]
    names = A.save_totals(arm, rec["U_m"])
    d = cache.task(task)
    uni = d["uni"]
    local = local_indices(task, sets)
    pre = MT.normalise(universe_lp(uni, local, arrays, names["pre_complex"], task)).argmax(1)
    end = MT.normalise(universe_lp(uni, local, arrays, names["complex_end"], task)).argmax(1)
    out = {}
    regions = dict(Sb=uni.idx("Sb"))
    if task in ("zen", "ref"):
        regions["Sm"] = uni.idx("Sm")
        regions["cont"] = np.concatenate([regions["Sb"], regions["Sm"]]) if arm in ("MM", "MMU") else regions["Sb"]
    else:
        regions["cont"] = regions["Sb"]
    for nm, idx in regions.items():
        if len(idx) == 0:
            continue
        part = CD.make_part(uni, nm, idx)
        before, after = pre[idx] == uni.y[idx], end[idx] == uni.y[idx]
        x, y, col = MT.sign_count(part, before, after)
        out[nm] = dict(x=x, y=y, collapse=col, R_agree_pre=float((part.w * before).sum() / part.w.sum()), R_agree_end=float((part.w * after).sum() / part.w.sum()))
    return out


def decide_row(a: bool, b: bool, col: bool, result: str, gap: bool) -> int | str:
    if not a:
        return 1
    if not b:
        return 2
    if col:
        return 3
    if result == "浅い候補":
        return 4
    if result == "R 一致" and not gap:
        return 5
    if result == "併存" or (result == "R 一致" and gap):
        return "5b"
    return 6


def run_inputs(rec: dict, res: dict, col: dict, tau: dict) -> dict:
    arm = rec["arm"]
    out = {}
    for task in A.JUDGED:
        t = tau[task]
        pre_stage = {"MM": "mid", "MMU": "mid", "MR": "simple", "M3": "simple"}[arm]
        fa = res["fit"][f"{pre_stage}|{task}"]
        pre_total = A.save_totals(arm, rec["U_m"])["pre_complex"]
        a_acc = fa[str(pre_total)]["acc"]
        fb = res["fit"][f"complex|{task}"]
        b_acc = fb[str(A.save_totals(arm, rec["U_m"])["complex_end"])]["acc"]
        cf = t["references"]["upper"]
        sa, sb = fit_state(a_acc, t["tau"], cf), fit_state(b_acc, t["tau"], cf)
        d = res["points"]["complex_end"]["tasks"][task]["C"]
        gap = bool(d["memory_gap"] and d["memory_gap"]["present"])
        c = col[task]["cont"]["collapse"]
        row = decide_row(sa == "適合", sb == "適合", c, d["result"], gap)
        out[task] = dict(a=dict(acc=a_acc, state=sa), b=dict(acc=b_acc, state=sb), c=dict(collapse=c, detail=col[task]), d=dict(result=d["result"], K=d["K"], memory_gap=gap, outside_n=d["outside"].get("n")), row=row)
    return out


def aggregate(rows_by_run: dict, arm: str) -> dict:
    out = {}
    for task in A.JUDGED:
        rs = [v[task]["row"] for k, v in rows_by_run.items() if v["arm"] == arm]
        counts = {str(r): rs.count(r) for r in ORDER}
        major = [r for r in ORDER if rs.count(r) >= 4]
        out[task] = dict(counts=counts, row=major[0] if major else None, fluctuation=not major, n_runs=len(rs))
    return out


def select_next(states: dict) -> dict:
    rows = {t: v["row"] for t, v in states.items()}
    if any(r == "5b" for r in rows.values()):
        return dict(rule="どれかの判断が 5b", selected="5b", next=ROWS["5b"], per_task=rows)
    got = [r for r in rows.values() if r is not None]
    if not got:
        return dict(rule="全ての判断が揺らぎ", selected=None, next="行ごとの実行数を添えて判定を保留する。次の段の選択は追加の設計判断とする", per_task=rows)
    sel = min(got, key=lambda r: ORDER.index(r))
    return dict(rule="番号の小さい行", selected=sel, next=ROWS[sel], per_task=rows)


def effects(inputs: dict) -> dict:
    out = {}
    for task in A.JUDGED:
        comp = {}
        for nm, fn in (("b_fit", lambda x: x["b"]["state"] == "適合"), ("keep_Sb", lambda x: not x["c"]["detail"]["Sb"]["collapse"]),
                       ("after_C", lambda x: x["row"] == 5)):
            mm_t = mr_t = 0
            n_pairs = 0
            for g, t in A.MAIN:
                mm = inputs[A.run_id("MM", "c", g, t, inputs["_um"])][task]
                mr = inputs[A.run_id("MR", "c", g, t, inputs["_um"])][task]
                a, b = fn(mm), fn(mr)
                n_pairs += 1
                mm_t += int(a and not b)
                mr_t += int(b and not a)
            comp[nm] = dict(MM_true_MR_false=mm_t, MR_true_MM_false=mr_t, n_pairs=n_pairs, effect=bool(max(mm_t, mr_t) >= 5), direction=("MM" if mm_t >= 5 else ("MR" if mr_t >= 5 else None)))
        out[task] = comp
    return out
