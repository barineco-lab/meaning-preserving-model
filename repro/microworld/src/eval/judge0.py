from __future__ import annotations

import glob
import json
import os

from ..run import calib0 as C
from ..run import direct as D
from ..run import ident as I
from . import classify0 as CL

TASKS = CL.TASKS
NAME = dict(zen="全域", excl="排他", ref="参照")
LEVEL3 = D.LEVEL3
Z4_SET = dict(L0="P1", L1a="P1", L1b="P1", L2="P1", L3="P1", L4="L4", PC2="PC2")


def comparators() -> dict:
    s = I.j_load(os.path.join(I.ROOT, "records", "eval_check", "summary.json"))["sets"]
    out = {}
    for t in TASKS:
        for lvl, var in (("L1", "L1"), ("L3", LEVEL3[t])):
            v = s[f"{t}|{var}"]
            cw = v.get("comparison_with_comprehensive") or v["comparison"]
            out[f"{t}|{lvl}"] = dict(g=cw["g"], L_c=cw["ce"], L_h=v["L_h"])
    return out


def b1_acc() -> dict:
    out = {}
    for t in TASKS:
        d = I.j_load(os.path.join(I.ROOT, "records", "eval_check", f"{t}.json"))[f"{t}|L1"]
        out[t] = d["readers"]["B1"]["m"]
    return out


def z4_upper(name: str) -> dict:
    p = os.path.join(D.REC0, "z4", f"{Z4_SET[name]}.json")
    return {t: r["upper"] for t, r in I.j_load(p).items()} if os.path.exists(p) else {}


def runs_of(kind: str, s: int, gens=(20, 21, 22), trains=(0, 1), control: str = "") -> list[dict]:
    lp = os.path.join(C.REC, "lr", f"{C.lname(kind, s)}.json")
    if kind != "L0" and not os.path.exists(lp):
        return []
    st = I.j_load(lp) if kind != "L0" else dict(eta=1e-3, gate=0)
    out = []
    for g in gens:
        for t in trains:
            p = C.run_out(kind, s, g, t, st["eta"], st["gate"], control)
            if os.path.exists(p):
                r = I.j_load(p)
                if r["status"] == "complete":
                    out.append(r)
    return out


def judge_learner(kind: str, s: int, runs: list[dict], cmp: dict, b1: dict, z4: dict) -> dict:
    res = {}
    for t in TASKS:
        fin = [r["points"][-1]["eval"][f"{t}|L1"] for r in runs]
        hint = max(b1[t], z4.get(t, 0.0))
        res[t] = CL.classify(fin, cmp[f"{t}|L1"], t, hint_acc=hint) if len(fin) >= 2 else dict(cls="未完了", n=len(fin))
        if runs and "level3_final" in runs[0]:
            l3 = [r["level3_final"][f"{t}|{LEVEL3[t]}"] for r in runs]
            res[t]["level3"] = CL.classify(l3, cmp[f"{t}|L3"], t, hint_acc=hint)["cls"]
        res[t]["train_m_final"] = sum(r["points"][-1]["eval"][f"{t}|L1"].get("train_m", 0) for r in runs) / max(len(runs), 1)
    return res


def judge_all(excluded_tasks: set[str] | None = None) -> dict:
    cmp, b1 = comparators(), b1_acc()
    out = dict(comparators=cmp, learners={})
    acq = {t: set() for t in TASKS}
    for kind, s in C.LEARNERS:
        runs = runs_of(kind, s)
        if not runs:
            continue
        key = C.lname(kind, s)
        out["learners"][key] = dict(n_runs=len(runs), tasks=judge_learner(kind, s, runs, cmp, b1, z4_upper(kind)))
        for t in TASKS:
            if out["learners"][key]["tasks"][t]["cls"] == "獲得" and kind != "L0":
                acq[t].add(kind)
    out["acquired"] = {t: sorted(v) for t, v in acq.items()}
    acq_keys = []
    for kind, s in C.LEARNERS:
        key = C.lname(kind, s)
        if key in out["learners"] and kind != "L0" and any(out["learners"][key]["tasks"][t]["cls"] == "獲得" for t in TASKS):
            acq_keys.append((kind, s))
    ctl = {}
    for kind, s in [("PC2", 1)] + acq_keys[:2]:
        for name in ("NC1", "NC2"):
            runs = runs_of(kind, s, control=name)
            if runs:
                ctl[f"{C.lname(kind, s)}{name}"] = dict(n_runs=len(runs), tasks=judge_learner(kind, s, runs, cmp, b1, z4_upper(kind)))
    out["controls"] = ctl
    out["control_acquisitions"] = sum(1 for v in ctl.values() for t in TASKS if v["tasks"][t]["cls"] == "獲得")
    out["control_observations"] = sum(len(TASKS) for v in ctl.values())
    out["candidates"] = {t: CL.candidate(v) for t, v in acq.items() if not excluded_tasks or t not in excluded_tasks}
    return out


if __name__ == "__main__":
    r = judge_all()
    I.j_save(os.path.join(D.REC0, "judge.json"), r)
    print(json.dumps(r["candidates"], ensure_ascii=False))
