from __future__ import annotations

import math
import os
import statistics

from ..run import ident as I
from . import run as R

TASKS = R.TASKS
Z = 1.645
T_ONE_SIDED_DF5 = 2.015
YS = ("Sb", "C", "Ck")
TARGETS = [(t, y) for t in TASKS for y in ("Sb", "C")] + [("ref", "Ck")]
ETA = 0.002
RERUN_TAG = "R"
CTRL = [(g, t) for g in (10, 11, 12) for t in (10, 11)]
MAIN = [(g, t) for g in (20, 21, 22) for t in (0, 1)]
NAME = dict(zen="全域", excl="排他", ref="参照")


def target_key(t: str, y: str) -> str:
    return f"{t}|{y}"


def comparison() -> dict:
    cmp = I.j_load(os.path.join(R.E_REC, "comparison.json"))
    key = I.j_load(os.path.join(R.REC, "comparison_key.json"))["key"]
    return dict(S=cmp["S"], C=cmp["C"], Ck=dict(ref=key))


def analytic(cmp: dict, task: str, ys: str) -> dict:
    if ys == "Sb":
        s = cmp["S"][task]["sets"]["b"]
    elif ys == "C":
        s = cmp["C"][task]
    else:
        s = cmp["Ck"][task]
    return dict(L_c=s["L_c"], O2_orig=s["O2_orig"], O3_orig=s["O3_orig"], L_h=s["L_h"])


def run_path(cond: str, gen: int, train: int, U: int, stages: int, tag: str = "") -> str:
    return os.path.join(R.WORK, "runs", f"{cond}{tag}_g{gen}_t{train}_e{ETA:g}_U{U}s{stages}.json")


def load_run(cond: str, gen: int, train: int, U: int, stages: int) -> dict | None:
    for tag in ("", RERUN_TAG):
        p = run_path(cond, gen, train, U, stages, tag)
        if os.path.exists(p):
            r = I.j_load(p)
            if r["status"] == "complete":
                r["rerun"] = bool(tag)
                return r
    return None


def load_runs(cond: str, seeds: list[tuple[int, int]], U: int, stages: int) -> list[dict | None]:
    return [load_run(cond, g, t, U, stages) for g, t in seeds]


def point(r: dict, total: int) -> dict | None:
    for p in r["points"]:
        if p["total"] == total:
            return p
    return None


def prev_total(r: dict, total: int) -> int:
    return max(p["total"] for p in r["points"] if p["total"] < total)


def values(p: dict, task: str, ys: str) -> dict:
    d = p["S"][task]["b"] if ys == "Sb" else (p["C"][task] if ys == "C" else p["C"][task]["key"])
    return dict(O1=d["O1"], O2=d["O2"], O3=d["O3"], var1=d.get("var1"), n_eff=d.get("n_eff"))


def main_total(U: int) -> int:
    return 2 * U


def pc_position(U: int, ys: str) -> int:
    return 2 * U if ys == "Sb" else 3 * U


def decision_points(r: dict, total: int) -> list[int]:
    return [total, prev_total(r, total)]


def derive_theta(pc_runs: list[dict], nc_runs: list[dict], U: int, cmp: dict) -> dict:
    out = {}
    for t, y in TARGETS:
        a = analytic(cmp, t, y)
        pos = pc_position(U, y)
        pc_o1, pc_o2, pc_o3, per_run = [], [], [], []
        for r in pc_runs:
            v, w = values(point(r, pos), t, y), values(point(r, prev_total(r, pos)), t, y)
            pc_o1.append(min(v["O1"], w["O1"]))
            pc_o2.append(max(v["O2"], w["O2"]))
            pc_o3.append(max(v["O3"], w["O3"]))
            per_run.append(dict(at=v, prev=w))
        nc = dict(O1=[], O2=[], O3=[])
        nc_vals = []
        for r in nc_runs:
            v = values(point(r, main_total(U)), t, y)
            nc_vals.append(dict(cond=r["cond"], gen=r["gen"], train=r["train"], **v))
            for k in nc:
                nc[k].append(v[k])
        lo1, hi1 = max(pc_o1), min(nc["O1"])
        th1 = min((lo1 + hi1) / 2, a["L_c"])
        lo2, hi2 = max(nc["O2"]), min(pc_o2)
        th2 = max((lo2 + hi2) / 2, a["O2_orig"])
        lo3, hi3 = max(nc["O3"]), min(pc_o3)
        th3 = max((lo3 + hi3) / 2, a["O3_orig"])
        out[target_key(t, y)] = dict(
            task=t, set=y, pc_pos=pos, nc_pos=main_total(U), analytic=a,
            theta1=th1, theta1_empty=bool(th1 <= lo1), range1=[lo1, hi1],
            theta2=th2, theta2_empty=bool(th2 >= hi2), range2=[lo2, hi2],
            theta3=th3, theta3_empty=bool(th3 >= hi3), range3=[lo3, hi3],
            pc_per_run=per_run, nc_values=nc_vals,
            pc_extremes=dict(O1_max_of_min=max(pc_o1), O1_min_of_min=min(pc_o1), O2_min_of_max=min(pc_o2), O2_max_of_max=max(pc_o2), O3_min_of_max=min(pc_o3), O3_max_of_max=max(pc_o3)),
            nc_extremes=dict(O1_min=min(nc["O1"]), O1_max=max(nc["O1"]), O2_max=max(nc["O2"]), O2_min=min(nc["O2"]), O3_max=max(nc["O3"]), O3_min=min(nc["O3"])))
    return out


def acquired(v: dict, th: dict) -> bool:
    if th.get("theta1_empty") or th.get("theta2_empty") or th.get("theta3_empty"):
        return False
    for key in ("O1", "O2", "O3"):
        if not math.isfinite(v[key]):
            return False
    for key in ("theta1", "theta2", "theta3"):
        if not math.isfinite(th[key]):
            return False
    return bool(v["O1"] < th["theta1"] and v["O2"] > th["theta2"] and v["O3"] > th["theta3"])


def pc_hold_runs(pc_runs: list[dict], th: dict, U: int) -> list[int]:
    t, y = th["task"], th["set"]
    pos = pc_position(U, y)
    bad = []
    for i, r in enumerate(pc_runs):
        a = acquired(values(point(r, pos), t, y), th)
        b = acquired(values(point(r, prev_total(r, pos)), t, y), th)
        if not a and not b:
            bad.append(i)
    return bad


def derivation_hold(pc_runs: list[dict], theta: dict, U: int) -> dict:
    out = {}
    for t, y in TARGETS:
        th = theta[target_key(t, y)]
        bad = pc_hold_runs(pc_runs, th, U)
        t1e = bool(th["theta1_empty"])
        t2e = bool(th["theta2_empty"])
        t3e = bool(th["theta3_empty"])
        out[target_key(t, y)] = dict(
            hold=bool(bad or t1e or t2e or t3e),
            pc_below_runs=bad,
            theta1_empty=t1e,
            theta2_empty=t2e,
            theta3_empty=t3e,
        )
    return out


def ys_of(task: str, y: str) -> list[str]:
    return ["C", "Ck"] if (task == "ref" and y == "C") else [y]


def holds_C(task: str, hold: dict) -> bool:
    return any(hold[target_key(task, y)]["hold"] for y in ys_of(task, "C"))


def run_flags(r: dict, theta: dict, task: str, U: int) -> dict:
    pos = main_total(U)
    pts = decision_points(r, pos)
    prem = []
    trans = []
    for tot in pts:
        p = point(r, tot)
        prem.append(acquired(values(p, task, "Sb"), theta[target_key(task, "Sb")]))
        trans.append(all(acquired(values(p, task, y), theta[target_key(task, y)]) for y in ys_of(task, "C")))
    return dict(points=pts, premise_by_point=prem, transition_by_point=trans, premise=bool(any(prem)), transition=bool(any(trans)),
                satisfied=bool(any(prem) and any(trans)), o7_flat=bool(point(r, pos)["C"][task]["O7"]["flat"]))


def m1_state(flags: list[dict]) -> dict:
    prem = [f for f in flags if f["premise"]]
    n_ok = sum(f["satisfied"] for f in flags)
    if not prem:
        state = "前提なし"
    elif n_ok == len(flags):
        state = "A"
    elif n_ok >= 1:
        state = "P"
    else:
        state = "N"
    return dict(state=state, n_premise=len(prem), n_premise_failed=len(flags) - len(prem), n_satisfied=int(n_ok))


def m0_state(flags: list[dict]) -> dict:
    if not flags:
        return dict(state="入力が空", n_satisfied=0, transitions=False, false_transition_upper=None)
    n = sum(f["transition"] for f in flags)
    state = "A" if n == len(flags) else ("P" if n >= 1 else "N")
    upper = 1 - 0.05 ** (1 / len(flags)) if n == 0 else None
    return dict(state=state, n_satisfied=int(n), transitions=bool(n >= 1), false_transition_upper=upper)


def nc_false_acquisition(nc_runs: list[dict], theta: dict, task: str, U: int) -> dict:
    th = theta[target_key(task, "Sb")]
    hits = []
    for r in nc_runs:
        pts = decision_points(r, main_total(U))
        if any(acquired(values(point(r, tot), task, "Sb"), th) for tot in pts):
            hits.append(dict(cond=r["cond"], gen=r["gen"], train=r["train"]))
    n = len(nc_runs)
    return dict(n_runs=n, n_false=len(hits), hits=hits, upper=(1 - 0.05 ** (1 / n)) if not hits else None)


def paired_difference(m1_runs: list[dict], m0_runs: list[dict], task: str, U: int) -> dict:
    d = [point(a, main_total(U))["C"][task]["O3"] - point(b, main_total(U))["C"][task]["O3"] for a, b in zip(m1_runs, m0_runs)]
    mean, sd = statistics.mean(d), statistics.stdev(d)
    return dict(differences=d, mean=mean, stdev=sd, lower_95=mean - T_ONE_SIDED_DF5 * sd / math.sqrt(len(d)))


def decide(input_judgments: list[str], per_task: dict, pending: bool) -> dict:
    if pending:
        return dict(plan_class="保留", next="理由を記録し、基準を見直す")
    if not input_judgments:
        return dict(plan_class="入力が空", next="除去が単文の獲得を損なった事実を記録し、判定を保留する")
    m0 = [k for k in input_judgments if per_task[k]["class"] == "M0 の移行"]
    if m0:
        return dict(plan_class="M0 の移行", next="該当判断を記録し、計測の診断 ( 対照の値、評価の経路 ) を行う", judgments=m0)
    a = [k for k in input_judgments if per_task[k]["class"] == "A"]
    if a:
        flat = all(per_task[k]["o7_flat_all"] for k in a)
        return dict(plan_class="A", next="段階 3 へ" if flat else "段階 2 へ ( M1 を土台にする )", judgments=a, o7_flat_all=flat)
    p = [k for k in input_judgments if per_task[k]["class"] == "P"]
    if p:
        return dict(plan_class="P", next="段階 2 へ ( M1 を土台にする )", judgments=p)
    return dict(plan_class="N", next="段階 2 へ ( M1 を土台にする )", judgments=list(input_judgments))


def judgment_class(m1: dict, m0: dict) -> str:
    if m0["transitions"]:
        return "M0 の移行"
    return m1["state"]
