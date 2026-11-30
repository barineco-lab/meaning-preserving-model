from __future__ import annotations

import json
import os

from . import onset as ON
from ..run import ident as I

TASKS = ON.TASKS
CTRL = ("P1", "N1", "N2", "N3", "W1", "P1_c2")


def comparators() -> dict:
    s = I.j_load(os.path.join(I.ROOT, "records", "eval_check", "summary.json"))["sets"]
    out = {}
    for t in TASKS:
        v = s[f"{t}|L1"]
        cw = v.get("comparison_with_comprehensive") or v["comparison"]
        c = v["comparison"]
        out[t] = dict(L_c=min(c["ce"], cw["ce"]), g_reader=max(c["g"], cw["g"]), L_h=v.get("L_h"))
    return out


def load_control(name: str, eta: float) -> list[dict]:
    return ON.load_runs(os.path.join(I.WORK, "runs", f"{name}_g*_t*_e{eta:g}.json"))


def n3_best(runs: list[dict]) -> dict:
    out = {t: {} for t in TASKS}
    for t in TASKS:
        for g in ON.common_grid(runs):
            out[t][str(g)] = max(next(p for p in r["points"] if p["g"] == g)["eval"][f"{t}|L1"]["O2"] for r in runs)
    return out


def analyze(eta: float) -> dict:
    comp = comparators()
    runs = {n: load_control(n, eta) for n in CTRL}
    res = dict(eta=eta, comparators=comp, n_runs={n: len(r) for n, r in runs.items()}, status={n: [x["status"] for x in r] for n, r in runs.items()})
    n3 = n3_best(runs["N3"]) if len(runs["N3"]) >= 1 else None
    res["conditions"] = {n: ON.analyze_condition(r, comp, n3) for n, r in runs.items() if len(r) >= 1}
    check = {}
    p1 = res["conditions"].get("P1")
    if p1:
        for t in TASKS:
            e = p1["tasks"][t]
            sig = ON.spread(e["per_run_onset_index"])
            c2 = res["conditions"].get("P1_c2")
            sh = ON.shift(e["onset_index"], c2["tasks"][t]["onset_index"]) if c2 else None
            check[t] = dict(P1_onset=e["onset"], P1_sigma=sig, P1_c2_shift=sh, sigma_ok=bool(sig is not None and sig <= 1),
                            shift_ok=bool(sh is not None and sig is not None and sh >= 4 - sig), O7_P1=(e.get("O7") or {}).get("cls"),
                            budget_ok=bool(e["onset"] is not None))
    for name in ("N1", "N2"):
        c = res["conditions"].get(name)
        if c:
            for t in TASKS:
                check.setdefault(t, {})[f"{name}_no_onset"] = c["tasks"][t]["onset"] is None
    w1 = res["conditions"].get("W1")
    if w1:
        for t in TASKS:
            e = w1["tasks"][t]
            check.setdefault(t, {})["W1_O7"] = (e.get("O7") or {}).get("cls")
            check[t]["W1_onset"] = e["onset"]
    for t in TASKS:
        c = check.get(t, {})
        c["adopted"] = bool(c.get("N1_no_onset") and c.get("N2_no_onset") and c.get("budget_ok"))
    res["rule_verification"] = check
    long_runs = ON.load_runs(os.path.join(I.WORK, "runs", "P1_long19_*.json"))
    long_runs = [r for r in long_runs if r["status"] == "complete"]
    if long_runs:
        res["diagnostic_P1_long"] = ON.analyze_condition(long_runs, comp, n3)
    alt = {t: dict(c) for t, c in comp.items()}
    alt["ref"] = dict(L_c=0.4501, g_reader=0.483, L_h=comp["ref"]["L_h"])
    res["sensitivity_ref_marked_only"] = dict(comparator=alt["ref"], conditions={n: dict(ref=ON.analyze_condition(r, alt, n3)["tasks"]["ref"]) for n, r in runs.items() if len(r) >= 1})
    return res


def main(eta: float) -> None:
    r = analyze(eta)
    I.j_save(os.path.join(I.REC, "identification.json"), r)
    print(json.dumps(r["rule_verification"], ensure_ascii=False))


if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]))
