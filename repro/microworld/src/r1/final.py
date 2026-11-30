from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

from ..curriculum import run as R
from ..curriculum.sampler import StageSampler
from ..run import ident as I
from . import arms as A
from . import kd as KD
from . import residual as RS

PLAN1_RUNS = os.path.join(I.ROOT, "records", "s1-position-removal", "runs")
REPRO_KEYS = ("S", "C", "P", "loss", "train")


def num_diff(a, b) -> float:
    if isinstance(a, dict):
        return max([num_diff(a[k], b[k]) for k in a if k in b] + [0.0])
    if isinstance(a, bool):
        return 0.0
    if isinstance(a, (int, float)):
        return abs(a - b)
    return 0.0


def worst(a, b, path="") -> tuple[float, str]:
    if isinstance(a, dict):
        best = (0.0, "")
        for k in a:
            if k in b:
                d = worst(a[k], b[k], path + "/" + k)
                if d[0] > best[0]:
                    best = d
        return best
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(a - b), path
    return 0.0, path


def plan1_path(g: int, t: int) -> str:
    return os.path.join(PLAN1_RUNS, f"M1_g{g}_t{t}_e0.002_U7550s3.json")


def reproduction(rec: dict, points_only: list[int] | None = None) -> dict:
    ref = I.j_load(plan1_path(rec["gen"], rec["train"]))
    ref_pts = {p["total"]: p for p in ref["points"]}
    rows = []
    for p in rec["points"]:
        if points_only is not None and p["total"] not in points_only:
            continue
        r = ref_pts[p["total"]]
        sub = {k: p[k] for k in REPRO_KEYS if k in p}
        sub_r = {k: r[k] for k in REPRO_KEYS if k in r}
        d, path = worst(sub, sub_r)
        rows.append(dict(total=p["total"], max_abs_diff=d, worst=path))
    return dict(n_points=len(rows), max_abs_diff=max([r["max_abs_diff"] for r in rows] + [0.0]), rows=rows, passed=bool(all(r["max_abs_diff"] == 0.0 for r in rows)))


def load_run(rid: str) -> tuple[dict, dict]:
    rec = I.j_load(os.path.join(A.WORK, "runs", rid + ".json"))
    arrays = dict(np.load(os.path.join(A.WORK, "answers", rec["answers_file"])))
    return rec, arrays


def kd8(recs: dict, a1: dict, um: int) -> dict:
    out = dict(simple_end_hash_equal=True, fixed_hash_equal=True, mismatches=[])
    for g, t in A.MAIN:
        hs = {}
        for arm in ("M3", "MR", "MM"):
            r = recs[A.run_id(arm, "c", g, t, um)]
            hs[arm] = [p["hash_concept"] for p in r["points"] if p["total"] == 2 * A.U_STAGE][0]
            hs[arm + "_fixed"] = r["hash_fixed"]
        hs["A1"] = [p["hash_concept"] for p in a1[(g, t)]["points"] if p["total"] == 2 * A.U_STAGE][0]
        hs["A1_fixed"] = a1[(g, t)]["hash_fixed"]
        if len({hs[k] for k in ("M3", "MR", "MM", "A1")}) != 1:
            out["simple_end_hash_equal"] = False
            out["mismatches"].append((g, t, hs))
        if len({hs[k] for k in ("M3_fixed", "MR_fixed", "MM_fixed", "A1_fixed")}) != 1:
            out["fixed_hash_equal"] = False
    sm, sr = StageSampler(20001, A.U_STAGE, "normal", A.schedule("MM", um)), StageSampler(20001, A.U_STAGE, "normal", A.schedule("MR", um))
    pre = 2 * A.U_STAGE + um
    same = all(sm.batch(s)[0] == sr.batch(s)[0] for s in list(range(pre, pre + 20)) + [pre + A.U_STAGE - 1])
    first_half = all(sm.batch(s)[0] == sr.batch(s)[0] for s in (0, 5000, 15099))
    out["complex_stage_stream_equal_MM_MR"] = bool(same)
    out["first_half_stream_equal"] = bool(first_half)
    out["stage_log_monotone"] = bool(all(r["stage_log_monotone"] for r in recs.values()))
    out["passed"] = bool(out["simple_end_hash_equal"] and out["fixed_hash_equal"] and same and first_half and out["stage_log_monotone"])
    return out


def kd9(recs: dict) -> dict:
    return dict(n=len(recs), max_seconds=max(r["seconds"] for r in recs.values()), max_rss_gib=max(r["peak_rss_gib"] for r in recs.values()),
                within_time=all(r["seconds"] <= 1800 for r in recs.values()), within_memory=all(r["peak_rss_gib"] <= 8 for r in recs.values()), all_complete=all(r["status"] == "complete" for r in recs.values()))


def build(um: int) -> dict:
    sets = R.eval_sets()
    t_reg = KD.load_t()
    tau = I.j_load(os.path.join(A.REC, "tau.json"))
    cache = RS.Cache(t_reg)
    with open(os.path.join(A.WORK, "pairs.pkl"), "rb") as f:
        pairs = pickle.load(f)
    recs, arrs = {}, {}
    for arm in ("M3", "MR", "MM"):
        for g, t in A.MAIN:
            rid = A.run_id(arm, "c", g, t, um)
            recs[rid], arrs[rid] = load_run(rid)
    a1 = {(g, t): I.j_load(os.path.join(A.WORK, "runs", A.run_id("M3", "a1", g, t, um) + ".json")) for g, t in A.MAIN}
    out = dict(U_m=um, tau={t: tau[t]["tau"] for t in A.JUDGED}, reproduction={}, runs={})
    for g, t in A.MAIN:
        out["reproduction"][f"g{g}_t{t}"] = reproduction(recs[A.run_id("M3", "c", g, t, um)])
    out["KD3_passed"] = bool(all(v["passed"] for v in out["reproduction"].values()))
    out["KD8"] = kd8(recs, a1, um)
    out["KD9"] = kd9(recs)
    inputs = {"_um": um}
    rows_by_run = {}
    for rid, rec in recs.items():
        res = RS.run_points(rec, arrs[rid], cache, tau, {}, sets, pairs, tasks=A.TASKS)
        col = {t: RS.collapse(None, arrs[rid], rec, cache, sets, t) for t in A.TASKS}
        inp = RS.run_inputs(rec, res, col, tau)
        inputs[rid] = inp
        rows_by_run[rid] = dict(arm=rec["arm"], **inp)
        out["runs"][rid] = dict(arm=rec["arm"], gen=rec["gen"], train=rec["train"], answers_sha256=rec["answers_sha256"], seconds=rec["seconds"], peak_rss_gib=rec["peak_rss_gib"],
                                fit=res["fit"], points=res["points"], collapse=col, inputs=inp)
    out["states"] = {arm: RS.aggregate(rows_by_run, arm) for arm in ("MM", "MR", "M3")}
    out["effects"] = RS.effects(inputs)
    out["next"] = {arm: RS.select_next(out["states"][arm]) for arm in ("MM", "MR", "M3")}
    out["selection"] = out["next"]["MM"]
    return out


def main(argv: list[str]) -> None:
    um = int(argv[0])
    out = build(um)
    I.j_save(os.path.join(A.REC, "residual.json"), out)
    print(json.dumps(out["selection"], ensure_ascii=False), out["KD3_passed"], out["KD8"]["passed"])


if __name__ == "__main__":
    main(sys.argv[1:])
