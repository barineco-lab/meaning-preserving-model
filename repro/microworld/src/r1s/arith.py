"""結び付け段の規則の同定の算術 ( 工程 A0 の最初 )。学習なし。

条件 ( a1 ): 整合規則の全てが、Sm の結び付け段の範囲の部分で R との不一致 0.01 以下。
条件 ( b1 ): 整合規則の全てが、C で R との不一致 0.05 以上。
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np

from ..curriculum import learn as LN
from ..curriculum import run as R
from ..r1 import cands as CD
from ..ruleid import family as FM
from ..ruleid import features as F
from ..ruleid import run as RN
from ..run import ident as I
from . import arms as A

SEEDS = (130, 150, 170)
TOL_A1 = 0.01
TOL_B1 = 0.05
# 全域の別の出来事の数の候補。最大数の昇順で、最大数が同じなら狭い範囲を先にする。
ZEN_OPTIONS = [dict(label="別の出来事 1 件", dist_min=1, dist_max=1), dict(label="別の出来事 2 件", dist_min=2, dist_max=2),
               dict(label="別の出来事 1 から 2 件", dist_min=1, dist_max=2), dict(label="別の出来事 3 件", dist_min=3, dist_max=3)]


def sample_docs(task: str, opt: dict | None, n: int, seed: int) -> list:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if task == "zen":
            g = LN.zen_range_group(rng, (2,), opt["dist_max"], "bind", dist_min=opt["dist_min"])
        else:
            g = LN.ref_range_group(rng, 3, "bind", n_min=3)
        q = LN.pick_question(rng, g)
        out.append(g.item(q, rng.random() < 0.5))
    return out


def eval_sets_for(task: str, names: list[str], nev_in: set[int]) -> dict:
    sets = R.eval_sets()
    ev = RN.eval_data(task, sets, names)
    es = sets["M"][task]
    nev = np.array([CD._nev(task, it) for it in es.items])
    sm = ev["Sm"]
    ev["Sm_bind"] = FM.EvalData(sm.X, sm.y, sm.marked, sm.w, np.isin(nev, list(nev_in)))
    return ev


def one_trial(task: str, opt: dict | None, seed: int, names: list[str], ev: dict) -> dict:
    A_ = sample_docs(task, opt, RN.N_DOCS, seed)
    B_ = sample_docs(task, opt, RN.N_DOCS, seed + 1)
    XA, _ = F.feature_matrix(A_, names)
    XB, _ = F.feature_matrix(B_, names)
    yA, mA = RN.labels(A_)
    yB, mB = RN.labels(B_)
    mcol = names.index("marked")
    fams = {fk: RN.run_family(f, XA, yA, mA, XB, yB, mB, ev, names, mcol) for fk, f in RN.FAMILIES.items()}
    n = sum(v["n_consistent"] for v in fams.values())

    def rng_of(e: str):
        lo = [v["evals"][e]["mismatch"][0] for v in fams.values() if v["evals"].get(e)]
        hi = [v["evals"][e]["mismatch"][1] for v in fams.values() if v["evals"].get(e)]
        return (min(lo), max(hi)) if lo else (None, None)
    out = dict(seed=seed, n_rules=n, per_family={k: v["n_consistent"] for k, v in fams.items()})
    for e in ("Sm_bind", "Sm", "Sb", "C"):
        lo, hi = rng_of(e)
        out[e] = dict(mismatch_min=lo, mismatch_max=hi)
    out["a1"] = bool(n > 0 and out["Sm_bind"]["mismatch_max"] <= TOL_A1)
    out["b1"] = bool(n > 0 and out["C"]["mismatch_min"] >= TOL_B1)
    return out


def run_task(task: str, log=print) -> dict:
    names = CD.load_task(task)["feature_names"]
    opts = ZEN_OPTIONS if task == "zen" else [dict(label="出来事 3 件", dist_min=None, dist_max=None)]
    out = dict(task=task, n_features=len(names), options=[])
    ev = None
    for opt in opts:
        nev_in = {A.BIND_NEV[task]} if task == "ref" else ({opt["dist_max"]} if opt["dist_min"] == opt["dist_max"] else set(range(opt["dist_min"], opt["dist_max"] + 1)))
        ev = eval_sets_for(task, names, nev_in)
        trials = []
        for seed in SEEDS:
            t0 = time.time()
            trials.append(one_trial(task, opt, seed, names, ev))
            log(task, opt["label"], seed, "rules", trials[-1]["n_rules"], "a1", trials[-1]["a1"], "b1", trials[-1]["b1"], round(time.time() - t0), "s", flush=True)
        ok = all(t["a1"] and t["b1"] for t in trials)
        out["options"].append(dict(label=opt["label"], dist_min=opt["dist_min"], dist_max=opt["dist_max"], trials=trials, passed=ok,
                                   n_rules_by_seed=[t["n_rules"] for t in trials], consistent_counts_equal=bool(len({t["n_rules"] for t in trials}) == 1)))
        if task == "zen" and ok and "selected" not in out:
            out["selected"] = dict(label=opt["label"], dist_min=opt["dist_min"], dist_max=opt["dist_max"])
        if task == "ref":
            out["selected"] = dict(label=opt["label"]) if ok else None
    out["passed"] = bool(out.get("selected"))
    return out


def main(task: str) -> None:
    import torch
    torch.set_num_threads(1)
    os.makedirs(A.REC, exist_ok=True)
    res = run_task(task)
    I.j_save(os.path.join(A.REC, f"arithmetic_{task}.json"), res)
    print(task, "passed", res["passed"], res.get("selected"))


if __name__ == "__main__":
    main(sys.argv[1])
