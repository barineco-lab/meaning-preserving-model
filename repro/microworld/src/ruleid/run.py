from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..reader import semantic as S
from ..reader.tables import get_tables
from ..run import ident as I
from . import family as FM
from . import features as F
from . import gen as GN

OUT = os.path.join(I.ROOT, "records", "rule-identifiability")
N_DOCS = 5000
FAMILIES = {"T2": dict(single=False, ext=False, binar=False), "T2m": dict(single=False, ext=True, binar=False),
            "TH": dict(single=True, ext=False, binar=True), "THm": dict(single=True, ext=True, binar=True)}
STAGES = ("plain", "simple", "complex")
NAMES = dict(zen="全域", excl="排他", ref="参照")
ANS_IDX = EV.ANS_IDX


def reader_columns(items: list, tables) -> dict[str, np.ndarray]:
    outs = []
    for it in items:
        a, tr, _ = S.read_with_trace(tables, [t.surf for t in F.toks_of(it)])
        d = dict(tr.outputs())
        d["answer"] = a
        outs.append(d)
    keys = sorted({k for d in outs for k in d})
    cols = {}
    for k in keys:
        vals = [repr(d.get(k)) for d in outs]
        u = {v: i for i, v in enumerate(sorted(set(vals)))}
        cols[k] = np.array([u[v] for v in vals])
    return cols


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    return len(pairs) == len(np.unique(a)) == len(np.unique(b))


def build_universe(task: str, evsets: dict, tables, stages: tuple[str, ...] = STAGES, extra: tuple[str, ...] = ("S", "C")) -> dict:
    items = []
    for st in stages:
        items += GN.sample_docs(st, task, 1500, 3, False)
    for kind in extra:
        if task in evsets[kind]:
            items += list(evsets[kind][task].items)
    X, names = F.feature_matrix(items)
    rc = reader_columns(items, tables)
    keep, constant, equiv, aliases, seen = [], [], {}, {}, {}
    for j in sorted(range(len(names)), key=lambda j: (names[j] != "marked", len(names[j]), names[j])):
        n = names[j]
        col = X[:, j]
        if col.min() == col.max():
            constant.append(n)
            continue
        hit = [k for k, r in rc.items() if same_partition(col, r)]
        if hit:
            equiv[n] = hit
            continue
        key = col.tobytes()
        if key in seen:
            aliases.setdefault(names[seen[key]], []).append(n)
            continue
        seen[key] = j
        keep.append(j)
    return dict(all_names=names, names=[names[j] for j in keep], n_candidates=len(names), constant=constant, reader_equivalent=equiv, aliases=aliases, reader_outputs=sorted(rc))


def eval_data(task: str, evsets: dict, names: list[str]) -> dict[str, FM.EvalData]:
    out = {}
    if task in evsets.get("M", {}):
        es = evsets["M"][task]
        X, _ = F.feature_matrix(es.items, names)
        out["Sm"] = FM.EvalData(X, es.y, es.marked.astype(int), es.w, np.ones(len(es.y), bool))
    es = evsets["S"][task]
    X, _ = F.feature_matrix(es.items, names)
    out["Sb"] = FM.EvalData(X, es.y, es.marked.astype(int), es.w, es.subset == "b", task == "excl")
    es = evsets["C"][task]
    X, _ = F.feature_matrix(es.items, names)
    out["C"] = FM.EvalData(X, es.y, es.marked.astype(int), es.w, np.ones(len(es.y), bool))
    if task == "ref":
        out["Ck"] = FM.EvalData(X, es.y, es.marked.astype(int), es.w, EV.c_key_mask(es.items))
    return out


def labels(items: list) -> tuple[np.ndarray, np.ndarray]:
    return np.array([ANS_IDX[it.ans] for it in items]), np.array([int(it.marked) for it in items])


def binarize(X: np.ndarray, thresholds: list[tuple[int, int]]) -> np.ndarray:
    return np.stack([(X[:, i] >= t) for i, t in thresholds], 1).astype(np.int16)


def scan_family(fam: dict, XA, yA, mA, XB, yB, mB, evals, names, mcol, keep_pred: bool = False):
    if fam["binar"]:
        th = [(i, t) for i in range(XA.shape[1]) if i != mcol for t in range(1, int(max(XA[:, i].max(), XB[:, i].max())) + 1)]
        fn = [f"{names[i]}>={t}" for i, t in th]
        A, B = binarize(XA, th), binarize(XB, th)
        E = {k: FM.EvalData(binarize(e.X, th), e.y, e.marked, e.w, e.mask, e.balance) for k, e in evals.items()}
        pairs = [(i, np.array([i])) for i in range(len(th))]
        return FM.scan(A, yA, mA, B, yB, mB, E, pairs, 2, fam["ext"], keep_pred), fn, True
    K = int(max(XA.max(), XB.max(), *(e.X.max() for e in evals.values()))) + 1
    n = XA.shape[1]
    skip = {mcol} if fam["ext"] else set()
    pairs = [(i, np.array([j for j in range(i, n) if j not in skip])) for i in range(n) if i not in skip]
    return FM.scan(XA, yA, mA, XB, yB, mB, evals, pairs, K, fam["ext"], keep_pred), names, False


def run_family(fam: dict, XA, yA, mA, XB, yB, mB, evals, names, mcol):
    res, fn, single = scan_family(fam, XA, yA, mA, XB, yB, mB, evals, names, mcol)
    return FM.summarize(res, fn, single, fam["ext"], list(evals))


def run_dist(label: str, dist, task: str, names: list[str], evals: dict, seed: int, paired: bool) -> dict:
    ng = N_DOCS // 2 if paired else N_DOCS
    A = GN.sample_docs(dist, task, ng, seed, paired)
    B = GN.sample_docs(dist, task, ng, seed + 1, paired)
    XA, _ = F.feature_matrix(A, names)
    XB, _ = F.feature_matrix(B, names)
    yA, mA = labels(A)
    yB, mB = labels(B)
    mcol = names.index("marked")
    return dict(label=label, paired=paired, n_docs=[len(A), len(B)], families={fk: run_family(f, XA, yA, mA, XB, yB, mB, evals, names, mcol) for fk, f in FAMILIES.items()})


def main(task: str) -> None:
    import torch
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    from ..curriculum import run as R
    evsets = R.eval_sets()
    tables = get_tables()
    uni = build_universe(task, evsets, tables)
    names = uni["names"]
    evals = eval_data(task, evsets, names)
    log = lambda *a: print(f"[{round(time.time() - t0)}s]", task, *a, flush=True)
    log("features", len(names), "of", uni["n_candidates"])
    res = dict(task=task, universe=uni, evals_n={k: [int(len(e.y)), int(e.mask.sum())] for k, e in evals.items()}, stages={}, ladder={})
    path = os.path.join(OUT, f"{task}.json")
    for si, st in enumerate(STAGES):
        for paired in (False, True):
            res["stages"][f"{st}|{'paired' if paired else 'single'}"] = run_dist(st, st, task, names, evals, 100 + 10 * si + 5 * int(paired), paired)
            log("stage", st, paired)
        I.j_save(path, res)
    for si, step in enumerate(GN.LADDERS[task]):
        for paired in (False, True):
            res["ladder"][f"{si}|{'paired' if paired else 'single'}"] = dict(step=step.name, params=step.params, **run_dist(step.name, step, task, names, evals, 1000 + 10 * si + 5 * int(paired), paired))
            log("ladder", si, step.name, paired)
        I.j_save(path, res)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
