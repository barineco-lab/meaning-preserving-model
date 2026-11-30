from __future__ import annotations

import os
import random

import numpy as np

from ..reader import flags as FL
from ..reader.tables import get_tables
from ..run import direct as D
from ..run import ident as I
from ..world import linked as L
from ..world import vocab as V
from . import readers as RD

LISTED = dict(zen=("sub",), excl=("has",), ref=("food",))
L4_FLAGS = dict(zen=("sub",), excl=("has",), ref=("food_a", "food_b"))


def bag_features(items, task: str, tables) -> np.ndarray:
    names = L4_FLAGS[task]
    rows = []
    for it in items:
        toks = D.prefix_toks(it)
        F = FL.select(FL.flag_matrix(tables, toks), names)
        ids = [V.ID[t] for t in toks]
        bag = np.zeros(V.N_SYM)
        for k, t in enumerate(ids):
            if F[k + 1].sum() > 0:
                bag[t] += 1
        rows.append(np.concatenate([RD.b0_vars(it), F.sum(0) > 0, bag]))
    return np.array(rows, dtype=float)


def run(task: str, n_fit_groups: int = 2500, n_eval: int | None = None) -> dict:
    from sklearn.linear_model import LogisticRegression
    tables = get_tables()
    rng = random.Random(23)
    fit_items = [x for x in L.build_sets(rng, task, "", n_fit_groups, L.SPLIT_TRAIN)]
    ev_items = I.eval_items(100, task)[:n_eval]
    fit, ev = RD.featurize(fit_items, tables), RD.featurize(ev_items, tables)
    res = RD.evaluate_lookup(fit, ev, None)
    listed = set(LISTED[task])
    reader_m = max(r["m"] for k, r in res.items() if k.startswith("S:") and set(r["sub"]) <= listed and set(r["sub"]))
    fm = np.array([x.marked for x in fit_items])
    em = np.array([x.marked for x in ev_items])
    Xf, Xe = bag_features([x for x, m in zip(fit_items, fm) if m], task, tables), bag_features([x for x, m in zip(ev_items, em) if m], task, tables)
    yf = np.array([L.ANS.index(x.ans) for x, m in zip(fit_items, fm) if m])
    ye = np.array([L.ANS.index(x.ans) for x, m in zip(ev_items, em) if m])
    clf = LogisticRegression(max_iter=500).fit(Xf, yf)
    acc = float(clf.score(Xe, ye))
    tol = RD.wbin(reader_m, len(ye))
    return dict(task=task, classifier_acc=acc, listed_reader_acc=float(reader_m), tolerance=float(tol), n_eval=int(len(ye)), ok=bool(acc <= reader_m + tol))


if __name__ == "__main__":
    import json
    out = {t: run(t) for t in L.TASKS}
    I.j_save(os.path.join(D.REC0, "k20b.json"), out)
    print(json.dumps(out, ensure_ascii=False))
