"""Z4 浅い到達の上限: 学習器の入力の特徴だけを入力とする分類器の、標識がある問いの正答率。"""
from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch

from ..model.p1 import position_features
from ..world import linked as L
from . import direct as D
from . import ident as I

SETS = dict(P1=(), L4=("sub", "has", "food_a", "food_b"))


def features(items, flag_names: tuple[str, ...], mode: str) -> np.ndarray:
    rows = []
    for it in items:
        ids = torch.tensor([I.prefix_ids(it)])
        f = position_features(ids)[0].numpy()
        if flag_names:
            f = np.concatenate([f, D.item_flags(it, flag_names)[: len(f)]], axis=1)
        if mode == "pool":
            rows.append(np.concatenate([f.mean(0), f[-1]]))
        else:
            pad = np.zeros((104, f.shape[1]), dtype=np.float32)
            pad[: len(f)] = f
            rows.append(pad.reshape(-1))
    return np.array(rows, dtype=np.float32)


def run(name: str) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    torch.set_num_threads(1)
    flags = SETS[name]
    rng = random.Random(11)
    out = {}
    for task in L.TASKS:
        tr = [it for it in L.build_sets(rng, task, "", 2500, L.SPLIT_TRAIN) if it.marked][:3000]
        ev = [it for it in I.eval_items(100, task) if it.marked]
        ytr = np.array([L.ANS.index(it.ans) for it in tr])
        yev = np.array([L.ANS.index(it.ans) for it in ev])
        r = dict(n_train=len(tr), n_eval=len(ev), majority=float(np.bincount(yev).max() / len(yev)))
        for mode in ("pool", "flat"):
            xtr, xev = features(tr, flags, mode), features(ev, flags, mode)
            r[f"logreg_{mode}"] = float(LogisticRegression(max_iter=300).fit(xtr, ytr).score(xev, yev))
            r[f"mlp_{mode}"] = float(MLPClassifier((128,), max_iter=200, random_state=0).fit(xtr, ytr).score(xev, yev))
        r["upper"] = max(r[k] for k in r if k.startswith(("logreg", "mlp")))
        out[task] = r
        print(name, task, r, flush=True)
    return out


if __name__ == "__main__":
    res = run(sys.argv[1])
    I.j_save(os.path.join(D.REC0, "z4", f"{sys.argv[1]}.json"), res)
