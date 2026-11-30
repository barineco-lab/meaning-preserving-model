from __future__ import annotations

import os
import shutil

from ..run import calib0 as C
from ..run import direct as D
from ..run import ident as I
from . import classify0 as CL
from . import judge0 as J


def curves() -> dict:
    out = {}
    names = [(k, s, "") for k, s in C.LEARNERS if k != "PC2"] + [("PC2", 1, "NC1"), ("PC2", 1, "NC2"), ("L4", 1, "NC1"), ("L4", 1, "NC2")]
    for kind, s, ctl in names:
        runs = J.runs_of(kind, s, control=ctl)
        if not runs:
            continue
        key = C.lname(kind, s) + ctl
        grid = [p["g"] for p in runs[0]["points"]]
        ent = dict(n_runs=len(runs), grid=grid, tasks={})
        for t in J.TASKS:
            def col(name):
                return [[r["points"][i]["eval"][f"{t}|L1"][name] for r in runs] for i in range(len(grid))]
            O1, O2, TM = col("O1"), col("O2"), col("train_m")
            ent["tasks"][t] = dict(O1=[CL.mean_se(x)[0] for x in O1], O2=[CL.mean_se(x)[0] for x in O2], train_m=[CL.mean_se(x)[0] for x in TM])
            if len(grid) >= 3:
                ent["tasks"][t]["still_decreasing"] = bool(CL.still_decreasing(O1[-1], O1[-3]))
        out[key] = ent
    return out


def copy_runs() -> int:
    dst = os.path.join(D.REC0, "runs")
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in sorted(os.listdir(os.path.join(D.WORK, "direct"))):
        if f.endswith(".json"):
            shutil.copy(os.path.join(D.WORK, "direct", f), os.path.join(dst, f))
            n += 1
    return n


if __name__ == "__main__":
    I.j_save(os.path.join(D.REC0, "curves.json"), curves())
    print(copy_runs())
