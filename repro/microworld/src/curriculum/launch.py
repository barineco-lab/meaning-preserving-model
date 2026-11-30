from __future__ import annotations

import sys
import time

from ..run import ident as I
from ..run import sched
from . import run as R
from . import orch
from .cond import parse
from .judge import CTRL, ETA, MAIN

CALIB = (100, 100)
STAGE_RUNS = {
    "A1": [("M1", [CALIB], 2)],
    "A2": [("PC1", [CALIB], 3)],
    "B0": [("PC1", CTRL, 3), ("PC1NC1", CTRL, 2), ("PC1NC2", CTRL, 2)],
    "1b": [("M1", MAIN, 3), ("M0", MAIN, 3)],
    "E0": [("M1NC1", MAIN, 2), ("M1NC2", MAIN, 2)],
}


def jobs_for(stage: str, U: int, tag: str = "") -> list[dict]:
    return [orch.job(parse(c), g, t, ETA, U, stages, tag) for c, seeds, stages in STAGE_RUNS[stage] for g, t in seeds]


def stage12_jobs() -> list[dict]:
    out = []
    for stage in STAGE_RUNS:
        for c, seeds, _ in STAGE_RUNS[stage]:
            cond = parse(c)
            n = R.GRAMMAR_UPDATES[cond.position]
            for g, t in seeds:
                out.append(dict(name=f"stage12_{cond.position}_g{g}_t{t}", out=I.stage12_path(g, t, n, cond.position), rss_gib=1.0,
                                argv=["src.run.ident", "stage12", str(g), str(t), str(n), cond.position]))
    return out


def main(stage: str, U: int, tag: str = "") -> None:
    log = lambda *a: print(*a, flush=True)
    r = sched.Runner(log=log, rss_gib=1.6)
    for j in stage12_jobs():
        r.submit(j)
    while r.busy():
        r.step()
        time.sleep(3)
    for name in stage.split(","):
        for j in jobs_for(name, U, tag):
            r.submit(j)
    while r.busy():
        r.step()
        time.sleep(3)
    log("all done", stage, time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "")
