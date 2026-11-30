from __future__ import annotations

import os
import sys
import time

from . import calib0 as C
from . import direct as D
from . import ident as I
from . import prereg as P
from . import sched
from . import seal as SL
from .orchestrate import job

SEEDS = [(g, t) for g in (20, 21, 22) for t in (0, 1)]
PRIORITY = [("L0", 1), ("L4", 1), ("L3", 1), ("L1a", 2), ("L1b", 2), ("L2", 1), ("L1a", 4), ("L1b", 4)]


def params(kind: str, s: int) -> tuple[float, int]:
    if kind == "L0":
        return 1e-3, 0
    r = I.j_load(os.path.join(C.REC, "lr", f"{C.lname(kind, s)}.json"))
    return r["eta"], r["gate"]


def stage_jobs() -> list[dict]:
    return [dict(name=f"stage12_g{g}_t{t}", out=I.stage12_path(g, t, D.U2), argv=["src.run.ident", "stage12", str(g), str(t), str(D.U2)], rss_gib=1.0) for g, t in SEEDS]


def b0_jobs(kind: str, s: int) -> list[dict]:
    eta, gate = params(kind, s)
    return [job(kind, s, g, t, eta, gate) for g, t in SEEDS]


def c0_jobs(kind: str, s: int, control: str) -> list[dict]:
    eta, gate = params(kind, s)
    return [job(kind, s, g, t, eta, gate, control) for g, t in SEEDS]


def usable(kind: str, s: int) -> bool:
    d = I.j_load(os.path.join(C.REC, "timing.json"))["learners"][C.lname(kind, s)]
    return d["status"] == "ok"


def main(order: list[str]) -> None:
    log = lambda *a: print(*a, flush=True)
    SL.verify_seal(P.SEAL_DIR)
    R = sched.Runner(log=log)
    for j in stage_jobs():
        R.submit(j)
    for token in order:
        if token.endswith(("NC1", "NC2")):
            name, ctl = token[:-3], token[-3:]
            kind, s = (name[:3], int(name[3:])) if name.startswith(("L1a", "L1b")) else (name, 1)
            for j in c0_jobs(kind, s, ctl):
                R.submit(j)
        else:
            kind, s = token[:3] if token.startswith(("L1a", "L1b")) else token, int(token[3:]) if token.startswith(("L1a", "L1b")) else 1
            if token.startswith("L0"):
                kind, s = "L0", 1
            if usable(kind, s):
                for j in b0_jobs(kind, s):
                    R.submit(j)
    while R.busy():
        R.step()
        time.sleep(3)
    log("all done", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main(sys.argv[1:])
