from __future__ import annotations

import os
import sys
import time

from ..run import sched
from . import arms as A


def job(arm: str, plan: str, gen: int, train: int, tag: str = "") -> dict:
    rid = A.run_id(arm, plan, gen, train, tag)
    return dict(name=rid, out=os.path.join(A.WORK, "runs", rid + ".json"), rss_gib=1.6, argv=["src.r1s.run", arm, plan, str(gen), str(train)] + ([tag] if tag else []))


def jobs_for(step: str, tag: str = "") -> list[dict]:
    if step == "A2":
        return [job("MMS", "g1", *A.CALIB)]
    if step == "G1R":
        return [job("MMS", "g1r", *A.CALIB)]
    if step == "VERIFY":
        return [job("MM", "c0p", 20, 0, "v2"), job("MMS", "g1r", *A.CALIB, "v2")]
    if step == "C0PV2":
        return [job("MM", "c0p", 20, 0, "v2")]
    if step == "C0P":
        return [job("MM", "c0p", 20, 0)]
    if step == "C":
        out = []
        for g, t in A.MAIN:
            out.append(job("MMS", "c", g, t, tag))
        return out
    if step == "CMM":
        return [job("MM", "c", g, t, tag) for g, t in A.MAIN]
    raise KeyError(step)


def main(steps: list[str], tag: str = "") -> None:
    log = lambda *a: print(*a, flush=True)
    os.makedirs(os.path.join(A.WORK, "runs"), exist_ok=True)
    r = sched.Runner(log=log, rss_gib=1.6)
    for step in steps:
        for j in jobs_for(step, tag):
            r.submit(j)
    while r.busy():
        r.step()
        time.sleep(3)
    log("all done", steps, time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main(sys.argv[1].split(","), sys.argv[2] if len(sys.argv) > 2 else "")
