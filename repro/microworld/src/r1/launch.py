from __future__ import annotations

import os
import sys
import time

from ..run import sched
from . import arms as A


def job(arm: str, plan: str, gen: int, train: int, u_m: int, tag: str = "") -> dict:
    rid = A.run_id(arm, plan, gen, train, u_m, tag)
    return dict(name=rid, out=os.path.join(A.WORK, "runs", rid + ".json"), rss_gib=1.6,
                argv=["src.r1.run", arm, plan, str(gen), str(train), str(u_m)] + ([tag] if tag else []))


def jobs_for(step: str, u_m: int, tag: str = "") -> list[dict]:
    if step == "A2":
        return [job("MM", "a2", *A.CALIB, u_m, tag)]
    if step == "A2R":
        return [job("MM", "a2r", *A.CALIB, u_m, tag)]
    if step == "A1":
        return [job("M3", "a1", g, t, u_m) for g, t in A.MAIN]
    if step == "C0":
        return [job("M3", "c0", 20, 0, u_m)]
    if step == "C":
        order = []
        for g, t in A.MAIN:
            order += [job("MM", "c", g, t, u_m, tag), job("MR", "c", g, t, u_m, tag)]
        return order + [job("M3", "c", g, t, u_m, tag) for g, t in A.MAIN]
    raise KeyError(step)


def main(steps: list[str], u_m: int, tag: str = "") -> None:
    log = lambda *a: print(*a, flush=True)
    os.makedirs(os.path.join(A.WORK, "runs"), exist_ok=True)
    r = sched.Runner(log=log, rss_gib=1.6)
    for step in steps:
        for j in jobs_for(step, u_m, tag):
            r.submit(j)
    while r.busy():
        r.step()
        time.sleep(3)
    log("all done", steps, time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "")
