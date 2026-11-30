from __future__ import annotations

import os
import subprocess
import sys
import time

from . import direct as D
from . import ident as I

MAX_PAR = 4


def done(out: str) -> bool:
    if out.endswith(".pt"):
        return os.path.exists(out)
    return os.path.exists(out) and I.j_load(out).get("status") == "complete"


class Runner:
    def __init__(self, npar: int = MAX_PAR, log=print, rss_gib: float = 3.0):
        self.npar, self.log, self.rss = npar, log, rss_gib
        self.pending: list[dict] = []
        self.running: list[tuple] = []
        self.finished: list[dict] = []
        os.makedirs(os.path.join(D.WORK, "logs0"), exist_ok=True)

    def submit(self, job: dict) -> None:
        if done(job["out"]) or any(j["name"] == job["name"] for j in self.pending) or any(j["name"] == job["name"] for _, j, _ in self.running):
            return
        self.pending.append(job)

    def step(self) -> list[dict]:
        ended = []
        still = []
        for p, j, t0 in self.running:
            rc = p.poll()
            if rc is None:
                still.append((p, j, t0))
            else:
                r = dict(name=j["name"], rc=rc, seconds=time.time() - t0, out=j["out"])
                ended.append(r)
                self.finished.append(r)
                self.log("end", j["name"], rc, round(time.time() - t0), time.strftime("%H:%M:%S"))
        self.running = still
        while self.pending and len(self.running) < self.npar and D.mem_available_gib() > j_rss(self.pending[0], self.rss) + 4:
            j = self.pending.pop(0)
            lp = open(os.path.join(D.WORK, "logs0", j["name"] + ".log"), "w")
            p = subprocess.Popen([sys.executable, "-m"] + j["argv"], cwd=I.ROOT, stdout=lp, stderr=subprocess.STDOUT)
            self.running.append((p, j, time.time()))
            self.log("start", j["name"], time.strftime("%H:%M:%S"))
        return ended

    def busy(self) -> bool:
        return bool(self.pending or self.running)


def j_rss(job: dict, default: float) -> float:
    return job.get("rss_gib", default)


def run_jobs(jobs: list[dict], npar: int = MAX_PAR, log=print, rss_gib: float = 3.0) -> list[dict]:
    r = Runner(npar, log, rss_gib)
    for j in jobs:
        r.submit(j)
    while r.busy():
        r.step()
        time.sleep(3)
    return r.finished
