from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time

from . import ident as I

CONTROL_SEEDS = [(g, t) for g in (10, 11, 12) for t in (10, 11)]
MAX_PAR = 4


def settings() -> dict:
    tm = I.j_load(os.path.join(I.REC, "timing.json"))
    gr = I.j_load(os.path.join(I.REC, "grammar_updates.json"))
    return dict(imax=tm["grid"]["imax"], u2=gr["chosen"], npar=min(MAX_PAR, tm["chosen_npar"]))


def run_path(name: str, g: int, t: int, eta: float) -> str:
    return os.path.join(I.WORK, "runs", f"{name}_g{g}_t{t}_e{eta:g}.json")


def pool(jobs: list[tuple], npar: int, log) -> None:
    st = settings()
    pending = [j for j in jobs if not (os.path.exists(run_path(*[j[0], j[1], j[2], j[3]])) and I.j_load(run_path(*j[:4])).get("status") == "complete")]
    running: list[tuple] = []
    while pending or running:
        running = [(p, j) for p, j in running if p.poll() is None]
        while pending and len(running) < npar:
            j = pending.pop(0)
            lp = open(os.path.join(I.WORK, "logs", f"{j[0]}_g{j[1]}_t{j[2]}_e{j[3]:g}.log"), "w")
            p = subprocess.Popen([sys.executable, "-m", "src.run.ident", "run", j[0], str(j[1]), str(j[2]), str(j[3]), str(st["imax"]), str(st["u2"])],
                                 cwd=I.ROOT, stdout=lp, stderr=subprocess.STDOUT)
            running.append((p, j))
            log("start", j, time.strftime("%H:%M:%S"))
        time.sleep(5)
    log("pool done", time.strftime("%H:%M:%S"))


def final_o1(name: str, g: int, t: int, eta: float) -> float | None:
    r = I.j_load(run_path(name, g, t, eta))
    if r.get("status") != "complete":
        return None
    last = r["points"][-1]["eval"]
    return sum(v["O1"] for k, v in last.items() if k.endswith("|L1")) / 3


def select_eta(log) -> dict:
    st = settings()
    os.makedirs(os.path.join(I.WORK, "logs"), exist_ok=True)
    I.ensure_stage12(100, 100, st["u2"])
    grid = list(I.ETA_GRID)
    done: dict[float, float | None] = {}
    for _ in range(3):
        pool([("base", 100, 100, e) for e in grid if e not in done], st["npar"], log)
        for e in grid:
            done[e] = final_o1("base", 100, 100, e)
        es = sorted(done)
        vals = {e: done[e] for e in es if done[e] is not None}
        best = min(vals, key=vals.get)
        ext = []
        extended = sum(1 for e in es if e not in I.ETA_GRID)
        if best == es[0] and extended < 4:
            ext = [es[0] / 2, es[0] / 4][:2]
        elif best == es[-1] and extended < 4:
            ext = [es[-1] * 2, es[-1] * 4][:2]
        ext = [e for e in ext if e not in done]
        if not ext:
            break
        grid = es + ext
        log("extend", ext)
    res = dict(eta=best, values={str(e): v for e, v in sorted(done.items())}, on_edge=bool(best in (min(done), max(done))))
    I.j_save(os.path.join(I.REC, "eta.json"), res)
    return res


def controls(names: list[str], eta: float, log) -> None:
    st = settings()
    for g, t in CONTROL_SEEDS:
        I.ensure_stage12(g, t, st["u2"])
    jobs = [(n, g, t, eta) for n in names for g, t in CONTROL_SEEDS]
    pool(jobs, st["npar"], log)


def main(argv: list[str]) -> None:
    log = lambda *a: print(*a, flush=True)
    os.makedirs(os.path.join(I.WORK, "logs"), exist_ok=True)
    if argv[0] == "eta":
        print(json.dumps(select_eta(log), ensure_ascii=False))
    elif argv[0] == "controls":
        controls(argv[2:], float(argv[1]), log)


if __name__ == "__main__":
    main(sys.argv[1:])
