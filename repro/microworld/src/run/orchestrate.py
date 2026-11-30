from __future__ import annotations

import os
import sys
import time

from . import calib0 as C
from . import direct as D
from . import ident as I
from . import sched

ORDER = [("L4", 1), ("L2", 1), ("L3", 1), ("L1a", 2), ("L1b", 2), ("L1a", 4), ("L1b", 4)]


def job(kind: str, s: int, gen: int, train: int, eta: float, gate: int, control: str = "") -> dict:
    d = C.load_decision(kind, s)
    return dict(name=f"{C.lname(kind, s)}{control}_g{gen}_t{train}_e{eta:g}_c{gate}", out=C.run_out(kind, s, gen, train, eta, gate, control),
                rss_gib=d["peak_rss_gib"] + 0.5,
                argv=["src.run.direct", "run", kind, str(s), str(gen), str(train), str(eta), str(d["imax"]), str(gate), "final" if d["final_only"] else "all", control])


class LR:
    def __init__(self, kind: str, s: int):
        self.kind, self.s = kind, s
        self.etas = list(C.ETA_GRID)
        self.ext = 0
        self.gate = 0
        self.stage = "eta"
        self.best_eta: float | None = None
        self.gates_done = False
        self.result: dict | None = None

    def want(self) -> list[dict]:
        if self.stage == "eta":
            return [job(self.kind, self.s, 100, 100, e, 0) for e in self.etas]
        if self.stage == "gate":
            return [job(self.kind, self.s, 100, 100, self.best_eta, g) for g in range(1, 6)]
        return []

    def advance(self) -> None:
        if self.stage == "eta":
            vals = {e: C.final_loss(self.kind, self.s, e, 0) for e in self.etas}
            if any(v is None for v in vals.values()):
                return
            es = sorted(vals)
            best = min(es, key=lambda e: vals[e])
            if best == es[0] and self.ext < 2:
                self.etas = [es[0] / 4, es[0] / 2] + es
                self.ext += 1
                return
            if best == es[-1] and self.ext < 2:
                self.etas = es + [es[-1] * 2, es[-1] * 4]
                self.ext += 1
                return
            self.best_eta = best
            if self.kind == "L2":
                self.stage = "gate"
            else:
                self.finish(0)
        elif self.stage == "gate":
            vals = {g: C.final_loss(self.kind, self.s, self.best_eta, g) for g in range(0, 6)}
            if any(v is None for v in vals.values()):
                return
            self.finish(min(vals, key=lambda g: vals[g]))

    def finish(self, gate: int) -> None:
        vals = {str(e): C.final_loss(self.kind, self.s, e, 0) for e in self.etas}
        self.result = dict(kind=self.kind, s=self.s, eta=self.best_eta, gate=gate, eta_values=vals, on_edge=bool(self.best_eta in (min(self.etas), max(self.etas))),
                           extensions=self.ext, gate_values={str(g): C.final_loss(self.kind, self.s, self.best_eta, g) for g in range(6)} if self.kind == "L2" else None)
        self.stage = "done"
        I.j_save(os.path.join(C.REC, "lr", f"{C.lname(self.kind, self.s)}.json"), self.result)


def main() -> None:
    log = lambda *a: print(*a, flush=True)
    R = sched.Runner(log=log)
    states = {C.lname(k, s): LR(k, s) for k, s in ORDER}
    while True:
        for st in states.values():
            st.advance()
            for j in st.want():
                R.submit(j)
        R.step()
        if not R.busy() and all(st.stage == "done" for st in states.values()):
            break
        time.sleep(3)
    log("all done", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
