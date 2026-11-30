from __future__ import annotations

import glob
import json
import os
import sys
import time

import torch

from . import direct as D
from . import ident as I
from . import sched

LEARNERS = [("L0", 1), ("L1a", 2), ("L1a", 4), ("L1b", 2), ("L1b", 4), ("L2", 1), ("L3", 1), ("L4", 1)]
CALIB_LEARNERS = [x for x in LEARNERS if x[0] != "L0"]
ETA_GRID = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3]
U_MIN_FLOOR = 5000
T_LIMIT = 1800.0
REC = D.REC0


def lname(kind: str, s: int) -> str:
    return f"{kind}{s}" if kind in ("L1a", "L1b") else kind


def run_out(kind: str, s: int, gen: int, train: int, eta: float, gate: int = 0, control: str = "") -> str:
    return os.path.join(D.WORK, "direct", f"{lname(kind, s)}{control}_g{gen}_t{train}_e{eta:g}_c{gate}.json")


def decide(kind: str, s: int, u_min: int = U_MIN_FLOOR) -> dict:
    p = os.path.join(D.WORK, "time0", f"summary_{kind}{s}_np4.json")
    if not os.path.exists(p):
        return dict(status="未測定")
    r = I.j_load(p)
    tu, te, t0 = r["t_u"], r["t_eval"], r["t_setup"] + r["t_eval"] + 5.0

    def best(final_only: bool) -> tuple[int, float]:
        b, bt = -1, 0.0
        for i in range(0, 40):
            g = D.grid(i)
            n_e = 1 if final_only else len(g)
            T = t0 + g[-1] * tu + n_e * te
            if T <= T_LIMIT:
                b, bt = i, T
        return b, bt
    i_all, T_all = best(False)
    out = dict(t_u=tu, t_eval=te, t0=t0, peak_rss_gib=r["peak_rss_gib"], npar=r["npar"])
    if i_all >= 0 and D.grid(i_all)[-1] >= u_min:
        return dict(out, status="ok", final_only=False, imax=i_all, u_top=D.grid(i_all)[-1], predicted_seconds=T_all)
    i_fin, T_fin = best(True)
    if i_fin >= 0 and D.grid(i_fin)[-1] >= u_min:
        return dict(out, status="ok", final_only=True, imax=i_fin, u_top=D.grid(i_fin)[-1], predicted_seconds=T_fin, u_top_all_points=D.grid(i_all)[-1] if i_all >= 0 else None)
    return dict(out, status="下限未満", final_only=True, imax=i_fin, u_top=D.grid(i_fin)[-1] if i_fin >= 0 else 0, u_top_all_points=D.grid(i_all)[-1] if i_all >= 0 else None)


def decide_all(u_min: int = U_MIN_FLOOR) -> dict:
    out = {lname(k, s): decide(k, s, u_min) for k, s in LEARNERS}
    I.j_save(os.path.join(REC, "timing.json"), dict(u_min=u_min, learners=out))
    return out


def load_decision(kind: str, s: int) -> dict:
    return I.j_load(os.path.join(REC, "timing.json"))["learners"][lname(kind, s)]


def overfit(kind: str, s: int, eta: float = 1e-3, steps: int = 600, n: int = 64) -> dict:
    import random
    import numpy as np
    torch.set_num_threads(1)
    rng = random.Random(3)
    from ..world import linked as L
    pool = []
    for t in L.TASKS:
        pool += [x for x in I.eval_items(100, t) if x.marked]
    qs = rng.sample(pool, n)
    model = D.make_learner(kind, s, 100, 100)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98))
    samples = [(x, x.ans) for x in qs]
    curve, hit = [], None
    for k in range(1, steps + 1):
        loss = D.loss_on(model, samples)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if k % 25 == 0:
            acc = float((D.logprobs(model, qs).argmax(1) == np.array([L.ANS.index(x.ans) for x in qs])).mean())
            curve.append((k, float(loss), acc))
            if acc >= 1.0 and hit is None:
                hit = k
    return dict(kind=kind, s=s, eta=eta, n=n, steps=steps, curve=curve, reached_at=hit, passed=hit is not None)


def lr_stage(kind: str, s: int, etas: list[float], gate: int, log) -> None:
    d = load_decision(kind, s)
    jobs = [dict(name=f"{lname(kind, s)}_e{e:g}_c{gate}", out=run_out(kind, s, 100, 100, e, gate),
                 argv=["src.run.direct", "run", kind, str(s), "100", "100", str(e), str(d["imax"]), str(gate), "final" if d["final_only"] else "all"]) for e in etas]
    sched.run_jobs(jobs, log=log)


def final_loss(kind: str, s: int, eta: float, gate: int) -> float | None:
    p = run_out(kind, s, 100, 100, eta, gate)
    if not os.path.exists(p):
        return None
    r = I.j_load(p)
    if r["status"] != "complete":
        return None
    last = r["points"][-1]["eval"]
    return sum(v["O1"] for v in last.values()) / 3


def pick(kind: str, s: int, gate: int) -> dict:
    vals = {}
    for p in glob.glob(os.path.join(D.WORK, "direct", f"{lname(kind, s)}_g100_t100_e*_c{gate}.json")):
        r = I.j_load(p)
        if r["status"] == "complete":
            vals[r["eta"]] = sum(v["O1"] for v in r["points"][-1]["eval"].values()) / 3
    return vals


def main(argv: list[str]) -> None:
    torch.set_num_threads(1)
    cmd = argv[0]
    if cmd == "z2":
        kind, s = argv[1], int(argv[2])
        r = overfit(kind, s)
        r["status"] = "complete"
        I.j_save(os.path.join(REC, "z2", f"{lname(kind, s)}.json"), r)
        print(kind, s, r["reached_at"], r["curve"][-1], flush=True)
    elif cmd == "decide":
        print(json.dumps(decide_all(int(argv[1]) if len(argv) > 1 else U_MIN_FLOOR), ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main(sys.argv[1:])
