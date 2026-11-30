from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch

from ..model.model import pad_batch
from ..run import ident as I
from . import run as R
from .cond import parse


def run(cond: str, setname: str, eta: float, steps: int = 600, n: int = 64) -> dict:
    torch.set_num_threads(1)
    sets = R.eval_sets()
    rng = random.Random(3)
    items = []
    for t in R.TASKS:
        es = sets[setname][t]
        idx = [i for i in range(len(es.y)) if es.marked[i]]
        items += [(es, i) for i in rng.sample(idx, n // 3 + (1 if t == R.TASKS[0] else 0))]
    model = R.build_model(parse(cond), 100, 100)
    params = list(model.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98))
    ids, lens = pad_batch([es.ids[i] for es, i in items])
    y = torch.tensor([R.ANS_IDS[int(es.y[i])] for es, i in items])
    hit, curve = None, []
    for k in range(1, steps + 1):
        z, _ = model(ids, lens)
        last = z[torch.arange(len(items)), lens - 1]
        loss = torch.nn.functional.cross_entropy(last, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if k % 25 == 0:
            acc = float((last.argmax(-1) == y).float().mean())
            curve.append((k, float(loss), acc))
            if acc >= 1.0 and hit is None:
                hit = k
    return dict(cond=cond, set=setname, eta=eta, n=len(items), reached_at=hit, passed=hit is not None, curve=curve[-3:])


if __name__ == "__main__":
    eta = float(sys.argv[1])
    path = os.path.join(R.REC, "kc7.json")
    out = I.j_load(path) if os.path.exists(path) else {}
    out.update({f"{c}|{s}": run(c, s, eta) for c in sys.argv[2].split(",") for s in ("S", "C")})
    I.j_save(path, out)
    print({k: (v["passed"], v["reached_at"]) for k, v in out.items()})
