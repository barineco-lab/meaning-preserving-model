from __future__ import annotations

import json
import os
import random
import sys

import numpy as np
import torch

from ..model.model import Model, pad_batch
from ..model.p1 import ModelP1
from ..world import linked as L
from . import ident as I


def run(kind: str, steps: int, eta: float) -> dict:
    torch.set_num_threads(1)
    rng = random.Random(5)
    train = []
    for task in L.TASKS:
        train += [it for it in L.build_sets(rng, task, "", 1500, L.SPLIT_TRAIN) if it.marked]
    model = ModelP1(0) if kind == "P1" else Model("plain", 0)
    st = I.ensure_stage12(100, 100, 1131)
    model.literal.load_state_dict(st["literal"])
    model.grammar.load_state_dict(st["grammar"])
    params = list(model.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98))
    out = dict(kind=kind, points=[])
    for s in range(1, steps + 1):
        batch = rng.sample(train, 32)
        ids, lens = pad_batch([I.prefix_ids(it) for it in batch])
        z, _ = model(ids, lens)
        last = z[torch.arange(len(batch)), lens - 1]
        y = torch.tensor([I.ANS_IDS[L.ANS.index(it.ans)] for it in batch])
        loss = torch.nn.functional.cross_entropy(last, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if s % 500 == 0:
            ev = I.evaluate(model, 100)
            out["points"].append(dict(step=s, loss=float(loss), **{k: dict(m=v["m"], O1=v["O1"]) for k, v in ev.items()}))
            print(kind, s, out["points"][-1], flush=True)
    return out


if __name__ == "__main__":
    r = run(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
    I.j_save(os.path.join(I.REC, f"p1_check_{sys.argv[1]}.json"), r)
