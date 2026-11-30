"""4-way structural discrimination of Layer N (`has_event(qp, F)`) acquisition from step 0.

Separates 4 structural hypotheses from step 0 (7,550 bind steps):
  - B6a_scratch_MM_ltext  : Exact MM (`d=48`, no pos, frozen G) trained on `bind` from scratch (tests `simple` lock-in)
  - B6b_scratch_MMU_answ1 : Exact MMU (`d=48`, no pos, frozen G) trained on `bind` from scratch + `l_ans` (tests lock-in + within-sentence binding)
  - B6c_deep_4L_answ1     : 4-layer causal Transformer (`d=64`, `d_ff=192`, 4 heads, joint train) + `l_ans` (tests depth/width capacity)
  - B6d_pos_abs_answ1     : Exact MM with `position="absolute"` + `l_ans` from scratch (tests `position="none"`)
"""
from __future__ import annotations

import os
import random
import resource
import sys
import time

import numpy as np
import torch
from torch import nn

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..curriculum import run as R
from ..curriculum.cond import parse
from ..curriculum.sampler import StageSampler
from ..model.layers import PreLNLayer, xavier_normal_
from ..model.model import ABSOLUTE, D, NO_POSITION, Model, pad_batch
from ..r1s import run as R1S
from ..r2 import arms as A2
from ..r2 import lossbd as LB
from ..run import ident as I
from ..stage1a import run_models as RM1A
from ..stage1b import run_ablations as S1B
from ..train import losses as LS
from ..train.concept import lr_constant
from ..world import vocab as V

REC = S1B.REC
ETA = A2.ETA
CALIB = A2.CALIB
EVAL_STEPS = (1000, 2000, 3775, 5500, 7550)


class DeepJointModel(nn.Module):
    """Upper-bound capacity control: joint-trained 4-layer causal Transformer (`d=64`, `d_ff=192`, 4 heads, RoPE-free abs pos)."""

    def __init__(self, d: int = 64, n_layers: int = 4, max_t: int = 104, seed: int = 100):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(V.N_SYM, d)
        self.pos = nn.Parameter(torch.randn(max_t, d) / d**0.5)
        self.layers = nn.ModuleList([PreLNLayer(d, 4, None, 3 * d) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V.N_SYM)
        xavier_normal_(self.head)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, use_judge: bool = True):
        x = self.emb(ids) + self.pos[: ids.shape[1]][None]
        for l in self.layers:
            x = l(x)
        return self.head(self.ln(x)), {}


def eval_bind_only(model, adapt_all, es_mid_ref, step: int) -> dict:
    out = {"step": step, "adapt": {}}
    for t in A2.TASKS:
        es = adapt_all[("bind", t)]
        lp = R.logprobs(model, es)
        ok = lp.argmax(1) == es.y
        nll = -lp[np.arange(len(es.y)), es.y]
        mk = es.marked
        entry = dict(
            n=int(len(ok)),
            acc=float(ok.mean()),
            acc_marked=float(ok[mk].mean()),
            acc_unmarked=float(ok[~mk].mean()),
            loss=float(nll.mean()),
        )
        if t == "ref":
            entry["by_role"] = RM1A.role_breakdown(lp, es)
        out["adapt"][f"bind|{t}"] = entry
    out["Sm_ref"] = RM1A.eval_bind_ref_layers(model, es_mid_ref)
    return out


def run_arm(arm: str, steps: int = 7550, gen: int = CALIB[0], train: int = CALIB[1]) -> dict:
    torch.set_num_threads(1)
    os.makedirs(REC, exist_ok=True)
    t0 = time.time()

    use_ans_loss = arm != "B6a_scratch_MM_ltext"
    use_exchange = arm != "B6c_deep_4L_answ1"

    if arm == "B6a_scratch_MM_ltext":
        model = R.build_model(parse("M1"), gen, train)
        params = list(model.scope_params()["概念"])
    elif arm == "B6b_scratch_MMU_answ1":
        model = R.build_model(parse("M1U"), gen, train)
        params = list(model.scope_params()["概念"])
    elif arm == "B6d_pos_abs_answ1":
        model = R.build_model(parse("M0"), gen, train)
        params = list(model.scope_params()["概念"])
    elif arm == "B6c_deep_4L_answ1":
        model = DeepJointModel(d=64, n_layers=4, seed=train)
        params = list(model.parameters())
    else:
        raise ValueError(arm)

    opt = torch.optim.Adam(params, lr=ETA, betas=(0.9, 0.98), eps=1e-8)
    sampler = StageSampler(gen * 1000 + train + 55555, steps, "normal", (("bind", steps),))
    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)

    rec = dict(arm=arm, steps=steps, eta=ETA, n_params=int(sum(p.numel() for p in params)), points=[])
    eval_set = set(EVAL_STEPS) | {steps}

    for step in range(steps):
        docs, pairs, _ = sampler.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids)
        if use_ans_loss:
            loss = loss + 1.0 * S1B.answer_token_loss(z, ids, lens)
        if use_exchange and pairs:
            loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
        for g in opt.param_groups:
            g["lr"] = lr_constant(step, ETA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        done = step + 1
        if done in eval_set:
            snap = eval_bind_only(model, adapt_all, es_mid_ref, done)
            snap["seconds"] = time.time() - t0
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            bz = snap["adapt"]["bind|zen"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[{arm}] step={done:4d} bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) "
                f"bind|zen={bz['acc']:.4f} a_N={sm['a_N']:.3f} a_O={sm['a_O']:.3f} "
                f"lat_m={byr['later|marked']['acc']:.3f} ear_m={byr['earlier|marked']['acc']:.3f} "
                f"non_m={byr['none|marked']['acc']:.3f} non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    rec["seconds"] = time.time() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    out_path = os.path.join(REC, f"{arm}_g{gen}_t{train}.json")
    I.j_save(out_path, rec)
    print(f"[{arm}] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


if __name__ == "__main__":
    run_arm(sys.argv[1])
