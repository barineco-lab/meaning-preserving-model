"""Cross-sentence depth phase-transition sweep (L = 2, 3, 4, 5).

Isolates the exact structural depth threshold for 2-hop cross-sentence event-actor binding (Layer N)
by training uniform causal Transformers of depth L in {2, 3, 4, 5} (width D=48, 4 heads, RoPE-free
matching MM's NO_POSITION) on the identical curriculum `plain(3775) -> simple(3775) -> bind(10000)`
with `l_text + 1.0 * l_ans`.
"""
from __future__ import annotations

import os
import resource
import sys
import time

import numpy as np
import torch
from torch import nn

from ..curriculum import evalsets as EV
from ..curriculum.sampler import StageSampler
from ..model.layers import PreLNLayer, xavier_normal_
from ..model.model import D, NO_POSITION, Literal, pad_batch
from ..r1s import run as R1S
from ..r2 import arms as A2
from ..r2 import lossbd as LB
from ..run import ident as I
from ..stage1a import run_models as RM1A
from ..stage1b import run_ablations as S1B
from ..train import losses as LS
from ..train.concept import lr_constant

REC = S1B.REC
ETA = A2.ETA


class UniformDepthLM(nn.Module):
    def __init__(self, n_layers: int, seed: int = 100):
        super().__init__()
        torch.manual_seed(seed)
        self.literal = Literal(d=D)
        self.layers = nn.ModuleList([PreLNLayer(D) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, D)
        xavier_normal_(self.head)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, use_judge: bool = True):
        x = self.literal(ids)
        for layer in self.layers:
            x = layer(x)
        h = self.ln(x)
        z = self.head(h) @ self.literal.Lam.T + self.literal.b
        return z, None


def eval_model(model: nn.Module, adapt_all: dict, es_mid_ref) -> dict:
    out = {"adapt": {}}
    for st in ("simple", "bind", "mid"):
        for t in A2.TASKS:
            es = adapt_all[(st, t)]
            lp, bd = LB.adapt_pass(model, es)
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
            if t == "ref" and st in ("bind", "mid"):
                entry["by_role"] = RM1A.role_breakdown(lp, es)
            out["adapt"][f"{st}|{t}"] = entry
    out["Sm_ref"] = RM1A.eval_bind_ref_layers(model, es_mid_ref)
    return out


def run_depth(n_layers: int, gen: int = 100, train: int = 100, ans_weight: float = 1.0) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    model = UniformDepthLM(n_layers=n_layers, seed=gen + train)
    opt = torch.optim.Adam(model.parameters(), lr=ETA, betas=(0.9, 0.98), eps=1e-8)
    sch = (("plain", 3775), ("simple", 3775), ("bind", 10000))
    sampler = StageSampler(gen * 1000 + train, 3775, "normal", sch)
    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)

    total = sum(u for _, u in sch)
    eval_pts = {7550, 11325, 13550, 15100, total}
    rec = dict(
        name=f"depth_{n_layers}L_answ{int(ans_weight)}",
        n_layers=n_layers,
        n_params=int(sum(p.numel() for p in model.parameters())),
        schedule=sch,
        ans_weight=ans_weight,
        points=[],
    )
    for step in range(total):
        docs, _, _ = sampler.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens)
        loss = LS.l_text(z, ids)
        if ans_weight > 0.0:
            loss = loss + ans_weight * S1B.answer_token_loss(z, ids, lens)
        for g in opt.param_groups:
            g["lr"] = lr_constant(step, ETA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        done = step + 1
        if done in eval_pts:
            snap = eval_model(model, adapt_all, es_mid_ref)
            snap["step"] = done
            snap["bind_step"] = max(0, done - 7550)
            snap["seconds"] = time.time() - t0
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            bz = snap["adapt"]["bind|zen"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[depth_{n_layers}L] step={done:5d} (bind={snap['bind_step']:5d}) "
                f"bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) bind|zen={bz['acc']:.4f} "
                f"a_N={sm['a_N']:.3f} non_m={byr['none|marked']['acc']:.3f} non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    rec["seconds"] = time.time() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    out_path = os.path.join(REC, f"depth_{n_layers}L_answ{int(ans_weight)}_g{gen}_t{train}.json")
    I.j_save(out_path, rec)
    print(f"[depth_{n_layers}L] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


if __name__ == "__main__":
    n_l = int(sys.argv[1])
    aw = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    run_depth(n_l, ans_weight=aw)
