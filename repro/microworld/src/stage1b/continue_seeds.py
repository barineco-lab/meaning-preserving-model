"""Continue saved `MM_unfrzG_answ1` checkpoints from bind=12,000 to bind=20,000 (+8,000 steps)
to distinguish grokking-latency variance vs permanent non-grokking across the 5 independent seeds.
"""
from __future__ import annotations

import os
import sys
import time

import torch

from ..curriculum import evalsets as EV
from ..curriculum import run as R
from ..curriculum.sampler import StageSampler
from ..model.model import pad_batch
from ..r1.run import concept_hash
from ..r1s import run as R1S
from ..r2 import arms as A2
from ..run import ident as I
from ..stage1a import probe as P1A
from ..stage1b import run_ablations as S1B
from ..stage1b import run_unfrz_followup as S1B2
from ..train import losses as LS
from ..train.concept import lr_constant

WORK = S1B.WORK
REC = S1B.REC
ETA = A2.ETA


def continue_seed(gen: int, train: int, extra_steps: int = 8000) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    base_name = f"MM_unfrzG_answ1_g{gen}_t{train}"
    ckpt_in = os.path.join(WORK, f"{base_name}_final.pt")
    model, _ = P1A.load_ckpt_model(ckpt_in)
    model.train()

    params_cg = list(model.scope_params()["概念"]) + list(model.scope_params()["文法"])
    opt = torch.optim.Adam(params_cg, lr=ETA, betas=(0.9, 0.98), eps=1e-8)
    sampler = StageSampler(gen * 1000 + train + 27100, extra_steps, "normal", (("bind", extra_steps),))
    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)

    name = f"{base_name}_ext20k"
    rec = dict(name=name, start_ckpt=os.path.basename(ckpt_in), extra_steps=extra_steps, points=[])
    eval_pts = {2000, 4000, 6000, extra_steps}
    for step in range(extra_steps):
        docs, pairs, _ = sampler.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids) + 1.0 * S1B.answer_token_loss(z, ids, lens)
        if pairs:
            loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
        for g in opt.param_groups:
            g["lr"] = lr_constant(step, ETA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_cg, 1.0)
        opt.step()

        done = step + 1
        if done in eval_pts:
            snap = S1B2.eval_stages(model, adapt_all, es_mid_ref, ("simple", "bind", "mid"))
            snap["bind_step"] = 12000 + done
            snap["seconds"] = time.time() - t0
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            bz = snap["adapt"]["bind|zen"]
            mr = snap["adapt"]["mid|ref"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[{name}] bind={12000+done:5d} bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) "
                f"bind|zen={bz['acc']:.4f} mid|ref={mr['acc']:.4f} a_N={sm['a_N']:.3f} "
                f"non_m={byr['none|marked']['acc']:.3f} non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    ckpt_out = os.path.join(WORK, f"{name}_final.pt")
    torch.save(
        dict(
            name=name,
            total=15100 + 12000 + extra_steps,
            gen=gen,
            train=train,
            cond="M1",
            hash_fixed=R.fixed_hash(model),
            hash_concept=concept_hash(model),
            state_dict=model.state_dict(),
        ),
        ckpt_out,
    )
    pr = P1A.evaluate_checkpoint(ckpt_out, {"bind_ref": adapt_all[("bind", "ref")]})
    rec["final_probe_bind_ref"] = {
        "P3_has_event_bal": {
            r: round(pr["datasets"]["bind_ref"]["probes"]["P3_q_end_has_event"][r]["bal_acc"], 4)
            for r in ("g", "h", "c", "ch", "wc")
        },
        "P4_is_later_bal": {
            r: round(pr["datasets"]["bind_ref"]["probes"]["P4_q_end_is_later"][r]["bal_acc"], 4)
            for r in ("g", "h", "c", "ch", "wc")
        },
    }
    rec["seconds"] = time.time() - t0
    out_path = os.path.join(REC, f"{name}.json")
    I.j_save(out_path, rec)
    print(f"[{name}] PROBE: {rec['final_probe_bind_ref']}", flush=True)
    print(f"[{name}] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


if __name__ == "__main__":
    continue_seed(int(sys.argv[1]), int(sys.argv[2]))
