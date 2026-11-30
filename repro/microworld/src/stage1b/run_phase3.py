"""Stage 1B Phase 3: Multi-seed verification & airtight 2-factor causal separation.

Tests the two-factor hypothesis emerging from Phase 1 & Phase 2:
  Factor 1 (Structural, necessary): Cross-sentence compositional depth >= 4-5 layers.
    - Blocked in frozen-Grammar MM (only 3 layers above frozen G, fighting degraded g at sent2+)
    - Blocked in MMU even with unfrozen Grammar (local mask confines Grammar to within-sentence -> only 2 cross-sentence layers!)
    - Unlocked in MM with unfrozen Grammar (5 cross-sentence layers: 2 Grammar + Generic + Concept + Judge)
  Factor 2 (Optimization / grokking latency): Answer-token gradient dilution under pure l_text
    (answer/non-answer grad ratio 0.11-0.21 causes high seed-to-seed grokking latency: 7.5k..>12k).
    - Adding +1.0*l_ans removes dilution on top of unfrozen MM (5 cross-sentence layers) -> fast, reliable
      multi-seed grokking across 5/5 independent seeds?
    - Adding +1.0*l_ans on top of unfrozen MMU (2 cross-sentence layers) -> STILL hard-capped at Layer N?
    - Unified 5-layer Transformer (matching MM's 5 cross-sentence layers) with curriculum -> matches MM?
"""
from __future__ import annotations

import os
import resource
import sys
import time

import numpy as np
import torch

from ..curriculum import evalsets as EV
from ..curriculum import run as R
from ..curriculum.cond import parse
from ..curriculum.sampler import StageSampler
from ..model.model import pad_batch
from ..r1.run import concept_hash
from ..r1s import run as R1S
from ..r2 import arms as A2
from ..run import ident as I
from ..stage1a import probe as P1A
from ..stage1a import run_models as RM1A
from ..stage1b import run_ablations as S1B
from ..stage1b import run_unfrz_followup as S1B2
from ..train import losses as LS
from ..train.concept import lr_constant

WORK = S1B.WORK
REC = S1B.REC
ETA = A2.ETA
U_STAGE = A2.U_STAGE


def run_unfrzg_seed_variant(
    cond: str,
    gen: int,
    train: int,
    ans_weight: float,
    bind_steps: int = 12000,
    start_ckpt: str | None = None,
    tag_prefix: str = "MM_unfrzG_answ1",
) -> dict:
    """Run plain(7550,frzG)->simple(7550,frzG)->bind(bind_steps, unfrzG + ans_weight*l_ans)."""
    torch.set_num_threads(1)
    t0 = time.time()
    if start_ckpt is not None and os.path.exists(start_ckpt):
        model, _ = P1A.load_ckpt_model(start_ckpt)
    else:
        model = R.build_model(parse(cond), gen, train)
        model.train()
        sch_pre = (("plain", U_STAGE), ("simple", U_STAGE))
        sampler_pre = StageSampler(gen * 1000 + train, U_STAGE, "normal", sch_pre)
        params_c = list(model.scope_params()["概念"])
        opt_pre = torch.optim.Adam(params_c, lr=ETA, betas=(0.9, 0.98), eps=1e-8)
        for step in range(2 * U_STAGE):
            docs, pairs, _ = sampler_pre.batch(step)
            ids, lens = pad_batch(docs)
            z, _ = model(ids, lens, use_judge=True)
            loss = LS.l_text(z, ids)
            if pairs:
                loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
            for g in opt_pre.param_groups:
                g["lr"] = lr_constant(step, ETA)
            opt_pre.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_c, 1.0)
            opt_pre.step()

    model.train()
    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)
    sets = R.eval_sets()

    params_cg = list(model.scope_params()["概念"]) + list(model.scope_params()["文法"])
    opt_bind = torch.optim.Adam(params_cg, lr=ETA, betas=(0.9, 0.98), eps=1e-8)
    sampler_bind = StageSampler(gen * 1000 + train + 15100, bind_steps, "normal", (("bind", bind_steps),))

    name = f"{tag_prefix}_g{gen}_t{train}"
    rec = dict(
        name=name,
        cond=cond,
        gen=gen,
        train=train,
        ans_weight=ans_weight,
        bind_steps=bind_steps,
        points=[],
    )
    snap0 = S1B2.eval_stages(model, adapt_all, es_mid_ref, ("simple", "bind"))
    snap0["bind_step"] = 0
    snap0["seconds"] = time.time() - t0
    rec["points"].append(snap0)
    print(
        f"[{name}] simple_end simple|ref={snap0['adapt']['simple|ref']['acc']:.4f} ({snap0['seconds']:.0f}s)",
        flush=True,
    )

    eval_pts = {2000, 3775, 6000, 7550, 10000, bind_steps}
    for step in range(bind_steps):
        docs, pairs, _ = sampler_bind.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids)
        if ans_weight > 0.0:
            loss = loss + ans_weight * S1B.answer_token_loss(z, ids, lens)
        if pairs:
            loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
        for g in opt_bind.param_groups:
            g["lr"] = lr_constant(step, ETA)
        opt_bind.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_cg, 1.0)
        opt_bind.step()

        done = step + 1
        if done in eval_pts:
            snap = S1B2.eval_stages(model, adapt_all, es_mid_ref, ("simple", "bind", "mid"))
            snap["bind_step"] = done
            snap["seconds"] = time.time() - t0
            if done == bind_steps:
                snap["eval_S"] = R.eval_S(model, sets)
                snap["eval_M"] = R.eval_M(model, sets)
                snap["eval_C"] = R.eval_C(model, sets)
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            bz = snap["adapt"]["bind|zen"]
            mr = snap["adapt"]["mid|ref"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[{name}] bind={done:5d} bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) "
                f"bind|zen={bz['acc']:.4f} mid|ref={mr['acc']:.4f} a_N={sm['a_N']:.3f} "
                f"non_m={byr['none|marked']['acc']:.3f} non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    ckpt_out = os.path.join(WORK, f"{name}_final.pt")
    torch.save(
        dict(
            name=name,
            total=15100 + bind_steps,
            gen=gen,
            train=train,
            cond=cond,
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
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    out_path = os.path.join(REC, f"{name}.json")
    I.j_save(out_path, rec)
    print(f"[{name}] PROBE: {rec['final_probe_bind_ref']}", flush=True)
    print(f"[{name}] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "mm_answ1":
        gen, train = int(sys.argv[2]), int(sys.argv[3])
        ckpt = RM1A.ckpt_path("MM_diag", 15100, gen, train) if (gen == 100 and train == 100) else None
        run_unfrzg_seed_variant("M1", gen, train, ans_weight=1.0, bind_steps=12000, start_ckpt=ckpt, tag_prefix="MM_unfrzG_answ1")
    elif mode == "mmu_answ1":
        gen, train = int(sys.argv[2]), int(sys.argv[3])
        ckpt = RM1A.ckpt_path("MMU_diag", 15100, gen, train) if (gen == 100 and train == 100) else None
        run_unfrzg_seed_variant("M1U", gen, train, ans_weight=1.0, bind_steps=12000, start_ckpt=ckpt, tag_prefix="MMU_unfrzG_answ1")
    elif mode == "mm_pure_long":
        gen, train = int(sys.argv[2]), int(sys.argv[3])
        run_unfrzg_seed_variant("M1", gen, train, ans_weight=0.0, bind_steps=20000, start_ckpt=None, tag_prefix="MM_unfrzG_pure20k")
    else:
        raise ValueError(mode)
