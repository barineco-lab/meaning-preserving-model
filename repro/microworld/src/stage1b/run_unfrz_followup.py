"""Follow-up experiments on unfreezing the grammar layers (`B2_MM_unfrzG`).

Runs three pure `l_text` follow-up controls (without answer-position supervision):
  1. `MM_unfrzG_chain`   : Continue `B2_MM_unfrzG` (`g100, t100`) for +7,550 bind steps (total 15,100 bind),
                           then `mid` 7,550 steps, then `complex` 7,550 steps.
  2. `MMU_unfrzG_15100`  : Unfreeze Grammar in `MMU` from `MMU@15100` for 15,100 bind steps to distinguish
                           within-sentence grammar adaptation from cross-sentence layer depth.
  3. `MM_unfrzG_seed`    : Full `plain 7550 -> simple 7550 -> bind 12000 (unfrozen G)` from step 0 on
                           independent seeds (`g20 t0`, `g21 t0`, `g22 t0`) for multi-seed reproducibility.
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
from ..r2 import lossbd as LB
from ..run import ident as I
from ..stage1a import probe as P1A
from ..stage1a import run_models as RM1A
from ..stage1b import run_ablations as S1B
from ..train import losses as LS
from ..train.concept import lr_constant

WORK = S1B.WORK
REC = S1B.REC
ETA = A2.ETA
U_STAGE = A2.U_STAGE


def eval_stages(model, adapt_all, es_mid_ref, stages: tuple[str, ...]) -> dict:
    out: dict = {"hash_concept": concept_hash(model), "adapt": {}}
    for st in stages:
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
                breakdown=bd,
            )
            if t == "ref" and st in ("bind", "mid", "complex"):
                entry["by_role"] = RM1A.role_breakdown(lp, es)
            out["adapt"][f"{st}|{t}"] = entry
    out["Sm_ref"] = RM1A.eval_bind_ref_layers(model, es_mid_ref)
    return out


def run_mm_unfrzg_chain(gen: int = 100, train: int = 100) -> dict:
    """Continue B2_MM_unfrzG_g100_t100_final.pt: +7550 bind -> 7550 mid -> 7550 complex (100% pure l_text)."""
    torch.set_num_threads(1)
    t0 = time.time()
    ckpt_in = os.path.join(WORK, f"B2_MM_unfrzG_g{gen}_t{train}_final.pt")
    model, ck = P1A.load_ckpt_model(ckpt_in)
    model.train()

    params = list(model.scope_params()["概念"]) + list(model.scope_params()["文法"])
    opt = torch.optim.Adam(params, lr=ETA, betas=(0.9, 0.98), eps=1e-8)

    sch = (("bind", 7550), ("mid", 7550), ("complex", 7550))
    sampler = StageSampler(gen * 1000 + train + 22650, 7550, "normal", sch)
    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)
    sets = R.eval_sets()

    rec = dict(name="MM_unfrzG_chain", start_ckpt=os.path.basename(ckpt_in), schedule=sch, points=[])
    eval_points = {1000, 2000, 4000, 6000, 7550, 9550, 11550, 15100, 17100, 19100, 22650}
    total = sum(u for _, u in sch)

    for step in range(total):
        docs, pairs, stage = sampler.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids)
        if pairs:
            loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
        for g in opt.param_groups:
            g["lr"] = lr_constant(step, ETA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        done = step + 1
        if done in eval_points:
            st_name = "bind" if done <= 7550 else ("mid" if done <= 15100 else "complex")
            stages_ev = ("simple", "bind", "mid") if done <= 15100 else ("simple", "bind", "mid", "complex")
            snap = eval_stages(model, adapt_all, es_mid_ref, stages_ev)
            snap["extra_step"] = done
            snap["stage_name"] = st_name
            snap["seconds"] = time.time() - t0
            if done in (7550, 15100, 22650):
                snap["eval_S"] = R.eval_S(model, sets)
                snap["eval_M"] = R.eval_M(model, sets)
                snap["eval_C"] = R.eval_C(model, sets)
                ckpt_p = os.path.join(WORK, f"MM_unfrzG_chain_g{gen}_t{train}_{st_name}.pt")
                torch.save(
                    dict(
                        name=f"MM_unfrzG_chain_{st_name}",
                        total=22650 + done,
                        gen=gen,
                        train=train,
                        cond="M1",
                        hash_fixed=R.fixed_hash(model),
                        hash_concept=concept_hash(model),
                        state_dict=model.state_dict(),
                    ),
                    ckpt_p,
                )
            rec["points"].append(snap)
            br = snap["adapt"][f"{st_name}|ref"]
            bz = snap["adapt"][f"{st_name}|zen"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[MM_unfrzG_chain] +{done:5d} ({st_name:7s}) {st_name}|ref={br['acc']:.4f}(L={br['loss']:.4f}) "
                f"{st_name}|zen={bz['acc']:.4f} a_N={sm['a_N']:.3f} a_O={sm['a_O']:.3f} "
                f"lat_m={byr['later|marked']['acc']:.3f} non_m={byr['none|marked']['acc']:.3f} "
                f"non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    # Probe final bind checkpoint (`bind` end = +7550 = 15,100 total bind steps!)
    ckpt_bind = os.path.join(WORK, f"MM_unfrzG_chain_g{gen}_t{train}_bind.pt")
    if os.path.exists(ckpt_bind):
        pr = P1A.evaluate_checkpoint(ckpt_bind, {"bind_ref": adapt_all[("bind", "ref")]})
        rec["bind_end_probe"] = {
            "P3_has_event_bal": {
                r: round(pr["datasets"]["bind_ref"]["probes"]["P3_q_end_has_event"][r]["bal_acc"], 4)
                for r in ("g", "h", "c", "ch", "wc")
            },
            "P4_is_later_bal": {
                r: round(pr["datasets"]["bind_ref"]["probes"]["P4_q_end_is_later"][r]["bal_acc"], 4)
                for r in ("g", "h", "c", "ch", "wc")
            },
        }
        print("[MM_unfrzG_chain] PROBE@bind15100:", rec["bind_end_probe"], flush=True)

    rec["seconds"] = time.time() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    out_path = os.path.join(REC, f"MM_unfrzG_chain_g{gen}_t{train}.json")
    I.j_save(out_path, rec)
    print(f"[MM_unfrzG_chain] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


def run_mmu_unfrzg(steps: int = 15100, gen: int = 100, train: int = 100) -> dict:
    """Discriminating control: Unfreeze Grammar in MMU (local mask -> still only 2 cross-sent layers!)."""
    torch.set_num_threads(1)
    t0 = time.time()
    ckpt_in = RM1A.ckpt_path("MMU_diag", 15100, gen, train)
    model, ck = P1A.load_ckpt_model(ckpt_in)
    model.train()

    params = list(model.scope_params()["概念"]) + list(model.scope_params()["文法"])
    opt = torch.optim.Adam(params, lr=ETA, betas=(0.9, 0.98), eps=1e-8)
    sampler = StageSampler(gen * 1000 + train + 15100, steps, "normal", (("bind", steps),))
    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)

    rec = dict(name="MMU_unfrzG_15100", cond="M1U", steps=steps, points=[])
    eval_pts = {2000, 4000, 7550, 11000, 15100}

    for step in range(steps):
        docs, pairs, _ = sampler.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids)
        if pairs:
            loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
        for g in opt.param_groups:
            g["lr"] = lr_constant(step, ETA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        done = step + 1
        if done in eval_pts:
            snap = eval_stages(model, adapt_all, es_mid_ref, ("simple", "bind", "mid"))
            snap["local_step"] = done
            snap["seconds"] = time.time() - t0
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            bz = snap["adapt"]["bind|zen"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[MMU_unfrzG] loc={done:5d} bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) "
                f"bind|zen={bz['acc']:.4f} a_N={sm['a_N']:.3f} a_O={sm['a_O']:.3f} "
                f"non_m={byr['none|marked']['acc']:.3f} non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    ckpt_out = os.path.join(WORK, f"MMU_unfrzG_15100_g{gen}_t{train}.pt")
    torch.save(
        dict(
            name="MMU_unfrzG_15100",
            total=15100 + steps,
            gen=gen,
            train=train,
            cond="M1U",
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
    out_path = os.path.join(REC, f"MMU_unfrzG_15100_g{gen}_t{train}.json")
    I.j_save(out_path, rec)
    print(f"[MMU_unfrzG] PROBE: {rec['final_probe_bind_ref']}", flush=True)
    print(f"[MMU_unfrzG] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


def run_seed_unfrzg(gen: int, train: int, bind_steps: int = 12000) -> dict:
    """Multi-seed replication: plain(7550, frozen G) -> simple(7550, frozen G) -> bind(bind_steps, unfrozen G)."""
    torch.set_num_threads(1)
    t0 = time.time()
    model = R.build_model(parse("M1"), gen, train)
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

    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)

    # Now unfreeze Grammar for bind stage!
    params_cg = list(model.scope_params()["概念"]) + list(model.scope_params()["文法"])
    opt_bind = torch.optim.Adam(params_cg, lr=ETA, betas=(0.9, 0.98), eps=1e-8)
    sampler_bind = StageSampler(gen * 1000 + train + 15100, bind_steps, "normal", (("bind", bind_steps),))

    rec = dict(name=f"MM_unfrzG_seed_g{gen}_t{train}", gen=gen, train=train, bind_steps=bind_steps, points=[])
    snap0 = eval_stages(model, adapt_all, es_mid_ref, ("simple", "bind"))
    snap0["bind_step"] = 0
    snap0["seconds"] = time.time() - t0
    rec["points"].append(snap0)
    print(f"[seed g{gen}_t{train}] simple_end simple|ref={snap0['adapt']['simple|ref']['acc']:.4f} ({snap0['seconds']:.0f}s)", flush=True)

    eval_pts = {3775, 7550, 10000, bind_steps}
    for step in range(bind_steps):
        docs, pairs, _ = sampler_bind.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids)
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
            snap = eval_stages(model, adapt_all, es_mid_ref, ("simple", "bind", "mid"))
            snap["bind_step"] = done
            snap["seconds"] = time.time() - t0
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            bz = snap["adapt"]["bind|zen"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[seed g{gen}_t{train}] bind={done:5d} bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) "
                f"bind|zen={bz['acc']:.4f} a_N={sm['a_N']:.3f} a_O={sm['a_O']:.3f} "
                f"non_m={byr['none|marked']['acc']:.3f} non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    rec["seconds"] = time.time() - t0
    out_path = os.path.join(REC, f"MM_unfrzG_seed_g{gen}_t{train}.json")
    I.j_save(out_path, rec)
    print(f"[seed g{gen}_t{train}] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "chain":
        run_mm_unfrzg_chain()
    elif cmd == "mmu":
        run_mmu_unfrzg()
    elif cmd == "seed":
        run_seed_unfrzg(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise ValueError(cmd)
