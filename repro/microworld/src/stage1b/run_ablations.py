"""Stage 1B single-factor discriminating ablations for microworld binding bottleneck.

Isolates four concrete mechanisms identified by Stage 1A (Candidate 1 + Candidate 6):
  - B0_ctrl       : MM from saved step=15100, pure l_text, fresh Adam (baseline control)
  - B1a_MM_answ1  : MM from saved step=15100, l_text + 1.0 * l_ans (removes answer-token grad dilution)
  - B1b_MMU_answ1 : MMU from saved step=15100, l_text + 1.0 * l_ans (perfect within-sent g + no dilution)
  - B2_MM_unfrzG  : MM from saved step=15100, pure l_text, unfreeze Grammar during bind
  - B3_MM_cosLR   : MM from saved step=15100, pure l_text, cosine LR decay (eta -> eta/10)
  - B4_PC1_bind   : Model("seed", position="none") from step=0 (plain 7550 -> simple 7550 -> bind 7550), pure l_text
  - B5_MM_multiQ  : MM from saved step=15100, PURE l_text (no oracle answer position!), multi-question per doc
                    (appends all 3 questions+answers for the same context in raw text, 3x natural answer density!)

Zero modifications to sealed modules.
"""
from __future__ import annotations

import math
import os
import random
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..curriculum import run as R
from ..curriculum.cond import parse
from ..curriculum.sampler import StageSampler
from ..model.model import Model, pad_batch
from ..r1.run import concept_hash
from ..r1s import level as LV1S
from ..r1s import run as R1S
from ..r2 import arms as A2
from ..r2 import level as LV
from ..r2 import lossbd as LB
from ..run import ident as I
from ..stage1a import probe as P1A
from ..stage1a import run_models as RM1A
from ..train import losses as LS
from ..train.concept import lr_constant
from ..world import gen as G

ROOT = I.ROOT
WORK = os.path.join(ROOT, "work", "stage1b")
REC = os.path.join(ROOT, "records", "stage1b-ablations")
ETA = A2.ETA
U_STAGE = A2.U_STAGE  # 7550
CALIB = A2.CALIB

EVAL_STEPS = (500, 1000, 2000, 3775, 5500, 7550)


def answer_token_loss(z: torch.Tensor, ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy specifically on the unique answer token of each document."""
    losses = []
    for b in range(ids.shape[0]):
        seq_b = ids[b, : int(lens[b])].tolist()
        ans_idx = [pos for pos, tid in enumerate(seq_b) if tid in I.ANS_IDS]
        if len(ans_idx) == 1:
            t_pos = ans_idx[0] - 1  # logit index predicting ans_idx[0]
            losses.append(F.cross_entropy(z[b, t_pos], ids[b, t_pos + 1]))
    if not losses:
        return torch.zeros((), device=z.device, dtype=z.dtype)
    return torch.stack(losses).mean()


def sample_multi_q_bind_batch(rng: random.Random, batch_size: int = 32) -> tuple[list[list[int]], list[tuple[list[int], list[int]]]]:
    """Pure-text multi-question batch: 1 context followed by all 3 Q+A pairs in sequence (no oracle tags!)."""
    docs: list[list[int]] = []
    pairs: list[tuple[list[int], list[int]]] = []
    tasks = LN.TASKS
    for i in range(batch_size):
        task = tasks[i % 3]
        g = LN.make_group(rng, task, "bind")
        marked = rng.random() < 0.5
        if len(g.questions) >= 2:
            qs = list(g.questions)
            rng.shuffle(qs)
            # First item gives context + Q1 + A1; subsequent items append Q2 + A2 + Q3 + A3
            first_it = g.item(qs[0], marked)
            toks_str = list(first_it.doc())
            for q_extra in qs[1:]:
                extra_it = g.item(q_extra, marked)
                # Extract only the question sentence + answer + period from extra_it
                q_toks = [t.surf for t in extra_it.case.toks if t.stype.startswith("Q")]
                toks_str += q_toks + [extra_it.ans, "。"]
            ids = G.to_ids(toks_str)
            # Keep within MAX_T (104)
            if len(ids) <= 104:
                docs.append(ids)
            else:
                docs.append(LN.doc_ids(first_it))
        else:
            q = LN.pick_question(rng, g)
            docs.append(LN.doc_ids(g.item(q, marked)))
    # Exchange pairs (same count 4 as StageSampler)
    for k in range(4):
        p = LN.sample_pair(rng, tasks[k % 3], "bind")
        if p is not None:
            pairs.append((G.to_ids(p[0]), G.to_ids(p[1])))
    return docs, pairs


def eval_snapshot(model: Model, adapt_all: dict, es_mid_ref, step: int) -> dict:
    out: dict = {"local_step": step, "hash_concept": concept_hash(model), "adapt": {}}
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
                breakdown=bd,
            )
            if t == "ref" and st in ("bind", "mid"):
                entry["by_role"] = RM1A.role_breakdown(lp, es)
            out["adapt"][f"{st}|{t}"] = entry
    out["Sm_ref"] = RM1A.eval_bind_ref_layers(model, es_mid_ref)
    return out


def run_from_15100(arm: str, steps: int = U_STAGE, gen: int = CALIB[0], train: int = CALIB[1]) -> dict:
    torch.set_num_threads(1)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(REC, exist_ok=True)
    t0 = time.time()

    base_ckpt_name = "MMU_diag" if arm == "B1b_MMU_answ1" else "MM_diag"
    ckpt_file = RM1A.ckpt_path(base_ckpt_name, 15100, gen, train)
    model, ck = P1A.load_ckpt_model(ckpt_file)
    model.train()

    if arm == "B2_MM_unfrzG":
        params = list(model.scope_params()["概念"]) + list(model.scope_params()["文法"])
    else:
        params = list(model.scope_params()["概念"])

    opt = torch.optim.Adam(params, lr=ETA, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
    # Use a deterministic bind-only sampler matching exact bind distribution!
    sch = (("bind", steps),)
    sampler = StageSampler(gen * 1000 + train + 15100, steps, "normal", sch)
    multi_rng = random.Random(gen * 1000 + train + 99999)

    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)
    tau = I.j_load(os.path.join(A2.R1_REC, "tau.json"))

    rec = dict(
        arm=arm,
        base_ckpt=os.path.basename(ckpt_file),
        cond=ck["cond"],
        steps=steps,
        eta=ETA,
        tau={t: tau[t]["tau"] for t in A2.TASKS if t in tau},
        points=[],
    )

    eval_set = set(EVAL_STEPS) | {steps}
    for step in range(steps):
        if arm == "B5_MM_multiQ":
            docs, pairs = sample_multi_q_bind_batch(multi_rng, batch_size=32)
        else:
            docs, pairs, _ = sampler.batch(step)

        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids)
        if arm in ("B1a_MM_answ1", "B1b_MMU_answ1"):
            loss = loss + 1.0 * answer_token_loss(z, ids, lens)
        if pairs:
            lx = LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
            loss = loss + lx

        if arm == "B3_MM_cosLR":
            lr_now = ETA * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1))))
        else:
            lr_now = lr_constant(step, ETA)
        for g in opt.param_groups:
            g["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        done = step + 1
        if done in eval_set:
            snap = eval_snapshot(model, adapt_all, es_mid_ref, done)
            snap["seconds"] = time.time() - t0
            snap["lr"] = lr_now
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            bz = snap["adapt"]["bind|zen"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[{arm}] loc={done:4d} bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) "
                f"bind|zen={bz['acc']:.4f} a_N={sm['a_N']:.3f} a_O={sm['a_O']:.3f} "
                f"lat_m={byr['later|marked']['acc']:.3f} non_m={byr['none|marked']['acc']:.3f} "
                f"non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    # Save final checkpoint for probing!
    ckpt_out = os.path.join(WORK, f"{arm}_g{gen}_t{train}_final.pt")
    torch.save(
        dict(
            name=arm,
            total=15100 + steps,
            gen=gen,
            train=train,
            cond=ck["cond"],
            hash_fixed=R.fixed_hash(model),
            hash_concept=concept_hash(model),
            state_dict=model.state_dict(),
        ),
        ckpt_out,
    )
    # Run quick P3/P4 linear probe on bind_ref right at the end!
    probe_res = P1A.evaluate_checkpoint(ckpt_out, {"bind_ref": adapt_all[("bind", "ref")]})
    rec["final_probe_bind_ref"] = {
        "P1_obj_g_c": {
            r: round(probe_res["datasets"]["bind_ref"]["probes"]["P1_within_sent_obj"]["all"][r]["acc"], 4)
            for r in ("g", "h", "c", "ch")
        },
        "P3_has_event_bal": {
            r: round(probe_res["datasets"]["bind_ref"]["probes"]["P3_q_end_has_event"][r]["bal_acc"], 4)
            for r in ("g", "h", "c", "ch", "wc")
        },
        "P4_is_later_bal": {
            r: round(probe_res["datasets"]["bind_ref"]["probes"]["P4_q_end_is_later"][r]["bal_acc"], 4)
            for r in ("g", "h", "c", "ch", "wc")
        },
    }
    rec["seconds"] = time.time() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    out_path = os.path.join(REC, f"{arm}_g{gen}_t{train}.json")
    I.j_save(out_path, rec)
    print(f"[{arm}] PROBE bind_ref: {rec['final_probe_bind_ref']}", flush=True)
    print(f"[{arm}] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


def run_seed_model_bind(gen: int = CALIB[0], train: int = CALIB[1]) -> dict:
    """Arm B4: Existing hand-wired Judgment seed (`Model("seed", position="none")`) on plain->simple->bind."""
    torch.set_num_threads(1)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(REC, exist_ok=True)
    t0 = time.time()

    model = Model("seed", train, position="none", unit=False)
    st = I.ensure_stage12(gen, train, R.GRAMMAR_UPDATES["none"], "none")
    model.literal.load_state_dict(st["literal"])
    model.grammar.load_state_dict(st["grammar"])
    model.judge.fast = True

    sch = (("plain", U_STAGE), ("simple", U_STAGE), ("bind", U_STAGE))
    sampler = StageSampler(gen * 1000 + train, U_STAGE, "normal", sch)
    params = list(model.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=ETA, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)

    adapt_all = R1S.all_adapt_sets()
    es_mid_ref = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)
    tau = I.j_load(os.path.join(A2.R1_REC, "tau.json"))

    rec = dict(
        arm="B4_PC1_bind",
        cond="seed_none",
        schedule=sch,
        eta=ETA,
        tau={t: tau[t]["tau"] for t in A2.TASKS if t in tau},
        points=[],
    )
    eval_totals = {7550, 15100} | {15100 + s for s in EVAL_STEPS}
    total_steps = sum(u for _, u in sch)

    for step in range(total_steps):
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
        if done in eval_totals:
            snap = eval_snapshot(model, adapt_all, es_mid_ref, done)
            snap["total"] = done
            snap["stage"] = stage
            snap["seconds"] = time.time() - t0
            rec["points"].append(snap)
            br = snap["adapt"]["bind|ref"]
            sr = snap["adapt"]["simple|ref"]
            sm = snap["Sm_ref"]["layers"]
            byr = br["by_role"]
            print(
                f"[B4_PC1_bind] step={done:5d} ({stage}) simple|ref={sr['acc']:.4f} "
                f"bind|ref={br['acc']:.4f}(L={br['loss']:.4f}) a_N={sm['a_N']:.3f} a_O={sm['a_O']:.3f} "
                f"non_u={byr['none|unmarked']['acc']:.3f} ({snap['seconds']:.0f}s)",
                flush=True,
            )

    rec["seconds"] = time.time() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    out_path = os.path.join(REC, f"B4_PC1_bind_g{gen}_t{train}.json")
    I.j_save(out_path, rec)
    print(f"[B4_PC1_bind] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


def main(argv: list[str]) -> None:
    arm = argv[0]
    if arm == "B4_PC1_bind":
        run_seed_model_bind()
    else:
        run_from_15100(arm)


if __name__ == "__main__":
    main(sys.argv[1:])
