"""段 R1s の学習の実行。MMS と MM を、同じ ( 生成、学習 ) シード、同じ更新ごとの標本の取り出し規則で走らせる。

計画: g1 ( 関門 G1。校正のシード、MMS )、c0p ( MM の再現の確認。22,650 更新まで )、c ( 主の観測 )。
MMS の段の列は 5 段で、評価の点は MM の 32 点に分割点 18,875 を加えた 33 点である。
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np
import torch

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..curriculum import run as R
from ..curriculum.cond import parse
from ..r1.run import concept_hash, load_pairs, sha_file
from ..r2 import lossbd as LB
from ..r2 import run as R2RUN
from ..run import ident as I
from ..train import losses as LS
from ..world import gen as G
from . import arms as A

_BIND: dict = {}


def bind_adapt_sets() -> dict:
    """結び付け段の適合の標本 ( 1 判断 1,000 文書、標識 1/2 )。MM の段の添字 ( 0 から 3 ) と重ならない添字 4 から作る。"""
    if "a" not in _BIND:
        out = {}
        for ti, t in enumerate(A.TASKS):
            rng = random.Random(9100 + 10 * 4 + ti)
            items = [LN.sample_item(rng, t, "bind") for _ in range(1000)]
            out[("bind", t)] = EV.make_evalset("adapt_bind", t, items, EV.prefix_ids_item)
        _BIND["a"] = out
    return _BIND["a"]


def all_adapt_sets() -> dict:
    return {**R.adapt_sets(), **bind_adapt_sets()}


def adapt_eval(model, stages: tuple[str, ...], arrays: dict | None, total: int, keep: set[str]) -> dict:
    out = {}
    sets = all_adapt_sets()
    for stage in stages:
        for t in A.TASKS:
            es = sets[(stage, t)]
            lp, bd = LB.adapt_pass(model, es)
            ok = lp.argmax(1) == es.y
            nll = -lp[np.arange(len(es.y)), es.y]
            mk = es.marked
            out[f"{stage}|{t}"] = dict(n=int(len(ok)), acc=float(ok.mean()), acc_marked=float(ok[mk].mean()), acc_unmarked=float(ok[~mk].mean()), loss=float(nll.mean()), n_marked=int(mk.sum()), breakdown=bd)
            if arrays is not None and stage in keep:
                arrays[f"{total}|adapt:{stage}|{t}"] = lp
    return out


_XP: dict = {}


def exchange_value(model, stage: str) -> float | None:
    if stage != "bind":
        return LB.exchange_value(model, stage)
    if "bind" not in _XP:
        rng = random.Random(9304)
        pairs = []
        for k in range(24):
            p = LN.sample_pair(rng, LN.TASKS[k % 3], "bind")
            pairs.append((tuple(G.to_ids(p[0])), tuple(G.to_ids(p[1]))))
        _XP["bind"] = pairs
    model.eval()
    with torch.no_grad():
        v = float(LS.exchange_loss(model, _XP["bind"]))
    model.train()
    return v


def positions_for(arm: str) -> list[tuple[int, int, int]]:
    """評価の点 ( 総更新数、段の番号、段の局所の更新数 )。MM の 32 点に、MMS は分割点を加える。"""
    mm = R.positions(A.schedule("MM"))
    if arm == "MM":
        return mm
    totals = sorted({t for t, _, _ in mm} | {2 * A.U_STAGE + A.U_BIND})
    bounds = A.stage_bounds("MMS")
    out = []
    for t in totals:
        s = next(i for i, b in enumerate(bounds) if t <= b)
        out.append((t, s, t - (bounds[s - 1] if s else 0)))
    return out


def run(arm: str, plan: str, gen: int, train: int, tag: str = "", time_limit: float = R.TOP_TIME) -> dict:
    cond = parse(A.COND[arm])
    sch = A.schedule(arm)
    names = [n for n, _ in sch]
    totals = A.save_totals(arm)
    by_total: dict[int, list[str]] = {}
    for nm, t in totals.items():
        by_total.setdefault(t, []).append(nm)
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    sets = R.eval_sets()
    R.probe_sets()
    all_adapt_sets()
    pairs = load_pairs() if plan in ("c", "g1", "g1r", "c0p") else None
    rid = A.run_id(arm, plan, gen, train, tag)
    os.makedirs(os.path.join(A.WORK, "runs"), exist_ok=True)
    os.makedirs(os.path.join(A.WORK, "answers"), exist_ok=True)
    path = os.path.join(A.WORK, "runs", rid + ".json")
    rec = dict(id=rid, arm=arm, cond=cond.name, plan=plan, gen=gen, train=train, eta=A.ETA, U=A.U_STAGE, U_m=A.U_M, schedule=sch, status="running", points=[])
    arrays: dict = {}
    state = dict(last_flush=time.time())
    max_steps = {"g1": totals["pre_complex"], "g1r": totals.get("bind_end"), "c0p": totals["pre_complex"]}.get(plan)
    mid_saves = {totals["mid_6400"], totals["pre_complex"]}
    split = totals.get("bind_end")

    def on_point(model, done, s, p, loss, t0):
        u = sch[s][1]
        save = done in by_total and plan in ("c", "c0p")
        stage = names[s]
        pt = dict(total=done, stage=s, stage_name=stage, local=p, loss=loss, hash_concept=concept_hash(model), exchange_loss=exchange_value(model, stage))
        if plan in ("g1", "g1r"):
            full = done >= 2 * A.U_STAGE
            stages_here = R2RUN.stage_sets_to_eval(names, s, p, u, done in totals.values())
            keep = {"simple"} if done == totals["simple_end"] else ({"bind"} if (done == split or (plan == "g1r" and stage == "bind")) else ({"mid"} if stage == "mid" else set()))
            if full:
                lps: dict = {}
                pt.update(S=R.eval_S(model, sets, lps), C=R.eval_C(model, sets, lps), M=R.eval_M(model, sets, lps))
                R2RUN.save_arrays(model, lps, pairs, arrays, done)
            pt["adapt"] = adapt_eval(model, stages_here, arrays, done, keep)
            pt["saved"] = bool(full)
            pt["seconds"] = time.time() - t0
            rec["points"].append(pt)
            if done == split and plan == "g1":
                g1 = {t: dict(acc=pt["adapt"][f"bind|{t}"]["acc"], tau=tau[t]["tau"], passed=bool(pt["adapt"][f"bind|{t}"]["acc"] >= tau[t]["tau"])) for t in A.TASKS if t in tau}
                rec["G1"] = dict(point=done, tasks=g1, judged="ref", passed=bool(g1["ref"]["passed"]))
                if not rec["G1"]["passed"]:
                    return True
            return None
        lps = {}
        pt.update(S=R.eval_S(model, sets, lps), C=R.eval_C(model, sets, lps), P=R.eval_P(model, sets, lps), M=R.eval_M(model, sets, lps))
        if p == u:
            pt["train"] = R.eval_train(model)
        keep: set[str] = set()
        if save:
            if done == totals["simple_end"]:
                keep = {"simple"}
            elif done == split:
                keep = {"bind"}
            elif done == totals["pre_complex"]:
                keep = {"mid"}
            elif done == totals["complex_end"]:
                keep = {"complex"}
            R2RUN.save_arrays(model, lps, pairs, arrays, done)
            pt["save_names"] = by_total[done]
        if done in mid_saves:
            keep.add("mid")
            for (kind, task), lp in lps.items():
                if kind in ("M", "S", "C"):
                    arrays[f"{done}|{kind}|{task}"] = lp
            if not save:
                pt["save_names"] = by_total[done]
        pt["adapt"] = adapt_eval(model, R2RUN.stage_sets_to_eval(names, s, p, u, save), arrays, done, keep)
        pt["seconds"] = time.time() - t0
        rec["points"].append(pt)
        if time.time() - state["last_flush"] > 90:
            R.j_save(path, rec)
            state["last_flush"] = time.time()
        return None

    meta = R.train_loop(cond, gen, train, A.ETA, sch, on_point, time_limit, max_steps, positions_for(arm))
    model = meta.pop("model")
    meta.pop("sampler")
    meta.pop("plain_content_counts", None)
    rec.update(meta)
    rec["hash_fixed"] = R.fixed_hash(model)
    if arrays:
        ap = os.path.join(A.WORK, "answers", rid + ".npz")
        np.savez_compressed(ap, **arrays)
        rec["answers_file"] = os.path.basename(ap)
        rec["answers_sha256"] = sha_file(ap)
    R.j_save(path, rec)
    return rec


def main(argv: list[str]) -> None:
    arm, plan, gen, train = argv[0], argv[1], int(argv[2]), int(argv[3])
    tag = argv[4] if len(argv) > 4 else ""
    r = run(arm, plan, gen, train, tag)
    print(arm, plan, gen, train, r["status"], round(r["seconds"]), round(r["peak_rss_gib"], 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
