from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time

import numpy as np

from ..curriculum import run as R
from ..curriculum.cond import parse
from ..train.stages import scope_hash
from . import arms as A

PAIRS_PATH = os.path.join(A.WORK, "pairs.pkl")
COND = parse("M1")


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def concept_hash(model) -> str:
    return scope_hash(list(model.scope_params()["概念"]))


def load_pairs() -> dict | None:
    if not os.path.exists(PAIRS_PATH):
        return None
    with open(PAIRS_PATH, "rb") as f:
        return pickle.load(f)


def stage_sets_to_eval(names: list[str], s: int, p: int, u: int, save: bool) -> tuple[str, ...]:
    if p == u or save:
        return tuple(dict.fromkeys(names[: s + 1]))
    return (names[s],)


def run(arm: str, plan: str, gen: int, train: int, u_m: int, tag: str = "", time_limit: float = R.TOP_TIME + 60) -> dict:
    sch = A.schedule(arm, u_m)
    names = [n for n, _ in sch]
    totals = A.save_totals(arm, u_m)
    by_total: dict[int, list[str]] = {}
    for nm, t in totals.items():
        by_total.setdefault(t, []).append(nm)
    sets = R.eval_sets()
    R.probe_sets()
    R.adapt_sets()
    pairs = load_pairs() if plan in ("c", "a2r") else None
    rid = A.run_id(arm, plan, gen, train, u_m, tag)
    os.makedirs(os.path.join(A.WORK, "runs"), exist_ok=True)
    os.makedirs(os.path.join(A.WORK, "answers"), exist_ok=True)
    path = os.path.join(A.WORK, "runs", rid + ".json")
    rec = dict(id=rid, arm=arm, plan=plan, gen=gen, train=train, eta=A.ETA, U=A.U_STAGE, U_m=u_m, schedule=sch, status="running", points=[])
    arrays: dict = {}
    state = dict(last_flush=time.time())
    max_steps = {"a1": 2 * A.U_STAGE, "c0": 100, "a2r": A.save_totals(arm, u_m)["pre_complex"]}.get(plan)
    grid_ends = {sum(x for _, x in sch[: i + 1]) for i in range(len(sch))}

    def on_point(model, done, s, p, loss, t0):
        u = sch[s][1]
        save = done in by_total and plan == "c"
        if plan == "a1" and done not in grid_ends:
            return
        pt = dict(total=done, stage=s, stage_name=names[s], local=p, loss=loss, hash_concept=concept_hash(model))
        if plan == "a2r":
            if done >= 2 * A.U_STAGE and (done == 2 * A.U_STAGE or names[s] == "mid"):
                lps: dict = {}
                pt.update(S=R.eval_S(model, sets, lps), C=R.eval_C(model, sets, lps), M=R.eval_M(model, sets, lps))
                for (kind, task), lp in lps.items():
                    if kind in ("S", "M", "C"):
                        arrays[f"{done}|{kind}|{task}"] = lp
                for stage in ("simple", "mid"):
                    for task in A.TASKS:
                        arrays[f"{done}|adapt:{stage}|{task}"] = R.logprobs(model, R.adapt_sets()[(stage, task)])
                if pairs is not None:
                    for task, docs in pairs.items():
                        arrays[f"{done}|pair|{task}"] = R.logprobs_ids(model, docs["ids"])
                pt["adapt"] = R.eval_adapt(model, ("simple", "mid"))
                pt["saved"] = True
            pt["seconds"] = time.time() - t0
            rec["points"].append(pt)
            return
        if plan in ("c", "c0"):
            lps: dict = {}
            pt.update(S=R.eval_S(model, sets, lps), C=R.eval_C(model, sets, lps), P=R.eval_P(model, sets, lps), M=R.eval_M(model, sets, lps))
            if p == u:
                pt["train"] = R.eval_train(model)
            if save:
                for (kind, task), lp in lps.items():
                    if kind in ("S", "M", "C"):
                        arrays[f"{done}|{kind}|{task}"] = lp
                if pairs is not None:
                    for task, docs in pairs.items():
                        arrays[f"{done}|pair|{task}"] = R.logprobs_ids(model, docs["ids"])
                pt["save_names"] = by_total[done]
        pt["adapt"] = R.eval_adapt(model, stage_sets_to_eval(names, s, p, u, save or plan == "a1"))
        pt["seconds"] = time.time() - t0
        rec["points"].append(pt)
        if time.time() - state["last_flush"] > 90:
            R.j_save(path, rec)
            state["last_flush"] = time.time()

    meta = R.train_loop(COND, gen, train, A.ETA, sch, on_point, time_limit, max_steps)
    model = meta.pop("model")
    meta.pop("sampler")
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
    arm, plan, gen, train, u_m = argv[0], argv[1], int(argv[2]), int(argv[3]), int(argv[4])
    tag = argv[5] if len(argv) > 5 else ""
    r = run(arm, plan, gen, train, u_m, tag)
    print(arm, plan, gen, train, u_m, r["status"], round(r["seconds"]), round(r["peak_rss_gib"], 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
