"""段 R2 の学習の実行。MM と MMU を、同じ ( 生成、学習 ) シード、同じ更新ごとの標本の列、同じ段の列で走らせる ( 仕様 第 6 節 )。

計画: a2 ( 関門 G0 と存在の確認の記録。校正のシード )、c0 ( 再現の早期確認 )、c ( 主の観測 )。
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from ..curriculum import run as R
from ..curriculum.cond import parse
from ..r1.run import concept_hash, load_pairs, sha_file
from ..run import ident as I
from . import arms as A
from . import lossbd as LB


def stage_sets_to_eval(names: list[str], s: int, p: int, u: int, save: bool) -> tuple[str, ...]:
    if p == u or save:
        return tuple(dict.fromkeys(names[: s + 1]))
    return (names[s],)


def adapt_eval(model, stages: tuple[str, ...], arrays: dict | None, total: int, keep: set[str]) -> dict:
    """適合の観測 ( 正答率、標識あり、なし、損失 ) と損失の内訳。一回の通過から得る。keep に含まれる段は答えを保存する。"""
    out = {}
    sets = R.adapt_sets()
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


def save_arrays(model, lps: dict, pairs, arrays: dict, total: int) -> None:
    for (kind, task), lp in lps.items():
        if kind in ("S", "M", "C"):
            arrays[f"{total}|{kind}|{task}"] = lp
    if pairs is not None:
        for task, docs in pairs.items():
            arrays[f"{total}|pair|{task}"] = R.logprobs_ids(model, docs["ids"])


def point_cost_eval(model, sets: dict, pairs, stages: tuple[str, ...], save: bool) -> dict:
    """1 点の評価の一式 ( 時間の測定と同じ内容 )。"""
    lps: dict = {}
    pt = dict(S=R.eval_S(model, sets, lps), C=R.eval_C(model, sets, lps), P=R.eval_P(model, sets, lps), M=R.eval_M(model, sets, lps))
    if save and pairs is not None:
        for task, docs in pairs.items():
            R.logprobs_ids(model, docs["ids"])
    pt["adapt"] = adapt_eval(model, stages, None, 0, set())
    return pt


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
    R.adapt_sets()
    pairs = load_pairs() if plan in ("c", "a2") else None
    rid = A.run_id(arm, plan, gen, train, tag)
    os.makedirs(os.path.join(A.WORK, "runs"), exist_ok=True)
    os.makedirs(os.path.join(A.WORK, "answers"), exist_ok=True)
    path = os.path.join(A.WORK, "runs", rid + ".json")
    rec = dict(id=rid, arm=arm, cond=cond.name, plan=plan, gen=gen, train=train, eta=A.ETA, U=A.U_STAGE, U_m=A.U_M, schedule=sch, status="running", points=[])
    arrays: dict = {}
    state = dict(last_flush=time.time())
    max_steps = {"a2": totals["pre_complex"], "c0": 100}.get(plan)
    mid_saves = {totals["mid_6400"], totals["pre_complex"]}

    def on_point(model, done, s, p, loss, t0):
        u = sch[s][1]
        save = done in by_total and plan == "c"
        stage = names[s]
        pt = dict(total=done, stage=s, stage_name=stage, local=p, loss=loss, hash_concept=concept_hash(model), exchange_loss=LB.exchange_value(model, stage))
        if plan == "a2":
            full = done == 2 * A.U_STAGE or stage == "mid"
            stages_here = stage_sets_to_eval(names, s, p, u, done in (2 * A.U_STAGE, totals["pre_complex"]))
            keep = {"simple", "mid"} if full else set()
            if full:
                lps: dict = {}
                pt.update(S=R.eval_S(model, sets, lps), C=R.eval_C(model, sets, lps), M=R.eval_M(model, sets, lps))
                save_arrays(model, lps, pairs, arrays, done)
            pt["adapt"] = adapt_eval(model, stages_here, arrays, done, keep)
            pt["saved"] = bool(full)
            pt["seconds"] = time.time() - t0
            rec["points"].append(pt)
            if done == 2 * A.U_STAGE:
                g0 = {t: dict(acc=pt["adapt"][f"simple|{t}"]["acc"], tau=tau[t]["tau"], passed=bool(pt["adapt"][f"simple|{t}"]["acc"] >= tau[t]["tau"])) for t in A.JUDGED}
                rec["G0"] = dict(point=done, tasks=g0, passed=bool(all(v["passed"] for v in g0.values())))
                if not rec["G0"]["passed"]:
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
            elif done == totals["pre_complex"]:
                keep = {"mid"}
            elif done == totals["complex_end"]:
                keep = {"complex"}
            save_arrays(model, lps, pairs, arrays, done)
            pt["save_names"] = by_total[done]
        if done in mid_saves:
            keep.add("mid")
            for (kind, task), lp in lps.items():
                if kind in ("M", "S", "C"):
                    arrays[f"{done}|{kind}|{task}"] = lp
            if not save:
                pt["save_names"] = by_total[done]
        pt["adapt"] = adapt_eval(model, stage_sets_to_eval(names, s, p, u, save), arrays, done, keep)
        pt["seconds"] = time.time() - t0
        rec["points"].append(pt)
        if time.time() - state["last_flush"] > 90:
            R.j_save(path, rec)
            state["last_flush"] = time.time()
        return None

    meta = R.train_loop(cond, gen, train, A.ETA, sch, on_point, time_limit, max_steps)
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
    arm, plan, gen, train = argv[0], argv[1], int(argv[2]), int(argv[3])
    tag = argv[4] if len(argv) > 4 else ""
    r = run(arm, plan, gen, train, tag)
    print(arm, plan, gen, train, r["status"], round(r["seconds"]), round(r["peak_rss_gib"], 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
