from __future__ import annotations

import os
import random
import statistics
import sys

import torch

from ..checks import k11
from ..model.model import ABSOLUTE, NO_POSITION, Model, pad_batch
from ..run import ident as I
from ..run import sched
from ..train import losses as LS
from ..train.stages import StageTrainer
from . import run as R

ACCEPT_WORK = os.path.join(I.WORK, "accept")
REC = os.path.join(I.ROOT, "records", "s1-position-removal")
GEN = 100
RULE_L_SEEDS = (100, 101)
RULE_G_SEEDS = tuple(range(100, 106))
RULE_G_UPDATES = (1131, 2262)
U1, LR = 2400, 2e-3
GRAMMAR_UPDATES = R.GRAMMAR_UPDATES
M0_UPDATES = GRAMMAR_UPDATES[ABSOLUTE]
E_GRAMMAR_UPDATES = os.path.join(I.ROOT, "records", "calibration", "grammar_updates.json")


def job_path(kind: str, position: str, seed: int, n: int = 0) -> str:
    return os.path.join(ACCEPT_WORK, f"{kind}_{position}_t{seed}_n{n}.json")


def rule_l(position: str, seed: int) -> dict:
    s1, _, _ = I.stage_data(GEN)
    m = Model("plain", seed, position=position)
    tr = StageTrainer(m, s1, LR, U1, seed)
    for _ in range(U1):
        tr.update(tr.loss())
    r = k11.k11_rates(m.literal.Lam)
    return dict(status="complete", position=position, seed=seed, updates=U1, lr=LR, rate63=r["rate63"], rate17=r["rate17"], meets=r["meets"], wrong63=r["wrong63"], wrong17=r["wrong17"])


def shuffled_docs(docs, seed: int) -> list[list[int]]:
    rng = random.Random(1000 + seed)
    out = []
    for d in docs:
        mid = list(d[1:-1])
        rng.shuffle(mid)
        out.append([d[0]] + mid + [d[-1]])
    return out


@torch.no_grad()
def docs_loss(model: Model, docs, batch: int = 100) -> float:
    tot, n = 0.0, 0
    model.eval()
    for s in range(0, len(docs), batch):
        ids, lens = pad_batch([list(d) for d in docs[s: s + batch]])
        z, _ = model(ids, lens, use_judge=False)
        tot += float(LS.l_text(z, ids)) * ids.shape[0]
        n += ids.shape[0]
    model.train()
    return tot / n


def rule_g(position: str, seed: int, n: int) -> dict:
    _, _, val = I.stage_data(GEN)
    if n == GRAMMAR_UPDATES[position]:
        st = I.ensure_stage12(GEN, seed, n, position)
        m = Model("plain", seed, position=position)
        m.literal.load_state_dict(st["literal"])
        m.grammar.load_state_dict(st["grammar"])
        vl = st["val_loss"]
        shuf = docs_loss(m, shuffled_docs(val.docs, seed))
        return dict(status="complete", position=position, seed=seed, n=n, val_loss=vl, val_loss_reloaded=docs_loss(m, val.docs), val_loss_shuffled=shuf, delta_order=shuf - vl)
    m, vl = I.train_stage12(GEN, seed, n, position=position)
    return dict(status="complete", position=position, seed=seed, n=n, val_loss=vl)


def jobs() -> list[dict]:
    out = []
    for p in (NO_POSITION,):
        for s in RULE_L_SEEDS:
            out.append(dict(name=f"L_{p}_t{s}", out=job_path("L", p, s), rss_gib=1.0, argv=["src.curriculum.accept", "L", p, str(s)]))
    for p in (NO_POSITION, ABSOLUTE):
        for s in RULE_G_SEEDS:
            for n in (RULE_G_UPDATES + (GRAMMAR_UPDATES[NO_POSITION],)) if p == NO_POSITION else (M0_UPDATES,):
                out.append(dict(name=f"G_{p}_t{s}_n{n}", out=job_path("G", p, s, n), rss_gib=1.0, argv=["src.curriculum.accept", "G", p, str(s), str(n)]))
    return out


def grid_jobs(position: str = NO_POSITION) -> list[dict]:
    out = []
    for s in RULE_G_SEEDS:
        for n in I.grid(12):
            if n not in RULE_G_UPDATES:
                out.append(dict(name=f"G_{position}_t{s}_n{n}", out=job_path("G", position, s, n), rss_gib=1.0, argv=["src.curriculum.accept", "G", position, str(s), str(n)]))
    return out


def grid_aggregate(position: str = NO_POSITION) -> dict:
    per = {}
    for s in RULE_G_SEEDS:
        per[s] = {str(n): I.j_load(job_path("G", position, s, n))["val_loss"] for n in I.grid(12)}
    return I.derive_grammar_updates(per)


def aggregate() -> dict:
    load = I.j_load
    n1 = GRAMMAR_UPDATES[NO_POSITION]
    rl = {s: load(job_path("L", NO_POSITION, s)) for s in RULE_L_SEEDS}
    g1 = {s: load(job_path("G", NO_POSITION, s, M0_UPDATES)) for s in RULE_G_SEEDS}
    g2 = {s: load(job_path("G", NO_POSITION, s, 2262)) for s in RULE_G_SEEDS}
    gn = {s: load(job_path("G", NO_POSITION, s, n1)) for s in RULE_G_SEEDS}
    m0 = {s: load(job_path("G", ABSOLUTE, s, M0_UPDATES)) for s in RULE_G_SEEDS}
    l1 = [g1[s]["val_loss"] for s in RULE_G_SEEDS]
    l2 = [g2[s]["val_loss"] for s in RULE_G_SEEDS]
    improvement = statistics.mean(l1) - statistics.mean(l2)
    spread = max(l2) - min(l2)
    grid_mean = {str(n): statistics.mean(load(job_path("G", NO_POSITION, s, n))["val_loss"] for s in RULE_G_SEEDS) for n in I.grid(12)}
    m0_mean = statistics.mean(m0[s]["val_loss"] for s in RULE_G_SEEDS)
    chosen = min(n for n in I.grid(12) if grid_mean[str(n)] <= m0_mean)
    dn = [gn[s]["delta_order"] for s in RULE_G_SEEDS]
    d0 = [m0[s]["delta_order"] for s in RULE_G_SEEDS]
    sd0 = statistics.stdev(d0)
    threshold = min(d0) - 2 * sd0
    e = load(E_GRAMMAR_UPDATES)
    e_check = {str(s): dict(e_1131=e["losses"]["1131"][i], reproduced_1131=m0[s]["val_loss"], max_abs_diff=abs(e["losses"]["1131"][i] - m0[s]["val_loss"])) for i, s in enumerate(RULE_G_SEEDS)}
    out = dict(
        rule_L=dict(setting=dict(grid_point="S2", lr=LR, updates=U1, seeds=list(RULE_L_SEEDS), threshold=k11.THRESHOLD), by_seed={str(s): {k: v for k, v in rl[s].items() if k in ("rate63", "rate17", "meets", "wrong63", "wrong17")} for s in RULE_L_SEEDS},
                    passed=bool(all(rl[s]["meets"] for s in RULE_L_SEEDS))),
        rule_G_as_specified=dict(setting=dict(seeds=list(RULE_G_SEEDS), updates=list(RULE_G_UPDATES), lr=LR), loss_1131={str(s): l1[i] for i, s in enumerate(RULE_G_SEEDS)}, loss_2262={str(s): l2[i] for i, s in enumerate(RULE_G_SEEDS)},
                                 mean_1131=statistics.mean(l1), mean_2262=statistics.mean(l2), improvement=improvement, range_2262=spread, passed=bool(improvement < spread),
                                 M0_in_E_record=dict(improvement=0.0183, range=0.0218)),
        grammar_updates_M1=dict(rule="M1 の 6 本の検証損失の平均が、M0 の採用値での 6 本の平均以下になる最小の格子点", m0_updates=M0_UPDATES, m0_mean=m0_mean, m1_grid_mean=grid_mean, chosen=chosen,
                                adopted=n1, passed=bool(chosen == n1)),
        order=dict(setting=dict(seeds=list(RULE_G_SEEDS), updates_M1=n1, updates_M0=M0_UPDATES, shuffle="開始と終了の記号を除く記号を文書ごとに並べ替える。乱数は 1000 + 学習シード"),
                   M1={str(s): dict(val_loss=gn[s]["val_loss"], val_loss_shuffled=gn[s]["val_loss_shuffled"], delta_order=gn[s]["delta_order"]) for s in RULE_G_SEEDS},
                   M0={str(s): dict(val_loss=m0[s]["val_loss"], val_loss_shuffled=m0[s]["val_loss_shuffled"], delta_order=m0[s]["delta_order"]) for s in RULE_G_SEEDS},
                   M1_min=min(dn), M0_min=min(d0), M0_stdev=sd0, stdev_kind="標本標準偏差 ( 自由度 5 )", threshold=threshold, passed=bool(min(dn) >= threshold)),
        M0_reproduction=e_check)
    out["all_passed"] = bool(
        out["rule_L"]["passed"]
        and out["rule_G_as_specified"]["passed"]
        and out["grammar_updates_M1"]["passed"]
        and out["order"]["passed"]
    )
    return out


def main(argv: list[str]) -> None:
    torch.set_num_threads(1)
    cmd = argv[0]
    if cmd == "L":
        I.j_save(job_path("L", argv[1], int(argv[2])), rule_l(argv[1], int(argv[2])))
    elif cmd == "G":
        I.j_save(job_path("G", argv[1], int(argv[2]), int(argv[3])), rule_g(argv[1], int(argv[2]), int(argv[3])))
    elif cmd == "run":
        import time
        r = sched.Runner(log=lambda *a: print(*a, flush=True), rss_gib=1.0)
        for j in jobs():
            r.submit(j)
        while r.busy():
            r.step()
            time.sleep(3)
        print("all done")
    elif cmd == "grid":
        import time
        r = sched.Runner(log=lambda *a: print(*a, flush=True), rss_gib=1.0)
        for j in grid_jobs():
            r.submit(j)
        while r.busy():
            r.step()
            time.sleep(3)
        res = grid_aggregate()
        I.j_save(os.path.join(REC, "acceptance_grid_diagnostic.json"), res)
        print(res["chosen"], [(x["n"], round(x["improvement"], 4), round(x["range_at_2n"], 4), x["satisfied"]) for x in res["rows"]])
    elif cmd == "aggregate":
        res = aggregate()
        I.j_save(os.path.join(REC, "acceptance.json"), res)
        print({k: res[k]["passed"] for k in ("rule_L", "rule_G_as_specified", "grammar_updates_M1", "order")}, res["all_passed"])


if __name__ == "__main__":
    main(sys.argv[1:])
