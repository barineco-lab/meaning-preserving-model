from __future__ import annotations

import collections
import math
import random

import numpy as np

from ..world import linked as L
from ..world import vocab as V
from . import readers as RD

N_EVAL = 1000
N_POP = 3000
N_STAR = dict(zen=25600, excl=None, ref=12800)
EVAL_SEED_BASE = 100
MAX_RECREATE = 5


def build_all_contents(rng: random.Random, task: str, variant: str, stall: int = 30000) -> list[L.Item]:
    return L.build_sets(rng, task, variant, 10 ** 9, L.SPLIT_TRAIN, stall=stall)


def fit_items(task: str, variant: str, n: int | None, seed: int = 6) -> list[L.Item]:
    rng = random.Random(seed)
    if n is None:
        return build_all_contents(rng, task, variant)
    return L.build_sets(rng, task, variant, n, L.SPLIT_TRAIN)


def rho_x(items: list[L.Item]) -> float:
    gs = {}
    for it in items:
        gs[it.group] = it.meta["typ"]
    return sum(1 for v in gs.values() if v == "X") / len(gs)


def pop_seed(task: str, variant: str) -> int:
    return 7000 + sum(map(ord, task + variant))


def criteria(task: str, res: dict, fe, members: dict, s2: dict | None, sem_ok: float, items: list[L.Item], b1x_exempt: bool = False) -> dict:
    marked = [it for it in items if it.marked]
    n, ng = len(marked), fe.n_groups
    K = K_OF = RD.K_OF[task]
    c = 1 / K
    cnt = collections.Counter(it.ans for it in marked)
    modal = max(cnt.values()) / n
    g0 = RD.G0[task] if not (task == "excl" and False) else 1 / 4
    out = dict(n=n, n_groups=ng, K=K, chance=c, modal_rate=modal, modal_limit=c + RD.wbin(c, n), g0=g0)
    out["non_degenerate"] = bool(modal <= out["modal_limit"])
    lim_m = 0.5 + RD.wbin(0.5, n)
    lim_g = g0 + RD.wbin(g0, ng)
    out["limit_m"], out["limit_g"] = lim_m, lim_g
    bound = {}
    for k in ("B0", "B1"):
        bound[k] = dict(m=res[k]["m"], g=res[k]["g"], ok=bool(res[k]["m"] <= lim_m and res[k]["g"] <= lim_g))
    if "B1X" in res:
        ex = res["B1X"]["m"] > lim_m or res["B1X"]["g"] > lim_g
        bound["B1X"] = dict(m=res["B1X"]["m"], g=res["B1X"]["g"], exempt=bool(ex), ok=bool(ex or (res["B1X"]["m"] <= lim_m and res["B1X"]["g"] <= lim_g)))
    if s2 is not None:
        lim_s2 = c + RD.wbin(c, n)
        bound["S2"] = dict(m=s2["best_m"], g=s2["best_g"], limit_m=lim_s2, ok=bool(s2["best_m"] <= lim_s2 and s2["best_g"] <= lim_g))
    out["upper_bound"] = bound
    out["upper_bound_ok"] = all(v["ok"] for v in bound.values())
    cands = [res[k] for k in ("B0", "B1", "B1X") if k in res] + list(members.values())
    comp_g = max(r["g"] for r in cands)
    comp_m = max(r["m"] for r in cands)
    comp_ce = min(r["ce"] for r in cands)
    if s2 is not None:
        comp_g, comp_m, comp_ce = max(comp_g, s2["best_g"]), max(comp_m, s2["best_m"]), min(comp_ce, s2["min_ce"])
    out["comparison"] = dict(g=comp_g, m=comp_m, ce=comp_ce)
    out["headroom"] = dict(p=comp_g, margin=2 * RD.wbin(comp_g, ng), p_plus_2w=comp_g + 2 * RD.wbin(comp_g, ng), ok=bool(comp_g + 2 * RD.wbin(comp_g, ng) <= 1.0 and comp_g < 1.0))
    out["semantic_floor"] = dict(accuracy=sem_ok, ok=bool(sem_ok == 1.0))
    if task == "ref":
        rx = rho_x(items)
        out["rho_x"] = dict(value=rx, lower=0.5 - RD.wbin(0.5, ng), ok=bool(rx >= 0.5 - RD.wbin(0.5, ng)))
    return out


def evaluate_set(task: str, variant: str, tables, fit: RD.Feat, eval_items, pop_items, s2_docs=None, with_s2: bool = True) -> dict:
    fe, fp = RD.featurize(eval_items, tables), RD.featurize(pop_items, tables)
    res = RD.evaluate_lookup(fit, fe, fp)
    members, removed = RD.split_members(res)
    s2 = RD.s2_train_predict(s2_docs, eval_items) if (with_s2 and s2_docs) else None
    cr = criteria(task, res, fe, members, s2, float(fe.sem_ok.mean()), eval_items)
    rp = RD.evaluate_lookup(fit, fp, None)
    mp, _ = RD.split_members(rp, require_pop=False)
    members_pop = {k: v for k, v in mp.items() if k in members}
    crp = criteria(task, rp, fp, members_pop, None, float(fp.sem_ok.mean()), pop_items)
    return dict(readers={k: {a: b for a, b in v.items() if a in ("m", "g", "ce", "pop_mismatch")} for k, v in res.items()}, members=len(members),
                removed=len(removed), removed_names=removed, criteria=cr, population=crp, s2=s2,
                best_member=RD.best(members) if members else None,
                lengths=dict(max_eval=max(len(it.case.surface()) for it in eval_items)))


def recreate_loop(task: str, variant: str, tables, fit: RD.Feat, s2_docs, n_eval: int = N_EVAL, n_pop: int = N_POP) -> dict:
    pop_items = L.build_sets(random.Random(pop_seed(task, variant)), task, variant, n_pop, L.SPLIT_EVAL)
    trials = []
    for t in range(MAX_RECREATE + 1):
        seed = EVAL_SEED_BASE + t
        ev_items = L.build_sets(random.Random(seed * 131 + sum(map(ord, task + variant))), task, variant, n_eval, L.SPLIT_EVAL)
        r = evaluate_set(task, variant, tables, fit, ev_items, pop_items, s2_docs)
        cr, cp = r["criteria"], r["population"]
        ok_all = all([cr["non_degenerate"], cr["upper_bound_ok"], cr["headroom"]["ok"], cr["semantic_floor"]["ok"]] + ([cr["rho_x"]["ok"]] if "rho_x" in cr else []))
        pop_ok = all([cp["non_degenerate"], cp["upper_bound_ok"], cp["headroom"]["ok"], cp["semantic_floor"]["ok"]] + ([cp["rho_x"]["ok"]] if "rho_x" in cp else []))
        trials.append(dict(generation_seed=seed, ok=bool(ok_all), population_ok=bool(pop_ok), result=r))
        if ok_all:
            return dict(status="採用", trials=trials, chosen=len(trials) - 1)
        if not pop_ok:
            return dict(status="評価から外す ( 母集団の値が基準を満たさない )", trials=trials, chosen=None)
    return dict(status="評価から外す ( 作り直しの上限 5 回で基準を満たさない )", trials=trials, chosen=None)


KMAX = dict(zen=4, excl=3, ref=12)


def stratum_dist(task: str, it: L.Item):
    m = it.meta
    if task == "zen":
        dom, qp = m["dom"], m["qp"]
        if m["foodmode"]:
            if qp == m["food"]:
                return None
            return ("mem", m["dom"].index(qp) + 1) if qp in dom else ("out", len(dom))
        if qp == m["actor"]:
            return None
        return ("mem", dom.index(qp) + 1) if qp in dom else ("out", len(dom))
    if task == "excl":
        roles = m["roles"]
        ia = 0 if m["axis"] == m["A"] else 1
        rq = roles[m["qsub"]][ia]
        mem = list(V.AXIS_MEMBERS[m["axis"]])
        qs = m["qsub"]
        idx = [k for k, (s_, p, n_) in enumerate(m["facts"]) if s_ == qs and p in mem]
        return (rq, len(m["facts"]) - idx[-1]) if idx else ("none", len(m["facts"]))
    seq = m["seq"]
    i = [k for k, (a, f) in enumerate(seq) if a == m["qp"]][0]
    return ("all", len(seq) - 1 - i)


def window_feature(task: str, it: L.Item, k: int):
    m = it.meta
    if task == "zen":
        dom, qp = m["dom"], m["qp"]
        ent = m["food"] if m["foodmode"] else m["actor"]
        v = "in" if qp in dom[:k] else ("out" if k >= len(dom) else "U")
        return (int(qp == ent), v)
    if task == "excl":
        fl, qs = m["facts"], m["qsub"]
        mem = list(V.AXIS_MEMBERS[m["axis"]])
        win = fl[-k:]
        hit = [f for f in win if f[0] == qs and f[1] in mem]
        return (("neg" if hit[0][2] else "pos") if hit else ("none" if len(fl) <= k else "U"),)
    seq, F = m["seq"], m["F"]
    i = [j for j, (a, f) in enumerate(seq) if a == m["qp"]][0]
    isF = [f == F for a, f in seq]
    return (int(isF[i]), int(any(isF[i + 1: i + 1 + k])))


def o7_reference(task: str, variant: str, fit_items_: list[L.Item], eval_items: list[L.Item]) -> dict:
    ev = [it for it in eval_items if it.marked]
    sd = [stratum_dist(task, it) for it in ev]
    strata = collections.defaultdict(list)
    for x in sd:
        if x is not None:
            strata[x[0]].append(x[1])
    meds = {}
    for st, Ls in strata.items():
        L2 = sorted(Ls)
        med = L2[len(L2) // 2]
        if max(L2) == min(L2):
            continue
        meds[st] = med if max(L2) > med else med - 1
    out = dict(strata={str(st): dict(n=len(Ls), median=meds.get(st), dist=dict(sorted(collections.Counter(Ls).items()))) for st, Ls in strata.items()}, k={})
    fit_m = [it for it in fit_items_ if it.marked]
    for k in range(1, KMAX[task] + 1):
        cnt: dict = {}
        for it in fit_m:
            kk = (RD.b0_vars(it), window_feature(task, it, k))
            cnt.setdefault(kk, collections.Counter())[it.ans] += 1
        cells = collections.defaultdict(lambda: [[0, 0], [0, 0]])
        for it, x in zip(ev, sd):
            if x is None or x[0] not in meds:
                continue
            c = cnt.get((RD.b0_vars(it), window_feature(task, it, k)))
            pred = c.most_common(1)[0][0] if c else "わかりません"
            j = 0 if x[1] <= meds[x[0]] else 1
            cells[x[0]][j][0] += 1
            cells[x[0]][j][1] += int(pred == it.ans)
        ntot = sum(c[0][0] + c[1][0] for c in cells.values())
        dbar = var = 0.0
        per = {}
        for st, (nr, fr) in cells.items():
            if nr[0] == 0 or fr[0] == 0:
                continue
            p1, p2 = nr[1] / nr[0], fr[1] / fr[0]
            om = (nr[0] + fr[0]) / ntot
            dbar += om * (p1 - p2)
            var += om * om * (p1 * (1 - p1) / nr[0] + p2 * (1 - p2) / fr[0])
            per[str(st)] = (round(p1, 3), round(p2, 3), nr[0], fr[0])
        w = 1.645 * math.sqrt(var)
        out["k"][k] = dict(delta=round(dbar, 3), w=round(w, 3), verdict="減少" if dbar > w else "平ら", per=per)
    return out


def convergence(task: str, variant: str, tables, sizes: list[int | None], ev: RD.Feat, pop: RD.Feat) -> list[dict]:
    out = []
    for n in sizes:
        fit = RD.featurize(fit_items(task, variant, n), tables)
        res = RD.evaluate_lookup(fit, ev, pop)
        mem, _ = RD.split_members(res)
        cands = [res[k] for k in ("B0", "B1", "B1X") if k in res] + list(mem.values())
        out.append(dict(n_groups=fit.n_groups, m=max(r["m"] for r in cands), g=max(r["g"] for r in cands), ce=min(r["ce"] for r in cands)))
    for a, b in zip(out, out[1:]):
        b["delta"] = dict(m=b["m"] - a["m"], g=b["g"] - a["g"], ce=b["ce"] - a["ce"])
    return out
