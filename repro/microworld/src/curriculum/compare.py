from __future__ import annotations

import collections
import math
import random

import numpy as np

from ..eval import readers as RD
from ..reader.tables import get_tables
from ..run import ident as I
from . import evalsets as EV
from . import learn as LN

K = RD.K_OF
G0 = RD.G0
ANS = EV.ANS


def featurize_light(items: list, tables) -> RD.Feat:
    from ..reader import semantic as S
    task = items[0].task
    n = len(items)
    gmap: dict = {}
    gid = np.array([gmap.setdefault(it.group, len(gmap)) for it in items])
    marked = np.array([it.marked for it in items])
    ans = np.array([RD.ANSID[it.ans] for it in items])
    base = np.array([[int(it.marked), 0] + list(RD.b0_vars(it)) for it in items])
    outs, ok = [], []
    for it in items:
        a, tr, _ = S.read_with_trace(tables, it.prefix() if hasattr(it, "prefix") else [t.surf for t in it.case.toks[: it.case.q_end + 1]])
        outs.append(tr.outputs())
        ok.append(a == it.ans)
    names = tuple(sorted(outs[0]))
    so = {k: np.array([RD.INT(("v", o[k])) for o in outs]) for k in names}
    z = np.zeros((n, 1), dtype=int)
    return RD.Feat(task, n, marked, ans, gid, len(gmap), base, z, None, z, so, names, (), np.array(ok))


def sample_fit(task: str, stage: str, n: int = 30000, seed: int = 17) -> list:
    rng = random.Random(seed)
    return [LN.sample_item(rng, task, stage) for _ in range(n)]


def role_table(items: list) -> dict[str, np.ndarray]:
    cnt: dict = collections.defaultdict(lambda: np.zeros(4))
    for it in items:
        cnt[it.role][EV.ANS_IDX[it.ans]] += 1
    return {r: c / c.sum() for r, c in cnt.items()}


def role_of_complex(task: str, it) -> str:
    m = it.meta
    if task == "zen":
        qp = m["qp"]
        return "actor" if qp == m["actor"] else ("member" if qp in m["dom"] else "out")
    if task == "excl":
        roles = m["roles"][m["qsub"]]
        return roles[0 if m["axis"] == m["A"] else 1]
    seq, F, qp = m["seq"], m["F"], m["qp"]
    same = [i for i, (a, f) in enumerate(seq) if f == F]
    i = [k for k, (a, f) in enumerate(seq) if a == qp][0]
    return "none" if seq[i][1] != F else ("later" if i == same[-1] else "earlier")


def roles_of(task: str, items: list, complex_: bool) -> list[str]:
    return [role_of_complex(task, it) if complex_ else it.role for it in items]


def weights_of(task: str, items: list, mask: np.ndarray, balance: bool) -> np.ndarray:
    marked = np.array([it.marked for it in items])
    mm = mask & marked
    w = np.array([getattr(it, "weight", 1.0) for it in items], dtype=float)
    if balance:
        y = np.array([EV.ANS_IDX[it.ans] for it in items])
        cnt = np.bincount(y[mm], minlength=4).astype(float)
        w = np.where(marked, 1.0 / np.maximum(cnt[y], 1), 1.0)
    return np.where(mm, w, 0.0)


def role_reader(task: str, items: list, mask: np.ndarray, table: dict, roles: list[str], balance: bool) -> dict:
    y = np.array([EV.ANS_IDX[it.ans] for it in items])
    marked = np.array([it.marked for it in items])
    p = np.array([table[r][yy] for r, yy in zip(roles, y)])
    w = weights_of(task, items, mask, balance)
    mm = mask & marked
    o1 = float((w[mm] * -np.log(np.maximum(p[mm], 1e-12))).sum() / w[mm].sum())
    o3 = float((w[mm] * p[mm]).sum() / w[mm].sum())
    gmap: dict = {}
    gid = np.array([gmap.setdefault(it.group, len(gmap)) for it in items])
    lg = np.bincount(gid[mask], weights=np.log(np.maximum(p[mask], 1e-12)), minlength=len(gmap))
    ug = np.unique(gid[mask])
    o2 = float(np.exp(lg[ug]).mean())
    return dict(O1=o1, O2=o2, O3=o3, n_eff=float(w[mm].sum() ** 2 / (w[mm] ** 2).sum()), n_groups=int(len(ug)))


def table_pred(fit: RD.Feat, ev: RD.Feat, cf: np.ndarray, ce_: np.ndarray):
    a, b = RD._codes(cf, ce_)
    nk = int(max(a.max(), b.max())) + 1
    cnt = np.zeros((nk, RD.NA))
    np.add.at(cnt, (a, fit.ans), 1)
    tot = cnt.sum(1)
    glob = {m: np.bincount(fit.ans[fit.marked == m], minlength=RD.NA) for m in (True, False)}
    pred = np.where(tot[b] > 0, cnt[b].argmax(1), 0)
    for m in (True, False):
        sel = (tot[b] == 0) & (ev.marked == m)
        pred[sel] = int(np.argmax(glob[m]))
    Kc = K[ev.task]
    pa = (cnt[b, ev.ans] + 0.5) / (tot[b] + 0.5 * Kc)
    return pred, -np.log(pa)


def wbin(p: float, n: float) -> float:
    return 1.645 * math.sqrt(max(p * (1 - p), 0.0) / max(n, 1))


def family(task: str, fit_items: list, ev_items: list, masks: dict, balance: bool, tables) -> dict:
    fit = featurize_light(fit_items, tables)
    ev = featurize_light(ev_items, tables)
    marked = ev.marked
    out_readers = {}
    s_names = fit.s_names
    specs = [s for s in RD.reader_specs(task, s_names) if s[2] == "none"]
    removed = []
    for name, sub, cue in specs:
        cf, ce_ = RD.reader_columns(fit, sub, cue), RD.reader_columns(ev, sub, cue)
        mism = RD.determinism_mismatch(np.vstack([cf, ce_])[np.concatenate([fit.marked, marked])], np.concatenate([fit.ans, ev.ans])[np.concatenate([fit.marked, marked])])
        if sub and mism == 0:
            removed.append(name)
            continue
        pred, nll = table_pred(fit, ev, cf, ce_)
        ok = pred == ev.ans
        res = {}
        for mk, mask in masks.items():
            w = weights_of(task, ev_items, mask, balance)
            mm = mask & marked
            wrong = np.bincount(ev.gid[mask], weights=(~ok[mask]).astype(float), minlength=ev.n_groups)
            ug = np.unique(ev.gid[mask])
            res[mk] = dict(O1=float((w[mm] * nll[mm]).sum() / w[mm].sum()), O3=float((w[mm] * ok[mm]).sum() / w[mm].sum()), O2=float((wrong[ug] == 0).mean()))
        out_readers[name] = dict(sub=list(sub), res=res)
    return dict(readers=out_readers, removed=removed, sem_ok=float(ev.sem_ok.mean()))


def compare_S(task: str, tables, n_fit: int = 30000) -> dict:
    items = EV.build_simple(task)
    sub = np.array([it.meta["subset"] for it in items])
    masks = {"a": sub == "a", "b": sub == "b", "all": np.ones(len(items), bool)}
    balance = task == "excl"
    fit_items = sample_fit(task, "simple", n_fit)
    fam = family(task, fit_items, items, masks, balance, tables)
    table = role_table(fit_items)
    roles = roles_of(task, items, False)
    out = dict(task=task, n_items=len(items), removed_readers=fam["removed"], sem_ok=fam["sem_ok"], role_table={r: v.tolist() for r, v in table.items()}, sets={})
    marked = np.array([it.marked for it in items])
    for mk, mask in masks.items():
        rr = role_reader(task, items, mask, table, roles, balance)
        rd = fam["readers"]
        best_o1 = min(v["res"][mk]["O1"] for v in rd.values())
        best_o3 = max(v["res"][mk]["O3"] for v in rd.values())
        best_o2 = max(v["res"][mk]["O2"] for v in rd.values())
        b0 = rd["B0"]["res"][mk]
        w = weights_of(task, items, mask, balance)
        mm = mask & marked
        y = np.array([EV.ANS_IDX[it.ans] for it in items])
        marg = np.bincount(y[mm], weights=w[mm], minlength=4) / w[mm].sum()
        n_eff, n_groups = rr["n_eff"], rr["n_groups"]
        Lc = min(best_o1, rr["O1"])
        o3 = max(best_o3, rr["O3"])
        o2 = max(best_o2, rr["O2"])
        chance = 1 / K[task]
        out["sets"][mk] = dict(
            n_marked=int(mm.sum()), n_eff=n_eff, n_groups=n_groups, marginal=marg.tolist(), modal=float(marg.max()),
            family=dict(O1=best_o1, O3=best_o3, O2=best_o2), role=rr, B0=b0,
            L_h=b0["O1"], L_c=Lc, O3_base=o3, O3_orig=o3 + wbin(o3, n_eff), O2_base=o2, O2_orig=o2 + wbin(o2, n_groups),
            kc8=dict(non_degenerate=bool(marg.max() <= chance + wbin(chance, n_eff)), modal_limit=chance + wbin(chance, n_eff),
                     b0_upper_ok=bool(b0["O3"] <= 0.5 + wbin(0.5, n_eff)), b0_O2_ok=bool(b0["O2"] <= G0[task] + wbin(G0[task], n_groups)),
                     headroom_O3=o3 + 2 * wbin(o3, n_eff), headroom_O2=o2 + 2 * wbin(o2, n_groups), headroom_ok=bool(o3 + 2 * wbin(o3, n_eff) <= 1.0),
                     gap_ratio=wbin(o3, n_eff) / max(1.0 - o3, 1e-9), sem_floor=bool(fam["sem_ok"] == 1.0)))
    return out


def compare_C(task: str) -> dict:
    import json
    import os
    s = json.load(open(os.path.join(I.ROOT, "records", "eval_check", "summary.json")))["sets"][f"{task}|L1"]
    cw = s.get("comparison_with_comprehensive") or s["comparison"]
    items = EV.complex_eval(task)
    fit_items = sample_fit(task, "complex", 20000)
    table = role_table(fit_items)
    roles = roles_of(task, items, True)
    mask = np.ones(len(items), bool)
    rr = role_reader(task, items, mask, table, roles, False)
    fam_o3, fam_o2, fam_ce = s["comparison"]["m"], cw["g"], cw["ce"]
    Lc, o3, o2 = min(fam_ce, rr["O1"]), max(fam_o3, rr["O3"]), max(fam_o2, rr["O2"])
    return dict(task=task, family=dict(O1=fam_ce, O3=fam_o3, O2=fam_o2), role=rr, L_h=s["L_h"], L_c=Lc, O3_base=o3, O3_orig=o3 + wbin(o3, rr["n_eff"]),
                O2_base=o2, O2_orig=o2 + wbin(o2, rr["n_groups"]), n_marked=int(sum(it.marked for it in items)), n_groups=rr["n_groups"],
                role_table={r: v.tolist() for r, v in table.items()})


def nc_analytic(task: str, comp: dict) -> dict:
    return dict(NC1=dict(O1=comp["role"]["O1"], O2=comp["role"]["O2"], O3=comp["role"]["O3"]), NC2=dict(O1=comp["L_h"], O2=0.0, O3=1.0 / K[task] if task != "ref" else 0.5))


SIMPLE_MAX_LEN = dict(zen=24, excl=33, ref=31)


def c_lengths() -> dict:
    out = {}
    for t in LN.TASKS:
        items = [it for it in EV.complex_eval(t) if it.marked]
        L = [len(it.case.surface()) + 2 for it in items]
        out[t] = dict(n_marked=len(L), min=min(L), max=max(L), simple_max=SIMPLE_MAX_LEN[t], n_at_most_simple_max=int(sum(x <= SIMPLE_MAX_LEN[t] for x in L)))
    return out


def compare_C_key() -> dict:
    import random
    from ..eval import identify as ID
    from ..eval.run_eval_check import s2_docs
    from ..world import linked as L
    task = "ref"
    tables = get_tables()
    fit = RD.featurize(ID.fit_items(task, "", ID.N_STAR[task]), tables)
    all_items = EV.complex_eval(task)
    mask = EV.c_key_mask(all_items)
    items = [it for it, m in zip(all_items, mask) if m]
    pop_items = L.build_sets(random.Random(ID.pop_seed(task, "")), task, "", ID.N_POP, L.SPLIT_EVAL)
    res = ID.evaluate_set(task, "", tables, fit, items, pop_items, s2_docs())
    fe, fp = RD.featurize(items, tables), RD.featurize(pop_items, tables)
    fres = RD.evaluate_lookup(fit, fe, fp)
    members, _ = RD.split_members(fres)
    comp = RD.comprehensive(fit, fe, fres, members)
    cands = [v["gb"] for v in comp["readers"].values()] + [v["table"] for v in comp["readers"].values()]
    cr = res["criteria"]
    fam_o3 = cr["comparison"]["m"]
    fam_o2 = max([cr["comparison"]["g"]] + [c["g"] for c in cands])
    fam_ce = min([cr["comparison"]["ce"]] + [c["ce"] for c in cands])
    table = role_table(fit_items := sample_fit(task, "complex", 20000))
    rr = role_reader(task, items, np.ones(len(items), bool), table, roles_of(task, items, True), False)
    Lc, o3, o2 = min(fam_ce, rr["O1"]), max(fam_o3, rr["O3"]), max(fam_o2, rr["O2"])
    n_marked = int(sum(it.marked for it in items))
    return dict(task=task, subset="除く鍵を持つ問い", n_marked=n_marked, n_groups=rr["n_groups"], family=dict(O1=fam_ce, O3=fam_o3, O2=fam_o2), role=rr,
                L_h=float(np.log(2)), L_c=Lc, O3_base=o3, O3_orig=o3 + wbin(o3, rr["n_eff"]), O2_base=o2, O2_orig=o2 + wbin(o2, rr["n_groups"]),
                binomial_width=dict(O3=wbin(o3, rr["n_eff"]), O2=wbin(o2, rr["n_groups"])),
                s2=dict(best_g=res["s2"]["best_g"], best_m=res["s2"]["best_m"], min_ce=res["s2"]["min_ce"]),
                n_members=len(members), members=sorted(members), criteria_comparison=cr["comparison"], headroom=cr["headroom"], role_table={r: v.tolist() for r, v in table.items()})


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "key":
        out = dict(key=compare_C_key(), lengths=c_lengths())
        I.j_save(sys.argv[2], out)
        k = out["key"]
        print({x: (round(v, 4) if isinstance(v, float) else v) for x, v in k.items() if x in ("n_marked", "n_groups", "L_c", "L_h", "O3_orig", "O2_orig", "O3_base", "O2_base")}, out["lengths"])
        sys.exit(0)
    tables = get_tables()
    out = dict(S={}, C={})
    tasks = sys.argv[2].split(",") if len(sys.argv) > 2 else LN.TASKS
    for t in tasks:
        out["S"][t] = compare_S(t, tables)
        out["C"][t] = compare_C(t)
        print(t, "S b", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["S"][t]["sets"]["b"].items() if k in ("n_marked", "n_eff", "L_c", "L_h", "O3_orig", "O2_orig", "modal")}, flush=True)
    I.j_save(sys.argv[1], out)
