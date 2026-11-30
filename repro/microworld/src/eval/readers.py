from __future__ import annotations

import collections
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from ..reader import semantic as S
from ..reader import stages as ST
from ..world import linked as L
from ..world import vocab as V

ANSID = {a: i for i, a in enumerate(L.ANS)}
NA = len(L.ANS)
K_OF = {"zen": 3, "excl": 3, "ref": 2}
G0 = {"zen": 1 / 6, "excl": 1 / 4, "ref": 1 / 2}
B0_VARS = dict(zen=("marked", "variant", "domain_size", "n_extra_events"),
               excl=("marked", "variant", "axis", "n_facts", "n_negative_facts"),
               ref=("marked", "variant", "n_events"))
B1_VARS = dict(zen=("total_mentions", "last_mentioned", "domain_size"),
               excl=("axis", "n_facts", "own_fact_1_polarity", "own_fact_1_position", "own_fact_2_polarity", "own_fact_2_position"),
               ref=("n_events", "position", "from_end", "mentions"))
B1X_VARS = dict(zen=("extra_mentions", "last_mentioned", "domain_size"))


def wbin(p: float, n: int) -> float:
    return 1.645 * math.sqrt(max(p * (1 - p), 0.0) / max(n, 1))


class Interner:
    def __init__(self) -> None:
        self.d: dict = {}

    def __call__(self, x) -> int:
        if x not in self.d:
            self.d[x] = len(self.d)
        return self.d[x]


INT = Interner()


def _ctx_syms(case) -> list[str]:
    qs = [i for i, t in enumerate(case.toks) if t.stype.startswith("Q")]
    sy = [t.sym for t in case.toks]
    return sy[:qs[0]] if qs else sy


def b0_vars(it: L.Item) -> tuple:
    m = it.meta
    if it.task == "zen":
        return (len(m["dom"]), len(m["dist"]))
    if it.task == "ref":
        return (len(m["seq"]),)
    pol = [int(n_) for _, _, n_ in m["facts"]]
    return (0 if m["axis"] == "大きさ" else 1, len(pol), sum(pol))


def b1_vars(it: L.Item) -> tuple:
    m = it.meta
    sy = _ctx_syms(it.case)
    if it.task == "zen":
        qp = m["qp"]
        pool = V.FOOD_J if m["foodmode"] else V.PERSON_J
        ents = [x for x in sy if x in pool]
        return (min(sy.count(qp), 6), int(ents[-1] == qp), len(m["dom"]))
    if it.task == "ref":
        seq, qp = m["seq"], m["qp"]
        n = len(seq)
        i = [k for k, (a, _) in enumerate(seq) if a == qp][0]
        return (n, i, n - 1 - i, sy.count(qp))
    fl, q = m["facts"], m["qsub"]
    mine = [(int(n_), k) for k, (s_, p, n_) in enumerate(fl) if s_ == q]
    a = (mine + [(-1, -1), (-1, -1)])[:2]
    return (0 if m["axis"] == "大きさ" else 1, len(fl), a[0][0], a[0][1], a[1][0], a[1][1])


def b1x_vars(it: L.Item) -> tuple:
    m = it.meta
    sy = _ctx_syms(it.case)
    qp = m["qp"]
    pool = V.FOOD_J if m["foodmode"] else V.PERSON_J
    ents = [x for x in sy if x in pool]
    ev = sum(1 for p, f in m["dist"] if (f if m["foodmode"] else p) == qp)
    return (ev, int(ents[-1] == qp), len(m["dom"]))


def cheap_vars(it: L.Item) -> tuple:
    toks = it.case.toks
    qs = [i for i, tk in enumerate(toks) if tk.stype.startswith("Q")]
    q0 = qs[0] if qs else len(toks)
    nsent = sum(1 for tk in toks[:q0] if tk.sym == "。")
    qlen = len(toks) - q0
    m = it.meta
    who = m["qsub"] if it.task == "excl" else m["qp"]
    surf_q = next((tk.surf for tk in toks[q0:] if tk.sym == who), "")
    if it.task == "zen":
        prop = m["food"]
    elif it.task == "ref":
        prop = m["prop"]
    else:
        prop = m["qprop"]
    return (q0, nsent, qlen, INT(("who", who)), len(who), INT(("surf", surf_q)), len(surf_q), INT(("prop", prop)))


@dataclass
class Feat:
    task: str
    n: int
    marked: np.ndarray
    ans: np.ndarray
    gid: np.ndarray
    n_groups: int
    base: np.ndarray
    b1: np.ndarray
    b1x: np.ndarray | None
    cheap: np.ndarray
    so: dict[str, np.ndarray]
    s_names: tuple[str, ...]
    b_o: tuple[str, ...]
    sem_ok: np.ndarray
    typ: np.ndarray | None = None


def featurize(items: list[L.Item], tables, variant_code: int = 0) -> Feat:
    task = items[0].task
    n = len(items)
    gmap: dict = {}
    gid = np.array([gmap.setdefault(it.group, len(gmap)) for it in items])
    marked = np.array([it.marked for it in items])
    ans = np.array([ANSID[it.ans] for it in items])
    base = np.array([[int(it.marked), variant_code] + list(b0_vars(it)) for it in items])
    b1 = np.array([b1_vars(it) for it in items])
    b1x = np.array([b1x_vars(it) for it in items]) if task == "zen" else None
    cheap = np.array([cheap_vars(it) for it in items])
    outs, ok = [], []
    for it in items:
        a, tr, tk = S.read_with_trace(tables, [t.surf for t in it.case.toks[: it.case.q_end + 1]])
        outs.append(tr.outputs())
        ok.append(a == it.ans)
    names = tuple(sorted(outs[0]))
    bo = tuple(sorted(x.name for x in tr.nodes if x.out and x.other))
    so = {k: np.array([INT(("v", o[k])) for o in outs]) for k in names}
    return Feat(task, n, marked, ans, gid, len(gmap), base, b1, b1x, cheap, so, names, bo, np.array(ok))


def _codes(fit_cols: np.ndarray, ev_cols: np.ndarray):
    both = np.vstack([fit_cols, ev_cols])
    _, inv = np.unique(both, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    return inv[: len(fit_cols)], inv[len(fit_cols):]


def table_reader(fit: Feat, ev: Feat, fit_cols: np.ndarray, ev_cols: np.ndarray) -> dict:
    cf, ce_ = _codes(fit_cols, ev_cols)
    nk = int(max(cf.max(), ce_.max())) + 1
    cnt = np.zeros((nk, NA))
    np.add.at(cnt, (cf, fit.ans), 1)
    glob = {m: np.bincount(fit.ans[fit.marked == m], minlength=NA) for m in (True, False)}
    tot = cnt.sum(1)
    pred = np.where(tot[ce_] > 0, cnt[ce_].argmax(1), 0)
    for m in (True, False):
        sel = (tot[ce_] == 0) & (ev.marked == m)
        pred[sel] = int(np.argmax(glob[m]))
    K = K_OF[ev.task]
    mk = ev.marked
    pa = (cnt[ce_[mk], ev.ans[mk]] + 0.5) / (tot[ce_[mk]] + 0.5 * K)
    ce = float(-np.log(pa).mean())
    return _summ(ev, pred, ce)


def _summ(ev: Feat, pred: np.ndarray, ce: float) -> dict:
    mk = ev.marked
    m = float((pred[mk] == ev.ans[mk]).mean())
    wrong = np.bincount(ev.gid, weights=(pred != ev.ans).astype(float), minlength=ev.n_groups)
    return dict(m=m, g=float((wrong == 0).mean()), ce=ce, mismatch=int((pred != ev.ans).sum()))


def reader_columns(f: Feat, sub: tuple[str, ...], cue: str) -> np.ndarray:
    cols = [f.base] + [f.so[s][:, None] for s in sub]
    if cue == "b1":
        cols.append(f.b1)
    elif cue == "b1x":
        cols.append(f.b1x)
    return np.hstack(cols)


def reader_specs(task: str, s_names: tuple[str, ...]) -> list[tuple[str, tuple[str, ...], str]]:
    cues = ["none", "b1"] + (["b1x"] if task == "zen" else [])
    out = []
    for r in range(0, len(s_names) + 1):
        for sub in itertools.combinations(s_names, r):
            for cue in cues:
                if r == 0 and cue == "none":
                    out.append(("B0", sub, cue))
                elif r == 0:
                    out.append((cue.upper() if cue == "b1x" else "B1", sub, cue))
                else:
                    out.append((f"S:{'+'.join(sub)}+{cue}", sub, cue))
    return out


def determinism_mismatch(cols: np.ndarray, ans: np.ndarray) -> int:
    _, inv = np.unique(cols, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.zeros((int(inv.max()) + 1, NA))
    np.add.at(cnt, (inv, ans), 1)
    return int((cnt.sum(1) - cnt.max(1)).sum())


def evaluate_lookup(fit: Feat, ev: Feat, pop: Feat | None = None) -> dict:
    s_names = fit.s_names
    res = {}
    for name, sub, cue in reader_specs(fit.task, s_names):
        r = table_reader(fit, ev, reader_columns(fit, sub, cue), reader_columns(ev, sub, cue))
        if pop is not None:
            cf, cp = reader_columns(fit, sub, cue), reader_columns(pop, sub, cue)
            mk = np.concatenate([fit.marked, pop.marked])
            r["pop_mismatch"] = determinism_mismatch(np.vstack([cf, cp])[mk], np.concatenate([fit.ans, pop.ans])[mk])
        r["sub"] = list(sub)
        r["cue"] = cue
        res[name] = r
    return res


def split_members(res: dict, require_pop: bool = True) -> tuple[dict, list[str]]:
    members, removed = {}, []
    for k, r in res.items():
        if k in ("B0", "B1", "B1X"):
            continue
        if require_pop and r.get("pop_mismatch", 1) == 0:
            removed.append(k)
        else:
            members[k] = r
    return members, removed


def best(res: dict, names: list[str] | None = None) -> dict:
    ks = names or list(res)
    return dict(m=max(res[k]["m"] for k in ks), g=max(res[k]["g"] for k in ks), ce=min(res[k]["ce"] for k in ks),
                argmax_g=max(ks, key=lambda k: res[k]["g"]), argmin_ce=min(ks, key=lambda k: res[k]["ce"]))


def _gb_table(fit: Feat, ev: Feat, cols_f: np.ndarray, cols_e: np.ndarray, max_iter: int = 80) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    tb = table_reader(fit, ev, cols_f, cols_e)
    clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=31, random_state=0, early_stopping=False)
    clf.fit(cols_f.astype(float), fit.ans)
    P = clf.predict_proba(cols_e.astype(float))
    cls = list(clf.classes_)
    pred = np.array([cls[i] for i in P.argmax(1)])
    idx = np.array([cls.index(a) if a in cls else -1 for a in ev.ans])
    p = np.where(idx >= 0, P[np.arange(ev.n), np.maximum(idx, 0)], 1e-6)
    ce = float(-np.log(np.maximum(p[ev.marked], 1e-6)).mean())
    return dict(gb=_summ(ev, pred, ce), table=tb)


def comprehensive(fit: Feat, ev: Feat, res: dict, members: dict, max_iter: int = 80) -> dict:
    out = {}
    for k, r in members.items():
        cols_f = np.hstack([reader_columns(fit, tuple(r["sub"]), r["cue"]), fit.cheap])
        cols_e = np.hstack([reader_columns(ev, tuple(r["sub"]), r["cue"]), ev.cheap])
        out[k] = _gb_table(fit, ev, cols_f, cols_e, max_iter)
    allv = {}
    for cue in ("b1",) + (("b1x",) if fit.task == "zen" else ()):
        sub = tuple(fit.s_names)
        cf = np.hstack([reader_columns(fit, sub, cue), fit.cheap])
        ce_ = np.hstack([reader_columns(ev, sub, cue), ev.cheap])
        allv[cue] = _gb_table(fit, ev, cf, ce_, max_iter)
    return dict(readers=out, all_features=allv, n_members=len(members))


def s2_train_predict(train_docs, eval_items: list[L.Item], seeds=(0, 1, 2, 3, 4, 5), epochs: int = 4) -> dict:
    import torch
    from . import surface_reference as SR
    from ..world.corpus import ids_prefix
    ids = [ids_prefix(it.case) for it in eval_items]
    ans = np.array([ANSID[it.ans] for it in eval_items])
    marked = np.array([it.marked for it in eval_items])
    gmap: dict = {}
    gid = np.array([gmap.setdefault(it.group, len(gmap)) for it in eval_items])
    out = []
    for sd in seeds:
        clf, _ = SR.train(train_docs, epochs=epochs, seed=sd)
        with torch.no_grad():
            logits = torch.cat([clf([SR.feature_ids(p) for p in ids[s: s + 512]]) for s in range(0, len(ids), 512)])
        lp = torch.log_softmax(logits, -1).numpy()
        pred = lp.argmax(1)
        ce = float(-lp[np.arange(len(ans))[marked], ans[marked]].mean())
        wrong = np.bincount(gid, weights=(pred != ans).astype(float), minlength=len(gmap))
        out.append(dict(seed=sd, m=float((pred[marked] == ans[marked]).mean()), g=float((wrong == 0).mean()), ce=ce))
    return dict(runs=out, best_g=max(r["g"] for r in out), best_m=max(r["m"] for r in out), min_ce=min(r["ce"] for r in out),
                mean_g=sum(r["g"] for r in out) / len(out), mean_m=sum(r["m"] for r in out) / len(out))
