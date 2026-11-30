from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

import numpy as np

from ..world import cases as C
from ..world import gen as G
from ..world import vocab as V
from . import docs as DOCS
from . import learn as LN

ANS = ["はい", "いいえ", "わかりません", "どちらとも読めます"]
ANS_IDX = {a: i for i, a in enumerate(ANS)}
YES, NO, UNK, AMB = C.YES, C.NO, C.UNK, C.AMB


def _rng(content: tuple) -> random.Random:
    return random.Random(int(hashlib.sha256(repr(("eval", content)).encode("utf-8")).hexdigest()[:16], 16))


def _case(sents, u, ans, key) -> C.Case:
    toks, q_end = C.compose(sents, u, ans)
    return C.Case("curr", 1, "", True, {}, toks, ans, q_end, key, {})


def _items(task: str, stage: str, content: tuple, ctx_m: list, ctx_u: list, qs: list, u: list, key, meta: dict, subset: str) -> list[LN.Item]:
    out = []
    for role, w, sent, am, au, qm in qs:
        for marked in (True, False):
            ans = am if marked else au
            sents = (ctx_m if marked else ctx_u) + [sent]
            case = _case(sents, u, ans, repr((content, role)))
            m = dict(meta)
            m.update(qm)
            m["subset"] = subset
            out.append(LN.Item(task, stage, marked, ans, role, w, content, content, key, case, m))
    return out


def group_zen(content: tuple, stage: str, subset: str) -> list[LN.Item]:
    rng = _rng(content)
    _, pair, actor, food, verb = content
    dom = list(pair)
    rng.shuffle(dom)
    marker = rng.choice(["だけ", "のみ"])
    member = [x for x in pair if x != actor][0]
    out_p = rng.choice([x for x in LN.PJ if x not in pair])
    u = G.new_u(rng)
    ctx = lambda mk: [C.s_domp(dom), C.s_event(actor, food, verb, marker if mk else None, "AOV")]
    qs = [("actor", 1.0, C.q_ev(actor, food, verb), YES, YES, dict(qp=actor)),
          ("member", 1.0, C.q_ev(member, food, verb), NO, UNK, dict(qp=member)),
          ("out", 1.0, C.q_ev(out_p, food, verb), UNK, UNK, dict(qp=out_p))]
    if stage == "plain":
        qs = [qs[1]]
    meta = dict(dom=list(dom), dist=[], actor=actor, food=food, foodmode=False, kind=verb, marker=marker)
    return _items("zen", stage, content, ctx(True), ctx(False), qs, u, LN.key_of(content), meta, subset)


def doc_items(d: tuple, info: tuple, stage: str, subset: str) -> list[LN.Item]:
    ans, facts, qsub, qprop, axis, pa, role = info
    rng = _rng(d)
    mem = list(V.AXIS_MEMBERS[axis])
    fl = list(facts)
    rng.shuffle(fl)
    fs = [C.s_bel(s_, p, neg) for s_, p, neg in fl]
    u = G.new_u(rng)
    qs = [(role, 1.0, C.q_bel(qsub, qprop), ans, UNK, dict(qsub=qsub, qprop=qprop, axis=axis))]
    meta = dict(facts=list(fl), axis=axis)
    its = _items("excl", stage, d, [C.s_frame(axis, mem)] + fs, list(fs), qs, u, d, meta, subset)
    ctx = tuple(sorted(facts))
    for it in its:
        it.group = ctx
    return its


def group_ref(content: tuple, stage: str, subset: str) -> list[LN.Item]:
    rng = _rng(content)
    _, x, y, F, verb, prop = content
    seq = [(x, F)] if stage == "plain" else [(x, F), (y, F)]
    cands = [p for p in LN.PJ if p not in (x, y)]
    z = cands[int(hashlib.sha256(repr(content).encode("utf-8")).hexdigest(), 16) % len(cands)]
    evs = [C.s_event(a, f, verb) for a, f in seq]
    u = G.new_u(rng)
    W = LN.REF_ROLE_W
    qs = [("later", W["later"], C.q_rel(y, verb, F, prop), YES, AMB, dict(qp=y)),
          ("earlier", W["earlier"], C.q_rel(x, verb, F, prop), UNK, AMB, dict(qp=x)),
          ("none", W["none"], C.q_rel(z, verb, F, prop), UNK, UNK, dict(qp=z))]
    if stage == "plain":
        qs = [qs[0]]
    meta = dict(seq=list(seq), F=F, prop=prop, kind=verb)
    return _items("ref", stage, content, evs + [C.s_bel(F, prop, False, sono=True)], evs + [C.s_bel(F, prop, False, sono=False)], qs, u, LN.key_of(content), meta, subset)


GROUP = dict(zen=group_zen, ref=group_ref)


def simple_contents(task: str) -> dict[str, list]:
    if task == "excl":
        U, sb = DOCS.universe(), DOCS.sb_docs()
        b = sorted(sb, key=DOCS.sha)
        a = [d for d in sorted(U, key=DOCS.sha) if d not in sb and DOCS.split_of_doc(d) == 0]
        acc = [d for d in sorted(U, key=DOCS.sha) if d not in sb and DOCS.split_of_doc(d) == 2]
        return dict(a=a, b=b, acc=acc)
    rm = LN.removed(task)
    allc = LN.CONTENTS[task]("simple")
    b = [c for c in allc if LN.key_of(c) in rm]
    a = [c for c in allc if LN.key_of(c) not in rm and LN.split_of_id(c) == LN.SPLIT_EVAL]
    acc = [c for c in allc if LN.key_of(c) not in rm and LN.split_of_id(c) == LN.SPLIT_ACC]
    return dict(a=a, b=b, acc=acc)


def _mid_rng(content: tuple, n: int) -> random.Random:
    return random.Random(int(hashlib.sha256(repr(("mid", content, n)).encode("utf-8")).hexdigest()[:16], 16))


def group_zen_mid(content: tuple, n_extra: int) -> list[LN.Item]:
    rng = _mid_rng(content, n_extra)
    _, pair, actor, food, verb = content
    dom = list(pair)
    rng.shuffle(dom)
    marker = rng.choice(["だけ", "のみ"])
    member = [x for x in pair if x != actor][0]
    out_p = rng.choice([x for x in LN.PJ if x not in pair])
    other = LN.VERBS[1 - LN.VERBS.index(verb)]
    dist = [(rng.choice(LN.PJ), rng.choice(LN.FJ)) for _ in range(n_extra)]
    pos = rng.randrange(n_extra + 1)
    ds = [C.s_event(p, f, other) for p, f in dist]
    u = G.new_u(rng)

    def ctx(mk):
        main = C.s_event(actor, food, verb, marker if mk else None, "AOV")
        return [C.s_domp(dom)] + ds[:pos] + [main] + ds[pos:]
    qs = [("actor", 1.0, C.q_ev(actor, food, verb), YES, YES, dict(qp=actor)),
          ("member", 1.0, C.q_ev(member, food, verb), NO, UNK, dict(qp=member)),
          ("out", 1.0, C.q_ev(out_p, food, verb), UNK, UNK, dict(qp=out_p))]
    meta = dict(dom=list(dom), dist=list(dist), actor=actor, food=food, foodmode=False, kind=verb, marker=marker, n_extra=n_extra, pos=pos, member=member, out_p=out_p)
    return _items("zen", "mid", content + (("m", n_extra),), ctx(True), ctx(False), qs, u, LN.key_of(content), meta, "m")


def mid_event_count(content: tuple) -> int:
    return 3 + int(hashlib.sha256(repr(("mid-n", content)).encode("utf-8")).hexdigest(), 16) % 3


def group_ref_mid(content: tuple) -> list[LN.Item]:
    n = mid_event_count(content)
    rng = _mid_rng(content, n)
    _, x, y, F, verb, prop = content
    cands = [p for p in LN.PJ if p not in (x, y)]
    z = cands[int(hashlib.sha256(repr(content).encode("utf-8")).hexdigest(), 16) % len(cands)]
    i, j = sorted(rng.sample(range(n), 2))
    zk = rng.choice([k for k in range(n) if k not in (i, j)])
    pool = [p for p in LN.PJ if p not in (x, y, z)]
    seq = []
    for k in range(n):
        if k == i:
            seq.append((x, F))
        elif k == j:
            seq.append((y, F))
        elif k == zk:
            seq.append((z, rng.choice([f for f in LN.FJ if f != F])))
        else:
            seq.append((rng.choice(pool), rng.choice([f for f in LN.FJ if f != F])))
    evs = [C.s_event(a, f, verb) for a, f in seq]
    u = G.new_u(rng)
    W = LN.REF_ROLE_W
    qs = [("later", W["later"], C.q_rel(y, verb, F, prop), YES, AMB, dict(qp=y)),
          ("earlier", W["earlier"], C.q_rel(x, verb, F, prop), UNK, AMB, dict(qp=x)),
          ("none", W["none"], C.q_rel(z, verb, F, prop), UNK, UNK, dict(qp=z))]
    meta = dict(seq=list(seq), F=F, prop=prop, kind=verb, n_events=n, x=i, y=j, typ="D", pq=zk)
    return _items("ref", "mid", content, evs + [C.s_bel(F, prop, False, sono=True)], evs + [C.s_bel(F, prop, False, sono=False)], qs, u, LN.key_of(content), meta, "m")


def build_mid(task: str) -> list[LN.Item]:
    if task == "excl":
        return []
    out = []
    for c in simple_contents(task)["b"]:
        if task == "zen":
            for n in (1, 2, 3):
                out += group_zen_mid(c, n)
        else:
            out += group_ref_mid(c)
    return out


def plain_validation_contents(task: str) -> list:
    if task == "excl":
        return [d for d in sorted(DOCS.plain_universe(), key=DOCS.sha) if DOCS.split_of_doc(d) == 0]
    rm = LN.removed(task)
    return [c for c in LN.CONTENTS[task]("plain") if LN.split_of_id(c) == LN.SPLIT_EVAL and (LN.key_of(c) is None or LN.key_of(c) not in rm)]


def _build(task: str, c, stage: str, sub: str) -> list[LN.Item]:
    if task == "excl":
        info = (DOCS.universe() if stage == "simple" else DOCS.plain_universe())[c]
        return doc_items(c, info, stage, sub)
    return GROUP[task](c, stage, sub)


def build_simple(task: str) -> list[LN.Item]:
    cs = simple_contents(task)
    out = []
    for sub in ("a", "b"):
        for c in cs[sub]:
            out += _build(task, c, "simple", sub)
    return out


def build_simple_acceptance(task: str) -> list[LN.Item]:
    out = []
    for c in simple_contents(task)["acc"]:
        out += _build(task, c, "simple", "acc")
    return out


def build_plain_validation(task: str) -> list[LN.Item]:
    out = []
    for c in plain_validation_contents(task):
        out += _build(task, c, "plain", "val")
    return out


def complex_eval(task: str) -> list:
    from ..run import ident as I
    return I.eval_items(100, task)


def complex_acceptance(task: str, n_groups: int = 100) -> list:
    import random as _r
    from ..world import linked as L
    items = L.build_sets(_r.Random(515 + len(task)), task, "", 400, L.SPLIT_ACC)
    if task == "ref":
        rm = LN.removed("ref")
        keep = []
        for it in items:
            seq, F = it.meta["seq"], it.meta["F"]
            same = [a for a, f in seq if f == F]
            if (same[0], same[1]) not in rm:
                keep.append(it)
        items = keep
    groups, out = [], []
    seen = set()
    for it in items:
        if it.group not in seen:
            if len(seen) >= n_groups:
                continue
            seen.add(it.group)
        out.append(it)
    return out


def c_key_mask(items: list) -> np.ndarray:
    rm = LN.removed("ref")
    out = np.zeros(len(items), bool)
    for i, it in enumerate(items):
        same = [a for a, f in it.meta["seq"] if f == it.meta["F"]]
        out[i] = (same[0], same[1]) in rm
    return out


@dataclass
class EvalSet:
    name: str
    task: str
    items: list
    y: np.ndarray
    marked: np.ndarray
    w: np.ndarray
    gid: np.ndarray
    n_groups: int
    subset: np.ndarray
    ids: list = field(default_factory=list)
    flags_pre: list | None = None

    @property
    def n_eff(self) -> float:
        w = self.w[self.marked]
        return float(w.sum() ** 2 / (w ** 2).sum())


def make_evalset(name: str, task: str, items: list, prefix_ids) -> EvalSet:
    y = np.array([ANS_IDX[it.ans] for it in items])
    marked = np.array([it.marked for it in items])
    w = np.array([getattr(it, "weight", 1.0) for it in items], dtype=float)
    gmap: dict = {}
    gid = np.array([gmap.setdefault(it.group, len(gmap)) for it in items])
    subset = np.array([it.meta.get("subset", "") if hasattr(it, "meta") else "" for it in items])
    return EvalSet(name, task, items, y, marked, w, gid, len(gmap), subset, [prefix_ids(it) for it in items])


def prefix_ids_item(it) -> list[int]:
    if hasattr(it, "stage"):
        return [V.ID[V.BOS]] + V.encode(it.prefix())
    from ..run import ident as I
    return I.prefix_ids(it)
