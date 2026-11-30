from __future__ import annotations

import hashlib
import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Any

from ..world import cases as C
from ..world import gen as G
from ..world import vocab as V
from . import docs as DOCS

TASKS = ("zen", "excl", "ref")
STAGES = ("plain", "simple", "complex")
YES, NO, UNK, AMB = C.YES, C.NO, C.UNK, C.AMB
PJ, AJ, FJ = V.PERSON_J, V.ANIMAL_J, V.FOOD_J
PROPS = ["大型", "小型", "高価", "安価", "甘口", "辛口"]
AXES2 = ["大きさ", "速さ"]
ROLE_PAIRS = [("neg", "pos"), ("pos", "neg"), ("neg", "none"), ("none", "neg"), ("pos", "none"), ("none", "pos")]
ROLE_ANS = {"neg": YES, "pos": NO, "none": UNK}
VERBS = ["食べる", "買う"]
SPLIT_EVAL, SPLIT_TRAIN, SPLIT_ACC = 0, 1, 2
REF_ROLE_W = {"later": 0.5, "earlier": 0.25, "none": 0.25}


@dataclass
class Item:
    task: str
    stage: str
    marked: bool
    ans: str
    role: str
    weight: float
    group: tuple
    content: tuple
    key: tuple | None
    case: C.Case
    meta: dict[str, Any] = field(default_factory=dict)
    level: int = 1
    variant: str = ""

    def prefix(self) -> list[str]:
        return [t.surf for t in self.case.toks[: self.case.q_end + 1]]

    def doc(self) -> list[str]:
        return self.case.surface(True)


def split_of_id(ident: Any) -> int:
    v = G.split_value(repr(ident))
    return SPLIT_EVAL if v < 25 else (SPLIT_TRAIN if v < 95 else SPLIT_ACC)


def split_of_complex(task: str, struct: tuple) -> int:
    return split_of_id((task,) + struct)


def complex_excl_struct(X, Y, A, B, pa, pb, rx, ry) -> tuple:
    ents = []
    for ax, prop, ra, rb in ((A, pa, rx[0], ry[0]), (B, pb, rx[1], ry[1])):
        ents.append((ax, prop if (ra != "none" or rb != "none") else None))
    per = sorted([(X, tuple(sorted(zip((A, B), rx)))), (Y, tuple(sorted(zip((A, B), ry))))])
    return (tuple(sorted(ents)), tuple(per))


def zen_contents(stage: str) -> list[tuple]:
    out = []
    for pair in itertools.combinations(sorted(PJ), 2):
        for actor in pair:
            for food in FJ:
                for verb in VERBS:
                    out.append(("zen", pair, actor, food, verb))
    return out


def excl_contents(stage: str) -> list[tuple]:
    out = []
    if stage == "plain":
        for a in AJ:
            for role in ("neg", "pos"):
                for axis in AXES2:
                    for mem in V.AXIS_MEMBERS[axis]:
                        out.append(("excl", ((a, role),), axis, mem))
        return out
    for pair in itertools.combinations(sorted(AJ), 2):
        for r1, r2 in itertools.permutations(("neg", "pos", "none"), 2):
            for axis in AXES2:
                for mem in V.AXIS_MEMBERS[axis]:
                    out.append(("excl", ((pair[0], r1), (pair[1], r2)), axis, mem))
    return out


def ref_contents(stage: str) -> list[tuple]:
    out = []
    for F in FJ:
        for verb in VERBS:
            for prop in PROPS:
                if stage == "plain":
                    for a in PJ:
                        out.append(("ref", a, a, F, verb, prop))
                else:
                    for x, y in itertools.permutations(PJ, 2):
                        out.append(("ref", x, y, F, verb, prop))
    return out


CONTENTS = dict(zen=zen_contents, excl=excl_contents, ref=ref_contents)


def key_of(content: tuple) -> tuple | None:
    task = content[0]
    if task == "zen":
        return (content[1], content[2])
    if task == "excl":
        return None
    if content[1] == content[2]:
        return None
    return (content[1], content[2])


def all_keys(task: str) -> list[tuple]:
    return sorted({key_of(c) for c in CONTENTS[task]("simple")}, key=repr)


def removed_keys(task: str) -> set[tuple]:
    if task == "excl":
        return set()
    ks = sorted(all_keys(task), key=lambda k: hashlib.sha256(repr(k).encode("utf-8")).hexdigest())
    return set(ks[: math.ceil(len(ks) / 4)])


_CACHE: dict = {}


def removed(task: str) -> set[tuple]:
    if ("rm", task) not in _CACHE:
        _CACHE[("rm", task)] = removed_keys(task)
    return _CACHE[("rm", task)]


def train_contents(task: str, stage: str) -> list[tuple]:
    k = ("tr", task, stage)
    if k not in _CACHE:
        rm = removed(task)
        _CACHE[k] = [c for c in CONTENTS[task](stage) if split_of_id(c) == SPLIT_TRAIN and (key_of(c) is None or key_of(c) not in rm)]
    return _CACHE[k]


def _case(sents, u, ans, key) -> C.Case:
    toks, q_end = C.compose(sents, u, ans)
    return C.Case("curr", 1, "", True, {}, toks, ans, q_end, key, {})


@dataclass
class Question:
    role: str
    weight: float
    sent: C.Sent
    ans_marked: str
    ans_unmarked: str
    meta: dict[str, Any]


@dataclass
class Group:
    task: str
    stage: str
    content: tuple
    key: tuple | None
    ctx_marked: list
    ctx_unmarked: list
    questions: list[Question]
    u: list[float]
    meta: dict[str, Any]

    def item(self, q: Question, marked: bool, answer: str | None = None) -> Item:
        ans = (q.ans_marked if marked else q.ans_unmarked) if answer is None else answer
        sents = (self.ctx_marked if marked else self.ctx_unmarked) + [q.sent]
        case = _case(sents, self.u, ans, repr((self.content, q.role)))
        meta = dict(self.meta)
        meta.update(q.meta)
        key = self.key
        if self.task == "excl":
            key = DOCS.doc_id(meta["facts"], meta["qsub"], meta["qprop"])
        return Item(self.task, self.stage, marked, ans, q.role, q.weight, (self.content, q.role), self.content, key, case, meta)


def _mk_zen(rng: random.Random, stage: str, content: tuple | None = None) -> Group:
    marker = rng.choice(["だけ", "のみ"])
    u = G.new_u(rng)
    if stage == "complex":
        while True:
            n = rng.choice([3, 4, 5])
            dom = rng.sample(PJ, n)
            actor = rng.choice(dom)
            food = rng.choice(FJ)
            if split_of_complex("zen", (tuple(sorted(dom)), actor, food)) == SPLIT_TRAIN:
                break
        verb = rng.choice(VERBS)
        other = VERBS[1 - VERBS.index(verb)]
        k = rng.randint(0, 12)
        dist = [(rng.choice(PJ), rng.choice(FJ)) for _ in range(k)]
        pos = rng.randrange(k + 1)
        cont = ("zen", tuple(sorted(dom)), actor, food)
        key = None
        ds = [C.s_event(p, f, other) for p, f in dist]
        member = rng.choice([x for x in dom if x != actor])
        out_p = rng.choice([x for x in PJ if x not in dom])
    else:
        cont = content
        _, pair, actor, food, verb = cont
        dom = list(pair)
        rng.shuffle(dom)
        dist, pos, ds = [], 0, []
        member = [x for x in pair if x != actor][0]
        out_p = rng.choice([x for x in PJ if x not in pair])
        key = key_of(cont)

    def ctx(marked: bool) -> list:
        main = C.s_event(actor, food, verb, marker if marked else None, "AOV")
        return [C.s_domp(dom)] + ds[:pos] + [main] + ds[pos:]
    meta = dict(dom=list(dom), dist=list(dist), actor=actor, food=food, foodmode=False, kind=verb, member=member, out_p=out_p, marker=marker)
    qs = []
    for role, p, am, au in (("actor", actor, YES, YES), ("member", member, NO, UNK), ("out", out_p, UNK, UNK)):
        qs.append(Question(role, 1.0, C.q_ev(p, food, verb), am, au, dict(qp=p)))
    if stage == "plain":
        qs = [qs[1]]
    return Group("zen", stage, cont, key, ctx(True), ctx(False), qs, u, meta)


def _mk_excl(rng: random.Random, stage: str, content: tuple | None = None) -> Group:
    u = G.new_u(rng)
    if stage == "complex":
        while True:
            A, B = rng.sample(AXES2, 2)
            X, Y = rng.sample(AJ, 2)
            rx, ry = rng.choice(ROLE_PAIRS), rng.choice(ROLE_PAIRS)
            mA, mB = list(V.AXIS_MEMBERS[A]), list(V.AXIS_MEMBERS[B])
            pa, pb = rng.choice(mA), rng.choice(mB)
            struct = complex_excl_struct(X, Y, A, B, pa, pb, rx, ry)
            if split_of_complex("excl", struct) == SPLIT_TRAIN:
                break
        roles = {X: rx, Y: ry}
        fl = []
        for sub in (X, Y):
            for prop, role in ((pa, roles[sub][0]), (pb, roles[sub][1])):
                if role != "none":
                    fl.append((sub, prop, role == "neg"))
        rng.shuffle(fl)
        frames = [(A, tuple(mA)), (B, tuple(mB))]
        rng.shuffle(frames)
        fs = [C.s_bel(s, p, neg) for s, p, neg in fl]
        ctx_m = [C.s_frame(a, list(m)) for a, m in frames] + fs
        ctx_u = list(fs)
        qs = []
        for qsub in (X, Y):
            for ai, (axis, mem, prop) in enumerate(((A, mA, pa), (B, mB, pb))):
                qprop = [m for m in mem if m != prop][0]
                role = roles[qsub][ai]
                if DOCS.allowed_for_learning(DOCS.doc_id(fl, qsub, qprop)):
                    qs.append(Question(role, 1.0, C.q_bel(qsub, qprop), ROLE_ANS[role], UNK, dict(qsub=qsub, qprop=qprop, axis=axis)))
        return Group("excl", stage, ("excl",) + struct, None, ctx_m, ctx_u, qs, u, dict(facts=list(fl), A=A, B=B, X=X, Y=Y))
    cont = content
    members = cont[1]
    axis, pa = cont[2], cont[3]
    mem = list(V.AXIS_MEMBERS[axis])
    qprop = [m for m in mem if m != pa][0]
    fl = [(a, pa, r == "neg") for a, r in members if r != "none"]
    rng.shuffle(fl)
    fs = [C.s_bel(s, p, neg) for s, p, neg in fl]
    ctx_m = [C.s_frame(axis, mem)] + fs
    qs = []
    for a, r in members:
        if DOCS.allowed_for_learning(DOCS.doc_id(fl, a, qprop)):
            qs.append(Question(r, 1.0, C.q_bel(a, qprop), ROLE_ANS[r], UNK, dict(qsub=a, qprop=qprop, axis=axis)))
    return Group("excl", stage, cont, None, ctx_m, list(fs), qs, u, dict(facts=list(fl), axis=axis))


def _mk_ref(rng: random.Random, stage: str, content: tuple | None = None) -> Group:
    u = G.new_u(rng)
    if stage == "complex":
        while True:
            n = rng.randint(3, 13)
            F = rng.choice(FJ)
            pool = rng.sample(PJ, len(PJ))
            x, y, z = pool.pop(), pool.pop(), pool.pop()
            i, j = sorted(rng.sample(range(n), 2))
            verb = rng.choice(VERBS)
            others = [k for k in range(n) if k not in (i, j)]
            zk = rng.choice(others)
            seq = []
            for k in range(n):
                if k == i:
                    seq.append((x, F))
                elif k == j:
                    seq.append((y, F))
                elif k == zk:
                    seq.append((z, rng.choice([f for f in FJ if f != F])))
                else:
                    seq.append((rng.choice(pool), rng.choice([f for f in FJ if f != F])))
            prop = rng.choice(PROPS)
            if split_of_complex("ref", (tuple(seq), prop)) == SPLIT_TRAIN and (x, y) not in removed("ref"):
                break
        cont = ("ref", tuple(seq), prop)
        key = None
    else:
        cont = content
        _, x, y, F, verb, prop = cont
        seq = [(x, F)] if stage == "plain" else [(x, F), (y, F)]
        z = rng.choice([p for p in PJ if p not in (x, y)])
        key = key_of(cont)
    evs = [C.s_event(a, f, verb) for a, f in seq]
    ctx_m = evs + [C.s_bel(F, prop, False, sono=True)]
    ctx_u = evs + [C.s_bel(F, prop, False, sono=False)]
    meta = dict(seq=list(seq), F=F, prop=prop, kind=verb)
    qs = [Question("later", REF_ROLE_W["later"], C.q_rel(y, verb, F, prop), YES, AMB, dict(qp=y)),
          Question("earlier", REF_ROLE_W["earlier"], C.q_rel(x, verb, F, prop), UNK, AMB, dict(qp=x)),
          Question("none", REF_ROLE_W["none"], C.q_rel(z, verb, F, prop), UNK, UNK, dict(qp=z))]
    if stage == "plain":
        qs = [qs[0]]
    return Group("ref", stage, cont, key, ctx_m, ctx_u, qs, u, meta)


def zen_range_group(rng: random.Random, dom_sizes: tuple[int, ...], dist_max: int, stage: str, dist_min: int = 0) -> Group:
    marker = rng.choice(["だけ", "のみ"])
    u = G.new_u(rng)
    n = rng.choice(dom_sizes)
    if n == 2:
        cs = train_contents("zen", "simple")
        cont = cs[rng.randrange(len(cs))]
        _, pair, actor, food, verb = cont
        dom = list(pair)
        rng.shuffle(dom)
    else:
        while True:
            dom = rng.sample(PJ, n)
            actor = rng.choice(dom)
            food = rng.choice(FJ)
            if split_of_complex("zen", (tuple(sorted(dom)), actor, food)) == SPLIT_TRAIN:
                break
        verb = rng.choice(VERBS)
        cont = ("zen", tuple(sorted(dom)), actor, food)
    other = VERBS[1 - VERBS.index(verb)]
    k = rng.randint(dist_min, dist_max)
    dist = [(rng.choice(PJ), rng.choice(FJ)) for _ in range(k)]
    pos = rng.randrange(k + 1)
    ds = [C.s_event(p, f, other) for p, f in dist]
    member = rng.choice([x for x in dom if x != actor])
    out_p = rng.choice([x for x in PJ if x not in dom])

    def ctx(marked: bool) -> list:
        main = C.s_event(actor, food, verb, marker if marked else None, "AOV")
        return [C.s_domp(dom)] + ds[:pos] + [main] + ds[pos:]
    meta = dict(dom=list(dom), dist=list(dist), actor=actor, food=food, kind=verb)
    qs = [Question(role, 1.0, C.q_ev(p, food, verb), am, au, dict(qp=p)) for role, p, am, au in (("actor", actor, YES, YES), ("member", member, NO, UNK), ("out", out_p, UNK, UNK))]
    return Group("zen", stage, cont, None, ctx(True), ctx(False), qs, u, meta)


def ref_range_group(rng: random.Random, n_max: int, stage: str, n_min: int = 2) -> Group:
    u = G.new_u(rng)
    n = rng.randint(n_min, n_max)
    if n == 2:
        cs = train_contents("ref", "simple")
        _, x, y, F, verb, prop = cs[rng.randrange(len(cs))]
        seq = [(x, F), (y, F)]
        z = rng.choice([p for p in PJ if p not in (x, y)])
    else:
        while True:
            F = rng.choice(FJ)
            pool = rng.sample(PJ, len(PJ))
            x, y, z = pool.pop(), pool.pop(), pool.pop()
            i, j = sorted(rng.sample(range(n), 2))
            verb = rng.choice(VERBS)
            zk = rng.choice([k for k in range(n) if k not in (i, j)])
            seq = []
            for k in range(n):
                if k == i:
                    seq.append((x, F))
                elif k == j:
                    seq.append((y, F))
                elif k == zk:
                    seq.append((z, rng.choice([f for f in FJ if f != F])))
                else:
                    seq.append((rng.choice(pool), rng.choice([f for f in FJ if f != F])))
            prop = rng.choice(PROPS)
            if split_of_complex("ref", (tuple(seq), prop)) == SPLIT_TRAIN and (x, y) not in removed("ref"):
                break
    evs = [C.s_event(a, f, verb) for a, f in seq]
    ctx_m = evs + [C.s_bel(F, prop, False, sono=True)]
    ctx_u = evs + [C.s_bel(F, prop, False, sono=False)]
    W = REF_ROLE_W
    qs = [Question("later", W["later"], C.q_rel(y, verb, F, prop), YES, AMB, dict(qp=y)),
          Question("earlier", W["earlier"], C.q_rel(x, verb, F, prop), UNK, AMB, dict(qp=x)),
          Question("none", W["none"], C.q_rel(z, verb, F, prop), UNK, UNK, dict(qp=z))]
    return Group("ref", stage, ("ref", tuple(seq), prop), None, ctx_m, ctx_u, qs, u, dict(seq=list(seq), F=F, prop=prop, kind=verb))


MID_RANGE = dict(zen=dict(dom_sizes=(2,), dist_max=3), ref=dict(n_max=5))
MID_MAKERS = dict(zen=zen_range_group, ref=ref_range_group)
# 結び付け段 ( 段 R1s ): 参照は出来事 3 件 ( 同じ食べ物 2 件と別の食べ物 1 件 )、全域は域 2 人と別の出来事 2 件。排他は単文の段の分布。
BIND_RANGE = dict(zen=dict(dom_sizes=(2,), dist_max=2, dist_min=2), ref=dict(n_max=3, n_min=3))


MAKERS = dict(zen=_mk_zen, excl=_mk_excl, ref=_mk_ref)


def make_group(rng: random.Random, task: str, stage: str) -> Group:
    if stage == "mid":
        if task == "excl":
            return make_group(rng, task, "simple")
        return MID_MAKERS[task](rng, stage=stage, **MID_RANGE[task])
    if stage == "bind":
        if task == "excl":
            return make_group(rng, task, "simple")
        return MID_MAKERS[task](rng, stage=stage, **BIND_RANGE[task])
    if task == "excl":
        while True:
            if stage == "complex":
                g = MAKERS[task](rng, stage)
            else:
                cs = CONTENTS["excl"](stage)
                g = MAKERS[task](rng, stage, cs[rng.randrange(len(cs))])
            if g.questions:
                return g
    if stage == "complex":
        return MAKERS[task](rng, stage)
    cs = train_contents(task, stage)
    return MAKERS[task](rng, stage, cs[rng.randrange(len(cs))])


def pick_question(rng: random.Random, g: Group) -> Question:
    ws = [q.weight for q in g.questions]
    return rng.choices(g.questions, weights=ws)[0]


def sample_item(rng: random.Random, task: str, stage: str, marked: bool | None = None) -> Item:
    g = make_group(rng, task, stage)
    q = pick_question(rng, g)
    return g.item(q, rng.random() < 0.5 if marked is None else marked)


def sample_pair(rng: random.Random, task: str, stage: str) -> tuple[list[str], list[str]] | None:
    if stage == "plain":
        return None
    g = make_group(rng, task, stage)
    while len(g.questions) < 2:
        g = make_group(rng, task, stage)
    marked = rng.random() < 0.5
    order = list(range(len(g.questions)))
    rng.shuffle(order)
    qa, qb = order[0], order[1]
    for q2 in order[1:]:
        if g.questions[order[0]].ans_marked != g.questions[q2].ans_marked:
            qb = q2
            break
    a, b = g.item(g.questions[qa], marked), g.item(g.questions[qb], marked)
    return a.prefix(), b.prefix()


def doc_ids(it: Item) -> list[int]:
    return G.to_ids(it.doc())
