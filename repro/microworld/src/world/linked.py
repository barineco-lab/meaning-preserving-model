from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any

from . import cases as C
from . import gen as G
from . import vocab as V

PJ, AJ, FJ = V.PERSON_J, V.ANIMAL_J, V.FOOD_J
ANS = ["はい", "いいえ", "わかりません", "どちらとも読めます"]
SPLIT_EVAL, SPLIT_TRAIN, SPLIT_ACC = 0, 1, 2
ROLE_PAIRS = [("neg", "pos"), ("pos", "neg"), ("neg", "none"), ("none", "neg"), ("pos", "none"), ("none", "pos")]
REF_PROPS = ["大型", "小型", "高価", "安価", "甘口", "辛口"]
REF_N = (10, 11, 12, 13)
TASKS = ("zen", "excl", "ref")
VARIANTS = {"zen": ("", "V1", "V2", "V3"), "excl": ("", "V1", "V2", "V3"), "ref": ("", "V1", "V2")}
QUESTIONS = {"zen": 3, "excl": 4, "ref": 2}
G0 = {("zen", ""): 1 / 6, ("excl", ""): 1 / 4, ("ref", ""): 1 / 2}

_WEIGHTS: dict[int, list] | None = None


def ref_weights() -> dict[int, list]:
    global _WEIGHTS
    if _WEIGHTS is None:
        p = os.path.join(os.path.dirname(__file__), "..", "data", "ref_weights.json")
        _WEIGHTS = {int(k): [(tuple(c), w) for c, w in v] for k, v in json.load(open(p)).items()}
    return _WEIGHTS


@dataclass
class Item:
    task: str
    level: int
    variant: str
    marked: bool
    ans: str
    group: tuple
    content: tuple
    case: C.Case
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return self.case.content_key


def split_key(content: tuple) -> str:
    return repr((content[0],) + tuple(content[2:]))


def split_of_content(content: tuple) -> int:
    v = G.split_value(split_key(content))
    return SPLIT_EVAL if v < 25 else (SPLIT_TRAIN if v < 95 else SPLIT_ACC)


def content_hash(content: tuple) -> int:
    return int(hashlib.sha256(split_key(content).encode("utf-8")).hexdigest(), 16)


def _mk(task, level, variant, marked, case, gkey, content, meta) -> Item:
    return Item(task, level, variant, marked, case.answer, gkey, content, case, meta)


def _case(task, level, variant, marked, sents, u, ans, key) -> C.Case:
    toks, q_end = C.compose(sents, u, ans)
    return C.Case(task, level, variant, marked, {}, toks, ans, q_end, key, {"sents": sents, "u": u})


def zen_group(rng: random.Random, variant: str = ""):
    foodmode = variant == "V2"
    kind = "買う" if variant == "V1" else "食べる"
    extra_kind = "食べる" if variant == "V1" else "買う"
    order = "OAV" if variant == "V3" else "AOV"
    marker = rng.choice(["だけ", "のみ"])
    u = G.new_u(rng)
    cs = [rng.choice([2, 3, 4, 5]) for _ in range(3)]
    ex = (cs[0] - 2, cs[1] - 1, cs[2])
    if foodmode:
        actor = rng.choice(PJ)
        dom = rng.sample(FJ, 3)
        eaten = rng.choice(dom)
        member = rng.choice([f for f in dom if f != eaten])
        out_p = rng.choice([f for f in FJ if f not in dom])
        roles3 = (eaten, member, out_p)
        extra = dict(zip(roles3, ex))
        dist = [(rng.choice(PJ), f) for f, k in extra.items() for _ in range(k)]
        content = ("zen", variant, tuple(sorted(dom)), actor, eaten)
        gkey = content + (member, out_p, tuple(dist))
    else:
        n = rng.choice([3, 4, 5])
        dom = rng.sample(PJ, n)
        actor = rng.choice(dom)
        member = rng.choice([x for x in dom if x != actor])
        out_p = rng.choice([x for x in PJ if x not in dom])
        eaten = rng.choice(FJ)
        roles3 = (actor, member, out_p)
        extra = dict(zip(roles3, ex))
        dist = [(p, rng.choice(FJ)) for p, k in extra.items() for _ in range(k)]
        content = ("zen", variant, tuple(sorted(dom)), actor, eaten)
        gkey = content + (member, out_p, tuple(dist))
    rng.shuffle(dist)
    present = [r for r in roles3 if extra[r] >= 1]
    if present:
        lastp = rng.choice(present)
        key_of = (lambda e: e[1]) if foodmode else (lambda e: e[0])
        idx = [i for i, e in enumerate(dist) if key_of(e) == lastp]
        j = rng.choice(idx)
        dist.append(dist.pop(j))
    pos = rng.randrange(len(dist) + 1)
    gkey = gkey[:-1] + (tuple(dist), pos)
    qs = [(roles3[0], "はい", "はい"), (roles3[1], "いいえ", "わかりません"), (roles3[2], "わかりません", "わかりません")]
    items = []
    for qv, am, au in qs:
        for marked, ans in ((True, am), (False, au)):
            if foodmode:
                ds = [C.s_event(p, f, "買う", None, "AOV") for p, f in dist]
                main = C.s_event(actor, eaten, "食べる", marker if marked else None, "AOV", objmark=True)
                sents = [C.s_domf(actor, dom)] + ds[:pos] + [main] + ds[pos:] + [C.q_ev(actor, qv, "食べる")]
            else:
                ds = [C.s_event(p, f, extra_kind, None, "AOV") for p, f in dist]
                main = C.s_event(actor, eaten, kind, marker if marked else None, order)
                sents = [C.s_domp(dom)] + ds[:pos] + [main] + ds[pos:] + [C.q_ev(qv, eaten, kind)]
            case = _case("zen", 1 if variant == "" else 3, variant, marked, sents, u, ans, repr((gkey, qv)))
            items.append(_mk("zen", case.level, variant, marked, case, gkey, content,
                             dict(qp=qv, dom=list(dom), actor=actor, member=member, out_p=out_p, dist=list(dist), pos=pos, food=eaten,
                                  marker=marker if marked else None, foodmode=foodmode, kind=kind)))
    return gkey, items


def excl_content(variant, X, Y, A, B, pa, pb, rx, ry) -> tuple:
    ents = []
    for ax, prop, ra, rb in ((A, pa, rx[0], ry[0]), (B, pb, rx[1], ry[1])):
        ents.append((ax, prop if (ra != "none" or rb != "none") else None))
    per = sorted([(X, tuple(sorted(zip((A, B), rx)))), (Y, tuple(sorted(zip((A, B), ry))))])
    return ("excl", variant, tuple(sorted(ents)), tuple(per))


def excl_group(rng: random.Random, variant: str = ""):
    A, B = rng.sample(["大きさ", "速さ"], 2)
    mA, mB = list(V.AXIS_MEMBERS[A]), list(V.AXIS_MEMBERS[B])
    X, Y = rng.sample(PJ if variant == "V2" else AJ, 2)
    roles = {X: rng.choice(ROLE_PAIRS), Y: rng.choice(ROLE_PAIRS)}
    pa, pb = rng.choice(mA), rng.choice(mB)
    if roles[X][0] == "none" and roles[Y][0] == "none":
        pa = mA[0]
    if roles[X][1] == "none" and roles[Y][1] == "none":
        pb = mB[0]
    fl = []
    for sub in (X, Y):
        for prop, role in ((pa, roles[sub][0]), (pb, roles[sub][1])):
            if role != "none":
                fl.append((sub, prop, role == "neg"))
    rng.shuffle(fl)
    content = excl_content(variant, X, Y, A, B, pa, pb, roles[X], roles[Y])
    gkey = content + (tuple(fl),)
    ao = [m for m in mA if m != pa][0]
    bo = [m for m in mB if m != pb][0]
    u = G.new_u(rng)
    items = []
    frames = [(A, tuple(mA)), (B, tuple(mB))]
    rng.shuffle(frames)
    for qsub in (X, Y):
        for qprop, role in ((ao, roles[qsub][0]), (bo, roles[qsub][1])):
            am = {"neg": "はい", "pos": "いいえ", "none": "わかりません"}[role]
            for marked in (True, False):
                ans = am if marked else "わかりません"
                fs = [C.s_bel(s_, p, neg) for s_, p, neg in fl]
                fr = [C.s_frame(a, list(m)) for a, m in frames] if marked else []
                if variant == "V1":
                    sents = fs + fr
                elif variant == "V3":
                    h = len(fs) // 2
                    sents = fs[:h] + fr + fs[h:]
                else:
                    sents = fr + fs
                sents.append(C.q_bel(qsub, qprop))
                case = _case("excl", 1 if variant == "" else 3, variant, marked, sents, u, ans, repr((gkey, qsub, qprop)))
                axis = A if qprop in mA else B
                items.append(_mk("excl", case.level, variant, marked, case, gkey, content,
                                 dict(qsub=qsub, qprop=qprop, facts=list(fl), axis=axis, X=X, Y=Y, A=A, B=B, roles={X: roles[X], Y: roles[Y]})))
    return gkey, items


def ref_group(rng: random.Random, variant: str = ""):
    kind = "買う" if variant == "V1" else "食べる"
    F = rng.choice(FJ)
    n = rng.choice(REF_N)
    tbl = ref_weights()[n]
    r_ = rng.random()
    acc_ = 0.0
    x, y, typ, pq = tbl[-1][0]
    for c, w in tbl:
        acc_ += w
        if r_ <= acc_:
            x, y, typ, pq = c
            break
    uniq = [x, y] + ([pq] if typ == "D" else [])
    pool = rng.sample(PJ, len(PJ))
    names = {}
    for i in uniq:
        names[i] = pool.pop()
    seq = []
    for i in range(n):
        person = names[i] if i in names else rng.choice(pool)
        seq.append((person, F if i in (x, y) else rng.choice([f for f in FJ if f != F])))
    Yp = names[y]
    Pp = names[pq] if typ == "D" else names[x]
    prop = rng.choice(REF_PROPS)
    content = ("ref", variant, tuple(seq), prop)
    gkey = content + (pq,)
    gap = None
    if variant == "V2":
        gap = (rng.randrange(1, n), rng.choice(PJ))
    u = G.new_u(rng)
    items = []
    for qp, am in ((Yp, "はい"), (Pp, "わかりません")):
        for marked in (True, False):
            qf = [f for a, f in seq if a == qp][0]
            ans = am if marked else ("どちらとも読めます" if qf == F else "わかりません")
            sents = [C.s_event(a, f, kind) for a, f in seq]
            if gap:
                sents.insert(gap[0], C.s_came(gap[1]))
            sents.append(C.s_bel(F, prop, False, sono=marked))
            sents.append(C.q_rel(qp, kind, F, prop))
            case = _case("ref", 1 if variant == "" else 3, variant, marked, sents, u, ans, repr((gkey, qp)))
            items.append(_mk("ref", case.level, variant, marked, case, gkey, content,
                             dict(qp=qp, seq=list(seq), F=F, x=x, y=y, typ=typ, pq=pq, prop=prop, n=n, gap=gap)))
    return gkey, items


GROUP_FN = dict(zen=zen_group, excl=excl_group, ref=ref_group)


def build_sets(rng: random.Random, task: str, variant: str, n: int, want: int, stall: int = 30000):
    out: list[Item] = []
    seen: set = set()
    miss = 0
    while len(seen) < n and miss < stall:
        gk, items = GROUP_FN[task](rng, variant)
        key = items[0].content if task == "excl" else gk
        if split_of_content(items[0].content) != want or key in seen:
            miss += 1
            continue
        miss = 0
        seen.add(key)
        out += items
    return out


def excl_contents(variant: str = "") -> list[tuple]:
    subj = PJ if variant == "V2" else AJ
    out = set()
    for X, Y in itertools.permutations(subj, 2):
        for A, B in (("大きさ", "速さ"), ("速さ", "大きさ")):
            for pa in V.AXIS_MEMBERS[A]:
                for pb in V.AXIS_MEMBERS[B]:
                    for rx in ROLE_PAIRS:
                        for ry in ROLE_PAIRS:
                            pa2 = V.AXIS_MEMBERS[A][0] if (rx[0] == "none" and ry[0] == "none") else pa
                            pb2 = V.AXIS_MEMBERS[B][0] if (rx[1] == "none" and ry[1] == "none") else pb
                            out.add(excl_content(variant, X, Y, A, B, pa2, pb2, rx, ry))
    return sorted(out, key=repr)


def content_count(task: str, variant: str = "") -> dict[str, Any]:
    split_counts = {0: 0, 1: 0, 2: 0}
    if task == "zen":
        foodmode = variant == "V2"
        if foodmode:
            for dom in itertools.combinations(sorted(FJ), 3):
                for actor in PJ:
                    for eaten in dom:
                        split_counts[split_of_content(("zen", variant, tuple(dom), actor, eaten))] += 1
        else:
            for n in (3, 4, 5):
                for dom in itertools.combinations(sorted(PJ), n):
                    for actor in dom:
                        for food in FJ:
                            split_counts[split_of_content(("zen", variant, tuple(dom), actor, food))] += 1
    elif task == "excl":
        subj = PJ if variant == "V2" else AJ
        for c in excl_contents(variant):
            split_counts[split_of_content(c)] += 1
    else:
        return dict(total=None, note="出来事の列 ( 10 から 13 件 ) と性質の組。7 名と 6 食べ物の列の数は 6^13 の桁で、分割ごとの数は式で表す", log10_upper=13 * 0.778 + 0.778)
    tot = sum(split_counts.values())
    return dict(total=tot, eval=split_counts[0], train=split_counts[1], acceptance=split_counts[2])
