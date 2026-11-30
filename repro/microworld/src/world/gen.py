# 生成の段: 命題の抽出、内容の組の分割、段 1 から段 3 の文書、反実の対。
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from . import vocab as V
from . import cases as C
from .cases import Case

SPLIT_EVAL, SPLIT_TRAIN, SPLIT_ACC = range(3)


def split_value(content_key: str) -> int:
    return int(hashlib.sha256(content_key.encode("utf-8")).hexdigest(), 16) % 100


def split_of(content_key: str) -> int:
    v = split_value(content_key)
    return SPLIT_EVAL if v < 25 else (SPLIT_TRAIN if v < 95 else SPLIT_ACC)


def new_u(rng: random.Random, n: int = 64) -> list[float]:
    return [rng.random() for _ in range(n)]


# ---- 内容の抽出 (段 3 の学習の構文、第 1 水準) ----------------------------------

def sample_zen(rng: random.Random, marked: bool, level: int = 1, variant: str = "", qkind: str = "train") -> dict[str, Any]:
    persons = V.PERSON_J if level != 2 else V.PERSON_P
    foods = V.FOOD_J if level != 2 else V.FOOD_P
    if variant == "V2":
        actor = rng.choice(persons)
        dom = rng.sample(foods, 3)
        eaten = rng.choice(dom)
        rest = [f for f in foods if f not in dom]
        r = rng.random()
        if r < 0.5:
            qf = rng.choice([f for f in dom if f != eaten])
        elif r < 0.75:
            qf = eaten
        else:
            qf = rng.choice(rest)
        return dict(domain_type="food", level=level, variant=variant, actor=actor, domain=dom, food=eaten, qf=qf,
                    marker=rng.choice(["だけ", "のみ"]) if marked else None)
    n = rng.choice([3, 4, 5]) if level != 2 else rng.choice([3, 4])
    dom = rng.sample(persons, n)
    actor = rng.choice(dom)
    outside = [x for x in persons if x not in dom]
    r = rng.random()
    if r < 0.25 or not outside and r >= 0.75:
        qp = actor
    elif r < 0.75:
        qp = rng.choice([x for x in dom if x != actor])
    else:
        qp = rng.choice(outside)
    kind = "買う" if variant == "V1" else "食べる"
    return dict(domain_type="person", level=level, variant=variant, actor=actor, domain=dom, food=rng.choice(foods),
                kind=kind, qp=qp, qk=kind, order="OAV" if variant == "V3" else "AOV",
                marker=rng.choice(["だけ", "のみ"]) if marked else None)


EXCL_FORMS = {2: "AB", 3: "CDE"}


def excl_instance(rng: random.Random, subject: str, axis: str, form: str, level: int, variant: str, marked: bool) -> dict[str, Any]:
    """form: A 否定二成員、B 肯定二成員、C 否定二つ三成員、D 肯定三成員、E 否定一つ三成員 ( わかりません )。"""
    mem = list(V.AXIS_MEMBERS[axis])
    rng.shuffle(mem)
    if form == "A":
        facts = [(mem[0], "-")]; q = mem[1]
    elif form == "B":
        facts = [(mem[0], "+")]; q = mem[1]
    elif form == "C":
        facts = [(mem[0], "-"), (mem[1], "-")]; q = mem[2]
    elif form == "D":
        facts = [(mem[0], "+")]; q = rng.choice(mem[1:])
    else:
        facts = [(mem[0], "-")]; q = rng.choice(mem[1:])
    axes = [(axis, tuple(V.AXIS_MEMBERS[axis]))]
    return dict(level=level, variant=variant, subject=subject, axes=axes, frames=axes if marked else [],
                facts=facts, qprop=q, frame_after=(variant == "V1"), ekind=form)


def sample_excl(rng: random.Random, marked: bool, level: int = 1, variant: str = "", kind: str | None = None) -> dict[str, Any]:
    """判断の動物を一様に選び、その動物に適用できる判断の軸から軸を一様に選ぶ。軸の成員の数が形を決める。"""
    if variant == "V3":
        axes = [("大きさ", tuple(V.AXIS_MEMBERS["大きさ"])), ("速さ", tuple(V.AXIS_MEMBERS["速さ"]))]
        rng.shuffle(axes)
        facts = [(rng.choice(mem), "-") for _, mem in axes]
        i = rng.randrange(2)
        qprop = [x for x in axes[i][1] if x != facts[i][0]][0]
        return dict(level=level, variant=variant, subject=rng.choice(V.ANIMAL_J), axes=axes, frames=axes if marked else [],
                    facts=facts, qprop=qprop, frame_after=False, ekind="V3")
    if variant == "V2":
        subject, axis = rng.choice(V.PERSON_J), "速さ"
    elif level == 2:
        subject = rng.choice(V.ANIMAL_P)
        axis = "年齢" if rng.random() < 0.5 else rng.choice(V.JUDGMENT_AXES["animal"])
    else:
        subject = rng.choice(V.ANIMAL_J)
        axis = rng.choice(V.JUDGMENT_AXES["animal"])
    if kind is not None:
        pool = [a for a in ([axis] if variant == "V2" else (["年齢"] if axis == "年齢" else V.JUDGMENT_AXES["animal"]))
                if len(V.AXIS_MEMBERS[a]) == (2 if kind in "AB" else 3)]
        axis = rng.choice(pool)
        form = kind
    else:
        form = rng.choice(EXCL_FORMS[len(V.AXIS_MEMBERS[axis])])
    return excl_instance(rng, subject, axis, form, level, variant, marked)


REF_PROPS_J = ["大型", "小型", "高価", "安価", "甘口", "辛口"]


def sample_ref(rng: random.Random, marked: bool, level: int = 1, variant: str = "", two: bool | None = None,
               ask_earlier: bool | None = None) -> dict[str, Any]:
    foods = V.FOOD_J if level != 2 else V.FOOD_P
    food = rng.choice(foods)
    if level == 2:
        prop = rng.choice(["高温", "低温"]) if rng.random() < 0.5 else rng.choice(REF_PROPS_J)
    else:
        prop = rng.choice(REF_PROPS_J)
    if two is None:
        two = rng.random() < 0.30
    n = 2 if two else 1
    persons = rng.sample(V.PERSON_J, n + 1)
    events = [(p, food) for p in persons[:n]]
    kind = "買う" if variant == "V1" else "食べる"
    if two:
        if ask_earlier is None:
            ask_earlier = rng.random() < 0.5
        qp = events[0][0] if ask_earlier else events[1][0]
    else:
        qp = events[0][0]
    return dict(level=level, variant=variant, events=events, kind=kind, prop=prop, marked=marked, qp=qp,
                qform="sono" if variant == "V3" else "rel", gap=persons[n] if variant == "V2" else None)


def sample_direct(rng: random.Random, level: int = 1) -> dict[str, Any]:
    if rng.random() < 0.5:
        subject = rng.choice(V.PERSON_J)
        axes = V.JUDGMENT_AXES["person"]
    else:
        subject = rng.choice(V.ANIMAL_J)
        axes = V.JUDGMENT_AXES["animal"]
    n = rng.choice([1, 2])
    facts: list[tuple[str, str]] = []
    used_axes: list[str] = []
    for _ in range(n):
        ax = rng.choice([a for a in axes if a not in used_axes] or axes)
        used_axes.append(ax)
        facts.append((rng.choice(V.AXIS_MEMBERS[ax]), rng.choice(["+", "-"])))
    if len({f[0] for f in facts}) < len(facts):
        facts = facts[:1]
    q = rng.choice(facts)[0]
    return dict(level=level, variant="", subject=subject, facts=facts, qprop=q)


FAMILY_WEIGHTS = [("zen", True, 0.14), ("zen", False, 0.14), ("excl", True, 0.14), ("excl", False, 0.14),
                  ("ref", True, 0.10), ("ref", False, 0.10), ("freq", None, 0.10), ("direct", None, 0.14)]


# ---- 頻度の対照の組 ----------------------------------------------------------

def sample_freq_sets(rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    sets: dict[str, list[dict[str, Any]]] = {"zen": [], "excl": [], "ref": []}
    seen: set[str] = set()
    while len(sets["zen"]) < 8:
        n = rng.choice([3, 4, 5])
        dom = rng.sample(V.PERSON_J, n)
        p = dict(task="zen", domain=dom, actor=rng.choice(dom), food=rng.choice(V.FOOD_J))
        c = C.build_freq(p, None)
        if c.content_key in seen or split_of(c.content_key) != SPLIT_TRAIN:
            continue
        seen.add(c.content_key); sets["zen"].append(p)
    while len(sets["excl"]) < 8:
        subj = rng.choice(V.ANIMAL_J)
        prop = rng.choice(V.AXIS_MEMBERS[rng.choice(V.JUDGMENT_AXES["animal"])])
        p = dict(task="excl", subject=subj, prop=prop)
        c = C.build_freq(p, None)
        if c.content_key in seen or split_of(c.content_key) != SPLIT_TRAIN:
            continue
        seen.add(c.content_key); sets["excl"].append(p)
    while len(sets["ref"]) < 8:
        p = dict(task="ref", actor=rng.choice(V.PERSON_J), food=rng.choice(V.FOOD_J), prop=rng.choice(REF_PROPS_J))
        c = C.build_freq(p, None)
        if c.content_key in seen or split_of(c.content_key) != SPLIT_TRAIN:
            continue
        seen.add(c.content_key); sets["ref"].append(p)
    return sets


def freq_excluded(sets: dict[str, list[dict[str, Any]]], family: str, props: dict[str, Any]) -> bool:
    if family == "zen" and props["domain_type"] == "person":
        return any(sorted(s["domain"]) == sorted(props["domain"]) and s["actor"] == props["actor"] and s["food"] == props["food"]
                   for s in sets["zen"])
    if family == "excl":
        return any(s["subject"] == props["subject"] and (s["prop"], "-") in props["facts"] for s in sets["excl"])
    if family == "ref":
        a, f = props["events"][0]
        return any(s["actor"] == a and s["food"] == f and s["prop"] == props["prop"] for s in sets["ref"])
    return False


# ---- 反実の対 ---------------------------------------------------------------

def counterfactual_props(family: str, p: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    q = {k: (list(v) if isinstance(v, list) else v) for k, v in p.items()}
    if family == "zen" and p["domain_type"] == "person":
        coords = ["actor", "food", "qp"] + (["marker"] if p.get("marker") else [])
        c = rng.choice(coords)
        if c == "actor":
            opts = [x for x in p["domain"] if x != p["actor"]]
            q["actor"] = rng.choice(opts)
        elif c == "food":
            pool = V.FOOD_J if p["food"] in V.FOOD_J else V.FOOD_P
            q["food"] = rng.choice([x for x in pool if x != p["food"]])
        elif c == "qp":
            pool = V.PERSON_J if p["actor"] in V.PERSON_J else V.PERSON_P
            q["qp"] = rng.choice([x for x in pool if x != p["qp"]])
        else:
            q["marker"] = "のみ" if p["marker"] == "だけ" else "だけ"
        return q
    if family == "excl":
        c = rng.choice(["subject", "prop", "qprop"])
        if c == "subject":
            pool = V.ANIMAL_J if p["subject"] in V.ANIMAL_J else V.ANIMAL_P
            q["subject"] = rng.choice([x for x in pool if x != p["subject"]])
        elif c == "prop":
            i = rng.randrange(len(p["facts"]))
            pr, pol = p["facts"][i]
            ax = [a for a, m in p["axes"] if pr in m][0]
            mem = V.AXIS_MEMBERS[ax]
            used = {f[0] for f in p["facts"]}
            opts = [x for x in mem if x not in used]
            if not opts:
                return None
            q["facts"] = list(p["facts"]); q["facts"][i] = (rng.choice(opts), pol)
        else:
            ax = [a for a, m in p["axes"] if p["qprop"] in m][0]
            opts = [x for x in V.AXIS_MEMBERS[ax] if x != p["qprop"]]
            q["qprop"] = rng.choice(opts)
        return q
    if family == "ref":
        c = rng.choice(["person", "food", "prop", "qp"])
        persons = [a for a, _ in p["events"]]
        if c == "person":
            i = rng.randrange(len(persons))
            opts = [x for x in V.PERSON_J if x not in persons]
            new = rng.choice(opts)
            q["events"] = list(p["events"]); q["events"][i] = (new, p["events"][i][1])
        elif c == "food":
            pool = V.FOOD_J if p["events"][0][1] in V.FOOD_J else V.FOOD_P
            new = rng.choice([x for x in pool if x != p["events"][0][1]])
            q["events"] = [(a, new) for a, _ in p["events"]]
        elif c == "prop":
            pool = REF_PROPS_J if p["prop"] in REF_PROPS_J else ["大型", "小型", "高価", "安価", "高温", "低温"]
            q["prop"] = rng.choice([x for x in pool if x != p["prop"]])
        else:
            opts = [x for x in V.PERSON_J if x != p["qp"]]
            q["qp"] = rng.choice(opts)
        return q
    if family == "direct":
        return None
    return None


def make_partner(family: str, case: Case, u: list[float], rng: random.Random, want_split: int) -> Case | None:
    for _ in range(24):
        q = counterfactual_props(family, case.props, rng)
        if q is None:
            return None
        c2 = C.build(family, q, u)
        if c2.content_key != case.content_key and split_of(c2.content_key) == want_split \
                and len(c2.toks) == len(case.toks) and c2.q_end == case.q_end:
            return c2
    return None


def diff_interval(a: list[str], b: list[str]) -> tuple[int, int, int] | None:
    """答えを除いた同じ長さの列 a, b の差分の区間。 (l, ls, 長さ)。区間は [l, len-ls)。"""
    if len(a) != len(b) or a == b:
        return None
    l = 0
    while a[l] == b[l]:
        l += 1
    ls = 0
    while a[len(a) - 1 - ls] == b[len(b) - 1 - ls]:
        ls += 1
    return l, ls, len(a)


# ---- 段 3 の文書 ------------------------------------------------------------

def sample_stage3_case(rng: random.Random, freq_sets, want_split: int = SPLIT_TRAIN) -> Case:
    fams, marks, ws = zip(*FAMILY_WEIGHTS)
    while True:
        i = rng.choices(range(len(fams)), weights=ws)[0]
        fam, marked = fams[i], marks[i]
        u = new_u(rng)
        if fam == "zen":
            p = sample_zen(rng, marked)
        elif fam == "excl":
            p = sample_excl(rng, marked)
        elif fam == "ref":
            p = sample_ref(rng, marked)
        elif fam == "direct":
            p = sample_direct(rng)
        else:
            continue
        if freq_excluded(freq_sets, fam, p):
            continue
        c = C.build(fam, p, u)
        if split_of(c.content_key) != want_split:
            continue
        c.labels["u"] = u
        return c



def sample_in_family(rng: random.Random, fam: str, marked, freq_sets, want_split: int):
    """族を先に選び、族の内部で、割当の分割に入る内容を引き直す。族の割合は分割に依らない。"""
    for _ in range(2000):
        u = new_u(rng)
        p = sample_zen(rng, marked) if fam == "zen" else sample_excl(rng, marked) if fam == "excl" else \
            sample_ref(rng, marked) if fam == "ref" else sample_direct(rng)
        if freq_excluded(freq_sets, fam, p):
            continue
        c = C.build(fam, p, u)
        if split_of(c.content_key) != want_split:
            continue
        c.labels["u"] = u
        return c, u
    raise RuntimeError(f"内容が見つからない: {fam}")


FREQ_PER_SET = 250


def gen_stage3(seed: int, n: int = 60000, partner_rate: float = 0.5, with_freq: bool = True, freq_per_set: int | None = None):
    """段 3 の文書。頻度の対照以外の族の文書数は n - 3 * 8 * 250 で固定し、頻度の対照の 1 組あたりの文書数だけを freq_per_set で変える ( 検査 K6 )。"""
    rng = random.Random(seed * 1000 + 3)
    freq_sets = sample_freq_sets(rng)
    docs: list[Case] = []
    base = max(1, (int(round(n * 0.10)) // 3) // 8)          # n = 60,000 で 250
    freq_per_set = base if freq_per_set is None else freq_per_set
    n_nonfreq = n - (3 * 8 * base if with_freq else 0)
    rng_extra = random.Random(seed * 1000 + 4)
    for t in ("zen", "excl", "ref"):
        for s in freq_sets[t]:
            made: list[Case] = []
            for _ in range(base):                      # 主の乱数列の消費は、1 組 250 文書の版と同じ
                u = new_u(rng)
                p = dict(s)
                if t == "zen":
                    p["domain"] = rng.sample(s["domain"], len(s["domain"]))
                c = C.build_freq(p, u)
                c.labels["u"] = u
                made.append(c)
            for _ in range(max(0, freq_per_set - base)):
                u = new_u(rng_extra)
                p = dict(s)
                if t == "zen":
                    p["domain"] = rng_extra.sample(s["domain"], len(s["domain"]))
                c = C.build_freq(p, u)
                c.labels["u"] = u
                made.append(c)
            if with_freq:
                docs += made[:freq_per_set]
    n_freq_docs = len(docs)
    fams, marks, ws = zip(*[x for x in FAMILY_WEIGHTS if x[0] != "freq"])
    pairs: list[Case | None] = [None] * len(docs)
    while len(docs) < n_freq_docs + n_nonfreq:
        i = rng.choices(range(len(fams)), weights=ws)[0]
        fam, marked = fams[i], marks[i]
        c, u = sample_in_family(rng, fam, marked, freq_sets, SPLIT_TRAIN)
        docs.append(c)
        partner = make_partner(fam, c, u, rng, SPLIT_TRAIN) if rng.random() < partner_rate else None
        pairs.append(partner)
    pairs = pairs[: len(docs)]
    idx = list(range(len(docs)))
    rng.shuffle(idx)
    docs = [docs[i] for i in idx]
    pairs = [pairs[i] for i in idx]
    return docs, pairs, freq_sets


def gen_exchange_pairs(seed: int, n_per_task: int = 700, freq_sets=None):
    """手続き ( ii ) の基準 2 用: 受理用の対と同じ生成規則の反実の対。分割を問わず、異なる対だけを課題ごとに n_per_task 対。"""
    rng = random.Random(seed * 1000 + 11)
    freq_sets = freq_sets or sample_freq_sets(random.Random(seed * 1000 + 3))
    out = []
    for fam in ("zen", "excl", "ref"):
        seen: set = set()
        miss = 0
        while len(seen) < n_per_task and miss < 20000:
            marked = rng.random() < 0.5
            u = new_u(rng)
            p = sample_zen(rng, marked) if fam == "zen" else sample_excl(rng, marked) if fam == "excl" else sample_ref(rng, marked)
            c = C.build(fam, p, u)
            q = counterfactual_props(fam, c.props, rng)
            if q is None:
                miss += 1
                continue
            c2 = C.build(fam, q, u)
            if len(c2.toks) != len(c.toks) or c2.q_end != c.q_end or (c2.content_key == c.content_key and c2.props.get("marker") == c.props.get("marker")):
                miss += 1
                continue
            k = pair_key(c, c2)
            if k in seen:
                miss += 1
                continue
            seen.add(k); miss = 0
            out.append((c, c2))
    return out


ACC_QUOTA = {"zen": 171, "excl": 171, "ref": 170}


def pair_key(a: Case, b: Case) -> tuple:
    return (a.family, a.marked, a.content_key, a.props.get("marker"), b.content_key, b.props.get("marker"))


def make_partner_acc(family: str, case: Case, u, rng: random.Random) -> Case | None:
    for _ in range(400):
        q = counterfactual_props(family, case.props, rng)
        if q is None:
            return None
        c2 = C.build(family, q, u)
        if c2.content_key != case.content_key or c2.props.get("marker") != case.props.get("marker"):
            if split_of(c2.content_key) == SPLIT_ACC and len(c2.toks) == len(case.toks) and c2.q_end == case.q_end:
                return c2
    return None


def gen_acceptance_pairs(seed: int, n: int = 512, freq_sets=None):
    """受理用の対: 課題へ均等に配分 ( 171、171、170 )。異なる対だけを数える。異なる対が配分に満たない課題は、その数まで。"""
    rng = random.Random(seed * 1000 + 7)
    freq_sets = freq_sets or sample_freq_sets(random.Random(seed * 1000 + 3))
    out = []
    stats = {}
    for fam, quota in ACC_QUOTA.items():
        seen: set = set()
        miss = 0
        while len(seen) < quota and miss < 3000:
            marked = rng.random() < 0.5
            try:
                c, u = sample_in_family(rng, fam, marked, freq_sets, SPLIT_ACC)
            except RuntimeError:
                break
            partner = make_partner_acc(fam, c, u, rng)
            if partner is None:
                miss += 1
                continue
            k = pair_key(c, partner)
            if k in seen:
                miss += 1
                continue
            seen.add(k)
            miss = 0
            out.append((c, partner))
        stats[fam] = len(seen)
    gen_acceptance_pairs.last_stats = stats
    return out


# ---- 段 1、段 2 の文書 -------------------------------------------------------

def _pool(rng: random.Random, kind: str) -> list[str]:
    if kind == "person":
        return V.PERSON_J if rng.random() < 0.65 else V.PERSON_P
    if kind == "animal":
        return V.ANIMAL_J if rng.random() < 0.65 else V.ANIMAL_P
    return V.FOOD_J if rng.random() < 0.65 else V.FOOD_P


def _props_for(rng: random.Random, sort: str) -> str:
    ax = rng.choice(V.SORT_AXES[sort])
    return rng.choice(V.AXIS_MEMBERS[ax])


def _frag(rng: random.Random, forced: str | None = None) -> list[str]:
    """段 1 の断片 ( 一語から四語 + 句点 )。名詞の種類ごとに、段 2 の素の文で取る近傍を持つ。割合は第 2.4 節の表。"""
    kind = V.kind_of_noun(forced) if forced is not None else rng.choices(
        ["person", "animal", "food", "other"], weights=[0.30, 0.16, 0.31, 0.23])[0]

    def pick(k: str) -> str:
        return forced if (forced is not None and V.kind_of_noun(forced) == k) else rng.choice(_pool(rng, k))
    if kind == "person":
        t = rng.choices(range(8), weights=[3, 1, 1, 1, 1, 1, 1, 1])[0]
        p = pick("person")
        return [[p, rng.choice(["が", "と", "は"]), "。"], [p, "と", rng.choice(_pool(rng, "person")), "と", "。"],
                [p, "が", "来ました", "。"], [p, rng.choice(["だけ", "のみ"]), "が", "。"],
                [p, "は", _props_for(rng, "person"), "です", "。"],
                [p, "が", rng.choice(_pool(rng, "food")), "を", "。"], [p, "は", "。"], [p, "が", "。"]][t]
    if kind == "animal":
        t = rng.choices(range(3), weights=[1, 1, 1])[0]
        a = pick("animal")
        return [[a, "は", "。"], [a, "は", _props_for(rng, "animal"), "です", "。"], [a, "は", _props_for(rng, "animal"), "か", "。"]][t]
    if kind == "food":
        t = rng.choices(range(7), weights=[3, 1, 1, 1, 1, 1, 1])[0]
        f = pick("food")
        return [[f, rng.choice(["を", "と", "は"]), "。"], ["その", f, "。"], [f, "を", rng.choice(["食べました", "買いました"]), "。"],
                [f, "は", _props_for(rng, "food"), "です", "。"], [f, "だけ", "を", "。"], [f, "を", "。"], [f, "は", "。"]][t]
    t = rng.choices(range(8), weights=[3, 1, 1, 1, 1, 1, 1, 1])[0]
    prop = rng.choice(V.PROP_J + V.PROP_P)
    return [[prop] + rng.choice([["です"], ["です", "か"], ["では", "ありません"]]) + ["。"],
            [rng.choice(V.AXES)] + rng.choice([["は"], ["は", "、"]]) + ["。"],
            [rng.choice(V.VERBS)] + rng.choice([[], ["か"]]) + ["。"],
            [rng.choice(V.ANSWERS), "。"], ["の", rng.choice(["どちら", "どれ"]), "か", "。"],
            [prop, "か", rng.choice(V.PROP_J + V.PROP_P), "か", "。"], [rng.choice(V.VERBS), "。"], [prop, "。"]][t]


def gen_stage1(seed: int, n: int = 3000):
    rng = random.Random(seed * 1000 + 1)
    docs: list[list[str]] = []
    pairs: list[tuple[list[str], list[str]]] = []
    while len(docs) < n:
        if rng.random() < 1 / 7:
            base, var = rng.choice(list(V.VARIANT.items()))
            a = _frag(rng, forced=base)
            if base not in a:
                continue
            b = [var if t == base else t for t in a]
            pairs.append((a, b))
            docs += [a, b]
            continue
        f = _frag(rng)
        docs.append([V.VARIANT[t] if t in V.VARIANT and rng.random() < 0.3 else t for t in f])
    return docs[:n], pairs


def _sent_tokens(s: C.Sent) -> list[str]:
    return [t for t, _ in s[1]]


def gen_stage2(seed: int, n: int = 12000):
    rng = random.Random(seed * 1000 + 2)
    docs: list[list[str]] = []
    pairs: list[tuple[list[str], list[str]]] = []

    def noun(kind: str) -> str:
        return rng.choice(_pool(rng, kind))

    def maybe_var(toks: list[str]) -> list[str]:
        return [V.VARIANT[t] if t in V.VARIANT and rng.random() < 0.3 else t for t in toks]

    def one() -> tuple[list[str], list[str] | None]:
        r = rng.random()
        if r < 0.14:
            a, f = noun("person"), noun("food")
            k = rng.choice(["食べる", "買う"])
            s1 = C.s_event(a, f, k, None, "AOV"); s2 = C.s_event(a, f, k, None, "OAV")
        elif r < 0.22:
            ps = rng.sample(V.PERSON_J + V.PERSON_P, rng.choice([3, 4, 5]))
            ps2 = rng.sample(ps, len(ps))
            s1 = C.s_domp(ps); s2 = C.s_domp(ps2)
        elif r < 0.27:
            a = noun("person"); fs = rng.sample(V.FOOD_J + V.FOOD_P, 3)
            s1 = C.s_domf(a, fs); s2 = C.s_domf(a, rng.sample(fs, 3))
        elif r < 0.40:
            a, f = noun("person"), noun("food"); m = rng.choice(["だけ", "のみ"]); k = rng.choice(["食べる", "買う"])
            s1 = C.s_event(a, f, k, m, "AOV"); s2 = C.s_event(a, f, k, m, "OAV")
        elif r < 0.46:
            a, f = noun("person"), noun("food")
            s1 = C.s_event(a, f, "食べる", rng.choice(["だけ", "のみ"]), "AOV", objmark=True); s2 = None
        elif r < 0.54:
            ax = rng.choice(V.AXES)
            mem = list(V.AXIS_MEMBERS[ax]); rng.shuffle(mem)
            s1 = C.s_frame(ax, mem); s2 = None
        elif r < 0.68:
            sort = rng.choice(["person", "animal", "food"]); nn = noun(sort)
            s1 = C.s_bel(nn, _props_for(rng, sort), rng.random() < 0.4); s2 = None
        elif r < 0.73:
            nn = noun("food"); s1 = C.s_bel(nn, _props_for(rng, "food"), False, sono=True); s2 = None
        elif r < 0.80:
            s1 = C.q_ev(noun("person"), noun("food"), rng.choice(["食べる", "買う"])); s2 = None
        elif r < 0.88:
            sort = rng.choice(["person", "animal", "food"]); s1 = C.q_bel(noun(sort), _props_for(rng, sort)); s2 = None
        elif r < 0.94:
            s1 = C.q_rel(noun("person"), rng.choice(["食べる", "買う"]), noun("food"), _props_for(rng, "food")); s2 = None
        elif r < 0.97:
            s1 = C.q_sono(noun("food"), _props_for(rng, "food")); s2 = None
        else:
            s1 = C.s_came(noun("person")); s2 = None
        return maybe_var(_sent_tokens(s1)), (maybe_var(_sent_tokens(s2)) if s2 is not None else None)

    while len(docs) < n:
        a, b = one()
        if b is not None and a != b and len(a) == len(b) and rng.random() < 0.65:
            pairs.append((a, b)); docs += [a, b]
        else:
            docs.append(a)
    return docs[:n], pairs


def to_ids(toks: list[str]) -> list[int]:
    return [V.ID[V.BOS]] + V.encode(toks) + [V.ID[V.EOS]]
