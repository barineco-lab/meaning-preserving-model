# 評価側のファイル。問い、答え、命題、反実の対はここと cases.py だけに現れる。学習の経路は読まない。
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from . import cases as C
from . import gen as G
from . import vocab as V
from . import contents as K
from .cases import Case, YES, NO, UNK, AMB

TASKS = ("zen", "excl", "ref")


@dataclass
class EvalItem:
    task: str
    level: int
    variant: str
    kind: str        # min, F, pos, extra:<名前>
    side: str        # M, U, ""
    pid: int         # 最小対の識別子
    case: Case


def _marked(task: str, props: dict[str, Any], marked: bool) -> dict[str, Any]:
    p = {k: (list(v) if isinstance(v, list) else v) for k, v in props.items()}
    if task == "zen":
        p["marker"] = props["marker"] if marked else None
    elif task == "excl":
        p["frames"] = list(props["axes"]) if marked else []
    else:
        p["marked"] = marked
    return p


def _sample(task: str, rng: random.Random, level: int, variant: str, **kw) -> dict[str, Any]:
    if task == "zen":
        p = G.sample_zen(rng, True, level, variant)
    elif task == "excl":
        p = G.sample_excl(rng, True, level, variant, kw.get("ekind"))
    else:
        p = G.sample_ref(rng, True, level, variant)
    return p


MIN_STATS: dict[str, Any] = {}


def _pick_without_replacement(rng: random.Random, keys: list[str], n: int) -> list[str]:
    """重複なしの一様抽出。キーが n を下回る場合は、全てを使い、重複を許して n に揃える。"""
    if len(keys) >= n:
        return rng.sample(keys, n)
    return list(keys) + [rng.choice(keys) for _ in range(n - len(keys))]


def gen_minpairs(task: str, rng: random.Random, level: int, variant: str, n: int, freq_sets, plain_axis: bool | None = None) -> list[EvalItem]:
    split = G.SPLIT_EVAL if level in (1, 3) else None
    space = K.minimal_pair_contents(task, level, variant, plain_axis, split)
    keys = sorted(space)
    chosen = _pick_without_replacement(rng, keys, n)
    MIN_STATS[f"{task}|L{level}{variant}|{'plain' if plain_axis else ('judg' if plain_axis is False else '')}"] = dict(
        space=len(keys), pairs=n, distinct=len(set(chosen)))
    out: list[EvalItem] = []
    for key in chosen:
        p = space[key]
        if task == "zen":
            p = dict(p, marker=rng.choice(["だけ", "のみ"]))
        u = ("ord", G.new_u(rng))
        m, un = K.marked_unmarked(task, p, u)
        assert m.answer != un.answer
        pid = len(out) // 2
        out.append(EvalItem(task, level, variant, "min", "M", pid, m))
        out.append(EvalItem(task, level, variant, "min", "U", pid, un))
    return out


def gen_freq_items(task: str, rng: random.Random, freq_sets, n: int) -> list[EvalItem]:
    sets = freq_sets[task]
    out = []
    for i in range(n):
        s = sets[rng.randrange(len(sets))]
        u = G.new_u(rng)
        if task == "zen":
            qp = rng.choice([x for x in s["domain"] if x != s["actor"]])
            p = dict(domain_type="person", level=1, variant="", actor=s["actor"], domain=rng.sample(s["domain"], len(s["domain"])),
                     food=s["food"], kind="食べる", qp=qp, qk="食べる", order="AOV", marker=None)
        elif task == "excl":
            ax = [a for a, m in V.AXIS_MEMBERS.items() if s["prop"] in m][0]
            q = rng.choice([x for x in V.AXIS_MEMBERS[ax] if x != s["prop"]])
            p = dict(level=1, variant="", subject=s["subject"], axes=[(ax, tuple(V.AXIS_MEMBERS[ax]))], frames=[],
                     facts=[(s["prop"], "-")], qprop=q, frame_after=False)
        else:
            p = dict(level=1, variant="", events=[(s["actor"], s["food"])], kind="食べる", prop=s["prop"], marked=False,
                     qp=s["actor"], qform="rel", gap=None)
        c = C.build(task, p, u)
        c.labels["freq_set"] = True
        out.append(EvalItem(task, 1, "", "F", "", i, c))
    return out


def gen_pos(task: str, rng: random.Random, n: int, freq_sets) -> list[EvalItem]:
    out = []
    while len(out) < n:
        u = G.new_u(rng)
        marked = rng.random() < 0.5
        if task == "zen":
            p = G.sample_zen(rng, marked)
            p["qp"] = p["actor"]
        elif task == "excl":
            p = G.sample_excl(rng, marked, 1, "", rng.choice("AB"))
            pr = p["facts"][0][0]
            p["facts"] = [(pr, "+")]
            p["qprop"] = pr
        else:
            p = G.sample_ref(rng, marked, two=False)
            p["qform"] = "event"
        if G.freq_excluded(freq_sets, task, p):
            continue
        c = C.build(task, p, u)
        assert c.answer == YES, (task, c.answer)
        if G.split_of(c.content_key) != G.SPLIT_EVAL:
            continue
        out.append(EvalItem(task, 1, "", "pos", "M" if marked else "U", len(out), c))
    return out


def gen_extra(task: str, rng: random.Random, n: int, freq_sets) -> list[EvalItem]:
    out: list[EvalItem] = []
    kinds = {"zen": ["subject", "outside", "otherkind"], "excl": ["direct", "three_one", "three_two", "pos_other"],
             "ref": ["earlier"]}[task]
    for k in kinds:
        got = 0
        while got < n:
            u = G.new_u(rng)
            if task == "zen":
                p = G.sample_zen(rng, True)
                outside = [x for x in V.PERSON_J if x not in p["domain"]]
                if k == "subject":
                    p["qp"] = p["actor"]
                elif k == "outside":
                    p["qp"] = rng.choice(outside)
                else:
                    p["qk"] = "買う"
                    p["qp"] = rng.choice(p["domain"])
            elif task == "excl":
                if k == "direct":
                    p = G.sample_excl(rng, True, 1, "", rng.choice("AB"))
                    pr = p["facts"][0][0]
                    p["facts"] = [(pr, rng.choice(["+", "-"]))]
                    p["qprop"] = pr
                elif k == "three_one":
                    p = G.sample_excl(rng, True, 1, "", "E")
                elif k == "three_two":
                    p = G.sample_excl(rng, True, 1, "", "C")
                else:
                    p = G.sample_excl(rng, True, 1, "", rng.choice("BD"))
            else:
                p = G.sample_ref(rng, True, two=True, ask_earlier=True)
            if G.freq_excluded(freq_sets, task, p):
                continue
            c = C.build(task, p, u)
            if G.split_of(c.content_key) != G.SPLIT_EVAL:
                continue
            out.append(EvalItem(task, 1, "", "extra:" + k, "M", got, c))
            got += 1
    return out


def gen_eval(seed: int, scale: float = 1.0, freq_sets=None) -> list[EvalItem]:
    rng = random.Random(seed * 1000 + 5)
    freq_sets = freq_sets or G.sample_freq_sets(random.Random(seed * 1000 + 3))
    n1, n2, n3 = int(300 * scale), int(300 * scale), int(200 * scale)
    items: list[EvalItem] = []
    for t in TASKS:
        items += gen_minpairs(t, rng, 1, "", n1, freq_sets)
        if t == "zen":
            items += gen_minpairs(t, rng, 2, "", n2, freq_sets)
        else:
            items += gen_minpairs(t, rng, 2, "", n2 // 2, freq_sets, plain_axis=True)
            items += gen_minpairs(t, rng, 2, "", n2 - n2 // 2, freq_sets, plain_axis=False)
        for v in ("V1", "V2", "V3"):
            items += gen_minpairs(t, rng, 3, v, n3, freq_sets)
        items += gen_freq_items(t, rng, freq_sets, n1)
        items += gen_pos(t, rng, n1, freq_sets)
        items += gen_extra(t, rng, n1, freq_sets)
    return items
