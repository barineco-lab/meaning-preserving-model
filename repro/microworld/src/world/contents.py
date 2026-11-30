"""内容の組の列挙 ( 評価側 )。第 1 水準と第 3 水準の最小対の、重複なしの一様抽出に使う。"""
from __future__ import annotations

import itertools
from typing import Any, Iterator

from . import vocab as V
from . import cases as C
from . import gen as G


def _zen_person(level: int, variant: str) -> Iterator[dict[str, Any]]:
    persons = V.PERSON_J if level != 2 else V.PERSON_P
    foods = V.FOOD_J if level != 2 else V.FOOD_P
    sizes = (3, 4, 5) if level != 2 else (3, 4)
    kind = "買う" if variant == "V1" else "食べる"
    for n in sizes:
        for dom in itertools.combinations(persons, n):
            for actor in dom:
                for food in foods:
                    for qp in persons:
                        yield dict(domain_type="person", level=level, variant=variant, actor=actor, domain=list(dom), food=food,
                                   kind=kind, qp=qp, qk=kind, order="OAV" if variant == "V3" else "AOV", marker="だけ")


def _zen_food(level: int) -> Iterator[dict[str, Any]]:
    persons = V.PERSON_J if level != 2 else V.PERSON_P
    foods = V.FOOD_J if level != 2 else V.FOOD_P
    for actor in persons:
        for dom in itertools.combinations(foods, 3):
            for eaten in dom:
                for qf in foods:
                    yield dict(domain_type="food", level=level, variant="V2", actor=actor, domain=list(dom), food=eaten, qf=qf,
                               marker="だけ")


def _excl_axis(subject: str, axis: str, level: int, variant: str) -> Iterator[dict[str, Any]]:
    mem = list(V.AXIS_MEMBERS[axis])
    axes = [(axis, tuple(mem))]
    base = dict(level=level, variant=variant, subject=subject, axes=axes, frames=axes, frame_after=(variant == "V1"))
    if len(mem) == 2:
        for a, b in itertools.permutations(mem, 2):
            yield dict(base, facts=[(a, "-")], qprop=b, ekind="A")
            yield dict(base, facts=[(a, "+")], qprop=b, ekind="B")
    else:
        for a in mem:
            for b in mem:
                if b != a:
                    yield dict(base, facts=[(a, "+")], qprop=b, ekind="D")
                    yield dict(base, facts=[(a, "-")], qprop=b, ekind="E")
        for a, b in itertools.combinations(mem, 2):
            c = [x for x in mem if x not in (a, b)][0]
            yield dict(base, facts=[(a, "-"), (b, "-")], qprop=c, ekind="C")


def _excl(level: int, variant: str, plain_axis: bool | None = None) -> Iterator[dict[str, Any]]:
    if variant == "V2":
        for s in V.PERSON_J:
            yield from _excl_axis(s, "速さ", level, variant)
        return
    if variant == "V3":
        sizes = ("大きさ", tuple(V.AXIS_MEMBERS["大きさ"])), ("速さ", tuple(V.AXIS_MEMBERS["速さ"]))
        for s in V.ANIMAL_J:
            for order in (sizes, sizes[::-1]):
                for f0 in order[0][1]:
                    for f1 in order[1][1]:
                        for i in (0, 1):
                            q = [x for x in order[i][1] if x != (f0, f1)[i]][0]
                            yield dict(level=level, variant=variant, subject=s, axes=list(order), frames=list(order),
                                       facts=[(f0, "-"), (f1, "-")], qprop=q, frame_after=False, ekind="V3")
        return
    if level == 2:
        axes = ["年齢"] if plain_axis else V.JUDGMENT_AXES["animal"]
        for s in V.ANIMAL_P:
            for ax in axes:
                yield from _excl_axis(s, ax, level, variant)
        return
    for s in V.ANIMAL_J:
        for ax in V.JUDGMENT_AXES["animal"]:
            yield from _excl_axis(s, ax, level, variant)


def _ref(level: int, variant: str, plain_axis: bool | None = None) -> Iterator[dict[str, Any]]:
    foods = V.FOOD_J if level != 2 else V.FOOD_P
    if level == 2:
        props = ["高温", "低温"] if plain_axis else G.REF_PROPS_J
    else:
        props = G.REF_PROPS_J
    kind = "買う" if variant == "V1" else "食べる"
    qform = "sono" if variant == "V3" else "rel"
    persons = V.PERSON_J
    configs = []
    for a in persons:
        configs.append(([a], a, None))
    for a, b in itertools.permutations(persons, 2):
        configs.append(([a, b], a, None))
        configs.append(([a, b], b, None))
    for food in foods:
        for prop in props:
            for ps, qp, _ in configs:
                if variant == "V3" and qp != ps[-1] and len(ps) == 2 and qp == ps[0]:
                    pass
                gaps = [None]
                if variant == "V2":
                    gaps = [g for g in persons if g not in ps]
                for gap in gaps:
                    yield dict(level=level, variant=variant, events=[(p, food) for p in ps], kind=kind, prop=prop, marked=True,
                               qp=qp, qform=qform, gap=gap)


def enumerate_contents(task: str, level: int, variant: str, plain_axis: bool | None = None) -> Iterator[dict[str, Any]]:
    if task == "zen":
        return _zen_food(level) if variant == "V2" else _zen_person(level, variant)
    if task == "excl":
        return _excl(level, variant, plain_axis)
    return _ref(level, variant, plain_axis)


def marked_unmarked(task: str, p: dict[str, Any], u) -> tuple[C.Case, C.Case]:
    pm, pu = {k: (list(v) if isinstance(v, list) else v) for k, v in p.items()}, {k: (list(v) if isinstance(v, list) else v) for k, v in p.items()}
    if task == "zen":
        pu["marker"] = None
    elif task == "excl":
        pu["frames"] = []
    else:
        pu["marked"] = False
    return C.build(task, pm, u), C.build(task, pu, u)


def minimal_pair_contents(task: str, level: int, variant: str, plain_axis: bool | None = None, split: int | None = None) -> dict[str, dict[str, Any]]:
    """標識の有無で答えが変わる内容の組を、内容の組の識別子ごとに 1 件。split が与えられれば、その分割に入るものだけ。"""
    out: dict[str, dict[str, Any]] = {}
    for p in enumerate_contents(task, level, variant, plain_axis):
        m, un = marked_unmarked(task, p, None)
        if m.answer == un.answer:
            continue
        if split is not None and G.split_of(m.content_key) != split:
            continue
        out.setdefault(m.content_key, p)
    return out


def content_space_sizes(task: str) -> dict[str, int]:
    """第 1 水準の内容の組の総数、最小対になりうる組、評価用、受理用 ( 分割は固定の関数 )。"""
    total: dict[str, bool] = {}
    for p in enumerate_contents(task, 1, ""):
        m, un = marked_unmarked(task, p, None)
        total.setdefault(m.content_key, m.answer != un.answer)
    minable = [k for k, v in total.items() if v]
    sp = lambda ks, s: sum(1 for k in ks if G.split_of(k) == s)
    return dict(total=len(total), minable=len(minable), minable_eval=sp(minable, G.SPLIT_EVAL), minable_acc=sp(minable, G.SPLIT_ACC),
                minable_train=sp(minable, G.SPLIT_TRAIN), total_eval=sp(total, G.SPLIT_EVAL), total_acc=sp(total, G.SPLIT_ACC))
