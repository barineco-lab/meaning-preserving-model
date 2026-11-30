from __future__ import annotations

import itertools

from ..world import vocab as V
from . import learn as LN

_K: dict = {}


def excl_key(facts, qsub: str, qprop: str) -> tuple:
    return (frozenset((s, p, bool(n)) for s, p, n in facts), qsub, qprop)


def learning_keys_excl() -> set:
    if "excl" in _K:
        return _K["excl"]
    keys = set()
    for c in LN.train_contents("excl", "plain") + LN.train_contents("excl", "simple"):
        members, axis, pa = c[1], c[2], c[3]
        mem = list(V.AXIS_MEMBERS[axis])
        qprop = [m for m in mem if m != pa][0]
        facts = [(a, pa, r == "neg") for a, r in members if r != "none"]
        for a, r in members:
            keys.add(excl_key(facts, a, qprop))
    for A, B in itertools.permutations(LN.AXES2, 2):
        mA, mB = list(V.AXIS_MEMBERS[A]), list(V.AXIS_MEMBERS[B])
        for X, Y in itertools.permutations(LN.AJ, 2):
            for rx, ry in itertools.product(LN.ROLE_PAIRS, LN.ROLE_PAIRS):
                for pa, pb in itertools.product(mA, mB):
                    if LN.split_of_complex("excl", LN.complex_excl_struct(X, Y, A, B, pa, pb, rx, ry)) != LN.SPLIT_TRAIN:
                        continue
                    roles = {X: rx, Y: ry}
                    facts = [(s, p, role == "neg") for s in (X, Y) for p, role in ((pa, roles[s][0]), (pb, roles[s][1])) if role != "none"]
                    for qsub in (X, Y):
                        for ai, (mem, prop) in enumerate(((mA, pa), (mB, pb))):
                            keys.add(excl_key(facts, qsub, [m for m in mem if m != prop][0]))
    _K["excl"] = keys
    return keys


def appears(it) -> bool:
    if it.task != "excl":
        return False
    m = it.meta
    return excl_key(m["facts"], m["qsub"], m["qprop"]) in learning_keys_excl()


def remove_appearing(items: list) -> tuple[list, int]:
    if not items or items[0].task != "excl":
        return list(items), 0
    keep = [it for it in items if not appears(it)]
    return keep, len(items) - len(keep)


def balance_weights(items: list) -> None:
    import collections
    tot = collections.Counter()
    for it in items:
        if it.marked:
            tot[it.ans] += 1
    if not tot:
        return
    base = {}
    for it in items:
        if it.marked:
            base[it.ans] = 1.0 / tot[it.ans]
    mean = sum(base.values()) / len(base)
    by_q = {}
    for it in items:
        if it.marked:
            by_q[(it.group, it.role, it.meta["qsub"])] = base[it.ans] / max(base.values())
    for it in items:
        k = (it.group, it.role, it.meta["qsub"])
        it.weight = by_q.get(k, 1.0) if it.task == "excl" else it.weight
