from __future__ import annotations

import hashlib
import itertools
import json
import math
import os

from ..world import gen as G
from ..world import vocab as V

AJ = V.ANIMAL_J
AXES2 = ["大きさ", "速さ"]
ROLE_ANS = {"neg": "はい", "pos": "いいえ", "none": "わかりません"}
DATA = os.path.join(os.path.dirname(__file__), "excl_c_eval_docs.json")
_C: dict = {}
SB_FRACTION = float(os.environ.get("EXCL_SB_FRACTION", "0.25"))


def doc_id(facts, qsub: str, qprop: str) -> tuple:
    return ("excl", tuple(sorted((s, p, bool(n)) for s, p, n in facts)), qsub, qprop)


def sha(d: tuple) -> str:
    return hashlib.sha256(repr(d).encode("utf-8")).hexdigest()


def split_of_doc(d: tuple) -> int:
    v = G.split_value(repr(d))
    return 0 if v < 25 else (1 if v < 95 else 2)


def universe() -> dict:
    if "u" in _C:
        return _C["u"]
    out = {}
    for pair in itertools.combinations(sorted(AJ), 2):
        for r1, r2 in itertools.permutations(("neg", "pos", "none"), 2):
            for axis in AXES2:
                for pa in V.AXIS_MEMBERS[axis]:
                    qprop = [m for m in V.AXIS_MEMBERS[axis] if m != pa][0]
                    facts = [(a, pa, r == "neg") for a, r in zip(pair, (r1, r2)) if r != "none"]
                    for a, r in zip(pair, (r1, r2)):
                        out[doc_id(facts, a, qprop)] = (ROLE_ANS[r], facts, a, qprop, axis, pa, r)
    _C["u"] = out
    return out


def plain_universe() -> dict:
    out = {}
    for a in AJ:
        for r in ("neg", "pos"):
            for axis in AXES2:
                for pa in V.AXIS_MEMBERS[axis]:
                    qprop = [m for m in V.AXIS_MEMBERS[axis] if m != pa][0]
                    facts = [(a, pa, r == "neg")]
                    out[doc_id(facts, a, qprop)] = (ROLE_ANS[r], facts, a, qprop, axis, pa, r)
    return out


def sb_docs() -> set:
    if "sb" not in _C:
        ks = sorted(universe(), key=sha)
        _C["sb"] = set(ks[: math.ceil(len(ks) * SB_FRACTION)])
    return _C["sb"]


def c_eval_docs() -> set:
    if "c" not in _C:
        _C["c"] = {tuple_from_json(x) for x in json.load(open(DATA))} if os.path.exists(DATA) else set()
    return _C["c"]


def tuple_from_json(x):
    return ("excl", tuple((s, p, bool(n)) for s, p, n in x[1]), x[2], x[3])


def to_json(d: tuple) -> list:
    return ["excl", [list(f) for f in d[1]], d[2], d[3]]


def allowed_for_learning(d: tuple) -> bool:
    return split_of_doc(d) == 1 and d not in sb_docs() and d not in c_eval_docs()
