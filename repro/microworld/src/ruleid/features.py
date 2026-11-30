from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from ..world import cases as C
from ..world import vocab as V

EVENT_TYPES = ("EV", "ZENS", "ZENV3", "ZENO")
FACT_TYPES = ("BELP", "BELN", "REFS")
CAP = 5

SEQS = {
    "events": {"actor": ("人物",), "obj": ("食べ物",), "kind": ("種類",)},
    "dom": {"item": ("人物", "食べ物")},
    "facts": {"noun": ("動物", "食べ物"), "prop": ("性質",)},
    "frame": {"item": ("性質",)},
}
LITERALS = {"events": ("marker",), "dom": (), "facts": ("neg", "sono"), "frame": ()}
ANCHORS = ("qactor", "qobj", "qnoun", "qprop", "qverb", "fnoun")
QUESTION_SLOTS = {"qactor": "qactor", "qobj": "qobj", "qnoun": "qnoun", "qprop": "qprop", "qverb": "qverb"}
MAX_TERMS = 3


@dataclass
class Parsed:
    events: list[dict]
    dom: list[dict]
    facts: list[dict]
    frame: list[dict]
    anchors: dict[str, str]
    marked: bool
    n_sents: int
    mention_sents: dict[str, list[int]]


def klass(sym: str) -> str | None:
    if sym in C.VERB_KIND:
        return "種類"
    return V.symbol_class(sym)


def anchor_class(name: str, value: str) -> str | None:
    return "種類" if name == "qverb" else V.symbol_class(value)


def kind_of(sym: str) -> str:
    return C.VERB_KIND[sym]


def parse(toks: list) -> Parsed:
    by_sent: dict[int, list] = {}
    for t in toks:
        by_sent.setdefault(t.sent, []).append(t)
    events, dom, facts, frame = [], [], [], []
    anchors: dict[str, str] = {}
    marked = False
    mention_sents: dict[str, list[int]] = {}
    ctx_sents = [si for si, ts in sorted(by_sent.items()) if not ts[0].stype.startswith("Q")]
    for si, ts in sorted(by_sent.items()):
        st = ts[0].stype
        slots: dict[str, list[str]] = {}
        for t in ts:
            slots.setdefault(t.slot, []).append(t.sym)
        if st.startswith("Q"):
            for name in QUESTION_SLOTS:
                if name in slots:
                    anchors[name] = kind_of(slots[name][0]) if name == "qverb" else slots[name][0]
            continue
        has_marker = any(t.slot in ("marker", "sono") for t in ts) or st == "FRAME"
        marked = marked or has_marker
        for t in ts:
            if klass(t.sym) is not None or t.sym in C.VERB_KIND:
                mention_sents.setdefault(kind_of(t.sym) if t.sym in C.VERB_KIND else t.sym, []).append(si)
        if st in EVENT_TYPES:
            events.append(dict(actor=slots["actor"][0], obj=slots["obj"][0], kind=kind_of(slots["verb"][0]), marker=bool(slots.get("marker"))))
        elif st == "DOMP":
            dom += [dict(item=p) for p in slots.get("dm", [])]
        elif st == "DOMF":
            dom += [dict(item=p) for p in slots.get("dm", [])]
        elif st in FACT_TYPES:
            facts.append(dict(noun=slots["noun"][0], prop=slots["prop"][0], neg=(st == "BELN"), sono=(st == "REFS")))
            anchors["fnoun"] = slots["noun"][0]
        elif st == "FRAME":
            frame += [dict(item=p) for p in slots.get("fm", [])]
    return Parsed(events, dom, facts, frame, anchors, marked, len(ctx_sents), mention_sents)


def _terms(seq: str, p: Parsed) -> list[tuple[str, str, str | None]]:
    out = []
    for field, classes in SEQS[seq].items():
        for a in ANCHORS:
            if a in p.anchors and anchor_class(a, p.anchors[a]) in classes:
                out.append((field, a, None))
    for lit in LITERALS[seq]:
        out.append((lit, "", "1"))
        out.append((lit, "", "0"))
    return out


def term_name(t: tuple) -> str:
    field, a, lit = t
    return f"{field}={a}" if lit is None else (f"{field}" if lit == "1" else f"¬{field}")


def subsets(terms: list) -> list[tuple]:
    out = []
    for r in range(1, MAX_TERMS + 1):
        for comb in itertools.combinations(terms, r):
            fields = [t[0] for t in comb]
            if len(set(fields)) == len(fields):
                out.append(comb)
    return out


def match_list(seq: list[dict], comb: tuple, anchors: dict[str, str]) -> list[bool]:
    res = []
    for e in seq:
        ok = True
        for field, a, lit in comb:
            if lit is None:
                ok = ok and e.get(field) == anchors.get(a)
            else:
                ok = ok and (bool(e.get(field)) == (lit == "1"))
        res.append(ok)
    return res


AGGS = ("count", "first", "last", "at0", "at1", "at2", "atl1", "atl2", "atl3")


def aggregates(m: list[bool]) -> dict[str, int]:
    n = len(m)
    idx = [i for i, x in enumerate(m) if x]
    g = lambda k: int(m[k]) if 0 <= k < n else 0
    return dict(count=min(len(idx), CAP), first=(idx[0] + 1 if idx else 0), last=(n - idx[-1] if idx else 0),
                at0=g(0), at1=g(1), at2=g(2), atl1=g(n - 1), atl2=g(n - 2), atl3=g(n - 3))


def compute(p: Parsed) -> dict[str, int]:
    f: dict[str, int] = {"marked": int(p.marked), "n_sents": min(p.n_sents, 20)}
    for seq in SEQS:
        s = getattr(p, seq)
        f[f"len({seq})"] = min(len(s), 14)
        for comb in subsets(_terms(seq, p)):
            m = match_list(s, comb, p.anchors)
            name = "&".join(term_name(t) for t in comb)
            for k, v in aggregates(m).items():
                f[f"{seq}[{name}].{k}"] = v
    for a, val in p.anchors.items():
        ms = p.mention_sents.get(val, [])
        f[f"mentions({a}).count"] = min(len(ms), 6)
        f[f"mentions({a}).first_sent"] = (ms[0] + 1 if ms else 0)
        f[f"mentions({a}).last_from_end"] = (p.n_sents - ms[-1] if ms else 0)
    return f


def toks_of(item) -> list:
    return item.case.toks[: item.case.q_end + 1]


def feature_matrix(items: list, names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    rows = [compute(parse(toks_of(it))) for it in items]
    if names is None:
        seen: dict[str, None] = {}
        for r in rows:
            for k in r:
                seen.setdefault(k, None)
        names = sorted(seen)
    X = np.array([[r.get(k, 0) for k in names] for r in rows], dtype=np.int16)
    return X, names
