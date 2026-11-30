from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..world import vocab as V
from . import reference_reader as R

WINDOW_MAX = dict(zen=4, excl=3, ref=12)
UNKNOWN, NONE = "U", "none"


@dataclass
class Node:
    kind: str
    name: str
    inputs: tuple[str, ...]
    out: bool = False
    other: bool = False
    windowed: bool = False
    value: Any = None
    windows: dict[str, Any] = field(default_factory=dict)


class Trace:
    def __init__(self, windows: bool = False) -> None:
        self.nodes: list[Node] = []
        self.with_windows = windows

    def _add(self, node: Node) -> Node:
        self.nodes.append(node)
        return node

    def scan(self, name: str, seq: list, pred: Callable, proj: Callable | None = None, *, last: bool = False, out: bool = False,
             other: bool = False, doc_level: bool = False, sides: str = "se", inputs: tuple[str, ...] = (), as_bool: bool = False):
        hits = [i for i, e in enumerate(seq) if pred(e)]
        hit = (hits[-1] if last else hits[0]) if hits else None
        node = Node("scan", name, inputs, out=out, other=other, windowed=doc_level)
        node.value = None if hit is None else (hit, seq[hit])
        if as_bool:
            node.value = hit is not None
        if doc_level and self.with_windows:
            pr = proj or (lambda i, e: True)
            for k in range(1, WINDOW_MAX_ALL + 1):
                for side in sides:
                    idx = range(min(k, len(seq))) if side == "s" else range(max(0, len(seq) - k), len(seq))
                    wh = [i for i in idx if pred(seq[i])]
                    wh = (wh[-1] if last else wh[0]) if wh else None
                    if wh is not None:
                        v = pr(wh, seq[wh])
                    else:
                        v = NONE if k >= len(seq) else UNKNOWN
                    node.windows[f"{name}{side}{k}"] = v
        return self._add(node)

    def scan_rel(self, name: str, windows: dict, inputs: tuple[str, ...] = ()):
        node = Node("scan", name, inputs, windowed=True)
        node.windows = dict(windows)
        return self._add(node)

    def compare(self, name: str, a: Any, b: Any, fn: Callable | None = None, *, out: bool = True, other: bool = False, inputs: tuple[str, ...] = ()):
        node = Node("compare", name, inputs, out=out, other=other)
        node.value = fn(a, b) if fn else (a == b)
        return self._add(node)

    def decide(self, name: str, *inputs, fn: Callable, out: bool = False, input_names: tuple[str, ...] = ()):
        node = Node("decide", name, input_names, out=out)
        node.value = fn(*inputs)
        return self._add(node)

    def outputs(self) -> dict[str, Any]:
        return {n.name: n.value for n in self.nodes if n.out}

    def window_outputs(self) -> dict[str, Any]:
        out = {}
        for n in self.nodes:
            out.update(n.windows)
        return out


WINDOW_MAX_ALL = max(WINDOW_MAX.values())


@dataclass
class Event:
    actor: str
    food: str
    kind: str
    marker: str | None
    on: str
    si: int


@dataclass
class Doc:
    events: list[Event] = field(default_factory=list)
    domain_p: list[str] = field(default_factory=list)
    domain_f: list[str] = field(default_factory=list)
    domain_actor: str | None = None
    frames: list[list[str]] = field(default_factory=list)
    facts: list[tuple] = field(default_factory=list)
    q: tuple | None = None
    marks: dict = field(default_factory=dict)


def parse(tables: R.Tables, toks: list[str]) -> Doc:
    Rl, can, mk = tables.role, tables.canon, tables.markers
    doc = Doc(marks=mk)
    for si, s in enumerate(R.split_sents(toks)):
        core = [t for t in s if t != "。"]
        if "か" == core[-1] and "か" in core:
            doc.q = (si, core)
            continue
        if core[-1] == "来ました":
            doc.domain_p += [can(t) for t in core if Rl.get(t) == "person"]
            continue
        if core[-1] == "買いました" and "、" in core and Rl.get(core[0]) == "person":
            doc.domain_actor = can(core[0])
            doc.domain_f = [can(t) for t in core[3:] if Rl.get(t) == "food"]
            continue
        if core[-1] in ("食べました", "買いました"):
            kind = "食べる" if core[-1] == "食べました" else "買う"
            actor = next(can(t) for t in core if Rl.get(t) == "person")
            food = next(can(t) for t in core if Rl.get(t) == "food")
            marker = next((t for t in core if t in ("だけ", "のみ")), None)
            on = ""
            if marker:
                mi = core.index(marker)
                on = "actor" if Rl.get(core[mi - 1]) == "person" else "obj"
            doc.events.append(Event(actor, food, kind, marker, on, si))
            continue
        if core[-1] == "です" and ("どちら" in core or "どれ" in core):
            doc.frames.append([can(t) for t in core if Rl.get(t) == "prop"])
            continue
        if Rl.get(core[0]) == "axis":
            doc.frames.append([can(t) for t in core if Rl.get(t) == "prop"])
            continue
        has_sono = core[0] == "その"
        body = core[1:] if has_sono else core
        doc.facts.append((can(body[0]), can(body[2]), "では" in body, has_sono, si))
    return doc


def read_zen(T: Trace, doc: Doc, qc: list[str], tables: R.Tables) -> str:
    can = tables.canon
    qp, qf = can(qc[0]), can(qc[2])
    qkind = "食べる" if qc[-2] == "食べました" else "買う"
    foodmode = bool(doc.domain_f)
    ent = qf if foodmode else qp
    dom = doc.domain_f if foodmode else doc.domain_p
    marks = {t for t in ("だけ", "のみ") if t in doc.marks}
    mem = T.scan("mem", dom, lambda e: e == ent, out=True, as_bool=True)
    main = T.scan("v", doc.events, lambda e: e.kind == qkind and (foodmode or e.food == qf), doc_level=True,
                  proj=lambda i, e: (e.food == ent) if foodmode else (e.actor == ent), out=False, inputs=("mem",))
    ev = main.value[1] if main.value else None
    sub = T.compare("sub", (ev.food if foodmode else ev.actor) if ev else None, ent, inputs=("v",))

    def judge(m, s):
        if s:
            return "はい"
        if ev is not None and ev.marker in marks and ev.on == ("obj" if foodmode else "actor") and m:
            return "いいえ"
        return "わかりません"
    return T.decide("answer", mem.value, sub.value, fn=judge, input_names=("mem", "sub"))


def _role_of(facts, subject, members, prop_excl=None):
    hit = [(n_, neg) for n_, p, neg, _, _ in facts if n_ == subject and p in members]
    return None if not hit else ("neg" if hit[0][1] else "pos")


def read_excl(T: Trace, doc: Doc, qc: list[str], tables: R.Tables) -> str:
    can = tables.canon
    qn, qprop = can(qc[0]), can(qc[2])
    frame_marked = "文:どちら/どれ" in doc.marks and bool(doc.frames)
    fr = T.scan("axis", doc.frames, lambda f: qprop in f, out=False)
    members = fr.value[1] if fr.value else []
    other_members = [m for m in members if m != qprop]

    def proj(i, e):
        return "neg" if e[2] else "pos"
    role_scan = T.scan("r", doc.facts, lambda f: f[0] == qn and f[1] in other_members, proj=proj, doc_level=True, inputs=("axis",))
    role = proj(*role_scan.value) if role_scan.value else NONE
    has = T.compare("has", role, NONE, fn=lambda a, b: a != b, inputs=("r",))
    neg = T.compare("neg", role, "neg", inputs=("r",))
    animals = []
    for n_, p, _, _, _ in doc.facts:
        if n_ not in animals:
            animals.append(n_)
    all_members = [m for f in doc.frames for m in f]
    other_axis = [m for f in doc.frames if qprop not in f for m in f]
    o_scan = T.scan("o_role", doc.facts, lambda f: f[0] == qn and f[1] in other_axis, proj=proj, other=True, inputs=("axis",))
    o_role = proj(*o_scan.value) if o_scan.value else NONE
    T.compare("o_has", o_role, NONE, fn=lambda a, b: a != b, other=True, inputs=("o_role",))
    T.compare("o_neg", o_role, "neg", other=True, inputs=("o_role",))
    others = [a for a in animals if a != qn]
    a_scan = T.scan("a_role", doc.facts, lambda f: bool(others) and f[0] == others[0] and f[1] in members, proj=proj, other=True, inputs=("axis",))
    a_role = proj(*a_scan.value) if a_scan.value else NONE
    T.compare("a_has", a_role, NONE, fn=lambda a, b: a != b, other=True, inputs=("a_role",))
    T.compare("a_neg", a_role, "neg", other=True, inputs=("a_role",))

    def judge(h, n):
        if not frame_marked or not h:
            return "わかりません"
        return "はい" if n else "いいえ"
    return T.decide("answer", has.value, neg.value, fn=judge, input_names=("has", "neg"))


def read_ref(T: Trace, doc: Doc, qc: list[str], tables: R.Tables) -> str:
    can = tables.canon
    qp = can(qc[0])
    sono = "その" in doc.marks
    kind = "食べる" if "食べた" in qc else "買う"
    sono_facts = [f for f in doc.facts if f[3]]
    fact = sono_facts[-1] if sono_facts else (doc.facts[-1] if doc.facts else None)
    F = fact[0] if fact else None
    evs = [e for e in doc.events if e.kind == kind]
    qi = next((i for i, e in enumerate(evs) if e.actor == qp), None)
    isF = [e.food == F for e in evs]

    def proj_ne(i, e):
        return qi is not None and i == qi
    near = T.scan("n", evs, lambda e: e.food == F, proj=proj_ne, last=True, doc_level=True, sides="e")
    food = T.compare("food", evs[qi].food if qi is not None else None, F, inputs=("n",))
    rel = {}
    if qi is not None and T.with_windows:
        for k in range(1, WINDOW_MAX["ref"] + 1):
            rel[f"fwd{k}"] = int(any(isF[qi + 1: qi + 1 + k]))
            rel[f"bwd{k}"] = int(any(isF[max(0, qi - k): qi]))
    T.scan_rel("fb", rel, inputs=("food",))
    last_i = near.value[0] if near.value else None
    ref = T.decide("ref", food.value, last_i, fn=lambda f, li: bool(f) and qi is not None and li == qi, out=True, input_names=("food", "n"))

    def judge(fd, rf):
        if qi is None or fact is None:
            return "わかりません"
        if fact[3] and sono:
            return "はい" if rf else "わかりません"
        return "どちらとも読めます" if fd else "わかりません"
    return T.decide("answer", food.value, ref.value, fn=judge, input_names=("food", "ref"))


READERS = dict(zen=read_zen, excl=read_excl, ref=read_ref)


def classify_question(tables: R.Tables, qc: list[str]) -> str:
    if "食べた" in qc or "買った" in qc:
        return "ref"
    if qc[-2] == "です":
        return "excl"
    return "zen"


def read_with_trace(tables: R.Tables, prefix_toks: list[str], windows: bool = False) -> tuple[str, Trace, str]:
    doc = parse(tables, prefix_toks)
    T = Trace(windows)
    task = classify_question(tables, doc.q[1])
    ans = READERS[task](T, doc, doc.q[1], tables)
    return ans.value if isinstance(ans, Node) else ans, T, task


def read(tables: R.Tables, prefix_toks: list[str]) -> str:
    return read_with_trace(tables, prefix_toks)[0]
