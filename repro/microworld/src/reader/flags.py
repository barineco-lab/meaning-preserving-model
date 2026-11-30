from __future__ import annotations

import numpy as np

from . import reference_reader as R
from . import semantic as S

CHANNELS = ("mem", "sub", "has", "neg", "food_a", "food_b", "ref")
CI = {c: i for i, c in enumerate(CHANNELS)}


def spans(toks: list[str]) -> list[tuple[int, int]]:
    out, st = [], 0
    for i, t in enumerate(toks):
        if t == "。":
            out.append((st, i + 1))
            st = i + 1
    if st < len(toks):
        out.append((st, len(toks)))
    return out


def flag_matrix(tables: R.Tables, toks: list[str]) -> np.ndarray:
    F = np.zeros((len(toks) + 1, len(CHANNELS)), dtype=np.float32)
    sp = spans(toks)
    doc = S.parse(tables, toks)
    task = S.classify_question(tables, doc.q[1])
    qc = doc.q[1]
    can = tables.canon

    def put(si: int, ch: str, only: str | None = None) -> None:
        a, b = sp[si]
        F[a + 1: b + 1, CI[ch]] = 1.0

    if task == "zen":
        qp, qf = can(qc[0]), can(qc[2])
        qkind = "食べる" if qc[-2] == "食べました" else "買う"
        foodmode = bool(doc.domain_f)
        ent = qf if foodmode else qp
        dom = doc.domain_f if foodmode else doc.domain_p
        if ent in dom:
            for si, (a, b) in enumerate(sp):
                core = toks[a:b]
                if core and core[-1] == "。" and len(core) > 1 and (core[-2] == "来ました" or (core[-2] == "買いました" and "、" in core and tables.role.get(core[0]) == "person")):
                    for k in range(a, b):
                        if can(toks[k]) == ent:
                            F[k + 1, CI["mem"]] = 1.0
        main = next((e for e in doc.events if e.kind == qkind and (foodmode or e.food == qf)), None)
        if main is not None and ((main.food if foodmode else main.actor) == ent):
            put(main.si, "sub")
    elif task == "excl":
        qn, qprop = can(qc[0]), can(qc[2])
        fr = next((f for f in doc.frames if qprop in f), None)
        others = [m for m in (fr or []) if m != qprop]
        hit = next((f for f in doc.facts if f[0] == qn and f[1] in others), None)
        if hit is not None:
            put(hit[4], "has")
            if hit[2]:
                put(hit[4], "neg")
    else:
        qp = can(qc[0])
        kind = "食べる" if "食べた" in qc else "買う"
        sono_facts = [f for f in doc.facts if f[3]]
        fact = sono_facts[-1] if sono_facts else (doc.facts[-1] if doc.facts else None)
        Fd = fact[0] if fact else None
        evs = [e for e in doc.events if e.kind == kind]
        qi = next((i for i, e in enumerate(evs) if e.actor == qp), None)
        if qi is not None:
            e = evs[qi]
            put(e.si, "food_a")
            if e.food == Fd:
                put(e.si, "food_b")
                last = max((i for i, x in enumerate(evs) if x.food == Fd), default=None)
                if last == qi:
                    put(e.si, "ref")
    return F


def select(F: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    return F[:, [CI[n] for n in names]]
