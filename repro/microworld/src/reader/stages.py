from __future__ import annotations

from .semantic import Node, Trace

EXPECTED = {
    "zen": [("探索 1", ("mem",), ()), ("探索 2", (), ("vs", "ve")), ("照合", ("sub",), ()), ("判定", (), ())],
    "excl": [("探索 1", (), ()), ("探索 2", (), ("rs", "re")), ("照合と判定", ("has", "neg"), ()),
             ("他の軸と他の動物", ("a_has", "a_neg", "o_has", "o_neg"), ())],
    "ref": [("探索 1", (), ("ne",)), ("照合", ("food",), ()), ("探索 2", (), ("fwd", "bwd")), ("判定", ("ref",), ())],
}


def _window_prefixes(node: Node) -> tuple[str, ...]:
    import re
    names = {re.sub(r"\d+$", "", k) for k in node.windows}
    return tuple(sorted(names))


def derive(trace: Trace) -> list[tuple]:
    by_name = {n.name: n for n in trace.nodes}
    rows: list[dict] = []
    other = {"label": "他の軸と他の動物", "outs": set(), "win": set()}
    n_scan = 0
    for n in trace.nodes:
        if n.other:
            if n.out:
                other["outs"].add(n.name)
            continue
        if n.kind == "scan":
            n_scan += 1
            rows.append(dict(label=f"探索 {n_scan}", outs={n.name} if n.out else set(), win=set(_window_prefixes(n)), kind="scan"))
        elif n.kind == "compare":
            if rows and rows[-1]["kind"] == "compare":
                rows[-1]["outs"] |= {n.name} if n.out else set()
            else:
                rows.append(dict(label="照合", outs={n.name} if n.out else set(), win=set(), kind="compare"))
        else:
            ins = [by_name[i] for i in n.inputs if i in by_name]
            if rows and rows[-1]["kind"] == "compare" and ins and all(i.kind == "compare" for i in ins):
                rows[-1]["label"] = "照合と判定"
                rows[-1]["outs"] |= {n.name} if n.out else set()
            elif rows and rows[-1]["kind"] == "decide":
                rows[-1]["outs"] |= {n.name} if n.out else set()
            else:
                rows.append(dict(label="判定", outs={n.name} if n.out else set(), win=set(), kind="decide"))
    if other["outs"]:
        rows.append(dict(label=other["label"], outs=other["outs"], win=set(), kind="other"))
    return [(r["label"], tuple(sorted(r["outs"])), tuple(sorted(r["win"]))) for r in rows]


def normalized_expected(task: str) -> list[tuple]:
    return [(a, tuple(sorted(b)), tuple(sorted(c))) for a, b, c in EXPECTED[task]]


def subprocedure_inputs(trace: Trace) -> dict[str, tuple[str, ...]]:
    bs = tuple(sorted(n.name for n in trace.nodes if n.out and not n.other))
    bo = tuple(sorted(n.name for n in trace.nodes if n.out and n.other))
    return dict(B_S=bs, B_O=bo)
