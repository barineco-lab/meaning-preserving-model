from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from ..curriculum import learn as LN
from ..reader import semantic as S
from ..world import cases as C
from ..world import linked as L
from ..world import vocab as V

N_BASES = 200
MIN_BASES = 20
PARTS = ("探索 1", "探索 2", "照合", "判定")
EDITS = ("E1", "E2", "E3p", "E3f", "E4", "E5", "E6s", "E6e")
ZEN_OTHER_MAX = 12
REF_EVENTS_MAX = 13
REF_EVENTS_MIN = 3


def sha(*parts) -> int:
    return int(hashlib.sha256(repr(parts).encode("utf-8")).hexdigest(), 16)


@dataclass
class Doc:
    task: str
    marked: bool
    q: tuple
    events: list
    dom: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def copy(self) -> "Doc":
        return Doc(self.task, self.marked, self.q, [dict(e) for e in self.events], list(self.dom), dict(self.meta))


def render_zen(d: Doc) -> list:
    marker = d.meta["marker"]
    evs = [C.s_event(e["actor"], e["food"], e["kind"], marker if (d.marked and e["main"]) else None, "AOV") for e in d.events]
    qp, food, kind = d.q
    return [C.s_domp(d.dom)] + evs + [C.q_ev(qp, food, kind)]


def render_ref(d: Doc) -> list:
    kind, F, prop = d.meta["kind"], d.meta["F"], d.meta["prop"]
    evs = [C.s_event(e["actor"], e["food"], kind) for e in d.events]
    return evs + [C.s_bel(F, prop, False, sono=d.marked), C.q_rel(d.q[0], kind, F, prop)]


def prefix_syms(d: Doc) -> list[str]:
    sents = render_zen(d) if d.task == "zen" else render_ref(d)
    toks, q_end = C.compose(sents, None, None)
    return [t.surf for t in toks[: q_end + 1]]


def prefix_ids(syms: list[str]) -> list[int]:
    return [V.ID[V.BOS]] + V.encode(syms)


def zen_doc(item, marked_marker: str) -> Doc:
    m = item.meta
    dist, pos = m["dist"], m["pos"]
    extra = "買う" if m["kind"] == "食べる" else "食べる"
    events = [dict(actor=p, food=f, kind=extra, main=False) for p, f in dist]
    events.insert(pos, dict(actor=m["actor"], food=m["food"], kind=m["kind"], main=True))
    return Doc("zen", item.marked, (m["qp"], m["food"], m["kind"]), events, list(m["dom"]), dict(marker=marked_marker, actor=m["actor"], member=m["member"], out_p=m["out_p"], extra_kind=extra))


def ref_doc(item) -> Doc:
    m = item.meta
    events = [dict(actor=a, food=f) for a, f in m["seq"]]
    protect = {m["seq"][m["x"]][0], m["seq"][m["y"]][0]}
    if m["typ"] == "D":
        protect.add(m["seq"][m["pq"]][0])
    return Doc("ref", item.marked, (m["qp"],), events, [], dict(kind=m["kind"] if "kind" in m else "食べる", F=m["F"], prop=m["prop"], protect=sorted(protect),
                                                                 later=m["seq"][m["y"]][0], other_q=sorted(p for p in protect if p != m["seq"][m["y"]][0])))


def group_questions(task: str, items: list) -> list[tuple]:
    out = []
    for k in range(0, len(items), 2):
        mk, um = items[k], items[k + 1]
        assert mk.marked and not um.marked
        out.append((mk, um))
    return out


def marker_of(item) -> str:
    return item.meta.get("marker") or "だけ"


def make_docs(task: str, q_pair: tuple, group_marker: str) -> tuple[Doc, Doc]:
    mk, um = q_pair
    if task == "zen":
        return zen_doc(mk, mk.meta["marker"] or group_marker), zen_doc(um, group_marker)
    return ref_doc(mk), ref_doc(um)


def is_other(d: Doc, e: dict) -> bool:
    if d.task == "zen":
        return not e["main"]
    return e["actor"] not in d.meta["protect"] and e["food"] != d.meta["F"]


def other_idx(d: Doc) -> list[int]:
    return [i for i, e in enumerate(d.events) if is_other(d, e)]


def new_event(d: Doc, rng: random.Random) -> dict:
    if d.task == "zen":
        return dict(actor=rng.choice(LN.PJ), food=rng.choice(LN.FJ), kind=d.meta["extra_kind"], main=False)
    pool = [p for p in LN.PJ if p not in d.meta["protect"]]
    return dict(actor=rng.choice(pool), food=rng.choice([f for f in LN.FJ if f != d.meta["F"]]))


def apply_edit(d: Doc, edit: str, rng: random.Random, partner: Doc | None, zen_other_max: int = ZEN_OTHER_MAX, ref_events: tuple[int, int] = (REF_EVENTS_MIN, REF_EVENTS_MAX)) -> Doc | None:
    e2 = d.copy()
    oth = other_idx(d)
    n = len(d.events)
    if edit == "E1":
        if not oth:
            return None
        if d.task == "ref" and n <= ref_events[0]:
            return None
        del e2.events[rng.choice(oth)]
    elif edit == "E2":
        cands = [i for i in range(n - 1) if (i in oth or i + 1 in oth) and (d.task == "zen" or (i in oth and i + 1 in oth))]
        if not cands:
            return None
        i = rng.choice(cands)
        e2.events[i], e2.events[i + 1] = e2.events[i + 1], e2.events[i]
    elif edit in ("E3p", "E3f"):
        if not oth:
            return None
        i = rng.choice(oth)
        if edit == "E3p":
            pool = [p for p in LN.PJ if p != d.events[i]["actor"] and (d.task == "zen" or p not in d.meta["protect"])]
            e2.events[i]["actor"] = rng.choice(pool)
        else:
            pool = [f for f in LN.FJ if f != d.events[i]["food"] and (d.task == "zen" or f != d.meta["F"])]
            e2.events[i]["food"] = rng.choice(pool)
    elif edit == "E4":
        if partner is None:
            return None
        e2 = partner.copy()
    elif edit == "E5":
        if d.task == "zen":
            order = [d.meta["actor"], d.meta["member"], d.meta["out_p"]]
            if d.q[0] not in order:
                return None
            nxt = order[(order.index(d.q[0]) + 1) % 3]
            e2.q = (nxt, d.q[1], d.q[2])
        else:
            others = d.meta["other_q"]
            target = d.meta["later"] if d.q[0] != d.meta["later"] else (others[0] if others else None)
            if target is None:
                return None
            e2.q = (target,)
    elif edit in ("E6s", "E6e"):
        if d.task == "zen" and len(oth) >= zen_other_max:
            return None
        if d.task == "ref" and n >= ref_events[1]:
            return None
        ev = new_event(d, rng)
        if edit == "E6s":
            e2.events.insert(0, ev)
        else:
            e2.events.append(ev)
    return e2


def signature(trace, answer: str, task: str) -> dict:
    outs, win = trace.outputs(), trace.window_outputs()
    if task == "zen":
        return {"探索 1": outs.get("mem"), "探索 2": {k: v for k, v in win.items() if k.startswith(("vs", "ve"))}, "照合": outs.get("sub"), "判定": (None, answer)}
    return {"探索 1": {k: v for k, v in win.items() if k.startswith("ne")}, "探索 2": {k: v for k, v in win.items() if k.startswith(("fwd", "bwd"))}, "照合": outs.get("food"), "判定": (outs.get("ref"), answer)}


def changed_parts(sa: dict, sb: dict) -> tuple[str, ...]:
    q = [p for p in ("探索 1", "探索 2", "照合") if sa[p] != sb[p]]
    upstream = bool(q)
    dec_node = sa["判定"][0] != sb["判定"][0]
    ans = sa["判定"][1] != sb["判定"][1]
    if dec_node or (ans and not upstream):
        q.append("判定")
    return tuple(q)


def group_name(q: tuple[str, ...]) -> str:
    return "、".join(q) if q else "空"


def role_of(task: str, item) -> str:
    if hasattr(item, "role"):
        return item.role
    from ..curriculum import compare as CP
    return CP.role_of_complex(task, item)


def base_groups(task: str, c_items: list, n_bases: int = N_BASES) -> list[tuple]:
    groups: dict = {}
    for it in c_items:
        groups.setdefault(it.group, []).append(it)
    keys = sorted(groups, key=lambda g: sha("base-order", g))
    return [(k, groups[k]) for k in keys[:n_bases]]


def build_pairs(task: str, c_items: list, tables, n_bases: int = N_BASES, zen_other_max: int = ZEN_OTHER_MAX, ref_events: tuple[int, int] = (REF_EVENTS_MIN, REF_EVENTS_MAX), check_split: bool = True) -> dict:
    """基底 200 組 ( 組の SHA-256 の昇順 ) の標識がある描画に、基本の編集を一つ適用して最小の対を作る。"""
    cands: dict[tuple, dict] = {}
    bases = base_groups(task, c_items, n_bases)
    n_tried = 0
    for gk, items in bases:
        qs = group_questions(task, items)
        qi = sha("base-q", gk) % len(qs)
        marker = qs[qi][0].meta.get("marker") or next((q[0].meta.get("marker") for q in qs if q[0].meta.get("marker")), "だけ")
        base, partner = make_docs(task, qs[qi], marker)
        base_role = role_of(task, qs[qi][0])
        syms_b = prefix_syms(base)
        ans_b, tr_b, _ = S.read_with_trace(tables, syms_b, windows=True)
        sig_b = signature(tr_b, ans_b, task)
        for edit in EDITS:
            rng = random.Random(sha("edit", gk, edit))
            e2 = apply_edit(base, edit, rng, partner, zen_other_max, ref_events)
            if e2 is None:
                continue
            n_tried += 1
            syms_e = prefix_syms(e2)
            if check_split and task == "ref" and edit in ("E1", "E2", "E3p", "E3f", "E6s", "E6e"):
                seq = tuple((e["actor"], e["food"]) for e in e2.events)
                if LN.split_of_complex("ref", (seq, e2.meta["prop"])) != LN.SPLIT_EVAL:
                    continue
            try:
                ans_e, tr_e, _ = S.read_with_trace(tables, syms_e, windows=True)
            except Exception:
                continue
            q = changed_parts(sig_b, signature(tr_e, ans_e, task))
            cands.setdefault(q, {}).setdefault(gk, []).append(dict(edit=edit, base_role=base_role, base=syms_b, edited=syms_e, ans_b=ans_b, ans_e=ans_e, order=sha("pick", gk, edit)))
    docs: list[list[int]] = []
    index: dict[tuple, int] = {}

    def add(syms: list[str]) -> int:
        key = tuple(syms)
        if key not in index:
            index[key] = len(docs)
            docs.append(prefix_ids(syms))
        return index[key]

    pairs, groups = [], {}
    for q in sorted(cands, key=lambda x: (len(x), x)):
        chosen = {gk: min(v, key=lambda c: c["order"]) for gk, v in cands[q].items()}
        groups[group_name(q)] = dict(parts=list(q), n_bases=len(chosen), usable=bool(len(chosen) >= MIN_BASES),
                                     edits={e: sum(1 for c in chosen.values() if c["edit"] == e) for e in EDITS if any(c["edit"] == e for c in chosen.values())},
                                     answer_changes=int(sum(c["ans_b"] != c["ans_e"] for c in chosen.values())))
        for gk, c in sorted(chosen.items(), key=lambda kv: sha("order", kv[0])):
            pairs.append(dict(group=group_name(q), base=add(c["base"]), edited=add(c["edited"]), ans_b=c["ans_b"], ans_e=c["ans_e"], edit=c["edit"], base_role=c["base_role"]))
    return dict(task=task, ids=docs, pairs=pairs, groups=groups, n_bases=len(bases), n_candidates=n_tried)


def build_all(tables, c_sets: dict) -> dict:
    return {t: build_pairs(t, c_sets[t].items, tables) for t in ("zen", "ref")}


def doc_digest(pairs: dict) -> dict:
    return {t: hashlib.sha256(repr(v["ids"]).encode("utf-8")).hexdigest() for t, v in pairs.items()}


def annotate_base_roles(pairs: dict, sets: dict, tables) -> dict:
    """保存済みの対に、基底の問いの役割を加える ( 文書の列は変えない )。"""
    spec = {"zen": ("C", {}), "ref": ("C", {}), "zen_mid": ("M", dict(zen_other_max=3)), "ref_mid": ("M", dict(ref_events=(2, 5)))}
    for key, pv in pairs.items():
        task = key.split("_")[0]
        kind = spec[key][0]
        roles = {}
        for gk, items in base_groups(task, sets[kind][task].items):
            qs = group_questions(task, items)
            qi = sha("base-q", gk) % len(qs)
            marker = qs[qi][0].meta.get("marker") or next((q[0].meta.get("marker") for q in qs if q[0].meta.get("marker")), "だけ")
            base, _ = make_docs(task, qs[qi], marker)
            roles[tuple(prefix_ids(prefix_syms(base)))] = role_of(task, qs[qi][0])
        for p in pv["pairs"]:
            p["base_role"] = roles[tuple(pv["ids"][p["base"]])]
    return pairs
