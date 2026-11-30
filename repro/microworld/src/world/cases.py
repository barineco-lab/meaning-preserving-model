# 生成の段: 命題から文への写像。評価側が答えと命題を持つ。学習経路は文字列だけを読む。
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import vocab as V

YES, NO, UNK, AMB = "はい", "いいえ", "わかりません", "どちらとも読めます"
VERB_FORM = {"食べる": "食べました", "買う": "買いました", "来る": "来ました"}
VERB_REL = {"食べる": "食べた", "買う": "買った", "来る": "来た"}
VERB_KIND = {"食べました": "食べる", "買いました": "買う", "来ました": "来る",
             "食べた": "食べる", "買った": "買う", "来た": "来る"}


@dataclass
class Tok:
    sym: str          # 正規の記号 (表記の別形を戻した値)
    slot: str         # 文の中の役割 (評価側の構造の標識)
    sent: int = 0     # 文の番号
    stype: str = ""   # 文の型
    surf: str = ""    # 表記の別形を適用した記号


@dataclass
class Case:
    family: str                  # zen, excl, ref, freq_zen, freq_excl, freq_ref, direct
    level: int
    variant: str
    marked: bool
    props: dict[str, Any]
    toks: list[Tok]
    answer: str | None
    q_end: int | None            # 問いの文の最後の句点の位置 ( BOS を含まない列 )
    content_key: str
    labels: dict[str, Any] = field(default_factory=dict)

    def surface(self, with_answer: bool = True) -> list[str]:
        out = [t.surf for t in self.toks]
        if with_answer and self.answer is not None:
            out += [self.answer, "。"]
        return out

    def question_prefix(self) -> list[str]:
        """答えの記号を除いた、問いの文の句点で終わる列。"""
        assert self.q_end is not None
        return [t.surf for t in self.toks[: self.q_end + 1]]


# ---- 文の部品 ----------------------------------------------------------------

Sent = tuple[str, list[tuple[str, str]]]


def s_domp(persons: list[str]) -> Sent:
    toks: list[tuple[str, str]] = []
    for i, p in enumerate(persons):
        if i:
            toks.append(("と", "f"))
        toks.append((p, "dm"))
    toks += [("が", "f"), ("来ました", "verb"), ("。", "f")]
    return "DOMP", toks


def s_domf(actor: str, foods: list[str]) -> Sent:
    toks = [(actor, "actor"), ("は", "f"), ("、", "f")]
    for i, f in enumerate(foods):
        if i:
            toks.append(("と", "f"))
        toks.append((f, "dm"))
    toks += [("を", "f"), ("買いました", "verb"), ("。", "f")]
    return "DOMF", toks


def s_event(actor: str, food: str, kind: str, marker: str | None = None,
            order: str = "AOV", objmark: bool = False) -> Sent:
    verb = (VERB_FORM[kind], "verb")
    if objmark:
        toks = [(actor, "actor"), ("は", "f"), (food, "obj")]
        if marker:
            toks.append((marker, "marker"))
        toks += [("を", "f"), verb, ("。", "f")]
        return ("ZENO" if marker else "EV"), toks
    a = [(actor, "actor")] + ([(marker, "marker")] if marker else []) + [("が", "f")]
    o = [(food, "obj"), ("を", "f")]
    toks = (a + o if order == "AOV" else o + a) + [verb, ("。", "f")]
    if marker:
        return ("ZENS" if order == "AOV" else "ZENV3"), toks
    return "EV", toks


def s_came(person: str) -> Sent:
    return "CAME", [(person, "actor"), ("が", "f"), ("来ました", "verb"), ("。", "f")]


def s_frame(axis: str, members: list[str]) -> Sent:
    toks = [(axis, "axis"), ("は", "f"), ("、", "f")]
    for m in members:
        toks += [(m, "fm"), ("か", "f")]
    toks += [("の", "f"), ("どちら" if len(members) == 2 else "どれ", "fdecl"), ("か", "f"), ("です", "f"), ("。", "f")]
    return "FRAME", toks


def s_bel(noun: str, prop: str, neg: bool, sono: bool = False) -> Sent:
    toks: list[tuple[str, str]] = []
    if sono:
        toks.append(("その", "sono"))
    toks += [(noun, "noun"), ("は", "f"), (prop, "prop")]
    if neg:
        toks += [("では", "neg"), ("ありません", "neg")]
    else:
        toks.append(("です", "f"))
    toks.append(("。", "f"))
    return ("BELN" if neg else ("REFS" if sono else "BELP")), toks


def q_bel(noun: str, prop: str) -> Sent:
    return "QBEL", [(noun, "qnoun"), ("は", "f"), (prop, "qprop"), ("です", "f"), ("か", "f"), ("。", "f")]


def q_sono(food: str, prop: str) -> Sent:
    return "QSONO", [("その", "sono"), (food, "qnoun"), ("は", "f"), (prop, "qprop"), ("です", "f"), ("か", "f"), ("。", "f")]


def q_rel(person: str, kind: str, food: str, prop: str) -> Sent:
    return "QREL", [(person, "qactor"), ("が", "f"), (VERB_REL[kind], "qverb"), (food, "qnoun"), ("は", "f"),
                    (prop, "qprop"), ("です", "f"), ("か", "f"), ("。", "f")]


def q_ev(person: str, food: str, kind: str) -> Sent:
    return "QEV", [(person, "qactor"), ("は", "f"), (food, "qobj"), ("を", "f"), (VERB_FORM[kind], "qverb"),
                   ("か", "f"), ("。", "f")]


def compose(sents: list[Sent], u: list[float] | None, answer: str | None) -> tuple[list[Tok], int | None]:
    toks: list[Tok] = []
    q_end = None
    for si, (stype, items) in enumerate(sents):
        for sym, slot in items:
            toks.append(Tok(sym, slot, si, stype))
        if stype.startswith("Q"):
            q_end = len(toks) - 1
    ordinal = isinstance(u, tuple)
    uu = u[1] if ordinal else u
    k = 0
    for i, t in enumerate(toks):
        t.surf = t.sym
        if uu is not None and t.sym in V.VARIANT:
            j = k if ordinal else i
            k += 1
            if uu[j % len(uu)] < 0.3:
                t.surf = V.VARIANT[t.sym]
    return toks, q_end


def sent_kind(stype: str, items: list[tuple[str, str]]) -> str | None:
    for sym, slot in items:
        if slot in ("verb", "qverb"):
            return VERB_KIND[sym]
    return None


# ---- 族ごとの構築 ------------------------------------------------------------

def _key(*parts: Any) -> str:
    return "|".join(repr(p) for p in parts)


def build_zen(p: dict[str, Any], u: list[float] | None) -> Case:
    marker = p.get("marker")
    if p["domain_type"] == "person":
        sents = [s_domp(p["domain"]),
                 s_event(p["actor"], p["food"], p["kind"], marker, p.get("order", "AOV")),
                 q_ev(p["qp"], p["food"], p["qk"])]
        if p["qk"] != p["kind"]:
            ans = UNK
        elif p["qp"] == p["actor"]:
            ans = YES
        elif marker and p["qp"] in p["domain"]:
            ans = NO
        else:
            ans = UNK
        key = _key("zen", "person", tuple(sorted(p["domain"])), p["actor"], p["food"], p["kind"], p["qp"], p["qk"])
    else:
        sents = [s_domf(p["actor"], p["domain"]),
                 s_event(p["actor"], p["food"], "食べる", marker, objmark=True),
                 q_ev(p["actor"], p["qf"], "食べる")]
        if p["qf"] == p["food"]:
            ans = YES
        elif marker and p["qf"] in p["domain"]:
            ans = NO
        else:
            ans = UNK
        key = _key("zen", "food", tuple(sorted(p["domain"])), p["actor"], p["food"], p["qf"])
    toks, q_end = compose(sents, u, ans)
    return Case("zen", p["level"], p.get("variant", ""), bool(marker), dict(p), toks, ans, q_end, key,
                {"task": "zen", "domain_type": p["domain_type"], "sents": sents})


def build_excl(p: dict[str, Any], u: list[float] | None) -> Case:
    frames = p["frames"]
    fs = [s_frame(ax, list(mem)) for ax, mem in frames]
    facts = [s_bel(p["subject"], pr, pol == "-") for pr, pol in p["facts"]]
    q = q_bel(p["subject"], p["qprop"])
    sents = (facts + fs if p.get("frame_after") else fs + facts) + [q]
    fdict = dict(p["facts"])
    qp = p["qprop"]
    if qp in fdict:
        ans = YES if fdict[qp] == "+" else NO
    else:
        ans = UNK
        for ax, mem in frames:
            if qp in mem:
                pos = [x for x in mem if x != qp and fdict.get(x) == "+"]
                neg = [x for x in mem if x != qp and fdict.get(x) == "-"]
                if pos:
                    ans = NO
                elif len(neg) == len(mem) - 1:
                    ans = YES
    key = _key("excl", p["subject"], tuple(sorted(p["facts"])), qp)
    toks, q_end = compose(sents, u, ans)
    return Case("excl", p["level"], p.get("variant", ""), bool(frames), dict(p), toks, ans, q_end, key,
                {"task": "excl", "domain_type": "none", "sents": sents})


def build_direct(p: dict[str, Any], u: list[float] | None) -> Case:
    facts = [s_bel(p["subject"], pr, pol == "-") for pr, pol in p["facts"]]
    sents = facts + [q_bel(p["subject"], p["qprop"])]
    ans = YES if dict(p["facts"])[p["qprop"]] == "+" else NO
    key = _key("excl", p["subject"], tuple(sorted(p["facts"])), p["qprop"])
    toks, q_end = compose(sents, u, ans)
    return Case("direct", p["level"], p.get("variant", ""), False, dict(p), toks, ans, q_end, key,
                {"task": "excl", "domain_type": "none", "sents": sents})


def build_ref(p: dict[str, Any], u: list[float] | None) -> Case:
    ev = p["events"]
    kind = p["kind"]
    marked = p["marked"]
    sents: list[Sent] = [s_event(a, f, kind) for a, f in ev]
    if p.get("gap"):
        sents.append(s_came(p["gap"]))
    food = ev[-1][1]
    sents.append(s_bel(food, p["prop"], False, sono=marked))
    qform = p["qform"]
    if qform == "rel":
        sents.append(q_rel(p["qp"], kind, food, p["prop"]))
    elif qform == "sono":
        sents.append(q_sono(food, p["prop"]) if marked else q_bel(food, p["prop"]))
    else:
        sents.append(q_ev(p["qp"], food, kind))
    has_event = any(a == p.get("qp") for a, _ in ev)
    if qform == "event":
        ans = YES if has_event else UNK
    elif qform == "sono":
        ans = YES if marked else AMB
    else:
        if not has_event:
            ans = UNK
        elif marked:
            ans = YES if ev[-1][0] == p["qp"] else UNK
        else:
            ans = AMB
    key = _key("ref", tuple(ev), p["prop"], p.get("qp") if qform != "sono" else None, qform)
    toks, q_end = compose(sents, u, ans)
    return Case("ref", p["level"], p.get("variant", ""), marked, dict(p), toks, ans, q_end, key,
                {"task": "ref", "domain_type": "none", "sents": sents})


def build_freq(p: dict[str, Any], u: list[float] | None) -> Case:
    t = p["task"]
    if t == "zen":
        sents = [s_domp(p["domain"]), s_event(p["actor"], p["food"], "食べる")]
        key = _key("zen", "person", tuple(sorted(p["domain"])), p["actor"], p["food"], "食べる")
    elif t == "excl":
        sents = [s_bel(p["subject"], p["prop"], True)]
        key = _key("excl", p["subject"], p["prop"], "-")
    else:
        sents = [s_event(p["actor"], p["food"], "食べる"), s_bel(p["food"], p["prop"], False)]
        key = _key("ref", p["actor"], p["food"], p["prop"])
    toks, _ = compose(sents, u, None)
    return Case("freq_" + t, 1, "", False, dict(p), toks, None, None, "freq|" + key,
                {"task": t, "domain_type": "person" if t == "zen" else "none", "sents": sents})


BUILDERS = {"zen": build_zen, "excl": build_excl, "ref": build_ref, "direct": build_direct, "freq": build_freq}


def build(family: str, props: dict[str, Any], u: list[float] | None) -> Case:
    return BUILDERS[family](props, u)
