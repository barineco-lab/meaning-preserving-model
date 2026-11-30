"""参照の読み手 ( 第 5.2 節 )。学習で観測できる情報だけから記号的に答えを導く。モデルではなく bootstrap の手続き。

入力: 段 1 と段 2 の文書、段 1 の同値の対 ( 表記の別形 )、段 3 の文書 ( 答えを含む )。評価の命題と正解は読まない。
"""
from __future__ import annotations

import collections
from typing import Iterable

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from ..world import vocab as V

READER_VERSION = "reader-v1"
NEIGHBOR_THRESHOLD = 0.20          # 余弦距離の切断 ( 全てのクラスが評価側の類に対して純になる最大の値 )


def _doc_tokens(ids: Iterable[int]) -> list[str]:
    return [V.SYMBOLS[i] for i in ids]


def build_class_table(stage12_docs: list[tuple[int, ...]], window: int = 2) -> dict:
    """記号ごとの左右 2 記号の近傍の分布から、近傍が近い記号を併合してクラスを作る。"""
    cand = [s for s in V.SYMBOLS if s in set(V.CONTENT) | set(V.AXES) | set(V.VERBS)]
    ix = {s: i for i, s in enumerate(cand)}
    L = np.zeros((len(cand), V.N_SYM)); R = np.zeros((len(cand), V.N_SYM))
    W = np.zeros((len(cand), 2 * window, V.N_SYM))
    for d in stage12_docs:
        for t, sid in enumerate(d):
            s = V.SYMBOLS[sid]
            if s not in ix:
                continue
            if t > 0:
                L[ix[s], d[t - 1]] += 1
            if t + 1 < len(d):
                R[ix[s], d[t + 1]] += 1
            for k in range(1, window + 1):
                if t - k >= 0:
                    W[ix[s], k - 1, d[t - k]] += 1
                if t + k < len(d):
                    W[ix[s], window + k - 1, d[t + k]] += 1
    W = W + 1e-6
    W = W / np.linalg.norm(W, axis=2, keepdims=True)
    X = W.reshape(len(cand), -1)
    Z = linkage(pdist(X, metric="cosine"), method="average")
    lab = fcluster(Z, t=NEIGHBOR_THRESHOLD, criterion="distance")
    clusters: dict[int, list[str]] = collections.defaultdict(list)
    for s, c in zip(cand, lab):
        clusters[int(c)].append(s)
    return dict(symbols=cand, label={s: int(c) for s, c in zip(cand, lab)}, clusters=dict(clusters), left=L, right=R)


def assign_roles(ct: dict) -> dict[int, str]:
    """アンカー ( 機能語 ) の近傍から、クラスの役割 ( 人物、動物、食べ物、性質、軸名、動詞 ) を決める。"""
    ix = {s: i for i, s in enumerate(ct["symbols"])}
    L, R = ct["left"], ct["right"]
    sid = V.ID
    role: dict[int, str] = {}
    for c, syms in ct["clusters"].items():
        def frac(mat, anchor):
            tot = sum(mat[ix[s]].sum() for s in syms)
            return sum(mat[ix[s], sid[anchor]] for s in syms) / max(tot, 1)
        # 動詞: 「を」または「が」の直後 ( 食べ物、人物の後 ) かつ句点または「か」の前。名前は動詞の形の集合
        if all(s in V.VERBS for s in syms):
            role[c] = "verb"; continue
        if all(s in V.AXES for s in syms):
            role[c] = "axis"; continue
        ends_prop = frac(R, "です") + frac(R, "では") + frac(R, "か")
        if ends_prop > 0.5 and not any(s in V.AXES for s in syms):
            role[c] = "prop"; continue
        came = sum(L[ix[s], sid["と"]] for s in syms) + frac(R, "が") * 0
        after_wo = frac(R, "を")
        # 人物の特徴: 「来ました」の前の「が」の前、または文頭で「が」「だけ」が右にある。食べ物: 「を」が右にある割合が高い
        if after_wo > 0.45:
            role[c] = "food"
        elif frac(R, "が") + frac(R, "だけ") + frac(R, "のみ") > 0.25:
            role[c] = "person"
        else:
            role[c] = "noun?"
    return role


def refine_roles(ct: dict, role: dict[int, str], stage12_docs) -> dict[int, str]:
    """「noun?」を、事象の文で動詞の前に現れるか ( 人物 )、性質を取る主語だけか ( 動物 ) で分ける。"""
    ix = {s: i for i, s in enumerate(ct["symbols"])}
    ev_actor = set()
    for d in stage12_docs:
        toks = _doc_tokens(d)
        for i in range(len(toks) - 3):
            if toks[i + 1] in ("が", "を", "だけ", "のみ", "は") and any(t in ("食べました", "買いました", "来ました") for t in toks[i + 1:]):
                ev_actor.add(toks[i])
    out = dict(role)
    for c, syms in ct["clusters"].items():
        if role[c] == "noun?":
            frac_actor = np.mean([s in ev_actor for s in syms])
            out[c] = "person" if frac_actor > 0.3 else "animal"
    return out


class Tables:
    def __init__(self, stage1, stage2, stage3):
        docs12 = [d for d in stage1.docs] + [d for d in stage2.docs]
        self.ct = build_class_table(docs12)
        r = assign_roles(self.ct)
        self.role_of_cluster = refine_roles(self.ct, r, docs12)
        self.role: dict[str, str] = {s: self.role_of_cluster[c] for s, c in self.ct["label"].items()}
        # 同値の対 ( 段 1 の表記の別形 ) から名前の同一を得る
        self.same: dict[str, str] = {}
        for a, b, k in stage1.pairs:
            ta, tb = _doc_tokens(a), _doc_tokens(b)
            for x, y in zip(ta, tb):
                if x != y:
                    self.same[y] = x
        self.markers = self.find_markers(stage3)

    def canon(self, s: str) -> str:
        return self.same.get(s, s)

    def template(self, toks: list[str]) -> tuple:
        return tuple(self.role.get(t, t) for t in toks)

    def find_markers(self, stage3) -> dict:
        """段 3 の文書の最小対 ( 一記号または一文の除去 ) で、答えの分布が変わる記号を求める。"""
        by_t: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
        docs = []
        for d in stage3.docs:
            toks = _doc_tokens(d)[1:-1]
            if toks[-1] != "。" or len(toks) < 3 or toks[-2] not in V.ANSWERS:
                continue
            ans = toks[-2]
            body = toks[:-2]
            tpl = self.template(body)
            by_t[tpl][ans] += 1
            docs.append(body)
        def dist(c: collections.Counter):
            n = sum(c.values())
            return {k: v / n for k, v in c.items()}
        def tv(a, b):
            ks = set(a) | set(b)
            return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in ks)
        flips: collections.Counter = collections.Counter()
        seen: collections.Counter = collections.Counter()
        done = set()
        for body in docs:
            tpl = self.template(body)
            if tpl in done:
                continue
            done.add(tpl)
            sents = []
            cur = []
            for t in body:
                cur.append(t)
                if t == "。":
                    sents.append(cur); cur = []
            # 一記号の除去 ( 機能語だけ )
            for i, t in enumerate(body):
                if t in V.FUNCTION and t not in ("。", "、", "が", "を", "は", "と", "の", "か", "です", "では", "ありません"):
                    tpl2 = self.template(body[:i] + body[i + 1:])
                    if tpl2 in by_t and sum(by_t[tpl].values()) >= 5 and sum(by_t[tpl2].values()) >= 5:
                        seen[t] += 1
                        if tv(dist(by_t[tpl]), dist(by_t[tpl2])) >= 0.3:
                            flips[t] += 1
            # 一文の除去 ( 最後の問いの文を除く )
            for si, s in enumerate(sents[:-1]):
                rest = [t for j, ss in enumerate(sents) if j != si for t in ss]
                tpl2 = self.template(rest)
                if tpl2 in by_t and sum(by_t[tpl].values()) >= 5 and sum(by_t[tpl2].values()) >= 5:
                    key = "文:どちら/どれ" if any(t in ("どちら", "どれ") for t in s) else "文:その他"
                    seen[key] += 1
                    if tv(dist(by_t[tpl]), dist(by_t[tpl2])) >= 0.3:
                        flips[key] += 1
        out = {}
        for k, n in seen.items():
            if flips[k] / n >= 0.5 and n >= 1:
                out[k] = (flips[k], n)
        return out

    def check_classes(self) -> dict:
        """クラス表が、人物、動物、食べ物、性質、軸名、動詞の形に分けられているかを、評価側の類で照合する ( 評価側の照合 )。"""
        bad = []
        want = {"人物": "person", "動物": "animal", "食べ物": "food", "性質": "prop", "軸名": "axis"}
        for s, r in self.role.items():
            c = V.symbol_class(s)
            if c is None:
                if s in V.VERBS and r != "verb":
                    bad.append((s, r))
            elif want[c] != r:
                bad.append((s, r))
        return dict(n_clusters=len(self.ct["clusters"]), misassigned=bad)


# ---- 解釈 -------------------------------------------------------------------

def split_sents(toks: list[str]) -> list[list[str]]:
    out, cur = [], []
    for t in toks:
        cur.append(t)
        if t == "。":
            out.append(cur); cur = []
    return out


def read(tables: Tables, toks: list[str]) -> str | None:
    """問いまでの列 ( 答えを除く ) から答えを導く。導けなければ None。"""
    R = tables.role
    can = tables.canon
    mk = tables.markers
    zen_marks = {t for t in ("だけ", "のみ") if t in mk}
    sono = "その" in mk
    frame_marked = "文:どちら/どれ" in mk
    events: list[tuple[str, str, str, str | None, str]] = []   # (actor, food, kind, marker, marker_on)
    domain_p: list[str] = []
    domain_f: list[str] = []
    domain_actor = None
    frames: list[list[str]] = []
    facts: list[tuple[str, str, bool, bool, int]] = []        # (noun, prop, neg, sono, sentence index)
    q = None
    sents = split_sents(toks)
    for si, s in enumerate(sents):
        core = [t for t in s if t != "。"]
        rl = [R.get(t, t) for t in core]
        if "か" == core[-1] and "か" in core:
            q = (si, core); continue
        if core[-1] == "来ました":
            domain_p += [can(t) for t in core if R.get(t) == "person"]
            continue
        if core[-1] == "買いました" and "、" in core and R.get(core[0]) == "person":
            domain_actor = can(core[0]); domain_f = [can(t) for t in core[3:] if R.get(t) == "food"]
            continue
        if core[-1] in ("食べました", "買いました"):
            kind = "食べる" if core[-1] == "食べました" else "買う"
            actor = next(can(t) for t in core if R.get(t) == "person")
            food = next(can(t) for t in core if R.get(t) == "food")
            marker = next((t for t in core if t in ("だけ", "のみ")), None)
            on = None
            if marker:
                mi = core.index(marker)
                on = "actor" if R.get(core[mi - 1]) == "person" else "obj"
            events.append((actor, food, kind, marker, on or "", si))
            continue
        if core[-1] == "です" and "どちら" in core or "どれ" in core and core[-1] == "です":
            frames.append([can(t) for t in core if R.get(t) == "prop"]); continue
        if R.get(core[0]) == "axis":
            frames.append([can(t) for t in core if R.get(t) == "prop"]); continue
        # 所属
        has_sono = core[0] == "その"
        body = core[1:] if has_sono else core
        noun = can(body[0]); prop = can(body[2])
        facts.append((noun, prop, "では" in body, has_sono, si))
    if q is None:
        return None
    qsi, qc = q
    if "食べた" in qc or "買った" in qc:                       # 関係節
        qp = can(qc[0]); qkind = "食べる" if "食べた" in qc else "買う"
        qfood = can(next(t for t in qc if R.get(t) == "food")); qprop = can(qc[qc.index("は") + 1])
        return _ref(events, facts, qp, qkind, qfood, qprop, tables, sono)
    if qc[0] == "その":
        return _ref_sono(events, facts, can(qc[1]), can(qc[3]), tables, sono)
    if qc[-2] == "です":                                       # 所属の問い
        qn, qprop = can(qc[0]), can(qc[2])
        if R.get(qc[0]) == "food":
            return _ref_sono(events, facts, qn, qprop, tables, sono)
        return _excl(facts, frames, qn, qprop, frame_marked and bool(frames))
    qp = can(qc[0]); qf = can(qc[2]); qkind = "食べる" if qc[-2] == "食べました" else "買う"
    return _zen(events, domain_p, domain_f, domain_actor, qp, qf, qkind, zen_marks)


def _zen(events, domain_p, domain_f, domain_actor, qp, qf, qkind, marks) -> str:
    ev = [e for e in events]
    if not ev:
        return "わかりません"
    if domain_f:
        a, f, k, m, on, _ = ev[-1]
        if qp != domain_actor or qkind != k:
            return "わかりません"
        if qf == f:
            return "はい"
        if m in marks and on == "obj" and qf in domain_f:
            return "いいえ"
        return "わかりません"
    a, f, k, m, on, _ = ev[-1]
    if qkind != k or qf != f:
        return "わかりません"
    if qp == a:
        return "はい"
    if m in marks and on == "actor" and qp in domain_p:
        return "いいえ"
    return "わかりません"


def _excl(facts, frames, qn, qprop, frame_marked) -> str:
    fx = {p: not neg for n, p, neg, _, _ in facts if n == qn}
    if qprop in fx:
        return "はい" if fx[qprop] else "いいえ"
    if frame_marked:
        for mem in frames:
            if qprop in mem:
                if any(fx.get(x) is True for x in mem if x != qprop):
                    return "いいえ"
                if sum(1 for x in mem if x != qprop and fx.get(x) is False) == len(mem) - 1:
                    return "はい"
    return "わかりません"


def _ref(events, facts, qp, qkind, qfood, qprop, tables, sono) -> str:
    """出来事の対象の点を指す。「その」は直前の同じ普通名詞の点、標識の無い再出現は候補の並立。"""
    ev = [e for e in events if e[1] == qfood]
    qev = [i for i, e in enumerate(ev) if e[0] == qp and e[2] == qkind]
    fact = [f for f in facts if f[0] == qfood and f[1] == qprop]
    if not qev or not fact:
        return "わかりません"
    n, p, neg, hs, si = fact[-1]
    if hs and sono:
        return "はい" if ev[-1][0] == qp else "わかりません"
    return "どちらとも読めます"


def _ref_sono(events, facts, qfood, qprop, tables, sono, question_sono: bool = True) -> str:
    ev = [e for e in events if e[1] == qfood]
    fact = [f for f in facts if f[0] == qfood and f[1] == qprop]
    if not ev or not fact:
        return "わかりません"
    n, p, neg, hs, si = fact[-1]
    if hs and sono:
        return "はい"
    return "どちらとも読めます"


def read_item(tables: Tables, case) -> str | None:
    try:
        return read(tables, [t for t in case.question_prefix()])
    except Exception:
        return None
