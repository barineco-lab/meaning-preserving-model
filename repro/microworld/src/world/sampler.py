from __future__ import annotations

import collections
import hashlib
import itertools
import random
from dataclasses import dataclass, field

from . import cases as C
from . import gen as G
from . import linked as L
from . import vocab as V

BATCH = 16
PAIRS_PER_UPDATE = 8
TASK_CYCLE = ("zen", "excl", "ref")
BASE_WEIGHTS = dict(zen=0.10, excl=0.10, ref=0.10, freq=0.10, direct=0.14, BM=0.160, BF=0.300)
MARKER_WORDS = ("だけ", "のみ", "その", "どちら", "どれ")
MODES = ("normal", "N1", "N2", "N3", "W1")
K_W = 2


def weights_c1(task: str) -> dict[str, float]:
    w = dict(BASE_WEIGHTS)
    others = [t for t in TASK_CYCLE if t != task]
    w[task] = 0.025
    for o in others:
        w[o] = 0.1375
    return w


def weights_c2() -> dict[str, float]:
    w = dict(BASE_WEIGHTS)
    for t in TASK_CYCLE:
        w[t] = 0.025
    w["BF"] = 0.525
    return w


def weights_e() -> dict[str, float]:
    w = dict(BASE_WEIGHTS)
    w["BM"] = 0.040
    w["BF"] = 0.420
    return w


def update_rng(seed: int, step: int, salt: str = "") -> random.Random:
    h = hashlib.sha256(f"{seed}|{step}|{salt}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def has_marker(toks: list[str]) -> bool:
    return any(t in MARKER_WORDS for t in toks)


class Background:

    def __init__(self, seed: int = 7, n: int = 20000):
        docs, _ = G.gen_stage2(seed + 9000, n)
        self.bm = [d for d in docs if has_marker(d) and len(d) <= 100]
        self.bf = [d for d in docs if not has_marker(d) and len(d) <= 100]
        self.bm_fraction = len(self.bm) / (len(self.bm) + len(self.bf))


@dataclass
class Exposure:
    docs: collections.Counter = field(default_factory=collections.Counter)
    answer_docs: collections.Counter = field(default_factory=collections.Counter)
    contents: dict = field(default_factory=lambda: {t: set() for t in TASK_CYCLE})
    pairs: collections.Counter = field(default_factory=collections.Counter)
    marker_words: collections.Counter = field(default_factory=collections.Counter)
    bm_sentences: int = 0
    consumed: int = 0

    def summary(self) -> dict:
        return dict(consumed=self.consumed, docs=dict(self.docs), E_doc=dict(self.answer_docs), E_con={t: len(s) for t, s in self.contents.items()},
                    E_pair=dict(self.pairs), marker_words=dict(self.marker_words), bm_sentences=self.bm_sentences)


def content_universe(task: str, variant: str = "") -> list[tuple]:
    out = []
    if task == "zen":
        for n in (3, 4, 5):
            for dom in itertools.combinations(sorted(L.PJ), n):
                for actor in dom:
                    for food in L.FJ:
                        out.append(("zen", variant, tuple(dom), actor, food))
    elif task == "excl":
        out = list(L.excl_contents(variant))
    else:
        raise ValueError("参照の内容の組は有限列挙できない")
    out = [c for c in out if L.split_of_content(c) == L.SPLIT_TRAIN]
    out.sort(key=L.content_hash)
    return out


def subset_by_hash(task: str, m: int) -> set[tuple]:
    return set(content_universe(task)[:m])


class UpdateSampler:
    def __init__(self, seed: int, weights: dict[str, float] | None = None, mode: str = "normal", background: Background | None = None,
                 m_limit: dict[str, int] | None = None):
        assert mode in MODES
        self.seed, self.mode = seed, mode
        self.weights = weights or BASE_WEIGHTS
        self.bg = background or Background()
        self.names = list(self.weights)
        self.m_limit = m_limit or {}
        self.allowed = {t: subset_by_hash(t, m) for t, m in self.m_limit.items()}
        self.freq_sets = G.sample_freq_sets(random.Random(seed * 1000 + 3))
        self.exposure = Exposure()

    def _group(self, rng: random.Random, task: str):
        while True:
            gk, items = L.GROUP_FN[task](rng, "")
            c = items[0].content
            if L.split_of_content(c) != L.SPLIT_TRAIN:
                continue
            if task in self.allowed and c not in self.allowed[task]:
                continue
            return gk, items

    def _task_doc(self, rng: random.Random, task: str):
        gk, items = self._group(rng, task)
        nq = L.QUESTIONS[task]
        marked0 = rng.random() < 0.5
        if self.mode == "N2":
            marked0 = False
        qa = rng.randrange(nq)
        it_a = items[qa * 2 + (0 if marked0 else 1)]
        ans = it_a.ans
        render_marked = marked0
        qb = qa
        if self.mode == "N1":
            render_marked = rng.random() < 0.5
        if self.mode == "N3":
            qb = rng.randrange(nq)
        it_r = items[qb * 2 + (0 if render_marked else 1)]
        if self.mode == "W1":
            toks = self._truncated(rng, it_r)
            return G.to_ids(toks), it_a, gk, items, marked0, render_marked
        toks = it_r.case.surface(with_answer=False) + [ans, "。"]
        return G.to_ids(toks), it_a, gk, items, marked0, render_marked

    def _truncated(self, rng: random.Random, it) -> list[str]:
        """探索の範囲を K_W 件に切った文書。全域は域の列挙の先頭、排他は事実文の末尾、参照は出来事の文の末尾。答えは、切った文書から意味の読み手で求める。"""
        from ..reader import semantic as SEM
        from ..reader.tables import get_tables
        sents = list(it.case.labels["sents"])
        if it.task == "zen":
            out = []
            for st, items in sents:
                if st == "DOMP":
                    persons = [sym for sym, slot in items if slot == "dm"][:K_W]
                    st, items = C.s_domp(persons)
                out.append((st, items))
        elif it.task == "excl":
            idx = [i for i, (st, _) in enumerate(sents) if st in ("BELP", "BELN")]
            drop = set(idx[:-K_W])
            out = [x for i, x in enumerate(sents) if i not in drop]
        else:
            idx = [i for i, (st, _) in enumerate(sents) if st == "EV"]
            drop = set(idx[:-K_W])
            out = [x for i, x in enumerate(sents) if i not in drop]
        toks, q_end = C.compose(out, G.new_u(rng), None)
        prefix = [t.surf for t in toks[: q_end + 1]]
        ans = SEM.read(get_tables(), prefix)
        return prefix + [ans, "。"]

    def _pair(self, rng: random.Random, task: str, render_marked: bool | None = None):
        gk, items = self._group(rng, task)
        nq = L.QUESTIONS[task]
        marked = rng.random() < 0.5 if render_marked is None else render_marked
        if self.mode == "N2":
            marked = False
        order = list(range(nq))
        rng.shuffle(order)
        qa, qb = order[0], order[1]
        for q2 in order[1:]:
            if items[order[0] * 2].ans != items[q2 * 2].ans:
                qb = q2
                break
        a = items[qa * 2 + (0 if marked else 1)]
        b = items[qb * 2 + (0 if marked else 1)]
        pa = [t.surf for t in a.case.toks[: a.case.q_end + 1]]
        pb = [t.surf for t in b.case.toks[: b.case.q_end + 1]]
        return (G.to_ids(pa), G.to_ids(pb), a.content)

    def batch(self, step: int):
        rng = update_rng(self.seed, step)
        docs, tasks = [], []
        ex = self.exposure
        probs = [self.weights[n] for n in self.names]
        for _ in range(BATCH):
            fam = rng.choices(self.names, weights=probs)[0]
            ex.consumed += 1
            ex.docs[fam] += 1
            if fam in TASK_CYCLE:
                ids, it, gk, items, m0, rm = self._task_doc(rng, fam)
                docs.append(ids)
                ex.answer_docs[fam] += 1
                ex.contents[fam].add(it.content)
            elif fam == "freq":
                t = rng.choice(TASK_CYCLE)
                s = rng.choice(self.freq_sets[t])
                u = G.new_u(rng)
                p = dict(s)
                if t == "zen":
                    p["domain"] = rng.sample(s["domain"], len(s["domain"]))
                docs.append(G.to_ids(C.build_freq(p, u).surface()))
            elif fam == "direct":
                p = G.sample_direct(rng)
                docs.append(G.to_ids(C.build_direct(p, G.new_u(rng)).surface()))
            else:
                pool = self.bg.bm if fam == "BM" else self.bg.bf
                toks = rng.choice(pool)
                docs.append(G.to_ids(toks))
                if fam == "BM":
                    for w in MARKER_WORDS:
                        ex.marker_words[w] += toks.count(w)
                    ex.bm_sentences += sum(1 for s in R_split(toks) if has_marker(s))
        pairs = []
        cyc = (list(TASK_CYCLE) * 4)[step % 3: step % 3 + PAIRS_PER_UPDATE]
        for t in cyc:
            a, b, content = self._pair(update_rng(self.seed, step, f"pair{len(pairs)}"), t)
            pairs.append((a, b))
            ex.pairs[t] += 1
        return docs, pairs


def R_split(toks: list[str]) -> list[list[str]]:
    out, cur = [], []
    for t in toks:
        cur.append(t)
        if t == "。":
            out.append(cur)
            cur = []
    return out
