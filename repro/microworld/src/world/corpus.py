"""生成シードごとの資源。学習側の LearnerInput と、評価側の Case を分けて返す。"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any

from . import vocab as V
from . import gen as G
from .cases import Case
from .learner_input import LearnerInput, build_learner_input


def ids_doc(toks: list[str]) -> list[int]:
    return G.to_ids(toks)


def ids_prefix(c: Case) -> list[int]:
    return [V.ID[V.BOS]] + V.encode(c.question_prefix())


@dataclass
class Corpus:
    seed: int
    stage1: LearnerInput
    stage2: LearnerInput
    stage3: LearnerInput
    cases3: list[Case]                      # 評価側: 段 3 の文書の命題
    partners3: list[Case | None]
    acc_cases: list[tuple[Case, Case]]      # 評価側: 受理用の対の命題
    freq_sets: dict[str, list[dict[str, Any]]]
    stats: dict[str, Any] = field(default_factory=dict)


def build_corpus(seed: int, n1: int = 3000, n2: int = 12000, n3: int = 60000, n_acc: int = 512, freq_per_set: int | None = None) -> Corpus:
    d1, p1 = G.gen_stage1(seed, n1)
    d2, p2 = G.gen_stage2(seed, n2)
    cases, partners, freq_sets = G.gen_stage3(seed, n3, freq_per_set=freq_per_set)
    acc = G.gen_acceptance_pairs(seed, n_acc, freq_sets)
    s1 = build_learner_input(1, [ids_doc(d) for d in d1], [(ids_doc(a), ids_doc(b), "X1") for a, b in p1])
    s2 = build_learner_input(2, [ids_doc(d) for d in d2], [(ids_doc(a), ids_doc(b), "X2") for a, b in p2])
    x3 = [(ids_prefix(c), ids_prefix(q), "X3") for c, q in zip(cases, partners) if q is not None]
    s3 = build_learner_input(3, [ids_doc(c.surface()) for c in cases], x3,
                             [(ids_prefix(a), ids_prefix(b)) for a, b in acc])
    st: dict[str, Any] = {}
    st["answer_marginal"] = dict(collections.Counter(c.answer for c in cases if c.answer))
    cond = collections.Counter((c.family, c.marked, c.answer) for c in cases if c.answer)
    st["answer_by_family_marker"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(cond.items(), key=str)}
    qc = [(a.answer != b.answer) for a, b in ((c, q) for c, q in zip(cases, partners) if q is not None)]
    st["counterfactual_pairs"] = len(qc)
    st["counterfactual_answer_changes"] = float(sum(qc)) / max(1, len(qc))
    st["max_doc_len"] = max(len(d) for d in s3.docs)
    fam = collections.Counter(c.family if c.family != "direct" else "direct" for c in cases)
    st["family_counts"] = dict(fam)
    return Corpus(seed, s1, s2, s3, cases, partners, acc, freq_sets, st)
