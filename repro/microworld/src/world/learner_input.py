"""学習入力の許可リスト ( 第 4.4 節 )。学習器が受け取れる型は LearnerInput だけである。

命題、答え、座標の名前、評価の問い、標識の一覧は評価側 ( cases.py, evalset.py, gen.py ) だけが持つ。
LearnerInput の構築関数は、記号の列、対の種類 ( X1, X2, X3 )、段の番号、受理用の対の記号の列だけを受け取る。
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

PAIR_KINDS = ("X1", "X2", "X3")
ALLOWED_FIELDS = ("stage", "docs", "pairs", "acc_pairs")


class ForbiddenInput(Exception):
    def __init__(self, op: str, source: str, condition: str, evidence: Any):
        super().__init__(f"{op}: {source}: {condition}: {evidence!r}")
        self.op, self.source, self.condition, self.evidence = op, source, condition, evidence


@dataclass(frozen=True)
class LearnerInput:
    stage: int
    docs: tuple[tuple[int, ...], ...]
    pairs: tuple[tuple[tuple[int, ...], tuple[int, ...], str], ...]
    acc_pairs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]


def _check_seq(seq: Any, where: str) -> tuple[int, ...]:
    if not isinstance(seq, (list, tuple)) or not all(isinstance(x, int) and 0 <= x < 92 for x in seq):
        raise ForbiddenInput("check_seq", where, "記号 id の整数の列であること", type(seq).__name__)
    return tuple(seq)


def build_learner_input(stage: int, docs: Any, pairs: Any = (), acc_pairs: Any = ()) -> LearnerInput:
    if stage not in (1, 2, 3):
        raise ForbiddenInput("build_learner_input", "stage", "段の番号は 1, 2, 3", stage)
    d = tuple(_check_seq(x, "docs") for x in docs)
    p = []
    for item in pairs:
        if not (isinstance(item, (list, tuple)) and len(item) == 3):
            raise ForbiddenInput("build_learner_input", "pairs", "( 列, 列, 対の種類 )", type(item).__name__)
        a, b, k = item
        if k not in PAIR_KINDS:
            raise ForbiddenInput("build_learner_input", "pairs", "対の種類は X1, X2, X3", k)
        p.append((_check_seq(a, "pairs"), _check_seq(b, "pairs"), k))
    ap = tuple((_check_seq(a, "acc_pairs"), _check_seq(b, "acc_pairs")) for a, b in acc_pairs)
    return LearnerInput(stage, d, tuple(p), ap)


def from_mapping(d: dict[str, Any]) -> LearnerInput:
    extra = set(d) - set(ALLOWED_FIELDS)
    if extra:
        raise ForbiddenInput("from_mapping", "learner input", f"許可リストの外の項目 {sorted(extra)}", sorted(extra))
    return build_learner_input(d["stage"], d["docs"], d.get("pairs", ()), d.get("acc_pairs", ()))


def require_learner_input(obj: Any) -> LearnerInput:
    if not isinstance(obj, LearnerInput):
        raise ForbiddenInput("require_learner_input", "train", "LearnerInput であること", type(obj).__name__)
    return obj
