from __future__ import annotations

from ..world.corpus import build_corpus
from . import reference_reader as R

_T: dict[int, R.Tables] = {}


def get_tables(seed: int = 100) -> R.Tables:
    if seed not in _T:
        co = build_corpus(seed)
        _T[seed] = R.Tables(co.stage1, co.stage2, co.stage3)
    return _T[seed]
