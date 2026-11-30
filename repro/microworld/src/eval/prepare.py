"""評価の集合の生成、除外、K7、封印までの手順。"""
from __future__ import annotations

import os

from ..run import data as DATA
from ..run.config import DataSpec
from ..world.corpus import build_corpus
from . import answer_key as AK
from . import predictions as PRD


def prepare(work_dir: str, gen_seeds, spec: DataSpec = DataSpec(), seal_dir: str | None = None, scale: float = 1.0,
            predictions: dict | None = None, eval_dir: str | None = None) -> dict:
    eval_dir = eval_dir or os.path.join(work_dir, "eval")
    seal_dir = seal_dir or os.path.join(work_dir, "seal")
    files, info = {}, {}
    for g in gen_seeds:
        pk, _ = DATA.paths(work_dir, g, spec)
        co = build_corpus(g, spec.n1, spec.n2, spec.n3, spec.n_acc, spec.freq_per_set)
        DATA.build(g, spec, work_dir)
        r = AK.generate(g, eval_dir, co, scale=scale)
        files[g] = (r["prefix"], r["key"])
        info[g] = r
    manifest = PRD.seal_predictions(seal_dir, predictions or PRD.draft_predictions(), files)
    return dict(seal_dir=seal_dir, info=info, manifest_sha256=manifest["manifest_sha256"])
