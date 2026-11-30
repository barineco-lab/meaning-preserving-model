"""生成シードごとの学習入力の作成と保存。学習の経路 ( train_run ) は、この module の作る pickle だけを読む。

この module は生成器を import する ( 命題と答えを持つ ) ため、学習の経路の外にある。
"""
from __future__ import annotations

import json
import math
import os
import pickle
import collections

from ..world import gen as G
from ..world import vocab as V
from ..world.corpus import build_corpus
from ..world.learner_input import build_learner_input
from .config import DataSpec, data_paths as paths


def entropy(counts: dict) -> float:
    n = sum(counts.values())
    return -sum(c / n * math.log(c / n) for c in counts.values() if c)


def build(gen_seed: int, spec: DataSpec, work_dir: str, force: bool = False) -> tuple[str, str]:
    """学習入力 ( 段 1 から 3、段 2 の検証、段 3 の検証 ) と、校正の基準 ( 検証の答えの条件付きエントロピー ) を作る。"""
    pk, ref = paths(work_dir, gen_seed, spec)
    if os.path.exists(pk) and os.path.exists(ref) and not force:
        return pk, ref
    co = build_corpus(gen_seed, spec.n1, spec.n2, spec.n3, spec.n_acc, spec.freq_per_set)
    d2, p2 = G.gen_stage2(gen_seed + 5000, spec.n_val)
    val2 = build_learner_input(2, [G.to_ids(d) for d in d2], [(G.to_ids(a), G.to_ids(b), "X2") for a, b in p2])
    cases, _, _ = G.gen_stage3(gen_seed + 5000, n=spec.n_val)            # 頻度の対照を含む ( 主実行と同じ割合 )
    val3 = build_learner_input(3, [G.to_ids(c.surface()) for c in cases])
    groups: dict = collections.defaultdict(collections.Counter)
    fam_count = collections.Counter()
    for c in cases:
        if c.answer is not None:
            fam = "freq" if c.family.startswith("freq") else c.family        # 第 2.4 節の 8 族: 全域、排他、参照 ( 標識あり、なし ) 、頻度の対照、直接
            marked = None if fam in ("freq", "direct") else bool(c.marked)
            groups[(fam, marked)][c.answer] += 1
            fam_count[fam] += 1
    n = sum(fam_count.values())
    h_cond = sum(sum(g.values()) / n * entropy(g) for g in groups.values())
    ref_obj = dict(gen_seed=gen_seed, n_val_docs=len(cases), n_answer_docs=n, families=dict(fam_count), h_cond=h_cond,
                   groups={f"{k[0]}|marked={k[1]}": dict(v) for k, v in groups.items()}, estimator="検証文書の経験分布 ( 族 × 標識の有無 ) の答えのエントロピーの加重平均")
    with open(pk, "wb") as f:
        pickle.dump(dict(stage1=co.stage1, stage2=co.stage2, stage3=co.stage3, val2=val2, val3=val3, spec=spec, gen_seed=gen_seed,
                         stats=co.stats), f)
    with open(ref, "w") as f:
        json.dump(ref_obj, f, ensure_ascii=False, indent=2)
    return pk, ref


def load(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
