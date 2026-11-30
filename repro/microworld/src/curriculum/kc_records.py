from __future__ import annotations

import collections
import os
import random

import numpy as np

from ..reader import semantic as S
from ..reader.tables import get_tables
from ..run import ident as I
from . import compare as CP
from . import docs as DOCS
from . import evalsets as EV
from . import learn as LN
from . import run as R

N4 = 10000


def kc4() -> dict:
    T = get_tables()
    out = {}
    for task in LN.TASKS:
        for stage in LN.STAGES:
            rng = random.Random(40 + len(task) + len(stage))
            bad = 0
            for _ in range(N4):
                it = LN.sample_item(rng, task, stage)
                bad += S.read(T, it.prefix()) != it.ans
            out[f"{task}|{stage}"] = dict(n=N4, mismatch=int(bad))
        its = EV.build_simple(task) + EV.build_plain_validation(task) + EV.build_simple_acceptance(task)
        out[f"{task}|eval"] = dict(n=len(its), mismatch=int(sum(S.read(T, it.prefix()) != it.ans for it in its)))
    return out


def kc1_lengths() -> dict:
    out = {}
    for task in LN.TASKS:
        for stage in LN.STAGES:
            rng = random.Random(60 + len(task) + len(stage))
            L = [len(LN.sample_item(rng, task, stage).doc()) + 2 for _ in range(3000)]
            out[f"{task}|{stage}"] = dict(mean=float(np.mean(L)), max=int(max(L)))
        for name, es in (("S", EV.build_simple(task)), ("C", EV.complex_eval(task))):
            out[f"{task}|{name}"] = dict(max=int(max(len(it.case.surface()) + 2 for it in es)))
    return out


CP_B0: dict = {}


def kc13_key_table() -> dict:
    cmp = I.j_load(os.path.join(R.REC, "comparison.json"))
    for t in LN.TASKS:
        CP_B0[t] = cmp["S"][t]["sets"]["b"]["B0"]["O3"]
    out = {}
    for task in LN.TASKS:
        fit = CP.sample_fit(task, "simple", 30000)
        def kk(it):
            who = it.meta.get("qsub") or it.meta.get("qp")
            return (it.key, who, it.marked)
        tbl = collections.defaultdict(collections.Counter)
        for it in fit:
            tbl[kk(it)][it.ans] += 1
        glob = collections.Counter(it.ans for it in fit if it.marked)
        mode = glob.most_common(1)[0][0]
        items = [it for it in EV.build_simple(task) if it.meta["subset"] == "b" and it.marked]
        hit = sum((tbl[kk(it)].most_common(1)[0][0] if kk(it) in tbl else mode) == it.ans for it in items)
        acc = hit / len(items)
        ch = 1 / CP.K[task]
        b0 = CP_B0[task]
        out[task] = dict(key_table_acc=acc, B0_O3=b0, limit=b0 + CP.wbin(b0, len(items)), n=len(items), ok=bool(acc <= b0 + CP.wbin(b0, len(items))))
    return out


def main() -> None:
    res = dict(KC4=kc4(), KC1_lengths=kc1_lengths(), KC13_key_table=kc13_key_table())
    res["KC2_documents"] = "tests/test_curriculum.py::test_kc2 ( 学習の標本と評価の集合の文書の一致が 0 )"
    I.j_save(os.path.join(R.REC, "kc.json"), res)
    print({k: v for k, v in res["KC13_key_table"].items()})


if __name__ == "__main__":
    main()
