"""評価側の正解。評価の集合の生成と、正解のファイルの読み込み ( 封印の検証の後だけ )。学習の経路から import されない。"""
from __future__ import annotations

import json
import os
import random

from ..checks import k7
from ..reader import reference_reader as R
from ..run.seal import SealError, SealToken, sha256_file
from ..world import evalset as E
from ..world import gen as G
from ..world import vocab as V
from ..world.corpus import Corpus, ids_prefix

ANSWER_INDEX = {a: i for i, a in enumerate(V.ANSWERS)}


def paths(out_dir: str, gen_seed: int) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    return (os.path.join(out_dir, f"evalset_g{gen_seed}.prefix.json"), os.path.join(out_dir, f"evalset_g{gen_seed}.key.json"))


def generate(gen_seed: int, out_dir: str, co: Corpus, scale: float = 1.0) -> dict:
    """評価の集合を生成し、参照の読み手で問いを除外し、K7 を行い、問いの列と正解を別のファイルに書く。"""
    items = E.gen_eval(gen_seed, scale=scale, freq_sets=co.freq_sets)
    T = R.Tables(co.stage1, co.stage2, co.stage3)
    rows, prefixes = [], []
    for i, it in enumerate(items):
        c = it.case
        reader = R.read_item(T, c)
        rows.append(dict(id=i, task=it.task, level=it.level, variant=it.variant, kind=it.kind, side=it.side, pid=it.pid,
                         answer=ANSWER_INDEX[c.answer], content_key=c.content_key, excluded=bool(reader != c.answer), reader_answer=reader))
        prefixes.append(ids_prefix(c))
    k7r = k7.k7_check(co.cases3, co.acc_cases, items)
    pre_path, key_path = paths(out_dir, gen_seed)
    with open(pre_path, "w") as f:
        json.dump(dict(gen_seed=gen_seed, ids=list(range(len(items))), prefixes=prefixes), f)
    with open(key_path, "w") as f:
        json.dump(dict(gen_seed=gen_seed, reader_version=R.READER_VERSION, k7=k7r, items=rows,
                       excluded=[r["id"] for r in rows if r["excluded"]]), f, ensure_ascii=False)
    return dict(prefix=pre_path, key=key_path, n_items=len(items), n_excluded=sum(r["excluded"] for r in rows), k7_pass=bool(k7r.get("pass")))


def load_key(path: str, token: SealToken) -> dict:
    """封印の検証が発行した token と、封印に束ねた SHA-256 に一致するファイルだけを読む。"""
    if not isinstance(token, SealToken) or not token.valid():
        raise SealError("load_key", path, "verify_seal が発行した token が要る", type(token).__name__)
    h = sha256_file(path)
    if h not in {v for _, v in token.bound}:
        raise SealError("load_key", path, "封印に束ねたファイルであること", h)
    with open(path) as f:
        return json.load(f)
