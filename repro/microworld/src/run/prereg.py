from __future__ import annotations

import hashlib
import os
import sys

from ..eval import judge0 as J
from . import calib0 as C
from . import direct as D
from . import ident as I
from . import seal as SL

OUT = os.path.join(D.REC0, "prereg")
SEAL_DIR = os.path.join(D.REC0, "seal")
LEARNER_KEYS = [C.lname(k, s) for k, s in C.LEARNERS]

PREDICTIONS = {
    "source": "段 0 の予測表",
    "candidates": ["S0", "S1a", "S1b", "S2", "S3", "S4"],
    "acquire": {
        "L0": {"S0": 0, "S1a": 0, "S1b": 0, "S2": 0, "S3": 0, "S4": 0},
        "L1a": {"S0": 0, "S1a": 1, "S1b": 0, "S2": 0, "S3": 0, "S4": 0},
        "L1b": {"S0": 0, "S1a": 0, "S1b": 1, "S2": 0, "S3": 0, "S4": 0},
        "L2": {"S0": 0, "S1a": 0, "S1b": 0, "S2": 1, "S3": 0, "S4": 0},
        "L3": {"S0": 0, "S1a": 0, "S1b": 0, "S2": 0, "S3": 1, "S4": 0},
        "L4": {"S0": 0, "S1a": 0, "S1b": 0, "S2": 0, "S3": 0, "S4": 1},
        "PC2": {"S0": 1, "S1a": 1, "S1b": 1, "S2": 1, "S3": 1, "S4": 1},
        "NC1": {"S0": 0, "S1a": 0, "S1b": 0, "S2": 0, "S3": 0, "S4": 0},
        "NC2": {"S0": 0, "S1a": 0, "S1b": 0, "S2": 0, "S3": 0, "S4": 0},
    },
    "rule": "獲得する学習器の集合 A から候補を決める表",
}


def evalset_manifest() -> dict:
    out = {}
    for t in J.TASKS:
        for var in ("", D.LEVEL3[t]):
            items = I.eval_items(100, t, var)
            h = hashlib.sha256("\n".join(f"{it.key}|{it.ans}|{int(it.marked)}" for it in items).encode()).hexdigest()
            out[f"{t}|{var or 'L1'}"] = dict(n=len(items), seed=I.chosen_seed(t) if not var else None, sha256=h)
    return out


def build() -> None:
    pc = I.j_load(os.path.join(C.REC, "pc2_check.json"))
    timing = I.j_load(os.path.join(C.REC, "timing.json"))
    lrs = {k: I.j_load(os.path.join(C.REC, "lr", f"{k}.json")) for k in LEARNER_KEYS if os.path.exists(os.path.join(C.REC, "lr", f"{k}.json"))}
    cfg = dict(source="段 0 の校正手順 1 から 5 の出力", u_min=timing["u_min"], g_PC2=pc.get("g_PC2"), excluded_tasks=pc.get("excluded_tasks"),
               timing=timing["learners"], learning_rate={k: dict(eta=v["eta"], gate=v["gate"]) for k, v in lrs.items()},
               seeds=dict(main=dict(gen=[20, 21, 22], train=[0, 1]), control=dict(gen=[10, 11, 12], train=[10, 11]), calibration=dict(gen=100, train=100)),
               comparators=J.comparators(), classification=dict(z=1.645, rule="類の判定表"), eval_seed_rule="評価の集合は、生成シード 100 の確認を通った集合 ( 参照は 102 ) を全実行で共有する")
    I.j_save(os.path.join(OUT, "config.json"), cfg)
    I.j_save(os.path.join(OUT, "predictions.json"), PREDICTIONS)
    I.j_save(os.path.join(OUT, "evalsets.json"), evalset_manifest())


def seal() -> dict:
    root = I.ROOT
    bound = {n: os.path.join(root, p) for n, p in dict(config="records/stage0/prereg/config.json", evalsets="records/stage0/prereg/evalsets.json",
                                                      judge="src/eval/judge0.py", classify="src/eval/classify0.py", direct="src/run/direct.py",
                                                      learners="src/model/learners.py", flags="src/reader/flags.py").items()}
    return SL.seal(I.j_load(os.path.join(OUT, "predictions.json")), SEAL_DIR, bound, meta=dict(stage="列の段 0", prereg_commit=__import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()))


if __name__ == "__main__":
    {"build": build, "seal": seal}[sys.argv[1]]()
