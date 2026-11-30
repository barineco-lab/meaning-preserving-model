"""合成の入力 ( 工程 A0 の集計と記録の生成の通し実行。仕様 第 10 節の 1 )。R2 の MM の保存した答えから、MMS の形の実行の記録を作る。値の意味は持たない。"""
from __future__ import annotations

import copy
import os
import shutil
import sys

import numpy as np

from ..r1.run import sha_file
from ..run import ident as I
from . import arms as A


def make(dst: str) -> None:
    for d in ("runs", "answers"):
        os.makedirs(os.path.join(dst, d), exist_ok=True)
    for g, t in A.MAIN:
        rec = I.j_load(os.path.join(A.R2_WORK, "runs", A.run_id("MM", "c", g, t) + ".json"))
        arr = dict(np.load(os.path.join(A.R2_WORK, "answers", rec["answers_file"])))
        split = 2 * A.U_STAGE + A.U_BIND
        new = copy.deepcopy(rec)
        new["arm"], new["plan"] = "MMS", "c"
        new["id"] = A.run_id("MMS", "c", g, t)
        pts = {p["total"]: p for p in new["points"]}
        src = pts[2 * A.U_STAGE + 6400]
        add = copy.deepcopy(src)
        add["total"], add["stage"], add["stage_name"], add["local"] = split, 2, "bind", A.U_BIND
        new["points"].append(add)
        new["points"].sort(key=lambda p: p["total"])
        for p in new["points"]:
            if p["total"] >= 2 * A.U_STAGE + 100 and "adapt" in p:
                for task in A.TASKS:
                    if f"mid|{task}" in p["adapt"]:
                        p["adapt"][f"bind|{task}"] = dict(p["adapt"][f"mid|{task}"])
        for k in list(arr):
            tot = int(k.split("|")[0])
            if tot == 2 * A.U_STAGE + 6400:
                arr[k.replace(f"{tot}|", f"{split}|", 1)] = arr[k]
                if "adapt:mid" in k:
                    arr[k.replace("adapt:mid", "adapt:bind").replace(f"{tot}|", f"{split}|", 1)] = arr[k]
        ap = os.path.join(dst, "answers", new["id"] + ".npz")
        np.savez_compressed(ap, **arr)
        new["answers_file"] = os.path.basename(ap)
        new["answers_sha256"] = sha_file(ap)
        I.j_save(os.path.join(dst, "runs", new["id"] + ".json"), new)
    # 工程 C0' と G1 の形の実行
    rec = I.j_load(os.path.join(A.R2_WORK, "runs", A.run_id("MM", "c", 20, 0) + ".json"))
    arr = dict(np.load(os.path.join(A.R2_WORK, "answers", rec["answers_file"])))
    c0 = copy.deepcopy(rec)
    c0["plan"], c0["id"] = "c0p", A.run_id("MM", "c0p", 20, 0)
    c0["points"] = [p for p in c0["points"] if p["total"] <= 2 * A.U_STAGE + A.U_M]
    keep = {k: v for k, v in arr.items() if int(k.split("|")[0]) <= 2 * A.U_STAGE + A.U_M}
    ap = os.path.join(dst, "answers", c0["id"] + ".npz")
    np.savez_compressed(ap, **keep)
    c0["answers_file"], c0["answers_sha256"] = os.path.basename(ap), sha_file(ap)
    I.j_save(os.path.join(dst, "runs", c0["id"] + ".json"), c0)
    calib = I.j_load(os.path.join(A.R2_WORK, "runs", A.run_id("MM", "a2", *A.CALIB) + ".json"))
    g1 = copy.deepcopy(calib)
    g1["arm"], g1["plan"], g1["id"] = "MMS", "g1", A.run_id("MMS", "g1", *A.CALIB)
    I.j_save(os.path.join(dst, "runs", g1["id"] + ".json"), g1)


if __name__ == "__main__":
    make(sys.argv[1])
