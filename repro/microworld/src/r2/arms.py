"""段 R2 の条件と点。MM と MMU は同じ段の列と更新数で、述定を局所性の単位にする構造の有無だけが違う ( 仕様 第 2.1 節 )。"""
from __future__ import annotations

import os

from ..r1 import arms as A1
from ..run import ident as I

ROOT = I.ROOT
WORK = os.path.join(ROOT, "work", "r2")
REC = os.path.join(ROOT, "records", "r2-predication-unit")
R1_REC = A1.REC
U_STAGE = A1.U_STAGE
U_M = 7550
ETA = A1.ETA
ARMS = ("MM", "MMU")
COND = {"MM": "M1", "MMU": "M1U"}
MAIN = A1.MAIN
CALIB = A1.CALIB
TASKS = A1.TASKS
JUDGED = A1.JUDGED
SAVE_NAMES = ("plain_end", "simple_end", "mid_6400", "pre_complex", "complex_200", "complex_end")
TAU_REF_KEY = "ref"


def schedule(arm: str = "MM", u_m: int = U_M):
    return A1.schedule("MM", u_m, U_STAGE)


def save_totals(arm: str = "MM", u_m: int = U_M) -> dict[str, int]:
    out = dict(A1.save_totals("MM", u_m, U_STAGE))
    out["mid_6400"] = 2 * U_STAGE + 6400
    return out


def run_id(arm: str, plan: str, gen: int, train: int, tag: str = "") -> str:
    return f"{arm}_{plan}{tag}_g{gen}_t{train}"
