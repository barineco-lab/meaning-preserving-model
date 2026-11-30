"""段 R1s の条件と点。MMS は中間の区間の前半 3,775 更新を結び付け段に置き換える。総更新数と段の時計は MM と同じ。"""
from __future__ import annotations

import os

from ..r2 import arms as A2
from ..run import ident as I

ROOT = I.ROOT
WORK = os.path.join(ROOT, "work", "r1s")
REC = os.path.join(ROOT, "records", "r1s-intermediate-split")
R1_REC = A2.R1_REC
R2_REC = A2.REC
R2_WORK = A2.WORK
U_STAGE = A2.U_STAGE
U_BIND = 3775
U_M = A2.U_M
ETA = A2.ETA
ARMS = ("MMS", "MM")
COND = dict(MMS="M1", MM="M1")
MAIN = A2.MAIN
CALIB = A2.CALIB
TASKS = A2.TASKS
JUDGED = A2.JUDGED
BIND_NEV = dict(zen=2, ref=3)
SCHEDULES = dict(
    MM=(("plain", U_STAGE), ("simple", U_STAGE), ("mid", U_M), ("complex", U_STAGE)),
    MMS=(("plain", U_STAGE), ("simple", U_STAGE), ("bind", U_BIND), ("mid", U_M - U_BIND), ("complex", U_STAGE)),
)
SAVE_NAMES = ("plain_end", "simple_end", "bind_end", "mid_6400", "pre_complex", "complex_200", "complex_end")
STAGE_ORDER = ("plain", "simple", "bind", "mid", "complex")


def schedule(arm: str):
    return SCHEDULES[arm]


def save_totals(arm: str = "MMS") -> dict[str, int]:
    out = dict(A2.save_totals("MM"))
    out["bind_end"] = 2 * U_STAGE + U_BIND
    if arm == "MM":
        out.pop("bind_end")
    return out


def run_id(arm: str, plan: str, gen: int, train: int, tag: str = "") -> str:
    return f"{arm}_{plan}{tag}_g{gen}_t{train}"


def stage_bounds(arm: str) -> list[int]:
    out, tot = [], 0
    for _, u in SCHEDULES[arm]:
        tot += u
        out.append(tot)
    return out
