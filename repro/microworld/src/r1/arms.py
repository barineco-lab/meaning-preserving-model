from __future__ import annotations

import os

from ..run import ident as I

ROOT = I.ROOT
WORK = os.path.join(ROOT, "work", "r1")
REC = os.path.join(ROOT, "records", "r1-intermediate-stage")
U_STAGE = 7550
ETA = 0.002
ARMS = {"M3": ("plain", "simple", "complex"), "MR": ("plain", "simple", "simple", "complex"), "MM": ("plain", "simple", "mid", "complex")}
ARMS["MMU"] = ARMS["MM"]
MAIN = [(g, t) for g in (20, 21, 22) for t in (0, 1)]
CALIB = (100, 100)
TASKS = ("zen", "excl", "ref")
JUDGED = ("zen", "ref")
SAVE_NAMES = ("plain_end", "simple_end", "pre_complex", "complex_200", "complex_end")


def schedule(arm: str, u_m: int, u: int = U_STAGE) -> tuple[tuple[str, int], ...]:
    names = ARMS[arm]
    ups = [u, u, u] if len(names) == 3 else [u, u, u_m, u]
    return tuple(zip(names, ups))


def save_totals(arm: str, u_m: int, u: int = U_STAGE) -> dict[str, int]:
    sch = schedule(arm, u_m, u)
    pre = sum(x for _, x in sch[:-1])
    total = sum(x for _, x in sch)
    return {"plain_end": u, "simple_end": 2 * u, "pre_complex": pre, "complex_200": pre + 200, "complex_end": total}


def run_id(arm: str, plan: str, gen: int, train: int, u_m: int, tag: str = "") -> str:
    return f"{arm}_{plan}{tag}_g{gen}_t{train}_Um{u_m}"
