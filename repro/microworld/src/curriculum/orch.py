from __future__ import annotations

import os

from . import run as R
from .cond import Cond


def job(cond: Cond, gen: int, train: int, eta: float, U: int, stages: int, tag: str = "") -> dict:
    name = R.run_name(cond, gen, train, eta, U, stages, tag)
    return dict(name=name, out=os.path.join(R.WORK, "runs", name + ".json"), rss_gib=1.6,
                argv=["src.curriculum.run", "run", cond.name, str(gen), str(train), str(eta), str(U), str(stages)] + ([tag] if tag else []))
