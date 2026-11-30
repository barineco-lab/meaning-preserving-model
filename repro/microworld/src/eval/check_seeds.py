from __future__ import annotations

import os
import random
import sys

from ..reader.tables import get_tables
from ..run import ident as I
from ..world import linked as L
from . import identify as ID
from . import readers as RD

SEEDS = (20, 21, 22)
LEVEL3 = dict(zen="V3", excl="V1", ref="V1")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "records", "stage0", "evalsets_20_22")


def run(task: str) -> dict:
    import torch
    torch.set_num_threads(1)
    tables = get_tables()
    out = {}
    for variant in ("", LEVEL3[task]):
        fit = RD.featurize(ID.fit_items(task, variant, ID.N_STAR[task]), tables)
        pop_items = L.build_sets(random.Random(ID.pop_seed(task, variant)), task, variant, ID.N_POP, L.SPLIT_EVAL)
        fp = RD.featurize(pop_items, tables)
        for g in SEEDS:
            items = I.eval_items(g, task, variant)
            fe = RD.featurize(items, tables)
            res = RD.evaluate_lookup(fit, fe, fp)
            members, removed = RD.split_members(res)
            cr = ID.criteria(task, res, fe, members, None, float(fe.sem_ok.mean()), items)
            comp = RD.comprehensive(fit, fe, res, members)
            cands = [v["gb"] for v in comp["readers"].values()] + [v["table"] for v in comp["readers"].values()]
            gg = max([cr["comparison"]["g"]] + [c["g"] for c in cands])
            ce = min([cr["comparison"]["ce"]] + [c["ce"] for c in cands])
            w = RD.wbin(gg, cr["n_groups"])
            key = f"{task}|{variant or 'L1'}|{g}"
            out[key] = dict(comparison_g=gg, comparison_ce=ce, p_plus_2w=gg + 2 * w, headroom_ok=bool(gg + 2 * w <= 1.0 and gg < 1.0), non_degenerate=cr["non_degenerate"],
                            upper_bound_ok=cr["upper_bound_ok"], semantic_floor_ok=cr["semantic_floor"]["ok"], rho_x_ok=cr.get("rho_x", {}).get("ok"), members=len(members), removed=len(removed))
            print(key, out[key], flush=True)
    return out


if __name__ == "__main__":
    I.j_save(os.path.join(OUT, f"{sys.argv[1]}.json"), run(sys.argv[1]))
