from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

from ..reader.tables import get_tables
from ..world import linked as L
from ..world import sampler as SM
from ..world.gen import to_ids
from . import identify as ID
from . import readers as RD

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "records", "eval_check")
CONV_SIZES = dict(zen=[12800, 25600, 51200], excl=[3200, 6400, None], ref=[3200, 6400, 12800, 25600])
LEVEL3_FOR_CONV = dict(zen="V3", excl="V1", ref="V1")


def s2_docs(n_updates: int = 2500, seed: int = 31):
    s = SM.UpdateSampler(seed)
    docs = []
    for step in range(n_updates):
        d, _ = s.batch(step)
        docs += d
    return docs


def main(task: str) -> None:
    import torch
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    T0 = time.time()
    tables = get_tables()
    docs = s2_docs()
    log = lambda *a: print(f"[{round(time.time() - T0)}s]", *a, flush=True)
    summary = {}
    for variant in L.VARIANTS[task]:
        key = f"{task}|{variant or 'L1'}"
        n_fit = ID.N_STAR[task]
        fit_it = ID.fit_items(task, variant, n_fit)
        fit = RD.featurize(fit_it, tables)
        log(key, "fit", fit.n_groups, "groups", fit.n)
        rec = ID.recreate_loop(task, variant, tables, fit, docs)
        log(key, rec["status"], "trials", len(rec["trials"]))
        entry = dict(status=rec["status"], n_fit_groups=fit.n_groups, n_fit_items=fit.n, chosen=rec["chosen"],
                     trials=[dict(generation_seed=t["generation_seed"], ok=t["ok"], population_ok=t["population_ok"],
                                  criteria=t["result"]["criteria"], population=t["result"]["population"], s2=t["result"]["s2"],
                                  members=t["result"]["members"], removed=t["result"]["removed"], best_member=t["result"]["best_member"],
                                  max_len=t["result"]["lengths"]["max_eval"]) for t in rec["trials"]])
        last = rec["trials"][rec["chosen"] if rec["chosen"] is not None else -1]["result"]
        entry["readers"] = last["readers"]
        entry["removed_names"] = last["removed_names"]
        seed = last and rec["trials"][rec["chosen"] if rec["chosen"] is not None else -1]["generation_seed"]
        ev_items = L.build_sets(random.Random(seed * 131 + sum(map(ord, task + variant))), task, variant, ID.N_EVAL, L.SPLIT_EVAL)
        entry["o7_reference"] = ID.o7_reference(task, variant, fit_it, ev_items)
        if entry["chosen"] is not None:
            pop_items = L.build_sets(random.Random(ID.pop_seed(task, variant)), task, variant, ID.N_POP, L.SPLIT_EVAL)
            fe, fp = RD.featurize(ev_items, tables), RD.featurize(pop_items, tables)
            fres = RD.evaluate_lookup(fit, fe, fp)
            mem, _ = RD.split_members(fres)
            comp = RD.comprehensive(fit, fe, fres, mem)
            entry["comprehensive"] = comp
            cands = [v["gb"] for v in comp["readers"].values()] + [v["table"] for v in comp["readers"].values()] 
            cr = rec["trials"][rec["chosen"]]["result"]["criteria"]
            g = max([cr["comparison"]["g"]] + [c["g"] for c in cands])
            ce = min([cr["comparison"]["ce"]] + [c["ce"] for c in cands])
            w = RD.wbin(g, cr["n_groups"])
            entry["all_features_note"] = "全ての段の出力を入力とする分類器は、答えを決めるのに十分で、意味の手順と同じ答えを返すため、比べる値から除く"
            entry["comparison_with_comprehensive"] = dict(g=g, ce=ce, p_plus_2w=g + 2 * w, headroom_ok=bool(g + 2 * w <= 1.0 and g < 1.0))
            log(key, "comprehensive", round(g, 3), entry["comparison_with_comprehensive"]["headroom_ok"])
        if variant in ("", LEVEL3_FOR_CONV[task]):
            pop_items = L.build_sets(random.Random(ID.pop_seed(task, variant)), task, variant, ID.N_POP, L.SPLIT_EVAL)
            fe, fp = RD.featurize(ev_items, tables), RD.featurize(pop_items, tables)
            entry["convergence"] = ID.convergence(task, variant, tables, CONV_SIZES[task], fe, fp)
            log(key, "convergence", [(c["n_groups"], round(c["g"], 3)) for c in entry["convergence"]])
        entry["content_count"] = L.content_count(task, variant)
        entry["seconds"] = round(time.time() - T0)
        summary[key] = entry
        with open(os.path.join(OUT, f"{task}.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
