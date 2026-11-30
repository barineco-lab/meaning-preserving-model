"""工程 A0 の検査 KB1 から KB6 ( 学習なし )。結果は records/r1s-intermediate-split/kb_a0.json に保存する。"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import numpy as np

from ..curriculum import learn as LN
from ..curriculum.sampler import StageSampler
from ..reader import semantic as S
from ..reader.tables import get_tables
from ..run import ident as I
from . import arms as A
from . import level as LV
from . import report as RP

SPLIT = 2 * A.U_STAGE + A.U_BIND


def kb1(n: int = 6000) -> dict:
    tables = get_tables()
    rng = random.Random(101)
    removed_ref, removed_zen = LN.removed("ref"), LN.removed("zen")
    ref = dict(n=n, events_ok=True, same_food_ok=True, none_z_present=True, reader_equal=True, keys_ok=True, roles={"later": 0, "earlier": 0, "none": 0}, marked=0)
    for _ in range(n):
        it = LN.sample_item(rng, "ref", "bind")
        seq, F = it.meta["seq"], it.meta["F"]
        ref["events_ok"] &= len(seq) == 3
        ref["same_food_ok"] &= sum(1 for _, f in seq if f == F) == 2 and sum(1 for _, f in seq if f != F) == 1
        ref["reader_equal"] &= S.read(tables, it.prefix()) == it.ans
        same = [a for a, f in seq if f == F]
        ref["keys_ok"] &= (same[0], same[1]) not in removed_ref
        if it.role == "none":
            ref["none_z_present"] &= it.meta["qp"] in {a for a, f in seq if f != F}
            ref["none_is_other_food_person"] = ref.get("none_is_other_food_person", True) and it.meta["qp"] not in set(same)
        ref["roles"][it.role] += 1
        ref["marked"] += int(it.marked)
    zen = dict(n=n, others_ok=True, domain_ok=True, reader_equal=True, keys_ok=True, roles={"actor": 0, "member": 0, "out": 0})
    for _ in range(n):
        it = LN.sample_item(rng, "zen", "bind")
        zen["others_ok"] &= len(it.meta["dist"]) == 2
        zen["domain_ok"] &= len(it.meta["dom"]) == 2
        zen["reader_equal"] &= S.read(tables, it.prefix()) == it.ans
        zen["keys_ok"] &= (LN.key_of(it.content) not in removed_zen) if len(it.content) == 5 else True
        zen["roles"][it.role] += 1

    def chi2(counts: dict, probs: dict) -> float:
        return float(sum((counts[k] - n * probs[k]) ** 2 / (n * probs[k]) for k in probs))
    CHI2_1PCT_DF2 = 9.21
    ref["role_fractions"] = {k: v / n for k, v in ref["roles"].items()}
    zen["role_fractions"] = {k: v / n for k, v in zen["roles"].items()}
    ref["role_chi2"] = chi2(ref["roles"], dict(later=0.5, earlier=0.25, none=0.25))
    zen["role_chi2"] = chi2(zen["roles"], dict(actor=1 / 3, member=1 / 3, out=1 / 3))
    ref["roles_inside_binomial_width"] = bool(ref["role_chi2"] < CHI2_1PCT_DF2)
    zen["roles_inside_binomial_width"] = bool(zen["role_chi2"] < CHI2_1PCT_DF2)
    r1, r2 = random.Random(9), random.Random(9)
    excl_equal = [LN.make_group(r1, "excl", "bind").content for _ in range(100)] == [LN.make_group(r2, "excl", "simple").content for _ in range(100)]
    passed = bool(all(ref[k] for k in ("events_ok", "same_food_ok", "none_z_present", "none_is_other_food_person", "reader_equal", "keys_ok", "roles_inside_binomial_width")) and all(zen[k] for k in ("others_ok", "domain_ok", "reader_equal", "keys_ok", "roles_inside_binomial_width")) and excl_equal)
    return dict(ref=ref, zen=zen, excl_equals_simple=excl_equal, chi2_threshold_1pct_df2=9.21, passed=passed)


def kb2() -> dict:
    out = {}
    for t in A.JUDGED:
        d = I.j_load(os.path.join(A.REC, f"arithmetic_{t}.json"))
        sel = [o for o in d["options"] if o["label"] == (d["selected"] or {}).get("label")]
        out[t] = dict(passed=d["passed"], rules=sel[0]["n_rules_by_seed"] if sel else None, equal_by_seed=sel[0]["consistent_counts_equal"] if sel else None)
    ok = bool(out["ref"]["passed"] and out["zen"]["passed"] and out["ref"]["rules"] == [12, 12, 12] and out["zen"]["rules"] == [6, 6, 6])
    return dict(ref_rules=out["ref"]["rules"], zen_rules=out["zen"]["rules"], detail=out, passed=ok)


def kb3() -> dict:
    from . import run as RUN
    mm, ms = StageSampler(20001, A.U_STAGE, "normal", A.schedule("MM")), StageSampler(20001, A.U_STAGE, "normal", A.schedule("MMS"))
    ranges = dict(first=(0, 15100), bind=(15100, SPLIT), late=(SPLIT, 30200))
    eq = {}
    for name, (lo, hi) in ranges.items():
        steps = list(range(lo, min(hi, lo + 150))) + [hi - 1]
        eq[name] = sum(1 for s in steps if mm.batch(s)[0] == ms.batch(s)[0])
        eq[name + "_of"] = len(steps)
    mm_pts, ms_pts = {p[0] for p in RUN.positions_for("MM")}, {p[0] for p in RUN.positions_for("MMS")}
    import hashlib
    from ..curriculum import run as R
    adapt = R.adapt_sets()
    adapt_digest = {f"{st}|{t}": hashlib.sha256(json.dumps(adapt[(st, t)].ids).encode("utf-8")).hexdigest()[:16] for st in ("mid",) for t in A.JUDGED}
    total = sum(u for _, u in A.schedule("MMS"))
    import random as _r

    def rebuilt(t: str) -> str:
        rng = _r.Random(9100 + 10 * 2 + R.TASKS.index(t))
        es = R.EV.make_evalset("adapt_mid", t, [LN.sample_item(rng, t, "mid") for _ in range(1000)], R.EV.prefix_ids_item)
        return hashlib.sha256(json.dumps(es.ids).encode("utf-8")).hexdigest()[:16]
    mid_rebuilt = {f"mid|{t}": rebuilt(t) for t in A.JUDGED}
    mid_equal = bool(mid_rebuilt == adapt_digest)
    passed = bool(eq["first"] == eq["first_of"] and eq["bind"] == 0 and eq["late"] == eq["late_of"] and ms_pts == mm_pts | {SPLIT} and len(ms_pts) == 33 and total == 30200 and mid_equal)
    return dict(equal_counts=eq, n_points_MM=len(mm_pts), n_points_MMS=len(ms_pts), split_added=bool(ms_pts == mm_pts | {SPLIT}), total_updates=total, mid_adapt_sample_digest=adapt_digest, mid_adapt_sample_equal=mid_equal, passed=passed)


def kb4() -> dict:
    cases = [((True, True, True), dict(reuse=True, rerun_MM=False, stop=False)), ((False, True, True), dict(reuse=False, rerun_MM=True, stop=False)),
             ((True, False, True), dict(reuse=False, rerun_MM=False, stop=True)), ((True, True, False), dict(reuse=False, rerun_MM=False, stop=True)),
             ((False, False, True), dict(reuse=False, rerun_MM=False, stop=True)),
             ((True, True, None), dict(reuse=False, rerun_MM=False, stop=False, pending=True)), ((None, True, True), dict(reuse=False, rerun_MM=False, stop=False, pending=True)),
             ((True, True, None if False else True), dict(reuse=True, rerun_MM=False, stop=False, pending=False))]
    rows = []
    for args, exp in cases:
        got = LV.reuse_decision(*args)
        rows.append(dict(input=args, ok=bool(all(got[k] == v for k, v in exp.items()))))
    return dict(cases=rows, passed=bool(all(r["ok"] for r in rows)))


def kb5() -> dict:
    cases = [("残る", 3, 6, 6, LV.ALPHA), ("残る", 6, 6, 0, LV.BETA), ("残る", 6, 0, 6, LV.GAMMA), ("残る", 6, 3, 6, LV.FLUCT), ("残る", 6, 0, 3, LV.FLUCT), ("残る", 4, 4, 0, LV.BETA),
             ("残る", 4, 2, 4, LV.GAMMA), ("残る", 6, 4, 6, LV.BETA), ("残る", 6, 2, 3, LV.FLUCT), ("解消", 3, 0, 0, None), ("揺らぎ", 3, 0, 0, None), ("残る", 0, 6, 6, LV.ALPHA)]
    rows = [dict(input=c[:4], expected=c[4], ok=bool(LV.branch(*c[:4])["branch"] == c[4])) for c in cases]
    gate = bool(LV.gate_g1(0.8716) and not LV.gate_g1(0.87) and LV.run_values(0.9, 0.5, 0.4, 0.8)["B"])
    return dict(n_cases=len(rows), rows=rows, gate_ok=gate, passed=bool(all(r["ok"] for r in rows) and gate))


def analysis_modules() -> list[str]:
    code = "import sys; import src.r1s.final, src.r1s.report, src.r1s.readme, src.r1s.level, src.r1s.run, src.r1s.arith, src.r1s.cands; print(chr(10).join(sorted(m.__file__ for n, m in sys.modules.items() if n.startswith('src.') and getattr(m, '__file__', None))))"
    out = subprocess.run([sys.executable, "-c", code], cwd=I.ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=I.ROOT)).stdout.split()
    return sorted(os.path.relpath(p, I.ROOT) for p in out)


def kb6_e0() -> dict:
    """この記録の README を作る conclusions_e0 が、記録の値から生成した文だけで、関門 G1 の通過と未達で分岐することの確認。"""
    import copy
    a2 = I.j_load(os.path.join(A.REC, "a2_g1.json"))
    reuse = I.j_load(os.path.join(A.REC, "reuse_checks.json"))
    conc = RP.conclusions_e0(a2, reuse)
    fixed = [c for c in conc if not any(ch.isdigit() for ch in c)]
    flipped = copy.deepcopy(a2)
    flipped["g1"]["passed"], flipped["g1"]["ref_acc"] = True, a2["tau_ref"] + 0.01
    conc2 = RP.conclusions_e0(flipped, reuse)
    fixed2 = [c for c in conc2 if not any(ch.isdigit() for ch in c)]
    branches = (any("分岐 E0" in c for c in conc) == (not a2["g1"]["passed"])) and any("分岐 E1" in c for c in conc2) and not any("分岐 E0" in c for c in conc2)
    return dict(n_conclusions=len(conc), fixed_sentences=fixed, fixed_sentences_if_passed=fixed2, branches_on_G1=bool(branches), passed=bool(not fixed and not fixed2 and branches))


def kb6(synth_residual: str, bound: dict | None = None) -> dict:
    """合成の入力の記録 ( 学習なし ) から、結論と検査の文が記録の値から生成され、固定の文が 0 件で、全行が値を持つことを確かめる。"""
    d = I.j_load(synth_residual)
    conc = RP.conclusions(d)
    fixed = [c for c in conc if not any(ch.isdigit() for ch in c)]
    cov = RP.coverage(d)
    mods = analysis_modules()
    e0 = kb6_e0()
    return dict(n_conclusions=len(conc), fixed_sentences=fixed, coverage=cov, hash_equal=bool(d["KB6"]["equal"]), analysis_modules=mods, e0=e0,
                passed=bool(not fixed and cov["all_present"] and d["KB6"]["equal"] and len(conc) >= 8 and e0["passed"]))


def main(synth_residual: str | None = None) -> None:
    out = dict(KB1=kb1(), KB2=kb2(), KB3=kb3(), KB4=kb4(), KB5=kb5())
    if synth_residual and os.path.exists(synth_residual):
        out["KB6"] = kb6(synth_residual)
    out["passed"] = bool(all(v["passed"] for v in out.values() if isinstance(v, dict) and "passed" in v))
    I.j_save(os.path.join(A.REC, "kb_a0.json"), out)
    print(json.dumps({k: v.get("passed") for k, v in out.items() if isinstance(v, dict)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
