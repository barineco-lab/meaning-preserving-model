"""工程 D ( 照合と記録。学習 0 回 ): MMS の 6 実行と MM ( R2 の記録の再利用 ) の保存した答えから、残余、水準の判定、分岐、対の差の分類と較正、効果の成分、次の作業を作る。

結論と検査の欄の文は、記録の値から生成する関数 ( conclusions、checks ) だけが作る。
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import statistics as st
import subprocess
import sys

import numpy as np

from ..curriculum import prereg as CPR
from ..curriculum import run as R
from ..curriculum.sampler import StageSampler
from ..r1 import final as F1
from ..r1 import residual as RS
from ..r2 import final as F2
from ..r2 import level as LV2
from ..run import ident as I
from ..run import seal as SL
from . import arms as A
from . import cands as CD
from . import level as LV

MID_PRE = 2 * A.U_STAGE + 6400
MID_END = 2 * A.U_STAGE + A.U_M
SPLIT = 2 * A.U_STAGE + A.U_BIND
ARMS_SHOWN = ("MMS", "MM", "MMU")


def stat(values: list[float]) -> dict:
    v = [x for x in values if x is not None]
    return dict(median=float(st.median(v)), min=float(min(v)), max=float(max(v)), n=len(v)) if v else dict(median=None, min=None, max=None, n=0)


def load_run(rid: str, work: str) -> tuple[dict, dict]:
    rec = I.j_load(os.path.join(work, "runs", rid + ".json"))
    arrays = dict(np.load(os.path.join(work, "answers", rec["answers_file"])))
    return rec, arrays


def run_sources(work: str = A.WORK) -> dict:
    """arm ごとの ( 実行の識別子、作業の場所 ) の一覧。MM と MMU は R2 の記録、MMS は本段の実行。"""
    out = {"MMS": {}, "MM": {}, "MMU": {}}
    for g, t in A.MAIN:
        out["MMS"][(g, t)] = (A.run_id("MMS", "c", g, t), work)
        out["MM"][(g, t)] = (A.run_id("MM", "c", g, t), A.R2_WORK)
        out["MMU"][(g, t)] = (A.run_id("MMU", "c", g, t), A.R2_WORK)
    return out


def event_values(task_arr, es, tot: int) -> dict:
    y = es.y
    role = np.array([it.role for it in es.items])
    nev = np.array([len(it.meta["seq"]) for it in es.items])
    return LV.event_count_values(task_arr[f"{tot}|M|ref"].argmax(1), y, role, es.marked, nev)


def analyze_run(arm: str, rid: str, work: str, ctx: dict) -> dict:
    rec, arr = load_run(rid, work)
    sets, cache, tau, pairs, flags = ctx["sets"], ctx["cache"], ctx["tau"], ctx["pairs"], ctx["flags"]
    rec_rs = dict(rec, arm="MM")
    res = RS.run_points(rec_rs, arr, cache, tau, {}, sets, pairs, tasks=A.JUDGED)
    col = {t: RS.collapse(None, arr, rec_rs, cache, sets, t) for t in A.JUDGED}
    inp = RS.run_inputs(rec_rs, res, col, tau)
    lay = {t: dict(sm={str(tot): F2.sm_layers(t, arr, tot, sets, cache) for tot in (MID_PRE, MID_END)}, train={str(tot): F2.train_layers(t, arr, tot, flags[t]) for tot in (MID_PRE, MID_END)}) for t in A.JUDGED}
    a_train = res["fit"]["mid|ref"][str(MID_END)]["acc"]
    lv = LV2.level_of_run(a_train, dict(prev=lay["ref"]["sm"][str(MID_PRE)]["values"], end=lay["ref"]["sm"][str(MID_END)]["values"]), tau["ref"]["tau"])
    es = sets["M"]["ref"]
    ev = {str(tot): event_values(arr, es, tot) for tot in (MID_PRE, MID_END)}
    out = dict(arm=arm, id=rid, gen=rec["gen"], train=rec["train"], answers_sha256=rec["answers_sha256"], seconds=rec["seconds"], peak_rss_gib=rec["peak_rss_gib"], n_params=rec.get("n_params"), status=rec["status"],
               hash_15100=[p["hash_concept"] for p in rec["points"] if p["total"] == 2 * A.U_STAGE][0], hash_fixed=rec["hash_fixed"], stage_log_monotone=rec["stage_log_monotone"], stage_counts=rec["stage_counts"],
               fit=res["fit"], points=res["points"], collapse=col, inputs=inp, layers=lay, level=lv, events=ev,
               pairs_mid={key: RS.pair_stats(arr[f"{MID_END}|pair|{key}"], pairs[key]) for key in ("zen_mid", "ref_mid")},
               losses={str(p["total"]): dict(exchange=p.get("exchange_loss"), breakdown={k: v["breakdown"] for k, v in p.get("adapt", {}).items()}) for p in rec["points"]},
               excl_answers_saved=bool(f"{MID_END}|S|excl" in arr and f"{MID_END}|C|excl" in arr))
    out["rows_row"] = dict(arm=arm, **inp)
    if arm == "MMS":
        split_acc = rec["points"][[p["total"] for p in rec["points"]].index(SPLIT)]["adapt"]["bind|ref"]["acc"]
        sm_split = F2.sm_layers("ref", arr, SPLIT, sets, cache)
        ev_split = event_values(arr, es, SPLIT)
        out["split"] = dict(bind_acc_ref=split_acc, bind_acc_zen=rec["points"][[p["total"] for p in rec["points"]].index(SPLIT)]["adapt"]["bind|zen"]["acc"], layers=sm_split["acc"], events=ev_split,
                            a_N3_split=ev_split["N3"]["acc"], Sb_acc=split_Sb(arr, sets, SPLIT), exchange=rec["points"][[p["total"] for p in rec["points"]].index(SPLIT)].get("exchange_loss"))
        out["split"]["matching"] = split_matching(arr, cache, sets, tau, SPLIT, "split")
        out["mid_6400_matching"] = split_matching(arr, cache, sets, tau, MID_PRE, "mms21500")
        out["bind_curve"] = {str(p["total"]): {k: p["adapt"][f"bind|{k}"]["acc"] for k in ("ref", "zen")} for p in rec["points"] if "bind|ref" in p.get("adapt", {})}
    n3 = ev[str(MID_END)]["N3"]["acc"]
    n45 = ev[str(MID_END)]["N45"]["acc"]
    out["branch_values"] = LV.run_values(out.get("split", {}).get("bind_acc_ref", float("nan")) if arm == "MMS" else float("nan"), n3, n45, lay["ref"]["sm"][str(MID_END)]["values"]["a_O"], tau["ref"]["tau"])
    return out


def split_Sb(arr: dict, sets: dict, tot: int) -> float:
    es = sets["S"]["ref"]
    sel = np.where(es.subset == "b")[0]
    return float((arr[f"{tot}|S|ref"].argmax(1)[sel] == es.y[sel]).mean())


def split_matching(arr: dict, cache, sets: dict, tau: dict, tot: int, kind: str) -> dict:
    from ..r1 import match as MT
    out = {}
    for task in A.JUDGED:
        d = cache.task(task)
        uni = d["uni"]
        local = RS.local_indices(task, sets)
        p = MT.normalise(RS.universe_lp(uni, local, arr, tot, task))
        cell = {}
        for pname in ("in", "out", "Sb", "Sm", "Sm3", "C"):
            part, classes, idx = cache.part_classes(task, kind, pname)
            res = MT.judge(part, classes, p[idx], None)
            merges = [dict(n_members=m["n_members"], diff_groups=m["diff_groups_to_representative"], members=m["from_members"]) for c in classes for m in c.merged]
            cell[pname] = RS.part_record(part, classes, res, merges)
        out[task] = cell
    return out


def reuse_checks(ctx: dict, runs: dict, work: str = A.WORK, c0p_tag: str = "") -> dict:
    """MM の再利用の条件 R-a、R-b、R-c。"""
    r2 = I.j_load(os.path.join(A.R2_REC, "residual.json"))
    reg2 = I.j_load(os.path.join(A.R2_REC, "registration.json"))
    # R-a
    sha_rows = []
    for (g, t), (rid, wk) in runs["MM"].items():
        rec = I.j_load(os.path.join(wk, "runs", rid + ".json"))
        path = os.path.join(wk, "answers", rec["answers_file"])
        now = SL.sha256_file(path)
        sha_rows.append(dict(id=rid, sha256=now, recorded=r2["runs"][rid]["answers_sha256"], equal=bool(now == r2["runs"][rid]["answers_sha256"] == rec["answers_sha256"])))
    cur_files = {}
    for k, v in reg2["files"].items():
        base = A.R1_REC if k.startswith("r1/") else A.R2_REC
        cur_files[k] = SL.sha256_file(os.path.join(base, k.split("/", 1)[1])) == v
    cur = CPR.evalset_manifest()
    evalset_equal = bool(all(cur[k]["sha256"] == v["sha256"] for k, v in reg2["evalset_identifiers"]["all"].items() if k in cur))
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    tau_equal = bool(all(abs(tau[t]["tau"] - reg2["tau"][t]["tau"]) == 0 for t in A.JUDGED))
    r_a = bool(all(r["equal"] for r in sha_rows) and all(cur_files.values()) and evalset_equal and tau_equal)
    # R-b
    c0p_path = os.path.join(work, "runs", A.run_id("MM", "c0p", 20, 0, c0p_tag) + ".json")
    rb = dict(done=False, passed=False)
    if os.path.exists(c0p_path):
        new, narr = load_run(A.run_id("MM", "c0p", 20, 0, c0p_tag), work)
        old, oarr = load_run(A.run_id("MM", "c", 20, 0), A.R2_WORK)
        old_pts = {p["total"]: p for p in old["points"]}
        rows = []
        for p in new["points"]:
            o = old_pts[p["total"]]
            keys = [k for k in p if k not in ("seconds", "breakdown")]
            d, path = F1.worst({k: _strip(p[k]) for k in keys if isinstance(p[k], (dict, int, float))}, {k: _strip(o[k]) for k in keys if k in o and isinstance(o[k], (dict, int, float))})
            rows.append(dict(total=p["total"], hash_equal=bool(p["hash_concept"] == o["hash_concept"]), max_abs_diff=d, worst=path))
        tot_keys = [k for k in narr if int(k.split("|")[0]) in (A.U_STAGE, 2 * A.U_STAGE, MID_PRE, MID_END)]
        arr_rows = [dict(key=k, equal=bool(k in oarr and np.array_equal(narr[k], oarr[k]))) for k in tot_keys]
        rb = dict(done=True, n_points=len(rows), n_points_expected=24, rows=rows, n_arrays=len(arr_rows), arrays_equal=bool(all(r["equal"] for r in arr_rows)), arrays_unequal=[r["key"] for r in arr_rows if not r["equal"]],
                  passed=bool(len(rows) == 24 and all(r["hash_equal"] and r["max_abs_diff"] == 0.0 for r in rows) and all(r["equal"] for r in arr_rows)))
    # R-c
    rc_rows = []
    old_h = {}
    for (g, t), (rid, wk) in runs["MM"].items():
        old_h[(g, t)] = [p["hash_concept"] for p in I.j_load(os.path.join(wk, "runs", rid + ".json"))["points"] if p["total"] == 2 * A.U_STAGE][0]
    calib2 = I.j_load(os.path.join(A.R2_WORK, "runs", A.run_id("MM", "a2", *A.CALIB) + ".json"))
    old_h[A.CALIB] = [p["hash_concept"] for p in calib2["points"] if p["total"] == 2 * A.U_STAGE][0]
    for (g, t), (rid, wk) in runs["MMS"].items():
        if not os.path.exists(os.path.join(wk, "runs", rid + ".json")):
            continue
        h = [p["hash_concept"] for p in I.j_load(os.path.join(wk, "runs", rid + ".json"))["points"] if p["total"] == 2 * A.U_STAGE][0]
        rc_rows.append(dict(gen=g, train=t, equal=bool(h == old_h[(g, t)])))
    g1p = os.path.join(work, "runs", A.run_id("MMS", "g1", *A.CALIB) + ".json")
    if os.path.exists(g1p):
        h = [p["hash_concept"] for p in I.j_load(g1p)["points"] if p["total"] == 2 * A.U_STAGE][0]
        rc_rows.append(dict(gen=A.CALIB[0], train=A.CALIB[1], equal=bool(h == old_h[A.CALIB])))
    r_c_available = bool(rc_rows and all(r["equal"] for r in rc_rows))
    r_c = bool(len(rc_rows) == 7 and r_c_available)
    r_c_state = "不一致" if not r_c_available else ("一致" if len(rc_rows) == 7 else "未測定 ( 利用できる対は一致 )")
    dec = LV.reuse_decision(r_a, rb.get("passed") if rb.get("done") else None, (r_c if len(rc_rows) == 7 or not r_c_available else None))
    return dict(R_a=dict(passed=r_a, answers_sha256=sha_rows, files_equal_to_R2_registration=cur_files, evalsets_equal=evalset_equal, tau_equal=tau_equal),
                R_b=rb, R_c=dict(passed=r_c, state=r_c_state, passed_for_available_pairs=r_c_available, rows=rc_rows, n_pairs=len(rc_rows), n_pairs_expected=7), decision=dec,
                unobserved="複合の段 ( 22,650 以降 ) の経路は、新しい実装の MM の観測の外にある。実装の差分が段の列と点の列に限られること ( KB3 ) で扱う")


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in ("seconds", "breakdown")}
    return o


def pair_differences(runs_an: dict, arrs: dict, sets: dict) -> tuple[list, dict]:
    es = sets["M"]["ref"]
    role = np.array([it.role for it in es.items])
    gid = es.gid
    layers = dict(N=role == "none", O=role != "none")
    ft = F2.train_flags("ref")
    ok = {k: arrs[k][f"{MID_END}|M|ref"].argmax(1) == es.y for k in arrs}
    tok = {k: arrs[k][f"{MID_END}|adapt:mid|ref"].argmax(1) == ft["es"].y for k in arrs}
    rows = []
    for g, t in A.MAIN:
        u, m = ("MMS", g, t), ("MM", g, t)
        rows.append(dict(gen=g, train_seed=t, Sm={ln: LV2.pair_class(ok[u][mask], ok[m][mask], gid[mask]) for ln, mask in layers.items()},
                         train={l: LV2.question_class(tok[u][ft["layer"] == l], tok[m][ft["layer"] == l]) for l in ("N", "N0", "O")}))
    mm_keys = [("MM", g, t) for g, t in A.MAIN]
    cal = dict(Sm={ln: LV2.calibration([ok[k][mask] for k in mm_keys], gid[mask]) for ln, mask in layers.items()},
               train={l: LV2.calibration([tok[k][ft["layer"] == l] for k in mm_keys], np.arange((ft["layer"] == l).sum())) for l in ("N", "N0", "O")})
    return rows, cal


def effects(an: dict, pdiff: list) -> dict:
    comps: dict = {}
    for task in A.JUDGED:
        c = {}
        for nm, fn in (("mid_fit_a", lambda x: x["a"]["state"] == "適合"), ("complex_fit_b", lambda x: x["b"]["state"] == "適合"),
                       ("keep_Sb", lambda x: not x["c"]["detail"]["Sb"]["collapse"]), ("after_C_row5", lambda x: x["row"] == 5)):
            p = m = 0
            for g, t in A.MAIN:
                a = fn(an[("MMS", g, t)]["inputs"][task])
                b = fn(an[("MM", g, t)]["inputs"][task])
                p += int(a and not b)
                m += int(b and not a)
            c[nm] = dict(MMS_true_MM_false=p, MM_true_MMS_false=m, **LV2.direction_test(p, m))
        comps[task] = c
    ref = comps["ref"]
    res_p = res_m = 0
    for g, t in A.MAIN:
        a, b = an[("MMS", g, t)]["level"]["resolved"], an[("MM", g, t)]["level"]["resolved"]
        res_p += int(a and not b)
        res_m += int(b and not a)
    ref["residual_resolved"] = dict(MMS_resolved_MM_remains=res_p, MM_resolved_MMS_remains=res_m, **LV2.direction_test(res_p, res_m))
    ref["bind_fit"] = dict(n_fit=sum(an[("MMS", g, t)]["branch_values"]["B"] for g, t in A.MAIN), n_runs=6, note="分割点の結び付け段への適合 ( 参照。MMS だけ )")
    cls = [r["Sm"] for r in pdiff]
    for ln in ("N", "O"):
        imp = sum(1 for r in cls if r[ln]["cls"] == "改善")
        wor = sum(1 for r in cls if r[ln]["cls"] == "悪化")
        ref[f"layer_{ln}_change"] = dict(improve=imp, worsen=wor, zero=len(cls) - imp - wor, **LV2.direction_test(imp, wor))
    p_n = LV2.binom_p(ref["layer_N_change"]["improve"], ref["layer_N_change"]["improve"] + ref["layer_N_change"]["worsen"])
    p_o = LV2.binom_p(ref["layer_O_change"]["worsen"], ref["layer_O_change"]["improve"] + ref["layer_O_change"]["worsen"])
    hm = LV2.holm(dict(layer_N_improvement=p_n, layer_O_worsening=p_o))
    claims = dict(layer_N_improvement=bool(hm["layer_N_improvement"]["rejected"] and ref["layer_N_change"]["improve"] == 6), layer_O_worsening=bool(hm["layer_O_worsening"]["rejected"] and ref["layer_O_change"]["worsen"] == 6))
    return dict(components=comps, main_family=dict(holm=hm, effect_claims=claims))


def kb3(an: dict) -> dict:
    s_mm, s_ms = StageSampler(20001, A.U_STAGE, "normal", A.schedule("MM")), StageSampler(20001, A.U_STAGE, "normal", A.schedule("MMS"))
    ranges = dict(first=(0, 15100), bind=(15100, SPLIT), late=(SPLIT, 30200))
    eq = {}
    for name, (lo, hi) in ranges.items():
        steps = list(range(lo, min(hi, lo + 40))) + [hi - 1]
        eq[name] = int(sum(1 for s in steps if s_mm.batch(s)[0] == s_ms.batch(s)[0]))
        eq[name + "_of"] = len(steps)
    ok = bool(eq["first"] == eq["first_of"] and eq["bind"] == 0 and eq["late"] == eq["late_of"])
    mono = all(v["stage_log_monotone"] for v in an.values() if v["arm"] == "MMS")
    return dict(equal_counts=eq, monotone=bool(mono), passed=bool(ok and mono))


def build(work: str = A.WORK) -> dict:
    sets = R.eval_sets()
    cache = CD.Cache(CD.load_t())
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    with open(os.path.join(A.ROOT, "work", "r1", "pairs.pkl"), "rb") as f:
        pairs = pickle.load(f)
    flags = {t: F2.train_flags(t) for t in A.JUDGED}
    ctx = dict(sets=sets, cache=cache, tau=tau, pairs=pairs, flags=flags)
    runs = run_sources(work)
    an, arrs = {}, {}
    for arm, d in runs.items():
        for (g, t), (rid, wk) in d.items():
            an[(arm, g, t)] = analyze_run(arm, rid, wk, ctx)
            arrs[(arm, g, t)] = load_run(rid, wk)[1]
    out = dict(spec=dict(repo="meaning-preserving-model", stage="r1s-intermediate-split"), tau={t: tau[t]["tau"] for t in A.JUDGED}, tau_ref=tau["ref"]["tau"])
    out["reuse"] = reuse_checks(ctx, runs, work)
    rows_by_run = {f"{k[0]}_{k[1]}_{k[2]}": v["rows_row"] for k, v in an.items()}
    out["states"] = {arm: RS.aggregate({k: v for k, v in rows_by_run.items()}, arm) for arm in ARMS_SHOWN}
    out["level_aggregate"] = {arm: LV2.aggregate_levels([an[(arm, g, t)]["level"] for g, t in A.MAIN]) for arm in ARMS_SHOWN}
    vals = [an[("MMS", g, t)]["branch_values"] for g, t in A.MAIN]
    out["branch_counts"] = LV.counts(vals)
    bc = out["branch_counts"]
    out["branch"] = LV.branch(out["level_aggregate"]["MMS"]["state"], bc["n_B"], bc["n_3"], bc["n_45"])
    sel_states = out["states"]["MMS"]
    out["selection_table"] = LV2.select_next_r2(sel_states, out["level_aggregate"]["MMS"])
    out["pair_differences"], out["calibration"] = pair_differences(an, arrs, sets)
    out["effects"] = effects(an, out["pair_differences"])
    out["KB3"] = kb3(an)
    out["KB7"] = F1.kd9({f"{k[0]}_{k[1]}_{k[2]}": dict(seconds=v["seconds"], peak_rss_gib=v["peak_rss_gib"], status=v["status"]) for k, v in an.items() if k[0] == "MMS"})
    out["runs"] = {f"{k[0]}_g{k[1]}_t{k[2]}": {kk: vv for kk, vv in v.items() if kk != "rows_row"} for k, v in an.items()}
    out["KB7_commits"] = kb7_times(an)
    return out


def kb7_times(an: dict) -> dict:
    def git(*a):
        return subprocess.run(["git", *a], cwd=I.ROOT, capture_output=True, text=True).stdout.strip()
    reg = git("log", "--diff-filter=A", "--format=%H %ct", "--", "records/r1s-intermediate-split/registration.json").split()
    seal = git("log", "--diff-filter=A", "--format=%H %ct", "--", "records/r1s-intermediate-split/seal/seal.json").split()
    log_path = os.path.join(A.WORK, "launch_c.log")
    starts = []
    if os.path.exists(log_path):
        import re
        starts = [l.strip() for l in open(log_path) if l.startswith("start ")]
    return dict(registration_commit=reg[0] if reg else None, registration_time=int(reg[1]) if reg else None, seal_commit=seal[0] if seal else None, seal_time=int(seal[1]) if seal else None, launch_log_starts=starts)


def canon_hash(o) -> str:
    return hashlib.sha256(json.dumps(o, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def main(argv: list[str]) -> None:
    work = argv[0] if argv else A.WORK
    rec_dir = argv[1] if len(argv) > 1 else A.REC
    first = build(work)
    second = build(work)
    h1, h2 = canon_hash(first), canon_hash(second)
    out = dict(first)
    out["KB6"] = dict(sha256_first=h1, sha256_second=h2, equal=bool(h1 == h2))
    os.makedirs(rec_dir, exist_ok=True)
    I.j_save(os.path.join(rec_dir, "residual.json"), out)
    print(json.dumps(dict(branch=out["branch"], counts=out["branch_counts"], level=out["level_aggregate"], reuse=out["reuse"]["decision"], KB6=out["KB6"]["equal"]), ensure_ascii=False, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
