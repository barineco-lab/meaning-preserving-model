"""工程 A2 ( 関門 G0 と存在の確認の記録 )。校正のシードの MMU 1 実行と、同じシードの MM の再実行 ( R1 の工程 A2 の再現 ) から、第 4 節の値と G0 の判定を作る。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from ..curriculum import run as R
from ..r1 import kd as KD
from ..r1 import residual as RS
from ..run import ident as I
from . import arms as A
from . import final as FN
from . import level as LV
from . import timing as TM


def hash_compare(rec: dict, ref: dict) -> dict:
    h_ref = {p["total"]: p["hash_concept"] for p in ref["points"]}
    rows = [dict(total=p["total"], equal=bool(h_ref.get(p["total"]) == p["hash_concept"])) for p in rec["points"] if p["total"] in h_ref]
    return dict(n_points=len(rows), all_equal=bool(rows and all(r["equal"] for r in rows)), fixed_equal=bool(rec["hash_fixed"] == ref["hash_fixed"]))


def run_record(arm: str, cache, sets, flags, tau_ref: float) -> dict:
    rid = A.run_id(arm, "a2", *A.CALIB)
    rec, arr = FN.load_run(rid)
    totals = A.save_totals(arm)
    pts = {p["total"]: p for p in rec["points"]}
    out = dict(id=rid, status=rec["status"], seconds=rec["seconds"], peak_rss_gib=rec["peak_rss_gib"], answers_sha256=rec.get("answers_sha256"), G0=rec.get("G0"),
               curve={}, losses={})
    for tot, p in sorted(pts.items()):
        for k, v in p.get("adapt", {}).items():
            out["curve"].setdefault(k, {})[str(tot)] = {kk: v[kk] for kk in ("acc", "acc_marked", "acc_unmarked", "loss")}
            out["losses"].setdefault(k, {})[str(tot)] = v["breakdown"]
        out["losses"].setdefault("exchange", {})[str(tot)] = p.get("exchange_loss")
    if totals["pre_complex"] in pts:
        lay = {task: dict(sm={str(t): FN.sm_layers(task, arr, t, sets, cache) for t in (totals["mid_6400"], totals["pre_complex"])},
                          train={str(t): FN.train_layers(task, arr, t, flags[task]) for t in (totals["mid_6400"], totals["pre_complex"])}) for task in A.JUDGED}
        out["layers"] = lay
        a_train = pts[totals["pre_complex"]]["adapt"]["mid|ref"]["acc"]
        out["level"] = LV.level_of_run(a_train, dict(prev=lay["ref"]["sm"][str(totals["mid_6400"])]["values"], end=lay["ref"]["sm"][str(totals["pre_complex"])]["values"]), tau_ref)
        out["mid_fit"] = {t: pts[totals["pre_complex"]]["adapt"][f"mid|{t}"]["acc"] for t in A.JUDGED}
    return out


def build() -> dict:
    sets = R.eval_sets()
    cache = RS.Cache(KD.load_t())
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    tau_ref = tau["ref"]["tau"]
    flags = {t: FN.train_flags(t) for t in A.JUDGED}
    out = dict(tau={t: tau[t]["tau"] for t in A.JUDGED}, tau_ref=tau_ref, train_flag_counts={t: {l: int((flags[t]["layer"] == l).sum()) for l in sorted(set(flags[t]["layer"]))} for t in A.JUDGED})
    for arm in ("MMU", "MM"):
        if os.path.exists(os.path.join(A.WORK, "runs", A.run_id(arm, "a2", *A.CALIB) + ".json")):
            out[arm] = run_record(arm, cache, sets, flags, tau_ref)
    ref_mm = os.path.join(A.ROOT, "work", "r1", "runs", f"MM_a2_g100_t100_Um{A.U_M}.json")
    if "MM" in out and os.path.exists(ref_mm):
        rec = I.j_load(os.path.join(A.WORK, "runs", A.run_id("MM", "a2", *A.CALIB) + ".json"))
        out["MM_replay_vs_R1_A2"] = hash_compare(rec, I.j_load(ref_mm))
    if "MMU" in out:
        tm = I.j_load(os.path.join(A.REC, "timing_MMU.json"))
        est = TM.t_g0(tm, A.U_M)
        actual = out["MMU"]["seconds"]
        ratio = actual / est
        t_full = TM.t_run(tm, A.U_M)
        out["time_check"] = dict(estimate_A2_seconds=est, actual_A2_seconds=actual, ratio=ratio, T_run_estimate=t_full, T_run_scaled=t_full * ratio, bound=1800 / 1.06,
                                 within=bool(t_full * ratio <= 1800 / 1.06), note="実走と見積りの比を式全体へ掛けた 30,200 更新までの再計算 。評価の点の数は A2 の実走が中間の段の全格子点を含む")
    return out


def main() -> None:
    out = build()
    I.j_save(os.path.join(A.REC, "a2_g0.json"), out)
    print(json.dumps(dict(G0=out.get("MMU", {}).get("G0"), time=out.get("time_check"), level=out.get("MMU", {}).get("level"), replay=out.get("MM_replay_vs_R1_A2")), ensure_ascii=False, default=str)[:3000])


if __name__ == "__main__":
    main()
