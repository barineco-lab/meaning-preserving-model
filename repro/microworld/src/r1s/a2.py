"""工程 A2 ( 関門 G1 と存在の確認の記録 )。校正のシードの MMS 1 実行から、G1 の判定と層別の値を作り、MM の値 ( R2 の記録 ) と対にする。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from ..curriculum import run as R
from ..r1 import residual as RS
from ..r2 import final as F2
from ..r2 import level as LV2
from ..run import ident as I
from . import arms as A
from . import cands as CD
from . import final as FN
from . import level as LV
from . import timing as TM


def run_record(rid: str, work: str, ctx: dict) -> dict:
    rec, arr = FN.load_run(rid, work)
    sets, cache, flags, tau = ctx["sets"], ctx["cache"], ctx["flags"], ctx["tau"]
    totals = A.save_totals("MMS")
    pts = {p["total"]: p for p in rec["points"]}
    out = dict(id=rid, status=rec["status"], seconds=rec["seconds"], peak_rss_gib=rec["peak_rss_gib"], answers_sha256=rec.get("answers_sha256"), G1=rec.get("G1"), curve={}, losses={})
    for tot, p in sorted(pts.items()):
        for k, v in p.get("adapt", {}).items():
            out["curve"].setdefault(k, {})[str(tot)] = {kk: v[kk] for kk in ("acc", "acc_marked", "acc_unmarked", "loss")}
            out["losses"].setdefault(k, {})[str(tot)] = v["breakdown"]
        out["losses"].setdefault("exchange", {})[str(tot)] = p.get("exchange_loss")
    split = totals["bind_end"]
    if split in pts:
        es = sets["M"]["ref"]
        out["split_layers"] = {t: F2.sm_layers(t, arr, split, sets, cache) for t in A.JUDGED}
        out["split_events"] = FN.event_values(arr, es, split)
        out["split_Sb_acc"] = FN.split_Sb(arr, sets, split)
        out["split_bind_adapt"] = {k: {kk: pts[split]["adapt"][k][kk] for kk in ("acc", "acc_marked", "acc_unmarked", "loss")} for k in pts[split]["adapt"] if k.startswith("bind|")}
    if totals["pre_complex"] in pts:
        out["layers"] = {t: dict(sm={str(x): F2.sm_layers(t, arr, x, sets, cache) for x in (totals["bind_end"], totals["mid_6400"], totals["pre_complex"])},
                                 train={str(x): F2.train_layers(t, arr, x, flags[t]) for x in (totals["mid_6400"], totals["pre_complex"])}) for t in A.JUDGED}
        out["events"] = {str(x): FN.event_values(arr, sets["M"]["ref"], x) for x in (totals["bind_end"], totals["mid_6400"], totals["pre_complex"])}
        a_train = pts[totals["pre_complex"]]["adapt"]["mid|ref"]["acc"]
        out["level"] = LV2.level_of_run(a_train, dict(prev=out["layers"]["ref"]["sm"][str(totals["mid_6400"])]["values"], end=out["layers"]["ref"]["sm"][str(totals["pre_complex"])]["values"]), tau["ref"]["tau"])
        out["mid_fit"] = {t: pts[totals["pre_complex"]]["adapt"][f"mid|{t}"]["acc"] for t in A.JUDGED}
    out["bind_curve"] = {str(x): {t: p["adapt"][f"bind|{t}"]["acc"] for t in A.JUDGED} for x, p in sorted(pts.items()) if "bind|ref" in p.get("adapt", {})}
    out["bind_curve_ref_marked"] = {str(x): {k: p["adapt"]["bind|ref"][k] for k in ("acc_marked", "acc_unmarked")} for x, p in sorted(pts.items()) if "bind|ref" in p.get("adapt", {})}
    return out


def build() -> dict:
    sets = R.eval_sets()
    cache = CD.Cache(CD.load_t())
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    flags = {t: F2.train_flags(t) for t in A.JUDGED}
    ctx = dict(sets=sets, cache=cache, tau=tau, flags=flags)
    out = dict(tau={t: tau[t]["tau"] for t in A.JUDGED}, tau_ref=tau["ref"]["tau"])
    rid = A.run_id("MMS", "g1", *A.CALIB)
    out["MMS"] = run_record(rid, A.WORK, ctx)
    g1 = out["MMS"]["G1"]
    out["g1"] = dict(id=rid, ref_acc=g1["tasks"]["ref"]["acc"], zen_acc=g1["tasks"]["zen"]["acc"], passed=g1["passed"], judged="参照 ( 全域は記録 )")
    r2 = I.j_load(os.path.join(A.R2_REC, "residual.json"))
    tau_ref = tau_ref_value = out["tau_ref"]
    times = []
    for k, r in r2["runs"].items():
        if r["arm"] != "MM":
            continue
        curve = {int(t): v["acc"] for t, v in r["fit"]["simple|ref"].items()}
        hit = [t - A.U_STAGE for t in sorted(curve) if A.U_STAGE < t <= 2 * A.U_STAGE and curve[t] >= tau_ref]
        times.append(dict(id=k, first_local_update_at_or_above_tau_ref=hit[0] if hit else None))
    out["MM_simple_stage_fit_time"] = times
    calib = I.j_load(os.path.join(A.R2_REC, "a2_g0.json"))["MM"]["curve"]["simple|ref"]
    cc = {int(t): v["acc"] for t, v in calib.items() if A.U_STAGE < int(t) <= 2 * A.U_STAGE}
    hit = [t - A.U_STAGE for t in sorted(cc) if cc[t] >= tau_ref]
    mm_pts_ref = {t - A.U_STAGE: cc[t] for t in cc}
    out["calibration_simple_stage"] = dict(first_local_update_at_or_above_tau_ref=hit[0] if hit else None, acc_by_local_update={str(k): v for k, v in sorted(mm_pts_ref.items())},
                                           acc_at_3200=mm_pts_ref.get(3200), gap_at_3200=(tau_ref - mm_pts_ref[3200]) if 3200 in mm_pts_ref else None,
                                           note="校正のシード ( 100、100 ) の単文の段の適合の曲線。MMS の単文の段は MM と同一の経路で、15,100 の概念の範囲の母数の SHA-256 が一致する")
    if "layers" in out["MMS"]:
        mm2 = I.j_load(os.path.join(A.R2_REC, "a2_g0.json"))["MM"]
        out["MM_R2_calibration"] = dict(mid_fit=mm2["mid_fit"], level=mm2["level"], layer_N=mm2["layers"]["ref"]["sm"][str(A.save_totals("MMS")["pre_complex"])]["values"]["a_N"], layer_O=mm2["layers"]["ref"]["sm"][str(A.save_totals("MMS")["pre_complex"])]["values"]["a_O"])
    h_ref = {p["total"]: p["hash_concept"] for p in I.j_load(os.path.join(A.R2_WORK, "runs", A.run_id("MM", "a2", *A.CALIB) + ".json"))["points"]}
    h_now = {p["total"]: p["hash_concept"] for p in I.j_load(os.path.join(A.WORK, "runs", rid + ".json"))["points"]}
    out["R_c_calibration"] = dict(total=2 * A.U_STAGE, equal=bool(h_ref[2 * A.U_STAGE] == h_now[2 * A.U_STAGE]))
    tm = I.j_load(os.path.join(A.REC, "timing_MMS.json"))
    est = TM.t_g1(tm)
    actual = out["MMS"]["seconds"]
    t_mm = I.j_load(os.path.join(A.R2_REC, "timing_MM.json"))
    out["time_prediction"] = dict(spec_predicted_max_seconds=1550, spec_upper_bound_seconds=1547, A0_estimate_seconds=tm["T_run"], A0_upper_bound_seconds=tm["T_run_upper_tB_eq_tM"], bound_seconds=tm["bound"],
                                  t_point_assumed=t_mm["t_point"], t_point_measured=tm["t_point"], note="事前予測の評価 1 点の時間 ( R2 の MM の測定値 ) と、工程 A0 で測った MMS の評価 1 点の時間の差による")
    out["time_check"] = dict(estimate_seconds=est, actual_seconds=actual, ratio=actual / est, T_run_estimate=tm["T_run"], T_run_scaled=tm["T_run"] * actual / est, bound=tm["bound"], within=bool(tm["T_run"] * actual / est <= tm["bound"]))
    return out


def main() -> None:
    out = build()
    I.j_save(os.path.join(A.REC, "a2_g1.json"), out)
    print(json.dumps(dict(G1=out["g1"], level=out["MMS"].get("level"), time=out["time_check"], R_c=out["R_c_calibration"]), ensure_ascii=False, default=str)[:2500])


if __name__ == "__main__":
    main()
