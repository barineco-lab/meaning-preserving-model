from __future__ import annotations

import json
import os
import shutil
import sys

from ..run import ident as I
from ..run import seal as SL
from . import launch as LA
from . import judge as J
from . import prereg as PR
from . import run as R


def compact_run(r: dict) -> dict:
    return dict(cond=r["cond"], gen=r["gen"], train=r["train"], eta=r["eta"], U=r["U"], stages=r["stages"], status=r["status"], seconds=r["seconds"], peak_rss_gib=r["peak_rss_gib"],
                fixed_hash_equal=r["fixed_hash_equal"], stage_log_monotone=r["stage_log_monotone"], stage_counts=r["stage_counts"], n_params=r["n_params"], rerun=r.get("rerun", False))


def kc_runs(runs: list[dict]) -> dict:
    return dict(n=len(runs), within_time=all(r["seconds"] <= 1800 for r in runs), max_seconds=max(r["seconds"] for r in runs), max_rss_gib=max(r["peak_rss_gib"] for r in runs),
                fixed_hash_equal=all(r["fixed_hash_equal"] for r in runs), stage_log_monotone=all(r["stage_log_monotone"] for r in runs))


def complex_record(runs: list[dict], U: int) -> list[dict]:
    out = []
    for r in runs:
        first = J.point(r, 2 * U + 200)
        end = J.point(r, 3 * U)
        out.append(dict(gen=r["gen"], train=r["train"],
                        Sb_O3_after_200_of_complex={t: first["S"][t]["b"]["O3"] for t in J.TASKS},
                        end={t: dict(Sb=dict(O1=end["S"][t]["b"]["O1"], O2=end["S"][t]["b"]["O2"], O3=end["S"][t]["b"]["O3"]),
                                     C=dict(O1=end["C"][t]["O1"], O2=end["C"][t]["O2"], O3=end["C"][t]["O3"], O7_flat=end["C"][t]["O7"]["flat"])) for t in J.TASKS}))
    return out


def values_at_main(r: dict, U: int) -> dict:
    out = {}
    for tot in J.decision_points(r, J.main_total(U)):
        p = J.point(r, tot)
        out[str(tot)] = {t: dict(Sb=J.values(p, t, "Sb"), C=J.values(p, t, "C"), O7=dict(delta=p["C"][t]["O7"]["delta"], w=p["C"][t]["O7"]["w"], flat=p["C"][t]["O7"]["flat"]),
                                 **({"Ck": J.values(p, t, "Ck")} if t == "ref" else {})) for t in J.TASKS}
    return out


def verify_sealed_version() -> dict:
    seal_dir = PR.SEAL_DIR
    manifest = I.j_load(os.path.join(seal_dir, SL.MANIFEST))
    commit = manifest["meta"]["prereg_commit"]
    token = SL.verify_seal(seal_dir, base=I.ROOT)
    stored = I.j_load(os.path.join(PR.OUT, "evalsets.json"))
    current = PR.evalset_manifest()
    return dict(prereg_commit=commit, manifest_sha256=token.manifest_sha256, predictions_sha256=token.predictions_sha256, bound=dict(token.bound), n_bound=len(token.bound),
                evalsets_equal_to_registered=bool(stored == current), n_evalsets=len(current))


def all_long_runs(U: int) -> dict:
    out = {}
    for stage in LA.STAGE_RUNS:
        runs = [J.load_run(c, g, t, U, stages) for c, seeds, stages in LA.STAGE_RUNS[stage] for g, t in seeds]
        assert all(r is not None for r in runs), f"工程 {stage} の実行が未完了"
        out[stage] = runs
    return out


def finalize(U: int) -> dict:
    sealed = verify_sealed_version()
    long_runs = all_long_runs(U)
    cfg = I.j_load(os.path.join(PR.OUT, "config.json"))
    theta, hold = cfg["theta"], cfg["derivation_hold"]
    names = dict(M1=J.load_runs("M1", J.MAIN, U, 3), M0=J.load_runs("M0", J.MAIN, U, 3), M1NC1=J.load_runs("M1NC1", J.MAIN, U, 2), M1NC2=J.load_runs("M1NC2", J.MAIN, U, 2))
    pc = J.load_runs("PC1", J.CTRL, U, 3)
    pending = [k for k, v in names.items() if any(r is None for r in v)]
    if pending:
        return dict(pending=pending, plan=J.decide([], {}, True))
    m1, m0 = names["M1"], names["M0"]
    nc = names["M1NC1"] + names["M1NC2"]
    per_task, inputs = {}, []
    for t in J.TASKS:
        f1 = [J.run_flags(r, theta, t, U) for r in m1]
        f0 = [J.run_flags(r, theta, t, U) for r in m0]
        s1, s0 = J.m1_state(f1), J.m0_state(f0)
        e0 = J.nc_false_acquisition(nc, theta, t, U)
        hold_sb = bool(hold[J.target_key(t, "Sb")]["hold"] or e0["n_false"] > 0)
        reg = cfg["input_judgments_i_ii"][t]
        cond = dict(i_connection=reg["i_connection"], ii_C_derivation_not_held=reg["ii_C_derivation_not_held"], iii_Sb_not_held=not hold_sb, premise_in_some_run=bool(s1["state"] != "前提なし"))
        is_input = all(cond.values())
        per_task[t] = {"class": J.judgment_class(s1, s0), "m1": s1, "m0": s0, "conditions": cond, "is_input": is_input, "o7_flat_all": bool(all(f["o7_flat"] for f in f1)),
                       "m1_flags": f1, "m0_flags": f0, "e0_false_acquisition": e0, "Sb_hold_detail": dict(B0_hold=hold[J.target_key(t, "Sb")], E0_false=e0["n_false"]),
                       "paired_difference_C_O3": J.paired_difference(m1, m0, t, U), "m0_false_transition_record": dict(n_satisfied=s0["n_satisfied"], upper=s0["false_transition_upper"])}
        if is_input:
            inputs.append(t)
    plan = J.decide(inputs, per_task, False)
    runs_all = {k: v for k, v in names.items()}
    runs_all["PC1"] = pc
    res = dict(U_stage=U, input_judgments=inputs, per_task=per_task, plan=plan,
               main_position_values=dict(M1=[values_at_main(r, U) for r in m1], M0=[values_at_main(r, U) for r in m0]),
               complex_stage_record=dict(M1=complex_record(m1, U), M0=complex_record(m0, U)),
               seal_verification=sealed, n_long_runs=sum(len(v) for v in long_runs.values()), run_checks=dict(KC10_KC12_by_step={k: kc_runs(v) for k, v in long_runs.items()}, KC10_KC12_all=kc_runs([r for v in long_runs.values() for r in v])), recorded_runs=sum(len(v) for v in runs_all.values()), runs={k: [compact_run(r) for r in v] for k, v in runs_all.items()})
    I.j_save(os.path.join(R.REC, "judgment.json"), res)
    rd = os.path.join(R.REC, "runs")
    os.makedirs(rd, exist_ok=True)
    for v in runs_all.values():
        for r in v:
            tag = J.RERUN_TAG if r.get("rerun") else ""
            src = J.run_path(r["cond"], r["gen"], r["train"], U, r["stages"], tag)
            shutil.copy(src, os.path.join(rd, os.path.basename(src)))
    return res


if __name__ == "__main__":
    res = finalize(int(sys.argv[1]))
    print(json.dumps(res.get("plan"), ensure_ascii=False), {t: (v["class"], v["is_input"]) for t, v in res.get("per_task", {}).items()})
