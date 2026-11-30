from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

from ..run import ident as I
from ..run import seal as SL
from . import judge as J
from . import run as R

OUT = os.path.join(R.REC, "prereg")
SEAL_DIR = os.path.join(R.REC, "seal")
CANDIDATES = {
    "B1": "明示の位置の符号化の除去で移行する ( M1 が状態 A、M0 が未移行 )",
    "B2": "移行は起こりうるが揺らぐ ( M1 が状態 P、M0 が未移行 )",
    "B3": "除去だけでは未移行 ( M1 が状態 N、M0 も未移行 )",
}
EXPECTATION = "参照は M1 の C が出発点の M0 ( O3 0.500 ) を上回る向きで、入力の判断は参照だけの見込み。全域は前提が基準未満になる見込み。排他は C の基準の導出が保留になる見込みで併記に置く"
DECISION_RULES = dict(
    decision_points="主の位置 ( 総更新数 2U ) とその直前の格子点の二点。少なくとも一方の点で基準を満たす実行を数える",
    premise="実行ごと。M1 の実行の S_b が theta(k, S_b) の三基準を、判定の位置の少なくとも一方の点で満たす",
    transition="C の全体の O1 < theta1、O2 > theta2、O3 > theta3。参照は同じ点で、除く鍵を持つ問いの部分も、七つ目の対象の theta で満たす",
    states="A: 6 実行の全てで前提と移行が成り立つ。P: 1 実行以上が成り立ち A でない。N: 前提が成り立つ実行が 1 実行以上あり、成り立つ実行が 0 件",
    m0="前提を課さず、移行を満たす実行が 1 実行以上で M0 が移行する",
    hold="PC1 の実行が判定の位置と直前の格子点の両方で基準を下回る、または theta1 の範囲が空、または E0 で NC が偽の獲得、または未完了。参照の C は全体と鍵の部分のどちらかが保留なら保留",
    plan_priority=["保留", "入力が空", "M0 の移行", "A", "P", "N"],
    class_A_branch="類 A の判断の M1 の 6 実行の C の O7 が全て平らなら段階 3、減少する実行があれば段階 2",
    rerun="未完了の実行は予備で一度だけ再実行し、なお未完了なら保留")


def sha_file(p: str) -> str:
    return SL.sha256_file(p)


def evalset_manifest() -> dict:
    sets = R.eval_sets()
    out = {}
    for kind, d in sets.items():
        for t, es in d.items():
            h = hashlib.sha256(json.dumps([es.ids, es.y.tolist(), es.marked.tolist(), es.w.tolist(), es.gid.tolist(), es.subset.tolist()], sort_keys=True).encode()).hexdigest()
            out[f"{kind}|{t}"] = dict(n=len(es.y), sha256=h)
    return out


def u_lower_bound(pc: list[dict], theta: dict, cmp: dict, U: int) -> dict:
    out = {}
    for t in ("zen", "ref"):
        hit = None
        for loc in [p["local"] for p in pc[0]["points"] if p["stage"] == 1]:
            if all(J.acquired(J.values(J.point(r, U + loc), t, "Sb"), theta[J.target_key(t, "Sb")]) for r in pc):
                hit = loc
                break
        out[f"{t}|Sb"] = hit
        hit = None
        for loc in [p["local"] for p in pc[0]["points"] if p["stage"] == 2]:
            ok = True
            for r in pc:
                d = J.point(r, 2 * U + loc)["C"][t]
                se = (d["var1"] / d["n_eff"]) ** 0.5
                ok = ok and d["O1"] <= cmp["C"][t]["L_h"] - J.Z * se
            if ok:
                hit = loc
                break
        out[f"{t}|C"] = hit
    vals = list(out.values())
    out["max"] = None if any(v is None for v in vals) else max(vals)
    out["stage_update_not_below_lower_bound"] = bool(out["max"] is not None and out["max"] <= U)
    return out


def build(U: int) -> dict:
    cmp = J.comparison()
    pc = J.load_runs("PC1", J.CTRL, U, 3)
    nc1 = J.load_runs("PC1NC1", J.CTRL, U, 2)
    nc2 = J.load_runs("PC1NC2", J.CTRL, U, 2)
    allr = pc + nc1 + nc2
    assert all(r is not None for r in allr), "工程 B0 の実行が未完了"
    theta = J.derive_theta(pc, nc1 + nc2, U, cmp)
    hold = J.derivation_hold(pc, theta, U)
    a1 = I.j_load(os.path.join(R.REC, "a1.json"))
    a2 = I.j_load(os.path.join(R.REC, "a2.json"))
    acc = I.j_load(os.path.join(R.REC, "acceptance.json"))
    inputs = {}
    for t in J.TASKS:
        i_ = bool(a1["connection"][t]["ok"])
        ii = not J.holds_C(t, hold)
        inputs[t] = dict(i_connection=i_, ii_C_derivation_not_held=ii, pending_iii="工程 E0 の後に確定")
    n_pc = {}
    for t, y in J.TARGETS:
        th = theta[J.target_key(t, y)]
        pos = J.pc_position(U, y)
        n_pc[J.target_key(t, y)] = dict(at_position=sum(J.acquired(J.values(J.point(r, pos), t, y), th) for r in pc),
                                        at_either_point=sum(any(J.acquired(J.values(J.point(r, x), t, y), th) for x in (pos, J.prev_total(r, pos))) for r in pc))
    cfg = dict(source="工程 A0 から B0 の出力", U_stage=U, eta=J.ETA, stages=3, grid=[p["total"] for p in pc[0]["points"]],
               grammar_updates=R.GRAMMAR_UPDATES, seeds=dict(calibration=dict(gen=100, train=100), control=dict(gen=[10, 11, 12], train=[10, 11]), main=dict(gen=[20, 21, 22], train=[0, 1])),
               timing=dict(M1=I.j_load(os.path.join(R.REC, "timing_M1.json"))["derived"], PC1=I.j_load(os.path.join(R.REC, "timing_PC1.json"))["derived"]),
               acceptance=dict(rule_L=acc["rule_L"]["passed"], grammar_updates_M1=acc["grammar_updates_M1"], order=dict(threshold=acc["order"]["threshold"], M1_min=acc["order"]["M1_min"], M0_min=acc["order"]["M0_min"], passed=acc["order"]["passed"])),
               comparison=dict(inherited_file_sha256=sha_file(os.path.join(R.E_REC, "comparison.json")), key_part=cmp["Ck"]["ref"]),
               a1=dict(inputs=a1["inputs"], connection=a1["connection"]), a2=a2, theta=theta, derivation_hold=hold, pc1_acquired_counts=n_pc,
               u_lower_bound=u_lower_bound(pc, theta, cmp, U), input_judgments_i_ii=inputs, decision_rules=DECISION_RULES,
               control_extremes={k: dict(pc=v["pc_extremes"], nc=v["nc_extremes"]) for k, v in theta.items()})
    I.j_save(os.path.join(OUT, "config.json"), cfg)
    I.j_save(os.path.join(OUT, "predictions.json"), dict(candidates=CANDIDATES, expectation=EXPECTATION))
    I.j_save(os.path.join(OUT, "evalsets.json"), evalset_manifest())
    return cfg


def seal() -> dict:
    root = I.ROOT
    bound = {"config": os.path.join(OUT, "config.json"), "evalsets": os.path.join(OUT, "evalsets.json"), "predictions": os.path.join(OUT, "predictions.json")}
    for n, p in dict(judge="src/curriculum/judge.py", launch="src/curriculum/launch.py", run="src/curriculum/run.py", accept="src/curriculum/accept.py", model="src/model/model.py", finalize="src/curriculum/finalize.py").items():
        bound[n] = os.path.join(root, p)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    return SL.seal(I.j_load(os.path.join(OUT, "predictions.json")), SEAL_DIR, bound, meta=dict(series="microworld-structure-series", step="工程 C0", prereg_commit=head))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        c = build(int(sys.argv[2]))
        print({k: (v["theta1_empty"], round(v["theta1"], 3)) for k, v in c["theta"].items()}, c["input_judgments_i_ii"])
    else:
        seal()
