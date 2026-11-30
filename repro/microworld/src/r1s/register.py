"""工程 B の登録と封印。登録の JSON と予測の封印を作る。封印の範囲は、結論を作る全てのモジュール。"""
from __future__ import annotations

import os
import subprocess
import sys

from ..curriculum import prereg as CPR
from ..curriculum import run as R
from ..r1 import match as MT
from ..r1 import pairs as PR
from ..r2 import level as LV2
from ..run import ident as I
from ..run import seal as SL
from . import arms as A

SPEC = dict(repo="meaning-preserving-model", stage="r1s-intermediate-split")

PREDICTIONS = [
    dict(target="母数", point="-", prediction="MMS と MM とも 100,211", basis="構造が無く、母数の宣言が MM と同一"),
    dict(target="時間", point="-", prediction="MMS の 1 実行が 1,550 秒以下 ( 見積りの上界 1,547 秒。R2 の MM の実走 1,405 から 1,426 秒の約 1,420 秒が目安 )", basis="結び付け段の 1 更新の時間は中間の段の 0.81 倍 ( 事前計測 )"),
    dict(target="結び付け段の算術", point="工程 A0", prediction="参照 12 件、全域 6 件の整合規則が、範囲の部分で R との不一致 0", basis="事前計測 ( 3 つの標本のシード )"),
    dict(target="関門 G1", point="分割点", prediction="予測なし", basis="結び付け段の学習の観測が 0 件。単文の段の適合の時間は、局所の更新 3,200 から 6,400 の範囲"),
    dict(target="MMS の参照の停止点の残余", point="21,500 と 22,650", prediction="予測なし", basis="R1 の中間の段の分布も同じ算術の条件を満たしながら残余が残った。R1 の記録で中間の段の層 N は出来事 3 件で 0.265 と 0.338。先行する結び付け段の観測が 0 件"),
    dict(target="MMS の全域、( a )、( b )、( c )、( d )、行", point="各点", prediction="予測なし", basis="結び付け段の効果の観測が 0 件"),
]

CONSTANTS = dict(z=MT.Z, floor=MT.FLOOR, t_min=MT.T_MIN, eps=MT.EPS, pairs_min_bases=PR.MIN_BASES, pairs_bases=PR.N_BASES, majority_runs=4, holm_alpha=0.05,
                 level_points=["中間の更新 6,400 ( 総更新数 21,500 )", "中間の段の終わり ( 総更新数 22,650 )"], tau_ref_source="R1 の工程 A1 の tau.json ( 参照 0.8716 )",
                 arithmetic=dict(a1_max_mismatch=0.01, b1_min_mismatch=0.05, n_docs=5000, sample_seeds=[130, 150, 170], candidate_rule_seeds=[140, 141]))
BRANCH_RULE = dict(alpha="残る、かつ n_B が 3 以下", beta="残る、かつ n_B が 4 以上、かつ n_3 が 4 以上", gamma="残る、かつ n_B が 4 以上、かつ n_3 が 2 以下、かつ n_45 が 4 以上", fluctuation="残る、かつ n_B が 4 以上で、( β ) と ( γ ) の外",
                   resolved="解消 ( 4 実行以上 ): 観測の種類ごとの実行数と標識なしの層 N を添えて選択表を適用。参照が行 1 なら判定を保留する", fluct_state="揺らぎ ( 3 対 3 ): 判定を保留する")


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=I.ROOT, capture_output=True, text=True).stdout.strip()


def sha_path(p: str) -> str:
    return SL.sha256_file(p)


def registration() -> dict:
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    files = {}
    for nm in sorted(os.listdir(A.R1_REC)):
        if nm.startswith(("merge_t_", "candidates_", "tau", "pairs_summary")):
            files["r1/" + nm] = sha_path(os.path.join(A.R1_REC, nm))
    for nm in sorted(os.listdir(A.REC)):
        if nm.startswith(("arithmetic_", "merge_t_", "timing_", "kb_", "a2_g1", "reuse_")):
            files["r1s/" + nm] = sha_path(os.path.join(A.REC, nm))
    cur = CPR.evalset_manifest()
    reg2 = I.j_load(os.path.join(A.R2_REC, "registration.json"))
    sel = {t: I.j_load(os.path.join(A.REC, f"arithmetic_{t}.json"))["selected"] for t in A.JUDGED}
    reg = dict(spec=SPEC, implementation_commit=git_head(), U_stage=A.U_STAGE, U_bind=A.U_BIND, U_m=A.U_M, eta=A.ETA, grammar_updates=R.GRAMMAR_UPDATES,
               seeds=dict(calibration=dict(gen=100, train=100), main=dict(gen=[20, 21, 22], train=[0, 1])),
               schedules={a: A.schedule(a) for a in A.ARMS}, save_points=dict(MMS=A.save_totals("MMS"), MM=A.save_totals("MM")),
               bind_range=dict(zen="域 2 人、別の出来事 2 件", ref="出来事 3 件 ( 同じ食べ物 2 件と別の食べ物 1 件 )", excl="単文の段の分布"),
               arithmetic_selected=sel, tau={t: dict(tau=tau[t]["tau"], a_min=tau[t]["a_min"], width=tau[t]["width"]) for t in A.JUDGED}, constants=CONSTANTS,
               evalset_identifiers=dict(all=cur, equal_to_R2_registration=bool(all(cur[k]["sha256"] == v["sha256"] for k, v in reg2["evalset_identifiers"]["all"].items() if k in cur))),
               files=files, predictions=PREDICTIONS, branch_rule=BRANCH_RULE, selection_table=[dict(row=str(r), next=LV2.ROWS_R2[r]) for r in LV2.ORDER],
               level_rule=dict(i="段の終わりの訓練の標本の正答率が τ_ref 未満", ii="2 点の少なくとも一方で Sm の層 N の正答率が τ_ref 未満かつ層 O より低い", aggregation="4 実行以上で残る、4 実行以上で解消、他は揺らぎ"),
               timing=I.j_load(os.path.join(A.REC, "timing_MMS.json")))
    for nm in ("a2_g1.json", "reuse_checks.json", "kb_a0.json"):
        p = os.path.join(A.REC, nm)
        if os.path.exists(p):
            reg[nm.split(".")[0]] = I.j_load(p)
    return reg


def bound_files() -> dict[str, str]:
    """封印の範囲: 集計と記録の生成が読み込む src の module の全て ( 検査 KB6 が覆いを確かめる )、本段の実行と登録の module。"""
    from . import kb as KB
    mods = set(KB.analysis_modules()) | {"src/r1s/register.py", "src/r1s/kb.py", "src/r1s/a2.py", "src/r1s/prep.py", "src/r1s/timing.py", "src/r1s/launch.py", "src/r2/run.py", "src/r2/lossbd.py"}
    return {m.replace("/", "_"): os.path.join(I.ROOT, m) for m in sorted(mods)}


def seal_registration() -> dict:
    bound = {"registration": os.path.join(A.REC, "registration.json")}
    bound.update(bound_files())
    return SL.seal(dict(predictions=PREDICTIONS), os.path.join(A.REC, "seal"), bound, meta=dict(series="microworld-structure-series", step="工程 B ( R1s )", registration_commit=git_head()))


def main(cmd: str) -> None:
    os.makedirs(A.REC, exist_ok=True)
    if cmd == "reg":
        I.j_save(os.path.join(A.REC, "registration.json"), registration())
    elif cmd == "seal":
        seal_registration()


if __name__ == "__main__":
    main(sys.argv[1])
