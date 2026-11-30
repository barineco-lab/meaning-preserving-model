"""工程 B の登録。登録の JSON と予測の封印を作る。登録の commit は、工程 C の学習器の答えの保存より前に置く ( 検査 KD7 )。"""
from __future__ import annotations

import os
import subprocess
import sys

from ..curriculum import prereg as CPR
from ..curriculum import run as R
from ..run import ident as I
from ..r1 import match as MT
from ..r1 import pairs as PR
from ..r1.run import sha_file
from . import arms as A
from . import level as LV

SPEC = dict(repo="meaning-preserving-model", stage="r2-predication-unit", r1_stage="r1-intermediate-stage")

# 向きの予測が帰無でも成り立つ確率: 6 実行が互いに独立で、解消と残るが同じ確率 1/2 の時、過半 ( 4 実行以上 ) で解消する確率
NULL_MAJORITY = sum(__import__("math").comb(6, k) for k in range(4, 7)) / 64

PREDICTIONS = [
    dict(target="母数", point="-", prediction="MMU と MM とも 100,211", basis="事前試作"),
    dict(target="時間", point="-", prediction="MMU の 1 実行が約 1,666 秒 ( 上限 1,698 秒の 98% )。MM が約 1,580 秒", basis="R1 の測定値と事前試作の比。並行 4 は工程 A0 で確定"),
    dict(target="MM の参照の ( a )", point="複合の前", prediction="6 実行の過半が不適合", basis="R1 の工程 A2: 更新数 7,550 と 10,700 の両方で部分的な適合 ( 1 シード )"),
    dict(target="MM の参照の停止点の残余", point="中間の終わりの 2 点", prediction="6 実行の過半で残る",
         basis="R1 の工程 A2: 段の終わりで ( i ) 0.744、( ii ) a_N 0.321 が a_O 0.768 より低い。直前の格子点は ( ii ) が不成立 ( 0.488 対 0.448 ) で、2 点の少なくとも一方で成立 ( 1 シード )"),
    dict(target="MMU の参照の停止点の残余", point="中間の終わりの 2 点", prediction="向きの予測 ( 記録 ): 6 実行の過半で解消する ( 層 N が τ_ref 以上に達する、または中間の段に適合する )。判定力は主張せず、MM どうし 15 組の分布を併記する",
         basis=f"仮説 H1 と述定単位マスクの構造。先行する学習の観測は 0 件で、確度は低い。向きの予測が帰無 ( 解消と残るが同確率 ) でも成り立つ確率は {NULL_MAJORITY:.3f} ( 6 実行のうち 4 実行以上が解消 )"),
    dict(target="MM の全域の ( a )、MMU の G0 と ( a ) と ( b ) と行", point="各点", prediction="予測なし", basis="全域の閾値との差が 0.019 ( 0.922 対 0.9037 )、構造の効果の観測が 0 件"),
]

CONSTANTS = dict(z=MT.Z, floor=MT.FLOOR, t_min=MT.T_MIN, eps=MT.EPS, pairs_min_bases=PR.MIN_BASES, pairs_bases=PR.N_BASES, majority_runs=4, holm_alpha=0.05, holm_family=["参照の層 N の改善", "参照の層 O の悪化"],
                 level_points=["中間の更新 6,400 ( 総更新数 21,500 )", "中間の段の終わり ( 総更新数 22,650 )"], tau_ref_source="R1 の工程 A1 の tau.json ( 参照 0.8716 )")

STRUCTURE = dict(
    components=["述定のマスク ( 文法の層と層 A は同じ述定の先行位置と位置 0 だけを見る )", "Π0 内の因果注意 ( 汎用部と層 B。句点の位置は Π0 の先行位置と自分自身、句点でない位置は自分自身だけ )",
                "交換の損失の公開の面 ( 述定の点の汎用部の鍵、値、c。入れ替える位置と比べる位置 Q は問いの句点だけ )", "答えの読み出し ( 問いの句点 )"],
    delimiter="句点の位置 ( 外から与える bootstrap )", implementation=dict(masks="src/model/predication.py", exchange="src/train/losses.py unit_masks", model="src/model/model.py"),
    n_params=100211, learning_rate=A.ETA)


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=I.ROOT, capture_output=True, text=True).stdout.strip()


def sha_path(p: str) -> str:
    return sha_file(p)


def registration() -> dict:
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    files = {}
    for nm in sorted(os.listdir(A.R1_REC)):
        if nm.startswith(("merge_t_", "candidates_", "tau", "pairs_summary", "timing_")):
            files["r1/" + nm] = sha_path(os.path.join(A.R1_REC, nm))
    for nm in sorted(os.listdir(A.REC)):
        if nm.startswith(("timing_", "ku_a0", "a2_g0")):
            files["r2/" + nm] = sha_path(os.path.join(A.REC, nm))
    old = I.j_load(os.path.join(I.ROOT, "records", "s1-position-removal", "prereg", "evalsets.json"))
    cur = CPR.evalset_manifest()
    inherited = {k: dict(sha256=cur[k]["sha256"], baseline_sha256=old[k]["sha256"], equal=bool(cur[k]["sha256"] == old[k]["sha256"])) for k in old if k in cur}
    reg = dict(spec=SPEC, implementation_commit=git_head(), U_stage=A.U_STAGE, U_m=A.U_M, eta=A.ETA, grammar_updates=R.GRAMMAR_UPDATES,
               seeds=dict(calibration=dict(gen=100, train=100), main=dict(gen=[20, 21, 22], train=[0, 1])),
               schedules=dict(MM=A.schedule("MM"), MMU=A.schedule("MMU")), save_points=A.save_totals("MM"),
               tau={t: dict(tau=tau[t]["tau"], a_min=tau[t]["a_min"], width=tau[t]["width"]) for t in A.JUDGED}, constants=CONSTANTS, structure=STRUCTURE,
               evalset_identifiers=dict(inherited=inherited, all=cur), pairs=I.j_load(os.path.join(A.R1_REC, "pairs_summary.json")), files=files, predictions=PREDICTIONS,
               selection_table=[dict(row=str(r), next=LV.ROWS_R2[r]) for r in LV.ORDER],
               level_rule=dict(i="段の終わりの訓練の標本の正答率が τ_ref 未満", ii="2 点の少なくとも一方で Sm の層 N の正答率 a_N が τ_ref 未満かつ層 O ( 後と先の小さい方 ) より低い",
                               aggregation="残る 4 実行以上で残る、解消 4 実行以上で解消、他は揺らぎ", kinds=LV.KIND_NAME),
               timing={a: I.j_load(os.path.join(A.REC, f"timing_{a}.json")) for a in A.ARMS if os.path.exists(os.path.join(A.REC, f"timing_{a}.json"))},
               ku_a0=I.j_load(os.path.join(A.REC, "ku_a0.json")))
    reg["final_glue_sha256_at_registration"] = dict(path="src/r2/final.py", sha256=sha_path(os.path.join(I.ROOT, "src", "r2", "final.py")),
                                                    note="集計の接続コード。判定規則は level.py と r1 の各モジュールが持つ")
    g0 = os.path.join(A.REC, "a2_g0.json")
    if os.path.exists(g0):
        reg["a2_g0"] = I.j_load(g0)
    return reg


def seal_registration() -> dict:
    from ..run import seal as SL
    bound = {"registration": os.path.join(A.REC, "registration.json")}
    for nm, p in dict(predication="src/model/predication.py", model="src/model/model.py", layers="src/model/layers.py", losses="src/train/losses.py", level="src/r2/level.py", run="src/r2/run.py", lossbd="src/r2/lossbd.py", arms="src/r2/arms.py",
                      ku="src/r2/ku.py", match="src/r1/match.py", residual="src/r1/residual.py", cands="src/r1/cands.py", pairs="src/r1/pairs.py",
                      train_run="src/curriculum/run.py", learn="src/curriculum/learn.py", sampler="src/curriculum/sampler.py", evalsets="src/curriculum/evalsets.py").items():
        bound[nm] = os.path.join(I.ROOT, p)
    return SL.seal(dict(predictions=PREDICTIONS), os.path.join(A.REC, "seal"), bound, meta=dict(series="microworld-structure-series", step="工程 B ( R2 )", registration_commit=git_head()))


def main(cmd: str) -> None:
    os.makedirs(A.REC, exist_ok=True)
    if cmd == "reg":
        I.j_save(os.path.join(A.REC, "registration.json"), registration())
    elif cmd == "seal":
        seal_registration()


if __name__ == "__main__":
    main(sys.argv[1])
