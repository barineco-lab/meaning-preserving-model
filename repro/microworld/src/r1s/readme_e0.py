"""関門 G1 が未達で停止した時の記録 ( records/r1s-intermediate-split/README.md )。結論と検査の欄は report の関数が記録の値から生成する。"""
from __future__ import annotations

import os
import sys

from ..run import ident as I
from . import arms as A
from . import report as RP


def block(lines: list[str]) -> list[str]:
    return ["```text"] + lines + ["```", ""]


def bullets(lines: list[str]) -> list[str]:
    return [f"- {x}" for x in lines] + [""]


def build() -> str:
    a2 = I.j_load(os.path.join(A.REC, "a2_g1.json"))
    kb = I.j_load(os.path.join(A.REC, "kb_a0.json"))
    reuse = I.j_load(os.path.join(A.REC, "reuse_checks.json"))
    tm = I.j_load(os.path.join(A.REC, "timing_MMS.json"))
    ar = {t: I.j_load(os.path.join(A.REC, f"arithmetic_{t}.json")) for t in A.JUDGED}
    L = ["# 段 R1s の記録 ( 中間の段の前半を結び付け段に置き換える。関門 G1 で停止 )", ""]
    L += ["この記録は、算術、時間、関門の値と、分岐 E0 の停止です。結論と検査の欄は、記録の値から生成した文です。", ""]
    L += ["## 結論", ""] + block([f"{i + 1}. {x}" for i, x in enumerate(RP.conclusions_e0(a2, reuse))])
    L += ["## 検査", ""] + block([f"{c['name']}: {c['state']} ( {c['detail']} )" for c in RP.checks_e0(kb, reuse, a2)])
    rows = ["工程 A0 ( 学習なし )"]
    for t in A.JUDGED:
        o = [x for x in ar[t]["options"] if x["label"] == ar[t]["selected"]["label"]][0]
        rows.append(f"  {'全域' if t == 'zen' else '参照'}  選択 {ar[t]['selected']['label']}。整合規則 {o['n_rules_by_seed']} 件 ( 標本のシード 130、150、170 )。Sm の範囲の部分の不一致の最大 {max(tr['Sm_bind']['mismatch_max'] for tr in o['trials']):.4f}。C の不一致の最小 {min(tr['C']['mismatch_min'] for tr in o['trials']):.3f}")
    z1 = [o for o in ar["zen"]["options"] if o["label"] == "別の出来事 1 件"][0]
    rows.append(f"  全域の別の出来事 1 件: Sm の範囲の部分の不一致の最大 {max(tr['Sm_bind']['mismatch_max'] for tr in z1['trials']):.4f} ( 条件 ( a1 ) の 0.01 を越える )")
    rows.append(f"  1 更新の時間 ( 並行 4 ): 結び付け段 {tm['t_bind']:.4f} 秒、中間の段 {tm['t_mid']:.4f} 秒 ( 比 {tm['t_bind'] / tm['t_mid']:.2f} )。1 実行の見積り {tm['T_run']:.0f} 秒、上界 {tm['T_run_upper_tB_eq_tM']:.0f} 秒 ( 上限 {tm['bound']:.0f} 秒 )")
    rows.append("工程 A2 ( 関門 G1。校正のシード )")
    for k, v in sorted(a2["MMS"]["bind_curve"].items(), key=lambda kv: int(kv[0])):
        mk = a2["MMS"]["bind_curve_ref_marked"][k]
        rows.append(f"  総更新数 {int(k):>6}  結び付け段の訓練の標本の正答率  参照 {v['ref']:.3f} ( 標識あり {mk['acc_marked']:.3f}、なし {mk['acc_unmarked']:.3f} )  全域 {v['zen']:.3f}")
    L += ["## 工程と値", ""] + block(rows)
    sb_ref = max(tr["Sb"]["mismatch_max"] for o in ar["ref"]["options"] for tr in o["trials"])
    tj = I.j_load(os.path.join(A.REC, "tests.json"))
    L += ["## 単体試験", ""] + block([f"全単体試験を最後まで実行: 成立 {tj['passed']} 件、失敗 {tj['failed']} 件、警告 {tj['warnings']} 件 ( {tj['note']} )"])
    L += ["## 限界と記録", ""] + bullets([
        "関門 G1 の判定は校正のシード 1 実行の値です。主の 6 実行は走らせていません",
        "工程 A2 の MMS は、分割点の判定で打ち切りました。分割点より後 ( 中間の後半 ) の値は未測定です",
        "MM の再利用の条件 R-c は、校正のシードの 1 対だけを確かめました。残りの 6 対は MMS の主の実行が要ります ( 未測定 )",
        "工程 B ( 登録と封印 ) は始めていません。封印の module の範囲 ( register の bound_files ) は、実装済みで未適用です",
        "全域の別の出来事の数の選択 ( 2 件 ) は、条件 ( a1 ) の 0.01 と、1 件の不一致の最大との差 0.0001 に依存します",
        f"参照の整合規則と Sb の不一致の最大は、記録で {sb_ref:.4f} です ( 判定には使いません )",
        "検査 KB5 の成分の定義の表記と、KB6 の封印の module の覆いは、主の観測と封印の時点の検査で、この記録では未実施です",
    ])
    L += ["## 再現の手順", ""] + block([
        "算術          python -m src.r1s.arith ref、python -m src.r1s.arith zen",
        "候補と t      python -m src.r1s.prep ref、python -m src.r1s.prep zen",
        "時間          python -m src.r1s.timing measure",
        "関門 G1       python -m src.r1s.launch A2,C0P、python -m src.r1s.a2",
        "検査          python -m src.r1s.synth <作業の場所>、python -m src.r1s.final <作業の場所> <記録の場所>、python -m src.r1s.kb <合成の記録>",
        "再利用の条件  python -m src.r1s.final の reuse_checks ( records の reuse_checks.json )",
        "記録          python -m src.r1s.readme_e0",
    ])
    return "\n".join(L)


if __name__ == "__main__":
    with open(os.path.join(A.REC, "README.md"), "w") as f:
        f.write(build())
