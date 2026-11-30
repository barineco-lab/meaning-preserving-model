"""records/r1s-intermediate-split/README.md を、記録の JSON から作る。結論と検査の欄は report の関数が生成する。"""
from __future__ import annotations

import os
import sys

from ..run import ident as I
from . import arms as A
from . import report as RP

NAME = dict(zen="全域", ref="参照")
MID_PRE, MID_END, SPLIT = RP.MID_PRE, RP.MID_END, RP.SPLIT


def block(lines: list[str]) -> list[str]:
    return ["```text"] + lines + ["```", ""]


def bullets(lines: list[str]) -> list[str]:
    return [f"- {x}" for x in lines] + [""]


def build(rec_dir: str = A.REC) -> str:
    d = I.j_load(os.path.join(rec_dir, "residual.json"))
    kb = I.j_load(os.path.join(rec_dir, "kb_a0.json"))
    g1 = I.j_load(os.path.join(rec_dir, "a2_g1.json"))
    d["g1"] = g1["g1"]
    reg = I.j_load(os.path.join(rec_dir, "registration.json"))
    tm = I.j_load(os.path.join(rec_dir, "timing_MMS.json"))
    ar = {t: I.j_load(os.path.join(rec_dir, f"arithmetic_{t}.json")) for t in A.JUDGED}
    s = RP.summary(d)
    L: list[str] = ["# 段 R1s の観測の記録 ( 中間の段の前半を結び付け段に置き換える )", ""]
    L += ["結び付け段の工程 A0 から工程 D までの値、分岐、次の作業の記録です。結論と検査の欄の文は、記録の JSON の値から生成した文です。", ""]
    L += ["## 結論", ""] + bullets(RP.conclusions(d))
    L += ["## 検査", ""] + bullets([f"{c['name']}: {'成立' if c['passed'] else '不成立'} ( {c['detail']} )" for c in RP.checks(d, kb)])
    # 工程
    sel = {t: ar[t]["selected"] for t in A.JUDGED}
    rows = ["工程 A0 ( 学習なし )"]
    for t in A.JUDGED:
        o = [x for x in ar[t]["options"] if x["label"] == sel[t]["label"]][0]
        mm = [tr["Sm_bind"]["mismatch_max"] for tr in o["trials"]]
        cm = [tr["C"]["mismatch_min"] for tr in o["trials"]] + [tr["C"]["mismatch_max"] for tr in o["trials"]]
        rows.append(f"  {NAME[t]}  選択 {sel[t]['label']}。整合規則 {o['n_rules_by_seed']} 件 ( 標本のシード 130、150、170 )。Sm の範囲の部分の不一致の最大 {max(mm):.4f}。C の不一致 {min(cm):.3f} から {max(cm):.3f}")
    z1 = [o for o in ar["zen"]["options"] if o["label"] == "別の出来事 1 件"][0]
    rows.append(f"  全域の別の出来事 1 件は、Sm の範囲の部分の不一致の最大が {max(tr['Sm_bind']['mismatch_max'] for tr in z1['trials']):.4f} で条件 ( a1 ) の 0.01 を越える ( 選択は差 0.0001 に依存 )")
    rows.append(f"  1 更新の時間 ( 並行 4 )  結び付け段 {tm['t_bind']:.4f} 秒、中間の段 {tm['t_mid']:.4f} 秒 ( 比 {tm['t_bind'] / tm['t_mid']:.2f} )。1 実行の見積り {tm['T_run']:.0f} 秒、上界 {tm['T_run_upper_tB_eq_tM']:.0f} 秒 ( 上限 {tm['bound']:.0f} 秒 )")
    rows.append(f"工程 A2 ( 関門 G1 )  校正のシードの MMS: 分割点の参照の正答率 {g1['g1']['ref_acc']:.3f}、全域 {g1['g1']['zen_acc']:.3f} ( 参照の閾値 {d['tau_ref']:.4f}、全域の閾値 {d['tau']['zen']:.4f} )。A2 の実走 {g1['time_check']['actual_seconds']:.0f} 秒、見積りとの比 {g1['time_check']['ratio']:.3f}")
    ru = d["reuse"]
    rows.append(f"MM の再利用  R-a {ru['R_a']['passed']}、R-b {ru['R_b'].get('passed')} ( {ru['R_b'].get('n_points')} 点、配列 {ru['R_b'].get('n_arrays')} 件 )、R-c {ru['R_c']['passed']} ( {ru['R_c']['n_pairs']} 対 )。判定: {ru['decision']['action']}")
    rows.append(f"  未観測の範囲: {ru['unobserved']}")
    rows.append(f"工程 B  登録の commit {str(d['KB7_commits']['registration_commit'])[:7]}、封印の commit {str(d['KB7_commits']['seal_commit'])[:7]}。工程 C の起動の記録 {len(d['KB7_commits']['launch_log_starts'])} 件")
    L += ["## 工程と値", ""] + block(rows)
    # 水準
    rows = [f"閾値 τ_ref = {d['tau_ref']:.4f}", "実行            ( i ) 訓練  21,500 の a_N / a_O  22,650 の a_N / a_O  ( ii )  判定   B 分割点  a_N3   a_N45"]
    for arm in ("MMS", "MM", "MMU"):
        for k in RP.run_keys(arm):
            r = d["runs"][k]
            p, e = r["layers"]["ref"]["sm"][str(MID_PRE)]["values"], r["layers"]["ref"]["sm"][str(MID_END)]["values"]
            lv = r["level"]
            bsplit = f"{r['split']['bind_acc_ref']:.3f}" if arm == "MMS" else "-"
            rows.append(f"{k:<15} {r['fit']['mid|ref'][str(MID_END)]['acc']:.3f}   {p['a_N']:.2f} / {p['a_O']:.2f}          {e['a_N']:.2f} / {e['a_O']:.2f}          {'成立' if lv['ii'] else '不成立':<4} {'残る' if lv['remains'] else '解消':<4}  {bsplit:<8} {r['events'][str(MID_END)]['N3']['acc']:.2f}   {r['events'][str(MID_END)]['N45']['acc']:.2f}")
    L += ["## 停止点の残余の水準の判定 ( 参照。実行ごと )", ""] + block(rows)
    L += block([f"{arm}: 判断の状態 {d['level_aggregate'][arm]['state']} ( 残る {d['level_aggregate'][arm]['n_remains']}、解消 {d['level_aggregate'][arm]['n_resolved']}。解消の種類 {d['level_aggregate'][arm]['kinds']} )" for arm in ("MMS", "MM", "MMU")])
    # 層の内訳
    rows = ["条件  点      層 N 全体                          出来事 3 件                        出来事 4 件                        出来事 5 件"]
    for arm in ("MMS", "MM", "MMU"):
        for tot, lab in ((MID_PRE, "21,500"), (MID_END, "22,650")):
            cells = []
            for ev in ("N", "N3", "N4", "N5"):
                if ev == "N":
                    st_ = RP.layer_stat(d, arm, tot, "a_N")
                else:
                    st_ = RP.stat([d["runs"][k]["events"][str(tot)][ev]["acc"] for k in RP.run_keys(arm)])
                cells.append(f"{st_['median']:.2f} ( {st_['min']:.2f}、{st_['max']:.2f} )")
            rows.append(f"{arm:<5} {lab:<7} " + "    ".join(f"{c:<28}" for c in cells))
    L += ["## 層 N の正答率 ( Sm。中央値、( 最小、最大 )、6 実行 )", ""] + block(rows)
    rows = ["条件  点      層 N 標識あり   層 N 標識なし   層 O ( 後と先の小さい方 )"]
    for arm in ("MMS", "MM", "MMU"):
        for tot, lab in ((MID_PRE, "21,500"), (MID_END, "22,650")):
            c = [RP.layer_stat(d, arm, tot, k) for k in ("a_N_marked", "a_N_unmarked", "a_O")]
            rows.append(f"{arm:<5} {lab:<7} " + "   ".join(f"{x['median']:.2f} ( {x['min']:.2f}、{x['max']:.2f} )" for x in c))
    L += ["## 標識の内訳と層 O ( Sm。中央値、( 最小、最大 ) )", ""] + block(rows)
    sp = d["runs"][RP.run_keys("MMS")[0]]["split"]
    rows = ["MMS 6 実行  分割点の値                                       中央値   最小    最大"]
    for nm, key in (("参照の訓練の標本の正答率 ( 結び付け段の分布 )", "bind_acc_ref"), ("全域の訓練の標本の正答率 ( 記録 )", "bind_acc_zen"), ("出来事 3 件の層 N の正答率 a_N3_split", "a_N3_split"), ("Sb の正答率 ( 継続領域 )", "Sb_acc")):
        v = RP.stat([d["runs"][k]["split"][key] for k in RP.run_keys("MMS")])
        rows.append(f"{nm:<44} {v['median']:.3f}   {v['min']:.3f}   {v['max']:.3f}")
    L += ["## 分割点の値 ( MMS )", ""] + block(rows)
    # 対の差
    rows = ["対 ( 生成、学習 )   層 N: x / y  分類   統計      層 O: x / y  分類   統計"]
    for r in d["pair_differences"]:
        n, o = r["Sm"]["N"], r["Sm"]["O"]
        rows.append(f"( {r['gen']}、{r['train_seed']} )          {n['x']:>3} / {n['y']:<3}   {n['cls']:<5} {n['stat']:+6.2f}   {o['x']:>3} / {o['y']:<3}   {o['cls']:<5} {o['stat']:+6.2f}")
    cal = d["calibration"]["Sm"]
    rows.append("")
    for ln in ("N", "O"):
        c = cal[ln]
        rows.append(f"MM どうし 15 組 ( 層 {ln} )  有意 {c['n_significant']} ( 改善 {c['n_improve']}、悪化 {c['n_worsen']} )、変化 0 が {c['n_zero']}。統計の最小 {c['stat_min']:+.2f}、最大 {c['stat_max']:+.2f}")
    L += ["## 対の差の分類と較正 ( 記録。MMS と MM の同じ ( 生成、学習 )、複合の前の点の Sm )", ""] + block(rows)
    eff = d["effects"]["components"]
    names = dict(mid_fit_a="中間の段の適合 ( a )", complex_fit_b="複合の段の適合 ( b )", keep_Sb="単文の解の保持 ( c。評価の部分 Sb )", after_C_row5="複合の後の C ( 行 5 )")
    rows = ["判断  成分                                    MMS だけ真  MM だけ真  p ( MMS の向き )"]
    for task in A.JUDGED:
        for k, v in eff[task].items():
            if k in names:
                rows.append(f"{NAME[task]}  {names[k]:<34} {v['MMS_true_MM_false']:>3}         {v['MM_true_MMS_false']:>3}        {v['p_plus']:.3f}")
    ref = eff["ref"]
    rows.append(f"参照  結び付け段への適合 ( 分割点 )          {ref['bind_fit']['n_fit']}/{ref['bind_fit']['n_runs']} 実行 ( MMS だけ )")
    rows.append(f"参照  停止点の残余が解消                    {ref['residual_resolved']['MMS_resolved_MM_remains']:>3}         {ref['residual_resolved']['MM_resolved_MMS_remains']:>3}        {ref['residual_resolved']['p_plus']:.3f}")
    L += ["## 構造の効果ではなく、結び付け段の効果の成分 ( 記録。6 対の向きの数と片側の符号検定 )", ""] + block(rows)
    hm = d["effects"]["main_family"]["holm"]
    L += [f"主の族 ( Holm の手順、有意水準 0.05 ) は、参照の層 N の改善と層 O の悪化の 2 検定です ( p {hm['layer_N_improvement']['p']:.3f} と {hm['layer_O_worsening']['p']:.3f} )。", ""]
    # 照合
    rows = ["判断  条件  部分  点          結果の数"]
    for task in A.JUDGED:
        for arm in ("MMS", "MM", "MMU"):
            for part in ("Sb", "Sm", "C"):
                for kind, lab in (("pre_complex", "複合の前"), ("complex_end", "複合の終わり")):
                    cnt: dict = {}
                    for k in RP.run_keys(arm):
                        res = d["runs"][k]["points"][kind]["tasks"][task][part]["result"]
                        cnt[res] = cnt.get(res, 0) + 1
                    rows.append(f"{NAME[task]}  {arm:<4}  {part:<3}   {lab:<8}  " + "、".join(f"{a} {b}" for a, b in sorted(cnt.items(), key=lambda kv: -kv[1])))
    L += ["## 照合の結果 ( R1 の手続き。登録の候補。6 実行の結果の数 )", ""] + block(rows)
    rows = ["判断  部分  分割点 ( 18,875 ) の結果の数 ( 登録の候補 )"]
    for task in A.JUDGED:
        for part in ("in", "out", "Sb", "Sm", "Sm3", "C"):
            cnt = {}
            for k in RP.run_keys("MMS"):
                res = d["runs"][k]["split"]["matching"][task][part]["result"]
                cnt[res] = cnt.get(res, 0) + 1
            rows.append(f"{NAME[task]}  {part:<4}  " + "、".join(f"{a} {b}" for a, b in sorted(cnt.items(), key=lambda kv: -kv[1])))
    L += ["## 分割点の照合 ( MMS )", ""] + block(rows)
    rows = ["条件  判断  行ごとの実行数 ( 行 1 から 6 )   判断の行"]
    for arm in ("MMS", "MM", "MMU"):
        for task in A.JUDGED:
            s_ = d["states"][arm][task]
            rows.append(f"{arm:<5} {NAME[task]}  " + "、".join(f"{k}:{v}" for k, v in s_["counts"].items() if v) + f"      行 {s_['row']}")
    L += ["## 選択表の入力 ( 判断ごとの行 )", ""] + block(rows)
    pr = [f"{p['target']}: 予測 {p['prediction']}" for p in reg["predictions"]]
    L += ["## 予測 ( 登録の値 )", ""] + bullets(pr)
    L += ["## 限界", ""] + bullets([
        "本実験のシードは 3 生成 × 2 学習の 6 対で、層 N の正答率は 1 実行の中でも点ごとに大きく動きます",
        "結論は、構造が無い主モデルで、総更新数と手続きを MM と揃え、中間の段の前半の分布だけを変えた時の、参照の停止点の残余の水準の観測です",
        "手続き由来の仮説 ( 最適化器の状態、学習率 0.002 の定数、損失の希釈 ) は、MM と MMS に共通で、未分離のまま残ります",
        "MM は R2 の記録の再利用です。複合の段 ( 22,650 以降 ) の経路は、新しい実装の MM の観測の外にあります",
        "全域の探索の記録は、検定の多重性の補正の外です。排他は問いごとの答えの保存に限ります",
    ])
    L += ["## 再現の手順", ""] + block([
        "算術          python -m src.r1s.arith ref、python -m src.r1s.arith zen",
        "候補と t      python -m src.r1s.prep ref、python -m src.r1s.prep zen",
        "時間          python -m src.r1s.timing measure",
        "検査          python -m src.r1s.kb <合成の入力の記録>",
        "関門 G1       python -m src.r1s.launch A2,C0P、python -m src.r1s.a2",
        "登録と封印    python -m src.r1s.register reg、python -m src.r1s.register seal ( 間に commit )",
        "主の観測      python -m src.r1s.launch C",
        "残余と記録    python -m src.r1s.final、python -m src.r1s.readme",
    ])
    return "\n".join(L)


if __name__ == "__main__":
    rec_dir = sys.argv[1] if len(sys.argv) > 1 else A.REC
    with open(os.path.join(rec_dir, "README.md"), "w") as f:
        f.write(build(rec_dir))
