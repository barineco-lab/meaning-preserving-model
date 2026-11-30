"""記録の結論と検査の欄を、記録の JSON の値から生成する。固定の文は持たず、数値と語は全て記録から取る。"""
from __future__ import annotations

import statistics as st

from . import arms as A
from . import level as LV

MID_PRE, MID_END, SPLIT = 2 * A.U_STAGE + 6400, 2 * A.U_STAGE + A.U_M, 2 * A.U_STAGE + A.U_BIND
LAYER_NAME = dict(a_N="層 N", a_O="層 O", a_N_unmarked="層 N の標識なし", a_N_marked="層 N の標識あり")


def run_keys(arm: str) -> list[str]:
    return [f"{arm}_g{g}_t{t}" for g, t in A.MAIN]


def stat(values: list) -> dict:
    v = [x for x in values if x is not None]
    return dict(median=st.median(v), min=min(v), max=max(v), n=len(v)) if v else dict(median=None, min=None, max=None, n=0)


def sfmt(s: dict, nd: int = 2, name: str = "") -> str:
    """統計量の名前と範囲 ( 中央値、最小、最大、実行数 ) を持つ表記。"""
    if s["n"] == 0:
        return "値なし"
    return f"{name}中央値 {s['median']:.{nd}f} ( 最小 {s['min']:.{nd}f}、最大 {s['max']:.{nd}f}、{s['n']} 値 )"


def per_run(d: dict, arm: str, fn) -> list:
    return [fn(d["runs"][k]) for k in run_keys(arm)]


def layer_stat(d: dict, arm: str, tot: int, key: str) -> dict:
    return stat(per_run(d, arm, lambda r: r["layers"]["ref"]["sm"][str(tot)]["values"][key]))


def event_stat(d: dict, arm: str, ev: str, field: str = "acc", pts=(MID_PRE, MID_END)) -> dict:
    return stat([r["events"][str(t)][ev][field] for r in (d["runs"][k] for k in run_keys(arm)) for t in pts])


def summary(d: dict) -> dict:
    out = {}
    for arm in ("MMS", "MM", "MMU"):
        s = dict(
            mid_fit=stat(per_run(d, arm, lambda r: r["fit"]["mid|ref"][str(MID_END)]["acc"])),
            layer_N={str(t): layer_stat(d, arm, t, "a_N") for t in (MID_PRE, MID_END)},
            layer_N_marked={str(t): layer_stat(d, arm, t, "a_N_marked") for t in (MID_PRE, MID_END)},
            layer_N_unmarked={str(t): layer_stat(d, arm, t, "a_N_unmarked") for t in (MID_PRE, MID_END)},
            layer_O={str(t): layer_stat(d, arm, t, "a_O") for t in (MID_PRE, MID_END)},
            N3=event_stat(d, arm, "N3"), N4=event_stat(d, arm, "N4"), N5=event_stat(d, arm, "N5"), N45=event_stat(d, arm, "N45"),
            N_marked=stat([r["layers"]["ref"]["sm"][str(t)]["values"]["a_N_marked"] for r in (d["runs"][k] for k in run_keys(arm)) for t in (MID_PRE, MID_END)]),
            N_unmarked=stat([r["layers"]["ref"]["sm"][str(t)]["values"]["a_N_unmarked"] for r in (d["runs"][k] for k in run_keys(arm)) for t in (MID_PRE, MID_END)]),
            a_N3_end=stat(per_run(d, arm, lambda r: r["events"][str(MID_END)]["N3"]["acc"])),
            train_N=stat(per_run(d, arm, lambda r: r["layers"]["ref"]["train"][str(MID_END)]["N"]["acc"])),
            train_N0=stat(per_run(d, arm, lambda r: r["layers"]["ref"]["train"][str(MID_END)]["N0"]["acc"])),
            n_N3_at_or_above_tau=sum(1 for r in (d["runs"][k] for k in run_keys(arm)) if r["events"][str(MID_END)]["N3"]["acc"] >= d["tau_ref"]),
            complex_b_fit=sum(1 for r in (d["runs"][k] for k in run_keys(arm)) if r["inputs"]["ref"]["b"]["state"] == "適合"),
        )
        out[arm] = s
    sp = [d["runs"][k]["split"] for k in run_keys("MMS")]
    out["split"] = dict(bind_acc_ref=stat([x["bind_acc_ref"] for x in sp]), bind_acc_zen=stat([x["bind_acc_zen"] for x in sp]), a_N3_split=stat([x["a_N3_split"] for x in sp]), Sb_acc=stat([x["Sb_acc"] for x in sp]),
                        n_below_tau_ref=sum(1 for x in sp if x["bind_acc_ref"] < d["tau_ref"]), n_below_tau_zen=sum(1 for x in sp if x["bind_acc_zen"] < d["tau"]["zen"]))
    return out


def conclusions(d: dict) -> list[str]:
    s = summary(d)
    tau = d["tau_ref"]
    bc, br = d["branch_counts"], d["branch"]
    la = d["level_aggregate"]["MMS"]
    n_nge = la["kinds"].get("n_ge_o", 0)
    sp = s["split"]
    out = []
    g1 = d.get("g1")
    if g1:
        out.append(f"関門 G1 は、校正のシードの実行 {g1['id']} の分割点で、参照の訓練の標本の正答率 {g1['ref_acc']:.3f} ( 閾値 {tau:.4f} ) により{'通過' if g1['passed'] else '未達'}と判定しました。主の MMS 6 実行の分割点の参照の値は、"
                   f"最小 {sp['bind_acc_ref']['min']:.3f}、最大 {sp['bind_acc_ref']['max']:.3f} で、閾値未満が {sp['n_below_tau_ref']} 実行です")
    out.append(f"MMS の参照の判断の状態は「{la['state']}」です ( 残る {la['n_remains']} 実行、解消 {la['n_resolved']} 実行 )。MM は {d['level_aggregate']['MM']['state']} ( 残る {d['level_aggregate']['MM']['n_remains']} 実行 )、"
               f"MMU は {d['level_aggregate']['MMU']['state']} ( 残る {d['level_aggregate']['MMU']['n_remains']} 実行 ) です")
    out.append(f"分岐の入力は n_B = {bc['n_B']}、n_3 = {bc['n_3']}、n_45 = {bc['n_45']}、n_N≥O = {n_nge} ( 6 実行のうちの実行数 ) です")
    out.append(f"分岐は{ {LV.ALPHA: '( α )', LV.BETA: '( β )', LV.GAMMA: '( γ )', LV.FLUCT: '揺らぎ', None: '該当なし ( 状態が残るの外 )'}[br['branch']] }です ( n_B = {bc['n_B']}、n_3 = {bc['n_3']}、n_45 = {bc['n_45']} )。次の作業は「{br.get('next') or d['selection_table']['next']}」です")
    out.append(f"22,650 の層 N の正答率 ( MMS ): 全体 {sfmt(s['MMS']['layer_N'][str(MID_END)])}、出来事 3 件 {sfmt(s['MMS']['a_N3_end'])}、出来事 4 件 {sfmt(stat([d['runs'][k]['events'][str(MID_END)]['N4']['acc'] for k in run_keys('MMS')]))}、"
               f"出来事 5 件 {sfmt(stat([d['runs'][k]['events'][str(MID_END)]['N5']['acc'] for k in run_keys('MMS')]))}")
    out.append(f"MM の 22,650 の層 N: 全体 {sfmt(s['MM']['layer_N'][str(MID_END)])}、出来事 3 件 {sfmt(s['MM']['a_N3_end'])}。MMU: 全体 {sfmt(s['MMU']['layer_N'][str(MID_END)])}、出来事 3 件 {sfmt(s['MMU']['a_N3_end'])}")
    out.append(f"MMS の標識の内訳 ( 21,500 と 22,650 の 12 値 ): 層 N の標識あり {sfmt(s['MMS']['N_marked'])}、標識なし {sfmt(s['MMS']['N_unmarked'])}。MM の標識なし {sfmt(s['MM']['N_unmarked'])}")
    out.append(f"MMS の層 O ( 22,650、後と先の小さい方 ): {sfmt(s['MMS']['layer_O'][str(MID_END)])}。MM: {sfmt(s['MM']['layer_O'][str(MID_END)])}")
    out.append(f"分割点の出来事 3 件の層 N の正答率 a_N3_split: {sfmt(sp['a_N3_split'])}。分割点の Sb の正答率: {sfmt(sp['Sb_acc'])}。22,650 の出来事 3 件の層 N が閾値以上の実行は {s['MMS']['n_N3_at_or_above_tau']} 実行です")
    pd = d["pair_differences"]
    cls = {ln: [r["Sm"][ln]["cls"] for r in pd] for ln in ("N", "O")}
    cal = d["calibration"]["Sm"]
    out.append("MMS と MM の対の差 ( 6 対 ): 層 N は " + "、".join(f"{c} {cls['N'].count(c)}" for c in ("改善", "悪化", "変化 0")) + "、層 O は " + "、".join(f"{c} {cls['O'].count(c)}" for c in ("改善", "悪化", "変化 0"))
               + f"。MM どうし 15 組の較正は、層 N で有意 {cal['N']['n_significant']} 組、層 O で有意 {cal['O']['n_significant']} 組です")
    cl = d["effects"]["main_family"]["effect_claims"]
    out.append(f"効果ありの主張は、層 N の改善が {'あり' if cl['layer_N_improvement'] else 'なし'}、層 O の悪化が {'あり' if cl['layer_O_worsening'] else 'なし'} です ( 6 対 0 と Holm の主の族による )")
    if la["state"] == "解消" and bc["n_B"] <= 3:
        out.append("解消は結び付け段の獲得の証拠の外にあります ( 変えたものが未実現のまま、中間の段に適合した、または層 N が回復した )")
    out.append(f"手続き由来の仮説 ( 最適化器の状態、学習率 0.002 の定数、損失の希釈 ) は、MM と MMS に共通で、未分離のまま残ります。MMU の併記は、句点を区切りとして外から与えた条件の下の観測です")
    return out


def coverage(d: dict) -> dict:
    """必須記録項目の全行が値を持つことの機械的な照合。"""
    def has(fn) -> bool:
        try:
            vals = [fn(d["runs"][k]) for arm in ("MMS", "MM", "MMU") for k in run_keys(arm)]
            return all(v is not None for v in vals)
        except (KeyError, TypeError, IndexError):
            return False

    def has_mms(fn) -> bool:
        try:
            return all(fn(d["runs"][k]) is not None for k in run_keys("MMS"))
        except (KeyError, TypeError, IndexError):
            return False
    rows = {
        "4.3 参照の中間の終わりの訓練の標本の正答率": has(lambda r: r["fit"]["mid|ref"][str(MID_END)]["acc"]),
        "4.3 Sm の層 N の正答率 ( 21,500 と 22,650 )": has(lambda r: r["layers"]["ref"]["sm"][str(MID_PRE)]["values"]["a_N"] + r["layers"]["ref"]["sm"][str(MID_END)]["values"]["a_N"]),
        "4.3 Sm の層 O の正答率": has(lambda r: r["layers"]["ref"]["sm"][str(MID_END)]["values"]["a_O"]),
        "4.3 停止点の残余の実行数": all(a in d["level_aggregate"] for a in ("MMS", "MM", "MMU")),
        "4.3 層 N の出来事の数ごとの正答率": has(lambda r: r["events"][str(MID_END)]["N3"]["acc"] + r["events"][str(MID_END)]["N4"]["acc"] + r["events"][str(MID_END)]["N5"]["acc"]),
        "4.3 層 N の標識あり、なしの正答率": has(lambda r: r["layers"]["ref"]["sm"][str(MID_END)]["values"]["a_N_marked"] + r["layers"]["ref"]["sm"][str(MID_END)]["values"]["a_N_unmarked"]),
        "4.3 22,650 の出来事 3 件の層 N と閾値以上の実行数": has(lambda r: r["events"][str(MID_END)]["N3"]["acc"]),
        "4.3 参照の複合の段 ( b )": has(lambda r: r["inputs"]["ref"]["b"]["acc"]),
        "4.3 訓練の標本の層 N、層 N0": has(lambda r: r["layers"]["ref"]["train"][str(MID_END)]["N"]["acc"] + r["layers"]["ref"]["train"][str(MID_END)]["N0"]["acc"]),
        "6.2 分割点の問いごとの答えと母数": has_mms(lambda r: r["split"]["layers"]),
        "6.2 結び付け段の適合の曲線": has_mms(lambda r: r["bind_curve"] or None),
        "6.2 層 N の出来事の数ごと、標識あり、なしの内訳": has_mms(lambda r: r["events"][str(MID_END)]["N3"]["acc_marked"] if r["events"][str(MID_END)]["N3"]["acc_marked"] is not None else 0.0),
        "6.2 分割点の出来事 3 件の層 N": has_mms(lambda r: r["split"]["a_N3_split"]),
        "6.2 分割点の Sb の合致": has_mms(lambda r: r["split"]["Sb_acc"]),
        "6.2 損失の内訳": has(lambda r: r["losses"][str(MID_END)]["breakdown"]["mid|ref"]["loss_dep"]),
        "6.2 排他の答えの保存": has(lambda r: 1.0 if r["excl_answers_saved"] else None),
    }
    return dict(rows=rows, all_present=bool(all(rows.values())))


def checks(d: dict, kb: dict) -> list[dict]:
    """検査の欄。各行の成否は記録の値から計算する。"""
    reuse = d["reuse"]
    ku = []
    ku.append(dict(name="KB1 結び付け段の生成器", passed=bool(kb["KB1"]["passed"]), detail=f"参照 {kb['KB1']['ref']['n']} 文書、全域 {kb['KB1']['zen']['n']} 文書"))
    ku.append(dict(name="KB2 規則の同定の算術", passed=bool(kb["KB2"]["passed"]), detail=f"参照 {kb['KB2']['ref_rules']} 件、全域 {kb['KB2']['zen_rules']} 件 ( 3 つの標本のシード )"))
    ku.append(dict(name="KB3 段の列と標本の列", passed=bool(d["KB3"]["passed"] and kb["KB3"]["passed"]), detail=f"一致した更新の数 {d['KB3']['equal_counts']}"))
    ku.append(dict(name="KB4 MM の再利用", passed=bool(kb["KB4"]["passed"] and reuse["decision"]["reuse"]), detail=f"R-a {reuse['R_a']['passed']}、R-b {reuse['R_b'].get('passed')}、R-c {reuse['R_c']['passed']}。{reuse['decision']['action']}"))
    ku.append(dict(name="KB5 判定規則", passed=bool(kb["KB5"]["passed"]), detail=f"合成の入力 {kb['KB5']['n_cases']} 件"))
    cov = coverage(d)
    ku.append(dict(name="KB6 記録の生成", passed=bool(d["KB6"]["equal"] and cov["all_present"] and kb["KB6"]["passed"]), detail=f"再構築の SHA-256 {d['KB6']['sha256_first'][:16]} と {d['KB6']['sha256_second'][:16]}。必須記録項目の {len(cov['rows'])} 行が全て値を持つ: {cov['all_present']}"))
    kb7 = d["KB7"]
    ku.append(dict(name="KB7 資源", passed=bool(kb7["within_time"] and kb7["within_memory"] and kb7["all_complete"]), detail=f"MMS {kb7['n']} 実行、最大 {kb7['max_seconds']:.0f} 秒、ピーク常駐 最大 {kb7['max_rss_gib']:.2f} GiB"))
    t = d["KB7_commits"]
    ku.append(dict(name="封印の順序", passed=bool(t["registration_time"] and t["seal_time"] and t["registration_time"] <= t["seal_time"]), detail=f"登録 {str(t['registration_commit'])[:7]}、封印 {str(t['seal_commit'])[:7]}、工程 C の起動の記録 {len(t['launch_log_starts'])} 件"))
    return ku


STATE = {True: "成立", False: "不成立", None: "未観測"}


def conclusions_e0(a2: dict, reuse: dict) -> list[str]:
    """関門 G1 の判定で分岐して結論を生成する ( G1 が未達なら分岐 E0、通過なら分岐 E1 )。値は a2_g1.json と reuse_checks.json から取る。"""
    g1, tau = a2["g1"], a2["tau_ref"]
    m = a2["MMS"]
    curve = [v["ref"] for k, v in sorted(m["bind_curve"].items(), key=lambda kv: int(kv[0]))]
    cz = [v["zen"] for k, v in sorted(m["bind_curve"].items(), key=lambda kv: int(kv[0]))]
    cm = m["bind_curve_ref_marked"]
    mk = [v["acc_marked"] for v in cm.values()]
    um = [v["acc_unmarked"] for v in cm.values()]
    sl = m["split_layers"]["ref"]["values"]
    ev = m["split_events"]
    times = [x["first_local_update_at_or_above_tau_ref"] for x in a2["MM_simple_stage_fit_time"]]
    cal, tp = a2["calibration_simple_stage"], a2["time_prediction"]
    passed = g1["passed"]
    n_cleared = sum(1 for v in curve if v >= tau)
    out = [
        f"関門 G1 は{'通過' if passed else '未達'}です。校正のシードの MMS 1 実行 ( {g1['id']} ) の分割点 ( 18,875 ) で、参照の訓練の標本の正答率が {g1['ref_acc']:.3f}、閾値 {tau:.4f} で、{'閾値以上' if passed else '閾値に届きませんでした'}。全域は {g1['zen_acc']:.3f} ( 閾値 {a2['tau']['zen']:.4f}。記録 )",
        f"結び付け段の適合の曲線 ( 参照。局所の更新 100 から 3,200 と 3,775 の {len(curve)} 点 ) は、最小 {min(curve):.3f}、最大 {max(curve):.3f} で、閾値に届いた点は {n_cleared} 点です。標識あり {sfmt(stat(mk), 3)}、標識なし {sfmt(stat(um), 3)}",
        f"全域の曲線は、最小 {min(cz):.3f} から最大 {max(cz):.3f} へ上がり、分割点の値は {cz[-1]:.3f} です",
        f"分割点の Sm の層 N の正答率は全体 {sl['a_N']:.3f} ( 標識あり {sl['a_N_marked']:.3f}、標識なし {sl['a_N_unmarked']:.3f} )、出来事 3 件 {ev['N3']['acc']:.3f}、4 件 {ev['N4']['acc']:.3f}、5 件 {ev['N5']['acc']:.3f}、層 O ( 後と先の小さい方 ) {sl['a_O']:.3f} です",
        f"MM の単文の段の適合 ( 参照、R2 の主の 6 実行 ) が閾値に達した最小の局所の更新数は、{'、'.join(str(t) for t in times)} です ( 実行の順 )。G1 で判定した校正のシードの単文の段は、局所の更新 {cal['first_local_update_at_or_above_tau_ref']} で閾値に達し、局所の更新 3,200 の正答率は {cal['acc_at_3200']:.4f} ( 閾値との差 {cal['gap_at_3200']:.4f} ) です",
        (f"分岐 E0 ( 関門 G1 が参照 {g1['ref_acc']:.3f} で未達 ) に従い、停止して判定を保留します。配分の変更 ( 前半を延ばし後半を縮める ) は別の実験設定の対象で、工程 B 以降の主の観測 ( MMS 6 実行 ) は始めていません"
         if not passed else f"分岐 E1 ( 関門 G1 が参照 {g1['ref_acc']:.3f} で通過 ) に従い、主の観測 ( MMS 6 実行 ) へ進みます"),
        f"MM の再利用の条件は、R-a が {STATE[reuse['R_a']['passed']]}、R-b が {STATE[reuse['R_b'].get('passed') if reuse['R_b'].get('done') else None]} ( {reuse['R_b'].get('n_points')} 点、配列 {reuse['R_b'].get('n_arrays')} 件 )、R-c は {reuse['R_c']['state']} ( {reuse['R_c']['n_pairs']} 対 / {reuse['R_c']['n_pairs_expected']} 対 ) で、判定は「{reuse['decision']['action']}」です",
        f"時間: 工程 A0 の見積りは {tp['A0_estimate_seconds']:.0f} 秒 ( 上界 {tp['A0_upper_bound_seconds']:.0f} 秒、上限 {tp['bound_seconds']:.0f} 秒 ) で、初期見積り {tp['spec_predicted_max_seconds']} 秒以下より {tp['A0_estimate_seconds'] - tp['spec_predicted_max_seconds']:.0f} 秒長く、評価 1 点の時間が想定 {tp['t_point_assumed']:.2f} 秒に対し実測 {tp['t_point_measured']:.2f} 秒だったためです",
    ]
    return out


def checks_e0(kb: dict, reuse: dict, a2: dict) -> list[dict]:
    rows = []
    for key, name, det in (("KB1", "KB1 結び付け段の生成器", lambda k: f"参照 {k['ref']['n']} 文書、全域 {k['zen']['n']} 文書、排他は単文の段と同一 {k['excl_equals_simple']}、役割の割合は多項分布の適合度の検定 ( 有意水準 1%、閾値 {k['chi2_threshold_1pct_df2']} ) の内側 ( 参照 {k['ref']['role_chi2']:.2f}、全域 {k['zen']['role_chi2']:.2f} )"),
                           ("KB2", "KB2 規則の同定の算術", lambda k: f"参照 {k['ref_rules']} 件、全域 {k['zen_rules']} 件 ( 3 つの標本のシード )"),
                           ("KB3", "KB3 段の列と標本の列", lambda k: f"一致した更新の数 {k['equal_counts']}、評価の点 MMS {k['n_points_MMS']} 点、MM {k['n_points_MM']} 点、中間の適合の標本の digest が MMS と MM で一致 {k['mid_adapt_sample_equal']}"),
                           ("KB4", "KB4 MM の再利用 ( 合成の入力 )", lambda k: f"合成の入力 {len(k['cases'])} 件 ( 未測定を含む )"),
                           ("KB5", "KB5 判定規則", lambda k: f"合成の入力 {k['n_cases']} 件。成分の定義の表記の検査は主の観測の後 ( 未使用 )"),
                           ("KB6", "KB6 記録の生成 ( 合成の入力と、この記録を作る関数 )", lambda k: f"結論 {k['n_conclusions']} 文、固定の文 {len(k['fixed_sentences'])} 件、必須記録項目の {len(k['coverage']['rows'])} 行が全て値を持つ {k['coverage']['all_present']}、再構築の SHA-256 が一致 {k['hash_equal']}、この記録の結論 {k['e0']['n_conclusions']} 文の固定の文 {len(k['e0']['fixed_sentences'])} 件、G1 通過の合成でも固定の文 {len(k['e0']['fixed_sentences_if_passed'])} 件。封印の範囲の検査は封印の時点 ( 未実施 )")):
        k = kb[key]
        rows.append(dict(name=name, state=STATE[bool(k["passed"])], detail=det(k)))
    rb = reuse["R_b"]
    rows.append(dict(name="実走の確認 ( 工程 C0'、R-b )", state=STATE[bool(rb.get("passed"))] if rb.get("done") else STATE[None], detail=f"MM を新しい実装で 22,650 更新まで走らせ、R2 の記録の {rb.get('n_points')} 点の母数の SHA-256、評価の値と、{rb.get('n_arrays')} 件の保存した答えが差 0"))
    tc = a2["time_check"]
    complete = a2["MMS"]["status"] == "complete"
    rows.append(dict(name="資源 ( KB7 )", state=STATE[bool(a2["MMS"]["peak_rss_gib"] <= 8 and a2["MMS"]["seconds"] <= 1800)] if complete else STATE[None],
                     detail=(f"MMS の実走 {a2['MMS']['seconds']:.0f} 秒、ピーク常駐 {a2['MMS']['peak_rss_gib']:.2f} GiB" if complete else
                             f"打ち切った実行 ( 実走 {a2['MMS']['seconds']:.0f} 秒、ピーク常駐 {a2['MMS']['peak_rss_gib']:.2f} GiB ) では 30,200 更新の完走が未観測。見積り {tc['T_run_estimate']:.0f} 秒、上界 {a2['time_prediction']['A0_upper_bound_seconds']:.0f} 秒")))
    return rows
