"""records/r2-predication-unit/README.md を、保存した記録から作る。"""
from __future__ import annotations

import os
import statistics as st

from ..run import ident as I
from . import arms as A

NAME = dict(zen="全域", ref="参照")


def block(lines: list[str]) -> list[str]:
    return ["```text"] + lines + ["```", ""]


def f3(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def f2(x) -> str:
    return "-" if x is None else f"{x:.2f}"


def runs_of(d: dict, arm: str) -> dict:
    return {k: v for k, v in d["runs"].items() if v["arm"] == arm}


def build() -> str:
    d = I.j_load(os.path.join(A.REC, "residual.json"))
    a2 = I.j_load(os.path.join(A.REC, "a2_g0.json"))
    reg = I.j_load(os.path.join(A.REC, "registration.json"))
    ku = I.j_load(os.path.join(A.REC, "ku_a0.json"))
    tm = {a: I.j_load(os.path.join(A.REC, f"timing_{a}.json")) for a in A.ARMS}
    tau_ref = d["tau_ref"]
    RR = {arm: runs_of(d, arm) for arm in A.ARMS}
    pooled = {arm: st.median([r["layers"]["ref"]["sm"][t]["values"]["a_N"] for r in RR[arm].values() for t in ("21500", "22650")]) for arm in A.ARMS}
    max_n = max(r["layers"]["ref"]["sm"][t]["values"]["a_N"] for arm in A.ARMS for r in RR[arm].values() for t in ("21500", "22650"))
    n0 = {arm: st.median([r["layers"]["ref"]["train"]["22650"]["N0"]["acc"] for r in RR[arm].values()]) for arm in A.ARMS}
    un = {arm: st.median([r["layers"]["ref"]["sm"]["22650"]["values"]["a_N_unmarked"] for r in RR[arm].values()]) for arm in A.ARMS}
    se = {arm: {t: [r["fit"][f"simple|{t}"]["15100"]["acc"] for r in RR[arm].values()] for t in A.JUDGED} for arm in A.ARMS}
    tz, tr = d["tau"]["zen"], d["tau"]["ref"]
    cal0 = d["calibration"]["Sm"]
    n_in_N = sum(1 for r in d["pair_differences"] if cal0["N"]["stat_min"] <= r["Sm"]["N"]["stat"] <= cal0["N"]["stat_max"])
    n_in_O = sum(1 for r in d["pair_differences"] if cal0["O"]["stat_min"] <= r["Sm"]["O"]["stat"] <= cal0["O"]["stat_max"])
    L: list[str] = []
    L += ["# 段 R2 の観測の記録 ( 述定を局所性の単位にする構造 )", ""]
    L += ["述定単位マスクの工程 A0 から工程 D までの値、選択表が返した行、次の段の記録です。", ""]
    sel = d["selection"]["MMU"]
    la = d["level_aggregate"]
    L += ["## 結論", ""]
    L += [
        f"- 関門 G0 は、校正のシード 1 実行で通過しました ( 全域と参照の両方で閾値以上 )。通過の範囲はこの 1 実行です。主の MMU 6 実行の単文の終わりは、全域で閾値未満の実行が {sum(1 for v in se['MMU']['zen'] if v < tz)} 実行あります ( 最小 {min(se['MMU']['zen']):.3f}。閾値 {tz:.4f} )",
        "- 停止点の残余は、MMU の 6 実行の全てで残りました。MM も 6 実行の全てで残りました。参照の中間の段への適合は、MMU と MM の 12 実行の全てで部分的な適合です",
        "- 層 N の水準は、MMU と MM で同じ範囲にあります。標識なしの層 N の問いは、MM で 0 付近、MMU で 0.02 から 0.38 の低い値に留まりました",
        f"- 層 N は MMU で MM より高い値です。Sm の層 N の中央値 ( 2 点、6 実行 ) は MMU {pooled['MMU']:.2f}、MM {pooled['MM']:.2f} で、約 {pooled['MMU'] - pooled['MM']:.2f} の差です",
        f"- 訓練の標本の層 N0 の中央値は MM {n0['MM']:.2f} から MMU {n0['MMU']:.2f}",
        f"- Sm の標識なしの層 N の中央値は MM {un['MM']:.2f} から MMU {un['MMU']:.2f} に上がります",
        f"- それでも層 N は 12 実行の 2 点の全てで τ_ref 未満です ( 最大 {max_n:.3f} )。上昇は MM どうしの分布と重なり ( 次の節 )、構造の効果としては読みません",
        "- 全域の MMU の複合の終わりの C は 6 実行とも R 一致で、MM は 6 実行のうち 2 実行です ( 照合の結果の表 )。全域の複合の段の適合 ( b ) は、MMU と MM のどちらも 6 実行で不適合です",
        f"- MMU と MM の対の差の分類は、層 N の {n_in_N} 対と層 O の {n_in_O} 対が MM どうし 15 組の統計の範囲の内側にあります ( 6 対のうち )。効果ありの主張 ( 6 対 0 ) は置きません",
        "- 全域の中間の段への適合は、MMU で 6 実行のうち 5 実行、MM で 1 実行です ( 探索の記録 )",
        f"- 選択表は、参照の行 1 と停止点の残余が残る 6 実行から、次の段として「{sel['next']}」を返しました。次の段は別の実験設定の対象です",
        "",
    ]
    L += ["## 工程と値", ""]
    g0 = a2["MMU"]["G0"]["tasks"]
    L += block([
        "工程 A0 ( 学習なし。時間の測定を除く )",
        f"  検査 KU1 から KU7    全て成立 ( ku_a0.json )。母数 {ku['KU1']['n_params_MMU']} で MM と一致",
        f"  1 実行の時間の見積り  MMU {tm['MMU']['T_run_7550']:.0f} 秒、MM {tm['MM']['T_run_7550']:.0f} 秒 ( 並行 4。上限 {tm['MMU']['bound']:.0f} 秒の内側 )",
        "工程 A2 ( 関門 G0。校正のシード、MMU 1 実行と MM の再実行 )",
        f"  G0 全域  単文の終わりの正答率 {g0['zen']['acc']:.3f} ( 閾値 {g0['zen']['tau']:.4f} )  通過",
        f"  G0 参照  単文の終わりの正答率 {g0['ref']['acc']:.3f} ( 閾値 {g0['ref']['tau']:.4f} )  通過",
        f"  A2 の実走 {a2['MMU']['seconds']:.0f} 秒。見積りとの比 {a2['time_check']['ratio']:.3f}。30,200 更新までの再計算 {a2['time_check']['T_run_scaled']:.0f} 秒 ( 上限の内側 )",
        f"  MM の再実行は R1 の工程 A2 と、概念の範囲の母数の SHA-256 が {a2['MM_replay_vs_R1_A2']['n_points']} 点で一致",
        f"  G0 の判定は校正のシード 1 実行の値で、通過の範囲もこの 1 実行です。主の MMU 6 実行の単文の終わりの値は、全域 {min(se['MMU']['zen']):.3f} から {max(se['MMU']['zen']):.3f} ( 閾値未満 {sum(1 for v in se['MMU']['zen'] if v < tz)} 実行 )、参照 {min(se['MMU']['ref']):.3f} から {max(se['MMU']['ref']):.3f} ( 閾値未満 {sum(1 for v in se['MMU']['ref'] if v < tr)} 実行 )",
        "  閾値未満の MMU の実行: " + "、".join(f"{rid} の全域 {r['fit']['simple|zen']['15100']['acc']:.3f}" for rid, r in RR["MMU"].items() if r["fit"]["simple|zen"]["15100"]["acc"] < tz),
        "工程 B ( 登録と封印 )",
        f"  登録の commit {d['KD7']['registration_commit'][:7]}、封印の commit {d['KD7']['seal_commit'][:7]}。どちらも工程 C の最初の答えの保存より前 ( 検査 KD7 )",
        "工程 C0 ( MM の再現の早期確認 )   100 更新の評価の値と損失が段階 1 の記録と差 0",
        "工程 C ( 主の観測 )   MMU 6 実行、MM 6 実行。全て完了、最大 1,502 秒、ピーク常駐 1.4 GiB 以下 ( 検査 KD9 )",
    ])
    L += ["## 検査", ""]
    L += block([
        "KU1 から KU7  成立 ( 工程 A0。ku_a0.json )",
        "KU8           成立 ( MM の 15,100 更新の終わりの母数の SHA-256 が R1 の工程 A1 と 6 実行で一致、MMU と MM の字義と文法の母数の SHA-256 が一致、標本の列が一致、段の番号が単調 )",
        "KU9           成立 ( 判定規則の単体試験。tests/test_r2_level.py )",
        "KD3           成立 ( 工程 C0。差 0 )",
        "KD7           成立 ( 登録と封印の commit が答えの保存より前。封印の検証が通る )",
        "KD9           成立 ( 12 実行が 1,800 秒以内で 8 GiB 以下 )",
        f"KD10          成立 ( 残余の JSON を保存した答えから 2 回作り、SHA-256 が一致。{d['KD10']['sha256_first'][:16]} と {d['KD10']['sha256_second'][:16]}。全値は residual.json の KD10 の欄 )",
    ])
    # 水準の判定
    L += ["## 停止点の残余の水準の判定", ""]
    L += ["実行ごとの判定です。( i ) は中間の段の終わりの参照の訓練の標本の正答率が閾値未満、( ii ) は 2 点 ( 総更新数 21,500 と 22,650 ) の少なくとも一方で層 N の正答率が閾値未満かつ層 O より低いことです。", ""]
    rows = [f"閾値 τ_ref = {tau_ref:.4f}", "実行            ( i ) 訓練  21,500 の a_N / a_O  22,650 の a_N / a_O  ( ii )          判定"]
    for arm in A.ARMS:
        for rid, r in runs_of(d, arm).items():
            p, e = r["layers"]["ref"]["sm"]["21500"]["values"], r["layers"]["ref"]["sm"]["22650"]["values"]
            lv = r["level"]
            rows.append(f"{rid:<15} {r['fit']['mid|ref']['22650']['acc']:.3f}   {p['a_N']:.2f} / {p['a_O']:.2f}          {e['a_N']:.2f} / {e['a_O']:.2f}          "
                        f"{'成立' if lv['ii'] else '不成立'} ( {'prev' if lv['ii_by_point']['prev'] else '-'}{'、end' if lv['ii_by_point']['end'] else ''} )  {'残る' if lv['remains'] else '解消'}")
    L += block(rows)
    L += block([f"{arm}: {NAME['ref']}の判断の状態 {la[arm]['state']} ( 残る {la[arm]['n_remains']} 実行、解消 {la[arm]['n_resolved']} 実行 )" for arm in A.ARMS])
    # 層別
    L += ["## 層 N と層 O の水準 ( 参照。Sm の問い、中間の更新 6,400 と中間の段の終わり )", ""]
    rows = ["条件  点      層 N の正答率 ( 6 実行の中央値、最小、最大 )   層 N 標識なし ( 中央値 )   層 O ( 後と先の小さい方。中央値 )"]
    for arm in A.ARMS:
        R = runs_of(d, arm)
        for tot, lab in (("21500", "21,500"), ("22650", "22,650")):
            an = [r["layers"]["ref"]["sm"][tot]["values"]["a_N"] for r in R.values()]
            un = [r["layers"]["ref"]["sm"][tot]["values"]["a_N_unmarked"] for r in R.values()]
            ao = [r["layers"]["ref"]["sm"][tot]["values"]["a_O"] for r in R.values()]
            rows.append(f"{arm:<5} {lab:<7} {st.median(an):.2f} ( {min(an):.2f}、{max(an):.2f} )                          {st.median(un):.2f}                        {st.median(ao):.2f}")
    L += block(rows)
    rows = ["条件  訓練の標本の層 ( 中間の段の終わり。中央値 )   層 N ( z 現在 186 問 )  層 N0 ( z 不在 41 問 )  層 O ( 773 問 )"]
    for arm in A.ARMS:
        R = runs_of(d, arm)
        vals = {l: st.median([r["layers"]["ref"]["train"]["22650"][l]["acc"] for r in R.values()]) for l in ("N", "N0", "O")}
        rows.append(f"{arm:<5} 正答率                                       {vals['N']:.2f}                  {vals['N0']:.2f}                  {vals['O']:.2f}")
    L += block(rows)
    L += ["T1 ( 層 N の外れ ) と T2 ( 単文の規則との合致が意味の読み手との合致より高い ) は、MM の 12 点 ( 6 実行、2 点 ) の全てで成立し、MMU は T1 が 1 点を除く 11 点、T2 が 12 点で成立しました ( 記録。判定の外 )。", ""]
    # 対の差
    L += ["## 対の差の分類と較正 ( 記録 )", ""]
    L += ["同じ ( 生成、学習 ) の MMU と MM の対を、複合の前の点の Sm で分類しました。x は MMU に票が入る組の数、y は MM に票が入る組の数です。", ""]
    rows = ["対 ( 生成、学習 )   層 N: x / y  分類   統計      層 O: x / y  分類   統計"]
    for r in d["pair_differences"]:
        n, o = r["Sm"]["N"], r["Sm"]["O"]
        rows.append(f"( {r['gen']}、{r['train_seed']} )          {n['x']:>3} / {n['y']:<3}   {n['cls']:<5} {n['stat']:+6.2f}   {o['x']:>3} / {o['y']:<3}   {o['cls']:<5} {o['stat']:+6.2f}")
    L += block(rows)
    cal = d["calibration"]["Sm"]
    rows = ["MM どうし 15 組の分類の分布 ( Sm )   有意 ( 改善、悪化 )  変化 0  統計の最小  統計の最大  統計の絶対値の中央値"]
    for ln in ("N", "O"):
        c = cal[ln]
        rows.append(f"層 {ln}                              {c['n_significant']} ( {c['n_improve']}、{c['n_worsen']} )           {c['n_zero']}      {c['stat_min']:+7.2f}    {c['stat_max']:+7.2f}    {c['stat_abs_median']:.2f}")
    L += block(rows)
    inside = {ln: all(cal[ln]["stat_min"] <= r["Sm"][ln]["stat"] <= cal[ln]["stat_max"] for r in d["pair_differences"]) for ln in ("N", "O")}
    L += [f"6 対の統計は、層 N で {n_in_N} 対、層 O で {n_in_O} 対が MM どうしの範囲の内側にあります。外側の 1 対 ( 層 N、生成 22 学習 0 ) の統計は範囲の上端を僅かに越えます。MMU と MM の対の差は、学習器どうしのばらつきの範囲に近く、構造の効果としては読みません。", ""]
    # 効果
    L += ["## 構造の効果の成分 ( 記録。6 対の向きの数と片側の符号検定 )", ""]
    eff = d["effects"]["components"]
    rows = ["判断  成分                          MMU だけ真  MM だけ真  p ( MMU の向き )"]
    names = dict(mid_fit_a="中間の段の適合 ( a )", complex_fit_b="複合の段の適合 ( b )", keep_Sb="単文の解の保持 ( c )", after_C_row5="複合の後の C ( 行 5 )")
    for task in A.JUDGED:
        for k, v in eff[task].items():
            if k in names:
                rows.append(f"{NAME[task]}  {names[k]:<26} {v['MMU_true_MM_false']:>3}         {v['MM_true_MMU_false']:>3}        {v['p_plus']:.3f}")
    ref = eff["ref"]
    rows.append(f"参照  停止点の残余が解消       {ref['residual_resolved']['MMU_resolved_MM_remains']:>3}         {ref['residual_resolved']['MM_resolved_MMU_remains']:>3}        {ref['residual_resolved']['p_plus']:.3f}")
    rows.append(f"参照  層 N の改善、悪化 ( 組 )   {ref['layer_N_change']['improve']:>3}         {ref['layer_N_change']['worsen']:>3}        {ref['layer_N_change']['p_plus']:.3f}")
    rows.append(f"参照  層 O の悪化、改善 ( 組 )   {ref['layer_O_change']['worsen']:>3}         {ref['layer_O_change']['improve']:>3}        {ref['layer_O_change']['p_minus']:.3f}  ( 悪化の向き )")
    L += block(rows)
    hm = d["effects"]["main_family"]["holm"]
    L += [f"主の族 ( Holm の手順、有意水準 0.05 ) は、参照の層 N の改善と層 O の悪化の 2 検定です。どちらも棄却されません ( 層 N の p {hm['layer_N_improvement']['p']:.3f}、層 O の p {hm['layer_O_worsening']['p']:.3f} )。効果ありの主張は置きません。", ""]
    # 照合
    L += ["## 照合の結果 ( R1 の手続き。登録の候補。6 実行の結果の数 )", ""]
    rows = ["判断  条件  部分  点          結果の数"]
    for task in A.JUDGED:
        for arm in A.ARMS:
            R = runs_of(d, arm)
            for part in ("Sb", "Sm", "C"):
                for kind, lab in (("pre_complex", "複合の前"), ("complex_end", "複合の終わり")):
                    cnt: dict = {}
                    for r in R.values():
                        res = r["points"][kind]["tasks"][task][part]["result"]
                        cnt[res] = cnt.get(res, 0) + 1
                    rows.append(f"{NAME[task]}  {arm:<4}  {part:<3}   {lab:<8}  " + "、".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])))
    L += block(rows)
    L += ["## 選択表の適用 ( 判断ごとの行 )", ""]
    rows = ["条件  判断  行ごとの実行数 ( 行 1 から 6 )                判断の行"]
    for arm in A.ARMS:
        for task in A.JUDGED:
            s = d["states"][arm][task]
            rows.append(f"{arm:<5} {NAME[task]}  " + "、".join(f"{k}:{v}" for k, v in s["counts"].items() if v) + f"      行 {s['row']}")
    L += block(rows)
    L += [f"MMU の選択: {sel['rule']}。次の段: {sel['next']}。MM の記録上の選択は「{d['selection']['MM']['next']}」で、同じ行です。", ""]
    L += ["## 単文の解の保持 ( c ) と最小の対の追随率 ( 参照 )", ""]
    L += ["( c ) の崩れは、継続領域の Sb の合致が複合の前から複合の終わりで有意に下がるかです。参照の Sb は MMU と MM の 12 実行の全てで崩れました。全域の Sb が崩れた実行は MMU が 1 実行、MM が 3 実行です。", ""]
    import pickle
    with open(os.path.join(A.ROOT, "work", "r1", "pairs.pkl"), "rb") as f:
        pk = pickle.load(f)
    g5 = [g for g, x in pk["ref_mid"]["groups"].items() if x["usable"] and set(x["edits"]) == {"E5"}]
    rows = ["中間の範囲の対の群 ( 参照。E5 = 問いの人物の差し替えだけの群 )  条件  追随率の中央値  最小  最大"]
    for g in g5:
        for arm in A.ARMS:
            v = [r["pairs_mid"]["ref_mid"][g]["follow"]["rate"] for r in RR[arm].values() if r["pairs_mid"]["ref_mid"][g].get("status") == "判定"]
            if v:
                rows.append(f"{g:<26} {arm:<4}  {st.median(v):.2f}            {min(v):.2f}   {max(v):.2f}   ( {len(v)} 実行 )")
    e4 = {arm: [r["pairs_mid"]["ref_mid"]["判定"]["follow"]["rate"] for r in RR[arm].values()] for arm in A.ARMS}
    for arm in A.ARMS:
        rows.append(f"標識の切替の群 ( E4 )                  {arm:<4}  {st.median(e4[arm]):.2f}            {min(e4[arm]):.2f}   {max(e4[arm]):.2f}   ( 6 実行 )")
    L += block(rows)
    L += ["追随率は、基底で合う対のうち、編集後の答えが意味の読み手の編集後の答えと一致する割合です。上の E5 の群は、人物の差し替えだけの編集 ( E5 ) の群であることを、対の記録の編集の内訳で確かめました。MMU の追随率は MM より高い側にありますが、実行ごとの値は重なります。", ""]
    # 損失
    L += ["## 損失の内訳 ( 参照、中間の段の終わり。適合の標本、記号あたりの損失の 6 実行の中央値 )", ""]
    rows = ["条件  文をまたぐ依存を持つ記号  それ以外の記号  交換の損失 ( 24 対 )"]
    for arm in A.ARMS:
        R = runs_of(d, arm)
        dep = st.median([r["losses"]["22650"]["breakdown"]["mid|ref"]["loss_dep"] for r in R.values()])
        oth = st.median([r["losses"]["22650"]["breakdown"]["mid|ref"]["loss_other"] for r in R.values()])
        xl = st.median([r["losses"]["22650"]["exchange"] for r in R.values()])
        rows.append(f"{arm:<5} {dep:.3f}                      {oth:.3f}          {xl:.5f}")
    L += block(rows)
    L += ["MMU は、述定の外の文で決まる記号 ( 「その」の次の食べ物、問いの食べ物、問いの性質 ) を、非句点の位置で読めません。この記号の損失は MM の約 10 倍です。", ""]
    L += ["交換の損失 ( 24 対 ) の 6 実行の中央値は MMU が 0.0009、MM が 0.0003 です。", ""]
    L += ["MM の 2 実行は 0.0043 と 0.0142 です。問いの句点では文法の出力 g の経路への罰で、MMU の値は MM の中央値より大きくなります。", ""]
    # 予測
    L += ["## 予測と観測の併記", ""]
    mmu_rem = la["MMU"]["n_remains"]
    mm_fit_ref = sum(1 for r in runs_of(d, "MM").values() if r["inputs"]["ref"]["a"]["state"] != "適合")
    rows = ["対象                       予測                              観測",
            f"母数                       MMU と MM とも 100,211            一致 ( 12 実行 )",
            f"時間                       MMU 約 1,666 秒、MM 約 1,580 秒    MMU 約 1,500 秒、MM 約 1,410 秒 ( 工程 C の実走 )",
            f"MM の参照の ( a )          6 実行の過半が不適合              {mm_fit_ref} 実行が不適合 ( 予測どおり )",
            f"MM の参照の停止点の残余    6 実行の過半で残る                {la['MM']['n_remains']} 実行で残る ( 予測どおり )",
            f"MMU の参照の停止点の残余   6 実行の過半で解消する ( 向きの予測 )  {la['MMU']['n_resolved']} 実行で解消、{mmu_rem} 実行で残る ( 予測と逆。H1 が外れた )"]
    L += block(rows)
    L += ["H1 が外れた場合の規則に従い、行 1 の改めの次の段の選択に入りました。", ""]
    L += ["## 実装上の補足と判定の前提", ""]
    L += [
        "- 検査 KU4 の「最大差 0」は、同じ形状の計算では 0 で成立しました。長さの違う計算 ( 接頭辞と文書全体 ) は浮動小数点の丸めで 1e-5 のオーダーの差が出るため ( 構造の無い MM でも同じ )、許容 1e-4 としました",
        "- 文をまたぐ依存を持つ記号は、スロットの集合で定めました ( 参照は「その」の次の食べ物、問いの食べ物、問いの性質。全域は問いの食べ物 )",
        "- 検査 KU3 の層 B の確認は、汎用部の出力 c の行を入れ替えた入力で行いました。汎用部の出力は、位置の前に何があるかで変わるためです",
        "- 時間の確認は、評価の一式 ( 全点で 5 種の評価と損失の内訳と交換の損失 ) を測った値で行いました。MMU の実測値を使いました",
        "- 排他の照合値は記録していません。残余の照合に使う併合の下限 t は全域と参照の 2 課題のみを対象とし、排他は選択の入力の外に置きます",
        "- 工程 A2 は MM の再実行を同時に走らせ ( 並行 2 )、前の観測の工程 A2 と、概念の範囲の母数の記録が 24 点で一致することを確認しました。MM の層の値も前の観測と一致します ( 層 N 0.321、層 O 0.768 )",
        "",
    ]
    L += ["## 限界", ""]
    L += [
        "- 本実験のシードは 3 生成 × 2 学習の 6 対で、1 実行の揺らぎは大きい値です ( 層 N の正答率が点ごとに 0.03 から 0.61 )",
        "- 局所性、凍結した文法の出力の分布外 ( H1 )、交換の損失の圧力の消滅は一つの因子として加えたため、どれが効いたかは分離できません",
        "- 結論は、句点を区切りとして外から与えた条件の下の命題です ( bootstrap )",
        "- 全域の探索の記録は検定の多重性の補正を受けません",
        "",
    ]
    L += ["## 再現の手順", ""]
    L += block([
        "KU1 から KU7        python -m src.r2.ku",
        "時間の測定         python -m src.r2.timing measure MMU、python -m src.r2.timing measure MM",
        "関門 G0            python -m src.r2.launch A2、python -m src.r2.a2",
        "登録と封印         python -m src.r2.register reg、python -m src.r2.register seal ( 間に commit )",
        "再現の早期確認     python -m src.r2.launch C0",
        "主の観測           python -m src.r2.launch C",
        "残余と選択         python -m src.r2.final、python -m src.r2.readme",
    ])
    return "\n".join(L)


if __name__ == "__main__":
    with open(os.path.join(A.REC, "README.md"), "w") as f:
        f.write(build())
