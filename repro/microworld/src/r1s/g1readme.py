"""records/r1s-intermediate-split/g1-residual/README.md を、記録の JSON から作る。結論は記録の値から計算する。"""
from __future__ import annotations

import os

from ..run import ident as I
from . import arms as A
from .g1res import GRID, OUT, SIMPLE_END, SPLIT

NAME = dict(zen="全域", ref="参照")
PT = {"simple_end": "単文の終わり 15,100", "split": "分割点 18,875"}


def block(lines: list[str]) -> list[str]:
    return ["```text"] + lines + ["```", ""]


def short(s: str, n: int = 34) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def gap_text(v: dict) -> str:
    g = v.get("memory_gap")
    return "-" if not g else f"{g['delta']:+.3f}{'*' if g['present'] else ''}"


def part_row(v: dict, label: str) -> str:
    k = " / ".join(short(x, 24) for x in v["K"][:3])
    return f"  {label:<6} 問い {v['q']:>5}  {v['result']:<6} {short(v['best_class'], 36):<36} 合致 {v['best_m']:.3f}  R合致 {v['m_R']:.3f}  記憶の差 {gap_text(v):<8} 外の問い {v['outside'].get('n', 0):>5}  一致した候補: {k}"


def role_marker(s: dict, r: str) -> str:
    return f"{s[f'役割={r}|標識=あり']['acc']:.2f}/{s[f'役割={r}|標識=なし']['acc']:.2f}"


def conclusions(d: dict) -> list[str]:
    out = []
    tau = d["tau"]
    ref, zen = d["ref"], d["zen"]
    tr = ref["train"]["split_registered"]
    ab0 = ref["strata_trajectory"][str(SPLIT)]["answers_by_marker"]
    n_yes = sum(1 for t in GRID if ref["strata_trajectory"][str(t)]["answers_by_marker"]["標識あり"]["はい"] > ref["strata_trajectory"][str(t)]["answers_by_marker"]["標識あり"]["わかりません"])
    n_unk = sum(1 for t in GRID if ref["strata_trajectory"][str(t)]["answers_by_marker"]["標識あり"]["わかりません"] > ref["strata_trajectory"][str(t)]["answers_by_marker"]["標識あり"]["はい"])
    n_amb = sum(1 for t in GRID if ref["strata_trajectory"][str(t)]["answers_by_marker"]["標識なし"]["どちらとも読めます"] == sum(ref["strata_trajectory"][str(t)]["answers_by_marker"]["標識なし"].values()))
    mo = d["marker_only"]
    nll = mo["learner_nll"]
    tu = ref["train"]["split_union"]
    ts = ref["train"]["simple_end_registered"]
    out.append(f"参照の結び付け段の訓練の標本 ( 分割点、正答率 {d['curve'][str(SPLIT)]['bind|ref']:.3f}、閾値 {tau['ref']:.4f} ) は、登録の候補 ( 結び付け段の整合規則を含む ) で「{tr['result']}」です。登録の候補の最良の類は {tr['best_class']} ( 合致率 {tr['best_m']:.3f}、R 合致率 {tr['m_R']:.3f}、外の問い {tr['outside'].get('n', 0)} 問 )、一致した候補は {'、'.join(tr['K'][:3])} です")
    out.append(f"この最良の類の名前は、標識ありの側では裏づけになりません。標識ありの文書 ( {sum(ab0['標識あり'].values())} 問 ) への答えは「わかりません」{ab0['標識あり']['わかりません']} 問 ( 一致 {ab0['標識あり']['わかりません'] / sum(ab0['標識あり'].values()):.3f} )、「はい」{ab0['標識あり']['はい']} 問 ( {ab0['標識あり']['はい'] / sum(ab0['標識あり'].values()):.3f} ) でほぼ同点で、7 点のうち「はい」が多い点は {n_yes} 点、「わかりません」が多い点は {n_unk} 点です ( 型は点ごとに入れ替わります )")
    out.append(f"裏づけは標識なしの側です。標識なしの文書 ( {sum(ab0['標識なし'].values())} 問 ) への答えは「どちらとも読めます」が {ab0['標識なし']['どちらとも読めます']} 問で、7 点のうち標識なしの答えが全て「どちらとも読めます」の点は {n_amb} 点です。学習器の NLL は 7 点で {min(nll.values()):.3f} から {max(nll.values()):.3f} で、標識だけで条件づけた応答の NLL の下限 {mo['nll_lower_bound']:.4f} の近くにあります。この観測は、学習器が標識だけで答えることを示しません")
    out.append(f"整合規則の拡張 ( 単文の段と結び付け段の規則の和 ) では「{tu['result']}」で、最良の類は {short(tu['best_class'], 60)} ( 合致率 {tu['best_m']:.3f} ) です。単文の終わりの訓練の標本 ( 正答率 {d['curve'][str(SIMPLE_END)]['simple|ref']:.3f} ) は「{ts['result']}」( 最良の類 {ts['best_class']} ) でした")
    st = ref["strata_trajectory"][str(SPLIT)]["strata"]
    ab = ab0
    out.append(f"標識の別の答えの度数 ( 分割点 ): 標識なし {dict(ab['標識なし'])}、標識あり {dict(ab['標識あり'])}")
    cm = ref["strata_trajectory"][str(SPLIT)]["confusion_by_marker"]
    out.append("外れた問いの答え ( 意味の読み手の答え → 学習器の答え ): 標識あり " + "、".join(f"{k.replace('R=', '').replace(' -> 学習器=', ' → ')} {v} 問" for k, v in cm["標識あり"].items()) + "。標識なし " + "、".join(f"{k.replace('R=', '').replace(' -> 学習器=', ' → ')} {v} 問" for k, v in cm["標識なし"].items()))
    ra = tr["role_agreement"]
    out.append("最良の類 ( 登録の候補 ) の答えと学習器の答えの一致率 ( 役割別 ): " + "、".join(f"{r} {ra[r]['class_vs_learner']:.2f}" for r in ("later", "earlier", "none")) + "。R との一致率: " + "、".join(f"{r} {ra[r]['R_vs_learner']:.2f}" for r in ("later", "earlier", "none")))
    parts = ref["parts"]
    out.append("評価の集合の照合 ( 登録の候補、参照 ): 分割点は " + "、".join(f"{p} {parts['split'][p]['result']}" for p in ("Sb", "Sm", "Sm3", "C")) + "。単文の終わりは " + "、".join(f"{p} {parts['simple_end'][p]['result']}" for p in ("Sb", "Sm", "C")))
    sb = d["Sb_agreement"]
    mmts = sorted(int(t) for t in sb["MM_calibration"] if int(t) > SIMPLE_END)
    out.append(f"継続領域 Sb の R 合致率 ( 重み付き ): MMS は単文の終わり {sb['MMS'][str(SIMPLE_END)]:.3f} から結び付け段の 7 点で {min(sb['MMS'][str(t)] for t in GRID):.3f} から {max(sb['MMS'][str(t)] for t in GRID):.3f} に下がります。同じシードの MM ( 中間の段 ) も 15,100 の {sb['MM_calibration'][str(SIMPLE_END)]:.3f} から {min(sb['MM_calibration'][str(t)] for t in mmts):.3f} から {max(sb['MM_calibration'][str(t)] for t in mmts):.3f} に下がり ( {len(mmts)} 点 )、Sb の R 一致の喪失は結び付け段に固有の現象としては読みません")
    ch = [f"{p}: {parts['simple_end'][p]['best_class'][:28]} → {parts['split'][p]['best_class'][:28]}" for p in ("Sb", "Sm", "C")]
    out.append("結び付け段の学習の前後で最良の類が変わった部分 ( 参照、単文の終わり → 分割点 ): " + "、".join(ch))
    pt = d["pairs_trajectory"][str(SPLIT)]
    e4 = [g for g, x in pt["ref_mid"]["groups"].items() if x["edits"] == ["E4"]]
    e5 = [g for g, x in pt["ref_mid"]["groups"].items() if x["edits"] == ["E5"]]
    f4 = [pt["ref_mid"]["groups"][g]["follow"]["rate"] for g in e4]
    f5 = [pt["ref_mid"]["groups"][g]["follow"]["rate"] for g in e5]
    f5c = [x["follow"]["rate"] for g, x in pt["ref"]["groups"].items() if x["edits"] == ["E5"]]
    f4c = [x["follow"]["rate"] for g, x in pt["ref"]["groups"].items() if x["edits"] == ["E4"]]
    out.append(f"最小の対の追随率 ( 分割点、参照 ): 標識の切替 ( E4 ) は中間の範囲の対で {min(f4):.2f} から {max(f4):.2f}、複合の範囲の対で {min(f4c):.2f} から {max(f4c):.2f}。人物の差し替え ( E5 ) は中間の範囲の対で {min(f5):.2f} から {max(f5):.2f}、複合の範囲の対で {min(f5c):.2f} から {max(f5c):.2f}")
    traj = ref["strata_trajectory"]
    rng = {r: [traj[str(t)]["strata"][f"役割={r}"]["acc"] for t in GRID] for r in ("later", "earlier", "none")}
    out.append("適合の曲線 ( 参照、7 点 ) の役割別の正答率の範囲: " + "、".join(f"{r} {min(v):.2f} から {max(v):.2f}" for r, v in rng.items()) + f"。標識なしの別の食べ物の人物の正答率は、7 点のうち {sum(1 for t in GRID if traj[str(t)]['strata']['役割=none|標識=なし']['acc'] < 0.05)} 点で 0.05 未満です")
    zt = zen["train"]["split_registered"]
    out.append(f"全域の結び付け段の訓練の標本 ( 分割点、正答率 {d['curve'][str(SPLIT)]['bind|zen']:.3f}、閾値 {tau['zen']:.4f} ) は「{zt['result']}」で、役割別の R 合致率は actor {zt['role_agreement']['actor']['R_vs_learner']:.2f}、member {zt['role_agreement']['member']['R_vs_learner']:.2f}、out {zt['role_agreement']['out']['R_vs_learner']:.2f} です ( 記録 )")
    s = d["source"]
    out.append(f"取得の経路: 校正のシードの MMS を同じ構成で分割点まで再生し、概念の範囲の母数の SHA-256 が G1 の記録と {s['n_points_compared']} 点で{'一致' if s['hash_equal_all'] else '不一致'}、字義と文法の母数が{'一致' if s['fixed_hash_equal'] else '不一致'}、分割点の保存した答えが{'一致' if s['arrays_equal_at_split'] else '不一致'}でした")
    return out


def tables(d: dict) -> list[str]:
    L: list[str] = []
    for task in ("ref", "zen"):
        o = d[task]
        rows = []
        for pt in ("simple_end", "split"):
            rows.append(f"{PT[pt]} ( 登録の候補 )")
            for p, v in o["parts"][pt].items():
                rows.append(part_row(v, p))
        for pt in ("simple_end", "split"):
            rows.append(f"{PT[pt]} ( 記録用の拡張: 単文の段と結び付け段の規則の和 )")
            for p, v in o["union"][pt].items():
                rows.append(f"  {p:<6} {v['result']:<6} {short(v['best_class'], 44):<44} 合致 {v['best_m']:.3f}  R合致 {v['m_R']:.3f}")
        for k, lab in (("simple_end_registered", "単文の終わりの訓練の標本 ( 登録の候補 )"), ("split_registered", "分割点の結び付け段の訓練の標本 ( 登録の候補 )"), ("split_union", "分割点の結び付け段の訓練の標本 ( 拡張 )")):
            v = o["train"][k]
            rows.append(part_row(v, "訓練") + f"   [{lab}]")
        L += [f"## {NAME[task]}の照合 ( 部分ごと )", ""] + block(rows)
    st = d["ref"]["strata_trajectory"]
    rows = ["参照の結び付け段の訓練の標本の正答率 ( 層別の推移 )   " + " ".join(f"{t:>7}" for t in GRID)]
    for lab in ("全体", "役割=later", "役割=earlier", "役割=none", "標識=あり", "標識=なし", "役割=later|標識=あり", "役割=later|標識=なし", "役割=earlier|標識=あり", "役割=earlier|標識=なし", "役割=none|標識=あり", "役割=none|標識=なし"):
        rows.append(f"  {lab:<28}" + " ".join(f"{st[str(t)]['strata'][lab]['acc']:7.2f}" for t in GRID))
    L += ["## 結び付け段の適合の曲線の層別の推移 ( 参照 )", ""] + block(rows)
    sm = d["ref"]["sm_trajectory"]
    rows = ["参照の Sm の正答率 ( 推移 )   " + " ".join(f"{t:>7}" for t in [SIMPLE_END] + GRID)]
    for lab, fn in (("層 N 全体", lambda v: v["values"]["a_N"]), ("層 N 標識あり", lambda v: v["values"]["a_N_marked"]), ("層 N 標識なし", lambda v: v["values"]["a_N_unmarked"]), ("層 N 出来事 3 件", lambda v: v["events"]["N3"]["acc"]),
                    ("層 N 出来事 4 件", lambda v: v["events"]["N4"]["acc"]), ("層 N 出来事 5 件", lambda v: v["events"]["N5"]["acc"]), ("層 O ( 後と先の小さい方 )", lambda v: v["values"]["a_O"]),
                    ("後の行為者 標識あり", lambda v: v["acc"]["役割=later|標識あり"]), ("後の行為者 標識なし", lambda v: v["acc"]["役割=later|標識なし"])):
        rows.append(f"  {lab:<26}" + " ".join(f"{fn(sm[str(t)]):7.2f}" for t in [SIMPLE_END] + GRID))
    L += ["## Sm の層別の推移 ( 参照 )", ""] + block(rows)
    rows = ["最小の対の追随率 ( 参照。群ごと )   " + " ".join(f"{t:>7}" for t in [SIMPLE_END] + GRID)]
    pt0 = d["pairs_trajectory"][str(SPLIT)]
    for key, lab in (("ref_mid", "中間の範囲の対"), ("ref", "複合の範囲の対")):
        for g, x in pt0[key]["groups"].items():
            if not x["follow"]["n"]:
                continue
            vals = []
            for t in [SIMPLE_END] + GRID:
                y = d["pairs_trajectory"][str(t)][key]["groups"].get(g)
                vals.append(f"{y['follow']['rate']:7.2f}" if y and y["follow"]["rate"] is not None else f"{'-':>7}")
            rows.append(f"  {lab} {','.join(x['edits'])} {short(g, 14):<14}" + " ".join(vals))
    L += ["## 最小の対の追随率の推移 ( 参照 )", ""] + block(rows)
    z = d["zen"]["strata_trajectory"]
    rows = ["全域の結び付け段の訓練の標本の正答率 ( 記録 )   " + " ".join(f"{t:>7}" for t in GRID)]
    for lab in ("全体", "役割=actor", "役割=member", "役割=out", "標識=あり", "標識=なし"):
        rows.append(f"  {lab:<28}" + " ".join(f"{z[str(t)]['strata'][lab]['acc']:7.2f}" for t in GRID))
    L += ["## 全域の層別の推移 ( 記録 )", ""] + block(rows)
    return L


def build() -> str:
    d = I.j_load(os.path.join(OUT, "g1_residual.json"))
    L = ["# 関門 G1 の停止点の残余の記録 ( 校正のシードの MMS、分割点 18,875 )", ""]
    L += ["この記録は、関門 G1 の未達の後に、停止点の残余を問いごとの答えから取ったものです。選択の判定には使いません。結論の欄は、記録の値から計算した文です。", ""]
    L += ["## 結論", ""] + block([f"{i + 1}. {x}" for i, x in enumerate(conclusions(d))])
    L += tables(d)
    L += ["## 限界", ""]
    L += ["- 校正のシード 1 実行の観測で、主の 6 実行の外にあります", "- 分割点より後の点は未測定です ( G1 で打ち切り )", "- 訓練の標本の層別は、1 点 1,000 文書で、層ごとの問い数が 100 から 260 です",
          "- 点ごとに役割別の正答率が入れ替わります ( 単一の点の層別は、その点の規則の選択を表します )", "- 照合の候補は登録の候補 ( 結び付け段の整合規則を含む ) です。拡張は記録用の追加です", ""]
    L += ["## 再現の手順", ""] + block(["再生  python -m src.r1s.launch G1R ( 校正のシードの MMS を分割点まで。母数の SHA-256 が G1 の記録と一致することが条件 )", "記録  python -m src.r1s.g1res、python -m src.r1s.g1readme"])
    return "\n".join(L)


if __name__ == "__main__":
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write(build())
