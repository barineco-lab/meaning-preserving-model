from __future__ import annotations

import os

from ..run import ident as I

OUT = I.REC
NAME = dict(zen="全域", excl="排他", ref="参照")


def load(name: str):
    p = os.path.join(OUT, name)
    return I.j_load(p) if os.path.exists(p) else None


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def extra_runs() -> list[str]:
    import glob
    L = ["", "## 診断の実行 ( 判定の規則の外 )", "", "最上点より後ろの格子点まで走らせた P1 と、単一の乱数の対照の実行です。判定の規則の 6 実行の集計には含めません。", "",
         "| 実行 | 状態 | 最後の格子点 |", "|---|---|---|"]
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json"))):
        d = I.j_load(f)
        if not d["points"]:
            continue
        nm = os.path.basename(f)[:-5]
        L.append(f"| {nm} | {d['status']} | {d['points'][-1]['g']} |")
        p = d["points"][-1]["eval"]
        rows += [f"| {nm} | {NAME[t]} | {p[f'{t}|L1']['O1']:.3f} | {p[f'{t}|L1']['O2']:.3f} |" for t in NAME]
    L += ["", "最後の格子点の値:", "", "| 実行 | 課題 | O1 | O2 |", "|---|---|---|---|"] + rows
    pc = [load(f"p1_check_{k}.json") for k in ("P1", "plain")]
    if all(pc):
        L += ["", "答えだけを直接教師にした確認 ( 3,000 更新、標識がある問いの正答率 ):", "", "| モデル | 全域 | 排他 | 参照 |", "|---|---|---|---|"]
        for r in pc:
            q = r["points"][-1]
            L.append(f"| {r['kind']} | {q['zen|L1']['m']:.3f} | {q['excl|L1']['m']:.3f} | {q['ref|L1']['m']:.3f} |")
    return L


def scope_notes() -> list[str]:
    return ["", "## 実装した範囲と、実施しなかった範囲", "",
            "- 実装して試験した: 対照の学習器 P1、探索の範囲を切る W1、更新の標本の N1 と N2 と N3、1/4 の割合の重み、格子点の評価、O7 の算出、判定の規則 ( 観測の始まり、実行ごとの始まり、O7 の平らと減少 )",
            "- 受理の循環の観測 ( u8、r、拒否の割合 ) は、実行に実装していない。時間の見積りには、64 組の束の費用の 1/20 を足した",
            "- 対照の 6 実行が完了したのは P1 だけである。N1、N2、N3、W1 は、乱数 1 組 ( 生成 10、学習 10 ) の実行を最上点まで走らせた",
            "- 1/4 の割合の P1 ( 手順 7 の移動 s ) と、P1 の始まりの散らばり ( σ_P1 ) は、P1 の始まりが無いため、実施しなかった",
            "- 手順 8 の O7 の確認 ( P1 の平ら、W1 の減少 ) は、始まりが無いため、評価の対象が無い",
            "- 診断として、P1 を 18,101 更新と 72,407 更新まで、N1 と W1 を 18,101 更新まで走らせた。N1 と W1 の診断は途中で止めた",
            "- 最上点の実行の時間は 920 秒から 1,200 秒で、予測の 1,618 秒より短い",
            ""]


def build() -> str:
    tm, gu, eta, ident = load("timing.json"), load("grammar_updates.json"), load("eta.json"), load("identification.json")
    L = ["# 工程 A の学習を伴う段の記録", "", "評価識別力および校正基準の手順のうち、学習を伴う段の結果です。", ""]
    if tm:
        L += ["## 時間の測定 ( 手順 5 )", "", "| 並行数 | 1 更新の時間 ( 秒 ) | 処理量 ( 更新 / 秒 ) |", "|---|---|---|"]
        rows2 = []
        for n, r in tm["by_npar"].items():
            tu = r["t_u_with_bundle"]
            L.append(f"| {n} | {tu:.4f} | {int(n) / tu:.1f} |")
            rows2.append(f"| {n} | {r['t_bundle'] / 20:.4f} | {r['t_eval']:.1f} |")
        L += ["", "内訳 ( 1 更新の時間は、更新の中央値と、受理の循環の分を足した値 ):", "", "| 並行数 | 受理の循環の分 ( 秒 ) | 格子点の評価 ( 秒 ) |", "|---|---|---|"] + rows2
        g = tm["grid"]
        L += ["", f"処理量が最大の並行数は {tm['chosen_npar']} です。最上点は {g['u_top']:,} 更新 ( 格子点 {len(g['grid'])} 個、予測 {g['predicted_seconds']:.0f} 秒 ) です。", "",
              f"格子点: {', '.join(str(x) for x in g['grid'])}", ""]
    if gu:
        L += ["## 文法の段の更新数 ( 手順 3 )", "", "| 更新数 | 2 倍の更新数 | 改善 | 2 倍の更新数での 6 実行の範囲 | 基準 |", "|---|---|---|---|---|"]
        for r in gu["rows"]:
            L.append(f"| {r['n']} | {r['n2']} | {r['improvement']:.4f} | {r['range_at_2n']:.4f} | {'満たす' if r['satisfied'] else '超える'} |")
        L += ["", f"採用した更新数は {gu['chosen']} です。", ""]
    if eta:
        L += ["## 学習率の選択 ( 手順 6 )", "", "| 学習率 | 最上点の O1 の 3 課題平均 |", "|---|---|"]
        for k, v in eta["values"].items():
            L.append(f"| {float(k):g} | {fmt(v)} |")
        L += ["", f"選んだ学習率は {eta['eta']:g} です。" + ("最小が端に当たっています。" if eta["on_edge"] else "最小は端の内側です。"), ""]
    if ident:
        L += ["## 対照の学習器と判定の規則 ( 手順 7 から 9 )", "", "| 条件 | 完了した実行 | 状態 |", "|---|---|---|"]
        for n, k in ident["n_runs"].items():
            st = ident["status"][n]
            L.append(f"| {n} | {sum(1 for x in st if x == 'complete')} / {k} | {', '.join(sorted(set(st))) or '-'} |")
        L += ["", "比べる値:", "", "| 課題 | 損失 ( O1 ) | 組の正答率 ( O2 ) |", "|---|---|---|"]
        for t, c in ident["comparators"].items():
            L.append(f"| {NAME[t]} | {c['L_c']:.4f} | {c['g_reader']:.3f} |")
        for n, c in ident["conditions"].items():
            L += ["", f"条件 {n} ( {c['n_runs']} 実行 ):", "", "| 課題 | O1 の始まり | O2 の始まり | 観測の始まり | 最上点の O1 | 最上点の O2 |", "|---|---|---|---|---|---|"]
            for t, e in c["tasks"].items():
                L.append(f"| {NAME[t]} | {fmt(e['O1_onset'])} | {fmt(e['O2_onset'])} | {fmt(e['onset'])} | {e['mean_final']['O1']:.3f} | {e['mean_final']['O2']:.3f} |")
        L += ["", "## 判定の規則の検証", "", "| 課題 | 項目 | 値 |", "|---|---|---|"]
        for t, c in ident["rule_verification"].items():
            for k, v in c.items():
                L.append(f"| {NAME[t]} | {k} | {v} |")
    L += extra_runs()
    L += scope_notes()
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    open(os.path.join(OUT, "README.md"), "w").write(build())
