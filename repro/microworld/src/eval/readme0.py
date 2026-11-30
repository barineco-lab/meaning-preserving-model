from __future__ import annotations

import glob
import os

from ..run import calib0 as C
from ..run import direct as D
from ..run import ident as I
from . import judge0 as J

OUT = D.REC0
NAME = J.NAME


def load(rel: str):
    p = os.path.join(OUT, rel)
    return I.j_load(p) if os.path.exists(p) else None


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def split_items(items: list[str]) -> list[str]:
    out = []
    for x in items:
        parts = [q for q in x.split("。") if q]
        out.append(f"- {parts[0]}。")
        out += [f"  - {q}。" for q in parts[1:]]
    return out


def notes() -> list[str]:
    L = ["## 記録の訂正と注記", ""]
    es = os.path.join(OUT, "evalsets_20_22")
    if os.path.isdir(es):
        rows, bad = [], []
        for f in sorted(os.listdir(es)):
            for k, v in I.j_load(os.path.join(es, f)).items():
                fails = [n for n, ok in (("縮退なし", v["non_degenerate"]), ("上限", v["upper_bound_ok"]), ("余地", v["headroom_ok"]), ("意味の下限", v["semantic_floor_ok"]), ("順序の判別", v["rho_x_ok"] is not False)) if not ok]
                rows.append([k.replace("|", " "), fmt(v["comparison_g"]), fmt(v["comparison_ce"]), "満たす" if not fails else "不成立"])
                if fails:
                    bad.append(f"{k.replace('|', ' ')} は、{'、'.join(fails)} の基準を満たさない")
        L += ["### 評価の集合の登録の訂正 ( M1 )", "",
              "登録 ( `prereg/config.json` の eval_seed_rule ) では「生成シード 100 の確認を通った集合を全実行で共有する」と定めている。実装は、生成シード 20、21、22 ごとに別の評価の集合を作り ( 集合の SHA-256 は互いに異なる )、比べる値は生成シード 100 の集合の値を使った。",
              "生成シード 20 から 22 の集合で、比べる値と基準を再計算した ( S2 は含めない )。", ""]
        L += table(["集合と生成シード", "比べる値 ( 組 )", "損失", "基準"], rows)
        L += ["基準 ( 縮退なし、上限、余地、意味の下限、参照の順序の判別 ) の結果:", ""] + [f"- {x}" for x in bad] + ([] if bad else ["- 全ての集合で満たす"])
        L += ["", "再実行はしない。判定への影響は次のとおりに記録する。", "",
              "- 排他と全域: 比べる値は生成シード 100 の値と同じ水準で、判定の余裕の内側にある",
              "- 排他の余裕: 獲得した L4 の組の正答率 1.000 に対し、比べる値は 0.945",
              "- 参照: 比べる値と損失が集合ごとに動く ( 組は 0.478 から 0.529 )",
              "- 参照の判定 ( 獲得する学習器が無い ) は、生成シード 22 の第 1 水準の集合が基準を満たさないことを含めて、未確認の範囲として記録する", ""]
    else:
        L += ["### 評価の集合の登録の訂正 ( M1 )", "", "生成シード 20 から 22 の集合の再計算は、未確認の範囲として記録する。", ""]
    L += ["### その他の注記", "",
          "- 全域の除外 ( M3 ): PC2 の全域は、6 番目から 17 番目の格子点で 6 実行の全てが越え、最終の格子点だけ 1 実行が外れた",
          "  - 外れた実行は、生成 12、学習 11。組の正答率 0.94、損失 0.75",
          "  - 同じ実行は参照でも最終の格子点で損失 0.24 に上がった ( 越える )",
          "- 1 実行の上限: L1a4 の 3 実行が、1,800 秒の上限を越えた",
          "  - 実行の時間は 1,812 秒、1,809 秒、1,855 秒。予測は 1,508 秒",
          "  - 記録は complete で、判定に使った",
          "- L1b の汎用部: 前向きの層の中間の幅は 2 × 概念の幅 ( 96 と 192 ) とした ( L0 は 39 )",
          "- 第 3 水準の類の名前: 「偶然の水準」は残余の類で、偶然そのものではない",
          "  - 例: L4 の排他 V1 は、損失 2.15 で、基準 L_h の 0.704 を大きく越える",
          "  - 例: 同じ集合の問いの正答率は 0.74、組の正答率は 0.28",
          "  - 「L_c と区別できない」は、損失の平均が大きく標準誤差も大きい場合の表記",
          "- 負の対照の種: NC1、NC2 の 24 実行は、本実験と同じ生成 20 から 22、学習 0 と 1 で実施した",
          "- PC1: 未実施 ( 1.000 の確認なし )。`pc1.json` に記録",
          ""]
    v = load("verification.json")
    if v:
        L += [f"### 検証", "", f"- 全単体試験: {v['passed']} 件が通った ( 最終の再実行 )", ""]
    return L


def build() -> str:
    L = ["# 段 0 の記録 ( 結び付きの獲得可能性 )", "",
         "工程 A0 の記録と、本実験、対照の結果です。", ""]
    jd0 = load("judge.json")
    if jd0 and jd0.get("connection"):
        L += ["## 結論", ""] + split_items(jd0["connection"])
        L += [f"- {jd0['s4_excl_note']}", "- PC1 は未実施 ( 1.000 の確認なし )。評価の経路は Z2 と PC2 の獲得で部分的に確かめた",
              f"- 負の対照 ( PC2 と L4 の NC1、NC2 ) の獲得は {jd0['control_acquisitions']} / {jd0['control_observations']} 件", f"- {jd0['level_policy']}", ""]
    tm = load("timing.json")
    if tm:
        L += ["## 最上点と測定 ( 手順 1 )", "", f"更新数の下限 U_min は {tm['u_min']:,} です。", ""]
        rows, rows2 = [], []
        for k, v in tm["learners"].items():
            rows.append([k, v["status"], fmt(v.get("t_u"), 4), fmt(v.get("t_eval"), 1)])
            rows2.append([k, fmt(v.get("peak_rss_gib"), 2), fmt(v.get("u_top")), "最終のみ" if v.get("final_only") else "全点"])
        L += table(["学習器", "状態", "1 更新 ( 秒 )", "評価 ( 秒 )"], rows)
        L += table(["学習器", "常駐 ( GiB )", "最上点", "評価の格子点"], rows2)
    z2 = sorted(glob.glob(os.path.join(OUT, "z2", "*.json")))
    if z2:
        L += ["## 過学習の試験 Z2 ( 手順 2 )", ""]
        rows = [[os.path.basename(f)[:-5], fmt(I.j_load(f)["reached_at"]), "通過" if I.j_load(f)["passed"] else "不通過"] for f in z2]
        L += table(["学習器", "正答率 1.0 に達した更新数", "判定"], rows)
    z4 = {n: load(f"z4/{n}.json") for n in ("P1", "L4", "PC2")}
    if all(z4.values()):
        L += ["## 浅い到達の上限 Z4", "", "標識がある問いの正答率の上限 ( ロジスティック回帰と多層分類器の大きい方 ) です。L0 から L3 は P1 の位置ごとの特徴、L4 と PC2 は旗を足した特徴です。", ""]
        rows = [[NAME[t], fmt(z4["P1"][t]["upper"]), fmt(z4["L4"][t]["upper"]), fmt(z4["PC2"][t]["upper"])] for t in J.TASKS]
        L += table(["課題", "P1", "L4 の旗", "PC2 の旗"], rows)
        L += table(["課題", "最頻の答えの割合"], [[NAME[t], fmt(z4["P1"][t]["majority"])] for t in J.TASKS])
    lrs = sorted(glob.glob(os.path.join(OUT, "lr", "*.json")))
    if lrs:
        L += ["## 学習率の選択 ( 手順 3 )", ""]
        rows = []
        for f in lrs:
            r = I.j_load(f)
            rows.append([os.path.basename(f)[:-5], f"{r['eta']:g}", str(r["gate"]), "端" if r["on_edge"] else "内側", str(r["extensions"])])
        L += table(["学習器", "学習率", "ゲートの候補", "最小の位置", "端の拡張"], rows)
    pc = load("pc2_check.json")
    if pc:
        L += ["## PC2 の確認 ( 手順 4 )", "", f"完了した実行は {pc['n_runs']} / 6、状態は {pc['status']} です。", ""]
        if pc.get("tasks"):
            rows = [[NAME[t], "越える" if v["passes_at_final"] else "越えない", fmt(v["first_grid_point"])] for t, v in pc["tasks"].items()]
            L += table(["課題", "最終の格子点で 6 実行の全てが越える", "越え始めた最小の格子点"], rows)
            cmp = J.comparators()
            for t in pc["excluded_tasks"]:
                bad = [(i, x) for i, x in enumerate(pc["tasks"][t]["final"]) if not (x["g"] > cmp[f"{t}|L1"]["g"] and x["ce"] < cmp[f"{t}|L1"]["L_c"])]
                L += [f"{NAME[t]}で越えなかった実行は、並びの {i + 1} 番目 ( 組の正答率 {x['g']:.2f}、損失 {x['ce']:.2f} ) です。" for i, x in bad] + [""]
            L += [f"判定から外す課題: {', '.join(NAME[t] for t in pc['excluded_tasks']) or 'なし'}。g_PC2 = {fmt(pc.get('g_PC2'))}、U_min = {fmt(pc.get('u_min'))}", ""]
    pc1 = load("pc1.json")
    if pc1:
        L += ["## PC1 ( 手順 5 )", "", f"状態: {pc1['status']}。", f"理由: {pc1['reason']}。", f"影響: {pc1['consequence']}。", ""]
    jd = load("judge.json")
    if jd:
        L += ["## 学習器と課題の類 ( 工程 D0 )", ""]
        rows = []
        for k, v in jd["learners"].items():
            for t in J.TASKS:
                r = v["tasks"][t]
                rows.append([k, NAME[t], r["cls"], fmt(r.get("loss_mean")), fmt(r.get("g_mean")), r.get("level3", "-")])
        L += table(["学習器", "課題", "類", "損失の平均", "組の正答率", "第 3 水準の類"], rows)
        if jd.get("controls"):
            L += ["負の対照 ( NC1、NC2 ) の類:", ""]
            rows = []
            for k, v in jd["controls"].items():
                for t in J.TASKS:
                    r = v["tasks"][t]
                    rows.append([k, NAME[t], r["cls"], fmt(r.get("loss_mean")), fmt(r.get("g_mean"))])
            L += table(["対照", "課題", "類", "損失の平均", "組の正答率"], rows)
            L += [f"対照での獲得の数は {jd['control_acquisitions']} / {jd['control_observations']} です。", ""]
        L += ["獲得する学習器の集合と候補:", ""]
        pcx = (load("pc2_check.json") or {}).get("excluded_tasks", [])
        L += table(["課題", "獲得する学習器", "候補"], [[NAME[t], "、".join(jd["acquired"][t]) or "なし", "判定から外す ( PC2 が最終の格子点で越えない )" if t in pcx else jd["candidates"].get(t, "-")] for t in J.TASKS])
        cv = load("curves.json")
        if cv:
            L += ["## 学習曲線 Z1 の要約", "", "最終の格子点の損失の平均と、損失が下がり続けるか ( 最上点と 2 格子点前の 6 実行の平均の差が、差の標準誤差の 1.645 倍以上 ) です。", ""]
            rows = []
            for k, v in cv.items():
                for t in J.TASKS:
                    r = v["tasks"][t]
                    rows.append([k, NAME[t], fmt(r["O1"][-1]), fmt(r["train_m"][-1]), {True: "下がり続ける", False: "下がらない", None: "評価が最終のみ"}[r.get("still_decreasing")]])
            L += table(["学習器", "課題", "損失", "訓練の問い", "損失の推移"], rows)
        L += ["## 段 1 への接続", ""] + split_items(jd.get("connection", [])) + [""]
        if jd.get("false_acquisition"):
            fa = jd["false_acquisition"]
            L += ["## 偽の獲得の上限", "", f"- 数え方: {fa['counting']}", f"- 獲得の数: {fa['acquisitions']}", f"- 上限 ( 学習器 1 つ、12 観測 ): {fa['bound_per_learner']:.3f}", f"- 上限 ( PC2 と L4、24 観測 ): {fa['bound_two_learners']:.3f}", f"- 上限 ( 判定から外した課題を除く、16 観測 ): {fa['bound_without_excluded']:.3f}",
                  f"- {fa['note']}", f"- 種: {fa['seed_note']}", ""]
        if jd.get("level3_pc2"):
            L += ["## 第 3 水準の別報告", "", f"- {jd['level_policy']}", "- PC2 の第 3 水準 ( 対照のシード 6 実行 ) の類: " + "、".join(f"{NAME[t]} {c}" for t, c in jd["level3_pc2"].items()),
                  "- PC2 も排他 V1 で獲得の水準を越えない。L4 の排他の獲得は、第 3 水準へ移らない", ""]
        k20 = load("k20b.json")
        if k20:
            L += ["## K20b 旗の位置単位の検査 ( 登録した K20 の欠陥の補い )", "",
                  "登録した K20 ( 封印の版のまま残す ) は、文書単位の旗の有無と段の出力の対応を見るため、旗の位置にある記号が列挙に無い段の出力を伝える漏れを検出しなかった。K20b は、B0 の変数、旗の位置にある記号の袋、旗の有無から作るロジスティック回帰の正答率を、列挙の段の出力だけを読む部分手順群の一員の正答率と比べる。", ""]
            L += table(["課題", "旗からの分類器", "列挙の段の出力の読み手", "判定"], [[NAME[t], fmt(v["classifier_acc"]), fmt(v["listed_reader_acc"]), "成立" if v["ok"] else "不成立"] for t, v in k20.items()])
            L += [jd["s4_excl_note"], ""]
    L += notes()
    return "\n".join(L)


if __name__ == "__main__":
    open(os.path.join(OUT, "README.md"), "w").write(build())
