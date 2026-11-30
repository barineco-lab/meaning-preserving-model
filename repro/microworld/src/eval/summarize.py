import json
import os

import numpy as np
import torch

from ..model.model import Model

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "records", "eval_check")
TASKS = ("zen", "excl", "ref")
NAME = dict(zen="全域", excl="排他", ref="参照")
SPEC = {
    "zen|L1": dict(B0=(0.333, 0.00), B1=(0.369, 0.00), B1X=(0.630, 0.18), S2=(0.330, 0.00), cmp_g=0.516, cmp_ce=0.315, members=8, removed=3, member_best=(0.816, 0.52), pw=0.5680),
    "zen|V3": dict(B0=(0.333, 0.00), B1=(0.358, 0.00), B1X=(0.626, 0.18), S2=(0.334, 0.00), cmp_g=0.509, cmp_ce=0.309, members=8, removed=3, member_best=(0.817, 0.51), pw=0.5610),
    "excl|L1": dict(B0=(0.500, 0.08), B1=(0.472, 0.22), S2=(0.358, 0.00), cmp_g=0.952, cmp_ce=0.036, members=75, removed=52, member_best=(0.976, 0.95), pw=0.9742),
    "excl|V1": dict(B0=(0.486, 0.07), B1=(0.505, 0.26), S2=(0.334, 0.00), cmp_g=0.949, cmp_ce=0.040, members=75, removed=52, member_best=(0.975, 0.95), pw=0.9719),
    "ref|L1": dict(B0=(0.500, 0.00), B1=(0.511, 0.17), S2=(0.504, 0.01), cmp_g=0.520, cmp_ce=0.439, members=3, removed=4, member_best=(0.755, 0.52), pw=0.5720),
    "ref|V1": dict(B0=(0.500, 0.00), B1=(0.501, 0.16), S2=(0.500, 0.00), cmp_g=0.500, cmp_ce=0.444, members=3, removed=4, member_best=(0.750, 0.50), pw=0.5520),
}
LIMITS = dict(zen=(0.515, 0.186), excl=(0.513, 0.273), ref=(0.518, 0.526))


def load() -> dict:
    out = {}
    for t in TASKS:
        p = os.path.join(OUT, f"{t}.json")
        if os.path.exists(p):
            out.update(json.load(open(p)))
    return out


def chosen(e: dict) -> dict | None:
    return e["trials"][e["chosen"]] if e.get("chosen") is not None else None


def fmt(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


SPEC0 = {"zen|L1": (0.502, 0.314, 0.687, 0.554), "zen|V3": (0.494, 0.316, 0.696, 0.546), "excl|L1": (0.945, 0.042, 0.701, 0.9741),
         "excl|V1": (0.945, 0.040, 0.704, 0.9741), "ref|L1": (0.494, 0.441, 0.693, 0.546), "ref|V1": (0.483, 0.445, 0.693, 0.535)}


def model_record() -> dict:
    m = Model("plain", 0)
    return dict(n_params=m.n_params(), max_t=104)


def run() -> None:
    res = load()
    out = dict(model=model_record(), sets={})
    lines = []
    for key, e in res.items():
        t = chosen(e)
        last = e["trials"][-1]
        crit = (t or last)["criteria"]
        pop = (t or last)["population"]
        cw = e.get("comparison_with_comprehensive")
        status = e["status"]
        if cw and status == "採用" and (cw["g"] >= 1.0 or not cw["headroom_ok"]):
            status = "評価から外す ( 包括の読み手が全問に正答し、余地が無い )"
        out["sets"][key] = dict(status=status, trials=len(e["trials"]), chosen_seed=(t or {}).get("generation_seed"), n_eval_groups=crit["n_groups"],
                                n_eval_questions=crit["n"], comparison=crit["comparison"], headroom=crit["headroom"], upper_bound=crit["upper_bound"],
                                non_degenerate=crit["non_degenerate"], semantic_floor=crit["semantic_floor"], rho_x=crit.get("rho_x"),
                                population=dict(comparison=pop["comparison"], headroom=pop["headroom"], upper_bound_ok=pop["upper_bound_ok"]),
                                members=(t or last)["members"], removed=(t or last)["removed"], best_member=(t or last)["best_member"],
                                n_fit_groups=e["n_fit_groups"], max_len=(t or last)["max_len"], seconds=e["seconds"],
                                comparison_with_comprehensive=e.get("comparison_with_comprehensive"),
                                L_h=min([e["readers"][k]["ce"] for k in ("B0", "B1", "B1X") if k in e["readers"]] + ([(t or last)["s2"]["min_ce"]] if (t or last).get("s2") else [])))
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), ensure_ascii=False, indent=1, default=float)
    write_readme(res, out)
    print(json.dumps({k: (v["status"], v["trials"]) for k, v in out["sets"].items()}, ensure_ascii=False))


def wb(p: float, n: int) -> float:
    return 1.645 * (max(p * (1 - p), 0.0) / max(n, 1)) ** 0.5


def lab(key: str) -> str:
    t, v = key.split("|")
    return f"{NAME[t]} {v}"


def write_readme(res: dict, out: dict) -> None:
    L = ["# 評価の識別力の確認 ( 工程 A の最初の段、学習を伴わない部分 )", "",
         "評価の識別力の確認の記録です。\n\n- 範囲: 評価識別力および校正基準の確認と、学習を伴わない部分\n- 生成器: 本実装の生成器", "",
         "実行するコマンド:", "", "```text", "python3 -m src.eval.run_eval_check ref", "python3 -m src.eval.run_eval_check excl", "python3 -m src.eval.run_eval_check zen", "python3 -m src.eval.summarize", "```", "",
         "生成物は、課題ごとの JSON と、集計の summary です。", "",
         "## 集合の判定", "",
         "| 集合 | 状態 | 試行 | 採用した生成シード | 評価の組 | 標識がある問い |", "|---|---|---|---|---|---|"]
    for k, v in out["sets"].items():
        L.append(f"| {lab(k)} | {v['status']} | {v['trials']} | {v['chosen_seed']} | {v['n_eval_groups']} | {v['n_eval_questions']} |")
    L += ["", "基準の判定 ( 採用した試行 ):", "", "| 集合 | 縮退なし | 上限 | 余地 | 意味の下限 | 順序の判別 |", "|---|---|---|---|---|---|"]
    yn = lambda b: "満たす" if b else "不成立"
    for k, v in out["sets"].items():
        rho = yn(v["rho_x"]["ok"]) if v["rho_x"] else "-"
        L.append(f"| {lab(k)} | {yn(v['non_degenerate'])} | {yn(all(x['ok'] for x in v['upper_bound'].values()))} | {yn(v['headroom']['ok'])} | {yn(v['semantic_floor']['ok'])} | {rho} |")
    L += ["", "## 読み手の値と基準値", "", "今回の値 ( 標識がある問いの正答率、組の正答率 ) です。", "", "| 集合 | 読み手 | 問い | 組 |", "|---|---|---|---|"]
    diffs = []
    for k, e in res.items():
        if k not in SPEC:
            continue
        rd = e["readers"]
        for r in ("B0", "B1", "B1X"):
            if r in SPEC[k] and r in rd:
                sm, sg = SPEC[k][r]
                L.append(f"| {lab(k)} | {r} | {rd[r]['m']:.3f} | {rd[r]['g']:.2f} |")
                diffs.append(f"| {lab(k)} | {r} | {rd[r]['m'] - sm:+.3f} | {rd[r]['g'] - sg:+.2f} |")
        s2 = chosen(e) and chosen(e)["s2"]
        if s2 and "S2" in SPEC[k]:
            L.append(f"| {lab(k)} | S2 ( 最良の乱数 ) | {s2['best_m']:.3f} | {s2['best_g']:.2f} |")
            diffs.append(f"| {lab(k)} | S2 | {s2['best_m'] - SPEC[k]['S2'][0]:+.3f} | {s2['best_g'] - SPEC[k]['S2'][1]:+.2f} |")
    L += ["", "基準値との差 ( 今回 − 基準 ):", "", "| 集合 | 読み手 | 問いの差 | 組の差 |", "|---|---|---|---|"] + diffs
    L += ["", "比べる値と余地 ( 包括の読み手を含む ):", "", "| 集合 | 比べる値 ( 組 ) | 損失の最小 | p + 2w |", "|---|---|---|---|"]
    d2 = []
    for k, v in out["sets"].items():
        if k in SPEC:
            cw = v.get("comparison_with_comprehensive") or {}
            c = dict(g=cw.get("g", v["comparison"]["g"]), ce=cw.get("ce", v["comparison"]["ce"]))
            pw = cw.get("p_plus_2w", v["headroom"]["p_plus_2w"])
            L.append(f"| {lab(k)} | {c['g']:.3f} | {c['ce']:.3f} | {pw:.4f} |")
            d2.append(f"| {lab(k)} | {c['g'] - SPEC[k]['cmp_g']:+.3f} | {c['ce'] - SPEC[k]['cmp_ce']:+.3f} | {pw - SPEC[k]['pw']:+.4f} |")
    L += ["", "基準値との差 ( 今回 − 基準 ):", "", "| 集合 | 比べる値の差 | 損失の差 | p + 2w の差 |", "|---|---|---|---|"] + d2
    L += ["", "段 0 の基準値との差 ( 比べる値、L_c、L_h、p + 2w の 4 値を同じ桁に丸めて比べる ):", "", "| 集合 | 4 値の差の最大 | 判定 |", "|---|---|---|"]
    for k, sp in SPEC0.items():
        v = out["sets"][k]
        cw = v.get("comparison_with_comprehensive") or {}
        mine = (cw.get("g", v["comparison"]["g"]), cw.get("ce", v["comparison"]["ce"]), v["L_h"], cw.get("p_plus_2w", v["headroom"]["p_plus_2w"]))
        dif = [round(a, 3 if i < 3 else 4) - b for i, (a, b) in enumerate(zip(mine, sp))]
        L.append(f"| {lab(k)} | {max(abs(d) for d in dif):.4f} | {'一致' if all(abs(d) < 1e-9 for d in dif) else '差あり'} |")
    L += ["", "部分手順群の一員の数と、除いた数 ( 母集団の値で、標識がある問いの不一致が 0 件 ):", "", "| 集合 | 一員 ( B1 と B1x を含む ) | 除いた数 | 基準の一員 | 基準の除いた数 |", "|---|---|---|---|---|"]
    for k, v in out["sets"].items():
        if k in SPEC:
            extra = 1 + (1 if k.startswith("zen") else 0)
            L.append(f"| {lab(k)} | {v['members'] + extra} | {v['removed']} | {SPEC[k]['members']} | {SPEC[k]['removed']} |")
    L += ["", "## 収束 ( N* )", "", "学習用の組の数を倍にしたときの、比べる値の変化です。基準は、問いの正答率と組の正答率の変化が二項の幅の半分未満、損失の変化が 0.5 の二項の幅の半分未満です。", "",
          "| 集合 | 学習用の組 | 問いの変化 | 組の変化 | 損失の変化 | 基準 |", "|---|---|---|---|---|---|"]
    for k, e in res.items():
        cv = e.get("convergence") or []
        ch = chosen(e) or e["trials"][-1]
        n, ng = ch["criteria"]["n"], ch["criteria"]["n_groups"]
        for c in cv[1:]:
            d = c["delta"]
            ok = abs(d["m"]) <= wb(c["m"], n) / 2 and abs(d["g"]) <= wb(c["g"], ng) / 2 and abs(d["ce"]) <= wb(0.5, n) / 2
            note = "満たす" if ok else "超える"
            if k.startswith("excl"):
                note = "倍にできない ( 学習用の全て )"
            L.append(f"| {lab(k)} | {c['n_groups']} | {d['m']:+.3f} | {d['g']:+.3f} | {d['ce']:+.3f} | {note} |")
    L += ["", "## O7 の参照値 ( 窓 k の読み手の層別の差 )", "", "| 集合 | 窓 k | Δ | 幅 | 判定 |", "|---|---|---|---|---|"]
    for k, e in res.items():
        o = e.get("o7_reference")
        if o:
            for kk, v in o["k"].items():
                L.append(f"| {lab(k)} | {kk} | {v['delta']:.3f} | {v['w']:.3f} | {v['verdict']} |")
    m = out["model"]["n_params"]
    L += ["", "## 規模と文書の長さ", "", f"- パラメータ数 ( 種なし ): {m['合計']:,} ( 位置の埋め込みの最大長 104 )", "- 評価の文書の最大長は `summary.json` の `max_len` に記録した",
          "", "## 内容の組の数 ( 問いを除く )", "", "| 集合 | 総数 | 評価用 | 学習用 | 受理用 |", "|---|---|---|---|---|"]
    for k, e in res.items():
        cc = e["content_count"]
        if cc.get("total"):
            L.append(f"| {lab(k)} | {cc['total']:,} | {cc['eval']:,} | {cc['train']:,} | {cc['acceptance']:,} |")
        else:
            L.append(f"| {lab(k)} | 式で表す ( 列の数が大きい ) | - | - | - |")
    open(os.path.join(OUT, "README.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    run()
