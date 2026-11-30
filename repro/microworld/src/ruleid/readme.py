from __future__ import annotations

import os

from ..run import ident as I
from . import run as RN

OUT = RN.OUT
FAM_ORDER = ("T2", "T2m", "TH", "THm")
FAM_NAME = dict(T2="表 ( 特徴 2 個まで。標識は特徴の一つ )", T2m="表 ( 標識 + 特徴 2 個まで )", TH="閾値 ( 特徴 1 個 )", THm="閾値 ( 標識 + 特徴 1 個 )")
NAME = RN.NAMES
SYM = {True: "同定", False: "不一致", None: "規則なし"}


def load(task: str) -> dict:
    return I.j_load(os.path.join(OUT, f"{task}.json"))


def verdict(ev) -> str:
    return SYM[None] if ev is None else SYM[ev["identified"]]


def rng(v, nd=3) -> str:
    return f"{v[0]:.{nd}f}-{v[1]:.{nd}f}"


def fmt_dist(fam: dict, evals: list[str]) -> str:
    cells = [f"{fam['n_consistent']:>6d}", f"{fam['best_fit']:.3f}"]
    for e in evals:
        ev = fam["evals"][e]
        if ev is None:
            cells.append(f"{e}:{SYM[None]}")
        else:
            cells.append(f"{e}:{verdict(ev)} 一致差 {rng(ev['mismatch'])} 既見の一致差 {rng(ev['mismatch_seen'])} 最小値 {rng(ev['min_an_ay'])} O3 {rng(ev['O3'])} 未見 {ev['unseen_max']:.3f}")
    return "  ".join(cells)


def stage_table(res: dict, evals: list[str]) -> list[str]:
    L = []
    for fk in FAM_ORDER:
        L += [f"### {FAM_NAME[fk]}", "", "```text", "段       標識の対  規則の数  最良の一致  評価の集合ごとの判定"]
        for key, d in res["stages"].items():
            st, pr = key.split("|")
            L.append(f"{d['label']:<8} {'含む' if pr == 'paired' else '含まない':<7} " + fmt_dist(d["families"][fk], evals))
        L += ["```", ""]
    return L


def first_step(res: dict, fk: str, pr: str, evals: list[str], need: list[str], key: str = "identified") -> dict:
    steps = [(k, v) for k, v in res["ladder"].items() if k.endswith(pr)]
    out = dict(identified=None, empty=None)
    for k, v in steps:
        fam = v["families"][fk]
        if out["empty"] is None and fam["n_consistent"] == 0:
            out["empty"] = v["step"]
        if out["identified"] is None and fam["n_consistent"] > 0 and all(fam["evals"][e][key] for e in need):
            out["identified"] = v["step"]
    return out


def ladder_table(res: dict, evals: list[str]) -> list[str]:
    L = []
    for fk in FAM_ORDER:
        L += [f"### {FAM_NAME[fk]}", "", "```text", "段階  標識の対  規則の数  最良の一致  評価の集合ごとの判定 ( 範囲 )"]
        for k, d in res["ladder"].items():
            si, pr = k.split("|")
            L.append(f"{si:>2}    {'含む' if pr == 'paired' else '含まない':<7} " + fmt_dist(d["families"][fk], evals))
        L += ["```", ""]
    return L


def steps_list(res: dict) -> list[str]:
    seen = {}
    for k, d in res["ladder"].items():
        seen.setdefault(int(k.split("|")[0]), d["step"])
    return ["```text"] + [f"段階 {i}: {n}" for i, n in sorted(seen.items())] + ["```"]


def minimal_summary(tasks: dict) -> list[str]:
    L = ["```text", "判断  標識の対  族    全て一致する最小の段階 ( C と鍵 )  同 ( Sb も )  既見の値だけで全て一致する最小の段階 ( C と鍵 )  規則が空になる最小の段階"]
    for t, res in tasks.items():
        evs = ["C", "Ck"] if t == "ref" else ["C"]
        evs_all = ["Sb"] + evs
        for pr in ("single", "paired"):
            for fk in FAM_ORDER:
                a = first_step(res, fk, pr, evs, evs)
                b = first_step(res, fk, pr, evs, evs_all)
                steps = {k.split("|")[0]: v["step"] for k, v in res["ladder"].items()}
                idx = lambda name: "なし" if name is None else str([i for i, n in steps.items() if n == name][0])
                c = first_step(res, fk, pr, evs, evs, "identified_on_seen")
                L.append(f"{NAME[t]}  {'含む' if pr == 'paired' else '含まない':<7} {fk:<4}  {idx(a['identified']):<6} {idx(b['identified']):<6} {idx(c['identified']):<6} {idx(a['empty'])}")
    return L + ["```"]


def disagreement_listing(tasks: dict) -> list[str]:
    L = []
    for t, res in tasks.items():
        L += [f"### {NAME[t]}", ""]
        for key in ("simple|single", "complex|single"):
            d = res["stages"][key]
            for fk in ("T2", "T2m"):
                ev = d["families"][fk]["evals"]["C"]
                if ev is None or not ev["disagreeing_examples"]:
                    continue
                L += [f"{d['label']}の分布で矛盾しない規則 ( {FAM_NAME[fk]} ) のうち、複合の評価の集合 C で意味の読み手と一致しない類 ( 不一致の規則 {ev['n_disagree']} 件、一致しない類 {ev['n_classes']} 個 ):", "", "```text"]
                for x in ev["disagreeing_examples"]:
                    L.append(f"規則数 {x['n_rules']:>4}  標識あり {x['a_y']:.3f}  標識なし {x['a_n']:.3f}  不一致 {x['mismatch']:.3f}  例: {x['example']}")
                L += ["```", ""]
    return L


def consistent_listing(tasks: dict) -> list[str]:
    L = []
    for t, res in tasks.items():
        L += [f"### {NAME[t]}", ""]
        for key in ("simple|single", "complex|single"):
            d = res["stages"][key]
            for fk in FAM_ORDER:
                fam = d["families"][fk]
                if not fam["n_consistent"]:
                    continue
                L += [f"{d['label']}の分布で矛盾しない規則 ( {FAM_NAME[fk]}、{fam['n_consistent']} 件 ) のうち、標本 A と B の一致が高い規則:", "", "```text"]
                L += [f"一致 {x['fit']:.4f}  {x['rule']}" for x in fam["consistent_examples"]]
                L += ["```", ""]
    return L


def universe_table(tasks: dict) -> list[str]:
    L = ["```text", "判断  候補  定数  読み手の出力と同値  別名  採用"]
    for t, res in tasks.items():
        u = res["universe"]
        alias = sum(len(v) for v in u["aliases"].values())
        L.append(f"{NAME[t]}  {u['n_candidates']:>4}  {len(u['constant']):>4}  {len(u['reader_equivalent']):>14}  {alias:>4}  {len(u['names']):>4}")
    L.append("```")
    return L


def equivalents(tasks: dict) -> list[str]:
    L = []
    for t, res in tasks.items():
        u = res["universe"]
        by: dict = {}
        for n, outs in u["reader_equivalent"].items():
            by.setdefault(",".join(outs), []).append(n)
        L += [f"### {NAME[t]}", "", "```text"]
        for outs, ns in by.items():
            L.append(f"読み手の出力 {outs}: " + "; ".join(ns[:4]) + (f" ほか {len(ns) - 4} 件" if len(ns) > 4 else ""))
        L += ["```", ""]
    return L


def build(text_head: str, text_summary: str, text_tail: str) -> str:
    tasks = {t: load(t) for t in ("zen", "excl", "ref")}
    L = [text_head, text_summary]
    L += ["## 特徴の数", ""] + universe_table(tasks) + [""]
    L += ["読み手の出力と同じ分割を作る特徴は、族から除きました。", ""] + equivalents(tasks)
    L += ["## 段ごとの同定の判定", "", "各行は、その段の学習の分布から取った 5,000 文書の標本 A で表を作り、同じ分布の別の標本 B で一致が 0.99 以上の規則を数えます。判定の欄は、矛盾しない規則の全てが評価の集合で意味の読み手と一致するか ( 一致差が 0.01 以下 )、一致しない規則が残るか、矛盾しない規則が無いかを示します。", ""]
    for t, res in tasks.items():
        evs = ["Sb", "C", "Ck"] if t == "ref" else ["Sb", "C"]
        L += [f"## {NAME[t]}: 段ごとの表", ""] + stage_table(res, evs)
    L += ["## 段階の探索", "", "複合の段の生成器の範囲を、次の段階で一つずつ広げました。段階 0 は単文の段の分布に当たり、最後の段階は複合の段の分布に近い範囲です。", ""]
    for t, res in tasks.items():
        evs = ["Sb", "C", "Ck"] if t == "ref" else ["Sb", "C"]
        L += [f"### {NAME[t]}の範囲", ""] + steps_list(res) + [""]
        L += [f"## {NAME[t]}: 段階ごとの表", ""] + ladder_table(res, evs)
    L += ["## 段階の探索の要約", ""] + minimal_summary(tasks) + [""]
    L += ["## 矛盾しない規則の例", ""] + consistent_listing(tasks)
    L += ["## 一致しない規則の列挙", ""] + disagreement_listing(tasks)
    L += [text_tail]
    return "\n".join(L)


if __name__ == "__main__":
    def _opt(name: str) -> str:
        p = os.path.join(OUT, name)
        return open(p).read() if os.path.exists(p) else ""
    open(os.path.join(OUT, "README.md"), "w").write(build(_opt("head.md"), _opt("summary.md"), _opt("tail.md")))
