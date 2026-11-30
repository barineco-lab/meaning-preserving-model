from __future__ import annotations

import os

from ..run import calib0 as C
from ..run import direct as D
from ..run import ident as I
from . import classify0 as CL
from . import judge0 as J

NAME = J.NAME


def pc2_level3() -> dict:
    cmp, b1 = J.comparators(), J.b1_acc()
    runs = J.runs_of("PC2", 1, gens=(10, 11, 12), trains=(10, 11))
    out = {}
    for t in J.TASKS:
        fin = [r["level3_final"][f"{t}|{J.LEVEL3[t]}"] for r in runs]
        out[t] = CL.classify(fin, cmp[f"{t}|L3"], t, hint_acc=b1[t])["cls"] if len(fin) > 1 else "未完了"
    return out


def false_acquisition(jd: dict, excluded: list[str]) -> dict:
    per_learner = len(J.TASKS) * 2 * 2
    n_two = 2 * per_learner
    n_ex = 2 * (len(J.TASKS) - len(excluded)) * 2 * 2
    return dict(counting="学習器 1 つあたり 12 観測 ( 3 課題 × 観測 2 × 対照 2 )。PC2 と L4 で 24 観測。判定から外した課題を除くと 16 観測",
                acquisitions=jd["control_acquisitions"], bound_per_learner=3 / per_learner, bound_two_learners=3 / n_two, bound_without_excluded=3 / n_ex,
                note="上限は、観測が全て獲得でないときの片側 95% の上限 ( 3 / 観測数 )。獲得の判定は、組の正答率と損失の両方を要する",
                seed_note="負の対照の実行は、本実験と同じ生成シード 20 から 22、学習シード 0 と 1 で実施した")


def connection(jd: dict, cv: dict, pc: dict) -> list[str]:
    ex = pc.get("excluded_tasks", [])
    lines = []
    for t in J.TASKS:
        if t in ex:
            lines.append(f"{NAME[t]}: PC2 が最終の格子点で 6 実行の全てを越えず ( 1 実行の最終の格子点の跳ね )、判定から外す。学習器の類は参考の記録")
            continue
        acq = jd["acquired"][t]
        cand = jd["candidates"][t]
        if not acq:
            nodec, unknown, partial = [], [], []
            for k, v in cv.items():
                if k.startswith(("PC2", "L4NC")) or "NC" in k:
                    continue
                sd = v["tasks"][t].get("still_decreasing")
                cls = jd["learners"][k]["tasks"][t]["cls"]
                if cls == "部分的な獲得":
                    partial.append(k)
                elif sd is None:
                    unknown.append(k)
                elif not sd:
                    nodec.append(k)
            s = f"{NAME[t]}: 獲得する学習器が無く、{cand}。損失が下がり続けない学習器 ( {'、'.join(nodec)} ) の範囲で、機構の不足の側"
            if unknown:
                s += f"。{'、'.join(unknown)} は評価が最終の格子点だけで学習曲線が未測定のため、予算の不足を否定できない"
            if partial:
                s += f"。{'、'.join(partial)} は部分的な獲得で、量か規模の追加実験を対象として記録する"
            s += "。S0 は、最上点以内、s = 4 以下の範囲の記述"
            lines.append(s)
        else:
            lines.append(f"{NAME[t]}: 獲得する学習器は {'、'.join(acq)} だけで、{cand}。段 1 を行わず、記録する。L4 で行う段 1 は基準からの逸脱のため記録する")
    return lines


def annotate() -> dict:
    jp = os.path.join(D.REC0, "judge.json")
    jd = I.j_load(jp)
    cv = I.j_load(os.path.join(D.REC0, "curves.json"))
    pc = I.j_load(os.path.join(D.REC0, "pc2_check.json"))
    ex = pc.get("excluded_tasks", [])
    jd["excluded_tasks"] = {t: "PC2 の 6 実行の 1 実行 ( 生成 12、学習 11 ) が、最終の格子点だけ組 0.94、損失 0.75 で越えない。他の 17 格子点では 6 実行の全てが越える" for t in ex}
    jd["candidates_note"] = {t: "判定から外す ( 参考の値 )" for t in ex}
    jd["level_policy"] = "獲得は第 1 水準の O1、O2 で判定する。第 3 水準の類は別報告で、判定に使わない。類の名前は、残余の分類で、偶然そのものではない場合がある"
    jd["level3_pc2"] = pc2_level3()
    k20 = I.j_load(os.path.join(D.REC0, "k20b.json")) if os.path.exists(os.path.join(D.REC0, "k20b.json")) else None
    jd["s4_excl_note"] = "排他の S4 は登録した規則による判定であり、旗が答えを局所に与えたため、照合の一部の手掛かりから残りを学ぶという S4 の機構は排他で示されない"
    jd["k20b"] = k20
    jd["false_acquisition"] = false_acquisition(jd, ex)
    jd["connection"] = connection(jd, cv, pc)
    I.j_save(jp, jd)
    return jd


if __name__ == "__main__":
    j = annotate()
    print(j["level3_pc2"], j["false_acquisition"]["bound_two_learners"])
    print("\n".join(j["connection"]))
