from __future__ import annotations

import math
import os
import sys

from ..run import ident as I
from . import judge as J
from . import run as R

Z = J.Z


def conn_condition(r: dict, U: int, cmp: dict) -> dict:
    p = J.point(r, J.main_total(U))
    out = {}
    for t in J.TASKS:
        d = p["S"][t]["all"]
        se = math.sqrt(d["var1"] / d["n_eff"])
        lh = cmp["S"][t]["sets"]["all"]["L_h"]
        out[t] = dict(O1=d["O1"], L_h=lh, SE=se, bound=lh - Z * se, ok=bool(d["O1"] <= lh - Z * se))
    return out


def conn_condition_sb(r: dict, U: int, cmp: dict) -> dict:
    p = J.point(r, J.main_total(U))
    out = {}
    for t in J.TASKS:
        d = p["S"][t]["b"]
        se = math.sqrt(d["var1"] / d["n_eff"])
        lh = cmp["S"][t]["sets"]["b"]["L_h"]
        out[t] = dict(O1=d["O1"], L_h=lh, SE=se, bound=lh - Z * se, ok=bool(d["O1"] <= lh - Z * se))
    return out


def a1(U: int) -> dict:
    cmp = J.comparison()
    r = J.load_run("M1", 100, 100, U, 2)
    assert r is not None, "工程 A1 の実行が未完了"
    conn = conn_condition(r, U, cmp)
    return dict(U=U, run=dict(cond=r["cond"], seconds=r["seconds"], peak_rss_gib=r["peak_rss_gib"]), connection=conn, record_Sb_connection=conn_condition_sb(r, U, cmp),
                inputs=[t for t, v in conn.items() if v["ok"]], all_failed=bool(not any(v["ok"] for v in conn.values())))


def a2(U: int) -> dict:
    cmp = J.comparison()
    r = J.load_run("PC1", 100, 100, U, 3)
    assert r is not None, "工程 A2 の実行が未完了"
    main = J.point(r, J.main_total(U))
    last = J.point(r, 3 * U)
    i_rows, ii_rows = {}, {}
    for t in J.TASKS:
        lh = cmp["S"][t]["sets"]["b"]["L_h"]
        o1 = main["S"][t]["b"]["O1"]
        i_rows[t] = dict(O1=o1, L_h=lh, ok=bool(o1 < lh))
        d = last["C"][t]
        se = math.sqrt(d["var1"] / d["n_eff"])
        lhc = cmp["C"][t]["L_h"]
        ii_rows[t] = dict(O1=d["O1"], L_h=lhc, SE=se, bound=lhc - Z * se, ok=bool(d["O1"] <= lhc - Z * se), required=bool(t != "excl"))
    c_main = {t: dict(O1=main["C"][t]["O1"], O2=main["C"][t]["O2"], O3=main["C"][t]["O3"], **({"key": {k: main["C"][t]["key"][k] for k in ("O1", "O2", "O3")}} if t == "ref" else {})) for t in J.TASKS}
    ok = bool(all(v["ok"] for v in i_rows.values()) and all(v["ok"] for v in ii_rows.values() if v["required"]))
    return dict(U=U, run=dict(cond=r["cond"], seconds=r["seconds"], peak_rss_gib=r["peak_rss_gib"]), check_i_main_S_b_O1_below_L_h=i_rows, check_ii_end_C_O1=ii_rows,
                record_iii_main_C=c_main, passed=ok)


if __name__ == "__main__":
    U = int(sys.argv[2])
    if sys.argv[1] == "a1":
        res = a1(U)
        I.j_save(os.path.join(R.REC, "a1.json"), res)
        print({t: (round(v["O1"], 3), round(v["bound"], 3), v["ok"]) for t, v in res["connection"].items()}, res["inputs"], res["all_failed"])
    else:
        res = a2(U)
        I.j_save(os.path.join(R.REC, "a2.json"), res)
        print(res["passed"], {t: v["ok"] for t, v in res["check_i_main_S_b_O1_below_L_h"].items()}, {t: v["ok"] for t, v in res["check_ii_end_C_O1"].items()})
