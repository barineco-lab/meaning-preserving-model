"""工程 D ( 照合と記録。学習 0 回 ): 主の観測 ( MMU と MM の 6 対 ) の保存した答えから、残余、水準の判定、対の差の分類と較正、効果の成分、次の段を作る。"""
from __future__ import annotations

import itertools
import json
import math
import os
import pickle
import sys

import numpy as np

from ..curriculum import run as R
from ..curriculum.sampler import StageSampler
from ..r1 import cands as CD
from ..r1 import final as F1
from ..r1 import kd as KD
from ..r1 import match as MT
from ..r1 import residual as RS
from ..run import ident as I
from ..world import vocab as V
from . import arms as A
from . import level as LV

MID_PRE = 2 * A.U_STAGE + 6400
MID_END = 2 * A.U_STAGE + A.U_M
TAU_REF_KEY = "ref"


def canon(x: str) -> str:
    return V.VARIANT_BACK.get(x, x)


def load_run(rid: str) -> tuple[dict, dict]:
    rec = I.j_load(os.path.join(A.WORK, "runs", rid + ".json"))
    arrays = dict(np.load(os.path.join(A.WORK, "answers", rec["answers_file"])))
    return rec, arrays


def role_acc(pred: np.ndarray, y: np.ndarray, role: np.ndarray, marked: np.ndarray) -> dict:
    ok = pred == y
    out = {"全体": float(ok.mean())}
    for r in sorted(set(role)):
        m = role == r
        out[f"役割={r}"] = float(ok[m].mean())
        out[f"役割={r}|標識あり"] = float(ok[m & marked].mean()) if (m & marked).any() else None
        out[f"役割={r}|標識なし"] = float(ok[m & ~marked].mean()) if (m & ~marked).any() else None
    return out


def train_flags(task: str) -> dict:
    es = R.adapt_sets()[("mid", task)]
    role = np.array([it.role for it in es.items])
    if task == "ref":
        present = np.array([it.role == "none" and canon(it.meta["qp"]) in {canon(a) for a, _ in it.meta["seq"]} for it in es.items])
        layer = np.where(role == "none", np.where(present, "N", "N0"), "O")
    else:
        layer = role.copy()
    return dict(es=es, role=role, layer=layer)


def layer_acc(pred: np.ndarray, es, layer: np.ndarray) -> dict:
    ok = pred == es.y
    out = {}
    for l in sorted(set(layer)):
        m = layer == l
        out[l] = dict(n=int(m.sum()), acc=float(ok[m].mean()), acc_marked=float(ok[m & es.marked].mean()) if (m & es.marked).any() else None,
                      acc_unmarked=float(ok[m & ~es.marked].mean()) if (m & ~es.marked).any() else None)
    return out


def wdiff(a: float, na: int, b: float, nb: int) -> float:
    return MT.Z * math.sqrt(a * (1 - a) / na + b * (1 - b) / nb)


def t_values(a_n: float, n_n: int, a_o: float, n_o: int, best_rule: float) -> dict:
    """T1 ( 層 N の外れ: a_N が a_O より低く、差が幅を越える ) と T2 ( 単文の規則との合致が R との合致を、同じ形の幅だけ越える )。判定の外の記録。"""
    t1 = bool(a_o - a_n > wdiff(a_n, n_n, a_o, n_o))
    t2 = bool(best_rule - a_n > wdiff(best_rule, n_n, a_n, n_n))
    return dict(T1=t1, T2=t2, a_N=a_n, a_O=a_o, best_simple_rule_match=best_rule)


def best_simple_rule(rules_pred: np.ndarray, learner: np.ndarray) -> tuple[float, int]:
    if rules_pred.shape[1] == 0:
        return 0.0, -1
    m = (rules_pred == learner[:, None]).mean(0)
    j = int(m.argmax())
    return float(m[j]), j


def sm_layers(task: str, arr: dict, tot: int, sets: dict, cache: RS.Cache) -> dict:
    es = sets["M"][task]
    lp = arr[f"{tot}|M|{task}"]
    pred = lp.argmax(1)
    role = np.array([it.role for it in es.items])
    out = dict(acc=role_acc(pred, es.y, role, es.marked))
    if task == "ref":
        out["values"] = LV.layer_values(pred, es.y, role, es.marked)
        d = cache.task(task)
        uni = d["uni"]
        sm = uni.idx("Sm")
        n_idx = sm[uni.role[sm] == "none"]
        local_n = np.where(role == "none")[0]
        lp_u = RS.universe_lp(uni, RS.local_indices(task, sets), arr, tot, task)
        learner = lp_u.argmax(1)[n_idx]
        best, j = best_simple_rule(d["rules"]["simple"]["pred"][n_idx], learner)
        v = out["values"]
        out["T"] = t_values(v["a_N"], v["n_N"], v["a_O"], v["n_later"] + v["n_earlier"], best)
        out["T"]["best_rule"] = d["rules"]["simple"]["names"][j] if j >= 0 else None
    return out


def train_layers(task: str, arr: dict, tot: int, flags: dict) -> dict:
    lp = arr[f"{tot}|adapt:mid|{task}"]
    return layer_acc(lp.argmax(1), flags["es"], flags["layer"])


def build() -> dict:
    sets = R.eval_sets()
    t_reg = KD.load_t()
    tau = I.j_load(os.path.join(A.R1_REC, "tau.json"))
    cache = RS.Cache(t_reg)
    with open(os.path.join(A.WORK, "..", "r1", "pairs.pkl"), "rb") as f:
        pairs = pickle.load(f)
    tau_ref = tau["ref"]["tau"]
    recs, arrs = {}, {}
    for arm in A.ARMS:
        for g, t in A.MAIN:
            rid = A.run_id(arm, "c", g, t)
            recs[rid], arrs[rid] = load_run(rid)
    c0, _ = (I.j_load(os.path.join(A.WORK, "runs", A.run_id("MM", "c0", 20, 0) + ".json")), None)
    out = dict(spec=dict(repo="meaning-preserving-model", stage="r2-predication-unit"), tau={t: tau[t]["tau"] for t in A.JUDGED}, tau_ref=tau_ref, runs={}, layers={}, pairs_of_runs=[])
    # 検査 KD3 ( 工程 C0 )、KD8 ( KU8 )、KD9
    out["KD3_C0"] = F1.reproduction(c0)
    out["KU8"] = ku8(recs)
    out["KD9"] = F1.kd9(recs)
    out["KD7"] = kd7(recs)
    rows_by_run = {}
    inputs = {}
    flags = {t: train_flags(t) for t in A.JUDGED}
    out["train_flag_counts"] = {t: {l: int((flags[t]["layer"] == l).sum()) for l in sorted(set(flags[t]["layer"]))} for t in A.JUDGED}
    levels = {arm: [] for arm in A.ARMS}
    for rid, rec in recs.items():
        arr = arrs[rid]
        res = RS.run_points(rec, arr, cache, tau, {}, sets, pairs, tasks=A.JUDGED)
        col = {t: RS.collapse(None, arr, rec, cache, sets, t) for t in A.JUDGED}
        inp = RS.run_inputs(rec, res, col, tau)
        rows_by_run[rid] = dict(arm=rec["arm"], **inp)
        lay = {}
        for task in A.JUDGED:
            lay[task] = dict(sm={str(tot): sm_layers(task, arr, tot, sets, cache) for tot in (MID_PRE, MID_END)}, train={str(tot): train_layers(task, arr, tot, flags[task]) for tot in (MID_PRE, MID_END)})
        a_train = res["fit"]["mid|ref"][str(MID_END)]["acc"]
        lv = LV.level_of_run(a_train, dict(prev=lay["ref"]["sm"][str(MID_PRE)]["values"], end=lay["ref"]["sm"][str(MID_END)]["values"]), tau_ref)
        levels[rec["arm"]].append(lv)
        pm = {key: RS.pair_stats(arr[f"{MID_END}|pair|{key}"], pairs[key]) for key in ("zen_mid", "ref_mid")}
        pt_loss = {str(p["total"]): dict(exchange=p.get("exchange_loss"), breakdown={k: v["breakdown"] for k, v in p.get("adapt", {}).items()}) for p in rec["points"]}
        out["runs"][rid] = dict(arm=rec["arm"], gen=rec["gen"], train=rec["train"], answers_sha256=rec["answers_sha256"], seconds=rec["seconds"], peak_rss_gib=rec["peak_rss_gib"], n_params=None,
                                fit=res["fit"], points=res["points"], collapse=col, inputs=inp, layers=lay, level=lv, losses=pt_loss, pairs_mid=pm)
        inputs[rid] = inp
    out["states"] = {arm: RS.aggregate(rows_by_run, arm) for arm in A.ARMS}
    out["level_aggregate"] = {arm: LV.aggregate_levels(levels[arm]) for arm in A.ARMS}
    out["selection"] = {arm: LV.select_next_r2(out["states"][arm], out["level_aggregate"][arm]) for arm in A.ARMS}
    out["pair_differences"], out["calibration"] = pair_differences(recs, arrs, sets, flags)
    out["effects"] = effects(out, recs)
    return out


def kd7(recs: dict) -> dict:
    """登録と封印の commit が、工程 C の学習器の答えの保存より前にある。封印の検証が通り、登録の SHA-256 が封印の記録と一致する。"""
    import subprocess

    from ..run import seal as SL

    def git(*a):
        return subprocess.run(["git", *a], cwd=I.ROOT, capture_output=True, text=True).stdout.strip()
    seal_dir = os.path.join(A.REC, "seal")
    tok = SL.verify_seal(seal_dir)
    reg_c = git("log", "--diff-filter=A", "--format=%H %ct", "--", "records/r2-predication-unit/registration.json").split()
    seal_c = git("log", "--diff-filter=A", "--format=%H %ct", "--", "records/r2-predication-unit/seal/seal.json").split()
    npz = {rid: os.path.getmtime(os.path.join(A.WORK, "answers", r["answers_file"])) for rid, r in recs.items()}
    first = min(npz.values())
    return dict(registration_commit=reg_c[0], registration_time=int(reg_c[1]), seal_commit=seal_c[0], seal_time=int(seal_c[1]), first_answers_saved=int(first), seal_verified=True,
                registration_sha256_in_seal=dict(tok.bound)["registration"], passed=bool(int(reg_c[1]) <= int(seal_c[1]) < first))


def ku8(recs: dict) -> dict:
    a1 = {(g, t): I.j_load(os.path.join(A.R1_REC, "..", "..", "work", "r1", "runs", f"M3_a1_g{g}_t{t}_Um{A.U_M}.json")) for g, t in A.MAIN}
    rows = []
    ok = True
    for g, t in A.MAIN:
        mm, mu = recs[A.run_id("MM", "c", g, t)], recs[A.run_id("MMU", "c", g, t)]
        h = lambda r: [p["hash_concept"] for p in r["points"] if p["total"] == 2 * A.U_STAGE][0]
        h_a1 = [p["hash_concept"] for p in a1[(g, t)]["points"] if p["total"] == 2 * A.U_STAGE][0]
        row = dict(gen=g, train=t, MM_equals_A1=bool(h(mm) == h_a1), MM_fixed_equals_A1=bool(mm["hash_fixed"] == a1[(g, t)]["hash_fixed"]), MM_fixed_equals_MMU=bool(mm["hash_fixed"] == mu["hash_fixed"]),
                   stage_counts_equal=bool(mm["stage_counts"] == mu["stage_counts"]), monotone=bool(mm["stage_log_monotone"] and mu["stage_log_monotone"]), n_params=(mm.get("n_params"), mu.get("n_params")))
        ok &= all(v for k, v in row.items() if k not in ("gen", "train", "n_params"))
        rows.append(row)
    s1, s2 = StageSampler(20001, A.U_STAGE, "normal", A.schedule("MM")), StageSampler(20001, A.U_STAGE, "normal", A.schedule("MMU"))
    same = all(s1.batch(s)[0] == s2.batch(s)[0] for s in (0, 5000, 15099, 15100, 22649, 22650, 30199))
    return dict(rows=rows, sampler_stream_equal=bool(same), passed=bool(ok and same))


def pair_differences(recs: dict, arrs: dict, sets: dict, flags: dict) -> tuple[list, dict]:
    """MMU と MM の 6 対の差の分類 ( 複合の前の点。記録 ) と、MM どうし 15 組の較正。"""
    es = sets["M"]["ref"]
    role = np.array([it.role for it in es.items])
    gid = es.gid
    layers = dict(N=role == "none", O=role != "none")
    rows = []
    key = f"{MID_END}|M|ref"
    ok = {rid: arrs[rid][key].argmax(1) == es.y for rid in recs}
    ft = flags["ref"]
    tok = {rid: arrs[rid][f"{MID_END}|adapt:mid|ref"].argmax(1) == ft["es"].y for rid in recs}
    for g, t in A.MAIN:
        u, m = A.run_id("MMU", "c", g, t), A.run_id("MM", "c", g, t)
        row = dict(gen=g, train_seed=t, Sm={ln: LV.pair_class(ok[u][mask], ok[m][mask], gid[mask]) for ln, mask in layers.items()},
                   train={l: LV.question_class(tok[u][ft["layer"] == l], tok[m][ft["layer"] == l]) for l in ("N", "N0", "O")})
        rows.append(row)
    mm_ids = [A.run_id("MM", "c", g, t) for g, t in A.MAIN]
    cal = dict(Sm={ln: LV.calibration([ok[r][mask] for r in mm_ids], gid[mask]) for ln, mask in layers.items()},
               train={l: LV.calibration([tok[r][ft["layer"] == l] for r in mm_ids], np.arange((ft["layer"] == l).sum())) for l in ("N", "N0", "O")})
    cal["train_unit"] = "問い ( 各問いを 1 組として数える )"
    return rows, cal


def effects(out: dict, recs: dict) -> dict:
    comps: dict = {}
    for task in A.JUDGED:
        c = {}
        for nm, fn in (("mid_fit_a", lambda x: x["a"]["state"] == "適合"), ("complex_fit_b", lambda x: x["b"]["state"] == "適合"),
                       ("keep_Sb", lambda x: not x["c"]["detail"]["Sb"]["collapse"]), ("after_C_row5", lambda x: x["row"] == 5)):
            p = m = 0
            for g, t in A.MAIN:
                a = fn(out["runs"][A.run_id("MMU", "c", g, t)]["inputs"][task])
                b = fn(out["runs"][A.run_id("MM", "c", g, t)]["inputs"][task])
                p += int(a and not b)
                m += int(b and not a)
            c[nm] = dict(MMU_true_MM_false=p, MM_true_MMU_false=m, **LV.direction_test(p, m))
        comps[task] = c
    ref = comps["ref"]
    res_p = res_m = 0
    for g, t in A.MAIN:
        a = out["runs"][A.run_id("MMU", "c", g, t)]["level"]["resolved"]
        b = out["runs"][A.run_id("MM", "c", g, t)]["level"]["resolved"]
        res_p += int(a and not b)
        res_m += int(b and not a)
    ref["residual_resolved"] = dict(MMU_resolved_MM_remains=res_p, MM_resolved_MMU_remains=res_m, **LV.direction_test(res_p, res_m))
    cls = [r["Sm"] for r in out["pair_differences"]]
    for ln in ("N", "O"):
        imp = sum(1 for r in cls if r[ln]["cls"] == "改善")
        wor = sum(1 for r in cls if r[ln]["cls"] == "悪化")
        ref[f"layer_{ln}_change"] = dict(improve=imp, worsen=wor, zero=len(cls) - imp - wor, **LV.direction_test(imp, wor))
    p_n = LV.binom_p(ref["layer_N_change"]["improve"], ref["layer_N_change"]["improve"] + ref["layer_N_change"]["worsen"])
    p_o = LV.binom_p(ref["layer_O_change"]["worsen"], ref["layer_O_change"]["improve"] + ref["layer_O_change"]["worsen"])
    hm = LV.holm(dict(layer_N_improvement=p_n, layer_O_worsening=p_o))
    claims = dict(layer_N_improvement=bool(hm["layer_N_improvement"]["rejected"] and ref["layer_N_change"]["improve"] == 6),
                  layer_O_worsening=bool(hm["layer_O_worsening"]["rejected"] and ref["layer_O_change"]["worsen"] == 6))
    return dict(components=comps, main_family=dict(holm=hm, effect_claims=claims, rule="効果ありの主張は 6 対 0 の場合に限る。他の成分と全域の検定は探索として p 値を記録する"))


def main(argv: list[str]) -> None:
    import hashlib

    def canon(o) -> str:
        return hashlib.sha256(json.dumps(o, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    first = build()
    second = build()
    h1, h2 = canon(first), canon(second)
    out = dict(first)
    out["KD10"] = dict(sha256_first=h1, sha256_second=h2, equal=bool(h1 == h2), note="保存した答えから残余の記録を 2 回作った時の、記録の内容 ( KD10 の欄を除く ) の SHA-256")
    I.j_save(os.path.join(A.REC, "residual.json"), out)
    print(json.dumps(dict(selection=out["selection"]["MMU"], level=out["level_aggregate"], KU8=out["KU8"]["passed"], KD3=out["KD3_C0"]["passed"], KD10=out["KD10"]["equal"]), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
