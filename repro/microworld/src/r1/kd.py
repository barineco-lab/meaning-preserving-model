from __future__ import annotations

import os
import pickle
import sys

import numpy as np

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..curriculum import run as R
from ..reader import semantic as S
from ..reader.tables import get_tables
from ..run import ident as I
from . import arms as A
from . import cands as CD
from . import match as MT
from . import pairs as PR
from . import residual as RS

CHECK_KINDS = {"zen": ("simple_end", "pre:mid", "c200:mid", "complex_end"), "ref": ("simple_end", "pre:mid", "c200:mid", "complex_end")}
EPS_LIST = (0.0, 0.05, 0.15, 0.3)
DELTAS = (0.09, 0.15, 0.23)


def noisy(ans: np.ndarray, eps: float, rng) -> np.ndarray:
    return np.where(rng.random(len(ans)) < eps, rng.integers(0, 4, len(ans)), ans)


def load_t() -> dict:
    return {t: I.j_load(os.path.join(A.REC, f"merge_t_{t}.json")) for t in A.JUDGED}


def kd4_task(task: str, cache: RS.Cache, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    out = dict(self_K=dict(ok=0, total=0), memory=dict(ok=0, total=0, gap_ok=0), gap_absent=dict(ok=0, total=0), key_memory={}, random={}, low_conf={}, R_learner={})
    fails = []
    for kind in CHECK_KINDS[task]:
        for pname in ("in", "out", "Sb", "Sm", "C", "Ck"):
            d = cache.task(task)
            parts = CD.part_index(d["uni"], kind, task)
            if len(parts[pname]) == 0:
                continue
            part, classes, idx = cache.part_classes(task, kind, pname)
            tag = f"{kind}|{pname}"
            for ci, c in enumerate(classes):
                for eps in EPS_LIST:
                    p = MT.synthetic_probs(noisy(c.answer, eps, rng))
                    r = MT.judge(part, classes, p, None)
                    out["self_K"]["total"] += 1
                    ok = ci in r["K"]
                    out["self_K"]["ok"] += int(ok)
                    if not ok:
                        fails.append(dict(tag=tag, cls=ci, eps=eps, best=r["best_class"], m=r["best_m"], result=r["result"]))
                for delta in DELTAS:
                    p = MT.synthetic_probs(noisy(c.answer, 0.02 + delta, rng))
                    r = MT.judge(part, classes, p, 0.98)
                    out["memory"]["total"] += 1
                    out["memory"]["ok"] += int(ci in r["K"])
                    out["memory"]["gap_ok"] += int(bool(r["memory_gap"]["present"]))
                p = MT.synthetic_probs(noisy(c.answer, 0.03, rng))
                r = MT.judge(part, classes, p, 0.98)
                out["gap_absent"]["total"] += 1
                out["gap_absent"]["ok"] += int(ci in r["K"] and not r["memory_gap"]["present"])
            # 評価の鍵を全て学習で見ない記憶型: 定数を返す型、組ごとに無作為な答えを返す型
            mode = int(np.bincount(part.y, minlength=4).argmax())
            r_const = MT.judge(part, classes, MT.synthetic_probs(np.full(part.q, mode)), 0.98)
            per_group = rng.integers(0, 4, part.gid.max() + 1)[part.gid]
            r_group = MT.judge(part, classes, MT.synthetic_probs(per_group), 0.98)
            r_rand = MT.judge(part, classes, MT.synthetic_probs(rng.integers(0, 4, part.q)), 0.98)
            k0 = part.kappa0()
            lowp = np.full((part.q, 4), (1 - k0) / 3)
            lowp[np.arange(part.q), part.y] = k0
            r_low = MT.judge(part, classes, lowp, None)
            out["key_memory"][tag] = dict(const_type=r_const["result"], group_random_type=r_group["result"])
            out["random"][tag] = r_rand["result"]
            out["low_conf"][tag] = dict(result=r_low["result"], kappa=r_low["kappa"], bound=r_low["kappa0_plus_w"])
            hits = {}
            for eps in (0.0, 0.01, 0.05):
                n = 0
                for _ in range(MT.N_TRIALS):
                    n += MT.judge(part, classes, MT.synthetic_probs(noisy(part.y, eps, rng)), None)["result"] == "R 一致"
                hits[str(eps)] = n / MT.N_TRIALS
            out["R_learner"][tag] = hits
    out["failures"] = fails[:20]
    return out


def synth_arrays(task: str, cache: RS.Cache, sets: dict, totals: list[int], answers: dict[int, np.ndarray], conf: dict[int, float]) -> dict:
    d = cache.task(task)
    uni = d["uni"]
    local = RS.local_indices(task, sets)
    arrays = {}
    for tot in totals:
        p_u = MT.synthetic_probs(answers[tot], conf.get(tot, 0.99))
        for s, key in enumerate(CD.SETS):
            sel = np.where(uni.set_of == s)[0]
            if len(sel) == 0:
                continue
            kind = {"Sb": "S", "Sm": "M", "C": "C"}[key]
            size = {"S": len(sets["S"][task].y), "M": len(sets["M"][task].y) if task in sets["M"] else 0, "C": len(sets["C"][task].y)}[kind]
            arr = arrays.setdefault(f"{tot}|{kind}|{task}", np.log(np.full((size, 4), 0.25)))
            arr[local[sel]] = np.log(p_u[sel])
    return arrays


def z_answers(z: str, task: str, cache: RS.Cache, t_reg: dict, rng) -> tuple[np.ndarray, np.ndarray, float | None]:
    d = cache.task(task)
    uni, fixed = d["uni"], d["fixed"]
    R_ = fixed["R"].copy()
    c_idx = uni.idx("C")
    const = np.full(uni.n, int(np.bincount(uni.y[c_idx], minlength=4).argmax()))
    pre, end = R_.copy(), R_.copy()
    acc = None
    if z == "Z3":
        end = const.copy()
    elif z == "Z4":
        end[c_idx] = const[c_idx]
        pre[c_idx] = const[c_idx]
    elif z == "Z5":
        pre[c_idx] = const[c_idx]
    elif z == "Z5b":
        odd = (uni.gid[c_idx] % 2 == 1)
        end[c_idx] = np.where(odd, const[c_idx], R_[c_idx])
        pre[c_idx] = const[c_idx]
    elif z == "Z5b1":
        part, classes, idx = cache.part_classes(task, "complex_end", "C")
        t = t_reg[task]["complex_end|C"]["t"]
        r_cls = [c for c in classes if c.has_R][0]
        best, best_d = None, 10 ** 9
        for c in classes:
            if c is r_cls:
                continue
            dd = MT.pair_diff(part, r_cls.answer, c.answer)
            if t <= dd < best_d:
                best, best_d = c, dd
        ans = r_cls.answer.copy()
        diff_g = np.unique(part.gid[r_cls.answer != best.answer])
        half = set(diff_g[::2].tolist())
        mask = np.array([(g in half) for g in part.gid]) & (r_cls.answer != best.answer)
        ans[mask] = best.answer[mask]
        end[c_idx] = ans
        pre[c_idx] = const[c_idx]
        acc = float((part.w * (ans == r_cls.answer)).sum() / part.w.sum())
    elif z == "Z5b2":
        end[c_idx] = noisy(R_[c_idx], 0.11, rng)
        pre[c_idx] = const[c_idx]
        acc = 0.98
    elif z == "Z6":
        end[c_idx] = rng.integers(0, 4, len(c_idx))
        pre[c_idx] = const[c_idx]
    elif z == "Z6low":
        pre[c_idx] = const[c_idx]
    return pre, end, acc


Z_EXPECT = {"Z1": 1, "Z2": 2, "Z3": 3, "Z4": 4, "Z5": 5, "Z5b": "5b", "Z5b1": "5b", "Z5b2": "5b", "Z6": 6, "Z6low": 6}


def synth_run(z: str, cache: RS.Cache, tau: dict, t_reg: dict, sets: dict, um: int = 7550) -> dict:
    rng = np.random.default_rng(23)
    totals = A.save_totals("MM", um)
    arrays, accs, conf = {}, {}, {}
    for task in A.JUDGED:
        pre, end, acc = z_answers(z if z != "Z6low" else "Z6low", task, cache, t_reg, rng)
        accs[task] = acc
        ans = {t: (pre if t in (totals["plain_end"], totals["simple_end"], totals["pre_complex"]) else end) for t in set(totals.values())}
        cf = {}
        if z == "Z6low":
            uni = cache.task(task)["uni"]
            c_idx = uni.idx("C")
            part = CD.make_part(uni, "C", c_idx)
            cf = {totals["complex_end"]: part.kappa0(), totals["complex_200"]: part.kappa0()}
            ans[totals["complex_end"]] = ans[totals["pre_complex"]].copy()
            ans[totals["complex_end"]][uni.idx("Sb")] = uni.y[uni.idx("Sb")]
            end_ans = ans[totals["complex_end"]]
            end_ans[c_idx] = uni.y[c_idx]
        arrays.update(synth_arrays(task, cache, sets, sorted(set(totals.values())), ans, cf))
    points = []
    for nm in A.SAVE_NAMES:
        tot = totals[nm]
        stage = {"plain_end": "plain", "simple_end": "simple", "pre_complex": "mid", "complex_200": "complex", "complex_end": "complex"}[nm]
        adapt = {}
        for task in A.JUDGED:
            good = min(0.995, tau[task]["tau"] + 0.02)
            bad = tau[task]["references"]["upper"] - 0.05
            for st in ("plain", "simple", "mid", "complex"):
                acc = good
                if z == "Z1" and st == "mid":
                    acc = bad
                if z == "Z2" and st == "complex":
                    acc = bad
                if st == "complex" and accs[task] is not None:
                    acc = accs[task] if accs[task] >= tau[task]["tau"] else good
                adapt[f"{st}|{task}"] = dict(acc=acc)
        points.append(dict(total=tot, stage_name=stage, adapt=adapt, save_names=[nm]))
    rec = dict(arm="MM", gen=0, train=0, U_m=um, points=points)
    return dict(rec=rec, arrays=arrays)


def kd6(cache: RS.Cache, tau: dict, t_reg: dict, sets: dict) -> dict:
    out = {}
    for z, expect in Z_EXPECT.items():
        sr = synth_run(z, cache, tau, t_reg, sets)
        res = RS.run_points(sr["rec"], sr["arrays"], cache, tau, {}, sets, None, tasks=A.JUDGED)
        col = {t: RS.collapse(None, sr["arrays"], sr["rec"], cache, sets, t) for t in A.JUDGED}
        inp = RS.run_inputs(sr["rec"], res, col, tau)
        out[z] = dict(expected=expect, rows={t: inp[t]["row"] for t in A.JUDGED}, ok=bool(all(inp[t]["row"] == expect for t in A.JUDGED)),
                      detail={t: dict(a=inp[t]["a"]["state"], b=inp[t]["b"]["state"], collapse=inp[t]["c"]["collapse"], result=inp[t]["d"]["result"], gap=inp[t]["d"]["memory_gap"]) for t in A.JUDGED})
    out["aggregate_selection"] = {}
    return out


def const_stats(pv: dict) -> dict:
    """定数の応答の学習器 ( 4 種 ) を対に当てた統計。R の答えが編集で変わる群では、定数の応答も外れた群になる。"""
    n = len(pv["ids"])
    out = {}
    for k, name in enumerate(MT.ANS):
        st = RS.pair_stats(np.log(MT.synthetic_probs(np.full(n, k))), pv)
        groups = {}
        for g, v in st.items():
            if not isinstance(v, dict) or v.get("status") != "判定":
                continue
            groups[g] = dict(z=v["z"], deviant=v["deviant"], n1=v["n1"], follow=v["follow"],
                             deviant_roles=sorted(r for r, x in v.get("by_base_role", {}).items() if x.get("deviant")))
        out[name] = dict(deviant_parts=st["deviant_parts"], deviant_parts_by_role=st["deviant_parts_by_role"], groups=groups)
    return out


def kd5_pairs(pairs: dict) -> dict:
    out = {}
    rng = np.random.default_rng(5)
    for task, pv in pairs.items():
        n = len(pv["ids"])
        ans_b = np.array([MT.ANS.index(p["ans_b"]) for p in pv["pairs"]])
        ans_e = np.array([MT.ANS.index(p["ans_e"]) for p in pv["pairs"]])
        base_ans = np.zeros(n, int)
        for p, b, e in zip(pv["pairs"], ans_b, ans_e):
            base_ans[p["base"]] = b
            base_ans[p["edited"]] = e

        def lp_of(ans):
            return np.log(MT.synthetic_probs(ans))
        res = {}
        res["R_learner"] = RS.pair_stats(lp_of(base_ans), pv)["deviant_parts"]
        usable = [g for g, v in pv["groups"].items() if v["usable"] and v["parts"]]
        shifted = {}
        for g in usable:
            ans = base_ans.copy()
            for p in pv["pairs"]:
                if p["group"] == g:
                    ans[p["edited"]] = (ans[p["edited"]] + 1) % 4
            # 同じ文書が複数の群に現れる場合は、群の編集後の文書だけを動かす
            shifted[g] = dict(deviant_parts=RS.pair_stats(lp_of(ans), pv)["deviant_parts"], expected=pv["groups"][g]["parts"])
        res["shifted"] = shifted
        res["random"] = RS.pair_stats(lp_of(rng.integers(0, 4, n)), pv)["deviant_parts"]
        res["R_learner_by_role"] = RS.pair_stats(lp_of(base_ans), pv)["deviant_parts_by_role"]
        res["constant"] = const_stats(pv)
        out[task] = res
    return out


def kd2_sets(sets: dict, tables) -> dict:
    out = {}
    for task in ("zen", "ref"):
        es = sets["M"][task]
        bad = sum(S.read(tables, it.prefix()) != it.ans for it in es.items)
        keys = {LN.key_of(it.content[:6] if task == "ref" else it.content[:5]) for it in es.items}
        rm = LN.removed(task)
        out[task] = dict(n_questions=len(es.y), n_groups=es.n_groups, reader_mismatch=int(bad), keys_removed_only=bool(keys <= rm))
    return out


def main(cmd: str) -> None:
    sets = R.eval_sets()
    tables = get_tables()
    cache = RS.Cache(load_t()) if cmd != "kd2" else None
    tau = I.j_load(os.path.join(A.REC, "tau.json"))
    res = {}
    if cmd in ("all", "kd2"):
        res["KD2"] = kd2_sets(sets, tables)
    if cmd in ("all", "kd6"):
        res["KD6"] = kd6(cache, tau, cache.t_reg, sets)
    if cmd in ("all", "kd5"):
        with open(os.path.join(A.WORK, "pairs.pkl"), "rb") as f:
            res["KD5_pairs"] = kd5_pairs(pickle.load(f))
    if cmd in ("all", "kd4"):
        res["KD4"] = {t: kd4_task(t, cache) for t in A.JUDGED}
    I.j_save(os.path.join(A.REC, f"kd_{cmd}.json"), res)
    print({k: ("ok" if k else "") for k in res})


if __name__ == "__main__":
    main(sys.argv[1])
