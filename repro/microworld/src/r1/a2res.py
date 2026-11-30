from __future__ import annotations

import os
import pickle
import sys

import numpy as np

from ..curriculum import run as R
from ..reader import semantic as S
from ..reader.tables import get_tables
from ..run import ident as I
from . import arms as A
from . import cands as CD
from . import kd as KD
from . import match as MT
from . import pairs as PR
from . import register as RG
from . import residual as RS

OUT = os.path.join(A.REC, "a2-residual")
UMS = (7550, 10700)
TASKS = A.JUDGED
STAGE_OF = {15100: "simple"}


def load_replay(um: int) -> tuple[dict, dict, dict]:
    rid = A.run_id("MM", "a2r", *A.CALIB, um)
    rec = I.j_load(os.path.join(A.WORK, "runs", rid + ".json"))
    arrays = dict(np.load(os.path.join(A.WORK, "answers", rec["answers_file"])))
    ref = I.j_load(os.path.join(A.WORK, "runs", A.run_id("MM", "a2", *A.CALIB, um) + ".json"))
    return rec, arrays, ref


def hash_check(rec: dict, ref: dict) -> dict:
    h_ref = {p["total"]: p["hash_concept"] for p in ref["points"]}
    rows = [dict(total=p["total"], equal=bool(h_ref.get(p["total"]) == p["hash_concept"])) for p in rec["points"]]
    return dict(n_points=len(rows), all_equal=bool(all(r["equal"] for r in rows)), fixed_equal=bool(rec["hash_fixed"] == ref["hash_fixed"]), rows=rows)


class AdaptUni:
    """適合の標本 ( 1,000 文書 ) を、候補の照合の評価の部分として使うための入力。"""

    def __init__(self, task: str, stage: str, tables):
        mk, um, act, flag = RG.adapt_pairs(task, stage)
        self.task, self.stage = task, stage
        self.items = act
        y = np.array([MT.ANS.index(a.ans) for a in act])
        n = len(act)
        self.y, self.marked = y, flag
        self.role = np.array([a.role for a in act])
        self.nev = np.array([CD._nev(task, a) for a in act])
        r1 = np.array([MT.ANS.index(S.read(tables, d.prefix())) for d in mk])
        r0 = np.array([MT.ANS.index(S.read(tables, d.prefix())) for d in um])
        self.fixed = dict(R=y.copy(), R_m1=r1, R_m0=r0)
        for a in range(4):
            self.fixed[f"const:{MT.ANS[a]}"] = np.full(n, a)
        for am in range(4):
            for au in range(4):
                if am != au:
                    self.fixed[f"marker:{MT.ANS[am]}/{MT.ANS[au]}"] = np.where(flag, am, au)
        self.part = MT.Part(f"train:{stage}", y, flag, np.ones(n), np.arange(n), self.role, self.nev, np.arange(n))
        self.uni = CD.Universe(task, np.zeros(n, int), y, flag, np.ones(n), np.arange(n), self.role, self.nev, np.zeros(n, bool), np.arange(n), [])

    def rules(self, names: list[str], stage: str) -> dict:
        path = os.path.join(A.WORK, f"adaptrules_{self.task}_{self.stage}_{stage}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        r = CD.stage_rules(self.task, self.uni, self.items, names, stage)
        with open(path, "wb") as f:
            pickle.dump(r, f)
        return r


class Ctx:
    def __init__(self):
        self.tables = get_tables()
        self.sets = R.eval_sets()
        self.cache = RS.Cache(KD.load_t())
        self.local = {t: RS.local_indices(t, self.sets) for t in TASKS}
        self.adapt = {}
        self.derived = {}

    def adapt_uni(self, task: str, stage: str) -> AdaptUni:
        if (task, stage) not in self.adapt:
            self.adapt[(task, stage)] = AdaptUni(task, stage, self.tables)
        return self.adapt[(task, stage)]

    def classes_custom(self, key: tuple, part: MT.Part, cands: dict) -> tuple:
        if key not in self.derived:
            res = MT.derive_t(part, cands, cands["R"])
            self.derived[key] = (MT.make_classes(part, cands, cands["R"], res["t"] or MT.T_MIN), res["t"])
        return self.derived[key]


def labels_of(classes) -> list[str]:
    return [RS.cls_label(c) for c in classes]


def judge_record(part: MT.Part, classes: list, p: np.ndarray, a: float | None) -> dict:
    res = MT.judge(part, classes, p, a)
    merges = [dict(n_members=m["n_members"], diff_groups=m["diff_groups_to_representative"], members=m["from_members"]) for c in classes for m in c.merged]
    rec = RS.part_record(part, classes, res, merges)
    rec["pred"] = res["pred"]
    return rec


def role_agreement(role: np.ndarray, y: np.ndarray, learner: np.ndarray, cls: np.ndarray) -> dict:
    """役割ごとの、最良の類の答えと学習器の答えの一致率、意味の読み手の答えと学習器の答えの一致率。"""
    return {r: dict(n=int((role == r).sum()), class_vs_learner=float((cls[role == r] == learner[role == r]).mean()), R_vs_learner=float((y[role == r] == learner[role == r]).mean())) for r in sorted(set(role))}


def best_answer(classes: list, label: str) -> np.ndarray:
    return next(c.answer for c in classes if RS.cls_label(c) == label)


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for a, b in zip(y[pred != y], pred[pred != y]):
        k = f"R={MT.ANS[a]} -> 学習器={MT.ANS[b]}"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def strata(pred, y, role, nev, marked) -> dict:
    ok = pred == y
    rows = {}

    def add(name, mask):
        if mask.any():
            rows[name] = dict(n=int(mask.sum()), acc=float(ok[mask].mean()))
    add("全体", np.ones(len(y), bool))
    for r in sorted(set(role)):
        add(f"役割={r}", role == r)
    for k in sorted(set(nev)):
        add(f"件数={k}", nev == k)
    for m in (True, False):
        add(f"標識={'あり' if m else 'なし'}", marked == m)
    for r in sorted(set(role)):
        for m in (True, False):
            add(f"役割={r}|標識={'あり' if m else 'なし'}", (role == r) & (marked == m))
    for k in sorted(set(nev)):
        for m in (True, False):
            add(f"件数={k}|標識={'あり' if m else 'なし'}", (nev == k) & (marked == m))
    for r in sorted(set(role)):
        for k in sorted(set(nev)):
            add(f"役割={r}|件数={k}", (role == r) & (nev == k))
    return rows


def wrong_matches(part: MT.Part, classes: list, pred: np.ndarray, top: int = 6) -> list:
    wrong = pred != part.y
    if not wrong.any():
        return []
    rows = []
    for c in classes:
        frac = float((c.answer[wrong] == pred[wrong]).mean())
        rows.append((frac, RS.cls_label(c)))
    rows.sort(reverse=True)
    return [dict(class_=l, fraction_of_wrong=f) for f, l in rows[:top]]


def analyse_point(ctx: Ctx, um: int, total: int, rec: dict, arrays: dict, task: str, stage: str, kind: str, a_train: float) -> dict:
    uni = ctx.cache.task(task)["uni"]
    local = ctx.local[task]
    p = MT.normalise(RS.universe_lp(uni, local, arrays, total, task))
    pred_u = p.argmax(1)
    out = dict(total=total, stage=stage, kind=kind, train_acc=a_train, parts={}, strata={}, cmp={})
    cache = ctx.cache
    for pname in ("in", "out", "Sb", "Sm", "C", "Ck"):
        parts = CD.part_index(uni, kind, task)
        if len(parts[pname]) == 0:
            continue
        part, classes, idx = cache.part_classes(task, kind, pname)
        jr = judge_record(part, classes, p[idx], a_train)
        pr = jr.pop("pred")
        jr["confusion"] = confusion(part.y, pr)
        jr["wrong_class_matches"] = wrong_matches(part, classes, pr)
        out["parts"][pname] = jr
    # 中間の段の学習の前後で共通の候補 ( 単文の段と中間の段の整合規則の和 ) による照合
    d = cache.task(task)
    for pname in ("Sb", "Sm", "C", "Ck"):
        parts = CD.part_index(uni, "pre:mid", task)
        idx = parts[pname]
        if len(idx) == 0:
            continue
        part = CD.make_part(uni, pname, idx)
        cv = CD.candidate_vectors(uni, d["rules"], d["fixed"], "pre:mid", idx)
        for st in ("simple",):
            r = d["rules"][st]
            for j, nm in enumerate(r["names"]):
                cv[f"{st}:{nm}"] = r["pred"][idx, j]
        classes, t = ctx.classes_custom((task, "cmp", pname), part, cv)
        jr = judge_record(part, classes, p[idx], a_train)
        jr.pop("pred")
        jr["t"] = t
        out["cmp"][pname] = jr
    # 層別
    for nm, idx in (("Sb", uni.idx("Sb")), ("Sm", uni.idx("Sm"))):
        out["strata"][nm] = strata(pred_u[idx], uni.y[idx], uni.role[idx], uni.nev[idx], uni.marked[idx])
    # 適合の標本
    key = f"{total}|adapt:{stage}|{task}"
    if key in arrays:
        au = ctx.adapt_uni(task, stage)
        pa = MT.normalise(arrays[key])
        pred_a = pa.argmax(1)
        out["strata"]["train"] = strata(pred_a, au.y, au.role, au.nev, au.marked)
        stages = ["simple"] if stage == "simple" else ["mid"]
        cv = dict(au.fixed)
        for st in stages:
            r = au.rules(d["feature_names"], st)
            for j, nm in enumerate(r["names"]):
                cv[f"{st}:{nm}"] = r["pred"][:, j]
        classes, t = ctx.classes_custom((task, "train", stage, tuple(stages)), au.part, cv)
        jr = judge_record(au.part, classes, pa, float((pred_a == au.y).mean()))
        pr = jr.pop("pred")
        jr["t"] = t
        jr["confusion"] = confusion(au.y, pr)
        jr["role_agreement"] = role_agreement(au.role, au.y, pred_a, best_answer(classes, jr["best_class"]))
        jr["wrong_class_matches"] = wrong_matches(au.part, classes, pr)
        out["train_part"] = jr
        if stage == "mid":
            cv2 = dict(au.fixed)
            for st in ("simple", "mid"):
                r = au.rules(d["feature_names"], st)
                for j, nm in enumerate(r["names"]):
                    cv2[f"{st}:{nm}"] = r["pred"][:, j]
            classes2, t2 = ctx.classes_custom((task, "train", stage, ("simple", "mid")), au.part, cv2)
            jr2 = judge_record(au.part, classes2, pa, float((pred_a == au.y).mean()))
            pr2 = jr2.pop("pred")
            jr2["t"] = t2
            jr2["role_agreement"] = role_agreement(au.role, au.y, pred_a, best_answer(classes2, jr2["best_class"]))
            out["train_part_union"] = jr2
    return out


def run_um(ctx: Ctx, um: int, pairs: dict) -> dict:
    rec, arrays, ref = load_replay(um)
    out = dict(U_m=um, hash=hash_check(rec, ref), status=rec["status"], seconds=rec["seconds"], peak_rss_gib=rec["peak_rss_gib"], answers_sha256=rec["answers_sha256"], points={}, pairs={}, curve={})
    totals = [p["total"] for p in rec["points"] if p.get("saved")]
    mid_end = 2 * A.U_STAGE + um
    pts = {p["total"]: p for p in rec["points"]}
    for tot in totals:
        pt = pts[tot]
        for task in TASKS:
            if tot in (15100, mid_end):
                stage = "simple" if tot == 15100 else "mid"
                kind = "simple_end" if tot == 15100 else "pre:mid"
                a = pt["adapt"][f"{stage}|{task}"]["acc"]
                out["points"].setdefault(str(tot), {})[task] = analyse_point(ctx, um, tot, rec, arrays, task, stage, kind, a)
            else:
                stage = "mid"
                out["curve"].setdefault(str(tot), {})[task] = dict(local=tot - 2 * A.U_STAGE, adapt_acc=pt["adapt"][f"mid|{task}"]["acc"], strata={})
                uni = ctx.cache.task(task)["uni"]
                p = MT.normalise(RS.universe_lp(uni, ctx.local[task], arrays, tot, task)).argmax(1)
                for nm in ("Sb", "Sm"):
                    idx = uni.idx(nm)
                    out["curve"][str(tot)][task]["strata"][nm] = strata(p[idx], uni.y[idx], uni.role[idx], uni.nev[idx], uni.marked[idx])
                au = ctx.adapt_uni(task, "mid")
                out["curve"][str(tot)][task]["strata"]["train"] = strata(MT.normalise(arrays[f"{tot}|adapt:mid|{task}"]).argmax(1), au.y, au.role, au.nev, au.marked)
    for tot in totals:
        for key in ("zen", "ref", "zen_mid", "ref_mid"):
            ak = f"{tot}|pair|{key}"
            if ak in arrays:
                st = RS.pair_stats(arrays[ak], pairs[key])
                out["pairs"].setdefault(str(tot), {})[key] = st
    return out


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    ctx = Ctx()
    with open(os.path.join(A.WORK, "pairs.pkl"), "rb") as f:
        pairs = pickle.load(f)
    res = {}
    for um in UMS:
        res[str(um)] = run_um(ctx, um, pairs)
        print("done", um, flush=True)
    res["pair_constant"] = {key: KD.const_stats(pv) for key, pv in pairs.items()}
    I.j_save(os.path.join(OUT, "a2_residual.json"), res)
    I.j_save(os.path.join(OUT, "pairs_a2_summary.json"), {k: dict(n_docs=len(v["ids"]), n_pairs=len(v["pairs"]), n_bases=v["n_bases"], groups=v["groups"], digest=PR.doc_digest({k: v})[k]) for k, v in pairs.items()})


if __name__ == "__main__":
    main()
