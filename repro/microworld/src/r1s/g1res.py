"""関門 G1 の停止点の残余の記録 ( 校正のシードの MMS。分割点 18,875 まで )。R1 の a2-residual と同じ手続きで、問いごとの答えを登録の候補と照合する。選択の判定には使わない記録。"""
from __future__ import annotations

import os
import pickle
import random
import sys

import numpy as np

from ..curriculum import learn as LN
from ..curriculum import run as R
from ..r1 import a2res as AR
from ..r1 import cands as CD1
from ..r1 import match as MT
from ..r1 import residual as RS
from ..reader import semantic as S
from ..reader.tables import get_tables
from ..run import ident as I
from . import arms as A
from . import cands as CD
from . import final as FN
from . import run as RUN

OUT = os.path.join(A.REC, "g1-residual")
SPLIT = 2 * A.U_STAGE + A.U_BIND
SIMPLE_END = 2 * A.U_STAGE
GRID = [15200, 15300, 15500, 15900, 16700, 18300, SPLIT]
TASKS = A.JUDGED


class AdaptUniBind(AR.AdaptUni):
    """結び付け段の適合の標本 ( 1,000 文書 ) を、評価の部分として使うための入力。AdaptUni と同じ作りで、標本の乱数は結び付け段の添字 4 から作る。"""

    def __init__(self, task: str, tables):
        ti = R.TASKS.index(task)
        rng = random.Random(9100 + 10 * 4 + ti)
        marked_docs, unmarked_docs, act, flag = [], [], [], []
        for _ in range(1000):
            g = LN.make_group(rng, task, "bind")
            q = LN.pick_question(rng, g)
            m = rng.random() < 0.5
            act.append(g.item(q, m))
            marked_docs.append(g.item(q, True))
            unmarked_docs.append(g.item(q, False))
            flag.append(m)
        flag = np.array(flag)
        self.task, self.stage = task, "bind"
        self.items = act
        y = np.array([MT.ANS.index(a.ans) for a in act])
        assert np.array_equal(y, RUN.bind_adapt_sets()[("bind", task)].y), "適合の標本の再構成が一致しない"
        n = len(act)
        self.y, self.marked = y, flag
        self.role = np.array([a.role for a in act])
        self.nev = np.array([CD1._nev(task, a) for a in act])
        r1 = np.array([MT.ANS.index(S.read(tables, d.prefix())) for d in marked_docs])
        r0 = np.array([MT.ANS.index(S.read(tables, d.prefix())) for d in unmarked_docs])
        self.fixed = dict(R=y.copy(), R_m1=r1, R_m0=r0)
        for a in range(4):
            self.fixed[f"const:{MT.ANS[a]}"] = np.full(n, a)
        for am in range(4):
            for au in range(4):
                if am != au:
                    self.fixed[f"marker:{MT.ANS[am]}/{MT.ANS[au]}"] = np.where(flag, am, au)
        self.part = MT.Part("train:bind", y, flag, np.ones(n), np.arange(n), self.role, self.nev, np.arange(n))
        self.uni = CD1.Universe(task, np.zeros(n, int), y, flag, np.ones(n), np.arange(n), self.role, self.nev, np.zeros(n, bool), np.arange(n), [])

    def rules_for(self, names: list[str], stage: str) -> dict:
        path = os.path.join(A.WORK, f"g1res_rules_{self.task}_{self.stage}_{stage}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        seed = dict(bind=CD.BIND_SEED, simple=CD1.STAGE_SEEDS["simple"])[stage]
        r = CD.stage_rules(self.task, self.uni, self.items, names, stage, seed)
        with open(path, "wb") as f:
            pickle.dump(r, f)
        return r


class Ctx:
    def __init__(self):
        self.tables = get_tables()
        self.sets = R.eval_sets()
        self.cache = CD.Cache(CD.load_t())
        self.local = {t: RS.local_indices(t, self.sets) for t in TASKS}
        self.derived: dict = {}
        self.adapt: dict = {}

    def classes_custom(self, key: tuple, part: MT.Part, cands: dict) -> tuple:
        if key not in self.derived:
            res = MT.derive_t(part, cands, cands["R"])
            self.derived[key] = (MT.make_classes(part, cands, cands["R"], res["t"] or MT.T_MIN), res["t"])
        return self.derived[key]

    def adapt_uni(self, task: str, stage: str):
        if (task, stage) not in self.adapt:
            self.adapt[(task, stage)] = AdaptUniBind(task, self.tables) if stage == "bind" else AR.AdaptUni(task, stage, self.tables)
        return self.adapt[(task, stage)]


def judge_part(ctx: Ctx, task: str, tot: int, arr: dict, kind: str, pname: str, a_train: float | None) -> dict:
    d = ctx.cache.task(task)
    p = MT.normalise(RS.universe_lp(d["uni"], ctx.local[task], arr, tot, task))
    part, classes, idx = ctx.cache.part_classes(task, kind, pname)
    jr = AR.judge_record(part, classes, p[idx], a_train)
    pr = jr.pop("pred")
    jr["confusion"] = AR.confusion(part.y, pr)
    jr["wrong_class_matches"] = AR.wrong_matches(part, classes, pr)
    return jr


def judge_union(ctx: Ctx, task: str, tot: int, arr: dict, pname: str, a_train: float | None) -> dict:
    """単文の段と結び付け段の整合規則の和を候補にした照合 ( 記録用の拡張。学習の前後を同じ候補で比べる )。"""
    d = ctx.cache.task(task)
    uni = d["uni"]
    p = MT.normalise(RS.universe_lp(uni, ctx.local[task], arr, tot, task))
    parts = CD.part_index(uni, "split", task)
    idx = parts[pname]
    part = CD1.make_part(uni, pname, idx)
    cv = {k: v[idx] for k, v in d["fixed"].items()}
    for st in ("simple", "bind"):
        r = d["rules"][st]
        for j, nm in enumerate(r["names"]):
            cv[f"{st}:{nm}"] = r["pred"][idx, j]
    classes, t = ctx.classes_custom((task, "union", pname), part, cv)
    jr = AR.judge_record(part, classes, p[idx], a_train)
    jr.pop("pred")
    jr["t"] = t
    return jr


def judge_train(ctx: Ctx, task: str, stage: str, lp: np.ndarray, rule_stages: tuple[str, ...], label: str) -> dict:
    au = ctx.adapt_uni(task, stage)
    pa = MT.normalise(lp)
    pred = pa.argmax(1)
    d = ctx.cache.task(task)
    cv = dict(au.fixed)
    for st in rule_stages:
        r = au.rules_for(d["feature_names"], st) if stage == "bind" else (au.rules(d["feature_names"], st) if st == stage else AdaptUniBind.rules_for(_Shim(au), d["feature_names"], st))
        for j, nm in enumerate(r["names"]):
            cv[f"{st}:{nm}"] = r["pred"][:, j]
    classes, t = ctx.classes_custom((task, "train", stage, label, rule_stages), au.part, cv)
    acc = float((pred == au.y).mean())
    jr = AR.judge_record(au.part, classes, pa, acc)
    pr = jr.pop("pred")
    jr["t"] = t
    jr["confusion"] = AR.confusion(au.y, pr)
    jr["wrong_class_matches"] = AR.wrong_matches(au.part, classes, pr)
    jr["role_agreement"] = AR.role_agreement(au.role, au.y, pred, AR.best_answer(classes, jr["best_class"]))
    return jr


class _Shim:
    """AdaptUniBind.rules_for を、AdaptUni ( 単文の段の標本 ) の入力に対して呼ぶための薄い入れ物。"""

    def __init__(self, au):
        self.task, self.stage, self.uni, self.items = au.task, "bind_on_" + au.stage, au.uni, au.items


def train_strata(ctx: Ctx, task: str, stage: str, lp: np.ndarray) -> dict:
    au = ctx.adapt_uni(task, stage)
    pred = MT.normalise(lp).argmax(1)
    out = AR.strata(pred, au.y, au.role, au.nev, au.marked)
    conf: dict = {}
    for m in (True, False):
        mk = au.marked == m
        c = AR.confusion(au.y[mk], pred[mk])
        conf["標識あり" if m else "標識なし"] = dict(list(c.items())[:6])
    roles = {}
    for r in sorted(set(au.role)):
        mr = au.role == r
        roles[r] = dict(AR.confusion(au.y[mr], pred[mr]))
    return dict(strata=out, confusion_by_marker=conf, confusion_by_role={r: dict(list(c.items())[:6]) for r, c in roles.items()}, answers_by_marker={
        "標識あり": {MT.ANS[k]: int(((pred == k) & au.marked).sum()) for k in range(4)}, "標識なし": {MT.ANS[k]: int(((pred == k) & ~au.marked).sum()) for k in range(4)}},
        n=len(au.y))


def pairs_follow(arr: dict, tot: int, pairs: dict) -> dict:
    out = {}
    for key in ("ref", "ref_mid", "zen", "zen_mid"):
        st = RS.pair_stats(arr[f"{tot}|pair|{key}"], pairs[key])
        groups = {}
        for g, v in st.items():
            if isinstance(v, dict) and v.get("status") == "判定":
                edits = sorted(pairs[key]["groups"][g]["edits"])
                groups[g] = dict(edits=edits, n_bases=v["n_bases"], n1=v["n1"], p_edit=v["p_edit"], p_base=v["p_base"], z=v["z"], deviant=v["deviant"], follow=v["follow"])
        out[key] = dict(groups=groups, deviant_parts=st["deviant_parts"])
    return out


def sb_agreement(ctx: Ctx, task: str, arr: dict, tot: int) -> float:
    """継続領域 Sb の、意味の読み手との重み付きの合致率。"""
    d = ctx.cache.task(task)
    uni = d["uni"]
    p = MT.normalise(RS.universe_lp(uni, ctx.local[task], arr, tot, task))
    idx = uni.idx("Sb")
    part = CD1.make_part(uni, "Sb", idx)
    return float((part.w * (p[idx].argmax(1) == part.y)).sum() / part.w.sum())


def marker_only_bound(ctx: Ctx, task: str) -> float:
    """標識だけで条件づけた応答の NLL の下限: 標本の ( 標識、答え ) の経験分布の条件つきエントロピー ( nat )。"""
    au = ctx.adapt_uni(task, "bind")
    tot = 0.0
    for m in (True, False):
        sel = au.marked == m
        cnt = np.bincount(au.y[sel], minlength=4).astype(float)
        p = cnt[cnt > 0] / cnt.sum()
        tot += float(sel.sum()) * float(-(p * np.log(p)).sum())
    return tot / len(au.y)


def build() -> dict:
    ctx = Ctx()
    rec_g1, arr_g1 = FN.load_run(A.run_id("MMS", "g1", *A.CALIB), A.WORK)
    rec_r, arr_r = FN.load_run(A.run_id("MMS", "g1r", *A.CALIB), A.WORK)
    h1 = {p["total"]: p["hash_concept"] for p in rec_g1["points"]}
    hr = {p["total"]: p["hash_concept"] for p in rec_r["points"]}
    common = sorted(set(h1) & set(hr))
    out = dict(source=dict(g1=rec_g1["id"], replay=rec_r["id"], answers_sha256_g1=rec_g1["answers_sha256"], answers_sha256_replay=rec_r["answers_sha256"], n_points_compared=len(common),
                           hash_equal_all=bool(all(h1[t] == hr[t] for t in common)), fixed_hash_equal=bool(rec_g1["hash_fixed"] == rec_r["hash_fixed"]),
                           arrays_equal_at_split=bool(all(np.array_equal(arr_g1[k], arr_r[k]) for k in arr_g1 if k.startswith(f"{SPLIT}|") and k in arr_r))),
               tau=dict(ref=I.j_load(os.path.join(A.R1_REC, "tau.json"))["ref"]["tau"], zen=I.j_load(os.path.join(A.R1_REC, "tau.json"))["zen"]["tau"]))
    pairs = pickle.load(open(os.path.join(A.ROOT, "work", "r1", "pairs.pkl"), "rb"))
    pts = {p["total"]: p for p in rec_g1["points"]}
    out["curve"] = {str(t): {k: pts[t]["adapt"][k]["acc"] for k in pts[t]["adapt"] if k.startswith(("bind|", "simple|"))} for t in [SIMPLE_END] + GRID if t in pts}
    for task in TASKS:
        o = {}
        a_split = pts[SPLIT]["adapt"][f"bind|{task}"]["acc"]
        a_simple = pts[SIMPLE_END]["adapt"][f"simple|{task}"]["acc"]
        # 評価の集合の部分の照合 ( 登録の候補 )
        o["parts"] = {"split": {p: judge_part(ctx, task, SPLIT, arr_g1, "split", p, a_split) for p in ("in", "out", "Sb", "Sm", "Sm3", "C")},
                      "simple_end": {p: judge_part(ctx, task, SIMPLE_END, arr_g1, "simple_end", p, a_simple) for p in ("in", "out", "Sb", "Sm", "C")}}
        o["union"] = {"split": {p: judge_union(ctx, task, SPLIT, arr_g1, p, a_split) for p in ("Sb", "Sm", "Sm3", "C")},
                      "simple_end": {p: judge_union(ctx, task, SIMPLE_END, arr_g1, p, a_simple) for p in ("Sb", "Sm", "Sm3", "C")}}
        # 訓練の標本
        lp_bind = arr_r[f"{SPLIT}|adapt:bind|{task}"]
        o["train"] = {"split_registered": judge_train(ctx, task, "bind", lp_bind, ("bind",), "reg"), "split_union": judge_train(ctx, task, "bind", lp_bind, ("simple", "bind"), "union"),
                      "simple_end_registered": judge_train(ctx, task, "simple", arr_g1[f"{SIMPLE_END}|adapt:simple|{task}"], ("simple",), "reg"),
                      "simple_end_union": judge_train(ctx, task, "simple", arr_g1[f"{SIMPLE_END}|adapt:simple|{task}"], ("simple", "bind"), "union")}
        o["strata_trajectory"] = {str(t): train_strata(ctx, task, "bind", arr_r[f"{t}|adapt:bind|{task}"]) for t in GRID if f"{t}|adapt:bind|{task}" in arr_r}
        o["sm_trajectory"] = {str(t): FN_sm(task, arr_g1, t, ctx) for t in [SIMPLE_END] + GRID}
        out[task] = o
    mm_rec, mm_arr = FN.load_run(A.run_id("MM", "a2", *A.CALIB), A.R2_WORK)
    mm_pts = {p["total"] for p in mm_rec["points"]}
    out["Sb_agreement"] = dict(MMS={str(t): sb_agreement(ctx, "ref", arr_g1, t) for t in [SIMPLE_END] + GRID}, MM_calibration={str(t): sb_agreement(ctx, "ref", mm_arr, t) for t in [SIMPLE_END] + GRID if f"{t}|S|ref" in mm_arr},
                               note="継続領域 Sb の意味の読み手との重み付きの合致率。MM は R2 の校正のシードの実行 ( 15,100 まで MMS と同一の経路 )")
    out["marker_only"] = dict(nll_lower_bound=marker_only_bound(ctx, "ref"), learner_nll={str(t): pts[t]["adapt"]["bind|ref"]["loss"] for t in GRID if t in pts},
                              note="結び付け段の訓練の標本 ( 参照 ) で、標識だけで条件づけた応答の NLL の下限 ( 経験分布の条件つきエントロピー ) と、学習器の NLL ( 全点 )")
    out["pairs_trajectory"] = {str(t): pairs_follow(arr_g1, t, pairs) for t in [SIMPLE_END] + GRID}
    return out


def FN_sm(task: str, arr: dict, tot: int, ctx: Ctx) -> dict:
    from ..r2 import final as F2
    r = F2.sm_layers(task, arr, tot, ctx.sets, ctx.cache)
    d = dict(acc=r["acc"])
    if task == "ref":
        d["events"] = FN.event_values(arr, ctx.sets["M"]["ref"], tot)
        d["values"] = r["values"]
    return d


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    out = build()
    I.j_save(os.path.join(OUT, "g1_residual.json"), out)
    print("done", out["source"])


if __name__ == "__main__":
    main()
