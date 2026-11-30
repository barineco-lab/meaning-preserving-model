"""段 R1s の候補: 結び付け段の整合規則と、分割点の点の種類の評価の部分。R1 の候補の記録 ( work/r1 ) を土台にする。"""
from __future__ import annotations

import os
import pickle

import numpy as np

from ..r1 import cands as CD
from ..r1 import match as MT
from ..r1 import residual as RS
from ..ruleid import features as F
from ..ruleid import gen as GN
from ..ruleid import run as RN
from ..run import ident as I
from . import arms as A

BIND_SEED = 140
NEW_KINDS = ("split", "mms21500")
KIND_STAGES = {"split": ["bind"], "mms21500": ["mid", "bind"]}
PART_NAMES = ("in", "out", "Sb", "Sm", "Sm3", "C", "Ck")


def bind_rules_path(task: str) -> str:
    return os.path.join(A.WORK, f"bind_rules_{task}.pkl")


def stage_rules(task: str, uni, items: list, names: list[str], stage: str, seed: int) -> dict:
    """R1 の stage_rules と同じ手続き ( 標本 A、B の両方で答えが 0.99 以上一致する整合規則 )。標本のシードを引数にする。"""
    from ..ruleid import family as FM
    ng = RN.N_DOCS
    Ad = GN.sample_docs(stage, task, ng, seed, False)
    Bd = GN.sample_docs(stage, task, ng, seed + 1, False)
    XA, _ = F.feature_matrix(Ad, names)
    XB, _ = F.feature_matrix(Bd, names)
    yA, mA = RN.labels(Ad)
    yB, mB = RN.labels(Bd)
    Xu, _ = F.feature_matrix(items, names)
    ev = {"U": FM.EvalData(Xu, uni.y, uni.marked.astype(int), uni.w, np.ones(uni.n, bool))}
    mcol = names.index("marked")
    rule_names, preds, fits, fams = [], [], [], []
    for fk, fam in RN.FAMILIES.items():
        res, fn, single = RN.scan_family(fam, XA, yA, mA, XB, yB, mB, ev, names, mcol, keep_pred=True)
        for rec in res["rows"]:
            if "sel" not in rec:
                continue
            sel = rec["sel"]
            pr = rec["ev"]["U"]["pred"]
            for k, s_ in enumerate(sel):
                rule_names.append(f"{fk}|{FM.rule_name((rec['i'], int(rec['js'][s_])), fn, single, fam['ext'])}")
                fits.append(float(min(rec["fitA"][s_], rec["fitB"][s_])))
                fams.append(fk)
            preds.append(pr)
    pred = np.concatenate(preds, axis=1) if preds else np.zeros((uni.n, 0), np.int8)
    return dict(stage=stage, names=rule_names, fit=fits, family=fams, pred=pred, seed=seed)


def build_bind_rules(task: str, log=print) -> dict:
    from ..curriculum import run as R
    base = CD.load_task(task)
    sets = R.eval_sets()
    uni, items = CD.build_universe(task, sets, base["feature_names"])
    r = stage_rules(task, uni, items, base["feature_names"], "bind", BIND_SEED)
    log(task, "bind", len(r["names"]), "rules", flush=True)
    os.makedirs(A.WORK, exist_ok=True)
    with open(bind_rules_path(task), "wb") as f:
        pickle.dump(r, f)
    return r


def load_task(task: str) -> dict:
    d = CD.load_task(task)
    with open(bind_rules_path(task), "rb") as f:
        d["rules"]["bind"] = pickle.load(f)
    return d


def part_index(uni, kind: str, task: str) -> dict[str, np.ndarray]:
    if kind not in NEW_KINDS:
        parts = CD.part_index(uni, kind, task)
        parts["Sm3"] = np.zeros(0, int)
        return parts
    sb, sm, c, ck = uni.idx("Sb"), uni.idx("Sm"), uni.idx("C"), uni.idx("Ck")
    if len(sm) == 0:
        raise ValueError("Sm が無い")
    nb = A.BIND_NEV[task]
    sm_in = sm[uni.nev[sm] == nb]
    sm_rest = sm[uni.nev[sm] != nb]
    return {"in": np.concatenate([sb, sm_in]), "out": np.concatenate([sm_rest, c]), "Sb": sb, "Sm": sm, "Sm3": sm_in, "C": c, "Ck": ck}


def candidate_vectors(uni, rules: dict, fixed: dict, kind: str, index: np.ndarray) -> dict[str, np.ndarray]:
    if kind not in NEW_KINDS:
        return CD.candidate_vectors(uni, rules, fixed, kind, index)
    out = {k: v[index] for k, v in fixed.items()}
    for st in KIND_STAGES[kind]:
        r = rules[st]
        for j, nm in enumerate(r["names"]):
            out[f"{st}:{nm}"] = r["pred"][index, j]
    return out


class Cache(RS.Cache):
    def task(self, task: str) -> dict:
        if task not in self.tasks:
            self.tasks[task] = load_task(task)
        return self.tasks[task]

    def part_classes(self, task: str, kind: str, pname: str):
        key = (task, kind, pname)
        if key not in self.classes:
            d = self.task(task)
            parts = part_index(d["uni"], kind, task)
            idx = parts[pname]
            part = CD.make_part(d["uni"], pname, idx)
            cv = candidate_vectors(d["uni"], d["rules"], d["fixed"], kind, idx)
            t = self.t_reg[task][f"{kind}|{pname}"]["t"]
            self.classes[key] = (part, MT.make_classes(part, cv, cv["R"], t), idx)
        return self.classes[key]


def derive_task(task: str, log=print) -> dict:
    d = load_task(task)
    uni, fixed, rules = d["uni"], d["fixed"], d["rules"]
    out = {}
    for kind in NEW_KINDS:
        parts = part_index(uni, kind, task)
        for pname in PART_NAMES:
            idx = parts[pname]
            if len(idx) == 0:
                continue
            part = CD.make_part(uni, pname, idx)
            cv = candidate_vectors(uni, rules, fixed, kind, idx)
            res = MT.derive_t(part, cv, cv["R"])
            prep = MT.prepare(part, cv, cv["R"])
            classes = MT.merge(prep, res["t"] or MT.T_MIN)
            out[f"{kind}|{pname}"] = dict(task=task, kind=kind, part=pname, q=part.q, G=part.G, n_candidates=len(cv), n_classes_before_merge=len(prep.base), n_classes=len(classes), t=res["t"],
                                         t_rates={str(k): v for k, v in res["rates"].items()}, seed=res["seed"], trials=res["trials"], eps=res["eps"])
            log(task, kind, pname, "t=", res["t"], "classes", len(prep.base), "->", len(classes), flush=True)
    return out


def load_t() -> dict:
    """R1 の併合の下限 t ( 全域と参照 ) に、分割点の点の種類の t を加えた辞書。"""
    from ..r1 import kd as KD
    t = KD.load_t()
    for task in A.JUDGED:
        p = os.path.join(A.REC, f"merge_t_{task}.json")
        if os.path.exists(p):
            t[task] = {**t[task], **I.j_load(p)}
    return t
