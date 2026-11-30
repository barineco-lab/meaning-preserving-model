from __future__ import annotations

import hashlib
import json
import os
import pickle
from dataclasses import dataclass

import numpy as np

from ..curriculum import compare as CP
from ..curriculum import evalsets as EV
from ..curriculum import run as R
from ..reader import semantic as S
from ..reader.tables import get_tables
from ..ruleid import family as FM
from ..ruleid import features as F
from ..ruleid import gen as GN
from ..ruleid import run as RN
from . import arms as A
from . import match as MT

STAGE_SEEDS = dict(plain=100, simple=110, complex=120, mid=130)
KINDS = ("plain_end", "simple_end", "pre:simple", "pre:mid", "c200:simple", "c200:mid", "complex_end")
KIND_STAGES = {"plain_end": ["plain"], "simple_end": ["simple"], "pre:simple": ["simple"], "pre:mid": ["mid"], "c200:simple": ["complex", "simple"], "c200:mid": ["complex", "mid"], "complex_end": ["complex"]}
PART_NAMES = ("in", "out", "Sb", "Sm", "C", "Ck")
SETS = ("Sb", "Sm", "C")


@dataclass
class Universe:
    task: str
    set_of: np.ndarray
    y: np.ndarray
    marked: np.ndarray
    w: np.ndarray
    gid: np.ndarray
    role: np.ndarray
    nev: np.ndarray
    ck: np.ndarray
    partner: np.ndarray
    names: list

    @property
    def n(self) -> int:
        return int(len(self.y))

    def idx(self, name: str) -> np.ndarray:
        if name == "Ck":
            return np.where((self.set_of == 2) & self.ck)[0]
        return np.where(self.set_of == SETS.index(name))[0]


def _role(task: str, set_name: str, it) -> str:
    if set_name == "C":
        return CP.role_of_complex(task, it)
    return it.role


def _nev(task: str, it) -> int:
    m = it.meta
    if task == "zen":
        return len(m["dist"])
    if task == "excl":
        return len(m["facts"])
    return len(m["seq"])


def build_universe(task: str, sets: dict, names: list[str]) -> tuple[Universe, list]:
    items, set_of, gid_off = [], [], 0
    gids, ws, ys, ms, roles, nevs, cks = [], [], [], [], [], [], []
    blocks = []
    es = sets["S"][task]
    sel = np.where(es.subset == "b")[0]
    blocks.append(("Sb", es, sel))
    if task in sets["M"]:
        es_m = sets["M"][task]
        blocks.append(("Sm", es_m, np.arange(len(es_m.y))))
    es_c = sets["C"][task]
    blocks.append(("C", es_c, np.arange(len(es_c.y))))
    ck_full = EV.c_key_mask(es_c.items) if task == "ref" else np.zeros(len(es_c.y), bool)
    for name, es, idx in blocks:
        local = {g: i for i, g in enumerate(dict.fromkeys(es.gid[idx]))}
        for i in idx:
            it = es.items[i]
            items.append(it)
            set_of.append(SETS.index(name))
            gids.append(gid_off + local[es.gid[i]])
            ws.append(es.w[i])
            ys.append(es.y[i])
            ms.append(bool(es.marked[i]))
            roles.append(_role(task, name, it))
            nevs.append(_nev(task, it))
            cks.append(bool(ck_full[i]) if name == "C" else False)
        gid_off += len(local)
    n = len(items)
    marked = np.array(ms)
    partner = np.zeros(n, int)
    for i in range(0, n, 2):
        if not (marked[i] and not marked[i + 1]) or set_of[i] != set_of[i + 1]:
            raise ValueError(f"標識の対が並んでいない: {i}")
        partner[i], partner[i + 1] = i + 1, i
    uni = Universe(task, np.array(set_of), np.array(ys), marked, np.array(ws, float), np.array(gids), np.array(roles), np.array(nevs), np.array(cks), partner, names)
    return uni, items


def reader_vectors(uni: Universe, items: list, tables) -> dict[str, np.ndarray]:
    ans = np.array([MT.ANS.index(S.read(tables, it.prefix() if hasattr(it, "prefix") else [t.surf for t in it.case.toks[: it.case.q_end + 1]])) for it in items])
    mk_idx = np.where(uni.marked, np.arange(uni.n), uni.partner)
    um_idx = np.where(uni.marked, uni.partner, np.arange(uni.n))
    return dict(R=ans, R_m1=ans[mk_idx], R_m0=ans[um_idx])


def fixed_candidates(uni: Universe, rv: dict) -> dict[str, np.ndarray]:
    out = dict(rv)
    for a in range(4):
        out[f"const:{MT.ANS[a]}"] = np.full(uni.n, a)
    for am in range(4):
        for au in range(4):
            if am != au:
                out[f"marker:{MT.ANS[am]}/{MT.ANS[au]}"] = np.where(uni.marked, am, au)
    return out


def stage_rules(task: str, uni: Universe, items: list, names: list[str], stage: str) -> dict:
    """段の学習の分布の標本 A、B で整合規則を求め、各規則の評価の問いへの答えを返す。"""
    seed = STAGE_SEEDS[stage]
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


def part_index(uni: Universe, kind: str, task: str) -> dict[str, np.ndarray]:
    sb, sm, c, ck = uni.idx("Sb"), uni.idx("Sm"), uni.idx("C"), uni.idx("Ck")
    sm_in = sm if len(sm) else np.zeros(0, int)
    if kind == "plain_end":
        inn = sb if task == "zen" else np.zeros(0, int)
        out = np.setdiff1d(np.arange(uni.n), inn)
    elif kind in ("simple_end", "pre:simple", "c200:simple"):
        inn, out = sb, np.concatenate([sm_in, c])
    elif kind in ("pre:mid", "c200:mid"):
        inn, out = np.concatenate([sb, sm_in]), c
    else:
        inn, out = np.concatenate([sb, sm_in, c]), np.zeros(0, int)
    parts = dict(inn=inn, out=out, Sb=sb, Sm=sm, C=c, Ck=ck)
    parts["in"] = parts.pop("inn")
    return parts


def make_part(uni: Universe, name: str, index: np.ndarray) -> MT.Part:
    g = uni.gid[index]
    _, g_local = np.unique(g, return_inverse=True)
    return MT.Part(name, uni.y[index], uni.marked[index], uni.w[index], g_local, uni.role[index], uni.nev[index], index)


def candidate_vectors(uni: Universe, rules: dict, fixed: dict, kind: str, index: np.ndarray) -> dict[str, np.ndarray]:
    out = {k: v[index] for k, v in fixed.items()}
    for st in KIND_STAGES[kind]:
        r = rules[st]
        for j, nm in enumerate(r["names"]):
            out[f"{st}:{nm}"] = r["pred"][index, j]
    return out


def sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def cache_path(task: str) -> str:
    return os.path.join(A.WORK, f"cands_{task}.pkl")


def build_task(task: str, log=print) -> dict:
    sets = R.eval_sets()
    tables = get_tables()
    uni_names = RN.build_universe(task, sets, tables, stages=("plain", "simple", "mid", "complex"), extra=("S", "C", "M"))["names"]
    uni, items = build_universe(task, sets, uni_names)
    rv = reader_vectors(uni, items, tables)
    fixed = fixed_candidates(uni, rv)
    rules = {st: stage_rules(task, uni, items, uni_names, st) for st in ("plain", "simple", "mid", "complex")}
    for st, r in rules.items():
        log(task, st, len(r["names"]), "rules", flush=True)
    out = dict(task=task, uni=uni, fixed=fixed, rules=rules, feature_names=uni_names, R_equals_item_answers=bool(np.array_equal(rv["R"], uni.y)))
    os.makedirs(A.WORK, exist_ok=True)
    with open(cache_path(task), "wb") as f:
        pickle.dump(out, f)
    return out


def load_task(task: str) -> dict:
    with open(cache_path(task), "rb") as f:
        return pickle.load(f)
