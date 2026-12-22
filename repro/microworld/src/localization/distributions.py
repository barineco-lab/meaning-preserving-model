"""Variable-length lower-bound-inclusive microworld distributions (H1) and shared testbed exporter.

Provides split-disjoint (`SPLIT_TRAIN`, `SPLIT_ACC`, `SPLIT_EVAL`) generation across all three
microworld tasks (`zen`, `excl`, `ref`), upward extrapolation `unseen_len` strictly longer than
every `train` and `complex_var` example, strict same-length/cross-length counterfactual pairing,
pre-train and pre-eval identifiability gates, and a full-body canonical `eval_sha256`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from ..curriculum import docs as DOCS
from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..world import cases as C
from ..world import gen as G
from ..world import vocab as V

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import (  # noqa: E402
    STATUS_CONFIRMED,
    check_rule_identifiability,
    sha256_canonical,
    stringify_evidence,
)

TASKS = ("zen", "excl", "ref")
TASK_TO_ID = {"zen": 0, "excl": 1, "ref": 2}
ANS_LIST = EV.ANS  # ["はい", "いいえ", "わかりません", "どちらとも読めます"]
ANS_TO_ID = EV.ANS_IDX

ROLE_TO_REL = {
    "actor": 0,
    "member": 1,
    "out": 2,
    "neg": 0,
    "pos": 1,
    "none": 2,
    "later": 0,
    "earlier": 1,
}

BIND_VAR_RANGE = dict(
    zen=dict(dom_sizes=(2,), dist_min=0, dist_max=2),
    ref=dict(n_min=2, n_max=3),
)
COMPLEX_VAR_RANGE = dict(
    zen=dict(dom_sizes=(2, 3, 4, 5), dist_min=0, dist_max=12),
    ref=dict(n_min=2, n_max=13),
)
UNSEEN_LEN_RANGE = dict(
    zen=dict(dom_sizes=(5,), dist_min=14, dist_max=16),
    ref=dict(n_min=15, n_max=17),
    excl_axes=("大きさ", "速さ", "年齢"),
)

_SPLIT_CACHE: dict[tuple[str, int], list[Any]] = {}


def meaning_network_answer_id(task_id: int, relation_state: int, operator_marked: int) -> int:
    """Exact ground-truth answer map of the microworld meaning network."""
    if task_id == 0:
        if relation_state == 0:
            return ANS_TO_ID[C.YES]
        if relation_state == 1 and operator_marked == 1:
            return ANS_TO_ID[C.NO]
        return ANS_TO_ID[C.UNK]
    if task_id == 1:
        if operator_marked == 0:
            return ANS_TO_ID[C.UNK]
        if relation_state == 0:
            return ANS_TO_ID[C.YES]
        if relation_state == 1:
            return ANS_TO_ID[C.NO]
        return ANS_TO_ID[C.UNK]
    if task_id == 2:
        if relation_state == 2:
            return ANS_TO_ID[C.UNK]
        if operator_marked == 0:
            return ANS_TO_ID[C.AMB]
        if relation_state == 0:
            return ANS_TO_ID[C.YES]
        return ANS_TO_ID[C.UNK]
    raise ValueError(f"Unknown task_id: {task_id}")


def semantic_state(item: LN.Item) -> dict[str, int]:
    """Extract canonical meaning-network state tuple sigma(x) for any microworld Item."""
    task_id = TASK_TO_ID[item.task]
    rel = ROLE_TO_REL[item.role]
    op = 1 if item.marked else 0
    ans_id = ANS_TO_ID[item.ans]
    expected = meaning_network_answer_id(task_id, rel, op)
    if expected != ans_id:
        raise ValueError(
            f"Meaning-network mismatch for task={item.task} role={item.role} marked={item.marked}: "
            f"expected={ANS_LIST[expected]} got={item.ans}"
        )
    return {
        "task_id": task_id,
        "relation_state": rel,
        "operator_marked": op,
        "answer_id": ans_id,
    }


def _zen_simple_pool(want_split: int) -> list[tuple]:
    key = ("zen_simple", want_split)
    if key not in _SPLIT_CACHE:
        pool = []
        for cont in LN.CONTENTS["zen"]("simple"):
            _, pair, actor, food, _ = cont
            if LN.split_of_id(("zen", tuple(sorted(pair)), actor, food)) == want_split:
                pool.append(cont)
        if not pool:
            raise RuntimeError(f"Empty zen simple pool for split={want_split}")
        _SPLIT_CACHE[key] = pool
    return _SPLIT_CACHE[key]


def _ref_simple_pool(want_split: int) -> list[tuple]:
    key = ("ref_simple", want_split)
    if key not in _SPLIT_CACHE:
        pool = []
        for cont in LN.CONTENTS["ref"]("simple"):
            _, x, y, food, _, prop = cont
            if LN.split_of_id(("ref", ((x, food), (y, food)), prop)) == want_split:
                pool.append(cont)
        if not pool:
            raise RuntimeError(f"Empty ref simple pool for split={want_split}")
        _SPLIT_CACHE[key] = pool
    return _SPLIT_CACHE[key]


def _excl_simple_pool(want_split: int) -> list[tuple]:
    key = ("excl_simple", want_split)
    if key not in _SPLIT_CACHE:
        pool = []
        for cont in LN.CONTENTS["excl"]("simple"):
            _, members, axis, pa = cont
            mem = list(V.AXIS_MEMBERS[axis])
            qprop = [m for m in mem if m != pa][0]
            fl = [(a, pa, r == "neg") for a, r in members if r != "none"]
            valid_qs = [
                (a, r)
                for a, r in members
                if DOCS.split_of_doc(DOCS.doc_id(fl, a, qprop)) == want_split
            ]
            if valid_qs:
                pool.append((cont, valid_qs))
        if not pool:
            raise RuntimeError(f"Empty excl simple pool for split={want_split}")
        _SPLIT_CACHE[key] = pool
    return _SPLIT_CACHE[key]


def _make_zen_group_split(
    rng: random.Random,
    stage: str,
    want_split: int,
    *,
    dom_sizes: tuple[int, ...],
    dist_min: int,
    dist_max: int,
) -> LN.Group:
    marker = rng.choice(["だけ", "のみ"])
    u = G.new_u(rng)
    n = rng.choice(dom_sizes)
    if n == 2:
        pool = _zen_simple_pool(want_split)
        cont = pool[rng.randrange(len(pool))]
        _, pair, actor, food, verb = cont
        dom = list(pair)
        rng.shuffle(dom)
    else:
        for _ in range(10000):
            dom = rng.sample(LN.PJ, n)
            actor = rng.choice(dom)
            food = rng.choice(LN.FJ)
            if LN.split_of_id(("zen", tuple(sorted(dom)), actor, food)) == want_split:
                break
        else:
            raise RuntimeError(f"Could not sample zen group for stage={stage} split={want_split}")
        verb = rng.choice(LN.VERBS)
        cont = ("zen", tuple(sorted(dom)), actor, food)
    other = LN.VERBS[1 - LN.VERBS.index(verb)]
    k = rng.randint(dist_min, dist_max)
    dist = [(rng.choice(LN.PJ), rng.choice(LN.FJ)) for _ in range(k)]
    pos = rng.randrange(k + 1)
    ds = [C.s_event(p, f, other) for p, f in dist]
    member = rng.choice([x for x in dom if x != actor])
    out_p = rng.choice([x for x in LN.PJ if x not in dom])

    def ctx(marked: bool) -> list:
        main = C.s_event(actor, food, verb, marker if marked else None, "AOV")
        return [C.s_domp(dom)] + ds[:pos] + [main] + ds[pos:]

    meta = dict(
        dom=list(dom),
        dist=list(dist),
        actor=actor,
        food=food,
        foodmode=False,
        kind=verb,
        member=member,
        out_p=out_p,
        marker=marker,
    )
    qs = [
        LN.Question(role, 1.0, C.q_ev(p, food, verb), am, au, dict(qp=p))
        for role, p, am, au in (
            ("actor", actor, C.YES, C.YES),
            ("member", member, C.NO, C.UNK),
            ("out", out_p, C.UNK, C.UNK),
        )
    ]
    if stage == "plain":
        qs = [qs[1]]
    return LN.Group("zen", stage, cont, None, ctx(True), ctx(False), qs, u, meta)


def _make_ref_group_split(
    rng: random.Random,
    stage: str,
    want_split: int,
    *,
    n_min: int,
    n_max: int,
) -> LN.Group:
    u = G.new_u(rng)
    n = rng.randint(n_min, n_max)
    if stage == "plain":
        pool = [c for c in LN.CONTENTS["ref"]("plain") if LN.split_of_id(("ref", ((c[1], c[3]),), c[5])) == want_split]
        if not pool:
            raise RuntimeError(f"Empty ref plain pool for split={want_split}")
        _, x, y, food, verb, prop = pool[rng.randrange(len(pool))]
        seq = [(x, food)]
        z = rng.choice([p for p in LN.PJ if p not in (x, y)])
    elif n == 2:
        pool = _ref_simple_pool(want_split)
        _, x, y, food, verb, prop = pool[rng.randrange(len(pool))]
        seq = [(x, food), (y, food)]
        z = rng.choice([p for p in LN.PJ if p not in (x, y)])
    else:
        for _ in range(10000):
            food = rng.choice(LN.FJ)
            person_pool = rng.sample(LN.PJ, len(LN.PJ))
            x, y, z = person_pool.pop(), person_pool.pop(), person_pool.pop()
            i, j = sorted(rng.sample(range(n), 2))
            verb = rng.choice(LN.VERBS)
            zk = rng.choice([k for k in range(n) if k not in (i, j)])
            seq = []
            for k in range(n):
                if k == i:
                    seq.append((x, food))
                elif k == j:
                    seq.append((y, food))
                elif k == zk:
                    seq.append((z, rng.choice([f for f in LN.FJ if f != food])))
                else:
                    seq.append((rng.choice(person_pool), rng.choice([f for f in LN.FJ if f != food])))
            prop = rng.choice(LN.PROPS)
            if LN.split_of_id(("ref", tuple(seq), prop)) == want_split:
                break
        else:
            raise RuntimeError(f"Could not sample ref group for stage={stage} split={want_split}")
    evs = [C.s_event(a, f, verb) for a, f in seq]
    ctx_m = evs + [C.s_bel(food, prop, False, sono=True)]
    ctx_u = evs + [C.s_bel(food, prop, False, sono=False)]
    w = LN.REF_ROLE_W
    qs = [
        LN.Question("later", w["later"], C.q_rel(y, verb, food, prop), C.YES, C.AMB, dict(qp=y)),
        LN.Question("earlier", w["earlier"], C.q_rel(x, verb, food, prop), C.UNK, C.AMB, dict(qp=x)),
        LN.Question("none", w["none"], C.q_rel(z, verb, food, prop), C.UNK, C.UNK, dict(qp=z)),
    ]
    if stage == "plain":
        qs = [qs[0]]
    return LN.Group("ref", stage, ("ref", tuple(seq), prop), None, ctx_m, ctx_u, qs, u, dict(seq=list(seq), F=food, prop=prop, kind=verb))


def _make_excl_group_split(rng: random.Random, stage: str, want_split: int) -> LN.Group:
    u = G.new_u(rng)
    if stage == "plain":
        for _ in range(10000):
            cont = rng.choice(LN.CONTENTS["excl"]("plain"))
            _, members, axis, pa = cont
            mem = list(V.AXIS_MEMBERS[axis])
            qprop = [m for m in mem if m != pa][0]
            fl = [(a, pa, r == "neg") for a, r in members if r != "none"]
            a, r = members[0]
            if DOCS.split_of_doc(DOCS.doc_id(fl, a, qprop)) == want_split:
                fs = [C.s_bel(s, p, neg) for s, p, neg in fl]
                ctx_m = [C.s_frame(axis, mem)] + fs
                qs = [LN.Question(r, 1.0, C.q_bel(a, qprop), LN.ROLE_ANS[r], C.UNK, dict(qsub=a, qprop=qprop, axis=axis))]
                return LN.Group("excl", stage, cont, None, ctx_m, list(fs), qs, u, dict(facts=list(fl), axis=axis))
        raise RuntimeError(f"Could not sample excl plain group for split={want_split}")

    if stage in ("simple", "bind_fixed", "bind_var", "mid"):
        pool = _excl_simple_pool(want_split)
        cont, valid_qs = pool[rng.randrange(len(pool))]
        _, members, axis, pa = cont
        mem = list(V.AXIS_MEMBERS[axis])
        qprop = [m for m in mem if m != pa][0]
        fl = [(a, pa, r == "neg") for a, r in members if r != "none"]
        rng.shuffle(fl)
        fs = [C.s_bel(s, p, neg) for s, p, neg in fl]
        ctx_m = [C.s_frame(axis, mem)] + fs
        qs = [
            LN.Question(r, 1.0, C.q_bel(a, qprop), LN.ROLE_ANS[r], C.UNK, dict(qsub=a, qprop=qprop, axis=axis))
            for a, r in valid_qs
        ]
        return LN.Group("excl", stage, cont, None, ctx_m, list(fs), qs, u, dict(facts=list(fl), axis=axis))

    if stage == "complex":
        for _ in range(10000):
            ax_a, ax_b = rng.sample(LN.AXES2, 2)
            sub_x, sub_y = rng.sample(LN.AJ, 2)
            rx, ry = rng.choice(LN.ROLE_PAIRS), rng.choice(LN.ROLE_PAIRS)
            mem_a, mem_b = list(V.AXIS_MEMBERS[ax_a]), list(V.AXIS_MEMBERS[ax_b])
            pa, pb = rng.choice(mem_a), rng.choice(mem_b)
            roles = {sub_x: rx, sub_y: ry}
            fl = []
            for sub in (sub_x, sub_y):
                for prop, role in ((pa, roles[sub][0]), (pb, roles[sub][1])):
                    if role != "none":
                        fl.append((sub, prop, role == "neg"))
            qs = []
            for qsub in (sub_x, sub_y):
                for ai, (axis, mem, prop) in enumerate(((ax_a, mem_a, pa), (ax_b, mem_b, pb))):
                    qprop = [m for m in mem if m != prop][0]
                    role = roles[qsub][ai]
                    if DOCS.split_of_doc(DOCS.doc_id(fl, qsub, qprop)) == want_split:
                        qs.append(
                            LN.Question(role, 1.0, C.q_bel(qsub, qprop), LN.ROLE_ANS[role], C.UNK, dict(qsub=qsub, qprop=qprop, axis=axis))
                        )
            if qs:
                rng.shuffle(fl)
                frames = [(ax_a, tuple(mem_a)), (ax_b, tuple(mem_b))]
                rng.shuffle(frames)
                fs = [C.s_bel(s, p, neg) for s, p, neg in fl]
                ctx_m = [C.s_frame(a, list(m)) for a, m in frames] + fs
                struct = LN.complex_excl_struct(sub_x, sub_y, ax_a, ax_b, pa, pb, rx, ry)
                return LN.Group("excl", stage, ("excl",) + struct, None, ctx_m, list(fs), qs, u, dict(facts=list(fl), A=ax_a, B=ax_b, X=sub_x, Y=sub_y))
        raise RuntimeError(f"Could not sample excl complex group for split={want_split}")

    if stage == "complex_var":
        sub_stage = "simple" if rng.random() < 0.5 else "complex"
        return _make_excl_group_split(rng, sub_stage, want_split)

    if stage == "unseen_len":
        # 7 animals x 3 binary axes (20-21 facts) guarantees token length >= 106 even when marked=False,
        # strictly exceeding train and complex_var maxima (98 tokens) across all tasks.
        axes = list(UNSEEN_LEN_RANGE["excl_axes"])
        for _ in range(10000):
            chosen_props = {ax: rng.choice(list(V.AXIS_MEMBERS[ax])) for ax in axes}
            qsub = rng.choice(LN.AJ)
            qaxis = rng.choice(axes)
            qrole = rng.choice(("neg", "pos", "none"))
            qmem = list(V.AXIS_MEMBERS[qaxis])
            qprop = [m for m in qmem if m != chosen_props[qaxis]][0]
            fl = []
            for sub in LN.AJ:
                for ax in axes:
                    if sub == qsub and ax == qaxis:
                        role = qrole
                    else:
                        role = rng.choice(("neg", "pos"))
                    if role != "none":
                        fl.append((sub, chosen_props[ax], role == "neg"))
            if DOCS.split_of_doc(DOCS.doc_id(fl, qsub, qprop)) != want_split:
                continue
            rng.shuffle(fl)
            frames = [(ax, tuple(V.AXIS_MEMBERS[ax])) for ax in axes]
            rng.shuffle(frames)
            fs = [C.s_bel(s, p, neg) for s, p, neg in fl]
            ctx_m = [C.s_frame(a, list(m)) for a, m in frames] + fs
            qs = [
                LN.Question(qrole, 1.0, C.q_bel(qsub, qprop), LN.ROLE_ANS[qrole], C.UNK, dict(qsub=qsub, qprop=qprop, axis=qaxis))
            ]
            return LN.Group(
                "excl",
                stage,
                ("excl_unseen", tuple(sorted(fl)), qsub, qprop),
                None,
                ctx_m,
                list(fs),
                qs,
                u,
                dict(facts=list(fl), axes=axes),
            )
        raise RuntimeError(f"Could not sample excl unseen_len group for split={want_split}")

    raise ValueError(f"Unknown stage: {stage!r}")


def make_group_v2(
    rng: random.Random,
    task: str,
    stage: str,
    *,
    want_split: int = LN.SPLIT_TRAIN,
) -> LN.Group:
    """Generate a split-disjoint microworld group for legacy and variable-length stages."""
    if task == "excl":
        return _make_excl_group_split(rng, stage, want_split)
    if task == "zen":
        if stage in ("plain", "simple"):
            return _make_zen_group_split(rng, stage, want_split, dom_sizes=(2,), dist_min=0, dist_max=0)
        if stage == "bind_fixed":
            return _make_zen_group_split(rng, stage, want_split, dom_sizes=(2,), dist_min=2, dist_max=2)
        if stage == "bind_var":
            return _make_zen_group_split(rng, stage, want_split, **BIND_VAR_RANGE["zen"])
        if stage == "mid":
            return _make_zen_group_split(rng, stage, want_split, dom_sizes=(2,), dist_min=0, dist_max=3)
        if stage == "complex":
            return _make_zen_group_split(rng, stage, want_split, dom_sizes=(3, 4, 5), dist_min=0, dist_max=12)
        if stage == "complex_var":
            return _make_zen_group_split(rng, stage, want_split, **COMPLEX_VAR_RANGE["zen"])
        if stage == "unseen_len":
            return _make_zen_group_split(rng, stage, want_split, **UNSEEN_LEN_RANGE["zen"])
        raise ValueError(f"Unknown stage: {stage!r}")
    if task == "ref":
        if stage in ("plain", "simple"):
            return _make_ref_group_split(rng, stage, want_split, n_min=2, n_max=2)
        if stage == "bind_fixed":
            return _make_ref_group_split(rng, stage, want_split, n_min=3, n_max=3)
        if stage == "bind_var":
            return _make_ref_group_split(rng, stage, want_split, **BIND_VAR_RANGE["ref"])
        if stage == "mid":
            return _make_ref_group_split(rng, stage, want_split, n_min=2, n_max=5)
        if stage == "complex":
            return _make_ref_group_split(rng, stage, want_split, n_min=3, n_max=13)
        if stage == "complex_var":
            return _make_ref_group_split(rng, stage, want_split, **COMPLEX_VAR_RANGE["ref"])
        if stage == "unseen_len":
            return _make_ref_group_split(rng, stage, want_split, **UNSEEN_LEN_RANGE["ref"])
        raise ValueError(f"Unknown stage: {stage!r}")
    raise ValueError(f"Unknown task: {task!r}")


def sample_item_v2(
    rng: random.Random,
    task: str,
    stage: str,
    marked: bool | None = None,
    *,
    want_split: int = LN.SPLIT_TRAIN,
) -> LN.Item:
    g = make_group_v2(rng, task, stage, want_split=want_split)
    q = LN.pick_question(rng, g)
    return g.item(q, rng.random() < 0.5 if marked is None else marked)


def sample_balanced_items(
    rng: random.Random,
    stage: str,
    n_per_task: int,
    split_tag: str,
    *,
    want_split: int = LN.SPLIT_TRAIN,
) -> list[dict[str, Any]]:
    """Sample balanced items across (task, marked) for a split and serialize with semantic state."""
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        for i in range(n_per_task):
            marked = (i % 2) == 0
            it = sample_item_v2(rng, task, stage, marked=marked, want_split=want_split)
            st = semantic_state(it)
            prefix_toks = it.prefix()
            rows.append(
                {
                    "id": f"{split_tag}-{stage}-{task}-{i:04d}",
                    "split": split_tag,
                    "stage": stage,
                    "task": task,
                    "role": it.role,
                    "marked": bool(it.marked),
                    "tokens": prefix_toks,
                    "token_ids": [V.ID[V.BOS]] + V.encode(prefix_toks),
                    "answer": it.ans,
                    "answer_id": st["answer_id"],
                    "task_id": st["task_id"],
                    "relation_state": st["relation_state"],
                    "operator_marked": st["operator_marked"],
                }
            )
    return rows


def _valid_cf_target(kind: str, task_id: int, base: dict[str, Any], src: dict[str, Any]) -> int | None:
    if base["id"] == src["id"]:
        return None
    if kind == "do_relation":
        exp_id = meaning_network_answer_id(task_id, src["relation_state"], base["operator_marked"])
        return exp_id if exp_id != base["answer_id"] else None
    if kind == "do_operator":
        exp_id = meaning_network_answer_id(task_id, base["relation_state"], src["operator_marked"])
        return exp_id if exp_id != base["answer_id"] else None
    if kind == "do_complement":
        return base["answer_id"] if src["answer_id"] != base["answer_id"] else None
    raise ValueError(f"Unknown counterfactual intervention kind: {kind!r}")


def build_counterfactual_pairs(
    eval_splits: dict[str, list[dict[str, Any]]],
    seed: int = 202604,
    n_per_kind: int = 120,
) -> list[dict[str, Any]]:
    """Build held-out minimal intervention pairs with strict same-length / cross-length invariants.

    Invariant:
      - `cross_length is False` iff `len(base_tokens) == len(source_tokens)`.
      - `cross_length is True` iff `len(base_tokens) != len(source_tokens)`.
      - Every intervention kind (`do_relation`, `do_operator`, `do_complement`) includes both
        same-length and cross-length pairs. Note that in `zen` and `ref`, `marked=True` vs
        `marked=False` have opposite token-length parities, so exact equal-length `do_operator`
        pairs exist only in `excl`; `zen`/`ref` `do_operator` pairs are tagged `cross_length=True`.
    """
    rng = random.Random(seed)
    short_pool = eval_splits["simple"]
    long_pool = eval_splits["mid"] + eval_splits["complex_var"] + eval_splits["unseen_len"]
    all_pool = short_pool + eval_splits["bind_var"] + long_pool

    by_task_all: dict[str, list[dict[str, Any]]] = {t: [] for t in TASKS}
    by_task_short: dict[str, list[dict[str, Any]]] = {t: [] for t in TASKS}
    by_task_long: dict[str, list[dict[str, Any]]] = {t: [] for t in TASKS}
    by_task_len: dict[str, dict[int, list[dict[str, Any]]]] = {t: {} for t in TASKS}

    for row in all_pool:
        t = row["task"]
        by_task_all[t].append(row)
        by_task_len[t].setdefault(len(row["tokens"]), []).append(row)
    for row in short_pool:
        by_task_short[row["task"]].append(row)
    for row in long_pool:
        by_task_long[row["task"]].append(row)

    pairs: list[dict[str, Any]] = []
    per_task = n_per_kind // len(TASKS)

    for kind in ("do_relation", "do_operator", "do_complement"):
        for task in TASKS:
            task_id = TASK_TO_ID[task]
            # Precompute exact same-length candidate pairs for this (kind, task).
            same_len_candidates: list[tuple[dict[str, Any], dict[str, Any], int]] = []
            for length, bucket in sorted(by_task_len[task].items()):
                if len(bucket) < 2:
                    continue
                for base in bucket:
                    for src in bucket:
                        exp_id = _valid_cf_target(kind, task_id, base, src)
                        if exp_id is not None:
                            same_len_candidates.append((base, src, exp_id))
            rng.shuffle(same_len_candidates)
            same_idx = 0

            created = 0
            attempts = 0
            while created < per_task and attempts < per_task * 400:
                attempts += 1
                want_cross = (created % 2) == 1
                if not want_cross and same_len_candidates:
                    base, src, exp_id = same_len_candidates[same_idx % len(same_len_candidates)]
                    same_idx += 1
                else:
                    if want_cross:
                        base = rng.choice(by_task_long[task])
                        src = rng.choice(by_task_short[task])
                    else:
                        base = rng.choice(by_task_all[task])
                        src = rng.choice(by_task_all[task])
                    if want_cross and len(base["tokens"]) == len(src["tokens"]):
                        continue
                    exp_id_opt = _valid_cf_target(kind, task_id, base, src)
                    if exp_id_opt is None:
                        continue
                    exp_id = exp_id_opt

                actual_cross = len(base["tokens"]) != len(src["tokens"])
                if not want_cross and same_len_candidates and actual_cross:
                    raise RuntimeError(f"Same-length invariant violated for {kind}/{task}")
                if want_cross and not actual_cross:
                    continue

                pairs.append(
                    {
                        "id": f"cf-{kind}-{task}-{created:03d}",
                        "intervention": kind,
                        "task": task,
                        "task_id": task_id,
                        "cross_length": actual_cross,
                        "base_id": base["id"],
                        "source_id": src["id"],
                        "base_tokens": base["tokens"],
                        "source_tokens": src["tokens"],
                        "base_token_ids": base["token_ids"],
                        "source_token_ids": src["token_ids"],
                        "base_answer": base["answer"],
                        "base_answer_id": base["answer_id"],
                        "source_answer": src["answer"],
                        "source_answer_id": src["answer_id"],
                        "expected_answer": ANS_LIST[exp_id],
                        "expected_answer_id": exp_id,
                    }
                )
                created += 1
            if created != per_task:
                raise RuntimeError(f"Only created {created}/{per_task} pairs for {kind}/{task}")

    for p in pairs:
        expected_cross = len(p["base_tokens"]) != len(p["source_tokens"])
        if p["cross_length"] is not expected_cross:
            raise RuntimeError(
                f"Counterfactual pair {p['id']} has cross_length={p['cross_length']} "
                f"with lens {len(p['base_tokens'])} vs {len(p['source_tokens'])}"
            )
    return pairs


def compute_surface_competitor_predictions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute naive surface shortcut predictions for pre-evaluation identifiability certification."""
    preds: list[dict[str, Any]] = []
    for r in rows:
        toks = r["tokens"]
        has_marker = any(t in ("だけ", "のみ", "その", "どちら", "どれ") for t in toks)
        has_neg = "ありません" in toks
        is_short = len(toks) <= 24
        preds.append(
            {
                "id": r["id"],
                "predictions": {
                    "C_sem": r["answer"],
                    "C_always_yes": C.YES,
                    "C_always_unk": C.UNK,
                    "C_marker_only": C.YES if has_marker else C.UNK,
                    "C_len_short_yes": C.YES if is_short else C.NO,
                    "C_neg_surface": C.YES if has_neg else C.NO,
                },
            }
        )
    return preds


def _serialize_gate(gate: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": gate["status"],
        "certificate_sha256": gate["certificate_sha256"],
        "residuals": gate["residuals"],
        "equivalence_classes": gate["equivalence_classes"],
        "certificate": gate["certificate"],
    }


def compute_testbed_eval_sha256(testbed: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over every critical field of a shared testbed body."""
    payload = {
        "source_identity": testbed["source_identity"],
        "source_revision": testbed["source_revision"],
        "seed": testbed["seed"],
        "train": testbed["train"],
        "val": testbed["val"],
        "eval_splits": testbed["eval_splits"],
        "counterfactual_pairs": testbed["counterfactual_pairs"],
    }
    return sha256_canonical(stringify_evidence(payload))


def build_shared_testbed(seed: int = 2026, *, source_revision: str = "v2") -> dict[str, Any]:
    """Build deterministic split-disjoint shared testbed for H1, H2, H3, and H4."""
    rng_train = random.Random(seed + 1)
    rng_val = random.Random(seed + 2)
    rng_eval = random.Random(seed + 3)

    train_rows = (
        sample_balanced_items(rng_train, "simple", 100, "train_simple", want_split=LN.SPLIT_TRAIN)
        + sample_balanced_items(rng_train, "bind_var", 150, "train_bind_var", want_split=LN.SPLIT_TRAIN)
        + sample_balanced_items(rng_train, "complex_var", 150, "train_complex_var", want_split=LN.SPLIT_TRAIN)
    )
    val_rows = (
        sample_balanced_items(rng_val, "simple", 40, "val_simple", want_split=LN.SPLIT_ACC)
        + sample_balanced_items(rng_val, "bind_var", 40, "val_bind_var", want_split=LN.SPLIT_ACC)
        + sample_balanced_items(rng_val, "complex_var", 40, "val_complex_var", want_split=LN.SPLIT_ACC)
    )

    eval_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("simple", "bind_fixed", "bind_var", "mid", "complex_var", "unseen_len"):
        eval_splits[split_name] = sample_balanced_items(
            rng_eval, split_name, 100, f"eval_{split_name}", want_split=LN.SPLIT_EVAL
        )

    # Enforce strict zero overlap across train, val, and eval_splits at token-sequence level.
    train_toks = {tuple(r["tokens"]) for r in train_rows}
    val_toks = {tuple(r["tokens"]) for r in val_rows}
    all_eval_rows = [r for rows in eval_splits.values() for r in rows]
    eval_toks = {tuple(r["tokens"]) for r in all_eval_rows}
    if train_toks & eval_toks:
        raise RuntimeError(f"Train/eval token overlap detected: {len(train_toks & eval_toks)} items")
    if train_toks & val_toks:
        raise RuntimeError(f"Train/val token overlap detected: {len(train_toks & val_toks)} items")
    if val_toks & eval_toks:
        raise RuntimeError(f"Val/eval token overlap detected: {len(val_toks & eval_toks)} items")

    max_train_len = max(len(r["tokens"]) for r in train_rows)
    max_complex_len = max(len(r["tokens"]) for r in eval_splits["complex_var"])
    min_unseen_len = min(len(r["tokens"]) for r in eval_splits["unseen_len"])
    if min_unseen_len <= max(max_train_len, max_complex_len):
        raise RuntimeError(
            f"unseen_len min length ({min_unseen_len}) does not strictly exceed "
            f"train ({max_train_len}) and complex_var ({max_complex_len}) maxima"
        )

    cf_pairs = build_counterfactual_pairs(eval_splits, seed=seed + 100, n_per_kind=120)

    candidates = (
        "C_sem",
        "C_always_yes",
        "C_always_unk",
        "C_marker_only",
        "C_len_short_yes",
        "C_neg_surface",
    )

    train_preds = compute_surface_competitor_predictions(train_rows)
    train_gate = check_rule_identifiability(
        train_preds,
        candidates=candidates,
        semantic_candidate="C_sem",
        mode="train",
        min_diff=64,
        source_id="microworld-shared-testbed",
        source_rev=source_revision,
        coordinate="train_all_splits",
    )
    if train_gate["status"] != STATUS_CONFIRMED:
        raise RuntimeError(f"Shared testbed train identifiability failed: {train_gate['residuals']}")

    eval_preds = compute_surface_competitor_predictions(all_eval_rows)
    eval_gate = check_rule_identifiability(
        eval_preds,
        candidates=candidates,
        semantic_candidate="C_sem",
        mode="eval",
        min_diff=64,
        source_id="microworld-shared-testbed",
        source_rev=source_revision,
        coordinate="eval_all_splits",
    )
    if eval_gate["status"] != STATUS_CONFIRMED:
        raise RuntimeError(f"Shared testbed eval identifiability failed: {eval_gate['residuals']}")

    body: dict[str, Any] = {
        "source_identity": "microworld-shared-testbed",
        "source_revision": source_revision,
        "seed": seed,
        "train": train_rows,
        "val": val_rows,
        "eval_splits": eval_splits,
        "counterfactual_pairs": cf_pairs,
        "train_identifiability_gate": _serialize_gate(train_gate),
        "identifiability_gate": _serialize_gate(eval_gate),
    }
    body["eval_sha256"] = compute_testbed_eval_sha256(body)
    return body


def export_shared_testbed(output_path: Path, seed: int = 2026, *, source_revision: str = "v2") -> dict[str, Any]:
    testbed = build_shared_testbed(seed=seed, source_revision=source_revision)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(testbed, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return testbed


def main() -> None:
    parser = argparse.ArgumentParser(description="Export split-disjoint shared microworld testbed v2")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v2.json",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--source-revision", default="v2")
    args = parser.parse_args()
    tb = export_shared_testbed(args.output, seed=args.seed, source_revision=args.source_revision)
    print(
        f"[testbed] exported -> {args.output} "
        f"train={len(tb['train'])} val={len(tb['val'])} "
        f"eval_splits={ {k: len(v) for k, v in tb['eval_splits'].items()} } "
        f"cf_pairs={len(tb['counterfactual_pairs'])} "
        f"train_ident={tb['train_identifiability_gate']['status']} "
        f"eval_ident={tb['identifiability_gate']['status']} "
        f"eval_sha256={tb['eval_sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
