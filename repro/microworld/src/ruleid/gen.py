from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from ..curriculum import docs as DOCS
from ..curriculum import learn as LN
from ..world import cases as C
from ..world import gen as G
from ..world import vocab as V

PJ, FJ, AJ, VERBS, PROPS, AXES2 = LN.PJ, LN.FJ, LN.AJ, LN.VERBS, LN.PROPS, LN.AXES2
YES, NO, UNK, AMB = LN.YES, LN.NO, LN.UNK, LN.AMB


@dataclass(frozen=True)
class Step:
    name: str
    task: str
    params: tuple


ROLE_ANS = LN.ROLE_ANS


def excl_group(rng: random.Random, n_b: int) -> LN.Group:
    u = G.new_u(rng)
    while True:
        A, B = rng.sample(AXES2, 2)
        X, Y = rng.sample(AJ, 2)
        mA, mB = list(V.AXIS_MEMBERS[A]), list(V.AXIS_MEMBERS[B])
        r1, r2 = rng.choice(list(itertools.permutations(("neg", "pos", "none"), 2)))
        pa, pb = rng.choice(mA), rng.choice(mB)
        m = rng.randint(0, n_b)
        chosen = rng.sample([X, Y], m)
        roles = {X: [r1, "none"], Y: [r2, "none"]}
        for sub in chosen:
            roles[sub][1] = rng.choice(["neg", "pos"])
        fl = []
        for sub in (X, Y):
            for prop, role in ((pa, roles[sub][0]), (pb, roles[sub][1])):
                if role != "none":
                    fl.append((sub, prop, role == "neg"))
        rng.shuffle(fl)
        frames = [(A, tuple(mA)), (B, tuple(mB))]
        rng.shuffle(frames)
        fs = [C.s_bel(s, p, neg) for s, p, neg in fl]
        ctx_m = [C.s_frame(a, list(mm)) for a, mm in frames] + fs
        qs = []
        for qsub in (X, Y):
            for ai, (axis, mem, prop) in enumerate(((A, mA, pa), (B, mB, pb))):
                qprop = [x for x in mem if x != prop][0]
                role = roles[qsub][ai]
                if DOCS.allowed_for_learning(DOCS.doc_id(fl, qsub, qprop)):
                    qs.append(LN.Question(role, 1.0, C.q_bel(qsub, qprop), ROLE_ANS[role], UNK, dict(qsub=qsub, qprop=qprop, axis=axis)))
        if qs:
            return LN.Group("excl", "ladder", ("excl", X, Y, A, B), None, ctx_m, list(fs), qs, u, dict(facts=list(fl), A=A, B=B, X=X, Y=Y))


LADDERS: dict[str, list[Step]] = {
    "zen": [Step(f"域 2 人、別の出来事 0 から {d} 件", "zen", ((2,), d)) for d in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12)]
           + [Step(f"域 2 から {n} 人、別の出来事 0 から 12 件", "zen", (tuple(range(2, n + 1)), 12)) for n in (3, 4, 5)],
    "excl": [Step(f"軸 B の事実が 0 から {m} 件 ( 軸 B の枠は常にある )", "excl", (m,)) for m in (0, 1, 2)],
    "ref": [Step(f"出来事 2 から {n} 件", "ref", (n,)) for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)],
}


def make_group(step: Step, rng: random.Random) -> LN.Group:
    if step.task == "zen":
        return LN.zen_range_group(rng, *step.params, "ladder")
    if step.task == "excl":
        return excl_group(rng, *step.params)
    return LN.ref_range_group(rng, *step.params, "ladder")


def sample_docs(step_or_stage, task: str, n_groups: int, seed: int, paired: bool) -> list[LN.Item]:
    """学習の分布の標本。paired が真なら、各 ( 文脈、問い ) について標識あり、なしの両方の文書を含める。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n_groups):
        if isinstance(step_or_stage, Step):
            g = make_group(step_or_stage, rng)
        else:
            g = LN.make_group(rng, task, step_or_stage)
        q = LN.pick_question(rng, g)
        if paired and step_or_stage != "plain":
            out += [g.item(q, True), g.item(q, False)]
        elif paired:
            out += [g.item(q, True), g.item(q, False)]
        else:
            out.append(g.item(q, rng.random() < 0.5))
    return out
