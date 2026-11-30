import random

import numpy as np
import pytest

from src.curriculum import learn as LN
from src.curriculum.sampler import StageSampler
from src.r1s import arms as A
from src.r1s import level as LV
from src.reader import semantic as S
from src.reader.tables import get_tables

EXPECTED_DIGEST = "fe3235c5902280e44182c2bf8392f024fedd8cb3651ea3aec91b01810b2668b9"


@pytest.fixture(scope="module")
def tables():
    return get_tables()


def test_ref_bind_items_have_three_events_with_present_z_and_roles(tables):
    rng = random.Random(7)
    removed = LN.removed("ref")
    roles = {"later": 0, "earlier": 0, "none": 0}
    n = 3000
    for _ in range(n):
        it = LN.sample_item(rng, "ref", "bind")
        seq, F = it.meta["seq"], it.meta["F"]
        assert len(seq) == 3
        assert sum(1 for _, f in seq if f == F) == 2 and sum(1 for _, f in seq if f != F) == 1
        assert S.read(tables, it.prefix()) == it.ans
        roles[it.role] += 1
        same = [a for a, f in seq if f == F]
        assert (same[0], same[1]) not in removed
        if it.role == "none":
            assert it.meta["qp"] in {a for a, _ in seq}
    for k, p in (("later", 0.5), ("earlier", 0.25), ("none", 0.25)):
        assert abs(roles[k] / n - p) < 0.04


def test_zen_bind_items_have_two_other_events_and_equal_roles(tables):
    rng = random.Random(8)
    roles = {"actor": 0, "member": 0, "out": 0}
    n = 3000
    removed = LN.removed("zen")
    for _ in range(n):
        it = LN.sample_item(rng, "zen", "bind")
        assert len(it.meta["dom"]) == 2 and len(it.meta["dist"]) == 2
        assert S.read(tables, it.prefix()) == it.ans
        assert LN.key_of(it.content) not in removed if len(it.content) == 5 else True
        roles[it.role] += 1
    for v in roles.values():
        assert abs(v / n - 1 / 3) < 0.04


def test_excl_bind_is_simple_stage_distribution():
    r1, r2 = random.Random(9), random.Random(9)
    a = [LN.make_group(r1, "excl", "bind").content for _ in range(50)]
    b = [LN.make_group(r2, "excl", "simple").content for _ in range(50)]
    assert a == b


def test_existing_stage_generation_digest_is_unchanged():
    import hashlib
    h = hashlib.sha256()
    for stage in ("plain", "simple", "mid", "complex"):
        for t in ("zen", "ref", "excl"):
            rng = random.Random(77)
            for _ in range(60):
                h.update(" ".join(LN.sample_item(rng, t, stage).doc()).encode("utf-8"))
    assert h.hexdigest() == EXPECTED_DIGEST


def test_sampler_streams_equal_except_bind_interval():
    mm = StageSampler(20001, A.U_STAGE, "normal", A.schedule("MM"))
    ms = StageSampler(20001, A.U_STAGE, "normal", A.schedule("MMS"))
    first = [s for s in (0, 5000, 15099)]
    late = [s for s in (18875, 20000, 22649, 22650, 30199)]
    inside = [15100, 16000, 18874]
    assert all(mm.batch(s)[0] == ms.batch(s)[0] for s in first + late)
    assert all(mm.batch(s)[0] != ms.batch(s)[0] for s in inside)
    assert sum(A.schedule("MMS")[i][1] for i in range(5)) == 30200


def test_schedule_and_save_totals():
    assert A.save_totals("MMS")["bind_end"] == 18875
    assert "bind_end" not in A.save_totals("MM")
    assert A.stage_bounds("MMS") == [7550, 15100, 18875, 22650, 30200]


def test_branch_alpha_beta_gamma_fluctuation_and_boundaries():
    b = LV.branch
    assert b("残る", 3, 6, 6)["branch"] == LV.ALPHA
    assert b("残る", 6, 6, 0)["branch"] == LV.BETA
    assert b("残る", 6, 0, 6)["branch"] == LV.GAMMA
    assert b("残る", 6, 3, 6)["branch"] == LV.FLUCT
    assert b("残る", 6, 0, 3)["branch"] == LV.FLUCT
    assert b("残る", 4, 4, 0)["branch"] == LV.BETA
    assert b("残る", 4, 2, 4)["branch"] == LV.GAMMA
    assert b("残る", 6, 4, 6)["branch"] == LV.BETA
    assert b("残る", 6, 2, 3)["branch"] == LV.FLUCT


def test_alpha_is_limited_to_state_remains():
    assert LV.branch("解消", 3, 0, 0)["branch"] is None
    assert LV.branch("揺らぎ", 3, 0, 0)["branch"] is None


def test_run_values_and_counts():
    v1 = LV.run_values(0.9, 0.5, 0.4, 0.8)
    v2 = LV.run_values(0.8, 0.9, 0.9, 0.8)
    assert v1 == dict(B=True, a_N3_below=True, a_N45_below_and_lower_than_O=True)
    assert v2 == dict(B=False, a_N3_below=False, a_N45_below_and_lower_than_O=False)
    c = LV.counts([v1, v1, v2])
    assert (c["n_B"], c["n_3"], c["n_45"]) == (2, 2, 2)


def test_reuse_decision_branches():
    assert LV.reuse_decision(True, True, True)["reuse"]
    d = LV.reuse_decision(False, True, True)
    assert d["rerun_MM"] and not d["stop"]
    assert LV.reuse_decision(True, False, True)["stop"]
    assert LV.reuse_decision(True, True, False)["stop"]


def test_threshold_g1():
    assert LV.gate_g1(0.8716) and not LV.gate_g1(0.87)


def test_event_count_values_split_by_event_count():
    y = np.array([2] * 12)
    pred = np.array([2, 0, 2, 0, 2, 2, 0, 0, 2, 2, 2, 0])
    role = np.array(["none"] * 12)
    marked = np.array([True, False] * 6)
    nev = np.array([3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5])
    v = LV.event_count_values(pred, y, role, marked, nev)
    assert v["N3"]["acc"] == 0.5 and v["N45"]["n"] == 8 and v["N4"]["acc"] == 0.5 and v["N5"]["acc"] == 0.75


def test_none_question_person_is_the_other_food_person(tables):
    rng = random.Random(21)
    for _ in range(3000):
        it = LN.sample_item(rng, "ref", "bind")
        if it.role == "none":
            seq, F = it.meta["seq"], it.meta["F"]
            same = {a for a, f in seq if f == F}
            other = {a for a, f in seq if f != F}
            assert it.meta["qp"] in other and it.meta["qp"] not in same


def test_reuse_decision_distinguishes_unmeasured_from_mismatch():
    pending = LV.reuse_decision(True, True, None)
    assert pending["pending"] and not pending["stop"] and not pending["reuse"]
    assert LV.reuse_decision(True, True, False)["stop"] and not LV.reuse_decision(True, True, False)["pending"]
    assert LV.reuse_decision(True, True, True)["reuse"]


def test_g1_residual_conclusions_are_generated_and_cautious():
    from src.r1s import g1readme as GR

    part_rec = lambda cls="m1:わかりません|m0:どちらとも読めます", res="浅い候補": dict(
        result=res, best_class=cls, best_m=0.72, m_R=0.58,
        outside=dict(n=12), K=[cls, "R"],
        role_agreement={
            "later": dict(class_vs_learner=0.80, R_vs_learner=0.75),
            "earlier": dict(class_vs_learner=0.70, R_vs_learner=0.65),
            "none": dict(class_vs_learner=0.40, R_vs_learner=0.30),
            "actor": dict(class_vs_learner=0.95, R_vs_learner=0.95),
            "member": dict(class_vs_learner=0.90, R_vs_learner=0.90),
            "out": dict(class_vs_learner=0.92, R_vs_learner=0.92),
        },
    )
    strata_pt = dict(
        answers_by_marker={
            "標識あり": {"はい": 240, "いいえ": 0, "わかりません": 260, "どちらとも読めます": 0},
            "標識なし": {"はい": 0, "いいえ": 0, "わかりません": 0, "どちらとも読めます": 500},
        },
        confusion_by_marker={
            "標識あり": {"R=はい -> 学習器=わかりません": 50},
            "標識なし": {"R=わかりません -> 学習器=どちらとも読めます": 120},
        },
        strata={
            "役割=later": dict(acc=0.75),
            "役割=earlier": dict(acc=0.65),
            "役割=none": dict(acc=0.30),
            "役割=none|標識=なし": dict(acc=0.02),
        },
    )
    d = dict(
        tau=dict(ref=0.8716, zen=0.9037),
        curve={
            str(GR.SIMPLE_END): {"simple|ref": 0.91},
            str(GR.SPLIT): {"bind|ref": 0.74, "bind|zen": 0.93},
        },
        marker_only=dict(
            nll_lower_bound=0.68,
            learner_nll={str(t): 0.72 + 0.01 * i for i, t in enumerate(GR.GRID)},
        ),
        Sb_agreement=dict(
            MMS={str(t): 0.85 for t in [GR.SIMPLE_END] + list(GR.GRID)},
            MM_calibration={str(GR.SIMPLE_END): 0.92, str(GR.GRID[-1]): 0.84},
        ),
        pairs_trajectory={
            str(GR.SPLIT): dict(
                ref_mid=dict(groups={"g4": dict(edits=["E4"], follow=dict(rate=0.9)), "g5": dict(edits=["E5"], follow=dict(rate=0.2))}),
                ref=dict(groups={"c4": dict(edits=["E4"], follow=dict(rate=0.8)), "c5": dict(edits=["E5"], follow=dict(rate=0.1))}),
            ),
        },
        ref=dict(
            train=dict(split_registered=part_rec(), split_union=part_rec(), simple_end_registered=part_rec("R", "R 一致")),
            parts=dict(
                simple_end={p: part_rec("R", "R 一致") for p in ("Sb", "Sm", "C")},
                split={p: part_rec() for p in ("Sb", "Sm", "Sm3", "C")},
            ),
            strata_trajectory={str(t): strata_pt for t in GR.GRID},
        ),
        zen=dict(train=dict(split_registered=part_rec("R", "R 一致"))),
        source=dict(n_points_compared=7, hash_equal_all=True, fixed_hash_equal=True, arrays_equal_at_split=True),
    )
    conc = GR.conclusions(d)
    assert not [c for c in conc if not any(ch.isdigit() for ch in c)]
    text = "\n".join(conc)
    assert "標識だけで答えることを示しません" in text and "固有の現象としては読みません" in text
    assert d["marker_only"]["nll_lower_bound"] < min(d["marker_only"]["learner_nll"].values())


def test_marker_only_bound_is_conditional_entropy():
    from src.r1s import g1res as G
    class Au:
        y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        marked = np.array([True, True, True, True, False, False, False, False])
    class C:
        def adapt_uni(self, t, s):
            return Au()
    v = G.marker_only_bound(C(), "ref")
    assert abs(v - np.log(2)) < 1e-9
