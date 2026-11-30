import random

import numpy as np
import pytest

from src.curriculum import evalsets as EV
from src.curriculum import learn as LN
from src.curriculum import run as R
from src.curriculum.sampler import StageSampler
from src.r1 import arms as A
from src.r1 import cands as CD
from src.r1 import match as MT
from src.r1 import pairs as PR
from src.r1 import residual as RS
from src.reader import semantic as S
from src.reader.tables import get_tables


@pytest.fixture(scope="module")
def tables():
    return get_tables()


def toy_part(n_groups=40, per=6, seed=0):
    rng = np.random.default_rng(seed)
    n = n_groups * per
    gid = np.repeat(np.arange(n_groups), per)
    y = rng.integers(0, 4, n)
    marked = np.tile([True, False], n // 2)
    return MT.Part("toy", y, marked, np.ones(n), gid, np.array(["r"] * n), np.zeros(n, int), np.arange(n))


def toy_cands(part, seed=1):
    rng = np.random.default_rng(seed)
    c = {"R": part.y.copy(), "const:a": np.zeros(part.q, int), "other": rng.integers(0, 4, part.q)}
    near = part.y.copy()
    near[part.gid == 0] = (near[part.gid == 0] + 1) % 4
    c["near"] = near
    return c


def test_mid_stage_ranges_and_reader_agreement(tables):
    rng = random.Random(3)
    for task in ("zen", "ref"):
        sizes = set()
        for _ in range(300):
            it = LN.sample_item(rng, task, "mid")
            assert S.read(tables, it.prefix()) == it.ans
            sizes.add(len(it.meta["dist"]) if task == "zen" else len(it.meta["seq"]))
        assert sizes == ({0, 1, 2, 3} if task == "zen" else {2, 3, 4, 5})
    for _ in range(100):
        it = LN.sample_item(rng, "excl", "mid")
        assert 1 <= len(it.meta["facts"]) <= 2


def test_mid_stage_removes_keys_from_training_and_marker_is_half_marked():
    rng = random.Random(4)
    rm_z, rm_r = LN.removed("zen"), LN.removed("ref")
    marked = []
    for _ in range(400):
        z = LN.sample_item(rng, "zen", "mid")
        r = LN.sample_item(rng, "ref", "mid")
        marked += [z.marked, r.marked]
        if len(z.meta["dom"]) == 2:
            assert LN.key_of(z.content) not in rm_z if len(z.content) == 5 else True
        same = [a for a, f in r.meta["seq"] if f == r.meta["F"]]
        assert (same[0], same[1]) not in rm_r
    assert 0.4 < np.mean(marked) < 0.6


def test_evaluation_set_s_m_has_registered_size_and_key_in_removed_set(tables):
    z = EV.build_mid("zen")
    r = EV.build_mid("ref")
    assert len(z) == 2376 and len(r) == 4752
    assert len({it.group for it in z}) == 396 and len({it.group for it in r}) == 792
    assert EV.build_mid("excl") == []
    assert all(S.read(tables, it.prefix()) == it.ans for it in z[:300] + r[:300])


def test_schedule_grid_and_save_points_of_the_three_arms():
    sm, sr, s3 = A.schedule("MM", 7550), A.schedule("MR", 7550), A.schedule("M3", 7550)
    assert [n for n, _ in sm] == ["plain", "simple", "mid", "complex"] and [n for n, _ in sr] == ["plain", "simple", "simple", "complex"] and len(s3) == 3
    assert len(R.positions(s3)) == 24 and len(R.positions(sm)) == 32
    assert A.save_totals("MM", 7550) == {"plain_end": 7550, "simple_end": 15100, "pre_complex": 22650, "complex_200": 22850, "complex_end": 30200}
    assert A.save_totals("M3", 7550)["pre_complex"] == A.save_totals("M3", 7550)["simple_end"] == 15100
    assert A.save_totals("MM", 10700)["complex_end"] == 22650 + 10700


def test_sampler_streams_are_functions_of_seed_and_step_only():
    a = StageSampler(7, 20, "normal", A.schedule("MM", 12) and (("plain", 20), ("simple", 20), ("mid", 12), ("complex", 20)))
    b = StageSampler(7, 20, "normal", (("plain", 20), ("simple", 20), ("simple", 12), ("complex", 20)))
    for s in (0, 25, 39):
        assert a.batch(s)[0] == b.batch(s)[0]
    for s in (40, 51):
        assert a.batch(s)[0] != b.batch(s)[0]
    for s in (52, 60, 71):
        assert a.batch(s)[0] == b.batch(s)[0]
    assert a.stage_log[-1] == 3 and b.stage_log == sorted(b.stage_log)
    old = StageSampler(7, 20)
    assert old.batch(45)[2] == 2


def test_classes_merge_groups_that_differ_in_fewer_than_t_groups():
    part = toy_part()
    c = toy_cands(part)
    k3 = MT.make_classes(part, c, c["R"], 3)
    k1 = MT.make_classes(part, c, c["R"], 1)
    assert len(k1) == 4 and len(k3) == 3
    r_cls = [x for x in k3 if x.has_R][0]
    assert set(r_cls.members) == {"R", "near"} and np.array_equal(r_cls.answer, c["R"]) and r_cls.merged[0]["diff_groups_to_representative"] == 1


def test_judge_returns_r_match_for_r_learner_and_shallow_for_constant():
    part = toy_part()
    c = toy_cands(part)
    classes = MT.make_classes(part, c, c["R"], 3)
    r = MT.judge(part, classes, MT.synthetic_probs(part.y), 1.0)
    assert r["result"] == "R 一致" and r["best_m"] == 1.0 and not r["memory_gap"]["present"]
    const = MT.judge(part, classes, MT.synthetic_probs(np.zeros(part.q, int)), 1.0)
    assert const["result"] == "浅い候補" and const["R_class"] not in const["K"]


def test_judge_reports_coexistence_memory_gap_outside_explanation_and_low_confidence():
    part = toy_part(n_groups=60)
    c = toy_cands(part)
    classes = MT.make_classes(part, c, c["R"], 3)
    half = np.where(part.gid % 2 == 0, part.y, 0)
    co = MT.judge(part, classes, MT.synthetic_probs(half), 0.99)
    assert co["result"] in ("併存", "浅い候補") and co["floor_ok"]
    noisy = part.y.copy()
    noisy[::9] = (noisy[::9] + 1) % 4
    gap = MT.judge(part, classes, MT.synthetic_probs(noisy), 0.99)
    assert gap["result"] == "R 一致" and gap["memory_gap"]["present"]
    rnd = np.random.default_rng(5).integers(0, 4, part.q)
    out = MT.judge(part, classes, MT.synthetic_probs(rnd), 0.5)
    assert out["result"] == "説明の外" and out["outside"]["n"] > 0
    k0 = part.kappa0()
    p = np.full((part.q, 4), (1 - k0) / 3)
    p[np.arange(part.q), part.y] = k0
    low = MT.judge(part, classes, p, None)
    assert low["low_confidence"] and low["result"] == "低確信"


def test_votes_and_sign_test_count_groups_not_questions():
    part = toy_part(n_groups=30)
    b = part.y.copy()
    c = (b + 1) % 4
    pred = b.copy()
    pred[part.gid < 5] = c[part.gid < 5]
    x, y = MT.votes(part, pred, b, c)
    assert (x, y) == (25, 5)
    before = np.ones(part.q, bool)
    after = before.copy()
    after[part.gid < 12] = False
    xx, yy, col = MT.sign_count(part, before, after)
    assert (xx, yy) == (12, 0) and col
    _, _, col2 = MT.sign_count(part, before, before)
    assert not col2


def test_t_derivation_is_at_least_three_and_reaches_95_percent_for_a_noisy_r_learner():
    part = toy_part(n_groups=200)
    c = toy_cands(part)
    res = MT.derive_t(part, c, c["R"], n_trials=60)
    assert res["t"] >= 3 and res["rates"][res["t"]] >= 0.95


def test_row_decision_and_selection_priority():
    f = RS.decide_row
    assert f(False, True, False, "R 一致", False) == 1 and f(True, False, True, "R 一致", False) == 2 and f(True, True, True, "R 一致", False) == 3
    assert f(True, True, False, "浅い候補", False) == 4 and f(True, True, False, "R 一致", False) == 5
    assert f(True, True, False, "併存", False) == "5b" and f(True, True, False, "R 一致", True) == "5b"
    assert f(True, True, False, "説明の外", False) == 6 and f(True, True, False, "低確信", False) == 6
    rows = {"a": dict(arm="MM", zen=dict(row=2), ref=dict(row=2))}
    runs = {f"r{i}": dict(arm="MM", zen=dict(row=2 if i < 4 else 3), ref=dict(row=5 if i < 3 else 2)) for i in range(6)}
    st = RS.aggregate(runs, "MM")
    assert st["zen"]["row"] == 2 and st["ref"]["row"] is None and st["ref"]["fluctuation"]
    assert RS.select_next({"zen": dict(row=2), "ref": dict(row="5b")})["selected"] == "5b"
    assert RS.select_next({"zen": dict(row=5), "ref": dict(row=2)})["selected"] == 2
    assert RS.select_next({"zen": dict(row=None), "ref": dict(row=None)})["selected"] is None


def test_effect_needs_five_of_six_pairs_in_the_same_direction():
    def mk(row_by_pair, b_by_pair):
        out = {"_um": 7550}
        for i, (g, t) in enumerate(A.MAIN):
            for arm, rows, bs in (("MM", row_by_pair[0], b_by_pair[0]), ("MR", row_by_pair[1], b_by_pair[1])):
                x = lambda r, b: dict(b=dict(state="適合" if b else "不適合"), c=dict(detail=dict(Sb=dict(collapse=False))), row=r)
                out[A.run_id(arm, "c", g, t, 7550)] = {task: x(rows[i], bs[i]) for task in A.JUDGED}
        return out
    inp = mk(([5] * 6, [2] * 6), ([True] * 5 + [False], [False] * 6))
    eff = RS.effects(inp)["zen"]
    assert eff["b_fit"]["effect"] and eff["b_fit"]["direction"] == "MM" and eff["after_C"]["effect"]
    inp = mk(([5] * 4 + [2, 2], [2] * 6), ([True] * 4 + [False] * 2, [False] * 6))
    assert not RS.effects(inp)["zen"]["b_fit"]["effect"]


def test_part_index_follows_the_inside_and_outside_table():
    sets = R.eval_sets()
    names = ["marked"]
    uni, items = CD.build_universe("ref", sets, names)
    n = {k: len(uni.idx(k)) for k in ("Sb", "Sm", "C", "Ck")}
    expected_ck = int(EV.c_key_mask(sets["C"]["ref"].items).sum())
    assert n["Sb"] == 4752 and n["Sm"] == 4752 and n["C"] == 4000 and n["Ck"] == expected_ck and n["Ck"] > 0
    pe = CD.part_index(uni, "plain_end", "ref")
    assert len(pe["in"]) == 0 and len(pe["out"]) == uni.n
    pm = CD.part_index(uni, "pre:mid", "ref")
    assert len(pm["in"]) == n["Sb"] + n["Sm"] and len(pm["out"]) == n["C"]
    ps = CD.part_index(uni, "pre:simple", "ref")
    assert len(ps["in"]) == n["Sb"] and len(ps["out"]) == n["Sm"] + n["C"]
    pc = CD.part_index(uni, "complex_end", "ref")
    assert len(pc["in"]) == uni.n and len(pc["out"]) == 0
    zuni, _ = CD.build_universe("zen", sets, names)
    assert len(CD.part_index(zuni, "plain_end", "zen")["in"]) == len(zuni.idx("Sb"))


def test_marker_fixed_readers_return_the_partner_answers(tables):
    sets = R.eval_sets()
    uni, items = CD.build_universe("zen", sets, ["marked"])
    rv = CD.reader_vectors(uni, items, tables)
    assert np.array_equal(rv["R"], uni.y)
    member_marked = np.where(uni.marked & (rv["R"] == 1))[0][0]
    assert rv["R_m0"][member_marked] == 2 and rv["R_m1"][uni.partner[member_marked]] == 1


def test_pair_signature_groups_edits_by_changed_part(tables):
    sets = R.eval_sets()
    p = PR.build_pairs("zen", sets["C"]["zen"].items[:600], tables)
    assert set(p["groups"]) >= {"空", "探索 2", "判定"}
    assert p["groups"]["判定"]["answer_changes"] == p["groups"]["判定"]["n_bases"]
    assert p["groups"]["探索 2"]["answer_changes"] == 0
    for pr in p["pairs"]:
        assert pr["base"] != pr["edited"] or pr["group"] == "空"


def test_pair_statistics_flag_only_the_shifted_group():
    pairs = dict(groups={"G1": dict(usable=True, parts=["探索 2"]), "G2": dict(usable=True, parts=["照合"]), "G3": dict(usable=False, parts=["判定"])}, pairs=[])
    docs = 0
    for g in ("G1", "G2", "G3"):
        for _ in range(40):
            pairs["pairs"].append(dict(group=g, base=docs, edited=docs + 1, ans_b="はい", ans_e="はい"))
            docs += 2
    ans = np.zeros(docs, int)
    ans[[p["edited"] for p in pairs["pairs"] if p["group"] == "G1"]] = 1
    out = RS.pair_stats(np.log(MT.synthetic_probs(ans)), pairs)
    assert out["deviant_parts"] == ["探索 2"] and out["G2"]["deviant"] is False and out["G3"]["status"] == "対作成不能"


def test_mid_stage_generator_distribution():
    rng = random.Random(11)
    n = 4000
    for task in ("zen", "ref"):
        sizes: dict[int, int] = {}
        marked = 0
        for _ in range(n):
            it = LN.sample_item(rng, task, "mid")
            k = len(it.meta["dist"]) if task == "zen" else len(it.meta["seq"])
            sizes[k] = sizes.get(k, 0) + 1
            marked += bool(it.marked)
            if task == "zen":
                assert len(it.meta["dom"]) == 2
        assert all(abs(v / n - 0.25) < 0.03 for v in sizes.values())
        assert abs(marked / n - 0.5) < 0.04


def test_pair_block_constant_learner_fails_to_follow_changing_answer():
    import numpy as np
    from src.r1 import residual as RS
    n = 60
    rb = np.zeros(n, int)
    re_ = np.ones(n, int)
    const = np.zeros(n, int)
    blk = RS.pair_block(rb, re_, const, const)
    assert blk["deviant"] and blk["follow"]["rate"] == 0.0
    follower = RS.pair_block(rb, re_, rb, re_)
    assert not follower["deviant"] and follower["follow"]["rate"] == 1.0
