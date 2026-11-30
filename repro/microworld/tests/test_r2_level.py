import numpy as np

from src.r2 import level as LV


def pts(prev_n, prev_o, end_n, end_o):
    mk = lambda n, o: dict(a_N=n, a_O=o)
    return dict(prev=mk(prev_n, prev_o), end=mk(end_n, end_o))


def test_level_remains_when_both_conditions_hold_at_end():
    v = LV.level_of_run(0.75, pts(0.5, 0.45, 0.32, 0.77))
    assert v["remains"] and v["ii_by_point"] == dict(prev=False, end=True)


def test_level_remains_when_only_one_point_holds():
    assert LV.level_of_run(0.75, pts(0.3, 0.8, 0.9, 0.8))["remains"]
    assert LV.level_of_run(0.75, pts(0.9, 0.8, 0.3, 0.8))["remains"]


def test_level_resolved_kinds():
    assert LV.level_of_run(0.95, pts(0.3, 0.8, 0.3, 0.8))["kind"] == "fit"
    v = LV.level_of_run(0.75, pts(0.9, 0.8, 0.9, 0.8))
    assert v["resolved"] and v["kind"] == "n_reached"
    v = LV.level_of_run(0.75, pts(0.5, 0.4, 0.5, 0.4))
    assert v["resolved"] and v["kind"] == "n_ge_o"


def test_level_aggregate_majority_and_fluctuation():
    rem = LV.level_of_run(0.7, pts(0.3, 0.8, 0.3, 0.8))
    res = LV.level_of_run(0.7, pts(0.9, 0.8, 0.9, 0.8))
    assert LV.aggregate_levels([rem] * 4 + [res] * 2)["state"] == "残る"
    assert LV.aggregate_levels([rem] * 2 + [res] * 4)["state"] == "解消"
    assert LV.aggregate_levels([rem] * 3 + [res] * 3)["state"] == "揺らぎ"


def test_pair_class_identical_improve_worsen():
    gid = np.repeat(np.arange(100), 2)
    base = np.zeros(200, bool)
    assert LV.pair_class(base, base, gid)["cls"] == "変化 0"
    better = base.copy()
    better[::2] = True
    assert LV.pair_class(better, base, gid)["cls"] == "改善"
    assert LV.pair_class(base, better, gid)["cls"] == "悪化"
    assert LV.question_class(better, base)["cls"] == "改善"


def test_calibration_of_identical_runs_is_all_zero():
    gid = np.repeat(np.arange(50), 2)
    ok = [np.random.default_rng(0).random(100) < 0.5] * 6
    c = LV.calibration(ok, gid)
    assert c["n_pairs"] == 15 and c["n_zero"] == 15


def test_holm_and_direction_test():
    d = LV.direction_test(6, 0)
    assert abs(d["p_plus"] - 1 / 64) < 1e-12
    h = LV.holm(dict(N=1 / 64, O=1 / 64))
    assert h["N"]["rejected"] and h["O"]["rejected"]
    h2 = LV.holm(dict(N=0.2, O=0.01))
    assert h2["O"]["rejected"] and not h2["N"]["rejected"]


def test_select_next_row1_branches():
    st = dict(zen=dict(row=2), ref=dict(row=1))
    assert LV.select_next_r2(st, dict(state="残る"))["next"] == LV.ROWS_R2[1]
    r = LV.select_next_r2(st, dict(state="解消"))
    assert r["needs_review"] and "保留" in r["next"]
    assert LV.select_next_r2(st, dict(state="揺らぎ"))["needs_review"]
    assert LV.select_next_r2(dict(zen=dict(row=1), ref=dict(row=2)), dict(state="残る"))["needs_review"]
    assert LV.select_next_r2(dict(zen=dict(row=2), ref=dict(row="5b")), dict(state="残る"))["selected"] == "5b"
    assert LV.select_next_r2(dict(zen=dict(row=None), ref=dict(row=None)), dict(state="揺らぎ"))["selected"] is None
