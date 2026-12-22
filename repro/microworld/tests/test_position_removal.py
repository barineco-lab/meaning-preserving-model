import pytest
import torch

from src.curriculum import accept as AC
from src.curriculum import kr
from src.curriculum import judge as J
from src.curriculum.cond import Cond, parse
from src.model.model import ABSOLUTE, NO_POSITION, Model


def test_kr1_position_parameters_are_absent_and_counts_match():
    r = kr.kr1()
    assert r["passed"], r
    assert r["M0"]["n_params"] == 105203 and r["PC0"]["n_params"] == 105539


def test_kr2_output_is_independent_of_prefix_length_without_position_encoding():
    assert kr.kr2("M1")["ok"]
    assert not kr.kr2("M0")["ok"]


def test_kr3_first_layer_scores_are_shift_invariant_without_position_encoding():
    assert kr.kr3("M1")["ok"]
    assert not kr.kr3("M0")["ok"]


def test_kr4_causality_is_preserved():
    assert kr.kr4("M1")["ok"] and kr.kr4("M0")["ok"]


def test_kr5_initial_values_and_sample_streams_match_baseline():
    r = kr.kr5()
    assert r["passed"], r


def test_recompute_acceptance_on_a_constructed_record():
    acc = dict(rule_L=dict(by_seed={"100": dict(rate63=0.95, rate17=0.9)}, passed=True),
               grammar_updates_M1=dict(m0_mean=1.12, m1_grid_mean={"1131": 1.13, "1600": 1.12, "2262": 1.11}, adopted=1600, chosen=1600, passed=True),
               order=dict(M1={"a": dict(delta_order=5.0), "b": dict(delta_order=6.0)}, M0={"a": dict(delta_order=5.0), "b": dict(delta_order=7.0)}, passed=True))
    r = kr.recompute_acceptance(acc)
    assert r["rule_L"] and r["grammar_updates"] and r["chosen"] == 1600 and r["order"] and r["matches_stored"]


def test_condition_names_round_trip():
    for name in ("M0", "M1", "PC1", "M1NC1", "PC1NC2"):
        assert parse(name).name == name
    assert parse("PC1NC1") == Cond("PC", NO_POSITION, "NC1")
    with pytest.raises(ValueError):
        parse("CO")


def test_shuffled_documents_keep_bos_eos_and_multiset():
    docs = [(1, 5, 6, 7, 8, 2), (1, 9, 4, 3, 2)]
    out = AC.shuffled_docs(docs, 100)
    assert out == AC.shuffled_docs(docs, 100)
    for a, b in zip(docs, out):
        assert b[0] == a[0] and b[-1] == a[-1] and sorted(b) == sorted(a)


def _runs(n_runs, o1, o2, o3, task="ref", with_key=True, U=100):
    def pt(total, v):
        d = dict(O1=v[0], O2=v[1], O3=v[2], var1=0.1, n_eff=100.0, O7=dict(flat=True))
        if task == "ref":
            d["key"] = dict(O1=v[0], O2=v[1], O3=v[2])
        return dict(total=total, S={task: dict(b=dict(O1=v[0], O2=v[1], O3=v[2]))}, C={task: d})
    return [dict(cond="X", gen=i, train=0, points=[pt(U, o1), pt(2 * U - 50, o1), pt(2 * U, o1), pt(3 * U - 50, o1), pt(3 * U, o1)]) for i in range(n_runs)]


def test_theta_is_placed_between_controls_and_holds_on_empty_range():
    U = 100
    cmp = dict(S=dict(ref=dict(sets=dict(b=dict(L_c=0.4, O2_orig=0.1, O3_orig=0.7, L_h=0.69)))), C=dict(ref=dict(L_c=0.4, O2_orig=0.1, O3_orig=0.7, L_h=0.69)), Ck=dict(ref=dict(L_c=0.4, O2_orig=0.1, O3_orig=0.7, L_h=0.69)))
    pc = _runs(6, (0.05, 0.9, 0.99), None, None, U=U)
    nc = _runs(12, (0.69, 0.0, 0.5), None, None, U=U)
    cmp_all = dict(S=dict(zen=cmp["S"]["ref"], excl=cmp["S"]["ref"], ref=cmp["S"]["ref"]), C=dict(zen=cmp["C"]["ref"], excl=cmp["C"]["ref"], ref=cmp["C"]["ref"]), Ck=cmp["Ck"])
    for r in pc + nc:
        for p in r["points"]:
            for t in ("zen", "excl"):
                p["S"][t] = p["S"]["ref"]
                p["C"][t] = {k: v for k, v in p["C"]["ref"].items() if k != "key"}
    th = J.derive_theta(pc, nc, U, cmp_all)
    t = th["ref|Sb"]
    assert t["theta1"] == pytest.approx(0.2, abs=0.2) and t["theta1"] <= 0.4 and not t["theta1_empty"]
    assert J.acquired(dict(O1=0.05, O2=0.9, O3=0.99), t) and not J.acquired(dict(O1=0.69, O2=0.0, O3=0.5), t)
    hold = J.derivation_hold(pc, th, U)
    assert not any(v["hold"] for v in hold.values())


def test_state_and_class_priority():
    def f(prem, trans):
        return dict(premise=prem, transition=trans, satisfied=prem and trans)
    assert J.m1_state([f(True, True)] * 6)["state"] == "A"
    assert J.m1_state([f(True, True)] * 3 + [f(True, False)] * 3)["state"] == "P"
    assert J.m1_state([f(True, False)] * 6)["state"] == "N"
    assert J.m1_state([f(False, True)] * 6)["state"] == "前提なし"
    assert J.m0_state([f(False, False)] * 6)["false_transition_upper"] == pytest.approx(1 - 0.05 ** (1 / 6))
    per = {"ref": dict(**{"class": "A"}, o7_flat_all=True)}
    assert J.decide(["ref"], per, False)["next"] == "段階 3 へ"
    per["ref"]["o7_flat_all"] = False
    assert J.decide(["ref"], per, False)["next"].startswith("段階 2")
    assert J.decide([], per, False)["plan_class"] == "入力が空"
    assert J.decide(["ref"], per, True)["plan_class"] == "保留"
    per2 = {"ref": {"class": "M0 の移行"}, "zen": {"class": "A", "o7_flat_all": True}}
    assert J.decide(["ref", "zen"], per2, False)["plan_class"] == "M0 の移行"


def _pt(total, task, sb=None, c=None, key=None, flat=True):
    cd = dict(O1=c[0], O2=c[1], O3=c[2], var1=0.1, n_eff=100.0, O7=dict(flat=flat))
    if key is not None:
        cd["key"] = dict(O1=key[0], O2=key[1], O3=key[2])
    return dict(total=total, S={task: dict(b=dict(O1=sb[0], O2=sb[1], O3=sb[2]))}, C={task: cd})


def _theta(task, ys, t1=0.5, t2=0.5, t3=0.5, e2=False, e3=False):
    return {J.target_key(task, y): dict(task=task, set=y, theta1=t1, theta2=t2, theta3=t3, theta2_empty=e2, theta3_empty=e3) for y in ys}


GOOD, BAD = (0.1, 0.9, 0.9), (2.0, 0.0, 0.3)
U = 100


def test_run_flags_premise_and_transition_may_hold_at_different_points():
    run = dict(cond="M1", gen=0, train=0, points=[_pt(150, "zen", sb=GOOD, c=BAD), _pt(200, "zen", sb=BAD, c=GOOD)])
    f = J.run_flags(run, _theta("zen", ["Sb", "C"]), "zen", U)
    assert f["points"] == [200, 150]
    assert f["premise_by_point"] == [False, True] and f["transition_by_point"] == [True, False]
    assert f["premise"] and f["transition"] and f["satisfied"]


def test_run_flags_require_both_when_either_is_missing_at_every_point():
    th = _theta("zen", ["Sb", "C"])
    no_premise = dict(cond="M1", gen=0, train=0, points=[_pt(150, "zen", sb=BAD, c=GOOD), _pt(200, "zen", sb=BAD, c=GOOD)])
    no_transition = dict(cond="M1", gen=0, train=0, points=[_pt(150, "zen", sb=GOOD, c=BAD), _pt(200, "zen", sb=GOOD, c=BAD)])
    assert not J.run_flags(no_premise, th, "zen", U)["satisfied"]
    assert not J.run_flags(no_transition, th, "zen", U)["satisfied"]


def test_reference_transition_needs_total_and_key_part_at_the_same_point():
    th = _theta("ref", ["Sb", "C", "Ck"])
    split = dict(cond="M1", gen=0, train=0, points=[_pt(150, "ref", sb=GOOD, c=BAD, key=GOOD), _pt(200, "ref", sb=GOOD, c=GOOD, key=BAD)])
    same = dict(cond="M1", gen=0, train=0, points=[_pt(150, "ref", sb=GOOD, c=BAD, key=BAD), _pt(200, "ref", sb=GOOD, c=GOOD, key=GOOD)])
    f = J.run_flags(split, th, "ref", U)
    assert f["transition_by_point"] == [False, False] and not f["transition"]
    assert J.run_flags(same, th, "ref", U)["transition_by_point"] == [True, False]
    assert J.run_flags(same, th, "ref", U)["satisfied"]


def test_empty_theta_ranges_reject_acquisition_and_hold_derivation():
    low = dict(O1=0.1, O2=0.0, O3=0.0)
    high = dict(O1=0.1, O2=0.9, O3=0.9)
    assert not J.acquired(low, _theta("zen", ["Sb"])["zen|Sb"])
    assert J.acquired(high, _theta("zen", ["Sb"])["zen|Sb"])
    assert not J.acquired(high, _theta("zen", ["Sb"], e2=True)["zen|Sb"])
    assert not J.acquired(high, _theta("zen", ["Sb"], e3=True)["zen|Sb"])
    assert not J.acquired(high, _theta("zen", ["Sb"], e2=True, e3=True)["zen|Sb"])
    th_e1 = dict(_theta("zen", ["Sb"])["zen|Sb"], theta1_empty=True)
    assert not J.acquired(high, th_e1)
    assert not J.acquired(dict(O1=float("nan"), O2=0.9, O3=0.9), _theta("zen", ["Sb"])["zen|Sb"])
    empty_m0 = J.m0_state([])
    assert empty_m0["state"] == "入力が空" and empty_m0["n_satisfied"] == 0 and not empty_m0["transitions"] and empty_m0["false_transition_upper"] is None


def test_false_acquisition_counts_nc_runs_that_satisfy_the_premise_criteria_at_either_point():
    th = _theta("zen", ["Sb"])
    runs = [dict(cond="M1NC1", gen=g, train=0, points=[_pt(150, "zen", sb=sb150, c=BAD), _pt(200, "zen", sb=sb200, c=BAD)])
            for g, (sb150, sb200) in enumerate([(BAD, BAD), (GOOD, BAD), (BAD, GOOD), (BAD, BAD)])]
    r = J.nc_false_acquisition(runs, th, "zen", U)
    assert r["n_runs"] == 4 and r["n_false"] == 2 and [h["gen"] for h in r["hits"]] == [1, 2] and r["upper"] is None
    none = J.nc_false_acquisition([runs[0], runs[3]], th, "zen", U)
    assert none["n_false"] == 0 and none["upper"] == pytest.approx(1 - 0.05 ** 0.5)


def test_paired_difference_uses_the_main_position_and_the_one_sided_t_bound():
    def run(o3):
        return dict(points=[_pt(200, "zen", sb=GOOD, c=(1.0, 0.0, o3))])
    m1 = [run(0.5 + d) for d in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)]
    m0 = [run(0.5) for _ in range(6)]
    r = J.paired_difference(m1, m0, "zen", U)
    assert r["differences"] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    sd = 0.18708286933869708
    assert r["mean"] == pytest.approx(0.25) and r["stdev"] == pytest.approx(sd)
    assert r["lower_95"] == pytest.approx(0.25 - 2.015 * sd / 6 ** 0.5)


def test_reference_c_is_held_when_either_total_or_key_part_is_held():
    hold = {"ref|C": dict(hold=False), "ref|Ck": dict(hold=True), "zen|C": dict(hold=False), "excl|C": dict(hold=True)}
    assert J.holds_C("ref", hold) and not J.holds_C("zen", hold) and J.holds_C("excl", hold)
    hold["ref|Ck"] = dict(hold=False)
    assert not J.holds_C("ref", hold)


def test_position_free_grammar_has_zero_positions_and_absolute_has_the_embedding():
    a = torch.randn(2, 5, 48)
    assert torch.equal(Model("plain", 0, position=NO_POSITION).grammar.positions(a), torch.zeros_like(a))
    g = Model("plain", 0).grammar
    assert torch.equal(g.positions(a)[1], g.pos[:5])


def test_the_only_flag_learner_of_the_curriculum_series_is_model_flags():
    from src.model.learners import KINDS, FLAG_CHANNELS
    assert "PC2" not in KINDS and "PC2" not in FLAG_CHANNELS
