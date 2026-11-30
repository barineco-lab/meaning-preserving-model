import itertools
import random

import numpy as np
import pytest

from src.curriculum import learn as LN
from src.reader import semantic as S
from src.reader.tables import get_tables
from src.ruleid import family as FM
from src.ruleid import features as F
from src.ruleid import gen as GN
from src.ruleid import run as RN
from src.world import cases as C


@pytest.fixture(scope="module")
def tables():
    return get_tables()


def _case(sents, ans="はい"):
    toks, q_end = C.compose(sents, None, ans)
    return C.Case("t", 1, "", True, {}, toks, ans, q_end, "k", {})


class _It:
    def __init__(self, case):
        self.case = case


def test_parse_reads_sequences_and_anchors_from_the_token_slots():
    sents = [C.s_event("田中", "パン", "食べる"), C.s_event("鈴木", "カレー", "食べる"), C.s_bel("カレー", "大型", False, sono=True), C.q_rel("鈴木", "食べる", "カレー", "大型")]
    p = F.parse(F.toks_of(_It(_case(sents))))
    assert [e["actor"] for e in p.events] == ["田中", "鈴木"] and [e["obj"] for e in p.events] == ["パン", "カレー"]
    assert p.anchors == dict(qactor="鈴木", qnoun="カレー", qprop="大型", qverb="食べる", fnoun="カレー")
    assert p.marked and p.facts[0]["sono"] and not p.facts[0]["neg"]


def test_aggregates_of_a_match_list_give_count_positions_and_ends():
    a = F.aggregates([False, True, False, True])
    assert a == dict(count=2, first=2, last=1, at0=0, at1=1, at2=0, atl1=1, atl2=0, atl3=1)
    assert F.aggregates([False, False])["first"] == 0 and F.aggregates([])["count"] == 0


def test_feature_set_is_enumerated_from_sequences_terms_and_aggregates():
    sents = [C.s_event("田中", "パン", "食べる"), C.s_event("鈴木", "カレー", "食べる"), C.s_bel("カレー", "大型", False), C.q_rel("鈴木", "食べる", "カレー", "大型")]
    p = F.parse(F.toks_of(_It(_case(sents))))
    names = F.compute(p)
    terms = F._terms("events", p)
    fields = sorted({t[0] for t in terms})
    assert fields == ["actor", "kind", "marker", "obj"]
    per_field = {f: [t for t in terms if t[0] == f] for f in fields}
    expect = 0
    for r in range(1, F.MAX_TERMS + 1):
        for fs in itertools.combinations(fields, r):
            expect += int(np.prod([len(per_field[f]) for f in fs]))
    assert len([k for k in names if k.startswith("events[")]) == expect * len(F.AGGS)
    assert {"marked", "len(events)", "mentions(qactor).count"} <= set(names)
    assert names["events[actor=qactor].last"] == 1 and names["events[actor=qactor].first"] == 2 and names["len(events)"] == 2


def test_features_of_a_marked_document_and_its_unmarked_twin_differ_only_through_marker_features():
    rng = random.Random(1)
    g = LN.make_group(rng, "ref", "simple")
    q = LN.pick_question(rng, g)
    fm, fu = (F.compute(F.parse(F.toks_of(g.item(q, m)))) for m in (True, False))
    assert fm["marked"] == 1 and fu["marked"] == 0
    diff = {k for k in fm if fm[k] != fu.get(k)}
    assert diff and all(("sono" in k) or k == "marked" for k in diff)


def test_reader_output_equivalent_features_are_detected_as_equal_partitions(tables):
    items = GN.sample_docs("complex", "zen", 400, 5, False) + GN.sample_docs("simple", "zen", 400, 6, False)
    X, names = F.feature_matrix(items)
    rc = RN.reader_columns(items, tables)
    mem = X[:, names.index("dom[item=qactor].count")]
    assert RN.same_partition((mem > 0).astype(int), rc["mem"])
    assert not RN.same_partition(X[:, names.index("mentions(qactor).count")], rc["mem"])
    assert RN.same_partition(np.array([5, 5, 7]), np.array([0, 0, 1])) and not RN.same_partition(np.array([5, 5, 7]), np.array([0, 1, 1]))


def test_universe_excludes_reader_equivalent_features_and_keeps_marked():
    from src.curriculum import run as R
    uni = RN.build_universe("zen", R.eval_sets(), get_tables())
    assert "marked" in uni["names"]
    assert set(uni["reader_equivalent"]) & set(uni["names"]) == set()
    assert "dom[item=qactor].count" in uni["reader_equivalent"]
    assert all(set(v) <= set(uni["reader_outputs"]) for v in uni["reader_equivalent"].values())


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, size=(n, 4)).astype(np.int16)
    m = rng.integers(0, 2, size=n)
    X[:, 0] = m
    y = np.where(m == 1, (X[:, 1] == 2).astype(int), 3)
    return X, y, m


def _ev(X, y, m, w=None):
    return FM.EvalData(X, y, m, np.ones(len(y)) if w is None else w, np.ones(len(y), bool))


def test_table_scan_finds_the_pair_that_reproduces_the_answers_and_computes_agreement():
    XA, yA, mA = _toy(500, 1)
    XB, yB, mB = _toy(500, 2)
    XE, yE, mE = _toy(300, 3)
    res = FM.scan(XA, yA, mA, XB, yB, mB, {"E": _ev(XE, yE, mE)}, [(i, np.arange(i, 4)) for i in range(4)], 3, False)
    out = FM.summarize(res, ["marked", "f1", "f2", "f3"], False, False, ["E"])
    assert out["best_fit"] == 1.0 and out["best_rule"] == "marked, f1"
    assert out["n_consistent"] == 1 and out["evals"]["E"]["mismatch"] == [0.0, 0.0] and out["evals"]["E"]["identified"]
    assert out["evals"]["E"]["O3"] == pytest.approx([1.0, 1.0]) and out["evals"]["E"]["min_an_ay"] == pytest.approx([1.0, 1.0])


def test_scan_reports_disagreement_with_the_reader_on_a_shifted_evaluation_set():
    XA, yA, mA = _toy(500, 1)
    XB, yB, mB = _toy(500, 2)
    XE, yE, mE = _toy(300, 3)
    yE = np.where(mE == 1, 1 - (XE[:, 1] == 2).astype(int), 3)
    res = FM.scan(XA, yA, mA, XB, yB, mB, {"E": _ev(XE, yE, mE)}, [(i, np.arange(i, 4)) for i in range(4)], 3, False)
    out = FM.summarize(res, ["marked", "f1", "f2", "f3"], False, False, ["E"])
    e = out["evals"]["E"]
    assert not e["identified"] and e["n_disagree"] == 1 and e["mismatch"][0] == pytest.approx(e["mismatch"][1]) and e["mismatch"][0] > 0.4
    assert e["O3"][0] == pytest.approx(0.0, abs=1e-9) and e["disagreeing_examples"][0]["example"] == "marked, f1"


def test_unseen_cells_fall_back_to_the_training_majority_of_the_same_marker():
    XA = np.array([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=np.int16)
    yA = np.array([3, 3, 0, 0])
    mA = XA[:, 0].astype(int)
    XE = np.array([[0, 2], [1, 2]], dtype=np.int16)
    yE = np.array([3, 0])
    res = FM.scan(XA, yA, mA, XA, yA, mA, {"E": _ev(XE, yE, XE[:, 0].astype(int))}, [(0, np.array([1]))], 3, False)
    e = res["rows"][0]["ev"]["E"]
    assert e["mismatch"][0] == 0.0 and e["unseen"][0] == 1.0


def test_extended_family_conditions_on_the_marker_and_weights_use_the_evaluation_weights():
    XA, yA, mA = _toy(500, 1)
    XE, yE, mE = _toy(300, 3)
    w = np.where(yE == 3, 2.0, 1.0)
    res = FM.scan(XA, yA, mA, XA, yA, mA, {"E": _ev(XE, yE, mE, w)}, [(1, np.array([2]))], 3, True)
    e = res["rows"][0]["ev"]["E"]
    assert res["rows"][0]["consistent"][0] and e["a_y"][0] == pytest.approx(1.0) and e["a_n"][0] == pytest.approx(1.0)


def test_ladder_steps_are_nested_ranges_and_documents_agree_with_the_semantic_reader(tables):
    for task, steps in GN.LADDERS.items():
        widths = [s.params for s in steps]
        assert len(widths) == len(set(widths))
        for step in (steps[0], steps[-1]):
            for it in GN.sample_docs(step, task, 60, 9, True):
                assert S.read(tables, [t.surf for t in F.toks_of(it)]) == it.ans
    zen = GN.LADDERS["zen"]
    assert [s.params[1] for s in zen[:10]] == [0, 1, 2, 3, 4, 5, 6, 8, 10, 12] and [s.params[0][-1] for s in zen[9:]] == [2, 3, 4, 5]
    assert [s.params[0] for s in GN.LADDERS["ref"]] == list(range(2, 14))


def test_ladder_documents_stay_within_the_declared_range():
    rng = random.Random(4)
    for step in GN.LADDERS["ref"]:
        for _ in range(80):
            g = GN.make_group(step, rng)
            assert 2 <= len(g.meta["seq"]) <= step.params[0]
    for step in GN.LADDERS["zen"]:
        for _ in range(80):
            g = GN.make_group(step, rng)
            assert len(g.meta["dist"]) <= step.params[1] and len(g.meta["dom"]) in step.params[0]


def test_paired_sampling_contains_both_markers_of_each_context_and_question():
    its = GN.sample_docs("simple", "ref", 50, 3, True)
    assert len(its) == 100
    for a, b in zip(its[::2], its[1::2]):
        assert a.marked and not b.marked and a.case.toks[0].sym == b.case.toks[0].sym
    single = GN.sample_docs("simple", "ref", 400, 3, False)
    assert 0.4 < np.mean([i.marked for i in single]) < 0.6


def test_mismatch_on_seen_cells_excludes_the_fallback_predictions():
    XA = np.array([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=np.int16)
    yA = np.array([3, 3, 0, 0])
    mA = XA[:, 0].astype(int)
    XE = np.array([[0, 0], [0, 2]], dtype=np.int16)
    yE = np.array([3, 0])
    res = FM.scan(XA, yA, mA, XA, yA, mA, {"E": _ev(XE, yE, XE[:, 0].astype(int))}, [(0, np.array([1]))], 3, False)
    e = res["rows"][0]["ev"]["E"]
    assert e["mismatch"][0] == pytest.approx(0.5) and e["mismatch_seen"][0] == 0.0 and e["unseen"][0] == pytest.approx(0.5)
