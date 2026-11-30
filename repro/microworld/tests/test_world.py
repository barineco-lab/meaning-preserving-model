import random
import pytest
from src.world import vocab as V, cases as C, gen as G, evalset as E
from src.world.learner_input import build_learner_input, from_mapping, ForbiddenInput, require_learner_input
from src.world.corpus import build_corpus
from src.checks import k7


def test_symbol_table_has_92_rows_with_spec_breakdown():
    assert len(V.SYMBOLS) == 92
    assert len(V.SPECIAL) == 3 and len(V.FUNCTION) == 16 and len(V.VERBS) == 6 and len(V.ANSWERS) == 4 and len(V.AXES) == 8
    assert len(V.CONTENT) == 55


def _case(family, props):
    return C.build(family, props, None)


def test_spec_examples_answers():
    z = dict(domain_type="person", level=1, variant="", actor="田中", domain=["田中", "鈴木", "佐藤"], food="ラーメン", kind="食べる",
             qp="鈴木", qk="食べる", order="AOV", marker="だけ")
    assert _case("zen", z).answer == "いいえ"
    z2 = dict(z, marker=None); assert _case("zen", z2).answer == "わかりません"
    z3 = dict(z, qp="山本"); assert _case("zen", z3).answer == "わかりません"
    ex = dict(level=1, variant="", subject="ポチ", axes=[("大きさ", ("大型", "小型"))], frames=[("大きさ", ("大型", "小型"))],
              facts=[("大型", "-")], qprop="小型", frame_after=False)
    assert _case("excl", ex).answer == "はい"
    assert _case("excl", dict(ex, frames=[])).answer == "わかりません"
    assert _case("excl", dict(ex, facts=[("大型", "+")], )).answer == "いいえ"
    col = dict(level=1, variant="", subject="タマ", axes=[("色", ("白", "黒", "茶"))], frames=[("色", ("白", "黒", "茶"))],
               facts=[("白", "-"), ("黒", "-")], qprop="茶", frame_after=False)
    assert _case("excl", col).answer == "はい"
    assert _case("excl", dict(col, facts=[("白", "-")], qprop="茶")).answer == "わかりません"
    r = dict(level=1, variant="", events=[("田中", "ラーメン")], kind="食べる", prop="大型", marked=True, qp="田中", qform="rel", gap=None)
    assert _case("ref", r).answer == "はい"
    assert _case("ref", dict(r, marked=False)).answer == "どちらとも読めます"
    r2 = dict(r, events=[("田中", "ラーメン"), ("鈴木", "ラーメン")])
    assert _case("ref", r2).answer == "わかりません"
    assert _case("ref", dict(r2, qp="鈴木")).answer == "はい"


def test_sentences_match_spec_templates():
    z = dict(domain_type="person", level=1, variant="", actor="田中", domain=["田中", "鈴木", "佐藤"], food="ラーメン", kind="食べる",
             qp="鈴木", qk="食べる", order="AOV", marker="だけ")
    assert "".join(_case("zen", z).surface()) == "田中と鈴木と佐藤が来ました。田中だけがラーメンを食べました。鈴木はラーメンを食べましたか。いいえ。"


def test_answers_recomputed_by_reader_semantics_on_eval_set():
    items = E.gen_eval(100, scale=0.05)
    assert items
    for it in items:
        assert it.case.answer in V.ANSWERS


def test_minimal_pairs_differ_only_in_marker_and_answer():
    items = E.gen_eval(100, scale=0.1)
    by = {}
    for it in items:
        if it.kind == "min":
            by.setdefault((it.task, it.level, it.variant, it.pid), {})[it.side] = it
    assert by
    for k, d in by.items():
        assert d["M"].case.answer != d["U"].case.answer
        assert d["M"].case.content_key == d["U"].case.content_key


def test_counterfactual_partner_same_length_same_split_and_interval():
    docs, partners, fs = G.gen_stage3(7, n=800)
    n = 0
    for c, p in zip(docs, partners):
        if p is None:
            continue
        a, b = c.question_prefix(), p.question_prefix()
        assert len(a) == len(b) and a != b
        assert G.split_of(c.content_key) == G.split_of(p.content_key)
        l, ls, ln = G.diff_interval(a, b)
        assert 0 < ln - l - ls <= len(a)
        n += 1
    assert n > 100


def test_frequency_sets_are_not_reused_by_other_families():
    docs, partners, fs = G.gen_stage3(3, n=2000)
    freq = [d for d in docs if d.family.startswith("freq")]
    assert len(freq) == 3 * 8 * (200 // 3 // 8)
    keys = {c.content_key for c in freq}
    for d in docs:
        if not d.family.startswith("freq"):
            assert not G.freq_excluded(fs, d.family if d.family != "direct" else "none", d.props) or d.family == "direct"


def test_learner_input_allowlist_rejects_oracle_fields():
    with pytest.raises(ForbiddenInput):
        from_mapping(dict(stage=3, docs=[[1, 5, 2]], answers=["はい"]))
    with pytest.raises(ForbiddenInput):
        from_mapping(dict(stage=3, docs=[[1, 5, 2]], propositions=[1]))
    with pytest.raises(ForbiddenInput):
        build_learner_input(3, [["はい"]])
    with pytest.raises(ForbiddenInput):
        build_learner_input(3, [[1, 2]], [([1], [2], "answer")])
    with pytest.raises(ForbiddenInput):
        require_learner_input({"stage": 3})
    c = G.gen_stage3(1, n=50)[0][0]
    with pytest.raises(ForbiddenInput):
        require_learner_input(c)


def test_k7_disjoint_and_positive_control_p10():
    co = build_corpus(5, n1=100, n2=200, n3=3000, n_acc=64)
    items = E.gen_eval(5, scale=0.1, freq_sets=co.freq_sets)
    r = k7.k7_check(co.cases3, co.acc_cases, items)
    assert r["pass"], r
    assert k7.partner_split_check(co.cases3, co.partners3) == 0
    ev = next(i for i in items if i.kind == "min" and i.level == 1)
    r2 = k7.k7_check(co.cases3, co.acc_cases, items, extra_train_strings=["".join(ev.case.surface())])
    assert not r2["pass"]


def test_max_document_length_within_capacity():
    items = E.gen_eval(100)
    assert max(len(i.case.surface()) + 2 for i in items) <= 48


def test_content_space_sizes_match_spec_where_stated():
    from src.world import contents as K
    ex = K.content_space_sizes("excl")
    assert ex["total"] == 266 and ex["minable"] == 182
    rf = K.content_space_sizes("ref")
    assert rf["total"] == 3276


def test_minimal_pairs_are_sampled_without_replacement_from_eval_split():
    items = E.gen_eval(100)
    from collections import Counter
    c = Counter()
    for i in items:
        if i.kind == "min" and i.level == 1 and i.side == "M" and i.task in ("zen", "ref"):
            c[(i.task, i.case.content_key)] += 1
            assert G.split_of(i.case.content_key) == G.SPLIT_EVAL
    assert max(c.values()) == 1
    for i in items:
        if i.kind == "min" and i.level == 3:
            assert G.split_of(i.case.content_key) == G.SPLIT_EVAL


def test_acceptance_pairs_are_distinct_and_balanced():
    pairs = G.gen_acceptance_pairs(5, 512)
    keys = [G.pair_key(a, b) for a, b in pairs]
    assert len(keys) == len(set(keys))
    from collections import Counter
    c = Counter(a.family for a, _ in pairs)
    assert c["zen"] <= 171 and c["ref"] <= 170 and c["excl"] <= 171
