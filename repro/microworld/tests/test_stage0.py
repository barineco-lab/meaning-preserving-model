import copy
import random

import numpy as np
import pytest
import torch

from src.model.judgment import CANDIDATES
from src.model.learners import FLAG_CHANNELS, KINDS, Learner
from src.model.model import Model, pad_batch
from src.reader import flags as FL
from src.reader.tables import get_tables
from src.run import direct as D
from src.run import ident as I
from src.world import linked as L
from src.world import vocab as V


def _batch(n=6):
    b = D.DirectSampler(5).batch(0)[:n]
    ids, lens = pad_batch([I.prefix_ids(x[0]) for x in b])
    return b, ids, lens


def test_k21_l0_equals_the_stage1_model_and_other_learners_differ_by_definition_only():
    b, ids, lens = _batch()
    base = Model("plain", 3)
    l0 = Learner("L0", 3)
    assert sum(p.numel() for p in l0.parameters()) == 105203 == sum(p.numel() for p in base.parameters())
    z0, _ = base(ids, lens)
    z1, _ = l0(ids, lens)
    assert torch.allclose(z0, z1, atol=1e-6)
    shared = ["literal", "grammar", "W_G", "W_C"]
    n0 = {k: sum(p.numel() for p in getattr(l0, k).parameters()) for k in shared}
    for kind, s in (("L1a", 2), ("L1a", 4), ("L1b", 2), ("L1b", 4), ("L2", 1), ("L3", 1), ("L4", 1)):
        m = Learner(kind, 3, s)
        for k in shared:
            for (na, pa), (nb, pb) in zip(getattr(l0, k).named_parameters(), getattr(m, k).named_parameters()):
                assert na == nb and torch.equal(pa, pb), (kind, k, na)
    assert sum(p.numel() for p in Learner("L1a", 3, 2).common.more_a.parameters()) == sum(p.numel() for p in l0.common.layer_a.parameters())
    la4, lb2 = Learner("L1a", 3, 4), Learner("L1b", 3, 2)
    assert len(la4.common.more_a) == len(la4.common.more_b) == len(la4.more_j) == 3
    assert lb2.common.layer_a.heads == 8 and lb2.common.layer_a.inner // lb2.common.layer_a.heads == 12
    assert lb2.common.layer_a.ff1.out_features == 2 * 96 and lb2.common.inp.out_features == 96 and lb2.common.proj_out.out_features == 48
    l3, l4 = Learner("L3", 3), Learner("L4", 3)
    assert l3.common.inp.in_features == 96 + 96 and l4.common.inp.in_features == 96 + 4
    assert all(not p.requires_grad for p in [])
    for kind in KINDS:
        m = Learner(kind, 3)
        if m.flag_names:
            m.flags = torch.zeros(ids.shape[0], ids.shape[1], len(m.flag_names))
        z, _ = m(ids, lens)
        assert z.shape == (ids.shape[0], ids.shape[1], V.N_SYM)


def test_freeze_shared_keeps_literal_and_grammar_out_of_the_update():
    m = Learner("L0", 0)
    m.freeze_shared()
    trainable = {id(p) for p in m.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in m.scope_params()["概念"]}
    assert sum(p.numel() for p in m.scope_params()["概念"]) == 57687


def test_k22_direct_samples_are_train_contents_and_tasks_alternate():
    s = D.DirectSampler(9)
    seen = {t: 0 for t in L.TASKS}
    for step in range(6):
        for it, ans in s.batch(step):
            assert L.split_of_content(it.content) == L.SPLIT_TRAIN
            seen[it.task] += 1
    assert max(seen.values()) - min(seen.values()) <= 1


def test_direct_modes_nc1_and_nc2_break_the_pairing_of_rendering_and_answer():
    def mismatch(mode):
        smp = D.DirectSampler(4, mode)
        xs = [x for st in range(40) for x in smp.batch(st)]
        return sum(it.ans != ans for it, ans in xs) / len(xs)
    assert mismatch("normal") == 0.0
    assert 0.1 < mismatch("NC1") < 0.6
    assert 0.1 < mismatch("NC2") < 0.7


def test_k23_fast_judgment_matches_reference_within_rounding():
    b, ids, lens = _batch(8)
    m = Learner("L2", 1)
    J = m.judge
    torch.manual_seed(0)
    h = torch.randn(ids.shape[0], ids.shape[1], 48)
    J.fast = False
    j32, _ = J(h, lens)
    j_alt, _ = J(h, lens, solver="solve")
    rounding = float((j_alt - j32).abs().max())
    J64 = copy.deepcopy(J).double()
    j64, _ = J64(h.double(), lens)
    J64.fast = True
    f64, _ = J64(h.double(), lens)
    assert float((f64 - j64).abs().max()) < 1e-12
    J.fast = True
    f32, _ = J(h, lens)
    assert float((f32 - j32).abs().max()) <= max(rounding, 1e-6)
    for blk in (3, 8):
        J.block = blk
        f, _ = J(h, lens)
        assert float((f - f32).abs().max()) < 1e-6


def test_k23_fast_judgment_gradients_match():
    b, ids, lens = _batch(4)
    m = Learner("L2", 1)
    J = m.judge
    h = torch.randn(ids.shape[0], ids.shape[1], 48, requires_grad=True)
    gs = []
    for fast in (False, True):
        J.fast = fast
        J.zero_grad()
        h.grad = None
        j, _ = J(h, lens)
        (j ** 2).sum().backward()
        gs.append((h.grad.clone(), J.Wqm.weight.grad.clone()))
    assert torch.allclose(gs[0][0], gs[1][0], atol=1e-4, rtol=1e-4)
    assert torch.allclose(gs[0][1], gs[1][1], atol=1e-4, rtol=1e-4)


@pytest.fixture(scope="module")
def tables():
    return get_tables()


def test_k20_flags_equal_the_stage_outputs_and_the_listed_outputs_cannot_decide_the_rest(tables):
    from src.eval import readers as RD
    listed = dict(zen="sub", excl="has", ref="food")
    for task in L.TASKS:
        ev = RD.featurize(I.eval_items(100, task)[:1200], tables)
        its = I.eval_items(100, task)[:1200]
        Fs = [FL.flag_matrix(tables, D.prefix_toks(x)) for x in its]
        anyf = lambda c: np.array([F[:, FL.CI[c]].sum() > 0 for F in Fs])
        pair = dict(zen=(("sub", "sub"), ("mem", "mem")), excl=(("has", "has"), ("neg", "neg")), ref=(("food_b", "food"), ("ref", "ref")))[task]
        for ch, out in pair:
            f, o = anyf(ch), ev.so[out]
            assert len(set(zip(f.tolist(), o.tolist()))) == len(set(f.tolist())) == len(set(o.tolist())), (task, ch)
        for F, x in zip(Fs, its):
            assert F[0].sum() == 0 and F[-1].sum() == 0
        fit = RD.featurize(L.build_sets(random.Random(6), task, "", 500, L.SPLIT_TRAIN), tables)
        names = ev.s_names
        cols = lambda f, ks: np.hstack([f.base] + [f.so[k][:, None] for k in ks])
        m_listed = RD.table_reader(fit, ev, cols(fit, [listed[task]]), cols(ev, [listed[task]]))["m"]
        m_all = RD.table_reader(fit, ev, cols(fit, names), cols(ev, names))["m"]
        assert m_listed < m_all - 0.02, (task, m_listed, m_all)


def test_flags_are_zero_after_the_question_and_unmarked_renderings_get_flags_too(tables):
    x = next(y for y in I.eval_items(100, "ref") if not y.marked)
    F = FL.flag_matrix(tables, D.prefix_toks(x))
    assert F.shape[1] == 7 and F[:, FL.CI["food_a"]].sum() > 0


def test_evaluate_returns_training_probe_accuracy_for_each_task():
    m = D.make_learner("L0", 0, 100, 100)
    ev = D.evaluate(m, 100, D.train_probe(40))
    assert set(ev) == {"zen|L1", "excl|L1", "ref|L1"}
    assert all("train_m" in v and 0 <= v["train_m"] <= 1 for v in ev.values())


def test_classification_follows_the_class_table():
    from src.eval import classify0 as C
    cmp = dict(g=0.5, L_c=0.3, L_h=0.7)
    mk = lambda ce, g, m=0.6: [dict(O1=x, O2=g, m=m) for x in ce]
    assert C.classify(mk([0.2, 0.25, 0.22, 0.21, 0.2, 0.23], 0.6), cmp, "zen")["cls"] == "獲得"
    assert C.classify(mk([0.2, 0.25, 0.22, 0.21, 0.2, 0.23], 0.4), cmp, "zen")["cls"] == "L_c と区別できない"
    assert C.classify(mk([0.5, 0.52, 0.51, 0.5, 0.49, 0.5], 0.1), cmp, "zen")["cls"] == "部分的な獲得"
    assert C.classify(mk([0.72, 0.75, 0.7, 0.71, 0.74, 0.73], 0.1, 0.5), cmp, "zen", hint_acc=0.55)["cls"] == "偶然の水準"
    assert C.classify(mk([0.69, 0.71, 0.7, 0.71, 0.69, 0.7], 0.1, 0.5), cmp, "zen", hint_acc=0.55)["cls"] == "手掛かりの水準"
    assert C.classify(mk([1.1] * 6, 0.0), cmp, "zen")["cls"] == "偶然の水準"


def test_candidate_table():
    from src.eval import classify0 as C
    assert C.candidate(set()).startswith("S0") and C.candidate({"L4"}).startswith("S4") and C.candidate({"L1a"}).startswith("S1a")
    assert C.candidate({"L1b"}).startswith("S1b") and C.candidate({"L1a", "L1b"}).startswith("S1 規模")
    assert C.candidate({"L2"}).startswith("S2") and C.candidate({"L3"}).startswith("S3") and C.candidate({"L2", "L3"}).startswith("混合")


def test_still_decreasing_rule():
    from src.eval import classify0 as C
    assert C.still_decreasing([0.5, 0.5, 0.51, 0.5], [0.8, 0.82, 0.79, 0.8])
    assert not C.still_decreasing([0.5, 0.52, 0.49, 0.5], [0.5, 0.51, 0.5, 0.5])
