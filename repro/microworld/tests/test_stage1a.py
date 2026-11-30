"""Unit tests for linear-probe diagnostics and multi-stage training schedules."""
from __future__ import annotations

import numpy as np
import torch

from src.curriculum import evalsets as EV
from src.curriculum import run as R
from src.curriculum.cond import parse
from src.model.model import pad_batch
from src.r1s import run as R1S
from src.stage1a import probe as P
from src.stage1a import run_models as RM


def test_ref_position_extraction_mid_and_bind():
    es_mid = EV.make_evalset("M", "ref", EV.build_mid("ref")[:60], EV.prefix_ids_item)
    es_bind = R1S.bind_adapt_sets()[("bind", "ref")]
    for es in (es_mid, es_bind):
        for it, ids in zip(es.items[:60], es.ids[:60]):
            inf = P.extract_ref_positions(it)
            assert inf["q_end"] == len(ids) - 1
            assert len(inf["ev_objs"]) == len(it.meta["seq"])
            assert len(inf["ev_periods"]) == len(it.meta["seq"])
            assert inf["refs_noun"] < inf["refs_period"] < inf["q_actor"] < inf["q_noun"] < inf["q_end"]
            assert inf["has_event"] in (0, 1)
            if inf["has_event"] == 1:
                assert inf["is_later"] in (0, 1)
            else:
                assert inf["is_later"] == -1


def test_group_folds_are_strictly_disjoint():
    groups = np.array([f"g{i // 6}" for i in range(120)])
    folds = P.assign_group_folds(groups, n_folds=5)
    for f in range(5):
        tr_g = set(groups[folds != f].tolist())
        te_g = set(groups[folds == f].tolist())
        assert tr_g.isdisjoint(te_g)


def test_mmu_structural_control_zero_cross_sentence_leakage():
    """Verify MMU's `g` and `h` at QREL are 100% invariant to modifying prior EV sentences."""
    es_bind = R1S.bind_adapt_sets()[("bind", "ref")]
    model = R.build_model(parse("M1U"), 100, 100)
    model.eval()
    it = es_bind.items[0]
    ids1 = list(es_bind.ids[0])
    inf = P.extract_ref_positions(it)
    # Perturb the actor token of sentence 0 (position 1, right after BOS) to another person.
    ids2 = list(ids1)
    orig_actor = ids2[1]
    alt_actors = [tid for tid in range(1, 20) if tid != orig_actor]
    ids2[1] = alt_actors[0]
    ids_t, lens = pad_batch([ids1, ids2])
    with torch.no_grad():
        _, aux = model(ids_t, lens, use_judge=True, return_all=True)
    for pos in (inf["q_actor"], inf["q_noun"], inf["q_end"]):
        diff_g = float((aux["g"][0, pos] - aux["g"][1, pos]).abs().max())
        diff_h = float((aux["h"][0, pos] - aux["h"][1, pos]).abs().max())
        assert diff_g == 0.0, f"MMU g leaked across sentences: {diff_g}"
        assert diff_h == 0.0, f"MMU h leaked across sentences: {diff_h}"


def test_cv_linear_probe_recovers_separable_signal_and_chance_on_noise():
    rng = np.random.default_rng(42)
    n_groups = 100
    X = rng.normal(size=(n_groups * 4, 16))
    groups = np.repeat([f"g{i}" for i in range(n_groups)], 4)
    y_sig = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    X[y_sig == 1, 0] += 1.5
    X[y_sig == 0, 0] -= 1.5
    y_noise = rng.integers(0, 2, size=len(groups))
    r_sig = P.cv_linear_probe(X, y_sig, groups, 2, balanced=True)
    r_noise = P.cv_linear_probe(X, y_noise, groups, 2, balanced=True)
    assert r_sig["bal_acc"] > 0.95
    assert 0.35 <= r_noise["bal_acc"] <= 0.65


def test_stage1a_schedules_and_points():
    assert sum(u for _, u in RM.schedule_for("MMS_ext7550")) == 22650
    assert sum(u for _, u in RM.schedule_for("MM_diag")) == 22650
    pts = RM.points_for("MMS_ext7550")
    totals = [t for t, _, _ in pts]
    assert 15100 in totals and 18875 in totals and 22650 in totals
    assert totals == sorted(set(totals))


def test_eval_bind_ref_layers_smoke():
    es_mid = EV.make_evalset("M", "ref", EV.build_mid("ref")[:60], EV.prefix_ids_item)
    model = R.build_model(parse("M1"), 100, 100)
    res = RM.eval_bind_ref_layers(model, es_mid)
    assert "layers" in res and "events" in res
    assert "a_N" in res["layers"] and "a_O" in res["layers"]


def test_gradient_signal_diagnostic_smoke():
    model = R.build_model(parse("M1"), 100, 100)
    gd = P.gradient_signal_diagnostic(model, stage="bind", n_batches=2)
    assert gd["grad_norm_answer"] > 0 and gd["grad_norm_non_answer"] > 0
