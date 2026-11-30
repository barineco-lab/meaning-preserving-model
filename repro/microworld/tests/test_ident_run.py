import random

import numpy as np
import pytest
import torch

from src.eval import onset as ON
from src.model.model import Model, pad_batch
from src.model.p1 import ModelP1, N_FEAT, position_features
from src.run import ident as I
from src.world import sampler as SM
from src.world import vocab as V


def test_grid_is_floor_100_times_sqrt2_powers():
    g = I.grid(19)
    assert g[0] == 100 and g[1] == 141 and g[2] == 200 and g[19] == 72407 and len(g) == 20
    assert all(b > a for a, b in zip(g, g[1:]))


def test_decide_grid_respects_the_run_time_limit_and_formula():
    d = I.decide_grid(t0=20.0, t_u=0.05, t_e=15.0)
    gr = d["grid"]
    T = 20 + gr[-1] * 0.05 + len(gr) * 15
    assert T <= 1800 and d["predicted_seconds"] == pytest.approx(T)
    nxt = I.grid(d["imax"] + 1)
    assert 20 + nxt[-1] * 0.05 + len(nxt) * 15 > 1800


def test_p1_position_features_are_causal_and_exclude_answer_task_names():
    m = ModelP1(0)
    ids, lens = pad_batch([[V.ID["<bos>"], V.ID["田中"], V.ID["が"], V.ID["ラーメン"], V.ID["を"], V.ID["食べました"], V.ID["。"], V.ID["鈴木"]]])
    f = position_features(ids)
    assert f.shape[-1] == N_FEAT
    ids2 = ids.clone()
    ids2[0, 5] = V.ID["買いました"]
    f2 = position_features(ids2)
    assert torch.equal(f[0, :5], f2[0, :5]) and not torch.equal(f[0, 5], f2[0, 5])
    z, _ = m(ids, lens)
    assert z.shape[-1] == V.N_SYM


def test_model_parameter_count_of_p1_adds_the_feature_columns_only():
    base = sum(p.numel() for p in Model("plain", 0).parameters())
    p1 = sum(p.numel() for p in ModelP1(0).parameters())
    assert base == 105203 and p1 - base == N_FEAT * 48


def test_w1_truncates_the_search_range_and_recomputes_the_answer():
    s = SM.UpdateSampler(1, mode="W1")
    rng = random.Random(3)
    for task in SM.TASK_CYCLE:
        ids, it, gk, items, m0, rm = s._task_doc(rng, task)
        toks = [V.SYMBOLS[i] for i in ids]
        full = [t.surf for t in it.case.toks]
        assert len(toks) <= len(full) + 4 and toks[-2] == "。" and toks[-3] in V.ANSWERS
    docs, pairs = s.batch(0)
    assert len(docs) == 16 and len(pairs) == 8


def test_evaluate_returns_the_three_observations_for_each_task():
    ev = I.evaluate(Model("plain", 0), 100)
    assert set(ev) == {"zen|L1", "excl|L1", "ref|L1"}
    for v in ev.values():
        assert v["O1"] > 1.0 and 0.0 <= v["O2"] <= 1.0 and set(v["O7"]) == {"delta", "w", "strata"}


def test_onset_rules_on_hand_made_values():
    adv = [False, False, True, True, True]
    assert ON.onset_index(adv) == 2
    assert ON.onset_index([True, True, False, True]) == 3
    assert ON.onset_index([True, True, True, False]) is None
    vals = [[2.0, 1.0, 0.5], [2.0, 0.9, 0.4]]
    assert ON.advantage(vals, 1.0, True) == [False, False, True]
    assert ON.advantage(vals, [3.0, 1.0, 1.0], True) == [True, False, True]
    assert ON.spread([3, 4, 3]) == 1 and ON.spread([3, None]) is None
    assert ON.shift(3, 7) == 4 and ON.shift(None, 2) is None
    rows = [dict(g=1, delta=0.3, w=0.1, verdict="減少"), dict(g=2, delta=0.0, w=0.1, verdict="平ら"), dict(g=3, delta=0.0, w=0.1, verdict="平ら")]
    assert ON.o7_flat_from(rows) == 2 and ON.o7_class(rows) == "減少"


def run_stub(vals):
    return dict(points=[dict(g=g, eval={f"{t}|L1": dict(O1=v[0], O2=v[1], O7=dict(delta=0.0, w=0.05, strata=2)) for t in ON.TASKS}) for g, v in vals])


def test_analyze_condition_finds_the_onset_where_both_observations_are_better_than_the_comparators():
    pts = [(100, (1.0, 0.1)), (141, (0.8, 0.3)), (200, (0.5, 0.6)), (283, (0.3, 0.8))]
    runs = [run_stub(pts), run_stub(pts)]
    comp = {t: dict(L_c=0.6, g_reader=0.5) for t in ON.TASKS}
    r = ON.analyze_condition(runs, comp, None)
    assert r["tasks"]["zen"]["onset"] == 200 and r["tasks"]["zen"]["O7"]["cls"] == "平ら"
    r2 = ON.analyze_condition(runs, comp, {"zen": {"200": 0.7, "283": 0.7}})
    assert r2["tasks"]["zen"]["O2_onset"] == 283


def test_match_flags_mark_sentences_with_the_question_person_and_food():
    from src.run.diagnose import match_flags
    it = next(x for x in I.eval_items(100, "zen") if x.marked)
    ids = I.prefix_ids(it)
    f = match_flags([ids])[0]
    assert f.sum() > 0 and f[0] == 0 and f[len(ids) - 1] == 0
