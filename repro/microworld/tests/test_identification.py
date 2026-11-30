import collections
import inspect
import json
import math
import random

import numpy as np
import pytest
import torch

from src.eval import readers as RD
from src.reader import semantic as S
from src.reader import stages as ST
from src.reader.tables import get_tables
from src.world import linked as L
from src.world import ref_joint as RJ
from src.world import sampler as SM
from src.world import vocab as V
from src.world.gen import to_ids


@pytest.fixture(scope="module")
def tables():
    return get_tables()


@pytest.fixture(scope="module")
def bg():
    return SM.Background()


def sets(task, variant, n=40, want=0, seed=5):
    return L.build_sets(random.Random(seed), task, variant, n, want)


@pytest.mark.parametrize("task", L.TASKS)
def test_groups_have_expected_questions_answers_and_split(task):
    for variant in L.VARIANTS[task]:
        items = sets(task, variant, 30)
        per = collections.defaultdict(list)
        for it in items:
            per[it.group].append(it)
            assert L.split_of_content(it.content) == L.SPLIT_EVAL
            assert len(it.case.surface()) <= 104
        for g, its in per.items():
            assert len(its) == 2 * L.QUESTIONS[task]
            marked = [i.ans for i in its if i.marked]
            if task == "zen":
                assert sorted(marked) == ["いいえ", "はい", "わかりません"]
            if task == "ref":
                assert sorted(marked) == ["はい", "わかりません"]
            if task == "excl":
                assert all(i.ans == "わかりません" for i in its if not i.marked)


def test_excl_roles_are_the_six_ordered_pairs_and_ref_weights_satisfy_constraints():
    items = sets("excl", "", 200)
    seen = {tuple(it.meta["roles"][it.meta["X"]]) for it in items}
    assert seen == set(L.ROLE_PAIRS) and len(L.ROLE_PAIRS) == 6
    for n in L.REF_N:
        r = RJ.residuals(n, json.load(open("src/data/ref_weights.json"))[str(n)])
        assert r["marginal_and_rho"] < 1e-6 and r["total"] < 1e-9


def test_ref_second_question_is_x_with_probability_one_half_and_positions_are_balanced():
    items = [it for it in sets("ref", "", 3000) if it.marked]
    typ = [it.meta["typ"] for it in items if it.meta["qp"] != it.meta["seq"][it.meta["y"]][0] or True]
    groups = {it.group: it.meta for it in items}
    rx = sum(1 for m in groups.values() if m["typ"] == "X") / len(groups)
    assert abs(rx - 0.5) < 0.05
    ypos = collections.Counter(m["y"] for m in groups.values())
    ppos = collections.Counter((m["x"] if m["typ"] == "X" else m["pq"]) for m in groups.values())
    for n in L.REF_N:
        sub = [m for m in groups.values() if m["n"] == n]
        y = collections.Counter(m["y"] for m in sub)
        p = collections.Counter((m["x"] if m["typ"] == "X" else m["pq"]) for m in sub)
        tv = 0.5 * sum(abs(y[i] / len(sub) - p[i] / len(sub)) for i in range(n))
        assert tv < 0.12


def test_content_counts_and_hash_split_shares():
    z, e = L.content_count("zen"), L.content_count("excl")
    assert z["total"] == 2100 and e["total"] == 2688
    for c in (z, e):
        assert abs(c["eval"] / c["total"] - 0.25) < 0.04 and abs(c["train"] / c["total"] - 0.70) < 0.04


@pytest.mark.parametrize("task", L.TASKS)
def test_semantic_reader_answers_every_item_of_every_variant(task, tables):
    for variant in L.VARIANTS[task]:
        for it in sets(task, variant, 25):
            a, tr, tk = S.read_with_trace(tables, [t.surf for t in it.case.toks[: it.case.q_end + 1]])
            assert tk == task and a == it.ans


@pytest.mark.parametrize("task", L.TASKS)
def test_k19_stage_table_is_derived_from_call_structure(task, tables):
    tables_seen = set()
    for variant in L.VARIANTS[task]:
        for it in sets(task, variant, 6):
            _, tr, _ = S.read_with_trace(tables, [t.surf for t in it.case.toks[: it.case.q_end + 1]], windows=True)
            tables_seen.add(tuple(ST.derive(tr)))
    assert tables_seen == {tuple(ST.normalized_expected(task))}
    exp = dict(zen=(("mem", "sub"), ()), excl=(("has", "neg"), ("a_has", "a_neg", "o_has", "o_neg")), ref=(("food", "ref"), ()))[task]
    ins = ST.subprocedure_inputs(tr)
    assert (ins["B_S"], ins["B_O"]) == exp


def test_k19_window_outputs_follow_the_scan_structure(tables):
    it = sets("zen", "", 3)[0]
    _, tr, _ = S.read_with_trace(tables, [t.surf for t in it.case.toks[: it.case.q_end + 1]], windows=True)
    w = tr.window_outputs()
    assert {"vs1", "ve1", "vs12", "ve12"} <= set(w)
    it = sets("ref", "", 3)[0]
    _, tr, _ = S.read_with_trace(tables, [t.surf for t in it.case.toks[: it.case.q_end + 1]], windows=True)
    w = tr.window_outputs()
    assert {"ne1", "fwd1", "bwd12"} <= set(w) and "ns1" not in w


def test_k17_best_readers_do_not_read_the_semantic_reader_or_bindings():
    for fn in (RD.b0_vars, RD.b1_vars, RD.b1x_vars, RD.cheap_vars):
        src = inspect.getsource(fn)
        assert "semantic" not in src and "read_with_trace" not in src and "tables" not in src
    assert "reader.semantic" not in inspect.getsource(RD).split("def featurize")[0].replace("from ..reader import semantic as S", "")


@pytest.mark.parametrize("task", L.TASKS)
def test_k18_cue_variables_match_the_latent_variable_table(task):
    assert RD.B0_VARS[task][:2] == ("marked", "variant")
    spec = dict(zen=("domain_size", "n_extra_events"), excl=("axis", "n_facts", "n_negative_facts"), ref=("n_events",))[task]
    assert RD.B0_VARS[task][2:] == spec
    for variant in L.VARIANTS[task]:
        per = collections.defaultdict(set)
        for it in sets(task, variant, 30):
            v = RD.b0_vars(it)
            per[(it.group, it.marked)].add(v[1:] if task == "excl" else v)
        assert all(len(v) == 1 for v in per.values())


def test_k18_b1_depends_on_the_question_target_but_b0_does_not():
    items = [it for it in sets("zen", "", 20) if it.marked]
    per = collections.defaultdict(set)
    for it in items:
        per[it.group].add(RD.b1_vars(it))
    assert any(len(v) > 1 for v in per.values())


def test_subprocedure_family_is_derived_from_stage_outputs(tables):
    out = {}
    for task, n, nf in (("zen", 400, 800), ("excl", 300, 600), ("ref", 300, 600)):
        ev = L.build_sets(random.Random(5), task, "", n, 0)
        fit = L.build_sets(random.Random(6), task, "", nf, 1)
        pop = L.build_sets(random.Random(7), task, "", n, 0)
        ff, fe, fp = RD.featurize(fit, tables), RD.featurize(ev, tables), RD.featurize(pop, tables)
        res = RD.evaluate_lookup(ff, fe, fp)
        members, removed = RD.split_members(res)
        out[task] = (len(res), len(members), len(removed))
        assert fe.sem_ok.all()
    assert out["zen"] == (12, 6, 3) and out["excl"] == (128, 74, 52) and out["ref"] == (8, 2, 4)


def test_k12_n1_render_is_independent_of_the_family_marker(bg):
    s = SM.UpdateSampler(3, mode="N1", background=bg)
    for task in SM.TASK_CYCLE:
        rng = random.Random(9)
        flags = []
        for _ in range(2000):
            _, it, gk, items, m0, rm = s._task_doc(rng, task)
            flags.append((m0, rm))
        n = len(flags)
        for fam in (True, False):
            sub = [rm for m0, rm in flags if m0 == fam]
            assert abs(sum(sub) / len(sub) - 0.5) <= RD.wbin(0.5, len(sub))
        assert abs(np.mean([m0 for m0, _ in flags]) - 0.5) < 0.05


def test_n2_n3_modes(bg):
    s2 = SM.UpdateSampler(3, mode="N2", background=bg)
    rng = random.Random(1)
    for task in SM.TASK_CYCLE:
        for _ in range(60):
            _, it, gk, items, m0, rm = s2._task_doc(rng, task)
            assert not m0 and not rm and it.ans == items[[i for i, x in enumerate(items) if x is it][0]].ans
    s3 = SM.UpdateSampler(3, mode="N3", background=bg)
    differ = 0
    for _ in range(100):
        ids, it, gk, items, m0, rm = s3._task_doc(rng, "zen")
        differ += int(ids[-3:-2] != to_ids(it.case.surface())[-3:-2] or ids != to_ids(it.case.surface()))
    assert differ > 20


def test_k13_sampled_documents_are_disjoint_from_evaluation_and_acceptance(bg):
    s = SM.UpdateSampler(4, background=bg)
    train_docs = set()
    contents = set()
    for step in range(120):
        docs, pairs = s.batch(step)
        train_docs |= {tuple(d) for d in docs}
        for a, b in pairs:
            train_docs.add(tuple(a))
    for t in SM.TASK_CYCLE:
        contents |= s.exposure.contents[t]
    assert contents and all(L.split_of_content(c) == L.SPLIT_TRAIN for c in contents)
    ev_strings = set()
    for task in L.TASKS:
        for variant in L.VARIANTS[task]:
            ev_strings |= {tuple(to_ids(it.case.surface())) for it in sets(task, variant, 200)}
    assert not (train_docs & ev_strings)
    ev_contents = {it.content for task in L.TASKS for it in sets(task, "", 200)}
    assert not (contents & ev_contents)


def test_k14_hash_subsets_are_nested_and_restrict_the_sampler(bg):
    for task in ("zen", "excl"):
        a, b, c = (SM.subset_by_hash(task, m) for m in (50, 120, 300))
        assert a < b < c and len(a) == 50
    s = SM.UpdateSampler(5, background=bg, m_limit={"zen": 40, "excl": 60})
    for step in range(80):
        s.batch(step)
    assert s.exposure.contents["zen"] <= SM.subset_by_hash("zen", 40) and s.exposure.contents["excl"] <= SM.subset_by_hash("excl", 60)
    assert len(s.exposure.contents["zen"]) > 10


def test_k15_exposure_totals_equal_consumed_documents(bg):
    s = SM.UpdateSampler(6, background=bg)
    for step in range(60):
        s.batch(step)
    ex = s.exposure
    assert ex.consumed == 60 * SM.BATCH == sum(ex.docs.values())
    assert sum(ex.answer_docs.values()) == sum(ex.docs[t] for t in SM.TASK_CYCLE)
    assert all(ex.answer_docs[t] == ex.docs[t] for t in SM.TASK_CYCLE)
    assert sum(ex.pairs.values()) == 60 * SM.PAIRS_PER_UPDATE
    assert abs(ex.pairs["zen"] - ex.pairs["excl"]) <= 60 and ex.bm_sentences >= ex.docs["BM"]


def test_update_sample_depends_only_on_seed_and_step(bg):
    a = SM.UpdateSampler(7, background=bg).batch(11)
    b = SM.UpdateSampler(7, background=bg)
    b.batch(0)
    assert b.batch(11) == a


def test_weight_operations_keep_their_invariants():
    base = SM.BASE_WEIGHTS
    assert abs(sum(base.values()) - 1.0) < 1e-9
    for t in SM.TASK_CYCLE:
        w = SM.weights_c1(t)
        assert abs(sum(w.values()) - 1.0) < 1e-9 and w[t] == 0.025 and abs(sum(w[x] for x in SM.TASK_CYCLE) - 0.30) < 1e-9 and w["BM"] == base["BM"]
    w2, we = SM.weights_c2(), SM.weights_e()
    assert abs(sum(w2.values()) - 1.0) < 1e-9 and w2["BM"] == base["BM"] and abs(w2["BF"] - 0.525) < 1e-9
    assert abs(sum(we.values()) - 1.0) < 1e-9 and we["BM"] == 0.040 and all(we[t] == base[t] for t in SM.TASK_CYCLE)


def test_background_marker_share_is_close_to_the_spec_observation(bg):
    assert abs(bg.bm_fraction - 0.348) < 0.02


def test_k16_trajectory_matches_a_short_run_of_the_same_seed(bg):
    from src.model.model import Model
    from src.train.concept import ConceptTrainer

    def run(steps, snapshot_at=None):
        torch.manual_seed(0)
        m = Model("plain", 0)
        tr = ConceptTrainer(m, SM.UpdateSampler(8, background=bg), 1e-3, warmup=4)
        snap = None
        for i in range(steps):
            tr.update()
            if snapshot_at == i + 1:
                snap = [p.detach().clone() for p in tr.params]
        return snap if snapshot_at else [p.detach().clone() for p in tr.params]
    long_at_6 = run(9, snapshot_at=6)
    short = run(6)
    assert all(torch.equal(a, b) for a, b in zip(long_at_6, short))


def test_population_seed_is_a_fixed_integer_independent_of_the_process():
    import subprocess, sys
    from src.eval import identify as ID
    assert ID.pop_seed("zen", "V3") == 7000 + sum(map(ord, "zenV3"))
    code = "from src.eval import identify as I; print(I.pop_seed('ref', 'V1'))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**__import__('os').environ, "PYTHONHASHSEED": h}).stdout.strip() for h in ("1", "2", "3")}
    assert outs == {str(ID.pop_seed("ref", "V1"))}
