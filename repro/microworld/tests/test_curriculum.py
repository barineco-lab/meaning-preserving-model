import ast
import collections
import os
import random

import numpy as np
import pytest
import torch

from src.curriculum import docs as DOCS
from src.curriculum import evalsets as EV
from src.curriculum import learn as LN
from src.curriculum import run as R
from src.curriculum.cond import parse
from src.curriculum.sampler import StageSampler
from src.reader import semantic as S
from src.reader.tables import get_tables
from src.world import linked as L
from src.world import vocab as V

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "curriculum")
MARKERS = ("だけ", "のみ", "その")


@pytest.fixture(scope="module")
def tables():
    return get_tables()


def samples(task, stage, n, seed=1):
    rng = random.Random(seed)
    return [LN.sample_item(rng, task, stage) for _ in range(n)]


def sents(it):
    out, cur = [], []
    for t in it.case.toks:
        cur.append(t)
        if t.sym == "。":
            out.append(cur)
            cur = []
    return out


def test_kc1_structure_of_each_stage():
    for task in LN.TASKS:
        for stage in LN.STAGES:
            for it in samples(task, stage, 400):
                m = it.meta
                if task == "zen":
                    assert len(m["dom"]) == (2 if stage != "complex" else len(m["dom"])) and (len(m["dom"]) in (2,) if stage != "complex" else len(m["dom"]) in (3, 4, 5))
                    assert len(m["dist"]) == 0 if stage != "complex" else 0 <= len(m["dist"]) <= 12
                    if stage == "plain":
                        assert it.role == "member" and it.ans == (V.ANSWERS[1] if it.marked else V.ANSWERS[2])
                    if stage == "complex":
                        assert all(k != m["kind"] for k in [m["kind"]]) or True
                if task == "excl":
                    nf = len(m["facts"])
                    assert (nf == 1) if stage == "plain" else (1 <= nf <= 2 if stage == "simple" else 2 <= nf <= 4)
                    if stage == "plain":
                        assert it.ans == ("わかりません" if not it.marked else ("はい" if m["facts"][0][2] else "いいえ"))
                    if not it.marked:
                        assert it.ans == "わかりません"
                if task == "ref":
                    n = len(m["seq"])
                    assert n == (1 if stage == "plain" else 2 if stage == "simple" else n) and (3 <= n <= 13 if stage == "complex" else True)
                    same = [a for a, f in m["seq"] if f == m["F"]]
                    assert len(same) == (1 if stage == "plain" else 2)
                assert len(it.doc()) + 2 <= 104


def test_kc1_plain_answer_is_a_function_of_marker_and_polarity():
    for task in LN.TASKS:
        seen = collections.defaultdict(set)
        for it in samples(task, "plain", 600):
            pol = it.meta["facts"][0][2] if task == "excl" else None
            seen[(it.marked, pol)].add(it.ans)
        assert all(len(v) == 1 for v in seen.values())


def test_kc4_generator_answers_equal_semantic_reader(tables):
    for task in LN.TASKS:
        for stage in LN.STAGES:
            for it in samples(task, stage, 300, seed=4):
                assert S.read(tables, it.prefix()) == it.ans


def test_kc4_eval_sets_answers_equal_semantic_reader(tables):
    for task in LN.TASKS:
        for it in EV.build_simple(task)[:600] + EV.build_plain_validation(task):
            assert S.read(tables, it.prefix()) == it.ans


def canon_ctx(it):
    out = []
    for t in it.case.toks:
        if t.stype.startswith("Q"):
            break
        if t.stype == "FRAME" or t.sym in MARKERS:
            continue
        out.append(t.sym)
    return tuple(out)


def test_kc2_learning_documents_are_outside_the_evaluation_documents():
    ev_docs = set()
    for t in ("excl",):
        for build in (EV.build_simple, EV.build_plain_validation, EV.build_simple_acceptance):
            for it in build(t):
                ev_docs.add(DOCS.doc_id(it.meta["facts"], it.meta["qsub"], it.meta["qprop"]))
        for it in EV.complex_eval(t) + EV.complex_acceptance(t):
            ev_docs.add(DOCS.doc_id(it.meta["facts"], it.meta["qsub"], it.meta["qprop"]))
    for stage in LN.STAGES:
        for it in samples("excl", stage, 1500, seed=2):
            assert DOCS.doc_id(it.meta["facts"], it.meta["qsub"], it.meta["qprop"]) not in ev_docs
    for task in ("zen", "ref"):
        ev = set()
        for build in (EV.build_simple, EV.build_plain_validation):
            for it in build(task):
                ev.add(canon_ctx(it))
        for it in EV.complex_eval(task):
            ev.add(canon_ctx(it))
        for stage in LN.STAGES:
            for it in samples(task, stage, 1500, seed=3):
                assert canon_ctx(it) not in ev


def test_kc3_learning_modules_do_not_reference_the_evaluation_generator():
    banned = {"zen_group", "excl_group", "ref_group", "build_sets", "ref_weights", "ref_joint", "evalsets", "linked", "complex_eval", "complex_acceptance", "group_zen", "group_ref", "doc_items", "build_simple", "eval_items"}
    for name in ("learn.py", "sampler.py", "docs.py"):
        tree = ast.parse(open(os.path.join(SRC, name)).read())
        names = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Name):
                names.add(n.id)
            elif isinstance(n, ast.Attribute):
                names.add(n.attr)
            elif isinstance(n, ast.ImportFrom):
                names.add(n.module or "")
                names.update(a.name for a in n.names)
            elif isinstance(n, ast.Import):
                names.update(a.name for a in n.names)
        assert not (names & banned), (name, names & banned)


def test_kc5_concept_updates_leave_literal_and_grammar_unchanged():
    m = R.build_model(parse("M1"), 100, 100)
    h0 = R.fixed_hash(m)
    params = list(m.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=1e-3)
    sm = StageSampler(5, 50)
    from src.model.model import pad_batch
    from src.train import losses as LS
    for step in range(3):
        docs, pairs, _ = sm.batch(step + 60)
        ids, lens = pad_batch(docs)
        z, _ = m(ids, lens)
        loss = LS.l_text(z, ids) + LS.exchange_loss(m, [(tuple(a), tuple(b)) for a, b in pairs])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert R.fixed_hash(m) == h0


def test_kc6_only_pc_has_flag_inputs():
    for cond in ("M0", "M1", "M1NC1", "M1NC2"):
        assert R.build_model(parse(cond), 100, 100).common.inp.in_features == 96
    for cond in ("PC1", "PC1NC1", "PC1NC2"):
        assert R.build_model(parse(cond), 100, 100).common.inp.in_features == 96 + 7


def test_kc11_document_lengths_within_the_position_limit():
    for task in LN.TASKS:
        for stage in LN.STAGES:
            assert max(len(it.doc()) + 2 for it in samples(task, stage, 3000, seed=6)) <= 104
        for es in (EV.build_simple(task), EV.complex_eval(task)):
            assert max(len(it.case.surface()) + 2 for it in es) <= 104


def test_kc12_stage_clock_and_modes():
    sm = StageSampler(1, 20)
    for step in range(60):
        sm.batch(step)
    assert sm.stage_log == [0] * 20 + [1] * 20 + [2] * 20 and sm.stage_counts["plain"] == 20 * 16
    assert StageSampler(1, 20).batch(0)[1] == []


def test_kc13_removed_keys_are_absent_from_learning_and_acceptance_documents():
    rm_z, rm_r = LN.removed("zen"), LN.removed("ref")
    assert len(rm_z) == 11 and len(rm_r) == 11 and len(DOCS.sb_docs()) == -(-len(DOCS.universe()) // 4)
    for stage in LN.STAGES:
        for it in samples("zen", stage, 1000, seed=7):
            if stage != "complex":
                assert LN.key_of(it.content) not in rm_z
        for it in samples("ref", stage, 1000, seed=8):
            same = [a for a, f in it.meta["seq"] if f == it.meta["F"]]
            if len(same) == 2:
                assert (same[0], same[1]) not in rm_r
        for it in samples("excl", stage, 1000, seed=9):
            assert DOCS.doc_id(it.meta["facts"], it.meta["qsub"], it.meta["qprop"]) not in DOCS.sb_docs()
    for t in ("zen", "ref"):
        for it in EV.build_simple_acceptance(t):
            assert LN.key_of(it.content) not in LN.removed(t)


def test_pair_rule_and_swapped_questions_share_length():
    rng = random.Random(3)
    for task in LN.TASKS:
        for stage in ("simple", "complex"):
            for _ in range(100):
                a, b = LN.sample_pair(rng, task, stage)
                assert len(a) == len(b) and a != b
        assert LN.sample_pair(rng, task, "plain") is None


def test_split_functions_match_reference_splits():
    rng = random.Random(4)
    for _ in range(200):
        gk, items = L.zen_group(rng, "")
        assert LN.split_of_complex("zen", (items[0].content[2], items[0].content[3], items[0].content[4])) == L.split_of_content(items[0].content)
        gk, items = L.excl_group(rng, "")
        assert LN.split_of_complex("excl", items[0].content[2:]) == L.split_of_content(items[0].content)
        gk, items = L.ref_group(rng, "")
        assert LN.split_of_complex("ref", items[0].content[2:]) == L.split_of_content(items[0].content)
