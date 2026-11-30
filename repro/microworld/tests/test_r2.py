import numpy as np
import pytest
import torch

from src.curriculum.cond import parse
from src.model import predication as PRED
from src.model.model import NO_POSITION
from src.r2 import ku as KU


@pytest.fixture(scope="module")
def pair():
    torch.set_num_threads(1)
    return KU.models()


def test_cond_unit_axis():
    c = parse("M1U")
    assert c.unit and c.name == "M1U" and c.position == NO_POSITION
    assert not parse("M1").unit


def test_ku1_params(pair):
    assert KU.ku1(*pair)["passed"]


def test_ku2_locality(pair):
    r = KU.ku2(pair[1], n_docs=8)
    assert r["passed"], r


def test_ku3_permutation(pair):
    assert KU.ku3(pair[1], n=16)["passed"]


def test_ku4_causal_and_prefix(pair):
    assert KU.ku4(pair[1], n_docs=8)["passed"]


def test_ku5_whole_document_equals_mm(pair):
    assert KU.ku5(pair[0], pair[1], n_docs=8)["passed"]


def test_ku6_exchange_identity(pair):
    r = KU.ku6(pair[1], pair[0])
    assert r["passed"], r


def test_ku7_delimiter(pair):
    assert KU.ku7(pair[1])["passed"]


def test_grammar_stage_period_counts():
    assert KU.grammar_stage_period_counts()["all_one"]


def test_masks_shape_and_semantics():
    ids = torch.tensor([[1, 5, 6, PRED.PERIOD_ID, 7, 8, PRED.PERIOD_ID, 9]])
    sigma, pi = PRED.DELIMITER(ids)
    assert sigma[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 2]
    loc = PRED.local_mask(sigma)[0, 0]
    assert loc[4, 0] and loc[4, 4] and not loc[4, 2] and not loc[4, 3]
    pm = PRED.pi_mask(pi)[0, 0]
    assert pm[6].tolist() == [True, False, False, True, False, False, True, False]
    assert pm[4].tolist() == [False, False, False, False, True, False, False, False]
