"""Unit tests for frame-unit exclusion identifiability and character-level segmentation."""
from __future__ import annotations

from src.curriculum import evalsets as EV
from src.r1s import run as R1S
from src.stage1c import char_seg as CS
from src.stage1c import excl_ident as EI


def test_excl_frame_features_preserve_separate_frames():
    es_c = EV.make_evalset("C", "excl", EV.complex_eval("excl")[:20], EV.prefix_ids_item)
    X, names = EI.build_feature_matrix(es_c.items)
    assert X.shape[0] == 20 and X.shape[1] == len(names)
    assert "same_sub_frame_other_pos" in names
    assert "same_sub_all_other_neg" in names


def test_char_tokenizer_lossless_roundtrip_and_answer_scoring():
    es = R1S.all_adapt_sets()[("simple", "ref")]
    it = es.items[0]
    raw = "".join(it.doc())
    ids = CS.item_to_char_doc(it)
    dec = "".join(CS.CHAR_LIST[i] for i in ids[1:-1])
    assert dec == raw
    model = CS.CharModel(seed=0)
    lp = CS.score_char_answers(model, [CS.item_to_char_prefix(x) for x in es.items[:4]])
    assert lp.shape == (4, 4)
    assert (lp <= 0).all()
