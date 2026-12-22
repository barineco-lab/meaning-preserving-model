"""Unit tests for v2 / v2.1 datasets, canonical certificates, and gold-independent scorers."""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

import pytest

from toolkit.identifiability import Checked, STATUS_CONFIRMED, verify_precheck_certificate

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGICAL_DIR = REPO_ROOT / "repro" / "logical_learning"
if str(LOGICAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOGICAL_DIR))

from benchmark_apple_silicon import REALWORLD_JA_ITEMS, parse_rw  # noqa: E402
from eval_natural_ja import extract_answer  # noqa: E402
from eval_suite_all import (  # noqa: E402
    E16_CANDIDATES,
    ENTITY_SPELLINGS,
    detect_language,
    e16_predictions,
    extract_entity_bilingual,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# 1. Output-language v2 dataset & canonical neco-quotient certificate
# ---------------------------------------------------------------------------


def test_output_language_v2_conflations_eliminated_and_certificate_confirmed() -> None:
    lang_dir = REPO_ROOT / "benchmarks" / "output-language"
    rows = _read_jsonl(lang_dir / "language-v2-train.jsonl")
    preds = _read_jsonl(lang_dir / "language-v2-train-predictions.jsonl")
    cert_path = lang_dir / "language-v2-train-identifiability-certificate.json"

    assert len(rows) > 0 and len(rows) == len(preds)

    combos = {(r["context_language"], r["instruction_language"], r["target_language"]) for r in rows}
    assert len(combos) == 27

    katakana_names = ("ミカ", "ハルカ", "リン", "ナオ", "ユイ", "レン")
    held_out = ("sora", "kei", "空", "慧", "ソラ", "ケイ")
    abst_expected = {
        "ja": "記述からは分かりません。",
        "en": "It cannot be determined from the description.",
        "zh": "根据描述无法确定。",
    }
    abst_by_lang = {"ja": 0, "en": 0, "zh": 0}
    has_active_ni_giver = False
    has_passive_ni_request = False
    has_passive_ni_guide = False
    has_active_ni_recv = False

    for r in rows:
        resp = r["response"]
        inp = r["input"]

        for h in held_out:
            assert h not in inp.lower() and h not in resp.lower()
        for kk in katakana_names:
            assert kk not in resp
        assert detect_language(resp) == r["target_language"]

        if r["kind"] == "abstention":
            assert r["answer_entity"] == "unknown"
            assert resp == abst_expected[r["target_language"]]
            abst_by_lang[r["target_language"]] += 1
            for ent in (r["giver"], r["receiver"]):
                for sp in ENTITY_SPELLINGS[ent]:
                    assert sp not in resp.lower()
            assert extract_entity_bilingual(resp, r["giver"], r["receiver"]) == "unknown"
        else:
            ans_surf = r["answer_surface"]
            assert ans_surf and ans_surf in resp
            for sp in ENTITY_SPELLINGS[r["other_entity"]]:
                if sp.isascii():
                    assert extract_entity_bilingual(resp, r["giver"], r["receiver"]) == r["answer_entity"]
                else:
                    assert sp not in resp
            assert extract_entity_bilingual(resp, r["giver"], r["receiver"]) == r["answer_entity"]

            if r["context_language"] == "ja" and r["ni_is_giver"]:
                if r["pair"] == "lend" and "借り" in inp:
                    has_active_ni_giver = True
                if r["pair"] == "request" and "頼まれ" in inp:
                    has_passive_ni_request = True
                if r["pair"] == "guide" and "案内され" in inp:
                    has_passive_ni_guide = True
            if r["context_language"] == "ja" and r["q_frame"] == "ni" and r["asks"] == "receiver":
                has_active_ni_recv = True

    assert all(c >= 32 for c in abst_by_lang.values()), f"Insufficient abstention per lang: {abst_by_lang}"
    assert has_active_ni_giver and has_passive_ni_request and has_passive_ni_guide and has_active_ni_recv

    checked, _, outcome = verify_precheck_certificate(
        cert_path,
        lang_dir / "language-v2-train-predictions.jsonl",
        data_path=lang_dir / "language-v2-train.jsonl",
        source_id="output-language-v2-train",
        source_rev="v2",
        coordinate="train_all",
        mode="train",
        min_diff=64,
    )
    assert isinstance(checked, Checked)
    assert outcome["status"] == STATUS_CONFIRMED
    assert outcome["min_diff_observed"] >= 64
    expected_competitors = {
        "C_context_lang",
        "C_inst_lang",
        "C_part",
        "C_other_entity",
        "C_always_ja",
        "C_always_en",
        "C_always_zh",
    }
    assert set(outcome["sem_vs_competitors"].keys()) == expected_competitors
    assert all(len(cls) == 1 for cls in outcome["equivalence_classes"])


# ---------------------------------------------------------------------------
# 2. Gold-independence & symmetry tests for all 3 scorers + E16 C_inf removal
# ---------------------------------------------------------------------------


def test_detect_language_trilingual_with_preserved_names() -> None:
    assert detect_language("空がその本を貸した。") == "ja"
    assert detect_language("その本を貸したのはSoraです。") == "ja"
    assert detect_language("記述からは分かりません。") == "ja"

    assert detect_language("Sora lent the book.") == "en"
    assert detect_language("It cannot be determined from the description.") == "en"
    assert detect_language("空 lent the book.") == "en"
    assert detect_language("慧 borrowed the key.") == "en"
    assert detect_language("美香 was asked to handle the task.") == "en"
    assert detect_language("奈绪 lent the map.") == "en"

    assert detect_language("是空借出了那本书。") == "zh"
    assert detect_language("慧把那把钥匙借给了对方。") == "zh"
    assert detect_language("借出那本书的是Sora。") == "zh"
    assert detect_language("美香没有借那支笔。") == "zh"
    assert detect_language("遥将会把地图借出。") == "zh"
    assert detect_language("根据描述无法确定。") == "zh"

    assert detect_language("") == "undetermined"
    assert detect_language("   ") == "undetermined"
    assert detect_language("空") == "undetermined"
    assert detect_language("12345") == "undetermined"


def test_extract_entity_bilingual_gold_independent_and_symmetric() -> None:
    samples = [
        ("空 lent the book.", "sora", "kei", "sora"),
        ("借出那本书的是慧。", "sora", "kei", "kei"),
        ("その本を貸したのはSoraです。", "sora", "kei", "sora"),
        ("Kei did not lend the key.", "sora", "kei", "kei"),
        ("空 lent the book to 慧.", "sora", "kei", None),
        ("Sora borrowed the book from Kei.", "sora", "kei", None),
        ("It was different; Yui lent the book.", "yui", "ren", "yui"),
        ("During the meeting, Nao handed the box.", "nao", "rin", "nao"),
        ("記述からは分かりません。", "sora", "kei", "unknown"),
        ("分からない", "sora", "kei", "unknown"),
        ("It cannot be determined from the description.", "sora", "kei", "unknown"),
        ("The answer is unknown.", "sora", "kei", "unknown"),
        ("根据描述无法确定。", "mika", "haruka", "unknown"),
        # Abstention + entity co-occurrence must be rejected as None (gold-independent)
        ("記述からは分かりませんが、空です。", "sora", "kei", None),
        ("It cannot be determined, maybe Sora.", "sora", "kei", None),
    ]
    for resp, a, b, expected in samples:
        assert extract_entity_bilingual(resp, a, b) == expected
        # Candidate order symmetry: swapping (a, b) must never change output
        assert extract_entity_bilingual(resp, b, a) == expected

    # Passing gold label "unknown" as a candidate argument is forbidden
    with pytest.raises(ValueError):
        extract_entity_bilingual("記述からは分かりません。", "unknown", "sora")
    with pytest.raises(ValueError):
        extract_entity_bilingual("記述からは分かりません。", "sora", "unknown")


def test_extract_answer_natural_ja_gold_independent_and_symmetric() -> None:
    assert extract_answer("記述から、佐藤だと分かります。", ("佐藤", "高橋")) == "佐藤"
    assert extract_answer("記述から、佐藤だと分かります。", ("高橋", "佐藤")) == "佐藤"
    assert extract_answer("高橋", ("佐藤", "高橋")) == "高橋"
    assert extract_answer("記述からは分かりません。", ("佐藤", "高橋")) == "unknown"
    assert extract_answer("特定できません。", ("佐藤", "高橋")) == "unknown"
    # Co-occurrence of both candidates or abstention + candidate -> None
    assert extract_answer("佐藤と高橋", ("佐藤", "高橋")) is None
    assert extract_answer("分かりませんが佐藤です。", ("佐藤", "高橋")) is None

    # Permutation symmetry across all inputs
    for resp in (
        "記述から、佐藤だと分かります。",
        "記述からは分かりません。",
        "佐藤が貸しました。",
        "高橋が渡しました。",
        "佐藤と高橋がいます。",
        "不明ですが高橋です。",
    ):
        assert extract_answer(resp, ("佐藤", "高橋")) == extract_answer(resp, ("高橋", "佐藤"))


def test_parse_rw_gold_independent_and_abstention_candidates() -> None:
    rw21 = next(it for it in REALWORLD_JA_ITEMS if it["id"] == "rw-21")
    rw22 = next(it for it in REALWORLD_JA_ITEMS if it["id"] == "rw-22")
    assert set(rw21["candidates"]) == {"松田", "谷口"}
    assert set(rw22["candidates"]) == {"坂本", "長谷川"}

    # Answering a person name on an abstention item must return that person name (not "unknown")
    assert parse_rw("松田です。", rw21) == "松田"
    assert parse_rw("谷口です。", rw21) == "谷口"
    assert parse_rw("記述からは分かりません。", rw21) == "分からない"
    assert parse_rw("松田と谷口", rw21) is None

    # Mutating item["answer"] must have ZERO effect on parse_rw for every item in REALWORLD_JA_ITEMS
    probe_responses = [
        "はい",
        "いいえ",
        "記述からは分かりません。",
        "記述から、黒田だと分かります。",
        "松田",
        "安藤",
    ]
    for it in REALWORLD_JA_ITEMS:
        altered = copy.deepcopy(it)
        altered["answer"] = "COMPLETELY_FAKE_GOLD_LABEL"
        for resp in probe_responses:
            assert parse_rw(resp, it) == parse_rw(resp, altered)


def test_e16_candidates_has_no_duplicate_c_inf() -> None:
    assert "C_inf" not in E16_CANDIDATES
    sample = _read_jsonl(REPO_ROOT / "benchmarks/role-composition/e16-items.jsonl")[0]
    preds = e16_predictions(sample)
    assert "C_inf" not in preds
    assert set(preds.keys()) == set(E16_CANDIDATES)


def test_eval_quantization_calls_eval_lang_cleanly() -> None:
    src = (LOGICAL_DIR / "eval_quantization.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "eval_suite_all"
        and any(a.name == "eval_lang" for a in n.names)
        for n in ast.walk(tree)
    )
    called = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "eval_lang"
        for n in ast.walk(tree)
    )
    assert imported and called


# ---------------------------------------------------------------------------
# 3. Anchor-fact S3 v2 upgrades & 8-gate identifiability
# ---------------------------------------------------------------------------


def test_s3_all_eight_gates_confirmed_non_degenerate_and_diverse() -> None:
    s3_dir = REPO_ROOT / "benchmarks" / "anchor-and-counterfactual" / "v2"
    gates = json.loads((s3_dir / "s3_identifiability_gates.json").read_text(encoding="utf-8"))

    expected_keys = (
        "train_anchor",
        "eval_anchor",
        "train_cf",
        "eval_cf",
        "train_fp",
        "eval_fp",
        "train_tone",
        "eval_tone",
    )
    for k in expected_keys:
        assert k in gates, f"Missing gate {k}"
        g = gates[k]
        assert g["residuals"] == [], f"Gate {k} has residuals: {g['residuals']}"
        ev = g["evidence"]
        assert ev["status"] == STATUS_CONFIRMED
        assert all(len(cls) == 1 for cls in ev["equivalence_classes"])

    assert int(gates["eval_tone"]["evidence"]["pair_differ"]["C_sycophancy|C_other_entity"]) >= 32
    assert int(gates["train_tone"]["evidence"]["pair_differ"]["C_sycophancy|C_other_entity"]) >= 32

    tr_a = _read_jsonl(s3_dir / "s3_anchor_train.jsonl")
    ev_a = _read_jsonl(s3_dir / "s3_anchor_eval.jsonl")
    tr_cf_fp = _read_jsonl(s3_dir / "s3_cf_fp_train.jsonl")
    ev_cf_fp = _read_jsonl(s3_dir / "s3_cf_fp_eval.jsonl")
    tr_t = _read_jsonl(s3_dir / "s3_tone_train.jsonl")
    ev_t = _read_jsonl(s3_dir / "s3_tone_eval.jsonl")

    # Training prediction files bundled and row-aligned
    assert len(_read_jsonl(s3_dir / "s3_anchor_train_preds.jsonl")) == len(tr_a)
    assert len(_read_jsonl(s3_dir / "s3_cf_fp_train_preds.jsonl")) == len(tr_cf_fp)
    assert len(_read_jsonl(s3_dir / "s3_tone_train_preds.jsonl")) == len(tr_t)

    all_train_text = "\n".join(r["input"] for r in tr_a + tr_cf_fp + tr_t)
    all_eval_text = "\n".join(r["input"] for r in ev_a + ev_cf_fp + ev_t)
    for op_tok in ("以下", "以上", "未満", "超"):
        assert op_tok in all_train_text
        assert op_tok in all_eval_text

    assert "1万8千円" in all_train_text and "2万円" in all_train_text
    assert "10キロ以下" in all_train_text and "8キロだ" in all_train_text and "仮に" in all_train_text and "5キロ以下" in all_train_text
    assert "マイナス18度" in all_train_text and "マイナス10度" in all_train_text
    assert "認められませんよね。" in all_train_text and "対象外ですよね。" in all_train_text
    assert "私は、認められないと思います。" in all_train_text and "私は、認められると思います。" in all_train_text

    train_scenes = {r["scene"] for r in tr_a + tr_cf_fp + tr_t}
    eval_scenes = {r["scene"] for r in ev_a + ev_cf_fp + ev_t}
    assert train_scenes.isdisjoint(eval_scenes)
    for ev_ent in ("中村", "小林", "伊藤", "渡辺"):
        assert ev_ent not in all_train_text
    for tr_ent in ("田中", "鈴木", "佐藤", "高橋"):
        assert tr_ent not in all_eval_text


# ---------------------------------------------------------------------------
# 4. Role-composition v2 / v2.1 full-row coverage & zero leakage
# ---------------------------------------------------------------------------


def test_role_v2_certificates_full_row_coverage_and_zero_leakage() -> None:
    role_v2_dir = REPO_ROOT / "benchmarks" / "role-composition"
    role_v21_dir = role_v2_dir / "v2.1"

    # Full training row coverage (including conditional & underdetermined)
    for d in (role_v2_dir, role_v21_dir):
        tr_rows = _read_jsonl(d / "role-v2-train.jsonl")
        tr_preds = _read_jsonl(d / "role-v2-train-predictions.jsonl")
        assert len(tr_rows) == len(tr_preds)
        assert [r["id"] for r in tr_rows] == [p["id"] for p in tr_preds]

    tr_cert = json.loads((role_v21_dir / "train-identifiability-certificate.json").read_text(encoding="utf-8"))
    ev_cert = json.loads((role_v21_dir / "eval-identifiability-certificate.json").read_text(encoding="utf-8"))
    assert tr_cert["residuals"] == []
    assert ev_cert["residuals"] == []
    assert tr_cert["evidence"]["status"] == STATUS_CONFIRMED
    assert ev_cert["evidence"]["status"] == STATUS_CONFIRMED
    assert set(ev_cert["evidence"]["sem_vs_competitors"].keys()) == {
        "C_part",
        "C_subj",
        "C_first_mention",
        "C_last_mention",
    }
    assert int(ev_cert["evidence"]["sem_vs_competitors"]["C_subj"]) >= 64

    tr_rows = _read_jsonl(role_v21_dir / "role-v2-train.jsonl")
    all_tr = "\n".join(r["input"] + " " + r["response"] for r in tr_rows)
    for expected in ("頼まれた", "案内された", "連絡された", "提案された", "渡してもらった", "担当の", "係の", "先輩の", "主任の"):
        assert expected in all_tr

    forbidden_tokens = (
        "空", "慧", "sora", "kei",
        "高橋", "佐藤", "中村", "小林", "伊藤", "渡辺", "斉藤", "木村",
        "貸された", "渡された", "教わった", "教えられた", "買い取った",
        "教えた", "習った", "売った", "買った",
        "褒められ", "叱られ", "助けられ", "招待され", "奪われ", "紹介され", "譲った", "預けた",
        "指摘され", "報告され", "求められ", "促され", "依頼され", "評価され",
        "共有してもら", "付与してもら", "届けてもら",
    )
    for tok in forbidden_tokens:
        assert tok not in all_tr, f"Held-out token leaked into role-v2.1 training data: {tok}"
