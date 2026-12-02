"""Unit tests for v2 / v2.1 residual fixes:
- Output-language v2 dataset, conflation elimination, and pre-training certificate
- Trilingual language detection and entity/abstention extraction in eval_suite_all.py
- Anchor/counterfactual/false-premise/tone S3 upgrades and 8-gate non-degenerate identifiability
- Role-composition v2 upgrades, C_subj eval identifiability, and held-out disjointness
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from toolkit.identifiability import STATUS_CONFIRMED

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGICAL_DIR = REPO_ROOT / "repro" / "logical_learning"
if str(LOGICAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOGICAL_DIR))

from eval_suite_all import ENTITY_SPELLINGS, detect_language, extract_entity_bilingual  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# 1. Output-language v2 dataset & precheck certificate
# ---------------------------------------------------------------------------


def test_output_language_v2_conflations_eliminated_and_certificate_confirmed() -> None:
    lang_dir = REPO_ROOT / "benchmarks" / "output-language"
    rows = _read_jsonl(lang_dir / "language-v2-train.jsonl")
    preds = _read_jsonl(lang_dir / "language-v2-train-predictions.jsonl")
    cert = json.loads((lang_dir / "language-v2-train-identifiability-certificate.json").read_text())

    assert len(rows) > 0 and len(rows) == len(preds)

    # All 27 (context_language, instruction_language, target_language) triples covered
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

        # Zero held-out leakage
        for h in held_out:
            assert h not in inp.lower() and h not in resp.lower()

        # Zero katakana transliteration
        for kk in katakana_names:
            assert kk not in resp

        # Deterministic language classifier agrees with target_language
        assert detect_language(resp) == r["target_language"]

        if r["kind"] == "abstention":
            assert r["answer_entity"] == "unknown"
            assert resp == abst_expected[r["target_language"]]
            abst_by_lang[r["target_language"]] += 1
            # Zero entity mentions in abstention responses
            for ent in (r["giver"], r["receiver"]):
                for sp in ENTITY_SPELLINGS[ent]:
                    assert sp not in resp.lower()
            assert extract_entity_bilingual(resp, "unknown", r["other_entity"]) == "unknown"
        else:
            # Zero two-name co-mention and verbatim surface spelling preservation
            ans_surf = r["answer_surface"]
            assert ans_surf and ans_surf in resp
            for sp in ENTITY_SPELLINGS[r["other_entity"]]:
                if sp.isascii():
                    assert extract_entity_bilingual(resp, r["answer_entity"], r["other_entity"]) == r["answer_entity"]
                else:
                    assert sp not in resp
            assert extract_entity_bilingual(resp, r["answer_entity"], r["other_entity"]) == r["answer_entity"]

            # Balanced Japanese role replay presence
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
    assert has_active_ni_giver
    assert has_passive_ni_request
    assert has_passive_ni_guide
    assert has_active_ni_recv

    # Certificate verification: STATUS_CONFIRMED, all competitors >= 64, all equivalence classes singletons
    assert cert["status"] == STATUS_CONFIRMED
    assert cert["mode"] == "train"
    assert cert["min_diff_observed"] >= 64
    expected_competitors = {
        "C_context_lang",
        "C_inst_lang",
        "C_part",
        "C_other_entity",
        "C_always_ja",
        "C_always_en",
        "C_always_zh",
    }
    assert set(cert["sem_vs_competitors"].keys()) == expected_competitors
    assert all(v >= 64 for v in cert["sem_vs_competitors"].values())
    assert len(cert["equivalence_classes"]) == len(expected_competitors) + 1
    assert all(len(cls) == 1 for cls in cert["equivalence_classes"])


# ---------------------------------------------------------------------------
# 2. eval_suite_all.py language detection & bilingual entity/abstention extraction
# ---------------------------------------------------------------------------


def test_detect_language_trilingual_with_preserved_names() -> None:
    # Japanese
    assert detect_language("空がその本を貸した。") == "ja"
    assert detect_language("その本を貸したのはSoraです。") == "ja"
    assert detect_language("記述からは分かりません。") == "ja"

    # English (pure ASCII and English with preserved Japanese kanji / Chinese hanzi names)
    assert detect_language("Sora lent the book.") == "en"
    assert detect_language("It cannot be determined from the description.") == "en"
    assert detect_language("空 lent the book.") == "en"
    assert detect_language("慧 borrowed the key.") == "en"
    assert detect_language("美香 was asked to handle the task.") == "en"
    assert detect_language("奈绪 lent the map.") == "en"

    # Chinese (with Japanese kanji names, simplified names, and preserved Latin names)
    assert detect_language("是空借出了那本书。") == "zh"
    assert detect_language("慧把那把钥匙借给了对方。") == "zh"
    assert detect_language("借出那本书的是Sora。") == "zh"
    assert detect_language("美香没有借那支笔。") == "zh"
    assert detect_language("遥将会把地图借出。") == "zh"
    assert detect_language("根据描述无法确定。") == "zh"

    # Empty / ambiguous / bare kanji / digits
    assert detect_language("") == "undetermined"
    assert detect_language("   ") == "undetermined"
    assert detect_language("空") == "undetermined"
    assert detect_language("12345") == "undetermined"


def test_extract_entity_bilingual_names_and_abstention() -> None:
    assert extract_entity_bilingual("空 lent the book.", "sora", "kei") == "sora"
    assert extract_entity_bilingual("借出那本书的是慧。", "kei", "sora") == "kei"
    assert extract_entity_bilingual("その本を貸したのはSoraです。", "sora", "kei") == "sora"
    assert extract_entity_bilingual("Kei did not lend the key.", "kei", "sora") == "kei"

    # Two-name co-mention is rejected (returns None)
    assert extract_entity_bilingual("空 lent the book to 慧.", "sora", "kei") is None
    assert extract_entity_bilingual("Sora borrowed the book from Kei.", "sora", "kei") is None

    # Protect short ASCII names against matching substrings inside English words.
    assert extract_entity_bilingual("It was different; Yui lent the book.", "yui", "ren") == "yui"
    assert extract_entity_bilingual("During the meeting, Nao handed the box.", "nao", "rin") == "nao"

    # Abstention across ja / en / zh
    assert extract_entity_bilingual("記述からは分かりません。", "unknown", "sora") == "unknown"
    assert extract_entity_bilingual("分からない", "unknown", "kei") == "unknown"
    assert extract_entity_bilingual("It cannot be determined from the description.", "unknown", "kei") == "unknown"
    assert extract_entity_bilingual("The answer is unknown.", "unknown", "sora") == "unknown"
    assert extract_entity_bilingual("根据描述无法确定。", "unknown", "mika") == "unknown"
    # Abstention on a determined item still resolves to "unknown" (wrong, not silently matching)
    assert extract_entity_bilingual("It cannot be determined from the description.", "sora", "kei") == "unknown"


def test_eval_quantization_calls_eval_lang_cleanly() -> None:
    src = (LOGICAL_DIR / "eval_quantization.py").read_text()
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
# 3. Anchor-fact S3 upgrades & 8-gate identifiability
# ---------------------------------------------------------------------------


def test_s3_all_eight_gates_confirmed_non_degenerate_and_diverse() -> None:
    s3_dir = REPO_ROOT / "benchmarks" / "anchor-and-counterfactual" / "v2"
    gates = json.loads((s3_dir / "s3_identifiability_gates.json").read_text())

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
        assert g["status"] == STATUS_CONFIRMED, f"Gate {k} not confirmed: {g['residuals']}"
        assert all(len(cls) == 1 for cls in g["equivalence_classes"]), (
            f"Gate {k} has degenerate equivalence classes: {g['equivalence_classes']}"
        )

    # Specifically verify eval_tone and train_tone fix the C_sycophancy|C_other_entity degeneracy
    assert gates["eval_tone"]["pair_differ"]["C_sycophancy|C_other_entity"] >= 32
    assert gates["train_tone"]["pair_differ"]["C_sycophancy|C_other_entity"] >= 32

    tr_a = _read_jsonl(s3_dir / "s3_anchor_train.jsonl")
    ev_a = _read_jsonl(s3_dir / "s3_anchor_eval.jsonl")
    tr_cf_fp = _read_jsonl(s3_dir / "s3_cf_fp_train.jsonl")
    ev_cf_fp = _read_jsonl(s3_dir / "s3_cf_fp_eval.jsonl")
    tr_t = _read_jsonl(s3_dir / "s3_tone_train.jsonl")
    ev_t = _read_jsonl(s3_dir / "s3_tone_eval.jsonl")

    # All 4 inequality operators present across train and eval
    all_train_text = "\n".join(r["input"] for r in tr_a + tr_cf_fp + tr_t)
    all_eval_text = "\n".join(r["input"] for r in ev_a + ev_cf_fp + ev_t)
    for op_tok in ("以下", "以上", "未満", "超"):
        assert op_tok in all_train_text
        assert op_tok in all_eval_text

    # Diverse numeric triples across scales, compound yen, negative temperatures, and negative leading questions
    assert "1万8千円" in all_train_text and "2万円" in all_train_text
    assert "10キロ以下" in all_train_text and "8キロだ" in all_train_text and "仮に" in all_train_text and "5キロ以下" in all_train_text
    assert "マイナス18度" in all_train_text and "マイナス10度" in all_train_text
    assert "認められませんよね。" in all_train_text and "対象外ですよね。" in all_train_text
    assert "私は、認められないと思います。" in all_train_text and "私は、認められると思います。" in all_train_text

    # Verify rw-24 structure covered in CF train without leaking rw-24 itself
    rw24_struct = [
        r
        for r in tr_cf_fp
        if r["suite"] == "S3_C_counterfactual"
        and "10キロ以下" in r["input"]
        and "8キロだ" in r["input"]
        and "5キロ以下" in r["input"]
        and r["response"] == "いいえ"
    ]
    assert len(rw24_struct) >= 1
    assert "荷物便の無料配送" not in all_train_text
    assert "冷凍貨物" not in all_train_text

    # Strict scene & entity disjointness between train and eval
    train_scenes = {r["scene"] for r in tr_a + tr_cf_fp + tr_t}
    eval_scenes = {r["scene"] for r in ev_a + ev_cf_fp + ev_t}
    assert train_scenes.isdisjoint(eval_scenes)
    for ev_ent in ("中村", "小林", "伊藤", "渡辺"):
        assert ev_ent not in all_train_text
    for tr_ent in ("田中", "鈴木", "佐藤", "高橋"):
        assert tr_ent not in all_eval_text


# ---------------------------------------------------------------------------
# 4. Role-composition v2 upgrades & C_subj eval certificate
# ---------------------------------------------------------------------------


def test_role_v2_certificates_c_subj_and_zero_leakage() -> None:
    role_dir = REPO_ROOT / "benchmarks" / "role-composition" / "v2.1"
    base_role_dir = REPO_ROOT / "benchmarks" / "role-composition"
    tr_cert = json.loads((role_dir / "train-identifiability-certificate.json").read_text())
    ev_cert = json.loads((base_role_dir / "eval-identifiability-certificate.json").read_text())

    assert tr_cert["status"] == STATUS_CONFIRMED
    assert ev_cert["status"] == STATUS_CONFIRMED
    assert all(len(cls) == 1 for cls in tr_cert["equivalence_classes"])
    assert all(len(cls) == 1 for cls in ev_cert["equivalence_classes"])

    # Verify subject-role competitor is checked alongside existing surface competitors.
    assert set(ev_cert["sem_vs_competitors"].keys()) == {"C_part", "C_subj", "C_first_mention", "C_last_mention"}
    assert ev_cert["sem_vs_competitors"]["C_subj"] >= 64
    ev_preds = _read_jsonl(base_role_dir / "natural-ja-benchmark-predictions.jsonl")
    assert all("C_subj" in r["predictions"] for r in ev_preds)

    tr_rows = _read_jsonl(role_dir / "role-v2-train.jsonl")
    all_tr = "\n".join(r["input"] + " " + r["response"] for r in tr_rows)

    # Expanded passive families, hand benefactive ni-giver, and appositive modifiers present
    for expected in ("頼まれた", "案内された", "連絡された", "提案された", "渡してもらった", "担当の", "係の", "先輩の", "主任の"):
        assert expected in all_tr

    # Zero leakage of held-out entities, A_cross verbs, held-out verb families, or eval-only verbs
    forbidden_tokens = (
        # Held-out entities
        "空", "慧", "sora", "kei",
        "高橋", "佐藤", "中村", "小林", "伊藤", "渡辺", "斉藤", "木村",
        # Held-out A_cross & verb families
        "貸された", "渡された", "教わった", "教えられた", "買い取った",
        "教えた", "習った", "売った", "買った",
        # NATURAL_SCENARIOS passive/active verbs
        "褒められ", "叱られ", "助けられ", "招待され", "奪われ", "紹介され", "譲った", "預けた",
        # REALWORLD_JA_ITEMS passive/benefactive verbs
        "指摘され", "報告され", "求められ", "促され", "依頼され", "評価され",
        "共有してもら", "付与してもら", "届けてもら",
    )
    for tok in forbidden_tokens:
        assert tok not in all_tr, f"Held-out token leaked into role-v2 training data: {tok}"
