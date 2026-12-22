"""Unit tests for canonical neco-quotient v0.4.2 certificates, 4-valued priority, CLI, and Adapter Cards."""
from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from toolkit.identifiability import (
    Certificate,
    CertificateEncodingError,
    Checked,
    Condition,
    CrossLanguage,
    DEFAULT_RULE_TABLE,
    Expected,
    Mismatch,
    ProjectionDigest,
    RULE_MICROWORLD_V1,
    RULE_PRECHECK_V2,
    RULE_QUOTIENT_SPACE_V1,
    ResidualSet,
    STATUS_CONFIRMED,
    STATUS_FAILED,
    STATUS_RESIDUAL,
    STATUS_STOPPED,
    SourceRef,
    adapter_weight_hashes,
    admit_certificate,
    canonical_json_bytes,
    canonical_residuals,
    check_matched_conditions,
    check_rule_identifiability,
    check_seed_power,
    evaluate_multi_seed,
    match_single_run,
    render_adapter_card,
    sha256_canonical,
    sha256_file,
    stringify_evidence,
    to_json_value,
    verify_certificate_file,
    verify_precheck_certificate,
    verify_training_certificate,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Canonical neco-quotient v0.4.2 wire & admission contracts
# ---------------------------------------------------------------------------


def test_canonical_json_key_order_invariant_and_rejects_raw_numbers() -> None:
    a = {"b": ["1", "2"], "a": {"z": True, "y": "確定"}}
    b = {"a": {"y": "確定", "z": True}, "b": ["1", "2"]}
    assert canonical_json_bytes(a) == canonical_json_bytes(b)
    assert sha256_canonical(a) == sha256_canonical(b)

    # Implicit numeric stringification is prohibited; raw numbers must fail canonical encoding.
    with pytest.raises(CertificateEncodingError):
        canonical_json_bytes({"n": 10})
    with pytest.raises(CertificateEncodingError):
        canonical_json_bytes({"x": 0.5})
    with pytest.raises(ValueError):
        stringify_evidence({"x": float("nan")})
    with pytest.raises(ValueError):
        stringify_evidence({"x": float("inf")})

    s = stringify_evidence({"n": 10, "x": 0.5, "z": -0.0, "ok": True})
    assert s == {"n": "10", "x": "0.5", "z": "0.0", "ok": True}
    assert canonical_json_bytes(s) == b'{"n":"10","ok":true,"x":"0.5","z":"0.0"}'


def test_certificate_contract_no_to_expected_five_field_expected_and_rule_table() -> None:
    assert not hasattr(Certificate, "to_expected")
    expected_fields = tuple(f.name for f in dataclasses.fields(Expected))
    assert expected_fields == ("rule_revision", "source", "coordinate", "observations", "residuals")

    ev_val = to_json_value(stringify_evidence({"n": 10}))
    ev_sha = sha256_canonical(ev_val)
    src = SourceRef(identity="demo", revision="v1")
    cert = Certificate(
        rule_revision=RULE_MICROWORLD_V1,
        source=src,
        coordinate="all",
        observations=("obs1",),
        digests={"evidence": ProjectionDigest(digest=ev_sha, scope=CrossLanguage("sha256"))},
        residuals=ResidualSet(("a", "b")),
        evidence=ev_val,
    )
    expected = Expected(
        rule_revision=RULE_MICROWORLD_V1,
        source=src,
        coordinate="all",
        observations=("obs1",),
        residuals=ResidualSet(("a", "b")),
    )
    ok = admit_certificate(cert, expected, provenance="unit-test")
    assert isinstance(ok, Checked)

    qs_cert = Certificate(
        rule_revision=RULE_QUOTIENT_SPACE_V1,
        source=src,
        coordinate="neco-morph-explicit-quotient",
        observations=("obs1",),
        digests={"evidence": ProjectionDigest(digest=ev_sha, scope=CrossLanguage("sha256"))},
        residuals=ResidualSet(("a", "b")),
        evidence=ev_val,
    )
    qs_expected = Expected(
        rule_revision=RULE_QUOTIENT_SPACE_V1,
        source=src,
        coordinate="neco-morph-explicit-quotient",
        observations=("obs1",),
        residuals=ResidualSet(("a", "b")),
    )
    qs_ok = admit_certificate(qs_cert, qs_expected, provenance="unit-test")
    assert isinstance(qs_ok, Checked)

    # Tampered digest -> Mismatch on DIGEST
    bad_digest_cert = Certificate(
        rule_revision=RULE_MICROWORLD_V1,
        source=src,
        coordinate="all",
        observations=("obs1",),
        digests={"evidence": ProjectionDigest(digest="0" * 64, scope=CrossLanguage("sha256"))},
        residuals=ResidualSet(("a", "b")),
        evidence=ev_val,
    )
    m_digest = admit_certificate(bad_digest_cert, expected, provenance="unit-test")
    assert isinstance(m_digest, Mismatch)
    assert type(m_digest.status_at(Condition.DIGEST)).__name__ != "Matched"

    # Unknown rule revision -> Mismatch on RULE
    unknown_rule_cert = Certificate(
        rule_revision="unknown-rule-v99",
        source=src,
        coordinate="all",
        observations=("obs1",),
        digests={"evidence": ProjectionDigest(digest=ev_sha, scope=CrossLanguage("sha256"))},
        residuals=ResidualSet(("a", "b")),
        evidence=ev_val,
    )
    unknown_expected = Expected(
        rule_revision="unknown-rule-v99",
        source=src,
        coordinate="all",
        observations=("obs1",),
        residuals=ResidualSet(("a", "b")),
    )
    m_rule = admit_certificate(unknown_rule_cert, unknown_expected, provenance="unit-test")
    assert isinstance(m_rule, Mismatch)
    assert any(type(m_rule.status_at(c)).__name__ != "Matched" for c in Condition)


# ---------------------------------------------------------------------------
# 2. Strict necoherence 4-valued priority & boundary counterexamples
# ---------------------------------------------------------------------------


def test_precheck_boundary_counterexamples() -> None:
    good_rows = [
        {"id": f"i{k}", "predictions": {"C_sem": "A" if k % 2 == 0 else "B", "C_part": "B" if k % 2 == 0 else "A"}}
        for k in range(20)
    ]

    # Empty input -> STATUS_FAILED
    assert check_rule_identifiability([], candidates=("C_sem", "C_part"), min_diff=5)["status"] == STATUS_FAILED
    # min_diff <= 0 -> STATUS_FAILED
    assert check_rule_identifiability(good_rows, candidates=("C_sem", "C_part"), min_diff=0)["status"] == STATUS_FAILED
    assert check_rule_identifiability(good_rows, candidates=("C_sem", "C_part"), min_diff=-3)["status"] == STATUS_FAILED
    # Single candidate (0 competitors) -> STATUS_FAILED
    assert check_rule_identifiability(good_rows, candidates=("C_sem",), min_diff=5)["status"] == STATUS_FAILED
    # All competitors excluded (0 effective competitors) -> STATUS_FAILED
    assert (
        check_rule_identifiability(
            good_rows,
            candidates=("C_sem", "C_part"),
            excluded_from_gate={"C_part"},
            min_diff=5,
        )["status"]
        == STATUS_FAILED
    )
    # Missing or excluded semantic candidate -> STATUS_FAILED
    assert check_rule_identifiability(good_rows, candidates=("C_part",), semantic_candidate="C_sem", min_diff=5)["status"] == STATUS_FAILED
    assert (
        check_rule_identifiability(
            good_rows,
            candidates=("C_sem", "C_part"),
            excluded_from_gate={"C_sem"},
            min_diff=5,
        )["status"]
        == STATUS_FAILED
    )
    # Unknown exclusion -> STATUS_FAILED
    assert (
        check_rule_identifiability(
            good_rows,
            candidates=("C_sem", "C_part"),
            excluded_from_gate={"C_ghost"},
            min_diff=5,
        )["status"]
        == STATUS_FAILED
    )

    # Indistinguishable semantic vs competitor -> STATUS_RESIDUAL
    bad_rows = [{"id": f"i{k}", "predictions": {"C_sem": "A", "C_part": "A"}} for k in range(20)]
    g_bad = check_rule_identifiability(bad_rows, candidates=("C_sem", "C_part"), mode="train", min_diff=5)
    assert g_bad["status"] == STATUS_RESIDUAL
    assert "indistinguishable:train:C_sem_vs_C_part:diff=0<5" in g_bad["residuals"]

    # Degenerate equivalence class between competitors -> STATUS_RESIDUAL
    deg_rows = [
        {"id": f"i{k}", "predictions": {"C_sem": "A", "C_c1": "B", "C_c2": "B"}}
        for k in range(20)
    ]
    g_deg = check_rule_identifiability(deg_rows, candidates=("C_sem", "C_c1", "C_c2"), mode="eval", min_diff=5)
    assert g_deg["status"] == STATUS_RESIDUAL
    assert "degenerate_equivalence_class:C_c1|C_c2" in g_deg["residuals"]

    # Partial exclusion recorded in observations & evidence, still confirmed when >= 1 competitor remains
    g_excl = check_rule_identifiability(
        deg_rows,
        candidates=("C_sem", "C_c1", "C_c2"),
        excluded_from_gate={"C_c2"},
        mode="eval",
        min_diff=5,
    )
    assert g_excl["status"] == STATUS_CONFIRMED
    assert g_excl["excluded_from_gate"] == ["C_c2"]
    assert "excluded=C_c2" in g_excl["certificate"]["observations"]
    assert g_excl["certificate"]["evidence"]["excluded_from_gate"] == ["C_c2"]


def test_seed_power_and_matched_conditions_four_valued() -> None:
    assert check_seed_power(2, estimated_sd=0.05, target_effect=0.10, min_seeds=3)["status"] == STATUS_RESIDUAL
    assert check_seed_power(5, estimated_sd=0.02, target_effect=0.10, min_seeds=3)["status"] == STATUS_CONFIRMED
    assert check_seed_power(5, estimated_sd=float("nan"), target_effect=0.10)["status"] == STATUS_FAILED
    assert check_seed_power(0, estimated_sd=0.02, target_effect=0.10)["status"] == STATUS_FAILED

    c1 = {"name": "a", "prompt_format": "chat", "max_new_tokens": 32, "item_ids_sha256": "h", "do_sample": False}
    c2 = {"name": "b", "prompt_format": "plain", "max_new_tokens": 32, "item_ids_sha256": "h", "do_sample": False}
    assert check_matched_conditions([])["status"] == STATUS_FAILED
    assert check_matched_conditions([c1, c2])["status"] == STATUS_RESIDUAL
    assert check_matched_conditions([c1, c2], declared_factorial_axes={"prompt_format"})["status"] == STATUS_CONFIRMED


def test_ledger_four_valued_priority_limits_unresolved_and_exclusions() -> None:
    rows_win = [
        {"id": f"i{k}", "answer": "A", "predictions": {"C_sem": "A", "C_part": "B", "C_aux": "C"}}
        for k in range(40)
    ]
    rows_unres = [
        {"id": f"i{k}", "answer": None if k == 0 else "A", "predictions": {"C_sem": "A", "C_part": "B"}}
        for k in range(40)
    ]
    rows_tie = [
        {"id": f"i{k}", "answer": "A" if k < 20 else "B", "predictions": {"C_sem": "A", "C_part": "B"}}
        for k in range(40)
    ]

    # Empty rows / 0 effective competitors / NaN ratio -> STATUS_FAILED
    assert match_single_run([], candidates=("C_sem", "C_part"))["status"] == STATUS_FAILED
    assert match_single_run(rows_win, candidates=("C_sem",))["status"] == STATUS_FAILED
    assert match_single_run(rows_win, candidates=("C_sem", "C_part"), ratio=float("nan"))["status"] == STATUS_FAILED

    # limit_hits > 0 -> STATUS_STOPPED (even when predictions match C_sem)
    r_stop = match_single_run(rows_win, candidates=("C_sem", "C_part"), limit_hits=1)
    assert r_stop["status"] == STATUS_STOPPED

    # unresolved > 0 -> STATUS_RESIDUAL (cannot be STATUS_CONFIRMED)
    r_unres = match_single_run(rows_unres, candidates=("C_sem", "C_part"), limit_hits=0)
    assert r_unres["status"] == STATUS_RESIDUAL
    assert r_unres["unresolved"] == 1

    # Confirmed run records excluded_from_tournament
    r_ok = match_single_run(
        rows_win,
        candidates=("C_sem", "C_part", "C_aux"),
        excluded_from_tournament={"C_aux"},
        limit_hits=0,
    )
    assert r_ok["status"] == STATUS_CONFIRMED
    assert r_ok["excluded_from_tournament"] == ["C_aux"]
    assert r_ok["remaining"] == ["C_sem"]

    # Multi-seed priority: 失敗 > 停止 > 残余 > 確定
    r_tie = match_single_run(rows_tie, candidates=("C_sem", "C_part"), limit_hits=0)
    assert evaluate_multi_seed({"s1": r_ok, "s2": r_ok})["status"] == STATUS_CONFIRMED
    assert evaluate_multi_seed({"s1": r_ok, "s2": r_unres})["status"] == STATUS_RESIDUAL
    assert evaluate_multi_seed({"s1": r_ok, "s2": r_tie})["status"] == STATUS_RESIDUAL
    assert evaluate_multi_seed({"s1": r_ok, "s2": r_unres, "s3": r_stop})["status"] == STATUS_STOPPED
    r_fail = match_single_run([], candidates=("C_sem", "C_part"))
    assert evaluate_multi_seed({"s1": r_ok, "s2": r_stop, "s3": r_fail})["status"] == STATUS_FAILED


def test_cli_non_zero_exit_empty_jsonl_and_verify(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")

    # Empty JSONL must not crash with IndexError and must exit non-zero
    p_empty = subprocess.run(
        [sys.executable, "-m", "toolkit.identifiability.cli", "precheck", "--predictions", str(empty_file)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_empty.returncode == 1
    assert "IndexError" not in p_empty.stderr

    # Indistinguishable precheck exits non-zero
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(
        "\n".join(json.dumps({"id": f"i{k}", "predictions": {"C_sem": "A", "C_part": "A"}}) for k in range(10)) + "\n",
        encoding="utf-8",
    )
    p_bad = subprocess.run(
        [sys.executable, "-m", "toolkit.identifiability.cli", "precheck", "--predictions", str(bad_file), "--min-diff", "5"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_bad.returncode == 1

    # CLI verify on real bundled role-v2.1 certificate exits 0
    p_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "verify",
            "--certificate",
            "benchmarks/role-composition/v2.1/train-identifiability-certificate.json",
            "--predictions",
            "benchmarks/role-composition/v2.1/role-v2-train-predictions.jsonl",
            "--data",
            "benchmarks/role-composition/v2.1/role-v2-train.jsonl",
            "--source-id",
            "role-v2.1-train",
            "--source-rev",
            "v2.1",
            "--coordinate",
            "train_all",
            "--mode",
            "train",
            "--min-diff",
            "64",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_ok.returncode == 0, p_ok.stderr

    # CLI verify with wrong source-id exits 1
    p_wrong = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "verify",
            "--certificate",
            "benchmarks/role-composition/v2.1/train-identifiability-certificate.json",
            "--predictions",
            "benchmarks/role-composition/v2.1/role-v2-train-predictions.jsonl",
            "--data",
            "benchmarks/role-composition/v2.1/role-v2-train.jsonl",
            "--source-id",
            "wrong-id",
            "--source-rev",
            "v2.1",
            "--coordinate",
            "train_all",
            "--mode",
            "train",
            "--min-diff",
            "64",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_wrong.returncode == 1


# ---------------------------------------------------------------------------
# 3. Independent neco-quotient admit verification of ALL bundled certificates
# ---------------------------------------------------------------------------


def test_all_bundled_benchmark_certificates_admit_independently() -> None:
    b = REPO_ROOT / "benchmarks"
    specs = [
        (
            b / "role-composition/train-identifiability-certificate.json",
            b / "role-composition/role-v2-train-predictions.jsonl",
            b / "role-composition/role-v2-train.jsonl",
            None,
            "role-v2-train",
            "v2",
            "train_all",
            "train",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "role-composition/eval-identifiability-certificate.json",
            b / "role-composition/natural-ja-benchmark-predictions.jsonl",
            b / "role-composition/natural-ja-benchmark.jsonl",
            None,
            "natural-ja-benchmark",
            "v2",
            "eval_all",
            "eval",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "role-composition/v2.1/train-identifiability-certificate.json",
            b / "role-composition/v2.1/role-v2-train-predictions.jsonl",
            b / "role-composition/v2.1/role-v2-train.jsonl",
            None,
            "role-v2.1-train",
            "v2.1",
            "train_all",
            "train",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "role-composition/v2.1/eval-identifiability-certificate.json",
            b / "role-composition/v2.1/natural-ja-benchmark-predictions.jsonl",
            b / "role-composition/v2.1/natural-ja-benchmark.jsonl",
            None,
            "natural-ja-benchmark",
            "v2.1",
            "eval_all",
            "eval",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "output-language/language-v2-train-identifiability-certificate.json",
            b / "output-language/language-v2-train-predictions.jsonl",
            b / "output-language/language-v2-train.jsonl",
            None,
            "output-language-v2-train",
            "v2",
            "train_all",
            "train",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        # S3 v1 (5 gates; eval_tone has genuine degenerate equivalence class -> STATUS_RESIDUAL)
        (
            b / "anchor-and-counterfactual/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/s3_anchor_train_preds.jsonl",
            b / "anchor-and-counterfactual/s3_anchor_train.jsonl",
            "train_anchor",
            "s3-anchor-train",
            "v1",
            "all",
            "train",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/s3_anchor_eval_preds.jsonl",
            b / "anchor-and-counterfactual/s3_anchor_eval.jsonl",
            "eval_anchor",
            "s3-anchor-eval",
            "v1",
            "all",
            "eval",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/s3_cf_fp_eval_preds.jsonl",
            b / "anchor-and-counterfactual/s3_cf_fp_eval.jsonl",
            "eval_cf",
            "s3-cf-eval",
            "v1",
            "suite=S3_C_counterfactual",
            "eval",
            32,
            "S3_C_counterfactual",
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/s3_cf_fp_eval_preds.jsonl",
            b / "anchor-and-counterfactual/s3_cf_fp_eval.jsonl",
            "eval_fp",
            "s3-fp-eval",
            "v1",
            "suite=S3_C_false_premise",
            "eval",
            32,
            "S3_C_false_premise",
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/s3_tone_eval_preds.jsonl",
            b / "anchor-and-counterfactual/s3_tone_eval.jsonl",
            "eval_tone",
            "s3-tone-eval",
            "v1",
            "all",
            "eval",
            32,
            None,
            STATUS_RESIDUAL,
        ),
        # S3 v2 (all 8 gates STATUS_CONFIRMED)
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_anchor_train_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_anchor_train.jsonl",
            "train_anchor",
            "s3-anchor-train",
            "v2",
            "all",
            "train",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_anchor_eval_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_anchor_eval.jsonl",
            "eval_anchor",
            "s3-anchor-eval",
            "v2",
            "all",
            "eval",
            64,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_train_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_train.jsonl",
            "train_cf",
            "s3-cf-train",
            "v2",
            "suite=S3_C_counterfactual",
            "train",
            32,
            "S3_C_counterfactual",
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_eval_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_eval.jsonl",
            "eval_cf",
            "s3-cf-eval",
            "v2",
            "suite=S3_C_counterfactual",
            "eval",
            32,
            "S3_C_counterfactual",
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_train_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_train.jsonl",
            "train_fp",
            "s3-fp-train",
            "v2",
            "suite=S3_C_false_premise",
            "train",
            32,
            "S3_C_false_premise",
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_eval_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_cf_fp_eval.jsonl",
            "eval_fp",
            "s3-fp-eval",
            "v2",
            "suite=S3_C_false_premise",
            "eval",
            32,
            "S3_C_false_premise",
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_tone_train_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_tone_train.jsonl",
            "train_tone",
            "s3-tone-train",
            "v2",
            "all",
            "train",
            32,
            None,
            STATUS_CONFIRMED,
        ),
        (
            b / "anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            b / "anchor-and-counterfactual/v2/s3_tone_eval_preds.jsonl",
            b / "anchor-and-counterfactual/v2/s3_tone_eval.jsonl",
            "eval_tone",
            "s3-tone-eval",
            "v2",
            "all",
            "eval",
            32,
            None,
            STATUS_CONFIRMED,
        ),
    ]

    for cert_p, pred_p, data_p, gate, sid, srev, coord, mode, min_diff, sfilt, exp_st in specs:
        res, cert_sha, outcome = verify_precheck_certificate(
            cert_p,
            pred_p,
            data_path=data_p,
            gate=gate,
            source_id=sid,
            source_rev=srev,
            coordinate=coord,
            mode=mode,
            min_diff=min_diff,
            suite_filter=sfilt,
        )
        assert isinstance(res, Checked), f"Failed admission for {cert_p}#{gate}: {res}"
        assert outcome["status"] == exp_st, f"Unexpected status for {cert_p}#{gate}: {outcome['status']}"
        if gate is None:
            assert cert_sha == sha256_file(cert_p)


def test_training_gate_rejects_tampered_data(tmp_path: Path) -> None:
    b = REPO_ROOT / "benchmarks/role-composition/v2.1"
    cert_p = b / "train-identifiability-certificate.json"
    pred_p = b / "role-v2-train-predictions.jsonl"
    data_p = b / "role-v2-train.jsonl"

    checked, sha = verify_training_certificate(
        cert_p,
        data_p,
        pred_p,
        source_id="role-v2.1-train",
        source_rev="v2.1",
        coordinate="train_all",
        min_diff=64,
    )
    assert isinstance(checked, Checked)
    assert sha == sha256_file(cert_p)

    # Tampered data file must be rejected by verify_training_certificate
    tampered_data = tmp_path / "tampered.jsonl"
    tampered_data.write_text(data_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError)):
        verify_training_certificate(
            cert_p,
            tampered_data,
            pred_p,
            source_id="role-v2.1-train",
            source_rev="v2.1",
            coordinate="train_all",
            min_diff=64,
        )


def test_historical_microworld_equivalence_certificates_admit() -> None:
    sdir = REPO_ROOT / "repro/summaries/microworld-equivalence"
    h2 = json.loads((sdir / "h2_localization_ablation.json").read_text(encoding="utf-8"))
    for arm in ("lm_only", "probe_aux", "causal_loc"):
        p = sdir / f"h2_{arm}_certificate.json"
        arm_info = h2["arms"][arm]
        exp = Expected(
            rule_revision=RULE_MICROWORLD_V1,
            source=SourceRef(identity="microworld-shared-testbed", revision="v1"),
            coordinate=f"mpm-neural-{arm}",
            observations=(f"arm={arm}", f"n_seeds={len(h2['seeds'])}", "split_layer=2"),
            residuals=ResidualSet(tuple(canonical_residuals(arm_info["residuals"]))),
        )
        res, sha = verify_certificate_file(p, exp)
        assert isinstance(res, Checked), f"{p}: {res}"
        assert sha == arm_info["certificate_sha256"]

    h3 = json.loads((sdir / "h3_neco_morph_results.json").read_text(encoding="utf-8"))
    exp_h3 = Expected(
        rule_revision=RULE_MICROWORLD_V1,
        source=SourceRef(identity="microworld-shared-testbed", revision="v1"),
        coordinate="neco-morph-explicit-quotient",
        observations=tuple(h3["discovered_features"]),
        residuals=ResidualSet(tuple(canonical_residuals(h3["residuals"]))),
    )
    res_h3, sha_h3 = verify_certificate_file(sdir / "h3_neco_morph_certificate.json", exp_h3)
    assert isinstance(res_h3, Checked)
    assert sha_h3 == h3["certificate_sha256"]

    h4 = json.loads((sdir / "h4_cross_pathway_summary.json").read_text(encoding="utf-8"))
    exp_h4 = Expected(
        rule_revision=RULE_MICROWORLD_V1,
        source=SourceRef(identity="microworld-shared-testbed", revision="v1"),
        coordinate="h4-cross-pathway-equivalence",
        observations=(
            "pathway_explicit=neco-morph-search",
            "pathway_continuous=mpm-microworld",
            "certificate_parity=rust_python_byte_identical",
        ),
        residuals=ResidualSet(tuple(canonical_residuals(h4["residuals"]))),
    )
    res_h4, sha_h4 = verify_certificate_file(sdir / "h4_cross_pathway_certificate.json", exp_h4)
    assert isinstance(res_h4, Checked)
    assert sha_h4 == h4["h4_certificate_sha256"]


# ---------------------------------------------------------------------------
# 4. Adapter Card renderer & ALL 4 public Adapter Card digest consistency
# ---------------------------------------------------------------------------


def test_adapter_card_renderer_and_all_four_public_parts_consistency() -> None:
    ledger = {
        "status": STATUS_CONFIRMED,
        "epistemic_update": "Supported",
        "consensus_winner": "C_sem",
        "sem_acc_distribution": {"min": 0.9, "mean": 0.92, "max": 0.95, "n_seeds": 2},
        "per_seed_sem_acc": {"s11": 0.95, "s23": 0.9},
        "per_seed_remaining": {"s11": ["C_sem"], "s23": ["C_sem"]},
        "per_seed_limit_hits": {"s11": 0, "s23": 0},
        "per_seed_unresolved": {"s11": 0, "s23": 0},
    }
    md = render_adapter_card(
        name="demo-adapter",
        base_model="Qwen/Qwen3-4B",
        layer_range="0..15",
        rank=16,
        train_cert_sha256="abc123",
        train_cert_path="benchmarks/demo/cert.json",
        multi_seed_ledger=ledger,
        eliminated_rules=["C_part"],
        open_residuals=[],
        weight_hashes={"adapter_model.safetensors": "def456"},
    )
    assert "demo-adapter" in md
    assert "def456" in md
    assert "benchmarks/demo/cert.json" in md

    part_cert_expectations = {
        "qwen3-4b-role-v2": (
            "benchmarks/role-composition/v2.1/train-identifiability-certificate.json",
            sha256_file(REPO_ROOT / "benchmarks/role-composition/v2.1/train-identifiability-certificate.json"),
        ),
        "qwen3-4b-output-language": (
            "benchmarks/output-language/language-v2-train-identifiability-certificate.json",
            sha256_file(REPO_ROOT / "benchmarks/output-language/language-v2-train-identifiability-certificate.json"),
        ),
        "qwen3-4b-anchor-fact": (
            "benchmarks/anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            sha256_file(REPO_ROOT / "benchmarks/anchor-and-counterfactual/v2/s3_identifiability_gates.json"),
        ),
        "qwen3-4b-anchor-fact-disjoint": (
            "benchmarks/anchor-and-counterfactual/v2/s3_identifiability_gates.json",
            sha256_file(REPO_ROOT / "benchmarks/anchor-and-counterfactual/v2/s3_identifiability_gates.json"),
        ),
    }

    for part_name, (cert_rel, cert_sha) in part_cert_expectations.items():
        part_dir = REPO_ROOT / "parts" / part_name
        hashes = adapter_weight_hashes(part_dir)
        assert "adapter_config.json" in hashes and "adapter_model.safetensors" in hashes
        card_text = (part_dir / "ADAPTER_CARD.md").read_text(encoding="utf-8")
        assert hashes["adapter_config.json"] in card_text, f"{part_name}: adapter_config.json sha mismatch"
        assert hashes["adapter_model.safetensors"] in card_text, f"{part_name}: adapter_model.safetensors sha mismatch"
        assert cert_rel in card_text, f"{part_name}: missing cert path {cert_rel}"
        assert cert_sha in card_text, f"{part_name}: missing canonical cert sha {cert_sha}"
        # Verify no accidental LFS pointer in safetensors
        head = (part_dir / "adapter_model.safetensors").read_bytes()[:64]
        assert not head.startswith(b"version https://git-lfs.github.com/spec/v1")
