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


def test_precheck_incomparable_pairs_and_label_response_alignment(tmp_path: Path) -> None:
    # 1. Pair with zero jointly-defined items must be recorded as incomparable, NOT equivalent
    incomp_rows = [
        {
            "id": f"i{k}",
            "predictions": {
                "C_sem": "A" if k % 2 == 0 else "B",
                "C_only_even": ("B" if k % 2 == 0 else None),
                "C_only_odd": ("A" if k % 2 == 1 else None),
            },
        }
        for k in range(20)
    ]
    g_incomp = check_rule_identifiability(
        incomp_rows,
        candidates=("C_sem", "C_only_even", "C_only_odd"),
        mode="eval",
        min_diff=5,
    )
    assert g_incomp["status"] == STATUS_RESIDUAL
    assert "C_only_even|C_only_odd" in g_incomp["incomparable_pairs"]
    assert "incomparable_pair:C_only_even|C_only_odd" in g_incomp["residuals"]
    assert not any(
        r.startswith("degenerate_equivalence_class:") for r in g_incomp["residuals"]
    )
    assert all(len(cls) == 1 for cls in g_incomp["equivalence_classes"])

    # 2. Replacing role-v2.1 labels & responses with C_part must fail precheck and verify
    b = REPO_ROOT / "benchmarks" / "role-composition" / "v2.1"
    orig_data = [
        json.loads(line)
        for line in (b / "role-v2-train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    orig_preds = [
        json.loads(line)
        for line in (b / "role-v2-train-predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    preds_by_id = {p["id"]: p["predictions"] for p in orig_preds}
    eng_to_ja = {
        "mika": "美香",
        "haruka": "遥",
        "rin": "凛",
        "nao": "奈緒",
        "yui": "結衣",
        "ren": "蓮",
        "sora": "空",
        "kei": "慧",
    }

    poisoned_data = []
    for row in orig_data:
        r = dict(row)
        c_part = preds_by_id[r["id"]].get("C_part")
        if c_part is not None and c_part != preds_by_id[r["id"]]["C_sem"]:
            r["answer_entity"] = c_part
            if r["kind"] == "conditional":
                other_ent = r["receiver"] if c_part == r["giver"] else r["giver"]
                r["response"] = f"記述では{eng_to_ja[other_ent]}ですが、仮に二人の立場が逆であれば{eng_to_ja[c_part]}です。"
            else:
                r["response"] = eng_to_ja[c_part]
        poisoned_data.append(r)

    poisoned_data_path = tmp_path / "poisoned-train.jsonl"
    poisoned_data_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in poisoned_data),
        encoding="utf-8",
    )

    g_poison = check_rule_identifiability(
        orig_preds,
        candidates=list(orig_preds[0]["predictions"].keys()),
        mode="train",
        min_diff=64,
        data_rows=poisoned_data,
        label_spec="role_train",
    )
    assert g_poison["status"] == STATUS_FAILED
    assert g_poison["label_mismatch_count"] > 0
    assert len(g_poison["label_mismatch_ids"]) > 0

    # CLI precheck with --data must reject poisoned labels
    p_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "precheck",
            "--predictions",
            str(b / "role-v2-train-predictions.jsonl"),
            "--data",
            str(poisoned_data_path),
            "--mode",
            "train",
            "--min-diff",
            "64",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_cli.returncode == 1
    assert json.loads(p_cli.stdout)["status"] == STATUS_FAILED

    # 3. Conditional response with swapped conclusion entity must fail response alignment
    cond_only = [dict(r) for r in orig_data if r["kind"] == "conditional"][:10]
    cond_preds = [p for p in orig_preds if p["id"] in {r["id"] for r in cond_only}]
    # Swap premise and conclusion names in row 0 while keeping answer_entity intact
    r0 = cond_only[0]
    wrong_ent = r0["receiver"] if r0["answer_entity"] == r0["giver"] else r0["giver"]
    r0["response"] = f"記述では{eng_to_ja[r0['answer_entity']]}ですが、仮に二人の立場が逆であれば{eng_to_ja[wrong_ent]}です。"
    g_cond_bad = check_rule_identifiability(
        cond_preds,
        candidates=list(cond_preds[0]["predictions"].keys()),
        mode="train",
        min_diff=1,
        data_rows=cond_only,
        label_spec="role_train",
    )
    assert g_cond_bad["status"] == STATUS_FAILED
    assert g_cond_bad["response_mismatch_count"] == 1
    assert r0["id"] in g_cond_bad["response_mismatch_ids"]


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


def test_ledger_item_validation_unmeasured_limits_duplicate_runs_and_provenance(tmp_path: Path) -> None:
    pred_rows = [
        {"id": f"i{k}", "predictions": {"C_sem": "A" if k % 2 == 0 else "B", "C_part": "B" if k % 2 == 0 else "A"}}
        for k in range(20)
    ]
    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text("\n".join(json.dumps(r) for r in pred_rows) + "\n", encoding="utf-8")

    # 1. Missing items (1 of 20) -> STATUS_FAILED
    one_row = [{"id": "i0", "answer": "A", "predictions": pred_rows[0]["predictions"]}]
    assert (
        match_single_run(
            one_row,
            candidates=("C_sem", "C_part"),
            limit_hits=0,
            expected_item_ids=[r["id"] for r in pred_rows],
        )["status"]
        == STATUS_FAILED
    )

    # 2. Duplicate item repeated 10 times -> STATUS_FAILED
    dup_rows = [{"id": "i0", "answer": "A", "predictions": pred_rows[0]["predictions"]} for _ in range(10)]
    assert match_single_run(dup_rows, candidates=("C_sem", "C_part"), limit_hits=0)["status"] == STATUS_FAILED

    # 3. Different item sets across seeds -> STATUS_FAILED
    set_a = [
        {"id": f"i{k}", "answer": r["predictions"]["C_sem"], "predictions": r["predictions"]}
        for k, r in enumerate(pred_rows[:10])
    ]
    set_b = [
        {"id": f"i{k + 10}", "answer": r["predictions"]["C_sem"], "predictions": r["predictions"]}
        for k, r in enumerate(pred_rows[10:])
    ]
    res_a = match_single_run(set_a, candidates=("C_sem", "C_part"), limit_hits=0)
    res_b = match_single_run(set_b, candidates=("C_sem", "C_part"), limit_hits=0)
    assert evaluate_multi_seed({"s1": res_a, "s2": res_b})["status"] == STATUS_FAILED

    # 4. Unmeasured limit_hits (None) -> STATUS_RESIDUAL (never STATUS_CONFIRMED)
    full_rows = [
        {"id": r["id"], "answer": r["predictions"]["C_sem"], "predictions": r["predictions"]}
        for r in pred_rows
    ]
    res_unmeasured = match_single_run(full_rows, candidates=("C_sem", "C_part"), limit_hits=None)
    assert res_unmeasured["status"] == STATUS_RESIDUAL
    assert evaluate_multi_seed({"s1": res_unmeasured})["status"] == STATUS_RESIDUAL

    partial_lh = tmp_path / "partial_lh.jsonl"
    partial_lh.write_text(
        "\n".join(
            json.dumps(
                {"id": r["id"], "answer": r["predictions"]["C_sem"], **({"limit_hit": False} if idx == 0 else {})}
            )
            for idx, r in enumerate(pred_rows)
        )
        + "\n",
        encoding="utf-8",
    )
    p_partial = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "ledger",
            "--predictions",
            str(preds_path),
            "--runs",
            str(partial_lh),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_partial.returncode == 1
    out_partial = json.loads(p_partial.stdout)
    assert out_partial["status"] == STATUS_RESIDUAL

    # CLI: 1 of 20 items -> STATUS_FAILED
    one_run = tmp_path / "one_run.jsonl"
    one_run.write_text(json.dumps({"id": "i0", "answer": "A", "limit_hit": False}) + "\n", encoding="utf-8")
    p_one = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "ledger",
            "--predictions",
            str(preds_path),
            "--runs",
            str(one_run),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_one.returncode == 1
    assert json.loads(p_one.stdout)["status"] == STATUS_FAILED

    # 5. Two run files with identical stem -> STATUS_FAILED (no silent overwrite)
    d1 = tmp_path / "dir1"
    d2 = tmp_path / "dir2"
    d1.mkdir()
    d2.mkdir()
    run_bad = d1 / "seed1.jsonl"
    run_good = d2 / "seed1.jsonl"
    run_bad.write_text(
        "\n".join(
            json.dumps({"id": r["id"], "answer": r["predictions"]["C_part"], "limit_hit": False})
            for r in pred_rows
        )
        + "\n",
        encoding="utf-8",
    )
    run_good.write_text(
        "\n".join(
            json.dumps({"id": r["id"], "answer": r["predictions"]["C_sem"], "limit_hit": False})
            for r in pred_rows
        )
        + "\n",
        encoding="utf-8",
    )
    p_dup_stem = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "ledger",
            "--predictions",
            str(preds_path),
            "--runs",
            str(run_bad),
            str(run_good),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_dup_stem.returncode == 1
    assert json.loads(p_dup_stem.stdout)["status"] == STATUS_FAILED

    run_v1 = tmp_path / "run_s1.jsonl"
    run_v1.write_text(
        "\n".join(
            json.dumps({"id": r["id"], "answer": r["predictions"]["C_sem"], "limit_hit": False})
            for r in pred_rows
        )
        + "\n",
        encoding="utf-8",
    )
    p_ok1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "ledger",
            "--predictions",
            str(preds_path),
            "--runs",
            str(run_v1),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_ok1.returncode == 0, p_ok1.stderr
    out1 = json.loads(p_ok1.stdout)
    assert out1["status"] == STATUS_CONFIRMED
    ev1 = out1["certificate"]["evidence"]
    assert ev1["data_sha256"] is None
    assert ev1["predictions_sha256"] == sha256_file(preds_path)
    assert ev1["item_ids_sha256"] == sha256_canonical(sorted(r["id"] for r in pred_rows))
    assert ev1["run_sha256s"] == {"run_s1": sha256_file(run_v1)}

    # Change run file content (flip 1 answer) -> certificate source must change
    run_v1.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": r["id"],
                    "answer": r["predictions"]["C_part"] if idx == 0 else r["predictions"]["C_sem"],
                    "limit_hit": False,
                }
            )
            for idx, r in enumerate(pred_rows)
        )
        + "\n",
        encoding="utf-8",
    )
    p_ok2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkit.identifiability.cli",
            "ledger",
            "--predictions",
            str(preds_path),
            "--runs",
            str(run_v1),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    out2 = json.loads(p_ok2.stdout)
    assert out2["certificate"]["source"] != out1["certificate"]["source"]
    assert out2["certificate"]["evidence"]["run_sha256s"]["run_s1"] == sha256_file(run_v1)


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


def test_current_rule_judgments_manifest_covers_all_672_records_and_matches_adapter_cards() -> None:
    from toolkit.identifiability.ledger import RULE_LEDGER_V2, build_current_rule_judgments

    summaries_dir = REPO_ROOT / "repro" / "summaries"
    manifest_path = summaries_dir / "current_rule_judgments.json"
    assert manifest_path.is_file(), "current_rule_judgments.json must exist"

    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    recomputed = build_current_rule_judgments(summaries_dir)
    assert saved == recomputed
    assert saved["rule_revision"] == RULE_LEDGER_V2
    assert saved["total_records"] == 672
    assert len(saved["records"]) == 672

    # Every source file hash matches the untouched historical summary file on disk
    for rel_path, expected_sha in saved["source_files"].items():
        assert sha256_file(summaries_dir / rel_path) == expected_sha

    for rec in saved["records"]:
        unres = rec["unresolved"]
        lh = rec["limit_hits"]
        st = rec["current_status"]
        if lh is not None and lh > 0:
            assert st == STATUS_STOPPED
        elif lh is None or (isinstance(unres, int) and unres > 0) or rec["remaining"] != ["C_sem"]:
            assert st != STATUS_CONFIRMED

    role_seeds = {
        rec["source_file"]: rec["current_status"]
        for rec in saved["records"]
        if rec["source_file"].startswith("track2b/eval_nat_ja_role_v2_1_s") and rec["record_path"] == "ledger"
    }
    assert len(role_seeds) == 5
    assert all(st == STATUS_RESIDUAL for st in role_seeds.values())
    role_card = (REPO_ROOT / "parts" / "qwen3-4b-role-v2" / "ADAPTER_CARD.md").read_text(encoding="utf-8")
    assert "残余" in role_card
