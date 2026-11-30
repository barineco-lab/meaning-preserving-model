"""Unit tests for the public pre-training identifiability toolkit, certificates, and adapter cards."""
from __future__ import annotations

import json
from pathlib import Path

from toolkit.identifiability import (
    Certificate,
    STATUS_CONFIRMED,
    STATUS_RESIDUAL,
    STATUS_STOPPED,
    adapter_weight_hashes,
    admit,
    canonical_json_bytes,
    check_matched_conditions,
    check_rule_identifiability,
    check_seed_power,
    evaluate_multi_seed,
    match_single_run,
    render_adapter_card,
    sha256_canonical,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_canonical_json_is_key_order_invariant() -> None:
    a = {"b": [1, 2], "a": {"z": True, "y": "確定"}}
    b = {"a": {"y": "確定", "z": True}, "b": [1, 2]}
    assert canonical_json_bytes(a) == canonical_json_bytes(b)
    assert sha256_canonical(a) == sha256_canonical(b)


def test_certificate_admission_roundtrip() -> None:
    def rule(source, coordinate, observations, evidence):
        return {"count": {"n": evidence["n"]}}

    cert = Certificate(
        rule_revision="r1",
        source={"id": "test", "revision": "v1"},
        coordinate="all",
        observations=["obs1"],
        digests={"count": {"n": 10}},
        residuals=["b", "a", "a"],
        evidence={"n": 10},
    )
    ok = admit(cert, cert.to_expected(), {"r1": rule})
    assert ok["status"] == "Checked"
    assert ok["mismatches"] == []

    bad = Certificate(
        rule_revision="r1",
        source={"id": "test", "revision": "v1"},
        coordinate="all",
        observations=["obs1"],
        digests={"count": {"n": 99}},
        residuals=["a", "b"],
        evidence={"n": 10},
    )
    mismatch = admit(bad, cert.to_expected(), {"r1": rule})
    assert mismatch["status"] == "Mismatch"
    assert "digest" in mismatch["mismatches"]


def test_precheck_detects_unidentifiable_and_confirms_identifiable() -> None:
    bad_rows = [{"id": f"i{k}", "predictions": {"C_sem": "A", "C_part": "A"}} for k in range(20)]
    g_bad = check_rule_identifiability(bad_rows, candidates=("C_sem", "C_part"), mode="train", min_diff=5)
    assert g_bad["status"] == STATUS_STOPPED
    assert "indistinguishable:train:C_sem_vs_C_part:diff=0<5" in g_bad["residuals"]

    good_rows = [
        {"id": f"i{k}", "predictions": {"C_sem": "A" if k % 2 == 0 else "B", "C_part": "B" if k % 2 == 0 else "A"}}
        for k in range(20)
    ]
    g_good = check_rule_identifiability(good_rows, candidates=("C_sem", "C_part"), mode="train", min_diff=10)
    assert g_good["status"] == STATUS_CONFIRMED
    assert g_good["sem_vs_competitors"]["C_part"] == 20


def test_seed_power_and_matched_conditions() -> None:
    p_small = check_seed_power(2, estimated_sd=0.05, target_effect=0.10, min_seeds=3)
    assert p_small["status"] == STATUS_STOPPED
    p_ok = check_seed_power(5, estimated_sd=0.02, target_effect=0.10, min_seeds=3)
    assert p_ok["status"] == STATUS_CONFIRMED

    c1 = {"name": "a", "prompt_format": "chat", "max_new_tokens": 32, "item_ids_sha256": "h", "do_sample": False}
    c2 = {"name": "b", "prompt_format": "plain", "max_new_tokens": 32, "item_ids_sha256": "h", "do_sample": False}
    m_bad = check_matched_conditions([c1, c2])
    assert m_bad["status"] == STATUS_STOPPED
    m_ok = check_matched_conditions([c1, c2], declared_factorial_axes={"prompt_format"})
    assert m_ok["status"] == STATUS_CONFIRMED


def test_single_and_multi_seed_residual_ledger() -> None:
    rows_win = [
        {"id": f"i{k}", "answer": "A", "predictions": {"C_sem": "A", "C_part": "B"}}
        for k in range(40)
    ]
    rows_tie = [
        {"id": f"i{k}", "answer": "A" if k < 20 else "B", "predictions": {"C_sem": "A", "C_part": "B"}}
        for k in range(40)
    ]
    r1 = match_single_run(rows_win, candidates=("C_sem", "C_part"), limit_hits=0)
    r2 = match_single_run(rows_win, candidates=("C_sem", "C_part"), limit_hits=0)
    r3 = match_single_run(rows_tie, candidates=("C_sem", "C_part"), limit_hits=0)
    assert r1["remaining"] == ["C_sem"]
    ms_ok = evaluate_multi_seed({"s11": r1, "s23": r2})
    assert ms_ok["status"] == STATUS_CONFIRMED
    assert ms_ok["consensus_winner"] == "C_sem"

    ms_res = evaluate_multi_seed({"s11": r1, "s23": r2, "s37": r3})
    assert ms_res["status"] == STATUS_RESIDUAL
    assert ms_res["consensus_winner"] is None


def test_public_benchmark_certificates_verify_confirmed() -> None:
    cert_nat = json.loads((REPO_ROOT / "benchmarks/role-composition/eval-identifiability-certificate.json").read_text())
    assert cert_nat["status"] == STATUS_CONFIRMED
    gates_s3 = json.loads((REPO_ROOT / "benchmarks/anchor-and-counterfactual/s3_identifiability_gates.json").read_text())
    for key in ("train_anchor", "eval_anchor", "eval_cf", "eval_fp", "eval_tone"):
        assert gates_s3[key]["status"] == STATUS_CONFIRMED


def test_adapter_card_renderer_and_public_part_hashes() -> None:
    ledger = {
        "status": STATUS_CONFIRMED,
        "epistemic_update": "Supported",
        "consensus_winner": "C_sem",
        "sem_acc_distribution": {"min": 0.9, "mean": 0.92, "max": 0.95, "n_seeds": 2},
        "per_seed_sem_acc": {"s11": 0.95, "s23": 0.9},
        "per_seed_remaining": {"s11": ["C_sem"], "s23": ["C_sem"]},
        "per_seed_limit_hits": {"s11": 0, "s23": 0},
    }
    md = render_adapter_card(
        name="demo-adapter",
        base_model="Qwen/Qwen3-4B",
        layer_range="0..15",
        rank=16,
        train_cert_sha256="abc123",
        multi_seed_ledger=ledger,
        eliminated_rules=["C_part"],
        open_residuals=[],
        weight_hashes={"adapter_model.safetensors": "def456"},
    )
    assert "demo-adapter" in md
    assert "def456" in md

    part_dir = REPO_ROOT / "parts/qwen3-4b-anchor-fact-disjoint"
    hashes = adapter_weight_hashes(part_dir)
    assert "adapter_config.json" in hashes and "adapter_model.safetensors" in hashes
    card_text = (part_dir / "ADAPTER_CARD.md").read_text()
    assert hashes["adapter_config.json"] in card_text
    assert hashes["adapter_model.safetensors"] in card_text
