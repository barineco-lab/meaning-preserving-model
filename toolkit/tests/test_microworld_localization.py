"""Unit tests for microworld H1/H2/H3/H4 shared testbed, localization model, and certificate parity."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
MICROWORLD_ROOT = REPO_ROOT / "repro" / "microworld"
if str(MICROWORLD_ROOT) not in sys.path:
    sys.path.insert(0, str(MICROWORLD_ROOT))

from src.localization.distributions import (  # noqa: E402
    TASKS,
    build_shared_testbed,
    make_group_v2,
    sample_item_v2,
    semantic_state,
)
from src.localization.experiment import (  # noqa: E402
    LocalizedDepthLM,
    emit_neco_quotient_certificate,
    eval_causal_interventions,
    eval_model_on_splits,
    train_localized_model,
)
from toolkit.identifiability import (  # noqa: E402
    STATUS_CONFIRMED,
    canonical_json_bytes,
    sha256_canonical,
)


def test_h1_variable_length_distributions_include_lower_bounds() -> None:
    rng = random.Random(77)
    zen_dists = [len(make_group_v2(rng, "zen", "bind_var").meta["dist"]) for _ in range(120)]
    assert 0 in zen_dists and 2 in zen_dists
    ref_lens = [len(make_group_v2(rng, "ref", "bind_var").meta["seq"]) for _ in range(120)]
    assert 2 in ref_lens and 3 in ref_lens

    c_zen_doms = [len(make_group_v2(rng, "zen", "complex_var").meta["dom"]) for _ in range(120)]
    assert 2 in c_zen_doms and any(d >= 4 for d in c_zen_doms)
    c_ref_lens = [len(make_group_v2(rng, "ref", "complex_var").meta["seq"]) for _ in range(120)]
    assert 2 in c_ref_lens and any(n >= 8 for n in c_ref_lens)

    u_zen_dists = [len(make_group_v2(rng, "zen", "unseen_len").meta["dist"]) for _ in range(60)]
    assert min(u_zen_dists) >= 4 and max(u_zen_dists) <= 6
    u_ref_lens = [len(make_group_v2(rng, "ref", "unseen_len").meta["seq"]) for _ in range(60)]
    assert min(u_ref_lens) >= 6 and max(u_ref_lens) <= 8

    for st in ("simple", "bind_var", "mid", "complex_var", "unseen_len"):
        for t in TASKS:
            it = sample_item_v2(rng, t, st)
            s = semantic_state(it)
            assert s["task_id"] in (0, 1, 2)
            assert s["relation_state"] in (0, 1, 2)
            assert s["operator_marked"] in (0, 1)


def test_shared_testbed_v1_exists_and_passes_identifiability() -> None:
    tb_path = REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json"
    assert tb_path.is_file()
    tb = json.loads(tb_path.read_text(encoding="utf-8"))
    assert tb["identifiability_gate"]["status"] == STATUS_CONFIRMED
    assert set(tb["eval_splits"].keys()) == {
        "simple",
        "bind_fixed",
        "bind_var",
        "mid",
        "complex_var",
        "unseen_len",
    }
    assert len(tb["counterfactual_pairs"]) == 360
    # Verify non-triviality: do_relation and do_operator strictly flip base answer
    for p in tb["counterfactual_pairs"]:
        if p["intervention"] in ("do_relation", "do_operator"):
            assert p["expected_answer"] != p["base_answer"]
        else:
            assert p["expected_answer"] == p["base_answer"]
            assert p["source_answer"] != p["base_answer"]


def test_localized_depth_lm_smoke_and_certificate_wire(tmp_path: Path) -> None:
    tb = json.loads(
        (REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json").read_text(
            encoding="utf-8"
        )
    )
    small_splits = {k: v[:12] for k, v in tb["eval_splits"].items()}
    small_cf = tb["counterfactual_pairs"][:18]
    dev = torch.device("cpu")
    model, meta = train_localized_model(
        "causal_loc",
        schedule=(("simple", 4), ("bind_var", 4)),
        seed=11,
        device=dev,
        batch_size=8,
    )
    assert meta["total_steps"] == 8
    metrics, _ = eval_model_on_splits(model, small_splits, device=dev, batch_size=12)
    assert set(metrics.keys()) == set(small_splits.keys())
    iia, cf_preds = eval_causal_interventions(
        model, small_cf, device=dev, batch_size=12, n_random_rotations=2
    )
    assert len(cf_preds) == len(small_cf)
    assert set(iia.keys()) == {"do_relation", "do_operator", "do_complement"}

    cert_file = tmp_path / "cert.json"
    norm, sha = emit_neco_quotient_certificate(
        rule_revision="microworld-equivalence-v1",
        source_identity="smoke",
        source_revision="v1",
        coordinate="smoke-coord",
        observations=["obs1"],
        evidence={"acc": 0.75, "n": 12},
        residuals=["r_b", "r_a", "r_a"],
        out_path=cert_file,
    )
    raw = cert_file.read_bytes()
    assert raw == canonical_json_bytes(norm)
    assert hashlib.sha256(raw).hexdigest() == sha == sha256_canonical(norm)
    # Confirm stringified numbers for strict Rust neco-quotient-encoding compatibility
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["evidence"]["acc"] == "0.75"
    assert parsed["evidence"]["n"] == "12"
    assert parsed["residuals"] == ["r_a", "r_b"]
