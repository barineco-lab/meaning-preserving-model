"""Unit tests for microworld H1/H2/H3/H4 v2 generator invariants, logical fixes, and certificate parity."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import stat
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
MICROWORLD_ROOT = REPO_ROOT / "repro" / "microworld"
if str(MICROWORLD_ROOT) not in sys.path:
    sys.path.insert(0, str(MICROWORLD_ROOT))

from src.checks import k3  # noqa: E402
from src.curriculum import judge as J  # noqa: E402
from src.eval import identify as ID  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.localization.compare_pathways import (  # noqa: E402
    compare_predictions,
    run_neco_morph_solver,
    verify_python_certificate_in_rust,
    verify_rust_certificate_in_python,
)
from src.localization.microworld_features import (  # noqa: E402
    DEFAULT_QUOTIENT_COORDINATE,
    MICROWORLD_INTERVENTION_GROUPS,
    build_exploration_space_payload,
    extract_microworld_d0_features,
    microworld_d0_observables,
)
from src.localization.distributions import (  # noqa: E402
    TASKS,
    build_shared_testbed,
    compute_testbed_eval_sha256,
    make_group_v2,
    sample_item_v2,
    semantic_state,
)
from src.localization.experiment import (  # noqa: E402
    emit_neco_quotient_certificate,
    eval_causal_interventions,
    eval_model_on_splits,
    train_localized_model,
)
from src.model.model import Model  # noqa: E402
from src.train.acceptance import AcceptanceCycle  # noqa: E402
from src.train.stages import StageTrainer  # noqa: E402
from src.world.corpus import build_corpus  # noqa: E402
from toolkit.identifiability import (  # noqa: E402
    Expected,
    RULE_MICROWORLD_V1,
    ResidualSet,
    STATUS_CONFIRMED,
    SourceRef,
    canonical_json_bytes,
    sha256_canonical,
)


def test_h1_variable_length_distributions_include_lower_bounds_and_true_unseen_len() -> None:
    rng = random.Random(77)
    zen_dists = [len(make_group_v2(rng, "zen", "bind_var").meta["dist"]) for _ in range(120)]
    assert 0 in zen_dists and 2 in zen_dists
    ref_lens = [len(make_group_v2(rng, "ref", "bind_var").meta["seq"]) for _ in range(120)]
    assert 2 in ref_lens and 3 in ref_lens

    c_zen_doms = [len(make_group_v2(rng, "zen", "complex_var").meta["dom"]) for _ in range(120)]
    assert 2 in c_zen_doms and any(d >= 4 for d in c_zen_doms)
    c_ref_lens = [len(make_group_v2(rng, "ref", "complex_var").meta["seq"]) for _ in range(120)]
    assert 2 in c_ref_lens and any(n >= 8 for n in c_ref_lens)

    u_zen_dists = [len(make_group_v2(rng, "zen", "unseen_len").meta["dist"]) for _ in range(40)]
    assert min(u_zen_dists) >= 14 and max(u_zen_dists) <= 16
    u_ref_lens = [len(make_group_v2(rng, "ref", "unseen_len").meta["seq"]) for _ in range(40)]
    assert min(u_ref_lens) >= 15 and max(u_ref_lens) <= 17

    for st in ("simple", "bind_var", "mid", "complex_var", "unseen_len"):
        for t in TASKS:
            it = sample_item_v2(rng, t, st)
            s = semantic_state(it)
            assert s["task_id"] in (0, 1, 2)
            assert s["relation_state"] in (0, 1, 2)
            assert s["operator_marked"] in (0, 1)


def test_shared_testbed_v2_disjoint_true_unseen_len_strict_cf_and_full_sha() -> None:
    tb = build_shared_testbed(seed=2026)
    assert tb["source_revision"] == "v2"
    assert tb["train_identifiability_gate"]["status"] == STATUS_CONFIRMED
    assert tb["identifiability_gate"]["status"] == STATUS_CONFIRMED
    assert all(len(c) == 1 for c in tb["train_identifiability_gate"]["equivalence_classes"])
    assert all(len(c) == 1 for c in tb["identifiability_gate"]["equivalence_classes"])

    train_toks = {tuple(r["tokens"]) for r in tb["train"]}
    val_toks = {tuple(r["tokens"]) for r in tb["val"]}
    eval_rows = [r for rows in tb["eval_splits"].values() for r in rows]
    eval_toks = {tuple(r["tokens"]) for r in eval_rows}
    assert train_toks.isdisjoint(eval_toks)
    assert train_toks.isdisjoint(val_toks)
    assert val_toks.isdisjoint(eval_toks)

    max_train = max(len(r["tokens"]) for r in tb["train"])
    max_complex = max(len(r["tokens"]) for r in tb["eval_splits"]["complex_var"])
    min_unseen = min(len(r["tokens"]) for r in tb["eval_splits"]["unseen_len"])
    assert min_unseen > max(max_train, max_complex)

    # Strict cross_length invariant on every counterfactual pair
    by_kind_flags: dict[str, set[bool]] = {}
    for p in tb["counterfactual_pairs"]:
        same_len = len(p["base_tokens"]) == len(p["source_tokens"])
        assert p["cross_length"] is (not same_len)
        by_kind_flags.setdefault(p["intervention"], set()).add(p["cross_length"])
    for kind in ("do_relation", "do_operator", "do_complement"):
        assert by_kind_flags[kind] == {False, True}

    # eval_sha256 covers full body (including train/val/metadata)
    orig_sha = tb["eval_sha256"]
    assert orig_sha == compute_testbed_eval_sha256(tb)
    mutated = copy.deepcopy(tb)
    mutated["train"][0]["answer"] = "はい" if mutated["train"][0]["answer"] != "はい" else "いいえ"
    assert compute_testbed_eval_sha256(mutated) != orig_sha


def test_shared_testbed_v1_preserved_for_historical_records() -> None:
    tb_path = REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json"
    assert tb_path.is_file()
    tb = json.loads(tb_path.read_text(encoding="utf-8"))
    assert tb["source_revision"] == "v1"
    assert tb["identifiability_gate"]["status"] == STATUS_CONFIRMED
    assert len(tb["counterfactual_pairs"]) == 360


def test_microworld_logical_fixes_identify_metrics_judge_k3_and_acceptance() -> None:
    # 1. identify.py: B1X uses b1x_exempt argument instead of tautology
    class _Feat:
        n_groups = 100

    class _Item:
        def __init__(self, ans: str):
            self.marked = True
            self.ans = ans

    items = [_Item("はい" if i % 3 == 0 else ("いいえ" if i % 3 == 1 else "わかりません")) for i in range(99)]
    res = {
        "B0": {"m": 0.3, "g": 0.1, "ce": 1.0},
        "B1": {"m": 0.3, "g": 0.1, "ce": 1.0},
        "B1X": {"m": 0.99, "g": 0.99, "ce": 0.1},
    }
    cr_strict = ID.criteria("zen", res, _Feat(), {}, None, 1.0, items, b1x_exempt=False)
    assert cr_strict["upper_bound"]["B1X"]["exempt"] is False
    assert cr_strict["upper_bound"]["B1X"]["ok"] is False
    assert cr_strict["upper_bound_ok"] is False

    cr_exempt = ID.criteria("zen", res, _Feat(), {}, None, 1.0, items, b1x_exempt=True)
    assert cr_exempt["upper_bound"]["B1X"]["exempt"] is True
    assert cr_exempt["upper_bound"]["B1X"]["ok"] is True

    # 2. metrics.py: empty switch or zero-denom smuggle marks not_evaluable and fails
    j_empty_sw = M.judge_task(dict(switch={}, smuggle={"F": dict(n=10, rate=0.0)}, pos=dict(n=10, acc=1.0), extra={}))
    assert not j_empty_sw["conditions_1_to_4"] and "switch" in j_empty_sw["not_evaluable"]

    j_zero_sm = M.judge_task(
        dict(
            switch={"L1": dict(n_pairs=200, n_pass=200, rate=1.0)},
            smuggle={"F": dict(n=0, rate=None)},
            pos=dict(n=10, acc=1.0),
            extra={},
        )
    )
    assert not j_zero_sm["conditions_1_to_4"] and "smuggle:F" in j_zero_sm["not_evaluable"]

    # 3. curriculum/judge.py: empty theta2/theta3 and empty m0_state
    th = dict(theta1=0.5, theta2=0.5, theta3=0.5, theta1_empty=False, theta2_empty=True, theta3_empty=False)
    assert not J.acquired(dict(O1=0.1, O2=0.9, O3=0.9), th)
    assert J.m0_state([])["state"] == "入力が空"

    # 4. acceptance.py: NaN rejection + full state rollback on reject
    corpus = build_corpus(21, n1=120, n2=200, n3=400, n_acc=32)
    model = Model("seed", 0)
    tr = StageTrainer(model, corpus.stage3, 1e-9, 200, 0)
    state = {"nan": False, "d": 0.9, "a": 0.99}

    def stub(idx: list[int]):
        if state["nan"]:
            return torch.full((len(idx),), float("nan")), torch.full((len(idx),), 0.99)
        return torch.full((len(idx),), state["d"]), torch.full((len(idx),), state["a"])

    cyc = AcceptanceCycle(tr, corpus.stage3.acc_pairs, window=8, scorer=stub, enforce=True)
    for _ in range(3):
        assert cyc.run_bundle() == "accept"
    listed_before = list(cyc.st.listed)
    ema_before = dict(cyc.st.ema)
    streak_before = dict(cyc.st.streak)
    tries_before = dict(cyc.st.tries)
    window_before = list(cyc.st.window)
    queue_before = list(cyc.queue)

    state["nan"] = True
    assert cyc.run_bundle() == "reject"
    assert cyc.st.records[-1].reason == "非有限のスコア"
    assert cyc.st.listed == listed_before
    assert cyc.st.ema == ema_before
    assert cyc.st.streak == streak_before
    assert cyc.st.tries == tries_before
    assert cyc.st.window == window_before
    assert cyc.queue == queue_before

    # 5. k3.recheck counts NaN as violation
    orig_indep = k3.independent_scores
    try:
        k3.independent_scores = lambda m, pairs, solver="forward": [(float("nan"), 0.99)]
        rc = k3.recheck(model, cyc.pairs, [0])
        assert rc["violations"] == 1 and rc["nonfinite"] == 1
    finally:
        k3.independent_scores = orig_indep

    # 6. curriculum/accept.py includes rule_G_as_specified["passed"] in all_passed
    from src.curriculum import accept as AC
    from src.run import ident as ID_RUN

    orig_j_load = ID_RUN.j_load
    try:
        def fake_load(path: str):
            name = Path(path).name
            if name.startswith("L_"):
                return {"rate63": 0.99, "rate17": 0.99, "meets": True, "wrong63": 0, "wrong17": 0}
            if name == "grammar_updates.json":
                return {"losses": {"1131": [1.0] * len(AC.RULE_G_SEEDS)}}
            if f"_n{AC.M0_UPDATES}.json" in name and "no_position" in name:
                return {"val_loss": 2.0, "val_loss_shuffled": 8.0, "delta_order": 6.0}
            if "_n2262.json" in name:
                # Large improvement (1.0) vs tiny spread (0.0) -> rule_G_as_specified fails
                return {"val_loss": 1.0, "val_loss_shuffled": 7.0, "delta_order": 6.0}
            if "absolute" in name:
                return {"val_loss": 1.0, "val_loss_shuffled": 7.0, "delta_order": 6.0}
            if f"_n{AC.GRAMMAR_UPDATES[AC.NO_POSITION]}.json" in name:
                return {"val_loss": 0.95, "val_loss_shuffled": 7.0, "delta_order": 6.05}
            return {"val_loss": 2.0, "val_loss_shuffled": 7.0, "delta_order": 5.0}

        ID_RUN.j_load = fake_load
        agg = AC.aggregate()
        assert agg["rule_L"]["passed"] is True
        assert agg["grammar_updates_M1"]["passed"] is True
        assert agg["order"]["passed"] is True
        assert agg["rule_G_as_specified"]["passed"] is False
        assert agg["all_passed"] is False
    finally:
        ID_RUN.j_load = orig_j_load


def test_localized_depth_lm_smoke_and_cross_language_verifier(tmp_path: Path) -> None:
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
        rule_revision=RULE_MICROWORLD_V1,
        source_identity="smoke",
        source_revision="v2",
        coordinate="smoke-coord",
        observations=["obs1"],
        evidence={"acc": 0.75, "n": 12},
        residuals=["r_b", "r_a", "r_a"],
        out_path=cert_file,
    )
    raw = cert_file.read_bytes()
    assert raw == canonical_json_bytes(norm)
    assert hashlib.sha256(raw).hexdigest() == sha == sha256_canonical(norm)
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["evidence"]["acc"] == "0.75"
    assert parsed["evidence"]["n"] == "12"
    assert parsed["residuals"] == ["r_a", "r_b"]

    expected = Expected(
        rule_revision=RULE_MICROWORLD_V1,
        source=SourceRef(identity="smoke", revision="v2"),
        coordinate="smoke-coord",
        observations=("obs1",),
        residuals=ResidualSet(("r_a", "r_b")),
    )
    py_ok = verify_rust_certificate_in_python(cert_file, expected, sha)
    assert py_ok["byte_identical"] and py_ok["admitted"]

    wrong_expected = Expected(
        rule_revision=RULE_MICROWORLD_V1,
        source=SourceRef(identity="wrong", revision="v2"),
        coordinate="smoke-coord",
        observations=("obs1",),
        residuals=ResidualSet(("r_a", "r_b")),
    )
    with pytest.raises(ValueError):
        verify_rust_certificate_in_python(cert_file, wrong_expected, sha)

    # Stub executable verifying Rust CLI expected flags & strict JSON stdout parsing
    stub_bin = tmp_path / "fake-solver"
    stub_bin.write_text(
        f"""#!{sys.executable}
import hashlib, json, sys
from pathlib import Path
args = sys.argv[1:]
assert "--verify-certificate" in args
assert "--expected-rule-revision" in args
assert "--expected-source-identity" in args
assert "--expected-source-revision" in args
assert "--expected-coordinate" in args
assert "--expected-observation" in args
assert "--expected-residual" in args
cert_p = Path(args[args.index("--verify-certificate") + 1])
sha = hashlib.sha256(cert_p.read_bytes()).hexdigest()
rule = args[args.index("--expected-rule-revision") + 1]
n_res = args.count("--expected-residual")
print(json.dumps({{"status": "Checked", "rule_revision": rule, "residual_count": n_res, "sha256": sha}}))
""",
        encoding="utf-8",
    )
    stub_bin.chmod(stub_bin.stat().st_mode | stat.S_IXUSR)

    rust_ok = verify_python_certificate_in_rust(stub_bin, cert_file, expected, sha)
    assert rust_ok["verified_by_rust"] and rust_ok["status"] == "Checked" and rust_ok["sha256"] == sha

    with pytest.raises(ValueError):
        verify_python_certificate_in_rust(stub_bin, cert_file, expected, "0" * 64)


def test_microworld_d0_feature_extraction_tasks_decoys_and_normalization() -> None:
    observables = microworld_d0_observables()
    assert len(observables) == 12
    decoy_names = {o["name"] for o in observables if o["is_decoy"]}
    assert decoy_names == {
        "D0_decoy_len_bucket",
        "D0_decoy_sent_count_mod3",
        "D0_decoy_first_content",
    }
    assert all(isinstance(o["level"], int) and not isinstance(o["level"], bool) for o in observables)
    assert all(isinstance(o["is_decoy"], bool) for o in observables)
    assert all(isinstance(o["provenance"], str) and o["provenance"] for o in observables)

    # zen: domain membership, event match, exclusive marker, surface normalization
    zen_kanji = [
        "田中", "と", "鈴木", "が", "来ました", "。",
        "田中", "だけ", "が", "カレー", "を", "食べました", "。",
        "田中", "は", "カレー", "を", "食べました", "か", "。",
    ]
    zen_hiragana = [
        "たなか", "と", "すずき", "が", "来ました", "。",
        "たなか", "だけ", "が", "かれー", "を", "食べた", "。",
        "たなか", "は", "かれー", "を", "食べました", "か", "。",
    ]
    f_zen_kanji = extract_microworld_d0_features(zen_kanji)
    f_zen_hira = extract_microworld_d0_features(zen_hiragana)
    assert f_zen_kanji == f_zen_hira
    assert f_zen_kanji["L0_q_pattern"] == "q_ev"
    assert f_zen_kanji["L0_has_exclusive_marker"] == "1"
    assert f_zen_kanji["L0_has_frame_decl"] == "0"
    assert f_zen_kanji["L0_has_sono"] == "0"
    assert f_zen_kanji["L1_qactor_in_domain"] == "in"
    assert f_zen_kanji["L1_qactor_event_match"] == "match"
    assert f_zen_kanji["L1_frame_qprop_status"] == "na"
    assert f_zen_kanji["L2_ref_actor_has_food"] == "na"
    assert f_zen_kanji["L2_ref_actor_is_latest_food"] == "na"
    assert f_zen_kanji["D0_decoy_len_bucket"] == "short"
    assert f_zen_kanji["D0_decoy_sent_count_mod3"] == "m0"
    assert f_zen_kanji["D0_decoy_first_content"] == "田中"

    zen_out = [
        "田中", "と", "鈴木", "が", "来ました", "。",
        "田中", "が", "カレー", "を", "買いました", "。",
        "佐藤", "は", "カレー", "を", "買いました", "か", "。",
    ]
    f_zen_out = extract_microworld_d0_features(zen_out)
    assert f_zen_out["L0_has_exclusive_marker"] == "0"
    assert f_zen_out["L1_qactor_in_domain"] == "out"
    assert f_zen_out["L1_qactor_event_match"] == "no_match"

    excl_other_pos = [
        "速さ", "は", "、", "俊足", "か", "鈍足", "か", "の", "どちら", "か", "です", "。",
        "ぽち", "は", "鈍足", "です", "。",
        "ポチ", "は", "俊足", "です", "か", "。",
    ]
    f_excl_op = extract_microworld_d0_features(excl_other_pos)
    assert f_excl_op["L0_q_pattern"] == "q_bel"
    assert f_excl_op["L0_has_frame_decl"] == "1"
    assert f_excl_op["L1_frame_qprop_status"] == "other_pos"
    assert f_excl_op["L1_qactor_in_domain"] == "na"
    assert f_excl_op["L1_qactor_event_match"] == "na"

    excl_other_neg = [
        "速さ", "は", "、", "俊足", "か", "鈍足", "か", "の", "どちら", "か", "です", "。",
        "たま", "は", "鈍足", "では", "ありません", "。",
        "タマ", "は", "俊足", "です", "か", "。",
    ]
    assert extract_microworld_d0_features(excl_other_neg)["L1_frame_qprop_status"] == "other_neg"

    excl_direct_neg = [
        "タマ", "は", "俊足", "では", "ありません", "。",
        "タマ", "は", "俊足", "です", "か", "。",
    ]
    f_excl_dn = extract_microworld_d0_features(excl_direct_neg)
    assert f_excl_dn["L0_has_frame_decl"] == "0"
    assert f_excl_dn["L1_frame_qprop_status"] == "direct_neg"

    ref_latest = [
        "田中", "が", "らーめん", "を", "食べました", "。",
        "鈴木", "が", "ラーメン", "を", "食べました", "。",
        "その", "ラーメン", "は", "辛口", "です", "。",
        "鈴木", "が", "食べた", "ラーメン", "は", "辛口", "です", "か", "。",
    ]
    f_ref_lat = extract_microworld_d0_features(ref_latest)
    assert f_ref_lat["L0_q_pattern"] == "q_rel"
    assert f_ref_lat["L0_has_sono"] == "1"
    assert f_ref_lat["L2_ref_actor_has_food"] == "yes"
    assert f_ref_lat["L2_ref_actor_is_latest_food"] == "yes"
    assert f_ref_lat["D0_decoy_len_bucket"] == "med"
    assert f_ref_lat["D0_decoy_sent_count_mod3"] == "m1"

    ref_earlier = [
        "田中", "が", "ラーメン", "を", "食べました", "。",
        "鈴木", "が", "ラーメン", "を", "食べました", "。",
        "田中", "が", "食べた", "ラーメン", "は", "辛口", "です", "か", "。",
    ]
    f_ref_ear = extract_microworld_d0_features(ref_earlier)
    assert f_ref_ear["L0_has_sono"] == "0"
    assert f_ref_ear["L2_ref_actor_has_food"] == "yes"
    assert f_ref_ear["L2_ref_actor_is_latest_food"] == "no"

    # Decoy length buckets: med (>24, <=48) and long (>48)
    long_toks = (["佐藤", "が", "パン", "を", "買いました", "。"] * 8) + [
        "佐藤", "は", "パン", "を", "買いました", "か", "。",
    ]
    assert len(long_toks) > 48
    assert extract_microworld_d0_features(long_toks)["D0_decoy_len_bucket"] == "long"

    # Empty tokens behave identically to Rust split_last() early return
    assert extract_microworld_d0_features([]) == {
        "D0_decoy_first_content": "none",
        "D0_decoy_len_bucket": "short",
        "D0_decoy_sent_count_mod3": "m0",
    }


def test_build_exploration_space_payload_v1_v2_invariants_and_solver_bridge(tmp_path: Path) -> None:
    tb_v1_path = REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json"
    tb_v1 = json.loads(tb_v1_path.read_text(encoding="utf-8"))
    space = build_exploration_space_payload(tb_v1)

    expected_top_keys = {
        "source_identity",
        "source_revision",
        "coordinate",
        "rule_revision",
        "observables",
        "intervention_groups",
        "train",
        "val",
        "eval_splits",
        "counterfactual_pairs",
    }
    assert set(space.keys()) == expected_top_keys
    assert space["source_identity"] == tb_v1["source_identity"]
    assert space["source_revision"] == "v1"
    assert space["coordinate"] == DEFAULT_QUOTIENT_COORDINATE
    assert space["rule_revision"] == RULE_MICROWORLD_V1

    obs_names = {o["name"] for o in space["observables"]}
    assert len(space["observables"]) == 12
    assert set(space["intervention_groups"].keys()) == set(MICROWORLD_INTERVENTION_GROUPS.keys())
    for group_keys in space["intervention_groups"].values():
        assert isinstance(group_keys, list) and len(group_keys) > 0
        assert set(group_keys).issubset(obs_names)

    assert len(space["train"]) == 1200
    assert len(space["val"]) == 360
    assert len(space["eval_splits"]) == 6
    assert sum(len(rows) for rows in space["eval_splits"].values()) == 1800
    assert len(space["counterfactual_pairs"]) == 360

    for row in space["train"]:
        assert set(row.keys()) == {"id", "split", "task", "features", "label"}
        assert row["split"] == "train"
        assert set(row["features"].keys()) == obs_names
        assert all(isinstance(v, str) and v for v in row["features"].values())
    for row in space["val"]:
        assert set(row.keys()) == {"id", "split", "task", "features", "label"}
        assert row["split"] == "val"
        assert set(row["features"].keys()) == obs_names
    for split_name, rows in space["eval_splits"].items():
        assert len(rows) == 300
        for row in rows:
            assert set(row.keys()) == {"id", "split", "task", "features", "label"}
            assert row["split"] == split_name
            assert set(row["features"].keys()) == obs_names
    for pair in space["counterfactual_pairs"]:
        assert set(pair.keys()) == {
            "id",
            "intervention",
            "base_features",
            "source_features",
            "expected_label",
        }
        assert pair["intervention"] in space["intervention_groups"]
        assert set(pair["base_features"].keys()) == obs_names
        assert set(pair["source_features"].keys()) == obs_names
        assert isinstance(pair["expected_label"], str) and pair["expected_label"]

    # Equivalence with historical Rust discovery: the 9 semantic observables partition v1 train
    # into 18 contradiction-free blocks that achieve 100% accuracy across val and all 1,800 eval items.
    h3_cert = json.loads(
        (REPO_ROOT / "repro" / "summaries" / "microworld-equivalence" / "h3_neco_morph_certificate.json").read_text(
            encoding="utf-8"
        )
    )
    discovered = h3_cert["observations"]
    quotient_table: dict[tuple[str, ...], set[str]] = {}
    for row in space["train"]:
        sig = tuple(row["features"][k] for k in discovered)
        quotient_table.setdefault(sig, set()).add(row["label"])
    assert len(quotient_table) == 18
    assert all(len(labels) == 1 for labels in quotient_table.values())
    resolved = {sig: next(iter(labels)) for sig, labels in quotient_table.items()}
    for row in space["val"] + [r for rows in space["eval_splits"].values() for r in rows]:
        sig = tuple(row["features"][k] for k in discovered)
        assert resolved[sig] == row["label"]

    # v2 testbed conversion also succeeds with full schema completeness
    tb_v2 = build_shared_testbed(seed=2026)
    space_v2 = build_exploration_space_payload(tb_v2)
    assert space_v2["source_revision"] == "v2"
    assert len(space_v2["train"]) == 1200
    assert len(space_v2["val"]) == 360
    assert sum(len(rows) for rows in space_v2["eval_splits"].values()) == 1800
    assert len(space_v2["counterfactual_pairs"]) == 360

    # Invalid inputs fail explicitly
    bad_id = copy.deepcopy(tb_v1)
    bad_id["source_identity"] = ""
    with pytest.raises(ValueError):
        build_exploration_space_payload(bad_id)

    bad_train = copy.deepcopy(tb_v1)
    bad_train["train"] = []
    with pytest.raises(ValueError):
        build_exploration_space_payload(bad_train)

    bad_cf = copy.deepcopy(tb_v1)
    bad_cf["counterfactual_pairs"][0]["intervention"] = "do_unknown"
    with pytest.raises(ValueError):
        build_exploration_space_payload(bad_cf)

    # run_neco_morph_solver writes exploration-space JSON and passes that file to solver --input
    stub_solver = tmp_path / "quotient-space-solver"
    stub_solver.write_text(
        f"""#!{sys.executable}
import hashlib, json, sys
from pathlib import Path
args = sys.argv[1:]
in_p = Path(args[args.index("--input") + 1])
out_res = Path(args[args.index("--out-results") + 1])
out_cert = Path(args[args.index("--out-certificate") + 1])
raw = in_p.read_bytes()
doc = json.loads(raw.decode("utf-8"))
assert "observables" in doc and "intervention_groups" in doc
assert len(doc["train"]) == 1200 and len(doc["counterfactual_pairs"]) == 360
sha = hashlib.sha256(raw).hexdigest()
out_cert.write_text("{{}}", encoding="utf-8")
out_res.write_text(json.dumps({{"input_sha256": sha, "source_revision": f"{{doc['source_revision']}}:sha256:{{sha}}"}}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    stub_solver.chmod(stub_solver.stat().st_mode | stat.S_IXUSR)

    space_out = tmp_path / "space.json"
    res_out = tmp_path / "res.json"
    cert_out = tmp_path / "cert.json"
    res = run_neco_morph_solver(stub_solver, tb_v1_path, res_out, cert_out, space_out=space_out)
    assert space_out.is_file()
    expected_space_sha = hashlib.sha256(space_out.read_bytes()).hexdigest()
    assert res["input_sha256"] == expected_space_sha
    assert res["source_revision"] == f"v1:sha256:{expected_space_sha}"


def test_compare_predictions_rejects_v1_v2_mix_and_verifies_v1_historical(tmp_path: Path) -> None:
    sdir = REPO_ROOT / "repro" / "summaries" / "microworld-equivalence"
    tb_v1_path = REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json"
    tb_v1 = json.loads(tb_v1_path.read_text(encoding="utf-8"))
    tb_v1_sha = hashlib.sha256(tb_v1_path.read_bytes()).hexdigest()

    h3_v1 = json.loads((sdir / "h3_neco_morph_results.json").read_text(encoding="utf-8"))
    h2_v1_preds = json.loads((sdir / "h2_causal_loc_predictions.json").read_text(encoding="utf-8"))
    h2_v1_cert_path = sdir / "h2_causal_loc_certificate.json"

    # 1. Historical v1 vs v1 succeeds when explicit v1 testbed + H2 certificate are supplied
    cmp_v1 = compare_predictions(
        h3_v1,
        h2_v1_preds,
        testbed=tb_v1,
        testbed_file_sha256=tb_v1_sha,
        neural_cert_path=h2_v1_cert_path,
    )
    assert cmp_v1["arm"] == "causal_loc"
    assert cmp_v1["overall_response_agreement"] > 0.85

    # 2. v1 neural predictions vs v2 ground truth must fail before returning any score
    tb_v2 = build_shared_testbed(seed=2026)
    tb_v2_path = tmp_path / "shared_testbed_v2.json"
    tb_v2_path.write_text(json.dumps(tb_v2, ensure_ascii=False) + "\n", encoding="utf-8")
    tb_v2_sha = hashlib.sha256(tb_v2_path.read_bytes()).hexdigest()

    morph_v2 = {
        "predictions": {
            sn: [
                {"id": r["id"], "task": r["task"], "answer": r["answer"], "pred": r["answer"], "correct": True}
                for r in rows
            ]
            for sn, rows in tb_v2["eval_splits"].items()
        },
        "counterfactual_predictions": [
            {
                "id": p["id"],
                "intervention": p["intervention"],
                "expected": p["expected_answer"],
                "pred": p["expected_answer"],
                "ok": True,
            }
            for p in tb_v2["counterfactual_pairs"]
        ],
    }

    with pytest.raises(ValueError):
        compare_predictions(
            morph_v2,
            h2_v1_preds,
            testbed=tb_v2,
            testbed_file_sha256=tb_v2_sha,
            neural_cert_path=h2_v1_cert_path,
        )

    # Also fails even without testbed argument (unprovenanced or mismatched answers)
    with pytest.raises(ValueError):
        compare_predictions(morph_v2, h2_v1_preds)

    # 3. v2 vs v2 with matching testbed_file_sha256 and eval_sha256 succeeds
    neural_v2 = {
        "arm": "causal_loc",
        "seed": 101,
        "source_identity": tb_v2["source_identity"],
        "source_revision": tb_v2["source_revision"],
        "eval_sha256": tb_v2["eval_sha256"],
        "testbed_file_sha256": tb_v2_sha,
        "predictions": morph_v2["predictions"],
        "counterfactual_predictions": morph_v2["counterfactual_predictions"],
    }
    cmp_v2 = compare_predictions(
        morph_v2,
        neural_v2,
        testbed=tb_v2,
        testbed_file_sha256=tb_v2_sha,
    )
    assert cmp_v2["overall_response_agreement"] == 1.0

    # Wrong testbed_file_sha256 is rejected even if answers match
    neural_v2_bad_sha = copy.deepcopy(neural_v2)
    neural_v2_bad_sha["testbed_file_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        compare_predictions(
            morph_v2,
            neural_v2_bad_sha,
            testbed=tb_v2,
            testbed_file_sha256=tb_v2_sha,
        )
