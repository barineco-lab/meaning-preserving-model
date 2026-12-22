"""Cross-pathway H3/H4 verifier connecting MPM neural localization with barineco-lab/neco-morph.

Builds a task-agnostic exploration-space JSON payload from the shared microworld testbed via
`microworld_features.py`, invokes `quotient-space-solver` (from `barineco-lab/neco-morph`) on that
exploration space, verifies cross-language canonical certificates directly via
`neco-quotient-certificate` (`admit` with independent `Expected` in both Python and Rust), and
computes item-by-item response and counterfactual intervention congruence across pathways.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import (  # noqa: E402
    Checked,
    DEFAULT_RULE_TABLE,
    DomainExpected,
    Expected,
    Mismatch,
    RULE_MICROWORLD_V1,
    ResidualSet,
    SourceRef,
    canonical_residuals,
    format_mismatch,
    sha256_file,
    verify_certificate_file,
)
from .distributions import compute_testbed_eval_sha256  # noqa: E402
from .experiment import SPLIT_LAYER, emit_neco_quotient_certificate  # noqa: E402
from .microworld_features import (  # noqa: E402
    DEFAULT_QUOTIENT_COORDINATE,
    build_exploration_space_payload,
)


def verify_rust_certificate_in_python(
    cert_path: Path,
    expected: DomainExpected,
    expected_sha256: str,
) -> dict[str, Any]:
    """Verify Rust-emitted canonical CertificateWire directly via neco-quotient admit."""
    raw = cert_path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    result, py_sha = verify_certificate_file(cert_path, expected, table=DEFAULT_RULE_TABLE)
    if isinstance(result, Mismatch):
        raise ValueError(format_mismatch(result))
    if not isinstance(result, Checked):
        raise ValueError(f"Unexpected admission outcome: {result!r}")
    if raw_sha != py_sha or raw_sha != expected_sha256:
        raise ValueError(
            f"Cross-language SHA-256 mismatch: raw={raw_sha} py={py_sha} rust={expected_sha256}"
        )
    return {
        "byte_identical": True,
        "admitted": True,
        "sha256": raw_sha,
        "checked": result,
    }


def verify_python_certificate_in_rust(
    solver_bin: Path,
    cert_path: Path,
    expected: DomainExpected,
    expected_sha256: str,
    *,
    input_file: Path | None = None,
) -> dict[str, Any]:
    """Verify Python-emitted canonical CertificateWire via Rust neco-quotient-certificate admit."""
    cmd = [
        str(solver_bin),
        "--verify-certificate",
        str(cert_path),
        "--expected-rule-revision",
        expected.rule_revision,
        "--expected-source-identity",
        expected.source.identity,
        "--expected-source-revision",
        expected.source.revision,
        "--expected-coordinate",
        expected.coordinate,
    ]
    expected_residuals = tuple(expected.residuals)
    for obs in expected.observations:
        cmd.extend(["--expected-observation", obs])
    for res in expected_residuals:
        cmd.extend(["--expected-residual", res])
    if input_file is not None:
        cmd.extend(["--input-file", str(input_file)])

    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"Rust verifier rejected {cert_path} (exit {proc.returncode}): {detail}")

    out_text = proc.stdout.strip()
    try:
        payload = json.loads(out_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Rust verifier emitted non-JSON stdout: {out_text!r}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Rust verifier JSON stdout must be an object, got {type(payload).__name__}")
    if payload.get("status") != "Checked":
        raise ValueError(f"Rust verifier status is not Checked: {payload!r}")
    if payload.get("sha256") != expected_sha256:
        raise ValueError(
            f"Rust verifier SHA-256 mismatch: {payload.get('sha256')!r} != {expected_sha256!r}"
        )
    if payload.get("rule_revision") != expected.rule_revision:
        raise ValueError(
            f"Rust verifier rule_revision mismatch: {payload.get('rule_revision')!r} != {expected.rule_revision!r}"
        )
    if payload.get("residual_count") != len(expected_residuals):
        raise ValueError(
            f"Rust verifier residual_count mismatch: {payload.get('residual_count')!r} != {len(expected_residuals)}"
        )

    return {
        "verified_by_rust": True,
        "status": "Checked",
        "sha256": payload["sha256"],
        "payload": payload,
    }


def run_neco_morph_solver(
    solver_bin: Path,
    testbed_path: Path,
    out_results: Path,
    out_cert: Path,
    *,
    space_out: Path | None = None,
) -> dict[str, Any]:
    testbed = json.loads(testbed_path.read_text(encoding="utf-8"))
    space_path = (
        space_out
        if space_out is not None
        else out_results.parent / "h3_exploration_space_input.json"
    )
    space_payload = build_exploration_space_payload(
        testbed,
        rule_revision=RULE_MICROWORLD_V1,
        coordinate=DEFAULT_QUOTIENT_COORDINATE,
    )
    space_path.parent.mkdir(parents=True, exist_ok=True)
    space_path.write_text(
        json.dumps(space_payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    cmd = [
        str(solver_bin),
        "--input",
        str(space_path),
        "--out-results",
        str(out_results),
        "--out-certificate",
        str(out_cert),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    if proc.stdout.strip():
        print(proc.stdout.strip(), flush=True)
    return json.loads(out_results.read_text(encoding="utf-8"))


def compare_predictions(
    morph_results: dict[str, Any],
    neural_preds_doc: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact item-by-item response and counterfactual intervention congruence."""
    split_agreement: dict[str, Any] = {}
    total_items = 0
    total_agree = 0
    total_both_correct = 0

    for split_name, m_rows in morph_results["predictions"].items():
        n_rows = neural_preds_doc["predictions"][split_name]
        n_by_id = {r["id"]: r for r in n_rows}
        agree = 0
        both_ok = 0
        for mr in m_rows:
            nr = n_by_id[mr["id"]]
            if mr["pred"] == nr["pred"]:
                agree += 1
            if mr["correct"] and nr["correct"]:
                both_ok += 1
        n = len(m_rows)
        total_items += n
        total_agree += agree
        total_both_correct += both_ok
        split_agreement[split_name] = {
            "n": n,
            "agreement_rate": round(agree / max(n, 1), 4),
            "both_correct_rate": round(both_ok / max(n, 1), 4),
        }

    m_cf = {r["id"]: r for r in morph_results["counterfactual_predictions"]}
    cf_by_kind: dict[str, list[int]] = {}
    cf_both_ok_by_kind: dict[str, list[int]] = {}
    for nr in neural_preds_doc["counterfactual_predictions"]:
        mr = m_cf[nr["id"]]
        k = nr["intervention"]
        cf_by_kind.setdefault(k, []).append(int(mr["pred"] == nr["pred"]))
        cf_both_ok_by_kind.setdefault(k, []).append(int(mr["ok"] and nr["ok"]))

    cf_agreement = {
        k: {
            "n": len(vals),
            "agreement_rate": round(sum(vals) / max(len(vals), 1), 4),
            "both_correct_rate": round(sum(cf_both_ok_by_kind[k]) / max(len(vals), 1), 4),
        }
        for k, vals in cf_by_kind.items()
    }

    return {
        "arm": neural_preds_doc["arm"],
        "seed": neural_preds_doc["seed"],
        "overall_response_agreement": round(total_agree / max(total_items, 1), 4),
        "overall_both_correct": round(total_both_correct / max(total_items, 1), 4),
        "by_split": split_agreement,
        "counterfactual_agreement": cf_agreement,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run H3 solver and H4 cross-pathway verification")
    parser.add_argument("--solver-bin", type=Path, required=True)
    parser.add_argument(
        "--testbed",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json",
    )
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=REPO_ROOT / "repro" / "summaries" / "microworld-equivalence",
    )
    args = parser.parse_args()

    sdir = args.summary_dir
    sdir.mkdir(parents=True, exist_ok=True)
    morph_space_path = sdir / "h3_exploration_space_input.json"
    morph_res_path = sdir / "h3_neco_morph_results.json"
    morph_cert_path = sdir / "h3_neco_morph_certificate.json"

    testbed = json.loads(args.testbed.read_text(encoding="utf-8"))
    testbed_file_sha = sha256_file(args.testbed)
    recomputed_eval_sha = compute_testbed_eval_sha256(testbed)

    morph_res = run_neco_morph_solver(
        args.solver_bin,
        args.testbed,
        morph_res_path,
        morph_cert_path,
        space_out=morph_space_path,
    )
    space_input_sha = sha256_file(morph_space_path)
    reported_input_sha = morph_res.get("input_sha256")
    if reported_input_sha is not None and reported_input_sha != space_input_sha:
        raise ValueError(
            f"Solver input_sha256 mismatch: solver={reported_input_sha!r} != space={space_input_sha!r}"
        )
    bound_source_rev = f"{testbed['source_revision']}:sha256:{space_input_sha}"

    expected_morph = Expected(
        rule_revision=RULE_MICROWORLD_V1,
        source=SourceRef(identity=testbed["source_identity"], revision=bound_source_rev),
        coordinate=DEFAULT_QUOTIENT_COORDINATE,
        observations=tuple(morph_res["discovered_features"]),
        residuals=ResidualSet(tuple(canonical_residuals(morph_res.get("residuals", [])))),
    )
    parity = verify_rust_certificate_in_python(
        morph_cert_path,
        expected_morph,
        morph_res["certificate_sha256"],
    )

    comparisons: dict[str, Any] = {}
    for arm in ("lm_only", "probe_aux", "causal_loc"):
        pred_file = sdir / f"h2_{arm}_predictions.json"
        if pred_file.exists():
            neural_doc = json.loads(pred_file.read_text(encoding="utf-8"))
            comparisons[arm] = compare_predictions(morph_res, neural_doc)

    residuals: list[str] = list(morph_res.get("residuals", []))
    if "causal_loc" in comparisons:
        if comparisons["causal_loc"]["overall_response_agreement"] < 0.90:
            residuals.append("h4_response_agreement_below_0.90")
        for k in ("do_relation", "do_operator", "do_complement"):
            if comparisons["causal_loc"]["counterfactual_agreement"][k]["agreement_rate"] < 0.85:
                residuals.append(f"h4_cf_agreement_below_0.85:{k}")

    h4_observations = [
        "pathway_explicit=neco-morph-search",
        "pathway_continuous=mpm-microworld",
        "certificate_parity=rust_python_byte_identical",
    ]
    h4_cert_path = sdir / "h4_cross_pathway_certificate.json"
    _, h4_sha = emit_neco_quotient_certificate(
        rule_revision=RULE_MICROWORLD_V1,
        source_identity=testbed["source_identity"],
        source_revision=bound_source_rev,
        coordinate="h4-cross-pathway-equivalence",
        observations=h4_observations,
        evidence={
            "comparisons": comparisons,
            "eval_sha256": recomputed_eval_sha,
            "input_sha256": space_input_sha,
            "space_input_sha256": space_input_sha,
            "testbed_file_sha256": testbed_file_sha,
            "neco_morph_certificate_sha256": parity["sha256"],
            "neco_morph_costs": morph_res["costs"],
            "neco_morph_decoys_selected": morph_res["decoys_selected"],
            "neco_morph_discovered_features": morph_res["discovered_features"],
            "neco_morph_split_metrics": morph_res["split_metrics"],
        },
        residuals=residuals,
        out_path=h4_cert_path,
    )

    expected_h4 = Expected(
        rule_revision=RULE_MICROWORLD_V1,
        source=SourceRef(identity=testbed["source_identity"], revision=bound_source_rev),
        coordinate="h4-cross-pathway-equivalence",
        observations=tuple(h4_observations),
        residuals=ResidualSet(tuple(canonical_residuals(residuals))),
    )
    rust_verified: dict[str, Any] = {
        "h4_cross_pathway_certificate.json": verify_python_certificate_in_rust(
            args.solver_bin,
            h4_cert_path,
            expected_h4,
            h4_sha,
            input_file=morph_space_path,
        )
    }

    h2_summary_path = sdir / "h2_localization_ablation.json"
    if h2_summary_path.exists():
        h2_summary = json.loads(h2_summary_path.read_text(encoding="utf-8"))
        n_seeds = len(h2_summary.get("seeds", []))
        for arm in ("lm_only", "probe_aux", "causal_loc"):
            p = sdir / f"h2_{arm}_certificate.json"
            arm_info = h2_summary.get("arms", {}).get(arm)
            if p.exists() and arm_info is not None:
                expected_h2 = Expected(
                    rule_revision=RULE_MICROWORLD_V1,
                    source=SourceRef(
                        identity=testbed["source_identity"],
                        revision=testbed["source_revision"],
                    ),
                    coordinate=f"mpm-neural-{arm}",
                    observations=(f"arm={arm}", f"n_seeds={n_seeds}", f"split_layer={SPLIT_LAYER}"),
                    residuals=ResidualSet(tuple(canonical_residuals(arm_info.get("residuals", [])))),
                )
                rust_verified[p.name] = verify_python_certificate_in_rust(
                    args.solver_bin,
                    p,
                    expected_h2,
                    arm_info["certificate_sha256"],
                )

    report = {
        "certificate_parity_rust_python": parity["byte_identical"],
        "certificate_parity_python_to_rust": all(v["verified_by_rust"] for v in rust_verified.values()),
        "python_certificates_verified_by_rust": {k: v["sha256"] for k, v in rust_verified.items()},
        "neco_morph_certificate_sha256": parity["sha256"],
        "neco_morph_stop_reason": morph_res["stop_reason"],
        "neco_morph_discovered_features": morph_res["discovered_features"],
        "neco_morph_decoys_selected": morph_res["decoys_selected"],
        "neco_morph_costs": morph_res["costs"],
        "neco_morph_split_metrics": morph_res["split_metrics"],
        "h4_comparisons": comparisons,
        "h4_certificate_sha256": h4_sha,
        "space_input_sha256": space_input_sha,
        "testbed_file_sha256": testbed_file_sha,
        "residuals": canonical_residuals(residuals),
    }
    (sdir / "h4_cross_pathway_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"[H4] Rust->Python canonical byte parity: {parity['byte_identical']} ({parity['sha256'][:16]}...)")
    print(f"[H4] Python->Rust neco-quotient-certificate verified: {list(rust_verified.keys())}")
    print(f"[H3] neco-morph stop={morph_res['stop_reason']} decoys={morph_res['decoys_selected']}")
    for sn, sm in morph_res["split_metrics"].items():
        print(f"  [H3 {sn}] {sm}")
    for arm, cmp in comparisons.items():
        print(
            f"  [H4 vs {arm}] resp_agree={cmp['overall_response_agreement']:.4f} "
            f"cf_rel={cmp['counterfactual_agreement']['do_relation']['agreement_rate']:.4f} "
            f"cf_op={cmp['counterfactual_agreement']['do_operator']['agreement_rate']:.4f} "
            f"cf_perp={cmp['counterfactual_agreement']['do_complement']['agreement_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
