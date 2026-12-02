"""Cross-pathway H3/H4 verifier connecting MPM neural localization with barineco-lab/neco-morph.

Invokes `microworld-quotient-solver` (from `barineco-lab/neco-morph`) on the exact shared
microworld testbed, verifies byte-for-byte cross-language SHA-256 certificate parity between
Python (`toolkit.identifiability.certificate`) and Rust (`neco-quotient-encoding`), and
computes exact item-by-item response and counterfactual intervention congruence across pathways.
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

from toolkit.identifiability import canonical_json_bytes, sha256_canonical  # noqa: E402
from .experiment import emit_neco_quotient_certificate  # noqa: E402


def verify_rust_certificate_in_python(cert_path: Path, expected_sha256: str) -> dict[str, Any]:
    """Verify Rust-emitted canonical CertificateWire bytes directly using Python canonicalizer."""
    raw = cert_path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    parsed = json.loads(raw.decode("utf-8"))
    py_bytes = canonical_json_bytes(parsed)
    py_sha = sha256_canonical(parsed)
    assert raw == py_bytes, "Rust canonical JSON bytes differ from Python canonical JSON bytes"
    assert raw_sha == py_sha == expected_sha256, (
        f"Cross-language SHA-256 mismatch: raw={raw_sha} py={py_sha} rust={expected_sha256}"
    )
    return {"byte_identical": True, "sha256": raw_sha, "parsed": parsed}


def verify_python_certificate_in_rust(solver_bin: Path, cert_path: Path, expected_sha256: str) -> dict[str, Any]:
    """Verify Python-emitted canonical CertificateWire directly via Rust neco-quotient-encoding."""
    cmd = [str(solver_bin), "--verify-certificate", str(cert_path)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    out = proc.stdout.strip()
    assert f"sha256={expected_sha256}" in out, f"Rust verifier SHA-256 mismatch: {out} vs {expected_sha256}"
    return {"verified_by_rust": True, "sha256": expected_sha256, "stdout": out}


def run_neco_morph_solver(
    solver_bin: Path,
    testbed_path: Path,
    out_results: Path,
    out_cert: Path,
) -> dict[str, Any]:
    cmd = [
        str(solver_bin),
        "--input",
        str(testbed_path),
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

    # Counterfactual intervention congruence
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
    morph_res_path = sdir / "h3_neco_morph_results.json"
    morph_cert_path = sdir / "h3_neco_morph_certificate.json"

    morph_res = run_neco_morph_solver(args.solver_bin, args.testbed, morph_res_path, morph_cert_path)
    parity = verify_rust_certificate_in_python(morph_cert_path, morph_res["certificate_sha256"])

    comparisons: dict[str, Any] = {}
    for arm in ("lm_only", "probe_aux", "causal_loc"):
        pred_file = sdir / f"h2_{arm}_predictions.json"
        if pred_file.exists():
            neural_doc = json.loads(pred_file.read_text(encoding="utf-8"))
            comparisons[arm] = compare_predictions(morph_res, neural_doc)

    testbed = json.loads(args.testbed.read_text(encoding="utf-8"))
    residuals: list[str] = list(morph_res.get("residuals", []))
    if "causal_loc" in comparisons:
        if comparisons["causal_loc"]["overall_response_agreement"] < 0.90:
            residuals.append("h4_response_agreement_below_0.90")
        for k in ("do_relation", "do_operator", "do_complement"):
            if comparisons["causal_loc"]["counterfactual_agreement"][k]["agreement_rate"] < 0.85:
                residuals.append(f"h4_cf_agreement_below_0.85:{k}")

    h4_cert_path = sdir / "h4_cross_pathway_certificate.json"
    _, h4_sha = emit_neco_quotient_certificate(
        rule_revision="microworld-equivalence-v1",
        source_identity=testbed["source_identity"],
        source_revision=testbed["source_revision"],
        coordinate="h4-cross-pathway-equivalence",
        observations=[
            "pathway_explicit=neco-morph-search",
            "pathway_continuous=mpm-microworld",
            "certificate_parity=rust_python_byte_identical",
        ],
        evidence={
            "comparisons": comparisons,
            "eval_sha256": testbed["eval_sha256"],
            "neco_morph_certificate_sha256": parity["sha256"],
            "neco_morph_costs": morph_res["costs"],
            "neco_morph_decoys_selected": morph_res["decoys_selected"],
            "neco_morph_discovered_features": morph_res["discovered_features"],
            "neco_morph_split_metrics": morph_res["split_metrics"],
        },
        residuals=residuals,
        out_path=h4_cert_path,
    )

    rust_verified: dict[str, Any] = {
        "h4_cross_pathway_certificate.json": verify_python_certificate_in_rust(
            args.solver_bin, h4_cert_path, h4_sha
        )
    }
    for fname in (
        "h1_word_certificate.json",
        "h2_lm_only_certificate.json",
        "h2_probe_aux_certificate.json",
        "h2_causal_loc_certificate.json",
    ):
        p = sdir / fname
        if p.exists():
            expected_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            rust_verified[fname] = verify_python_certificate_in_rust(
                args.solver_bin, p, expected_sha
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
        "residuals": sorted(set(residuals)),
    }
    (sdir / "h4_cross_pathway_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"[H4] Rust->Python canonical byte parity: {parity['byte_identical']} ({parity['sha256'][:16]}...)")
    print(f"[H4] Python->Rust neco-quotient-encoding verified: {list(rust_verified.keys())}")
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
