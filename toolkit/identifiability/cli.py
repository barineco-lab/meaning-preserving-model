"""Command-line entry point for pre-training identifiability checking, ledger evaluation, and certificate verification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .certificate import (
    Checked,
    Mismatch,
    canonical_json_bytes,
    decode_certificate_bytes,
    format_mismatch,
    sha256_file,
    to_json_value,
    write_certificate_file,
)
from .ledger import evaluate_multi_seed, match_single_run
from .precheck import (
    STATUS_CONFIRMED,
    STATUS_FAILED,
    check_rule_identifiability,
    verify_precheck_certificate,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _emit(payload: dict[str, Any], output: Path | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def _run_precheck(args: argparse.Namespace) -> int:
    pred_rows = _read_jsonl(args.predictions)
    if not pred_rows:
        res = {
            "status": STATUS_FAILED,
            "reason": f"Empty or missing predictions file: {args.predictions}",
            "residuals": ["failed:empty_predictions"],
        }
        _emit(res, args.output)
        return 1

    data_rows: list[dict[str, Any]] | None = None
    if args.data is not None:
        data_rows = _read_jsonl(args.data)
        if not data_rows:
            res = {
                "status": STATUS_FAILED,
                "reason": f"Empty or missing data file: {args.data}",
                "residuals": ["failed:empty_data"],
            }
            _emit(res, args.output)
            return 1

    if args.suite:
        if data_rows is not None:
            data_rows = [r for r in data_rows if r.get("suite") == args.suite]
            allowed_ids = {r["id"] for r in data_rows}
            pred_rows = [r for r in pred_rows if r.get("id") in allowed_ids]
        else:
            pred_rows = [r for r in pred_rows if r.get("suite") == args.suite]
        if not pred_rows:
            res = {
                "status": STATUS_FAILED,
                "reason": f"No prediction rows matched suite={args.suite!r}",
                "residuals": ["failed:empty_predictions"],
            }
            _emit(res, args.output)
            return 1

    first_preds = pred_rows[0].get("predictions", pred_rows[0])
    if not isinstance(first_preds, dict) or not first_preds:
        res = {
            "status": STATUS_FAILED,
            "reason": "First prediction row has no candidate mapping",
            "residuals": ["failed:invalid_predictions"],
        }
        _emit(res, args.output)
        return 1

    candidates = list(first_preds.keys())
    data_sha = sha256_file(args.data) if args.data is not None and args.data.is_file() else None
    preds_sha = sha256_file(args.predictions)
    res = check_rule_identifiability(
        pred_rows,
        candidates=candidates,
        semantic_candidate=args.semantic,
        mode=args.mode,
        min_diff=args.min_diff,
        excluded_from_gate=set(args.exclude),
        source_id=args.source_id or args.predictions.stem,
        source_rev=args.source_rev,
        coordinate=args.coordinate,
        data_sha256=data_sha,
        predictions_sha256=preds_sha,
        data_rows=data_rows,
        label_spec=args.label_spec,
    )
    if args.cert_out is not None and "certificate" in res:
        cert, _ = decode_certificate_bytes(canonical_json_bytes(to_json_value(res["certificate"])))
        write_certificate_file(cert, args.cert_out)
    _emit(res, args.output)
    return 0 if res["status"] == STATUS_CONFIRMED else 1


def _run_ledger(args: argparse.Namespace) -> int:
    pred_rows = _read_jsonl(args.predictions)
    if not pred_rows:
        res = {
            "status": STATUS_FAILED,
            "reason": f"Empty or missing predictions file: {args.predictions}",
            "residuals": ["failed:empty_predictions"],
        }
        _emit(res, args.output)
        return 1

    first_preds = pred_rows[0].get("predictions", pred_rows[0])
    if not isinstance(first_preds, dict) or not first_preds:
        res = {
            "status": STATUS_FAILED,
            "reason": "First prediction row has no candidate mapping",
            "residuals": ["failed:invalid_predictions"],
        }
        _emit(res, args.output)
        return 1

    candidates = list(first_preds.keys())
    pred_map: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(pred_rows):
        rid = r.get("id")
        if not isinstance(rid, str) or not rid or not isinstance(r.get("predictions"), dict):
            res = {
                "status": STATUS_FAILED,
                "reason": f"Prediction row {idx} missing valid id or predictions mapping",
                "residuals": ["failed:invalid_predictions"],
            }
            _emit(res, args.output)
            return 1
        if rid in pred_map:
            res = {
                "status": STATUS_FAILED,
                "reason": f"Duplicate item ID in predictions file: {rid!r}",
                "residuals": ["failed:duplicate_prediction_ids"],
            }
            _emit(res, args.output)
            return 1
        pred_map[rid] = r["predictions"]

    expected_item_ids = list(pred_map.keys())
    seed_res: dict[str, dict[str, Any]] = {}
    run_sha256s: dict[str, str] = {}
    for rp in args.runs:
        run_id = rp.stem
        if run_id in seed_res:
            res = {
                "status": STATUS_FAILED,
                "reason": f"Duplicate run identifier {run_id!r} from {rp}",
                "residuals": ["failed:duplicate_run_id"],
            }
            _emit(res, args.output)
            return 1
        jrows = _read_jsonl(rp)
        if not jrows:
            seed_res[run_id] = {
                "status": STATUS_FAILED,
                "reason": f"Empty or missing run file: {rp}",
                "residuals": ["failed:empty_rows"],
            }
            continue
        run_sha = sha256_file(rp)
        run_sha256s[run_id] = run_sha
        missing = [r.get("id") for r in jrows if r.get("id") not in pred_map]
        if missing:
            seed_res[run_id] = {
                "status": STATUS_FAILED,
                "reason": f"Unknown item IDs in {rp}: {missing[:5]}",
                "residuals": ["failed:unknown_item_ids"],
            }
            continue
        merged = [{"id": r["id"], "answer": r.get("answer"), "predictions": pred_map[r["id"]]} for r in jrows]
        invalid_lh = [
            r.get("limit_hit")
            for r in jrows
            if "limit_hit" in r and r["limit_hit"] is not None and not isinstance(r["limit_hit"], bool)
        ]
        if invalid_lh:
            seed_res[run_id] = {
                "status": STATUS_FAILED,
                "reason": f"Non-boolean limit_hit value in {rp}: {invalid_lh[:5]}",
                "residuals": ["failed:invalid_limit_hit"],
            }
            continue
        if all("limit_hit" in r and isinstance(r["limit_hit"], bool) for r in jrows):
            lh: int | None = sum(int(r["limit_hit"]) for r in jrows)
        else:
            lh = None
        seed_res[run_id] = match_single_run(
            merged,
            candidates=candidates,
            semantic_candidate=args.semantic,
            limit_hits=lh,
            excluded_from_tournament=set(args.exclude),
            expected_item_ids=expected_item_ids,
            run_sha256=run_sha,
        )

    res = evaluate_multi_seed(
        seed_res,
        semantic_candidate=args.semantic,
        source_id=args.source_id or args.predictions.stem,
        source_rev=args.source_rev,
        coordinate=args.coordinate,
        predictions_sha256=sha256_file(args.predictions),
        run_sha256s=run_sha256s,
    )
    if args.cert_out is not None and "certificate" in res:
        cert, _ = decode_certificate_bytes(canonical_json_bytes(to_json_value(res["certificate"])))
        write_certificate_file(cert, args.cert_out)
    _emit(res, args.output)
    return 0 if res["status"] == STATUS_CONFIRMED else 1


def _run_verify(args: argparse.Namespace) -> int:
    try:
        admission, cert_sha256, recomputed = verify_precheck_certificate(
            args.cert,
            args.predictions,
            data_path=args.data,
            semantic_candidate=args.semantic,
            mode=args.mode,
            min_diff=args.min_diff,
            excluded_from_gate=set(args.exclude),
            source_id=args.source_id,
            source_rev=args.source_rev,
            coordinate=args.coordinate,
            gate=args.gate,
            suite_filter=args.suite,
            label_spec=args.label_spec,
        )
    except Exception as exc:
        _emit({"status": "Error", "error": str(exc)}, args.output)
        return 1

    if isinstance(admission, Mismatch):
        _emit(
            {
                "status": "Mismatch",
                "sha256": cert_sha256,
                "detail": format_mismatch(admission),
            },
            args.output,
        )
        return 1

    if not isinstance(admission, Checked):
        _emit({"status": "Error", "error": f"Unexpected admission type: {type(admission).__name__}"}, args.output)
        return 1
    gate_status = recomputed["status"]
    residuals = list(admission.certificate.residuals.values)
    confirmed_ok = gate_status == STATUS_CONFIRMED and not residuals
    if not args.allow_residual and not confirmed_ok:
        _emit(
            {
                "status": "Checked",
                "gate_status": gate_status,
                "admitted": True,
                "confirmed": False,
                "sha256": cert_sha256,
                "residuals": residuals,
            },
            args.output,
        )
        return 1

    _emit(
        {
            "status": "Checked",
            "gate_status": gate_status,
            "admitted": True,
            "confirmed": confirmed_ok,
            "sha256": cert_sha256,
            "residuals": residuals,
        },
        args.output,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-training identifiability, residual ledger, and verification CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("precheck", help="Run pre-run rule identifiability gate on predictions JSONL")
    p_pre.add_argument("--predictions", type=Path, required=True)
    p_pre.add_argument("--data", type=Path)
    p_pre.add_argument("--mode", choices=("train", "eval"), default="eval")
    p_pre.add_argument("--semantic", default="C_sem")
    p_pre.add_argument("--min-diff", type=int, default=64)
    p_pre.add_argument("--exclude", nargs="*", default=[])
    p_pre.add_argument("--source-id")
    p_pre.add_argument("--source-rev", default="v2")
    p_pre.add_argument("--coordinate", default="all")
    p_pre.add_argument("--suite", "--suite-filter", dest="suite")
    p_pre.add_argument("--label-spec")
    p_pre.add_argument("--cert-out", type=Path)
    p_pre.add_argument("--output", type=Path)

    p_led = sub.add_parser("ledger", help="Evaluate single or multi-seed judged outputs against predictions")
    p_led.add_argument("--predictions", type=Path, required=True)
    p_led.add_argument("--runs", type=Path, nargs="+", required=True, help="JSONL files with {id, answer} records")
    p_led.add_argument("--semantic", default="C_sem")
    p_led.add_argument("--exclude", nargs="*", default=[])
    p_led.add_argument("--source-id")
    p_led.add_argument("--source-rev", default="v2")
    p_led.add_argument("--coordinate", default="all")
    p_led.add_argument("--cert-out", type=Path)
    p_led.add_argument("--output", type=Path)

    p_ver = sub.add_parser("verify", help="Verify a canonical certificate against real prediction/data files")
    p_ver.add_argument("--cert", "--certificate", dest="cert", type=Path, required=True)
    p_ver.add_argument("--gate")
    p_ver.add_argument("--predictions", type=Path, required=True)
    p_ver.add_argument("--data", type=Path)
    p_ver.add_argument("--mode", choices=("train", "eval"), required=True)
    p_ver.add_argument("--semantic", default="C_sem")
    p_ver.add_argument("--min-diff", type=int, default=64)
    p_ver.add_argument("--exclude", nargs="*", default=[])
    p_ver.add_argument("--source-id", required=True)
    p_ver.add_argument("--source-rev", default="v2")
    p_ver.add_argument("--coordinate", default="all")
    p_ver.add_argument("--suite", "--suite-filter", dest="suite")
    p_ver.add_argument("--label-spec")
    p_ver.add_argument("--allow-residual", action="store_true")
    p_ver.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "precheck":
        return _run_precheck(args)
    if args.cmd == "ledger":
        return _run_ledger(args)
    return _run_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
