"""Command-line entry point for pre-training identifiability checking and residual ledger generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ledger import evaluate_multi_seed, match_single_run
from .precheck import check_rule_identifiability


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-training identifiability & residual ledger CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("precheck", help="Run pre-run rule identifiability gate on predictions JSONL")
    p_pre.add_argument("--predictions", type=Path, required=True)
    p_pre.add_argument("--mode", choices=("train", "eval"), default="eval")
    p_pre.add_argument("--semantic", default="C_sem")
    p_pre.add_argument("--min-diff", type=int, default=64)
    p_pre.add_argument("--exclude", nargs="*", default=[])
    p_pre.add_argument("--output", type=Path)

    p_led = sub.add_parser("ledger", help="Evaluate single or multi-seed judged outputs against predictions")
    p_led.add_argument("--predictions", type=Path, required=True)
    p_led.add_argument("--runs", type=Path, nargs="+", required=True, help="JSONL files with {id, answer} records")
    p_led.add_argument("--semantic", default="C_sem")
    p_led.add_argument("--exclude", nargs="*", default=[])
    p_led.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    pred_rows = _read_jsonl(args.predictions)
    first_preds = pred_rows[0].get("predictions", pred_rows[0])
    candidates = list(first_preds.keys())

    if args.cmd == "precheck":
        res = check_rule_identifiability(
            pred_rows,
            candidates=candidates,
            semantic_candidate=args.semantic,
            mode=args.mode,
            min_diff=args.min_diff,
            excluded_from_gate=set(args.exclude),
            source_id=args.predictions.name,
        )
    else:
        pred_map = {r["id"]: r["predictions"] for r in pred_rows}
        seed_res = {}
        for rp in args.runs:
            jrows = _read_jsonl(rp)
            merged = [{"id": r["id"], "answer": r.get("answer"), "predictions": pred_map[r["id"]]} for r in jrows]
            lh = sum(bool(r.get("limit_hit")) for r in jrows) if any("limit_hit" in r for r in jrows) else None
            seed_res[rp.stem] = match_single_run(
                merged,
                candidates=candidates,
                semantic_candidate=args.semantic,
                limit_hits=lh,
                excluded_from_tournament=set(args.exclude),
            )
        res = evaluate_multi_seed(seed_res, semantic_candidate=args.semantic, source_id=args.predictions.name)

    text = json.dumps(res, ensure_ascii=False, indent=1) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text)
    return 0 if res["status"] != "失敗" else 1


if __name__ == "__main__":
    raise SystemExit(main())
