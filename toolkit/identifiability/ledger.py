"""Non-scalar residual ledger: per-item candidate matching, multi-seed consensus, and certificates."""
from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .certificate import (
    Certificate,
    CrossLanguage,
    Ok,
    ProjectionDigest,
    RULE_LEDGER_V2,
    ResidualSet,
    SourceRef,
    bind_source_revision,
    canonical_residuals,
    decode_canonical,
    encode_certificate_bytes,
    from_json_value,
    sha256_canonical,
    sha256_file,
    stringify_evidence,
    to_json_value,
)
from .precheck import STATUS_CONFIRMED, STATUS_FAILED, STATUS_RESIDUAL, STATUS_STOPPED


def _has_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return any(_has_nonfinite(v) for v in value)
    if isinstance(value, Mapping):
        return any(_has_nonfinite(v) for v in value.values())
    return False


def _binomial_two_sided_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def tally_pair(rows: Sequence[Mapping[str, Any]], a: str, b: str) -> dict[str, Any]:
    differ = 0
    a_hits = 0
    b_hits = 0
    neither = 0
    for row in rows:
        preds = row["predictions"]
        pa, pb = preds.get(a), preds.get(b)
        if pa is None or pb is None or pa == pb:
            continue
        differ += 1
        ans = row.get("answer")
        if ans == pa:
            a_hits += 1
        elif ans == pb:
            b_hits += 1
        else:
            neither += 1
    decided = a_hits + b_hits
    p_val = _binomial_two_sided_p(a_hits, decided) if decided > 0 else 1.0
    return {
        "differ": differ,
        a: a_hits,
        b: b_hits,
        "neither": neither,
        "sign_test_p": round(p_val, 6),
    }


def beats(count: Mapping[str, Any], a: str, b: str, ratio: float = 4.0, min_share: float = 0.5) -> bool:
    differ = count["differ"]
    if differ <= 0:
        return False
    return count[a] >= ratio * count[b] and count[a] >= min_share * differ


def _failed_ledger(reason: str, code: str) -> dict[str, Any]:
    return {
        "status": STATUS_FAILED,
        "epistemic_update": "Failed",
        "reason": reason,
        "residuals": [f"failed:{code}"],
    }


def match_single_run(
    rows: Sequence[Mapping[str, Any]],
    candidates: Sequence[str],
    semantic_candidate: str = "C_sem",
    ratio: float = 4.0,
    min_share: float = 0.5,
    limit_hits: int | None = None,
    excluded_from_tournament: set[str] | None = None,
    expected_item_ids: Sequence[str] | set[str] | None = None,
    run_sha256: str | None = None,
) -> dict[str, Any]:
    """Match a single run's answers against candidates strictly following 失敗 > 停止 > 残余 > 確定."""
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio)
        or ratio <= 0
    ):
        return _failed_ledger(f"Invalid ratio: {ratio!r}", "invalid_ratio")
    if (
        isinstance(min_share, bool)
        or not isinstance(min_share, (int, float))
        or not math.isfinite(min_share)
        or not (0 < min_share <= 1)
    ):
        return _failed_ledger(f"Invalid min_share: {min_share!r}", "invalid_min_share")
    if limit_hits is not None and (isinstance(limit_hits, bool) or not isinstance(limit_hits, int) or limit_hits < 0):
        return _failed_ledger(f"Invalid limit_hits: {limit_hits!r}", "invalid_limit_hits")

    all_cands = list(candidates)
    if not all_cands:
        return _failed_ledger("Empty candidates", "empty_candidates")
    if len(set(all_cands)) != len(all_cands):
        return _failed_ledger("Duplicate candidate names", "duplicate_candidates")
    if semantic_candidate not in all_cands:
        return _failed_ledger(
            f"Semantic candidate {semantic_candidate!r} not in candidates", "missing_semantic_candidate"
        )

    excluded = set(excluded_from_tournament or ())
    unknown_excluded = sorted(excluded - set(all_cands))
    if unknown_excluded:
        return _failed_ledger(f"Unknown excluded candidates: {unknown_excluded}", "unknown_excluded_candidate")
    if semantic_candidate in excluded:
        return _failed_ledger(
            f"Semantic candidate {semantic_candidate!r} cannot be excluded", "excluded_semantic_candidate"
        )

    cand_list = [c for c in all_cands if c not in excluded]
    if len(cand_list) < 2:
        return _failed_ledger("No active competitor candidates remain after exclusions", "no_active_competitors")
    if not rows:
        return _failed_ledger("Empty rows", "empty_rows")

    row_ids: list[str] = []
    for idx, r in enumerate(rows):
        if not isinstance(r, Mapping) or not isinstance(r.get("predictions"), Mapping):
            return _failed_ledger(f"Row {idx} missing predictions mapping", "invalid_row")
        rid = r.get("id")
        if not isinstance(rid, str) or not rid:
            return _failed_ledger(f"Row {idx} missing non-empty string id", "invalid_item_id")
        row_ids.append(rid)
        if _has_nonfinite(r.get("answer")) or _has_nonfinite(r["predictions"]):
            return _failed_ledger(f"Non-finite value in row {idx}", "nonfinite_value")

    if len(set(row_ids)) != len(row_ids):
        seen_ids: set[str] = set()
        dups: list[str] = []
        for rid in row_ids:
            if rid in seen_ids and rid not in dups:
                dups.append(rid)
            seen_ids.add(rid)
        return _failed_ledger(f"Duplicate item IDs: {dups[:5]}", "duplicate_item_ids")

    row_id_set = set(row_ids)
    if expected_item_ids is not None:
        exp_list = list(expected_item_ids)
        if len(set(exp_list)) != len(exp_list):
            return _failed_ledger("Duplicate IDs in expected_item_ids", "duplicate_expected_item_ids")
        exp_set = set(exp_list)
        missing_ids = sorted(exp_set - row_id_set)
        if missing_ids:
            return _failed_ledger(
                f"Missing {len(missing_ids)} expected item IDs: {missing_ids[:5]}",
                "missing_item_ids",
            )
        extra_ids = sorted(row_id_set - exp_set)
        if extra_ids:
            return _failed_ledger(
                f"Unexpected {len(extra_ids)} extra item IDs: {extra_ids[:5]}",
                "extra_item_ids",
            )

    item_ids_sha256 = sha256_canonical(sorted(row_ids))

    pairs: dict[str, dict[str, Any]] = {}
    losers: set[str] = set()
    for a, b in itertools.combinations(cand_list, 2):
        c = tally_pair(rows, a, b)
        ab = beats(c, a, b, ratio=ratio, min_share=min_share)
        ba = beats(c, b, a, ratio=ratio, min_share=min_share)
        pairs[f"{a}|{b}"] = {**c, "a_beats_b": ab, "b_beats_a": ba}
        if ab:
            losers.add(b)
        if ba:
            losers.add(a)

    remaining = [c for c in cand_list if c not in losers]
    unresolved = sum(r.get("answer") is None for r in rows)
    exact_matches = {c: 0 for c in cand_list}
    defined_counts = {c: 0 for c in cand_list}
    no_candidate_match = 0

    for r in rows:
        ans = r.get("answer")
        preds = r["predictions"]
        hit_any = False
        for c in cand_list:
            pv = preds.get(c)
            if pv is not None:
                defined_counts[c] += 1
                if ans is not None and ans == pv:
                    exact_matches[c] += 1
                    hit_any = True
        if not hit_any:
            no_candidate_match += 1

    residuals: list[str] = []
    if remaining != [semantic_candidate]:
        if semantic_candidate in remaining:
            for c in remaining:
                if c != semantic_candidate:
                    residuals.append(f"uneliminated_competitor:{c}")
        else:
            for c in remaining:
                residuals.append(f"non_semantic_survivor:{c}")
            if not remaining:
                residuals.append("no_candidate_survived")

    has_stop = limit_hits is not None and limit_hits > 0
    if has_stop:
        residuals.append(f"truncation_limit_hits:{limit_hits}")
    elif limit_hits is None:
        residuals.append("limit_hits_unmeasured")
    if unresolved > 0:
        residuals.append(f"unresolved_answers:{unresolved}")

    norm_residuals = canonical_residuals(residuals)
    if has_stop:
        status = STATUS_STOPPED
        epistemic_update = "Stopped"
    elif norm_residuals:
        status = STATUS_RESIDUAL
        if semantic_candidate in remaining:
            epistemic_update = "OpenResidual"
        else:
            epistemic_update = "Refuted" if len(remaining) == 1 else "ScopeRestricted"
    else:
        status = STATUS_CONFIRMED
        epistemic_update = "Supported"

    return {
        "status": status,
        "epistemic_update": epistemic_update,
        "n_items": len(rows),
        "item_ids_sha256": item_ids_sha256,
        "run_sha256": run_sha256,
        "unresolved": unresolved,
        "no_candidate_match": no_candidate_match,
        "limit_hits": limit_hits,
        "excluded_from_tournament": sorted(excluded),
        "remaining": remaining,
        "candidate_accuracy": {
            c: round(exact_matches[c] / max(1, defined_counts[c]), 4) for c in cand_list
        },
        "candidate_matches": exact_matches,
        "candidate_defined": defined_counts,
        "pairs": pairs,
        "residuals": norm_residuals,
    }


def evaluate_multi_seed(
    seed_results: Mapping[str, Mapping[str, Any]],
    semantic_candidate: str = "C_sem",
    consensus_min_fraction: float = 0.8,
    source_id: str = "experiment",
    source_rev: str = "v2",
    coordinate: str = "all",
    data_sha256: str | None = None,
    predictions_sha256: str | None = None,
    run_sha256s: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate multiple seeds following necoherence priority (失敗 > 停止 > 残余 > 確定)."""
    if (
        isinstance(consensus_min_fraction, bool)
        or not isinstance(consensus_min_fraction, (int, float))
        or not math.isfinite(consensus_min_fraction)
        or not (0 < consensus_min_fraction <= 1)
    ):
        return _failed_ledger(f"Invalid consensus_min_fraction: {consensus_min_fraction!r}", "invalid_consensus_fraction")
    if not seed_results:
        return _failed_ledger("Empty seed_results", "empty_seed_results")

    item_ids_hashes: dict[str, str | None] = {}
    n_items_by_seed: dict[str, int | None] = {}
    for s, r in sorted(seed_results.items()):
        if not isinstance(r, Mapping):
            return _failed_ledger(f"Seed {s!r} result is not a mapping", "invalid_seed_result")
        if r.get("status") == STATUS_FAILED:
            return _failed_ledger(f"Seed {s!r} failed: {r.get('reason')}", f"seed_failed:{s}")
        if "remaining" not in r or "candidate_accuracy" not in r:
            return _failed_ledger(f"Seed {s!r} missing required ledger fields", "incomplete_seed_result")
        lh = r.get("limit_hits")
        if lh is not None and (isinstance(lh, bool) or not isinstance(lh, int) or lh < 0):
            return _failed_ledger(f"Seed {s!r} has invalid limit_hits: {lh!r}", "invalid_limit_hits")
        unres = r.get("unresolved", 0)
        if isinstance(unres, bool) or not isinstance(unres, int) or unres < 0:
            return _failed_ledger(f"Seed {s!r} has invalid unresolved: {unres!r}", "invalid_unresolved")
        if _has_nonfinite(r.get("candidate_accuracy")):
            return _failed_ledger(f"Seed {s!r} contains non-finite accuracy", "nonfinite_accuracy")
        item_ids_hashes[s] = r.get("item_ids_sha256")
        n_items_by_seed[s] = r.get("n_items")

    unique_item_hashes = set(item_ids_hashes.values())
    if len(unique_item_hashes) > 1:
        return _failed_ledger(
            f"Item sets differ across seeds: {item_ids_hashes}",
            "seed_item_set_mismatch",
        )
    unique_n_items = set(n_items_by_seed.values())
    if len(unique_n_items) > 1:
        return _failed_ledger(
            f"Item counts differ across seeds: {n_items_by_seed}",
            "seed_item_set_mismatch",
        )
    common_item_ids_sha256 = next(iter(unique_item_hashes)) if unique_item_hashes else None

    resolved_run_sha256s: dict[str, str] = {}
    if run_sha256s is not None:
        for s in sorted(seed_results):
            if s in run_sha256s and run_sha256s[s] is not None:
                resolved_run_sha256s[s] = str(run_sha256s[s])
    else:
        for s, r in sorted(seed_results.items()):
            rsha = r.get("run_sha256")
            if rsha is not None:
                resolved_run_sha256s[s] = str(rsha)

    n_seeds = len(seed_results)
    min_needed = math.ceil(consensus_min_fraction * n_seeds)

    per_seed_status = {s: r.get("status") for s, r in sorted(seed_results.items())}
    per_seed_remaining = {s: list(r["remaining"]) for s, r in sorted(seed_results.items())}
    per_seed_sem_acc = {
        s: r["candidate_accuracy"].get(semantic_candidate) for s, r in sorted(seed_results.items())
    }
    per_seed_limit_hits = {s: r.get("limit_hits") for s, r in sorted(seed_results.items())}
    per_seed_unresolved = {s: int(r.get("unresolved", 0)) for s, r in sorted(seed_results.items())}
    per_seed_excluded = {
        s: sorted(r.get("excluded_from_tournament") or ()) for s, r in sorted(seed_results.items())
    }
    excluded_union = sorted({c for vals in per_seed_excluded.values() for c in vals})

    singleton_counts: dict[str, int] = {}
    for rem in per_seed_remaining.values():
        if len(rem) == 1:
            singleton_counts[rem[0]] = singleton_counts.get(rem[0], 0) + 1

    consensus_winner = None
    for cand, cnt in sorted(singleton_counts.items()):
        if cnt >= min_needed:
            consensus_winner = cand
            break

    residuals: list[str] = []
    has_stopped = False
    for s in sorted(seed_results):
        lh = per_seed_limit_hits[s]
        if (lh is not None and lh > 0) or per_seed_status[s] == STATUS_STOPPED:
            has_stopped = True
            if lh is not None and lh > 0:
                residuals.append(f"seed_limit_hits:{s}={lh}")
            else:
                residuals.append(f"seed_stopped:{s}")
        elif lh is None:
            residuals.append(f"seed_limit_hits_unmeasured:{s}")
        unres = per_seed_unresolved[s]
        if unres > 0:
            residuals.append(f"seed_unresolved:{s}={unres}")
        rem = per_seed_remaining[s]
        if rem != [semantic_candidate]:
            residuals.append(f"seed_not_confirmed:{s}:remaining={'|'.join(rem) or 'none'}")

    if consensus_winner is not None and consensus_winner != semantic_candidate:
        residuals.append(
            f"consensus_non_semantic_winner:{consensus_winner}({singleton_counts[consensus_winner]}/{n_seeds})"
        )
    elif consensus_winner is None:
        union_surv = sorted({c for rem in per_seed_remaining.values() for c in rem})
        for c in union_surv:
            if c != semantic_candidate:
                residuals.append(f"uneliminated_across_seeds:{c}")
        if not any(r.startswith("uneliminated_") for r in residuals):
            residuals.append("no_seed_consensus")

    norm_residuals = canonical_residuals(residuals)
    if has_stopped:
        status = STATUS_STOPPED
        epistemic_update = "Stopped"
    elif norm_residuals:
        status = STATUS_RESIDUAL
        if consensus_winner is not None and consensus_winner != semantic_candidate:
            epistemic_update = "ScopeRestricted"
        else:
            epistemic_update = "OpenResidual"
    else:
        status = STATUS_CONFIRMED
        epistemic_update = "Supported"

    sem_vals = [v for v in per_seed_sem_acc.values() if v is not None]
    summary_stats = (
        {
            "min": round(min(sem_vals), 4),
            "max": round(max(sem_vals), 4),
            "mean": round(sum(sem_vals) / len(sem_vals), 4),
            "n_seeds": n_seeds,
        }
        if sem_vals
        else None
    )

    raw_evidence = {
        "consensus_min_needed": min_needed,
        "consensus_winner": consensus_winner,
        "data_sha256": data_sha256,
        "excluded_from_tournament": excluded_union,
        "item_ids_sha256": common_item_ids_sha256,
        "n_seeds": n_seeds,
        "per_seed_excluded": per_seed_excluded,
        "per_seed_limit_hits": per_seed_limit_hits,
        "per_seed_remaining": per_seed_remaining,
        "per_seed_sem_acc": per_seed_sem_acc,
        "per_seed_status": per_seed_status,
        "per_seed_unresolved": per_seed_unresolved,
        "predictions_sha256": predictions_sha256,
        "run_sha256s": resolved_run_sha256s,
        "status": status,
    }
    evidence_json = to_json_value(stringify_evidence(raw_evidence))
    runs_sha256 = sha256_canonical(resolved_run_sha256s) if resolved_run_sha256s else None
    rows_sha = (
        None
        if (data_sha256 is not None or predictions_sha256 is not None or common_item_ids_sha256 is not None or runs_sha256 is not None)
        else sha256_canonical(evidence_json)
    )
    bound_rev = bind_source_revision(
        source_rev,
        data_sha256=data_sha256,
        predictions_sha256=predictions_sha256,
        item_ids_sha256=common_item_ids_sha256,
        runs_sha256=runs_sha256,
        rows_sha256=rows_sha,
    )
    observations = (
        f"n_seeds={n_seeds}",
        f"semantic={semantic_candidate}",
        f"consensus>={min_needed}",
        f"excluded={','.join(excluded_union)}",
    )
    digests = {
        "multi_seed_ledger": ProjectionDigest(
            digest=sha256_canonical(evidence_json),
            scope=CrossLanguage("sha256"),
        )
    }
    cert = Certificate(
        rule_revision=RULE_LEDGER_V2,
        source=SourceRef(identity=source_id, revision=bound_rev),
        coordinate=coordinate,
        digests=digests,
        residuals=ResidualSet(norm_residuals),
        observations=observations,
        evidence=evidence_json,
    )
    wire_bytes, cert_sha256 = encode_certificate_bytes(cert)
    decoded = decode_canonical(wire_bytes)
    if not isinstance(decoded, Ok):
        raise RuntimeError(f"Canonical roundtrip failed: {decoded.failure}")
    cert_dict = from_json_value(decoded.value)

    return {
        "status": status,
        "epistemic_update": epistemic_update,
        "consensus_winner": consensus_winner,
        "n_seeds": n_seeds,
        "min_needed": min_needed,
        "item_ids_sha256": common_item_ids_sha256,
        "predictions_sha256": predictions_sha256,
        "run_sha256s": resolved_run_sha256s,
        "excluded_from_tournament": excluded_union,
        "sem_acc_distribution": summary_stats,
        "per_seed_status": per_seed_status,
        "per_seed_remaining": per_seed_remaining,
        "per_seed_sem_acc": per_seed_sem_acc,
        "per_seed_limit_hits": per_seed_limit_hits,
        "per_seed_unresolved": per_seed_unresolved,
        "residuals": norm_residuals,
        "certificate": cert_dict,
        "certificate_sha256": cert_sha256,
    }


_LEDGER_STATUSES = {STATUS_CONFIRMED, STATUS_RESIDUAL, STATUS_STOPPED, STATUS_FAILED}


def reclassify_ledger_record(
    record: Mapping[str, Any],
    *,
    semantic_candidate: str = "C_sem",
) -> dict[str, Any]:
    """Derive the current RULE_LEDGER_V2 judgment for a saved single-run ledger record."""
    recorded_status = str(record.get("status", ""))
    remaining = list(record.get("remaining") or [])
    unresolved = int(record.get("unresolved", 0))
    limit_hits = record.get("limit_hits")

    if recorded_status == STATUS_FAILED:
        residuals = canonical_residuals(record.get("residuals") or ["failed:recorded"])
        return {
            "current_status": STATUS_FAILED,
            "current_epistemic_update": "Failed",
            "current_residuals": residuals,
        }

    residuals_list: list[str] = []
    if remaining != [semantic_candidate]:
        if semantic_candidate in remaining:
            for c in remaining:
                if c != semantic_candidate:
                    residuals_list.append(f"uneliminated_competitor:{c}")
        else:
            for c in remaining:
                residuals_list.append(f"non_semantic_survivor:{c}")
            if not remaining:
                residuals_list.append("no_candidate_survived")

    has_stop = isinstance(limit_hits, int) and not isinstance(limit_hits, bool) and limit_hits > 0
    if has_stop:
        residuals_list.append(f"truncation_limit_hits:{limit_hits}")
    elif limit_hits is None:
        residuals_list.append("limit_hits_unmeasured")
    if unresolved > 0:
        residuals_list.append(f"unresolved_answers:{unresolved}")

    norm_residuals = canonical_residuals(residuals_list)
    if has_stop:
        status = STATUS_STOPPED
        epistemic_update = "Stopped"
    elif norm_residuals:
        status = STATUS_RESIDUAL
        if semantic_candidate in remaining:
            epistemic_update = "OpenResidual"
        else:
            epistemic_update = "Refuted" if len(remaining) == 1 else "ScopeRestricted"
    else:
        status = STATUS_CONFIRMED
        epistemic_update = "Supported"

    return {
        "current_status": status,
        "current_epistemic_update": epistemic_update,
        "current_residuals": norm_residuals,
    }


def build_current_rule_judgments(
    summaries_dir: Path,
    *,
    exclude_files: set[str] | None = None,
    semantic_candidate: str = "C_sem",
) -> dict[str, Any]:
    """Re-evaluate every saved ledger record under summaries_dir using current RULE_LEDGER_V2."""
    excluded = set(exclude_files or ()) | {"current_rule_judgments.json"}
    source_files: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    def _walk(obj: Any, rel_path: str, file_sha: str, node_path: str) -> None:
        if isinstance(obj, dict):
            if (
                obj.get("status") in _LEDGER_STATUSES
                and ("remaining" in obj or "candidate_accuracy" in obj or "epistemic_update" in obj)
            ):
                reclassified = reclassify_ledger_record(obj, semantic_candidate=semantic_candidate)
                recorded_status = str(obj["status"])
                records.append(
                    {
                        "source_file": rel_path,
                        "source_file_sha256": file_sha,
                        "record_path": node_path or "$",
                        "recorded_status": recorded_status,
                        "current_status": reclassified["current_status"],
                        "current_epistemic_update": reclassified["current_epistemic_update"],
                        "status_changed": recorded_status != reclassified["current_status"],
                        "n_items": obj.get("n_items"),
                        "unresolved": obj.get("unresolved"),
                        "limit_hits": obj.get("limit_hits"),
                        "remaining": list(obj.get("remaining") or []),
                        "current_residuals": reclassified["current_residuals"],
                    }
                )
            for k, v in obj.items():
                child_path = f"{node_path}.{k}" if node_path else str(k)
                _walk(v, rel_path, file_sha, child_path)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, rel_path, file_sha, f"{node_path}[{i}]")

    for path in sorted(summaries_dir.rglob("*.json")):
        rel = path.relative_to(summaries_dir).as_posix()
        if rel in excluded:
            continue
        file_sha = sha256_file(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        before = len(records)
        _walk(data, rel, file_sha, "")
        if len(records) > before:
            source_files[rel] = file_sha

    status_counts: dict[str, int] = {s: 0 for s in (STATUS_CONFIRMED, STATUS_RESIDUAL, STATUS_STOPPED, STATUS_FAILED)}
    changed_count = 0
    for rec in records:
        status_counts[rec["current_status"]] = status_counts.get(rec["current_status"], 0) + 1
        if rec["status_changed"]:
            changed_count += 1

    return {
        "schema": "current-rule-judgments-v1",
        "rule_revision": RULE_LEDGER_V2,
        "total_files": len(source_files),
        "total_records": len(records),
        "status_changed_count": changed_count,
        "current_status_counts": status_counts,
        "source_files": source_files,
        "records": records,
    }
