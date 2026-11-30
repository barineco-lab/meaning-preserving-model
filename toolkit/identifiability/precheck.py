"""Mechanical pre-run gates: rule identifiability, matched conditions, and seed power."""
from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Any

from .certificate import Certificate, canonical_residuals, sha256_canonical

STATUS_CONFIRMED = "確定"
STATUS_RESIDUAL = "残余"
STATUS_STOPPED = "停止"
STATUS_FAILED = "失敗"


def _equivalence_classes(candidates: list[str], differ_matrix: dict[str, int]) -> list[list[str]]:
    """Partition candidates into quotient equivalence classes (0 differing items => same class)."""
    parent = {c: c for c in candidates}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b in itertools.combinations(candidates, 2):
        if differ_matrix.get(f"{a}|{b}", 0) == 0:
            union(a, b)

    groups: dict[str, list[str]] = {}
    for c in candidates:
        groups.setdefault(find(c), []).append(c)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def check_rule_identifiability(
    predictions_rows: list[dict[str, dict[str, Any]]],
    candidates: list[str] | tuple[str, ...],
    semantic_candidate: str = "C_sem",
    mode: str = "eval",
    min_diff: int = 64,
    excluded_from_gate: set[str] | None = None,
    source_id: str = "dataset",
    source_rev: str = "v1",
    coordinate: str = "all",
) -> dict[str, Any]:
    """Pre-run identifiability check.

    In `mode="train"`: checks that every non-excluded shallow competitor differs from
    `semantic_candidate` on at least `min_diff` training items (so training distribution
    contradicts every shallow shortcut before training).

    In `mode="eval"`: checks that `semantic_candidate` differs from every non-excluded
    competitor on at least `min_diff` evaluation items, AND computes the full pairwise
    differing-count matrix and quotient equivalence classes.
    """
    if mode not in ("train", "eval"):
        return {"status": STATUS_FAILED, "reason": f"Unsupported mode: {mode!r}"}
    cand_list = list(candidates)
    if semantic_candidate not in cand_list:
        return {"status": STATUS_FAILED, "reason": f"Semantic candidate {semantic_candidate!r} not in candidates"}
    if not predictions_rows:
        return {"status": STATUS_FAILED, "reason": "Empty predictions_rows"}

    excluded = set(excluded_from_gate or ())
    pair_differ: dict[str, int] = {}
    pair_both_defined: dict[str, int] = {}
    defined_counts: dict[str, int] = {c: 0 for c in cand_list}

    for row in predictions_rows:
        p = row.get("predictions", row)
        for c in cand_list:
            if p.get(c) is not None:
                defined_counts[c] += 1

    for a, b in itertools.combinations(cand_list, 2):
        diff = 0
        both = 0
        for row in predictions_rows:
            p = row.get("predictions", row)
            pa, pb = p.get(a), p.get(b)
            if pa is None or pb is None:
                continue
            both += 1
            if pa != pb:
                diff += 1
        key = f"{a}|{b}"
        pair_differ[key] = diff
        pair_both_defined[key] = both

    def diff_between(a: str, b: str) -> int:
        return pair_differ.get(f"{a}|{b}", pair_differ.get(f"{b}|{a}", 0))

    residuals: list[str] = []
    sem_vs_competitors: dict[str, int] = {}
    for c in cand_list:
        if c == semantic_candidate or c in excluded:
            continue
        d = diff_between(semantic_candidate, c)
        sem_vs_competitors[c] = d
        if d < min_diff:
            residuals.append(f"indistinguishable:{mode}:{semantic_candidate}_vs_{c}:diff={d}<{min_diff}")

    eq_classes = _equivalence_classes([c for c in cand_list if c not in excluded], pair_differ)
    status = STATUS_CONFIRMED if not residuals else STATUS_STOPPED

    evidence = {
        "n_items": len(predictions_rows),
        "mode": mode,
        "min_diff": min_diff,
        "defined_counts": defined_counts,
        "sem_vs_competitors": sem_vs_competitors,
        "pair_differ": pair_differ,
        "equivalence_classes": eq_classes,
    }
    cert = Certificate(
        rule_revision="identifiability-precheck-v1",
        source={"identity": source_id, "revision": source_rev},
        coordinate=coordinate,
        observations=[f"mode={mode}", f"semantic={semantic_candidate}", f"min_diff={min_diff}"],
        digests={
            "identifiability_table": {
                "digest": sha256_canonical(evidence),
                "scope": {"cross_language": "sha256"},
            }
        },
        residuals=canonical_residuals(residuals),
        evidence=evidence,
    )
    return {
        "status": status,
        "mode": mode,
        "n_items": len(predictions_rows),
        "min_diff_required": min_diff,
        "min_diff_observed": min(sem_vs_competitors.values()) if sem_vs_competitors else 0,
        "sem_vs_competitors": sem_vs_competitors,
        "pair_differ": pair_differ,
        "pair_both_defined": pair_both_defined,
        "equivalence_classes": eq_classes,
        "residuals": canonical_residuals(residuals),
        "certificate": cert.normalized(),
        "certificate_sha256": cert.sha256(),
    }


def check_matched_conditions(
    conditions: list[dict[str, Any]],
    required_equal_fields: tuple[str, ...] = ("prompt_format", "max_new_tokens", "item_ids_sha256", "do_sample"),
    declared_factorial_axes: set[str] | None = None,
) -> dict[str, Any]:
    """Verify two or more conditions match on all non-factorial measurement settings."""
    if len(conditions) < 2:
        return {"status": STATUS_FAILED, "reason": "Need at least 2 conditions to check comparability"}
    axes = set(declared_factorial_axes or ())
    mismatches: dict[str, dict[str, Any]] = {}
    missing_fields: dict[str, list[str]] = {}

    for cond in conditions:
        cname = str(cond.get("name", "unnamed"))
        miss = [f for f in required_equal_fields if f not in cond]
        if miss:
            missing_fields[cname] = miss

    if missing_fields:
        return {
            "status": STATUS_FAILED,
            "reason": "Missing required comparability metadata fields",
            "missing_fields": missing_fields,
        }

    for f in required_equal_fields:
        if f in axes:
            continue
        vals = {str(c.get("name", i)): c[f] for i, c in enumerate(conditions)}
        uniq = {json_key(v) for v in vals.values()}
        if len(uniq) > 1:
            mismatches[f] = vals

    if mismatches:
        return {
            "status": STATUS_STOPPED,
            "reason": "Confounded comparison: conditions differ on non-factorial fields",
            "mismatches": mismatches,
            "residuals": canonical_residuals([f"confound:{k}" for k in mismatches]),
        }
    return {
        "status": STATUS_CONFIRMED,
        "checked_fields": [f for f in required_equal_fields if f not in axes],
        "declared_factorial_axes": sorted(axes),
        "residuals": [],
    }


def json_key(v: Any) -> str:
    return sha256_canonical(v)


def check_seed_power(
    n_seeds: int,
    estimated_sd: float,
    target_effect: float,
    min_seeds: int = 5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Check whether seed count can reliably detect `target_effect` given `estimated_sd`."""
    if n_seeds <= 0 or estimated_sd < 0 or target_effect <= 0 or not (0 < alpha < 1) or not (0 < power < 1):
        return {"status": STATUS_FAILED, "reason": "Invalid parameters for seed power check"}
    if n_seeds < 2:
        return {
            "status": STATUS_STOPPED,
            "n_seeds": n_seeds,
            "reason": f"n_seeds={n_seeds} < 2 cannot estimate seed variance",
            "residuals": [f"underpowered:n_seeds={n_seeds}<{min_seeds}"],
        }
    df = max(1, n_seeds - 1)
    norm = NormalDist()
    z_sum = norm.inv_cdf(1.0 - alpha / 2.0) + norm.inv_cdf(power)
    t_factor = z_sum * math.sqrt((df + 2.0) / df)
    mdd_paired = t_factor * estimated_sd / math.sqrt(n_seeds)
    mdd_unpaired = t_factor * math.sqrt(2.0) * estimated_sd / math.sqrt(n_seeds)

    residuals: list[str] = []
    if n_seeds < min_seeds:
        residuals.append(f"seed_count_below_policy:{n_seeds}<{min_seeds}")
    if target_effect < mdd_paired:
        residuals.append(f"target_below_paired_mdd:{target_effect:.4f}<{mdd_paired:.4f}")

    return {
        "status": STATUS_CONFIRMED if not residuals else STATUS_STOPPED,
        "n_seeds": n_seeds,
        "min_seeds": min_seeds,
        "estimated_sd": round(estimated_sd, 5),
        "target_effect": round(target_effect, 5),
        "mdd_paired": round(mdd_paired, 5),
        "mdd_unpaired": round(mdd_unpaired, 5),
        "residuals": canonical_residuals(residuals),
    }
