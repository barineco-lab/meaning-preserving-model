"""Non-scalar residual ledger: per-item candidate matching, multi-seed consensus, and certificates."""
from __future__ import annotations

import itertools
import math
from typing import Any

from .certificate import Certificate, canonical_residuals, sha256_canonical
from .precheck import STATUS_CONFIRMED, STATUS_FAILED, STATUS_RESIDUAL, STATUS_STOPPED


def _binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial sign-test p-value for H0: p = 0.5."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def tally_pair(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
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


def beats(count: dict[str, Any], a: str, b: str, ratio: float = 4.0, min_share: float = 0.5) -> bool:
    differ = count["differ"]
    if differ <= 0:
        return False
    return count[a] >= ratio * count[b] and count[a] >= min_share * differ


def match_single_run(
    rows: list[dict[str, Any]],
    candidates: list[str] | tuple[str, ...],
    semantic_candidate: str = "C_sem",
    ratio: float = 4.0,
    min_share: float = 0.5,
    limit_hits: int | None = None,
    excluded_from_tournament: set[str] | None = None,
) -> dict[str, Any]:
    """Match a single run's per-item answers against candidate predictions without scalar collapse.

    Each row must contain `answer` (extracted label or None) and `predictions` (dict[candidate, label | None]).
    """
    cand_list = [c for c in candidates if c not in (excluded_from_tournament or ())]
    if not rows:
        return {"status": STATUS_FAILED, "reason": "Empty rows"}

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

    # Classify run into necoherence 4-valued status
    residuals: list[str] = []
    if remaining == [semantic_candidate]:
        status = STATUS_CONFIRMED
        epistemic_update = "Supported"
    elif semantic_candidate in remaining:
        status = STATUS_RESIDUAL
        epistemic_update = "OpenResidual"
        for c in remaining:
            if c != semantic_candidate:
                residuals.append(f"uneliminated_competitor:{c}")
    else:
        status = STATUS_RESIDUAL
        epistemic_update = "Refuted" if len(remaining) == 1 else "ScopeRestricted"
        for c in remaining:
            residuals.append(f"non_semantic_survivor:{c}")
        if not remaining:
            residuals.append("no_candidate_survived")

    if limit_hits and limit_hits > 0:
        residuals.append(f"truncation_limit_hits:{limit_hits}")
    if unresolved > 0:
        residuals.append(f"unresolved_answers:{unresolved}")

    return {
        "status": status,
        "epistemic_update": epistemic_update,
        "n_items": len(rows),
        "unresolved": unresolved,
        "no_candidate_match": no_candidate_match,
        "limit_hits": limit_hits,
        "remaining": remaining,
        "candidate_accuracy": {
            c: round(exact_matches[c] / max(1, defined_counts[c]), 4) for c in cand_list
        },
        "candidate_matches": exact_matches,
        "candidate_defined": defined_counts,
        "pairs": pairs,
        "residuals": canonical_residuals(residuals),
    }


def evaluate_multi_seed(
    seed_results: dict[str, dict[str, Any]],
    semantic_candidate: str = "C_sem",
    consensus_min_fraction: float = 0.8,
    source_id: str = "experiment",
    source_rev: str = "v1",
    coordinate: str = "all",
) -> dict[str, Any]:
    """Aggregate multiple seeds without hiding per-seed outcomes, producing a quotient certificate."""
    if not seed_results:
        return {"status": STATUS_FAILED, "reason": "Empty seed_results"}

    n_seeds = len(seed_results)
    min_needed = math.ceil(consensus_min_fraction * n_seeds)

    per_seed_remaining = {s: r["remaining"] for s, r in sorted(seed_results.items())}
    per_seed_sem_acc = {
        s: r["candidate_accuracy"].get(semantic_candidate) for s, r in sorted(seed_results.items())
    }
    per_seed_limit_hits = {s: r.get("limit_hits") for s, r in sorted(seed_results.items())}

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
    if consensus_winner == semantic_candidate:
        status = STATUS_CONFIRMED
        epistemic_update = "Supported"
    elif consensus_winner is not None:
        status = STATUS_RESIDUAL
        epistemic_update = "ScopeRestricted"
        residuals.append(f"consensus_non_semantic_winner:{consensus_winner}({singleton_counts[consensus_winner]}/{n_seeds})")
    else:
        status = STATUS_RESIDUAL
        epistemic_update = "OpenResidual"
        union_surv = sorted({c for rem in per_seed_remaining.values() for c in rem})
        for c in union_surv:
            if c != semantic_candidate:
                residuals.append(f"uneliminated_across_seeds:{c}")
        if not any(r.startswith("uneliminated_") for r in residuals):
            residuals.append("no_seed_consensus")

    # Record any seed-level truncations or divergences
    for s, lh in per_seed_limit_hits.items():
        if lh and lh > 0:
            residuals.append(f"seed_limit_hits:{s}={lh}")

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

    evidence = {
        "n_seeds": n_seeds,
        "consensus_min_needed": min_needed,
        "consensus_winner": consensus_winner,
        "per_seed_remaining": per_seed_remaining,
        "per_seed_sem_acc": per_seed_sem_acc,
        "per_seed_limit_hits": per_seed_limit_hits,
    }
    cert = Certificate(
        rule_revision="residual-ledger-v1",
        source={"identity": source_id, "revision": source_rev},
        coordinate=coordinate,
        observations=[f"n_seeds={n_seeds}", f"semantic={semantic_candidate}", f"consensus>={min_needed}"],
        digests={
            "multi_seed_ledger": {
                "digest": sha256_canonical(evidence),
                "scope": {"cross_language": "sha256"},
            }
        },
        residuals=canonical_residuals(residuals),
        evidence=evidence,
    )
    return {
        "status": status,
        "epistemic_update": epistemic_update,
        "consensus_winner": consensus_winner,
        "n_seeds": n_seeds,
        "min_needed": min_needed,
        "sem_acc_distribution": summary_stats,
        "per_seed_remaining": per_seed_remaining,
        "per_seed_sem_acc": per_seed_sem_acc,
        "per_seed_limit_hits": per_seed_limit_hits,
        "residuals": canonical_residuals(residuals),
        "certificate": cert.normalized(),
        "certificate_sha256": cert.sha256(),
    }
