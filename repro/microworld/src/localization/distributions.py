"""Variable-length lower-bound-inclusive microworld distributions (H1) and shared testbed exporter.

Fixes two structural shortcuts in the original `learn.py` curriculum:
  1. `bind_var`: replaces fixed `dist=2, n=3` (`BIND_RANGE`) with lower-bound-inclusive ranges
     (`zen`: `dist in 0..2`, `ref`: `n in 2..3`).
  2. `complex_var`: includes `n=2` for `zen` and `ref` and both 1-frame and 2-frame cases for
     `excl`, preserving downward invariance over `simple`.
  3. `unseen_len`: held-out upward extrapolation lengths strictly outside `bind_var`/`mid`.

Exports a deterministic shared JSON testbed consumed identically by both MPM neural models and
`barineco-lab/neco-morph` (`microworld-quotient-solver`), together with a mechanical
pre-evaluation identifiability certificate (`toolkit.identifiability.check_rule_identifiability`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

from ..curriculum import docs as DOCS
from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..world import cases as C
from ..world import gen as G
from ..world import vocab as V

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import (  # noqa: E402
    STATUS_CONFIRMED,
    canonical_json_bytes,
    check_rule_identifiability,
    sha256_canonical,
)

TASKS = ("zen", "excl", "ref")
TASK_TO_ID = {"zen": 0, "excl": 1, "ref": 2}
ANS_LIST = EV.ANS  # ["はい", "いいえ", "わかりません", "どちらとも読めます"]
ANS_TO_ID = EV.ANS_IDX

# Map task-specific semantic roles onto the shared three-state relation coordinate.
ROLE_TO_REL = {
    "actor": 0,
    "member": 1,
    "out": 2,
    "neg": 0,
    "pos": 1,
    "none": 2,
    "later": 0,
    "earlier": 1,
}

# Variable-length lower-bound-inclusive ranges (H1).
BIND_VAR_RANGE = dict(
    zen=dict(dom_sizes=(2,), dist_min=0, dist_max=2),
    ref=dict(n_min=2, n_max=3),
)
COMPLEX_VAR_RANGE = dict(
    zen=dict(dom_sizes=(2, 3, 4, 5), dist_min=0, dist_max=12),
    ref=dict(n_min=2, n_max=13),
)
UNSEEN_LEN_RANGE = dict(
    zen=dict(dom_sizes=(3,), dist_min=4, dist_max=6),
    ref=dict(n_min=6, n_max=8),
)


def meaning_network_answer_id(task_id: int, relation_state: int, operator_marked: int) -> int:
    """Exact ground-truth answer map of the microworld meaning network."""
    if task_id == 0:  # zen
        if relation_state == 0:
            return ANS_TO_ID[C.YES]
        if relation_state == 1 and operator_marked == 1:
            return ANS_TO_ID[C.NO]
        return ANS_TO_ID[C.UNK]
    if task_id == 1:  # excl
        if operator_marked == 0:
            return ANS_TO_ID[C.UNK]
        if relation_state == 0:
            return ANS_TO_ID[C.YES]
        if relation_state == 1:
            return ANS_TO_ID[C.NO]
        return ANS_TO_ID[C.UNK]
    if task_id == 2:  # ref
        if relation_state == 2:
            return ANS_TO_ID[C.UNK]
        if operator_marked == 0:
            return ANS_TO_ID[C.AMB]
        if relation_state == 0:
            return ANS_TO_ID[C.YES]
        return ANS_TO_ID[C.UNK]
    raise ValueError(f"Unknown task_id: {task_id}")


def semantic_state(item: LN.Item) -> dict[str, int]:
    """Extract canonical meaning-network state tuple sigma(x) for any microworld Item."""
    task_id = TASK_TO_ID[item.task]
    rel = ROLE_TO_REL[item.role]
    op = 1 if item.marked else 0
    ans_id = ANS_TO_ID[item.ans]
    expected = meaning_network_answer_id(task_id, rel, op)
    assert expected == ans_id, (
        f"Meaning-network mismatch for task={item.task} role={item.role} marked={item.marked}: "
        f"expected={ANS_LIST[expected]} got={item.ans}"
    )
    return {
        "task_id": task_id,
        "relation_state": rel,
        "operator_marked": op,
        "answer_id": ans_id,
    }


def make_group_v2(rng: random.Random, task: str, stage: str) -> LN.Group:
    """Generate a microworld group for both legacy stages and new H1 variable-length stages."""
    if stage in ("plain", "simple", "mid", "complex"):
        return LN.make_group(rng, task, stage)
    if stage == "bind_fixed":
        return LN.make_group(rng, task, "bind")
    if stage == "bind_var":
        if task == "excl":
            return LN.make_group(rng, task, "simple")
        if task == "zen":
            return LN.zen_range_group(rng, stage="bind_var", **BIND_VAR_RANGE["zen"])
        return LN.ref_range_group(rng, stage="bind_var", **BIND_VAR_RANGE["ref"])
    if stage == "complex_var":
        if task == "excl":
            # Include both 1-frame (simple) and 2-frame (complex) to preserve downward invariance.
            sub_stage = "simple" if rng.random() < 0.5 else "complex"
            return LN.make_group(rng, task, sub_stage)
        if task == "zen":
            return LN.zen_range_group(rng, stage="complex_var", **COMPLEX_VAR_RANGE["zen"])
        return LN.ref_range_group(rng, stage="complex_var", **COMPLEX_VAR_RANGE["ref"])
    if stage == "unseen_len":
        if task == "excl":
            return LN.make_group(rng, task, "complex")
        if task == "zen":
            return LN.zen_range_group(rng, stage="unseen_len", **UNSEEN_LEN_RANGE["zen"])
        return LN.ref_range_group(rng, stage="unseen_len", **UNSEEN_LEN_RANGE["ref"])
    raise ValueError(f"Unknown stage: {stage!r}")


def sample_item_v2(rng: random.Random, task: str, stage: str, marked: bool | None = None) -> LN.Item:
    g = make_group_v2(rng, task, stage)
    q = LN.pick_question(rng, g)
    return g.item(q, rng.random() < 0.5 if marked is None else marked)


def sample_balanced_items(
    rng: random.Random,
    stage: str,
    n_per_task: int,
    split_tag: str,
) -> list[dict[str, Any]]:
    """Sample balanced items across (task, marked) for a split and serialize with semantic state."""
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        for i in range(n_per_task):
            marked = (i % 2) == 0
            it = sample_item_v2(rng, task, stage, marked=marked)
            st = semantic_state(it)
            prefix_toks = it.prefix()
            rows.append(
                {
                    "id": f"{split_tag}-{stage}-{task}-{i:04d}",
                    "split": split_tag,
                    "stage": stage,
                    "task": task,
                    "role": it.role,
                    "marked": bool(it.marked),
                    "tokens": prefix_toks,
                    "token_ids": [V.ID[V.BOS]] + V.encode(prefix_toks),
                    "answer": it.ans,
                    "answer_id": st["answer_id"],
                    "task_id": st["task_id"],
                    "relation_state": st["relation_state"],
                    "operator_marked": st["operator_marked"],
                }
            )
    return rows


def build_counterfactual_pairs(
    eval_splits: dict[str, list[dict[str, Any]]],
    seed: int = 202604,
    n_per_kind: int = 120,
) -> list[dict[str, Any]]:
    """Build held-out minimal intervention pairs (both same-length and cross-length).

    For `do_relation` and `do_operator`, selects pairs where the counterfactual answer strictly
    differs from the base answer so copying `base` scores 0.0.
    For `do_complement`, selects pairs with different source answers so copying `src` scores 0.0
    while preserving `base` scores 1.0.
    """
    rng = random.Random(seed)
    short_pool = eval_splits["simple"]
    long_pool = eval_splits["mid"] + eval_splits["complex_var"] + eval_splits["unseen_len"]
    all_pool = short_pool + eval_splits["bind_var"] + long_pool

    by_task_all: dict[str, list[dict[str, Any]]] = {t: [] for t in TASKS}
    by_task_short: dict[str, list[dict[str, Any]]] = {t: [] for t in TASKS}
    by_task_long: dict[str, list[dict[str, Any]]] = {t: [] for t in TASKS}
    for row in all_pool:
        by_task_all[row["task"]].append(row)
    for row in short_pool:
        by_task_short[row["task"]].append(row)
    for row in long_pool:
        by_task_long[row["task"]].append(row)

    pairs: list[dict[str, Any]] = []
    per_task = n_per_kind // len(TASKS)

    for kind in ("do_relation", "do_operator", "do_complement"):
        for task in TASKS:
            task_id = TASK_TO_ID[task]
            created = 0
            attempts = 0
            while created < per_task and attempts < per_task * 200:
                attempts += 1
                cross_length = (created % 2) == 1
                if cross_length:
                    base = rng.choice(by_task_long[task])
                    src = rng.choice(by_task_short[task])
                else:
                    base = rng.choice(by_task_all[task])
                    src = rng.choice(by_task_all[task])
                if base["id"] == src["id"]:
                    continue

                if kind == "do_relation":
                    exp_id = meaning_network_answer_id(
                        task_id, src["relation_state"], base["operator_marked"]
                    )
                    # Require strict answer flip from base so identity intervention fails.
                    if exp_id == base["answer_id"]:
                        continue
                elif kind == "do_operator":
                    exp_id = meaning_network_answer_id(
                        task_id, base["relation_state"], src["operator_marked"]
                    )
                    if exp_id == base["answer_id"]:
                        continue
                else:  # do_complement: non-leakage control
                    exp_id = base["answer_id"]
                    # Require src answer to differ from base answer so overwriting all dims fails.
                    if src["answer_id"] == base["answer_id"]:
                        continue

                pairs.append(
                    {
                        "id": f"cf-{kind}-{task}-{created:03d}",
                        "intervention": kind,
                        "task": task,
                        "task_id": task_id,
                        "cross_length": cross_length,
                        "base_id": base["id"],
                        "source_id": src["id"],
                        "base_tokens": base["tokens"],
                        "source_tokens": src["tokens"],
                        "base_token_ids": base["token_ids"],
                        "source_token_ids": src["token_ids"],
                        "base_answer": base["answer"],
                        "base_answer_id": base["answer_id"],
                        "source_answer": src["answer"],
                        "source_answer_id": src["answer_id"],
                        "expected_answer": ANS_LIST[exp_id],
                        "expected_answer_id": exp_id,
                    }
                )
                created += 1
            assert created == per_task, f"Only created {created}/{per_task} pairs for {kind}/{task}"
    return pairs


def compute_surface_competitor_predictions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute naive surface shortcut predictions for pre-evaluation identifiability certification."""
    preds: list[dict[str, Any]] = []
    for r in rows:
        toks = r["tokens"]
        has_marker = any(t in ("だけ", "のみ", "その", "どちら", "どれ") for t in toks)
        has_neg = "ありません" in toks
        is_short = len(toks) <= 24
        preds.append(
            {
                "id": r["id"],
                "predictions": {
                    "C_sem": r["answer"],
                    "C_always_yes": C.YES,
                    "C_always_unk": C.UNK,
                    "C_marker_only": C.YES if has_marker else C.UNK,
                    "C_len_short_yes": C.YES if is_short else C.NO,
                    "C_neg_surface": C.YES if has_neg else C.NO,
                },
            }
        )
    return preds


def build_shared_testbed(seed: int = 2026) -> dict[str, Any]:
    """Build deterministic shared testbed for H1, H2, H3, and H4."""
    rng_train = random.Random(seed + 1)
    rng_val = random.Random(seed + 2)
    rng_eval = random.Random(seed + 3)

    # Training pool for explicit quotient search (H3): variable-length lower-bound-inclusive.
    train_rows = (
        sample_balanced_items(rng_train, "simple", 100, "train_simple")
        + sample_balanced_items(rng_train, "bind_var", 150, "train_bind_var")
        + sample_balanced_items(rng_train, "complex_var", 150, "train_complex_var")
    )
    val_rows = (
        sample_balanced_items(rng_val, "simple", 40, "val_simple")
        + sample_balanced_items(rng_val, "bind_var", 40, "val_bind_var")
        + sample_balanced_items(rng_val, "complex_var", 40, "val_complex_var")
    )

    eval_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("simple", "bind_fixed", "bind_var", "mid", "complex_var", "unseen_len"):
        eval_splits[split_name] = sample_balanced_items(rng_eval, split_name, 100, f"eval_{split_name}")

    cf_pairs = build_counterfactual_pairs(eval_splits, seed=seed + 100, n_per_kind=120)

    all_eval_rows = [r for rows in eval_splits.values() for r in rows]
    eval_preds = compute_surface_competitor_predictions(all_eval_rows)
    ident_gate = check_rule_identifiability(
        eval_preds,
        candidates=(
            "C_sem",
            "C_always_yes",
            "C_always_unk",
            "C_marker_only",
            "C_len_short_yes",
            "C_neg_surface",
        ),
        semantic_candidate="C_sem",
        mode="eval",
        min_diff=64,
        source_id="microworld-shared-testbed",
        source_rev="v1",
        coordinate="eval_all_splits",
    )
    assert ident_gate["status"] == STATUS_CONFIRMED, (
        f"Shared testbed identifiability failed: {ident_gate['residuals']}"
    )

    body = {
        "source_identity": "microworld-shared-testbed",
        "source_revision": "v1",
        "seed": seed,
        "train": train_rows,
        "val": val_rows,
        "eval_splits": eval_splits,
        "counterfactual_pairs": cf_pairs,
        "identifiability_gate": ident_gate,
    }
    # Deterministic dataset digest over eval splits + counterfactual pairs
    body["eval_sha256"] = sha256_canonical(
        {
            "eval_splits": {
                k: [{"id": r["id"], "tokens": r["tokens"], "answer": r["answer"]} for r in v]
                for k, v in eval_splits.items()
            },
            "counterfactual_pairs": [
                {
                    "id": p["id"],
                    "intervention": p["intervention"],
                    "base_tokens": p["base_tokens"],
                    "source_tokens": p["source_tokens"],
                    "expected_answer": p["expected_answer"],
                }
                for p in cf_pairs
            ],
        }
    )
    return body


def export_shared_testbed(output_path: Path, seed: int = 2026) -> dict[str, Any]:
    testbed = build_shared_testbed(seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(testbed, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return testbed


def main() -> None:
    parser = argparse.ArgumentParser(description="Export shared microworld testbed v1")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    tb = export_shared_testbed(args.output, seed=args.seed)
    print(
        f"[testbed] exported -> {args.output} "
        f"train={len(tb['train'])} val={len(tb['val'])} "
        f"eval_splits={ {k: len(v) for k, v in tb['eval_splits'].items()} } "
        f"cf_pairs={len(tb['counterfactual_pairs'])} "
        f"ident={tb['identifiability_gate']['status']} eval_sha256={tb['eval_sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
