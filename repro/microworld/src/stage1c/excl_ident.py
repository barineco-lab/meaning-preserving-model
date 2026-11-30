"""Stage 1C Part 1: Frame-unit exclusion candidate family & identifiability scan.

Resolves the open exclusion residual in the microworld:
in `src/ruleid/features.py`, multiple FRAME sentences in `complex` `excl` were flattened into
one list, yielding 0 consistent rules on `complex`.

This module preserves per-frame membership (`frames: list[tuple[str, ...]]`), adds frame-unit
features relative to `(qnoun, qprop)`, and scans 2-feature and 3-feature candidate families
against `simple` and `complex` exclusion distributions.
"""
from __future__ import annotations

import itertools
import json
import os
import random
from typing import Any

import numpy as np

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..ruleid import family as FM
from ..ruleid import features as FT
from ..run import ident as I

REC = os.path.join(I.ROOT, "records", "stage1c-excl-and-char")


def parse_frames_and_facts(item) -> tuple[list[tuple[str, ...]], list[tuple[str, str, bool]], str, str, bool]:
    toks = item.case.toks[: item.case.q_end + 1]
    by_sent: dict[int, list] = {}
    for t in toks:
        by_sent.setdefault(t.sent, []).append(t)
    frames: list[tuple[str, ...]] = []
    facts: list[tuple[str, str, bool]] = []
    qsub, qprop = "", ""
    for _, ts in sorted(by_sent.items()):
        st = ts[0].stype
        slots: dict[str, list[str]] = {}
        for t in ts:
            slots.setdefault(t.slot, []).append(t.sym)
        if st == "FRAME":
            frames.append(tuple(slots.get("fm", [])))
        elif st in ("BELP", "BELN"):
            facts.append((slots["noun"][0], slots["prop"][0], st == "BELN"))
        elif st == "QBEL":
            qsub = slots["qnoun"][0]
            qprop = slots["qprop"][0]
    return frames, facts, qsub, qprop, bool(frames)


def excl_frame_features(item) -> dict[str, int]:
    """Frame-unit + subject-scoped + global-shallow features for exclusion identifiability."""
    frames, facts, qsub, qprop, marked = parse_frames_and_facts(item)
    # Find frame containing qprop (if any)
    target_frame = next((fr for fr in frames if qprop in fr), ())
    frame_size = len(target_frame)
    other_in_frame = [p for p in target_frame if p != qprop]

    # Exact subject + same-frame facts (semantic structure)
    same_sub_qprop_pos = sum(1 for s, p, neg in facts if s == qsub and p == qprop and not neg)
    same_sub_qprop_neg = sum(1 for s, p, neg in facts if s == qsub and p == qprop and neg)
    same_sub_frame_other_pos = sum(1 for s, p, neg in facts if s == qsub and p in other_in_frame and not neg)
    same_sub_frame_other_neg = sum(1 for s, p, neg in facts if s == qsub and p in other_in_frame and neg)
    same_sub_all_other_neg = int(frame_size >= 2 and same_sub_frame_other_neg == frame_size - 1)

    # Shallow competitor features (ignoring frame boundary OR ignoring subject boundary!)
    same_sub_any_pos = min(4, sum(1 for s, p, neg in facts if s == qsub and not neg))
    same_sub_any_neg = min(4, sum(1 for s, p, neg in facts if s == qsub and neg))
    any_sub_frame_other_pos = min(4, sum(1 for s, p, neg in facts if p in other_in_frame and not neg))
    any_sub_frame_other_neg = min(4, sum(1 for s, p, neg in facts if p in other_in_frame and neg))
    any_sub_any_pos = min(4, sum(1 for _, _, neg in facts if not neg))
    any_sub_any_neg = min(4, sum(1 for _, _, neg in facts if neg))
    n_frames = min(4, len(frames))
    n_facts = min(6, len(facts))
    qprop_in_any_frame = int(frame_size > 0)
    last_fact_neg = int(facts[-1][2]) if facts else 2
    last_fact_same_sub = int(facts[-1][0] == qsub) if facts else 0

    return dict(
        marked=int(marked),
        n_frames=n_frames,
        n_facts=n_facts,
        qprop_in_any_frame=qprop_in_any_frame,
        frame_size=min(4, frame_size),
        same_sub_qprop_pos=min(2, same_sub_qprop_pos),
        same_sub_qprop_neg=min(2, same_sub_qprop_neg),
        same_sub_frame_other_pos=min(3, same_sub_frame_other_pos),
        same_sub_frame_other_neg=min(3, same_sub_frame_other_neg),
        same_sub_all_other_neg=same_sub_all_other_neg,
        same_sub_any_pos=same_sub_any_pos,
        same_sub_any_neg=same_sub_any_neg,
        any_sub_frame_other_pos=any_sub_frame_other_pos,
        any_sub_frame_other_neg=any_sub_frame_other_neg,
        any_sub_any_pos=any_sub_any_pos,
        any_sub_any_neg=any_sub_any_neg,
        last_fact_neg=last_fact_neg,
        last_fact_same_sub=last_fact_same_sub,
    )


def build_feature_matrix(items: list) -> tuple[np.ndarray, list[str]]:
    dicts = [excl_frame_features(it) for it in items]
    names = sorted(dicts[0].keys())
    X = np.array([[d[k] for k in names] for d in dicts], dtype=np.int64)
    return X, names


def scan_k_feature_rules(
    XA: np.ndarray,
    yA: np.ndarray,
    mA: np.ndarray,
    XB: np.ndarray,
    yB: np.ndarray,
    mB: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    m_ev: np.ndarray,
    names: list[str],
    k_feats: int = 3,
    tol: float = 0.99,
) -> dict[str, Any]:
    """Scan all k-feature combinations (+ marked) for rules consistent (>= tol) on train A & B."""
    n_feat = XA.shape[1]
    K = int(max(XA.max(), XB.max(), X_ev.max())) + 1
    fb = FM.fallback(yA, mA)
    consistent = []

    for comb in itertools.combinations(range(n_feat), k_feats):
        # Encode tuple + marked into single integer cell id
        def encode(X, m):
            c = m.astype(np.int64)
            for idx in comb:
                c = c * K + X[:, idx]
            return c

        cA = encode(XA, mA)
        cB = encode(XB, mB)
        cE = encode(X_ev, m_ev)
        n_cells = 2 * (K ** k_feats)
        cnt = np.bincount(cA * 4 + yA, minlength=n_cells * 4).reshape(n_cells, 4)
        tab = cnt.argmax(-1)
        seen = cnt.sum(-1) > 0

        pA = np.where(seen[cA], tab[cA], fb[mA])
        pB = np.where(seen[cB], tab[cB], fb[mB])
        fitA = float((pA == yA).mean())
        fitB = float((pB == yB).mean())
        if fitA >= tol and fitB >= tol:
            pE = np.where(seen[cE], tab[cE], fb[m_ev])
            ev_acc = float((pE == y_ev).mean())
            ev_mism = 1.0 - ev_acc
            ev_unseen = float((~seen[cE]).mean())
            consistent.append(
                dict(
                    features=[names[i] for i in comb],
                    fitA=round(fitA, 4),
                    fitB=round(fitB, 4),
                    eval_acc=round(ev_acc, 4),
                    eval_mismatch=round(ev_mism, 4),
                    eval_unseen=round(ev_unseen, 4),
                )
            )

    consistent.sort(key=lambda r: (-r["fitB"], r["eval_mismatch"]))
    n_disagree = sum(r["eval_mismatch"] > 0.01 for r in consistent)
    return dict(
        k_feats=k_feats,
        n_combinations=int(len(list(itertools.combinations(range(n_feat), k_feats)))),
        n_consistent=len(consistent),
        n_disagree_on_eval=n_disagree,
        identified=bool(len(consistent) > 0 and n_disagree == 0),
        max_eval_mismatch=max((r["eval_mismatch"] for r in consistent), default=None),
        min_eval_mismatch=min((r["eval_mismatch"] for r in consistent), default=None),
        top_consistent=consistent[:10],
        top_disagreeing=[r for r in consistent if r["eval_mismatch"] > 0.01][:10],
    )


def run_excl_identifiability(n_train: int = 4000, seed: int = 130) -> dict[str, Any]:
    os.makedirs(REC, exist_ok=True)
    es_simple = EV.make_evalset("S", "excl", EV.build_simple("excl"), EV.prefix_ids_item)
    es_complex = EV.make_evalset("C", "excl", EV.complex_eval("excl"), EV.prefix_ids_item)

    results: dict[str, Any] = {"n_train_per_split": n_train, "seed": seed, "stages": {}}
    XS_ev, names = build_feature_matrix(es_simple.items)
    XC_ev, _ = build_feature_matrix(es_complex.items)

    for stage in ("simple", "complex"):
        rngA = random.Random(seed)
        rngB = random.Random(seed + 1)
        itemsA = [LN.sample_item(rngA, "excl", stage) for _ in range(n_train)]
        itemsB = [LN.sample_item(rngB, "excl", stage) for _ in range(n_train)]
        XA, _ = build_feature_matrix(itemsA)
        XB, _ = build_feature_matrix(itemsB)
        yA = np.array([EV.ANS_IDX[it.ans] for it in itemsA])
        mA = np.array([int(it.marked) for it in itemsA])
        yB = np.array([EV.ANS_IDX[it.ans] for it in itemsB])
        mB = np.array([int(it.marked) for it in itemsB])

        stage_res = {}
        for k in (2, 3):
            stage_res[f"k{k}_on_complex_eval"] = scan_k_feature_rules(
                XA, yA, mA, XB, yB, mB, XC_ev, es_complex.y, es_complex.marked.astype(int), names, k_feats=k
            )
            stage_res[f"k{k}_on_simple_eval"] = scan_k_feature_rules(
                XA, yA, mA, XB, yB, mB, XS_ev, es_simple.y, es_simple.marked.astype(int), names, k_feats=k
            )
        results["stages"][stage] = stage_res
        for k in (2, 3):
            r = stage_res[f"k{k}_on_complex_eval"]
            print(
                f"[excl-ident] train={stage:7s} k={k}: n_consistent={r['n_consistent']:3d} "
                f"n_disagree_complex={r['n_disagree_on_eval']:3d} identified={r['identified']} "
                f"max_mism={r['max_eval_mismatch']}",
                flush=True,
            )

    out_path = os.path.join(REC, "excl_frame_identifiability.json")
    I.j_save(out_path, results)
    print(f"[excl-ident] Saved -> {out_path}")
    return results


if __name__ == "__main__":
    run_excl_identifiability()
