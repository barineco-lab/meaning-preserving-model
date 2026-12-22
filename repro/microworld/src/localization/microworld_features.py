"""Microworld observable basis, feature extraction, and exploration-space payload builder."""
from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import RULE_MICROWORLD_V1  # noqa: E402

DEFAULT_QUOTIENT_COORDINATE = "neco-morph-explicit-quotient"

MICROWORLD_INTERVENTION_GROUPS: dict[str, tuple[str, ...]] = {
    "do_relation": (
        "L1_qactor_in_domain",
        "L1_qactor_event_match",
        "L1_frame_qprop_status",
        "L2_ref_actor_has_food",
        "L2_ref_actor_is_latest_food",
    ),
    "do_operator": (
        "L0_has_exclusive_marker",
        "L0_has_frame_decl",
        "L0_has_sono",
    ),
    "do_complement": (
        "D0_decoy_len_bucket",
        "D0_decoy_sent_count_mod3",
        "D0_decoy_first_content",
    ),
}

_OBSERVABLE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "L0_q_pattern",
        "level": 0,
        "is_decoy": False,
        "provenance": "D0:sentence_syntax",
    },
    {
        "name": "L0_has_exclusive_marker",
        "level": 0,
        "is_decoy": False,
        "provenance": "D0:operator_lexicon",
    },
    {
        "name": "L0_has_frame_decl",
        "level": 0,
        "is_decoy": False,
        "provenance": "D0:operator_lexicon",
    },
    {
        "name": "L0_has_sono",
        "level": 0,
        "is_decoy": False,
        "provenance": "D0:operator_lexicon",
    },
    {
        "name": "D0_decoy_len_bucket",
        "level": 0,
        "is_decoy": True,
        "provenance": "D0:surface_decoy",
    },
    {
        "name": "D0_decoy_sent_count_mod3",
        "level": 0,
        "is_decoy": True,
        "provenance": "D0:surface_decoy",
    },
    {
        "name": "D0_decoy_first_content",
        "level": 0,
        "is_decoy": True,
        "provenance": "D0:surface_decoy",
    },
    {
        "name": "L1_qactor_in_domain",
        "level": 1,
        "is_decoy": False,
        "provenance": "D0:entity_equality",
    },
    {
        "name": "L1_qactor_event_match",
        "level": 1,
        "is_decoy": False,
        "provenance": "D0:event_predicate_match",
    },
    {
        "name": "L1_frame_qprop_status",
        "level": 1,
        "is_decoy": False,
        "provenance": "D0:frame_polarity_relation",
    },
    {
        "name": "L2_ref_actor_has_food",
        "level": 2,
        "is_decoy": False,
        "provenance": "D0:cross_sentence_binding",
    },
    {
        "name": "L2_ref_actor_is_latest_food",
        "level": 2,
        "is_decoy": False,
        "provenance": "D0:temporal_order_binding",
    },
)

_SURFACE_CANONICAL_MAP: dict[str, str] = {
    "たなか": "田中",
    "すずき": "鈴木",
    "ぽち": "ポチ",
    "たま": "タマ",
    "らーめん": "ラーメン",
    "かれー": "カレー",
}

_VERB_ROOT_MAP: dict[str, str] = {
    "食べました": "食べる",
    "食べた": "食べる",
    "買いました": "買う",
    "買った": "買う",
    "来ました": "来る",
    "来た": "来る",
}


def microworld_d0_observables() -> list[dict[str, Any]]:
    return [dict(spec) for spec in _OBSERVABLE_SPECS]


def _canonicalize_surface_token(tok: str) -> str:
    return _SURFACE_CANONICAL_MAP.get(tok, tok)


def _verb_root(tok: str) -> str | None:
    return _VERB_ROOT_MAP.get(tok)


def _split_sentences(tokens: Sequence[str]) -> list[list[str]]:
    sents: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        norm = _canonicalize_surface_token(tok)
        if norm == "。":
            if cur:
                sents.append(cur)
                cur = []
        else:
            cur.append(norm)
    if cur:
        sents.append(cur)
    return sents


def extract_microworld_d0_features(tokens: Sequence[str]) -> dict[str, str]:
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise TypeError(f"tokens must be a sequence of str, got {type(tokens).__name__}")
    for idx, tok in enumerate(tokens):
        if not isinstance(tok, str):
            raise TypeError(f"tokens[{idx}] must be str, got {type(tok).__name__}")

    sents = _split_sentences(tokens)
    feats: dict[str, str] = {}

    if len(tokens) <= 24:
        len_bucket = "short"
    elif len(tokens) <= 48:
        len_bucket = "med"
    else:
        len_bucket = "long"

    feats["D0_decoy_len_bucket"] = len_bucket
    feats["D0_decoy_sent_count_mod3"] = f"m{len(sents) % 3}"
    feats["D0_decoy_first_content"] = sents[0][0] if sents and sents[0] else "none"

    if not sents:
        return dict(sorted(feats.items()))

    q_sent = sents[-1]
    ctx_sents = sents[:-1]

    q_actor: str | None = None
    q_obj: str | None = None
    q_verb: str | None = None
    q_prop: str | None = None

    if len(q_sent) == 6 and q_sent[1] == "は" and q_sent[3] == "を" and q_sent[5] == "か":
        q_pattern = "q_ev"
        q_actor = q_sent[0]
        q_obj = q_sent[2]
        q_verb = _verb_root(q_sent[4])
    elif (
        len(q_sent) == 8
        and q_sent[1] == "が"
        and q_sent[4] == "は"
        and q_sent[6] == "です"
        and q_sent[7] == "か"
    ):
        q_pattern = "q_rel"
        q_actor = q_sent[0]
        q_obj = q_sent[3]
        q_verb = _verb_root(q_sent[2])
        q_prop = q_sent[5]
    elif len(q_sent) == 5 and q_sent[1] == "は" and q_sent[3] == "です" and q_sent[4] == "か":
        q_pattern = "q_bel"
        q_actor = q_sent[0]
        q_prop = q_sent[2]
    else:
        q_pattern = "other"

    feats["L0_q_pattern"] = q_pattern

    has_exclusive_marker = False
    has_frame_decl = False
    has_sono = False

    domain_entities: list[str] = []
    events: list[tuple[str, str, str]] = []
    frames: list[list[str]] = []
    beliefs: list[tuple[str, str, bool]] = []

    for s in ctx_sents:
        if "だけ" in s or "のみ" in s:
            has_exclusive_marker = True
        if "どちら" in s or "どれ" in s:
            has_frame_decl = True
        if s and s[0] == "その":
            has_sono = True

        if len(s) >= 3 and s[-2] == "が" and s[-1] == "来ました":
            for tok in s[:-2]:
                if tok != "と":
                    domain_entities.append(tok)
            continue

        if len(s) >= 9 and s[1] == "は" and s[2] == "、" and ("どちら" in s or "どれ" in s):
            members: list[str] = []
            i = 3
            while i + 1 < len(s) and s[i + 1] == "か":
                members.append(s[i])
                i += 2
            if members:
                frames.append(members)
            continue

        last = _verb_root(s[-1]) if s else None
        if last is not None and last != "来る":
            ga_pos = next((idx for idx, tok in enumerate(s) if tok == "が"), None)
            o_pos = next((idx for idx, tok in enumerate(s) if tok == "を"), None)
            if ga_pos is not None and o_pos is not None:
                if ga_pos >= 2 and s[ga_pos - 1] in ("だけ", "のみ"):
                    actor = s[ga_pos - 2]
                elif ga_pos >= 1:
                    actor = s[ga_pos - 1]
                else:
                    actor = ""
                obj = s[o_pos - 1] if o_pos >= 1 else ""
                if actor and obj:
                    events.append((actor, obj, last))
                    continue

        offset = 1 if (s and s[0] == "その") else 0
        if len(s) >= offset + 4 and s[offset + 1] == "は":
            subj = s[offset]
            prop = s[offset + 2]
            is_neg = len(s) >= offset + 5 and s[offset + 3] == "では" and s[offset + 4] == "ありません"
            beliefs.append((subj, prop, is_neg))

    feats["L0_has_exclusive_marker"] = "1" if has_exclusive_marker else "0"
    feats["L0_has_frame_decl"] = "1" if has_frame_decl else "0"
    feats["L0_has_sono"] = "1" if has_sono else "0"

    if q_pattern == "q_ev" and q_actor is not None:
        qactor_in_dom = "in" if q_actor in domain_entities else "out"
    else:
        qactor_in_dom = "na"
    feats["L1_qactor_in_domain"] = qactor_in_dom

    if q_pattern == "q_ev" and q_actor is not None and q_obj is not None and q_verb is not None:
        matched_event = any(ea == q_actor and eo == q_obj and ev == q_verb for ea, eo, ev in events)
        qactor_event_match = "match" if matched_event else "no_match"
    else:
        qactor_event_match = "na"
    feats["L1_qactor_event_match"] = qactor_event_match

    if q_pattern == "q_bel" and q_actor is not None and q_prop is not None:
        direct = next(
            ((s_, p_, neg) for s_, p_, neg in beliefs if s_ == q_actor and p_ == q_prop),
            None,
        )
        if direct is not None:
            frame_qprop_status = "direct_neg" if direct[2] else "direct_pos"
        else:
            status = "none"
            matched_frame = False
            for mem in frames:
                if q_prop in mem:
                    matched_frame = True
                    others = [m for m in mem if m != q_prop]
                    any_pos = any(
                        any(s_ == q_actor and p_ == op and not neg for s_, p_, neg in beliefs)
                        for op in others
                    )
                    all_neg = bool(others) and all(
                        any(s_ == q_actor and p_ == op and neg for s_, p_, neg in beliefs)
                        for op in others
                    )
                    if any_pos:
                        status = "other_pos"
                        break
                    if all_neg:
                        status = "other_neg"
                        break
            if not matched_frame:
                any_pos = any(s_ == q_actor and p_ != q_prop and not neg for s_, p_, neg in beliefs)
                any_neg = any(s_ == q_actor and p_ != q_prop and neg for s_, p_, neg in beliefs)
                if any_pos:
                    status = "other_pos"
                elif any_neg:
                    status = "other_neg"
            frame_qprop_status = status
    else:
        frame_qprop_status = "na"
    feats["L1_frame_qprop_status"] = frame_qprop_status

    if q_pattern == "q_rel" and q_actor is not None and q_obj is not None and q_verb is not None:
        matching_obj = [(ea, eo, ev) for ea, eo, ev in events if eo == q_obj and ev == q_verb]
        has_ev = any(ea == q_actor for ea, _, _ in matching_obj)
        is_lat = bool(matching_obj) and matching_obj[-1][0] == q_actor
        ref_has_food = "yes" if has_ev else "no"
        ref_is_latest = "yes" if is_lat else "no"
    else:
        ref_has_food = "na"
        ref_is_latest = "na"
    feats["L2_ref_actor_has_food"] = ref_has_food
    feats["L2_ref_actor_is_latest_food"] = ref_is_latest

    return dict(sorted(feats.items()))


def _require_non_empty_str(obj: Mapping[str, Any], key: str, *, context: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val:
        raise ValueError(f"{context}.{key} must be a non-empty str")
    return val


def _require_non_empty_tokens(obj: Mapping[str, Any], key: str, *, context: str) -> list[str]:
    raw = obj.get(key)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) == 0:
        raise ValueError(f"{context}.{key} must be a non-empty sequence of str")
    out: list[str] = []
    for idx, tok in enumerate(raw):
        if not isinstance(tok, str):
            raise ValueError(f"{context}.{key}[{idx}] must be str")
        out.append(tok)
    return out


def _extract_complete_features(
    tokens: Sequence[str],
    expected_keys: set[str],
    *,
    context: str,
) -> dict[str, str]:
    feats = extract_microworld_d0_features(tokens)
    if set(feats.keys()) != expected_keys:
        missing = sorted(expected_keys - set(feats.keys()))
        raise ValueError(f"{context} produced incomplete features; missing={missing}")
    return feats


def _convert_example(
    item: Any,
    *,
    split_name: str,
    expected_keys: set[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise ValueError(f"{context} must be a mapping")
    item_id = _require_non_empty_str(item, "id", context=context)
    task = _require_non_empty_str(item, "task", context=context)
    label = _require_non_empty_str(item, "answer", context=context)
    tokens = _require_non_empty_tokens(item, "tokens", context=context)
    features = _extract_complete_features(tokens, expected_keys, context=f"{context}.tokens")
    return {
        "id": item_id,
        "split": split_name,
        "task": task,
        "features": features,
        "label": label,
    }


def _convert_counterfactual_pair(
    pair: Any,
    *,
    expected_keys: set[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(pair, Mapping):
        raise ValueError(f"{context} must be a mapping")
    pair_id = _require_non_empty_str(pair, "id", context=context)
    intervention = _require_non_empty_str(pair, "intervention", context=context)
    if intervention not in MICROWORLD_INTERVENTION_GROUPS:
        raise ValueError(f"{context}.intervention is unknown: {intervention!r}")
    expected_label = _require_non_empty_str(pair, "expected_answer", context=context)
    base_tokens = _require_non_empty_tokens(pair, "base_tokens", context=context)
    source_tokens = _require_non_empty_tokens(pair, "source_tokens", context=context)
    return {
        "id": pair_id,
        "intervention": intervention,
        "base_features": _extract_complete_features(
            base_tokens, expected_keys, context=f"{context}.base_tokens"
        ),
        "source_features": _extract_complete_features(
            source_tokens, expected_keys, context=f"{context}.source_tokens"
        ),
        "expected_label": expected_label,
    }


def build_exploration_space_payload(
    testbed: Mapping[str, Any],
    *,
    rule_revision: str = RULE_MICROWORLD_V1,
    coordinate: str = DEFAULT_QUOTIENT_COORDINATE,
) -> dict[str, Any]:
    if not isinstance(testbed, Mapping):
        raise TypeError(f"testbed must be a mapping, got {type(testbed).__name__}")
    if not isinstance(rule_revision, str) or not rule_revision:
        raise ValueError("rule_revision must be a non-empty str")
    if not isinstance(coordinate, str) or not coordinate:
        raise ValueError("coordinate must be a non-empty str")

    source_identity = _require_non_empty_str(testbed, "source_identity", context="testbed")
    source_revision = _require_non_empty_str(testbed, "source_revision", context="testbed")

    observables = microworld_d0_observables()
    expected_keys = {spec["name"] for spec in observables}

    raw_train = testbed.get("train")
    if isinstance(raw_train, (str, bytes)) or not isinstance(raw_train, Sequence) or len(raw_train) == 0:
        raise ValueError("testbed.train must be a non-empty sequence")
    train_examples = [
        _convert_example(item, split_name="train", expected_keys=expected_keys, context=f"train[{idx}]")
        for idx, item in enumerate(raw_train)
    ]

    raw_val = testbed.get("val")
    if isinstance(raw_val, (str, bytes)) or not isinstance(raw_val, Sequence) or len(raw_val) == 0:
        raise ValueError("testbed.val must be a non-empty sequence")
    val_examples = [
        _convert_example(item, split_name="val", expected_keys=expected_keys, context=f"val[{idx}]")
        for idx, item in enumerate(raw_val)
    ]

    raw_eval_splits = testbed.get("eval_splits")
    if not isinstance(raw_eval_splits, Mapping) or len(raw_eval_splits) == 0:
        raise ValueError("testbed.eval_splits must be a non-empty mapping")
    eval_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name, rows in raw_eval_splits.items():
        if not isinstance(split_name, str) or not split_name:
            raise ValueError("testbed.eval_splits keys must be non-empty str")
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or len(rows) == 0:
            raise ValueError(f"testbed.eval_splits[{split_name!r}] must be a non-empty sequence")
        eval_splits[split_name] = [
            _convert_example(
                item,
                split_name=split_name,
                expected_keys=expected_keys,
                context=f"eval_splits[{split_name!r}][{idx}]",
            )
            for idx, item in enumerate(rows)
        ]

    raw_cf = testbed.get("counterfactual_pairs", [])
    if isinstance(raw_cf, (str, bytes)) or not isinstance(raw_cf, Sequence):
        raise ValueError("testbed.counterfactual_pairs must be a sequence")
    counterfactual_pairs = [
        _convert_counterfactual_pair(
            pair,
            expected_keys=expected_keys,
            context=f"counterfactual_pairs[{idx}]",
        )
        for idx, pair in enumerate(raw_cf)
    ]

    return {
        "source_identity": source_identity,
        "source_revision": source_revision,
        "coordinate": coordinate,
        "rule_revision": rule_revision,
        "observables": observables,
        "intervention_groups": {k: list(v) for k, v in MICROWORLD_INTERVENTION_GROUPS.items()},
        "train": train_examples,
        "val": val_examples,
        "eval_splits": eval_splits,
        "counterfactual_pairs": counterfactual_pairs,
    }


__all__ = [
    "DEFAULT_QUOTIENT_COORDINATE",
    "MICROWORLD_INTERVENTION_GROUPS",
    "build_exploration_space_payload",
    "extract_microworld_d0_features",
    "microworld_d0_observables",
]
